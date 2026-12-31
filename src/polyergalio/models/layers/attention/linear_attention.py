"""
Linear attention with softmax1 as the kernel function, in place of an elementwise nonlinearity.

Queries never meet the keys directly: the keys apply values into one vector per kernel feature, and each query mixes
those summaries. No T x T matrix is built, so time and memory are linear in sequence length.
"""
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.activations import softmax_one, softmax_one_derivative
from polyergalio.models.layers.attention.attention_heads import broadcast_valid, merge_heads, resolve_head_dimension, split_heads
from polyergalio.models.layers.basic_layers import FullyConnectedLayer, Layer
from polyergalio.models.layers.attention.attention_utils import check_decoding_started, check_eval_mode


CAUSAL_BLOCK = 32


def causal_mix(query: NDArray, key: NDArray, value: NDArray, reverse: bool = False) -> NDArray:
    """
    sum over s <= t of (query_t . key_s) value_s, for every position t, in time and memory linear in sequence length.

    Positions are taken in blocks: earlier blocks are read from a running key^T value state, the block itself directly.

    Parameters
    ----------
    query, key : (..., T, f)
    value : (..., T, d)
    reverse : sum over s >= t instead

    Returns
    -------
    (..., T, d)
    """
    if reverse:
        return causal_mix(query[..., ::-1, :], key[..., ::-1, :], value[..., ::-1, :])[..., ::-1, :]

    output = np.empty_like(value)
    state = np.zeros(value.shape[:-2] + (key.shape[-1], value.shape[-1]), dtype=value.dtype)
    for start in range(0, value.shape[-2], CAUSAL_BLOCK):
        block = (..., slice(start, start + CAUSAL_BLOCK), slice(None))
        within = np.tril(query[block] @ key[block].swapaxes(-1, -2))
        output[block] = query[block] @ state + within @ value[block]
        state += key[block].swapaxes(-1, -2) @ value[block]
    return output


class LinearAttention(Layer):
    """
    Bidirectional multi-head linear attention.

        q, k, v = x W_Q, x W_K, x W_V

        summary = (NL(k)^T v) / (NL(k)^T 1)  # one weighted mean of the values per kernel feature
        y = NL(q) summary # NL is softmax1 over the features of each token

        out = concat_h(y_h) W_O

    softmax1 sums to less than one, so a query can read little from every summary and a key can add little to any.

    Input shape: (batch, sequence, hidden_dimension)
    Output shape: (batch, sequence, hidden_dimension)
    """
    preserves_shape = True
    causal = False
    parameter_names = ("query_projection", "key_projection", "value_projection", "output_projection")
    cache_names = ("query_features", "key_features", "value", "feature_totals", "summary")

    def __init__(self, hidden_dimension: int, num_heads: int, head_dimension: Optional[int] = None):
        """
        Parameters
        ----------
        hidden_dimension : channel width of the input and output
        num_heads : attention heads
        head_dimension : kernel features and value width of each head, hidden_dimension // num_heads if None
        """
        super().__init__()
        head_dimension = resolve_head_dimension(hidden_dimension, num_heads, head_dimension)
        self.hidden_dimension = hidden_dimension
        self.num_heads = num_heads
        self.head_dimension = head_dimension
        self.declare_shapes(inputs=((None, hidden_dimension),), outputs=((None, hidden_dimension),))

        inner = num_heads * self.head_dimension
        self.query_projection = FullyConnectedLayer(hidden_dimension, inner, "linear")
        self.key_projection = FullyConnectedLayer(hidden_dimension, inner, "linear")
        self.value_projection = FullyConnectedLayer(hidden_dimension, inner, "linear")
        self.output_projection = FullyConnectedLayer(inner, hidden_dimension, "linear")
        self.zero_gradients()

    def project(self, input_data: NDArray, mask: Optional[NDArray] = None) -> tuple[NDArray, NDArray, NDArray]:
        """NL(q), NL(k) with padding zeroed, and v, each (batch, heads, positions, d)"""
        key_mask = None if mask is None else mask[:, None, :, None]
        return (
            softmax_one(split_heads(self.query_projection(input_data), self.num_heads).swapaxes(1, 2)),
            softmax_one(split_heads(self.key_projection(input_data), self.num_heads).swapaxes(1, 2), mask=key_mask),
            split_heads(self.value_projection(input_data), self.num_heads).swapaxes(1, 2),
        )

    def project_backward(self, grad_query: NDArray, grad_key: NDArray, grad_value: NDArray) -> NDArray:
        """Input gradient from the gradients of what project() returned"""
        grad_query = softmax_one_derivative(self.query_features, None, grad_query)
        grad_key = softmax_one_derivative(self.key_features, None, grad_key)
        return (
            self.query_projection.backward(merge_heads(grad_query.swapaxes(1, 2)))
            + self.key_projection.backward(merge_heads(grad_key.swapaxes(1, 2)))
            + self.value_projection.backward(merge_heads(grad_value.swapaxes(1, 2)))
        )

    def forward(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence, hidden_dimension)
        mask : (batch, sequence), 1 for a real token and 0 for padding; padding adds nothing to the summaries

        Returns
        -------
        (batch, sequence, hidden_dimension)
        """
        query_features, key_features, value = self.project(input_data, mask)
        feature_totals = key_features.sum(axis=-2)[..., None]
        feature_totals[feature_totals == 0] = 1.0
        summary = (key_features.swapaxes(-1, -2) @ value) / feature_totals
        if self.training:
            self.query_features, self.key_features, self.value = query_features, key_features, value
            self.feature_totals, self.summary = feature_totals, summary
        return self.output_projection(merge_heads((query_features @ summary).swapaxes(1, 2)))

    def backward(self, incoming_grad: NDArray) -> NDArray:
        grad = split_heads(self.output_projection.backward(incoming_grad), self.num_heads).swapaxes(1, 2)
        grad_summary = (self.query_features.swapaxes(-1, -2) @ grad) / self.feature_totals

        grad_query = grad @ self.summary.swapaxes(-1, -2)
        grad_value = self.key_features @ grad_summary
        grad_key = self.value @ grad_summary.swapaxes(-1, -2)
        grad_key -= (grad_summary * self.summary).sum(axis=-1)[..., None, :]
        return self.project_backward(grad_query, grad_key, grad_value)

    def __str__(self):
        return f"LinearAttention, hidden {self.hidden_dimension}, {self.num_heads} heads of {self.head_dimension}"

    def __repr__(self):
        return self.__str__()


class LinearDecoderAttention(LinearAttention):
    """
    Causal companion to LinearAttention: position t reads summaries of positions <= t only.

    Decoding keeps NL(k)^T v and NL(k)^T 1, a state of fixed size however long the sequence grows.

    Usage
    -----
        out = layer.forward(batch_x, mask=batch_mask)
        layer.backward(delta_out)

        layer.eval()
        last = layer.prefill(prompt)
        for _ in range(n_new_tokens):
            last = layer.decode_step(next_token)
    """
    causal = True
    cache_names = ("value_state", "total_state", "rewind_record")

    def forward(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence, hidden_dimension)
        mask : (batch, sequence), 1 for a real token and 0 for padding; padding adds nothing to the summaries

        Returns
        -------
        (batch, sequence, hidden_dimension)
        """
        query_features, key_features, value = self.project(input_data, mask)
        feature_totals = np.cumsum(key_features, axis=-2)
        feature_totals[feature_totals == 0] = 1.0
        if self.training:
            self.query_features, self.key_features, self.value = query_features, key_features, value
            self.feature_totals = feature_totals
        attended = causal_mix(query_features / feature_totals, key_features, value)
        return self.output_projection(merge_heads(attended.swapaxes(1, 2)))

    def backward(self, incoming_grad: NDArray) -> NDArray:
        grad = split_heads(self.output_projection.backward(incoming_grad), self.num_heads).swapaxes(1, 2)
        query_weights = self.query_features / self.feature_totals

        grad_query = causal_mix(grad, self.value, self.key_features) / self.feature_totals
        grad_value = causal_mix(self.key_features, query_weights, grad, reverse=True)
        grad_key = causal_mix(self.value, grad, query_weights, reverse=True)
        grad_key -= np.cumsum((grad_query * query_weights)[..., ::-1, :], axis=-2)[..., ::-1, :]
        return self.project_backward(grad_query, grad_key, grad_value)

    def reset_state(self, batch_size: int) -> None:
        """Start an empty summary for batch_size sequences."""
        dtype = self.key_projection.weights.dtype
        lead = (batch_size, self.num_heads, self.head_dimension)
        self.value_state = np.zeros(lead + (self.head_dimension,), dtype=dtype)
        self.total_state = np.zeros(lead + (1,), dtype=dtype)

    def read_latest(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """Add (batch, n, hidden) tokens to the state and return the last one's (batch, hidden) output."""
        query_features, key_features, value = self.project(input_data, mask)
        self.value_state = self.value_state + key_features.swapaxes(-1, -2) @ value
        self.total_state = self.total_state + key_features.sum(axis=-2)[..., None]
        summary = self.value_state / np.where(self.total_state == 0, 1, self.total_state)
        return self.output_projection(merge_heads((query_features[..., -1:, :] @ summary)[..., 0, :]))

    def prefill(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, length, hidden_dimension) prompt
        mask : (batch, length), 1 for a real token and 0 for padding

        Returns
        -------
        (batch, hidden_dimension) output of the last prompt position
        """
        check_eval_mode(self)
        self.reset_state(input_data.shape[0])
        return self.read_latest(input_data, mask)

    def decode_step(self, input_t: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        input_t : (batch, hidden_dimension) new token
        valid : bool or (batch,) bools; False marks a padding step that later tokens cannot read

        Returns
        -------
        (batch, hidden_dimension)
        """
        check_eval_mode(self)
        check_decoding_started(self.value_state)
        step_valid = np.broadcast_to(np.asarray(valid, dtype=bool), (input_t.shape[0],))[:, None]
        return self.read_latest(input_t[:, None], step_valid)

    def decode_steps(self, input_data: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, steps, hidden_dimension) new tokens, oldest first
        valid : bool, (batch,) or (batch, steps) bools; False marks a padding step that later tokens cannot read

        Returns
        -------
        (batch, steps, hidden_dimension), each step reading everything before it and itself
        """
        check_eval_mode(self)
        check_decoding_started(self.value_state)
        batch, steps, _ = input_data.shape
        query_features, key_features, value = self.project(input_data, broadcast_valid(valid, batch, steps))
        value_states = self.value_state[:, :, None] + np.cumsum(key_features[..., None] * value[..., None, :], axis=2)
        total_states = self.total_state[:, :, None] + np.cumsum(key_features, axis=2)[..., None]
        summaries = value_states / np.where(total_states == 0, 1, total_states)
        attended = np.einsum("bhkf,bhkfd->bhkd", query_features, summaries)
        self.rewind_record = (self.get_decode_state(), value_states, total_states)
        self.value_state, self.total_state = value_states[:, :, -1], total_states[:, :, -1]
        return self.output_projection(merge_heads(attended.swapaxes(1, 2)))

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps tokens of the latest decode_steps."""
        if num_steps == 0:
            return
        state, value_states, total_states = self.rewind_record
        kept = value_states.shape[2] - num_steps
        if kept == 0:
            self.set_decode_state(state)
        else:
            self.value_state, self.total_state = value_states[:, :, kept - 1], total_states[:, :, kept - 1]
        self.rewind_record = (state, value_states[:, :, :kept], total_states[:, :, :kept])

    def get_decode_state(self) -> dict:
        return {"value_state": self.value_state, "total_state": self.total_state}

    def set_decode_state(self, state: dict) -> None:
        self.value_state, self.total_state = state["value_state"], state["total_state"]

    def __str__(self):
        return f"{super().__str__()}, causal"
