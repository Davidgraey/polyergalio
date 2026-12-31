"""
Cross-attention with softmax1: one sequence queries another
"""

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.activations import softmax_one, softmax_one_derivative
from polyergalio.models.layers.attention.attention_heads import merge_heads, resolve_head_dimension, split_heads
from polyergalio.models.layers.basic_layers import FullyConnectedLayer, Layer
from polyergalio.models.layers.attention.attention_utils import check_decoding_started, check_eval_mode


class CrossAttention(Layer):
    """
    Multi-head scaled dot-product attention from a sequence x to a context c.

        q, k, v = x W_Q, c W_K, c W_V
        P = softmax1(q k^T / sqrt(d))

        out = concat_h(P_h v_h) W_O

    Inputs: x (batch, sequence, hidden_dimension), context (batch, context_length, context_dimension)
    Output shape: same as x
    """

    preserves_shape = True
    causal = False
    parameter_names = (
        "query_projection",
        "key_projection",
        "value_projection",
        "output_projection",
    )
    cache_names = ("query", "key", "value", "probabilities")

    def __init__(
        self,
        hidden_dimension: int,
        num_heads: int,
        context_dimension: Optional[int] = None,
        head_dimension: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        hidden_dimension : channel width of x and the output
        num_heads : attention heads
        context_dimension : channel width of the context, hidden_dimension if None
        head_dimension : width of each head, hidden_dimension // num_heads if None
        """
        super().__init__()
        head_dimension = resolve_head_dimension(hidden_dimension, num_heads, head_dimension)
        self.hidden_dimension = hidden_dimension
        self.num_heads = num_heads
        self.context_dimension = context_dimension or hidden_dimension
        self.head_dimension = head_dimension
        # keep recast
        self.scale = float(1.0 / np.sqrt(self.head_dimension))
        self.declare_shapes(
            inputs=((None, hidden_dimension), (None, self.context_dimension)),
            outputs=((None, hidden_dimension),),
        )

        inner = num_heads * self.head_dimension
        self.query_projection = FullyConnectedLayer(hidden_dimension, inner, "linear")
        self.key_projection = FullyConnectedLayer(
            self.context_dimension, inner, "linear"
        )
        self.value_projection = FullyConnectedLayer(
            self.context_dimension, inner, "linear"
        )
        self.output_projection = FullyConnectedLayer(inner, hidden_dimension, "linear")
        self.zero_gradients()

    def project_context(self, context: NDArray) -> tuple[NDArray, NDArray]:
        """keys and values, each (batch, heads, context_length, d)"""
        return split_heads(self.key_projection(context), self.num_heads).swapaxes(1, 2), split_heads(
            self.value_projection(context)
        , self.num_heads).swapaxes(1, 2)

    def score(
        self, query: NDArray, key: NDArray, context_mask: Optional[NDArray] = None
    ) -> NDArray:
        """(batch, heads, sequence, context_length) attention weights, 0 on context padding"""
        key_mask = None if context_mask is None else context_mask[:, None, None, :]
        return softmax_one((query @ key.swapaxes(-1, -2)) * self.scale, mask=key_mask)

    def forward(
        self,
        input_data: NDArray,
        context: NDArray,
        mask: Optional[NDArray] = None,
        context_mask: Optional[NDArray] = None,
    ) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence, hidden_dimension) queries
        context : (batch, context_length, context_dimension) keys and values
        mask : unused, it describes input_data and every query reads the context on its own; kept for pass-through
            compatibility with the graph
        context_mask : (batch, context_length), 1 for a real context token and 0 for padding

        Returns
        -------
        (batch, sequence, hidden_dimension)
        """
        query = split_heads(self.query_projection(input_data), self.num_heads).swapaxes(1, 2)
        key, value = self.project_context(context)
        probabilities = self.score(query, key, context_mask)
        if self.training:
            self.query, self.key, self.value, self.probabilities = (
                query,
                key,
                value,
                probabilities,
            )
        return self.output_projection(
            merge_heads((probabilities @ value).swapaxes(1, 2))
        )

    def backward(self, incoming_grad: NDArray) -> tuple[NDArray, NDArray]:
        """
        Returns
        -------
        gradient with respect to input_data and to the context
        """
        grad = split_heads(self.output_projection.backward(incoming_grad), self.num_heads).swapaxes(1, 2)
        grad_value = self.probabilities.swapaxes(-1, -2) @ grad
        grad_scores = self.scale * softmax_one_derivative(
            self.probabilities, None, grad @ self.value.swapaxes(-1, -2)
        )
        grad_query = grad_scores @ self.key
        grad_key = grad_scores.swapaxes(-1, -2) @ self.query

        grad_context = self.key_projection.backward(
            merge_heads(grad_key.swapaxes(1, 2))
        ) + self.value_projection.backward(merge_heads(grad_value.swapaxes(1, 2)))
        return self.query_projection.backward(
            merge_heads(grad_query.swapaxes(1, 2))
        ), grad_context

    def __str__(self):
        return (
            f"CrossAttention, hidden {self.hidden_dimension} to context {self.context_dimension}, "
            f"{self.num_heads} heads of {self.head_dimension}"
        )

    def __repr__(self):
        return self.__str__()


class CrossDecoderAttention(CrossAttention):
    """
    CrossAttention for step-by-step decoding: the context is projected once and reused by every new token.

    Training is the same as CrossAttention. Queries never read each other and the whole context is visible to each, so
    nothing needs a causal mask.

    Usage
    -----
        out = layer.forward(batch_x, context, context_mask=context_mask)
        grad_x, grad_context = layer.backward(delta_out)

        layer.eval()
        last = layer.prefill(prompt, context, context_mask=context_mask)
        for _ in range(n_new_tokens):
            last = layer.decode_step(next_token)
    """

    cache_names = ("context_key", "context_value", "context_mask")

    def set_context(
        self, context: NDArray, context_mask: Optional[NDArray] = None
    ) -> None:
        """
        Cache the keys and values that decode_step reads.

        Parameters
        ----------
        context : (batch, context_length, context_dimension)
        context_mask : (batch, context_length), 1 for a real context token and 0 for padding
        """
        self.context_key, self.context_value = self.project_context(context)
        self.context_mask = context_mask

    def prefill(
        self,
        input_data: NDArray,
        context: NDArray,
        mask: Optional[NDArray] = None,
        context_mask: Optional[NDArray] = None,
    ) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, length, hidden_dimension) prompt
        context, context_mask : see set_context
        mask : unused, see forward

        Returns
        -------
        (batch, hidden_dimension) output of the last prompt position
        """
        self.set_context(context, context_mask)
        return self.decode_step(input_data[:, -1])

    def decode_step(self, input_t: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        input_t : (batch, hidden_dimension) new token
        valid : unused, later tokens never read this one; kept so every decoder takes the same call

        Returns
        -------
        (batch, hidden_dimension)
        """
        check_eval_mode(self)
        check_decoding_started(self.context_key, "prefill() or set_context()")
        query = split_heads(self.query_projection(input_t[:, None]), self.num_heads).swapaxes(1, 2)
        probabilities = self.score(query, self.context_key, self.context_mask)
        return self.output_projection(
            merge_heads((probabilities @ self.context_value)[..., 0, :])
        )

    def __str__(self):
        return f"{super().__str__()}, decoder"
