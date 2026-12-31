"""
Windowed multi-head latent attention: MLA's low-rank queries, keys and values, with softmax attention restricted to
non-overlapping windows of the sequence.

A local view to contrast with global mixing layers. The same heads serve every window, so the layer
is a local operator applied identically along the sequence (like a convolution) and works at any sequence length.
Learned memory tokens are keys and values in every window. Windows exchange nothing inside the layer; global mixing
comes from the layers around it.
"""
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.layers.attention.attention_heads import broadcast_valid, merge_heads
from polyergalio.models.layers.attention.latent_attention import LatentAttention, LatentDecoderAttention
from polyergalio.models.layers.attention.attention_utils import check_decoding_started, check_eval_mode
from polyergalio.models.validation import check_range, check_shape


class WindowedLatentAttention(LatentAttention):
    """
    Multi-head latent attention within windows of window_size positions.

        c_Q = RMSNorm(W_DQ x)     q = W_UQ c_Q
        c_KV = RMSNorm(W_DKV x)   k = W_UK c_KV    v = W_UV c_KV       (memory tokens go through c_KV too)
        per window w:  y_w = softmax1(q_w [k_mem; k_w]^T / sqrt(d)) [v_mem; v_w]      (softmax when softmax_one=False)
        out = W_O y

    All windows run at once as an extra batch axis; a last partial window is padded and masked. Cost and score
    memory are O(T * (window_size + memory_tokens)).

    Input shape: (batch, sequence, hidden_dimension)
    Output shape: (batch, sequence, hidden_dimension)
    """
    causal = False
    cache_names = ("query", "key", "value", "probabilities", "length")

    def __init__(
        self,
        hidden_dimension: int,
        num_heads: int,
        kv_rank: int,
        window_size: int,
        query_rank: Optional[int] = None,
        head_dimension: Optional[int] = None,
        memory_tokens: int = 0,
        softmax_one: bool = True,
    ):
        """
        Parameters
        ----------
        hidden_dimension : channel width of the input and output
        num_heads : attention heads, shared by every window
        kv_rank : width of the key/value latent c_KV
        window_size : positions per window
        query_rank : width of the query latent c_Q, kv_rank if None
        head_dimension : width of each head, hidden_dimension // num_heads if None
        memory_tokens : learned key/value tokens readable from every window, 0 disables them
        softmax_one : normalise with softmax1 so a query can attend to nothing in its window; False for softmax
        """
        check_range("window_size", window_size, 1)
        super().__init__(
            hidden_dimension=hidden_dimension,
            num_heads=num_heads,
            kv_rank=kv_rank,
            query_rank=query_rank,
            head_dimension=head_dimension,
            memory_tokens=memory_tokens,
            softmax_one=softmax_one,
        )
        self.window_size = window_size

    def to_windows(self, array: NDArray, num_windows: int) -> NDArray:
        """(batch, sequence, heads, d) -> (batch, windows, heads, window_size, d), zero-padding the last window"""
        batch, length = array.shape[:2]
        padded = np.zeros((batch, num_windows * self.window_size) + array.shape[2:], dtype=array.dtype)
        padded[:, :length] = array
        return padded.reshape(batch, num_windows, self.window_size, *array.shape[2:]).swapaxes(2, 3)

    def from_windows(self, array: NDArray, length: int) -> NDArray:
        """(batch, windows, heads, window_size, d) -> (batch, length, heads, d)"""
        batch, num_windows, heads, _, width = array.shape
        return array.swapaxes(2, 3).reshape(batch, num_windows * self.window_size, heads, width)[:, :length]

    def window_allowed(self, mask: NDArray, num_windows: int) -> NDArray:
        """(batch, windows, 1, window_size or 1, memory_tokens + window_size) bool"""
        batch, length = mask.shape
        valid = np.zeros((batch, num_windows * self.window_size), dtype=bool)
        valid[:, :length] = mask > 0
        token_keys = valid.reshape(batch, num_windows, 1, 1, self.window_size)
        if self.causal:
            token_keys = token_keys & np.tril(np.ones((self.window_size, self.window_size), dtype=bool))
        else:
            token_keys = np.broadcast_to(token_keys, (batch, num_windows, 1, self.window_size, self.window_size))
        memory_keys = np.ones(token_keys.shape[:-1] + (self.memory_tokens,), dtype=bool)
        return np.concatenate([memory_keys, token_keys], axis=-1)

    def forward(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence, hidden_dimension)
        mask : (batch, sequence), 1 for a real token and 0 for padding

        Returns
        -------
        (batch, sequence, hidden_dimension)
        """
        check_shape("input_data", input_data, (None, None, self.hidden_dimension))
        batch, length, _ = input_data.shape
        mask = np.ones((batch, length)) if mask is None else mask
        num_windows = -(-length // self.window_size)
        memory_tokens = self.memory_tokens

        query = self.to_windows(self.project_queries(input_data), num_windows)
        key, value = self.project_keys_values(
            self.memory.prepend(input_data) if self.memory_tokens else input_data
        )
        memory_shape = (batch, num_windows, self.num_heads, memory_tokens, self.head_dimension)
        memory_key = np.broadcast_to(key[:, :memory_tokens].swapaxes(1, 2)[:, None], memory_shape)
        memory_value = np.broadcast_to(value[:, :memory_tokens].swapaxes(1, 2)[:, None], memory_shape)
        key = np.concatenate([memory_key, self.to_windows(key[:, memory_tokens:], num_windows)], axis=-2)
        value = np.concatenate([memory_value, self.to_windows(value[:, memory_tokens:], num_windows)], axis=-2)

        scores = (query @ key.swapaxes(-1, -2)) * self.scale
        probabilities = self.activation_function(scores, mask=self.window_allowed(mask, num_windows))
        if self.training:
            self.query, self.key, self.value, self.probabilities, self.length = query, key, value, probabilities, length
        attended = self.from_windows(probabilities @ value, length)
        return self.output_projection.forward(merge_heads(attended))

    def exact_backward(self, attended_gradient: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """query, key and value gradients in (batch, positions, heads, d), memory keys and values first"""
        memory_tokens = self.memory_tokens
        gradient = self.to_windows(attended_gradient, self.query.shape[1])
        probability_gradient = gradient @ self.value.swapaxes(-1, -2)
        value_gradient = self.probabilities.swapaxes(-1, -2) @ gradient
        score_gradient = self.scale * self.activation_derivative(self.probabilities, None, probability_gradient)
        query_gradient = self.from_windows(score_gradient @ self.key, self.length)
        key_gradient = score_gradient.swapaxes(-1, -2) @ self.query

        def merge(window_gradient: NDArray) -> NDArray:
            memory = window_gradient[..., :memory_tokens, :].sum(axis=1).swapaxes(1, 2)
            tokens = self.from_windows(window_gradient[..., memory_tokens:, :], self.length)
            return np.concatenate([memory, tokens], axis=1)

        return query_gradient, merge(key_gradient), merge(value_gradient)

    def __str__(self):
        return f"{super().__str__()}, windows of {self.window_size}"


class WindowedLatentDecoderAttention(WindowedLatentAttention, LatentDecoderAttention):
    """
    Causal WindowedLatentAttention: position t reads memory and the positions of its own window up to t.

    Decoding keeps MLA's latent cache (absorbed keys and values) for memory and the current window only, so the
    cache never holds more than memory_tokens + window_size latents; it restarts at every window boundary.

    Usage
    -----
        out = layer.forward(batch_x, mask=batch_mask)

        layer.eval()
        last = layer.prefill(prompt)
        for _ in range(n_new_tokens):
            last = layer.decode_step(next_token)
    """
    causal = True
    cache_names = ("latent_cache", "valid_cache", "rewind_record")

    def reset_state(self, batch_size: int) -> None:
        """Cache holding only the memory latents, at position 0."""
        super().reset_state(batch_size)
        self.position = 0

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
        check_shape("input_data", input_data, (None, None, self.hidden_dimension))
        batch, length, _ = input_data.shape
        start = (length - 1) // self.window_size * self.window_size
        valid = np.ones((batch, length), dtype=bool) if mask is None else mask > 0
        self.reset_state(batch)
        self.append_latents(self.compress(input_data[:, start:]), valid[:, start:])
        self.position = length
        return self.read_cache(self.project_queries(input_data[:, -1:]))[:, 0]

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
        check_decoding_started(self.latent_cache)
        if self.position % self.window_size == 0:
            super().reset_state(input_t.shape[0])
        step_valid = np.broadcast_to(np.asarray(valid, dtype=bool), (input_t.shape[0],))[:, None]
        self.append_latents(self.compress(input_t)[:, None], step_valid)
        self.position += 1
        return self.read_cache(self.project_queries(input_t[:, None]))[:, 0]

    def append_segments(self, latents: NDArray, valid: NDArray, queries: Optional[NDArray] = None) -> Optional[NDArray]:
        """
        Add latents to the cache, which restarts at every window boundary; with queries, read each segment as well.

        Parameters
        ----------
        latents : (batch, steps, kv_rank)
        valid : (batch, steps) bools
        queries : (batch, steps, num_heads, head_dimension), or None to only update the cache

        Returns
        -------
        (batch, steps, hidden_dimension) outputs when queries are given, else None
        """
        outputs = []
        start, steps = 0, latents.shape[1]
        while start < steps:
            if self.position % self.window_size == 0:
                super().reset_state(latents.shape[0])
            stop = min(steps, start + self.window_size - self.position % self.window_size)
            self.append_latents(latents[:, start:stop], valid[:, start:stop])
            self.position += stop - start
            if queries is not None:
                outputs.append(self.read_cache(queries[:, start:stop]))
            start = stop
        return np.concatenate(outputs, axis=1) if outputs else None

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
        check_decoding_started(self.latent_cache)
        batch, steps, _ = input_data.shape
        latents, step_valid = self.compress(input_data), broadcast_valid(valid, batch, steps)
        self.rewind_record = (self.get_decode_state(), latents, step_valid)
        return self.append_segments(latents, step_valid, self.project_queries(input_data))

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps tokens of the latest decode_steps: restore the cache before it, re-add the rest."""
        if num_steps == 0:
            return
        state, latents, step_valid = self.rewind_record
        self.set_decode_state(state)
        kept = latents.shape[1] - num_steps
        self.append_segments(latents[:, :kept], step_valid[:, :kept])
        self.rewind_record = (state, latents[:, :kept], step_valid[:, :kept])

    def get_decode_state(self) -> dict:
        return {**super().get_decode_state(), "position": self.position}

    def set_decode_state(self, state: dict) -> None:
        super().set_decode_state(state)
        self.position = state["position"]
