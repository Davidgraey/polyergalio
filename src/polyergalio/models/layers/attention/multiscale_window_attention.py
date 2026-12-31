"""
Multi-Scale Window Attention (MSWA) Xu et al. 2025
"MSWA: Refining Local Attention with Multi-Scale Window Attention"

Standard multi-head attention (full linear query, key, value) where each head attends over a sliding window of defined
size. Heads are split into groups whose windows grow by 2x from group to group: w/4, w/2, w, 2w for the default four
groups.
The core idea behind it: Small-window heads see fine local structure, wide ones more context, within one layer.

The encoder centres each window on its query; the decoder reads only the last `window` positions. Optional
learned memory tokens are global keys and values for every head.

There are no positional parameters within the attention mechanism, so the layer runs at any sequence length.
"""
from typing import Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.activations import activation_dictionary, derivative_dictionary
from polyergalio.models.layers.attention.attention_heads import broadcast_valid, merge_heads, resolve_head_dimension, split_heads
from polyergalio.models.layers.basic_layers import FullyConnectedLayer, Layer, PersistentMemory
from polyergalio.models.layers.attention.attention_utils import check_decoding_started, check_eval_mode
from polyergalio.models.validation import check_divides, check_range, check_shape


def group_windows(window_size: int, num_groups: int) -> tuple:
    """MSWA window per head group: window_size * 2^(g - num_groups + 2), so four groups give w/4, w/2, w, 2w"""
    return tuple(max(1, int(round(window_size * 2.0 ** (group - num_groups + 2)))) for group in range(num_groups))


class MultiScaleWindowAttention(Layer):
    """
    Bidirectional MSWA.

        q, k, v = x W_Q, [m; x] W_K, [m; x] W_V   # per head h, memory m first
        head h, query t: softmax1(q_t k_s / sqrt(d)) over memory and |s - t| <= window_h // 2
                         (softmax when softmax_one=False)

        out = concat_h(y_h) W_O

    Each head group is computed in blocks of b = 2 * (window // 2) queries that read two consecutive key blocks, so
    the cost per head is O(T * window) and no T x T matrix is built.

    Input shape: (batch, sequence, hidden_dimension)
    Output shape: (batch, sequence, hidden_dimension)
    """
    preserves_shape = True
    causal = False
    cache_names = ("query", "group_cache", "length")

    def __init__(
        self,
        hidden_dimension: int,
        num_heads: int,
        window_size: int,
        num_groups: int = 4,
        head_windows: Optional[Sequence[int]] = None,
        head_dimension: Optional[int] = None,
        memory_tokens: int = 0,
        softmax_one: bool = True,
    ):
        """
        Parameters
        ----------
        hidden_dimension : channel width of the input and output
        num_heads : attention heads, divisible by num_groups unless head_windows is given
        window_size : base window w; group windows are w/4, w/2, w, 2w for four groups
        num_groups : head groups whose windows double from one to the next
        head_windows : one window per head, overriding window_size and num_groups
        head_dimension : width of each head, hidden_dimension // num_heads if None
        memory_tokens : learned global key/value tokens readable by every head, 0 disables them
        softmax_one : normalise with softmax1 so a query can attend to nothing; False for softmax
        """
        head_dimension = resolve_head_dimension(hidden_dimension, num_heads, head_dimension)
        if head_windows is None:
            check_divides("num_groups", num_groups, "num_heads", num_heads)
            head_windows = np.repeat(group_windows(window_size, num_groups), num_heads // num_groups)
        assert len(head_windows) == num_heads and min(head_windows) >= 1, "head_windows needs one window >= 1 per head"
        check_range("memory_tokens", memory_tokens, 0)

        super().__init__()
        self.hidden_dimension = hidden_dimension
        self.num_heads = num_heads
        self.window_size = window_size
        self.num_groups = num_groups
        self.head_windows = tuple(int(window) for window in head_windows)
        self.head_dimension = head_dimension
        self.memory_tokens = memory_tokens
        self.softmax_one = softmax_one
        activation_type = "softmax_one" if softmax_one else "softmax"
        self.activation_function = activation_dictionary[activation_type]
        self.activation_derivative = derivative_dictionary[activation_type]
        # keep recast
        self.scale = float(1.0 / np.sqrt(self.head_dimension))
        self.declare_shapes(inputs=((None, hidden_dimension),), outputs=((None, hidden_dimension),))

        self.groups = tuple(
            (window, tuple(head for head, own in enumerate(self.head_windows) if own == window))
            for window in sorted(set(self.head_windows))
        )
        inner = num_heads * self.head_dimension
        self.query_projection = FullyConnectedLayer(hidden_dimension, inner, "linear")
        self.key_projection = FullyConnectedLayer(hidden_dimension, inner, "linear")
        self.value_projection = FullyConnectedLayer(hidden_dimension, inner, "linear")
        self.output_projection = FullyConnectedLayer(inner, hidden_dimension, "linear")
        names = ("query_projection", "key_projection", "value_projection", "output_projection")
        if memory_tokens:
            self.memory = PersistentMemory(memory_tokens=memory_tokens, hidden_dimension=hidden_dimension)
            names += ("memory",)
        self.parameter_names = names
        self.zero_gradients()

    def offsets(self, window: int) -> tuple[int, int]:
        """Lowest and highest key offset s - t a query reads: (-r, r) centred, (-(window - 1), 0) causal"""
        if self.causal:
            return -(window - 1), 0
        return -(window // 2), window // 2

    def band(self, window: int) -> NDArray:
        """(b, 2b) bool, query i of a block reads window key j when 0 <= j - i <= hi - lo"""
        low, high = self.offsets(window)
        size = max(high - low, 1)
        relative = np.arange(2 * size)[None, :] - np.arange(size)[:, None]
        return (relative >= 0) & (relative <= high - low)

    def group_forward(self, window: int, query: NDArray, key: NDArray, value: NDArray, valid: NDArray) -> tuple:
        """
        One head group over its window.

        Parameters
        ----------
        query : (batch, group_heads, T, d)
        key, value : (batch, group_heads, memory_tokens + T, d)
        valid : (batch, T) bool

        Returns
        -------
        (batch, group_heads, T, d) output and the tensors backward needs
        """
        batch, heads, length, width = query.shape
        memory_tokens = self.memory_tokens
        low, high = self.offsets(window)
        size = max(high - low, 1)
        num_blocks = -(-length // size)
        padded_length = (num_blocks + 1) * size

        def blocks(token_array: NDArray) -> NDArray:
            padded = np.zeros((batch, heads, padded_length, width), dtype=token_array.dtype)
            padded[:, :, -low: -low + length] = token_array
            tiles = padded.reshape(batch, heads, num_blocks + 1, size, width)
            return np.concatenate([tiles[:, :, :-1], tiles[:, :, 1:]], axis=-2)

        def with_memory_keys(window_array: NDArray, token_source: NDArray) -> NDArray:
            memory = np.broadcast_to(
                token_source[:, :, None, :memory_tokens], (batch, heads, num_blocks, memory_tokens, width)
            )
            return np.concatenate([memory, window_array], axis=-2)

        query_blocks = np.zeros((batch, heads, num_blocks * size, width), dtype=query.dtype)
        query_blocks[:, :, :length] = query
        query_blocks = query_blocks.reshape(batch, heads, num_blocks, size, width)
        key_window = with_memory_keys(blocks(key[:, :, memory_tokens:]), key)
        value_window = with_memory_keys(blocks(value[:, :, memory_tokens:]), value)

        padded_valid = np.zeros((batch, padded_length), dtype=bool)
        padded_valid[:, -low: -low + length] = valid
        valid_tiles = padded_valid.reshape(batch, num_blocks + 1, size)
        valid_window = np.concatenate([valid_tiles[:, :-1], valid_tiles[:, 1:]], axis=-1)
        allowed = self.band(window)[None, None] & valid_window[:, :, None, :]
        allowed = np.concatenate([np.ones(allowed.shape[:-1] + (memory_tokens,), dtype=bool), allowed], axis=-1)

        scores = (query_blocks @ key_window.swapaxes(-1, -2)) * self.scale
        probabilities = self.activation_function(scores, mask=allowed[:, None])
        output = (probabilities @ value_window).reshape(batch, heads, num_blocks * size, width)[:, :, :length]
        return output, (query_blocks, key_window, value_window, probabilities, size, num_blocks, low)

    def group_backward(self, window: int, output_gradient: NDArray, cache: tuple, length: int) -> tuple:
        """query, key and value gradients for one group, keys and values memory first"""
        query_blocks, key_window, value_window, probabilities, size, num_blocks, low = cache
        batch, heads, _, _, width = query_blocks.shape
        memory_tokens = self.memory_tokens
        gradient = np.zeros((batch, heads, num_blocks * size, width), dtype=output_gradient.dtype)
        gradient[:, :, :length] = output_gradient
        gradient = gradient.reshape(batch, heads, num_blocks, size, width)

        probability_gradient = gradient @ value_window.swapaxes(-1, -2)
        value_window_gradient = probabilities.swapaxes(-1, -2) @ gradient
        score_gradient = self.scale * self.activation_derivative(probabilities, None, probability_gradient)
        query_gradient = (score_gradient @ key_window).reshape(batch, heads, num_blocks * size, width)[:, :, :length]
        key_window_gradient = score_gradient.swapaxes(-1, -2) @ query_blocks

        def unblock(window_gradient: NDArray) -> NDArray:
            memory = window_gradient[..., :memory_tokens, :].sum(axis=2)
            tokens = window_gradient[..., memory_tokens:, :]
            padded = np.zeros((batch, heads, (num_blocks + 1) * size, width), dtype=window_gradient.dtype)
            padded[:, :, : num_blocks * size] += tokens[..., :size, :].reshape(batch, heads, -1, width)
            padded[:, :, size:] += tokens[..., size:, :].reshape(batch, heads, -1, width)
            return np.concatenate([memory, padded[:, :, -low: -low + length]], axis=2)

        return query_gradient, unblock(key_window_gradient), unblock(value_window_gradient)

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
        valid = np.ones((batch, length), dtype=bool) if mask is None else mask > 0
        combined = self.memory.prepend(input_data) if self.memory_tokens else input_data
        query = split_heads(self.query_projection.forward(input_data), self.num_heads).swapaxes(1, 2)
        key = split_heads(self.key_projection.forward(combined), self.num_heads).swapaxes(1, 2)
        value = split_heads(self.value_projection.forward(combined), self.num_heads).swapaxes(1, 2)

        output = np.empty_like(query)
        group_cache = []
        for window, heads in self.groups:
            index = list(heads)
            output[:, index], cache = self.group_forward(window, query[:, index], key[:, index], value[:, index], valid)
            group_cache.append(cache)
        if self.training:
            self.query, self.group_cache, self.length = query, group_cache, length
        return self.output_projection.forward(merge_heads(output.swapaxes(1, 2)))

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        attended_gradient = split_heads(self.output_projection.backward(incoming_gradient), self.num_heads).swapaxes(1, 2)
        batch = attended_gradient.shape[0]
        positions = self.memory_tokens + self.length
        query_gradient = np.zeros_like(self.query)
        key_gradient = np.zeros((batch, self.num_heads, positions, self.head_dimension), dtype=self.query.dtype)
        value_gradient = np.zeros_like(key_gradient)
        for (window, heads), cache in zip(self.groups, self.group_cache):
            index = list(heads)
            query_gradient[:, index], key_gradient[:, index], value_gradient[:, index] = self.group_backward(
                window, attended_gradient[:, index], cache, self.length
            )

        input_gradient = self.query_projection.backward(merge_heads(query_gradient.swapaxes(1, 2)))
        combined_gradient = self.key_projection.backward(merge_heads(key_gradient.swapaxes(1, 2)))
        combined_gradient = combined_gradient + self.value_projection.backward(merge_heads(value_gradient.swapaxes(1, 2)))
        if self.memory_tokens:
            combined_gradient = self.memory.split_gradient(combined_gradient)
        return input_gradient + combined_gradient

    def __str__(self):
        memory = f", {self.memory_tokens} memory slots" if self.memory_tokens else ""
        windows = ", ".join(f"{len(heads)} x {window}" for window, heads in self.groups)
        side = "causal" if self.causal else "centred"
        return (
            f"{self.__class__.__name__}, hidden {self.hidden_dimension}, {self.num_heads} heads of "
            f"{self.head_dimension}, {side} windows {windows}{memory}"
        )

    def __repr__(self):
        return self.__str__()


class MultiScaleWindowDecoderAttention(MultiScaleWindowAttention):
    """
    Causal MSWA: head h at position t reads memory and positions t - window_h + 1 .. t.

    Decoding keeps the keys and values of the last max(head_windows) positions plus the projected memory; each head
    reads only its own window of that cache, O(max window * hidden) per step, exactly as in training.

    Usage
    -----
        out = layer.forward(batch_x, mask=batch_mask)

        layer.eval()
        last = layer.prefill(prompt)
        for _ in range(n_new_tokens):
            last = layer.decode_step(next_token)
    """
    causal = True
    cache_names = ("rewind_record",)

    def reset_state(self, batch_size: int) -> None:
        """Empty key/value cache, with the projected memory alongside."""
        dtype = self.key_projection.weights.dtype
        self.key_cache = np.zeros((batch_size, self.num_heads, 0, self.head_dimension), dtype=dtype)
        self.value_cache = np.zeros_like(self.key_cache)
        self.valid_cache = np.zeros((batch_size, 0), dtype=bool)
        if self.memory_tokens:
            memory = self.memory.get_memory()[None]
            self.memory_keys = split_heads(self.key_projection.forward(memory), self.num_heads).swapaxes(1, 2)[0]
            self.memory_values = split_heads(self.value_projection.forward(memory), self.num_heads).swapaxes(1, 2)[0]
        else:
            self.memory_keys = np.zeros((self.num_heads, 0, self.head_dimension), dtype=dtype)
            self.memory_values = np.zeros_like(self.memory_keys)

    def append(self, input_data: NDArray, valid: NDArray) -> None:
        """Project (batch, n, hidden) tokens into the cache and keep the last max window of them."""
        keep = max(self.head_windows)
        self.key_cache = np.concatenate([self.key_cache, split_heads(self.key_projection.forward(input_data), self.num_heads).swapaxes(1, 2)], axis=2)[:, :, -keep:]
        self.value_cache = np.concatenate([self.value_cache, split_heads(self.value_projection.forward(input_data), self.num_heads).swapaxes(1, 2)], axis=2)[:, :, -keep:]
        self.valid_cache = np.concatenate([self.valid_cache, valid], axis=1)[:, -keep:]

    def read_latest(self, input_t: NDArray) -> NDArray:
        """(batch, hidden) output of the newest cached position, whose input is input_t."""
        batch = input_t.shape[0]
        cached = self.key_cache.shape[2]
        query = split_heads(self.query_projection.forward(input_t[:, None]), self.num_heads).swapaxes(1, 2)[:, :, 0]
        keys = np.concatenate([np.broadcast_to(self.memory_keys[None], (batch,) + self.memory_keys.shape), self.key_cache], axis=2)
        values = np.concatenate([np.broadcast_to(self.memory_values[None], (batch,) + self.memory_values.shape), self.value_cache], axis=2)
        lag = cached - 1 - np.arange(cached)
        in_window = lag[None, :] < np.asarray(self.head_windows)[:, None]
        allowed = in_window[None] & self.valid_cache[:, None, :]
        allowed = np.concatenate([np.ones((batch, self.num_heads, self.memory_tokens), dtype=bool), allowed], axis=-1)
        scores = np.einsum("bhd,bhsd->bhs", query, keys) * self.scale
        weights = self.activation_function(scores, mask=allowed)
        attended = np.einsum("bhs,bhsd->bhd", weights, values)
        return self.output_projection.forward(merge_heads(attended))

    def keep_cache(self, keys: NDArray, values: NDArray, valid: NDArray) -> None:
        """Hold the newest max(head_windows) positions of keys, values (batch, heads, n, d) and valid (batch, n)."""
        keep = max(self.head_windows)
        self.key_cache, self.value_cache, self.valid_cache = keys[:, :, -keep:], values[:, :, -keep:], valid[:, -keep:]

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
        check_decoding_started(getattr(self, "key_cache", None))
        batch, steps, _ = input_data.shape
        step_valid = broadcast_valid(valid, batch, steps)
        new_keys = split_heads(self.key_projection.forward(input_data), self.num_heads).swapaxes(1, 2)
        new_values = split_heads(self.value_projection.forward(input_data), self.num_heads).swapaxes(1, 2)
        self.rewind_record = (self.get_decode_state(), new_keys, new_values, step_valid)

        before = self.key_cache.shape[2]
        keys = np.concatenate([self.key_cache, new_keys], axis=2)
        values = np.concatenate([self.value_cache, new_values], axis=2)
        valid_all = np.concatenate([self.valid_cache, step_valid], axis=1)
        lag = (before + np.arange(steps))[:, None] - np.arange(keys.shape[2])[None, :]
        in_window = (lag >= 0)[None] & (lag[None] < np.asarray(self.head_windows)[:, None, None])
        allowed = in_window[None] & valid_all[:, None, None, :]
        allowed = np.concatenate(
            [np.ones((batch, self.num_heads, steps, self.memory_tokens), dtype=bool), allowed], axis=-1
        )
        memory_shape = (batch,) + self.memory_keys.shape
        all_keys = np.concatenate([np.broadcast_to(self.memory_keys[None], memory_shape), keys], axis=2)
        all_values = np.concatenate([np.broadcast_to(self.memory_values[None], memory_shape), values], axis=2)
        query = split_heads(self.query_projection.forward(input_data), self.num_heads).swapaxes(1, 2)
        scores = np.einsum("bhkd,bhsd->bhks", query, all_keys) * self.scale
        weights = self.activation_function(scores, mask=allowed)
        attended = np.einsum("bhks,bhsd->bhkd", weights, all_values)
        self.keep_cache(keys, values, valid_all)
        return self.output_projection.forward(merge_heads(attended.swapaxes(1, 2)))

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps tokens of the latest decode_steps."""
        if num_steps == 0:
            return
        state, new_keys, new_values, step_valid = self.rewind_record
        kept = new_keys.shape[2] - num_steps
        self.keep_cache(
            np.concatenate([state["key_cache"], new_keys[:, :, :kept]], axis=2),
            np.concatenate([state["value_cache"], new_values[:, :, :kept]], axis=2),
            np.concatenate([state["valid_cache"], step_valid[:, :kept]], axis=1),
        )
        self.rewind_record = (state, new_keys[:, :, :kept], new_values[:, :, :kept], step_valid[:, :kept])

    def get_decode_state(self) -> dict:
        return {"key_cache": self.key_cache, "value_cache": self.value_cache, "valid_cache": self.valid_cache}

    def set_decode_state(self, state: dict) -> None:
        self.key_cache, self.value_cache, self.valid_cache = state["key_cache"], state["value_cache"], state["valid_cache"]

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
        batch, length, _ = input_data.shape
        valid = np.ones((batch, length), dtype=bool) if mask is None else mask > 0
        self.reset_state(batch)
        self.append(input_data, valid)
        return self.read_latest(input_data[:, -1])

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
        check_decoding_started(getattr(self, "key_cache", None))
        step_valid = np.broadcast_to(np.asarray(valid, dtype=bool), (input_t.shape[0],))[:, None]
        self.append(input_t[:, None], step_valid)
        return self.read_latest(input_t)
