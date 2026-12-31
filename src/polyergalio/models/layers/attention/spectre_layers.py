"""
SPECTRE mixing layer, https://arxiv.org/abs/2502.18394

Includes non-causal (bi-directional encoder) and causal (decoder) modules, together with optional persistnet memory AND
the paper's suggested wavelet refinement last step
"""

import copy
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.base_model import resolve_data_types
from polyergalio.models import fft_utilities
from polyergalio.models.layers.attention.attention_heads import (
    check_head_count,
    broadcast_valid,
    MODRELU_BIAS,
    HeadGate,
    HeadProjection,
    align_gate,
    merge_heads,
    split_heads,
)
from polyergalio.models.layers.basic_layers import Layer, PersistentMemory
from polyergalio.models.layers.attention.wavelet_layers import WaveletRefinementModule
from polyergalio.models.layers.attention.attention_utils import check_decoding_started, check_eval_mode
from polyergalio.models.validation import check_range, check_shape


# -------------    adjoints of the real FFT pair    ----------------
def rfft_adjoint(grad_freq: NDArray, sequence_length: int, axis: int = 1) -> NDArray:
    return (
        fft_utilities.ifft(grad_freq, n=sequence_length, axis=axis).real
        * sequence_length
    )


def irfft_adjoint(
    grad_time: NDArray,
    sequence_length: int,
    axis: int = 1,
) -> NDArray:
    out = fft_utilities.rfft(grad_time, n=sequence_length, axis=axis) / sequence_length
    interior = [slice(None)] * out.ndim
    interior[axis] = slice(1, -1 if sequence_length % 2 == 0 else None)
    out[tuple(interior)] *= 2

    return out


class PrefixFFTCache:
    """
    Batched, hidden_dim-wide Prefix-FFT cache shared by all heads of a
    SpectreDecoderAttention layer.

    Ring layout (per batch element), length `max_sequence = memory_tokens + window
    """

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        batch_size: int,
        memory_tokens: int = 0,
        data_type=np.float64,
        query_dimension: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        query_dimension : width of the pooled queries, hidden_dimension if None
        """
        float_type, complex_type = resolve_data_types(data_type)
        self.sequence_length = int(sequence_length)
        self.memory_tokens = int(memory_tokens)
        self.max_sequence = self.memory_tokens + self.sequence_length
        self.hidden_dimension = int(hidden_dimension)
        self.query_dimension = int(query_dimension or hidden_dimension)
        self.batch_size = int(batch_size)
        self.n_freq = self.max_sequence // 2 + 1

        # constructing sublayers and parameters
        # keep recast
        self.prefix_fft = np.zeros(
            (self.batch_size, self.n_freq, self.hidden_dimension), dtype=complex_type
        )
        # keep recast
        self.value_buffer = np.zeros(
            (self.batch_size, self.max_sequence, self.hidden_dimension),
            dtype=float_type,
        )
        # keep recast
        self.query_buffer = np.zeros(
            (self.batch_size, self.max_sequence, self.query_dimension),
            dtype=float_type,
        )
        self.mask_buffer = np.zeros((self.batch_size, self.max_sequence), dtype=bool)
        # keep recast
        self.sum_query = np.zeros(
            (self.batch_size, self.query_dimension), dtype=float_type
        )

        # absolute step counter for the *sliding* part alone. memory slots are written once (in prefill / set_memory)
        # and not counted
        self.position = 0
        # keep recast
        self.length = np.zeros(self.batch_size, dtype=float_type)
        # keep recast
        self.memory_values = np.zeros(
            (self.memory_tokens, self.hidden_dimension), dtype=float_type
        )
        # keep recast
        self.memory_query_sum = np.zeros(self.query_dimension, dtype=float_type)

        k = np.arange(self.n_freq)
        t = np.arange(self.max_sequence)
        # keep recast
        self._twiddle = np.exp(-2j * np.pi * np.outer(t, k) / self.max_sequence).astype(
            complex_type
        )

    def reset(self):
        """clear the sliding window, keeping the persistent memory set by set_memory"""
        self.prefix_fft.fill(0)
        self.value_buffer.fill(0)
        self.query_buffer.fill(0)
        self.mask_buffer.fill(False)
        self.sum_query.fill(0)
        self.position = 0
        self.length.fill(0)
        if self.memory_tokens:
            self.value_buffer[:, : self.memory_tokens] = self.memory_values[None]
            self.mask_buffer[:, : self.memory_tokens] = True
            self.sum_query[...] = self.memory_query_sum[None]
            self.prefix_fft[...] = fft_utilities.rfft(
                self.value_buffer, n=self.max_sequence, axis=1
            )

    def copy(self) -> "PrefixFFTCache":
        """A copy whose sliding window can change without touching this one; memory and twiddles are shared."""
        duplicate = copy.copy(self)
        for name in ("prefix_fft", "value_buffer", "query_buffer", "mask_buffer", "sum_query", "length"):
            setattr(duplicate, name, getattr(self, name).copy())
        return duplicate

    def set_memory(self, memory_values: np.ndarray, memory_queries: np.ndarray):
        """
        Seed the persistent memory slots, one value and one query row each, already passed through the
        layer's value and query projections -- the training forward projects memory the same way, so
        memory contributes projected values to the mix and its queries to the pooled descriptor.
        shared across the batch (since it's "injection in the sequence"
        *** potentially destructive as it clears the sliding window ***
        """
        if self.memory_tokens == 0:
            return
        expected = (self.memory_tokens, self.hidden_dimension), (self.memory_tokens, self.query_dimension)
        if (memory_values.shape, memory_queries.shape) != expected:
            raise ValueError(
                f"expected memory shapes {expected}, got {memory_values.shape} and {memory_queries.shape}"
            )
        self.memory_values = memory_values.copy()
        self.memory_query_sum = memory_queries.sum(axis=0)
        self.reset()

    def prefill(
        self, query: np.ndarray, value: np.ndarray, mask: Optional[np.ndarray] = None
    ):
        """
        One-shot cache initialisation

        query, value : (batch, seq, hidden_dim), already re-merged after heads.
        mask : (batch, seq) optional validity mask to identify.

        single RFFT seeds the full cache.
        """
        batch, length, hidden_dim = value.shape
        if hidden_dim != self.hidden_dimension:
            raise ValueError(
                f"expected hidden_dim={self.hidden_dimension}, got {hidden_dim}"
            )
        if length > self.sequence_length:
            raise ValueError(
                f"prompt length {length} exceeds window={self.sequence_length}"
            )
        if batch != self.batch_size:
            raise ValueError(f"cache batch_size={self.batch_size}, got {batch}")

        if mask is None:
            # keep recast
            mask = np.ones((batch, length), dtype=value.dtype)

        self.reset()

        query_valid = query * mask[..., None]
        value_valid = value * mask[..., None]

        start = self.memory_tokens
        self.value_buffer[:, start : start + length] = value_valid
        self.query_buffer[:, start : start + length] = query_valid
        self.mask_buffer[:, start : start + length] = mask.astype(bool)

        self.prefix_fft[...] = fft_utilities.rfft(
            self.value_buffer, n=self.max_sequence, axis=1
        )

        self.sum_query[...] = self.memory_query_sum[None] + query_valid.sum(axis=1)
        self.length[...] = mask.sum(axis=1)
        self.position = length

    # DECODE STEPS ------------------
    def decode_step(self, query_t: np.ndarray, value_t: np.ndarray, valid=True) -> int:
        """
        append one token to the sliding window

        query_t, value_t : (batch, hidden_dim), already re-merged after heads.
        valid : bool or (batch,) bool array, for padded/finished sequences

        returns the ring's positional `slot` the new token was written to, so callers can
        read the reconstructed row for the newest token
        """
        batch = value_t.shape[0]
        if batch != self.batch_size:
            raise ValueError(f"cache batch_size={self.batch_size}, got {batch}")

        valid = np.asarray(valid, dtype=bool)
        if valid.ndim == 0:
            valid = np.full(batch, bool(valid))

        t = self.position
        slot = self.memory_tokens + (t % self.sequence_length)

        query_t = np.where(valid[:, None], query_t, 0.0)
        value_t = np.where(valid[:, None], value_t, 0.0)

        if t >= self.sequence_length:
            old_slot = self.memory_tokens + (
                (t - self.sequence_length) % self.sequence_length
            )
            old_value = self.value_buffer[:, old_slot].copy()
            old_query = self.query_buffer[:, old_slot].copy()
            was_valid = self.mask_buffer[:, old_slot].copy()

            # evict using the same twiddle index
            self.prefix_fft -= (
                self._twiddle[old_slot, :][None, :, None] * old_value[:, None, :]
            )
            self.sum_query -= np.where(was_valid[:, None], old_query, 0.0)

        self.prefix_fft += self._twiddle[slot][None, :, None] * value_t[:, None, :]

        self.value_buffer[:, slot] = value_t
        self.query_buffer[:, slot] = query_t
        self.mask_buffer[:, slot] = valid
        self.sum_query += query_t

        self.position += 1
        self.length = np.minimum(self.length + valid, self.sequence_length)

        return slot

    # ------------------------------------------------------------------
    @property
    def live_length(self) -> int:
        return self.memory_tokens + int(min(self.position, self.sequence_length))

    def reconstruct(
        self, gate: np.ndarray, spectrum: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        gate : (batch, n_freq, hidden_dim) complex spectral gate, already
            broadcast/merged across heads (needs to be aligned before reconstruct)

        Returns the full ring-ordered reconstruction, shape (batch, max_sequence, hidden_dim).
        Slot ordering, not chronological ordering.
        see `read_slot` / `chronological_order` to extract a specific token or the whole window in seqence
        """
        spectrum = self.prefix_fft if spectrum is None else spectrum
        return fft_utilities.irfft(spectrum * gate, n=self.max_sequence, axis=1)

    def read_position(
        self, gate: np.ndarray, slot: int, spectrum: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        One position of the reconstruction, (batch, hidden_dim), without a full irfft: the gated
        spectrum phase-rotated to `slot` and summed over frequencies -- SPECTRE's positional phase,
        O(n_freq * hidden) per step. Equals reconstruct(gate)[:, slot].
        """
        weights = np.conj(self._twiddle[slot]) / self.max_sequence
        weights[1:] *= 2
        if self.max_sequence % 2 == 0:
            weights[-1] /= 2
        spectrum = self.prefix_fft if spectrum is None else spectrum
        return np.real(np.einsum("bkd,k->bd", spectrum * gate, weights))

    def chronological_spectrum(self) -> np.ndarray:
        """
        rfft of memory followed by the window in oldest-to-newest order. Once the ring has wrapped,
        a window rotated behind fixed memory slots is no longer a circular shift of the training
        layout, so reads switch to this -- O(max_sequence log max_sequence) per step, memory only.
        """
        ordered = self.value_buffer[:, self.get_chronological_order()]
        return fft_utilities.rfft(ordered, n=self.max_sequence, axis=1)

    def get_chronological_order(self) -> np.ndarray:
        """
        Index array that reorders the ring buffer's movible or sliding portion into
        chronological (oldest -> newest) order, given the current pointer position.
        Memory slots are already in a fixed order.
        """
        if self.position == 0:
            window_order = np.arange(self.sequence_length)
        else:
            newest_slot = (self.position - 1) % self.sequence_length
            window_order = (
                np.arange(self.sequence_length) + newest_slot + 1
            ) % self.sequence_length
        return np.concatenate(
            [np.arange(self.memory_tokens), self.memory_tokens + window_order]
        )


class SpectreAttention(Layer):
    """
    SPECTRE mixing layer, https://arxiv.org/abs/2502.18394

    Per-head parts live in their own layers: query_projection and value_projection are each head's
    independent W(q), W(v) (HeadProjection), and head_gate builds each head's spectral gate from its
    pooled queries (HeadGate). This layer owns what is shared across heads: the persistent memory,
    masking and pooling, the FFT mixing, and the optional WRM.
    """

    registry_name = "SPECTREAttention"
    preserves_shape = True
    causal = False
    cache_names = ("mask", "total_counts", "combined_length", "gate", "value_transform")

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        num_heads: int = 1,
        band_radius: int = 0,
        memory_tokens: int = 0,
        modrelu_bias: float = MODRELU_BIAS,
        use_wrm: bool = True,
        use_positional_phase: bool = True,
        gate_dimension: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        sequence_length : tokens per sample, the axis the FFT runs over
        hidden_dimension : channel width of the input
        num_heads : gates learned in parallel, each over its own slice of the channel axis. 1 recovers the single-head
            layer exactly.
        band_radius : radius r of the optional Toeplitz band update on the gate. 0 disables it. r > 0 adds 2r+1 complex
            taps per head.
        memory_tokens : size of an optional learned, persistent, never-evicted context bank, 0 disables it
        modrelu_bias : starting modReLU bias, learned per head and frequency
        use_wrm : refine the output with the Wavelet Refinement Module
        use_positional_phase : read each decoded token by the paper's phase-rotated frequency sum; False uses a full
            inverse FFT, with the same values. Unused outside decoding
        gate_dimension : width of each head's gate MLP hidden layer, head_dim if None
        """
        check_range("memory_tokens", memory_tokens, 0)
        head_dimension = check_head_count(hidden_dimension, num_heads)
        super().__init__()

        self.sequence_length = sequence_length
        self.hidden_dimension: int = hidden_dimension
        self.num_heads: int = num_heads
        self.head_dimension: int = head_dimension
        self.band_radius = band_radius
        self.memory_tokens: int = memory_tokens
        self.modrelu_bias: float = modrelu_bias
        self.use_wrm = use_wrm
        self.use_positional_phase: bool = use_positional_phase
        self.gate_dimension = gate_dimension

        # sequence axis is pinned: fft_length / num_frequencies
        self.declare_shapes(
            inputs=((self.sequence_length, self.hidden_dimension),),
            outputs=((self.sequence_length, self.hidden_dimension),),
        )

        if self.memory_tokens > 0:
            self.memory = PersistentMemory(
                memory_tokens=self.memory_tokens, hidden_dimension=self.hidden_dimension
            )

        self.fft_length = self.sequence_length + self.memory_tokens
        self.num_frequencies = self.fft_length // 2 + 1

        self.query_projection = HeadProjection(num_heads, self.head_dimension)
        self.value_projection = HeadProjection(num_heads, self.head_dimension)
        self.head_gate = HeadGate(
            num_heads=num_heads,
            head_dimension=self.head_dimension,
            num_frequencies=self.num_frequencies,
            gate_dimension=gate_dimension or self.head_dimension,
            modrelu_bias=modrelu_bias,
            band_radius=band_radius,
        )

        if use_wrm:
            self.wrm = WaveletRefinementModule(
                input_dimension=hidden_dimension,
                sequence_length=self.sequence_length,
            )

        names = ("query_projection", "value_projection", "head_gate")
        if memory_tokens:
            names += ("memory",)
        if use_wrm:
            names += ("wrm",)
        self.parameter_names = names
        self.zero_gradients()

    def forward(self, input_data: NDArray, mask: Optional[NDArray] = None):
        check_shape("input_data", input_data, (None, self.sequence_length, self.hidden_dimension))


        # keep recast
        mask = (
            mask
            if mask is not None
            else np.ones(input_data.shape[:2], dtype=input_data.dtype)
        )
        counts = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        mask_column = mask[..., None]

        combined = self.memory.prepend(input_data) if self.memory_tokens else input_data
        combined_length = combined.shape[1]

        query_all = self.query_projection.forward(combined)
        value_all = self.value_projection.forward(combined)

        memory_tokens = self.memory_tokens
        query_forward = query_all[:, memory_tokens:]
        value_masked = value_all.copy()
        value_masked[:, memory_tokens:] *= mask_column

        total_counts = counts + memory_tokens
        seq_sum = (query_forward * mask_column).sum(axis=1) + query_all[
            :, :memory_tokens
        ].sum(axis=1)

        gate = self.head_gate.forward(seq_sum / total_counts)

        value_transform = fft_utilities.rfft(value_masked, n=combined_length, axis=1)
        values_gated = split_heads(value_transform, self.num_heads) * align_gate(gate)
        output_all = fft_utilities.irfft(
            merge_heads(values_gated), n=combined_length, axis=1
        )
        output = output_all[:, memory_tokens:]

        if self.training:
            self.mask, self.total_counts, self.combined_length = (
                mask,
                total_counts,
                combined_length,
            )
            self.gate, self.value_transform = gate, value_transform

        # post-forward
        if self.use_wrm:
            descriptor = self.head_gate.descriptor
            output = self.wrm.forward(output, descriptor)

        return output

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        mask_column = self.mask[..., None]
        memory_tokens = self.memory_tokens
        descriptor_gradient = None
        if self.use_wrm:
            incoming_gradient, descriptor_gradient = self.wrm.backward(
                incoming_gradient
            )

        # memory positions produce no output, so their slots receive no gradient
        full_gradient = np.zeros(
            (incoming_gradient.shape[0], self.combined_length, self.hidden_dimension),
            dtype=incoming_gradient.dtype,
        )
        full_gradient[:, memory_tokens:] = incoming_gradient

        gated_gradient = split_heads(
            irfft_adjoint(full_gradient, self.combined_length, axis=1), self.num_heads
        )
        value_heads = split_heads(self.value_transform, self.num_heads)
        transform_gradient = merge_heads(
            gated_gradient * np.conj(align_gate(self.gate))
        )
        gate_gradient = np.transpose(
            np.sum(gated_gradient * np.conj(value_heads), axis=-1), (0, 2, 1)
        )

        pooled_gradient = self.head_gate.backward(gate_gradient, descriptor_gradient)

        per_token = pooled_gradient[:, None, :] / self.total_counts[..., None]
        query_gradient = np.broadcast_to(per_token, full_gradient.shape).copy()
        query_gradient[:, memory_tokens:] *= mask_column

        value_gradient = rfft_adjoint(transform_gradient, self.combined_length, axis=1)
        value_gradient[:, memory_tokens:] *= mask_column

        input_gradient = self.query_projection.backward(query_gradient) + (
            self.value_projection.backward(value_gradient)
        )
        if memory_tokens:
            input_gradient = self.memory.split_gradient(input_gradient)
        return input_gradient.real

    def __str__(self):
        band = f", band radius {self.band_radius}" if self.band_radius else ""
        memory = f", {self.memory_tokens} memory slots" if self.memory_tokens else ""
        return (
            f"SPECTRE mixer, sequence {self.sequence_length}, "
            f"hidden {self.hidden_dimension}, {self.num_heads} heads{band}{memory}"
        )

    def __repr__(self):
        return self.__str__()


# =============================== the causal Decoder version =============================
class SpectreDecoderAttention(SpectreAttention):
    """
    Causal, autoregressive companion to `SpectreAttention`.

    Training and decoding compute the same function.
    Sequence position p reads only values at positions <= p
    p is filtered by a gate built from the pooled query of its chunk's first token and everything before it

        anchor(p) = (p // chunk_size) * chunk_size
        gate(p) = gate from mean query over memory + tokens <= anchor(p)
        y_p = sum_{j <= p} h_anchor(p)[p - j] v_j,  h = irfft(gate)

    chunk_size=1 refreshes the gate at every token -- exact per-prefix gating at a very high cost.

    Increasing the chunk size scales rapidly.

    Each chunk's gate lags its tokens by up to chunk_size - 1

    Usage
    -----
        # train decoder layer
        layer = SpectreDecoderAttention(sequence_length=..., hidden_dimension=..., num_heads=..., chunk_size=...)
        out = layer.forward(batch_x, mask=batch_mask)
        layer.backward(delta_out)

        # then for decoding generation --
        last_hidden = layer.prefill(prompt_embeddings, mask=prompt_mask)
        for _ in range(n_new_tokens):
            last_hidden = layer.decode_step(next_token_embedding) <----


    use_wrm is not supported: the Wavelet Refinement Module needs the whole window at once, but
    decoding produces one token at a time. It's kept here to match the main Spectre API sig
    """

    registry_name = "SPECTREDecoderAttention"
    causal = True
    cache_names = (
        "mask",
        "combined_length",
        "value_transform",
        "anchors",
        "chunk_counts",
        "filter_transforms",
        "rewind_record",
    )

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        num_heads: int = 1,
        band_radius: int = 0,
        memory_tokens: int = 0,
        modrelu_bias: float = MODRELU_BIAS,
        use_wrm: bool = False,
        use_positional_phase: bool = True,
        gate_dimension: Optional[int] = None,
        chunk_size: int = 1,
    ):
        """
        Parameters
        ----------
        sequence_length : tokens per sample, the axis the FFT runs over
        hidden_dimension : channel width of the input
        num_heads : gates learned in parallel, each over its own slice of the channel axis. 1 recovers the single-head
            layer exactly.
        band_radius : radius r of the optional Toeplitz band update on the gate. 0 disables it. r > 0 adds 2r+1 complex
            taps per head.
        memory_tokens : size of an optional learned, persistent, never-evicted context bank, 0 disables it
        modrelu_bias : starting modReLU bias, learned per head and frequency
        use_wrm : must be False; the refinement needs the whole window at once, see the class docstring
        use_positional_phase : read each decoded token by the paper's phase-rotated frequency sum; False uses a full
            inverse FFT, with the same values. Unused outside decoding
        gate_dimension : width of each head's gate MLP hidden layer, head_dim if None
        chunk_size : tokens that share one gate, see the class docstring. 1 is exact per-token gating
        """
        assert not use_wrm, "SpectreDecoderAttention does not support use_wrm"
        check_range("chunk_size", chunk_size, 1, sequence_length)
        super().__init__(
            sequence_length=sequence_length,
            hidden_dimension=hidden_dimension,
            num_heads=num_heads,
            band_radius=band_radius,
            memory_tokens=memory_tokens,
            modrelu_bias=modrelu_bias,
            use_wrm=use_wrm,
            use_positional_phase=use_positional_phase,
            gate_dimension=gate_dimension,
        )
        self.chunk_size = chunk_size
        self.cache: Optional[PrefixFFTCache] = None
        self.chunk_gate: Optional[NDArray] = None

    @property
    def query_dimension(self) -> int:
        """Width of a token's query."""
        return self.hidden_dimension

    # ------------- causal training forward / backward
    def forward(
        self,
        input_data: NDArray,
        mask: Optional[NDArray] = None,
    ) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence_length, hidden_dim)
        mask : (batch, sequence_length), 1 for a real token and 0 for padding

        Returns
        -------
        (batch, sequence_length, hidden_dim), each position mixing only itself and earlier positions
        """
        check_shape("input_data", input_data, (None, self.sequence_length, self.hidden_dimension))
        batch, length, _ = input_data.shape
        memory_tokens = self.memory_tokens

        # keep recast
        mask = (
            mask
            if mask is not None
            else np.ones((batch, length), dtype=input_data.dtype)
        )
        mask_column = mask[..., None]

        combined = self.memory.prepend(input_data) if memory_tokens else input_data
        combined_length = combined.shape[1]

        query_all = self.query_projection.forward(combined)
        values = self.value_projection.forward(combined)
        values[:, memory_tokens:] *= mask_column

        anchors = np.arange(0, length, self.chunk_size)
        prefix_queries = np.cumsum(query_all[:, memory_tokens:] * mask_column, axis=1)[
            :, anchors
        ]
        prefix_counts = np.cumsum(mask, axis=1)[:, anchors]
        chunk_counts = (np.maximum(prefix_counts, 1.0) + memory_tokens)[..., None]
        memory_query_sum = query_all[:, :memory_tokens].sum(axis=1, keepdims=True)
        pooled = (prefix_queries + memory_query_sum) / chunk_counts

        num_chunks = anchors.size
        gate = self.head_gate.forward(
            pooled.reshape(batch * num_chunks, self.query_dimension)
        )

        padded_length = 2 * combined_length
        value_transform = fft_utilities.rfft(values, n=padded_length, axis=1)
        value_heads = split_heads(value_transform, self.num_heads)
        chunk_gates = gate.reshape(
            batch, num_chunks, self.num_heads, self.num_frequencies
        )
        filters = fft_utilities.irfft(chunk_gates, n=combined_length, axis=-1)
        filter_transforms = fft_utilities.rfft(filters, n=padded_length, axis=-1)
        output = np.zeros_like(input_data)
        mixed = np.empty_like(value_heads)
        for chunk, anchor in enumerate(anchors):
            rows = slice(anchor, min(anchor + self.chunk_size, length))
            np.multiply(value_heads, align_gate(filter_transforms[:, chunk]), out=mixed)
            convolved = fft_utilities.irfft(merge_heads(mixed), n=padded_length, axis=1)
            output[:, rows] = convolved[
                :, memory_tokens + rows.start : memory_tokens + rows.stop
            ]

        if self.training:
            self.mask, self.combined_length, self.value_transform = (
                mask,
                combined_length,
                value_transform,
            )
            self.anchors, self.chunk_counts, self.filter_transforms = (
                anchors,
                chunk_counts,
                filter_transforms,
            )
        return output

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        batch, length, _ = incoming_gradient.shape
        memory_tokens = self.memory_tokens
        padded_length = 2 * self.combined_length
        mask_column = self.mask[..., None]
        value_heads = split_heads(self.value_transform, self.num_heads)

        value_transform_gradient = np.zeros_like(self.value_transform)
        # keep recast
        gate_gradient = np.zeros(
            (batch, self.anchors.size, self.num_heads, self.num_frequencies),
            dtype=self.value_transform.dtype,
        )
        # keep recast
        convolved_gradient = np.zeros(
            (batch, padded_length, self.hidden_dimension), dtype=incoming_gradient.dtype
        )
        product = np.empty_like(value_heads)
        for chunk, anchor in enumerate(self.anchors):
            rows = slice(anchor, min(anchor + self.chunk_size, length))
            written = slice(memory_tokens + rows.start, memory_tokens + rows.stop)
            convolved_gradient[:, written] = incoming_gradient[:, rows]
            mixed_gradient = split_heads(
                irfft_adjoint(convolved_gradient, padded_length, axis=1), self.num_heads
            )
            convolved_gradient[:, written] = 0.0

            np.multiply(
                mixed_gradient,
                np.conj(align_gate(self.filter_transforms[:, chunk])),
                out=product,
            )
            value_transform_gradient += merge_heads(product)
            np.conjugate(mixed_gradient, out=product)
            product *= value_heads
            filter_transform_gradient = np.conj(product.sum(axis=-1))
            filter_gradient = rfft_adjoint(
                filter_transform_gradient, padded_length, axis=1
            )[:, : self.combined_length]
            gate_gradient[:, chunk] = np.transpose(
                irfft_adjoint(filter_gradient, self.combined_length, axis=1), (0, 2, 1)
            )

        pooled_gradient = self.head_gate.backward(
            gate_gradient.reshape(-1, self.num_heads, self.num_frequencies)
        ).reshape(batch, self.anchors.size, self.query_dimension)
        per_anchor = pooled_gradient / self.chunk_counts
        reaching = np.cumsum(per_anchor[:, ::-1], axis=1)[:, ::-1]
        first_chunk = -(-np.arange(length) // self.chunk_size)
        covered = first_chunk < self.anchors.size
        # keep recast
        token_query_gradient = np.zeros(
            (batch, length, self.query_dimension), dtype=incoming_gradient.dtype
        )
        token_query_gradient[:, covered] = reaching[:, first_chunk[covered]]
        token_query_gradient *= mask_column

        value_gradient = rfft_adjoint(value_transform_gradient, padded_length, axis=1)[
            :, : self.combined_length
        ]
        value_gradient[:, memory_tokens:] *= mask_column
        query_gradient = np.concatenate(
            [
                np.broadcast_to(
                    reaching[:, :1], (batch, memory_tokens, self.query_dimension)
                ),
                token_query_gradient,
            ],
            axis=1,
        )

        input_gradient = self.query_projection.backward(
            query_gradient
        ) + self.value_projection.backward(value_gradient)
        if memory_tokens:
            input_gradient = self.memory.split_gradient(input_gradient)
        return input_gradient

    # ------------- decoding
    def project_tokens(self, tokens: NDArray) -> tuple[NDArray, NDArray]:
        """Queries and values of (..., hidden_dim) tokens, leaving the training caches alone."""
        return self.query_projection.project(tokens), self.value_projection.project(tokens)

    def reset_state(self, batch_size: int) -> None:
        """Start an empty Prefix-FFT cache for batch_size sequences, holding the projected memory (if any)."""
        self.cache = PrefixFFTCache(
            sequence_length=self.sequence_length,
            hidden_dimension=self.hidden_dimension,
            batch_size=batch_size,
            memory_tokens=self.memory_tokens,
            data_type=self.value_projection.weights.dtype,
            query_dimension=self.query_dimension,
        )
        self.chunk_gate = None
        if self.memory_tokens:
            memory_queries, memory_values = self.project_tokens(self.memory.get_memory())
            self.cache.set_memory(memory_values, memory_queries)

    def gate_from_pooled_sum(
        self, query_sum: NDArray, total_counts: NDArray
    ) -> NDArray:
        """
        query_sum, total_counts : (batch, query_dimension), (batch, 1)

        Returns
        -------
        (batch, num_frequencies, hidden_dim) activated gate, each head's gate repeated over its channels
        """
        gate = self.head_gate.forward(query_sum / total_counts)
        batch = gate.shape[0]
        return merge_heads(
            np.broadcast_to(
                align_gate(gate),
                (batch, self.num_frequencies, self.num_heads, self.head_dimension),
            )
        )

    def read_slot(self, gate_full: NDArray, slot: int) -> NDArray:
        """
        the live token's output: the paper's phase-rotated frequency sum when use_positional_phase,
        otherwise a full-window irfft indexed at slot. Both give the same values.
        """
        spectrum = None
        if self.memory_tokens and self.cache.position > self.sequence_length:
            spectrum = self.cache.chronological_spectrum()
            slot = self.cache.max_sequence - 1
        if self.use_positional_phase:
            return self.cache.read_position(gate_full, slot, spectrum)
        return self.cache.reconstruct(gate_full, spectrum)[:, slot, :]

    def prefill(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Process a prompt, populate the Prefix-FFT cache, and return the last prompt token's output.

        input_data : (batch, L, hidden_dim), L <= sequence_length
        mask : (batch, L) optional
        """
        check_eval_mode(self)
        check_shape("input_data", input_data, (None, None, self.hidden_dimension))
        batch, length, hidden_dim = input_data.shape

        self.reset_state(batch)
        # keep recast
        mask = (
            mask
            if mask is not None
            else np.ones((batch, length), dtype=input_data.dtype)
        )

        query_all, value_all = self.project_tokens(input_data)
        self.cache.prefill(query_all, value_all, mask=mask)

        anchor = ((length - 1) // self.chunk_size) * self.chunk_size
        query_sum = self.cache.memory_query_sum[None] + (
            query_all[:, : anchor + 1] * mask[:, : anchor + 1, None]
        ).sum(axis=1)
        total_counts = (
            np.maximum(mask[:, : anchor + 1].sum(axis=1, keepdims=True), 1.0)
            + self.memory_tokens
        )
        self.chunk_gate = self.gate_from_pooled_sum(query_sum, total_counts)

        last_slot = self.memory_tokens + ((length - 1) % self.sequence_length)
        return self.read_slot(self.chunk_gate, last_slot)

    def decode_step(self, input_t: NDArray, valid=True) -> NDArray:
        """
        Append one new token and return its output. The gate is rebuilt from the cache's pooled query
        when the token starts a chunk, and reused otherwise.

        input_t : (batch, hidden_dim) raw embedding for the position
        valid : bool or (batch,) bools: False marks a padding step for finished sequences; it still
            advances the cache but writes a zero token and does not affect the pooled query.
        """
        check_eval_mode(self)
        check_decoding_started(self.cache)
        check_shape("input_t", input_t, (None, self.hidden_dimension))

        position = self.cache.position
        query_t, value_t = self.project_tokens(input_t)
        slot = self.cache.decode_step(query_t, value_t, valid=valid)

        if self.chunk_gate is None or position % self.chunk_size == 0:
            total_counts = (
                np.maximum(self.cache.length[:, None], 1.0) + self.memory_tokens
            )
            self.chunk_gate = self.gate_from_pooled_sum(
                self.cache.sum_query, total_counts
            )
        return self.read_slot(self.chunk_gate, slot)

    def decode_steps(self, input_data: NDArray, valid=True) -> NDArray:
        """
        One decode_step per token: the Prefix-FFT cache changes in place, so there is no multi-token path.

        Parameters
        ----------
        input_data : (batch, steps, hidden_dimension) new tokens, oldest first
        valid : bool, (batch,) or (batch, steps) bools; False marks a padding step that later tokens cannot read

        Returns
        -------
        (batch, steps, hidden_dimension), each step reading everything before it and itself
        """
        batch, steps, _ = input_data.shape
        step_valid = broadcast_valid(valid, batch, steps)
        self.rewind_record = (self.get_decode_state(), input_data, step_valid)
        return np.stack([self.decode_step(input_data[:, t], valid=step_valid[:, t]) for t in range(steps)], axis=1)

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps tokens of the latest decode_steps: restore the cache before it, replay the rest."""
        if num_steps == 0:
            return
        state, input_data, step_valid = self.rewind_record
        kept = input_data.shape[1] - num_steps
        self.set_decode_state(state)
        for t in range(kept):
            self.decode_step(input_data[:, t], valid=step_valid[:, t])
        self.rewind_record = (state, input_data[:, :kept], step_valid[:, :kept])

    def get_decode_state(self) -> dict:
        return {"cache": None if self.cache is None else self.cache.copy(), "chunk_gate": self.chunk_gate}

    def set_decode_state(self, state: dict) -> None:
        self.cache = None if state["cache"] is None else state["cache"].copy()
        self.chunk_gate = state["chunk_gate"]

    def decode_error(
        self, input_data: NDArray, mask: Optional[NDArray] = None
    ) -> float:
        """
        Largest difference between the training forward and cached stepping over the same sequence.

        The decode cache and the training mode are left as they were.

        Parameters
        ----------
        input_data : (batch, sequence_length, hidden_dim)
        mask : (batch, sequence_length), 1 for a real token and 0 for padding; padded positions are not compared

        Returns
        -------
        maximum absolute difference over the real positions, 0.0 if there are none
        """
        batch, length, _ = input_data.shape
        valid = (
            np.ones((batch, length), dtype=bool)
            if mask is None
            else np.asarray(mask).astype(bool)
        )
        if not valid.any():
            return 0.0

        saved = self.cache, self.chunk_gate
        was_training = self.training
        self.eval()
        try:
            full = self.forward(input_data, mask=mask)
            self.reset_state(batch)
            stepped = np.stack(
                [
                    self.decode_step(input_data[:, t], valid=valid[:, t])
                    for t in range(length)
                ],
                axis=1,
            )
        finally:
            self.cache, self.chunk_gate = saved
            self.train(was_training)
        return float(np.abs(stepped - full)[valid].max())


def summary_readout(
    num_summaries: int, num_heads: int, sequence_length: int
) -> NDArray:
    """
    Returns
    -------
    (num_summaries, num_heads, sequence_length) readout in which summary k averages the k-th of num_summaries
    consecutive blocks of positions; one summary averages them all
    """
    readout = np.zeros((num_summaries, num_heads, sequence_length))
    for summary, block in enumerate(
        np.array_split(np.arange(sequence_length), num_summaries)
    ):
        readout[summary][:, block] = sequence_length / len(block)
    return readout


class SpectrePooledAttention(SpectreAttention):
    """
    SPECTRE mixing that returns num_summaries summaries of the sequence instead of a mixed sequence.

    Mixing is y_h = irfft(gate_h * rfft(v_h)) along the sequence, and each summary is a masked weighted mean of y
        over the real positions:

        out[b, k, h] = sum mask[b, t] * readout[k, h, t] * y[b, t, h] / n_b

    All summaries share one gate and one set of values; only the readout differs. The mean is taken through the
    adjoint of the convolution.

    Input shape: (batch, sequence_length, hidden_dimension)
    Output shape: (batch, num_summaries, hidden_dimension)
    """

    registry_name = "SPECTREPooledAttention"
    preserves_shape = False
    consumes_mask = True
    cache_names = (
        "mask",
        "counts",
        "total_counts",
        "combined_length",
        "gate",
        "pool_spectrum",
        "value_masked",
    )

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        num_heads: int = 1,
        band_radius: int = 0,
        memory_tokens: int = 0,
        modrelu_bias: float = MODRELU_BIAS,
        gate_dimension: Optional[int] = None,
        num_latent_projections: int = 1,
    ):
        """
        Parameters
        ----------
        sequence_length : maximum of tokens per sample, the axis the FFT runs across
        hidden_dimension : trailing dimension of the input
        num_heads : gates learned in parallel, each over its own slice of the channel axis
        band_radius : radius of the optional Toeplitz band update on the gate, 0 disables it
        memory_tokens : size of an optional learned, persistent context bank, 0 disables it
        modrelu_bias : starting modReLU bias, learned per head and frequency
        gate_dimension : width of each head's gate hidden layer, head_dim if None
        num_latent_projections : number of mixed sequence, between 1 and sequence_length; each starts as the mean of
            its own block of positions
        """
        check_range("num_latent_projections", num_latent_projections, 1, sequence_length)
        super().__init__(
            sequence_length=sequence_length,
            hidden_dimension=hidden_dimension,
            num_heads=num_heads,
            band_radius=band_radius,
            memory_tokens=memory_tokens,
            modrelu_bias=modrelu_bias,
            use_wrm=False,
            use_positional_phase=False,
            gate_dimension=gate_dimension,
        )
        self.num_latent_projections = num_latent_projections
        self.declare_shapes(
            inputs=((sequence_length, hidden_dimension),),
            outputs=((num_latent_projections, hidden_dimension),),
        )
        self.readout = summary_readout(
            num_latent_projections, num_heads, sequence_length
        )
        self.parameter_names += ("readout",)
        self.zero_gradients()

    def forward(
        self,
        input_data: NDArray,
        mask: Optional[NDArray] = None,
    ) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence_length, hidden_dimension)
        mask : (batch, sequence_length), 1 for a real token and 0 for padding; padded tokens contribute nothing

        Returns
        -------
        (batch, num_latent_projections, hidden_dimension)
        """
        check_shape("input_data", input_data, (None, self.sequence_length, self.hidden_dimension))

        memory_tokens = self.memory_tokens
        # keep recast
        mask = (mask if mask is not None else np.ones(input_data.shape[:2])).astype(
            input_data.dtype, copy=False
        )
        counts = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        mask_column = mask[..., None]

        combined = self.memory.prepend(input_data) if memory_tokens else input_data
        combined_length = combined.shape[1]

        query_all = self.query_projection.forward(combined)
        value_all = self.value_projection.forward(combined)

        value_masked = value_all.copy()
        value_masked[:, memory_tokens:] *= mask_column

        total_counts = counts + memory_tokens
        seq_sum = (query_all[:, memory_tokens:] * mask_column).sum(axis=1) + query_all[
            :, :memory_tokens
        ].sum(axis=1)
        gate = self.head_gate.forward(seq_sum / total_counts)

        pool_spectrum = irfft_adjoint(
            self.readout_weights(mask, counts, combined_length), combined_length, axis=1
        )
        spectrum = np.conj(align_gate(gate)) * pool_spectrum
        position_weights = rfft_adjoint(spectrum, combined_length, axis=1)

        values = split_heads(value_masked, self.num_heads)
        pooled = (
            position_weights.transpose(0, 2, 3, 1) @ values.transpose(0, 2, 1, 3)
        ).transpose(0, 2, 1, 3)

        if self.training:
            self.mask, self.counts, self.total_counts, self.combined_length = (
                mask,
                counts,
                total_counts,
                combined_length,
            )
            self.gate, self.pool_spectrum, self.value_masked = (
                gate,
                pool_spectrum,
                value_masked,
            )

        return merge_heads(pooled)

    def readout_weights(
        self, mask: NDArray, counts: NDArray, combined_length: int
    ) -> NDArray:
        """
        (batch, combined_length, heads, latent_projections) readout over the combined sequence, zero on memory slots
        and padding
        """
        weights = np.zeros(
            (
                mask.shape[0],
                combined_length,
                self.num_heads,
                self.num_latent_projections,
            ),
            dtype=mask.dtype,
        )
        masked = mask[:, :, None, None] * self.readout.transpose(2, 1, 0)[None]
        weights[:, self.memory_tokens :] = masked / counts[:, :, None, None]
        return weights

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        """
        Parameters
        ----------
        incoming_gradient : (batch, num_latent_projections, hidden_dimension)

        Returns
        -------
        (batch, sequence_length, hidden_dimension)
        """
        memory_tokens = self.memory_tokens
        mask_column = self.mask[..., None]

        pooled_gradient = split_heads(incoming_gradient, self.num_heads)

        spectrum = np.conj(align_gate(self.gate)) * self.pool_spectrum
        position_weights = rfft_adjoint(spectrum, self.combined_length, axis=1)
        values = split_heads(self.value_masked, self.num_heads)

        gradient_heads = pooled_gradient.transpose(0, 2, 1, 3)
        value_gradient = np.empty_like(values)
        np.matmul(
            position_weights.transpose(0, 2, 1, 3),
            gradient_heads,
            out=value_gradient.transpose(0, 2, 1, 3),
        )
        value_gradient[:, memory_tokens:] *= mask_column[..., None]
        # (batch, seq, head, combined)
        scalar_gradient = (
            values.transpose(0, 2, 1, 3) @ gradient_heads.swapaxes(-1, -2)
        ).transpose(0, 2, 1, 3)
        scalar_spectrum = fft_utilities.rfft(
            scalar_gradient, n=self.combined_length, axis=1
        )

        gate_gradient = np.transpose(
            (self.pool_spectrum * np.conj(scalar_spectrum)).sum(axis=-1), (0, 2, 1)
        )
        pooled_query_gradient = self.head_gate.backward(gate_gradient, None)

        response = fft_utilities.irfft(
            align_gate(self.gate) * scalar_spectrum, n=self.combined_length, axis=1
        )
        readout_signal = (
            response[:, memory_tokens:]
            * self.mask[..., None, None]
            / self.counts[..., None, None]
        )

        self.accumulate_gradient("readout", readout_signal.sum(axis=0).transpose(2, 1, 0))

        per_token = pooled_query_gradient[:, None, :] / self.total_counts[..., None]
        query_gradient = np.broadcast_to(
            per_token,
            (*self.mask.shape[:1], self.combined_length, self.hidden_dimension),
        ).copy()
        query_gradient[:, memory_tokens:] *= mask_column

        input_gradient = self.query_projection.backward(
            query_gradient
        ) + self.value_projection.backward(merge_heads(value_gradient))
        if memory_tokens:
            input_gradient = self.memory.split_gradient(input_gradient)
        return input_gradient.real

    def __str__(self):
        band = f", band radius {self.band_radius}" if self.band_radius else ""
        memory = f", {self.memory_tokens} memory slots" if self.memory_tokens else ""
        summaries = (
            f", {self.num_latent_projections} summaries"
            if self.num_latent_projections > 1
            else ""
        )
        return (
            f"SPECTRE pooled mixer, sequence {self.sequence_length}, "
            f"hidden {self.hidden_dimension}, {self.num_heads} heads{band}{memory}{summaries}"
        )
