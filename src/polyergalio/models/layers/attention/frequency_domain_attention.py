"""
Frequency Domain Attention (FDA): Spectral mixing on one common frequency grid.

This proposed attention mechanism:
- measures frequency in cycles per base sample (fft_utilities' `common grid` spacing; the base samples per position)
- Defines each head's gate on fixed frequency bands, interpolated onto whatever bins a layer uses, so gates of
  layers with different lengths, memory, or spacing are the same function of "PHYSICAL" frequency
- zero-pads to at least 2N - 1 (N = memory + sequence), so the mixing is a linear convolution with no wraparound.

Local structure, which the smooth band gate cannot hold, comes from MultiscaleWaveletRefinement: learned taps on
undecimated Haar details at several scales, causal in the decoder. The per-head projections, pooled-query gate MLP
(HeadGate, its "frequencies" being the bands) and persistent memory are drawn from SPECTRE
"""

from typing import Optional, Sequence, Union

import numpy as np
from numpy.typing import NDArray

from polyergalio.models import fft_utilities
from polyergalio.models.layers.attention.attention_constants import LOWEST_FREQUENCY, BandSpacing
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
from polyergalio.models.layers.attention.spectre_layers import irfft_adjoint, rfft_adjoint
from polyergalio.models.layers.attention.wavelet_layers import MultiscaleWaveletRefinement
from polyergalio.models.layers.attention.attention_utils import check_decoding_started, check_eval_mode
from polyergalio.models.validation import check_divides, check_range, check_shape


def linear_band_centers(num_bands: int, lowest_frequency: float) -> NDArray:
    """Evenly spaced centres; lowest_frequency is unused."""
    return np.linspace(0.0, 0.5, num_bands)


def log_band_centers(num_bands: int, lowest_frequency: float) -> NDArray:
    """0, then geometric from lowest_frequency."""
    return np.concatenate([[0.0], np.geomspace(lowest_frequency, 0.5, num_bands - 1)])


BAND_CENTERS_DISPATCHER = {
    BandSpacing.LINEAR: linear_band_centers,
    BandSpacing.LOG: log_band_centers,
}


def band_centers(
    num_bands: int, spacing: BandSpacing | str = BandSpacing.LINEAR, lowest_frequency: float = LOWEST_FREQUENCY
) -> NDArray:
    """
    Band centres in cycles per base sample, from 0 to the base Nyquist (2/n+1 or 0.5)

    Parameters
    ----------
    spacing: "log" (0, then geometric from lowest_frequency) or "linear" - linear seems to produce better results from
        initial testing
    lowest_frequency: first non-zero centre for log spacing
    """
    check_range("num_bands", num_bands, 2)
    return BAND_CENTERS_DISPATCHER[BandSpacing(spacing)](num_bands, lowest_frequency)


def band_basis(frequencies: NDArray, centers: NDArray) -> NDArray:
    """(bins, bands) piecewise-linear interpolation weights; every row sums to one"""
    identity = np.eye(centers.size)
    return np.stack(
        [
            np.interp(frequencies, centers, identity[band])
            for band in range(centers.size)
        ],
        axis=-1,
    )


def decode_by_steps(layer: Layer, input_data: NDArray, valid=True) -> NDArray:
    """
    decode_steps for a decoder without a multi-token path: one decode_step per token, keeping the state after each
    in layer.step_states so rewind can return to any of them.
    """
    batch, steps, _ = input_data.shape
    step_valid = broadcast_valid(valid, batch, steps)
    layer.step_states = [layer.get_decode_state()]
    outputs = []
    for t in range(steps):
        outputs.append(layer.decode_step(input_data[:, t], valid=step_valid[:, t]))
        layer.step_states.append(layer.get_decode_state())
    return np.stack(outputs, axis=1)


class FDAEncoder(Layer):
    """
    Bidirectional Frequency Domain Attention.

        q, v = HeadProjection([memory; x])               per-head W(q), W(v)
        g_h = HeadGate(masked mean of q)                 (heads, bands) complex, modReLU'd
        G_h(f) = sum_b basis_b(f) g_hb                   on the layer's bins, cycles per base sample
        y_h = irfft(G_h * rfft(v_h, n), n)[:N]           n >= 2N - 1: linear convolution
        optional multiscale wavelet refinement of y, gated by the pooled-query descriptor

    Starts at the identity: HeadGate puts every band at 1 + 0j, the basis rows sum to one, and the refinement's taps
    start at zero.

    Input shape: (batch, sequence_length, hidden_dimension)
    Output shape: (batch, sequence_length, hidden_dimension)
    """

    preserves_shape = True
    causal = False
    cache_names = ("mask", "total_counts", "gate", "value_transform")

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        num_heads: int = 1,
        num_bands: int = 32,
        band_spacing: BandSpacing | str = BandSpacing.LINEAR,
        lowest_frequency: float = LOWEST_FREQUENCY,
        spacing: int = 1,
        memory_tokens: int = 0,
        modrelu_bias: float = MODRELU_BIAS,
        use_wrm: bool = True,
        wavelet_levels: int = 4,
        wavelet_taps: int = 3,
        gate_dimension: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        sequence_length : positions per sample
        hidden_dimension : channel width, divisible by num_heads
        num_heads : gates learned in parallel, each over its own slice of the channels
        num_bands : gate values per head, at band_centers(num_bands, band_spacing, lowest_frequency)
        band_spacing : "log" or "linear" band centres
        lowest_frequency : first non-zero log band centre, cycles per base sample
        spacing : base samples per position, e.g. the patch size upstream; 1 for raw positions
        memory_tokens : learned persistent tokens ahead of the sequence, 0 disables them
        modrelu_bias : starting modReLU bias, learned per head and band
        use_wrm : refine the output with MultiscaleWaveletRefinement
        wavelet_levels : refinement scales, 2 * spacing up to 2^wavelet_levels * spacing base samples
        wavelet_taps : learned taps per side of each refinement scale
        gate_dimension : width of each head's gate hidden layer, head_dim if None
        """
        head_dimension = check_head_count(hidden_dimension, num_heads)
        check_range("memory_tokens", memory_tokens, 0)
        check_range("spacing", spacing, 1)
        super().__init__()
        self.sequence_length = sequence_length
        self.hidden_dimension = hidden_dimension
        self.num_heads = num_heads
        self.head_dimension = head_dimension
        self.num_bands = num_bands
        self.band_spacing = BandSpacing(band_spacing)
        self.lowest_frequency = lowest_frequency
        self.spacing = spacing
        self.memory_tokens = memory_tokens
        self.modrelu_bias = modrelu_bias
        self.use_wrm = use_wrm
        self.wavelet_levels = wavelet_levels
        self.wavelet_taps = wavelet_taps
        self.gate_dimension = gate_dimension
        self.declare_shapes(
            inputs=((sequence_length, hidden_dimension),),
            outputs=((sequence_length, hidden_dimension),),
        )

        self.combined_length = sequence_length + memory_tokens
        self.fft_length = fft_utilities.fast_length(2 * self.combined_length - 1)
        self.base_length = self.fft_length * spacing
        self.num_frequencies = self.fft_length // 2 + 1
        self.frequencies = fft_utilities.frequencies(self.base_length)[
            : self.num_frequencies
        ]
        self.band_centers = band_centers(num_bands, band_spacing, lowest_frequency)
        self.basis = band_basis(self.frequencies, self.band_centers)

        self.query_projection = HeadProjection(num_heads, self.head_dimension)
        self.value_projection = HeadProjection(num_heads, self.head_dimension)
        self.head_gate = HeadGate(
            num_heads=num_heads,
            head_dimension=self.head_dimension,
            num_frequencies=num_bands,
            gate_dimension=gate_dimension or self.head_dimension,
            modrelu_bias=modrelu_bias,
        )
        names = ("query_projection", "value_projection", "head_gate")
        if memory_tokens:
            self.memory = PersistentMemory(
                memory_tokens=memory_tokens, hidden_dimension=hidden_dimension
            )
            names += ("memory",)
        if use_wrm:
            self.wrm = MultiscaleWaveletRefinement(
                hidden_dimension,
                num_heads,
                wavelet_levels,
                wavelet_taps,
                causal=self.causal,
                spacing=spacing,
            )
            names += ("wrm",)
        self.parameter_names = names
        self.zero_gradients()

    def band_gate(self, bands: NDArray) -> NDArray:
        """(..., heads, num_bands) band gate -> (..., heads, num_frequencies) gate on this layer's bins"""
        return bands @ self.basis.T.astype(bands.real.dtype, copy=False)

    def band_gradient(self, gate_gradient: NDArray) -> NDArray:
        """(..., heads, num_frequencies) bin gradient -> (..., heads, num_bands)"""
        return gate_gradient @ self.basis.astype(gate_gradient.real.dtype, copy=False)

    def transform(self, values: NDArray) -> NDArray:
        """(batch, combined_length, hidden) -> (batch, num_frequencies, hidden), this layer's own bins of the common grid"""
        spectrum = fft_utilities.rfft(
            values, axis=1, spacing=self.spacing, base_length=self.base_length
        )
        return spectrum[:, : self.num_frequencies]

    def inverse(self, spectrum: NDArray) -> NDArray:
        """(batch, num_frequencies, hidden) -> (batch, combined_length, hidden)"""
        return fft_utilities.irfft(
            spectrum,
            n=self.combined_length,
            axis=1,
            spacing=self.spacing,
            base_length=self.base_length,
        )

    def forward(
        self,
        input_data: NDArray,
        mask: Optional[NDArray] = None,
        training_now: Optional[bool] = None,
    ) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence_length, hidden_dimension)
        mask : (batch, sequence_length), 1 for a real token and 0 for padding
        training_now : unused, kept for the shared attention signature

        Returns
        -------
        (batch, sequence_length, hidden_dimension)
        """
        check_shape("input_data", input_data, (None, self.sequence_length, self.hidden_dimension))
        memory_tokens = self.memory_tokens
        # keep recast
        mask = (
            mask
            if mask is not None
            else np.ones(input_data.shape[:2], dtype=input_data.dtype)
        )
        mask_column = mask[..., None]
        combined = self.memory.prepend(input_data) if memory_tokens else input_data

        query_all = self.query_projection.forward(combined)
        value_masked = self.value_projection.forward(combined).copy()
        value_masked[:, memory_tokens:] *= mask_column

        total_counts = np.maximum(mask.sum(axis=1, keepdims=True), 1.0) + memory_tokens
        query_sum = (query_all[:, memory_tokens:] * mask_column).sum(
            axis=1
        ) + query_all[:, :memory_tokens].sum(axis=1)
        gate = self.band_gate(self.head_gate.forward(query_sum / total_counts))

        value_transform = self.transform(value_masked)
        gated = merge_heads(
            split_heads(value_transform, self.num_heads) * align_gate(gate)
        )
        output = self.inverse(gated)[:, memory_tokens:]

        if self.training:
            self.mask, self.total_counts, self.gate, self.value_transform = (
                mask,
                total_counts,
                gate,
                value_transform,
            )
        if self.use_wrm:
            output = self.wrm.forward(output, self.head_gate.descriptor, mask=mask)
        return output

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        mask_column = self.mask[..., None]
        memory_tokens = self.memory_tokens
        batch = incoming_gradient.shape[0]
        descriptor_gradient = None
        if self.use_wrm:
            incoming_gradient, descriptor_gradient = self.wrm.backward(
                incoming_gradient
            )

        full_gradient = np.zeros(
            (batch, self.fft_length, self.hidden_dimension),
            dtype=incoming_gradient.dtype,
        )
        full_gradient[:, memory_tokens : self.combined_length] = incoming_gradient
        gated_gradient = split_heads(
            irfft_adjoint(full_gradient, self.fft_length, axis=1), self.num_heads
        )
        value_heads = split_heads(self.value_transform / self.spacing, self.num_heads)
        transform_gradient = merge_heads(
            gated_gradient * np.conj(align_gate(self.gate))
        )
        gate_gradient = np.transpose(
            np.sum(gated_gradient * np.conj(value_heads), axis=-1), (0, 2, 1)
        )

        pooled_gradient = self.head_gate.backward(
            self.band_gradient(gate_gradient), descriptor_gradient
        )
        query_gradient = np.broadcast_to(
            (pooled_gradient / self.total_counts)[:, None, :],
            (batch, self.combined_length, self.hidden_dimension),
        ).copy()
        query_gradient[:, memory_tokens:] *= mask_column

        value_gradient = rfft_adjoint(transform_gradient, self.fft_length, axis=1)[
            :, : self.combined_length
        ]
        value_gradient[:, memory_tokens:] *= mask_column

        input_gradient = self.query_projection.backward(
            query_gradient
        ) + self.value_projection.backward(value_gradient)
        if memory_tokens:
            input_gradient = self.memory.split_gradient(input_gradient)
        return input_gradient

    def __str__(self):
        memory = f", {self.memory_tokens} memory slots" if self.memory_tokens else ""
        return (
            f"{self.__class__.__name__}, sequence {self.sequence_length}, hidden {self.hidden_dimension}, "
            f"{self.num_heads} heads, {self.num_bands} {self.band_spacing.value} bands, fft {self.fft_length} "
            f"at spacing {self.spacing}{memory}"
            + (f", wavelet scales {self.wrm.scales}" if self.use_wrm else "")
        )

    def __repr__(self):
        return self.__str__()


class FDADecoder(FDAEncoder):
    """
    Causal Frequency Domain Attention: position t reads only memory and positions <= t.

    Each chunk of chunk_size positions takes its gate from the masked mean of the queries up to the chunk's first
    position (its anchor). The gate's impulse response, irfft(G, n), is truncated to its causal lags 0..N-1, so

        y_p = sum_{j <= p} h_anchor(p)[p - j] v_j

    The multiscale wavelet refinement is causal, gated per position by its chunk's descriptor.

    Decoding works in the time domain on the same causal taps: memory plus a window of the last sequence_length
    tokens, O(N * hidden) per step, then refines the newest row from the last receptive_field unrefined rows. Within
    sequence_length decoding equals the training forward; past it the window slides, and with chunk_size=1 and no
    refinement each step equals a training forward over the latest window.

    Usage
    -----
        out = layer.forward(batch_x, mask=batch_mask)

        layer.eval()
        last = layer.prefill(prompt)
        for _ in range(n_new_tokens):
            last = layer.decode_step(next_token)
    """

    causal = True
    cache_names = (
        "mask",
        "value_transform",
        "anchors",
        "chunk_counts",
        "filter_transforms",
        "step_states",
    )

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        num_heads: int = 1,
        num_bands: int = 32,
        band_spacing: BandSpacing | str = BandSpacing.LINEAR,
        lowest_frequency: float = LOWEST_FREQUENCY,
        spacing: int = 1,
        memory_tokens: int = 0,
        modrelu_bias: float = MODRELU_BIAS,
        use_wrm: bool = True,
        wavelet_levels: int = 4,
        wavelet_taps: int = 3,
        gate_dimension: Optional[int] = None,
        chunk_size: int = 1,
    ):
        """
        Parameters
        ----------
        sequence_length : positions per sample
        hidden_dimension : channel width, divisible by num_heads
        num_heads : gates learned in parallel, each over its own slice of the channels
        num_bands : gate values per head, at band_centers(num_bands, band_spacing, lowest_frequency)
        band_spacing : "log" or "linear" band centres
        lowest_frequency : first non-zero log band centre, cycles per base sample
        spacing : base samples per position, e.g. the patch size upstream; 1 for raw positions
        memory_tokens : learned persistent tokens ahead of the sequence, 0 disables them
        modrelu_bias : starting modReLU bias, learned per head and band
        use_wrm : refine the output with MultiscaleWaveletRefinement
        wavelet_levels : refinement scales, 2 * spacing up to 2^wavelet_levels * spacing base samples
        wavelet_taps : learned taps of each refinement scale, over the current and earlier coefficients
        gate_dimension : width of each head's gate hidden layer, head_dim if None
        chunk_size : positions that share one gate; 1 is exact per-position gating
        """
        check_range("chunk_size", chunk_size, 1, sequence_length)
        super().__init__(
            sequence_length=sequence_length,
            hidden_dimension=hidden_dimension,
            num_heads=num_heads,
            num_bands=num_bands,
            band_spacing=band_spacing,
            lowest_frequency=lowest_frequency,
            spacing=spacing,
            memory_tokens=memory_tokens,
            modrelu_bias=modrelu_bias,
            use_wrm=use_wrm,
            wavelet_levels=wavelet_levels,
            wavelet_taps=wavelet_taps,
            gate_dimension=gate_dimension,
        )
        self.chunk_size = chunk_size
        self.window_values = None
        self.window_queries = None
        self.window_valid = None
        self.memory_values = None
        self.memory_query_sum = None
        self.filter_taps = None
        self.latest_descriptor = None
        self.history = None
        self.position = 0

    def causal_filters(self, gate: NDArray) -> NDArray:
        """(..., num_frequencies) gate -> (..., combined_length) causal impulse response, lags 0..N-1"""
        return fft_utilities.irfft(gate, n=self.fft_length, axis=-1)[
            ..., : self.combined_length
        ]

    def gate_from_query_sum(self, query_sum: NDArray, counts: NDArray) -> NDArray:
        """(batch, hidden) summed queries and (batch, 1) real counts -> (batch, heads, num_frequencies) gate"""
        total = np.maximum(counts, 1.0) + self.memory_tokens
        gate = self.band_gate(
            self.head_gate.forward(query_sum / total, keep_descriptor=self.use_wrm)
        )
        if self.use_wrm:
            self.latest_descriptor = self.head_gate.descriptor
        return gate

    def forward(
        self,
        input_data: NDArray,
        mask: Optional[NDArray] = None,
        training_now: Optional[bool] = None,
    ) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence_length, hidden_dimension)
        mask : (batch, sequence_length), 1 for a real token and 0 for padding
        training_now : unused, kept for the shared attention signature

        Returns
        -------
        (batch, sequence_length, hidden_dimension), each position mixing only memory, itself and earlier positions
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

        query_all = self.query_projection.forward(combined)
        values = self.value_projection.forward(combined).copy()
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
        bands = self.head_gate.forward(
            pooled.reshape(batch * num_chunks, self.hidden_dimension),
            keep_descriptor=self.use_wrm,
        )
        gates = self.band_gate(bands).reshape(
            batch, num_chunks, self.num_heads, self.num_frequencies
        )
        filter_transforms = fft_utilities.rfft(
            self.causal_filters(gates), n=self.fft_length, axis=-1
        )

        value_transform = self.transform(values)
        value_heads = split_heads(value_transform, self.num_heads)
        mixed = np.empty_like(value_heads)
        output = np.zeros_like(input_data)
        for chunk, anchor in enumerate(anchors):
            rows = slice(
                memory_tokens + anchor,
                memory_tokens + min(anchor + self.chunk_size, length),
            )
            np.multiply(value_heads, align_gate(filter_transforms[:, chunk]), out=mixed)
            output[:, rows.start - memory_tokens : rows.stop - memory_tokens] = (
                self.inverse(merge_heads(mixed))[:, rows]
            )

        if self.training:
            self.mask, self.value_transform = mask, value_transform
            self.anchors, self.chunk_counts, self.filter_transforms = (
                anchors,
                chunk_counts,
                filter_transforms,
            )
        if self.use_wrm:
            output = self.wrm.forward(
                output, self.position_descriptor(batch, length), mask=mask
            )
        return output

    def position_descriptor(self, batch: int, length: int) -> NDArray:
        """(batch, length, hidden) gate descriptor of each position's chunk, after a forward that kept it"""
        descriptor = self.head_gate.descriptor.reshape(batch, -1, self.hidden_dimension)
        return descriptor[:, np.arange(length) // self.chunk_size]

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        batch, length, _ = incoming_gradient.shape
        memory_tokens = self.memory_tokens
        mask_column = self.mask[..., None]
        value_heads = split_heads(self.value_transform / self.spacing, self.num_heads)
        num_chunks = self.anchors.size
        position_gradient = None
        descriptor_gradient = None
        if self.use_wrm:
            incoming_gradient, position_gradient = self.wrm.backward(incoming_gradient)
        if position_gradient is not None:
            padded = np.zeros(
                (batch, num_chunks * self.chunk_size, self.hidden_dimension),
                dtype=position_gradient.dtype,
            )
            padded[:, :length] = position_gradient
            descriptor_gradient = padded.reshape(
                batch * num_chunks, self.chunk_size, self.hidden_dimension
            ).sum(axis=1)

        value_transform_gradient = np.zeros_like(value_heads)
        # keep recast
        band_gradient = np.zeros(
            (batch, self.anchors.size, self.num_heads, self.num_bands),
            dtype=value_heads.dtype,
        )
        # keep recast
        output_gradient = np.zeros(
            (batch, self.fft_length, self.hidden_dimension),
            dtype=incoming_gradient.dtype,
        )
        product = np.empty_like(value_heads)
        for chunk, anchor in enumerate(self.anchors):
            rows = slice(anchor, min(anchor + self.chunk_size, length))
            written = slice(memory_tokens + rows.start, memory_tokens + rows.stop)
            output_gradient[:, written] = incoming_gradient[:, rows]
            mixed_gradient = split_heads(
                irfft_adjoint(output_gradient, self.fft_length, axis=1), self.num_heads
            )
            output_gradient[:, written] = 0.0

            np.multiply(
                mixed_gradient,
                np.conj(align_gate(self.filter_transforms[:, chunk])),
                out=product,
            )
            value_transform_gradient += product
            np.conjugate(mixed_gradient, out=product)
            product *= value_heads
            filter_transform_gradient = np.conj(product.sum(axis=-1))
            filter_gradient = rfft_adjoint(
                filter_transform_gradient, self.fft_length, axis=1
            )
            filter_gradient[:, self.combined_length :] = 0.0
            gate_gradient = np.transpose(
                irfft_adjoint(filter_gradient, self.fft_length, axis=1), (0, 2, 1)
            )
            band_gradient[:, chunk] = self.band_gradient(gate_gradient)

        pooled_gradient = self.head_gate.backward(
            band_gradient.reshape(-1, self.num_heads, self.num_bands),
            descriptor_gradient,
        ).reshape(batch, num_chunks, self.hidden_dimension)
        per_anchor = pooled_gradient / self.chunk_counts
        reaching = np.cumsum(per_anchor[:, ::-1], axis=1)[:, ::-1]
        first_chunk = -(-np.arange(length) // self.chunk_size)
        covered = first_chunk < self.anchors.size
        # keep recast
        token_query_gradient = np.zeros(
            (batch, length, self.hidden_dimension), dtype=incoming_gradient.dtype
        )
        token_query_gradient[:, covered] = reaching[:, first_chunk[covered]]
        token_query_gradient *= mask_column
        query_gradient = np.concatenate(
            [
                np.broadcast_to(
                    reaching[:, :1], (batch, memory_tokens, self.hidden_dimension)
                ),
                token_query_gradient,
            ],
            axis=1,
        )

        value_gradient = rfft_adjoint(
            merge_heads(value_transform_gradient), self.fft_length, axis=1
        )
        value_gradient = value_gradient[:, : self.combined_length]
        value_gradient[:, memory_tokens:] *= mask_column

        input_gradient = self.query_projection.backward(
            query_gradient
        ) + self.value_projection.backward(value_gradient)
        if memory_tokens:
            input_gradient = self.memory.split_gradient(input_gradient)
        return input_gradient

    # ------------- decoding
    def reset_state(self, batch_size: int) -> None:
        """Empty window for batch_size sequences, with the projected memory in front."""
        dtype = self.value_projection.weights.dtype
        self.window_values = np.zeros(
            (batch_size, 0, self.hidden_dimension), dtype=dtype
        )
        self.window_queries = np.zeros(
            (batch_size, 0, self.hidden_dimension), dtype=dtype
        )
        self.window_valid = np.zeros((batch_size, 0), dtype=bool)
        if self.memory_tokens:
            memory = self.memory.get_memory()
            self.memory_values = self.value_projection.project(memory)
            self.memory_query_sum = self.query_projection.project(memory).sum(axis=0)
        else:
            self.memory_values = np.zeros((0, self.hidden_dimension), dtype=dtype)
            self.memory_query_sum = np.zeros(self.hidden_dimension, dtype=dtype)
        self.filter_taps = None
        self.history = np.zeros((batch_size, 0, self.hidden_dimension), dtype=dtype)
        self.position = 0

    def append(self, input_t: NDArray, valid=True) -> None:
        """Project one token into the window, sliding it past sequence_length, and refresh the gate at chunk anchors."""
        step_valid = np.broadcast_to(np.asarray(valid, dtype=bool), (input_t.shape[0],))
        column = step_valid[:, None]
        query_t = np.where(column, self.query_projection.project(input_t), 0.0)
        value_t = np.where(column, self.value_projection.project(input_t), 0.0)
        self.window_values = np.concatenate(
            [self.window_values, value_t[:, None]], axis=1
        )[:, -self.sequence_length :]
        self.window_queries = np.concatenate(
            [self.window_queries, query_t[:, None]], axis=1
        )[:, -self.sequence_length :]
        self.window_valid = np.concatenate(
            [self.window_valid, step_valid[:, None]], axis=1
        )[:, -self.sequence_length :]
        if self.filter_taps is None or self.position % self.chunk_size == 0:
            query_sum = self.memory_query_sum[None] + self.window_queries.sum(axis=1)
            counts = self.window_valid.sum(axis=1, keepdims=True).astype(
                query_sum.dtype
            )
            self.filter_taps = self.causal_filters(
                self.gate_from_query_sum(query_sum, counts)
            )
        self.position += 1

    def read_latest(self) -> NDArray:
        """(batch, hidden) unrefined output of the newest token from the window and the current causal taps."""
        batch = self.window_values.shape[0]
        sequence = np.concatenate(
            [
                np.broadcast_to(
                    self.memory_values[None], (batch,) + self.memory_values.shape
                ),
                self.window_values,
            ],
            axis=1,
        )
        lags = self.filter_taps[..., : sequence.shape[1]][..., ::-1]
        mixed = np.einsum(
            "bhj,bjhd->bhd", lags, split_heads(sequence, self.num_heads), optimize=True
        )
        return merge_heads(mixed)

    def refine_latest(self, unrefined: NDArray) -> NDArray:
        """
        Record the newest unrefined row (zero for a padding step) and return it refined, if the refinement is on.
        A padding step returns its unrefined row, as the forward leaves padded positions unrefined.
        """
        if not self.use_wrm:
            return unrefined
        valid = self.window_valid[:, -1:]
        row = np.where(valid, unrefined, 0.0)
        self.history = np.concatenate([self.history, row[:, None]], axis=1)[
            :, -self.wrm.receptive_field :
        ]
        return np.where(valid, self.wrm.refine_latest(self.history, self.latest_descriptor), unrefined)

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
        self.reset_state(batch)
        valid = np.ones((batch, length), dtype=bool) if mask is None else mask > 0
        recorded = length - self.wrm.receptive_field if self.use_wrm else length - 1
        output = None
        for t in range(length):
            self.append(input_data[:, t], valid[:, t])
            if t >= recorded:
                output = self.refine_latest(self.read_latest())
        return output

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
        check_decoding_started(self.window_values)
        self.append(input_t, valid)
        return self.refine_latest(self.read_latest())

    def decode_steps(self, input_data: NDArray, valid=True) -> NDArray:
        """
        One decode_step per token, see decode_by_steps.

        Parameters
        ----------
        input_data : (batch, steps, hidden_dimension) new tokens, oldest first
        valid : bool, (batch,) or (batch, steps) bools; False marks a padding step that later tokens cannot read

        Returns
        -------
        (batch, steps, hidden_dimension), each step reading everything before it and itself
        """
        return decode_by_steps(self, input_data, valid)

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps tokens of the latest decode_steps."""
        if num_steps == 0:
            return
        self.step_states = self.step_states[: len(self.step_states) - num_steps]
        self.set_decode_state(self.step_states[-1])

    def get_decode_state(self) -> dict:
        names = (
            "window_values", "window_queries", "window_valid", "memory_values", "memory_query_sum",
            "filter_taps", "latest_descriptor", "history", "position",
        )
        return {name: getattr(self, name) for name in names}

    def set_decode_state(self, state: dict) -> None:
        for name, value in state.items():
            setattr(self, name, value)

    def __str__(self):
        return f"{super().__str__()}, causal, chunk {self.chunk_size}"


"""
Frequency Domain Multiscale Attention (FDMA): FDA mixing over subdivisions of the sequence, on the same frequency grid.
Directly leverages the FDA Encoder - so keep in mind that memory tokens will be used for EACH FDA Encoder subdivision.

FDA mixes the whole sequence with one gate per head. FDMA splits the heads into groups and gives each group a number
of subdivisions: a group with s subdivisions mixes each span of sequence_length / s positions separately (linear
convolution within the span), with a gate pooled from that span's own queries. Weights are shared across spans; only
the content each span pools differs. Spans keep the base sample rate, so a span's bins are s times coarser and the band
gate is the same function of physical frequency at every scale; a span cannot carry frequencies below about
s / sequence_length cycles per base sample. Memory tokens lead every span and are the only channel spans share. FDMA
has no wavelet refinement: its short spans already give local mixing, and a refinement over the whole sequence would
carry content across span boundaries.

Each group is an FDAEncoder / FDADecoder over its heads' channels (FDA's head projections and gates act per head on
their own channel slice) applied to the spans as extra batch rows.
"""


class FDMAEncoder(Layer):
    """
    Bidirectional Frequency Domain Multiscale Attention.

        group g (heads H_g, s_g subdivisions):  y[:, span, H_g] = FDA_g([memory_g; x[:, span, H_g]])   per span
        y = concat_g(y_g)

    subdivisions=(1, 2, 4, 8) with 8 heads gives two heads mixing globally, two over halves, two over quarters and two
    over eighths. subdivisions=1 is FDA itself.

    Input shape: (batch, sequence_length, hidden_dimension)
    Output shape: (batch, sequence_length, hidden_dimension)
    """

    preserves_shape = True
    causal = False
    group_class = FDAEncoder

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        num_heads: int = 4,
        subdivisions: Union[int, Sequence[int]] = (1, 2, 4, 8),
        num_bands: int = 32,
        band_spacing: BandSpacing | str = BandSpacing.LINEAR,
        lowest_frequency: float = LOWEST_FREQUENCY,
        spacing: int = 1,
        memory_tokens: int = 0,
        modrelu_bias: float = MODRELU_BIAS,
        gate_dimension: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        sequence_length : positions per sample, divisible by every subdivision count
        hidden_dimension : channel width, divisible by num_heads
        num_heads : heads, split evenly over the subdivision groups
        subdivisions : spans per head group, one entry per group; an int gives every head that many spans
        num_bands : gate values per head, at band_centers(num_bands, band_spacing, lowest_frequency)
        band_spacing : "log" or "linear" band centres
        lowest_frequency : first non-zero log band centre, cycles per base sample
        spacing : base samples per position, e.g. the patch size upstream; 1 for raw positions
        memory_tokens : learned tokens leading every span, 0 disables them
        modrelu_bias : starting modReLU bias, learned per head and band
        gate_dimension : width of each head's gate hidden layer, head_dim if None
        """
        subdivisions = (
            (subdivisions,)
            if np.isscalar(subdivisions)
            else tuple(int(s) for s in subdivisions)
        )
        check_divides("the number of subdivisions", len(subdivisions), "num_heads", num_heads)
        check_head_count(hidden_dimension, num_heads)
        for count in subdivisions:
            check_divides("subdivision", count, "sequence_length", sequence_length)
        super().__init__()
        self.sequence_length = sequence_length
        self.hidden_dimension = hidden_dimension
        self.num_heads = num_heads
        self.subdivisions = subdivisions
        self.num_bands = num_bands
        self.band_spacing = BandSpacing(band_spacing)
        self.lowest_frequency = lowest_frequency
        self.spacing = spacing
        self.memory_tokens = memory_tokens
        self.modrelu_bias = modrelu_bias
        self.gate_dimension = gate_dimension
        self.declare_shapes(
            inputs=((sequence_length, hidden_dimension),),
            outputs=((sequence_length, hidden_dimension),),
        )

        heads_per_group = num_heads // len(subdivisions)
        group_width = heads_per_group * (hidden_dimension // num_heads)
        self.channels = tuple(
            slice(g * group_width, (g + 1) * group_width)
            for g in range(len(subdivisions))
        )
        names = ()
        for index, count in enumerate(subdivisions):
            setattr(
                self,
                f"group_{index}",
                self.build_group(
                    sequence_length // count, group_width, heads_per_group
                ),
            )
            names += (f"group_{index}",)
        self.parameter_names = names
        self.zero_gradients()

    def build_group(self, span_length: int, width: int, heads: int) -> FDAEncoder:
        return FDAEncoder(
            span_length,
            width,
            num_heads=heads,
            num_bands=self.num_bands,
            band_spacing=self.band_spacing,
            lowest_frequency=self.lowest_frequency,
            spacing=self.spacing,
            memory_tokens=self.memory_tokens,
            modrelu_bias=self.modrelu_bias,
            use_wrm=False,
            gate_dimension=self.gate_dimension,
        )

    def group(self, index: int) -> FDAEncoder:
        return getattr(self, f"group_{index}")

    def spans(self, array: NDArray, count: int) -> NDArray:
        """(batch, sequence, ...) -> (batch * count, sequence / count, ...)"""
        return array.reshape(
            (array.shape[0] * count, array.shape[1] // count) + array.shape[2:]
        )

    def unspans(self, array: NDArray, count: int) -> NDArray:
        """(batch * count, span, ...) -> (batch, count * span, ...)"""
        return array.reshape(
            (array.shape[0] // count, array.shape[1] * count) + array.shape[2:]
        )

    def forward(
        self,
        input_data: NDArray,
        mask: Optional[NDArray] = None,
        training_now: Optional[bool] = None,
    ) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence_length, hidden_dimension)
        mask : (batch, sequence_length), 1 for a real token and 0 for padding
        training_now : unused, kept for the shared attention signature

        Returns
        -------
        (batch, sequence_length, hidden_dimension)
        """
        check_shape("input_data", input_data, (None, self.sequence_length, self.hidden_dimension))
        # keep recast
        mask = (
            mask
            if mask is not None
            else np.ones(input_data.shape[:2], dtype=input_data.dtype)
        )
        output = np.empty_like(input_data)
        for index, (count, channels) in enumerate(
            zip(self.subdivisions, self.channels)
        ):
            group_output = self.group(index).forward(
                self.spans(input_data[..., channels], count),
                mask=self.spans(mask, count),
            )
            output[..., channels] = self.unspans(group_output, count)
        return output

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        input_gradient = np.empty_like(incoming_gradient)
        for index, (count, channels) in enumerate(
            zip(self.subdivisions, self.channels)
        ):
            group_gradient = self.group(index).backward(
                self.spans(incoming_gradient[..., channels], count)
            )
            input_gradient[..., channels] = self.unspans(group_gradient, count)
        return input_gradient

    def __str__(self):
        memory = (
            f", {self.memory_tokens} memory slots per span"
            if self.memory_tokens
            else ""
        )
        groups = ", ".join(
            f"{self.num_heads // len(self.subdivisions)} heads x {count} spans of {self.sequence_length // count}"
            for count in self.subdivisions
        )
        return (
            f"{self.__class__.__name__}, sequence {self.sequence_length}, hidden {self.hidden_dimension}, "
            f"{groups}, {self.num_bands} {self.band_spacing.value} bands at spacing {self.spacing}{memory}"
        )

    def __repr__(self):
        return self.__str__()


class FDMADecoder(FDMAEncoder):
    """
    Causal Frequency Domain Multiscale Attention: each group is causal within its spans (chunked gates from the span's
    own prefix).

    Decoding feeds each group the current span only, restarting the group at every span boundary. Within
    sequence_length decoding equals the training forward.

    Usage
    -----
        out = layer.forward(batch_x, mask=batch_mask)

        layer.eval()
        last = layer.prefill(prompt)
        for _ in range(n_new_tokens):
            last = layer.decode_step(next_token)
    """

    causal = True
    cache_names = ("step_states",)

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        num_heads: int = 4,
        subdivisions: Union[int, Sequence[int]] = (1, 2, 4, 8),
        num_bands: int = 32,
        band_spacing: BandSpacing | str = BandSpacing.LINEAR,
        lowest_frequency: float = LOWEST_FREQUENCY,
        spacing: int = 1,
        memory_tokens: int = 0,
        modrelu_bias: float = MODRELU_BIAS,
        gate_dimension: Optional[int] = None,
        chunk_size: int = 1,
    ):
        """
        Parameters
        ----------
        sequence_length : positions per sample, divisible by every subdivision count
        hidden_dimension : channel width, divisible by num_heads
        num_heads : heads, split evenly over the subdivision groups
        subdivisions : spans per head group, one entry per group; an int gives every head that many spans
        num_bands : gate values per head, at band_centers(num_bands, band_spacing, lowest_frequency)
        band_spacing : "log" or "linear" band centres
        lowest_frequency : first non-zero log band centre, cycles per base sample
        spacing : base samples per position, e.g. the patch size upstream; 1 for raw positions
        memory_tokens : learned tokens leading every span, 0 disables them
        modrelu_bias : starting modReLU bias, learned per head and band
        gate_dimension : width of each head's gate hidden layer, head_dim if None
        chunk_size : positions sharing one gate within a span (capped at the span length)
        """
        self.chunk_size = chunk_size
        super().__init__(
            sequence_length,
            hidden_dimension,
            num_heads=num_heads,
            subdivisions=subdivisions,
            num_bands=num_bands,
            band_spacing=band_spacing,
            lowest_frequency=lowest_frequency,
            spacing=spacing,
            memory_tokens=memory_tokens,
            modrelu_bias=modrelu_bias,
            gate_dimension=gate_dimension,
        )
        self.position = None

    def build_group(self, span_length: int, width: int, heads: int) -> FDADecoder:
        group = FDADecoder(
            span_length,
            width,
            num_heads=heads,
            num_bands=self.num_bands,
            band_spacing=self.band_spacing,
            lowest_frequency=self.lowest_frequency,
            spacing=self.spacing,
            memory_tokens=self.memory_tokens,
            modrelu_bias=self.modrelu_bias,
            use_wrm=False,
            gate_dimension=self.gate_dimension,
            chunk_size=min(self.chunk_size, span_length),
        )
        return group

    def reset_state(self, batch_size: int) -> None:
        """Every group restarts."""
        for index in range(len(self.subdivisions)):
            self.group(index).reset_state(batch_size)
        self.position = 0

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
        check_decoding_started(self.position)
        batch = input_t.shape[0]
        step_valid = np.broadcast_to(np.asarray(valid, dtype=bool), (batch,))
        outputs = []
        for index, (count, channels) in enumerate(
            zip(self.subdivisions, self.channels)
        ):
            group = self.group(index)
            if self.position % (self.sequence_length // count) == 0:
                group.reset_state(batch)
            outputs.append(group.decode_step(input_t[:, channels], step_valid))
        self.position += 1
        return np.concatenate(outputs, axis=-1)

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
        output = None
        for t in range(length):
            output = self.decode_step(input_data[:, t], valid[:, t])
        return output

    def decode_steps(self, input_data: NDArray, valid=True) -> NDArray:
        """
        One decode_step per token, see decode_by_steps.

        Parameters
        ----------
        input_data : (batch, steps, hidden_dimension) new tokens, oldest first
        valid : bool, (batch,) or (batch, steps) bools; False marks a padding step that later tokens cannot read

        Returns
        -------
        (batch, steps, hidden_dimension), each step reading everything before it and itself
        """
        return decode_by_steps(self, input_data, valid)

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps tokens of the latest decode_steps."""
        if num_steps == 0:
            return
        self.step_states = self.step_states[: len(self.step_states) - num_steps]
        self.set_decode_state(self.step_states[-1])

    def get_decode_state(self) -> dict:
        groups = [self.group(index).get_decode_state() for index in range(len(self.subdivisions))]
        return {"groups": groups, "position": self.position}

    def set_decode_state(self, state: dict) -> None:
        for index, group_state in enumerate(state["groups"]):
            self.group(index).set_decode_state(group_state)
        self.position = state["position"]

    def __str__(self):
        return f"{super().__str__()}, causal, chunk {self.chunk_size}"
