from __future__ import annotations

from statistics import NormalDist
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.layers.basic_layers import RNG, FullyConnectedLayer, Layer
from polyergalio.models.validation import CacheError, check_divides, check_range, check_shape


INV_SQRT2 = float(1.0 / np.sqrt(2.0))

# share of the gap closed per training batch by a running statistic
TRACKING_RATE = 0.1


def haar_analysis(values: NDArray) -> tuple[NDArray, NDArray]:
    """
    One-level orthogonal Haar transform along the sequence, over consecutive pairs.

    Parameters
    ----------
    values : (batch, sequence, hidden)

    Returns
    -------
    low : (batch, ceil(sequence / 2), hidden) pair sums; an odd sequence's last position has no pair and is kept as is
    high : (batch, sequence // 2, hidden) pair differences, the local detail
    """
    paired = 2 * (values.shape[1] // 2)
    even, odd = values[:, 0:paired:2], values[:, 1:paired:2]
    low = np.concatenate([(even + odd) * INV_SQRT2, values[:, paired:]], axis=1)
    return low, (odd - even) * INV_SQRT2


def haar_synthesis(low: NDArray, high: NDArray) -> NDArray:
    """The inverse of haar_analysis, and its adjoint: (batch, sequence, hidden)."""
    batch, pairs, hidden = high.shape
    values = np.empty((batch, low.shape[1] + pairs, hidden), dtype=low.dtype)
    values[:, 0:2 * pairs:2] = (low[:, :pairs] - high) * INV_SQRT2
    values[:, 1:2 * pairs:2] = (low[:, :pairs] + high) * INV_SQRT2
    values[:, 2 * pairs:] = low[:, pairs:]
    return values


class WaveletRefinementModule(Layer):
    """
    SPECTRE Wavelet Refinement Module (WRM), section 3.5 of https://arxiv.org/abs/2502.18394

        (a) low, high = haar(v)                            orthogonal DWT along the sequence
        (b) gate_low, gate_high = MLP(descriptor)          two layers, one real gate per wavelet level and channel
        (c) low, high = gate_low * low, gate_high * high
        (d) output = v + inverse_haar(low, high)

    Where: on the mixing layer's output, after the inverse FFT and before the residual connection. Encoders only, since
    a pair reads one position ahead.

    When: "skipped in about 90% of batches by a learned binary controller". The paper does not define the controller;
    here each sample is refined when

        score = (descriptor . control_weights - threshold) / spread > 0

    The rule is the same in training and eval, and one sample's decision never depends on the rest of its batch. Only
    the refined samples are computed.

    Learning the controller: a hard decision has no gradient, so control_weights use the straight-through estimate, the
    sigmoid's slope in place of the step's. They learn which samples to refine, not how many: their gradient is taken
    about the batch's mean descriptor, and threshold is a running quantile of the raw scores that holds the refined
    share near on_rate. spread is the scores' running scale. Both update in training forwards only and are saved as
    state. The controller reads the descriptor without shaping it, so it sends no gradient back.

    Input shapes: (batch, sequence_length, input_dimension) values, (batch, input_dimension) descriptor
    Output shape: (batch, sequence_length, input_dimension)
    """
    preserves_shape = True
    parameter_names = ("control_weights", "gate_projection", "gate_output")
    state_names = ("threshold", "spread")
    cache_names = ("descriptor", "scores", "score_scale", "refined", "gates", "low", "high")

    def __init__(self, input_dimension: int, sequence_length: int, on_rate: float = 0.1):
        """
        Parameters
        ----------
        input_dimension : channel width of the values and of the descriptor
        sequence_length : tokens per sample, the axis the wavelet runs over
        on_rate : share of samples the controller is held to refining, between 0 and 1
        """
        super().__init__()
        check_range("on_rate", on_rate, 0.0, 1.0, include_low=False, include_high=False)

        self.input_dimension = input_dimension
        self.sequence_length = sequence_length
        self.on_rate = on_rate
        self.declare_shapes(inputs=((input_dimension,), (input_dimension,)), outputs=((input_dimension,),))

        self.gate_projection = FullyConnectedLayer(input_dimension, input_dimension, "swish")
        self.gate_output = FullyConnectedLayer(input_dimension, 2 * input_dimension, "linear")

        self.control_weights = RNG.normal(0.0, 1.0 / np.sqrt(input_dimension), size=input_dimension)
        self.threshold = np.array([NormalDist().inv_cdf(1.0 - on_rate)])
        self.spread = np.ones(1)
        self.zero_gradients()

    def track_scores(self, raw_scores: NDArray, refined: NDArray) -> None:
        """Move spread towards the scores' distance from threshold, and threshold towards refining on_rate of them."""
        distance = np.abs(raw_scores - self.threshold).mean()
        self.spread = self.spread + TRACKING_RATE * (distance - self.spread)
        self.threshold = self.threshold + TRACKING_RATE * self.spread * float(refined.mean() - self.on_rate)

    def forward(self, values: NDArray, descriptor: NDArray) -> NDArray:
        """
        Parameters
        ----------
        values : (batch, sequence_length, input_dimension) the mixing layer's output
        descriptor : (batch, input_dimension) the pooled query that conditions the mixing layer's gate
        """
        check_shape("values", values, (None, self.sequence_length, self.input_dimension))
        raw_scores = descriptor @ self.control_weights
        scores = (raw_scores - self.threshold) / self.spread
        refined = scores > 0
        if self.training:
            self.descriptor, self.scores, self.refined = descriptor, scores, refined
            self.score_scale = self.spread
            self.track_scores(raw_scores, refined)
        if not np.any(refined):
            return values

        gates = self.gate_output(self.gate_projection(descriptor[refined]))
        gate_low, gate_high = np.split(gates[:, None], 2, axis=-1)
        low, high = haar_analysis(values[refined])
        if self.training:
            self.gates, self.low, self.high = gates, low, high

        output = values.copy()
        output[refined] += haar_synthesis(gate_low * low, gate_high * high)
        return output

    def backward(self, incoming_gradient: NDArray) -> tuple[NDArray, NDArray]:
        """
        Returns
        -------
        gradient with respect to values, and to the descriptor
        """
        if self.refined is None:
            raise CacheError("run forward in training mode before backward")

        refined = self.refined
        descriptor_gradient = np.zeros_like(self.descriptor)
        if not np.any(refined):
            return incoming_gradient, descriptor_gradient

        gate_low, gate_high = np.split(self.gates[:, None], 2, axis=-1)
        d_low, d_high = haar_analysis(incoming_gradient[refined])
        d_gates = np.concatenate([(d_low * self.low).sum(axis=1), (d_high * self.high).sum(axis=1)], axis=-1)
        descriptor_gradient[refined] = self.gate_projection.backward(self.gate_output.backward(d_gates))

        probability = 1.0 / (1.0 + np.exp(-self.scores[refined]))
        d_scores = (d_gates * self.gates).sum(axis=-1) * probability * (1.0 - probability) / self.score_scale
        centred = self.descriptor[refined] - self.descriptor.mean(axis=0)
        self.accumulate_gradient("control_weights", d_scores @ centred)

        values_gradient = incoming_gradient.copy()
        values_gradient[refined] += haar_synthesis(gate_low * d_low, gate_high * d_high)
        return values_gradient, descriptor_gradient

    def __str__(self):
        return f"WaveletRefinementModule ({self.input_dimension}, Haar, on_rate={self.on_rate})"

    def __repr__(self):
        return self.__str__()


def shift_sequence(array: NDArray, lag: int) -> NDArray:
    """array[:, t - lag] along axis 1, zero outside the sequence; a negative lag reads ahead"""
    if lag == 0:
        return array
    shifted = np.zeros_like(array)
    if abs(lag) >= array.shape[1]:
        return shifted
    if lag > 0:
        shifted[:, lag:] = array[:, :-lag]
    else:
        shifted[:, :lag] = array[:, -lag:]
    return shifted


class MultiscaleWaveletRefinement(Layer):
    """
    Local-structure refinement: undecimated Haar details at several scales, filtered by short learned taps and
    gated per level and head from a descriptor.

        a_0 = x;  for level l with dilation d_l = 2^(l-1):
            D_l[t] = (a_{l-1}[t] - a_{l-1}[t - d_l]) / 2,   a_l[t] = (a_{l-1}[t] + a_{l-1}[t - d_l]) / 2
        R_l[t] = sum_j w_{l,h,j} D_l[t - j d_l]                          per head h, lags j
        y = x + sum_l g_{l,h}(descriptor) R_l                           g = 1 + MLP(descriptor)

    The analysis is causal (x = a_L + sum_l D_l exactly); taps read lags 0..num_taps-1 when causal, and
    -(num_taps-1)..num_taps-1 otherwise. Level l spans 2^l * spacing base samples. Taps start at zero and gates at one,
    so the module starts as the identity. Padded positions are zeroed before the analysis and get no refinement.

    Input shapes: (batch, sequence, hidden) values, and (batch, hidden) or (batch, sequence, hidden) descriptor
    Output shape: (batch, sequence, hidden)
    """
    preserves_shape = True
    parameter_names = ("taps", "gate_projection", "gate_output")
    cache_names = ("mask", "details", "filtered", "gates", "descriptor_shape")

    def __init__(
        self,
        input_dimension: int,
        num_heads: int = 1,
        num_levels: int = 4,
        num_taps: int = 3,
        causal: bool = True,
        spacing: int = 1,
        weight_scale: float = 0.1,
    ):
        """
        Parameters
        ----------
        input_dimension : channel width, divisible by num_heads
        num_heads : groups of channels with their own taps and gates
        num_levels : Haar scales, dilations 1, 2, ..., 2^(num_levels - 1) positions
        num_taps : taps per side of each level's filter
        causal : read only past coefficients (decoders); False adds the mirrored future taps
        spacing : base samples per position; only labels the scales in base samples
        weight_scale : shrink on the gate MLP's output layer at initialisation
        """
        check_range("num_levels", num_levels, 1)
        check_range("num_taps", num_taps, 1)
        check_divides("num_heads", num_heads, "input_dimension", input_dimension)
        super().__init__()
        self.input_dimension = input_dimension
        self.num_heads = num_heads
        self.head_dimension = input_dimension // num_heads
        self.num_levels = num_levels
        self.num_taps = num_taps
        self.causal = causal
        self.spacing = spacing
        self.weight_scale = weight_scale
        self.declare_shapes(inputs=((input_dimension,), (input_dimension,)), outputs=((input_dimension,),))

        self.dilations = tuple(2 ** level for level in range(num_levels))
        self.scales = tuple(2 * dilation * spacing for dilation in self.dilations)
        self.lags = tuple(range(0, num_taps)) if causal else tuple(range(-(num_taps - 1), num_taps))
        self.receptive_field = max(
            (2 * dilation - 1) + (num_taps - 1) * dilation for dilation in self.dilations
        ) + 1

        self.taps = np.zeros((num_levels, num_heads, len(self.lags)))
        self.gate_projection = FullyConnectedLayer(input_dimension, input_dimension, "swish")
        self.gate_output = FullyConnectedLayer(input_dimension, num_levels * num_heads, "linear")
        self.gate_output.weights *= weight_scale
        self.gate_output.bias[...] = 0.0
        self.zero_gradients()

    def channel(self, per_head: NDArray) -> NDArray:
        """(..., num_heads) -> (..., input_dimension), each head's value repeated over its channels"""
        return np.repeat(per_head, self.head_dimension, axis=-1)

    def analyze(self, values: NDArray) -> list:
        """(batch, sequence, hidden) -> detail coefficients per level, each (batch, sequence, hidden)"""
        approximation, details = values, []
        for dilation in self.dilations:
            delayed = shift_sequence(approximation, dilation)
            details.append((approximation - delayed) * 0.5)
            approximation = (approximation + delayed) * 0.5
        return details

    def analyze_adjoint(self, detail_gradients: list) -> NDArray:
        approximation_gradient = np.zeros_like(detail_gradients[0])
        for dilation, detail_gradient in zip(self.dilations[::-1], detail_gradients[::-1]):
            approximation_gradient = (approximation_gradient + detail_gradient) * 0.5 + shift_sequence(
                (approximation_gradient - detail_gradient) * 0.5, -dilation
            )
        return approximation_gradient

    def filter_level(self, detail: NDArray, level: int) -> NDArray:
        dilation = self.dilations[level]
        taps = self.channel(self.taps[level].T.astype(detail.dtype, copy=False))
        filtered = np.zeros_like(detail)
        for index, lag in enumerate(self.lags):
            filtered += taps[index] * shift_sequence(detail, lag * dilation)
        return filtered

    def level_gates(self, descriptor: NDArray) -> NDArray:
        """descriptor (batch, [sequence,] hidden) -> (batch, [sequence,] num_levels, num_heads), starting at one"""
        raw = self.gate_output.forward(self.gate_projection.forward(descriptor))
        return 1.0 + raw.reshape(raw.shape[:-1] + (self.num_levels, self.num_heads))

    def forward(self, values: NDArray, descriptor: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        values : (batch, sequence, hidden)
        descriptor : (batch, hidden) for one gate per sample, or (batch, sequence, hidden) per position
        mask : (batch, sequence), 1 for a real position and 0 for padding

        Returns
        -------
        (batch, sequence, hidden)
        """
        check_shape("values", values, (None, None, self.input_dimension))
        batch, length, _ = values.shape
        # keep recast
        mask = np.ones((batch, length), dtype=values.dtype) if mask is None else mask.astype(values.dtype)
        mask_column = mask[..., None]
        gates = self.level_gates(descriptor)
        if gates.ndim == 3:
            gates = gates[:, None]
        details = self.analyze(values * mask_column)
        filtered = [self.filter_level(detail, level) for level, detail in enumerate(details)]
        refinement = sum(self.channel(gates[:, :, level]) * filtered[level] for level in range(self.num_levels))
        if self.training:
            self.mask, self.details, self.filtered, self.gates = mask, details, filtered, gates
            self.descriptor_shape = descriptor.shape
        return values + refinement * mask_column

    def backward(self, incoming_gradient: NDArray) -> tuple[NDArray, NDArray]:
        """
        Returns
        -------
        values gradient (batch, sequence, hidden) and descriptor gradient in the descriptor's shape
        """
        mask_column = self.mask[..., None]
        refinement_gradient = incoming_gradient * mask_column
        detail_gradients = []
        # keep recast
        gate_gradient = np.zeros(self.gates.shape[:1] + (refinement_gradient.shape[1] if self.gates.shape[1] > 1 else 1,)
                                 + (self.num_levels, self.num_heads), dtype=incoming_gradient.dtype)
        tap_gradient = np.zeros_like(self.taps)
        for level in range(self.num_levels):
            product = refinement_gradient * self.filtered[level]
            heads = product.reshape(product.shape[:2] + (self.num_heads, self.head_dimension)).sum(axis=-1)
            gate_gradient[:, :, level] = heads if self.gates.shape[1] > 1 else heads.sum(axis=1, keepdims=True)

            filtered_gradient = refinement_gradient * self.channel(self.gates[:, :, level])
            dilation = self.dilations[level]
            detail = self.details[level]
            taps = self.channel(self.taps[level].T.astype(detail.dtype, copy=False))
            detail_gradient = np.zeros_like(detail)
            for index, lag in enumerate(self.lags):
                shifted = shift_sequence(detail, lag * dilation)
                tap_gradient[level, :, index] = (
                    (filtered_gradient * shifted).reshape(-1, self.num_heads, self.head_dimension).sum(axis=(0, 2))
                )
                detail_gradient += taps[index] * shift_sequence(filtered_gradient, -lag * dilation)
            detail_gradients.append(detail_gradient)

        self.accumulate_gradient("taps", tap_gradient)
        raw_gradient = gate_gradient.reshape(gate_gradient.shape[:-2] + (self.num_levels * self.num_heads,))
        if len(self.descriptor_shape) == 2:
            raw_gradient = raw_gradient[:, 0]
        descriptor_gradient = self.gate_projection.backward(self.gate_output.backward(raw_gradient))
        values_gradient = incoming_gradient + self.analyze_adjoint(detail_gradients) * mask_column
        return values_gradient, descriptor_gradient

    def refine_latest(self, history: NDArray, descriptor: NDArray) -> NDArray:
        """
        Causal streaming: the refined newest row from the last receptive_field rows of the unrefined sequence.

        Parameters
        ----------
        history : (batch, n, hidden) unrefined values ending at the newest position, zero rows before the start
        descriptor : (batch, hidden) descriptor of the newest position

        Returns
        -------
        (batch, hidden)
        """
        assert self.causal, "refine_latest needs causal taps"
        window = history[:, -self.receptive_field:]
        gates = self.level_gates(descriptor)
        details = self.analyze(window)
        refinement = sum(
            self.channel(gates[:, level]) * self.filter_level(detail, level)[:, -1]
            for level, detail in enumerate(details)
        )
        return window[:, -1] + refinement

    def __str__(self):
        side = "causal" if self.causal else "two-sided"
        return (
            f"MultiscaleWaveletRefinement ({self.input_dimension}, {self.num_heads} heads, scales {self.scales} "
            f"base samples, {len(self.lags)} {side} taps)"
        )

    def __repr__(self):
        return self.__str__()
