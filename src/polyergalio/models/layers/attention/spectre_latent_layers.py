"""
SPECTRE attention built on LatentHead: the spectral gate and the values both come from low-rank latents.

SpectreAttention projects queries and values with block-diagonal HeadProjection layers and builds each head's gate
with a per-head LayerNorm and two-layer MLP (HeadGate). Here the gate and the values each read a shared latent of
the whole input, c = RMSNorm(x W_down), and every head expands it with its own up-projection.
"""

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models import fft_utilities
from polyergalio.models.activations import mod_relu, mod_relu_derivative
from polyergalio.models.layers.attention.attention_heads import (
    check_head_count,
    MODRELU_BIAS,
    LatentHead,
    align_gate,
    merge_heads,
    split_heads,
)
from polyergalio.models.layers.basic_layers import (
    FullyConnectedLayer,
    Layer,
    PersistentMemory,
    RMSNormLayer,
)
from polyergalio.models.layers.operator_layers import PatchTokenizer
from polyergalio.models.layers.attention.spectre_layers import (
    SpectreDecoderAttention,
    irfft_adjoint,
    rfft_adjoint,
)
from polyergalio.models.layers.attention.wavelet_layers import WaveletRefinementModule
from polyergalio.models.validation import check_divides, check_range, check_shape


class SpectreLatentAttention(Layer):
    """
    SPECTRE mixing layer, https://arxiv.org/abs/2502.18394, with LatentHead in place of HeadProjection and HeadGate.

        c_Q = RMSNorm(x W_DQ) per token, pooled over real tokens (and memory) to one latent per sample
        [raw_h | descriptor_h] = pooled c_Q W_UQ[h] + b[h]      raw_h: 2 * num_frequencies, descriptor_h: head_dim
        gate_h = modReLU(real(raw_h) + i imag(raw_h), activation_bias_h)
        v = LatentHead(x), mixed as irfft(gate_h * rfft(v_h)) along the sequence

    gate_head is one LatentHead whose per-head output holds that head's gate and its slice of the descriptor the WRM
    reads, so queries are never expanded per token. value_head is a LatentHead at full width, so heads mix channels
    through the value latent. Starts at the identity like HeadGate: the real half of the gate bias puts every gate at
    1 + 0j after modReLU and the gate half of the up-projection is shrunk by weight_scale.

    Not included from SpectreAttention: the Toeplitz band, and the per-head LayerNorm on the pooled query.

    Input shape: (batch, sequence_length, hidden_dimension)
    Output shape: (batch, sequence_length, hidden_dimension)
    """

    preserves_shape = True
    cache_names = (
        "mask",
        "total_counts",
        "combined_length",
        "gate_pre_activation",
        "gate",
        "value_transform",
    )

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        num_heads: int = 1,
        query_rank: Optional[int] = None,
        value_rank: Optional[int] = None,
        memory_tokens: int = 0,
        modrelu_bias: float = MODRELU_BIAS,
        use_wrm: bool = True,
        weight_scale: float = 0.1,
    ):
        """
        Parameters
        ----------
        sequence_length : tokens per sample, the axis the FFT runs over
        hidden_dimension : channel width of the input
        num_heads : gates learned in parallel; hidden_dimension must be divisible by it
        query_rank : width of the gate latent c_Q, head_dim if None
        value_rank : width of the value latent, query_rank if None
        memory_tokens : size of an optional learned, persistent context bank, 0 disables it
        modrelu_bias : starting modReLU bias, learned per head and frequency
        use_wrm : refine the output with the Wavelet Refinement Module
        weight_scale : shrink on the gate half of the up-projection at initialisation
        """
        check_range("memory_tokens", memory_tokens, 0)
        head_dimension = check_head_count(hidden_dimension, num_heads)
        super().__init__()
        self.sequence_length = sequence_length
        self.hidden_dimension = hidden_dimension
        self.num_heads = num_heads
        self.head_dimension = head_dimension
        self.query_rank = query_rank or self.head_dimension
        self.value_rank = value_rank or self.query_rank
        self.memory_tokens = memory_tokens
        self.modrelu_bias = modrelu_bias
        self.use_wrm = use_wrm
        self.weight_scale = weight_scale
        self.declare_shapes(
            inputs=((sequence_length, hidden_dimension),),
            outputs=((sequence_length, hidden_dimension),),
        )

        self.fft_length = sequence_length + memory_tokens
        self.num_frequencies = self.fft_length // 2 + 1
        gate_width = 2 * self.num_frequencies

        self.activation_bias = np.full((num_heads, self.num_frequencies), modrelu_bias)
        self.gate_head = LatentHead(
            num_heads,
            gate_width + self.head_dimension,
            self.query_rank,
            hidden_dimension,
        )
        self.gate_head.weights[:, :, :gate_width] *= weight_scale
        self.gate_head.bias[:, : self.num_frequencies] = 1.0 - self.activation_bias
        self.value_head = LatentHead(
            num_heads, self.head_dimension, self.value_rank, hidden_dimension
        )

        names = ("gate_head", "value_head", "activation_bias")
        if memory_tokens:
            self.memory = PersistentMemory(
                memory_tokens=memory_tokens, hidden_dimension=hidden_dimension
            )
            names += ("memory",)
        if use_wrm:
            self.wrm = WaveletRefinementModule(
                input_dimension=hidden_dimension,
                sequence_length=sequence_length,
            )
            names += ("wrm",)
        self.parameter_names = names
        self.zero_gradients()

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
        training_now : unused, kept for the shared signature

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
        counts = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        mask_column = mask[..., None]

        combined = self.memory.prepend(input_data) if memory_tokens else input_data
        combined_length = combined.shape[1]

        latent = self.gate_head.compress(combined)
        values = self.value_head.forward(combined)
        value_masked = values.copy()
        value_masked[:, memory_tokens:] *= mask_column

        total_counts = counts + memory_tokens
        latent_sum = (latent[:, memory_tokens:] * mask_column).sum(axis=1) + latent[
            :, :memory_tokens
        ].sum(axis=1)

        expanded = split_heads(
            self.gate_head.expand(latent_sum / total_counts), self.num_heads
        )
        real, imaginary = np.split(
            expanded[..., : 2 * self.num_frequencies], 2, axis=-1
        )
        gate_pre_activation = real + 1j * imaginary
        gate = mod_relu(gate_pre_activation, self.activation_bias)
        descriptor = merge_heads(expanded[..., 2 * self.num_frequencies :])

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
            self.gate_pre_activation, self.gate, self.value_transform = (
                gate_pre_activation,
                gate,
                value_transform,
            )
        if self.use_wrm:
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

        gradient_activation_bias, raw_gradient = mod_relu_derivative(
            z=self.gate_pre_activation, beta=self.activation_bias, dout=gate_gradient
        )
        self.accumulate_gradient("activation_bias", gradient_activation_bias)
        if descriptor_gradient is None:
            descriptor_part = np.zeros(
                raw_gradient.shape[:2] + (self.head_dimension,),
                dtype=raw_gradient.real.dtype,
            )
        else:
            descriptor_part = split_heads(descriptor_gradient, self.num_heads)
        expanded_gradient = np.concatenate(
            [raw_gradient.real, raw_gradient.imag, descriptor_part], axis=-1
        )
        pooled_gradient = self.gate_head.backward_expand(merge_heads(expanded_gradient))

        per_token = pooled_gradient[:, None, :] / self.total_counts[..., None]
        latent_gradient = np.broadcast_to(
            per_token,
            (
                full_gradient.shape[0],
                self.combined_length,
                self.gate_head.latent_dimension,
            ),
        ).copy()
        latent_gradient[:, memory_tokens:] *= mask_column

        value_gradient = rfft_adjoint(transform_gradient, self.combined_length, axis=1)
        value_gradient[:, memory_tokens:] *= mask_column

        input_gradient = self.gate_head.backward_compress(
            latent_gradient
        ) + self.value_head.backward(value_gradient)
        if memory_tokens:
            input_gradient = self.memory.split_gradient(input_gradient)
        return input_gradient.real

    def __str__(self):
        memory = f", {self.memory_tokens} memory slots" if self.memory_tokens else ""
        return (
            f"SpectreLatentAttention, sequence {self.sequence_length}, hidden {self.hidden_dimension}, "
            f"{self.num_heads} heads, ranks {self.query_rank}/{self.value_rank}{memory}"
        )

    def __repr__(self):
        return self.__str__()


class LatentCompression(Layer):
    """
    c = RMSNorm(x W_down), LatentHead's bottleneck on its own, for a latent that is pooled before heads read it.

    Input shape: (..., hidden_dimension)
    Output shape: (..., latent_dimension)
    """

    parameter_names = ("down", "norm")

    def __init__(self, hidden_dimension: int, latent_dimension: int):
        """
        Parameters
        ----------
        hidden_dimension : width of the input
        latent_dimension : width of the latent it is compressed to
        """
        super().__init__()
        self.hidden_dimension = hidden_dimension
        self.latent_dimension = latent_dimension
        self.down = FullyConnectedLayer(hidden_dimension, latent_dimension, "linear")
        self.norm = RMSNormLayer(latent_dimension)
        self.declare_shapes(inputs=((hidden_dimension,),), outputs=((latent_dimension,),))
        self.zero_gradients()

    def forward(self, input_data: NDArray) -> NDArray:
        return self.norm.forward(self.down.forward(input_data))

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        return self.down.backward(self.norm.backward(incoming_gradient))

    def __str__(self):
        return f"LatentCompression, {self.hidden_dimension} -> {self.latent_dimension}"

    def __repr__(self):
        return self.__str__()


class LatentGate(Layer):
    """
    Every head's spectral gate from one pooled latent.

        raw_h = c W_up[h] + b[h],  split into real | imaginary halves
        gate_h = modReLU(raw_h, activation_bias_h)

    Starts at the identity, like HeadGate.

    Input shape: (batch, latent_dimension)
    Output shape: (batch, num_heads, num_frequencies) complex gate
    """

    parameter_names = ("up", "activation_bias")
    cache_names = ("gate_pre_activation",)

    def __init__(
        self,
        latent_dimension: int,
        num_heads: int,
        num_frequencies: int,
        modrelu_bias: float = MODRELU_BIAS,
        weight_scale: float = 0.1,
    ):
        """
        Parameters
        ----------
        latent_dimension : width of the pooled latent
        num_heads, num_frequencies : layout of the gate
        modrelu_bias : starting modReLU bias, learned per head and frequency
        weight_scale : shrink on W_up at initialisation
        """
        super().__init__()
        self.latent_dimension = latent_dimension
        self.num_heads = num_heads
        self.num_frequencies = num_frequencies
        self.modrelu_bias = modrelu_bias
        self.weight_scale = weight_scale
        self.activation_bias = np.full((num_heads, num_frequencies), modrelu_bias)
        self.up = FullyConnectedLayer(
            latent_dimension, 2 * num_heads * num_frequencies, "linear", initialization_override="lecun"
        )
        self.up.weights *= weight_scale
        split_heads(self.up.bias, num_heads)[..., :num_frequencies] = 1.0 - modrelu_bias
        self.declare_shapes(inputs=((latent_dimension,),), outputs=((num_heads, num_frequencies),))
        self.zero_gradients()

    def forward(self, pooled_latent: NDArray) -> NDArray:
        real, imaginary = np.split(split_heads(self.up.forward(pooled_latent), self.num_heads), 2, axis=-1)
        gate_pre_activation = real + 1j * imaginary
        if self.training:
            self.gate_pre_activation = gate_pre_activation
        return mod_relu(gate_pre_activation, self.activation_bias)

    def backward(self, gate_gradient: NDArray) -> NDArray:
        bias_gradient, raw_gradient = mod_relu_derivative(
            z=self.gate_pre_activation, beta=self.activation_bias, dout=gate_gradient
        )
        self.accumulate_gradient("activation_bias", bias_gradient)
        return self.up.backward(merge_heads(np.concatenate([raw_gradient.real, raw_gradient.imag], axis=-1)))

    def __str__(self):
        return f"LatentGate, {self.latent_dimension} -> {self.num_heads} heads of {self.num_frequencies} complex frequencies"

    def __repr__(self):
        return self.__str__()


class SpectreLatentDecoderAttention(SpectreDecoderAttention):
    """
    Causal companion to SpectreLatentAttention: position t reads only positions <= t.

        c_Q = RMSNorm(x W_DQ) per token
        gate of a chunk = LatentGate(mean of c_Q over memory and the tokens up to the chunk's first)
        v = LatentHead(x), filtered causally by the chunk's gate as in SpectreDecoderAttention

    Training, decoding and the Prefix-FFT cache are SpectreDecoderAttention's; the cache holds queries of query_rank
    numbers per token instead of hidden_dimension. The Toeplitz band and the WRM are not included.

    Usage
    -----
        out = layer.forward(batch_x, mask=batch_mask)
        layer.backward(delta_out)

        layer.eval()
        last = layer.prefill(prompt)
        for _ in range(n_new_tokens):
            last = layer.decode_step(next_token)
    """

    registry_name = "SpectreLatentDecoderAttention"

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        num_heads: int = 1,
        query_rank: Optional[int] = None,
        value_rank: Optional[int] = None,
        memory_tokens: int = 0,
        modrelu_bias: float = MODRELU_BIAS,
        weight_scale: float = 0.1,
        chunk_size: int = 1,
    ):
        """
        Parameters
        ----------
        sequence_length : tokens per sample, the axis the FFT runs over
        hidden_dimension : channel width of the input
        num_heads : gates learned in parallel; hidden_dimension must be divisible by it
        query_rank : width of the gate latent c_Q, head_dim if None
        value_rank : width of the value latent, query_rank if None
        memory_tokens : size of an optional learned, persistent context bank, 0 disables it
        modrelu_bias : starting modReLU bias, learned per head and frequency
        weight_scale : shrink on the gate half of the up-projection at initialisation
        chunk_size : tokens that share one gate; 1 is exact per-token gating
        """
        super().__init__(
            sequence_length=sequence_length,
            hidden_dimension=hidden_dimension,
            num_heads=num_heads,
            memory_tokens=memory_tokens,
            modrelu_bias=modrelu_bias,
            chunk_size=chunk_size,
        )
        self.query_rank = query_rank or self.head_dimension
        self.value_rank = value_rank or self.query_rank
        self.weight_scale = weight_scale
        self.query_projection = LatentCompression(hidden_dimension, self.query_rank)
        self.value_projection = LatentHead(num_heads, self.head_dimension, self.value_rank, hidden_dimension)
        self.head_gate = LatentGate(self.query_rank, num_heads, self.num_frequencies, modrelu_bias, weight_scale)
        self.zero_gradients()

    @property
    def query_dimension(self) -> int:
        return self.query_rank

    def project_tokens(self, tokens: NDArray) -> tuple[NDArray, NDArray]:
        return self.query_projection.forward(tokens), self.value_projection.forward(tokens)

    def __str__(self):
        memory = f", {self.memory_tokens} memory slots" if self.memory_tokens else ""
        return (
            f"SpectreLatentDecoderAttention, sequence {self.sequence_length}, hidden {self.hidden_dimension}, "
            f"{self.num_heads} heads, ranks {self.query_rank}/{self.value_rank}, chunks of {self.chunk_size}{memory}"
        )


class SpectreBottleneckBlock(Layer):
    """
    SPECTRE mixing on a patch-and-channel bottleneck: the FFT runs over a downscaled sequence of low-rank tokens.

        z = RMSNorm(conv1d(x))                          (batch, tokens, rank), kernel = stride = patch_size
        gate_h = modReLU(mean_tokens(z) W_G[h] + b)     one gate per head over the tokens' own frequencies
        v_h = z W_V[h] + b                              (batch, tokens, head_dimension)
        y_h = irfft(gate_h * rfft(v_h)) over tokens
        out = transposed conv1d(y)                      (batch, sequence, hidden), when expand

    The patch convolution is PatchTokenizer followed by a dense layer (patch_size * hidden -> rank), the transposed
    convolution a dense layer (num_heads * head_dimension -> patch_size * hidden) followed by the inverse tokenizer.
    Spectra sit on the common grid of fft_utilities, base_length = (tokens + memory) * patch_size base samples, so
    frequencies[j] is the same physical frequency for every patch size. A patch is real when it holds any real
    position; padded positions are zeroed before the convolution and in the expanded output. Starts at the identity
    gate like SpectreLatentAttention.

    Encoder only: patches mix positions, so causality does not hold.

    Input shape: (batch, sequence_length, hidden_dimension)
    Output shape: (batch, sequence_length, hidden_dimension) when expand, else (batch, tokens, num_heads * head_dimension)
    """

    cache_names = (
        "mask",
        "token_mask",
        "total_counts",
        "gate_pre_activation",
        "gate",
        "value_transform",
    )

    def __init__(
        self,
        sequence_length: int,
        hidden_dimension: int,
        patch_size: int,
        rank: int,
        num_heads: int = 1,
        head_dimension: Optional[int] = None,
        memory_tokens: int = 0,
        expand: bool = True,
        modrelu_bias: float = MODRELU_BIAS,
        weight_scale: float = 0.1,
    ):
        """
        Parameters
        ----------
        sequence_length : positions per sample, a multiple of patch_size
        hidden_dimension : channel width of the input
        patch_size : positions per token, the convolution's kernel and stride
        rank : channel width of the token latent
        num_heads : gates learned in parallel
        head_dimension : width of each head's values, rank // num_heads if None
        memory_tokens : learned latent tokens ahead of the patches, 0 disables them
        expand : project back up to (sequence_length, hidden_dimension); False returns the mixed tokens
        modrelu_bias : starting modReLU bias, learned per head and frequency
        weight_scale : shrink on the gate projection at initialisation
        """
        check_divides("patch_size", patch_size, "sequence_length", sequence_length)
        if head_dimension is None:
            check_divides("num_heads", num_heads, "rank", rank)
        check_range("memory_tokens", memory_tokens, 0)
        super().__init__()
        self.sequence_length = sequence_length
        self.hidden_dimension = hidden_dimension
        self.patch_size = patch_size
        self.rank = rank
        self.num_heads = num_heads
        self.head_dimension = head_dimension or rank // num_heads
        self.memory_tokens = memory_tokens
        self.expand = expand
        self.modrelu_bias = modrelu_bias
        self.weight_scale = weight_scale

        self.num_tokens = sequence_length // patch_size
        self.fft_length = self.num_tokens + memory_tokens
        self.base_length = self.fft_length * patch_size
        self.num_frequencies = self.fft_length // 2 + 1
        self.frequencies = fft_utilities.frequencies(self.base_length)[
            : self.num_frequencies
        ]
        inner = num_heads * self.head_dimension

        self.preserves_shape = expand
        self.consumes_mask = not expand
        output_shape = (
            (sequence_length, hidden_dimension) if expand else (self.num_tokens, inner)
        )
        self.declare_shapes(
            inputs=((sequence_length, hidden_dimension),), outputs=(output_shape,)
        )

        self.patches = PatchTokenizer(patch_size)
        self.embed = FullyConnectedLayer(patch_size * hidden_dimension, rank, "linear")
        self.norm = RMSNormLayer(rank)
        self.activation_bias = np.full((num_heads, self.num_frequencies), modrelu_bias)
        self.gate_projection = FullyConnectedLayer(
            rank, num_heads * 2 * self.num_frequencies, "linear"
        )
        gate_weights = self.gate_projection.weights.reshape(
            rank, num_heads, 2 * self.num_frequencies
        )
        gate_weights *= weight_scale
        gate_bias = self.gate_projection.bias.reshape(
            num_heads, 2 * self.num_frequencies
        )
        gate_bias[:, : self.num_frequencies] = 1.0 - self.activation_bias
        self.value_projection = FullyConnectedLayer(rank, inner, "linear")

        names = (
            "embed",
            "norm",
            "gate_projection",
            "value_projection",
            "activation_bias",
        )
        if memory_tokens:
            self.memory = PersistentMemory(
                memory_tokens=memory_tokens, hidden_dimension=rank
            )
            names += ("memory",)
        if expand:
            self.unembed = FullyConnectedLayer(
                inner, patch_size * hidden_dimension, "linear"
            )
            self.unpatches = PatchTokenizer(patch_size, inverse=True)
            names += ("unembed",)
        self.parameter_names = names
        self.zero_gradients()

    def token_mask_from(self, mask: NDArray) -> NDArray:
        """(batch, sequence_length) position mask -> (batch, tokens), 1 where a patch holds any real position"""
        return (
            mask.reshape(mask.shape[0], self.num_tokens, self.patch_size).max(axis=-1)
            > 0
        ).astype(mask.dtype)

    def forward(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence_length, hidden_dimension)
        mask : (batch, sequence_length), 1 for a real position and 0 for padding

        Returns
        -------
        (batch, sequence_length, hidden_dimension) when expand, else (batch, tokens, num_heads * head_dimension)
        """
        check_shape("input_data", input_data, (None, self.sequence_length, self.hidden_dimension))
        memory_tokens = self.memory_tokens
        # keep recast
        mask = (
            mask
            if mask is not None
            else np.ones(input_data.shape[:2], dtype=input_data.dtype)
        )
        token_mask = self.token_mask_from(mask)
        token_column = token_mask[..., None]

        tokens = self.norm.forward(
            self.embed.forward(self.patches.forward(input_data * mask[..., None]))
        )
        if memory_tokens:
            tokens = self.memory.prepend(tokens)

        total_counts = token_mask.sum(axis=1, keepdims=True) + memory_tokens
        pooled = (tokens[:, memory_tokens:] * token_column).sum(axis=1) + tokens[
            :, :memory_tokens
        ].sum(axis=1)
        raw = split_heads(
            self.gate_projection.forward(pooled / np.maximum(total_counts, 1.0)),
            self.num_heads,
        )
        real, imaginary = np.split(raw, 2, axis=-1)
        gate_pre_activation = real + 1j * imaginary
        gate = mod_relu(gate_pre_activation, self.activation_bias)

        values = self.value_projection.forward(tokens).copy()
        values[:, memory_tokens:] *= token_column
        value_transform = fft_utilities.rfft(
            values, axis=1, spacing=self.patch_size, base_length=self.base_length
        )
        own = value_transform[:, : self.num_frequencies]
        gated = value_transform.copy()
        gated[:, : self.num_frequencies] = merge_heads(
            split_heads(own, self.num_heads) * align_gate(gate)
        )
        mixed = fft_utilities.irfft(
            gated, axis=1, spacing=self.patch_size, base_length=self.base_length
        )
        mixed = mixed[:, memory_tokens:]

        if self.training:
            self.mask, self.token_mask, self.total_counts = (
                mask,
                token_mask,
                total_counts,
            )
            self.gate_pre_activation, self.gate, self.value_transform = (
                gate_pre_activation,
                gate,
                value_transform,
            )
        if not self.expand:
            return mixed * token_column
        return self.unpatches.forward(self.unembed.forward(mixed), mask=mask)

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        memory_tokens = self.memory_tokens
        token_column = self.token_mask[..., None]
        batch = incoming_gradient.shape[0]
        if self.expand:
            mixed_gradient = self.unembed.backward(
                self.unpatches.backward(incoming_gradient)
            )
        else:
            mixed_gradient = incoming_gradient * token_column

        full_gradient = np.zeros(
            (batch, self.fft_length, mixed_gradient.shape[-1]),
            dtype=mixed_gradient.dtype,
        )
        full_gradient[:, memory_tokens:] = mixed_gradient
        gated_gradient = split_heads(
            irfft_adjoint(full_gradient, self.fft_length, axis=1), self.num_heads
        )
        own = self.value_transform[:, : self.num_frequencies] / self.patch_size
        transform_gradient = merge_heads(
            gated_gradient * np.conj(align_gate(self.gate))
        )
        gate_gradient = np.transpose(
            np.sum(gated_gradient * np.conj(split_heads(own, self.num_heads)), axis=-1),
            (0, 2, 1),
        )

        gradient_activation_bias, raw_gradient = mod_relu_derivative(
            z=self.gate_pre_activation, beta=self.activation_bias, dout=gate_gradient
        )
        self.accumulate_gradient("activation_bias", gradient_activation_bias)
        raw_flat = merge_heads(
            np.concatenate([raw_gradient.real, raw_gradient.imag], axis=-1)
        )
        pooled_gradient = self.gate_projection.backward(raw_flat) / np.maximum(
            self.total_counts, 1.0
        )

        value_gradient = rfft_adjoint(transform_gradient, self.fft_length, axis=1)
        value_gradient[:, memory_tokens:] *= token_column
        token_gradient = self.value_projection.backward(value_gradient)
        token_gradient[:, memory_tokens:] += pooled_gradient[:, None, :] * token_column
        token_gradient[:, :memory_tokens] += pooled_gradient[:, None, :]

        if memory_tokens:
            token_gradient = self.memory.split_gradient(token_gradient)
        patch_gradient = self.embed.backward(self.norm.backward(token_gradient))
        return self.patches.backward(patch_gradient) * self.mask[..., None]

    def __str__(self):
        memory = f", {self.memory_tokens} memory slots" if self.memory_tokens else ""
        shape = "expanded" if self.expand else "tokens out"
        return (
            f"SpectreBottleneckBlock, sequence {self.sequence_length}, hidden {self.hidden_dimension}, "
            f"patch {self.patch_size} -> {self.num_tokens} tokens of rank {self.rank}, "
            f"{self.num_heads} heads of {self.head_dimension}{memory}, {shape}"
        )

    def __repr__(self):
        return self.__str__()
