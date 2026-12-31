from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models import activations
from polyergalio.models.activations import (
    DERIVATIVE_INPUTS,
    mod_relu,
    mod_relu_derivative,
)
from polyergalio.models.constants import DESCRIPTOR_EPS, MODRELU_BIAS
from polyergalio.models.layers.basic_layers import (
    RNG,
    FullyConnectedLayer,
    Layer,
    RMSNormLayer,
)
from polyergalio.models.weight_initialization import get_weight_init
from polyergalio.models.validation import check_divides, check_range


# -------------head layout funcs----------------------------------
def check_head_count(hidden_dimension: int, num_heads: int) -> int:
    """
    Assert that num_heads splits hidden_dimension into equal heads.

    Returns
    -------
    the width of each head, hidden_dimension // num_heads
    """
    check_divides("num_heads", num_heads, "hidden_dimension", hidden_dimension)
    return hidden_dimension // num_heads


def resolve_head_dimension(hidden_dimension: int, num_heads: int, head_dimension: Optional[int] = None) -> int:
    """
    The width of each head: head_dimension when given, else an equal split of hidden_dimension (see check_head_count).
    """
    if head_dimension is None:
        return check_head_count(hidden_dimension, num_heads)
    check_range("num_heads", num_heads, 1)
    return head_dimension


def split_heads(array: NDArray, num_heads: int) -> NDArray:
    """(..., hidden) -> (..., num_heads, head_dim), any number of leading axes"""
    return array.reshape(*array.shape[:-1], num_heads, array.shape[-1] // num_heads)


def merge_heads(array: NDArray) -> NDArray:
    """(..., num_heads, head_dim) -> (..., hidden), any number of leading axes"""
    return array.reshape(*array.shape[:-2], array.shape[-2] * array.shape[-1])


def align_gate(gate: NDArray) -> NDArray:
    """(batch, num_heads, frequency) -> (batch, frequency, num_heads, 1), broadcasting over split_heads"""
    return np.transpose(gate, (0, 2, 1))[..., None]


def broadcast_valid(valid, batch: int, steps: int) -> NDArray:
    """bool, (batch,) or (batch, steps) validity -> (batch, steps) bools"""
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim == 1:
        valid = valid[:, None]
    return np.broadcast_to(valid, (batch, steps))


def to_head_batches(array: NDArray, num_heads: int, width: int) -> NDArray:
    """
    (..., num_heads * width) or (..., num_heads, width) -> (num_heads, rows, width) for a batched matmul
    Made contiguous FIRST - take a strided view to keep values dense and support faster ops
    """
    return np.ascontiguousarray(array).reshape(-1, num_heads, width).transpose(1, 0, 2)


def shift_frequencies(array: NDArray, offset: int) -> NDArray:
    """shift along the last (frequency) axis, zero padded"""
    out = np.zeros_like(array)
    if offset > 0:
        out[..., offset:] = array[..., :-offset]
    elif offset < 0:
        out[..., :offset] = array[..., -offset:]
    else:
        out[...] = array
    return out


class DenseHead(Layer):
    """
    Batched per-head dense layer: FullyConnectedLayer with a head axis. Each head owns an independent (ni, no) map over
        its own slice of the input.  A 'vanilla' implementation of attention head

        y_h = activation(x[head_target] @ W_head + bias_head) for each attention_head

    Backward needs the input and whichever of z and output the activation's derivative reads (none for linear).
    These values are kept when training

    Input shape: (..., num_heads * ni)
    Output shape: (..., num_heads * no)
    """

    parameter_names = ("weights", "bias")
    cache_names = ("input", "z", "output")

    def __init__(
        self,
        num_heads: int,
        input_dimension: int,
        output_dimension: int,
        activation_type: str = "linear",
        initialization: Optional[str] = None,
        initialization_kwargs: Optional[dict] = None,
    ):
        """
        Parameters
        ----------
        num_heads: independent maps, one per head
        input_dimension: the input width of a single head
        output_dimension: output width of each head
        activation_type: activation applied per head, e.g. softmax normalises within a head
        initialization: any WEIGHT_INIT_DISPATCHER name, the activation's rule if None
        initialization_kwargs: keyword arguments bound to the initializer
        """
        super().__init__()
        self.num_heads = num_heads
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension

        self.initialization = initialization
        self.initialization_kwargs = dict(initialization_kwargs or {})

        self.activation_type = activation_type
        self.activation_function = activations.activation_dictionary[activation_type]
        self.activation_derivative = activations.derivative_dictionary[activation_type]

        self.derivative_inputs = DERIVATIVE_INPUTS[activation_type]
        self.declare_shapes(
            inputs=((num_heads * input_dimension,),),
            outputs=((num_heads * output_dimension,),),
        )

        initializer = get_weight_init(
            initialization or activation_type, **self.initialization_kwargs
        )
        self.weights = np.stack(
            [
                initializer(RNG, ni=input_dimension, no=output_dimension)
                for _ in range(num_heads)
            ]
        )
        self.bias = np.zeros((num_heads, output_dimension))
        self.zero_gradients()

    def distribute_to_heads(self, input_data: NDArray) -> NDArray:
        """(..., num_heads * ni) -> (..., num_heads, no), before the activation"""
        # to_head_batches MUST be run to insure C-ordered values
        heads = to_head_batches(input_data, self.num_heads, self.input_dimension)
        z = np.add(
            np.matmul(heads, self.weights).transpose(1, 0, 2), self.bias, order="C"
        )
        return z.reshape(*input_data.shape[:-1], self.num_heads, self.output_dimension)

    def project(self, input_data: NDArray) -> NDArray:
        """the full map without caching, for decoding"""
        return merge_heads(
            self.activation_function(self.distribute_to_heads(input_data))
        )

    def forward(self, input_data: NDArray) -> NDArray:
        """
        Parameters
        ----------
        input_data: array[num_samples, sequence_length, input_dimension]

        Returns
        -------
        array[num_samples, num_heads, output_dimension] merged outputs
        """
        inputs = np.ascontiguousarray(input_data)
        z = self.distribute_to_heads(inputs)
        output = self.activation_function(z)
        if self.training:
            self.input = inputs
            self.z = z if "z" in self.derivative_inputs else None
            self.output = output if "output" in self.derivative_inputs else None
        return merge_heads(output)

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        delta = self.activation_derivative(
            self.output, self.z, split_heads(incoming_gradient, self.num_heads)
        )
        inputs = to_head_batches(self.input, self.num_heads, self.input_dimension)
        deltas = to_head_batches(delta, self.num_heads, self.output_dimension)

        self.accumulate_gradient("weights", np.matmul(inputs.transpose(0, 2, 1), deltas))
        self.accumulate_gradient("bias", deltas.sum(axis=1))
        input_gradient = np.matmul(deltas, self.weights.transpose(0, 2, 1)).transpose(
            1, 0, 2
        )
        return merge_heads(
            input_gradient.reshape(
                *delta.shape[:-2], self.num_heads, self.input_dimension
            )
        )

    def __str__(self):
        return f"DenseHead, {self.num_heads} heads of {self.input_dimension} -> {self.output_dimension}, {self.activation_type}"

    def __repr__(self):
        return self.__str__()


class HeadProjection(DenseHead):
    """
    Independent (head_dim, head_dim) linear map per head
    a block-diagonal projection of the hidden axis: SPECTRE's per-head W(q) and W(v). A linear, square DenseHead.

    Input shape: (..., num_heads * head_dim)
    Output shape: (..., num_heads * head_dim)
    """

    preserves_shape = True

    def __init__(
        self,
        num_heads: int,
        head_dimension: int,
        initialization: str = "lecun",
        initialization_kwargs: Optional[dict] = None,
    ):
        """
        Parameters
        ----------
        num_heads : independent maps, one per head
        head_dimension : width of each head's slice of the hidden axis
        initialization : any WEIGHT_INIT_DISPATCHER name, drawn independently per head
        initialization_kwargs : keyword arguments bound to the initializer
        """
        super().__init__(
            num_heads,
            head_dimension,
            head_dimension,
            activation_type="linear",
            initialization=initialization,
            initialization_kwargs=initialization_kwargs,
        )
        self.head_dimension = head_dimension
        self.hidden_dimension = num_heads * head_dimension

    def __str__(self):
        return f"HeadProjection, {self.num_heads} heads of {self.head_dimension} -> {self.head_dimension}"


class HeadGate(Layer):
    """
    SPECTRE's per-head spectral gate, from pooled query to activated gate. Each head uses a layernorm of its own pooled
    query over head_dim, maps it through its own two-layer dense network to one complex value per frequency.
        optionally mixes neighbouring frequencies with a Toeplitz band
        then applies modReLU nonlinear transform (support for complex numbers)

        W1(hidden_layer), W2(output_layer)
        raw_h = W2_h relu(W1_h LN_h(mean_q_h) + b1_h) + b2_h,  split into real | imaginary halves
        gate_h = modReLU(raw_h + band_h * raw_h, activation_bias_h)

    Two DenseHead layers, hidden_layer (W1, b1, relu) and output_layer (W2, b2, linear).
    Heads are independent (no shared weights)

    Starts at the identity and W2(output_layer) is shrunk so content moves the gate gradually.

    Input shape: (batch, num_heads * head_dim) pooled query
    Output shape: (batch, num_heads, num_frequencies) complex gate
    """

    cache_names = ("std", "x_norm", "normed", "gate_raw", "gate_pre_activation")

    def __init__(
        self,
        num_heads: int,
        head_dimension: int,
        num_frequencies: int,
        gate_dimension: int,
        modrelu_bias: float = MODRELU_BIAS,
        band_radius: int = 0,
        weight_scale: float = 0.1,
        hidden_initialization: str = "relu",
        output_initialization: str = "lecun",
    ):
        """
        Parameters
        ----------
        num_heads, head_dimension : head layout of the pooled query
        num_frequencies : gate entries per head
        gate_dimension : width of each head's hidden layer
        modrelu_bias : starting modReLU bias, learned per head and frequency
        band_radius : radius r of the Toeplitz band update, 2r+1 complex taps per head; 0 disables it
        weight_scale : shrink on W2 at initialisation (values at 0.1 help reduce initial random bias)
        hidden_initialization : WEIGHT_INIT_DISPATCHER name for W1
        output_initialization : WEIGHT_INIT_DISPATCHER name for W2 (weight_scale applied AFTER init)
        """
        assert band_radius >= 0, (
            f"band_radius must be zero or positive, got {band_radius}. A "
            "negative radius produces no taps and silently disables the gate."
        )
        super().__init__()
        self.num_heads = num_heads
        self.head_dimension = head_dimension
        self.num_frequencies = num_frequencies
        self.gate_dimension = gate_dimension

        self.DESCRIPTOR_EPS = DESCRIPTOR_EPS

        self.modrelu_bias = modrelu_bias
        self.band_radius = band_radius
        self.weight_scale = weight_scale

        self.hidden_initialization = hidden_initialization
        self.output_initialization = output_initialization
        self.declare_shapes(
            inputs=((num_heads * head_dimension,),),
            outputs=((num_heads, num_frequencies),),
        )

        self.activation_bias = np.full((num_heads, num_frequencies), modrelu_bias)

        # building parameters --------
        self.gamma = np.ones((num_heads, head_dimension))
        self.beta = np.zeros((num_heads, head_dimension))
        self.hidden_layer = DenseHead(
            num_heads,
            head_dimension,
            gate_dimension,
            activation_type="relu",
            initialization=hidden_initialization,
        )
        self.output_layer = DenseHead(
            num_heads,
            gate_dimension,
            2 * num_frequencies,
            activation_type="linear",
            initialization=output_initialization,
        )
        self.output_layer.weights *= weight_scale
        self.output_layer.bias[:, :num_frequencies] = 1.0 - self.activation_bias

        self.band_offsets = tuple(range(-band_radius, band_radius + 1))
        # every `tap` acts on all frequency bins at once, so its gradient grows with sequence length. Scaling taps by
        # 1/sqrt(num_frequencies) keeps their step size less influenced by frequency count
        self.band_scale = 1.0 / np.sqrt(num_frequencies)
        names = ("gamma", "beta", "activation_bias", "hidden_layer", "output_layer")
        if band_radius:
            self.band_taps = np.zeros(
                (num_heads, len(self.band_offsets)), dtype=complex
            )
            names += ("band_taps",)
        self.parameter_names = names
        self.zero_gradients()

    def band_update(self, gate: NDArray) -> NDArray:
        """gate plus its band-tap mix of neighbouring frequencies"""
        banded = np.zeros_like(gate)
        for index, offset in enumerate(self.band_offsets):
            banded += (
                self.band_scale
                * self.band_taps[:, index, None]
                * shift_frequencies(gate, offset)
            )
        return gate + banded

    def forward(self, pooled_query: NDArray, keep_descriptor: bool = True) -> NDArray:
        """
        Parameters
        ----------
        pooled_query: array[num_samples, hidden] -  mean query, heads laid out along the hidden axis
        keep_descriptor: bool - hold the normalized query for the descriptor property; False when nothing reads it

        Returns
        -------
        array[num_samples, num_heads, num_frequencies] - activated complex gate
        """
        heads = split_heads(pooled_query, self.num_heads)
        centred = heads - heads.mean(axis=-1, keepdims=True)
        std = np.sqrt(np.mean(centred**2, axis=-1, keepdims=True) + self.DESCRIPTOR_EPS)
        x_norm = centred / std
        normed = self.gamma * x_norm + self.beta
        self.normed = normed if keep_descriptor else None

        hidden = self.hidden_layer.forward(merge_heads(normed))
        projection = split_heads(self.output_layer.forward(hidden), self.num_heads)

        real, imaginary = np.split(projection, 2, axis=-1)
        gate_raw = real + 1j * imaginary
        gate_pre_activation = (
            self.band_update(gate_raw) if self.band_radius else gate_raw
        )
        if self.training:
            self.std = std
            self.x_norm = x_norm
            self.gate_pre_activation = gate_pre_activation
            self.gate_raw = gate_raw if self.band_radius else None
        return mod_relu(gate_pre_activation, self.activation_bias)

    @property
    def descriptor(self) -> NDArray:
        """(batch, hidden) per-head normalised pooled query, the conditioning the WRM reads; set by forward(keep_descriptor=True)"""
        return merge_heads(self.normed)

    def backward(
        self, gate_gradient: NDArray, descriptor_gradient: Optional[NDArray] = None
    ) -> NDArray:
        """
        Parameters
        ----------
        gate_gradient : (batch, num_heads, num_frequencies) complex, dL/dRe + i dL/dIm
        descriptor_gradient : (batch, hidden) gradient reaching the descriptor from elsewhere (the WRM)

        Returns
        -------
        (batch, hidden) gradient on the pooled query
        """
        gradient_activation_bias, raw_gradient = mod_relu_derivative(
            z=self.gate_pre_activation, beta=self.activation_bias, dout=gate_gradient
        )
        self.accumulate_gradient("activation_bias", gradient_activation_bias)
        if self.band_radius:
            self.accumulate_gradient(
                "band_taps",
                np.stack(
                    [
                        self.band_scale
                        * np.sum(
                            raw_gradient
                            * np.conj(shift_frequencies(self.gate_raw, offset)),
                            axis=(0, 2),
                        )
                        for offset in self.band_offsets
                    ],
                    axis=-1,
                ),
            )
            banded_gradient = raw_gradient.copy()
            for index, offset in enumerate(self.band_offsets):
                banded_gradient += (
                    self.band_scale
                    * np.conj(self.band_taps[:, index, None])
                    * shift_frequencies(raw_gradient, -offset)
                )
            raw_gradient = banded_gradient

        projection_gradient = np.concatenate(
            [raw_gradient.real, raw_gradient.imag], axis=-1
        )
        hidden_gradient = self.output_layer.backward(merge_heads(projection_gradient))
        normed_gradient = split_heads(
            self.hidden_layer.backward(hidden_gradient), self.num_heads
        )

        if descriptor_gradient is not None:
            normed_gradient = normed_gradient + split_heads(
                descriptor_gradient, self.num_heads
            )

        self.accumulate_gradient("gamma", np.sum(normed_gradient * self.x_norm, axis=0))
        self.accumulate_gradient("beta", normed_gradient.sum(axis=0))

        x_gradient = normed_gradient * self.gamma
        heads_gradient = (
            x_gradient
            - x_gradient.mean(axis=-1, keepdims=True)
            - self.x_norm * np.mean(x_gradient * self.x_norm, axis=-1, keepdims=True)
        ) / self.std
        return merge_heads(heads_gradient)

    def __str__(self):
        band = f", band radius {self.band_radius}" if self.band_radius else ""
        return (
            f"HeadGate, {self.num_heads} heads of {self.head_dimension} -> {self.gate_dimension} -> "
            f"{self.num_frequencies} complex frequencies{band}"
        )

    def __repr__(self):
        return self.__str__()


class LatentHead(Layer):
    """
    Per-head projection through a shared low-rank latent space representation -
    Multiheaded Latent Attention's bottleneck compression in place of dense connection

        c = RMSNorm(x W_down)
            (..., rank), one latent for all heads
        y_h = c W_up[h] + b[h]
            (..., head_dimension), independent per head

    In Latent Attention, every head reads the same latent of the whole input,
    So heads mix channels through the bottleneck

    Compress and expand are public so a caller can pool, cache or reuse the latent:
        pooling c and expanding once equals expanding every token and pooling.

    Input shape: (..., hidden_dimension)
    Output shape: (..., num_heads * head_dimension)
    """

    parameter_names = ("down", "norm", "weights", "bias")
    cache_names = ("latent",)

    def __init__(
        self,
        num_heads: int,
        head_dimension: int,
        latent_dimension: int,
        hidden_dimension: Optional[int] = None,
        initialization: str = "lecun",
        initialization_kwargs: Optional[dict] = None,
    ):
        """
        Parameters
        ----------
        num_heads: independent up-projections, one per head
        head_dimension: width of each head's output
        latent_dimension : width of the shared latent (aka RANK)
        hidden_dimension : width of the input, num_heads * head_dimension if None
        initialization : any WEIGHT_INIT_DISPATCHER name, drawn independently per head for the up-projection
        initialization_kwargs : keyword arguments bound to the initializer
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dimension = head_dimension
        self.latent_dimension = latent_dimension
        self.hidden_dimension = hidden_dimension or num_heads * head_dimension
        self.initialization = initialization
        self.initialization_kwargs = dict(initialization_kwargs or {})
        self.declare_shapes(
            inputs=((self.hidden_dimension,),), outputs=((num_heads * head_dimension,),)
        )

        self.down = FullyConnectedLayer(
            self.hidden_dimension, latent_dimension, "linear"
        )
        self.norm = RMSNormLayer(latent_dimension)
        initializer = get_weight_init(initialization, **self.initialization_kwargs)
        self.weights = np.stack(
            [
                initializer(RNG, ni=latent_dimension, no=head_dimension)
                for _ in range(num_heads)
            ]
        )
        self.bias = np.zeros((num_heads, head_dimension))
        self.zero_gradients()

    def flat_weights(self) -> NDArray:
        """(latent_dimension, num_heads * head_dimension), the per-head up-projections side by side"""
        return self.weights.transpose(1, 0, 2).reshape(self.latent_dimension, -1)

    def compress(self, input_data: NDArray) -> NDArray:
        """(..., latent_dimension) latent every head reads"""
        return self.norm.forward(self.down.forward(input_data))

    def expand(self, latent: NDArray) -> NDArray:
        """(..., num_heads * head_dimension) head outputs from a latent"""
        if self.training:
            self.latent = latent
        return latent @ self.flat_weights() + self.bias.reshape(-1)

    def forward(self, input_data: NDArray) -> NDArray:
        return self.expand(self.compress(input_data))

    def backward_expand(self, incoming_gradient: NDArray) -> NDArray:
        """Gradient with respect to the latent given to expand"""
        flat_delta = incoming_gradient.reshape(-1, self.num_heads * self.head_dimension)
        flat_gradient = self.latent.reshape(-1, self.latent_dimension).T @ flat_delta
        self.accumulate_gradient("weights", flat_gradient.reshape(self.latent_dimension, self.num_heads, self.head_dimension).transpose(1, 0, 2))
        self.accumulate_gradient("bias", flat_delta.sum(axis=0).reshape(self.num_heads, self.head_dimension))
        return incoming_gradient @ self.flat_weights().T

    def backward_compress(self, latent_gradient: NDArray) -> NDArray:
        """Gradient with respect to the input given to compress"""
        return self.down.backward(self.norm.backward(latent_gradient))

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        return self.backward_compress(self.backward_expand(incoming_gradient))

    def __str__(self):
        return f"LatentHead, {self.hidden_dimension} -> latent_dimension {self.latent_dimension} -> {self.num_heads} heads of {self.head_dimension}"

    def __repr__(self):
        return self.__str__()
