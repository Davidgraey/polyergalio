"""
Exercise: the contents of basal_layers rebuilt on BasalEstimator.

RNG is a module-level stand-in for the global generator.
"""
from abc import ABC
from typing import Optional

import numpy as np
from numpy.typing import NDArray

import polyergalio.models.activations as activations
from polyergalio.base_model import BasalEstimator
from polyergalio.models.constants import EPSILON
from polyergalio.models.weight_initialization import get_weight_init
from polyergalio.models.utilities import reduce_to_shape
from polyergalio.models.validation import check_range
from polyergalio.utilities import init_standardize, standardize, unstandardize, update_running_standardize

RNG = np.random.default_rng()


class Layer(BasalEstimator, ABC):
    """
    An estimator that maps arrays to arrays and keeps forward-pass values for backward().

    Caches are named in cache_names; purge() clears them, and every sublayer's. Caches start as None.
    """
    cache_names: tuple[str, ...] = ()
    declarations: tuple[str, ...] = BasalEstimator.declarations + ("cache_names",)

    def __init__(self):
        super().__init__()
        for name in self.cache_names:
            setattr(self, name, None)

    def accumulate_gradient(self, name: str, new_gradient: NDArray) -> None:
        """
        Add new_gradient to gradient_<name>, or set it when that is None.

        Parameters
        ----------
        name : parameter name, e.g. "weights"
        new_gradient : gradient from the current backward pass
        """
        gradient_name = f"gradient_{name}"
        gradient = getattr(self, gradient_name)
        setattr(self, gradient_name, new_gradient if gradient is None else gradient + new_gradient)


class FullyConnectedLayer(Layer):
    """ activation(x @ weights + bias) """
    parameter_names = ("weights", "bias")
    cache_names = ("input", "output", "z", "in_shape")

    def __init__(self,
                 input_dimension: int,
                 output_dimension: int,
                 activation_type: str,
                 is_output: bool = False,
                 initialization_override: Optional[str] = None,
                 initialization_kwargs: Optional[dict] = None,
                 ):
        """
        Parameters
        ----------
        input_dimension : number of input units
        output_dimension : number of output units
        activation_type : name of an activation, 'linear', 'sigmoid', 'tanh', etc.
        is_output : marks the final layer of a network
        initialization_override : weight initializer name, used instead of the activation's default
        initialization_kwargs : keyword arguments bound to the initializer, e.g. {"std": 0.01}
        """
        super().__init__()
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.activation_type = activation_type
        self.is_output = is_output
        self.initialization_override = initialization_override
        self.initialization_kwargs = dict(initialization_kwargs or {})

        initializer = get_weight_init(
            initialization_override or activation_type, **self.initialization_kwargs
        )
        self.weights: NDArray = initializer(RNG, ni=input_dimension, no=output_dimension)
        self.bias: NDArray = np.zeros((1, output_dimension))
        self.declare_shapes(inputs=((input_dimension,),), outputs=((output_dimension,),))
        self.zero_gradients()

    @property
    def shape(self) -> tuple:
        return self.weights.shape

    def forward(self,
                incoming_x: NDArray,
                forced_activation: Optional[str] = None,
                mask: Optional[NDArray] = None,
                ) -> NDArray:
        """
        Parameters
        ----------
        incoming_x : (..., ni) input, already standardized if called for
        forced_activation : activation name used instead of activation_type
        mask : unused; every row is projected independently, kept for pass-through compatibility with the graph

        Returns
        -------
        (..., no) activated projection of the input
        """
        name = forced_activation or self.activation_type
        activation = activations.activation_dictionary[name]
        in_shape = incoming_x.shape
        inputs = incoming_x.reshape(-1, in_shape[-1])
        z = inputs @ self.weights
        z += self.bias
        output = activation(z)
        if self.training:
            kept = activations.DERIVATIVE_INPUTS[name]
            self.in_shape = in_shape
            self.input = inputs
            self.z = z if "z" in kept else None
            self.output = output if "output" in kept else None
        return output.reshape(*in_shape[:-1], -1)

    def backward(self,
                 incoming_grad: NDArray,
                 forced_activation: Optional[str] = None
                 ) -> NDArray:
        """
        Parameters
        ----------
        incoming_grad : gradient with respect to this layer's output
        forced_activation : activation name used instead of activation_type; match the one given to forward

        Returns
        -------
        gradient with respect to this layer's input
        """
        derivative = activations.derivative_dictionary[forced_activation or self.activation_type]
        delta = incoming_grad.reshape(-1, incoming_grad.shape[-1])
        delta = derivative(self.output, self.z, delta)

        self.accumulate_gradient("weights", self.input.T @ delta)
        self.accumulate_gradient("bias", delta.sum(axis=0, keepdims=True))

        final_grad = delta @ self.weights.T
        return final_grad.reshape(*self.in_shape[:-1], -1)

    def __str__(self):
        return f"Layer of {self.activation_type}, shaped {self.shape} -- output is {self.is_output}"

    def __repr__(self):
        return f"{self.shape}, using {self.activation_type}"


class DropoutLayer(Layer):
    """Hinton style or simple bool mask dropout, active only in training mode."""
    preserves_shape = True
    cache_names = ("mask",)

    def __init__(self,
                 dropout_prob: float = 0.5,
                 use_rescale: bool = False
                 ):
        """
        Parameters
        ----------
        dropout_prob : chance each element is zeroed, strictly between 0 and 1
        use_rescale : scale kept elements by 1 / keep_prob, so the expected activation is unchanged
        """
        super().__init__()
        assert (dropout_prob > 0.0) and (dropout_prob < 1.0)
        self.dropout_prob = dropout_prob
        self.use_rescale = use_rescale

    @property
    def keep_prob(self) -> float:
        return 1 - self.dropout_prob

    def forward(self,
                incoming_x: NDArray,
                mask: Optional[NDArray] = None,
                ) -> NDArray:
        """
        Parameters
        ----------
        incoming_x : any shape
        mask : unused; dropout is applied per element regardless of padding, kept for pass-through compatibility
            with the graph

        Returns
        -------
        the input with elements dropped in training mode, unchanged in inference
        """
        if not self.training:
            # pass through -- no modification
            return incoming_x

        # keep recast
        self.mask = RNG.random(incoming_x.shape, dtype=incoming_x.dtype) < self.keep_prob
        output = incoming_x * self.mask
        if self.use_rescale:
            output /= self.keep_prob
        return output

    def backward(self, incoming_grad: NDArray) -> NDArray:
        if self.mask is None:
            return incoming_grad
        gradient = incoming_grad * self.mask
        if self.use_rescale:
            gradient /= self.keep_prob
        return gradient

    def __str__(self):
        method = "Hinton / rescaling dropout" if self.use_rescale else "bool dropout"
        return f"Layer of {method} currently at {self.dropout_prob}"

    def __repr__(self):
        return self.__str__()


class NormalizeLayer(Layer):
    """Layer norm over the last axis, with an optional learnable shift and scale."""
    parameter_names = ("shift_beta", "scale_gamma")
    cache_names = ("x_norm", "std")

    def __init__(self, input_dimension: int, shift_scale: bool = True, eps: float = 1e-6):
        """
        Parameters
        ----------
        input_dimension : size of the last axis
        shift_scale : learn a per-feature shift_beta and scale_gamma; without them the layer has no parameters
        eps : added to the variance for numerical stability
        """
        super().__init__()
        self.input_dimension = input_dimension
        self.eps = eps
        self.shift_scale = shift_scale
        self.declare_shapes(inputs=((input_dimension,),), outputs=((input_dimension,),))

        if shift_scale:
            self.scale_gamma = np.ones((1, input_dimension))
            self.shift_beta = np.zeros((1, input_dimension))
        else:
            self.parameter_names = ()
        self.zero_gradients()

    def forward(self, incoming_x: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        incoming_x : (..., ni)
        mask : unused; each position is normalized against only its own features, kept for pass-through
            compatibility with the graph
        """
        in_shape = incoming_x.shape
        rows = incoming_x.reshape(-1, in_shape[-1])
        std = np.sqrt(np.var(rows, axis=-1, keepdims=True) + self.eps)
        x_norm = (rows - np.mean(rows, axis=-1, keepdims=True)) / std
        if self.training:
            self.std = std
            self.x_norm = x_norm
        output = self.scale_gamma * x_norm + self.shift_beta if self.shift_scale else x_norm
        return output.reshape(in_shape)

    def backward(self, incoming_grad: NDArray) -> NDArray:
        original_shape = incoming_grad.shape
        incoming_grad = incoming_grad.reshape(-1, original_shape[-1])
        z = incoming_grad
        if self.shift_scale:
            self.accumulate_gradient("shift_beta", np.sum(incoming_grad, axis=0, keepdims=True))
            self.accumulate_gradient("scale_gamma", np.sum(incoming_grad * self.x_norm, axis=0, keepdims=True))
            z = incoming_grad * self.scale_gamma

        gradient = (1.0 / self.std) * (
            z
            - np.mean(z, axis=-1, keepdims=True)
            - self.x_norm * np.mean(z * self.x_norm, axis=-1, keepdims=True)
        )
        return gradient.reshape(original_shape)

    def __str__(self):
        affine = "affine" if self.shift_scale else "no affine"
        return f"LayerNorm over {self.input_dimension}, {affine}"

    def __repr__(self):
        return self.__str__()


class AdaptiveLayerNorm(Layer):
    """
    Layer norm whose shift and scale are computed from a condition (adaLN, Peebles & Xie 2023):

        out = norm(x) * (1 + scale(c)) + shift(c),   [shift, scale] = modulation(swish(c))

    The normalization has no learned affine. The modulation starts at zero, so the layer starts as a plain layer norm.
    A condition with fewer axes than x is shared by every position, so (batch, nc) conditions (batch, sequence, ni); a
    condition axis of size 1 is broadcast the same way.

    Inputs: x (batch, ..., ni), condition (batch, nc) or the same leading shape as x with a trailing nc
    Output shape: same as x
    """
    parameter_names = ("modulation",)
    cache_names = ("x_norm", "std", "scale", "condition", "shared")

    def __init__(self, input_dimension: int, condition_dimension: int, eps: float = 1e-6):
        """
        Parameters
        ----------
        input_dimension : size of the last axis of x
        condition_dimension : size of the last axis of the condition
        eps : added to the variance for numerical stability
        """
        super().__init__()
        self.input_dimension = input_dimension
        self.condition_dimension = condition_dimension
        self.eps = eps
        self.modulation = FullyConnectedLayer(condition_dimension, 2 * input_dimension, "linear",
                                              initialization_override="zeros")
        self.declare_shapes(inputs=((input_dimension,), (condition_dimension,)), outputs=((input_dimension,),))
        self.zero_gradients()

    def forward(self, incoming_x: NDArray, condition: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        incoming_x : (batch, ..., ni)
        condition : (batch, nc), or (batch, ..., nc) with each leading axis equal to x's or 1
        mask : unused; each position is normalized against only its own features, kept for pass-through
            compatibility with the graph
        """
        rows = incoming_x.reshape(-1, self.input_dimension)
        std = np.sqrt(np.var(rows, axis=-1, keepdims=True) + self.eps)
        x_norm = ((rows - np.mean(rows, axis=-1, keepdims=True)) / std).reshape(incoming_x.shape)

        shift, scale = np.split(self.modulation(activations.swish(condition)), 2, axis=-1)
        shared = condition.ndim < incoming_x.ndim
        if shared:
            shift, scale = shift[:, None], scale[:, None]
        if self.training:
            self.x_norm, self.std, self.scale = x_norm, std, scale
            self.condition, self.shared = condition, shared
        return x_norm * (1.0 + scale) + shift

    def reduce_to_condition(self, gradient: NDArray) -> NDArray:
        """Sum a gradient shaped like x down to the leading shape of the condition, wherever forward broadcast it."""
        if self.shared:
            gradient = gradient.sum(axis=1)
        return reduce_to_shape(gradient, (*self.condition.shape[:-1], gradient.shape[-1]))

    def backward(self, incoming_grad: NDArray) -> tuple[NDArray, NDArray]:
        """
        Returns
        -------
        gradient with respect to x and to the condition, each in its own input shape
        """
        shift_gradient = self.reduce_to_condition(incoming_grad)
        scale_gradient = self.reduce_to_condition(incoming_grad * self.x_norm)
        activated_gradient = self.modulation.backward(np.concatenate([shift_gradient, scale_gradient], axis=-1))
        condition_gradient = activations.swish_derivative(None, self.condition, activated_gradient)

        z = (incoming_grad * (1.0 + self.scale)).reshape(-1, self.input_dimension)
        x_norm = self.x_norm.reshape(-1, self.input_dimension)
        x_gradient = (1.0 / self.std) * (
            z - np.mean(z, axis=-1, keepdims=True) - x_norm * np.mean(z * x_norm, axis=-1, keepdims=True)
        )
        return x_gradient.reshape(incoming_grad.shape), condition_gradient

    def __str__(self):
        return f"Adaptive LayerNorm over {self.input_dimension}, conditioned on {self.condition_dimension}"

    def __repr__(self):
        return self.__str__()


class RMSNormLayer(Layer):
    """
    Root-mean-square norm over the last axis. No mean subtraction and no shift, so the only parameter is a
    learnable per-feature scale.
    """
    parameter_names = ("scale_gamma",)
    cache_names = ("x_norm", "rms")

    def __init__(self, input_dimension: int, padding_epsilon: float = 1e-10):
        """
        Parameters
        ----------
        input_dimension : size of the last axis
        padding_epsilon : added to the mean square for numerical stability (avoid zero divide
        """
        super().__init__()
        self.input_dimension = input_dimension
        self.padding_epsilon = padding_epsilon
        self.scale_gamma = np.ones((1, input_dimension))
        self.declare_shapes(inputs=((input_dimension,),), outputs=((input_dimension,),))
        self.zero_gradients()

    def forward(self, incoming_x: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        incoming_x : (..., ni)
        mask : unused; each position is normalized against only its own features, kept for pass-through
            compatibility with the graph
        """
        in_shape = incoming_x.shape
        input_reshaped = incoming_x.reshape(-1, in_shape[-1])
        rms = np.sqrt(np.mean(input_reshaped ** 2, axis=-1, keepdims=True) + self.padding_epsilon)
        x_norm = input_reshaped / rms
        if self.training:
            self.rms = rms
            self.x_norm = x_norm
        return (x_norm * self.scale_gamma).reshape(in_shape)

    def backward(self, incoming_grad: NDArray) -> NDArray:
        original_shape = incoming_grad.shape
        grad = incoming_grad.reshape(-1, original_shape[-1])
        self.accumulate_gradient("scale_gamma", np.sum(grad * self.x_norm, axis=0, keepdims=True))

        z = grad * self.scale_gamma
        gradient = (z - self.x_norm * np.mean(z * self.x_norm, axis=-1, keepdims=True)) / self.rms
        return gradient.reshape(original_shape)

    def __str__(self):
        return f"RMSNorm over {self.input_dimension}"

    def __repr__(self):
        return self.__str__()


class StandardizeLayer(Layer):
    """
    Feature-wise standardization with a moving mean and standard deviation, for layers that expect normalized rows.

    Training mode folds every batch into the statistics before standardizing it; eval mode uses them as they stand.
    The statistics are not trained, so optimizers skip the layer.
    """
    preserves_shape = True
    state_names = ("x_means", "x_stds", "num_seen_samples")

    def __init__(self, input_dimension: int):
        """
        Parameters
        ----------
        input_dimension : size of the last axis
        """
        super().__init__()
        self.input_dimension = input_dimension
        self.x_means = np.zeros(input_dimension)
        self.x_stds = np.ones(input_dimension)
        self.num_seen_samples = 0.0
        self.declare_shapes(inputs=((input_dimension,),), outputs=((input_dimension,),))
        self.zero_gradients()

    def forward(self, incoming_x: NDArray, training_now: Optional[bool] = None) -> NDArray:
        """
        Parameters
        ----------
        incoming_x : (..., input_dimension)
        training_now : whether the batch updates the statistics; None follows train() / eval()

        Returns
        -------
        (..., input_dimension) standardized rows
        """
        training_now = self.training if training_now is None else training_now
        incoming_x = np.asarray(incoming_x)
        flat = incoming_x.reshape(-1, self.input_dimension)
        if training_now and self.num_seen_samples == 0:
            init_standardize(self, flat)
        elif training_now:
            batch_std = flat.std(axis=0, ddof=min(1, len(flat) - 1))
            update_running_standardize(self, flat.mean(axis=0), batch_std, len(flat))
        elif self.num_seen_samples == 0:
            raise ValueError("nothing has been seen yet; run a training pass first")
        return standardize(self, incoming_x)

    def backward(self, incoming_grad: NDArray) -> NDArray:
        return incoming_grad / (self.x_stds + EPSILON)

    def inverse(self, standardized_x: NDArray) -> NDArray:
        """Return standardized rows to their original units."""
        return unstandardize(self, standardized_x)

    def __str__(self):
        return f"Standardize over {self.input_dimension}, seen {self.num_seen_samples:g}"

    def __repr__(self):
        return self.__str__()

class PersistentMemory(Layer):
    """
    Learned, fixed-width context that is persisted
    per SPECTRE's persistent-memory extension

    holds M, shape (memory_tokens, hidden_dim), trained jointly with the model.
    Memory is "injected" into the data-stream (sequence) itself before attention/fft transforms
    This is a container layer
    """

    preserves_shape = False
    parameter_names = ("memory",)

    def __init__(
        self,
        memory_tokens: int,
        hidden_dimension: int,
        initialization: str = "truncated_normal",
        initialization_kwargs: Optional[dict] = None,
    ):
        """
        Parameters
        ----------
        memory_tokens : learned slots, zero disables the bank
        hidden_dimension : channel width of each slot
        initialization : any WEIGHT_INIT_DISPATCHER name; slots are token-like, so fan-in is not the slot count
        initialization_kwargs : keyword arguments bound to the initializer
        """
        super().__init__()
        check_range("memory_tokens", memory_tokens, 0)
        self.memory_tokens = memory_tokens
        self.hidden_dimension = hidden_dimension
        self.initialization = initialization
        self.initialization_kwargs = dict(initialization_kwargs or {})

        self.declare_shapes(inputs=(), outputs=((self.hidden_dimension,),))

        initializer = get_weight_init(initialization, **self.initialization_kwargs)
        self.memory = initializer(RNG, ni=memory_tokens, no=hidden_dimension)
        self.zero_gradients()

    def get_memory(self) -> NDArray:
        return self.memory

    def forward(self) -> NDArray:
        return self.get_memory()

    def backward(self, incoming_gradient: NDArray) -> None:
        self.accumulate_gradient("memory", incoming_gradient)

    def prepend(self, sequence: NDArray) -> NDArray:
        """(batch, length, width) -> (batch, memory_tokens + length, width), the memory ahead of every row"""
        memory = np.broadcast_to(self.memory[None], (sequence.shape[0],) + self.memory.shape)
        return np.concatenate([memory, sequence], axis=1)

    def split_gradient(self, gradient: NDArray) -> NDArray:
        """
        Accumulate the memory's share of a gradient shaped like prepend's output, summed over the batch.

        Returns
        -------
        the sequence's share, (batch, length, width)
        """
        self.backward(gradient[:, : self.memory_tokens].sum(axis=0))
        return gradient[:, self.memory_tokens :]

