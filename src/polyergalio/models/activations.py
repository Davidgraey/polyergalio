"""
Partially Optimized activation functions and their derivatives
- Reduced temporary assignments to keep memory pressure low
- Makes use of np.errorstate where possible
- uses np.{operation_name} when it's helpful - np.divide, np.exp, np.log - as these are often very slightly quicker

"""
from typing import Optional

import numpy as np
from numpy.typing import NDArray

activation_dictionary = {}
activation = lambda f: activation_dictionary.setdefault(f.__name__, f)
derivative_dictionary = {}
derivative = lambda f: derivative_dictionary.setdefault(f.__name__[:-11], f)


@activation
def sigmoid(x_array: NDArray) -> NDArray:
    """
    Numerically stable sigmoid with no clip pass.

    exp(-x) overflows to inf for very negative x; 1 + inf = inf and 1 / inf = 0 is exactly the correct
    limit, so only the overflow warning needs silencing. Saves a full sweep over memory and the
    finfo/log lookup the clipped version did on every call.
    """
    out = np.negative(x_array)
    with np.errstate(over="ignore"):
        np.exp(out, out=out)
    out += 1.0
    np.reciprocal(out, out=out)
    return out


@activation
def swish(x: NDArray):
    """
    x * sigmoid(x) = x / (1 + exp(-x)), fused into one buffer and four passes.

    indexing negatives for quicker calculation over the array
    """
    t = np.negative(x)
    with np.errstate(over="ignore"):
        np.exp(t, out=t)
    t += 1.0
    np.divide(x, t, out=t)
    return t


@activation
def elu(x: NDArray, alpha: float = 1.0) -> NDArray:
    """
    f(x) = x for x > 0, alpha * (exp(x) - 1) otherwise

    """
    out = np.minimum(x, 0)
    np.expm1(out, out=out)
    scalar_alpha = np.ndim(alpha) == 0
    if not scalar_alpha or alpha != 1.0:
        out *= alpha
    if scalar_alpha and alpha <= 1.0:
        np.maximum(out, x, out=out)
    else:
        out += np.maximum(x, 0)
    return out


def normalize_exponentials(
        x_array: NDArray,
        mask: Optional[NDArray],
        temperature: Optional[float | NDArray],
        null_class: bool,
) -> NDArray:
    """
    exp(x) over its row sum, shared by softmax and softmax_one

    Parameters
    ----------
    x_array, mask, temperature : see softmax
    null_class : add 1, the exponential of a class fixed at logit 0, to each row sum (for softmax_one)
    """
    scores = x_array
    if temperature is not None:
        # cast to the scores' dtype, a float64 temperature would promote float32 input
        scores = scores / np.asarray(temperature, dtype=x_array.dtype)[..., None]
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        scores = np.where(mask, scores, np.finfo(x_array.dtype).min)

    peak = scores.max(axis=-1, keepdims=True)
    if null_class:
        np.maximum(peak, 0, out=peak)
    out = np.subtract(scores, peak, out=None if scores is x_array else scores)
    np.exp(out, out=out)
    if mask is not None:
        out *= mask

    total = out.sum(axis=-1, keepdims=True)
    if null_class:
        total += np.exp(-peak)
    elif mask is not None:
        total[total == 0] = 1.0
    out /= total
    return out


@activation
def softmax(
        x_array: NDArray, mask: Optional[NDArray] = None, temperature: Optional[float | NDArray] = None
) -> NDArray:
    """
    exp(x_i) / sum_j exp(x_j) over the last axis - probabilistic multiclass

    Parameters
    ----------
    x_array : (..., classes) logits
    mask : broadcasts to x_array, 1 for a real class and 0 for padding; every class is real if None
    temperature : divides the logits; scalar, or one per row (...,)

    Returns
    -------
    (..., classes) probabilities summing to one, exactly 0 where masked; all 0 for a row with no real class
    """
    return normalize_exponentials(x_array, mask, temperature, null_class=False)


@activation
def softmax_one(
        x_array: NDArray, mask: Optional[NDArray] = None, temperature: Optional[float | NDArray] = None
) -> NDArray:
    """
    softmax1: exp(x_i) / (1 + sum_j exp(x_j)) over the last axis, a softmax with an extra class fixed at logit 0

    Parameters
    ----------
    x_array, mask, temperature : see softmax

    Returns
    -------
    (..., classes) values summing to less than one; the remainder is the weight on "none of these"
    """
    return normalize_exponentials(x_array, mask, temperature, null_class=True)


@activation
def linear(x_array: NDArray) -> NDArray:
    """linear forward - for regression"""
    return x_array


@activation
def tanh(x: NDArray) -> NDArray:
    return np.tanh(x)


@activation
def relu(x: NDArray) -> NDArray:
    return np.maximum(0, x)


@activation
def relu_leaky(x: NDArray, alpha=0.1) -> NDArray:
    """
    f(x) = x for x > 0, alpha * x otherwise.
    """
    if np.ndim(alpha) != 0:  # per-channel alpha: keep the general path
        return np.where(x > 0, x, alpha * x)
    out = np.multiply(x, alpha)

    (np.maximum if alpha <= 1 else np.minimum)(out, x, out=out)
    return out


@activation
def mod_relu(x: NDArray, bias: float = -0.2) -> NDArray:
    """
    modrelu = z / |z| * max(|z| +b, 0)
    """
    magnitude = np.abs(x)
    activated = magnitude > np.maximum(-bias, 0.0)

    magnitude += ~activated
    inverse = np.divide(activated, magnitude, out=magnitude)

    inverse *= bias
    inverse += activated
    return x * inverse


# ===================== and their derivatives ======================
#   gradient -- the post-activation output of the forward pass
#   x        -- the pre-activation z of the forward pass
#   upstream -- incoming dL/d(output)

# which of the forward pass's output and pre-activation z each derivative reads; a layer keeps only these for backward
DERIVATIVE_INPUTS = {
    "linear": (),
    "sigmoid": ("output",),
    "tanh": ("output",),
    "softmax": ("output",),
    "softmax_one": ("output",),
    "relu": ("z",),
    "relu_leaky": ("z",),
    "swish": ("z",),
    "elu": ("z",),
}


@derivative
def sigmoid_derivative(gradient: NDArray, x: NDArray, upstream: NDArray) -> NDArray:
    d = np.subtract(1.0, gradient)
    d *= gradient
    d *= upstream
    return d


@derivative
def relu_derivative(gradient: NDArray, x: NDArray, upstream: NDArray) -> NDArray:
    return upstream * (x > 0)


@derivative
def relu_leaky_derivative(
        gradient: NDArray, x: NDArray, upstream: NDArray, alpha: float = 0.1
) -> NDArray:
    if np.ndim(alpha) == 0 and 0.0 <= alpha <= 1.0:
        slope = np.sign(x)
        np.maximum(slope, alpha, out=slope)
        slope *= upstream
        return slope
    out = np.multiply(upstream, alpha)
    np.putmask(out, x > 0, upstream)
    return out


@derivative
def tanh_derivative(gradient: NDArray, x: NDArray, upstream: NDArray) -> NDArray:
    d = np.square(gradient)
    np.subtract(1.0, d, out=d)
    d *= upstream
    return d


@derivative
def swish_derivative(gradient: NDArray, x: NDArray, upstream: NDArray) -> NDArray:
    """
    σ(x) * (1 + x * (1 - σ(x)))
    """
    s = sigmoid(x)
    d = np.subtract(1.0, s)
    d *= s
    d *= x
    d += s
    d *= upstream
    return d


@derivative
def elu_derivative(gradient: NDArray, x: NDArray, upstream: NDArray) -> NDArray:
    d = np.minimum(x, 0)
    np.exp(d, out=d)
    d *= upstream
    return d


@derivative
def linear_derivative(gradient: NDArray, x: NDArray, upstream: NDArray) -> NDArray:
    return upstream


@derivative
def softmax_derivative(gradient: NDArray, x: NDArray, upstream: NDArray) -> NDArray:
    """
    Over the last axis, so it holds for any batch shape. Masked classes have a zero output and so a zero gradient;
    with a temperature, this is the gradient with respect to the scaled logits.
    """
    # einsum does the row-wise dot without temporary
    dot = np.einsum("...i,...i->...", upstream, gradient)[..., None]
    out = upstream - dot
    out *= gradient
    return out


@derivative
def softmax_one_derivative(gradient: NDArray, x: NDArray, upstream: NDArray) -> NDArray:
    """Same form as softmax: the extra class has a constant logit, so it only enters through the output."""
    return softmax_derivative(gradient, x, upstream)


@derivative
def mod_relu_derivative(z, beta, dout, eps=1e-8):
    """
    Exact gradients of modReLU

    Parameters
    ----------
    z : pre-activation
    beta : bias, broadcast against z without its first axis
    dout : complex upstream gradient, dL/dRe + i dL/dIm

    Returns
    -------
    d_bias : summed over the first axis
    d_z : same shape as z
    """
    inverse = np.abs(z)
    activated = inverse > np.maximum(-beta, 0.0)
    inverse += ~activated
    np.divide(activated, inverse, out=inverse)

    radial = np.multiply(dout.real, z.real)
    shrink = np.multiply(dout.imag, z.imag)
    radial += shrink
    radial *= inverse

    d_bias = radial.sum(axis=0)

    np.multiply(inverse, beta, out=shrink)
    radial *= shrink
    radial *= inverse
    shrink += activated
    # free them before the complex
    del activated, inverse

    d_z = dout * shrink
    del shrink
    d_z -= z * radial
    return d_bias, d_z
