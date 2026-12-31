"""
Array operations shared by the models and layers.
"""
import numpy as np
from numpy.typing import NDArray


# =========== Shape operations =========
def reduce_to_shape(grad: NDArray, target_shape: tuple) -> NDArray:
    """Sum a gradient down to target_shape wherever the forward pass broadcast."""
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(target_shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


def latent_expansion(num_latent_projections: int, sequence_length: int) -> NDArray:
    """
    Returns
    -------
    (sequence_length, num_latent_projections) weights in which position t reads the latent whose block of
    consecutive positions contains t; one latent is read by every position
    """
    expansion = np.zeros((sequence_length, num_latent_projections))
    for latent, block in enumerate(np.array_split(np.arange(sequence_length), num_latent_projections)):
        expansion[block, latent] = 1.0
    return expansion


def blend_weights(average: dict, weights: dict, decay: float) -> None:
    """Move a get_weights() tree toward another in place: average = decay * average + (1 - decay) * weights."""
    for name, value in weights.items():
        if isinstance(value, dict):
            blend_weights(average[name], value, decay)
        elif value is not None:
            average[name] = decay * average[name] + (1.0 - decay) * value
