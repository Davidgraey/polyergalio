""" Checks and Errors shared by the models and layers: raise ValueError when a setting or an array cannot work."""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.validation import ShapeError

if TYPE_CHECKING:
    from polyergalio.base_model import BasalEstimator


# ------------- errors -------------
class CacheError(ValueError):
    """A backward or decoding step needs a cache that no earlier call has filled."""


# ------------- settings -------------
def raise_first_problem(problems: Iterable[tuple[bool, str]]) -> None:
    """Raise ValueError with the message of the first (is_problem, message) pair that holds."""
    for is_problem, message in problems:
        if is_problem:
            raise ValueError(message)


def check_range(
    name: str,
    value: float,
    low: float,
    high: float = np.inf,
    include_low: bool = True,
    include_high: bool = True,
) -> None:
    """
    Raise ValueError unless value falls between low and high.

    Parameters
    ----------
    name : setting named in the error message
    include_low, include_high : whether value may equal that bound
    """
    above = value >= low if include_low else value > low
    below = value <= high if include_high else value < high
    if above and below:
        return
    if high == np.inf:
        raise ValueError(f"{name} must be {'at least' if include_low else 'above'} {low}, got {value}")
    interval = f"{'[' if include_low else '('}{low}, {high}{']' if include_high else ')'}"
    raise ValueError(f"{name} must fall in {interval}, got {value}")


def check_divides(divisor_name: str, divisor: int, total_name: str, total: int) -> None:
    """Raise ValueError unless divisor is at least 1 and splits total evenly."""
    check_range(divisor_name, divisor, 1)
    if total % divisor != 0:
        raise ValueError(f"{divisor_name} {divisor} must divide {total_name} {total}")


def check_even(name: str, value: int) -> None:
    """Raise ValueError unless value is even."""
    if value % 2 != 0:
        raise ValueError(f"{name} must be even, got {value}")


# ------------- arrays -------------
def check_shape(name: str, array: NDArray, expected: tuple) -> None:
    """
    Raise ShapeError unless array has the expected shape.

    Parameters
    ----------
    name : array named in the error message
    expected : one entry per axis, None where any size will do
    """
    matches = array.ndim == len(expected) and all(
        wanted is None or size == wanted for size, wanted in zip(array.shape, expected)
    )
    if not matches:
        wanted_shape = ", ".join("any" if size is None else str(size) for size in expected)
        raise ShapeError(
            f"{name} must have shape ({wanted_shape}), got {array.shape}",
            name=name,
            expected=expected,
            actual=array.shape,
        )


def check_mask_shape(mask: Optional[NDArray], leading_shape: tuple) -> None:
    """Raise ShapeError unless a mask, when there is one, has one entry per position of leading_shape."""
    if mask is not None and mask.shape != leading_shape:
        raise ShapeError(
            f"mask shape {mask.shape} must match the leading axes {leading_shape}",
            name="mask",
            expected=leading_shape,
            actual=mask.shape,
        )


# ------------- caches -------------
def has_forward_cache(layer: BasalEstimator) -> bool:
    """
    Whether a training forward has filled any of the layer's caches, or its sublayers' when it declares none itself.
    True for a layer that keeps no caches.
    """
    if layer.cache_names:
        return any(getattr(layer, name, None) is not None for name in layer.cache_names)
    sublayers = layer.sublayers()
    return not sublayers or any(has_forward_cache(sublayer) for sublayer in sublayers)
