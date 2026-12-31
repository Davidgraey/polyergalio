"""Errors and checks shared across the package. Every error is a ValueError."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from numpy.typing import NDArray

if TYPE_CHECKING:
    from polyergalio.base_model import BasalEstimator


# ------------- errors -------------
class ShapeError(ValueError):
    """
    An array, or a declared shape, does not have the shape it needs.

    Attributes
    ----------
    name : what has the wrong shape
    expected : one entry per axis, None where any size will do
    actual : the shape it has
    """

    def __init__(self, message: str, name: str = "", expected: tuple = (), actual: tuple = ()):
        super().__init__(message)
        self.name = name
        self.expected = expected
        self.actual = actual

    @property
    def axes(self) -> tuple[int, ...]:
        """Indices of the mismatched axes, counted from 0; empty when the number of axes differs."""
        if len(self.expected) != len(self.actual):
            return ()
        return tuple(
            axis
            for axis, (wanted, size) in enumerate(zip(self.expected, self.actual))
            if None not in (wanted, size) and wanted != size
        )


class GraphError(ValueError):
    """Nodes are connected, routed or edited in a way their graph does not allow."""


class StateError(ValueError):
    """Saved state or weights do not hold the names an object needs."""


# ------------- checks -------------
def check_fitted(model: BasalEstimator) -> None:
    """Raise ValueError unless the model's fitted flag is set."""
    if not model.fitted:
        raise ValueError(f"{type(model).__name__} is not fitted yet; call fit() first")


def check_standardizable(data_array: NDArray, means: Optional[NDArray]) -> None:
    """Raise ValueError without running means, and ShapeError unless there is one per entry of data_array's last axis."""
    if means is None:
        raise ValueError("no running statistics yet; fit the model or run a training pass first")
    if data_array.shape[-1] != means.shape[0]:
        raise ShapeError(
            f"data has width {data_array.shape[-1]}, the running statistics have width {means.shape[0]}",
            name="data_array",
            expected=(None,) * (data_array.ndim - 1) + means.shape[:1],
            actual=data_array.shape,
        )
