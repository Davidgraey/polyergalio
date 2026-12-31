"""Layout, legends and colour scales shared by every figure."""

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from numpy.typing import NDArray

from polyergalio.visuals.visuals_constants import (
    FULL_WIDTH,
    LEGEND_MARKER_SIZE,
    PANEL_HEIGHT,
    SINGLE_WIDTH,
)

# --------------- layout ---------------


def panel_grid(count: int, columns: int = 2, height: float = PANEL_HEIGHT, **options) -> tuple[Figure, NDArray]:
    """
    A full-width figure whose panels wrap into rows, so that they stay large however many there are.

    Parameters
    ----------
    count : panels needed
    columns : most panels in one row
    height : inches per row
    options : passed to plt.subplots

    Returns
    -------
    the figure and a flat array of `count` axes; spare cells are hidden
    """
    columns = min(columns, max(count, 1))
    rows = -(-max(count, 1) // columns)
    width = FULL_WIDTH if columns > 1 else SINGLE_WIDTH
    figure, axes = plt.subplots(rows, columns, figsize=(width, height * rows), squeeze=False, **options)
    for axis in axes.flat[count:]:
        axis.axis("off")
    return figure, axes.flatten()[:count]


def use_constrained_layout(figure: Figure) -> None:
    """Make room for legends and colour scales that sit outside the panels."""
    if not figure.get_constrained_layout():
        figure.set_layout_engine("constrained")


# --------------- keys ---------------


def enlarge_markers(legend: Legend) -> None:
    """Draw a legend's scatter markers large and opaque, however small the points are."""
    for handle in legend.legend_handles:
        if isinstance(handle, PathCollection):
            handle.set_sizes([LEGEND_MARKER_SIZE])
            handle.set_alpha(1.0)


def shared_legend(figure: Figure, handles: Optional[Sequence] = None, columns: int = 5) -> None:
    """
    One legend below the panels, naming each label once.

    Parameters
    ----------
    handles : labelled artists to list; those of every panel when None
    columns : most entries in one row
    """
    use_constrained_layout(figure)
    if handles is None:
        found = [pair for axis in figure.axes for pair in zip(*axis.get_legend_handles_labels())]
    else:
        found = [(handle, handle.get_label()) for handle in handles]
    entries = {}
    for handle, label in found:
        entries.setdefault(label, handle)
    legend = figure.legend(entries.values(), entries.keys(), loc="outside lower center", ncols=min(columns, len(entries)))
    enlarge_markers(legend)


def colour_scale(figure: Figure, image: ScalarMappable, axes: Axes | Sequence[Axes], label: str) -> None:
    """A labelled colour bar beside the panels that share it."""
    use_constrained_layout(figure)
    figure.colorbar(image, ax=axes if isinstance(axes, Axes) else list(axes), label=label)


# --------------- marks ---------------


def scatter_groups(axis: Axes, points: NDArray, groups: NDArray, name: str, size: float = 10, alpha: float = 0.7) -> None:
    """Scatter the first two columns of points, one colour and legend entry per group."""
    palette = plt.get_cmap("tab10")
    for group in np.unique(groups):
        members = points[groups == group]
        axis.scatter(members[:, 0], members[:, 1], s=size, alpha=alpha, color=palette(int(group) % palette.N), label=f"{name} {group}")
