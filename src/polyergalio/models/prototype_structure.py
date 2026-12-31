"""
Structure of prototype maps: lattice geometry, and the rules that grow, prune, reinitialize and merge prototypes.

Shared by the clustering models (PLSOM, GPLSOM, FreePLSOM) and the clustering layers. Functions take the prototypes and
their records and return new ones; their inputs are left alone. A lattice changes by whole rows (axis 0) or columns
(axis 1), a pool by single prototypes.
"""
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.prototype_constants import StructureEvent

# ------------- data -------------
@dataclass
class PrototypeRecords:
    """
    weights : (K, D) prototypes
    hits : (K,) samples won
    errors : (K,) summed distance of the samples won
    """
    weights: NDArray
    hits: NDArray
    errors: NDArray


@dataclass
class GrowthLimits:
    """
    growth_threshold : mean error above which the map grows
    prune_ratio : share of the average hits below which a line or prototype is cold
    max_prototypes : ceiling on the prototype count
    reinit_radius : half-width of the uniform jitter given to a relocated prototype
    """
    growth_threshold: float
    prune_ratio: float
    max_prototypes: int
    reinit_radius: float


@dataclass
class LatticeChange:
    event: StructureEvent
    records: PrototypeRecords
    shape: tuple[int, int]

@dataclass
class PoolChange:
    event: StructureEvent
    records: PrototypeRecords


# ------------- records and pacing -------------
def map_records(records: PrototypeRecords, transform: Callable) -> PrototypeRecords:
    """transform applied to the weights, the hits and the errors."""
    return PrototypeRecords(transform(records.weights), transform(records.hits), transform(records.errors))


def mean_error(hits: NDArray, errors: NDArray) -> NDArray:
    """(K,) average distance per sample won."""
    return errors / np.maximum(hits, 1.0)


def ready_to_restructure(epoch: int, last_change: int, settle_epochs: int, frozen: bool) -> bool:
    """Whether the structure may change: not frozen, and settle_epochs past the last change."""
    return not frozen and epoch - last_change >= settle_epochs


# ------------- lattice geometry -------------
def lattice_positions(shape: tuple[int, int]) -> NDArray:
    """(K, 2) row-major (row, column) of every prototype."""
    rows, cols = shape
    return np.stack(np.divmod(np.arange(rows * cols), cols), axis=-1)


def lattice_distances(shape: tuple[int, int]) -> NDArray:
    """(K, K) manhattan distance between every pair of lattice positions."""
    positions = lattice_positions(shape)
    return np.abs(positions[:, None] - positions[None, :]).sum(axis=-1)


def lattice_lines(array: NDArray, shape: tuple[int, int], axis: int) -> NDArray:
    """View of a per-prototype array as (lines along axis, prototypes per line, ...)."""
    return np.moveaxis(array.reshape(*shape, *array.shape[1:]), axis, 0)


# ------------- lattice: where to change -------------
def growth_site(records: PrototypeRecords, shape: tuple[int, int]) -> tuple[int, int, bool]:
    """
    Where to add a line near the prototype with the worst mean error, along the axis it sits further out on.

    Returns
    -------
    (axis, position, edge) : edge marks an outward extension rather than an interior split
    """
    rows, cols = shape
    row, col = divmod(int(np.argmax(mean_error(records.hits, records.errors))), cols)
    row_offset = abs(row - (rows - 1) / 2) / max(rows - 1, 1)
    col_offset = abs(col - (cols - 1) / 2) / max(cols - 1, 1)
    axis = 0 if row_offset >= col_offset else 1
    index, extent = (row, rows) if axis == 0 else (col, cols)

    if index == 0:
        return axis, 0, True
    if index == extent - 1:
        return axis, extent, True
    return axis, index + 1, False


def cold_line(hits: NDArray,
              shape: tuple[int, int],
              min_shape: tuple[int, int],
              prune_ratio: float,
              at_floor: bool) -> Optional[tuple[int, int]]:
    """
    The coldest line below prune_ratio of its axis's average.

    Parameters
    ----------
    at_floor : look along axes at min_shape (a line to relocate) instead of those above it (a line to drop)

    Returns
    -------
    (axis, position), or None
    """
    candidates = []
    for axis in (0, 1):
        if (shape[axis] <= min_shape[axis]) != at_floor:
            continue
        line_hits = hits.reshape(shape).sum(axis=1 - axis)
        position = int(np.argmin(line_hits))
        if line_hits[position] < prune_ratio * line_hits.mean():
            candidates.append((float(line_hits[position]), axis, position))
    return min(candidates)[1:] if candidates else None


# ------------- lattice: the changes -------------
def new_line(lines: NDArray, position: int, edge: bool) -> NDArray:
    """Prototypes for an inserted line: halfway between its neighbours, or extrapolated outward at an edge."""
    if not edge:
        return 0.5 * (lines[position - 1] + lines[position])
    if position == 0:
        return 2 * lines[0] - lines[1]
    return 2 * lines[-1] - lines[-2]


def insert_line(records: PrototypeRecords,
                shape: tuple[int, int],
                axis: int,
                position: int,
                edge: bool) -> LatticeChange:
    """
    Add a row or column. It starts with its neighbours' average hits, so it does not read as cold, and no error;
    the lines either side keep half their error, so they do not trigger the next growth.
    """
    lines = map_records(records, partial(lattice_lines, shape=shape, axis=axis))
    neighbour_hits = lines.hits[max(position - 1, 0):position + 1].mean(axis=0)

    grown_errors = np.insert(lines.errors, position, 0.0, axis=0)
    beside = [line for line in (position - 1, position + 1) if 0 <= line < len(grown_errors)]
    grown_errors[beside] *= 0.5

    grown = PrototypeRecords(
        np.insert(lines.weights, position, new_line(lines.weights, position, edge), axis=0),
        np.insert(lines.hits, position, neighbour_hits, axis=0),
        grown_errors,
    )
    return LatticeChange(StructureEvent.GROW, *flatten_lines(grown, axis))


def delete_line(records: PrototypeRecords, shape: tuple[int, int], axis: int, position: int) -> LatticeChange:
    """Drop a row or column."""
    kept = map_records(records, lambda array: np.delete(lattice_lines(array, shape, axis), position, axis=0))
    return LatticeChange(StructureEvent.PRUNE, *flatten_lines(kept, axis))


def relocate_line(records: PrototypeRecords,
                  shape: tuple[int, int],
                  axis: int,
                  position: int,
                  reinit_radius: float,
                  rng: np.random.Generator) -> LatticeChange:
    """Move a row or column beside the line with the worst mean error, with fresh records."""
    moved = map_records(records, np.copy)
    lines = map_records(moved, partial(lattice_lines, shape=shape, axis=axis))
    worst = int(np.argmax(lattice_lines(mean_error(records.hits, records.errors), shape, axis).sum(axis=1)))
    lines.weights[position] = lines.weights[worst] + rng.uniform(-reinit_radius, reinit_radius, size=lines.weights[position].shape)
    lines.hits[position] = 0.0
    lines.errors[position] = 0.0
    return LatticeChange(StructureEvent.REINIT, moved, tuple(shape))


def flatten_lines(lines: PrototypeRecords, axis: int) -> tuple[PrototypeRecords, tuple[int, int]]:
    """Undo lattice_lines, returning the records with the lattice's (rows, cols)."""
    grid = map_records(lines, partial(np.moveaxis, source=0, destination=axis))
    weights = grid.weights.reshape(-1, grid.weights.shape[-1])
    return PrototypeRecords(weights, grid.hits.reshape(-1), grid.errors.reshape(-1)), grid.hits.shape


# ------------- pool: where to change -------------
def closest_pair(weights: NDArray, pairwise: Callable) -> tuple[int, int, float]:
    """(first, second, distance) of the two closest prototypes."""
    gaps = separate(pairwise(weights))
    first, second = np.unravel_index(np.argmin(gaps), gaps.shape)
    return int(first), int(second), float(gaps[first, second])


def separate(gaps: NDArray) -> NDArray:
    """A copy of (K, K) distances with an infinite diagonal, so nothing is its own neighbour."""
    separated = np.array(gaps, dtype=np.result_type(gaps, np.float32))
    np.fill_diagonal(separated, np.inf)
    return separated


def cold_prototype(hits: NDArray, min_prototypes: int, prune_ratio: float, at_floor: bool) -> Optional[int]:
    """
    The coldest prototype below prune_ratio of the average hits, or None.

    Parameters
    ----------
    at_floor : look only when the count is at min_prototypes (one to relocate) instead of above it (one to drop)
    """
    if (len(hits) <= min_prototypes) != at_floor:
        return None
    coldest = int(np.argmin(hits))
    return coldest if hits[coldest] < prune_ratio * hits.mean() else None


# ------------- pool: the changes -------------
def split_prototype(records: PrototypeRecords, worst: int, pairwise: Callable) -> PoolChange:
    """Add a prototype halfway between the worst and its nearest neighbour, which keep half their error."""
    nearest = int(np.argmin(separate(pairwise(records.weights))[worst]))
    parents = [worst, nearest]
    errors = np.append(records.errors, 0.0)
    errors[parents] *= 0.5
    grown = PrototypeRecords(
        np.vstack([records.weights, 0.5 * (records.weights[worst] + records.weights[nearest])]),
        np.append(records.hits, 0.5 * (records.hits[worst] + records.hits[nearest])),
        errors,
    )
    return PoolChange(StructureEvent.GROW, grown)


def delete_prototype(records: PrototypeRecords, index: int) -> PoolChange:
    """Drop one prototype."""
    kept = map_records(records, partial(np.delete, obj=index, axis=0))
    return PoolChange(StructureEvent.PRUNE, kept)


def relocate_prototype(
    records: PrototypeRecords, index: int, reinit_radius: float, rng: np.random.Generator
) -> PoolChange:
    """Move one prototype beside the one with the worst mean error, with fresh records."""
    moved = map_records(records, np.copy)
    worst = int(np.argmax(mean_error(records.hits, records.errors)))
    moved.weights[index] = moved.weights[worst] + rng.uniform(
        -reinit_radius, reinit_radius, size=moved.weights.shape[1]
    )
    moved.hits[index] = 0.0
    moved.errors[index] = 0.0
    return PoolChange(StructureEvent.REINIT, moved)


# ------------- decisions -------------
def restructure_lattice(
    records: PrototypeRecords,
    shape: tuple[int, int],
    limits: GrowthLimits,
    min_shape: tuple[int, int],
    rng: np.random.Generator,
) -> Optional[LatticeChange]:
    """
    At most one change: grow near a prototype past the growth threshold if the line fits, else drop a cold line,
    else relocate a cold line that min_shape protects.
    """
    shape = tuple(shape)
    if mean_error(records.hits, records.errors).max() > limits.growth_threshold:
        axis, position, edge = growth_site(records, shape)
        if len(records.hits) + shape[1 - axis] <= limits.max_prototypes:
            return insert_line(records, shape, axis, position, edge)

    cold = cold_line(records.hits, shape, min_shape, limits.prune_ratio, at_floor=False)
    if cold is not None:
        return delete_line(records, shape, *cold)

    unused = cold_line(records.hits, shape, min_shape, limits.prune_ratio, at_floor=True)
    if unused is not None:
        return relocate_line(records, shape, *unused, limits.reinit_radius, rng)
    return None


def restructure_pool(
    records: PrototypeRecords,
    limits: GrowthLimits,
    min_prototypes: int,
    pairwise: Callable,
    rng: np.random.Generator,
) -> Optional[PoolChange]:
    """
    At most one change: split a prototype past the growth threshold if one more fits, else drop a cold one, else
    relocate a cold one that min_prototypes protects.

    Parameters
    ----------
    pairwise : (K, D) weights -> (K, K) distances
    """
    errors = mean_error(records.hits, records.errors)
    if errors.max() > limits.growth_threshold and len(errors) < limits.max_prototypes:
        return split_prototype(records, int(np.argmax(errors)), pairwise)

    cold = cold_prototype(records.hits, min_prototypes, limits.prune_ratio, at_floor=False)
    if cold is not None:
        return delete_prototype(records, cold)

    unused = cold_prototype(records.hits, min_prototypes, limits.prune_ratio, at_floor=True)
    if unused is not None:
        return relocate_prototype(records, unused, limits.reinit_radius, rng)
    return None


def merge_duplicates(
    records: PrototypeRecords, min_prototypes: int, merge_radius: float, pairwise: Callable
) -> Optional[PoolChange]:
    """Drop the colder of every pair closer than merge_radius, one at a time; None when there is no such pair."""
    merged = records
    while len(merged.hits) > min_prototypes:
        first, second, gap = closest_pair(merged.weights, pairwise)
        if gap >= merge_radius:
            break
        colder = first if merged.hits[first] < merged.hits[second] else second
        merged = delete_prototype(merged, colder).records
    return None if merged is records else PoolChange(StructureEvent.MERGE, merged)
