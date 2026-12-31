from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.generators.generator_constants import ImageShape


# --------------- labels ---------------

def to_onehot(class_array: NDArray, num_classes=None) -> NDArray:
    """Convert integer class array to one-hot"""
    class_array = np.asarray(class_array)
    if num_classes is None:
        num_classes = int(class_array.max() + 1)
    return np.eye(num_classes)[class_array]


def to_int_classes(onehot_array: NDArray, is_multilabel: bool = False) -> NDArray:
    """Convert one-hot style array into an integer rep of the class number apparently I cannot spell integer"""
    if is_multilabel:
        # elementwise: every label rounds to 0/1 on its own, there is no
        # axis to reduce over the way argmax reduces to a single class
        int_array = np.round(onehot_array).astype(int)
    else:
        int_array = np.argmax(onehot_array, axis=-1).astype(int)
    return int_array


def to_multilabel(row_indices: NDArray | list, num_classes: int) -> NDArray:
    """Convert list of sets to multilabel (multi-label one-hot) array"""
    result = np.zeros((len(row_indices), num_classes), dtype=int)
    for i, indices in enumerate(row_indices):
        result[i, indices] = 1
    return result


# --------------- scoring ---------------

def token_accuracy(predicted_ids: NDArray, target_ids: NDArray, mask: Optional[NDArray] = None) -> float:
    """Fraction of non-padded positions where predicted_ids equals target_ids."""
    predicted_ids, target_ids = np.asarray(predicted_ids), np.asarray(target_ids)
    if mask is None:
        mask = np.ones_like(target_ids, dtype=bool)
    correct = (predicted_ids == target_ids) & mask
    return float(correct.sum() / max(int(mask.sum()), 1))


def sequence_exact_match(predicted_ids: NDArray, target_ids: NDArray, mask: Optional[NDArray] = None) -> float:
    """Fraction of rows where every non-padded position of predicted_ids equals target_ids."""
    predicted_ids, target_ids = np.asarray(predicted_ids), np.asarray(target_ids)
    if mask is None:
        mask = np.ones_like(target_ids, dtype=bool)
    row_matches = np.where(mask, predicted_ids == target_ids, True)
    return float(row_matches.all(axis=-1).mean())


# --------------- geometry ---------------

def rotate_2d(x: NDArray, y: NDArray, angle: float) -> tuple[NDArray, NDArray]:
    """Rotate 2D coordinates by `angle` radians about the origin."""
    rotated_x = x * np.cos(angle) + y * np.sin(angle)
    rotated_y = -x * np.sin(angle) + y * np.cos(angle)
    return rotated_x, rotated_y


def shape_mask(shape: ImageShape, x: NDArray, y: NDArray, extent: float) -> NDArray:
    """Boolean mask of the (x, y) coordinates inside the shape: pixels for images, candidate points for clusters."""
    radius = np.sqrt(x ** 2 + y ** 2)
    if shape == ImageShape.DISC:
        return radius <= extent
    if shape == ImageShape.RECT:
        return (np.abs(x) <= extent) & (np.abs(y) <= extent * 0.6)
    if shape == ImageShape.CROSS:
        arm = extent * 0.3
        return ((np.abs(x) <= extent) & (np.abs(y) <= arm)) | (
            (np.abs(y) <= extent) & (np.abs(x) <= arm)
        )
    if shape == ImageShape.RING:
        return (radius <= extent) & (radius >= extent * 0.6)
    raise ValueError(f"unknown shape: {shape}")
