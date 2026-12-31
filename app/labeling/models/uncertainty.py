"""How much a sample deserves another look, in [0, 1], from the model's probabilities or from its saved label."""

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from models.features import task_targets
from tasks.definitions import Task

UNSURE, WEAK_GUESS, CLOSE_CALL = "Model is unsure", "Model's best guess is weak", "Close call between two labels"
LOW_CONFIDENCE, DISAGREEMENT = "Annotator was unsure", "Model disagrees with the label"


def entropy(probabilities: NDArray) -> NDArray:
    """Shannon entropy divided by its maximum."""
    clipped = np.clip(probabilities, 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=-1) / np.log(probabilities.shape[-1])


def least_confidence(probabilities: NDArray) -> NDArray:
    """Distance of the top probability from certainty."""
    return (1.0 - probabilities.max(axis=-1)) / (1.0 - 1.0 / probabilities.shape[-1])


def margin(probabilities: NDArray) -> NDArray:
    """Closeness of the top two probabilities."""
    ordered = np.sort(probabilities, axis=-1)
    return 1.0 - (ordered[..., -1] - ordered[..., -2])


MODEL_STRATEGIES = {UNSURE: entropy, WEAK_GUESS: least_confidence, CLOSE_CALL: margin}
LABEL_STRATEGIES = (LOW_CONFIDENCE, DISAGREEMENT)


def model_score(task: Task, probabilities: NDArray, strategy: str) -> float:
    """Mean uncertainty over the rows of one sample."""
    if not len(probabilities):
        return 0.0
    if task.multi_label:
        probabilities = np.stack([1.0 - probabilities[0], probabilities[0]], axis=-1)
    return float(np.clip(MODEL_STRATEGIES[strategy](probabilities), 0.0, 1.0).mean())


def label_score(task: Task, sample, probabilities: NDArray, label: Optional[dict], strategy: str) -> Optional[float]:
    """Doubt about a saved label. None without a label or when its annotator was sure; 1 when it no longer lines up."""
    if label is None:
        return None
    if strategy == LOW_CONFIDENCE:
        return 1.0 - label["confidence"] if label["confidence"] < 1.0 else None
    if not len(probabilities):
        return 0.0
    targets = task_targets(task, sample, label["value"])
    if targets.shape != probabilities.shape:
        return 1.0
    difference = np.abs(probabilities - targets)
    return float(difference.mean() if task.multi_label else difference.sum(axis=-1).mean() / 2)
