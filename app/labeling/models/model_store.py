"""The live model of each task, saved in a project's ``models`` folder as ``{task id}.pkl``."""

from pathlib import Path
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from polyergalio.base_model import read_serialized, write_serialized

from models.estimators import ESTIMATORS, held_out_accuracy, load_estimator, predict, train
from models.features import input_width, task_inputs, task_targets
from storage.files import timestamp
from tasks.definitions import Task


class ModelStore:
    """
    Trains, saves and answers for one polyergalio model per task.

    To use a model trained elsewhere, save it with ``serialize("{task id}.pkl")`` in the folder. It is used as long as
    its output matches the task's labels.
    """

    def __init__(self, folder: Path):
        self.folder = folder
        self.loaded: dict[str, tuple] = {}
        self.predicted: dict[str, tuple] = {}

    def path(self, task: Task) -> Path:
        return self.folder / f"{task.id}.pkl"

    def live(self, task: Task) -> Optional[tuple]:
        """
        The task's model and what it was trained on, reloaded when its file changes.

        Returns
        -------
        tuple or None
            ``(model, details, version)``; None without a model or when the task's labels changed since training.
        """
        path = self.path(task)
        if not task.trainable or not path.exists():
            return None
        version = path.stat().st_mtime_ns
        if task.id not in self.loaded or self.loaded[task.id][2] != version:
            details = read_serialized(path).get("labeling", {})
            self.loaded[task.id] = (load_estimator(path), details, version)
        details = self.loaded[task.id][1]
        return self.loaded[task.id] if details.get("columns", task.output_columns) == task.output_columns else None

    def describe(self, task: Task) -> Optional[str]:
        """Class and training time of the live model, or None."""
        live = self.live(task)
        return live and f"{type(live[0]).__name__} {live[1].get('trained', '')[:19].replace('T', ' ')}".strip()

    def train(self, task: Task, estimator: str, examples: list[tuple]) -> None:
        """
        Train a new model on (sample, candidates, value) examples, measure it on held-out ones and make it live.

        Labels that no longer line up with their text are skipped. Raises ValueError when there is nothing to learn.
        """
        rows = [(task_inputs(task, sample, candidates), task_targets(task, sample, value))
                for sample, candidates, value in examples]
        rows = [(inputs, targets) for inputs, targets in rows if len(inputs) == len(targets)]
        if not rows:
            raise ValueError(f"{task.name}: no saved labels.")
        inputs, targets = (np.vstack(arrays) for arrays in zip(*rows))
        if not np.ptp(targets, axis=0).any():
            raise ValueError(f"{task.name}: needs at least two different answers.")

        def build():
            return ESTIMATORS[estimator](input_width(task), len(task.output_columns), task.multi_label)

        accuracy, baseline = held_out_accuracy(build, rows, task.multi_label) or (None, None)
        model = train(build(), inputs, targets, task.multi_label)
        self.folder.mkdir(parents=True, exist_ok=True)
        details = {"columns": task.output_columns, "trained": timestamp(), "samples": len(rows), "estimator": estimator,
                   "accuracy": accuracy, "baseline": baseline}
        write_serialized({**model.serialize(), "labeling": details}, self.path(task))

    def probabilities(self, task: Task, sample, candidates: list) -> NDArray:
        """(rows, output_columns) probabilities for one sample; uniform without a model, empty if untrainable."""
        if not task.trainable:
            return np.zeros((0, 0))
        inputs, columns = task_inputs(task, sample, candidates), len(task.output_columns)
        live = self.live(task)
        if live is None or not len(inputs):
            return np.full((len(inputs), columns), 0.5 if task.multi_label else 1.0 / columns)
        output = predict(live[0], inputs, task.multi_label)
        if output.shape != (len(inputs), columns):
            raise ValueError(f"The {task.name} model returned {output.shape}, expected {(len(inputs), columns)}.")
        return output

    def all_probabilities(self, task: Task, dataset, candidates_for) -> dict[str, NDArray]:
        """Probabilities for every sample, kept until the model, task or dataset changes."""
        live = self.live(task)
        key = (dataset.sha256, tuple(task.output_columns), task.n_candidates, live and live[2])
        if self.predicted.get(task.id, (None,))[0] != key:
            answers = {sample.id: self.probabilities(task, sample, candidates_for(task, sample))
                       for sample in dataset.samples}
            self.predicted[task.id] = (key, answers)
        return self.predicted[task.id][1]
