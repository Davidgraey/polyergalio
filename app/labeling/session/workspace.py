"""What one run of the app works on."""

import zlib
from dataclasses import dataclass

import numpy as np

from storage.dataset import Dataset, Sample
from storage.project import Project
from tasks.definitions import Task, TaskType
from tasks.versions import Version

INITIAL, RELABEL = "Initial", "Relabel"


def draft_key(task: Task, sample_id: str) -> str:
    return f"{task.id}::{sample_id}"


def stable_order(count: int, *seeds: str) -> np.ndarray:
    """A shuffle of range(count) that is the same every time for the same seeds."""
    return np.random.default_rng(zlib.crc32("|".join(seeds).encode("utf-8"))).permutation(count)


@dataclass
class Workspace:
    """The open dataset and project, with the annotator's session settings."""

    dataset: Dataset
    project: Project
    tasks: list[Task]
    annotator: str
    mode: str
    prefill: bool

    @property
    def active(self) -> list[Task]:
        return [task for task in self.tasks if not task.archived]

    def labeled(self, task: Task) -> dict[str, dict]:
        """Current labels of a task for samples in this dataset."""
        labels = self.project.labels.labels_for(task.id)
        return {sample_id: label for sample_id, label in labels.items() if sample_id in self.dataset.by_id}

    def complete(self) -> set[str]:
        """Samples with a saved label for every active task."""
        labeled = [self.labeled(task) for task in self.active]
        return {sample.id for sample in self.dataset.samples if all(sample.id in labels for labels in labeled)}

    def reviewed(self, task: Task) -> set[str]:
        """Samples whose current label was saved or confirmed in relabel mode."""
        return {sample_id for sample_id, label in self.labeled(task).items() if label["mode"] == RELABEL.lower()}

    def needs_work(self, task: Task, sample_id: str) -> bool:
        """Whether a sample has no saved label, or has unsaved edits, for a task."""
        labels = self.project.labels
        return labels.label(sample_id, task.id) is None or labels.draft(draft_key(task, sample_id)) is not None

    def candidates(self, task: Task, sample: Sample) -> list[Sample] | list[Version]:
        """
        What a task compares: samples for an anchor, or a sample's versions in shuffled order.

        A draft or saved label keeps the ones it started with.
        """
        if task.type not in (TaskType.CONTRASTIVE, TaskType.PREFERENCE):
            return []
        labels = self.project.labels
        started = labels.draft(draft_key(task, sample.id)) or labels.label(sample.id, task.id)
        if task.type == TaskType.PREFERENCE:
            versions = {version.id: version for version in sample.versions}
            if started:
                return [versions[name] for name in started["value"]["shown"] if name in versions]
            return [sample.versions[index] for index in stable_order(len(versions), sample.id, task.id)]
        if started:
            pairs = started["value"]["pairs"]
            return [self.dataset.by_id[pair["sample_id"]] for pair in pairs if pair["sample_id"] in self.dataset.by_id]
        samples = self.dataset.samples
        chosen = [samples[index] for index in stable_order(len(samples), sample.id, task.id)]
        return [candidate for candidate in chosen if candidate.id != sample.id][:task.n_candidates]

    def probabilities(self, task: Task) -> dict:
        """Model probabilities for every sample."""
        return self.project.models.all_probabilities(task, self.dataset, self.candidates)

    def examples(self, task: Task) -> list[tuple]:
        """Saved labels as (sample, candidates, value) for training."""
        samples = self.dataset.by_id
        examples = []
        for sample_id, label in self.labeled(task).items():
            pairs = label["value"].get("pairs", [])
            candidates = [samples[pair["sample_id"]] for pair in pairs if pair["sample_id"] in samples]
            examples.append((samples[sample_id], candidates, label["value"]))
        return examples
