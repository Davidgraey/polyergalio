"""Everything saved for one dataset: its task definitions, manifest, label log and trained models."""

import os
from pathlib import Path

from models.model_store import ModelStore
from storage.dataset import Dataset, list_datasets
from storage.files import read_json, timestamp, write_json
from storage.label_store import LabelStore
from tasks.definitions import Task
from tasks.editing import slugify

DATA_FOLDER = Path(os.environ.get("HITL_DATA_DIR") or Path(__file__).resolve().parents[1] / "data")
DATASETS_FOLDER = DATA_FOLDER / "datasets"


def project_folder(dataset_name: str) -> Path:
    return DATA_FOLDER / "projects" / slugify(Path(dataset_name).stem, "dataset")


def read_tasks(root: Path) -> list[Task]:
    """Saved task definitions of a project folder; empty before any are chosen."""
    return [Task.from_dict(task) for task in read_json(root / "tasks.json", [])]


def other_tasks(dataset_name: str) -> dict[str, list[Task]]:
    """Tasks in use on every other dataset, by dataset file name."""
    own = project_folder(dataset_name)
    found = {name: [task for task in read_tasks(project_folder(name)) if not task.archived]
             for name in list_datasets(DATASETS_FOLDER) if project_folder(name) != own}
    return {name: tasks for name, tasks in found.items() if tasks}


class Project:
    """One dataset's working folder."""

    def __init__(self, root: Path):
        self.root = root
        self.manifest_path = root / "manifest.json"
        self.labels = LabelStore(root)
        self.models = ModelStore(root / "models")

    def tasks(self) -> list[Task]:
        return read_tasks(self.root)

    def save_tasks(self, tasks: list[Task]) -> None:
        write_json(self.root / "tasks.json", [task.to_dict() for task in tasks])

    def matches(self, dataset: Dataset) -> bool:
        """Whether the dataset is the file labeling started with; the first one seen is recorded."""
        manifest = read_json(self.manifest_path, {})
        if not manifest:
            write_json(self.manifest_path, {"dataset": dataset.name, "sha256": dataset.sha256,
                                            "n_samples": len(dataset.samples), "created": timestamp()})
        return manifest.get("sha256", dataset.sha256) == dataset.sha256

    def accept(self, dataset: Dataset) -> None:
        """Record a changed dataset file as the current version."""
        manifest = read_json(self.manifest_path, {})
        history = [*manifest.get("sha256_history", []), {"sha256": manifest.get("sha256"), "replaced": timestamp()}]
        write_json(self.manifest_path, {**manifest, "sha256": dataset.sha256, "sha256_history": history})
