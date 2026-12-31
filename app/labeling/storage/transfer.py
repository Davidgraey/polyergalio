"""Labels in and out of dataset files. Each task reads and writes one ``{task}_labels`` column."""

import json

import pandas as pd

from storage.dataset import Dataset
from storage.label_store import LabelEvent, LabelStore
from tasks.definitions import Task, TaskType
from tasks.values import ITEM_KEYS, check_value
from tasks.versions import NONE_GOOD


def parse_label(task: Task, cell) -> tuple[dict, float]:
    """
    Read one label cell as (value, confidence); raises ValueError when it cannot be read.

    Accepts ``{"value", "confidence"}``, a bare value, or for classification a plain label (``a|b`` when multi-label).
    """
    classification = task.type == TaskType.CLASSIFICATION
    if isinstance(cell, str) and classification and not cell.strip().startswith(("{", "[")):
        names = [name.strip() for name in cell.split("|") if name.strip()]
        return ({"labels": names} if task.multi_label else {"label": cell.strip()}), 1.0
    content = json.loads(cell) if isinstance(cell, str) else cell
    if classification and isinstance(content, list):
        content = {"labels": content}
    if not isinstance(content, dict):
        raise ValueError("expected an object")
    if "value" in content:
        return content["value"], content.get("confidence", 1.0)
    expected = ("label", "labels") if classification else ITEM_KEYS.get(task.type, ("choice",))[:1]
    if not any(key in content for key in expected):
        raise ValueError(f"expected 'value' or {expected[0]!r}")
    return content, 1.0


def importable_count(store: LabelStore, dataset: Dataset, tasks: list[Task]) -> int:
    """Label cells whose sample has no saved label yet."""
    return sum(task.labels_column.lower() in sample.extra and store.label(sample.id, task.id) is None
               for task in tasks for sample in dataset.samples)


def import_labels(store: LabelStore, dataset: Dataset, tasks: list[Task], annotator: str) -> tuple[int, list[dict]]:
    """
    Append the dataset's label cells to the log, skipping samples that already have a label.

    Returns
    -------
    tuple
        Number imported, and one row per rejected cell.
    """
    imported, rejected = 0, []
    for task in tasks:
        column = task.labels_column.lower()
        for sample in dataset.samples:
            if column not in sample.extra or store.label(sample.id, task.id) is not None:
                continue
            try:
                value, confidence = parse_label(task, sample.extra[column])
                problems = check_value(task, sample, value, confidence, dataset.by_id)
            except ValueError as error:
                problems = [str(error)]
            if problems:
                rejected.append({"task": task.name, "sample_id": sample.id, "problem": " ".join(problems[:3])})
                continue
            store.append(LabelEvent(sample.id, task.id, value, float(confidence), f"import:{dataset.name}", "initial",
                                    note=f"from column {column} by {annotator}"))
            imported += 1
    return imported, rejected


def export_table(
    store: LabelStore, dataset: Dataset, tasks: list[Task], predictions: dict | None = None,
) -> pd.DataFrame:
    """One row per sample with a ``{task}_labels`` column per task, plus ``{task}_pred`` when predictions are given."""
    rows = []
    for sample in dataset.samples:
        row = {"id": sample.id, "text": sample.text}
        if sample.context:
            row["context"] = json.dumps(sample.context, ensure_ascii=False)
        if sample.versions:
            row["versions"] = json.dumps([version.to_dict() for version in sample.versions], ensure_ascii=False)
        for task in tasks:
            label = store.label(sample.id, task.id)
            row[task.labels_column] = label and json.dumps(
                {"value": label["value"], "confidence": label["confidence"]}, ensure_ascii=False)
            if predictions is not None and task.id in predictions:
                row[f"{task.id}_pred"] = json.dumps(predictions[task.id][sample.id].round(6).tolist())
        rows.append(row)
    return pd.DataFrame(rows)


def export_records(store: LabelStore, dataset: Dataset, tasks: list[Task]) -> str:
    """JSONL of every labeled sample with who labeled it and when."""
    kept = ("value", "confidence", "annotator", "ts", "event_id")
    lines = []
    for sample in dataset.samples:
        labels = {task.id: store.label(sample.id, task.id) for task in tasks}
        labels = {task_id: {key: label[key] for key in kept} for task_id, label in labels.items() if label}
        if labels:
            record = {"sample_id": sample.id, "text": sample.text, "labels": labels}
            lines.append(json.dumps(record, ensure_ascii=False))
    return "".join(f"{line}\n" for line in lines)


def chosen_versions(store: LabelStore, dataset: Dataset, tasks: list[Task]) -> list[tuple]:
    """(shared fields, best version, other versions) of every preference that has a winner."""
    found = []
    for task in tasks:
        for sample in dataset.samples if task.type == TaskType.PREFERENCE else []:
            label = store.label(sample.id, task.id)
            if label is None or label["value"]["choice"] == NONE_GOOD:
                continue
            best = [version for version in sample.versions if version.id == label["value"]["choice"]]
            others = [version for version in sample.versions if version.id != label["value"]["choice"]]
            shared = {"sample_id": sample.id, "task": task.id, "prompt": sample.text, "context": sample.context,
                      "confidence": label["confidence"], "annotator": label["annotator"]}
            found += [(shared, version, others) for version in best]
    return found


def export_pairs(store: LabelStore, dataset: Dataset, tasks: list[Task]) -> str:
    """JSONL with one line per beaten version, for reward models and preference losses."""
    return "".join(
        json.dumps({**shared, "chosen": best.to_dict(), "rejected": other.to_dict()}, ensure_ascii=False) + "\n"
        for shared, best, others in chosen_versions(store, dataset, tasks) for other in others
    )


def export_chosen(store: LabelStore, dataset: Dataset, tasks: list[Task]) -> str:
    """JSONL with one line per best version, for training a generator directly."""
    return "".join(json.dumps({**shared, "chosen": best.to_dict()}, ensure_ascii=False) + "\n"
                   for shared, best, _ in chosen_versions(store, dataset, tasks))
