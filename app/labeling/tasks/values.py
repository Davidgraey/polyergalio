"""
Label values: how each task type stores an answer, and how one is started, checked and summarized.

    classification            {"label": str}, or {"labels": [str, ...]} when multi-label
    token                     {"tokens": [{"text", "start", "end", "tag", "confidence"}]}
    span                      {"spans": [{"text", "start", "end", "label", "confidence", "token_start", "token_end"}]}
    contrastive               {"anchor_id": str, "pairs": [{"sample_id", "relation", "confidence"}]}
    preference                {"shown": [version id, ...] in the order on screen, "choice": version id or "none"}

Offsets are stored with the text they cover, so a label can be checked against its dataset at any time.
"""

from collections import Counter

import numpy as np
from numpy.typing import NDArray

from tasks.definitions import OUTSIDE_TAG, Task, TaskType
from tasks.text import group_spans, tokenize
from tasks.versions import NONE_GOOD

SURENESS = {"Sure": 1.0, "Unsure": 0.5}

ITEM_KEYS = {
    TaskType.TOKEN: ("tokens", "tag"),
    TaskType.SPAN: ("spans", "label"),
    TaskType.CONTRASTIVE: ("pairs", "relation"),
}


def items_of(task: Task, value: dict) -> list[dict]:
    """The separately labeled parts of a value; empty when there is one answer."""
    return value[ITEM_KEYS[task.type][0]] if task.type in ITEM_KEYS else []


def labels_of(task: Task, value: dict) -> list[str]:
    """Every label a value uses."""
    if task.type == TaskType.CLASSIFICATION:
        return value["labels"] if task.multi_label else [value["label"]]
    if task.type == TaskType.PREFERENCE:
        return [value["choice"]]
    return [item[ITEM_KEYS[task.type][1]] for item in items_of(task, value)]


def starting_value(task: Task, sample, candidates: list, probabilities: NDArray | None = None) -> dict:
    """An empty answer, or the model's when its (rows, output_columns) probabilities are given."""
    if task.type == TaskType.PREFERENCE:
        return {"shown": [version.id for version in candidates], "choice": None}
    guesses = [] if probabilities is None else [task.output_columns[index] for index in probabilities.argmax(axis=-1)]
    if task.type == TaskType.CLASSIFICATION:
        if task.multi_label:
            chosen = [] if probabilities is None else [
                label for label, chance in zip(task.labels, probabilities[0]) if chance >= 0.5
            ]
            return {"labels": chosen}
        return {"label": guesses[0] if guesses else None}
    if task.type == TaskType.TOKEN:
        tokens = tokenize(sample.text)
        tags = guesses or [task.labels[0]] * len(tokens)
        return {"tokens": [{"text": text, "start": start, "end": end, "tag": tag, "confidence": 1.0}
                           for (text, start, end), tag in zip(tokens, tags)]}
    if task.type == TaskType.SPAN:
        return {"spans": [{**span, "confidence": 1.0} for span in group_spans(sample.text, guesses)]}
    relations = guesses or [None] * len(candidates)
    return {"anchor_id": sample.id, "pairs": [
        {"sample_id": candidate.id, "relation": relation, "confidence": 1.0}
        for candidate, relation in zip(candidates, relations)
    ]}


def sureness(confidence: float) -> str:
    """The nearest of ``Sure`` and ``Unsure``."""
    return min(SURENESS, key=lambda name: abs(SURENESS[name] - confidence))


def overall_confidence(task: Task, value: dict, default: float) -> float:
    """Mean confidence of the labeled parts, or the default when there are none."""
    confidences = [item["confidence"] for item in items_of(task, value)]
    return round(float(np.mean(confidences)) if confidences else float(default), 4)


def is_confidence(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= value <= 1.0


def check_offsets(item: dict, text: str) -> bool:
    """Whether an item's offsets cover exactly the text it stores."""
    start, end = item.get("start"), item.get("end")
    return isinstance(start, int) and isinstance(end, int) and 0 <= start < end and text[start:end] == item.get("text")


def check_value(task: Task, sample, value, confidence, known_ids) -> list[str]:
    """Problems with a label, worded for the annotator; empty when it is valid."""
    if not isinstance(value, dict):
        return ["The label is not an object."]
    problems = [] if is_confidence(confidence) else ["Confidence must be between 0 and 1."]

    if task.type == TaskType.CLASSIFICATION:
        if not task.multi_label:
            return problems + ([] if value.get("label") in task.labels else ["Pick a label."])
        labels = value.get("labels")
        if not isinstance(labels, list) or any(label not in task.labels for label in labels):
            return problems + ["Labels must come from this task."]
        return problems + ([] if len(set(labels)) == len(labels) else ["Duplicate labels."])

    if task.type == TaskType.PREFERENCE:
        if not sample.versions:
            return problems + ["This sample has no versions to choose from."]
        shown = value.get("shown")
        if not isinstance(shown, list) or sorted(map(str, shown)) != sorted(version.id for version in sample.versions):
            return problems + ["The versions changed after this answer was started. Discard it and choose again."]
        return problems + ([] if value.get("choice") in (*shown, NONE_GOOD) else ["Pick a version, or None are good."])

    key, label_key = ITEM_KEYS[task.type]
    items = value.get(key)
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        return problems + [f"The label needs a list of {key}."]
    if not items and task.type != TaskType.SPAN:
        return problems + [f"There are no {key} to save."]

    for number, item in enumerate(items, 1):
        name = f"{key[:-1].capitalize()} {number}"
        if item.get(label_key) not in task.labels:
            problems.append(f"{name}: choose a {label_key}.")
        if not is_confidence(item.get("confidence")):
            problems.append(f"{name}: confidence must be between 0 and 1.")
        if task.type == TaskType.CONTRASTIVE:
            if item.get("sample_id") not in known_ids or item.get("sample_id") == sample.id:
                problems.append(f"{name}: unknown candidate {item.get('sample_id')}.")
        elif not check_offsets(item, sample.text):
            problems.append(f"{name}: offsets do not match the text.")

    if task.type == TaskType.TOKEN and len(items) != len(tokenize(sample.text)):
        problems.append("The tokens do not cover the whole text.")
    identity = ("sample_id",) if task.type == TaskType.CONTRASTIVE else ("start", "end", label_key)
    if len({tuple(str(item.get(name)) for name in identity) for item in items}) != len(items):
        problems.append(f"Duplicate {key}.")
    return problems


def summarize_value(task: Task, value: dict | None) -> str:
    """One short line for tables."""
    if value is None:
        return "—"
    if task.type == TaskType.SPAN:
        line = "; ".join(f"{span['label']}: {span['text']}" for span in value["spans"]) or "(no spans)"
        return line if len(line) <= 80 else f"{line[:79]}…"
    if task.type == TaskType.CLASSIFICATION:
        return ", ".join(labels_of(task, value)) or "(none)"
    if task.type == TaskType.PREFERENCE:
        if value["choice"] in value["shown"]:
            return f"Version {value['shown'].index(value['choice']) + 1} of {len(value['shown'])}"
        return "None are good" if value["choice"] == NONE_GOOD else "—"
    counts = Counter(label for label in labels_of(task, value) if label != OUTSIDE_TAG)
    return ", ".join(f"{label} ×{count}" for label, count in counts.items()) or "(nothing tagged)"
