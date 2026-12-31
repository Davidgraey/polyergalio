"""Icons, colors, local times, Markdown-safe text and tables."""

import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from tasks.definitions import Task, TaskType

TASK_ICONS = {
    TaskType.CLASSIFICATION: ":material/rule:",
    TaskType.TOKEN: ":material/sell:",
    TaskType.SPAN: ":material/segment:",
    TaskType.CONTRASTIVE: ":material/compare_arrows:",
    TaskType.PREFERENCE: ":material/trophy:",
}
TASK_TYPE_NAMES = {
    TaskType.CLASSIFICATION: "Classify the whole sample",
    TaskType.TOKEN: "Tag every token",
    TaskType.SPAN: "Mark labeled spans",
    TaskType.CONTRASTIVE: "Compare with other samples",
    TaskType.PREFERENCE: "Choose the best generated version",
}
STATUS_COLORS = {"saved": "green", "reviewed": "green", "edited": "orange", "draft": "blue", "suggested": "violet",
                 "unlabeled": "gray"}
ENOUGH_SAMPLES = 30


def plain(text) -> str:
    """Text with Markdown punctuation escaped."""
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", str(text))


def paragraphs(text: str) -> str:
    """Text as Markdown that keeps its line breaks and indentation."""
    lines = [line.expandtabs(4) for line in text.splitlines()]
    return "  \n".join("\u00a0" * (len(line) - len(line.lstrip())) + plain(line.lstrip()) for line in lines)


def local_time(saved: str) -> str:
    """A saved UTC time in the browser's time zone."""
    if not saved:
        return ""
    zone = st.context.timezone
    moment = datetime.fromisoformat(saved)
    return f"{moment.astimezone(ZoneInfo(zone)) if zone else moment:%Y-%m-%d %H:%M}{'' if zone else ' UTC'}"


def describe_quality(details: dict) -> str:
    """Whether a model's held-out accuracy is worth trusting, in a few words."""
    if "accuracy" not in details:
        return "Not measured"
    if details["samples"] < ENOUGH_SAMPLES or details["accuracy"] is None:
        return "Too few labels to tell"
    return "Better than guessing" if details["accuracy"] > details["baseline"] else "No better than guessing"


def badge(text: str, task: Task, label: str) -> str:
    """Markdown badge in the label's color."""
    return f":{task.color(label)}-badge[{plain(text)}]"


def highlight(text: str, spans: list[dict], task: Task) -> str:
    """Text with each span as a colored badge; overlapping spans each get their own."""
    parts, position = [], 0
    for span in sorted(spans, key=lambda member: (member["start"], -member["end"])):
        parts.append(plain(text[position:span["start"]].strip()))
        parts.append(badge(f"{span['text']} · {span['label']}", task, span["label"]))
        position = max(position, span["end"])
    parts.append(plain(text[position:].strip()))
    return " ".join(part for part in parts if part)


def show_table(rows: list[dict] | pd.DataFrame, **options) -> None:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", **options)
