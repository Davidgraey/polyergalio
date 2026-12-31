"""The Sure or Unsure choice shared by the editors."""

import streamlit as st

from session.draft import TaskDraft
from tasks.values import SURENESS, sureness


def sure_control(draft: TaskDraft, name: str, confidence: float, label: str = "How sure are you?", **options) -> float:
    """Sure and Unsure buttons; returns the confidence to store, unchanged unless the other one is picked."""
    current = sureness(confidence)
    choice = st.segmented_control(label, list(SURENESS), default=current, key=draft.key(name), required=True, **options)
    return confidence if choice == current else SURENESS[choice]


def draft_confidence(draft: TaskDraft, label: str = "How sure are you?") -> None:
    """The choice for the whole label."""

    def store() -> None:
        draft.edit(lambda content: content.update(confidence=SURENESS[st.session_state[draft.key("confidence")]]))

    sure_control(draft, "confidence", draft.content["confidence"], label, on_change=store)


def next_confidence(draft: TaskDraft) -> float:
    """The choice for the next tag or span."""
    draft.view["confidence"] = sure_control(draft, "next_confidence", draft.view.get("confidence", 1.0))
    return draft.view["confidence"]
