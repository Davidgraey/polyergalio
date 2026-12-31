"""One label, or several, for the whole sample."""

import streamlit as st

from interface.editors.confidence import draft_confidence
from session.draft import TaskDraft


def classification_editor(draft: TaskDraft) -> None:
    task, key = draft.task, draft.key("label")
    name = "labels" if task.multi_label else "label"

    def store() -> None:
        draft.edit(lambda content: content["value"].update({name: st.session_state[key]}))

    st.pills(task.prompt, task.labels, selection_mode="multi" if task.multi_label else "single",
             default=draft.value[name], key=key, on_change=store, label_visibility="collapsed")
    draft_confidence(draft)
