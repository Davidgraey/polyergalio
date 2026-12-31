"""Streamlit session state: the pending notice and the editor state of each task and sample."""

import streamlit as st


def notify(level: str, text: str) -> None:
    """Show a message on the next run. ``level`` is ``success``, ``info``, ``warning`` or ``error``."""
    st.session_state["notice"] = (level, text)


def show_notice(header) -> None:
    """
    Draw the pending message: a success beside the title, where it moves nothing, and the rest below it.

    The container below is always there, so the page keeps its open sections.
    """
    level, text = st.session_state.pop("notice", (None, None))
    if level == "success":
        header.success(text, icon=":material/check_circle:")
    with st.container():
        if level and level != "success":
            getattr(st, level)(text, icon=f":material/{level}:")


def editor_state(task_id: str, sample_id: str) -> dict:
    """Selections that are not part of the draft, such as the highlighted tokens."""
    return st.session_state.setdefault(f"editor::{task_id}::{sample_id}", {"version": 0})
