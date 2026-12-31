"""Shared helpers for the Streamlit example app: page layout, runs and their results, and editable data."""

import os
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from page_runs import (
    RESULT_SUFFIX,
    Block,
    Result,
    clear_page,
    current,
    page_job,
    start_job,
    watch_job,
)

from polyergalio.visuals.visuals_constants import FULL_WIDTH, READABLE_STYLE

plt.rcParams.update(READABLE_STYLE)

TRANSIENT_KEYS = ("_run", "_regenerate", "_upload", "_button", "_section")


ACTIONS_KEY = "page_actions"
TABLE_KEY = "page_table"


# --------------- pages ---------------


def keep_settings() -> None:
    """Hold every setting while other pages are open; Streamlit drops the state of widgets that are not drawn."""
    for key in list(st.session_state):
        if not str(key).endswith(TRANSIENT_KEYS) and "_editor" not in str(key):
            st.session_state[key] = st.session_state[key]


def intro(question: str, idea: str, look_for: list[str]) -> None:
    """The top of a page: the question it answers, the idea behind it, and what to look for in the results."""
    st.session_state.pop(ACTIONS_KEY, None)
    st.markdown(f"#### {question}")
    idea_column, look_column = st.columns([3, 2])
    with idea_column.container(border=True):
        st.markdown(f"**The idea**\n\n{idea}")
    with look_column.container(border=True):
        st.markdown("**What to look for**\n\n" + "\n".join(f"- {item}" for item in look_for))


def page_sections():
    """
    Full-width sections below the introduction, one under the other.

    Returns
    -------
    settings, inside and results containers: the controls, closed by the buttons made in action_row; the model and its
    code; and what a run shows
    """
    panel = st.container(border=True)
    panel.subheader("Settings")
    settings = panel.container()
    st.session_state[ACTIONS_KEY] = panel.container(horizontal=True)
    inside = st.container()
    results = st.container()
    results.subheader("Results")
    return settings, inside, results


def setting_row(container, title: str = ""):
    """A row inside container whose widgets sit side by side and wrap when they run out of width."""
    if title:
        container.markdown(f"**{title}**")
    return container.container(horizontal=True, vertical_alignment="bottom")


def action_row():
    """Where the page's buttons go: the foot of the settings, or right here on a page without sections."""
    return st.session_state.get(ACTIONS_KEY, st)


# --------------- results ---------------


def scratch_path(name: str) -> str:
    """Path for a temporary output file, creating its folder."""
    folder = os.path.join(tempfile.gettempdir(), "polyergalio_app")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)


def emit_metrics(**values) -> None:
    """Headline numbers of the current result; underscores in names become spaces."""
    current().metrics.update({name.replace("_", " "): value for name, value in values.items()})


def emit_figure(title: str, figure, reading: str = "") -> None:
    """Add a figure to the current result."""
    current().blocks.append(Block("figure", title, figure, reading))


def emit_table(title: str, frame: pd.DataFrame, reading: str = "") -> None:
    """Add a table to the current result."""
    current().blocks.append(Block("table", title, frame, reading))


def emit_image(path: str, title: str, reading: str = "") -> None:
    """Add an image file, such as a GIF, to the current result."""
    with open(path, "rb") as handle:
        current().blocks.append(Block("image", title, handle.read(), reading))


def metric_text(value) -> object:
    """Three decimals, or three significant digits for a small number."""
    if not isinstance(value, float):
        return value
    return f"{value:.3f}" if value == 0 or abs(value) >= 0.01 else f"{value:.2g}"


def show_metrics(metrics: dict) -> None:
    width = min(max(len(metrics), 4), 6)
    for start in range(0, len(metrics), width):
        chosen = list(metrics.items())[start:start + width]
        for column, (name, value) in zip(st.columns(width), chosen):
            column.metric(name, metric_text(value))


def place_figure(figure) -> None:
    """Draw a figure as wide as its size asks for, so that text is the same size in all of them."""
    share = min(1.0, figure.get_figwidth() / FULL_WIDTH)
    column = st.container() if share > 0.9 else st.columns([share, 1 - share])[0]
    column.pyplot(figure)


def show_figure(figure) -> None:
    """Render a matplotlib figure and release it."""
    place_figure(figure)
    plt.close(figure)


def show_block(block: Block) -> None:
    """Title, how to read it, and the content."""
    if block.title:
        st.markdown(f"##### {block.title}")
    if block.reading:
        st.caption(block.reading)
    if block.kind == "table":
        st.dataframe(block.content)
    elif block.kind == "image":
        st.image(block.content)
    else:
        place_figure(block.content)


def show_result(result: Result) -> None:
    """Render a stored result: numbers, then figures and tables, then the log."""
    if result.error:
        st.error("The run failed.")
        st.code(result.error)
    show_metrics(result.metrics)
    for block in result.blocks:
        show_block(block)
    if result.text:
        with st.expander("Printed log"):
            st.code(result.text, language="text")


def run_panel(key: str, action, *args, label: str = "Run", **kwargs) -> None:
    """A run button, the progress of the run it starts, and the last result for key."""
    job = page_job()
    busy = job is not None and job.key != key
    if action_row().button(label, key=f"{key}_run", type="primary", disabled=busy, help="Another run is going on." if busy else None):
        start_job(key, action, *args, **kwargs)
        job = page_job()
    result = st.session_state.get(key + RESULT_SUFFIX)
    if job is not None and job.key == key:
        watch_job()
    elif result is not None:
        show_result(result)
    else:
        st.caption(f"Nothing yet. Press {label} above.")


# --------------- data ---------------


def edit_table(
    key: str,
    signature: tuple,
    generate,
    allow_upload: bool = True,
    dynamic_rows: bool = True,
    disabled: list = None,
):
    """
    Generated data in an editable table, with optional CSV upload. Edits survive a visit to another page; new data clears
    the page's results.

    Parameters
    ----------
    key : unique widget and state prefix
    signature : generator settings; a change regenerates the table
    generate : callable returning (frame, meta)
    allow_upload : offer a CSV upload that replaces the table
    dynamic_rows : allow adding and deleting rows
    disabled : columns the user may not edit

    Returns
    -------
    edited frame, the generator meta (None for uploads), and whether the
    table still matches what was generated
    """
    state = st.session_state
    frame_key, meta_key, version_key = f"{key}_frame", f"{key}_meta", f"{key}_version"
    generated_key, edited_key = f"{key}_generated", f"{key}_edited"

    if state.get(TABLE_KEY, key) != key:
        clear_page()
    state[TABLE_KEY] = key

    def load(frame, meta):
        clear_page()
        state[frame_key] = state[generated_key] = frame
        state[meta_key] = meta
        state[version_key] = state.get(version_key, 0) + 1

    table = st.expander("Edit data, or upload your own" if allow_upload else "Edit data")
    if allow_upload:
        upload = table.file_uploader("Upload a CSV to replace the table", type="csv", key=f"{key}_upload")
        if upload is not None:
            upload_id = (upload.name, upload.size)
            if state.get(f"{key}_upload_id") != upload_id:
                state[f"{key}_upload_id"] = upload_id
                load(pd.read_csv(upload), None)
    regenerate = action_row().button("Regenerate data", key=f"{key}_regenerate")
    if regenerate or key + "_signature" not in state or state[key + "_signature"] != signature:
        state[key + "_signature"] = signature
        load(*generate())
    elif edited_key in state and f"{key}_editor_{state[version_key]}" not in state:
        state[frame_key] = state[edited_key]
        state[version_key] += 1

    with table:
        edited = st.data_editor(
            state[frame_key],
            num_rows="dynamic" if dynamic_rows else "fixed",
            disabled=disabled or False,
            key=f"{key}_editor_{state[version_key]}",
            height=280,
        )
    state[edited_key] = edited
    unchanged = state[meta_key] is not None and edited.reset_index(drop=True).equals(state[generated_key].reset_index(drop=True))
    return edited, state[meta_key], unchanged
