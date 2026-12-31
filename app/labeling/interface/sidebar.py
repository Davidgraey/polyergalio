"""Sidebar: dataset, session settings, queue and export."""

import getpass
from pathlib import Path
from typing import Optional

import streamlit as st

from models.uncertainty import LABEL_STRATEGIES, MODEL_STRATEGIES
from session.queue import AVERAGE, HIGHEST, initial_order, ranked_order
from session.state import notify
from session.workspace import INITIAL, RELABEL, Workspace
from storage.dataset import list_datasets, save_upload
from storage.project import DATASETS_FOLDER
from storage.transfer import export_chosen, export_pairs, export_records, export_table
from tasks.definitions import TaskType


def import_upload() -> None:
    upload = st.session_state["upload"]
    if upload is None:
        return
    try:
        st.session_state["dataset"] = save_upload(DATASETS_FOLDER, upload.name, upload.getvalue()).name
    except ValueError as error:
        notify("error", f"Could not import {upload.name}: {error}")


def dataset_section() -> Optional[str]:
    """Upload or choose a dataset; returns its file name."""
    with st.expander("Data", expanded=True, icon=":material/database:"):
        st.file_uploader("Import a dataset", type=["csv", "jsonl"], key="upload", on_change=import_upload,
                         label_visibility="collapsed")
        st.caption("CSV or JSONL with a `text` column and an optional `id`. Add a `versions` column to choose between "
                   "generated outputs.")
        return st.selectbox("Dataset", list_datasets(DATASETS_FOLDER), key="dataset", placeholder="No datasets yet")


def session_section() -> tuple[str, str, bool]:
    """Annotator name, mode and whether to start from the model's answer."""
    with st.expander("Session", expanded=True, icon=":material/person:"):
        annotator = st.text_input("Annotator", getpass.getuser(), key="annotator", bind="query-params",
                                  help="Recorded with every label. The name is kept in the page address, so reloading "
                                       "or bookmarking the page keeps it.")
        mode = st.segmented_control("Mode", [INITIAL, RELABEL], default=INITIAL, key="mode", width="stretch",
                                    required=True, help="Initial walks the dataset. Relabel starts with the samples "
                                                        "most worth a second look.")
        prefill = st.toggle("Start from the model's answer", key="prefill",
                            help="Faster, but it can anchor annotators. Needs a trained model.")
    return annotator.strip(), mode, prefill


def queue_section(work: Workspace) -> tuple[list[str], dict]:
    """Sample ids in order, and in relabel mode the score and task behind each."""
    with st.expander("Queue", expanded=True, icon=":material/filter_list:"):
        if work.mode == INITIAL:
            shuffled = st.toggle("Shuffle", key="shuffle")
            hide_complete = st.toggle("Hide complete samples", value=True, key="hide_complete",
                                      help="Complete means every active task has a saved label.")
            return initial_order(work, shuffled, hide_complete), {}
        names = {task.id: task.name for task in work.active}
        strategy = st.selectbox("Look for", [*MODEL_STRATEGIES, *LABEL_STRATEGIES], key="strategy",
                                help="The model scores are entropy, least confidence and margin, in that order.")
        rank_by = st.selectbox("Rank by", [HIGHEST, AVERAGE, *names], key="rank_by",
                               format_func=lambda option: names.get(option, option))
        scope = "All" if strategy in LABEL_STRATEGIES else st.segmented_control(
            "Samples", ["All", "Labeled", "Unlabeled"], default="All", key="scope", width="stretch", required=True)
        hide_reviewed = st.toggle("Hide reviewed samples", value=True, key="hide_reviewed",
                                  help="Reviewed means the label was saved or confirmed in Relabel mode.")
        size = st.slider("Queue size", 5, 200, 25, 5, key="queue_size")
    reasons = ranked_order(work, strategy, rank_by, scope, size, hide_reviewed)
    return list(reasons), reasons


def export_section(work: Workspace) -> None:
    store, stem = work.project.labels, Path(work.dataset.name).stem
    with st.expander("Export", icon=":material/download:"):
        with_predictions = st.toggle("Include model predictions", key="export_predictions")
        st.download_button(
            "Dataset with labels (CSV)", icon=":material/table:", on_click="ignore", file_name=f"{stem}_labels.csv",
            data=lambda: export_table(
                store, work.dataset, work.tasks,
                {task.id: work.probabilities(task) for task in work.tasks if task.trainable}
                if with_predictions else None,
            ).to_csv(index=False),
        )
        st.download_button("Labels with authorship (JSONL)", icon=":material/download:", on_click="ignore",
                           file_name=f"{stem}_labels.jsonl", disabled=not store.current,
                           data=lambda: export_records(store, work.dataset, work.tasks))
        st.download_button("Full label log", icon=":material/receipt_long:", on_click="ignore",
                           file_name=f"{stem}_{store.log_path.name}", disabled=not store.events,
                           data=lambda: store.log_path.read_bytes())
        if any(task.type == TaskType.PREFERENCE for task in work.tasks):
            st.download_button("Preference pairs (JSONL)", icon=":material/thumbs_up_down:", on_click="ignore",
                               file_name=f"{stem}_pairs.jsonl",
                               help="One line per beaten version, with the chosen and the rejected one.",
                               data=lambda: export_pairs(store, work.dataset, work.tasks))
            st.download_button("Best versions (JSONL)", icon=":material/trophy:", on_click="ignore",
                               file_name=f"{stem}_best.jsonl", help="One line per best version.",
                               data=lambda: export_chosen(store, work.dataset, work.tasks))
