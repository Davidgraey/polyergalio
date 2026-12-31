"""Data tab: progress per task, label import, ranking, records, integrity and the audit log."""

import pandas as pd
import streamlit as st

from interface.formatting import local_time, plain, show_table
from models.uncertainty import LABEL_STRATEGIES, MODEL_STRATEGIES
from session.queue import score_table
from session.state import notify
from session.workspace import Workspace
from storage.transfer import import_labels, importable_count
from tasks.values import check_value, summarize_value


def import_dataset_labels(work: Workspace) -> None:
    imported, rejected = import_labels(work.project.labels, work.dataset, work.tasks, work.annotator)
    st.session_state["rejected"] = rejected
    notify("warning" if rejected else "success", f"Imported {imported} label(s), rejected {len(rejected)}.")


def data_tab(work: Workspace) -> None:
    summary(work)
    ranking, records, integrity, audit = st.tabs(["Uncertainty", "Records", "Integrity", "Audit log"])
    with ranking:
        uncertainty_table(work)
    with records:
        records_table(work)
    with integrity:
        integrity_table(work)
    with audit:
        audit_table(work)


def summary(work: Workspace) -> None:
    dataset, store = work.dataset, work.project.labels
    with st.container(border=True):
        st.markdown(f"##### {plain(dataset.name)}")
        st.caption(f"{len(dataset.samples)} samples · {len(store.current)} current labels · {len(store.events)} log "
                   f"events · sha256 {dataset.sha256[:12]}")
        rows = []
        for task in work.active:
            confidences = [label["confidence"] for label in work.labeled(task).values()]
            rows.append({"task": task.name, "type": task.type.value, "labeled": len(confidences),
                         "coverage": len(confidences) / len(dataset.samples),
                         "mean confidence": pd.Series(confidences, dtype=float).mean(),
                         "label column": task.labels_column})
        show_table(rows, column_config={"coverage": st.column_config.ProgressColumn(format="percent", max_value=1.0)})
        waiting = importable_count(store, dataset, work.tasks)
        if waiting:
            st.button(f"Import {waiting} label(s) already in the dataset", icon=":material/upload:",
                      on_click=import_dataset_labels, args=(work,), disabled=not work.annotator)
        if st.session_state.get("rejected"):
            st.caption("Rejected in the last import")
            show_table(st.session_state["rejected"])


def uncertainty_table(work: Workspace) -> None:
    strategy = st.selectbox("Score", [*MODEL_STRATEGIES, *LABEL_STRATEGIES], key="ranking_strategy")
    table = score_table(work, strategy)
    table.insert(0, "highest", table.max(axis=1))
    table = table.sort_values("highest", ascending=False, na_position="last").rename_axis("sample").reset_index()
    show_table(table.rename(columns={task.id: task.name for task in work.active}))


def records_table(work: Workspace) -> None:
    labels = {task.name: (task, work.labeled(task)) for task in work.active}
    show_table([
        {"sample": sample.id, "text": sample.text,
         **{name: summarize_value(task, saved[sample.id]["value"]) if sample.id in saved else None
            for name, (task, saved) in labels.items()}}
        for sample in work.dataset.samples
    ])


def integrity_table(work: Workspace) -> None:
    """Re-check every current label against the dataset and the task definitions."""
    tasks, samples = {task.id: task for task in work.tasks}, work.dataset.by_id
    problems = []
    for (sample_id, task_id), label in work.project.labels.current.items():
        if sample_id not in samples or task_id not in tasks:
            found = ["The sample is not in the dataset." if sample_id not in samples else "The task no longer exists."]
        else:
            found = check_value(tasks[task_id], samples[sample_id], label["value"], label["confidence"], samples)
        problems += [{"sample": sample_id, "task": task_id, "problem": problem} for problem in found]
    if problems:
        show_table(problems)
    else:
        st.success("Every saved label matches the dataset and its task.", icon=":material/verified:")


def audit_table(work: Workspace) -> None:
    tasks = {task.id: task for task in work.tasks}
    show_table([
        {"seq": event["seq"], "time": local_time(event["ts"]), "action": event.get("note") or event["op"],
         "annotator": event["annotator"], "sample": event["sample_id"], "task": event["task_id"],
         "label": summarize_value(tasks[event["task_id"]], event["value"]) if event["task_id"] in tasks else None,
         "confidence": event["confidence"], "model": event.get("model")}
        for event in work.project.labels.events[:-301:-1]
    ])
