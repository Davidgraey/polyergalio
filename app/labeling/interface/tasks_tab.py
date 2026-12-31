"""Tasks tab: edit, archive and add labeling tasks."""

from dataclasses import replace

import streamlit as st

from interface.formatting import TASK_ICONS, TASK_TYPE_NAMES, badge, plain
from session.state import notify
from session.workspace import Workspace
from storage.project import Project
from tasks.definitions import LABEL_COLORS, OUTSIDE_TAG, QUESTIONS, Task, TaskType
from tasks.editing import create_task, edit_task


def replace_task(project: Project, updated: Task) -> None:
    project.save_tasks([updated if task.id == updated.id else task for task in project.tasks()])


def toggle_archive(project: Project, task: Task) -> None:
    replace_task(project, replace(task, archived=not task.archived))


def form_values(prefix: str) -> dict:
    """Current values of the widgets whose keys start with a prefix."""
    return {key.removeprefix(prefix): value for key, value in st.session_state.items() if key.startswith(prefix)}


def save_edit(project: Project, task: Task, prefix: str) -> None:
    values = {"n_candidates": task.n_candidates, "new_labels": "", "definitions": "", **form_values(prefix)}
    colors = {label: values.pop(f"color::{label}") for label in task.labels if f"color::{label}" in values}
    try:
        updated = edit_task(task, project.tasks(), **values, label_colors=colors)
    except ValueError as error:
        notify("warning", str(error))
        return
    replace_task(project, updated)
    st.session_state[f"{prefix}new_labels"] = ""
    st.session_state[f"{prefix}definitions"] = definition_lines(updated)
    notify("success", f"Saved {updated.name}.")


def add_task(project: Project, prefix: str) -> None:
    tasks = project.tasks()
    try:
        task = create_task(tasks, **form_values(prefix))
    except ValueError as error:
        notify("warning", str(error))
        return
    project.save_tasks([*tasks, task])
    for key in form_values(prefix):
        del st.session_state[prefix + key]
    notify("success", f"Added {task.name}.")


def definition_lines(task: Task) -> str:
    return "\n".join(f"{label}: {task.label_definitions.get(label, '')}" for label in task.labels)


def tasks_tab(work: Workspace) -> None:
    for task in work.tasks:
        with st.expander(f"{TASK_ICONS[task.type]} {plain(task.name)}{' · archived' if task.archived else ''}"):
            task_form(work.project, task)
    with st.expander("New task", icon=":material/add_circle:"):
        new_task_form(work.project, work.dataset.has_versions)


def task_form(project: Project, task: Task) -> None:
    prefix = f"edit::{task.id}::"
    st.markdown(" ".join([TASK_TYPE_NAMES[task.type], *(badge(label, task, label) for label in task.labels)]))
    with st.form(prefix, border=False):
        st.text_input("Name", task.name, key=f"{prefix}name")
        st.text_input("Question", task.question, key=f"{prefix}question", placeholder=QUESTIONS[task.type],
                      help="Shown above the editor.")
        st.text_area("Rubric", task.rubric, key=f"{prefix}rubric", help="Instructions shown beside the editor.")
        if task.labels:
            label_fields(task, prefix)
        if task.type == TaskType.CONTRASTIVE:
            st.number_input("Candidates per anchor", 1, 10, task.n_candidates, key=f"{prefix}n_candidates")
        st.text_input("Label column in the dataset", task.label_col, key=f"{prefix}label_col",
                      placeholder=f"{task.id}_labels")
        st.form_submit_button("Save changes", icon=":material/save:", on_click=save_edit, args=(project, task, prefix))
    st.button("Restore" if task.archived else "Archive", key=f"archive::{task.id}", on_click=toggle_archive,
              args=(project, task), help="Archived tasks are hidden from labeling. Their labels are kept.")


def label_fields(task: Task, prefix: str) -> None:
    st.text_area("Label definitions", definition_lines(task), key=f"{prefix}definitions",
                 help="One line per label as `label: definition`.")
    st.text_input("Add labels, comma separated", key=f"{prefix}new_labels",
                  help="Each new label also needs a definition line above.")
    with st.container(horizontal=True):
        for label in task.labels:
            if label != OUTSIDE_TAG:
                st.selectbox(f"{plain(label)} color", LABEL_COLORS, index=LABEL_COLORS.index(task.color(label)),
                             key=f"{prefix}color::{label}", width=130)


def new_task_form(project: Project, has_versions: bool) -> None:
    prefix, types = "new::", [kind for kind in TaskType if has_versions or kind != TaskType.PREFERENCE]
    with st.form(prefix, border=False):
        st.text_input("Name", key=f"{prefix}name")
        st.text_input("Question", key=f"{prefix}question", placeholder="How does the customer feel overall?",
                      help="Shown above the editor.")
        st.selectbox("Type", types, key=f"{prefix}type", format_func=TASK_TYPE_NAMES.get)
        st.text_input("Labels, comma separated", key=f"{prefix}labels",
                      help="Token tasks get O automatically. Comparisons default to similar, dissimilar. Leave empty "
                           "to choose the best version.")
        st.text_area("Label definitions", key=f"{prefix}definitions",
                     placeholder="positive: The customer is satisfied.\nnegative: The customer is unhappy.",
                     help="One line per label as `label: definition`.")
        st.text_area("Rubric", key=f"{prefix}rubric", help="Instructions shown beside the editor.")
        st.checkbox("Allow several labels per sample (classification)", key=f"{prefix}multi_label")
        st.number_input("Candidates per anchor (comparison)", 1, 10, 4, key=f"{prefix}n_candidates")
        st.text_input("Label column in the dataset (optional)", key=f"{prefix}label_col")
        st.form_submit_button("Add task", icon=":material/add:", on_click=add_task, args=(project, prefix))
