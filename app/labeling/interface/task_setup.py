"""First step for a new dataset: choose what to label."""

import streamlit as st

from interface.formatting import TASK_ICONS, paragraphs, plain
from interface.parts import show_parts
from interface.tasks_tab import new_task_form
from storage.dataset import Dataset
from storage.project import Project, other_tasks
from tasks.definitions import DEFAULT_TASKS, PREFERENCE_TASK, TaskType

BEST, NEW = "Choose the best generated version", "Write a task"
COPY, EXAMPLES = "Copy tasks from another dataset", "Use the customer review examples"


def task_setup(project: Project, dataset: Dataset) -> None:
    st.header(f"What do you want to label in {plain(dataset.name)}?", anchor=False)
    st.caption(f"{len(dataset.samples)} samples. The first one:")
    first = dataset.samples[0]
    with st.container(border=True):
        st.markdown(paragraphs(first.text[:600]) or "No prompt")
        show_parts(first.context, named=True)
        if first.versions:
            st.caption(f"{len(first.versions)} generated versions")
    sources = {name: [task for task in tasks if dataset.has_versions or task.type != TaskType.PREFERENCE]
               for name, tasks in other_tasks(dataset.name).items()}
    sources = {name: tasks for name, tasks in sources.items() if tasks}
    options = [*([BEST] if dataset.has_versions else []), NEW, *([COPY] if sources else []), EXAMPLES]
    choice = st.radio("Tasks", options, index=None, key="task_source", label_visibility="collapsed")
    if choice == NEW:
        new_task_form(project, dataset.has_versions)
    elif choice:
        source = st.selectbox("Dataset to copy from", list(sources), key="copy_from") if choice == COPY else None
        tasks = sources[source] if source else [PREFERENCE_TASK] if choice == BEST else DEFAULT_TASKS
        for task in tasks:
            st.markdown(f"{TASK_ICONS[task.type]} **{plain(task.name)}**: {plain(task.prompt)}")
        st.button("Use these tasks", type="primary", icon=":material/check:", on_click=project.save_tasks,
                  args=(tasks,))
