"""
Human-in-the-loop text labeling with polyergalio models.

Run from this folder so ``.streamlit/config.toml`` is used::

    streamlit run app.py

One sample is open at a time and every task labels it. Initial mode walks the dataset; Relabel mode starts with the
samples most worth a second look. Models are trained on the saved labels in the Training tab.

Datasets and projects live in ``data/``. Set ``HITL_DATA_DIR`` to use another folder.
"""

import sys
from pathlib import Path

import streamlit as st

APP_FOLDER = Path(__file__).resolve().parent
for folder in (APP_FOLDER.parents[1] / "src", APP_FOLDER):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from interface.data_tab import data_tab
from interface.labeling_tab import labeling_tab
from interface.sidebar import dataset_section, export_section, queue_section, session_section
from interface.task_setup import task_setup
from interface.tasks_tab import tasks_tab
from interface.training_tab import training_tab
from session.state import show_notice
from session.workspace import Workspace
from storage.dataset import Dataset, load_dataset
from storage.project import DATASETS_FOLDER, Project, project_folder

TABS = [":material/edit_note: Labeling", ":material/database: Data", ":material/tune: Tasks",
        ":material/model_training: Training"]


@st.cache_data(show_spinner=False)
def open_dataset(path: Path, modified: int) -> Dataset:
    return load_dataset(path)


@st.cache_resource(show_spinner=False)
def open_project(root: Path) -> Project:
    """One project object per folder, shared by every session of this server."""
    return Project(root)


def show_warnings(work: Workspace) -> None:
    for warning in [*work.project.labels.warnings, *work.dataset.warnings]:
        st.warning(warning, icon=":material/warning:")
    if not work.project.matches(work.dataset):
        st.error("The dataset file changed after labeling started. Check Data > Integrity.", icon=":material/error:")
        st.button("Use the current file", on_click=work.project.accept, args=(work.dataset,))


def show_progress(work: Workspace) -> None:
    labeled = [work.labeled(task) for task in work.active]
    complete = len(work.complete())
    total = len(work.dataset.samples)
    st.progress(complete / total, f"{complete} of {total} samples complete · {sum(map(len, labeled))} labels saved")


def main() -> None:
    st.set_page_config(page_title="Labeling", page_icon=":material/label:", layout="wide")
    st.html(APP_FOLDER / "interface" / "style.css")
    header = st.container(horizontal=True, vertical_alignment="center", key="header")
    header.title("Labeling", icon=":material/label:", width="content")
    show_notice(header)

    with st.sidebar:
        name = dataset_section()
    if name is None:
        st.info("Import a CSV or JSONL dataset from the sidebar to start.", icon=":material/upload:")
        return
    path = DATASETS_FOLDER / name
    try:
        dataset = open_dataset(path, path.stat().st_mtime_ns)
    except (OSError, ValueError) as error:
        st.error(f"Could not load {name}: {error}", icon=":material/error:")
        return

    project = open_project(project_folder(name))
    if not project.tasks():
        task_setup(project, dataset)
        return
    with st.sidebar:
        annotator, mode, prefill = session_section()
    work = Workspace(dataset, project, project.tasks(), annotator, mode, prefill)
    show_warnings(work)
    if not work.active:
        st.info("Every task is archived. Restore or add one.", icon=":material/info:")
        tasks_tab(work)
        return

    show_progress(work)
    with st.sidebar:
        order, reasons = queue_section(work)
        export_section(work)
    labeling, data, tasks, training = st.tabs(TABS, key="page", on_change="rerun")
    for tab, draw in ((labeling, lambda: labeling_tab(work, order, reasons)), (data, lambda: data_tab(work)),
                      (tasks, lambda: tasks_tab(work)), (training, lambda: training_tab(work))):
        if tab.open:
            with tab:
                draw()


if __name__ == "__main__":
    main()
