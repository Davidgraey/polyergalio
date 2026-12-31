"""Training tab: fit a polyergalio model per task on the saved labels."""

from typing import Optional

import streamlit as st

from interface.formatting import ENOUGH_SAMPLES, describe_quality, local_time, show_table
from models.estimators import ESTIMATORS
from session.state import notify
from session.workspace import Workspace
from tasks.definitions import Task


def train_models(work: Workspace) -> None:
    trained, problems, few = [], [], []
    for task in trainable_tasks(work):
        try:
            work.project.models.train(task, st.session_state["estimator"], work.examples(task))
            trained.append(task.name)
            if work.project.models.live(task)[1]["samples"] < ENOUGH_SAMPLES:
                few.append(task.name)
        except ValueError as error:
            problems.append(str(error))
    done = f"Trained {', '.join(trained)}. " if trained else ""
    if few:
        problems.append(f"{', '.join(few)}: fewer than {ENOUGH_SAMPLES} labels, so check the answers before relying "
                        "on them.")
    notify("warning" if problems else "success", f"{done}{' '.join(problems)}")


def percentage(share: Optional[float]) -> str:
    return "" if share is None else f"{share:.0%}"


def trainable_tasks(work: Workspace) -> list[Task]:
    return [task for task in work.active if task.trainable]


def training_tab(work: Workspace) -> None:
    if not trainable_tasks(work):
        st.info("Preferences are not used to train models here. Export them from the sidebar to train a reward "
                "model or a generator.", icon=":material/info:")
        return
    st.caption("Models learn from the saved labels, then rank the relabel queue and can suggest new labels. Each "
               "model is also tested on labels it was not trained on.")
    st.segmented_control("Model", list(ESTIMATORS), default=next(iter(ESTIMATORS)), key="estimator", required=True)
    st.button("Train on saved labels", type="primary", icon=":material/model_training:", on_click=train_models,
              args=(work,))
    rows = []
    for task in trainable_tasks(work):
        live = work.project.models.live(task)
        model, details = live[:2] if live else (None, {})
        rows.append({"task": task.name, "saved labels": len(work.labeled(task)),
                     "model": details.get("estimator", type(model).__name__) if model else "not trained",
                     "verdict": describe_quality(details) if model else "",
                     "right on unseen labels": percentage(details.get("accuracy")),
                     "right by guessing": percentage(details.get("baseline")),
                     "labels used": details.get("samples"), "trained": local_time(details.get("trained", ""))})
    show_table(rows, column_config={"verdict": st.column_config.TextColumn(width="medium")})
    st.caption("Guessing means always giving the most common answer. A model is only useful when it does better.")
