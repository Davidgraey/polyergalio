"""Beside every editor: guidelines, the model's answer, label counts and history."""

from collections import Counter

import streamlit as st

from interface.formatting import badge, describe_quality, highlight, local_time, plain, show_table
from models.uncertainty import UNSURE, model_score
from session.draft import TaskDraft
from session.state import notify
from tasks.definitions import OUTSIDE_TAG, TaskType
from tasks.text import group_spans
from tasks.values import labels_of, summarize_value


def side_panel(draft: TaskDraft) -> None:
    with st.expander("Guidelines", expanded=True, icon=":material/menu_book:"):
        guidelines(draft)
    if draft.task.trainable:
        with st.expander("Model", expanded=True, icon=":material/model_training:"):
            model_answer(draft)
        with st.expander("Label counts", icon=":material/bar_chart:"):
            label_counts(draft)
    removed = draft.label is None and bool(draft.store.history(draft.sample.id, draft.task.id))
    with st.expander("History", expanded=removed, icon=":material/history:"):
        history(draft)


def guidelines(draft: TaskDraft) -> None:
    task = draft.task
    if task.rubric:
        st.markdown(plain(task.rubric))
    for label in task.labels:
        st.markdown(f"{badge(label, task, label)} {plain(task.label_definitions.get(label, ''))}")


def model_answer(draft: TaskDraft) -> None:
    task, probabilities = draft.task, draft.probabilities
    live = draft.work.project.models.live(task)
    if live is None:
        st.caption("Not trained yet. Save some labels, then use the Training tab.")
        return
    model, details, _ = live
    accuracy = f" ({details['accuracy']:.0%} right on unseen labels)" if details.get("accuracy") is not None else ""
    st.caption(f"{details.get('estimator', type(model).__name__)} · {local_time(details.get('trained', ''))}  \n"
               f"{describe_quality(details)}{accuracy}  \n"
               f"{model_score(task, probabilities, UNSURE):.0%} unsure about this sample")
    if task.type == TaskType.CLASSIFICATION:
        for label, chance in zip(task.labels, probabilities[0]):
            st.progress(float(chance), f"{plain(label)} {chance:.0%}")
    elif task.type == TaskType.CONTRASTIVE:
        show_table([{"candidate": candidate.id, **dict(zip(task.labels, row.round(2)))}
                    for candidate, row in zip(draft.candidates, probabilities)])
    else:
        spans = group_spans(draft.sample.text, [task.output_columns[index] for index in probabilities.argmax(axis=-1)])
        st.markdown(highlight(draft.sample.text, spans, task) if spans else "Nothing tagged.")


def label_counts(draft: TaskDraft) -> None:
    saved = draft.work.labeled(draft.task).values()
    counts = Counter(label for record in saved for label in labels_of(draft.task, record["value"]))
    counts.pop(OUTSIDE_TAG, None)
    if counts:
        show_table([{"label": label, "count": count} for label, count in counts.most_common()])
    else:
        st.caption("No saved labels yet.")


def history(draft: TaskDraft) -> None:
    """Every saved label of this sample, newest first, with a way back to an earlier one."""
    events = draft.store.history(draft.sample.id, draft.task.id)
    if not events:
        st.caption("No history yet.")
    for event in reversed(events):
        current = draft.label is not None and event["event_id"] == draft.label["event_id"]
        action = "Removed" if event["op"] == "retract" else plain(summarize_value(draft.task, event["value"]))
        note = f" · {event['note']}" if event["note"] else ""
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{action}**{' (current)' if current else ''}  \n{local_time(event['ts'])} · "
                        f"{plain(event['annotator'])}{note}", width="stretch")
            if event["op"] == "label" and not current:
                st.button("Restore", key=f"restore::{event['event_id']}", on_click=restore, args=(draft, event),
                          disabled=draft.is_edited or not draft.work.annotator,
                          help="Discard your edits first." if draft.is_edited else None)


def restore(draft: TaskDraft, event: dict) -> None:
    problems = draft.restore(event)
    if problems:
        notify("error", f"The label was not restored. {' '.join(problems[:3])}")
    else:
        notify("success", f"Restored the {draft.task.name} label")
