"""Compare each candidate with the sample above."""

import streamlit as st

from interface.editors.confidence import sure_control
from interface.formatting import plain
from session.draft import TaskDraft
from tasks.values import SURENESS


def contrastive_editor(draft: TaskDraft) -> None:
    samples = draft.work.dataset.by_id
    if not draft.value["pairs"]:
        st.caption("There are no other samples to compare with.")
    for index, pair in enumerate(draft.value["pairs"]):
        candidate = samples.get(pair["sample_id"])
        with st.container(border=True):
            st.markdown(plain(candidate.text) if candidate else "*This sample is no longer in the dataset.*")
            with st.container(horizontal=True, vertical_alignment="bottom"):
                pair_controls(draft, index, pair)


def pair_controls(draft: TaskDraft, index: int, pair: dict) -> None:
    relation, confidence = f"relation::{index}", f"confidence::{index}"

    def store_relation() -> None:
        draft.edit(lambda content: content["value"]["pairs"][index].update(
            relation=st.session_state[draft.key(relation)]))

    def store_confidence() -> None:
        draft.edit(lambda content: content["value"]["pairs"][index].update(
            confidence=SURENESS[st.session_state[draft.key(confidence)]]))

    st.pills(plain(pair["sample_id"]), draft.task.labels, default=pair["relation"], key=draft.key(relation),
             on_change=store_relation)
    sure_control(draft, confidence, pair["confidence"], on_change=store_confidence)
