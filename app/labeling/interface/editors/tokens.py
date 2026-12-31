"""Select tokens, then give them a tag."""

import streamlit as st

from interface.editors.confidence import next_confidence
from interface.formatting import badge, plain
from session.draft import TaskDraft
from tasks.definitions import OUTSIDE_TAG

LONG_TEXT, SCROLL_HEIGHT = 120, 340


def token_editor(draft: TaskDraft) -> None:
    """The tags stay above the tokens, and a long text scrolls beneath them."""
    tokens, task = draft.value["tokens"], draft.task
    tag_bar = st.container(horizontal=True, vertical_alignment="bottom", key="tag_bar")

    def show(index: int) -> str:
        token = tokens[index]
        if token["tag"] == OUTSIDE_TAG:
            return plain(token["text"])
        doubt = " (unsure)" if token["confidence"] < 1.0 else ""
        return f"{plain(token['text'])} {badge(token['tag'] + doubt, task, token['tag'])}"

    def select(indices: list[int]) -> None:
        draft.view["selection"] = indices
        draft.refresh()

    with st.container(height=SCROLL_HEIGHT if len(tokens) > LONG_TEXT else "content", border=False):
        selection = st.pills("Select words, then choose a tag", range(len(tokens)), selection_mode="multi",
                             format_func=show, default=draft.view.get("selection", []), key=draft.key("selection"),
                             wrap=True)
    draft.view["selection"] = selection

    def apply(tag: str, confidence: float) -> None:
        def change(content: dict) -> None:
            for index in selection:
                content["value"]["tokens"][index].update(tag=tag, confidence=confidence)

        if draft.edit(change):
            draft.view["confidence"] = 1.0
            select([])

    with tag_bar:
        confidence = next_confidence(draft)
        for number, tag in enumerate(task.labels, 1):
            st.button(badge(tag, task, tag), key=draft.key(f"tag::{tag}"), on_click=apply, args=(tag, confidence),
                      disabled=not selection, shortcut=str(number) if number < 10 else None)
    untagged = [index for index, token in enumerate(tokens) if token["tag"] == OUTSIDE_TAG]
    with st.container(horizontal=True):
        st.button("Select untagged", key=draft.key("untagged"), type="tertiary", on_click=select, args=(untagged,))
        st.button("Clear selection", key=draft.key("clear"), type="tertiary", on_click=select, args=([],),
                  disabled=not selection)
