"""Select words, choose a label, and add the span. Nothing is selected until the annotator does it."""

from typing import Optional

import streamlit as st

from interface.editors.confidence import draft_confidence, next_confidence
from interface.editors.span_picker import span_picker
from interface.formatting import badge, plain
from session.draft import TaskDraft
from tasks.text import place_span, tokenize

LONG_TEXT, SCROLL_HEIGHT = 120, 340


def span_editor(draft: TaskDraft) -> None:
    text, task, view = draft.sample.text, draft.task, draft.view
    tokens, spans = tokenize(text), draft.value["spans"]
    if not tokens:
        st.caption("This sample has no words to select.")
        return

    if st.toggle("Select by dragging", value=True, key="drag_to_select",
                 help="Turn off to choose the first and last word from lists, which works with the keyboard."):
        with st.container(height=SCROLL_HEIGHT if len(tokens) > LONG_TEXT else "content", border=False):
            picked = span_picker(f"picker::{draft.name}", text, tokens, spans, task.color, view.get("range"))
        view["range"] = picked or view.get("range")
    else:
        view["range"] = word_lists(draft, tokens, view.get("range"))
    view["label"] = st.pills("Label for the selected words", task.labels, default=view.get("label"),
                             key=draft.key("label"))
    chosen = view.get("chosen")
    chosen = chosen if chosen is not None and chosen < len(spans) else None
    span = None
    if view["range"]:
        first, last = view["range"]
        start, end = tokens[first][1], tokens[last][2]
        st.markdown(f"Selected: **{plain(text[start:end])}**")
        span = {"start": start, "end": end, "text": text[start:end], "label": view["label"],
                "confidence": next_confidence(draft), "token_start": first, "token_end": last}
    elif not spans:
        draft_confidence(draft, "How sure are you that there is nothing to label?")
    ready = span is not None and span["label"] is not None

    def clear() -> None:
        view.update(chosen=None, range=None, label=None, confidence=1.0)
        draft.refresh()

    def store(replacing: Optional[int] = None) -> None:
        if draft.edit(lambda content: content["value"].update(
                spans=place_span(content["value"]["spans"], span, replacing))):
            clear()

    def delete() -> None:
        if draft.edit(lambda content: content["value"]["spans"].pop(chosen)):
            clear()

    def choose() -> None:
        picked_span = st.session_state[draft.key("chosen")]
        if picked_span is None:
            clear()
            return
        existing = spans[picked_span]
        view.update(chosen=picked_span, range=(existing["token_start"], existing["token_end"]),
                    label=existing["label"], confidence=existing["confidence"])
        draft.refresh()

    with st.container(horizontal=True):
        st.button("Add span", key="add_span", icon=":material/add:", on_click=store, disabled=not ready)
        st.button("Update", key="update_span", on_click=store, args=(chosen,), disabled=chosen is None or not ready)
        st.button("Delete", key="delete_span", on_click=delete, disabled=chosen is None)
    if spans:
        st.pills("Spans, select one to change it", range(len(spans)), default=chosen, key=draft.key("chosen"),
                 on_change=choose, wrap=True, format_func=lambda index: span_name(task, spans[index]))


def span_name(task, span: dict) -> str:
    doubt = " (unsure)" if span["confidence"] < 1.0 else ""
    return badge(f"{span['text']} · {span['label']}{doubt}", task, span["label"])


def word_lists(draft: TaskDraft, tokens: list[tuple], selected: Optional[tuple[int, int]]) -> Optional[tuple[int, int]]:
    """Choose the first and last token from lists; None until a first one is chosen."""

    def name(index: int) -> str:
        return f"{index + 1}. {tokens[index][0]}"

    left, right = st.columns(2)
    first = left.selectbox("First word", range(len(tokens)), index=selected[0] if selected else None, format_func=name,
                           placeholder="Choose a word", key=draft.key("first"))
    if first is None:
        return None
    last = right.selectbox("Last word", range(first, len(tokens)), format_func=name, key=draft.key(f"last::{first}"),
                           index=max(selected[1] - first, 0) if selected else 0)
    return first, last
