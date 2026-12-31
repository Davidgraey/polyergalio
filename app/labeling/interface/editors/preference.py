"""Choose the best of several generated versions. Their order is shuffled and the model behind each stays hidden."""

import streamlit as st

from interface.editors.confidence import draft_confidence
from interface.parts import series_limits, show_parts
from session.draft import TaskDraft
from tasks.versions import NONE_GOOD

CARDS_PER_ROW = 2


def preference_editor(draft: TaskDraft) -> None:
    versions = draft.candidates
    if not versions:
        st.caption("This sample has no versions to choose from.")
        return

    def choose(choice: str) -> None:
        draft.edit(lambda content: content["value"].update(choice=choice))

    def choice_button(name: str, choice: str, shortcut: int) -> None:
        chosen = draft.value["choice"] == choice
        st.button(name, key=draft.key(f"choice::{choice}"), type="primary" if chosen else "secondary",
                  icon=":material/check_circle:" if chosen else ":material/radio_button_unchecked:",
                  shortcut=str(shortcut) if shortcut < 10 else None, on_click=choose, args=(choice,))

    with st.container(horizontal=True, vertical_alignment="bottom"):
        draft_confidence(draft)
        choice_button("None are good", NONE_GOOD, 0)
    st.caption("Click a version or press its number.")
    limits = series_limits([version.parts for version in versions])
    numbered = list(enumerate(versions, 1))
    for start in range(0, len(numbered), CARDS_PER_ROW):
        for column, (number, version) in zip(st.columns(CARDS_PER_ROW), numbered[start:start + CARDS_PER_ROW]):
            with column, st.container(border=True, key=f"version_{number}"):
                best = draft.value["choice"] == version.id
                choice_button(f"Version {number} is best" if best else f"Version {number}", version.id, number)
                show_parts(version.parts, named=len(version.parts) > 1, limits=limits)
