"""Labeling tab: the current sample, the save and navigation bar, and one editor per task."""

import streamlit as st

from interface.editors import EDITORS
from interface.formatting import STATUS_COLORS, TASK_ICONS, paragraphs, plain
from interface.parts import show_parts
from interface.side_panel import side_panel
from models.uncertainty import MODEL_STRATEGIES
from session.draft import TaskDraft
from session.state import notify
from session.workspace import INITIAL, Workspace
from tasks.definitions import Task, TaskType
from tasks.values import summarize_value


def tab_name(task: Task) -> str:
    return f"{TASK_ICONS[task.type]} {task.name}"


def open_sample(work: Workspace, sample_id: str, reasons: dict) -> None:
    """Go to a sample, opening the task behind its score or its first unfinished task."""
    st.session_state[f"sample::{work.mode}"] = sample_id
    if sample_id in reasons:
        chosen = [task for task in work.active if task.id == reasons[sample_id][1]]
    else:
        chosen = [task for task in work.active if work.needs_work(task, sample_id)]
    if chosen:
        st.session_state["task_tab"] = tab_name(chosen[0])


def save_task(work: Workspace, draft: TaskDraft, following: str, reasons: dict) -> None:
    """Save one task, then open the next unfinished one on this sample or move on."""
    problems = draft.save()
    if problems:
        notify("error", f"{draft.task.name} was not saved. {' '.join(problems[:3])}")
        return
    notify("success", f"Saved {draft.task.name} for {draft.sample.id}")
    unfinished = [task for task in work.active if work.needs_work(task, draft.sample.id)]
    if unfinished:
        st.session_state["task_tab"] = tab_name(unfinished[0])
    else:
        open_sample(work, following, reasons)


def save_drafts(drafts: list[TaskDraft]) -> tuple[list[str], bool]:
    """Save several tasks; returns the names saved and whether all were, reporting any problems."""
    results = {draft.task.name: draft.save() for draft in drafts}
    failed = [f"{name}: {' '.join(problems[:3])}" for name, problems in results.items() if problems]
    saved = [name for name, problems in results.items() if not problems]
    if failed:
        notify("error", f"Not saved. {' '.join(failed)}" + (f" Saved {', '.join(saved)}." if saved else ""))
    return saved, not failed


def save_all(work: Workspace, drafts: dict[str, TaskDraft], following: str, reasons: dict) -> None:
    """Save every edit and every suggestion that was looked at, then move on unless a task is still open."""
    accepted = [draft for draft in drafts.values() if draft.is_suggested and draft.is_seen]
    waiting = [draft.task for draft in drafts.values()
               if draft.status in ("unlabeled", "suggested") and draft not in accepted]
    saved, complete = save_drafts([draft for draft in drafts.values() if draft.is_edited or draft in accepted])
    if not complete:
        return
    done = f"Saved {', '.join(saved)}." if saved else ""
    if waiting:
        st.session_state["task_tab"] = tab_name(waiting[0])
        names = ", ".join(task.name for task in waiting)
        notify("warning", f"{done} Not answered yet: {names}. Use Next to come back later.".strip())
        return
    if saved:
        notify("success", done)
    open_sample(work, following, reasons)


def confirm(work: Workspace, draft: TaskDraft, drafts: dict[str, TaskDraft], following: str, reasons: dict) -> None:
    """Record the open task as reviewed, with any other edits, and move on."""
    unchanged = draft.status in ("saved", "reviewed")
    saved, complete = save_drafts([draft, *(other for other in drafts.values() if other.is_edited and other != draft)])
    if complete:
        notify("success", f"{'Confirmed' if unchanged else 'Saved'} {', '.join(saved)} for {draft.sample.id}")
        open_sample(work, following, reasons)


def remove_label(draft: TaskDraft) -> None:
    draft.remove()
    notify("success", f"Removed the {draft.task.name} label. Restore it from History.")


def current_position(work: Workspace, order: list[str], reasons: dict) -> int:
    """Index of the open sample. When it has left the queue, its old place holds the next one."""
    name, place = f"sample::{work.mode}", f"position::{work.mode}"
    if st.session_state.get(name) in order:
        position = order.index(st.session_state[name])
    else:
        position = min(st.session_state.get(place, 0), len(order) - 1)
        open_sample(work, order[position], reasons)
    st.session_state[place] = position
    return position


def queue_progress(work: Workspace, order: list[str]) -> str:
    """How much is done, so the count goes up as samples leave the queue."""
    if work.mode == INITIAL:
        return f"{len(work.complete())} of {len(work.dataset.samples)} done"
    return f"{len(reviewed_samples(work))} reviewed · {len(order)} in queue"


def reviewed_samples(work: Workspace) -> set[str]:
    return set().union(*(work.reviewed(task) for task in work.active))


def labeling_tab(work: Workspace, order: list[str], reasons: dict) -> None:
    if not order and work.mode == INITIAL:
        st.success("Every sample is complete. Switch to Relabel to review them.", icon=":material/task_alt:")
        return
    if not order:
        if reviewed_samples(work):
            st.success("Nothing left to review with these queue settings. Turn off Hide reviewed samples to see them "
                       "again.", icon=":material/task_alt:")
        else:
            st.info("Nothing to review with these queue settings. Model scores need a trained model (Training tab). "
                    "Annotator was unsure needs a label saved as Unsure.", icon=":material/info:")
        return
    position = current_position(work, order, reasons)
    sample = work.dataset.by_id[order[position]]
    drafts = {task.id: TaskDraft(work, task, sample) for task in work.active}
    sample_panel(work, sample, queue_progress(work, order), drafts, reasons)

    names = {tab_name(task): task for task in work.active}
    if st.session_state.get("task_tab") not in names:
        st.session_state["task_tab"] = next(iter(names))
    draft = drafts[names[st.session_state["task_tab"]].id]
    with st.container(border=True, key="label_panel"):
        action_bar(work, order, position, draft, drafts, reasons)
        for tab, task in zip(st.tabs(list(names), key="task_tab", on_change="rerun"), names.values()):
            if tab.open:
                with tab:
                    task_editor(drafts[task.id])
                    drafts[task.id].mark_seen()


def sample_panel(work: Workspace, sample, place: str, drafts: dict[str, TaskDraft], reasons: dict) -> None:
    with st.container(border=True, key="sample_panel"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{plain(sample.id)}**", width="content")
            st.badge(place, color="gray")
            if sample.id in reasons:
                score, task_id = reasons[sample.id]
                strategy = st.session_state["strategy"]
                amount = f" ({score:.0%})" if strategy in MODEL_STRATEGIES else ""
                st.badge(f"{drafts[task_id].task.name}: {strategy}{amount}", color="orange")
            for draft in drafts.values():
                st.badge(f"{draft.task.name}: {draft.status}", color=STATUS_COLORS[draft.status],
                         icon=TASK_ICONS[draft.task.type])
        with st.container(border=True, key="sample_text", height=220 if len(sample.text) > 900 else "content"):
            if sample.text:
                st.markdown(paragraphs(sample.text))
            show_parts(sample.context, named=True)
            if not sample.text and not sample.context:
                st.caption("These versions were generated without a prompt.")


def action_bar(work: Workspace, order: list[str], position: int, draft: TaskDraft, drafts: dict, reasons: dict) -> None:
    before = order[position - 1] if position else None
    after = order[position + 1] if position + 1 < len(order) else None
    unfinished = next((name for name in order[position + 1:] + order[:position]
                       if any(work.needs_work(task, name) for task in work.active)), None)
    following = after or before or order[position]
    with st.container(horizontal=True, vertical_alignment="center"):
        for name, icon, target, shortcut in (
            ("Previous", "chevron_left", before, "Alt+J"), ("Next", "chevron_right", after, "Alt+K"),
            ("Next unfinished", "skip_next", unfinished, None),
        ):
            st.button(name, icon=f":material/{icon}:", key=name, on_click=open_sample, args=(work, target, reasons),
                      disabled=target is None, shortcut=shortcut)
        if work.mode == INITIAL:
            st.button(f"Save {draft.task.name}", key="save_task", icon=":material/check:", on_click=save_task,
                      args=(work, draft, following, reasons), disabled=not work.annotator)
            st.button("Save all and next", key="save_all", type="primary", icon=":material/done_all:",
                      on_click=save_all, args=(work, drafts, following, reasons), disabled=not work.annotator,
                      shortcut="Mod+S",
                      help="Save your answers and the suggestions you opened, then go to the next sample.")
        else:
            st.button("Confirm and next" if draft.status in ("saved", "reviewed") else "Save and next", key="confirm",
                      type="primary", icon=":material/done_all:", on_click=confirm, shortcut="Mod+S",
                      args=(work, draft, drafts, following, reasons), disabled=not work.annotator,
                      help=f"Record {draft.task.name} as reviewed, save any other edits, then open the next sample.")
        st.button("Discard edits", key="discard", type="tertiary", on_click=draft.discard, disabled=not draft.is_edited)
        st.button("Remove label", key="remove", type="tertiary", on_click=remove_label, args=(draft,),
                  disabled=draft.label is None or not work.annotator, help="It can be restored from History.")
    if not work.annotator:
        st.caption("Enter an annotator name in the sidebar to save.")


def task_editor(draft: TaskDraft) -> None:
    editor, side = st.columns([3, 1] if draft.task.type == TaskType.PREFERENCE else [5, 3])
    with editor:
        st.header(plain(draft.task.prompt), anchor=False)
        if draft.label and draft.is_edited:
            st.caption(f"Saved label: {plain(summarize_value(draft.task, draft.label['value']))}")
        EDITORS[draft.task.type](draft)
    with side:
        side_panel(draft)
