"""An unfinished label for one task on one sample. Every edit is written to disk before the next run."""

import copy
from typing import Callable

from models.uncertainty import UNSURE, model_score
from session.state import editor_state, notify
from session.workspace import RELABEL, Workspace, draft_key
from storage.label_store import LabelEvent
from tasks.definitions import Task
from tasks.values import check_value, overall_confidence, starting_value


class TaskDraft:
    """What the editors read and change."""

    def __init__(self, work: Workspace, task: Task, sample):
        self.work, self.task, self.sample = work, task, sample
        self.store = work.project.labels
        self.name = draft_key(task, sample.id)
        self.view = editor_state(task.id, sample.id)
        self.label = self.store.label(sample.id, task.id)
        self.candidates = work.candidates(task, sample)
        self.probabilities = work.project.models.probabilities(task, sample, self.candidates)
        live = work.project.models.live(task)
        self.model_version = live and live[2]
        self.suggestion = self.probabilities if work.prefill and live else None
        self.content = self.store.draft(self.name) or self.start()

    @property
    def value(self) -> dict:
        return self.content["value"]

    @property
    def is_edited(self) -> bool:
        return self.store.draft(self.name) is not None

    @property
    def is_suggested(self) -> bool:
        """Whether the editor shows the model's answer, not yet accepted or changed."""
        return self.suggestion is not None and self.label is None and not self.is_edited

    @property
    def is_seen(self) -> bool:
        """Whether the annotator has opened this editor since the model last changed."""
        return self.view.get("seen") == (self.model_version, self.work.prefill)

    def mark_seen(self) -> None:
        self.view["seen"] = (self.model_version, self.work.prefill)

    @property
    def status(self) -> str:
        """``saved``, ``reviewed``, ``edited`` (saved, with changes), ``draft``, ``suggested`` or ``unlabeled``."""
        if self.is_edited:
            return "edited" if self.label else "draft"
        if self.label:
            return "reviewed" if self.label["mode"] == RELABEL.lower() else "saved"
        return "suggested" if self.is_suggested else "unlabeled"

    def start(self) -> dict:
        """Begin from the saved label, the model's answer when pre-filling, or nothing."""
        if self.label:
            return {"value": copy.deepcopy(self.label["value"]), "confidence": self.label["confidence"]}
        return {"value": starting_value(self.task, self.sample, self.candidates, self.suggestion), "confidence": 1.0}

    def key(self, name: str) -> str:
        """Widget key that changes on refresh, so widgets restart from the draft."""
        return f"{self.name}::{self.work.prefill}::{self.view['version']}::{name}"

    def refresh(self) -> None:
        self.view["version"] += 1

    def edit(self, change: Callable[[dict], None], refresh: bool = False) -> bool:
        """
        Apply a change to a copy of the draft and save it, returning whether it was.

        A ValueError from the change leaves the draft alone.
        """
        content = copy.deepcopy(self.store.draft(self.name) or self.start())
        try:
            change(content)
            self.store.save_draft(self.name, content)
        except ValueError as error:
            notify("warning", str(error))
            return False
        except OSError as error:
            notify("error", f"The draft could not be written: {error}")
            return False
        if refresh:
            self.refresh()
        return True

    def save(self) -> list[str]:
        """Save the answer on screen: a draft, an accepted model answer, or a confirmed label."""
        content = self.store.draft(self.name) or self.start()
        confirmed = self.label is not None and not self.is_edited
        note = "accepted model answer" if self.is_suggested else "confirmed" if confirmed else ""
        return self.record(content["value"], content["confidence"], note)

    def restore(self, event: dict) -> list[str]:
        """Make an earlier label from the history the current one."""
        return self.record(event["value"], event["confidence"], "restored")

    def record(self, value: dict, confidence: float, note: str) -> list[str]:
        """Check an answer and append it to the label log; returns the problems, empty when saved."""
        problems = check_value(self.task, self.sample, value, confidence, self.work.dataset.by_id)
        if problems:
            return problems
        model = self.work.project.models.describe(self.task)
        event = LabelEvent(
            self.sample.id, self.task.id, value, overall_confidence(self.task, value, confidence),
            self.work.annotator, self.work.mode.lower(), model=model,
            model_score=round(model_score(self.task, self.probabilities, UNSURE), 4) if model else None,
            supersedes=self.label["event_id"] if self.label else None, note=note,
        )
        try:
            self.store.append(event)
            self.discard()
        except OSError as error:
            return [f"Write failed: {error}"]
        return []

    def discard(self) -> None:
        if self.is_edited:
            self.store.save_draft(self.name, None)
        self.refresh()

    def remove(self) -> None:
        """Retract the saved label; its history stays."""
        self.store.retract(self.sample.id, self.task.id, self.work.annotator, self.work.mode.lower())
        self.discard()
