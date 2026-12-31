"""
Crash-safe label log for one project.

``labels.wal.jsonl`` is append-only and is the source of truth. Every save is one checksummed line, fsynced before it
is confirmed. Nothing is deleted: a relabel supersedes the earlier event and a removal appends a retraction. Lines that
fail their checksum are copied to ``quarantine.jsonl``. Snapshots of the whole history are written every few events and
rebuild the log if it is lost. Drafts are saved on every edit.

One server process per data folder is assumed.
"""

import json
import os
import threading
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from storage.files import canonical_json, checksum, read_json, timestamp, write_bytes, write_json

SNAPSHOT_EVERY = 25
SNAPSHOTS_KEPT = 5


@dataclass
class LabelEvent:
    """
    One line of the log.

    Attributes
    ----------
    op : str
        ``label`` or ``retract``.
    model : str, optional
        The estimator that was live when the label was saved.
    model_score : float, optional
        That estimator's uncertainty on the sample.
    supersedes : str, optional
        ``event_id`` of the label this one replaces.
    note : str
        How the label came about when nobody entered it: ``accepted model answer``, ``confirmed`` or ``restored``.
    """

    sample_id: str
    task_id: str
    value: Optional[dict]
    confidence: float
    annotator: str
    mode: str
    op: str = "label"
    model: Optional[str] = None
    model_score: Optional[float] = None
    supersedes: Optional[str] = None
    note: str = ""
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts: str = field(default_factory=timestamp)


def encode_event(event: dict) -> bytes:
    return (canonical_json({**event, "crc": checksum(event)}) + "\n").encode("utf-8")


def decode_event(line: bytes) -> dict:
    """One log line back as an event; raises ValueError when it is damaged."""
    event = json.loads(line)
    if not isinstance(event, dict) or event.pop("crc", None) != checksum(event):
        raise ValueError("checksum mismatch")
    return event


class LabelStore:
    """Current labels, history and drafts of one project."""

    def __init__(self, root: Path):
        self.root = root
        self.log_path = root / "labels.wal.jsonl"
        self.drafts_path = root / "drafts.json"
        self.snapshot_folder = root / "snapshots"
        self.snapshot_folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.events: list[dict] = []
        self.current: dict[tuple[str, str], dict] = {}
        self.histories: dict[tuple[str, str], list[dict]] = defaultdict(list)
        self.sequence = 0
        self.torn_tail = False
        self.warnings: list[str] = []
        self.drafts: dict[str, dict] = read_json(self.drafts_path, {})
        if self.log_path.exists():
            self.load_log()
        else:
            self.recover_from_snapshot()

    def load_log(self) -> None:
        """Replay the log, copying damaged lines to the quarantine file."""
        content = self.log_path.read_bytes()
        self.torn_tail = bool(content) and not content.endswith(b"\n")
        damaged = []
        for number, line in enumerate(content.split(b"\n"), 1):
            if not line.strip():
                continue
            try:
                self.apply(decode_event(line))
            except (ValueError, KeyError) as error:
                damaged.append({"line": number, "error": str(error), "raw": line.decode("utf-8", "replace")})
        if damaged:
            quarantine = self.root / "quarantine.jsonl"
            write_bytes(quarantine, "".join(f"{canonical_json(entry)}\n" for entry in damaged).encode("utf-8"))
            self.warnings.append(f"{len(damaged)} damaged line(s) in the label log were copied to {quarantine.name}. "
                                 "All other labels loaded normally.")

    def recover_from_snapshot(self) -> None:
        """Rebuild a missing log from the newest snapshot that passes its checksum."""
        for path in reversed(self.snapshots()):
            snapshot = read_json(path, {})
            if snapshot.pop("crc", None) != checksum(snapshot):
                continue
            for event in snapshot["events"]:
                self.apply(event)
            write_bytes(self.log_path, b"".join(encode_event(event) for event in self.events))
            self.warnings.append(f"The label log was missing and was rebuilt from {path.name}.")
            return

    def apply(self, event: dict) -> None:
        """Fold one event into the in-memory state."""
        key = (event["sample_id"], event["task_id"])
        retracted = event["op"] == "retract"
        self.sequence = max(self.sequence, int(event["seq"]))
        self.events.append(event)
        self.histories[key].append(event)
        if retracted:
            self.current.pop(key, None)
        else:
            self.current[key] = event

    def append(self, event: LabelEvent) -> dict:
        """Write one event durably. Memory changes only after the write succeeds; a failed write raises OSError."""
        with self.lock:
            record = {**asdict(event), "seq": self.sequence + 1}
            with open(self.log_path, "ab") as handle:
                handle.write((b"\n" if self.torn_tail else b"") + encode_event(record))
                handle.flush()
                os.fsync(handle.fileno())
            self.torn_tail = False
            self.apply(record)
            if len(self.events) % SNAPSHOT_EVERY == 0:
                try:
                    self.snapshot()
                except OSError as error:
                    self.warnings.append(f"Labels are saved, but a snapshot could not be written: {error}")
            return record

    def retract(self, sample_id: str, task_id: str, annotator: str, mode: str) -> None:
        """Remove the current label while keeping its history."""
        label = self.label(sample_id, task_id)
        if label is not None:
            self.append(LabelEvent(sample_id, task_id, None, 0.0, annotator, mode, op="retract",
                                   supersedes=label["event_id"]))

    def snapshots(self) -> list[Path]:
        return sorted(self.snapshot_folder.glob("snapshot-*.json"))

    def snapshot(self) -> None:
        """Write the whole history, keeping only the newest few snapshots."""
        payload = {"seq": self.sequence, "ts": timestamp(), "events": self.events}
        write_json(self.snapshot_folder / f"snapshot-{self.sequence:010d}.json", {**payload, "crc": checksum(payload)})
        for path in self.snapshots()[:-SNAPSHOTS_KEPT]:
            path.unlink()

    def label(self, sample_id: str, task_id: str) -> Optional[dict]:
        return self.current.get((sample_id, task_id))

    def labels_for(self, task_id: str) -> dict[str, dict]:
        """Current labels of one task by sample id."""
        return {sample: event for (sample, task), event in list(self.current.items()) if task == task_id}

    def history(self, sample_id: str, task_id: str) -> list[dict]:
        return self.histories.get((sample_id, task_id), [])

    def draft(self, key: str) -> Optional[dict]:
        return self.drafts.get(key, {}).get("value")

    def save_draft(self, key: str, content: Optional[dict]) -> None:
        """Store unfinished work, or clear it when the content is None."""
        with self.lock:
            drafts = {name: draft for name, draft in self.drafts.items() if name != key}
            if content is not None:
                drafts[key] = {"value": content, "ts": timestamp()}
            write_json(self.drafts_path, drafts)
            self.drafts = drafts
