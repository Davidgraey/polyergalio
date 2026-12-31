"""
Datasets: CSV or JSONL with a ``text`` column and an optional ``id`` or ``sample_id``.

A ``versions`` column holds generated outputs to choose between (see ``tasks.versions``); ``text`` is then the prompt
and may be empty. A ``context`` column holds what comes with the text, such as an image.

Ids must be unique and malformed lines are errors. Text is kept exactly as stored, because label offsets depend on it.
"""

import csv
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from storage.files import write_bytes
from tasks.editing import slugify
from tasks.versions import Version, part_kind, read_context, read_versions

EXTENSIONS = (".csv", ".jsonl")
CONTENT_COLUMNS = ("text", "context", "versions")

csv.field_size_limit(10 * 1024 * 1024)


@dataclass(frozen=True)
class Sample:
    """One row; ``extra`` holds its other columns, with lower-case names."""

    id: str
    text: str
    extra: dict = field(default_factory=dict, compare=False)
    context: dict = field(default_factory=dict, compare=False)
    versions: list[Version] = field(default_factory=list, compare=False)


@dataclass
class Dataset:
    name: str
    sha256: str
    samples: list[Sample]
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.by_id = {sample.id: sample for sample in self.samples}

    @property
    def has_versions(self) -> bool:
        return any(sample.versions for sample in self.samples)

    def missing_images(self, folder: Path) -> list[str]:
        """Image files that are named in the dataset but are not in the folder."""
        named = {value for sample in self.samples for parts in (sample.context, *(v.parts for v in sample.versions))
                 for name, value in parts.items()
                 if part_kind(name, value) == "image" and not value.startswith("data:")}
        return sorted(value for value in named if find_image(folder, value) is None)


def find_image(folder: Path, name: str) -> Optional[Path]:
    """The image file with a relative name; None when it is missing or outside the folder."""
    path = (folder / name).resolve()
    return path if path.is_relative_to(folder.resolve()) and path.is_file() else None


def list_datasets(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.glob("*") if path.suffix.lower() in EXTENSIONS)


def read_rows(name: str, content: bytes) -> list[dict]:
    """Rows of a CSV or JSONL file with lower-case column names."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("The file is not UTF-8 text.") from error
    if name.lower().endswith(".csv"):
        rows = list(csv.DictReader(io.StringIO(text, newline="")))
    else:
        rows = []
        for number, line in enumerate(io.StringIO(text), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Line {number}: invalid JSON ({error.msg}).") from error
            if not isinstance(row, dict):
                raise ValueError(f"Line {number}: expected an object.")
            rows.append(row)
    return [{str(key).strip().lower(): value for key, value in row.items() if key is not None} for row in rows]


def parse_dataset(name: str, content: bytes) -> Dataset:
    """Validate a file's content; raises ValueError when it cannot be labeled."""
    rows = read_rows(name, content)
    has_versions = any("versions" in row for row in rows)
    if not has_versions and not any("text" in row for row in rows):
        raise ValueError("The dataset needs a 'text' column.")
    id_column = next((column for column in ("id", "sample_id") if column in rows[0]), None)
    samples, seen, skipped, repeats = [], set(), 0, 0
    for number, row in enumerate(rows):
        text = str(row.get("text") or "")
        if not text.strip() and not has_versions:
            skipped += 1
            continue
        given = row.get(id_column)
        sample_id = f"row{number:06d}" if given in (None, "") else str(given).strip()
        if sample_id in seen:
            raise ValueError(f"Duplicate sample id {sample_id!r}.")
        seen.add(sample_id)
        try:
            versions, repeated = read_versions(row.get("versions")) if has_versions else ([], 0)
            context = read_context(row.get("context"))
        except ValueError as error:
            raise ValueError(f"Sample {sample_id}: {error}.") from error
        repeats += repeated
        extra = {key: value for key, value in row.items()
                 if key not in (*CONTENT_COLUMNS, id_column) and value not in (None, "")}
        samples.append(Sample(sample_id, text, extra, context, versions))
    if not samples:
        raise ValueError("The dataset has no text.")
    warnings = [f"Skipped {skipped} row(s) with empty text."] if skipped else []
    if repeats:
        warnings.append(f"{repeats} version(s) repeat another one of the same sample exactly and are shown once.")
    if id_column is None:
        warnings.append("No 'id' column, so ids follow row order. Reordering or inserting rows misaligns saved labels.")
    return Dataset(name, hashlib.sha256(content).hexdigest(), samples, warnings)


def load_dataset(path: Path) -> Dataset:
    dataset = parse_dataset(path.name, path.read_bytes())
    missing = dataset.missing_images(path.parent)
    if missing:
        dataset.warnings.append(f"{len(missing)} image file(s) are not in {path.parent}, such as {missing[0]}.")
    return dataset


def save_upload(folder: Path, filename: str, content: bytes) -> Path:
    """Validate and store an upload. Never overwrites; an identical file is reused."""
    upload = Path(filename)
    extension = upload.suffix.lower()
    if extension not in EXTENSIONS:
        raise ValueError("Upload a .csv or .jsonl file.")
    parse_dataset(filename, content)
    stem = slugify(upload.stem, "dataset")
    path, count = folder / f"{stem}{extension}", 1
    while path.exists() and path.read_bytes() != content:
        count += 1
        path = folder / f"{stem}_{count}{extension}"
    if not path.exists():
        write_bytes(path, content)
    return path
