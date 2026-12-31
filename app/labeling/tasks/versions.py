"""
Generated versions of one sample. A version is a set of named parts, and mixing kinds makes it mixed-modality.

    "Dear Ana, ..."                 text
    "images/cat.png"                image file inside the datasets folder, or a ``data:image/`` URI
    12.5                            number
    {"age": 31, "city": "Oslo"}     table row
    [{"age": 31}, {"age": 40}]      table
    [0.1, 0.4, 0.2]                 series, drawn as a line
    [[0, 255], [255, 0]]            pixels when the part's name starts with ``image``, else a table

Pixels are (height, width) or (height, width, 1, 3 or 4): integers from 0 to 255, or decimals from 0 to 1.
"""

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

NONE_GOOD = "none"
RESERVED_NAMES = ("id", "source", "meta")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")


@dataclass(frozen=True)
class Version:
    """
    One generated output.

    Attributes
    ----------
    id : str
        Given in the file, or derived from the parts so that it survives reordering.
    source : str
        The model behind it. Never shown while labeling.
    meta : dict
        Anything else to carry into the exports, such as a seed. Never shown while labeling.
    """

    id: str
    parts: dict
    source: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """The version as a dataset file holds it."""
        hidden = {name: value for name, value in (("source", self.source), ("meta", self.meta)) if value}
        return {"id": self.id, **hidden, **self.parts}


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_scalar(value) -> bool:
    return value is None or isinstance(value, (str, int, float))


def is_row(value) -> bool:
    return isinstance(value, dict) and bool(value) and all(is_scalar(cell) for cell in value.values())


def part_kind(name: str, value) -> str:
    """``text``, ``image``, ``pixels``, ``number``, ``row``, ``table`` or ``series``; ValueError for anything else."""
    if isinstance(value, str):
        is_image = value.startswith("data:image/") or ("\n" not in value and value.lower().endswith(IMAGE_EXTENSIONS))
        return "image" if is_image else "text"
    if is_number(value):
        return "number"
    if is_row(value):
        return "row"
    if isinstance(value, list) and value:
        if all(is_number(item) for item in value):
            return "series"
        if all(is_row(item) for item in value):
            return "table"
        if name.lower().startswith("image"):
            read_pixels(value)
            return "pixels"
        if all(isinstance(item, list) and item and all(is_scalar(cell) for cell in item) for item in value):
            return "table"
    raise ValueError(f"the part {name!r} is not text, a number, an image, a table or a list of numbers")


def read_pixels(value: list) -> np.ndarray:
    """(height, width) or (height, width, channels) unsigned bytes from nested lists."""
    try:
        pixels = np.array(value)
    except ValueError as error:
        raise ValueError("image rows must have the same length") from error
    shaped = pixels.ndim == 2 or (pixels.ndim == 3 and pixels.shape[2] in (1, 3, 4))
    if pixels.dtype.kind not in "if" or not shaped:
        raise ValueError("image values must be numbers shaped (height, width) or (height, width, 1, 3 or 4)")
    scale = 255.0 if pixels.dtype.kind == "f" or pixels.max() <= 1 else 1.0
    pixels = np.clip(np.nan_to_num(pixels * scale), 0, 255).astype(np.uint8)
    return pixels[..., 0] if pixels.ndim == 3 and pixels.shape[2] == 1 else pixels


def read_parts(name: str, value) -> dict:
    """Named parts from a file: an object holds several, anything else is one part with the given name."""
    parts = value if isinstance(value, dict) else {name: value}
    for part, content in parts.items():
        part_kind(part, content)
    return parts


def read_version(entry) -> Version:
    default = "text" if isinstance(entry, str) else "values"
    given = entry if isinstance(entry, dict) else {default: entry}
    parts = read_parts(default, {name: value for name, value in given.items() if name not in RESERVED_NAMES})
    if not parts:
        raise ValueError("a version has no content")
    content = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    derived = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    identifier = derived if given.get("id") in (None, "") else str(given["id"])
    if identifier == NONE_GOOD:
        raise ValueError(f"{NONE_GOOD!r} is reserved and cannot be a version id")
    meta = given.get("meta") or {}
    if not isinstance(meta, dict):
        raise ValueError("a version's meta must be an object")
    return Version(identifier, parts, str(given.get("source") or ""), meta)


def read_versions(cell) -> tuple[list[Version], int]:
    """
    The versions of one sample from a list, or from the JSON text of one.

    Returns
    -------
    tuple
        Distinct versions, and how many exact repeats were left out.
    """
    try:
        entries = json.loads(cell) if isinstance(cell, str) else cell
    except ValueError as error:
        raise ValueError("versions is not valid JSON") from error
    if not isinstance(entries, list) or not entries:
        raise ValueError("versions must be a list with at least one entry")
    versions = []
    for version in map(read_version, entries):
        if all(version.parts != other.parts for other in versions):
            versions.append(version)
    if len({version.id for version in versions}) != len(versions):
        raise ValueError("two different versions have the same id")
    return versions, len(entries) - len(versions)


def read_context(cell) -> dict:
    """What a prompt comes with, such as an image to describe, as named parts. Plain text is one part."""
    if cell in (None, ""):
        return {}
    if isinstance(cell, str) and cell.lstrip().startswith("{"):
        try:
            cell = json.loads(cell)
        except ValueError:
            return {"context": cell}
    return read_parts("context", cell)
