"""Durable file writes and tolerant JSON reads."""

import json
import os
import threading
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def canonical_json(payload) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def checksum(payload) -> int:
    return zlib.crc32(canonical_json(payload).encode("utf-8"))


def write_bytes(path: Path, content: bytes) -> None:
    """Replace a file in one step, so a crash leaves either the old content or the new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    with open(temporary, "wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json(path: Path, payload) -> None:
    write_bytes(path, json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def read_json(path: Path, default):
    """Parsed file, or the default. A corrupt file is moved aside rather than overwritten."""
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        os.replace(path, path.with_name(f"{path.name}.corrupt-{int(time.time())}"))
        return default
