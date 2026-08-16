from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"expected object at {path}:{line_number}")
            yield value


def read_last_by_id(path: str | Path, id_key: str = "request_id") -> dict[str, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return {}
    result: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        request_id = row.get(id_key)
        if isinstance(request_id, str):
            result[request_id] = row
    return result


def read_last_status(path: str | Path, id_key: str = "request_id") -> dict[str, str]:
    """Read only the last status for each ID, without retaining large responses."""
    path = Path(path)
    if not path.exists():
        return {}
    result: dict[str, str] = {}
    for row in read_jsonl(path):
        request_id = row.get(id_key)
        status = row.get("status")
        if isinstance(request_id, str) and isinstance(status, str):
            result[request_id] = status
    return result


def truncate_incomplete_jsonl_tail(path: str | Path) -> int:
    """Discard only an unterminated final JSONL fragment and return its byte size.

    Append-only writers can be killed after a partial system write but before
    the terminating LF and fsync. A resume must remove that fragment before it
    appends another object, or the two objects become one corrupt line. A file
    ending in LF is never modified: malformed durable records must fail loudly
    when parsed rather than being silently repaired.
    """
    path = Path(path)
    if not path.exists():
        return 0
    with path.open("r+b") as handle:
        handle.seek(0, os.SEEK_END)
        original_size = handle.tell()
        if original_size == 0:
            return 0
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return 0

        cursor = original_size
        durable_size = 0
        chunk_size = 1024 * 1024
        while cursor > 0:
            start = max(0, cursor - chunk_size)
            handle.seek(start)
            chunk = handle.read(cursor - start)
            newline = chunk.rfind(b"\n")
            if newline >= 0:
                durable_size = start + newline + 1
                break
            cursor = start

        discarded = original_size - durable_size
        handle.truncate(durable_size)
        handle.flush()
        os.fsync(handle.fileno())
        return discarded


class JsonlAppender:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8", buffering=1)

    def append(self, value: dict[str, Any]) -> None:
        self._handle.write(canonical_json(value) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "JsonlAppender":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def atomic_write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(canonical_json(row) + "\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return count
