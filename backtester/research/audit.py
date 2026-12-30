# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Local append-only research records with independently verifiable checkpoints."""

import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


@contextmanager
def _locked(path: Path, create: bool) -> Iterator[BinaryIO]:
    # Lock the ledger itself. Only cooperating local writers are supported.
    if os.name != "posix":
        raise OSError("Local experiment ledger requires POSIX file locking")
    import fcntl

    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT if create else os.O_RDONLY
    fd = os.open(path, flags | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a+b" if create else "rb") as stream:
        fcntl.flock(fd, fcntl.LOCK_EX if create else fcntl.LOCK_SH)
        stream.seek(0)
        yield stream


def _read(stream: BinaryIO) -> list[dict[str, Any]]:
    rows = []
    previous = None
    for sequence, line in enumerate(stream, 1):
        row = json.loads(line)
        if not isinstance(row, dict) or canonical(row) + b"\n" != line:
            raise ValueError(f"Malformed record {sequence}")
        digest = row.pop("sha256", None)
        if (
            row.get("sequence") != sequence
            or row.get("previous") != previous
            or digest != fingerprint(row)
        ):
            raise ValueError(f"Invalid record {sequence}")
        row["sha256"] = previous = digest
        rows.append(row)
    return rows


def verify(path: Path, *, checkpoint: str | None = None) -> list[dict[str, Any]]:
    """Compare the exact chain tip to a separately retained hash when available."""
    with _locked(path, False) as stream:
        rows = _read(stream)
    if not rows or (checkpoint is not None and rows[-1]["sha256"] != checkpoint):
        raise ValueError("Missing or unexpected ledger tip")
    return rows


def append_record(path: Path, run_id: str, data: dict[str, Any]) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", run_id):
        raise ValueError("Expected an opaque run ID")
    with _locked(path, True) as stream:
        rows = _read(stream)
        if any(r["run_id"] == run_id for r in rows):
            raise ValueError("Run ID already recorded")
        row = dict(
            sequence=len(rows) + 1,
            previous=rows[-1]["sha256"] if rows else None,
            recorded_at=datetime.now(UTC).isoformat(),
            run_id=run_id,
            data=data,
        )
        digest = fingerprint(row)
        stream.seek(0, os.SEEK_END)
        stream.write(canonical(dict(row, sha256=digest)) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
        return digest
