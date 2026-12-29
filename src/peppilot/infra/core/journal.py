"""Append-only SHA-256 hash-chained scientific journal for dry and wet runs.

Migrated from PepPilot core memory/journal.py and generalized for cross-platform
locking (POSIX fcntl / Windows msvcrt) with zero benchmark-harness coupling.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:
    """Canonical SHA-256 digest for JSON-serializable payloads."""
    raw = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def _exclusive_lock(stream):
    if os.name == "nt":
        import msvcrt

        stream.seek(0, os.SEEK_END)
        msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            try:
                stream.seek(0, os.SEEK_END)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
    else:
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class ScientificJournal:
    """Tamper-evident append-only event log for dry compute and wet actuation."""

    def __init__(self, path: str | Path, run_id: str) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.events = self.replay(self.path, run_id)

    @staticmethod
    def _replay_lines(lines: list[str], run_id: str) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        previous: str | None = None
        for line in lines:
            if not line.strip():
                continue
            event = json.loads(line)
            signature = event.pop("sha256")
            if (
                event.get("run_id") != run_id
                or event.get("previous") != previous
                or event.get("sequence") != len(events)
                or digest(event) != signature
            ):
                raise ValueError("Run identity or journal hash-chain integrity failure")
            event["sha256"] = signature
            events.append(event)
            previous = signature
        return events

    @staticmethod
    def replay(path: str | Path, run_id: str) -> list[dict[str, Any]]:
        target = Path(path)
        if not target.exists():
            return []
        return ScientificJournal._replay_lines(target.read_text(encoding="utf-8").splitlines(), run_id)

    def append(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+", encoding="utf-8") as stream:
            with _exclusive_lock(stream):
                stream.seek(0)
                self.events = self._replay_lines(stream.read().splitlines(), self.run_id)
                stream.seek(0, os.SEEK_END)
                event: dict[str, Any] = {
                    "sequence": len(self.events),
                    "run_id": self.run_id,
                    "kind": kind,
                    "payload": payload,
                    "previous": self.events[-1]["sha256"] if self.events else None,
                }
                event["sha256"] = digest(event)
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                self.events.append(event)
        return event

    @property
    def head(self) -> str | None:
        return self.events[-1]["sha256"] if self.events else None

    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for event in self.events:
            by_kind[event["kind"]] = by_kind.get(event["kind"], 0) + 1
        return {
            "run_id": self.run_id,
            "event_count": len(self.events),
            "counts_by_kind": by_kind,
            "head_sha256": self.head,
        }

    def query(self, *, kind: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        """Read-only projection over append-only journal events (never creates competing state)."""
        matched = [e for e in self.events if kind is None or e.get("kind") == kind]
        if limit is not None and limit >= 0:
            return matched[-limit:]
        return matched

    def verify_integrity(self, *, require_nonempty: bool = False) -> dict[str, Any]:
        """Re-read the journal file from disk and verify every SHA-256 hash-chain link.

        Explicitly fails verification when the journal file is missing on disk, corrupted,
        or empty for an executed run (`require_nonempty=True`).
        """
        if not self.path.is_file():
            return {
                "verified": False,
                "reason": "journal_file_missing",
                "run_id": self.run_id,
                "event_count": 0,
                "head_sha256": None,
            }
        replayed = self.replay(self.path, self.run_id)
        self.events = replayed
        if require_nonempty and len(replayed) == 0:
            return {
                "verified": False,
                "reason": "journal_empty_for_executed_run",
                "run_id": self.run_id,
                "event_count": 0,
                "head_sha256": None,
            }
        return {
            "verified": True,
            "reason": None,
            "run_id": self.run_id,
            "event_count": len(replayed),
            "head_sha256": replayed[-1]["sha256"] if replayed else None,
        }
