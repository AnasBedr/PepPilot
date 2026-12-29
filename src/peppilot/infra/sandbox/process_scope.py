"""Linux synchronous subprocess ownership with fast /proc/*/children traversal.

Migrated from PepPilot tools/process_scope.py (commit 7d759c06) and guarded cleanly
for non-Linux platforms (falls back to a no-op context manager on Windows/macOS).
"""
from __future__ import annotations

import ctypes
import os
import platform
import signal
import threading
import time

_LOCK = threading.Lock()


def _parse_stat(raw: bytes) -> tuple[int, int]:
    fields = raw.rsplit(b")", 1)[1].split()
    return int(fields[1]), int(fields[19])


def _process_identity(pid: int) -> tuple[int, int] | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as stream:
            return _parse_stat(stream.read())
    except (OSError, ValueError, IndexError):
        return None


def _processes() -> dict[int, tuple[int, int]]:
    root = os.getpid()
    pending = [root]
    seen: set[int] = set()
    result: dict[int, tuple[int, int]] = {}
    try:
        while pending:
            pid = pending.pop()
            if pid in seen:
                continue
            seen.add(pid)
            identity = _process_identity(pid)
            if identity is None:
                if pid == root:
                    raise OSError("Cannot read current process identity")
                continue
            result[pid] = identity
            try:
                threads = os.listdir(f"/proc/{pid}/task")
            except FileNotFoundError:
                if pid == root:
                    raise
                continue
            for thread in threads:
                if not thread.isdecimal():
                    continue
                try:
                    with open(f"/proc/{pid}/task/{thread}/children", "rb") as stream:
                        pending.extend(int(child) for child in stream.read().split())
                except FileNotFoundError:
                    if pid == root and thread == str(root):
                        raise
                    continue
        return result
    except (OSError, ValueError):
        return _all_processes()


def _all_processes() -> dict[int, tuple[int, int]]:
    result: dict[int, tuple[int, int]] = {}
    for name in os.listdir("/proc"):
        if not name.isdecimal():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as stream:
                result[int(name)] = _parse_stat(stream.read())
        except (OSError, ValueError, IndexError):
            continue
    return result


def _descendants(table: dict[int, tuple[int, int]], roots: set[int]) -> set[int]:
    found = set(roots)
    while True:
        added = {pid for pid, (parent, _) in table.items() if parent in found} - found
        if not added:
            return found - set(roots)
        found.update(added)


class ProcessScope:
    """Reaps all detached subprocess descendants on Linux; safe no-op elsewhere."""

    def __init__(self, cleanup_seconds: float = 3.0) -> None:
        self.cleanup_seconds = cleanup_seconds
        self.active = False
        self._linux = platform.system() == "Linux"

    def __enter__(self) -> "ProcessScope":
        if not self._linux:
            return self
        _LOCK.acquire()
        try:
            self.libc = ctypes.CDLL(None, use_errno=True)
            if platform.machine() not in {"x86_64", "aarch64"}:
                raise RuntimeError("Unsupported pidfd syscall architecture")
            probe = self._syscall(434, os.getpid(), 0)
            os.close(probe)
            previous = ctypes.c_int()
            if self.libc.prctl(37, ctypes.byref(previous), 0, 0, 0):
                raise OSError(ctypes.get_errno(), "GET_CHILD_SUBREAPER")
            self.previous = previous.value
            if self.libc.prctl(36, 1, 0, 0, 0):
                raise OSError(ctypes.get_errno(), "SET_CHILD_SUBREAPER")
            table = _processes()
            self.existing = {(pid, table[pid][1]) for pid in _descendants(table, {os.getpid()})}
            self.active = True
            return self
        except BaseException:
            try:
                if hasattr(self, "previous") and self.libc.prctl(36, self.previous, 0, 0, 0):
                    raise OSError(ctypes.get_errno(), "restore CHILD_SUBREAPER failed")
            finally:
                _LOCK.release()
            raise

    def _syscall(self, number: int, *args: int) -> int:
        result = self.libc.syscall(ctypes.c_long(number), *[ctypes.c_long(v) for v in args])
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    def close(self) -> None:
        if not self.active:
            return
        deadline = time.monotonic() + self.cleanup_seconds
        passes = 0
        try:
            while True:
                table = _processes()
                protected = {pid for pid, start in self.existing if table.get(pid, (None, None))[1] == start}
                protected.update(_descendants(table, protected))
                owned = _descendants(table, {os.getpid()}) - protected
                if not owned:
                    break
                if passes > 0 and time.monotonic() >= deadline:
                    raise RuntimeError("Subprocess scope cleanup deadline exceeded")
                passes += 1
                signalled: list[int] = []
                for pid in owned:
                    try:
                        fd = self._syscall(434, pid, 0)
                    except ProcessLookupError:
                        continue
                    try:
                        if _process_identity(pid) != table[pid]:
                            continue
                        self._syscall(424, fd, signal.SIGKILL, 0, 0)
                        signalled.append(pid)
                    except ProcessLookupError:
                        pass
                    finally:
                        os.close(fd)
                pending = list(signalled)
                wait_until = min(deadline, time.monotonic() + 0.08)
                while pending:
                    remaining: list[int] = []
                    for pid in pending:
                        reaped = False
                        try:
                            waited, _ = os.waitpid(pid, os.WNOHANG)
                            reaped = waited == pid
                        except (ChildProcessError, ProcessLookupError):
                            reaped = _process_identity(pid) != table[pid]
                        if not reaped and _process_identity(pid) == table[pid]:
                            remaining.append(pid)
                    pending = remaining
                    if not pending or time.monotonic() >= wait_until:
                        break
                    time.sleep(0.002)
        finally:
            self.active = False
            try:
                if self.libc.prctl(36, self.previous, 0, 0, 0):
                    raise OSError(ctypes.get_errno(), "restore CHILD_SUBREAPER")
            finally:
                _LOCK.release()

    def __exit__(self, *exc) -> None:
        self.close()
