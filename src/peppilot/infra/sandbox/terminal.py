"""Rolling bounded output journal (prevents archive-exhaustion terminal lockups)."""
from __future__ import annotations

from collections import deque


class BoundedTerminalLog:
    """Retains head + rolling tail bytes without ever blocking command execution."""

    def __init__(self, *, max_bytes: int = 16 * 1024 * 1024, overflow_tail_bytes: int = 64 * 1024) -> None:
        self.max_bytes = max_bytes
        self.overflow_tail_bytes = overflow_tail_bytes
        self._head = bytearray()
        self._tail: deque[int] = deque(maxlen=overflow_tail_bytes)
        self.total_bytes = 0
        self.degraded = False

    def write(self, data: bytes) -> None:
        self.total_bytes += len(data)
        if not self.degraded and len(self._head) + len(data) <= self.max_bytes:
            self._head.extend(data)
            return
        self.degraded = True
        remaining = max(0, self.max_bytes - len(self._head))
        if remaining:
            self._head.extend(data[:remaining])
            data = data[remaining:]
        self._tail.extend(data[-self.overflow_tail_bytes :])

    def text(self, limit: int = 12000) -> str:
        if not self.degraded:
            return self._head.decode("utf-8", errors="replace")[-limit:]
        tail = bytes(self._tail).decode("utf-8", errors="replace")
        return f"[degraded rolling log; total_bytes={self.total_bytes}]\n" + tail[-limit:]
