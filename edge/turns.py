"""Turns at the CPU: which camera's inference runs next when there is more than the host can do.

Every camera runs up to five analysis threads (objects, plates, faces, police
vehicles, police on foot), each with its own ONNX Runtime threads. Left
alone, they all run at once and the operating system shares the CPU evenly,
so a busy camera slows every other one: on 2026-12-23 a crowded street camera
held the front gate's vehicle detection to one frame a second.

:class:`InferenceTurns` lets a fixed number of them run at a time. When a turn
frees up it goes to the waiting camera with the highest ``priority``; within
one priority vehicle and person detection goes first, since the other
analyses cut their crops from its boxes, then whoever has waited longest. A
turn is one piece of work (a frame, or one crop of it) and is never cut short.
Nobody waits for ever: after ``max_wait_s`` a waiter goes ahead of the rest,
so a low-priority camera slows down and does not stop.
"""

from __future__ import annotations

import itertools
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Final, Literal

Priority = Literal["high", "normal", "low"]
RANK: Final[dict[Priority, int]] = {"high": 0, "normal": 1, "low": 2}
MAX_WAIT_S: Final = 5.0
"""Seconds after which a waiter goes ahead of every higher priority."""


def default_slots() -> int:
    """Turns run at once when the settings do not say: half the CPUs less one, at least two.

    A model session has two threads by default, so this leaves about two CPUs
    to decode the streams and to run everything that is not inference.
    """
    return max(2, (os.process_cpu_count() or 1) // 2 - 1)


@dataclass
class _Waiter:
    rank: tuple[int, int]
    ticket: int
    since: float
    ready: threading.Event = field(default_factory=threading.Event)


class InferenceTurns:
    """Hands out a fixed number of turns, by priority; one per agent, shared by its cameras.

    Args:
        slots: Turns held at once; 0 for :func:`default_slots`.
        max_wait_s: Longest a waiter is passed over for a higher priority.
        clock: Monotonic clock.
    """

    def __init__(
        self,
        slots: int = 0,
        *,
        max_wait_s: float = MAX_WAIT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.slots = slots if slots > 0 else default_slots()
        self._max_wait_s = max_wait_s
        self._clock = clock
        self._lock = threading.Lock()
        self._tickets = itertools.count()
        self._waiting: list[_Waiter] = []
        self._held = 0

    @property
    def waiting(self) -> int:
        """Threads waiting for a turn now."""
        with self._lock:
            return len(self._waiting)

    def acquire(self, rank: tuple[int, int]) -> float:
        """Wait for a turn; returns the seconds waited. Lower ranks go first."""
        started = self._clock()
        with self._lock:
            # A free turn means nobody waits: release hands a turn straight on.
            if self._held < self.slots:
                self._held += 1
                return 0.0
            waiter = _Waiter(rank, next(self._tickets), started)
            self._waiting.append(waiter)
        waiter.ready.wait()
        return self._clock() - started

    def release(self) -> None:
        """Give a turn back, straight to the next waiter if there is one."""
        with self._lock:
            if not self._waiting:
                self._held -= 1
                return
            overdue = self._clock() - self._max_wait_s
            chosen = min(
                self._waiting,
                key=lambda w: (0, 0, 0, w.ticket) if w.since <= overdue else (1, *w.rank, w.ticket),
            )
            self._waiting.remove(chosen)
        chosen.ready.set()


class CameraTurns:
    """One camera's way to :class:`InferenceTurns`, at its priority.

    Args:
        turns: The agent's turns; ``None`` never waits (a worker built on its own).
        priority: The camera's ``priority``.
    """

    def __init__(self, turns: InferenceTurns | None = None, priority: Priority = "normal") -> None:
        self._turns = turns
        self._rank = RANK[priority]
        self._lock = threading.Lock()
        self._wait_ms = 0.0

    @property
    def wait_ms(self) -> float:
        """Milliseconds this camera's analyses waited for a turn (moving average)."""
        with self._lock:
            return self._wait_ms

    @contextmanager
    def take(self, *, first: bool = False) -> Iterator[None]:
        """Hold a turn for the block. Not reentrant: a block must not take another.

        Args:
            first: Go ahead of the other analyses of cameras of this priority.
        """
        if self._turns is None:
            yield
            return
        waited = self._turns.acquire((self._rank, 0 if first else 1))
        try:
            with self._lock:
                self._wait_ms = 0.95 * self._wait_ms + 0.05 * waited * 1000
            yield
        finally:
            self._turns.release()
