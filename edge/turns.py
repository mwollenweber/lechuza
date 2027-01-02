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
A waiter passed over for ``max_wait_s`` is owed a turn, and every other turn
that frees up goes to the one owed the longest, so a ``low`` camera slows down
and does not stop. The two ends are outside that rule: while a ``very_high``
camera waits, every turn goes to it, and a ``very_low`` one is never owed a
turn while another camera waits, so either can stop the analysis of the
cameras below it for as long as the host is busy. Among cameras that share one
of those two levels the rule holds, or their detection would leave their other
analyses no turn. A camera that is stopping waits for nothing
(:meth:`CameraTurns.stop`).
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

Priority = Literal["very_high", "high", "medium", "low", "very_low"]
RANK: Final[dict[Priority, int]] = {
    "very_high": 0,
    "high": 1,
    "medium": 2,
    "low": 3,
    "very_low": 4,
}
MAX_WAIT_S: Final = 5.0
"""Seconds a waiter is passed over before it is owed a turn; see :meth:`InferenceTurns._next`."""


def default_slots() -> int:
    """Turns run at once when the settings do not say: half the CPUs less one, at least two.

    A model session has two threads by default, so this leaves about two CPUs
    to decode the streams and to run everything that is not inference.
    """
    return max(2, (os.process_cpu_count() or 1) // 2 - 1)


@dataclass(eq=False)
class _Waiter:
    """A place in the queue; compared by identity, so two with one rank are two."""

    rank: tuple[int, int]
    ticket: int
    since: float
    ready: threading.Event = field(default_factory=threading.Event)
    granted: bool = False
    """Whether it was handed a turn; false for one that left the queue without."""


class InferenceTurns:
    """Hands out a fixed number of turns, by priority; one per agent, shared by its cameras.

    Args:
        slots: Turns held at once; 0 for :func:`default_slots`.
        max_wait_s: Longest a waiter is passed over before it is owed a turn.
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
        """In the order they came."""
        self._held = 0
        self._owed_last = False
        """Whether the last turn handed on went to a waiter owed one, out of priority order."""

    @property
    def waiting(self) -> int:
        """Threads waiting for a turn now."""
        with self._lock:
            return len(self._waiting)

    def queue(self, rank: tuple[int, int]) -> _Waiter | None:
        """Take a free turn, or join the queue for one. Lower ranks go first.

        Returns:
            ``None`` when a turn was free and is now held; otherwise the place
            in the queue, to :meth:`wait` at.
        """
        with self._lock:
            # A free turn means nobody waits: release hands a turn straight on.
            if self._held < self.slots:
                self._held += 1
                return None
            waiter = _Waiter(rank, next(self._tickets), self._clock())
            self._waiting.append(waiter)
        return waiter

    def wait(self, waiter: _Waiter) -> tuple[bool, float]:
        """Block until ``waiter`` is handed a turn or leaves the queue.

        Returns:
            Whether it holds a turn now, and the seconds it waited.
        """
        waiter.ready.wait()
        return waiter.granted, self._clock() - waiter.since

    def leave(self, waiter: _Waiter) -> None:
        """Take ``waiter`` out of the queue without a turn; one already handed a turn keeps it."""
        with self._lock:
            if waiter in self._waiting:
                self._waiting.remove(waiter)
        waiter.ready.set()

    def release(self) -> None:
        """Give a turn back, straight to the next waiter if there is one."""
        with self._lock:
            if not self._waiting:
                self._held -= 1
                self._owed_last = False
                return
            chosen = self._next()
            self._waiting.remove(chosen)
            chosen.granted = True
        chosen.ready.set()

    def _next(self) -> _Waiter:
        """The waiter a freed turn goes to; call with the lock held and somebody waiting.

        By priority, except that every other turn goes to the waiter owed one
        the longest. Were everybody owed a turn to go first, a queue longer
        than ``max_wait_s`` would be served in the order it formed, and on a
        host that far behind the priority would count for nothing. A
        ``very_high`` waiter is put off only for another ``very_high`` one, and
        a ``very_low`` one is owed a turn only when all who wait are ``very_low``.
        """
        best = min(self._waiting, key=lambda w: (*w.rank, w.ticket))
        if self._owed_last:
            self._owed_last = False
            return best
        level = best.rank[0]
        if level in (RANK["very_high"], RANK["very_low"]):
            oldest = next(w for w in self._waiting if w.rank[0] == level)
        else:
            oldest = next(w for w in self._waiting if w.rank[0] != RANK["very_low"])
        if oldest is best or oldest.since > self._clock() - self._max_wait_s:
            return best
        self._owed_last = True
        return oldest


class CameraTurns:
    """One camera's way to :class:`InferenceTurns`, at its priority.

    Args:
        turns: The agent's turns; ``None`` never waits (a worker built on its own).
        priority: The camera's ``priority``.
    """

    def __init__(self, turns: InferenceTurns | None = None, priority: Priority = "medium") -> None:
        self._turns = turns
        self._rank = RANK[priority]
        self._lock = threading.Lock()
        self._wait_ms = 0.0
        self._waiters: set[_Waiter] = set()
        self._stopping = False

    def set_priority(self, priority: Priority) -> None:
        """Take a new priority; an analysis already waiting keeps the one it asked with."""
        with self._lock:
            self._rank = RANK[priority]

    @property
    def wait_ms(self) -> float:
        """Milliseconds this camera's analyses waited for a turn (moving average)."""
        with self._lock:
            return self._wait_ms

    def stop(self) -> None:
        """The camera is stopping: its analyses no longer wait for a turn.

        Those waiting now go on at once without one, and so does whatever
        they still take, as before there were turns. A worker ends after the
        frame it is on, and a wait of seconds for each crop of that frame
        would hold the camera's restart, or the agent's shutdown, past their
        deadlines.
        """
        with self._lock:
            self._stopping = True
            waiters = list(self._waiters)
        if self._turns is not None:
            for waiter in waiters:
                self._turns.leave(waiter)

    @contextmanager
    def take(self, *, first: bool = False) -> Iterator[None]:
        """Hold a turn for the block. Not reentrant: a block must not take another.

        Args:
            first: Go ahead of the other analyses of cameras of this priority.
        """
        turns = self._turns
        if turns is None:
            yield
            return
        with self._lock:
            rank = self._rank
        held, waited = self._wait(turns, (rank, 0 if first else 1))
        try:
            with self._lock:
                self._wait_ms = 0.95 * self._wait_ms + 0.05 * waited * 1000
            yield
        finally:
            if held:
                turns.release()

    def _wait(self, turns: InferenceTurns, rank: tuple[int, int]) -> tuple[bool, float]:
        """Wait for a turn, or until the camera stops.

        Returns:
            Whether a turn is held now, and the seconds waited.
        """
        if self._is_stopping():
            return False, 0.0
        waiter = turns.queue(rank)
        if waiter is None:
            return True, 0.0
        if self._is_stopping(waiter):
            # Stopped since the first look, before stop() could see this waiter.
            turns.leave(waiter)
        try:
            return turns.wait(waiter)
        finally:
            with self._lock:
                self._waiters.discard(waiter)

    def _is_stopping(self, waiter: _Waiter | None = None) -> bool:
        """Whether the camera is stopping; ``waiter`` is noted first, for :meth:`stop` to find."""
        with self._lock:
            if waiter is not None:
                self._waiters.add(waiter)
            return self._stopping
