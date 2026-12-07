"""Failed sign-in limits, per username and per client address.

Counts live in the API process's memory: the host runs one API process, so
that is enough, and a restart forgiving recent failures is acceptable. Each
key keeps the times of its failures inside a sliding window; a key at its
limit is refused until its oldest failure leaves the window.

The username limit is higher than an honest person ever reaches but low
enough to make guessing hopeless; it also means anyone can lock an account
out for one window, which is the price of stopping a distributed guesser.
The address limit is higher so a household behind one IP is not caught by
one person's typos.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

WINDOW_S = 15 * 60
PER_USERNAME = 10
PER_ADDRESS = 30
MAX_KEYS = 10_000
"""Bound on remembered keys, so a spray of made-up usernames cannot exhaust memory."""


class LoginThrottle:
    """Sliding-window failure counts; safe to share between request threads."""

    def __init__(
        self,
        *,
        window_s: float = WINDOW_S,
        per_username: int = PER_USERNAME,
        per_address: int = PER_ADDRESS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._window = window_s
        self._limits = {"user": per_username, "addr": per_address}
        self._clock = clock
        self._failures: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()

    def _keys(self, username: str, address: str) -> list[tuple[str, str]]:
        return [("user", username.strip().lower()), ("addr", address)]

    def _prune(self, key: tuple[str, str], now: float) -> deque[float] | None:
        times = self._failures.get(key)
        while times and times[0] <= now - self._window:
            times.popleft()
        if times is not None and not times:
            del self._failures[key]
            return None
        return times

    def retry_after(self, username: str, address: str) -> int:
        """Seconds until a sign-in may be tried again; 0 when it may be tried now."""
        now = self._clock()
        wait = 0.0
        with self._lock:
            for key in self._keys(username, address):
                times = self._prune(key, now)
                if times and len(times) >= self._limits[key[0]]:
                    wait = max(wait, times[0] + self._window - now)
        return int(wait) + 1 if wait else 0

    def failed(self, username: str, address: str) -> None:
        """Count a wrong password against the username and the address."""
        now = self._clock()
        with self._lock:
            if len(self._failures) >= MAX_KEYS:
                for key in list(self._failures):
                    self._prune(key, now)
                while len(self._failures) >= MAX_KEYS:
                    # Forget the key whose latest failure is oldest.
                    del self._failures[min(self._failures, key=lambda k: self._failures[k][-1])]
            for key in self._keys(username, address):
                self._failures.setdefault(key, deque()).append(now)

    def succeeded(self, username: str) -> None:
        """Clear the username's failures; the address keeps its count."""
        with self._lock:
            self._failures.pop(self._keys(username, "")[0], None)
