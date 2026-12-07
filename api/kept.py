"""Counts that cost a scan of the sightings: made by one request, kept, and served to the rest.

The explanation page and the stats page are open to anyone, and what they
show is counted from every sighting in a range of days. Counted on each
request, a few addresses asking for a page over and over would hold every
slot of the pages' lane (``api.admission``) in the same queries. ``Kept``
has one request count while the others are served what the last count
found.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from sqlalchemy.orm import Session

WAIT_S = 2.0
"""Seconds a request with no counts to serve waits for the one counting them."""

WAITERS = 4
"""Requests that may wait at once; with the one counting, a third of the pages' lane."""

RETRY_S = 30.0
"""Seconds after a count fails before the next request tries again."""


class NotCountedError(Exception):
    """There are no counts to serve and this request may not count or wait for them."""


class Kept[T]:  # pylint: disable=too-many-instance-attributes
    """What ``count`` found, counted at most once every ``fresh_s`` seconds.

    ``clear`` is called after a change made through the pages that the
    counts may be made from, so a plate or person an administrator hides
    leaves the page at once. One request counts at a time: the others
    serve the old counts meanwhile, without waiting. With none to serve, a
    few wait a short while for the new ones and the rest are refused
    (``NotCountedError``), so a slow count cannot fill the pages' lane with
    waiting requests. A count that fails is not tried again for
    ``retry_s`` seconds.

    Args:
        count: Counts from the database; it must return plain values, since
            they outlive the session they were read with.
        fresh_s: Seconds the counts are served before they are counted again.
        wait_s: Seconds a request with none to serve waits for the one counting.
        waiters: Requests that may wait at once.
        retry_s: Seconds after a count fails before the next request tries again.
        clock: Seconds that only go forward, for tests.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        count: Callable[[Session], T],
        *,
        fresh_s: float,
        wait_s: float = WAIT_S,
        waiters: int = WAITERS,
        retry_s: float = RETRY_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.fresh_s = fresh_s
        self.wait_s = wait_s
        self.retry_s = retry_s
        self._count_new = count
        self._clock = clock
        self._lock = threading.Lock()
        self._counting = threading.Lock()
        self._waiting = threading.BoundedSemaphore(waiters)
        self._kept: tuple[float, T] | None = None
        self._failed_at: float | None = None
        self._generation = 0
        """Bumped by ``clear``; a count started before it is not kept."""

    def _fresh(self) -> tuple[T] | None:
        """The kept counts, in a tuple, while they are fresh. Call with the lock held."""
        kept = self._kept
        if kept is not None and self._clock() - kept[0] < self.fresh_s:
            return (kept[1],)
        return None

    def _failed(self) -> bool:
        return self._failed_at is not None and self._clock() - self._failed_at < self.retry_s

    def get(self, session: Session) -> T:
        """The kept counts while they are fresh, else new ones.

        Raises:
            NotCountedError: None are kept, and the last count failed or
                too many requests are already waiting for the next.
        """
        # pylint: disable=consider-using-with  # neither lock is waited for without limit
        with self._lock:
            kept, stale, failed = self._fresh(), self._kept, self._failed()
        if kept is not None:
            return kept[0]
        if stale is not None:
            # Old counts to serve: this request counts only if no other is, and never waits.
            if failed or not self._counting.acquire(blocking=False):
                return stale[1]
        else:
            if failed or not self._waiting.acquire(blocking=False):
                raise NotCountedError
            try:
                counting = self._counting.acquire(timeout=self.wait_s)
            finally:
                self._waiting.release()
            if not counting:
                raise NotCountedError
        try:
            return self._count(session)
        finally:
            self._counting.release()

    def _count(self, session: Session) -> T:
        """Count and keep new counts, unless the last holder of ``_counting`` settled it."""
        with self._lock:
            kept, stale, failed = self._fresh(), self._kept, self._failed()
            generation = self._generation
        if kept is not None:
            return kept[0]  # counted by the request that held the count before this one
        if failed:  # that request could not count
            if stale is not None:
                return stale[1]
            raise NotCountedError
        try:
            fresh = self._count_new(session)
        except Exception:
            with self._lock:
                self._failed_at = self._clock()
            raise
        with self._lock:
            self._failed_at = None
            if self._generation == generation:
                self._kept = (self._clock(), fresh)
        return fresh

    def clear(self) -> None:
        """Forget the kept counts, and any being counted now."""
        with self._lock:
            self._kept = None
            self._generation += 1
