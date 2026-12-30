"""Delete local event records once their retention has passed.

Every event store writes ``expires_at`` into its ``event.json``. The agent
runs :class:`Purger` so a box deletes them on its own; ``edge purge`` runs
:func:`purge_expired` once by hand. Without it, a busy camera fills the disk
and the agent can no longer write events, thumbnails or its health file.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)

PURGE_INTERVAL_S = 3600.0
"""How often the agent purges: an hour of events is a small part of any disk."""


def purge_expired(
    roots: Iterable[Path],
    now: datetime | None = None,
    *,
    on_removed: Callable[[Path], None] | None = None,
) -> int:
    """Delete every ``<root>/<camera>/<event>/`` whose ``expires_at`` has passed.

    Args:
        roots: The event directories (``alpr``, ``faces``, ``police``).
        now: The time to compare with; the current time when omitted.
        on_removed: Called with each event directory deleted, so a caller can
            stop sending it.

    Returns:
        How many events were deleted. A record that cannot be read or has no
        ``expires_at`` is kept.
    """
    now = now or datetime.now(tz=UTC)
    removed = 0
    for root in roots:
        if not root.is_dir():
            continue
        for record in sorted(root.glob("*/*/event.json")):
            try:
                expires = datetime.fromisoformat(str(json.loads(record.read_text())["expires_at"]))
            except OSError, ValueError, KeyError, TypeError:
                continue
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=UTC)
            if expires > now:
                continue
            shutil.rmtree(record.parent, ignore_errors=True)
            if on_removed is not None:
                on_removed(record.parent)
            removed += 1
    return removed


class Purger(threading.Thread):
    """Purge expired events at start and every ``interval_s`` after.

    Args:
        roots: The event directories to purge.
        interval_s: Seconds between purges.
        on_removed: Passed to :func:`purge_expired`.
    """

    def __init__(
        self,
        roots: Iterable[Path],
        *,
        interval_s: float = PURGE_INTERVAL_S,
        on_removed: Callable[[Path], None] | None = None,
    ) -> None:
        super().__init__(name="purger", daemon=True)
        self.roots = list(roots)
        self.interval_s = interval_s
        self.on_removed = on_removed
        self._stop = threading.Event()

    def run(self) -> None:
        """Purge, then wait, until stopped. A failed purge is logged and tried next time."""
        while not self._stop.is_set():
            try:
                removed = purge_expired(self.roots, on_removed=self.on_removed)
            except Exception:  # pylint: disable=broad-exception-caught  # one bad purge must not end the thread
                log.exception("purge of expired events failed")
            else:
                if removed:
                    log.info("expired events removed", extra={"removed": removed})
            self._stop.wait(self.interval_s)

    def stop(self, timeout: float | None = 10.0) -> None:
        """Stop after the current purge."""
        self._stop.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)
