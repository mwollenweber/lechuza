"""Delete local event records once their retention has passed.

Every event store writes ``expires_at`` into its ``event.json``. The agent
runs :class:`Purger` so a box deletes them on its own; ``edge purge`` runs
:func:`purge_expired` once by hand. Without it, a busy camera fills the disk
and the agent can no longer write events, thumbnails or its health file.

Expiry alone does not bound the disk: a busy camera can fill it within its
``retention_days``. So :func:`make_room` also deletes the oldest events the API
already has whenever the disk runs low, before their retention has passed.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from edge.api_client import SENT_MARKER

log = logging.getLogger(__name__)

PURGE_INTERVAL_S = 3600.0
"""How often the agent purges: an hour of events is a small part of any disk."""

ROOM_INTERVAL_S = 300.0
"""How often the agent checks the free disk, which costs one system call when there is enough."""

ROOM_SHARE = 0.15
"""Share of the disk that making room leaves free. With ``ROOM_START`` it stays above
the share the API calls low (``api.health.LOW_DISK_SHARE``), so a worker that can make
room is never reported as low on disk."""

ROOM_MAX_BYTES = 25 * 2**30
"""The most that share comes to, for a large disk."""

ROOM_MIN_BYTES = 3 * 2**30
"""The least that share comes to, for a small one."""

ROOM_START = 0.85
"""Room is made once free space is under this part of what is wanted, then up to all of
it, so a full disk's events are listed a few times a day and not at every check."""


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


def room_wanted(total_bytes: int) -> int:
    """The free bytes to leave on a disk of ``total_bytes``."""
    return max(ROOM_MIN_BYTES, min(ROOM_MAX_BYTES, int(total_bytes * ROOM_SHARE)))


def make_room(
    roots: Iterable[Path],
    *,
    on_removed: Callable[[Path], None] | None = None,
) -> int:
    """Delete the oldest sent events, expired or not, while the disk is low.

    Only an event the API has acknowledged (``.sent``) is deleted, so no
    sighting is lost; one still waiting to be sent is kept however full the
    disk is. Does nothing until free space is under ``ROOM_START`` of
    :func:`room_wanted`.

    Args:
        roots: The event directories (``alpr``, ``faces``, ``police``), all on one disk.
        on_removed: Called with each event directory deleted.

    Returns:
        How many events were deleted.

    Raises:
        OSError: If the disk's free space cannot be read.
    """
    present = [root for root in roots if root.is_dir()]
    if not present:
        return 0
    usage = shutil.disk_usage(present[0])
    wanted = room_wanted(usage.total)
    if usage.free >= wanted * ROOM_START:
        return 0
    free = usage.free
    sent = [
        marker.parent
        for root in present
        for marker in root.glob(f"*/*/{SENT_MARKER}")
        if (marker.parent / "event.json").is_file()
    ]
    removed = 0
    # Event ids are UUIDv7, so their names sort by time across roots.
    for directory in sorted(sent, key=lambda d: d.name):
        if free >= wanted:
            break
        # The record goes first: were the agent killed after .sent and before
        # event.json, the next start would send what is left as a new event.
        try:
            (directory / "event.json").unlink()
        except OSError:
            continue
        shutil.rmtree(directory, ignore_errors=True)
        if on_removed is not None:
            on_removed(directory)
        removed += 1
        free = shutil.disk_usage(present[0]).free
    if free < wanted:
        log.warning(
            "disk is low and no sent events are left to delete",
            extra={"free_gb": round(free / 2**30, 1), "wanted_gb": round(wanted / 2**30, 1)},
        )
    return removed


class Purger(threading.Thread):
    """Purge expired events at start and every ``interval_s`` after, and keep room on the disk.

    Args:
        roots: The event directories to purge.
        interval_s: Seconds between purges.
        room_interval_s: Seconds between checks of the free disk.
        on_removed: Passed to :func:`purge_expired` and :func:`make_room`.
    """

    def __init__(
        self,
        roots: Iterable[Path],
        *,
        interval_s: float = PURGE_INTERVAL_S,
        room_interval_s: float = ROOM_INTERVAL_S,
        on_removed: Callable[[Path], None] | None = None,
    ) -> None:
        super().__init__(name="purger", daemon=True)
        self.roots = list(roots)
        self.interval_s = interval_s
        self.room_interval_s = room_interval_s
        self.on_removed = on_removed
        self._stop = threading.Event()

    def run(self) -> None:
        """Purge and make room, then wait, until stopped. A failed pass is tried again later."""
        next_purge = time.monotonic()
        while not self._stop.is_set():
            # Expired events first: they may free enough on their own.
            if time.monotonic() >= next_purge:
                next_purge = time.monotonic() + self.interval_s
                self._attempt(purge_expired, "expired events removed")
            self._attempt(make_room, "sent events removed early to make room on the disk")
            self._stop.wait(min(self.interval_s, self.room_interval_s))

    def _attempt(self, delete: Callable[..., int], done: str) -> None:
        try:
            removed = delete(self.roots, on_removed=self.on_removed)
        except Exception:  # pylint: disable=broad-exception-caught  # one bad pass must not end the thread
            log.exception("deleting local events failed")
        else:
            if removed:
                log.info(done, extra={"removed": removed})

    def stop(self, timeout: float | None = 10.0) -> None:
        """Stop after the current purge."""
        self._stop.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)
