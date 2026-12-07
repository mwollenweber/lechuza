"""What the explanation page states about the system, read from the system itself.

The page is the first thing a visitor or a crawler requests, so the part
that scans the sightings is counted once and kept for a few minutes. What
depends on the cameras' settings is read on every request.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from api import localtime, stats
from api.kept import RETRY_S, WAIT_S, WAITERS, Kept
from api.models import Camera, Event, Identity

WINDOW_DAYS = 30
"""Days of sightings the page's counts cover; one of ``stats.WINDOWS``."""

FRESH_S = 300.0
"""Seconds the counts are served before they are counted again."""

PURGE_GRACE = timedelta(days=2)
"""How far past its deletion date a sighting may be before the purge is taken as not running."""

HEARD_WITHIN = timedelta(minutes=10)
"""How recent a camera's heartbeat must be for it to count as running."""


@dataclass(frozen=True)
class Figures:
    """The part of the page that costs a scan of the sightings."""

    stats: stats.Stats
    purge_overdue: bool
    """A sighting is still on file well past its deletion date, so nothing is deleting them."""
    labeled_faces: bool
    """Unnamed faces grouped earlier are on file, and are matched whatever the cameras' settings."""


def figures(session: Session, *, now: datetime | None = None) -> Figures:
    """Count the page's figures from the database."""
    now = now or datetime.now(tz=UTC)
    return Figures(
        stats=stats.stats(
            session, WINDOW_DAYS, today=now.astimezone(localtime.zone()).date(), top=1
        ),
        purge_overdue=bool(
            session.scalar(select(exists().where(Event.expires_at <= now - PURGE_GRACE)))
        ),
        labeled_faces=bool(
            session.scalar(
                select(exists().where(Identity.kind == "auto", Identity.expires_at.is_not(None)))
            )
        ),
    )


def _count(session: Session) -> Figures:
    # ``figures`` is looked up on each call, so a test can put its own in its place.
    return figures(session)


class FiguresCache(Kept[Figures]):
    """The page's figures, counted at most once every ``fresh_s`` seconds.

    See ``api.kept.Kept`` for who counts, who is served the old figures
    meanwhile and who is refused. The page is served without its figures
    to a request that gets none.
    """

    def __init__(
        self,
        *,
        fresh_s: float = FRESH_S,
        wait_s: float = WAIT_S,
        waiters: int = WAITERS,
        retry_s: float = RETRY_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(
            _count, fresh_s=fresh_s, wait_s=wait_s, waiters=waiters, retry_s=retry_s, clock=clock
        )


def running(cameras: list[Camera], *, now: datetime | None = None) -> list[Camera]:
    """The cameras switched on whose agent has sent a heartbeat for them lately."""
    since = (now or datetime.now(tz=UTC)) - HEARD_WITHIN
    return [
        cam for cam in cameras if cam.enabled and cam.last_seen_at and cam.last_seen_at >= since
    ]


def reads(cameras: list[Camera]) -> str:
    """What the running cameras read: ``both``, ``faces``, ``plates`` or ``nothing``."""
    faces = any(cam.analytics_face for cam in cameras)
    plates = any(cam.analytics_alpr for cam in cameras)
    if faces and plates:
        return "both"
    return "faces" if faces else "plates" if plates else "nothing"


def kept_days(cameras: list[Camera]) -> tuple[int, int] | None:
    """The shortest and longest time a sighting recorded now is kept, over ``running`` cameras."""
    days = sorted({cam.retention_days for cam in cameras})
    return (days[0], days[-1]) if days else None


def grouping(cameras: list[Camera], *, labeled_faces: bool | None) -> str:
    """How unnamed faces are treated: ``all``, ``some``, ``earlier``, ``none``, ``kept`` or ``off``.

    ``all`` or ``some`` of the ``running`` cameras that look for faces label
    a face they have not seen. With none doing so, faces labeled ``earlier``
    are still matched and kept for as long as they keep coming back. With
    no camera looking for faces at all, faces are ``off``, unless ones
    labeled earlier are ``kept`` on file until they are forgotten. Where
    the answer turns on ``labeled_faces`` and that is not known (``None``),
    it is ``unknown``.
    """
    looking = [cam for cam in cameras if cam.analytics_face]
    labeling = [cam for cam in looking if cam.face_cluster_unknowns]
    if labeling:
        return "all" if len(labeling) == len(looking) else "some"
    if labeled_faces is None:
        return "unknown"
    if not looking:
        return "kept" if labeled_faces else "off"
    return "earlier" if labeled_faces else "none"
