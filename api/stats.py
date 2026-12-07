"""Read-only aggregates for the public stats page: what the cameras pile up over time.

Counts follow the timelines: hidden plates and hidden faces are left out.
A face counts once per identity when it is attached to one; a face that
matched nobody counts as its own person, since nothing ties it to another
sighting. Faces the worker found no face in are not counted.

Reads of parked cars are not counted either. A parked car is read again
and again from one spot, often at a bad angle, and each misread would
count as one more "different" plate; the page reports how many were left
out. That makes the plate counts a floor, like the face counts.

Days and hours are those of the display timezone (``api.localtime``), so
a day is a day on the camera's street. A UTC day turns over in the middle
of the local evening and would split one evening's traffic in two.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, tzinfo
from time import monotonic

from sqlalchemy import (
    ColumnElement,
    Date,
    Integer,
    Select,
    String,
    cast,
    distinct,
    func,
    not_,
    select,
    true,
)
from sqlalchemy.orm import Session

from api import localtime
from api.kept import Kept
from api.models import Event, FaceMatch, Identity, PlateRead
from api.queries import _face_hidden, _plate_hidden  # pyright: ignore[reportPrivateUsage]

WINDOWS = (7, 30, 90, 365)
"""Day ranges offered on the page."""

FRESH_S = 60.0
"""Seconds the page's counts are served before they are counted again."""

BUCKETS = ((1, 1), (2, 4), (5, 9), (10, 24), (25, None))
"""Sighting-count ranges for the "how often is each one seen" distribution."""


@dataclass(frozen=True)
class Day:
    """One day's totals, in the display timezone."""

    day: date
    sightings: int
    faces: int
    plates: int


@dataclass(frozen=True)
class Bucket:
    """How many faces and plates were seen a number of times within the range."""

    label: str
    faces: int
    plates: int


@dataclass(frozen=True)
class Tracked:
    """One plate or person seen repeatedly: how often, where, and on which days."""

    key: str
    label: str
    href: str
    sightings: int
    cameras: int
    first_seen: datetime
    last_seen: datetime
    per_day: dict[date, int]

    @property
    def days(self) -> int:
        """Distinct days seen."""
        return len(self.per_day)


@dataclass(frozen=True)
class Stats:
    """Everything the stats page shows for one range of days."""

    start: date
    end: date
    days: list[Day]
    sightings: int
    faces: int
    plates: int
    cameras: int
    repeat_faces: int
    """Faces seen on more than one day."""
    repeat_plates: int
    """Plates seen on more than one day."""
    hours: list[int]
    """Sightings by hour of day in the display timezone, 0 to 23."""
    buckets: list[Bucket]
    top_plates: list[Tracked]
    top_faces: list[Tracked]
    first_day: date | None = None
    """The first day of the range with data on file; None when the range has none.

    When a visible sighting older than the range is on file, the range is
    full and this is its first day, ``start``. Otherwise it is the day of
    the oldest visible sighting in the range. Retention deletes a sighting
    when it expires, so this marks the oldest one still kept, not the day
    a camera started. Reads of parked cars count toward it though no
    number here includes them: a camera that read only parked cars that
    day was recording all the same. Hidden plates and faces do not, or the
    page would give away the date of a sighting it otherwise shows no
    trace of.
    """
    parked: int = 0
    """Reads of parked cars in the range, which no other number here includes."""
    zone: str = "UTC"
    """Short name of the timezone the days and hours are in, such as ``CST``."""

    @property
    def recorded_days(self) -> int:
        """Days of the range from the oldest visible sighting still kept through its end.

        A rate per day divides by this. A camera with a week of sightings
        on file has a week of days, whatever longer range the reader
        picked; one with more on file than the range has the whole range.
        """
        if self.first_day is None:
            return 0
        return max((self.end - max(self.first_day, self.start)).days + 1, 0)

    @property
    def span(self) -> list[date]:
        """Every day in the range, oldest first."""
        return [self.start + timedelta(days=n) for n in range((self.end - self.start).days + 1)]


def _face_key() -> ColumnElement[str]:
    """The identity a face is attached to, or the sighting itself when it is not."""
    return func.coalesce(cast(FaceMatch.identity_id, String), cast(Event.id, String))


def _counted_face() -> ColumnElement[bool]:
    return (
        (Event.kind == "person")
        & FaceMatch.event_id.is_not(None)
        & FaceMatch.status.not_in(("no_face", "low_quality"))
        & FaceMatch.quality_reason.is_(None)
        & not_(_face_hidden())
    )


def _parked() -> ColumnElement[bool]:
    """True for a read of a car that was standing still (the edge's ``motion``)."""
    return func.coalesce(Event.model_versions["motion"].as_string(), "passing") == "parked"


_PLATE = (
    select((PlateRead.normalized.is_not(None) & not_(_plate_hidden())).label("visible"))
    .correlate(PlateRead)
    .offset(0)
    .lateral("plate_visible")
)
"""Whether each row's plate read is visible, worked out once per row.

The hidden check unpacks every frame read on the track and looks each one
up in the plate rules, and it was most of a stats query's time. Used
inline, Postgres ran it once for each place a query named it, the
``WHERE`` and every ``FILTER``. A lateral join gives it one column per
row; the ``OFFSET 0`` keeps Postgres from inlining the expression back
into every use. A query that reads ``_visible_plate()`` joins this.
"""


def _visible_plate() -> ColumnElement[bool]:
    """True for a plate read a visitor can see on the timelines, parked or not."""
    return _PLATE.c.visible


def _counted_plate() -> ColumnElement[bool]:
    return _visible_plate() & not_(_parked())


def _bucket_label(low: int, high: int | None) -> str:
    if high is None:
        return f"{low}+ times"
    if low == high:
        return "once" if low == 1 else f"{low} times"
    return f"{low} to {high} times"


def _bucket(counts: list[int]) -> list[int]:
    return [
        sum(1 for c in counts if c >= low and (high is None or c <= high)) for low, high in BUCKETS
    ]


def _tracked(
    rows: list[tuple[str, datetime, str]],
    labels: dict[str, tuple[str, str]],
    top: int,
    zone: tzinfo,
) -> tuple[list[Tracked], list[int], int]:
    """Group (key, started_at, camera) rows by key, with days counted in ``zone``.

    Returns the most-seen keys sighted more than once, every key's sighting
    count, and how many keys were seen on more than one day.
    """
    seen: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
    for key, at, camera in rows:
        seen[key].append((at, camera))
    tracked: list[Tracked] = []
    repeat = 0
    for key, hits in seen.items():
        per_day: dict[date, int] = defaultdict(int)
        for at, _ in hits:
            per_day[at.astimezone(zone).date()] += 1
        repeat += len(per_day) > 1
        label, href = labels.get(key, (key, ""))
        tracked.append(
            Tracked(
                key=key,
                label=label,
                href=href,
                sightings=len(hits),
                cameras=len({c for _, c in hits}),
                first_seen=min(at for at, _ in hits),
                last_seen=max(at for at, _ in hits),
                per_day=dict(per_day),
            )
        )
    tracked.sort(key=lambda t: (-t.days, -t.sightings, t.label))
    return [t for t in tracked if t.sightings > 1][:top], [t.sightings for t in tracked], repeat


Rows = list[tuple[str, datetime, str]]
Labels = dict[str, tuple[str, str]]


def _hours(session: Session, base: Select[tuple[()]], zone_name: str) -> list[int]:
    hour = cast(func.extract("hour", func.timezone(zone_name, Event.started_at)), Integer)
    counts: dict[int, int] = {
        int(h): int(n)
        for h, n in session.execute(base.add_columns(hour, func.count()).group_by(hour))
    }
    return [counts.get(h, 0) for h in range(24)]


def _plates(session: Session, base: Select[tuple[()]]) -> tuple[Rows, Labels]:
    """Every counted plate sighting, and each plate's text and page."""
    base = base.where(_counted_plate())
    rows = [
        (str(n), at, cam)
        for n, at, cam in session.execute(
            base.add_columns(PlateRead.normalized, Event.started_at, Event.camera_id)
        )
    ]
    texts: dict[str, str] = {
        str(n): str(t)
        for n, t in session.execute(
            base.add_columns(PlateRead.normalized, func.max(PlateRead.text)).group_by(
                PlateRead.normalized
            )
        )
    }
    return rows, {n: (texts.get(n) or n, f"/plate/{n}") for n, _, _ in rows}


def _faces(session: Session, base: Select[tuple[()]]) -> tuple[Rows, Labels]:
    """Every counted face sighting, and each person's name and page."""
    rows = [
        (str(k), at, cam)
        for k, at, cam in session.execute(
            base.where(_counted_face()).add_columns(_face_key(), Event.started_at, Event.camera_id)
        )
    ]
    people = {
        str(i.id): (i.label, f"/identity/{i.id}")
        for i in session.scalars(
            select(Identity).where(Identity.id.in_({uuid.UUID(k) for k, _, _ in rows}))
        )
    }
    return rows, {
        k: people.get(k, (f"Unknown {k[-4:].upper()}", f"/event/{k}")) for k, _, _ in rows
    }


def stats(  # pylint: disable=too-many-locals
    session: Session, days: int = 30, *, today: date | None = None, top: int = 15
) -> Stats:
    """Totals, per-day counts, the sighting-count spread, and the most-seen faces and plates.

    Args:
        session: The request's database session.
        days: Length of the range, ending today.
        today: The range's last day, for tests; today in the display timezone otherwise.
        top: How many of the most-seen plates and faces to list.

    Returns:
        Everything the stats page shows, with days and hours in the display timezone.
    """
    zone, zone_name = localtime.zone(), localtime.zone_name()
    end = today or datetime.now(tz=zone).date()
    start = end - timedelta(days=days - 1)
    on_file = (
        select()
        .select_from(Event)
        .outerjoin(PlateRead)
        .outerjoin(FaceMatch, FaceMatch.event_id == Event.id)
        .join(_PLATE, true())
    )
    opens = datetime.combine(start, time(), tzinfo=zone)
    in_range = on_file.where(Event.started_at >= opens).where(
        Event.started_at < datetime.combine(end + timedelta(days=1), time(), tzinfo=zone)
    )
    base = in_range.where(_counted_face() | _counted_plate())
    # Parked reads count toward the oldest sighting: see Stats.first_day.
    visible = _counted_face() | _visible_plate()
    parked, oldest = session.execute(
        in_range.add_columns(
            func.count().filter(_visible_plate() & _parked()),
            func.min(Event.started_at).filter(visible),
        )
    ).one()
    # One older sighting is enough to call the range full, and finding one
    # stops at the first; the oldest of everything on file would be a scan
    # of every sighting kept.
    full = session.scalar(
        select(on_file.add_columns(Event.id).where(Event.started_at < opens, visible).exists())
    )
    day = cast(func.timezone(zone_name, Event.started_at), Date)
    face = func.count(distinct(_face_key())).filter(_counted_face())
    plate = func.count(distinct(PlateRead.normalized)).filter(_counted_plate())
    per_day = {
        d: Day(d, int(n), int(f), int(p))
        for d, n, f, p in session.execute(
            base.add_columns(day, func.count(), face, plate).group_by(day)
        )
    }
    total, faces, plates, cameras = session.execute(
        base.add_columns(func.count(), face, plate, func.count(distinct(Event.camera_id)))
    ).one()
    top_plates, plate_counts, repeat_plates = _tracked(*_plates(session, base), top, zone)
    top_faces, face_counts, repeat_faces = _tracked(*_faces(session, base), top, zone)
    return Stats(
        start=start,
        end=end,
        days=[per_day.get(d, Day(d, 0, 0, 0)) for d in (start + timedelta(n) for n in range(days))],
        sightings=int(total),
        faces=int(faces),
        plates=int(plates),
        cameras=int(cameras),
        repeat_faces=repeat_faces,
        repeat_plates=repeat_plates,
        hours=_hours(session, base, zone_name),
        buckets=[
            Bucket(_bucket_label(low, high), f, p)
            for (low, high), f, p in zip(
                BUCKETS, _bucket(face_counts), _bucket(plate_counts), strict=True
            )
        ],
        top_plates=top_plates,
        top_faces=top_faces,
        first_day=start if full else oldest.astimezone(zone).date() if oldest else None,
        parked=int(parked or 0),
        zone=localtime.abbreviation(),
    )


def _counter(days: int) -> Callable[[Session], Stats]:
    def count(session: Session) -> Stats:
        # ``stats`` is looked up on each call, so a test can put its own in its place.
        return stats(session, days)

    return count


class StatsCache:
    """The stats page's counts for each range of days, each counted once every ``fresh_s`` seconds.

    The page needs no sign-in and its counts scan every sighting in the
    range, so each range is counted by one request and the rest are served
    what it found (``api.kept.Kept``). A sighting that arrives from the
    edge therefore shows on the page up to ``fresh_s`` seconds late, and
    the range moves on to a new day that long after midnight. ``clear`` is
    called after a change made through the pages, so a plate or person an
    administrator hides leaves the page at once. A change the face worker
    makes (attaching a face, merging two people) is not one of those: until
    the next count, the page may still link to a person merged away.

    Args:
        fresh_s: Seconds a range's counts are served before they are counted again.
        clock: Seconds that only go forward, for tests.
    """

    def __init__(self, *, fresh_s: float = FRESH_S, clock: Callable[[], float] = monotonic) -> None:
        self._ranges = {
            days: Kept(_counter(days), fresh_s=fresh_s, clock=clock) for days in WINDOWS
        }

    def get(self, session: Session, days: int) -> Stats:
        """The counts for the last ``days`` days, kept or new.

        Args:
            session: The request's database session, used only if this request counts.
            days: One of ``WINDOWS``.

        Raises:
            KeyError: ``days`` is not one of ``WINDOWS``.
            api.kept.NotCountedError: None are kept, and the last count
                failed or too many requests are already waiting for the next.
        """
        return self._ranges[days].get(session)

    def clear(self) -> None:
        """Forget every range's kept counts, and any being counted now."""
        for kept in self._ranges.values():
            kept.clear()
