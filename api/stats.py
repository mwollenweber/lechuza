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

Police sightings are counted apart (``Police``), as the police timeline
shows them to a visitor: a vehicle or an officer the edge judged police,
and a face once an admin confirmed it, without the vehicles that carry an
officer's prestige plate (``api.police.PERSONAL_PLATE_REASONS``). Many have
no plate and no face, so they are in no other number on the page.

The counts of faces and plates are of everything the cameras read, and are
for everyone: they say how much is collected and name nobody. The plates
and faces seen most often (``Stats.top_plates``, ``Stats.top_faces``) do
name them, and the page lists those for admins only.
"""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict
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
from sqlalchemy.orm import Session, aliased

from api import localtime
from api import police as police_rules
from api.facefilter import face_excluded
from api.kept import Kept
from api.models import Camera, Event, FaceMatch, Identity, PlateRead, PoliceMatch
from api.queries import (
    _face_hidden,  # pyright: ignore[reportPrivateUsage]
    _hidden,  # pyright: ignore[reportPrivateUsage]
    _not_a_plate,  # pyright: ignore[reportPrivateUsage]
    _plate_hidden,  # pyright: ignore[reportPrivateUsage]
)

WINDOWS = (7, 30, 90, 365)
"""Day ranges offered on the page."""

FRESH_S = 60.0
"""Seconds the page's counts are served before they are counted again."""

BUCKETS = ((1, 1), (2, 4), (5, 9), (10, 24), (25, None))
"""Sighting-count ranges for the "how often is each one seen" distribution."""

POLICE_REASONS = {
    "markings": "lettering read on it",
    "lights": "flashing blue lights",
    "plate": "a plate tagged police",
    "lsp_plate": "a State Police plate",
    "public_plate": "a public plate",
    "fop_plate": "a Fraternal Order of Police plate",
    "officer_plate": "a law enforcement officer plate",
    "retired_plate": "a retired law officer plate",
    "fallen_plate": "a fallen officer plate",
    "k9_plate": "a K9 units supporter plate",
    "uniform": "a uniform",
    "tactical": "tactical gear",
    "badge": "a badge",
    "appearance": "looking like a police vehicle",
}
"""What each police verdict's reason (``api.models.PoliceMatch``) is called on the page."""

TOP_MARKINGS = 10
"""How many of the words read most often on police sightings are listed."""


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
class CameraCount:
    """One camera's share of the range: what it logged, and when it last did."""

    camera_id: str
    name: str
    deleted: bool
    """An admin deleted the camera; its sightings are kept until they expire."""
    sightings: int
    faces: int
    plates: int
    police: int
    last_seen: datetime | None


@dataclass(frozen=True)
class Police:
    """The range's police sightings, as a visitor's police timeline lists them.

    Left out, as there: a sighting an admin labeled "not police", a face no
    admin has confirmed, and anything hidden. A face sighting repeats the
    verdict on the officer it was found on, so one officer may be counted
    as an officer and again as a face.
    """

    sightings: int = 0
    vehicles: int = 0
    officers: int = 0
    faces: int = 0
    """Faces an admin confirmed as police."""
    cameras: int = 0
    per_day: tuple[int, ...] = ()
    """Sightings on each day of the range, oldest first."""
    hours: tuple[int, ...] = (0,) * 24
    """Sightings by hour of day in the display timezone, 0 to 23."""
    reasons: tuple[tuple[str, int], ...] = ()
    """What each verdict rested on, most common first."""
    markings: tuple[tuple[str, int], ...] = ()
    """The words read most often, each with the sightings it was read on."""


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
    police: Police = Police()
    per_camera: tuple[CameraCount, ...] = ()
    """Every camera with a sighting in the range, the busiest first."""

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


def _police_shown() -> ColumnElement[bool]:
    """True for a police sighting a visitor's police timeline lists (``api.queries.timeline``)."""
    return (
        not_(police_rules.labeled_not_police(faces=True))
        & not_(police_rules.unconfirmed_face())
        & not_(_hidden())
        & not_(_not_a_plate())
        & not_(face_excluded())
    )


def _police(  # pylint: disable=too-many-locals
    session: Session, opens: datetime, closes: datetime, span: list[date], zone: tzinfo
) -> tuple[Police, dict[str, tuple[int, datetime]]]:
    """The range's police sightings, and each camera's count of them and its latest."""
    # Under another name: the checks below ask about ``PoliceMatch`` in subqueries of
    # their own, which would otherwise take this query's for theirs.
    verdict = aliased(PoliceMatch)
    rows = session.execute(
        select(Event.started_at, Event.camera_id, verdict.subject, verdict.reason, verdict.markings)
        .select_from(Event)
        .join(verdict, verdict.event_id == Event.id)
        .outerjoin(PlateRead, PlateRead.event_id == Event.id)
        .where(Event.started_at >= opens, Event.started_at < closes, _police_shown())
        # An officer's own vehicle is not on a visitor's police timeline, so not counted here.
        .where(verdict.reason.not_in(police_rules.PERSONAL_PLATE_REASONS))
    ).all()
    days: Counter[date] = Counter()
    hours: Counter[int] = Counter()
    subjects: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    markings: Counter[str] = Counter()
    cameras: dict[str, tuple[int, datetime]] = {}
    for at, camera, subject, reason, words in rows:
        local = at.astimezone(zone)
        days[local.date()] += 1
        hours[local.hour] += 1
        subjects[subject] += 1
        reasons[POLICE_REASONS.get(reason, reason.replace("_", " "))] += 1
        markings.update({" ".join(str(w).upper().split()) for w in words or []} - {""})
        count, latest = cameras.get(camera, (0, at))
        cameras[camera] = (count + 1, max(latest, at))
    found = Police(
        sightings=len(rows),
        vehicles=subjects["vehicle"],
        officers=subjects["person"],
        faces=subjects["face"],
        cameras=len(cameras),
        per_day=tuple(days[d] for d in span),
        hours=tuple(hours[h] for h in range(24)),
        reasons=tuple(sorted(reasons.items(), key=lambda r: (-r[1], r[0]))),
        markings=tuple(sorted(markings.items(), key=lambda m: (-m[1], m[0]))[:TOP_MARKINGS]),
    )
    return found, cameras


def _per_camera(
    session: Session,
    counted: dict[str, tuple[int, int, int, datetime]],
    police: dict[str, tuple[int, datetime]],
) -> tuple[CameraCount, ...]:
    """One row per camera with a counted sighting or a police sighting, the busiest first."""
    ids = counted.keys() | police.keys()
    known = {
        cam_id: (name, deleted_at is not None)
        for cam_id, name, deleted_at in session.execute(
            select(Camera.id, Camera.name, Camera.deleted_at).where(Camera.id.in_(ids))
        )
    }
    rows: list[CameraCount] = []
    for cam_id in ids:
        sightings, faces, plates, last = counted.get(cam_id, (0, 0, 0, None))
        cars, last_police = police.get(cam_id, (0, None))
        name, deleted = known.get(cam_id, ("", False))
        rows.append(
            CameraCount(
                camera_id=cam_id,
                name=name or cam_id,
                deleted=deleted,
                sightings=sightings,
                faces=faces,
                plates=plates,
                police=cars,
                last_seen=max((at for at in (last, last_police) if at is not None), default=None),
            )
        )
    rows.sort(key=lambda c: (-c.sightings, -c.police, c.name))
    return tuple(rows)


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
    closes = datetime.combine(end + timedelta(days=1), time(), tzinfo=zone)
    in_range = on_file.where(Event.started_at >= opens).where(Event.started_at < closes)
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
    span = [start + timedelta(n) for n in range(days)]
    police, police_by_camera = _police(session, opens, closes, span, zone)
    by_camera = {
        str(cam): (int(n), int(f), int(p), last)
        for cam, n, f, p, last in session.execute(
            base.add_columns(
                Event.camera_id, func.count(), face, plate, func.max(Event.started_at)
            ).group_by(Event.camera_id)
        )
    }
    return Stats(
        start=start,
        end=end,
        days=[per_day.get(d, Day(d, 0, 0, 0)) for d in span],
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
        police=police,
        per_camera=_per_camera(session, by_camera, police_by_camera),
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
    Nor is a verdict (``api.routes.ui._keeps_counts``): a sighting labeled
    "not police" stays in the police counts until the next count.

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
