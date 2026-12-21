"""The map: where a plate, a person or the police were seen over a period of time.

A sighting has no position of its own; it happened at the camera that
logged it. So the map (``/map``, ``api/static/map.js``) draws each camera
that has coordinates and says how many sightings of the subject it logged
in the period, when the first and the last were, and which the newest
ones are. A camera with no coordinates cannot be drawn; its sightings are
counted under ``unplaced`` so the page can say what it is leaving out.

Three subjects can be asked for:

- ``plate``: vehicles with a plate read. With a query, the plates that
  contain it, in the best read or in any frame read on the track, with
  ``?`` and ``*`` wildcards as in the search box. Reads that are one
  character off are not matched here: on a map, two cars mixed together
  read as one car in two places. With ``exact``, only the sightings whose
  best read is that plate, as the plate's own page lists them.
- ``face``: face sightings. One person's by ``identity``, or those of the
  people whose name or nicknames contain the query.
- ``police``: sightings with a police verdict, without those labeled a
  false positive.

Hidden plates and faces, detections labeled "not a plate" and faces
excluded for quality are left out, as on the timeline's ``all`` view.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import ColumnElement, Row, Select, exists, false, func, not_, or_, select
from sqlalchemy.orm import Session, aliased

from api import localtime, police
from api.facefilter import face_excluded
from api.models import Camera, Event, FaceMatch, Identity, PlateRead, PoliceMatch
from api.queries import _frame_reads, _hidden, _not_a_plate
from api.search import SearchTerms
from vision.plates import normalize_plate

SUBJECTS = ("plate", "face", "police")
"""What the map can show; any other ``subject`` is read as ``plate``."""

PRESETS = (1, 7, 30, 90)
"""The periods offered as buttons, in days back from now."""

DEFAULT_DAYS = 7

MAX_DAYS = 366
"""The longest period that can be typed in: a wider one scans too much for one page."""

RECENT = 12
"""Sightings listed for one camera, newest first; the count covers them all."""

# The face and the person of a sighting, under names of their own: the shared
# conditions (``face_excluded``, ``police.unconfirmed_face``) ask about
# ``FaceMatch`` in subqueries, which would otherwise read it from this query.
_Face = aliased(FaceMatch)
_Person = aliased(Identity)

INPUT_FORMAT = "%Y-%m-%dT%H:%M"
"""How a ``datetime-local`` input writes a time; read and written in the display timezone."""


@dataclass(frozen=True)
class Period:
    """The stretch of time the map covers: from ``start`` up to, not including, ``end``."""

    start: datetime
    end: datetime


def _local(value: str) -> datetime:
    """A time typed into the page, in the display timezone unless it names its own.

    Raises:
        ValueError: If ``value`` is not an ISO date or date and time.
    """
    try:
        moment = datetime.fromisoformat(value.strip()[:32])
    except ValueError as exc:
        msg = f"not a date and time: {value[:32]!r}"
        raise ValueError(msg) from exc
    return moment if moment.tzinfo else moment.replace(tzinfo=localtime.zone())


def period(
    *, days: int = DEFAULT_DAYS, start: str = "", end: str = "", now: datetime | None = None
) -> Period:
    """The period a request asks for.

    Args:
        days: A preset, the last so many days; one not in ``PRESETS`` is
            read as ``DEFAULT_DAYS``. Ignored when ``start`` or ``end`` is given.
        start: When the period starts, as a ``datetime-local`` value; empty
            for ``DEFAULT_DAYS`` before ``end``.
        end: When it ends; empty for now.
        now: The current time, for tests.

    Returns:
        The period, with timezone-aware bounds.

    Raises:
        ValueError: If a bound cannot be read, the period ends before it
            starts, or it is longer than ``MAX_DAYS``.
    """
    current = now or datetime.now(tz=localtime.zone())
    if start or end:
        finish = _local(end) if end else current
        begin = _local(start) if start else finish - timedelta(days=DEFAULT_DAYS)
    else:
        finish = current
        begin = current - timedelta(days=days if days in PRESETS else DEFAULT_DAYS)
    if begin >= finish:
        msg = "the period ends before it starts"
        raise ValueError(msg)
    if finish - begin > timedelta(days=MAX_DAYS):
        msg = f"the period is longer than {MAX_DAYS} days"
        raise ValueError(msg)
    return Period(begin, finish)


def _subject(
    subject: str, query: str, identity_id: uuid.UUID | None, *, admin: bool, exact: bool
) -> list[ColumnElement[bool]]:
    """The conditions that pick one subject's sightings."""
    if subject == "police":
        found = [
            exists(select(1).select_from(PoliceMatch).where(PoliceMatch.event_id == Event.id)),
            not_(police.labeled_not_police(faces=True)),
        ]
        if not admin:
            # As on the police timeline: a face is police only once an admin confirmed it.
            found.append(not_(police.unconfirmed_face()))
        return found
    if subject == "face":
        found = [_Face.event_id.is_not(None)]
        if identity_id is not None:
            found.append(_Face.identity_id == identity_id)
        elif query:
            found.append(
                or_(
                    func.concat_ws(" ", _Person.first_name, _Person.last_name).icontains(
                        query, autoescape=True
                    ),
                    _Person.nicknames.icontains(query, autoescape=True),
                )
            )
        return found
    found = [PlateRead.event_id.is_not(None)]
    if query and exact:
        found.append(PlateRead.normalized == normalize_plate(query))
    elif query:
        pattern = SearchTerms.parse(query).plate
        if pattern is None:
            return [false()]  # nothing a plate could contain, such as "**"
        reads, normalized = _frame_reads()
        found.append(
            or_(
                PlateRead.normalized.like(pattern),
                exists(select(1).select_from(reads).where(normalized.like(pattern))),
            )
        )
    return found


def _sightings(columns: Sequence[Any], conditions: list[ColumnElement[bool]]) -> Select[Any]:
    """``columns`` of the sightings that meet ``conditions`` and are not kept off the timeline."""
    return (
        select(*columns)
        .select_from(Event)
        .outerjoin(PlateRead, PlateRead.event_id == Event.id)
        .outerjoin(_Face, _Face.event_id == Event.id)
        .outerjoin(_Person, _Person.id == _Face.identity_id)
        .where(*conditions)
        .where(not_(_hidden()), not_(_not_a_plate()), not_(face_excluded()))
    )


def _label(row: Row[Any]) -> str:
    """What one sighting is listed as: its plate, its person, or what was judged police."""
    if row.plate:
        return str(row.plate)
    if row.kind == "person":
        name = " ".join(part for part in (row.first_name, row.last_name) if part)
        if name:
            return name
        return f"Unknown {str(row.identity_id)[-4:].upper()}" if row.identity_id else "unknown face"
    return {"vehicle": "police vehicle", "officer": "officer"}.get(row.kind, str(row.kind))


def _recent(
    session: Session, conditions: list[ColumnElement[bool]]
) -> dict[str, list[dict[str, str]]]:
    """Each camera's newest ``RECENT`` matching sightings, newest first."""
    rank = (
        func.row_number()
        .over(partition_by=Event.camera_id, order_by=(Event.started_at.desc(), Event.id.desc()))
        .label("rank")
    )
    ranked = _sightings(
        (
            Event.id,
            Event.camera_id,
            Event.started_at,
            Event.kind,
            PlateRead.text.label("plate"),
            _Person.first_name,
            _Person.last_name,
            _Face.identity_id,
            rank,
        ),
        conditions,
    ).subquery()
    rows = session.execute(
        select(ranked).where(ranked.c.rank <= RECENT).order_by(ranked.c.camera_id, ranked.c.rank)
    )
    listed: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        listed.setdefault(row.camera_id, []).append(
            {"id": str(row.id), "at": localtime.show(row.started_at), "label": _label(row)}
        )
    return listed


def sightings(  # pylint: disable=too-many-arguments,too-many-locals
    session: Session,
    *,
    subject: str,
    query: str = "",
    identity_id: uuid.UUID | None = None,
    span: Period,
    admin: bool = False,
    exact: bool = False,
) -> dict[str, object]:
    """Where the subject was seen in ``span``, as GeoJSON with one point for each camera.

    Args:
        session: The request's database session.
        subject: One of ``SUBJECTS``.
        query: Part of a plate, or of a person's name; empty for every plate or face.
        identity_id: For ``face``, the one person to show; takes the place of ``query``.
        span: The period to count sightings in.
        admin: The viewer is an admin, who sees unconfirmed police faces too.
        exact: For ``plate``, match the whole plate in the best read only.

    Returns:
        A ``FeatureCollection``. Every camera that has coordinates is a
        feature, with ``count`` 0 when it logged nothing that matched, so the
        map also shows where the subject was not seen; a deleted camera is
        one only while sightings of it remain. ``total`` counts every match,
        and ``unplaced`` lists the cameras without coordinates that logged some.
    """
    conditions = [
        *_subject(subject, query, identity_id, admin=admin, exact=exact),
        Event.started_at >= span.start,
        Event.started_at < span.end,
    ]
    counted = {
        camera_id: (int(count), first, last)
        for camera_id, count, first, last in session.execute(
            _sightings(
                (
                    Event.camera_id,
                    func.count(),  # pylint: disable=not-callable
                    func.min(Event.started_at),
                    func.max(Event.started_at),
                ),
                conditions,
            ).group_by(Event.camera_id)
        )
    }
    recent = _recent(session, conditions) if counted else {}
    features: list[dict[str, object]] = []
    unplaced: list[dict[str, object]] = []
    for camera in session.scalars(select(Camera).order_by(Camera.id)):
        count, first, last = counted.get(camera.id, (0, None, None))
        if camera.deleted_at is not None and not count:
            continue
        name = camera.name or camera.id
        if camera.lat is None or camera.lon is None:
            if count:
                unplaced.append({"camera": camera.id, "name": name, "count": count})
            continue
        features.append(
            {
                "type": "Feature",
                "id": camera.id,
                "geometry": {"type": "Point", "coordinates": [camera.lon, camera.lat]},
                "properties": {
                    "camera": camera.id,
                    "name": name,
                    "location": camera.location,
                    "deleted": camera.deleted_at is not None,
                    "count": count,
                    "first_seen": localtime.show(first),
                    "last_seen": localtime.show(last),
                    "sightings": recent.get(camera.id, []),
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "subject": subject,
        "exact": exact,
        "start": span.start.astimezone(localtime.zone()).strftime(INPUT_FORMAT),
        "end": span.end.astimezone(localtime.zone()).strftime(INPUT_FORMAT),
        "zone": localtime.abbreviation(span.end),
        "total": sum(count for count, _, _ in counted.values()),
        "listed": RECENT,
        "features": features,
        "unplaced": unplaced,
    }


def _person_label(person: Identity) -> str:
    """How the dropdown names a person: the label, and the nicknames if any."""
    return f"{person.label} \u201c{person.nicknames}\u201d" if person.nicknames else person.label


def people(session: Session, also: uuid.UUID | None = None) -> list[tuple[str, str]]:
    """The people the dropdown offers, as (id, label): named ones first, by name.

    Only people with a name or a nickname are listed; the faces nobody has
    named would grow the list without end. One of those is still reachable
    by link (``/map?subject=face&identity=<id>``, from the person's page):
    ``also`` adds it. Hidden people are left out: their sightings are not on
    the map.
    """
    known = session.scalars(
        select(Identity).where(
            not_(Identity.hidden),
            or_(
                func.coalesce(Identity.first_name, "") != "",
                func.coalesce(Identity.last_name, "") != "",
                func.coalesce(Identity.nicknames, "") != "",
                Identity.id == also if also is not None else false(),
            ),
        )
    ).all()
    ordered = sorted(known, key=lambda person: (not person.name, person.label.lower()))
    return [(str(person.id), _person_label(person)) for person in ordered]
