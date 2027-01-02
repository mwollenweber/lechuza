# pylint: disable=too-many-lines  # ~1010 lines; move the face assignment queries out when next touched
"""Read queries for the UI: timeline, per-plate, per-camera, hits.

Search is in ``api.search`` and tags are in ``api.tags``.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import get_args

from sqlalchemy import ColumnElement, Select, and_, exists, func, not_, select, tuple_
from sqlalchemy import delete as sa_delete
from sqlalchemy import update as sa_update
from sqlalchemy.orm import Session
from sqlalchemy.sql.selectable import TableValuedAlias

from api import police
from api.audience import Audience, police_person, shown_to
from api.facefilter import face_excluded
from api.models import (
    Agent,
    Camera,
    DeletedCamera,
    EdgeSettings,
    Embedding,
    Event,
    FaceMatch,
    HotlistHit,
    Identity,
    Label,
    PlateRead,
    PlateRule,
    PoliceMatch,
    Priority,
    User,
)
from api.police import labeled_not_police

VERDICTS = ("correct", "wrong", "not_a_plate")
"""Verdicts on a plate read; the timeline header and its accuracy count only these."""

POLICE_VERDICTS = ("police", "not_police")
"""Verdicts on the edge's police vehicle verdict; never counted as plate reads."""

PAGE_SIZE = 25
"""Event cards on one timeline or search page; each card loads two images."""

PAGE_SIZES = (25, 50, 100)
"""The page sizes a signed-in account may choose between."""

TIMELINE_KINDS = ("vehicle", "plate", "person", "police")
"""What a timeline can narrow to; any other ``kind`` lists everything.

``plate`` is every sighting with a license plate read. ``vehicle`` is those and the
police vehicles seen without a plate; the pages no longer link to it, and older links do.
``person`` is the faces, and ``police`` every sighting with a police verdict: vehicles,
officers and their faces."""

POLICE_GROUPS: dict[str, ColumnElement[bool]] = {
    "vehicles": (PoliceMatch.subject == "vehicle")
    & PoliceMatch.reason.not_in(police.PLATE_REASONS),
    "plates": (PoliceMatch.subject == "vehicle") & PoliceMatch.reason.in_(police.PLATE_REASONS),
    "people": PoliceMatch.subject.in_(("person", "face")),
}
"""What the police timeline can narrow to, with the verdicts of each; every verdict is in one.

``vehicles`` is the vehicle sightings judged by what was seen on the vehicle (lettering,
lights, or on sightings from edges older than 2026-12-07 its looks), ``plates`` those judged
by the license plate, and ``people`` the officers and the faces found on them. One car can
have a sighting in each of the first two; see ``police.PLATE_REASONS``."""

MAX_TIMELINE_CAMERAS = 50
"""Most cameras one timeline may be narrowed to."""

TIMELINE_SHOWS = ("all", "unlabeled", "hidden")
"""The timeline views; see ``timeline``."""


@dataclass(frozen=True)
class Summary:
    """Counts for the timeline header."""

    events: int
    labeled: int
    correct: int
    wrong: int
    not_a_plate: int

    @property
    def accuracy(self) -> float | None:
        """Correct over labeled plates, ignoring non-plates; ``None`` before any label."""
        judged = self.correct + self.wrong
        return None if judged == 0 else self.correct / judged


@dataclass(frozen=True)
class PlateSummary:
    """A plate's history on one camera."""

    normalized: str
    texts: list[str]
    sightings: int
    first_seen: datetime
    last_seen: datetime
    last_event_id: uuid.UUID


def cameras(session: Session) -> list[Camera]:
    """All cameras by id, without the deleted ones."""
    return list(
        session.scalars(select(Camera).where(Camera.deleted_at.is_(None)).order_by(Camera.id))
    )


def _camera(session: Session, camera_id: str) -> Camera:
    """One camera that is not deleted.

    Raises:
        ValueError: If the camera does not exist.
    """
    camera = session.get(Camera, camera_id)
    if camera is None or camera.deleted_at is not None:
        msg = "unknown camera"
        raise ValueError(msg)
    return camera


RULE_KINDS = ("ignore", "hotlist", "error")
HIDDEN_KINDS = ("ignore", "error")


def _hidden_plates() -> Select[str]:
    """Subquery of normalized plates that are hidden or marked as errors."""
    return select(PlateRule.normalized).where(PlateRule.kind.in_(HIDDEN_KINDS))


def _frame_reads() -> tuple[TableValuedAlias, ColumnElement[str]]:
    """The plate's per-frame reads as a table, and each read's text normalized in SQL."""
    reads = func.json_array_elements(PlateRead.reads).table_valued("value").alias("r")
    text = reads.c.value.op("->>")("text")
    normalized = func.translate(
        func.regexp_replace(func.upper(text), "[^A-Z0-9]", "", "g"), "OIB", "018"
    )
    return reads, normalized


def _read_is_hidden() -> ColumnElement[bool]:
    """True when any per-frame read on the plate's track matches a hidden plate.

    The best read can differ from a hidden plate by one character while another
    frame on the same track read it exactly; those sightings are hidden too.
    Read text is normalized in SQL the same way ``normalize_plate`` does it.
    """
    reads, normalized = _frame_reads()
    return exists(select(1).select_from(reads).where(normalized.in_(_hidden_plates())))


def _plate_hidden() -> ColumnElement[bool]:
    """True when the plate's best read or any frame read on its track is hidden."""
    return PlateRead.normalized.in_(_hidden_plates()) | _read_is_hidden()


def _face_hidden() -> ColumnElement[bool]:
    """True when the event's face sighting is hidden, or the person it is attached to is."""
    return exists(
        select(1)
        .select_from(FaceMatch)
        .outerjoin(Identity, Identity.id == FaceMatch.identity_id)
        .where(FaceMatch.event_id == Event.id)
        .where(FaceMatch.hidden | Identity.hidden.is_(True))
    )


def _hidden() -> ColumnElement[bool]:
    """True for an event kept off the timelines: a hidden plate or a hidden face."""
    return (PlateRead.normalized.is_not(None) & _plate_hidden()) | _face_hidden()


def events(session: Session, limit: int, *, audience: Audience = Audience.ADMIN) -> list[Event]:
    """The newest events, leaving out hidden plates and faces and faces excluded for quality.

    Anyone but an admin gets only what ``audience`` is shown (``api.audience.shown_to``),
    without the police sightings labeled "not police".
    """
    stmt = select(Event).outerjoin(PlateRead).where(not_(_hidden()), not_(face_excluded()))
    shown = shown_to(audience)
    if shown is not None:
        stmt = stmt.where(shown, not_(labeled_not_police()))
    return list(session.scalars(stmt.order_by(Event.started_at.desc()).limit(limit)).unique())


def _not_a_plate() -> ColumnElement[bool]:
    """True when the event's latest label says the detection is not a plate."""
    latest = (
        select(Label.verdict)
        .where(Label.event_id == Event.id)
        .order_by(Label.id.desc())
        .limit(1)
        .scalar_subquery()
    )
    return func.coalesce(latest, "") == "not_a_plate"


def _unlabeled() -> ColumnElement[bool]:
    """True when the event still needs a verdict: no label, and for a face, nobody attached."""
    labeled = exists(select(1).select_from(Label).where(Label.event_id == Event.id))
    attached = exists(
        select(1)
        .select_from(FaceMatch)
        .where(FaceMatch.event_id == Event.id, FaceMatch.identity_id.is_not(None))
    )
    return not_(labeled) & ((Event.kind != "person") | not_(attached))


def newest_first(
    session: Session, stmt: Select[Event], before: Event | None, limit: int
) -> list[Event]:
    """Run an event query as one page, newest first, starting just after ``before``.

    Pages are cut by position in the (started_at, id) order rather than by
    offset, so a deep page costs the same as the first and new sightings
    arriving do not shift the page being read.
    """
    if before is not None:
        stmt = stmt.where(tuple_(Event.started_at, Event.id) < tuple_(before.started_at, before.id))
    stmt = stmt.order_by(Event.started_at.desc(), Event.id.desc()).limit(limit)
    return list(session.scalars(stmt).unique())


def timeline(  # pylint: disable=too-many-arguments
    session: Session,
    *,
    camera_id: str | None = None,
    kind: str | None = None,
    show: str = "all",
    before: Event | None = None,
    limit: int = PAGE_SIZE,
    audience: Audience = Audience.ADMIN,
    who: str | None = None,
    camera_ids: Sequence[str] = (),
) -> list[Event]:
    """One page of a timeline view, newest first: ``all``, ``unlabeled`` or ``hidden``.

    ``audience`` is who the page is for. Anyone but an admin gets only the
    sightings they are shown (``api.audience.shown_to``): a visitor the police
    at work, an account every police sighting and the hot list hits.

    ``who`` narrows the police view to one of ``POLICE_GROUPS``, and
    ``camera_ids`` narrows any view to those cameras; an empty one is every camera.

    ``all`` is every sighting, verified or not, except hidden plates and faces,
    plates marked as errors, and detections labeled "not a plate"; ``hidden``
    lists exactly those. ``unlabeled`` narrows ``all`` to what still needs a
    verdict. Faces excluded for quality are in none of them; ``api.facefilter``
    lists those. ``before`` is the last event of the previous page. Police
    sightings labeled "not police" are in an admin's views only.

    The police view lists every sighting with a police verdict and, for a
    signed-in account, the faces of people tagged ``police`` whatever they
    wore (``police.tagged_person``); those are among its ``people``.
    """
    shown = shown_to(audience)
    stmt = select(Event).outerjoin(PlateRead)
    if camera_id:
        stmt = stmt.where(Event.camera_id == camera_id)
    if camera_ids:
        stmt = stmt.where(Event.camera_id.in_(camera_ids))
    if kind == "police":
        judged = select(1).select_from(PoliceMatch).where(PoliceMatch.event_id == Event.id)
        if who in POLICE_GROUPS:
            judged = judged.where(POLICE_GROUPS[who])
        listed: ColumnElement[bool] = exists(judged)
        if audience is not Audience.VISITOR and who in (None, "people"):
            listed = listed | police.tagged_person()
        stmt = stmt.where(listed)
    elif kind == "plate":
        stmt = stmt.where(PlateRead.event_id.is_not(None))
    elif kind in TIMELINE_KINDS:
        stmt = stmt.where(Event.kind == kind)
    if shown is not None:
        # On the police view a face labeled "not police" is a false positive like any
        # other; elsewhere it is still a face sighting.
        stmt = stmt.where(shown, not_(labeled_not_police(faces=kind == "police")))
        if kind == "police":
            # A face is listed as police for visitors only once an admin confirmed it.
            stmt = stmt.where(not_(police.unconfirmed_face()))
    if show == "hidden":
        stmt = stmt.where(_hidden() | _not_a_plate())
    else:
        stmt = stmt.where(not_(_hidden()), not_(_not_a_plate()), not_(face_excluded()))
        if show == "unlabeled":
            stmt = stmt.where(_unlabeled())
    return newest_first(session, stmt, before, limit)


def event_hidden(session: Session, event_id: uuid.UUID) -> bool:
    """True when an event is kept off the timelines: a hidden plate or face, or an excluded face.

    Signed-out visitors get a 404 for such an event and its pictures, even by direct link.
    """
    stmt = (
        select(Event.id)
        .outerjoin(PlateRead)
        .where(Event.id == event_id, _hidden() | face_excluded())
    )
    return session.execute(stmt).first() is not None


def event_shown(session: Session, event_id: uuid.UUID, audience: Audience) -> bool:
    """True when ``audience`` may open a sighting and its pictures.

    An admin may open any. An account may open what it is shown
    (``api.audience.shown_to``), hidden or not, as before. A visitor may
    open only the police sightings they are shown, and none that is hidden
    or excluded (``event_hidden``). Everyone else's is a 404, by direct
    link too.
    """
    shown = shown_to(audience)
    if shown is None:
        return True
    if audience is Audience.VISITOR and event_hidden(session, event_id):
        return False
    return session.execute(select(Event.id).where(Event.id == event_id, shown)).first() is not None


def sightings(
    session: Session, normalized: str, *, audience: Audience = Audience.ADMIN
) -> list[Event]:
    """Every event where a plate (normalized) was read, newest first.

    Narrowed to what ``audience`` is shown; a visitor gets none that is hidden.
    """
    stmt = (
        select(Event)
        .join(PlateRead)
        .where(PlateRead.normalized == normalized)
        .order_by(Event.started_at.desc())
    )
    shown = shown_to(audience)
    if shown is not None:
        stmt = stmt.where(shown)
    if audience is Audience.VISITOR:
        stmt = stmt.where(not_(_hidden()))
    return list(session.scalars(stmt).unique())


def plates_for_camera(
    session: Session, camera_id: str, *, audience: Audience = Audience.ADMIN
) -> list[PlateSummary]:
    """Every plate a camera has seen, most recent first.

    Counted over the sightings ``audience`` is shown, so anyone but an admin
    gets the police plates (and an account the hot list plates) and nothing
    of any other.
    """
    shown = shown_to(audience)
    seen = [Event.camera_id == camera_id, not_(_plate_hidden())]
    if shown is not None:
        seen.append(shown)
    rows = session.execute(
        select(
            PlateRead.normalized,
            func.count().label("n"),
            func.min(Event.started_at),
            func.max(Event.started_at),
            func.array_agg(func.distinct(PlateRead.text)),
        )
        .join(Event, Event.id == PlateRead.event_id)
        .where(*seen)
        .group_by(PlateRead.normalized)
        .order_by(func.max(Event.started_at).desc())
    ).all()
    out: list[PlateSummary] = []
    for normalized, count, first, last, texts in rows:
        latest = session.execute(
            select(Event.id)
            .join(PlateRead)
            .where(*seen, PlateRead.normalized == normalized)
            .order_by(Event.started_at.desc())
            .limit(1)
        ).scalar_one()
        out.append(
            PlateSummary(
                normalized=normalized,
                texts=sorted(texts),
                sightings=int(count),
                first_seen=first,
                last_seen=last,
                last_event_id=latest,
            )
        )
    return out


def hits(session: Session, limit: int = 200) -> list[HotlistHit]:
    """Hot list matches, newest first."""
    stmt = select(HotlistHit).order_by(HotlistHit.id.desc()).limit(limit)
    return list(session.scalars(stmt))


def face_hits(session: Session, limit: int = 200) -> list[Event]:
    """Sightings of the people on a face hot list (``Identity.hotlist``), newest first.

    A hit is a face sighting attached to such a person, whether the worker
    matched it or an admin attached it by hand, so taking someone off the
    list takes their sightings off this one. For admins only.
    """
    stmt = (
        select(Event)
        .join(FaceMatch, FaceMatch.event_id == Event.id)
        .join(Identity, Identity.id == FaceMatch.identity_id)
        .where(Identity.hotlist != "")
        .order_by(Event.started_at.desc(), Event.id.desc())
        .limit(limit)
    )
    return list(session.scalars(stmt).unique())


def summarize(rows: list[Event], right: str = "correct", wrong: str = "wrong") -> Summary:
    """Counts over a set of events using each event's latest label; ``right`` counts as correct."""
    labels = [e.label.verdict for e in rows if e.label is not None]
    return Summary(
        events=len(rows),
        labeled=len(labels),
        correct=labels.count(right),
        wrong=labels.count(wrong),
        not_a_plate=labels.count("not_a_plate"),
    )


def add_label(session: Session, event_id: uuid.UUID, verdict: str, true_text: str) -> Label:
    """Record a verdict; the newest label per event wins.

    A sighting the edge judged police (a vehicle, an officer or an officer's
    face) and that has no plate takes only the police verdicts; any other
    takes only the plate verdicts, so a police label never counts as a
    plate read.

    Raises:
        ValueError: On an unknown verdict or event, or a verdict of the other kind.
    """
    if verdict not in VERDICTS + POLICE_VERDICTS:
        msg = "unknown verdict"
        raise ValueError(msg)
    # Locked before the label is numbered, so the hourly recheck cannot put a newer one on top.
    event = session.get(Event, event_id) if police.lock_sighting(session, event_id) else None
    if event is None:
        msg = "unknown event"
        raise ValueError(msg)
    police_only = event.police is not None and event.plate is None
    if (verdict in POLICE_VERDICTS) != police_only:
        msg = "police verdicts are for police sightings only"
        if police_only:
            msg = "a police sighting takes only police verdicts"
        raise ValueError(msg)
    # Only a wrong read has a true plate; Correct and Not a plate submit the editor's text too.
    true_text = true_text.strip().upper()[:16] if verdict == "wrong" else ""
    label = Label(event_id=event_id, verdict=verdict, true_text=true_text)
    session.add(label)
    if police_only:
        police.relabeled(session, event, verdict)
    return label


def agents(session: Session) -> list[Agent]:
    """All agents by id."""
    return list(session.scalars(select(Agent).order_by(Agent.id)))


def edge_settings(session: Session) -> dict[str, object]:
    """The settings document every edge worker runs on; empty until one is saved."""
    row = session.get(EdgeSettings, 1)
    return dict(row.settings or {}) if row is not None else {}


def set_edge_settings(session: Session, document: dict[str, object]) -> None:
    """Replace the settings document; the workers restart on it at their next heartbeat."""
    row = session.get(EdgeSettings, 1)
    if row is None:
        row = EdgeSettings(id=1)
        session.add(row)
    row.settings = document
    row.updated_at = datetime.now(tz=UTC)


def live_agents(session: Session, now: datetime, live_s: float) -> set[str]:
    """Ids of the workers heard from within ``live_s`` seconds."""
    since = now - timedelta(seconds=live_s)
    return set(session.scalars(select(Agent.id).where(Agent.last_seen_at >= since)))


def cameras_for(session: Session, agent_id: str, *, now: datetime, live_s: float) -> list[Camera]:
    """The cameras one worker is to run now, sharing out those any worker may run.

    A camera with an ``agent_id`` is that worker's alone. The rest, while
    enabled, are divided among the workers heard from lately: each takes
    cameras nobody running has, up to an even share, and gives back what it
    holds above that share, which the others then take. So a worker that is
    added takes load at the others' next poll, and the cameras of one that
    is removed or stops are taken over once it has been silent ``live_s``
    seconds. A camera is never given to two running workers: the rows are
    locked while they are shared out.

    Returns:
        The worker's cameras by id: its own, enabled or not, and its share.
    """
    rows = list(
        session.scalars(
            select(Camera)
            .where((Camera.agent_id == agent_id) | (Camera.agent_id.is_(None)))
            .where(Camera.deleted_at.is_(None))
            .order_by(Camera.id)
            .with_for_update(key_share=True)
        )
    )
    live = live_agents(session, now, live_s) | {agent_id}
    pool = [row for row in rows if row.agent_id is None and row.enabled]
    share = -(-len(pool) // len(live))
    mine = [row for row in pool if row.runner_id == agent_id]
    for row in mine[share:]:
        row.runner_id = None
    mine = mine[:share]
    for row in pool:
        if len(mine) >= share:
            break
        if row.runner_id is None or row.runner_id not in live:
            row.runner_id = agent_id
            mine.append(row)
    for row in rows:
        if row.runner_id == agent_id and row not in mine:
            # Its own now, or switched off: no longer one of its share.
            row.runner_id = None
    held = {row.id for row in mine}
    return [row for row in rows if row.agent_id == agent_id or row.id in held]


def set_camera_enabled(session: Session, camera_id: str, enabled: bool) -> Camera:
    """Flip a camera's enabled flag.

    Raises:
        ValueError: If the camera does not exist.
    """
    camera = _camera(session, camera_id)
    camera.enabled = enabled
    camera.updated_at = datetime.now(tz=UTC)
    return camera


def delete_camera(session: Session, camera_id: str) -> None:
    """Delete a camera: its configuration goes and it is no longer listed.

    Its sightings and their images stay until they expire, so the row stays
    too, marked deleted, with the name and location they were seen at. The id
    is remembered as deleted, so neither a heartbeat nor a late sighting from
    the edge registers the camera again.

    Raises:
        ValueError: If the camera does not exist.
    """
    # Locked first: a sighting being stored either commits before this and is
    # kept, or waits and is dropped once the camera is deleted.
    camera = session.scalar(
        select(Camera).where(Camera.id == camera_id, Camera.deleted_at.is_(None)).with_for_update()
    )
    if camera is None:
        msg = "unknown camera"
        raise ValueError(msg)
    session.merge(DeletedCamera(id=camera_id, agent_id=camera.agent_id))
    camera.deleted_at = datetime.now(tz=UTC)
    camera.enabled = False
    camera.agent_id = None
    camera.host = ""
    camera.credentials_env = ""
    camera.sub_url_env = ""
    camera.main_url_env = ""
    camera.device_id = ""
    camera.video_id = ""
    camera.address = ""
    camera.owner_id = None
    camera.settings = {}
    camera.face_cluster_unknowns = False
    camera.details_from_ui = False
    camera.last_seen_at = None


def restore_camera(camera: Camera) -> Camera:
    """Make a deleted camera's row a camera from an edge config file again."""
    camera.deleted_at = None
    camera.source = "edge"
    camera.enabled = True
    return camera


def deleted_cameras(
    session: Session, agent_id: str, camera_ids: list[str] | None = None
) -> list[str]:
    """Ids of deleted cameras one agent may not run or register again, in order.

    Args:
        session: Database session.
        agent_id: The calling agent; entries of other agents do not bind it.
        camera_ids: Only look among these ids; all of them if omitted.
    """
    query = (
        select(DeletedCamera.id)
        .where((DeletedCamera.agent_id == agent_id) | (DeletedCamera.agent_id.is_(None)))
        .order_by(DeletedCamera.id)
    )
    if camera_ids is not None:
        query = query.where(DeletedCamera.id.in_(camera_ids))
    return list(session.scalars(query))


def _check_owner(session: Session, fields: Mapping[str, object]) -> None:
    """Refuse a camera form whose owner is not an account.

    Raises:
        ValueError: If ``fields`` names an owner that does not exist.
    """
    owner_id = fields.get("owner_id")
    if owner_id is not None and session.get(User, owner_id) is None:
        msg = "owner_id: no such account"
        raise ValueError(msg)


def free_camera_id(session: Session, base: str) -> str:
    """``base``, or ``base-2``, ``base-3``…: the first id no camera has ever had.

    An id made from a name must not bring back a deleted camera's row and
    the sightings it made, as onboarding a typed id does on purpose.
    """
    taken = set(
        session.scalars(select(Camera.id).where(Camera.id.startswith(base, autoescape=True)))
    ) | set(
        session.scalars(
            select(DeletedCamera.id).where(DeletedCamera.id.startswith(base, autoescape=True))
        )
    )
    candidate, n = base, 1
    while candidate in taken:
        n += 1
        suffix = f"-{n}"
        candidate = base[: 63 - len(suffix)].rstrip("-") + suffix
    return candidate


def create_camera(session: Session, fields: dict[str, object]) -> Camera:
    """Onboard a camera from the form.

    Args:
        session: Database session.
        fields: Validated form fields; secrets are variable names only.

    Returns:
        The new row.

    Raises:
        ValueError: If the id is taken, or the owner is not an account.
    """
    _check_owner(session, fields)
    camera_id = str(fields["id"])
    camera = session.get(Camera, camera_id)
    if camera is not None and camera.deleted_at is None:
        msg = f"camera id {camera_id} already exists"
        raise ValueError(msg)
    # Onboarding the id again is how a deleted camera comes back.
    session.execute(sa_delete(DeletedCamera).where(DeletedCamera.id == camera_id))
    if camera is None:
        camera = Camera(id=camera_id)
        session.add(camera)
    camera.deleted_at = None
    camera.source = "ui"
    camera.enabled = True
    for key, value in fields.items():
        if key != "id":
            setattr(camera, key, value)
    return camera


def rules_for(session: Session, normalized: str) -> list[PlateRule]:
    """Rules that apply to one plate."""
    return list(
        session.scalars(
            select(PlateRule).where(PlateRule.normalized == normalized).order_by(PlateRule.id)
        )
    )


def all_rules(session: Session) -> list[PlateRule]:
    """Every rule, newest first."""
    return list(session.scalars(select(PlateRule).order_by(PlateRule.id.desc())))


def add_rule(
    session: Session,
    normalized: str,
    kind: str,
    *,
    plate: str = "",
    hotlist: str = "",
    note: str = "",
    true_text: str = "",
) -> PlateRule:
    """Record a rule for a plate and apply its side effects.

    ``error`` also labels every current sighting of the plate as ``wrong``
    (with ``true_text`` if given) so the accuracy figure reflects it.

    Raises:
        ValueError: On a bad kind, a hot list rule without a name, or a duplicate.
    """
    if kind not in RULE_KINDS:
        msg = "unknown rule kind"
        raise ValueError(msg)
    hotlist = hotlist.strip()[:64] if kind == "hotlist" else ""
    if kind == "hotlist" and not hotlist:
        msg = "a hot list name is required"
        raise ValueError(msg)
    existing = session.scalar(
        select(PlateRule).where(
            PlateRule.kind == kind, PlateRule.normalized == normalized, PlateRule.hotlist == hotlist
        )
    )
    if existing is not None:
        msg = "that rule already exists"
        raise ValueError(msg)
    rule = PlateRule(
        kind=kind,
        normalized=normalized,
        plate=plate[:32] or normalized,
        hotlist=hotlist,
        note=note.strip()[:256],
    )
    session.add(rule)
    if kind == "error":
        for event in sightings(session, normalized):
            session.add(
                Label(event_id=event.id, verdict="wrong", true_text=true_text.strip().upper()[:16])
            )
    return rule


def remove_rule(session: Session, rule_id: int) -> None:
    """Delete a rule.

    Raises:
        ValueError: If it does not exist.
    """
    rule = session.get(PlateRule, rule_id)
    if rule is None:
        msg = "unknown rule"
        raise ValueError(msg)
    session.delete(rule)


def plate_lists(session: Session) -> tuple[list[tuple[str, list[str], str]], list[str]]:
    """Hot lists and ignore entries for the edge, assembled from the rules."""
    hotlists: dict[str, tuple[list[str], list[str]]] = {}
    ignore: list[str] = []
    for rule in session.scalars(select(PlateRule).order_by(PlateRule.id)):
        if rule.kind == "hotlist":
            plates, notes = hotlists.setdefault(rule.hotlist, ([], []))
            plates.append(rule.plate or rule.normalized)
            if rule.note:
                notes.append(rule.note)
        elif rule.kind in HIDDEN_KINDS:
            ignore.append(rule.plate or rule.normalized)
    return [(name, plates, "; ".join(notes)) for name, (plates, notes) in hotlists.items()], ignore


def import_camera(session: Session, fields: dict[str, object]) -> Camera:
    """Make a camera from an edge config file one that is kept here, or add it.

    The row's name, place, address and owner are kept where the entry gives
    none, and a deleted camera stays deleted until it is onboarded again.
    What an admin set here for a camera still run from its file goes ahead
    of the file, as it did while the file ran it: a name and place saved on
    its page (``details_from_ui``), and its priority.

    Raises:
        ValueError: If the camera was deleted here.
    """
    camera_id = str(fields["id"])
    camera = session.get(Camera, camera_id)
    if camera is not None and camera.deleted_at is not None:
        msg = f"{camera_id}: deleted here; onboard it again instead"
        raise ValueError(msg)
    if camera is None:
        camera = Camera(id=camera_id, enabled=True)
        session.add(camera)
    kept = ("name", "location", "lat", "lon")
    from_file = camera.source != "ui"
    priority = dict(camera.settings or {}).get("priority") if from_file else None
    for key, value in fields.items():
        if key == "id" or (key in kept and value in (None, "") and getattr(camera, key)):
            continue
        if key in kept and from_file and camera.details_from_ui:
            continue
        setattr(camera, key, value)
    if priority is not None:
        camera.settings = {**dict(camera.settings or {}), "priority": priority}
    camera.source = "ui"
    camera.runner_id = None
    camera.updated_at = datetime.now(tz=UTC)
    return camera


def update_camera(session: Session, camera_id: str, fields: dict[str, object]) -> Camera:
    """Edit a camera onboarded in the UI.

    Raises:
        ValueError: If the camera does not exist or came from an edge config file.
    """
    camera = _camera(session, camera_id)
    if camera.source != "ui":
        msg = "this camera is defined in its edge config file; edit it there"
        raise ValueError(msg)
    _check_owner(session, fields)
    detection = _detection(camera)
    _check_detection(
        enabled=detection.get("enabled", True) is not False,
        stream=str(detection.get("stream", "sub")),
        face=bool(fields.get("analytics_face", camera.analytics_face)),
        main_stream=str(fields.get("main_stream", camera.main_stream)),
        adapter=str(fields.get("adapter", camera.adapter) or "dahua"),
    )
    for key, value in fields.items():
        if key != "id":
            setattr(camera, key, value)
    camera.updated_at = datetime.now(tz=UTC)
    return camera


def _detection(camera: Camera) -> dict[str, object]:
    """The ``detection`` entry of a camera's extra edge settings; empty if it has none."""
    detection = dict(camera.settings or {}).get("detection")
    return dict(detection) if isinstance(detection, dict) else {}


SINGLE_STREAM_ADAPTERS = frozenset({"nest", "ring", "earthcam", "youtube"})
"""Adapters whose cameras have one stream, read for main and sub alike (``CameraRunner.reader``)."""


def _check_detection(
    *, enabled: bool, stream: str, face: bool, main_stream: str, adapter: str
) -> None:
    """Refuse detection settings the edge would refuse, or could not run.

    Face recognition with detection off: the edge refuses the camera
    (``_CameraBase`` in ``edge/config.py``) and keeps it on its last good
    settings, so the save would change nothing there and say nothing.

    Detection on the main stream while the main stream opens only on
    demand: the edge takes the camera, but its detector has frames only while
    something else holds the main stream open (``CameraRunner.reader``), so
    detection would mostly not run. A camera with a single stream reads it
    for main and sub alike, so this does not apply to it.

    Raises:
        ValueError: Naming what to change first.
    """
    if face and not enabled:
        msg = (
            "detection: face recognition needs detection (faces are found in "
            "person boxes); turn one on or the other off"
        )
        raise ValueError(msg)
    if (
        enabled
        and stream == "main"
        and main_stream != "always"
        and adapter not in SINGLE_STREAM_ADAPTERS
    ):
        msg = "detection: its stream is main, so the main stream must be always open"
        raise ValueError(msg)


def update_camera_settings(
    session: Session,
    camera_id: str,
    zones: dict[str, object],
    detection: dict[str, object],
    priority: str = "medium",
) -> Camera:
    """Set the priority, zones and detection settings of a camera onboarded in the UI.

    The camera's other extra settings are kept, as are the keys of its
    ``detection`` entry that ``detection`` does not name.

    Args:
        session: The request's session.
        camera_id: The camera.
        zones: The edge config's ``zones`` entry; empty removes it.
        detection: Keys of the edge config's ``detection`` entry to set.
        priority: Whose inference goes first on the edge (``api.models.Priority``).

    Returns:
        The camera, changed.

    Raises:
        ValueError: If the camera does not exist, came from an edge config
            file, or the edge would refuse or could not run these settings.
    """
    camera = session.scalar(
        select(Camera).where(Camera.id == camera_id, Camera.deleted_at.is_(None)).with_for_update()
    )
    if camera is None:
        msg = "unknown camera"
        raise ValueError(msg)
    if camera.source != "ui":
        msg = "this camera is defined in its edge config file; edit it there"
        raise ValueError(msg)
    merged = {**_detection(camera), **detection}
    _check_detection(
        enabled=merged.get("enabled", True) is not False,
        stream=str(merged.get("stream", "sub")),
        face=camera.analytics_face,
        main_stream=camera.main_stream,
        adapter=camera.adapter or "dahua",
    )
    # A new mapping: a JSON column does not see a change made in place.
    stored = dict(camera.settings or {})
    settings = {k: v for k, v in stored.items() if k not in ("zones", "priority")}
    if priority != "medium":
        # The default is left out: an edge older than the setting refuses a camera that has it.
        settings["priority"] = priority
    if zones:
        settings["zones"] = zones
    settings["detection"] = merged
    camera.settings = settings
    camera.updated_at = datetime.now(tz=UTC)
    return camera


ANALYSIS_SECTIONS = ("alpr", "face", "police", "detection")
"""The parts of a camera's edge config entry kept in ``settings`` as the edge reads them."""
DETECTION_FORM = frozenset(
    {"enabled", "stream", "every_nth_frame", "min_confidence", "presence_s", "parked_after_s"}
)
"""The ``detection`` keys the settings form has fields for; the rest are typed as JSON."""
MAX_ANALYSIS = 16 * 1024


def camera_analysis(settings: dict[str, object] | None) -> dict[str, object]:
    """A camera's analysis settings that no form field holds, as the page shows them."""
    stored = dict(settings or {})
    shown: dict[str, object] = {}
    for section in ANALYSIS_SECTIONS:
        value = stored.get(section)
        if not isinstance(value, dict):
            continue
        if section == "detection":
            value = {k: v for k, v in value.items() if k not in DETECTION_FORM}
        if value:
            shown[section] = value
    return shown


def update_camera_analysis(session: Session, camera_id: str, document: object) -> Camera:
    """Set the plate, face, police and detector settings of a camera onboarded in the UI.

    ``document`` holds any of ``alpr``, ``face``, ``police`` and ``detection``,
    as an entry of the edge config file does. It replaces what was kept of
    them, except the ``detection`` keys the settings form holds. The edge
    checks every value: a camera whose settings it refuses keeps running on
    its last good ones, and the worker's log says why.

    Raises:
        ValueError: If the camera does not exist, came from an edge config
            file, or the document is not of that shape.
    """
    camera = session.scalar(
        select(Camera).where(Camera.id == camera_id, Camera.deleted_at.is_(None)).with_for_update()
    )
    if camera is None:
        msg = "unknown camera"
        raise ValueError(msg)
    if camera.source != "ui":
        msg = "this camera is defined in its edge config file; edit it there"
        raise ValueError(msg)
    if not isinstance(document, dict):
        msg = "analysis: a JSON object with any of " + ", ".join(ANALYSIS_SECTIONS)
        raise ValueError(msg)
    unknown = sorted(set(document) - set(ANALYSIS_SECTIONS))
    if unknown:
        msg = f"analysis: {', '.join(map(str, unknown))} cannot be set here"
        raise ValueError(msg)
    for section, value in document.items():
        if not isinstance(value, dict):
            msg = f"analysis: {section} is an object of settings"
            raise ValueError(msg)
    on_form = sorted(set(document.get("detection") or {}) & DETECTION_FORM)
    if on_form:
        msg = f"analysis: detection.{on_form[0]} is set on the form above"
        raise ValueError(msg)
    try:
        # NaN and Infinity, which Python reads and the database refuses.
        size = len(json.dumps(document, allow_nan=False))
    except ValueError as exc:
        msg = "analysis: every number must be a finite one"
        raise ValueError(msg) from exc
    if size > MAX_ANALYSIS:
        msg = "analysis: too long"
        raise ValueError(msg)
    # A new mapping: a JSON column does not see a change made in place.
    settings = {
        k: v for k, v in dict(camera.settings or {}).items() if k not in ("alpr", "face", "police")
    }
    detection = {k: v for k, v in _detection(camera).items() if k in DETECTION_FORM}
    detection.update(document.get("detection") or {})
    if detection:
        settings["detection"] = detection
    else:
        settings.pop("detection", None)
    settings.update({k: v for k, v in document.items() if k != "detection" and v})
    camera.settings = settings
    camera.updated_at = datetime.now(tz=UTC)
    return camera


def update_camera_priority(session: Session, camera_id: str, priority: str) -> Camera:
    """Set the priority of a camera from an edge config file, ahead of the file's.

    It is kept in the camera's ``settings`` and reaches its worker with the
    registry (``Camera.edge_config``); the worker takes nothing else of such a
    camera from there. ``medium`` is kept too, unlike for a camera onboarded
    in the UI: it has to go ahead of a file that says otherwise, and a worker
    too old to know the setting does not read the row at all.

    Args:
        session: The request's session.
        camera_id: The camera.
        priority: One of ``api.models.Priority``; empty goes back to the file's.

    Returns:
        The camera, changed.

    Raises:
        ValueError: If the camera does not exist, was onboarded in the UI, or
            ``priority`` is not one.
    """
    camera = session.scalar(
        select(Camera).where(Camera.id == camera_id, Camera.deleted_at.is_(None)).with_for_update()
    )
    if camera is None:
        msg = "unknown camera"
        raise ValueError(msg)
    if camera.source == "ui":
        msg = "this camera was onboarded here; its priority is saved with its zones and detection"
        raise ValueError(msg)
    if priority and priority not in get_args(Priority):
        msg = f"priority: {priority!r} is not one of {', '.join(get_args(Priority))}"
        raise ValueError(msg)
    # A new mapping: a JSON column does not see a change made in place.
    settings = {k: v for k, v in dict(camera.settings or {}).items() if k != "priority"}
    if priority:
        settings["priority"] = priority
    camera.settings = settings
    camera.updated_at = datetime.now(tz=UTC)
    return camera


def update_camera_details(session: Session, camera_id: str, fields: dict[str, object]) -> Camera:
    """Edit the name, location, address and owner of a camera from an edge config file.

    Heartbeats stop overwriting the name and location from then on; they
    never carry an address or an owner.

    Raises:
        ValueError: If the camera does not exist, or the owner is not an account.
    """
    camera = _camera(session, camera_id)
    _check_owner(session, fields)
    for key in ("name", "location", "address", "lat", "lon", "owner_id"):
        setattr(camera, key, fields.get(key))
    camera.details_from_ui = True
    return camera


@dataclass(frozen=True)
class IdentitySummary:
    """An identity with its sighting counts for the list page."""

    identity: Identity
    sightings: int
    last_seen: datetime | None
    sample_event_id: uuid.UUID | None


def _sightings_of_people(audience: Audience) -> list[ColumnElement[bool]]:
    """What a face sighting must meet to count among a person's for ``audience``.

    Conditions on ``Event`` and ``FaceMatch``: the sighting is one the
    audience is shown, and for a visitor it is not hidden.
    """
    shown = shown_to(audience)
    conditions = [] if shown is None else [shown]
    if audience is Audience.VISITOR:
        conditions.append(not_(FaceMatch.hidden))
    return conditions


def identities(session: Session, *, audience: Audience = Audience.ADMIN) -> list[IdentitySummary]:
    """The identities, most recently seen first; enrolled ones without sightings last.

    An admin gets everyone. Anyone else gets only the people tagged ``police``
    (``api.audience.police_person``), counted over the sightings they are
    shown, and a visitor none who is hidden.
    """
    counted = _sightings_of_people(audience)
    stmt = (
        select(
            Identity,
            func.count(Event.id),
            func.max(Event.started_at),
        )
        .outerjoin(FaceMatch, FaceMatch.identity_id == Identity.id)
        .outerjoin(Event, and_(Event.id == FaceMatch.event_id, *counted))
        .group_by(Identity.id)
        .order_by(func.max(Event.started_at).desc().nulls_last(), Identity.created_at.desc())
    )
    if audience is not Audience.ADMIN:
        stmt = stmt.where(police_person())
    if audience is Audience.VISITOR:
        stmt = stmt.where(Identity.hidden.is_(False))
    rows = session.execute(stmt).all()
    out: list[IdentitySummary] = []
    for identity, count, last in rows:
        sample = session.execute(
            select(Event.id)
            .join(FaceMatch, FaceMatch.event_id == Event.id)
            .where(FaceMatch.identity_id == identity.id, *counted)
            .order_by(Event.started_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        out.append(
            IdentitySummary(
                identity=identity,
                sightings=int(count),
                last_seen=last,
                sample_event_id=sample,
            )
        )
    return out


def identity_shown(session: Session, identity: Identity, audience: Audience) -> bool:
    """True when ``audience`` may open a person's page.

    An admin may open anyone's. Anyone else may open only the page of a
    person tagged ``police``, and a visitor not that of a hidden one.
    """
    if audience is Audience.ADMIN:
        return True
    if audience is Audience.VISITOR and identity.hidden:
        return False
    tagged = select(Identity.id).where(Identity.id == identity.id, police_person())
    return session.scalar(tagged) is not None


def identity_sightings(
    session: Session, identity_id: uuid.UUID, *, audience: Audience = Audience.ADMIN
) -> list[Event]:
    """The events matched to an identity that ``audience`` is shown, newest first."""
    stmt = (
        select(Event)
        .join(FaceMatch, FaceMatch.event_id == Event.id)
        .where(FaceMatch.identity_id == identity_id, *_sightings_of_people(audience))
        .order_by(Event.started_at.desc())
    )
    return list(session.scalars(stmt).unique())


def unknown_faces(session: Session, limit: int = 200) -> list[Event]:
    """Person events whose face matched nobody (or is still pending), and is not excluded."""
    stmt = (
        select(Event)
        .join(FaceMatch, FaceMatch.event_id == Event.id)
        .where(
            FaceMatch.identity_id.is_(None),
            not_(FaceMatch.hidden),
            FaceMatch.quality_reason.is_(None),
        )
        .order_by(Event.started_at.desc())
        .limit(limit)
    )
    return list(session.scalars(stmt).unique())


@dataclass(frozen=True)
class GalleryRow:
    """One line of the identities page: a known identity, or a face nobody claims yet.

    A face that matched nobody is shown as an unknown identity of its own
    (one sighting) until it is attached to someone or deleted.
    """

    summary: IdentitySummary | None = None
    face: Event | None = None

    @property
    def last_seen(self) -> datetime | None:
        """Time of the latest sighting, or None if never seen."""
        if self.face is not None:
            return self.face.started_at
        return self.summary.last_seen if self.summary is not None else None


def gallery(
    session: Session, unknown_limit: int = 200, *, audience: Audience = Audience.ADMIN
) -> list[GalleryRow]:
    """Identities and unclaimed faces in one list, most recently seen first.

    The faces nobody claims are an admin's alone; see ``identities`` for
    the people anyone else is listed.
    """
    rows = [GalleryRow(summary=s) for s in identities(session, audience=audience)]
    if audience is Audience.ADMIN:
        rows += [GalleryRow(face=e) for e in unknown_faces(session, limit=unknown_limit)]
    seen = sorted(
        (r for r in rows if r.last_seen), key=lambda r: r.last_seen or datetime.min, reverse=True
    )
    return seen + [r for r in rows if not r.last_seen]


IDENTITY_FIELDS = (
    "first_name",
    "last_name",
    "nicknames",
    "job",
    "phone",
    "email",
    "notes",
    "consent_note",
    "hotlist",
)
_LIMITS = {
    "first_name": 64,
    "last_name": 64,
    "nicknames": 256,
    "job": 128,
    "phone": 32,
    "email": 128,
    "consent_note": 256,
    "hotlist": 64,
}


def _clean(fields: dict[str, str]) -> dict[str, str]:
    return {k: fields.get(k, "").strip()[: _LIMITS.get(k, 10_000)] for k in IDENTITY_FIELDS}


def split_name(full: str) -> tuple[str, str]:
    """``"Pat Q Smith"`` becomes ``("Pat", "Q Smith")``."""
    first, _, last = full.strip().partition(" ")
    return first, last.strip()


def create_identity(session: Session, **fields: str) -> Identity:
    """Create an enrolled identity (embeddings arrive from uploaded photos)."""
    identity = Identity(id=uuid.uuid7(), kind="enrolled", **_clean(fields))
    session.add(identity)
    return identity


def update_identity(session: Session, identity_id: uuid.UUID, **fields: str) -> Identity:
    """Edit the profile. Naming an auto identity keeps it from expiring.

    Raises:
        ValueError: If the identity does not exist.
    """
    identity = session.get(Identity, identity_id)
    if identity is None:
        msg = "unknown identity"
        raise ValueError(msg)
    for key, value in _clean(fields).items():
        if key in fields:
            setattr(identity, key, value)
    if identity.name and identity.kind == "auto":
        identity.expires_at = None
        for emb in identity.embeddings:
            emb.expires_at = None
    return identity


def delete_identity(session: Session, identity_id: uuid.UUID) -> int:
    """Delete an identity and its embeddings; past matches lose their link (F7).

    Raises:
        ValueError: If the identity does not exist.
    """
    identity = session.get(Identity, identity_id)
    if identity is None:
        msg = "unknown identity"
        raise ValueError(msg)
    unlinked = session.execute(
        select(func.count()).select_from(FaceMatch).where(FaceMatch.identity_id == identity_id)
    ).scalar_one()
    session.execute(
        sa_update(FaceMatch)
        .where(FaceMatch.identity_id == identity_id)
        .values(identity_id=None, status="unlinked")
    )
    session.delete(identity)
    return int(unlinked)


def assign_face(session: Session, event_id: uuid.UUID, identity_id: uuid.UUID | None) -> FaceMatch:
    """Move a sighting to another identity (or to unknown) by hand.

    A face excluded as a child's is not attached: saying who it is does not
    say the age check was wrong, and the next rescreen
    (``facefilter.rescreen_faces``) would take it out again without a word.
    An admin who judges it an adult's puts it back first
    (``facefilter.include_face``), which sets ``FaceMatch.age_override``.

    Raises:
        ValueError: If the event has no face record, the identity is unknown,
            or the face is excluded as a child's.
    """
    match = session.get(FaceMatch, event_id)
    if match is None:
        msg = "no face on this event"
        raise ValueError(msg)
    if identity_id is not None and session.get(Identity, identity_id) is None:
        msg = "unknown identity"
        raise ValueError(msg)
    if identity_id is not None and match.quality_reason == "child":
        msg = (
            "this face was excluded as a child's; "
            'if it is an adult\'s, use "Show on timeline" first, then attach it'
        )
        raise ValueError(msg)
    previous = match.identity_id
    match.identity_id = identity_id
    match.status = "assigned" if identity_id else "unknown"
    if identity_id is not None:
        # Someone recognised the person in it: the picture was good enough after all.
        match.quality_reason = None
        match.quality_override = True
    # A police face sighting takes the person's police tag with it.
    police.sync_identity(session, previous)
    police.sync_identity(session, identity_id)
    return match


def hide_face(session: Session, event_id: uuid.UUID, hidden: bool) -> FaceMatch:
    """Hide or show a face: the whole person when the face is attached, else this sighting.

    Showing clears both, so an unhidden card always comes back.

    Raises:
        ValueError: If the event has no face record.
    """
    match = session.get(FaceMatch, event_id)
    if match is None:
        msg = "no face on this event"
        raise ValueError(msg)
    if hidden and match.identity is not None:
        match.identity.hidden = True
    elif hidden:
        match.hidden = True
    else:
        match.hidden = False
        if match.identity is not None:
            match.identity.hidden = False
    return match


def hide_identity(session: Session, identity_id: uuid.UUID, hidden: bool) -> Identity:
    """Keep every sighting of a person off the timelines, or show them again.

    Raises:
        ValueError: If the identity does not exist.
    """
    identity = session.get(Identity, identity_id)
    if identity is None:
        msg = "unknown identity"
        raise ValueError(msg)
    identity.hidden = hidden
    return identity


def merge_identities(session: Session, source: uuid.UUID, target: uuid.UUID) -> int:
    """Fold one identity into another: matches and embeddings move, the source is deleted.

    Raises:
        ValueError: If either identity is missing or they are the same.
    """
    if source == target:
        msg = "cannot merge an identity into itself"
        raise ValueError(msg)
    src, dst = session.get(Identity, source), session.get(Identity, target)
    if src is None or dst is None:
        msg = "unknown identity"
        raise ValueError(msg)
    moved = session.execute(
        select(func.count()).select_from(FaceMatch).where(FaceMatch.identity_id == source)
    ).scalar_one()
    session.execute(
        sa_update(FaceMatch).where(FaceMatch.identity_id == source).values(identity_id=target)
    )
    # Moved through the relationship, not by an UPDATE: deleting the source
    # cascades to whatever is still in its loaded collection.
    for embedding in list(src.embeddings):
        dst.embeddings.append(embedding)
    kept = {t.name for t in dst.tags}
    for tag in list(src.tags):
        if tag.name not in kept:
            src.tags.remove(tag)
            dst.tags.append(tag)
    for field in IDENTITY_FIELDS:
        if not getattr(dst, field) and getattr(src, field):
            setattr(dst, field, getattr(src, field))
    if src.kind == "enrolled" or src.expires_at is None or dst.expires_at is None:
        # Keeping either side for good keeps the merged person for good; an expiring
        # target would otherwise take enrolled embeddings down with it.
        dst.expires_at = None
        session.execute(
            sa_update(Embedding).where(Embedding.identity_id == target).values(expires_at=None)
        )
    else:
        dst.expires_at = max(dst.expires_at, src.expires_at)
    if src.kind == "enrolled":
        dst.kind = "enrolled"
    dst.hidden = dst.hidden or src.hidden
    session.delete(src)
    police.sync_identity(session, target)
    return int(moved)


def merge_survivor(chosen: list[Identity], seen: Mapping[uuid.UUID | None, int]) -> Identity:
    """Which identity keeps its profile when ``chosen`` are merged.

    One with a name, then an enrolled one, then the most sightings, then the oldest.
    """
    return min(
        chosen,
        key=lambda i: (
            not i.name,
            i.kind != "enrolled",
            -seen.get(i.id, 0),
            i.created_at,
        ),
    )


def _parse_picks(picks: list[str]) -> tuple[list[uuid.UUID], list[uuid.UUID]]:
    """Split ``identity:<id>`` and ``face:<event id>`` picks, dropping repeats.

    Raises:
        ValueError: On a malformed pick.
    """
    identity_ids: list[uuid.UUID] = []
    event_ids: list[uuid.UUID] = []
    for pick in dict.fromkeys(picks):
        kind, _, raw = pick.partition(":")
        try:
            value = uuid.UUID(raw)
        except ValueError as exc:
            msg = "bad selection"
            raise ValueError(msg) from exc
        if kind == "identity":
            identity_ids.append(value)
        elif kind == "face":
            event_ids.append(value)
        else:
            msg = "bad selection"
            raise ValueError(msg)
    return identity_ids, event_ids


def merge_gallery(session: Session, picks: list[str]) -> uuid.UUID:
    """Merge any mix of identities and unclaimed faces into one identity.

    ``picks`` are ``identity:<id>`` or ``face:<event id>`` values from the
    identities page. The survivor is the identity with a name, then an
    enrolled one, then the most sightings, then the oldest; with only faces
    picked, a new unnamed identity is created for them.

    Raises:
        ValueError: On fewer than two picks, a malformed pick, or a missing record.
    """
    identity_ids, event_ids = _parse_picks(picks)
    if len(identity_ids) + len(event_ids) < 2:
        msg = "pick at least two to merge"
        raise ValueError(msg)
    found = [session.get(Identity, i) for i in identity_ids]
    if any(i is None for i in found):
        msg = "unknown identity"
        raise ValueError(msg)
    chosen = [i for i in found if i is not None]
    if chosen:
        counts = dict(
            session.execute(
                select(FaceMatch.identity_id, func.count())
                .where(FaceMatch.identity_id.in_(identity_ids))
                .group_by(FaceMatch.identity_id)
            ).all()
        )
        target = merge_survivor(chosen, counts)
    else:
        target = Identity(id=uuid.uuid7(), kind="auto", expires_at=None)
        session.add(target)
        session.flush()
    for identity in chosen:
        if identity.id != target.id:
            merge_identities(session, identity.id, target.id)
    for event_id in event_ids:
        assign_face(session, event_id, target.id)
    return target.id


def set_face_clustering(session: Session, camera_id: str, enabled: bool) -> Camera:
    """Flip the per-camera switch that keeps embeddings of unknown faces.

    Raises:
        ValueError: If the camera does not exist.
    """
    camera = _camera(session, camera_id)
    camera.face_cluster_unknowns = enabled
    return camera


def delete_event(session: Session, event_id: uuid.UUID) -> list[str]:
    """Delete one sighting and any exemplar built from its crop; return its S3 keys.

    Raises:
        ValueError: If the event does not exist.
    """
    event = session.get(Event, event_id)
    if event is None:
        msg = "unknown event"
        raise ValueError(msg)
    keys = event.s3_keys
    if event.crop_s3_key:
        for emb in session.scalars(
            select(Embedding).where(Embedding.source_key == event.crop_s3_key)
        ):
            session.delete(emb)
    person = event.face.identity_id if event.face is not None else None
    officer = event.kind == "officer"
    session.delete(event)
    police.sync_identity(session, person)
    if officer:
        # The faces whose verdict rested on this sighting lose it, unless an admin confirmed them.
        session.flush()
        police.drop_orphaned_faces(session)
    return keys


def delete_embedding(session: Session, embedding_id: int) -> tuple[uuid.UUID, str | None]:
    """Remove one exemplar; return its identity and the enrollment photo key to delete, if any.

    Raises:
        ValueError: If the exemplar does not exist.
    """
    emb = session.get(Embedding, embedding_id)
    if emb is None:
        msg = "unknown exemplar"
        raise ValueError(msg)
    identity_id = emb.identity_id
    key = emb.source_key if emb.source == "enroll" and emb.source_key else None
    session.delete(emb)
    return identity_id, key
