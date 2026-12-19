"""The face quality filter's limits, and the faces it keeps off the timelines.

The worker measures each face picture (``vision.facequality``) and asks
``quality_verdict`` whether it clears the limits an admin set at
``/faces/excluded``. A face that does not is excluded: its ``FaceMatch``
carries a ``quality_reason``, which keeps it off the timelines and the
identities page (``api.queries``) and out of matching.

A face whose estimated age is under ``FaceFilter.min_age`` is excluded the
same way, as ``child``, whether or not the quality filter is on. Unlike the
quality checks this one also reaches faces already attached to an identity:
such a face is detached and the exemplar taken from it dropped
(``exclude_child``), so no child's face stays in an identity.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping

from sqlalchemy import ColumnElement, delete, exists, func, not_, select
from sqlalchemy.orm import Session

from api import police
from api.models import Camera, Embedding, Event, FaceFilter, FaceMatch, Identity


def face_excluded() -> ColumnElement[bool]:
    """True when the event's face picture was excluded for quality."""
    return exists(
        select(1)
        .select_from(FaceMatch)
        .where(FaceMatch.event_id == Event.id, FaceMatch.quality_reason.is_not(None))
    )


QUALITY_REASONS = {
    "small": "too small",
    "blurry": "blurred",
    "unclear": "unclear or obstructed",
    "no_face": "no face found",
    "child": "looks like a child",
}
"""Why a face picture is excluded, and how the review page words it."""

_RESCREENED = ("low_quality", "no_face", "unknown", "expired", "unlinked")
"""Statuses of faces attached to nobody, which a change of limits may exclude or bring back."""


def face_filter(session: Session) -> FaceFilter:
    """The quality limits in force (the migration seeds the row; tests may start without it)."""
    limits = session.get(FaceFilter, 1)
    if limits is None:
        limits = FaceFilter(id=1)
        session.add(limits)
        session.flush()
    return limits


def sharpness_limit(limits: FaceFilter, adapter: str) -> float:
    """The least sharpness for a face from a camera with this adapter.

    Nest and EarthCam pictures are softer than a local camera's, so each has a
    limit of its own; every other adapter takes the general one.
    """
    if adapter == "nest":
        return limits.nest_min_sharpness
    if adapter == "earthcam":
        return limits.earthcam_min_sharpness
    return limits.min_sharpness


def event_adapter(session: Session, event_id: uuid.UUID) -> str:
    """The adapter of the camera that saw an event, or ``""`` if unknown."""
    adapter = session.execute(
        select(Camera.adapter).join(Event, Event.camera_id == Camera.id).where(Event.id == event_id)
    ).scalar_one_or_none()
    return adapter or ""


def is_child(limits: FaceFilter, quality: Mapping[str, float | None]) -> bool:
    """True when the face's estimated age is under the youngest age allowed.

    A face whose age was never estimated, or could not be, is not held to be
    a child's; a ``min_age`` of 0 turns the check off.
    """
    age = quality.get("age")
    return bool(limits.min_age) and age is not None and age < limits.min_age


def quality_verdict(
    limits: FaceFilter, status: str, quality: Mapping[str, float | None], *, adapter: str = ""
) -> str | None:
    """Why a face with these measurements is excluded under ``limits``, or ``None``.

    ``quality`` holds what has been measured so far (``side``, ``sharpness``,
    ``embedding``, ``age``); a measurement that is missing, or ``None``, is not
    held against the face. A limit of 0 turns its check off. ``adapter`` is the camera's, which
    picks the sharpness limit (``sharpness_limit``). A face that looks like a
    child's (``is_child``) is excluded as ``child`` even with the filter off.
    """
    if is_child(limits, quality):
        return "child"
    return _quality_reason(limits, status, quality, adapter)


def _quality_reason(
    limits: FaceFilter, status: str, quality: Mapping[str, float | None], adapter: str
) -> str | None:
    """The quality checks of ``quality_verdict``, which the filter's switch turns off."""
    if not limits.enabled:
        return None
    if status == "no_face":
        return "no_face" if limits.exclude_no_face else None

    def below(name: str, limit: float) -> bool:
        value = quality.get(name)
        return value is not None and value < limit

    if below("side", limits.min_side):
        return "small"
    if below("sharpness", sharpness_limit(limits, adapter)):
        return "blurry"
    if below("embedding", limits.min_embedding):
        return "unclear"
    return None


def update_face_filter(
    session: Session,
    *,
    enabled: bool,
    min_side: int,
    min_sharpness: float,
    min_embedding: float,
    exclude_no_face: bool,
    nest_min_sharpness: float | None = None,
    earthcam_min_sharpness: float | None = None,
    min_age: int | None = None,
) -> FaceFilter:
    """Change the quality limits; a limit of ``None`` keeps its value.

    Raises:
        ValueError: On a limit outside its range.
    """
    checks = [
        ("smallest picture", min_side, 2000),
        ("sharpness", min_sharpness, 100_000),
        ("embedding length", min_embedding, 100),
    ]
    if nest_min_sharpness is not None:
        checks.append(("Nest sharpness", nest_min_sharpness, 100_000))
    if earthcam_min_sharpness is not None:
        checks.append(("EarthCam sharpness", earthcam_min_sharpness, 100_000))
    if min_age is not None:
        checks.append(("youngest age", min_age, 100))
    for name, value, top in checks:
        if not 0 <= value <= top:
            msg = f"{name} must be between 0 and {top}"
            raise ValueError(msg)
    limits = face_filter(session)
    limits.enabled = enabled
    limits.min_side = min_side
    limits.min_sharpness = min_sharpness
    if nest_min_sharpness is not None:
        limits.nest_min_sharpness = nest_min_sharpness
    if earthcam_min_sharpness is not None:
        limits.earthcam_min_sharpness = earthcam_min_sharpness
    limits.min_embedding = min_embedding
    limits.exclude_no_face = exclude_no_face
    if min_age is not None:
        limits.min_age = min_age
    return limits


def exclude_child(session: Session, match: FaceMatch, key: str = "") -> None:
    """Exclude a face that looks like a child's, taking it out of any identity.

    The face is detached and left as ``low_quality`` (so a lower age limit
    sends it back to be matched), and every embedding made from its crop
    ``key`` is deleted, so it can neither match nor be matched again. An
    unnamed auto identity left with no sightings is deleted with it.
    """
    previous = match.identity_id
    match.identity_id = None
    match.similarity = None
    match.status = "low_quality"
    match.quality_reason = "child"
    # Whatever an admin decided about the picture's quality was not about age, and
    # a lower age limit must be able to bring the face back (``rescreen_faces``).
    match.quality_override = False
    if key:
        session.execute(delete(Embedding).where(Embedding.source_key == key))
    if previous is None:
        return
    session.flush()
    police.sync_identity(session, previous)
    identity = session.get(Identity, previous)
    left = session.scalar(
        select(func.count()).select_from(FaceMatch).where(FaceMatch.identity_id == previous)
    )
    if identity is not None and identity.kind == "auto" and not identity.name and not left:
        session.expire(identity, ["embeddings"])  # the exemplars deleted above
        session.delete(identity)


def rescreen_faces(session: Session) -> list[tuple[uuid.UUID, str]]:
    """Apply the current limits to faces already seen, from their stored measurements.

    First, every face whose stored age is under the youngest age allowed,
    attached or not, and whatever an admin did with it by hand, is excluded
    with ``exclude_child`` (taken out of its identity, its exemplars
    dropped), unless an admin put it back after the age check caught it
    (``FaceMatch.age_override``).

    Then the other limits: only faces attached to nobody are touched, and
    never one an admin put back by hand. A face that now fails is excluded;
    one that no longer fails comes back as it was. A face the worker refused
    before matching it (``low_quality``) cannot simply come back: it is set
    to ``pending`` and returned, as ``(event id, crop key)``, for the caller
    to queue for matching. Faces never measured are left alone (the worker
    measures those; see ``FaceJobs.screen_unmeasured`` and ``screen_ages``).
    """
    limits = face_filter(session)
    rematch: list[tuple[uuid.UUID, str]] = []
    if limits.min_age:
        children = session.execute(
            select(FaceMatch, Event.crop_s3_key)
            .join(Event, Event.id == FaceMatch.event_id)
            .where(
                not_(FaceMatch.age_override),
                FaceMatch.quality_reason.is_distinct_from("child"),
                FaceMatch.quality["age"].as_float() < limits.min_age,
            )
        ).all()
        for match, key in children:
            exclude_child(session, match, str(key or ""))
        session.flush()
    rows = session.execute(
        select(FaceMatch, Event.crop_s3_key, Camera.adapter)
        .join(Event, Event.id == FaceMatch.event_id)
        .outerjoin(Camera, Camera.id == Event.camera_id)
        .where(
            FaceMatch.identity_id.is_(None),
            not_(FaceMatch.quality_override),
            FaceMatch.status.in_(_RESCREENED),
        )
    ).all()
    for match, key, adapter in rows:
        quality = dict(match.quality or {})
        if match.age_override:
            quality.pop("age", None)
        reason = quality_verdict(limits, match.status, quality, adapter=adapter or "")
        if reason is None and match.status == "low_quality" and key:
            match.status = "pending"
            rematch.append((match.event_id, str(key)))
        elif reason is not None or match.status != "low_quality":
            match.quality_reason = reason
    return rematch


def excluded_faces(session: Session, reason: str = "", limit: int = 200) -> list[Event]:
    """Person events whose face is excluded for quality, newest first; optionally one reason."""
    stmt = (
        select(Event)
        .join(FaceMatch, FaceMatch.event_id == Event.id)
        .where(FaceMatch.quality_reason.is_not(None))
        .order_by(Event.started_at.desc())
        .limit(limit)
    )
    if reason:
        stmt = stmt.where(FaceMatch.quality_reason == reason)
    return list(session.scalars(stmt).unique())


def excluded_counts(session: Session) -> dict[str, int]:
    """How many faces are excluded for each reason."""
    rows = session.execute(
        select(FaceMatch.quality_reason, func.count())
        .where(FaceMatch.quality_reason.is_not(None))
        .group_by(FaceMatch.quality_reason)
    ).all()
    return {str(reason): int(count) for reason, count in rows}


def unmeasured_faces(session: Session, limit: int = 200) -> list[tuple[uuid.UUID, str]]:
    """Faces attached to nobody that the quality filter has never measured, newest first.

    A face may already carry an age (``screen_ages`` runs with the quality
    filter off too), so the test is for a missing ``side``.
    """
    rows = session.execute(
        select(FaceMatch.event_id, Event.crop_s3_key)
        .join(Event, Event.id == FaceMatch.event_id)
        .where(
            FaceMatch.identity_id.is_(None),
            not_(FaceMatch.quality_override),
            FaceMatch.quality_reason.is_(None),
            FaceMatch.status.in_(("unknown", "expired", "unlinked")),
            FaceMatch.quality["side"].is_(None),
            Event.crop_s3_key.is_not(None),
        )
        .order_by(Event.started_at.desc())
        .limit(limit)
    ).all()
    return [(event_id, str(key)) for event_id, key in rows]


UNAGED_STATUSES = ("matched", "new", "assigned", "unknown", "expired", "unlinked")
"""Statuses of faces that were embedded, and so have a face to estimate an age from."""


def unaged_faces(session: Session, limit: int = 200) -> list[tuple[uuid.UUID, str]]:
    """Shown faces whose age has never been estimated, newest first, attached or not.

    These are the faces seen before the age check existed. A face an admin
    attached or put back by hand is included: that choice was not made
    about its age.
    """
    rows = session.execute(
        select(FaceMatch.event_id, Event.crop_s3_key)
        .join(Event, Event.id == FaceMatch.event_id)
        .where(
            FaceMatch.quality_reason.is_(None),
            FaceMatch.status.in_(UNAGED_STATUSES),
            FaceMatch.quality["age"].is_(None),
            Event.crop_s3_key.is_not(None),
        )
        .order_by(Event.started_at.desc())
        .limit(limit)
    ).all()
    return [(event_id, str(key)) for event_id, key in rows]


def unchecked_enrollments(session: Session, limit: int = 50) -> list[tuple[int, str]]:
    """Uploaded exemplar photos never checked for a child's face, as ``(embedding id, key)``."""
    rows = session.execute(
        select(Embedding.id, Embedding.source_key)
        .where(Embedding.source == "enroll", not_(Embedding.age_checked))
        .order_by(Embedding.id)
        .limit(limit)
    ).all()
    return [(int(embedding_id), str(key)) for embedding_id, key in rows]


def is_child_event(session: Session, event_id: uuid.UUID) -> bool:
    """True when the event's face was excluded as a child's; only admins may open it."""
    reason = session.scalar(select(FaceMatch.quality_reason).where(FaceMatch.event_id == event_id))
    return reason == "child"


def include_face(session: Session, event_id: uuid.UUID) -> FaceMatch:
    """Put an excluded face back on the timeline as an unknown face, for good.

    It is not matched: the filter refused it because a match from such a
    picture cannot be trusted. Attach it by hand if you know who it is.

    Raises:
        ValueError: If the event has no face record.
    """
    match = session.get(FaceMatch, event_id)
    if match is None:
        msg = "no face on this event"
        raise ValueError(msg)
    if match.quality_reason == "child":
        match.age_override = True  # an admin judged it not a child's: the age check stops
    match.quality_reason = None
    match.quality_override = True
    if match.status in ("low_quality", "no_face", "pending"):
        match.status = "unknown"
    return match
