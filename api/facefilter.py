"""The face quality filter's limits, and the faces it keeps off the timelines.

The worker measures each face picture (``vision.facequality``) and asks
``quality_verdict`` whether it clears the limits an admin set at
``/faces/excluded``. A face that does not is excluded: its ``FaceMatch``
carries a ``quality_reason``, which keeps it off the timelines and the
identities page (``api.queries``) and out of matching.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping

from sqlalchemy import ColumnElement, String, cast, exists, func, not_, select
from sqlalchemy.orm import Session

from api.models import Camera, Event, FaceFilter, FaceMatch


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


def quality_verdict(
    limits: FaceFilter, status: str, quality: Mapping[str, float], *, adapter: str = ""
) -> str | None:
    """Why a face with these measurements is excluded under ``limits``, or ``None``.

    ``quality`` holds what has been measured so far (``side``, ``sharpness``,
    ``embedding``); a measurement that is missing is not held against the
    face. A limit of 0 turns its check off. ``adapter`` is the camera's, which
    picks the sharpness limit (``sharpness_limit``).
    """
    if not limits.enabled:
        return None
    if status == "no_face":
        return "no_face" if limits.exclude_no_face else None
    if quality.get("side", limits.min_side) < limits.min_side:
        return "small"
    least_sharpness = sharpness_limit(limits, adapter)
    if quality.get("sharpness", least_sharpness) < least_sharpness:
        return "blurry"
    if quality.get("embedding", limits.min_embedding) < limits.min_embedding:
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
) -> FaceFilter:
    """Change the quality limits; a camera-type limit of ``None`` keeps its value.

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
    return limits


def rescreen_faces(session: Session) -> list[tuple[uuid.UUID, str]]:
    """Apply the current limits to faces already seen, from their stored measurements.

    Only faces attached to nobody are touched, and never one an admin put
    back by hand. A face that now fails is excluded; one that no longer
    fails comes back as it was. A face the worker refused before matching
    it (``low_quality``) cannot simply come back: it is set to ``pending``
    and returned, as ``(event id, crop key)``, for the caller to queue for
    matching. Faces attached to an identity are left alone, as are faces
    never measured (the worker measures those; see ``FaceJobs.screen_unmeasured``).
    """
    limits = face_filter(session)
    rematch: list[tuple[uuid.UUID, str]] = []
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
        reason = quality_verdict(limits, match.status, match.quality or {}, adapter=adapter or "")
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
    """Faces attached to nobody that the quality filter has never measured, newest first."""
    rows = session.execute(
        select(FaceMatch.event_id, Event.crop_s3_key)
        .join(Event, Event.id == FaceMatch.event_id)
        .where(
            FaceMatch.identity_id.is_(None),
            not_(FaceMatch.quality_override),
            FaceMatch.quality_reason.is_(None),
            FaceMatch.status.in_(("unknown", "expired", "unlinked")),
            cast(FaceMatch.quality, String) == "{}",
            Event.crop_s3_key.is_not(None),
        )
        .order_by(Event.started_at.desc())
        .limit(limit)
    ).all()
    return [(event_id, str(key)) for event_id, key in rows]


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
    match.quality_reason = None
    match.quality_override = True
    if match.status in ("low_quality", "no_face", "pending"):
        match.status = "unknown"
    return match
