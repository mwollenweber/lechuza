"""Alerts for face hot list hits: owed by the worker, sent by the edge.

A person in the gallery can be on a face hot list (``Identity.hotlist``).
A plate hot list is matched on the edge, which alerts at once. A face is
matched later, by the worker, which has no alert channels: those are the
edge's (``edge.alerts``), configured there or sent to it with its settings.
So the worker only records that an alert is owed (:func:`record`), and the
edge that runs the sighting's camera asks for what is owed at each
heartbeat (:func:`pending`), sends it through the channels its plate hot
list and police alerts already use, and says which it queued
(:func:`acknowledge`).

An alert is owed only for a sighting the worker itself matched, while the
sighting is recent (:data:`MAX_AGE`) and the person has not been alerted on
lately (:data:`COOLDOWN`). A face an admin attached by hand, a person put on
a list after they were seen, and identities merged later owe none: the
admin was there. An alert not collected within :data:`MAX_AGE` is never
sent, so an edge that comes back after a day does not report yesterday.

An alert names the person and the list, and face hot list hits are for
admins only (``api.audience``). The alert leaves by the edge's channels, so
whoever runs that edge and reads those channels is told.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import ColumnElement, and_, or_, select, update
from sqlalchemy.orm import Session

from api.models import Camera, Event, FaceAlert, FaceMatch, Identity

MAX_AGE = timedelta(hours=1)
"""How old a sighting may be for an alert on it to be owed, and how long an alert is
offered to the edge. Past it the alert would be news of somewhere the person no longer is."""
COOLDOWN = timedelta(minutes=10)
"""After an alert on a person, how long their further sightings owe none, on any camera.
Someone standing in view is one alert, not one per track. As long as the edge's default
police alert cooldown."""
BATCH = 50
"""The most alerts handed to an edge at one heartbeat."""


class FaceHit(BaseModel):
    """An alert an edge is to send: one face hot list hit."""

    event_id: uuid.UUID
    hotlist: str
    person: str
    """The person's name as the pages show it, or their ``Unknown XXXX`` handle."""
    camera_id: str
    camera_name: str = ""
    location: str = ""
    seen_at: datetime
    similarity: float | None = None


class FaceHits(BaseModel):
    """Response to ``GET /v1/agent/face-hits``: the alerts owed, oldest first."""

    hits: list[FaceHit]


class FaceHitsAck(BaseModel):
    """Body of ``POST /v1/agent/face-hits/ack``: the hits the edge queued alerts for."""

    model_config = ConfigDict(extra="forbid")

    event_ids: list[uuid.UUID] = Field(max_length=200)


class FaceHitsAcked(BaseModel):
    """Response to an acknowledgement: how many alerts were marked sent."""

    acknowledged: int


def record(session: Session, event: Event, identity: Identity, now: datetime) -> bool:
    """Note that an alert is owed for a face the worker just matched to ``identity``.

    Does nothing when the person is on no list, the sighting is older than
    :data:`MAX_AGE`, an alert for it exists, or the person was alerted on
    within :data:`COOLDOWN`. The caller commits.

    Returns:
        True when an alert was recorded.
    """
    if not identity.hotlist or now - event.started_at > MAX_AGE:
        return False
    if session.get(FaceAlert, event.id) is not None:
        return False
    lately = (
        select(FaceAlert.event_id)
        .join(FaceMatch, FaceMatch.event_id == FaceAlert.event_id)
        .where(FaceMatch.identity_id == identity.id, FaceAlert.created_at > now - COOLDOWN)
        .limit(1)
    )
    if session.execute(lately).first() is not None:
        return False
    session.add(FaceAlert(event_id=event.id, created_at=now))
    return True


def _runs(agent_id: str) -> ColumnElement[bool]:
    """True for a camera this agent runs.

    That is its own (``Camera.agent_id``), or one any agent may run that is
    given to it for now (``Camera.runner_id``, ``api.queries.cameras_for``).
    One any agent may run that nobody has now counts for every agent, so an
    alert on it is not left unsent.
    """
    shared = and_(
        Camera.agent_id.is_(None),
        or_(Camera.runner_id == agent_id, Camera.runner_id.is_(None)),
    )
    return or_(Camera.agent_id == agent_id, shared)


def pending(session: Session, agent_id: str, now: datetime) -> list[FaceHit]:
    """The alerts an agent is to send now, oldest first.

    Those not yet sent, recorded within :data:`MAX_AGE`, for sightings from
    the agent's cameras whose face is still attached to a person still on a
    list. The list named is the one the person is on now.
    """
    rows = session.execute(
        select(FaceAlert.event_id, Identity, Event.started_at, Camera, FaceMatch.similarity)
        .join(Event, Event.id == FaceAlert.event_id)
        .join(Camera, Camera.id == Event.camera_id)
        .join(FaceMatch, FaceMatch.event_id == Event.id)
        .join(Identity, Identity.id == FaceMatch.identity_id)
        .where(
            FaceAlert.sent_at.is_(None),
            FaceAlert.created_at > now - MAX_AGE,
            Identity.hotlist != "",
            _runs(agent_id),
        )
        .order_by(FaceAlert.created_at, FaceAlert.event_id)
        .limit(BATCH)
    ).all()
    return [
        FaceHit(
            event_id=event_id,
            hotlist=identity.hotlist,
            person=identity.label,
            camera_id=camera.id,
            camera_name=camera.name or "",
            location=camera.location or "",
            seen_at=seen_at,
            similarity=similarity,
        )
        for event_id, identity, seen_at, camera, similarity in rows
    ]


def acknowledge(
    session: Session, agent_id: str, event_ids: Sequence[uuid.UUID], now: datetime
) -> int:
    """Mark alerts sent, for sightings from the agent's cameras; the caller commits.

    An id that is not this agent's to send, or was already marked, is left alone.

    Returns:
        How many were marked.
    """
    if not event_ids:
        return 0
    mine = select(Event.id).join(Camera, Camera.id == Event.camera_id).where(_runs(agent_id))
    marked = session.execute(
        update(FaceAlert)
        .where(
            FaceAlert.event_id.in_(event_ids),
            FaceAlert.sent_at.is_(None),
            FaceAlert.event_id.in_(mine),
        )
        .values(sent_at=now)
        .execution_options(synchronize_session=False)
    )
    return int(getattr(marked, "rowcount", 0) or 0)
