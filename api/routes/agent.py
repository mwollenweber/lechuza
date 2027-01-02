"""Endpoints the edge agent calls, authenticated with ``X-Agent-Key``.

Mounted under ``/v1/agent``; the ALB routes this prefix past the OIDC
action so agents are not bounced to Cognito.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi import Path as PathParam
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from api import edgeconf, facealerts, queries
from api import police as police_rules
from api.auth import current_agent, get_session
from api.edgeconf import EdgeSecrets, EdgeSecretsError
from api.facealerts import FaceHits, FaceHitsAck, FaceHitsAcked
from api.jobs import JobQueue, NullQueue
from api.models import Agent, Camera, Event, FaceMatch, HotlistHit, PlateRead, PoliceMatch
from api.nest import NestNotReadyError, NestStore, NestStoreError
from api.offers import MAX_OFFER_BYTES, OfferIn, OfferOut, ValuesIn, ValuesOut
from api.ring import RingNotReadyError, RingStore, RingStoreError
from api.schemas import (
    MAX_HEALTH_BYTES,
    AgentHealthIn,
    CameraOut,
    CamerasOut,
    EdgeConfigOut,
    EventIn,
    EventOut,
    Heartbeat,
    HeartbeatOut,
    HotlistOut,
    NestDeviceOut,
    NestOfferIn,
    NestSessionIn,
    NestSessionOut,
    PlateListsOut,
    PoliceIn,
    RingDeviceOut,
    RingLiveOut,
    UploadOut,
    UploadRequest,
)
from api.storage import MORE_PICTURES, Storage, event_key
from common.nest.http import HttpError
from common.nest.sdm import CameraUnavailableError
from common.ring.client import GrantRefusedError, RingError

log = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/agent", tags=["agent"])
IMAGE_NAMES = frozenset(
    {"plate.jpg", "face.jpg", "vehicle.jpg", "person.jpg", "frame.jpg", "annotated.jpg"}
) | frozenset(MORE_PICTURES)
"""The files an event may carry; the same names ``UploadRequest`` accepts."""


def get_storage(request: Request) -> Storage:
    """The app's S3 wrapper."""
    return request.app.state.storage  # type: ignore[no-any-return]


def get_nest(request: Request) -> NestStore:
    """The app's Nest account store."""
    return request.app.state.nest  # type: ignore[no-any-return]


def get_ring(request: Request) -> RingStore:
    """The app's Ring account store."""
    return request.app.state.ring  # type: ignore[no-any-return]


def get_edge_secrets(request: Request) -> EdgeSecrets:
    """The store of the values edge workers are sent, held on app state."""
    return request.app.state.edge_secrets  # type: ignore[no-any-return]


def _edge_values(secrets: EdgeSecrets) -> dict[str, str]:
    """Every value by name, or a 503 the worker retries at its next heartbeat."""
    try:
        return secrets.load()
    except EdgeSecretsError as exc:
        log.warning("edge values not read", extra={"error": str(exc)})
        raise HTTPException(503, "the edge's secret values could not be read") from exc


def _edge_config(session: Session, secrets: EdgeSecrets) -> EdgeConfigOut:
    settings = queries.edge_settings(session)
    values = _edge_values(secrets)
    wanted = {name: values[name] for name in edgeconf.alert_names(settings) if name in values}
    return EdgeConfigOut(
        settings=settings, values=wanted, version=edgeconf.version(settings, wanted)
    )


def get_jobs(request: Request) -> JobQueue | NullQueue:
    """The app's job queue."""
    return request.app.state.jobs  # type: ignore[no-any-return]


def read_health(raw: dict[str, object] | None) -> AgentHealthIn | None:
    """A heartbeat's health report, or ``None`` when it has none or one this API cannot read.

    A report too large or of the wrong shape is logged and dropped; the
    heartbeat it came with is still taken.
    """
    if raw is None:
        return None
    size = len(json.dumps(raw, separators=(",", ":")))
    if size > MAX_HEALTH_BYTES:
        log.warning("health report too large; dropped", extra={"bytes": size})
        return None
    try:
        return AgentHealthIn.model_validate(raw)
    except ValidationError as exc:
        # Where it went wrong, not the values: they are the edge's to log.
        fields = [".".join(str(part) for part in err["loc"]) for err in exc.errors()][:10]
        log.warning("health report unreadable; dropped", extra={"fields": fields})
        return None


@router.post("/heartbeat", response_model=HeartbeatOut)
def heartbeat(
    body: Heartbeat,
    session: Session = Depends(get_session),  # noqa: B008
    secrets: EdgeSecrets = Depends(get_edge_secrets),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
) -> HeartbeatOut:
    """Register the agent's cameras and mark them seen.

    Adding a camera in the edge config is enough; the next heartbeat
    creates its row here, unless an admin deleted that camera. The health
    report it carries, if any, replaces the agent's last one.
    """
    now = datetime.now(tz=UTC)
    agent.name = body.agent.name or agent.name
    agent.version = body.agent.version
    report = read_health(body.health)
    if report is not None:
        agent.health = report.model_dump(mode="json")
        agent.health_at = now
    ids = sorted({cam.id for cam in body.cameras})
    # Locked, then the deleted ids read: a delete under way finishes first and
    # its camera is then skipped, rather than updated after it is gone.
    rows = {
        row.id: row
        for row in session.scalars(
            select(Camera)
            .where(Camera.id.in_(ids))
            .order_by(Camera.id)
            .with_for_update(key_share=True)
        )
    }
    deleted = set(queries.deleted_cameras(session, agent.id, ids))
    for cam in body.cameras:
        if cam.id in deleted:
            continue
        row = rows.get(cam.id)
        if row is None:
            row = rows[cam.id] = Camera(id=cam.id, source="edge", enabled=True)
            session.add(row)
        elif row.deleted_at is not None:
            # Deleted from another agent: this one's camera of the same id takes the row.
            queries.restore_camera(row)
        if row.source == "ui":
            # Onboarded in the UI: the registry is the source of truth, the
            # edge config file does not get to overwrite it.
            row.last_seen_at = now
            continue
        if not row.details_from_ui:
            row.name = cam.name
            if cam.location.lat is not None and cam.location.lon is not None:
                row.lat = cam.location.lat
                row.lon = cam.location.lon
                row.location = cam.location.description
            elif row.place_is_default:
                # The default place an existing camera was given (migration 0029)
                # is not taken away again by a file that gives none.
                row.location = cam.location.description or row.location or ""
            else:
                # The file decides: leaving the place out takes the camera off the map.
                row.lat = row.lon = None
                row.location = cam.location.description
        row.adapter = cam.adapter
        row.agent_id = agent.id
        row.analytics_alpr = cam.analytics_alpr
        row.analytics_face = cam.analytics_face
        row.analytics_police = cam.analytics_police
        # face_cluster_unknowns is decided in the UI, never by the edge config.
        row.retention_days = cam.retention_days
        row.last_seen_at = now
        row.updated_at = now
    try:
        version = _edge_config(session, secrets).version
    except HTTPException:
        version = ""
    return HeartbeatOut(agent_id=agent.id, cameras=len(body.cameras), config=version)


@router.get("/config", response_model=EdgeConfigOut)
def config(
    session: Session = Depends(get_session),  # noqa: B008
    secrets: EdgeSecrets = Depends(get_edge_secrets),  # noqa: B008
    _agent: Agent = Depends(current_agent),  # noqa: B008
) -> EdgeConfigOut:
    """What a worker runs on besides its cameras: the settings, and the alert channels' values.

    A worker asks once, when it starts. Each heartbeat's answer carries the
    ``version`` it would get now, and a worker that started on another
    restarts, so a change here reaches every worker within a heartbeat.
    """
    return _edge_config(session, secrets)


@router.post("/offer", response_model=OfferOut)
def file_offer(
    body: OfferIn,
    agent: Agent = Depends(current_agent),  # noqa: B008
) -> OfferOut:
    """Take note of what the config file a worker still runs from holds.

    Nothing changes until an admin takes it over on the edge workers page. A
    worker asks again after every heartbeat; once the answer says it was taken
    over, it sends the file's secret values (``/values``) and starts again
    without the file. Only the file that was taken over is answered so: a
    worker that offers another stays on it until that one is taken over too.
    """
    document = body.model_dump(mode="json")
    document["names"] = sorted({n for n in body.names if edgeconf.NAME.match(n)})
    if len(json.dumps(document)) > MAX_OFFER_BYTES:
        raise HTTPException(413, "the config file is too large to offer")
    stored = agent.offer or {}
    same = all(stored.get(part) == document[part] for part in ("settings", "cameras", "names"))
    if agent.offer_taken_at is not None:
        if same:
            return OfferOut(taken_over=True)
        # Another file than the one taken over: its cameras are not kept here,
        # so the worker stays on it until an admin takes this one over too.
        agent.offer_taken_at = None
    if not same or set(stored) != set(document):
        agent.offer = document
    return OfferOut(taken_over=False)


@router.post("/values", response_model=ValuesOut)
def file_values(
    body: ValuesIn,
    secrets: EdgeSecrets = Depends(get_edge_secrets),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
) -> ValuesOut:
    """Keep the secret values of a config file an admin took over.

    Only a name that a camera or alert channel taken from the offer refers to
    (``accepted`` in the offer), and only one not kept yet: a value already
    here, another site's perhaps, is never replaced. A name the
    take-over gave a camera in place of one already kept (``renamed`` in the
    offer) takes the worker's value of that one. The answer lists the names
    kept here, under the worker's own name for them, with the value sent.
    """
    if agent.offer_taken_at is None:
        raise HTTPException(409, "this worker's config file has not been taken over")
    offered = dict(agent.offer or {})
    names, renamed = offered.get("accepted"), offered.get("renamed")
    listed = set(names) if isinstance(names, list) else set()
    renamed = renamed if isinstance(renamed, dict) else {}
    sent = {
        name: value
        for name, value in body.values.items()
        if name in listed and edgeconf.NAME.match(name) and 0 < len(value) <= edgeconf.MAX_VALUE
    }
    wanted = {target: value for name, value in sent.items() for target in renamed.get(name, [name])}
    try:
        kept = secrets.load(fresh=True)
        new = {name: value for name, value in wanted.items() if name not in kept}
        if new:
            secrets.update(new)
    except (EdgeSecretsError, ValueError) as exc:
        log.warning("a config file's values not kept", extra={"error": str(exc)})
        raise HTTPException(503, "the edge's secret values could not be written") from exc
    same = (n for n, v in sent.items() if n not in renamed and kept.get(n, v) == v)
    return ValuesOut(kept=sorted(same))


@router.get("/cameras", response_model=CamerasOut)
def cameras(
    priorities: str = "",
    session: Session = Depends(get_session),  # noqa: B008
    secrets: EdgeSecrets = Depends(get_edge_secrets),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
) -> CamerasOut:
    """The cameras this worker is to run, each with its settings and the values it needs.

    A worker runs what is listed and nothing else: a camera onboarded in the
    UI starts at the next poll, a disabled one stops, and one no longer
    listed (given to another worker) stops and is forgotten. Cameras that any
    worker may run are shared out here (``queries.cameras_for``). A camera
    deleted from this agent is listed as disabled, so a worker started from
    a config file that still has it stops running it.

    ``priorities=5`` says the worker knows all five camera priorities. One that
    does not say so refuses a camera set to ``very_high`` or ``very_low``, so it
    is sent ``high`` or ``low`` in their place.
    """
    values = _edge_values(secrets)
    now = datetime.now(tz=UTC)
    rows = queries.cameras_for(session, agent.id, now=now, live_s=edgeconf.LIVE_S)
    others = bool(queries.live_agents(session, now, edgeconf.LIVE_S) - {agent.id})
    listed = [
        CameraOut(
            id=row.id,
            enabled=row.enabled,
            source=row.source,
            config=_known_priority(row.edge_config(), all_five=priorities == "5"),
            # Only a camera onboarded in the UI names values of the API's: a
            # row a heartbeat made (from an edge config file, or a made-up
            # id) names only the default prefix, and must not be sent it.
            credentials=(
                edgeconf.camera_credentials(row, values)
                if row.source == "ui" and row.enabled
                else {}
            ),
            shared=others and row.agent_id is None,
        )
        for row in rows
    ]
    deleted = queries.deleted_cameras(session, agent.id)
    listed += [CameraOut(id=gone, enabled=False, source="edge", config={}) for gone in deleted]
    return CamerasOut(cameras=listed)


def _known_priority(entry: dict[str, object], *, all_five: bool) -> dict[str, object]:
    """``entry`` with a priority the worker accepts (see :func:`cameras`)."""
    nearest = {"very_high": "high", "very_low": "low"}.get(str(entry.get("priority")))
    return entry if all_five or nearest is None else {**entry, "priority": nearest}


@router.get("/plates", response_model=PlateListsOut)
def plates(
    session: Session = Depends(get_session),  # noqa: B008
    _agent: Agent = Depends(current_agent),  # noqa: B008
) -> PlateListsOut:
    """Hot lists and ignore entries decided in the UI; the edge merges them with hotlist.yaml."""
    hotlists, ignore = queries.plate_lists(session)
    return PlateListsOut(
        hotlists=[HotlistOut(name=n, plates=p, note=note) for n, p, note in hotlists], ignore=ignore
    )


@router.get("/face-hits", response_model=FaceHits)
def face_hits(
    session: Session = Depends(get_session),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
) -> FaceHits:
    """The face hot list alerts this agent is to send (``api.facealerts.pending``).

    For sightings from its own cameras that the worker matched to a person on
    a face hot list. Each is offered at every heartbeat until the agent
    acknowledges it or it is an hour old. It names the person and the list,
    which the pages show to admins only: the agent sends it through its
    alert channels.
    """
    return FaceHits(hits=facealerts.pending(session, agent.id, datetime.now(tz=UTC)))


@router.post("/face-hits/ack", response_model=FaceHitsAcked)
def face_hits_ack(
    body: FaceHitsAck,
    session: Session = Depends(get_session),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
) -> FaceHitsAcked:
    """Mark face hot list alerts sent: the agent has queued them on its channels.

    Only alerts for sightings from the agent's own cameras are marked.
    """
    marked = facealerts.acknowledge(session, agent.id, body.event_ids, datetime.now(tz=UTC))
    return FaceHitsAcked(acknowledged=marked)


@router.post("/uploads", response_model=UploadOut)
def uploads(
    body: UploadRequest,
    storage: Storage = Depends(get_storage),  # noqa: B008
    _agent: Agent = Depends(current_agent),  # noqa: B008
) -> UploadOut:
    """Presigned PUT URLs for an event's images; the edge uploads straight to S3."""
    keys: dict[str, str] = {
        str(name): event_key(body.camera_id, body.started_at, str(body.event_id), name)
        for name in body.files
    }
    urls = {name: storage.presign_put(key) for name, key in keys.items()}
    return UploadOut(urls=urls, keys=keys, expires_in=storage.ttl)


@router.post("/events", response_model=EventOut, status_code=201)
def create_event(
    body: EventIn,
    request: Request,
    *,
    session: Session = Depends(get_session),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
    jobs: JobQueue | NullQueue = Depends(get_jobs),  # noqa: B008
    storage: Storage = Depends(get_storage),  # noqa: B008
) -> EventOut:
    """Store an event. Posting the same event id twice is harmless.

    An event from a deleted camera is dropped along with the images uploaded
    for it, and answered as done so the edge does not keep retrying it.
    """
    if session.get(Event, body.event_id) is not None:
        return EventOut(event_id=body.event_id, created=False)
    if body.kind == "officer" and (body.police is None or body.police.subject != "person"):
        # An officer event is nothing without its verdict; there is no other reason to keep
        # a picture of the person.
        raise HTTPException(status_code=422, detail="an officer event needs a person verdict")
    for name, key in body.keys.items():
        # Only the keys /uploads issued for this event: an agent must not point
        # an event at another object, which deleting the event would remove.
        if name not in IMAGE_NAMES or key != event_key(
            body.camera_id, body.started_at, str(body.event_id), name
        ):
            raise HTTPException(status_code=422, detail=f"key for {name} is not this event's")
    # The camera's row is locked before the deleted ids are read: a delete
    # either waits for this event, which is then kept, or finishes first and
    # the event is dropped here, never stored against a deleted camera.
    camera = session.scalar(
        select(Camera).where(Camera.id == body.camera_id).with_for_update(read=True, key_share=True)
    )
    if queries.deleted_cameras(session, agent.id, [body.camera_id]):
        if body.keys:
            storage.delete(list(body.keys.values()))
        log.info(
            "event dropped, camera deleted",
            extra={"event_id": str(body.event_id), "camera": body.camera_id},
        )
        return EventOut(event_id=body.event_id, created=False)
    if camera is None:
        camera = Camera(id=body.camera_id, agent_id=agent.id, retention_days=30)
        session.add(camera)
    elif camera.deleted_at is not None:
        # Deleted from another agent: this one's camera of the same id takes the row.
        queries.restore_camera(camera).agent_id = agent.id
    expires = body.expires_at or body.ended_at + timedelta(days=camera.retention_days or 30)
    event = Event(
        id=body.event_id,
        camera_id=body.camera_id,
        track_id=body.track_id,
        kind=body.kind,
        started_at=body.started_at,
        ended_at=body.ended_at,
        stream=body.stream,
        frame_seq=body.frame_seq,
        hits=body.hits,
        crop_s3_key=body.keys.get("plate.jpg")
        or body.keys.get("face.jpg")
        or body.keys.get("vehicle.jpg")
        or body.keys.get("person.jpg"),
        frame_s3_key=body.keys.get("frame.jpg"),
        annotated_s3_key=body.keys.get("annotated.jpg"),
        more_s3_keys={name: body.keys[name] for name in MORE_PICTURES if name in body.keys},
        model_versions={**body.model_versions, "motion": body.motion},
        thresholds=body.thresholds,
        expires_at=expires,
    )
    if body.plate is not None:
        event.plate = PlateRead(
            text=body.plate.text,
            normalized=body.plate.normalized,
            confidence=body.plate.ocr_confidence,
            per_char_conf=body.plate.char_confidences,
            reads=body.reads,
        )
    if body.face is not None and body.kind == "person":
        settings = request.app.state.settings
        event.face = FaceMatch(
            identity_id=None,
            similarity=None,
            threshold_used=settings.face_threshold,
            model_version="pending",
            bbox=body.face.box,
            status="pending",
        )
    _attach_police(session, event, body)
    for hit in body.hotlist_hits:
        event.hotlist_hits.append(
            HotlistHit(
                hotlist=hit.hotlist,
                plate=hit.plate,
                matched_normalized=hit.normalized,
                note=hit.note,
                channels=hit.channels,
            )
        )
    session.add(event)
    if event.face is not None and body.keys.get("face.jpg"):
        session.flush()
        jobs.send(
            {
                "type": "face.match",
                "event_id": str(body.event_id),
                "camera_id": body.camera_id,
                "key": body.keys["face.jpg"],
            }
        )
    log.log(
        logging.WARNING if event.police is not None else logging.INFO,
        "event stored" if event.police is None else f"police {event.police.subject} event stored",
        extra={
            "event_id": str(body.event_id),
            "camera": body.camera_id,
            "hits": len(body.hotlist_hits),
            **({"police": event.police.markings or event.police.reason} if event.police else {}),
        },
    )
    return EventOut(event_id=body.event_id, created=True)


def _attach_police(session: Session, event: Event, body: EventIn) -> None:
    """Store the police verdict, if any, and tag the event so search and the tag pages find it.

    The edge's verdict (a marking read, flashing blue lights, a uniform)
    comes first; without one, a sighting whose plate the edge read as a
    State Police or a public plate, or whose plate an admin tagged
    ``police``, is a police vehicle sighting for that. A verdict whose
    subject does not belong on this kind of event is dropped, and a face
    verdict needs a face.
    """
    police: PoliceIn | None = body.police
    if police is not None and (
        police_rules.SUBJECT_KINDS[police.subject] != body.kind
        or (police.subject == "face" and event.face is None)
    ):
        police = None
    if police is None:
        plate = event.plate
        if plate is None:
            return
        tagged = police_rules.plate_is_police(session, plate.normalized)
        seen = body.plate_class
        if seen is not None:
            # First, so the verdict rests on the plate itself and outlives an admin's tag.
            police_rules.mark_government_plate(
                event,
                seen.kind,
                score=seen.confidence,
                reads=[r.model_dump() for r in seen.reads],
                police=seen.police
                and not police_rules.plate_is_not_police(session, plate.normalized),
            )
        if tagged:
            police_rules.mark_police_plate(event)
        return
    event.police = PoliceMatch(
        score=police.score,
        reason=police.reason,
        markings=police.markings,
        reads=[r.model_dump() for r in police.reads],
        lights=police.lights.model_dump(),
        appearance=police.appearance.model_dump() if police.appearance is not None else None,
        vehicle=(police.person or police.vehicle).model_dump(),
        subject=police.subject,
        looks={look: seen.model_dump() for look, seen in police.looks.items()}
        if police.looks is not None
        else None,
        person_event_id=police.person_event,
    )
    police_rules.tag_on_arrival(event)


CAMERA_ID = r"^[a-z0-9][a-z0-9-]{0,62}$"
"""A camera id as the heartbeat and the onboarding form accept it."""


def _problem(status: int, reason: str, message: str, **headers: str) -> HTTPException:
    """An error the edge maps back to the SDM client's exceptions by ``reason``."""
    return HTTPException(
        status_code=status, detail={"reason": reason, "message": message}, headers=headers or None
    )


ACCOUNT_CAMERAS = {"nest": "Nest", "ring": "Ring"}
"""Adapters whose cameras belong to an account connected in the UI, with their names."""


def _account_device(
    session: Session, agent: Agent, camera_id: str, adapter: str, *, running: bool
) -> str:
    """The device ID behind one of this agent's onboarded Nest or Ring cameras.

    Only cameras an admin onboarded in the UI qualify: the device ID comes
    from the registry, never from the edge, so an agent key is given the
    devices an admin picked and nothing else on the account.

    Args:
        session: Database session.
        agent: The calling agent.
        camera_id: Camera the edge is running.
        adapter: ``nest`` or ``ring``.
        running: Whether the call starts or keeps a session (refused for a
            disabled camera); stopping one is always allowed.

    Raises:
        HTTPException: 404 if no such camera of that kind is this agent's (or
            unassigned), 409 if it is disabled or was not onboarded in the UI.
    """
    kind = ACCOUNT_CAMERAS[adapter]
    camera = session.get(Camera, camera_id)
    if (
        camera is None
        or camera.deleted_at is not None
        or camera.adapter != adapter
        or camera.agent_id not in {None, agent.id}
    ):
        raise _problem(404, "NOT_FOUND", f"no {kind} camera {camera_id} for this agent")
    if camera.source != "ui" or not camera.device_id:
        raise _problem(
            409, "NOT_ONBOARDED", f"onboard this {kind} camera in the UI at /cameras/{adapter}"
        )
    if running and not camera.enabled:
        raise _problem(409, "DISABLED", f"camera {camera_id} is disabled")
    return camera.device_id


def _nest_device(session: Session, agent: Agent, camera_id: str, *, running: bool) -> str:
    """The SDM device ID behind one of this agent's onboarded Nest cameras."""
    return _account_device(session, agent, camera_id, "nest", running=running)


def _sdm[T](call: Callable[[], T]) -> T:
    """Run one SDM call, turning failures into errors the edge understands."""
    try:
        return call()
    except NestNotReadyError as exc:
        raise _problem(409, "NOT_CONNECTED", str(exc)) from exc
    except NestStoreError as exc:
        log.exception("nest secret unavailable")
        raise _problem(503, "UNAVAILABLE", "nest credentials unavailable") from exc
    except CameraUnavailableError as exc:
        raise _problem(409, "FAILED_PRECONDITION", str(exc)) from exc
    except HttpError as exc:
        if exc.reason == "RESOURCE_EXHAUSTED":
            raise _problem(
                429, exc.reason, "google throttled the command", **{"Retry-After": "60"}
            ) from exc
        log.warning("google refused an sdm call: %s", exc)
        raise _problem(502, exc.reason or "UPSTREAM", "google refused the call") from exc
    except RuntimeError as exc:
        # The token provider raises RuntimeError when Google refuses the refresh token.
        log.warning("nest token refresh failed: %s", exc)
        raise _problem(502, "UPSTREAM", "google refused the nest grant") from exc


def _audit(
    request: Request, agent: Agent, camera_id: str, action: str, service: str = "nest"
) -> None:
    """One log line per Nest or Ring call, so streaming from an unexpected place stands out."""
    log.info(
        "%s call",
        service,
        extra={
            "agent_id": agent.id,
            "camera": camera_id,
            "action": action,
            "client": request.client.host if request.client else "",
        },
    )


@router.get("/nest/{camera_id}/device", response_model=NestDeviceOut)
def nest_device(
    request: Request,
    response: Response,
    *,
    camera_id: str = PathParam(pattern=CAMERA_ID),
    session: Session = Depends(get_session),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
    nest: NestStore = Depends(get_nest),  # noqa: B008
) -> NestDeviceOut:
    """What Google reports about one onboarded camera; the edge's health check."""
    device_id = _nest_device(session, agent, camera_id, running=False)
    session.commit()  # release the connection before waiting on Google
    _audit(request, agent, camera_id, "device")
    response.headers["Cache-Control"] = "no-store"
    device = _sdm(lambda: nest.device(device_id))
    return NestDeviceOut(
        device_type=device.device_type,
        display_name=device.display_name,
        protocols=list(device.protocols),
        max_resolution=device.max_resolution,
        video_codecs=list(device.video_codecs),
    )


@router.post("/nest/{camera_id}/webrtc/generate", response_model=NestSessionOut)
def nest_generate(
    body: NestOfferIn,
    request: Request,
    *,
    response: Response,
    camera_id: str = PathParam(pattern=CAMERA_ID),
    session: Session = Depends(get_session),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
    nest: NestStore = Depends(get_nest),  # noqa: B008
) -> NestSessionOut:
    """Start a WebRTC session with the edge's offer and return Google's answer.

    The refresh token and access tokens stay in the API; the edge gets the
    SDP answer and the media session ID, which reach this one camera only.
    """
    device_id = _nest_device(session, agent, camera_id, running=True)
    session.commit()
    _audit(request, agent, camera_id, "generate")
    response.headers["Cache-Control"] = "no-store"
    live = _sdm(lambda: nest.generate_webrtc(device_id, body.offer_sdp))
    return NestSessionOut(
        answer_sdp=live.answer_sdp,
        media_session_id=live.media_session_id,
        expires_at=live.expires_at,
    )


@router.post("/nest/{camera_id}/webrtc/extend", response_model=NestSessionOut)
def nest_extend(
    body: NestSessionIn,
    request: Request,
    *,
    response: Response,
    camera_id: str = PathParam(pattern=CAMERA_ID),
    session: Session = Depends(get_session),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
    nest: NestStore = Depends(get_nest),  # noqa: B008
) -> NestSessionOut:
    """Extend a session by another five minutes."""
    device_id = _nest_device(session, agent, camera_id, running=True)
    session.commit()
    _audit(request, agent, camera_id, "extend")
    response.headers["Cache-Control"] = "no-store"
    live = _sdm(lambda: nest.extend_webrtc(device_id, body.media_session_id))
    return NestSessionOut(media_session_id=live.media_session_id, expires_at=live.expires_at)


@router.post("/nest/{camera_id}/webrtc/stop", status_code=204)
def nest_stop(
    body: NestSessionIn,
    request: Request,
    *,
    camera_id: str = PathParam(pattern=CAMERA_ID),
    session: Session = Depends(get_session),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
    nest: NestStore = Depends(get_nest),  # noqa: B008
) -> Response:
    """Stop a session; allowed for a disabled camera so the edge can wind it down."""
    device_id = _nest_device(session, agent, camera_id, running=False)
    session.commit()
    _audit(request, agent, camera_id, "stop")
    _sdm(lambda: nest.stop_webrtc(device_id, body.media_session_id))
    return Response(status_code=204)


def _ring[T](call: Callable[[], T]) -> T:
    """Run one Ring call, turning failures into errors the edge understands."""
    try:
        return call()
    except RingNotReadyError as exc:
        raise _problem(409, "NOT_CONNECTED", str(exc)) from exc
    except RingStoreError as exc:
        log.exception("ring secret unavailable")
        raise _problem(503, "UNAVAILABLE", "ring credentials unavailable") from exc
    except GrantRefusedError as exc:
        raise _problem(
            409, "NOT_CONNECTED", "ring refused the saved sign-in; connect it at /cameras/ring"
        ) from exc
    except RingError as exc:
        log.warning("ring's answer was unusable: %s", exc)
        raise _problem(502, "UPSTREAM", "ring's answer could not be used") from exc
    except HttpError as exc:
        if exc.status == 429:
            raise _problem(
                429, "RESOURCE_EXHAUSTED", "ring throttled the call", **{"Retry-After": "60"}
            ) from exc
        log.warning("ring refused a call: HTTP %s %s", exc.status, exc.reason)
        raise _problem(502, exc.reason or "UPSTREAM", "ring refused the call") from exc


@router.get("/ring/{camera_id}/device", response_model=RingDeviceOut)
def ring_device(
    request: Request,
    response: Response,
    *,
    camera_id: str = PathParam(pattern=CAMERA_ID),
    session: Session = Depends(get_session),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
    ring: RingStore = Depends(get_ring),  # noqa: B008
) -> RingDeviceOut:
    """What Ring reports about one onboarded camera; the edge's health check."""
    device_id = _account_device(session, agent, camera_id, "ring", running=False)
    session.commit()  # release the connection before waiting on Ring
    _audit(request, agent, camera_id, "device", "ring")
    response.headers["Cache-Control"] = "no-store"
    device = _ring(lambda: ring.device(device_id))
    if device is None:
        raise _problem(409, "FAILED_PRECONDITION", "the ring account no longer has this camera")
    return RingDeviceOut(
        name=device.name, kind=device.kind, online=device.online, battery=device.battery
    )


@router.post("/ring/{camera_id}/live", response_model=RingLiveOut)
def ring_live(
    request: Request,
    response: Response,
    *,
    camera_id: str = PathParam(pattern=CAMERA_ID),
    session: Session = Depends(get_session),  # noqa: B008
    agent: Agent = Depends(current_agent),  # noqa: B008
    ring: RingStore = Depends(get_ring),  # noqa: B008
) -> RingLiveOut:
    """A ticket for one live view of an onboarded camera, and the device to ask for.

    The refresh token and access tokens stay in the API. The ticket opens
    Ring's signalling socket, where the edge sets up the live view; Ring
    issues it for the account, not for one camera (see ``api.ring``).
    """
    device_id = _account_device(session, agent, camera_id, "ring", running=True)
    session.commit()
    _audit(request, agent, camera_id, "live", "ring")
    response.headers["Cache-Control"] = "no-store"
    return RingLiveOut(device_id=device_id, ticket=_ring(ring.ticket))
