"""The edge workers page: who runs the cameras, and what every worker is told.

Admins only. A worker stores nothing but the API's address and its key, so
everything else is decided here: the workers and their keys, the settings
document, the secret values, and (once) what an edge config file held.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import func, select
from sqlalchemy.exc import StatementError
from sqlalchemy.orm import Session

from api import agents, edgeconf, queries, users
from api.auth import get_session
from api.edgeconf import EdgeSecrets, EdgeSecretsError
from api.models import Agent, Camera
from api.routes.ui import _page

router = APIRouter(tags=["ui"], dependencies=[Depends(users.require_admin)])

OFFER_PARTS = ("settings", "cameras", "names")
"""What a worker's offer of its config file holds (``api.offers.OfferIn``)."""

CAMERA_COLUMNS = (
    "name", "retention_days", "main_stream", "host", "rtsp_port", "http_port", "channel",
    "credentials_env", "sub_url_env", "main_url_env", "device_id", "video_id", "max_height",
    "page", "cam",
)  # fmt: skip
"""Keys of an edge config camera entry that are columns of the camera row as they stand."""


def camera_fields(entry: dict[str, object]) -> dict[str, object]:
    """A camera entry of an edge config file as the fields of a camera row.

    What has no column (zones, detection, ALPR, face and police settings) is
    kept in ``settings`` and sent back to the edge as it was.

    Raises:
        ValueError: If the entry has no usable id or adapter.
    """
    camera_id = entry.get("id")
    if not isinstance(camera_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", camera_id):
        msg = "cameras: every camera needs an id of lower-case letters, digits and dashes"
        raise ValueError(msg)
    adapter = entry.get("adapter")
    if adapter not in ("dahua", "generic", "nest", "ring", "earthcam", "youtube"):
        msg = f"{camera_id}: adapter must be dahua, generic, nest, ring, earthcam or youtube"
        raise ValueError(msg)
    place = entry.get("location")
    place = place if isinstance(place, dict) else {}
    analytics = entry.get("analytics")
    analytics = analytics if isinstance(analytics, dict) else {}
    public = adapter in ("earthcam", "youtube")
    fields: dict[str, object] = {
        "id": camera_id,
        "adapter": adapter,
        "location": str(place.get("description") or ""),
        "lat": place.get("lat"),
        "lon": place.get("lon"),
        "analytics_alpr": bool(analytics.get("alpr", False)),
        "analytics_face": bool(analytics.get("face", not public)),
        "analytics_police": bool(analytics.get("police", True)),
    }
    fields.update({k: entry[k] for k in CAMERA_COLUMNS if entry.get(k) is not None})
    used = {"id", "adapter", "location", "analytics", *CAMERA_COLUMNS}
    fields["settings"] = {k: v for k, v in entry.items() if k not in used}
    return fields


def _used(session: Session) -> dict[str, list[str]]:
    """What refers to each secret value's name: cameras kept here, and the alert channels."""
    used: dict[str, list[str]] = {}
    for cam in session.scalars(select(Camera).where(Camera.deleted_at.is_(None))):
        if cam.source != "ui":
            # Still run from a config file: its values are in that edge's own .env.
            continue
        for name in edgeconf.camera_names(cam):
            used.setdefault(name, []).append(cam.name or cam.id)
    for name in edgeconf.alert_names(queries.edge_settings(session)):
        used.setdefault(name, []).append("alerts")
    return used


def _running(session: Session) -> dict[str | None, int]:
    """How many enabled cameras each worker has; under None, those waiting for one."""
    held = func.coalesce(Camera.agent_id, Camera.runner_id)  # pylint: disable=assignment-from-no-return
    counted = session.execute(
        select(held, func.count()).where(Camera.deleted_at.is_(None), Camera.enabled).group_by(held)
    )
    return {row[0]: row[1] for row in counted}


def _render(  # pylint: disable=too-many-arguments
    request: Request,
    session: Session,
    secrets: EdgeSecrets,
    *,
    error: str = "",
    note: str = "",
    new_key: tuple[str, str] | None = None,
    typed: str | None = None,
) -> HTMLResponse:
    try:
        names, values_error = sorted(secrets.load(fresh=True)), ""
    except EdgeSecretsError as exc:
        names, values_error = [], str(exc)
    used = _used(session)
    running = _running(session)
    return _page(
        request,
        session,
        "edge.html",
        title="Edge workers",
        workers=queries.agents(session),
        offers=_offers(session),
        live=queries.live_agents(session, datetime.now(tz=UTC), edgeconf.LIVE_S),
        running=running,
        unassigned=running.get(None, 0),
        live_s=edgeconf.LIVE_S,
        settings_text=typed
        if typed is not None
        else json.dumps(queries.edge_settings(session), indent=2),
        names=names,
        used=used,
        missing=sorted(set(used) - set(names)) if not values_error else [],
        values_error=values_error,
        secret_id=secrets.secret_id,
        api_url=str(request.base_url).rstrip("/"),
        error=error,
        note=note,
        new_key=new_key,
    )


def _offers(session: Session) -> list[dict[str, object]]:
    """The config files workers still run from and offer to hand over, for the page."""
    offers: list[dict[str, object]] = []
    for worker in queries.agents(session):
        offer = worker.offer
        if not isinstance(offer, dict) or worker.offer_taken_at is not None:
            continue
        cameras = offer.get("cameras")
        offers.append(
            {
                "worker": worker.id,
                "cameras": [
                    str(c.get("id", "?"))
                    for c in (cameras if isinstance(cameras, list) else [])
                    if isinstance(c, dict)
                ],
                "fingerprint": _fingerprint(offer),
                "settings": json.dumps(offer.get("settings") or {}, indent=2),
                "entries": json.dumps(cameras if isinstance(cameras, list) else [], indent=2),
                "names": offer.get("names") or [],
            }
        )
    return offers


def _fingerprint(offer: dict[str, object]) -> str:
    """What an offer holds, in a few characters: the page's button names the offer it shows."""
    body = json.dumps({k: offer.get(k) for k in OFFER_PARTS}, sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def _filled_in(kept: dict[str, object], offered: object) -> dict[str, object]:
    """The settings document with what a config file sets and the document does not.

    The document is every worker's, so what it already says stays; the file's
    settings fill in the rest, and its alert channels are taken when the
    document has none. The worker's name stays the worker's own.
    """
    offered = offered if isinstance(offered, dict) else {}
    merged = dict(kept)
    for section in edgeconf.SECTIONS:
        theirs, ours = offered.get(section), kept.get(section)
        if section == "alerts":
            if not ours and theirs:
                merged[section] = theirs
            continue
        if not isinstance(theirs, dict):
            continue
        theirs = {k: v for k, v in theirs.items() if (section, k) != ("agent", "name")}
        if theirs:
            merged[section] = {**theirs, **(ours if isinstance(ours, dict) else {})}
    return merged


def _secrets(request: Request) -> EdgeSecrets:
    return request.app.state.edge_secrets  # type: ignore[no-any-return]


@router.get("/edge", response_class=HTMLResponse)
def edge_page(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """The workers, the settings they run on, and the names of the values they are sent."""
    return _render(request, session, _secrets(request))


@router.post("/edge/workers", response_class=HTMLResponse)
def worker_add(
    request: Request,
    worker_id: str = Form(),
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """Add a worker and show its key, once: only its hash is kept."""
    worker_id = worker_id.strip().lower()
    try:
        key = agents.create_agent(session, worker_id)
    except ValueError as exc:
        return _render(request, session, _secrets(request), error=str(exc))
    session.flush()
    return _render(request, session, _secrets(request), new_key=(worker_id, key))


@router.post("/edge/workers/{worker_id}/delete", response_model=None)
def worker_delete(
    request: Request,
    worker_id: str,
    session: Session = Depends(get_session),  # noqa: B008
) -> Response:
    """Remove a worker: its key stops working and the cameras it shares go to the others.

    A worker that cameras are pinned to is not removed. Removing it would make
    them cameras any worker runs, and another worker would be sent their
    sign-ins for a network it most likely cannot reach.
    """
    pinned = list(
        session.scalars(
            select(Camera.id)
            .where(Camera.agent_id == worker_id, Camera.deleted_at.is_(None))
            .order_by(Camera.id)
        )
    )
    if pinned:
        error = (
            f"{worker_id} still runs {', '.join(pinned)}, which only it may run. "
            "Pick another worker for them on their pages, or delete them, then remove it."
        )
        return _render(request, session, _secrets(request), error=error)
    with contextlib.suppress(ValueError):
        agents.delete_agent(session, worker_id)
    return RedirectResponse("/edge", status_code=303)


@router.post("/edge/workers/{worker_id}/takeover", response_model=None)
def worker_takeover(
    request: Request,
    worker_id: str,
    offer: str = Form(default=""),
    session: Session = Depends(get_session),  # noqa: B008
) -> Response:
    """Take over the config file a worker still runs from, as the worker offered it.

    ``offer`` is the fingerprint of the offer the page showed: a worker may
    offer another at any heartbeat, and only what the admin saw is taken.

    Its cameras become cameras kept here, run by that worker only, and its
    settings fill in what the settings document does not say. The worker
    learns of it at its next heartbeat: it sends the secret values the file
    named and starts again without the file. Nothing is kept if any part is
    refused.
    """
    secrets = _secrets(request)
    worker = session.get(Agent, worker_id)
    if worker is None or not isinstance(worker.offer, dict) or worker.offer_taken_at is not None:
        return _render(request, session, secrets, error=f"{worker_id}: no config file to take over")
    if offer != _fingerprint(worker.offer):
        error = (
            f"{worker_id}: its config file is not the one this page showed."
            " Look at what it offers now, then take it over."
        )
        return _render(request, session, secrets, error=error)
    try:
        cameras, left = _take_offer(session, secrets, worker)
    except (ValueError, EdgeSecretsError) as exc:
        session.rollback()
        return _render(request, session, secrets, error=f"take over {worker_id}: {exc}")
    note = (
        f"Took over {worker_id}'s config file: {cameras} cameras. At its next heartbeat the"
        " worker sends the passwords the file named and starts again without the file."
    )
    if left:
        note += " Left out: " + "; ".join(left) + "."
    return _render(request, session, secrets, note=note)


def _take_offer(session: Session, secrets: EdgeSecrets, worker: Agent) -> tuple[int, list[str]]:
    """Keep what a worker's offer holds and mark it taken over.

    The offer is kept with ``renamed`` (``_own_cameras``) and ``accepted``:
    the names of the values the worker may then send, which are those the
    cameras and alert channels taken from it refer to and no others.

    Returns:
        How many cameras were kept, and what was left out and why.

    Raises:
        ValueError: If any part is refused; the caller rolls back.
        EdgeSecretsError: If the values kept here could not be read.
    """
    offer = dict(worker.offer or {})
    kept = set(secrets.load(fresh=True)) | _named_here(session)
    entries, renamed, left = _own_cameras(session, worker.id, offer.get("cameras"), kept)
    settings, alerts_left = _own_alerts(offer.get("settings"), kept)
    # Under the worker's own names for them: those it still uses, and those changed.
    given = {name for names in renamed.values() for name in names}
    accepted = {n for e in entries if isinstance(e, dict) for n in _entry_names(e)} - given
    accepted |= set(renamed)
    before = queries.edge_settings(session)
    if alerts_left:
        left.append("its alert channels, which name values already kept here")
    elif not before.get("alerts"):
        accepted |= edgeconf.alert_names(settings) if settings.get("alerts") else set()
    document = {"settings": _filled_in(before, settings), "cameras": entries}
    cameras = _take_over(session, secrets, document, worker.id)[0]
    worker.offer = {**offer, "renamed": renamed, "accepted": sorted(accepted)}
    worker.offer_taken_at = datetime.now(tz=UTC)
    return cameras, left


def _named_here(session: Session) -> set[str]:
    """The value names the cameras kept here and the alert channels refer to.

    A name counts as another's from when something refers to it, not from when
    its value is kept: a worker sends its values at the heartbeat after its
    file was taken over, and another's may be taken over before that.
    """
    names = edgeconf.alert_names(queries.edge_settings(session))
    for camera in session.scalars(
        select(Camera).where(Camera.source == "ui", Camera.deleted_at.is_(None))
    ):
        names.update(edgeconf.camera_names(camera))
    return names


def _entry_names(entry: dict[str, object]) -> tuple[str, ...]:
    """The value names a camera entry of an edge config file refers to."""
    if entry.get("adapter") == "dahua":
        env = str(entry.get("credentials_env") or "DAHUA")
        return (f"{env}_USER", f"{env}_PASS")
    if entry.get("adapter") == "generic":
        return tuple(str(entry[k]) for k in ("sub_url_env", "main_url_env") if entry.get(k))
    return ()


def _own_cameras(
    session: Session, worker_id: str, offered: object, kept: set[str]
) -> tuple[list[object], dict[str, list[str]], list[str]]:
    """The cameras of a worker's offer, so that taking them gives the worker nothing of another's.

    The offer is the worker's word, checked by its key alone. A camera it
    lists must not be one kept here already, or another worker's. And a value
    name it refers to that is already ``kept`` or named here is another site's: the camera
    is pointed at names of its own (``edgeconf.camera_prefix``), which the
    worker's values are then kept under, so it is never sent the other value.

    A camera an admin deleted stays deleted, and one already kept here for
    this worker (from a file it offered before) stays as it is: both are
    left out, so the rest of the file can still be taken.

    Returns:
        The camera entries to keep, for each name that was changed the names
        the worker's value of it goes under, and what was left out and why.

    Raises:
        ValueError: If a camera is not the worker's to hand over.
    """
    entries: list[object] = []
    renamed: dict[str, list[str]] = {}
    left: list[str] = []
    for entry in offered if isinstance(offered, list) else []:
        camera_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(entry, dict) or not isinstance(camera_id, str):
            # Refused for what it is when the cameras are kept.
            entries.append(entry)
            continue
        row = session.get(Camera, camera_id)
        if row is not None and row.deleted_at is not None:
            left.append(f"{camera_id}, which was deleted here")
            continue
        if row is not None and row.source == "ui":
            if row.agent_id != worker_id:
                msg = f"{camera_id}: already a camera kept here"
                raise ValueError(msg)
            left.append(f"{camera_id}, which is already kept here as its page has it")
            continue
        if row is not None and row.agent_id not in (None, worker_id):
            msg = f"{camera_id}: a camera of worker {row.agent_id}"
            raise ValueError(msg)
        entries.append(_own_entry(entry, edgeconf.camera_prefix(camera_id), kept, renamed))
    return entries, renamed, left


def _own_entry(
    entry: dict[str, object], prefix: str, kept: set[str], renamed: dict[str, list[str]]
) -> dict[str, object]:
    """A camera entry pointed at names under ``prefix`` for any value name already ``kept``.

    ``renamed`` gains, for each name changed, the name the worker's value goes under.

    Raises:
        ValueError: If a name under ``prefix`` is kept already too.
    """
    entry = dict(entry)
    changes: dict[str, str] = {}
    if entry.get("adapter") == "dahua":
        env = str(entry.get("credentials_env") or "DAHUA")
        if {f"{env}_USER", f"{env}_PASS"} & kept:
            # Both or neither: a sign-in is not split between two sites' names.
            changes = {f"{env}_{part}": f"{prefix}_{part}" for part in ("USER", "PASS")}
            entry["credentials_env"] = prefix
    elif entry.get("adapter") == "generic":
        for key, suffix in (("sub_url_env", "SUB_URL"), ("main_url_env", "MAIN_URL")):
            name = entry.get(key)
            if isinstance(name, str) and name in kept:
                changes[name] = entry[key] = f"{prefix}_{suffix}"
    for name, given in changes.items():
        if given in kept:
            msg = f"{given} is already kept here; remove that value first"
            raise ValueError(msg)
        renamed.setdefault(name, []).append(given)
    return entry


def _own_alerts(offered: object, kept: set[str]) -> tuple[dict[str, object], bool]:
    """A worker's offered settings, without alert channels that name a value already kept here.

    Every worker is sent the values the alert channels name, so a channel
    from an offer must not name one that is another's.

    Returns:
        The settings to fill in from, and whether the alert channels were left out.
    """
    settings = dict(offered) if isinstance(offered, dict) else {}
    if settings.get("alerts") and edgeconf.alert_names(settings) & kept:
        del settings["alerts"]
        return settings, True
    return settings, False


@router.post("/edge/settings", response_model=None)
def settings_save(
    request: Request,
    settings: str = Form(default=""),
    session: Session = Depends(get_session),  # noqa: B008
) -> Response:
    """Replace the settings document; every worker restarts on it within a heartbeat."""
    try:
        document = edgeconf.check_settings(json.loads(settings or "{}"))
    except ValueError as exc:
        error = f"settings: not JSON ({exc})" if isinstance(exc, json.JSONDecodeError) else str(exc)
        return _render(request, session, _secrets(request), error=error, typed=settings)
    queries.set_edge_settings(session, document)
    return RedirectResponse("/edge", status_code=303)


@router.post("/edge/values", response_model=None)
def value_save(
    request: Request,
    name: str = Form(),
    value: str = Form(default=""),
    session: Session = Depends(get_session),  # noqa: B008
) -> Response:
    """Set one secret value by name, or remove it when the value is empty."""
    try:
        _secrets(request).update({name.strip(): value or None})
    except (ValueError, EdgeSecretsError) as exc:
        return _render(request, session, _secrets(request), error=str(exc))
    return RedirectResponse("/edge", status_code=303)


def _own_names(fields: dict[str, object], values: dict[str, str], kept: dict[str, str]) -> bool:
    """Give a camera names of its own for any of its values another site already keeps.

    Every site's values share one namespace, and sites set up from the same
    example all call their sign-in ``DAHUA_USER`` and ``DAHUA_PASS``. A second
    site's must not replace the first's: the camera is pointed at copies
    under its own prefix (``edgeconf.camera_prefix``) instead.

    Returns:
        Whether any name was changed.
    """

    def clashes(name: object) -> bool:
        return (
            isinstance(name, str)
            and name in values
            and kept.get(name, values[name]) != values[name]
        )

    prefix = edgeconf.camera_prefix(str(fields["id"]))
    changed = False
    if fields["adapter"] == "dahua":
        env = str(fields.get("credentials_env") or "DAHUA")
        if clashes(f"{env}_USER") or clashes(f"{env}_PASS"):
            for part in ("USER", "PASS"):
                if f"{env}_{part}" in values:
                    values[f"{prefix}_{part}"] = values[f"{env}_{part}"]
            fields["credentials_env"] = prefix
            changed = True
    if fields["adapter"] == "generic":
        for key, suffix in (("sub_url_env", "SUB"), ("main_url_env", "MAIN")):
            name = fields.get(key)
            if clashes(name):
                values[f"{prefix}_{suffix}"] = values[str(name)]
                fields[key] = f"{prefix}_{suffix}"
                changed = True
    return changed


def _take_over(
    session: Session, secrets: EdgeSecrets, data: object, pin: str | None
) -> tuple[int, int, int]:
    """Keep an exported edge config: its cameras, settings and values.

    A value whose name another site already keeps with a different value is
    never replaced: a camera that uses it is given names of its own
    (``_own_names``), and anything else that uses it is refused.

    Returns:
        How many cameras and values were kept, and how many cameras were
        given names of their own.

    Raises:
        ValueError: If any part is refused; the caller rolls back.
        EdgeSecretsError: If the values could not be written.
    """
    if not isinstance(data, dict):
        msg = "paste what `edge export` printed: a JSON object"
        raise ValueError(msg)
    settings = edgeconf.check_settings(data.get("settings") or {})
    entries = data.get("cameras") or []
    values = data.get("values") or {}
    if not isinstance(entries, list) or not isinstance(values, dict):
        msg = "cameras is a list and values an object"
        raise ValueError(msg)
    if pin is not None and pin not in {a.id for a in queries.agents(session)}:
        msg = "no such worker"
        raise ValueError(msg)
    values = {str(k): str(v) for k, v in values.items()}
    cameras = [camera_fields(entry if isinstance(entry, dict) else {}) for entry in entries]
    renamed = _values_to_keep(cameras, values, secrets.load(fresh=True) if values else {}, settings)
    for fields in cameras:
        queries.import_camera(session, {**fields, "agent_id": pin})
    if settings:
        queries.set_edge_settings(session, settings)
    try:
        session.flush()
    except StatementError as exc:
        # A value of the wrong kind, such as a port that is not a number.
        msg = f"a camera has a value the database cannot keep ({type(exc.orig).__name__})"
        raise ValueError(msg) from exc
    if values:
        secrets.update(values)
    return len(entries), len(values), renamed


def _values_to_keep(
    cameras: list[dict[str, object]],
    values: dict[str, str],
    kept: dict[str, str],
    settings: dict[str, object],
) -> int:
    """Leave in ``values`` only what may be written beside the values already ``kept``.

    Cameras whose names clash are given their own (``_own_names``); a
    clashing name nothing refers to any longer is dropped.

    Returns:
        How many cameras were given names of their own.

    Raises:
        ValueError: If a clashing name is still referred to, as by an alert.
    """
    renamed = sum(_own_names(fields, values, kept) for fields in cameras)
    referred = {n for f in cameras for n in _referred(f)} | edgeconf.alert_names(settings)
    for name in [n for n in values if kept.get(n, values[n]) != values[n] and n not in referred]:
        del values[name]
    clash = sorted(n for n in values if kept.get(n, values[n]) != values[n])
    if clash:
        msg = (
            f"{', '.join(clash)}: already kept with another value, by another site;"
            " rename them in what you paste, and where the settings refer to them"
        )
        raise ValueError(msg)
    return renamed


def _referred(fields: dict[str, object]) -> tuple[str, ...]:
    """The value names an imported camera's fields refer to."""
    if fields["adapter"] == "dahua":
        env = str(fields.get("credentials_env") or "DAHUA")
        return (f"{env}_USER", f"{env}_PASS")
    if fields["adapter"] == "generic":
        return tuple(str(fields[k]) for k in ("sub_url_env", "main_url_env") if fields.get(k))
    return ()


@router.post("/edge/import", response_model=None)
def config_import(
    request: Request,
    document: str = Form(),
    worker_id: str = Form(default=""),
    session: Session = Depends(get_session),  # noqa: B008
) -> Response:
    """Take over what an edge config file held, as ``edge export`` printed it.

    Its cameras become cameras onboarded here (and stop being the file's),
    its settings replace the settings document, and its values are added to
    the secret values. Nothing is kept if any part is refused.
    """
    secrets = _secrets(request)
    try:
        cameras, values, renamed = _take_over(
            session, secrets, json.loads(document), worker_id or None
        )
    except (ValueError, EdgeSecretsError) as exc:
        session.rollback()
        error = f"not JSON ({exc})" if isinstance(exc, json.JSONDecodeError) else str(exc)
        return _render(request, session, secrets, error=f"import: {error}")
    note = f"Imported {cameras} cameras and {values} values."
    if renamed:
        note += (
            f" {renamed} cameras were given value names of their own: another site"
            " already keeps theirs."
        )
    return _render(request, session, secrets, note=note)
