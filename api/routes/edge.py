"""The edge workers page: who runs the cameras, and what every worker is told.

Admins only. A worker stores nothing but the API's address and its key, so
everything else is decided here: the workers and their keys, the settings
document, the secret values, and (once) what an edge config file held.
"""

from __future__ import annotations

import contextlib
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
from api.models import Camera
from api.routes.ui import _page

router = APIRouter(tags=["ui"], dependencies=[Depends(users.require_admin)])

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
