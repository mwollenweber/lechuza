"""The map page: where a plate, a person or the police were seen over a chosen period.

For signed-in accounts only. The map draws every camera at its
coordinates, which a visitor is never told (``HIDDEN_LOCATION`` in
``api.routes.ui``), so both the page and its data send a visitor to the
sign-in page.

The page is drawn by MapLibre GL JS over a basemap from
``Settings.map_style``, the stack the Retina camera map uses; it gets a
Content-Security-Policy of its own that lets those two hosts in
(``api.main.content_security_policy``). No other page does.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy.orm import Session

from api import mapview, users
from api.auth import get_session
from api.models import User
from api.routes.ui import _page  # pyright: ignore[reportPrivateUsage]

router = APIRouter(tags=["ui"], dependencies=[Depends(users.require_user)])


@router.get("/map", response_class=HTMLResponse)
def map_page(
    request: Request,
    identity: str = "",
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """The map and its controls; the script asks ``/map/sightings`` for what to draw.

    A link may say what to show first, with the query parameters
    ``/map/sightings`` takes: ``/map?subject=plate&q=ABC123``. A person
    named in the link is offered in the dropdown even if unnamed.
    """
    try:
        linked = uuid.UUID(identity) if identity else None
    except ValueError:
        linked = None
    page = _page(
        request,
        session,
        "map.html",
        title="Map",
        people=mapview.people(session, also=linked),
        presets=mapview.PRESETS,
        default_days=mapview.DEFAULT_DAYS,
        map_style=request.app.state.settings.map_style,
    )
    page.headers["Content-Security-Policy"] = request.app.state.map_csp
    return page


@router.get("/map/sightings")
def map_sightings(  # pylint: disable=too-many-arguments
    *,
    subject: str = "plate",
    q: str = "",
    identity: str = "",
    days: int = mapview.DEFAULT_DAYS,
    start: str = "",
    end: str = "",
    exact: bool = False,
    user: User = Depends(users.require_user),  # noqa: B008
    session: Session = Depends(get_session),  # noqa: B008
) -> JSONResponse:
    """The cameras that saw the subject in the period, as GeoJSON (``api.mapview.sightings``).

    ``days`` is one of the preset periods; ``start`` and ``end``, times in
    the display timezone as a ``datetime-local`` input writes them, take
    its place when either is given. A period or a person that cannot be
    read is a 400 that says why. ``exact`` matches ``q`` as a whole plate,
    as the plate page's "on the map" link asks.
    """
    try:
        span = mapview.period(days=days, start=start, end=end)
        identity_id = uuid.UUID(identity) if identity else None
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    found = mapview.sightings(
        session,
        subject=subject if subject in mapview.SUBJECTS else "plate",
        query=q.strip()[:32],
        identity_id=identity_id,
        span=span,
        admin=user.role == "admin",
        exact=exact,
    )
    # What it names is for the account that asked; no proxy or shared cache keeps it.
    return JSONResponse(found, headers={"Cache-Control": "no-store"})
