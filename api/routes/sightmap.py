"""The map page: where a plate, a person or the police were seen over a chosen period.

Anyone may open it, as with the other pages. What differs is what it shows
and where the cameras are drawn. An admin may map plates, faces or the
police; anyone else may map the police only (``_subjects``): where one
plate or one person was seen, place by place, is an admin's to look up.
A visitor's police are the police at work; an account's are every police
sighting (``api.police.sighting``).
A signed-in account sees each camera at its coordinates. A
visitor is never told those (``HIDDEN_LOCATION`` in ``api.routes.ui``):
their cameras are drawn at the nearest point of a grid about a kilometre
apart, with no location named (``api.mapview.grid_point``), and their
period reaches back only as far as a visitor's search does. All of it is
decided here, by the server; the page is sent nothing more.

The page is drawn by MapLibre GL JS over a basemap from
``Settings.map_style``, the stack the Retina camera map uses; it gets a
Content-Security-Policy of its own that lets those two hosts in
(``api.main.content_security_policy``). No other page does. It opens on
``Settings.map_center`` whether or not any camera has coordinates.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy.orm import Session

from api import mapview, users
from api.auth import get_session
from api.routes.ui import VISITOR_SEARCH_DAYS, _page  # pyright: ignore[reportPrivateUsage]

router = APIRouter(tags=["ui"])


def _reach(request: Request) -> int | None:
    """How many days back this viewer's map may look; ``None`` for an account, which has no limit.

    The map answers "where was this plate seen", as the search does, so a
    visitor's reaches no further back than a visitor's search.
    """
    return None if users.current_user(request) else VISITOR_SEARCH_DAYS


def _subjects(request: Request) -> tuple[str, ...]:
    """What this viewer's map may show: everything for an admin, the police for anyone else."""
    user = users.current_user(request)
    admin = user is not None and user.role == "admin"
    return mapview.SUBJECTS if admin else mapview.POLICE_SUBJECTS


@router.get("/map", response_class=HTMLResponse)
def map_page(
    request: Request,
    identity: str = "",
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """The map and its controls; the script asks ``/map/sightings`` for what to draw.

    A link may say what to show first, with the query parameters
    ``/map/sightings`` takes: ``/map?subject=plate&q=ABC123``. A person
    named in the link is offered in the dropdown even if unnamed. The
    page of anyone but an admin offers the police only, and lists no people.
    """
    try:
        linked = uuid.UUID(identity) if identity else None
    except ValueError:
        linked = None
    settings = request.app.state.settings
    reach = _reach(request)
    subjects = _subjects(request)
    page = _page(
        request,
        session,
        "map.html",
        title="Map",
        subjects=subjects,
        people=mapview.people(session, also=linked) if "face" in subjects else [],
        presets=mapview.presets(reach),
        default_days=mapview.DEFAULT_DAYS,
        reach_days=reach,
        map_style=settings.map_style,
        map_center=settings.map_center,
    )
    page.headers["Content-Security-Policy"] = request.app.state.map_csp
    return page


@router.get("/map/sightings")
def map_sightings(  # pylint: disable=too-many-arguments
    request: Request,
    *,
    subject: str = "plate",
    q: str = "",
    identity: str = "",
    days: int = mapview.DEFAULT_DAYS,
    start: str = "",
    end: str = "",
    exact: bool = False,
    session: Session = Depends(get_session),  # noqa: B008
) -> JSONResponse:
    """The cameras that saw the subject in the period, as GeoJSON (``api.mapview.sightings``).

    ``days`` is one of the preset periods; ``start`` and ``end``, times in
    the display timezone as a ``datetime-local`` input writes them, take
    its place when either is given. A period or a person that cannot be
    read is a 400 that says why. ``exact`` matches ``q`` as a whole plate,
    as the plate page's "on the map" link asks.

    Anyone but an admin is shown the police whatever ``subject`` asks for,
    and no plate or person is looked up for them. A visitor's police are
    the police at work only, their cameras are at approximate points and
    their period is cut to the days a visitor may look back; a period
    wholly before those is a 400 too.
    """
    user = users.current_user(request)
    try:
        span = mapview.period(days=days, start=start, end=end, reach=_reach(request))
        identity_id = uuid.UUID(identity) if identity else None
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    allowed = _subjects(request)
    if subject not in allowed:
        # An old link, or one to a plate or a person that is an admin's: what this viewer may see.
        subject, q, identity_id, exact = allowed[0], "", None, False
    found = mapview.sightings(
        session,
        subject=subject,
        query=q.strip()[:32],
        identity_id=identity_id,
        span=span,
        admin=user is not None and user.role == "admin",
        exact=exact,
        approximate=user is None,
        off_duty=user is not None,
    )
    # What it says depends on who asked; no proxy or shared cache keeps it.
    return JSONResponse(found, headers={"Cache-Control": "no-store"})
