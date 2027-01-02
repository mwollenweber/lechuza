# pylint: disable=too-many-lines  # 1025 lines; split by page group when next touched
"""HTML pages for people: landing, timeline, search, plate, camera, hot list hits.

Anyone may view these pages; every change (any method other than GET)
needs a signed-in admin, enforced by the router's dependency (see
``api.users``). What a page lists depends on who asks (``api.audience``):
a visitor is shown the police and other law enforcement at work and
nothing else, an account also the police sightings kept off the public
pages and the license plate hot list hits, and an admin everything.
Whatever a viewer is not shown is a 404 for them, by direct link too: a
sighting, its pictures, a person. Hot lists and whatever has been hidden
are for signed-in accounts.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from jinja2 import pass_context
from jinja2.runtime import Context
from pydantic import ValidationError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from api import about as about_facts
from api import analytics, edgeconf, facefilter, images, queries, tags, terms, users
from api import audience as viewers
from api import search as finder
from api.audience import Audience
from api.auth import get_session
from api.edgeconf import EdgeSecretsError
from api.geocode import MAX_ADDRESS, Geocoder, Place
from api.jobs import JobQueue, NullQueue
from api.kept import NotCountedError
from api.localtime import show as show_local
from api.models import Camera, Event, Identity, User
from api.nest import NestAccount, NestNotReadyError, NestStore, NestStoreError
from api.ring import RingAccount, RingNotReadyError, RingStore, RingStoreError
from api.routes.agent import get_jobs, get_nest, get_ring, get_storage
from api.schemas import CameraDetailsForm, CameraForm, CameraSettingsForm
from api.storage import MORE_PICTURES, Storage
from common.nest import auth as nest_auth
from common.nest.http import HttpError
from common.nest.sdm import Device
from common.ring.client import RingAuthError, RingDevice, RingError, TwoFactorRequiredError
from vision.plates import normalize_plate, tidy_plate

log = logging.getLogger(__name__)


def _recount_after_change(
    request: Request,
    _admin: None = Depends(users.writes_need_admin),
) -> None:
    """Have the explanation page's kept counts dropped once a change is committed.

    A change may hide a plate or a person the counts name, and a visitor
    must not go on seeing them until the counts are next due. Every route
    does so unless it says otherwise (``_keeps_counts``). Only an
    admin's request gets this far: a visitor's is sent to the login page
    by ``writes_need_admin``, and must not cost everyone a recount.
    """
    request.state.recount = request.method != "GET"


def _keeps_counts(request: Request) -> None:
    """Leave the kept counts be: the route changes nothing they name.

    For what an administrator does many times in a row (verdicts, tags),
    so that working through the timeline does not cost a recount a click.
    A police verdict does change the stats page's police counts, which
    name no sighting; they follow within ``api.stats.FRESH_S`` seconds.
    """
    request.state.recount = False


router = APIRouter(tags=["ui"], dependencies=[Depends(_recount_after_change)])
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))

# Visitors who are not signed in see the city only. A camera's street-level
# location tells anyone where to find it, and whether one is set at all is
# itself a hint, so every camera reads the same to them. The map is the one
# exception, and a bounded one: it shows a visitor which square of about a
# kilometre a camera with coordinates is in (api.mapview.grid_point).
HIDDEN_LOCATION = "<hidden>, New Orleans, LA"


@pass_context
def _place(context: Context, cam: Camera) -> str:
    """A camera's location as the current viewer may see it."""
    return cam.location if context.get("signed_in") else HIDDEN_LOCATION


templates.env.globals["place"] = _place
# The longest street address the camera forms take (api.geocode).
templates.env.globals["max_address"] = MAX_ADDRESS
# Every page opens on the license banner, which names the version agreed to (api.terms).
templates.env.globals["license_version"] = terms.VERSION
# Every time a page shows is in the display timezone: {{ event.started_at | local }}.
templates.env.filters["local"] = show_local
# A plate was folded onto look-alike characters when normalized != text | tidy;
# a dash or a space dropped from the read is not that.
templates.env.filters["tidy"] = tidy_plate

PAGE_SIZE_COOKIE = "lechuza_page_size"
_CAMERA = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_PLATE = re.compile(r"^[A-Z0-9]{1,16}$")
_IMAGES = {
    "plate.jpg": "crop_s3_key",
    "frame.jpg": "frame_s3_key",
    "annotated.jpg": "annotated_s3_key",
    # Made by the API from the annotated frame (api.images.shrink).
    images.THUMB: "annotated_s3_key",
}


def _audience(request: Request) -> Audience:
    """Who this request's page is for: a visitor, an account or an admin."""
    return viewers.of(users.current_user(request))


def _page(request: Request, session: Session, name: str, **context: object) -> HTMLResponse:
    user = users.current_user(request)
    ga_measurement_id = request.app.state.settings.ga_measurement_id
    # Google Analytics counts visitors only: addresses outside home, which
    # the proxy marks view-only and which never have a session. Accounts'
    # pages name hidden plates and people, and browsing at home, signed in
    # or not, is the owner's own and not traffic.
    # The route's template (/plate/{raw}), not the URL, so no value from the URL is sent.
    route: str | None = getattr(request.scope.get("route"), "path", None)
    visitor = user is None and users.view_only(request)
    ga_id = ga_measurement_id if visitor and analytics.counted(route) else None
    view = (
        analytics.page_view(route, request.url.query)
        if ga_id is not None and route is not None
        else None
    )
    base: dict[str, object] = {
        "user": user,
        "is_admin": user is not None and user.role == "admin",
        # Hot lists and hidden plates and people are for signed-in accounts only.
        "signed_in": user is not None,
        # The proxy refuses view-only addresses the sign-in page, so they get no link to it.
        "can_sign_in": not users.view_only(request),
        "ga_id": ga_id,
        "ga_path": view.path if view else "",
        "ga_title": view.title if view else "",
        # The about page discloses analytics to everyone, the owner included.
        "analytics_on": ga_measurement_id is not None,
        "path": request.url.path + (f"?{request.url.query}" if request.url.query else ""),
        "cameras": context["cameras"] if "cameras" in context else queries.cameras(session),
        "query": "",
        "camera_obj": None,
        "section": "",
        "kind": "",
        "who": "",
        "picked": (),
        "narrowing": "",
        "identities": [],
        "faces": [],
        # Where a street address typed on a camera form is sent; "" when nowhere (api.geocode).
        "geocoder_host": request.app.state.geocoder.host,
        "found": None,
        "accounts": [],
    }
    response = templates.TemplateResponse(request, name, {**base, **context})
    if ga_id is not None:
        # Only a page that loads the tag lets Google's hosts in (api.main);
        # every other response keeps the site's own policy.
        response.headers["Content-Security-Policy"] = request.app.state.analytics_csp
    return response


def _about(request: Request, session: Session) -> HTMLResponse:
    """The explanation page: what the site is, what it collects and what it keeps.

    Every number on it is read from the database or the settings (see
    ``api.about``): the counts are the stats page's, a new sighting is kept
    for its camera's retention, and an unnamed face for the worker's. A
    statement the database contradicts is left off the page, and so is
    one that rests on counts that could not be had: the page is the site's
    front door, and is served without them rather than not at all.
    """
    # Before any query of this page's own, so a visitor's request that waits
    # for the counts holds no database connection meanwhile.
    figures: about_facts.Figures | None = None
    try:
        figures = request.app.state.about.get(session)
    except NotCountedError:
        pass
    except Exception:  # pylint: disable=broad-exception-caught
        # Whatever stopped the count (a statement timeout, most likely) is in the log.
        log.exception("could not count the explanation page's figures")
        session.rollback()  # the failed statement's transaction takes no more queries
    cameras = queries.cameras(session)
    live = about_facts.running(cameras)
    return _page(
        request,
        session,
        "about.html",
        title="About",
        cameras=cameras,
        stats=figures.stats if figures else None,
        window=about_facts.WINDOW_DAYS,
        live=len(live),
        reads=about_facts.reads(live),
        kept_days=about_facts.kept_days(live) if figures and not figures.purge_overdue else None,
        grouping=about_facts.grouping(
            live, labeled_faces=figures.labeled_faces if figures else None
        ),
        unknown_days=request.app.state.settings.unknown_retention_days,
        # The page names the hosts a visitor's browser talks to: the basemap's is a setting.
        map_host=urlsplit(request.app.state.settings.map_style).hostname,
    )


@router.get("/", response_class=HTMLResponse)
def landing(request: Request, session: Session = Depends(get_session)) -> HTMLResponse:  # noqa: B008
    """The explanation page for visitors; the navigation page for a signed-in account.

    A visitor's first question is what the site is, an account's is where
    to go, and an account can still read the explanation at ``/about``.
    """
    user = users.current_user(request)
    if user is None:
        return _about(request, session)
    # As on the timelines: an account that is not an admin gets the police and the hot
    # list hits, and a police sighting labeled a false positive is the admin's alone.
    recent = queries.events(session, limit=5, audience=viewers.of(user))
    hits = queries.hits(session, limit=5)
    face_hits = queries.face_hits(session, limit=5) if user.role == "admin" else []
    return _page(
        request, session, "index.html", title="Home", recent=recent, hits=hits, face_hits=face_hits
    )


@router.get("/about", response_class=HTMLResponse)
def about(request: Request, session: Session = Depends(get_session)) -> HTMLResponse:  # noqa: B008
    """What the site is and why it exists, for anyone."""
    return _about(request, session)


def _after(session: Session, raw: str) -> Event | None:
    """The event a page starts after: the last one of the page before it.

    None for the first page, and for an event deleted since the link was
    made, which sends the reader back to the newest sightings.
    """
    if not raw:
        return None
    try:
        return session.get(Event, uuid.UUID(raw))
    except ValueError as exc:
        raise HTTPException(400) from exc


def _page_size(request: Request) -> int:
    """Cards on a page for this viewer: a signed-in account's choice, else the default.

    The choice is kept in a cookie (set by ``/account/page-size``), so it
    belongs to the browser and needs no sign-in to read back; a visitor
    who is not signed in always gets the default.
    """
    if users.current_user(request) is None:
        return queries.PAGE_SIZE
    try:
        chosen = int(request.cookies.get(PAGE_SIZE_COOKIE, ""))
    except ValueError:
        return queries.PAGE_SIZE
    return chosen if chosen in queries.PAGE_SIZES else queries.PAGE_SIZE


def _one_page(
    request: Request, rows: list[Event], base: str, after: Event | None, *, police: bool = False
) -> dict[str, object]:
    """Template context for one page of cards, from a query for one row more than fits.

    ``base`` is the view's first page, with a query string. The header's
    counts cover the cards on the page: counting a whole timeline would
    cost a scan of it on every view. On the police view (``police``) they
    measure the edge's police detector, not the plate reader: only the
    sightings the edge judged police count, Police as correct and Not
    police as wrong. A sighting that is police because its plate is tagged
    takes plate verdicts and says nothing about the detector.
    """
    size = _page_size(request)
    more = len(rows) > size
    rows = rows[:size]
    if police:
        judged = [e for e in rows if e.police is not None and e.plate is None]
        summary = replace(queries.summarize(judged, "police", "not_police"), events=len(rows))
    else:
        summary = queries.summarize(rows)
    return {
        "page_size": size,
        "page_sizes": queries.PAGE_SIZES,
        "events": rows,
        "summary": summary,
        "newest": base if after else "",
        "older": f"{base}&after={rows[-1].id}" if more else "",
        "back": f"{base}&after={after.id}" if after else base,
    }


def _pickers(request: Request, session: Session, kind: str) -> dict[str, object]:
    """Who a face can be attached to; only an admin's cards have that dropdown."""
    user = users.current_user(request)
    if kind in ("vehicle", "plate", "police") or user is None or user.role != "admin":
        return {}
    return {
        "identities": [i.identity for i in queries.identities(session)],
        "faces": queries.unknown_faces(session, limit=60),
    }


@dataclass(frozen=True)
class _View:
    """A timeline view as understood from its link, with its rows."""

    show: str
    kind: str
    who: str
    """On the police view, a key of ``queries.POLICE_GROUPS``; empty for all and on other views."""
    picked: tuple[str, ...]
    """The cameras the view is narrowed to; empty for every camera."""
    rows: list[Event]
    """One more than a page when there is an older page."""
    start: Event | None

    @property
    def narrowing(self) -> str:
        """The narrowing beyond ``kind`` as a link writes it: ``&who=people&cam=front-gate``."""
        pairs = ([("who", self.who)] if self.who else []) + [("cam", c) for c in self.picked]
        return f"&{urlencode(pairs)}" if pairs else ""


def _timeline(  # pylint: disable=too-many-arguments
    request: Request,
    session: Session,
    *,
    camera_id: str | None,
    kind: str,
    show: str,
    after: str,
    who: str = "",
    cams: Sequence[str] = (),
) -> _View:
    """A timeline view's rows, with ``show``, ``kind`` and the narrowing as understood.

    ``who`` narrows the police view only, to vehicles, to plates or to
    people; any other view ignores it. ``cams`` narrows any view to a set
    of cameras, except a camera's own page. A camera that is not listed is
    dropped from ``cams``. See ``queries.timeline`` for what each view lists.
    """
    if show == "hidden":
        users.require_user(request)
    elif show not in queries.TIMELINE_SHOWS:
        show = "all"
    kind = kind if kind in queries.TIMELINE_KINDS else ""
    who = who if kind == "police" and who in queries.POLICE_GROUPS else ""
    picked: tuple[str, ...] = ()
    if camera_id is None and cams:
        asked = set(cams)
        listed = [c.id for c in queries.cameras(session) if c.id in asked]
        picked = tuple(listed[: queries.MAX_TIMELINE_CAMERAS])
    start = _after(session, after)
    rows = queries.timeline(
        session,
        camera_id=camera_id,
        kind=kind or None,
        show=show,
        before=start,
        limit=_page_size(request) + 1,
        # Everything for an admin; the police, and for an account the hot list hits, for the rest.
        audience=_audience(request),
        who=who or None,
        camera_ids=picked,
    )
    return _View(show, kind, who, picked, rows, start)


@router.get("/license", response_class=PlainTextResponse)
def license_text() -> PlainTextResponse:
    """The license the banner asks every reader to accept, as distributed with the software."""
    text = terms.text()
    if text is None:
        raise HTTPException(404, "the license file is not installed with this copy")
    return PlainTextResponse(text)


_TITLES = {"person": "Faces", "vehicle": "Vehicles", "plate": "License plates", "police": "Police"}
"""The timeline's title by ``kind``."""


@router.get("/timeline", response_class=HTMLResponse)
def timeline(  # pylint: disable=too-many-arguments
    request: Request,
    *,
    camera: str = "",
    show: str = "all",
    kind: str = "",
    after: str = "",
    who: str = "",
    cam: list[str] = Query(default_factory=list),  # noqa: B008
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """A page of events newest first, with verdict buttons.

    ``kind`` narrows to license plates, faces or police (``queries.TIMELINE_KINDS``)
    and each ``cam`` to a camera to keep: ``/timeline?kind=plate&cam=front-gate&cam=side``.
    On the police view, ``who`` is ``vehicles``, ``plates`` or ``people``.
    ``after`` is the last event of the page before this one.
    """
    if camera and not _CAMERA.match(camera):
        raise HTTPException(400)
    view = _timeline(
        request,
        session,
        camera_id=camera or None,
        kind=kind,
        show=show,
        after=after,
        who=who,
        cams=cam,
    )
    kind = view.kind
    base = (
        f"/timeline?show={view.show}"
        + (f"&camera={camera}" if camera else "")
        + (f"&kind={kind}" if kind else "")
        + view.narrowing
    )
    return _page(
        request,
        session,
        "timeline.html",
        title=_TITLES.get(kind, "Timeline"),
        camera=camera or None,
        show=view.show,
        kind=kind,
        who=view.who,
        picked=view.picked,
        narrowing=view.narrowing,
        **_one_page(request, view.rows, base, view.start, police=kind == "police"),
        **_pickers(request, session, kind),
    )


VISITOR_SEARCH_DAYS = 30
"""How far back a visitor's search reaches; a signed-in account's has no limit."""


@router.get("/search", response_class=HTMLResponse)
def search(
    request: Request,
    q: str = "",
    after: str = "",
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """A page of the sightings matching a plate (partial, wildcard or one off), name or tag.

    A visitor's search covers only the last ``VISITOR_SEARCH_DAYS`` days; an
    account's covers everything. Either finds only what its viewer is shown
    (``api.audience``): for anyone but an admin a plate that is not a police
    plate, or on a hot list for an account, matches nothing.
    """
    q = q.strip()[:32]
    start = _after(session, after)
    size = _page_size(request)
    signed_in = users.current_user(request) is not None
    since = None if signed_in else datetime.now(tz=UTC) - timedelta(days=VISITOR_SEARCH_DAYS)
    rows = (
        finder.matching(
            session, q, limit=size + 1, before=start, since=since, audience=_audience(request)
        )
        if q
        else []
    )
    return _page(
        request,
        session,
        "timeline.html",
        title=f"Search: {q}",
        camera=None,
        show="all",
        query=q,
        search_days=None if signed_in else VISITOR_SEARCH_DAYS,
        matched=finder.match_reasons(rows[:size], q),
        **_one_page(request, rows, f"/search?{urlencode({'q': q})}", start),
    )


@router.get("/plate/{raw}", response_class=HTMLResponse)
def plate(request: Request, raw: str, session: Session = Depends(get_session)) -> HTMLResponse:  # noqa: B008
    """The sightings of one plate across cameras that this viewer is shown.

    For anyone but an admin, a plate with none looks like one never seen:
    the page does not say whether the cameras read it.
    """
    normalized = normalize_plate(raw)
    if not _PLATE.match(normalized):
        raise HTTPException(400)
    audience = _audience(request)
    signed_in = audience is not Audience.VISITOR
    rows = queries.sightings(session, normalized, audience=audience)
    # The plate as the camera read it; the tab title and the heading name the
    # same thing, and the folded form the sightings are grouped by comes second.
    text = rows[0].plate.text if rows and rows[0].plate else normalized
    return _page(
        request,
        session,
        "plate.html",
        title=f"Plate {text}",
        normalized=normalized,
        sightings=rows,
        # Rules and tags say the plate is known here: an admin's, or with sightings to show.
        rules=queries.rules_for(session, normalized)
        if audience is Audience.ADMIN or (signed_in and rows)
        else [],
        tags=tags.tags_for_plate(session, normalized) if audience is Audience.ADMIN or rows else [],
        text=text,
        error="",
    )


@router.post("/plate/{raw}/rule")
def plate_rule(
    raw: str,
    *,
    kind: str = Form(),
    hotlist: str = Form(default=""),
    note: str = Form(default=""),
    true_text: str = Form(default=""),
    back: str = Form(default=""),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Hide a plate, add it to a hot list, or mark it as an OCR error, then go back."""
    normalized = normalize_plate(raw)
    if not _PLATE.match(normalized):
        raise HTTPException(400)
    rows = queries.sightings(session, normalized)
    plate_text = rows[0].plate.text if rows and rows[0].plate else normalized
    try:
        queries.add_rule(
            session,
            normalized,
            kind,
            plate=plate_text,
            hotlist=hotlist,
            note=note,
            true_text=true_text,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    back = _back(back, f"/plate/{normalized}")
    return RedirectResponse(back, status_code=303)


@router.post("/plates/rules/{rule_id}/remove")
def plate_rule_remove(
    rule_id: int,
    back: str = Form(default="/plates"),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Undo a rule."""
    try:
        queries.remove_rule(session, rule_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    back = _back(back, "/plates")
    return RedirectResponse(back, status_code=303)


@router.get("/plates", response_class=HTMLResponse, dependencies=[Depends(users.require_admin)])
def plates_page(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """Every plate rule: hidden plates, hot list entries, and errors (admins only).

    The rules name plates that are not police plates, which only an admin
    may look up.
    """
    return _page(
        request, session, "plates.html", title="Plate rules", rules=queries.all_rules(session)
    )


def _camera_or_404(session: Session, camera_id: str) -> Camera:
    if not _CAMERA.match(camera_id):
        raise HTTPException(400)
    cam = next((c for c in queries.cameras(session) if c.id == camera_id), None)
    if cam is None:
        raise HTTPException(404)
    return cam


@router.get("/camera/{camera_id}", response_class=HTMLResponse)
def camera_page(  # pylint: disable=too-many-arguments
    request: Request,
    camera_id: str,
    *,
    show: str = "all",
    kind: str = "",
    after: str = "",
    who: str = "",
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """A camera's default view: its timeline, a page at a time."""
    cam = _camera_or_404(session, camera_id)
    view = _timeline(
        request, session, camera_id=camera_id, kind=kind, show=show, after=after, who=who
    )
    show, kind, rows, start = view.show, view.kind, view.rows, view.start
    base = f"/camera/{camera_id}?show={show}" + (f"&kind={kind}" if kind else "") + view.narrowing
    return _page(
        request,
        session,
        "timeline.html",
        title=cam.name or cam.id,
        camera=camera_id,
        camera_obj=cam,
        section="timeline",
        show=show,
        kind=kind,
        who=view.who,
        narrowing=view.narrowing,
        **_one_page(request, rows, base, start, police=kind == "police"),
        **_pickers(request, session, kind),
    )


@router.get("/camera/{camera_id}/plates", response_class=HTMLResponse)
def camera_plates(
    request: Request,
    camera_id: str,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """The plates one camera has seen, among the sightings this viewer is shown."""
    cam = _camera_or_404(session, camera_id)
    return _page(
        request,
        session,
        "camera_plates.html",
        title=f"{cam.name or cam.id}: plates",
        camera_obj=cam,
        section="plates",
        plates=queries.plates_for_camera(session, camera_id, audience=_audience(request)),
    )


@router.get("/camera/{camera_id}/config", response_class=HTMLResponse)
def camera_config(
    request: Request,
    camera_id: str,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """A camera's registry settings, with enable/disable and an edit form."""
    cam = _camera_or_404(session, camera_id)
    # A visitor's page gets no connection form and no list of agents; the
    # template shows them a summary in place of the form.
    signed_in = users.current_user(request) is not None
    return _page(
        request,
        session,
        "camera_config.html",
        title=f"{cam.name or cam.id}: configuration",
        camera_obj=cam,
        section="config",
        agents=queries.agents(session) if signed_in else [],
        form=_form_values(cam) if signed_in else CameraForm.blank(),
        settings_form=_settings_values(request, cam),
        accounts=_accounts(request, session),
        error="",
    )


@router.post("/camera/{camera_id}/config", response_model=None)
async def camera_config_save(
    request: Request,
    camera_id: str,
    session: Session = Depends(get_session),  # noqa: B008
) -> Response:
    """Save edits: every setting of a UI-onboarded camera; an edge one's name, place and owner.

    A form whose street address is new is not saved while a geocoder is
    named: the address is looked up and the form shown again with the place
    found (``_with_place``).
    """
    cam = _camera_or_404(session, camera_id)
    raw = {k: v for k, v in (await request.form()).items() if isinstance(v, str)}
    raw["id"] = camera_id
    error, found = "", None
    try:
        found = await _looked_up(request, raw, stored=cam.address)
        if found is None:
            if cam.source == "ui":
                fields, values = edgeconf.connection(raw, cam)
                form = CameraForm.from_form(fields)
                queries.update_camera(session, camera_id, form.to_columns())
                session.flush()
                _keep_values(request, session, values)
            else:
                details = CameraDetailsForm.from_form(raw)
                queries.update_camera_details(session, camera_id, details.model_dump())
            return RedirectResponse(f"/camera/{camera_id}/config", status_code=303)
        raw = _with_place(raw, found)
    except (ValidationError, ValueError, EdgeSecretsError) as exc:
        error = _explain(exc)
    # A problem to put right, or a place to check: nothing was saved either way.
    return _page(
        request,
        session,
        "camera_config.html",
        title=f"{cam.name or cam.id}: configuration",
        camera_obj=cam,
        section="config",
        agents=queries.agents(session),
        form={**_form_values(cam), **raw, **CameraForm.flags(raw)},
        settings_form=_settings_values(request, cam),
        accounts=_accounts(request, session),
        error=error,
        found=found,
    )


def _keep_values(request: Request, session: Session, values: dict[str, str]) -> None:
    """Keep a camera's sign-in as secret values; the camera is not saved if they cannot be.

    Raises:
        EdgeSecretsError: If Secrets Manager refuses. The session is rolled back.
        ValueError: If a value cannot be kept.
    """
    if not values:
        return
    try:
        request.app.state.edge_secrets.update(values)
    except EdgeSecretsError, ValueError:
        session.rollback()
        raise


def _accounts(request: Request, session: Session) -> list[User]:
    """The accounts a camera's owner is picked from; an admin's page only."""
    user = users.current_user(request)
    return users.list_users(session) if user is not None and user.role == "admin" else []


def _tidy(text: str) -> str:
    """A typed address without stray spacing, as the camera forms store it."""
    return " ".join(text.split())


async def _looked_up(request: Request, raw: dict[str, str], *, stored: str = "") -> Place | None:
    """Where the street address typed on a camera form is; ``None`` when there is nothing to ask.

    Nothing is asked when no geocoder is named (the address is then stored
    as typed and the coordinates are the admin's to type), when the address
    is the one the camera already has (``stored``), or when it is the one
    the form's coordinates were just looked up from (``address_checked``,
    set by ``_with_place``): each address is looked up once, when it is new.
    The address goes to the geocoder, which ``api.geocode`` does not log.
    The lookup can take seconds, so it runs in the thread pool and not on
    the event loop.

    Raises:
        GeocodeError: If the address was not found or the geocoder could not
            be asked. It is a ``ValueError`` whose message the form shows.
    """
    address = _tidy(raw.get("address", ""))
    geocoder: Geocoder = request.app.state.geocoder
    if not address or not geocoder.host:
        return None
    if address in (stored, _tidy(raw.get("address_checked", ""))):
        return None
    return await run_in_threadpool(geocoder.lookup, address)


def _with_place(raw: dict[str, str], place: Place) -> dict[str, str]:
    """A submitted camera form with a looked-up place's coordinates in it.

    The form is shown again in place of being saved, so that nothing a
    geocoder answered is stored before an admin has seen it. The address
    stays in its box and is marked as looked up: saving the form then asks
    the geocoder nothing.
    """
    address = _tidy(raw.get("address", ""))
    return {
        **raw,
        "address": address,
        "address_checked": address,
        "lat": str(place.lat),
        "lon": str(place.lon),
    }


def _settings_values(request: Request, cam: Camera) -> dict[str, str]:
    """A camera's settings for the priority, zones and detection form; an admin's page only."""
    user = users.current_user(request)
    if user is None or user.role != "admin":
        return {}
    analysis = json.dumps(queries.camera_analysis(cam.settings), indent=2)
    return {**CameraSettingsForm.blank(cam.settings), "analysis": analysis}


@router.post("/camera/{camera_id}/settings", response_model=None)
async def camera_settings_save(
    request: Request,
    camera_id: str,
    session: Session = Depends(get_session),  # noqa: B008
    _admin: User = Depends(users.require_admin),  # noqa: B008
) -> Response:
    """Save the priority, zones and detection settings of a UI-onboarded camera. Admins only.

    The router already keeps every write to admins; the dependency here
    says so for this route by itself, whatever the router comes to allow.
    """
    cam = _camera_or_404(session, camera_id)
    raw = {k: v for k, v in (await request.form()).items() if isinstance(v, str)}
    try:
        form = CameraSettingsForm.from_form(raw)
        queries.update_camera_settings(
            session, camera_id, form.zones(), form.detection(), form.priority
        )
    except (ValidationError, ValueError) as exc:
        return _page(
            request,
            session,
            "camera_config.html",
            title=f"{cam.name or cam.id}: configuration",
            camera_obj=cam,
            section="config",
            agents=queries.agents(session),
            form=_form_values(cam),
            accounts=_accounts(request, session),
            # As submitted, an unticked box included, so nothing typed is lost.
            settings_form={
                **_settings_values(request, cam),
                **raw,
                "detection_enabled": raw.get("detection_enabled", ""),
            },
            error=_explain(exc),
        )
    return RedirectResponse(f"/camera/{camera_id}/config", status_code=303)


@router.post("/camera/{camera_id}/analysis", response_model=None)
def camera_analysis_save(
    request: Request,
    camera_id: str,
    analysis: str = Form(default="", max_length=64 * 1024),
    session: Session = Depends(get_session),  # noqa: B008
    _admin: User = Depends(users.require_admin),  # noqa: B008
) -> Response:
    """Save a UI-onboarded camera's plate, face, police and detector settings. Admins only.

    They are typed as JSON, as an entry of the edge config file held them;
    empty, or ``{}``, goes back to the edge's defaults.
    """
    cam = _camera_or_404(session, camera_id)
    try:
        queries.update_camera_analysis(session, camera_id, json.loads(analysis.strip() or "{}"))
    except ValueError as exc:
        error = f"analysis: not JSON ({exc})" if isinstance(exc, json.JSONDecodeError) else str(exc)
        return _page(
            request,
            session,
            "camera_config.html",
            title=f"{cam.name or cam.id}: configuration",
            camera_obj=cam,
            section="config",
            agents=queries.agents(session),
            form=_form_values(cam),
            # As typed, so nothing is lost.
            settings_form={**_settings_values(request, cam), "analysis": analysis},
            accounts=_accounts(request, session),
            error=error,
        )
    return RedirectResponse(f"/camera/{camera_id}/config#analysis", status_code=303)


@router.post("/camera/{camera_id}/priority", response_model=None)
def camera_priority_save(
    request: Request,
    camera_id: str,
    priority: str = Form(default="", max_length=16),
    session: Session = Depends(get_session),  # noqa: B008
    _admin: User = Depends(users.require_admin),  # noqa: B008
) -> Response:
    """Save the priority of a camera from an edge config file. Admins only.

    Its worker takes it from the registry ahead of the file's; an empty one
    goes back to the file's.
    """
    cam = _camera_or_404(session, camera_id)
    try:
        queries.update_camera_priority(session, camera_id, priority.strip())
    except ValueError as exc:
        return _page(
            request,
            session,
            "camera_config.html",
            title=f"{cam.name or cam.id}: configuration",
            camera_obj=cam,
            section="config",
            agents=queries.agents(session),
            form=_form_values(cam),
            settings_form=_settings_values(request, cam),
            accounts=_accounts(request, session),
            error=_explain(exc),
        )
    return RedirectResponse(f"/camera/{camera_id}/config", status_code=303)


def _form_values(cam: Camera) -> dict[str, str]:
    """A camera's settings as the configuration form shows them to an account."""
    return CameraForm.blank(
        id=cam.id,
        name=cam.name,
        adapter=cam.adapter or "dahua",
        location=cam.location,
        address=cam.address,
        lat="" if cam.lat is None else str(cam.lat),
        lon="" if cam.lon is None else str(cam.lon),
        owner_id="" if cam.owner_id is None else str(cam.owner_id),
        host=cam.host,
        rtsp_port=str(cam.rtsp_port),
        http_port=str(cam.http_port),
        channel=str(cam.channel),
        credentials_env=cam.credentials_env,
        sub_url_env=cam.sub_url_env,
        main_url_env=cam.main_url_env,
        device_id=cam.device_id,
        video_id=cam.video_id,
        max_height=str(cam.max_height),
        earthcam_link=(
            f"https://www.earthcam.com/{cam.page}/?cam={cam.cam}" if cam.page and cam.cam else ""
        ),
        main_stream=cam.main_stream,
        retention_days=str(cam.retention_days),
        analytics_alpr="1" if cam.analytics_alpr else "",
        analytics_face="1" if cam.analytics_face else "",
        face_cluster_unknowns="1" if cam.face_cluster_unknowns else "",
        analytics_police="1" if cam.analytics_police else "",
        agent_id=cam.agent_id or "",
    )


@router.get("/cameras", response_class=HTMLResponse)
def cameras_page(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """Every onboarded camera with enable and disable controls."""
    signed_in = users.current_user(request) is not None
    return _page(
        request,
        session,
        "cameras.html",
        title="Cameras",
        agents=queries.agents(session) if signed_in else [],
        error="",
    )


def _nest_devices(nest: NestStore) -> tuple[list[Device], str]:
    """Cameras the Nest account shares, or an explanation of why there are none."""
    try:
        return nest.devices(), ""
    except NestNotReadyError as exc:
        return [], str(exc)
    except (NestStoreError, HttpError, RuntimeError) as exc:
        return [], f"Google Nest: {exc}"


@router.get("/cameras/new", response_class=HTMLResponse)
def camera_new(
    request: Request,
    *,
    adapter: str = "",
    device_id: str = "",
    name: str = "",
    session: Session = Depends(get_session),  # noqa: B008
    nest: NestStore = Depends(get_nest),  # noqa: B008
) -> HTMLResponse:
    """Onboarding, one workflow for every kind of camera (admins only: nobody else could submit it).

    Without an ``adapter`` the page asks what kind of camera it is. With
    one it is the form for that kind, in numbered steps: connect it, say
    where it is, choose what it looks for. A Nest camera's first step is
    the Google account, connected at ``/cameras/nest``, which links back
    here with the chosen device; a Ring camera's is the Ring account, at
    ``/cameras/ring``.
    """
    admin = users.require_admin(request)
    adapter = adapter if adapter in ADAPTERS else ""
    prefill = {k: v for k, v in {"adapter": adapter, "device_id": device_id}.items() if v}
    if name:
        prefill["name"] = name[:128]
    prefill["owner_id"] = str(admin.id)
    return _onboarding(request, session, nest, form=CameraForm.blank(**prefill), chosen=adapter)


ADAPTERS: dict[str, tuple[str, str]] = {
    "dahua": (
        "Dahua camera",
        "A Dahua or Dahua-made camera (Amcrest, Lorex, EmpireTech) on the same network as the "
        "computer that runs lechuza's edge.",
    ),
    "generic": (
        "Another network camera",
        "Any camera or recorder that offers an RTSP stream: Hikvision, Reolink, Axis, Ubiquiti "
        "and most others.",
    ),
    "nest": (
        "Google Nest camera",
        "A Nest Cam or Nest Doorbell. Its video comes from Google, through the Google account "
        "that owns it.",
    ),
    "ring": (
        "Ring camera",
        "A Ring camera or video doorbell. Its video comes from Ring, through the Ring account "
        "that owns it.",
    ),
    "youtube": (
        "YouTube live stream",
        "A camera that is already broadcast live and in public on YouTube.",
    ),
    "earthcam": (
        "EarthCam webcam",
        "A public webcam on earthcam.com.",
    ),
}
"""The kinds of camera the onboarding page offers, each with its name and what it is for."""


def _onboarding(  # pylint: disable=too-many-arguments
    request: Request,
    session: Session,
    nest: NestStore,
    *,
    form: dict[str, str],
    chosen: str,
    error: str = "",
    found: Place | None = None,
) -> HTMLResponse:
    """The onboarding page: the kinds of camera, or the form for the ``chosen`` one."""
    devices, nest_error = _nest_devices(nest) if chosen == "nest" else ([], "")
    ring_devices, ring_error = (
        _ring_devices(request.app.state.ring) if chosen == "ring" else ([], "")
    )
    return _page(
        request,
        session,
        "camera_new.html",
        title="Onboard a camera",
        kinds=ADAPTERS,
        chosen=chosen,
        agents=queries.agents(session),
        accounts=_accounts(request, session),
        form=form,
        nest_devices=devices,
        nest_error=nest_error,
        ring_devices=ring_devices,
        ring_error=ring_error,
        error=error,
        found=found,
    )


def _slug(name: str) -> str:
    """A camera id suggested from a display name: ``Back yard`` becomes ``back-yard``."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:63]
    return slug if _CAMERA.match(slug) else ""


@router.get("/cameras/nest", response_class=HTMLResponse)
def nest_page(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
    nest: NestStore = Depends(get_nest),  # noqa: B008
) -> HTMLResponse:
    """Connect the Google Nest account, authorize it, and list its cameras."""
    users.require_admin(request)
    return _nest_render(request, session, nest, error="")


def _nest_render(
    request: Request, session: Session, nest: NestStore, *, error: str
) -> HTMLResponse:
    account: NestAccount | None = None
    try:
        account = nest.load()
    except NestStoreError as exc:
        error = error or str(exc)
    devices, device_error = _nest_devices(nest) if account and account.authorized else ([], "")
    onboarded = {c.device_id: c.id for c in queries.cameras(session) if c.adapter == "nest"}
    return _page(
        request,
        session,
        "nest.html",
        title="Google Nest",
        account=account,
        secret_id=nest.secret_id,
        auth_url=(
            nest_auth.build_authorization_url(
                account.project_id, account.client_id, account.redirect_uri
            )
            if account
            else ""
        ),
        devices=devices,
        device_error=device_error,
        onboarded=onboarded,
        error=error,
    )


@router.post("/cameras/nest/credentials", response_model=None)
async def nest_credentials(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
    nest: NestStore = Depends(get_nest),  # noqa: B008
) -> Response:
    """Save the project and OAuth client to Secrets Manager.

    A blank client secret keeps the saved one. Changing the project or
    client drops the old grant, which belonged to them.
    """
    form = {k: v.strip() for k, v in (await request.form()).items() if isinstance(v, str)}
    project_id, client_id = form.get("project_id", ""), form.get("client_id", "")
    redirect_uri = form.get("redirect_uri") or nest_auth.DEFAULT_REDIRECT_URI
    try:
        current = nest.load()
        secret = form.get("client_secret") or (current.client_secret if current else "")
        if not (project_id and client_id and secret):
            msg = "project ID, client ID and client secret are all required"
            raise ValueError(msg)
        if not redirect_uri.startswith(("https://", "http://localhost", "http://127.0.0.1")):
            msg = "redirect URI must be https (or http://localhost)"
            raise ValueError(msg)
        same_grant = current is not None and (
            current.project_id,
            current.client_id,
            current.client_secret,
        ) == (project_id, client_id, secret)
        nest.save(
            NestAccount(
                project_id=project_id,
                client_id=client_id,
                client_secret=secret,
                refresh_token=current.refresh_token if current and same_grant else "",
                redirect_uri=redirect_uri,
            )
        )
    except (ValueError, NestStoreError) as exc:
        return _nest_render(request, session, nest, error=str(exc))
    return RedirectResponse("/cameras/nest", status_code=303)


@router.post("/cameras/nest/authorize", response_model=None)
def nest_authorize(
    request: Request,
    redirect: str = Form(default=""),
    session: Session = Depends(get_session),  # noqa: B008
    nest: NestStore = Depends(get_nest),  # noqa: B008
) -> Response:
    """Exchange the code from Google's redirect for a refresh token and save it."""
    try:
        account = nest.load()
        if account is None:
            msg = "save the project and OAuth client first"
            raise ValueError(msg)
        code = nest_auth.extract_code(redirect)
        if not code:
            msg = "paste the address Google sent you to"
            raise ValueError(msg)
        token = nest_auth.exchange_code(
            account.client_id,
            account.client_secret,
            code,
            account.redirect_uri,
            requester=nest.requester,
        )
        nest.save(NestStore.with_token(account, token))
    except HttpError as exc:
        error = f"Google refused the code ({exc.reason or exc.status}); start again from step 2"
        return _nest_render(request, session, nest, error=error)
    except (ValueError, RuntimeError) as exc:
        return _nest_render(request, session, nest, error=str(exc))
    return RedirectResponse("/cameras/nest", status_code=303)


def _ring_devices(ring: RingStore) -> tuple[list[RingDevice], str]:
    """Cameras on the Ring account, or an explanation of why there are none."""
    try:
        return ring.devices(), ""
    except RingNotReadyError as exc:
        return [], str(exc)
    except (RingStoreError, RingError, HttpError) as exc:
        return [], f"Ring: {exc}"


@router.get("/cameras/ring", response_class=HTMLResponse)
def ring_page(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
    ring: RingStore = Depends(get_ring),  # noqa: B008
) -> HTMLResponse:
    """Connect the Ring account and list its cameras."""
    users.require_admin(request)
    return _ring_render(request, session, ring)


def _ring_render(  # pylint: disable=too-many-arguments
    request: Request,
    session: Session,
    ring: RingStore,
    *,
    error: str = "",
    email: str = "",
    code_how: str = "",
) -> HTMLResponse:
    """The Ring page; ``code_how`` says where the verification code Ring asked for is."""
    account: RingAccount | None = None
    try:
        account = ring.load()
    except RingStoreError as exc:
        error = error or str(exc)
    devices, device_error = _ring_devices(ring) if account else ([], "")
    onboarded = {c.device_id: c.id for c in queries.cameras(session) if c.adapter == "ring"}
    return _page(
        request,
        session,
        "ring.html",
        title="Ring",
        account=account,
        secret_id=ring.secret_id,
        email=email or (account.email if account else ""),
        code_how=code_how,
        devices=devices,
        device_error=device_error,
        onboarded=onboarded,
        error=error,
    )


@dataclass(frozen=True)
class _RingSignIn:
    """What the Ring page's sign-in form sends."""

    email: str
    password: str = field(repr=False)
    code: str


def _ring_sign_in(
    email: str = Form(default=""),
    password: str = Form(default=""),
    code: str = Form(default=""),
) -> _RingSignIn:
    """The sign-in form's fields, the code without the spaces Ring's text shows it with."""
    return _RingSignIn(email.strip(), password, "".join(code.split()))


@router.post("/cameras/ring/connect", response_model=None)
def ring_connect(
    request: Request,
    form: _RingSignIn = Depends(_ring_sign_in),  # noqa: B008
    session: Session = Depends(get_session),  # noqa: B008
    ring: RingStore = Depends(get_ring),  # noqa: B008
) -> Response:
    """Sign in to Ring and save the grant it returns; the password is not kept.

    Ring asks every account for a verification code. Without one on the
    form, Ring sends it (or names the authenticator app) and the page asks
    for it; the password is typed again with it, since nothing kept it.
    """
    try:
        if not (form.email and form.password):
            msg = "type the Ring account's email and password"
            raise ValueError(msg)
        ring.connect(form.email, form.password, form.code)
    except TwoFactorRequiredError as exc:
        return _ring_render(request, session, ring, email=form.email, code_how=exc.how)
    except (ValueError, RingAuthError, RingStoreError) as exc:
        return _ring_render(request, session, ring, error=str(exc), email=form.email)
    return RedirectResponse("/cameras/ring", status_code=303)


@router.post("/cameras/ring/disconnect", response_model=None)
def ring_disconnect(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
    ring: RingStore = Depends(get_ring),  # noqa: B008
) -> Response:
    """Forget the Ring grant; its cameras stop at their next reconnect."""
    try:
        ring.disconnect()
    except RingStoreError as exc:
        return _ring_render(request, session, ring, error=str(exc))
    return RedirectResponse("/cameras/ring", status_code=303)


@router.post("/cameras/new", response_model=None)
async def camera_create(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
) -> Response:
    """Create the camera, or redisplay the form with the problem or the place an address is at.

    A camera with no id typed gets one made from its name, with a number
    added if a camera, deleted or not, already has it. One with no owner
    chosen belongs to the admin who onboards it.
    """
    admin = users.require_admin(request)
    raw = {k: v for k, v in (await request.form()).items() if isinstance(v, str)}
    if not raw.get("id", "").strip():
        # Made from the name: never one a camera, deleted or not, already has.
        slug = _slug(raw.get("name", ""))
        raw["id"] = queries.free_camera_id(session, slug) if slug else ""
    if not raw.get("owner_id", "").strip():
        raw["owner_id"] = str(admin.id)
    error, found = "", None
    try:
        if not raw["id"]:
            msg = "name: give the camera a name, in letters or digits"
            raise ValueError(msg)
        found = await _looked_up(request, raw)
        if found is None:
            fields, values = edgeconf.connection(raw, None)
            form = CameraForm.from_form(fields)
            queries.create_camera(session, form.to_columns())
            session.flush()
            _keep_values(request, session, values)
            return RedirectResponse("/cameras", status_code=303)
        raw = _with_place(raw, found)
    except (ValidationError, ValueError, EdgeSecretsError) as exc:
        error = _explain(exc)
    # A problem to put right, or a place to check: no camera was created either way.
    # The page lists the account's cameras for Nest and Ring, which waits on Google or
    # Ring, so it is made in the thread pool and not on the event loop.
    chosen = raw.get("adapter", "")
    return await run_in_threadpool(
        _onboarding,
        request,
        session,
        request.app.state.nest,
        form=CameraForm.blank(**{**raw, **CameraForm.flags(raw)}),
        chosen=chosen if chosen in ADAPTERS else "",
        error=error,
        found=found,
    )


@router.post("/cameras/{camera_id}/enabled")
def camera_enabled(
    camera_id: str,
    enabled: str = Form(),
    back: str = Form(default="/cameras"),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Enable (``enabled=1``) or disable (``enabled=0``) a camera."""
    if not _CAMERA.match(camera_id):
        raise HTTPException(400)
    try:
        queries.set_camera_enabled(session, camera_id, enabled == "1")
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    back = _back(back, "/cameras")
    return RedirectResponse(back, status_code=303)


@router.post("/cameras/{camera_id}/cluster")
def camera_cluster(
    camera_id: str,
    enabled: str = Form(),
    back: str = Form(default="/cameras"),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Turn grouping of unknown faces on (``enabled=1``) or off for a camera."""
    if not _CAMERA.match(camera_id):
        raise HTTPException(400)
    try:
        queries.set_face_clustering(session, camera_id, enabled == "1")
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    back = _back(back, "/cameras")
    return RedirectResponse(back, status_code=303)


@router.post("/cameras/{camera_id}/delete")
def camera_delete(
    request: Request,
    camera_id: str,
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Delete a disabled camera: its configuration goes and it is no longer listed.

    A camera that is enabled may still be running on the edge, so it has to
    be disabled first. Its sightings and their images stay until they expire.
    Its id stays marked as deleted: the edge cannot register it again, only
    onboarding it again in the UI brings it back.
    """
    cam = _camera_or_404(session, camera_id)
    if cam.enabled:
        raise HTTPException(409, "disable the camera before deleting it")
    names = edgeconf.own_names(cam)
    queries.delete_camera(session, camera_id)
    session.flush()
    if names:
        try:
            request.app.state.edge_secrets.update(dict.fromkeys(names))
        except EdgeSecretsError as exc:
            # The camera is gone either way; its sign-in can be removed on the edge page.
            log.warning("deleted camera's values not removed", extra={"error": str(exc)})
    return RedirectResponse("/cameras", status_code=303)


def _explain(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
    return str(exc)


def _back(back: str, default: str) -> str:
    """A same-site path to return to, or ``default``."""
    return users.safe_next(back, default)


@router.post("/tags/add", dependencies=[Depends(_keeps_counts)])
def tags_add(
    kind: str = Form(),
    target: str = Form(),
    names: str = Form(default=""),
    back: str = Form(default="/tags"),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Tag a picture, identity or plate with one or more comma-separated names."""
    try:
        tags.add_tags(session, kind, target, names)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return RedirectResponse(_back(back, "/tags"), status_code=303)


@router.post("/tags/{tag_id}/remove", dependencies=[Depends(_keeps_counts)])
def tags_remove(
    tag_id: int,
    back: str = Form(default="/tags"),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Take a tag off."""
    try:
        tags.remove_tag(session, tag_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return RedirectResponse(_back(back, "/tags"), status_code=303)


@router.get("/tags", response_class=HTMLResponse)
def tags_page(request: Request, session: Session = Depends(get_session)) -> HTMLResponse:  # noqa: B008
    """The tags on what this viewer is shown, with how many pictures, identities and plates."""
    counts = tags.tag_counts(session, audience=_audience(request))
    return _page(request, session, "tags.html", title="Tags", counts=counts)


@router.get("/tag/{name}", response_class=HTMLResponse)
def tag_page(
    request: Request,
    name: str,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """What carries one tag, among what this viewer is shown."""
    name = tags.tag_name(name)
    return _page(
        request,
        session,
        "tag.html",
        title=f"Tag: {name}",
        tag=name,
        found=tags.tagged(session, name, audience=_audience(request)),
    )


@router.get("/identities", response_class=HTMLResponse)
def identities_page(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """The gallery: everyone in it for an admin, the people tagged police for anyone else.

    An admin's list has the faces that matched nobody too, each an unknown
    identity. A visitor's leaves out hidden people.
    """
    rows = queries.gallery(session, unknown_limit=60, audience=_audience(request))
    return _page(
        request,
        session,
        "identities.html",
        title="Identities",
        rows=rows,
        identities=[r.summary.identity for r in rows if r.summary is not None],
        faces=[r.face for r in rows if r.face is not None],
    )


@router.post("/identities/new")
async def identity_create(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
    storage: Storage = Depends(get_storage),  # noqa: B008
    jobs: JobQueue | NullQueue = Depends(get_jobs),  # noqa: B008
) -> RedirectResponse:
    """Enroll a person from photos; the worker embeds each one."""
    form = await request.form()
    fields = {k: str(form.get(k, "")) for k in queries.IDENTITY_FIELDS}
    if not (fields["first_name"].strip() or fields["last_name"].strip()):
        raise HTTPException(400, "a first or last name is required")
    identity = queries.create_identity(session, **fields)
    session.flush()
    photos = [p for p in form.getlist("photos") if isinstance(p, UploadFile)]
    await _upload_enrollment_photos(identity.id, photos, storage, jobs)
    return RedirectResponse(f"/identity/{identity.id}", status_code=303)


async def _upload_enrollment_photos(
    identity_id: uuid.UUID, photos: list[UploadFile], storage: Storage, jobs: JobQueue | NullQueue
) -> int:
    count = 0
    for upload in photos:
        data = await upload.read()
        if not data or not data.startswith(b"\xff\xd8"):
            continue
        count += 1
        key = f"enroll/{identity_id}/{uuid.uuid7()}.jpg"
        storage.put(key, data)
        jobs.send({"type": "face.enroll", "identity_id": str(identity_id), "key": key})
    return count


@router.get("/identity/{identity_id}", response_class=HTMLResponse)
def identity_page(
    request: Request,
    identity_id: uuid.UUID,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """An identity's profile and timeline, editable by an admin.

    Anyone else may open only a person tagged police, and is listed only
    the sightings of them they are shown (``queries.identity_shown``,
    ``queries.identity_sightings``); the profile is the admin's alone.
    """
    identity = session.get(Identity, identity_id)
    audience = _audience(request)
    if identity is None or not queries.identity_shown(session, identity, audience):
        raise HTTPException(404)
    admin = audience is Audience.ADMIN
    others = queries.identities(session) if admin else []
    return _page(
        request,
        session,
        "identity.html",
        title=identity.label,
        identity=identity,
        sightings=queries.identity_sightings(session, identity_id, audience=audience),
        # Who else the person might be, for the merge form: an admin's alone.
        others=[i.identity for i in others if i.identity.id != identity_id],
        faces=queries.unknown_faces(session, limit=60) if admin else [],
    )


@router.post("/identity/{identity_id}")
async def identity_update(
    request: Request,
    identity_id: uuid.UUID,
    session: Session = Depends(get_session),  # noqa: B008
    storage: Storage = Depends(get_storage),  # noqa: B008
    jobs: JobQueue | NullQueue = Depends(get_jobs),  # noqa: B008
) -> RedirectResponse:
    """Save the name and notes, and add any uploaded photos as exemplars."""
    form = await request.form()
    fields = {k: str(form[k]) for k in queries.IDENTITY_FIELDS if k in form}
    try:
        queries.update_identity(session, identity_id, **fields)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    photos = [p for p in form.getlist("photos") if isinstance(p, UploadFile)]
    if photos:
        identity = session.get(Identity, identity_id)
        if identity is not None:
            identity.enroll_note = ""  # these photos' verdict replaces the last
            session.commit()
    await _upload_enrollment_photos(identity_id, photos, storage, jobs)
    return RedirectResponse(f"/identity/{identity_id}", status_code=303)


@router.post("/identity/{identity_id}/delete")
def identity_delete(
    identity_id: uuid.UUID,
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Delete the identity and its embeddings; past sightings become unlinked."""
    try:
        queries.delete_identity(session, identity_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return RedirectResponse("/identities", status_code=303)


@router.post("/identity/{identity_id}/merge")
def identity_merge(
    identity_id: uuid.UUID,
    into: str = Form(),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Fold this identity into another one, or take in an unclaimed face (``face:<id>``)."""
    try:
        if into.startswith("face:"):
            target = queries.merge_gallery(session, [f"identity:{identity_id}", into])
        else:
            target = uuid.UUID(into)
            queries.merge_identities(session, identity_id, target)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return RedirectResponse(f"/identity/{target}", status_code=303)


@router.post("/identities/merge")
def identities_merge(
    pick: list[str] = Form(default=[]),  # noqa: B008
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Merge the identities and unclaimed faces ticked on the identities page."""
    try:
        target = queries.merge_gallery(session, pick)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return RedirectResponse(f"/identity/{target}", status_code=303)


@router.post("/face/{event_id}/assign")
def face_assign(
    event_id: uuid.UUID,
    identity_id: str = Form(default=""),
    new_name: str = Form(default=""),
    back: str = Form(default="/identities"),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Attach a sighting to an identity, a new named identity, another face, or unknown.

    ``identity_id`` of ``face:<event id>`` means "same person as that unclaimed
    face": the two are merged into a new identity.
    """
    back = _back(back, "/identities")
    target: uuid.UUID | None
    if identity_id.startswith("face:") and not new_name.strip():
        try:
            queries.merge_gallery(session, [f"face:{event_id}", identity_id])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return RedirectResponse(back, status_code=303)
    if new_name.strip():
        first, last = queries.split_name(new_name)
        target = queries.create_identity(session, first_name=first, last_name=last).id
        session.flush()
    elif identity_id:
        try:
            target = uuid.UUID(identity_id)
        except ValueError as exc:
            raise HTTPException(400, "bad identity id") from exc
    else:
        target = None
    try:
        queries.assign_face(session, event_id, target)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return RedirectResponse(back, status_code=303)


@router.post("/face/{event_id}/hide")
def face_hide(
    event_id: uuid.UUID,
    hidden: bool = Form(default=True),
    back: str = Form(default="/timeline?kind=person"),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Hide a face (the person if attached, else this sighting), or show it again."""
    try:
        queries.hide_face(session, event_id, hidden)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return RedirectResponse(_back(back, "/timeline?kind=person"), status_code=303)


def _excluded_page(
    request: Request, session: Session, reason: str, *, error: str = ""
) -> HTMLResponse:
    reason = reason if reason in facefilter.QUALITY_REASONS else ""
    return _page(
        request,
        session,
        "faces_excluded.html",
        title="Excluded faces",
        limits=facefilter.face_filter(session),
        events=facefilter.excluded_faces(session, reason),
        counts=facefilter.excluded_counts(session),
        reasons=facefilter.QUALITY_REASONS,
        reason=reason,
        sharpness_limit=facefilter.sharpness_limit,
        error=error,
    )


@router.get("/faces/excluded", response_class=HTMLResponse)
def faces_excluded(
    request: Request,
    reason: str = "",
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """Faces the quality filter kept off the timeline, with its limits (admins only)."""
    users.require_admin(request)
    return _excluded_page(request, session, reason)


@router.post("/faces/excluded/limits", response_model=None)
def faces_excluded_limits(
    request: Request,
    *,
    enabled: bool = Form(default=False),
    min_side: str = Form(default="0"),
    min_sharpness: str = Form(default="0"),
    nest_min_sharpness: str | None = Form(default=None),
    earthcam_min_sharpness: str | None = Form(default=None),
    min_embedding: str = Form(default="0"),
    exclude_no_face: bool = Form(default=False),
    min_age: str | None = Form(default=None),
    session: Session = Depends(get_session),  # noqa: B008
    jobs: JobQueue | NullQueue = Depends(get_jobs),  # noqa: B008
) -> Response:
    """Save the quality limits and apply them to faces not attached to anyone.

    Faces the new limits let back in are queued for matching.
    """
    try:
        facefilter.update_face_filter(
            session,
            enabled=enabled,
            min_side=int(min_side or 0),
            min_sharpness=float(min_sharpness or 0),
            nest_min_sharpness=(
                None if nest_min_sharpness is None else float(nest_min_sharpness or 0)
            ),
            earthcam_min_sharpness=(
                None if earthcam_min_sharpness is None else float(earthcam_min_sharpness or 0)
            ),
            min_embedding=float(min_embedding or 0),
            exclude_no_face=exclude_no_face,
            min_age=None if min_age is None else int(min_age or 0),
        )
    except ValueError as exc:
        session.rollback()
        return _excluded_page(
            request,
            session,
            "",
            error=str(exc) if "must be between" in str(exc) else "limits must be numbers",
        )
    rematch = facefilter.rescreen_faces(session)
    session.commit()
    for event_id, key in rematch:
        jobs.send({"type": "face.match", "event_id": str(event_id), "key": key})
    return RedirectResponse("/faces/excluded", status_code=303)


@router.post("/face/{event_id}/include")
def face_include(
    event_id: uuid.UUID,
    back: str = Form(default="/faces/excluded"),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Put a face the quality filter excluded back on the timeline, as an unknown face."""
    try:
        facefilter.include_face(session, event_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return RedirectResponse(_back(back, "/faces/excluded"), status_code=303)


@router.post("/identity/{identity_id}/hidden")
def identity_hidden(
    identity_id: uuid.UUID,
    hidden: bool = Form(default=True),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Keep a person's sightings off the timelines, or show them again."""
    try:
        queries.hide_identity(session, identity_id, hidden)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return RedirectResponse(f"/identity/{identity_id}", status_code=303)


def _admin(user: User | None) -> bool:
    """True for a signed-in admin."""
    return user is not None and user.role == "admin"


def _evidence(session: Session, event: Event, audience: Audience) -> Event | None:
    """The officer sighting behind a face's police verdict, if it is stored and may be shown."""
    police = event.police
    if police is None or police.person_event_id is None:
        return None
    evidence = session.get(Event, police.person_event_id)
    if evidence is None or not queries.event_shown(session, evidence.id, audience):
        return None
    return evidence


def _sighting_title(event: Event) -> str:
    """What kind of sighting a page shows: a face, an officer, a police vehicle or a plate."""
    if event.kind == "person":
        return "Face sighting"
    if event.kind == "officer":
        return "Police officer sighting"
    if event.police is not None and event.plate is None:
        return "Police vehicle sighting"
    return "Plate sighting"


@router.get("/event/{event_id}", response_class=HTMLResponse)
def event_page(
    request: Request,
    event_id: uuid.UUID,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """One sighting in full, with every management action for it.

    A 404 for a viewer who is not shown the sighting (``queries.event_shown``).
    """
    event = session.get(Event, event_id)
    user = users.current_user(request)
    audience = viewers.of(user)
    signed_in = user is not None
    if event is None or not queries.event_shown(session, event_id, audience):
        raise HTTPException(404)
    if not _admin(user) and facefilter.is_child_event(session, event_id):
        raise HTTPException(404)  # a child's face: admins only, to review the age check
    # Who the face might be, for the attach form: an admin's alone.
    pick = event.kind == "person" and _admin(user)
    rules = queries.rules_for(session, event.plate.normalized) if event.plate and signed_in else []
    return _page(
        request,
        session,
        "event.html",
        title=_sighting_title(event),
        event=event,
        identities=[i.identity for i in queries.identities(session)] if pick else [],
        faces=queries.unknown_faces(session, limit=60) if pick else [],
        rules=rules,
        evidence=_evidence(session, event, audience),
    )


@router.post("/event/{event_id}/exemplar")
def event_exemplar(
    event_id: uuid.UUID,
    session: Session = Depends(get_session),  # noqa: B008
    jobs: JobQueue | NullQueue = Depends(get_jobs),  # noqa: B008
) -> RedirectResponse:
    """Use this sighting's crop as an exemplar of the identity it is attached to."""
    event = session.get(Event, event_id)
    if event is None or event.face is None or event.face.identity_id is None:
        raise HTTPException(400, "attach the face to an identity first")
    if not event.crop_s3_key:
        raise HTTPException(400, "no crop stored for this sighting")
    if event.face.identity is not None:
        event.face.identity.enroll_note = ""  # this attempt's verdict replaces the last
        session.commit()  # before the job, so the worker's verdict is not overwritten
    jobs.send(
        {
            "type": "face.enroll",
            "identity_id": str(event.face.identity_id),
            "key": event.crop_s3_key,
            "source": "event",
        }
    )
    return RedirectResponse(f"/event/{event_id}", status_code=303)


@router.post("/event/{event_id}/delete")
def event_delete(
    event_id: uuid.UUID,
    back: str = Form(default="/timeline"),
    session: Session = Depends(get_session),  # noqa: B008
    storage: Storage = Depends(get_storage),  # noqa: B008
) -> RedirectResponse:
    """Delete a sighting, its images, and any exemplar made from its crop."""
    try:
        keys = queries.delete_event(session, event_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    if keys:
        storage.delete(keys)
    back = _back(back, "/timeline")
    return RedirectResponse(back, status_code=303)


@router.post("/embedding/{embedding_id}/delete")
def embedding_delete(
    embedding_id: int,
    session: Session = Depends(get_session),  # noqa: B008
    storage: Storage = Depends(get_storage),  # noqa: B008
) -> RedirectResponse:
    """Remove a bad exemplar from an identity (and its uploaded photo, if that is its source)."""
    try:
        identity_id, key = queries.delete_embedding(session, embedding_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    if key:
        storage.delete([key])
    return RedirectResponse(f"/identity/{identity_id}", status_code=303)


@router.get("/hits", response_class=HTMLResponse, dependencies=[Depends(users.require_user)])
def hits_page(request: Request, session: Session = Depends(get_session)) -> HTMLResponse:  # noqa: B008
    """Hot list matches: license plates for any account, faces for admins only."""
    admin = _audience(request) is Audience.ADMIN
    return _page(
        request,
        session,
        "hits.html",
        title="Hot list hits",
        hits=queries.hits(session),
        face_hits=queries.face_hits(session) if admin else [],
    )


@router.post("/label", dependencies=[Depends(_keeps_counts)])
def label(
    event_id: uuid.UUID = Form(),  # noqa: B008
    verdict: str = Form(),
    true_text: str = Form(default=""),
    back: str = Form(default="/timeline"),
    session: Session = Depends(get_session),  # noqa: B008
) -> RedirectResponse:
    """Record a verdict and go back."""
    try:
        queries.add_label(session, event_id, verdict, true_text)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    back = _back(back, "/timeline")
    return RedirectResponse(back, status_code=303)


@router.get("/img/{event_id}/{name}", response_model=None)
def image(
    request: Request,
    event_id: uuid.UUID,
    name: str,
    session: Session = Depends(get_session),  # noqa: B008
    storage: Storage = Depends(get_storage),  # noqa: B008
) -> Response:
    """One of the event's images: the bytes for a visitor, a presigned S3 URL for an account.

    A presigned URL can be replayed against S3 without limit until it
    expires, so only accounts get one; a visitor's image comes through the
    API, which counts it against the day's allowance (``api.images``).
    Away from home everyone is a visitor (``users.view_only``), which is as
    well: the bucket answers only home, so a presigned URL would be refused.
    A thumbnail exists only in the API, so everyone is sent its bytes; it is
    made from the annotated frame, or the plain one when there is none.
    """
    column = _IMAGES.get(name)
    event = session.get(Event, event_id)
    if event is None or (column is None and name not in MORE_PICTURES):
        raise HTTPException(404)
    user = users.current_user(request)
    signed_in = user is not None
    # A picture is its sighting's: whoever is not shown the sighting gets neither.
    if not queries.event_shown(session, event_id, viewers.of(user)):
        raise HTTPException(404)
    if not _admin(user) and facefilter.is_child_event(session, event_id):
        raise HTTPException(404)
    # One of the further pictures of a police vehicle's pass is found by its name.
    key = getattr(event, column) if column else (event.more_s3_keys or {}).get(name)
    if not key and name == images.THUMB:
        key = event.frame_s3_key
    if not key:
        raise HTTPException(404)
    if name == images.THUMB:
        # An account's reads take its own share of the image lane, not its address's.
        reader = f"user:{user.id}" if user is not None else ""
        return images.hand_over(request, key, thumb=True, counted=not signed_in, reader=reader)
    if not signed_in:
        return images.hand_over(request, key)
    url, fresh_for = storage.image_url(key)
    response = RedirectResponse(url, status_code=302)
    # Private: whether a visitor may see an image depends on who is asking.
    response.headers["Cache-Control"] = f"private, max-age={fresh_for}" if fresh_for else "no-store"
    return response
