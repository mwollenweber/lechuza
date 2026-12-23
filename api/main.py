"""FastAPI application factory and health endpoints."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from api import about, admission, csrf, images, localtime
from api.auth import bootstrap_agent
from api.db import STATEMENT_TIMEOUT_MS, lane_sizes, make_engine, make_session_factory
from api.edgeconf import EdgeSecrets
from api.geocode import Geocoder
from api.health import RequestLog
from api.jobs import JobQueue, NullQueue
from api.nest import NestStore
from api.ring import RingStore
from api.routes import account, agent, edge, health, sightmap, stats, ui
from api.settings import Settings, origin
from api.stats import StatsCache
from api.storage import Storage
from api.throttle import LoginThrottle
from api.users import bootstrap_admin

log = logging.getLogger(__name__)

STATIC = Path(__file__).resolve().parent / "static"


# What Google documents a GA4 tag needs: its loader, and where it sends hits.
_GA_SCRIPTS = "https://*.googletagmanager.com"
_GA_HITS = (
    "https://*.google-analytics.com https://*.analytics.google.com https://*.googletagmanager.com"
)


# Where the map page loads MapLibre GL JS from (api/templates/map.html).
MAP_LIBRARY = "https://cdnjs.cloudflare.com"


def content_security_policy(
    image_origin: str, *, analytics: bool = False, map_tiles: str | None = None
) -> str:
    """Scripts from this site only; images from here and the bucket's presigned URLs.

    Styles may be inline (the templates use style attributes); nothing may
    frame the pages, and forms may post only back to this site. With
    ``analytics``, Google Analytics' loader may run and send its hits too.
    With ``map_tiles``, the origin of the basemap, the page may also load
    MapLibre from ``MAP_LIBRARY``, fetch the basemap's style, tiles, fonts
    and icons, and run MapLibre's workers, which it starts from blob URLs.
    """
    ga_scripts = f" {_GA_SCRIPTS}" if analytics else ""
    ga_hits = f" {_GA_HITS}" if analytics else ""
    library = f" {MAP_LIBRARY}" if map_tiles else ""
    tiles = f" {map_tiles}" if map_tiles else ""
    return "; ".join(
        [
            "default-src 'self'",
            f"script-src 'self'{ga_scripts}{library}",
            f"connect-src 'self'{ga_hits}{tiles}",
            f"style-src 'self' 'unsafe-inline'{library}",
            f"img-src 'self' {image_origin}{ga_hits}{tiles}"
            + (" data: blob:" if map_tiles else ""),
            *(["worker-src blob:", "child-src blob:"] if map_tiles else []),
            "object-src 'none'",
            "base-uri 'none'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        ]
    )


# uvicorn configures only its own loggers; make the application's INFO lines
# (secrets loaded, event stored, ...) reach the container log as well.
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )


def _bootstrap(sessions: sessionmaker[Session], settings: Settings) -> None:
    """Seed the agent key and the first admin from the environment."""
    with sessions() as session:
        if settings.agent_key:
            bootstrap_agent(session, settings.agent_id, settings.agent_key)
            log.info("agent key bootstrapped", extra={"agent_id": settings.agent_id})
        if settings.admin_password:
            bootstrap_admin(session, settings.admin_username, settings.admin_password)
            log.info("admin account checked", extra={"username": settings.admin_username})
        session.commit()


def _serve_browsers(application: FastAPI, storage: Storage, settings: Settings) -> None:
    """The page scripts, visitors' images, the origin check on writes, and the security headers.

    Call after the other middleware is added: the origin check then runs
    ahead of the admission gate, so a refused write holds no slot or
    database connection, and the headers middleware runs first of all and
    covers every response, errors and refusals included.
    """
    csrf.install(application)
    # Public, since the sign-in page loads them too.
    application.mount("/static", StaticFiles(directory=STATIC), name="static")
    # Visitors' images come through the API, up to so many bytes a day (api.images).
    application.state.visitor_images = images.VisitorImages(
        storage, images.ImageBudget(int(settings.public_image_gb_per_day * images.GB))
    )
    # A deleted sighting's thumbnail goes with it; the worker's retention
    # deletes run elsewhere, and those age out of the cache instead.
    storage.on_forget.append(application.state.visitor_images.thumbs.drop)
    # Accounts' images are still fetched from the bucket's presigned URLs.
    csp = content_security_policy(storage.public_origin())
    # Only a visitor's page that loads the tag gets this one (api.routes.ui._page),
    # so accounts' pages never allow scripts from Google's hosts.
    application.state.analytics_csp = content_security_policy(
        storage.public_origin(), analytics=True
    )
    # Only the map page (api.routes.sightmap), for whoever opens it.
    application.state.map_csp = content_security_policy(
        storage.public_origin(), map_tiles=origin(settings.map_style)
    )

    @application.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", csp)
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response


async def _admit(request: Request, handle: Callable[[Request], Awaitable[Response]]) -> Response:
    """Run ``handle`` in the request's lane, then read the bucket if it left an image to send."""
    gate: admission.Gate = request.app.state.gate
    visitor_images: images.VisitorImages = request.app.state.visitor_images
    over_limit = visitor_images.refusal(request)
    if over_limit is not None:
        return over_limit
    response = await gate.serve(request, handle)
    image = images.pending(request)
    if image is None:
        return response
    # The route found the image and gave back its slot and connection; the
    # bucket is read here, where a slow read delays only other images.
    return await visitor_images.send(request, image, gate)


async def _timed(request: Request, handle: Callable[[Request], Awaitable[Response]]) -> Response:
    """Run ``handle`` and file how long it took under the request's route (``api.health``).

    The time runs from the request's arrival to its response's headers, any
    wait for a slot included. The route is its template (``/plate/{raw}``),
    so the log names no plate or person.
    """
    requests: RequestLog = request.app.state.requests
    began = monotonic()
    status = 500  # what an exception that escapes becomes
    try:
        response = await handle(request)
        status = response.status_code
        return response
    finally:
        route: str | None = getattr(request.scope.get("route"), "path", None)
        requests.record(route, status, monotonic() - began)


async def _with_session(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    # One session per request; committed on success, rolled back on error.
    session = request.app.state.sessions()
    request.state.session = session
    try:
        response = await call_next(request)
        if response.status_code < 400:
            session.commit()
            if getattr(request.state, "recount", False):
                # A change through the pages (api.routes.ui): what it hid must leave them now.
                request.app.state.about.clear()
                request.app.state.stats.clear()
        else:
            session.rollback()
        return response
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app with its engine, session factory and S3 wrapper on ``app.state``.

    Args:
        settings: Overrides for tests; the environment otherwise.

    Returns:
        The configured application.
    """
    settings = settings or Settings.from_env()
    localtime.configure(settings.timezone)
    engine = make_engine(settings.database_url, statement_timeout_ms=STATEMENT_TIMEOUT_MS)
    sessions = make_session_factory(engine)
    storage = Storage(
        settings.s3_bucket,
        endpoint_url=settings.s3_endpoint_url,
        public_endpoint_url=settings.s3_public_endpoint_url,
        presign_ttl_s=settings.presign_ttl_s,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _bootstrap(sessions, settings)
        yield
        engine.dispose()

    # No interactive docs and no OpenAPI document: the pages are the only
    # interface offered to the public, and the document would list every
    # route, the agent API's included, to anyone who asked.
    application = FastAPI(
        title="lechuza", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    application.state.settings = settings
    application.state.engine = engine
    application.state.sessions = sessions
    application.state.storage = storage
    application.state.login_throttle = LoginThrottle()
    application.state.about = about.FiguresCache()
    application.state.stats = StatsCache()
    application.state.requests = RequestLog()
    application.state.started_at = datetime.now(tz=UTC)
    application.state.nest = NestStore(settings.nest_secret_id, settings.aws_endpoint_url)
    application.state.ring = RingStore(settings.ring_secret_id, settings.aws_endpoint_url)
    application.state.edge_secrets = EdgeSecrets(settings.edge_secret_id, settings.aws_endpoint_url)
    # Street addresses typed on the camera forms; off unless an endpoint is named.
    application.state.geocoder = Geocoder(settings.geocoder_url, near=settings.map_center)
    application.state.jobs = (
        JobQueue(settings.face_queue, settings.aws_endpoint_url)
        if settings.face_queue
        else NullQueue()
    )

    # Bounds the requests holding database connections (api.db.max_in_flight),
    # the edge's and people's in lanes of their own; see api.admission.
    application.state.gate = admission.Gate(*lane_sizes())

    @application.middleware("http")
    async def session_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path == "/healthz" or request.url.path.startswith("/static/"):
            return await call_next(request)  # no database; must answer while others queue
        return await _timed(
            request, lambda req: _admit(req, lambda inner: _with_session(inner, call_next))
        )

    _serve_browsers(application, storage, settings)

    @application.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/readyz")
    def readyz() -> JSONResponse:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:  # pylint: disable=broad-exception-caught
            # Any database error means not ready; the ALB stops routing here.
            log.exception("database readiness check failed")
            return JSONResponse({"status": "db unavailable"}, status_code=503)
        if not storage.ready():
            return JSONResponse({"status": "s3 unavailable"}, status_code=503)
        return JSONResponse({"status": "ready"})

    application.include_router(agent.router)
    application.include_router(account.router)
    application.include_router(account.admin_router)
    application.include_router(ui.router)
    application.include_router(edge.router)
    application.include_router(stats.router)
    application.include_router(sightmap.router)
    application.include_router(health.router)
    return application


app = create_app()
