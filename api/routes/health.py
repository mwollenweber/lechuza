"""The admin health page: the edge workers, request timings, lanes, and the database.

Admins only, reads included: it names agents and their versions, and shows
how close the site is to its limits. A visitor is sent to the sign-in
page; a signed-in account without the role gets a 403.

The request log, the lanes and the process are read from memory. The
database's numbers cost a handful of queries on each view, none of which
scans the sightings (the labeled lights-only police sightings are read,
a few hundred); if they fail, the page says so and still shows the rest,
since a database in trouble is when the page is wanted.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from api import edgeconf, health, police_recheck, users
from api.auth import get_session
from api.routes.ui import _page  # pyright: ignore[reportPrivateUsage]
from api.storage import Storage

log = logging.getLogger(__name__)

router = APIRouter(tags=["ui"], dependencies=[Depends(users.require_admin)])


def _bucket(storage: Storage) -> tuple[bool, float]:
    """Whether the image bucket answers, and how many milliseconds it took to say."""
    began = time.monotonic()
    ready = storage.ready()
    return ready, (time.monotonic() - began) * 1000


@router.get("/health", response_class=HTMLResponse)
def health_page(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """How the API, its database, the bucket and the edge are doing right now."""
    state = request.app.state
    # Read first: the queries below would otherwise count toward their own page.
    requests: health.RequestLog = state.requests
    timings, routes, loads = requests.timings(), requests.routes(), state.gate.loads()
    database: health.Database | None = None
    ingest: health.Ingest | None = None
    fleet: health.Fleet | None = None
    lights: police_recheck.Score | None = None
    try:
        database = health.database(session)
        ingest = health.ingest(session)
        fleet = health.fleet(session, ingest.agents)
        lights = police_recheck.score(session)
    except Exception:  # pylint: disable=broad-exception-caught
        # A statement timeout, most likely; the detail is in the log.
        log.exception("could not read the database for the health page")
        session.rollback()  # the failed statement's transaction takes no more queries
    bucket_ready, bucket_ms = _bucket(state.storage)
    now = datetime.now(tz=UTC)

    def ago(at: datetime) -> str:
        return health.duration((now - at).total_seconds())

    return _page(
        request,
        session,
        "health.html",
        title="Health",
        process=health.process(state.started_at),
        timings=timings,
        routes=routes,
        requests=requests,
        window_min=int(health.WINDOW_S // 60),
        stale_min=int(health.STALE_S // 60),
        kept=health.KEPT_REQUESTS,
        ago=ago,
        loads=loads,
        pool=health.pool(state.engine),
        database=database,
        ingest=ingest,
        fleet=fleet,
        busy_percent=health.BUSY_PERCENT,
        overloaded_percent=health.OVERLOADED_PERCENT,
        disk_low=health.disk_low,
        live_min=int(edgeconf.LIVE_S // 60),
        lights=lights,
        bucket_ready=bucket_ready,
        bucket_ms=bucket_ms,
        images_spent_mb=state.visitor_images.budget.spent / 2**20,
        images_allowed_mb=state.visitor_images.budget.bytes_per_day / 2**20,
        duration=health.duration,
    )
