"""The public stats page: unique faces and plates per day, and how often each comes back.

Like every other page it needs no sign-in to view; it only reads. Its
counts are kept for a minute and shared by every request
(``api.stats.StatsCache``), so asking for the page over and over costs the
database one count a minute for each range of days.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from api import stats as stats_queries
from api.auth import get_session
from api.kept import NotCountedError
from api.routes.ui import _page  # pyright: ignore[reportPrivateUsage]

log = logging.getLogger(__name__)

router = APIRouter(tags=["ui"])


@router.get("/stats", response_class=HTMLResponse)
def stats_page(
    request: Request,
    days: int = 30,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """What the cameras collected over the last ``days`` days (7, 30, 90 or 365).

    With no counts to show, the page says so and answers 503 with
    ``Retry-After``: none are kept and this request may not count or wait
    for them (another request is counting and enough are waiting already),
    or the count failed, now or within ``api.kept.RETRY_S`` seconds.
    """
    days = days if days in stats_queries.WINDOWS else 30
    # Before any query of this page's own, so a request that waits for the
    # counts holds no database connection meanwhile.
    counts: stats_queries.Stats | None = None
    try:
        counts = request.app.state.stats.get(session, days)
    except NotCountedError:
        pass
    except Exception:  # pylint: disable=broad-exception-caught
        # Whatever stopped the count (a statement timeout, most likely) is in the log.
        log.exception("could not count the stats page", extra={"days": days})
        session.rollback()  # the failed statement's transaction takes no more queries
    page = _page(
        request,
        session,
        "stats.html",
        title="Stats",
        stats=counts,
        window=days,
        windows=stats_queries.WINDOWS,
    )
    if counts is None:
        page.status_code = 503
        page.headers["Retry-After"] = "5"
    return page
