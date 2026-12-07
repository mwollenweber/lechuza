"""Writes must come from this site: one check in front of every route.

``api.users.same_origin`` applies to every non-GET request outside the agent
API, sign-in, sign-out and the password change included. Before, only
admin routes checked, and a request with no ``Origin`` header passed. The
session cookie's SameSite=Lax does not stop a form on a sibling subdomain
(``*.perdidoinstitute.com`` is one site), so the origin itself has to match.

The agent API is exempt: agents authenticate with a key, not a cookie, and
send no ``Origin``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from api import users

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
AGENT_PREFIX = "/v1/agent/"


def refused(request: Request) -> bool:
    """Whether a request is a write that did not come from this site."""
    return (
        request.method not in SAFE_METHODS
        and not request.url.path.startswith(AGENT_PREFIX)
        and not users.same_origin(request)
    )


def install(application: FastAPI) -> None:
    """Add the check; call after the database middleware so it runs first."""

    @application.middleware("http")
    async def same_origin_writes(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if refused(request):
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        return await call_next(request)
