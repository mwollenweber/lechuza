"""Engine and session factory."""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

POOL_SIZE = 5
POOL_OVERFLOW = 40
"""Up to 45 connections; idle overflow connections close again on return."""

THREADS = 40
"""AnyIO's default worker-thread limit, which runs FastAPI's sync code."""

AGENT_SLOTS = 5
"""Requests in flight kept for the edge agents; one edge uses one or two."""

STATEMENT_TIMEOUT_MS = 15_000
"""Longest a single statement of an API request may run."""


def max_in_flight() -> int:
    """How many requests the API may work on at once without deadlocking.

    A request checks out its connection in one threadpool hop (the user
    lookup in the router dependency) and keeps it while it waits for a
    second hop to run the endpoint. Admit more requests than there are
    connections, as a timeline page loading its images over HTTP/2 does,
    and the first ones hold every connection while the rest hold every
    thread waiting for one: nothing finishes until the pool times out, and
    a steady stream of requests keeps it that way. Admitting at most half
    the connections (one spare per request) and fewer requests than threads
    guarantees each admitted request both; the session middleware queues
    the rest.
    """
    return max(1, min((POOL_SIZE + POOL_OVERFLOW) // 2, THREADS // 2))


def lane_sizes() -> tuple[int, int]:
    """How ``max_in_flight`` is split: slots for ``/v1/agent/*``, slots for the rest.

    The two never borrow from each other, so page loads cannot take the
    slots the edge stores sightings through (see ``api.admission``).
    """
    total = max_in_flight()
    agent = min(AGENT_SLOTS, max(1, total // 2))
    return agent, max(1, total - agent)


def make_engine(database_url: str, *, statement_timeout_ms: int | None = None) -> Engine:
    """Create the engine with pre-ping so a recycled RDS connection is noticed.

    Args:
        database_url: Where Postgres is.
        statement_timeout_ms: Have Postgres cancel any statement that runs
            longer; the API sets it so one slow query cannot hold a request
            slot for long. Left unset for the worker and the command-line tools.
    """
    connect_args = (
        {"options": f"-c statement_timeout={statement_timeout_ms}"} if statement_timeout_ms else {}
    )
    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=POOL_SIZE,
        max_overflow=POOL_OVERFLOW,
        connect_args=connect_args,
        future=True,
    )


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Session factory bound to ``engine``."""
    return sessionmaker(bind=engine, expire_on_commit=False)


def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Yield a session that commits on success and rolls back on error."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
