"""Agent authentication: a per-agent key sent in ``X-Agent-Key``, stored as SHA-256."""

from __future__ import annotations

import hashlib
import hmac
from datetime import UTC, datetime

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.models import Agent


def hash_key(key: str) -> str:
    """SHA-256 hex of an API key."""
    return hashlib.sha256(key.encode()).hexdigest()


def bootstrap_agent(session: Session, agent_id: str, key: str) -> None:
    """Create or update the agent row for a key supplied by the environment.

    Locally the key comes from ``.env``; on AWS the per-agent key seed is a
    Secrets Manager secret injected into the task.
    """
    agent = session.get(Agent, agent_id)
    if agent is None:
        agent = Agent(id=agent_id, name=agent_id, api_key_hash=hash_key(key))
        session.add(agent)
    else:
        agent.api_key_hash = hash_key(key)


def get_session(request: Request) -> Session:
    """Request-scoped session; the route commits."""
    return request.state.session  # type: ignore[no-any-return]


def current_agent(
    session: Session = Depends(get_session),  # noqa: B008
    x_agent_key: str | None = Header(default=None),
) -> Agent:
    """Resolve and touch the agent for a request, or reject it."""
    if not x_agent_key:
        raise HTTPException(status_code=401, detail="missing X-Agent-Key")
    digest = hash_key(x_agent_key)
    for agent in session.scalars(select(Agent)):
        if hmac.compare_digest(agent.api_key_hash, digest):
            agent.last_seen_at = datetime.now(tz=UTC)
            return agent
    raise HTTPException(status_code=403, detail="unknown agent key")
