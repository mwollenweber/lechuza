"""Edge agents managed from a shell: each site box gets its own key."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from api.agents import create_agent, delete_agent, list_agents, rotate_key


def _heartbeat(anon: httpx.Client, key: str) -> int:
    resp = anon.post("/v1/agent/heartbeat", json={"cameras": []}, headers={"X-Agent-Key": key})
    return resp.status_code


def test_new_agent_key_works_and_rotation_revokes_it(app: FastAPI, anon: httpx.Client) -> None:
    with app.state.sessions() as session, session.begin():
        key = create_agent(session, "site-b", "Site B box")
    assert len(key) == 64
    assert _heartbeat(anon, key) == 200

    with app.state.sessions() as session, session.begin():
        new = rotate_key(session, "site-b")
    assert _heartbeat(anon, key) == 403
    assert _heartbeat(anon, new) == 200

    with app.state.sessions() as session, session.begin():
        assert "site-b" in [a.id for a in list_agents(session)]
        delete_agent(session, "site-b")
    assert _heartbeat(anon, new) == 403


def test_agent_ids_are_checked(app: FastAPI) -> None:
    with app.state.sessions() as session, session.begin():
        create_agent(session, "site-c")
        with pytest.raises(ValueError, match="already exists"):
            create_agent(session, "site-c")
        with pytest.raises(ValueError, match="lower-case"):
            create_agent(session, "Site C")
        with pytest.raises(ValueError, match="no agent"):
            rotate_key(session, "nobody")
