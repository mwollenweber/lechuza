"""Tests for the admin health page: who may read it, and what it reports."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
from fastapi import FastAPI
from sqlalchemy import update

from api import health
from api.models import Agent, Camera
from tests.api.helpers import seen
from tests.api.test_agent_api import CAMERAS


def test_health_is_for_admins_only(
    client: httpx.Client, viewer: httpx.Client, anon: httpx.Client
) -> None:
    assert client.get("/health").status_code == 200
    assert viewer.get("/health").status_code == 403
    sent = anon.get("/health", follow_redirects=False)
    assert sent.status_code == 303
    assert sent.headers["location"].startswith("/login")
    # Only an admin is offered the link.
    assert 'href="/health"' in client.get("/").text
    assert 'href="/health"' not in viewer.get("/").text
    assert 'href="/health"' not in anon.get("/").text


def test_health_reports_requests_lanes_the_database_and_the_edge(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    body = {"agent": {"name": "laptop", "version": "0.1.0"}, "cameras": CAMERAS}
    client.post("/v1/agent/heartbeat", json=body, headers=agent_headers)
    seen(client, agent_headers, 0, plate="ABC123")
    seen(client, agent_headers, 0, face=True)
    client.get("/plate/ABC123")
    client.get("/no-such-page")

    page = client.get("/health")
    assert page.status_code == 200
    text = page.text
    # Requests are filed under their route, never the address asked for.
    assert '<td class="mono">/plate/{raw}</td>' in text
    assert '<td class="mono">/v1/agent/events</td>' in text
    assert f'<td class="mono">{health.NO_ROUTE}</td>' in text
    assert "ABC123" not in text
    assert "no-such-page" not in text
    for lane in ("edge agents", "pages", "visitors&#39; images", "accounts&#39; thumbnails"):
        assert f"<td>{lane}</td>" in text
    assert "1 of " in text  # this request holds a slot of the pages' lane
    # The database, by its own account.
    assert "Postgres 16" in text
    assert '<td class="mono">event</td>' in text
    assert "The database could not be read" not in text
    # The edge: an agent and a camera that just reported, and what they sent.
    assert "<td>laptop</td>" in text
    assert '<td class="mono">0.1.0</td>' in text
    assert '<a href="/camera/front-gate">Front gate</a>' in text
    assert "reporting</div>" in text
    assert '<div class="n">2</div><div class="k">in the last 24 hours</div>' in text
    # The face waits for a worker that these tests do not run.
    assert '<div class="n warn">1</div><div class="k">faces waiting for the worker' in text

    # An agent and a camera that went quiet are called late.
    quiet = datetime.now(tz=UTC) - timedelta(minutes=30)
    with app.state.sessions() as session:
        session.execute(update(Agent).values(last_seen_at=quiet))
        session.execute(update(Camera).values(last_seen_at=quiet))
        session.commit()
    text = client.get("/health").text
    assert "2 late</div>" in text
    assert text.count(" · late") == 2

    # A disabled camera is not expected to report.
    client.post("/cameras/front-gate/enabled", data={"enabled": "0"}, follow_redirects=False)
    assert "1 late</div>" in client.get("/health").text


def test_health_still_answers_when_the_database_cannot_be_read(
    client: httpx.Client, monkeypatch: object
) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("statement timeout")

    monkeypatch.setattr(health, "database", broken)  # type: ignore[attr-defined]
    page = client.get("/health")
    assert page.status_code == 200
    assert "The database could not be read for this page" in page.text
    assert "Slowest routes" in page.text
    assert '<div class="n bad">failing</div>' in page.text
