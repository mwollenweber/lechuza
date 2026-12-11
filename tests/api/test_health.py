"""Tests for the admin health page: who may read it, and what it reports."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
from fastapi import FastAPI
from sqlalchemy import select, update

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


REPORT = {
    "version": 1,
    "status": "failing",
    "problems": ["camera front-gate: no frames for 300s"],
    "errors_recent": 3,
    "uptime_s": 7260.0,
    "host": {
        "platform": "Linux 6.8 x86_64",
        "python": "3.14.0",
        "cpus": 8,
        "load": [1.5, 1.2, 1.0],
        "memory_total_mb": 16000,
        "memory_available_mb": 900,
        "process_memory_mb": 2100.5,
        "process_cpu_percent": 180.0,
        "disk_total_gb": 500.0,
        "disk_free_gb": 123.4,
    },
    "uplink": {"pending": 4, "sent": 100, "failed": 1},
    "alerts": {"queued": 2, "delivered": 2, "failed": 0},
    "cameras": [
        {
            "id": "front-gate",
            "enabled": True,
            "hung_restarts": 0,
            "streams": [
                {"stream": "main", "connected": True, "fps": 12.4, "last_frame_age_s": 0.1},
                {"stream": "sub", "connected": False, "fps": 0.0, "last_frame_age_s": None},
            ],
            "analysis": [{"kind": "alpr", "ready": 1, "inference_ms": 41.0}],
        }
    ],
    "config": {
        "fingerprint": "abcdef0123456789",
        "heartbeat_s": 60.0,
        "alerts": ["slack"],
        "watchdog": {"on": True, "no_frames_s": 300.0, "error_limit": 30},
        "cameras": [
            {
                "id": "front-gate",
                "adapter": "dahua",
                "source": "file",
                "running": True,
                "analytics": ["alpr"],
                "detectors": {
                    "alpr": {"on": True, "stream": "main", "every_nth_frame": 5, "model": "m1"}
                },
                "fingerprint": "0011223344556677",
            }
        ],
    },
}


def test_health_shows_each_agents_report(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    body = {"agent": {"name": "laptop", "version": "0.1.0"}, "cameras": CAMERAS}
    client.post("/v1/agent/heartbeat", json=body, headers=agent_headers)
    text = client.get("/health").text
    assert "not reported" in text
    assert 'id="agent-' not in text

    sent = client.post(
        "/v1/agent/heartbeat", json={**body, "health": REPORT}, headers=agent_headers
    )
    assert sent.status_code == 200
    with app.state.sessions() as session:
        agent = session.scalars(select(Agent)).one()
        assert agent.health is not None
        assert agent.health["host"]["cpus"] == 8
        assert agent.health_at is not None
    text = client.get("/health").text
    assert 'href="#agent-' in text
    assert "Edge laptop" in text
    assert "camera front-gate: no frames for 300s" in text
    assert "123.4 GB" in text
    assert "12.4" in text
    assert "alpr 41 ms" in text
    assert "abcdef0123456789" in text
    assert "alpr main/5" in text

    # A report the API cannot read is dropped; the heartbeat and the last report stand.
    bad = {**body, "health": {"status": "on fire"}}
    assert client.post("/v1/agent/heartbeat", json=bad, headers=agent_headers).status_code == 200
    assert "Edge laptop" in client.get("/health").text

    # A report that stopped arriving is marked stale.
    old = datetime.now(tz=UTC) - timedelta(minutes=30)
    with app.state.sessions() as session:
        session.execute(update(Agent).values(health_at=old))
        session.commit()
    assert "(stale)" in client.get("/health").text
