"""Tests for the admin health page: who may read it, and what it reports."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
from fastapi import FastAPI
from sqlalchemy import select, update

from api import agents, health
from api.models import Agent, Camera
from tests.api.helpers import seen
from tests.api.test_agent_api import CAMERAS
from tests.api.test_cameras import FORM

STREAM = {
    **FORM,
    "adapter": "youtube",
    "host": "",
    "video_id": "xqdukYhcGEU",
    "agent_id": "",
    "username": "",
    "password": "",
}
"""A public stream: a camera any worker may run."""

PROVISION = '<button class="ok" title="adds'
"""The start of the button that adds a worker; offered only when the workers are not healthy."""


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
    # The edge: a worker and a camera that just reported, and what they sent.
    assert "Edge workers: healthy" in text
    assert "1 of 1 worker running · processing 1 camera</div>" in text
    assert '<div class="stat mono">0.1.0</div>' in text
    assert '<a href="/camera/front-gate">Front gate</a> <span class="stat">(pinned)</span>' in text
    assert "reporting</div>" in text
    assert '<div class="n">2</div><div class="k">in the last 24 hours</div>' in text
    # The face waits for a worker that these tests do not run.
    assert '<div class="n warn">1</div><div class="k">faces waiting for the worker' in text

    # A camera that went quiet is called late, and its worker stopped.
    quiet = datetime.now(tz=UTC) - timedelta(minutes=30)
    with app.state.sessions() as session:
        session.execute(update(Agent).values(last_seen_at=quiet))
        session.execute(update(Camera).values(last_seen_at=quiet))
        session.commit()
    text = client.get("/health").text
    assert "1 late</div>" in text
    assert text.count(" · late") == 1
    assert "Edge workers: not healthy" in text
    assert "<li>No worker is running</li>" in text
    assert "<li>default has not reported for 30m" in text
    assert "not being read" in text

    # A disabled camera is not expected to report, and is no worker's.
    client.post("/cameras/front-gate/enabled", data={"enabled": "0"}, follow_redirects=False)
    text = client.get("/health").text
    assert "late</div>" not in text
    assert "(pinned)" not in text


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
    assert '<td colspan="2"><span class="stat">not reported</span></td>' in text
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
    assert "Edge default" in text
    # Its self-check and its memory make it unhealthy; its load, 1.2 on 8 CPUs, does not.
    assert "Edge workers: not healthy" in text
    assert "self-check is failing: camera front-gate: no frames for 300s</li>" in text
    assert "<li>default has 6% of its memory free</li>" in text
    assert '<td class="num ">15%</td>' in text
    assert '<span class="badge wrong">failing</span>' in text
    assert "camera front-gate: no frames for 300s" in text
    assert "123.4 GB" in text
    assert "12.4" in text
    assert "alpr 41 ms" in text
    assert "abcdef0123456789" in text
    assert "alpr main/5" in text

    # A report the API cannot read is dropped; the heartbeat and the last report stand.
    bad = {**body, "health": {"status": "on fire"}}
    assert client.post("/v1/agent/heartbeat", json=bad, headers=agent_headers).status_code == 200
    assert "Edge default" in client.get("/health").text

    # A report that stopped arriving is marked stale.
    old = datetime.now(tz=UTC) - timedelta(minutes=30)
    with app.state.sessions() as session:
        session.execute(update(Agent).values(health_at=old))
        session.commit()
    text = client.get("/health").text
    assert "watchdog self-check · stale" in text
    # What it said half an hour ago is not held against it now.
    assert "Edge workers: healthy" in text
    assert "self-check is failing" not in text


def _worker(app: FastAPI, worker_id: str) -> dict[str, str]:
    """Add a worker and return the header its key goes in."""
    with app.state.sessions() as session, session.begin():
        return {"X-Agent-Key": agents.create_agent(session, worker_id)}


def _no_workers(app: FastAPI) -> None:
    """Remove every worker, the one the API starts with included."""
    with app.state.sessions() as session, session.begin():
        for agent in agents.list_agents(session):
            agents.delete_agent(session, agent.id)


def _report(load: float) -> dict[str, object]:
    """A passing health report from a 4-CPU host at this 5-minute load average."""
    host = {"cpus": 4, "load": [load, load, load], "memory_total_mb": 8000}
    return {"status": "ok", "host": {**host, "memory_available_mb": 6000}}


def _poll(client: httpx.Client, headers: dict[str, str], load: float, **host: object) -> set[str]:
    """One heartbeat and camera poll, as a worker makes them; the ids it is to run.

    ``host`` adds to or overrides the report's host, for its disk.
    """
    report = _report(load)
    report["host"] = {**report["host"], **host}  # type: ignore[dict-item]
    beat = {"cameras": [], "health": report}
    assert client.post("/v1/agent/heartbeat", json=beat, headers=headers).is_success
    listed = client.get("/v1/agent/cameras", headers=headers).json()["cameras"]
    return {row["id"] for row in listed if row["enabled"]}


def test_healthy_workers_show_their_cameras_and_load_and_no_button(
    app: FastAPI, client: httpx.Client
) -> None:
    _no_workers(app)
    first, second = _worker(app, "worker-a"), _worker(app, "worker-b")
    for n in range(4):
        client.post("/cameras/new", data={**STREAM, "id": f"street-{n}", "name": f"Street {n}"})
    _poll(client, first, 1.0)
    _poll(client, second, 2.0)
    mine = _poll(client, first, 1.0)
    theirs = _poll(client, second, 2.0)
    assert (len(mine), len(theirs)) == (2, 2)

    text = client.get("/health").text
    assert "Edge workers: healthy" in text
    assert "2 of 2 workers running · processing 4 cameras · 38% load on average</div>" in text
    assert '<div class="n ok">healthy</div>' in text
    assert PROVISION not in text
    assert '<a href="/edge">manage workers</a>' in text
    # Each worker's row: its load, and the cameras it was given.
    rows = text.split('id="workers"')[1].split("</table>")[0].split("<tr>")[2:]
    assert len(rows) == 2
    for row, load, cameras in zip(rows, ("25%", "50%"), (mine, theirs), strict=True):
        assert f'<td class="num ">{load}</td>' in row
        assert '<span class="badge correct">healthy</span>' in row
        assert {c for c in mine | theirs if f'href="/camera/{c}"' in row} == cameras
        assert "(pinned)" not in row


def test_unhealthy_workers_offer_a_new_worker_that_takes_a_share(
    app: FastAPI, client: httpx.Client
) -> None:
    _no_workers(app)
    only = _worker(app, "worker-a")
    for n in range(4):
        client.post("/cameras/new", data={**STREAM, "id": f"street-{n}"})
    assert len(_poll(client, only, 3.9)) == 4

    text = client.get("/health").text
    assert "Edge workers: not healthy" in text
    assert '<div class="n bad">unhealthy</div>' in text
    assert "<li>worker-a is at 98% load</li>" in text
    assert '<span class="badge not_a_plate">overloaded</span>' in text
    assert "an even share of the 4 cameras any worker may run." in text
    # The button names a worker nobody has yet and posts it to the workers page.
    assert PROVISION in text
    form = text.split('<form method="post" action="/edge/workers" data-once>')[1].split("</form>")[
        0
    ]
    assert 'name="worker_id" value="worker-2"' in form

    added = client.post("/edge/workers", data={"worker_id": "worker-2"})
    assert added.status_code == 200
    assert "Worker worker-2 added." in added.text
    assert 'href="/health#workers"' in added.text
    key = added.text.split("LECHUZA_AGENT_KEY=")[1].split("<")[0].strip()
    # Pressing it twice (or reloading the answer) adds nothing more.
    assert "already exists" in client.post("/edge/workers", data={"worker_id": "worker-2"}).text

    # Added and not started: shown, takes nothing, and the next one offered is another.
    text = client.get("/health").text
    assert '<span class="badge none">not started</span>' in text
    assert "1 of 2 workers running · processing 4 cameras" in text
    assert 'name="worker_id" value="worker-3"' in text
    assert 'Already added and not started yet: <span class="mono">worker-2</span>. Start it' in text

    # Started, it takes half the cameras, and both are healthy once the load has fallen.
    new = {"X-Agent-Key": key}
    _poll(client, new, 0.2)
    assert len(_poll(client, only, 1.6)) == 2
    assert len(_poll(client, new, 1.6)) == 2
    text = client.get("/health").text
    assert "Edge workers: healthy" in text
    assert "2 of 2 workers running · processing 4 cameras · 40% load on average</div>" in text
    assert PROVISION not in text


def test_cameras_nobody_runs_make_the_workers_unhealthy(app: FastAPI, client: httpx.Client) -> None:
    # No worker at all, and a camera for one.
    client.post("/cameras/new", data={**STREAM, "id": "street-0", "name": "Canal St"})
    _no_workers(app)
    text = client.get("/health").text
    assert "Edge workers: not healthy" in text
    assert "<li>No worker has been added yet</li>" in text
    assert "<li>1 camera waiting for a worker: Canal St</li>" in text
    assert 'name="worker_id" value="worker-1"' in text

    # A worker that takes it makes them healthy; when it stops, the camera waits again.
    only = _worker(app, "worker-1")
    assert _poll(client, only, 0.4) == {"street-0"}
    assert "Edge workers: healthy" in client.get("/health").text
    with app.state.sessions() as session, session.begin():
        session.execute(
            update(Agent).values(last_seen_at=datetime.now(tz=UTC) - timedelta(minutes=4))
        )
    text = client.get("/health").text
    assert "<li>No worker is running</li>" in text
    assert "<li>worker-1 has not reported for 4m" in text
    assert "<li>1 camera waiting for a worker: Canal St</li>" in text
    assert "0 of 1 worker running · processing 0 cameras</div>" in text


def test_a_camera_pinned_to_a_worker_that_never_started_is_a_problem(
    app: FastAPI, client: httpx.Client
) -> None:
    _no_workers(app)
    running = _worker(app, "worker-a")
    _worker(app, "worker-b")
    _poll(client, running, 0.4)
    assert "Edge workers: healthy" in client.get("/health").text

    form = {**STREAM, "id": "gate", "name": "Gate", "agent_id": "worker-b"}
    client.post("/cameras/new", data=form)
    text = client.get("/health").text
    assert "Edge workers: not healthy" in text
    assert "<li>worker-b has not started, and 1 camera only it may run is not being read" in text


def test_a_camera_on_its_way_to_a_worker_is_not_a_problem_until_nobody_takes_it(
    app: FastAPI, client: httpx.Client
) -> None:
    _no_workers(app)
    first, second = _worker(app, "worker-a"), _worker(app, "worker-b")
    _poll(client, first, 0.4)
    arriving = "Being given to a worker, within a minute or two: "

    # Just added: the running worker takes it at its next poll.
    for n in range(2):
        client.post("/cameras/new", data={**STREAM, "id": f"street-{n}", "name": f"Street {n}"})
    text = client.get("/health").text
    assert "Edge workers: healthy" in text
    assert f"{arriving}Street 0, Street 1." in text
    assert len(_poll(client, first, 0.4)) == 2
    assert arriving not in client.get("/health").text

    # A worker that starts is handed its share, in two polls.
    _poll(client, second, 0.4)
    assert len(_poll(client, first, 0.4)) == 1
    text = client.get("/health").text
    assert "Edge workers: healthy" in text
    assert f"{arriving}Street 1." in text

    # Nobody took it in three minutes, though workers are running.
    old = datetime.now(tz=UTC) - timedelta(minutes=4)
    with app.state.sessions() as session, session.begin():
        session.execute(update(Camera).values(last_seen_at=old, updated_at=old))
    text = client.get("/health").text
    assert "Edge workers: not healthy" in text
    assert "<li>1 camera waiting for a worker: Street 1</li>" in text

    # Switched off and on again, it is on its way once more.
    for enabled in ("0", "1"):
        client.post("/cameras/street-1/enabled", data={"enabled": enabled}, follow_redirects=False)
    assert "Edge workers: healthy" in client.get("/health").text


def test_the_forms_that_show_a_new_key_are_sent_once(app: FastAPI, client: httpx.Client) -> None:
    _no_workers(app)
    for url in ("/health", "/edge"):
        assert '<form method="post" action="/edge/workers" data-once' in client.get(url).text


def test_workers_that_report_the_same_name_are_told_apart(
    app: FastAPI, client: httpx.Client
) -> None:
    _no_workers(app)
    # Every worker runs on one settings document, so each reports its name: "edge".
    for worker_id in ("home-mini", "worker-2"):
        beat = {"agent": {"name": "edge"}, "cameras": [], "health": _report(3.9)}
        headers = _worker(app, worker_id)
        assert client.post("/v1/agent/heartbeat", json=beat, headers=headers).is_success
    text = client.get("/health").text
    for worker_id in ("home-mini", "worker-2"):
        assert f"<li>{worker_id} is at 98% load</li>" in text
        assert f'<a href="#agent-{worker_id}">{worker_id}</a>' in text
        assert f"<h2>Edge {worker_id} <span" in text
    assert "edge is at" not in text


def test_low_disk_is_ten_percent_or_two_gigabytes() -> None:
    assert health.disk_low(5.1, 58.9)
    assert not health.disk_low(6.0, 58.9)
    # A small disk is low under 2 GB, whatever share that is.
    assert health.disk_low(1.9, 8.0)
    assert not health.disk_low(2.0, 8.0)
    # A large disk is low under 20 GB, not under a tenth of it.
    assert not health.disk_low(90.0, 1000.0)
    assert health.disk_low(19.9, 1000.0)
    assert health.disk_low(1.5, None)
    assert not health.disk_low(None, 500.0)


def test_a_worker_low_on_disk_is_unhealthy_and_shows_its_free_disk(
    app: FastAPI, client: httpx.Client
) -> None:
    _no_workers(app)
    only = _worker(app, "worker-a")
    client.post("/cameras/new", data={**STREAM, "id": "street-0"})
    assert _poll(client, only, 1.0, disk_total_gb=58.9, disk_free_gb=5.1)

    text = client.get("/health").text
    assert "Edge workers: not healthy" in text
    assert (
        "<li>worker-a has 5.1 GB of 59 GB disk free; when it fills, sightings are lost. "
        "Free space on its computer</li>"
    ) in text
    assert '<span class="badge wrong">low on disk</span>' in text
    row = text.split('id="workers"')[1].split("</table>")[0].split("<tr>")[2]
    assert '<td class="num bad">5.1 GB <span class="stat">of 59</span></td>' in row
    # Another worker would not free its disk, so none is offered.
    assert PROVISION not in text
    assert '<a href="/edge">manage workers</a>' in text
    # Its own section marks the figure too.
    assert '<div class="n bad">5.1 GB</div><div class="k">disk free of 59 GB</div>' in text

    # Overloaded as well: another worker would help with that, so one is offered.
    _poll(client, only, 3.9, disk_total_gb=58.9, disk_free_gb=5.1)
    text = client.get("/health").text
    assert '<span class="badge not_a_plate">overloaded</span>' in text
    assert PROVISION in text

    # Space freed: healthy, and the column still says how much there is.
    _poll(client, only, 1.0, disk_total_gb=58.9, disk_free_gb=17.0)
    text = client.get("/health").text
    assert "Edge workers: healthy" in text
    assert "disk free;" not in text
    assert '<td class="num ">17.0 GB <span class="stat">of 59</span></td>' in text
