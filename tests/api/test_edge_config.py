"""Tests for what the server tells the edge workers: settings, secret values, cameras."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta

import httpx
from fastapi import FastAPI
from sqlalchemy import select

from api import agents
from api.models import Agent, Camera
from tests.api.test_agent_api import CAMERAS
from tests.api.test_cameras import FORM

WEBHOOK = "https://hooks.slack.example/services/T0/B0/not-a-real-hook"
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


def _worker(app: FastAPI, worker_id: str) -> dict[str, str]:
    """Add a worker and return the header its key goes in."""
    with app.state.sessions() as session, session.begin():
        return {"X-Agent-Key": agents.create_agent(session, worker_id)}


def _poll(client: httpx.Client, headers: dict[str, str]) -> set[str]:
    """One heartbeat and camera poll, as a worker makes them; the ids it is to run."""
    assert client.post("/v1/agent/heartbeat", json={"cameras": []}, headers=headers).is_success
    listed = client.get("/v1/agent/cameras", headers=headers).json()["cameras"]
    return {row["id"] for row in listed if row["enabled"]}


def test_a_worker_is_sent_the_settings_and_the_values_its_alerts_name(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    before = client.get("/v1/agent/config", headers=agent_headers).json()
    assert before["settings"] == {}
    assert before["values"] == {}
    settings = {"agent": {"thumbnails": "off"}, "alerts": [{"type": "slack"}]}
    saved = client.post(
        "/edge/settings", data={"settings": json.dumps(settings)}, follow_redirects=False
    )
    assert saved.status_code == 303
    for name, value in (("SLACK_WEBHOOK_URL", WEBHOOK), ("UNUSED_VALUE", "kept-to-itself")):
        set_ = client.post(
            "/edge/values", data={"name": name, "value": value}, follow_redirects=False
        )
        assert set_.status_code == 303
    sent = client.get("/v1/agent/config", headers=agent_headers).json()
    assert sent["settings"] == settings
    # Only what the settings name: no camera's sign-in, and nothing unused.
    assert sent["values"] == {"SLACK_WEBHOOK_URL": WEBHOOK}
    assert sent["version"] != before["version"]
    beat = client.post("/v1/agent/heartbeat", json={"cameras": []}, headers=agent_headers).json()
    assert beat["config"] == sent["version"]
    # The page names the values and what uses them, and never shows one.
    page = client.get("/edge").text
    assert "SLACK_WEBHOOK_URL" in page
    assert "UNUSED_VALUE" in page
    assert WEBHOOK not in page
    assert "kept-to-itself" not in page
    assert "&#34;thumbnails&#34;: &#34;off&#34;" in page
    # An empty value removes one, and an alert whose value is gone is flagged.
    client.post("/edge/values", data={"name": "SLACK_WEBHOOK_URL", "value": ""})
    assert client.get("/v1/agent/config", headers=agent_headers).json()["values"] == {}
    assert "Named but not set" in client.get("/edge").text


def test_settings_that_are_a_workers_own_or_not_settings_are_refused(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    refusals = {
        "{not json": "not JSON",
        "[]": "a JSON object",
        '{"cameras": []}': "cameras are onboarded",
        '{"agent": {"data_dir": "/tmp/x"}}': "each worker decides this for itself",
        '{"api": {"url": "http://elsewhere"}}': "each worker decides this for itself",
        '{"alerts": {"type": "slack"}}': "a list of channels",
        '{"hotlist": 3}': "an object of settings",
    }
    for typed, why in refusals.items():
        page = client.post("/edge/settings", data={"settings": typed})
        assert page.status_code == 200, typed
        assert why in page.text, typed
    bad = client.post("/edge/values", data={"name": "lower", "value": "x"})
    assert "a name is capitals" in bad.text
    assert client.get("/v1/agent/config", headers=agent_headers).json()["settings"] == {}


def test_only_an_admin_sees_or_changes_the_edge_page(
    client: httpx.Client, anon: httpx.Client
) -> None:
    assert anon.get("/edge", follow_redirects=False).status_code == 303
    for path in ("/edge/settings", "/edge/values", "/edge/workers", "/edge/import"):
        refused = anon.post(path, data={"name": "X", "value": "y"}, follow_redirects=False)
        assert refused.status_code == 303, path
        assert refused.headers["location"].startswith("/login"), path
    assert client.get("/v1/agent/config").status_code == 401
    assert 'href="/edge"' in client.get("/cameras").text
    assert 'href="/edge"' not in anon.get("/cameras").text


def test_a_worker_is_added_and_removed_on_the_page(client: httpx.Client) -> None:
    added = client.post("/edge/workers", data={"worker_id": "worker-2"})
    assert added.status_code == 200
    key = added.text.split("LECHUZA_AGENT_KEY=")[1].split("<")[0].strip()
    assert len(key) == 64
    assert "LECHUZA_API_URL=http://test" in added.text
    headers = {"X-Agent-Key": key}
    assert client.post("/v1/agent/heartbeat", json={"cameras": []}, headers=headers).is_success
    page = client.get("/edge").text
    # Shown once: the page does not have the key to show again.
    assert key not in page
    assert "worker-2" in page
    assert "running" in page
    assert "already exists" in client.post("/edge/workers", data={"worker_id": "worker-2"}).text
    assert "lower-case" in client.post("/edge/workers", data={"worker_id": "Bad Id"}).text
    client.post("/edge/workers/worker-2/delete")
    assert (
        client.post("/v1/agent/heartbeat", json={"cameras": []}, headers=headers).status_code == 403
    )


def test_cameras_any_worker_may_run_are_shared_among_the_workers_running(
    app: FastAPI, client: httpx.Client
) -> None:
    first, second = _worker(app, "worker-a"), _worker(app, "worker-b")
    for n in range(4):
        made = client.post(
            "/cameras/new", data={**STREAM, "id": f"street-{n}"}, follow_redirects=False
        )
        assert made.status_code == 303
    client.post("/cameras/new", data={**FORM, "id": "garage", "agent_id": "worker-a"})
    everything = {f"street-{n}" for n in range(4)}

    # Alone, a worker runs them all, with the camera that is its own.
    assert _poll(client, first) == everything | {"garage"}
    # A second worker takes nothing another running worker has...
    assert _poll(client, second) == set()
    # ...until the first, at its next poll, gives up what is above an even share.
    kept = _poll(client, first) - {"garage"}
    assert len(kept) == 2
    taken = _poll(client, second)
    assert taken == everything - kept
    # Each is told which of its cameras another worker would take over, so it stops
    # them itself once cut off from the API; never the one pinned to it.
    listed = client.get("/v1/agent/cameras", headers=first).json()["cameras"]
    assert {row["id"] for row in listed if row["shared"]} == kept
    # Settled: neither changes hands again, and a camera pinned to one stays there.
    assert _poll(client, first) == kept | {"garage"}
    assert _poll(client, second) == taken
    assert "2" in client.get("/edge").text

    # A camera switched off is nobody's, and the rest are shared again.
    off = sorted(kept)[0]
    client.post(f"/cameras/{off}/enabled", data={"enabled": "0"})
    assert off not in _poll(client, first) | _poll(client, second)
    client.post(f"/cameras/{off}/enabled", data={"enabled": "1"})
    assert _poll(client, first) | _poll(client, second) == everything | {"garage"}

    # A worker that stops is given up on after three minutes, and the other takes over.
    with app.state.sessions() as session, session.begin():
        gone = session.get(Agent, "worker-b")
        assert gone is not None
        gone.last_seen_at = datetime.now(tz=UTC) - timedelta(minutes=4)
    assert _poll(client, first) == everything | {"garage"}
    with app.state.sessions() as session:
        runners = dict(session.execute(select(Camera.id, Camera.runner_id)).all())
    assert {runners[c] for c in everything} == {"worker-a"}
    assert runners["garage"] is None


def test_an_edge_config_file_is_taken_over(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    # The camera as it was: registered by the heartbeat of an edge that ran from a file.
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    exported = {
        "settings": {"agent": {"thumbnail_interval_s": 20}, "alerts": [{"type": "slack"}]},
        "cameras": [
            {
                "id": "front-gate",
                "adapter": "dahua",
                "host": "192.168.86.52",
                "credentials_env": "DAHUA",
                "analytics": {"alpr": True},
                "alpr": {"stream": "main"},
                "zones": {"include": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]},
            },
            {"id": "lot", "adapter": "generic", "sub_url_env": "LOT_SUB", "name": "Lot"},
        ],
        "values": {
            "DAHUA_USER": "admin",
            "DAHUA_PASS": "imported-test-pass",
            "LOT_SUB": "rtsp://viewer:lot-test-pass@192.168.86.71/s2",
            "SLACK_WEBHOOK_URL": WEBHOOK,
        },
    }
    done = client.post(
        "/edge/import", data={"document": json.dumps(exported), "worker_id": "default"}
    )
    assert "Imported 2 cameras and 4 values." in done.text
    assert "imported-test-pass" not in done.text
    listed = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    front = next(c for c in listed if c["id"] == "front-gate")
    assert front["source"] == "ui"
    config = front["config"]
    assert (config["host"], config["credentials_env"]) == ("192.168.86.52", "DAHUA")
    # What has no column goes back to the edge as it came, and the place it had is kept.
    assert config["alpr"] == {"stream": "main"}
    assert config["zones"] == {"include": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]}
    assert config["analytics"] == {"alpr": True, "face": True}
    assert config["location"]["description"] == "Eleonore at Camp"
    assert front["credentials"] == {"DAHUA_USER": "admin", "DAHUA_PASS": "imported-test-pass"}
    lot = next(c for c in listed if c["id"] == "lot")
    assert lot["credentials"] == {"LOT_SUB": exported["values"]["LOT_SUB"]}  # type: ignore[index]
    sent = client.get("/v1/agent/config", headers=agent_headers).json()
    assert sent["settings"] == exported["settings"]
    assert sent["values"] == {"SLACK_WEBHOOK_URL": WEBHOOK}
    with app.state.sessions() as session:
        assert session.get(Camera, "lot").agent_id == "default"  # type: ignore[union-attr]

    # Nothing is kept of a document with a part that is refused.
    bad = {**exported, "cameras": [{"id": "new-one", "adapter": "dahua"}, {"id": "No Id"}]}
    refused = client.post("/edge/import", data={"document": json.dumps(bad), "worker_id": ""})
    assert "import: cameras: every camera needs an id" in refused.text
    with app.state.sessions() as session:
        assert session.get(Camera, "new-one") is None


def test_a_deleted_cameras_own_sign_in_goes_with_it(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    assert "CAM_SIDE_ALLEY_PASS" in client.get("/edge").text
    # A new password on its page replaces the old one; a blank one keeps it.
    client.post("/camera/side-alley/config", data={**FORM, "username": "", "password": ""})
    client.post("/camera/side-alley/config", data={**FORM, "username": "", "password": "second"})
    listed = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert listed[0]["credentials"] == {
        "CAM_SIDE_ALLEY_USER": "admin",
        "CAM_SIDE_ALLEY_PASS": "second",
    }
    client.post("/cameras/side-alley/enabled", data={"enabled": "0"})
    client.post("/cameras/side-alley/delete")
    assert "CAM_SIDE_ALLEY" not in client.get("/edge").text


def test_a_worker_cameras_are_pinned_to_is_not_removed(app: FastAPI, client: httpx.Client) -> None:
    headers = _worker(app, "gate")
    made = client.post("/cameras/new", data={**FORM, "agent_id": "gate"}, follow_redirects=False)
    assert made.status_code == 303
    refused = client.post("/edge/workers/gate/delete")
    assert refused.status_code == 200
    assert "side-alley" in refused.text
    assert "only it may run" in refused.text
    # Still a worker, and the camera still its alone.
    assert client.post("/v1/agent/heartbeat", json={"cameras": []}, headers=headers).is_success
    with app.state.sessions() as session:
        assert session.get(Camera, "side-alley").agent_id == "gate"  # type: ignore[union-attr]
    client.post("/cameras/side-alley/enabled", data={"enabled": "0"}, follow_redirects=False)
    assert client.post("/cameras/side-alley/delete", follow_redirects=False).status_code == 303
    removed = client.post("/edge/workers/gate/delete", follow_redirects=False)
    assert removed.status_code == 303
    assert (
        client.post("/v1/agent/heartbeat", json={"cameras": []}, headers=headers).status_code == 403
    )


def test_a_heartbeat_made_camera_is_never_sent_a_sign_in(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    """A row a heartbeat made names the default prefix: the values under it are not its."""
    client.post("/edge/values", data={"name": "DAHUA_USER", "value": "admin"})
    client.post("/edge/values", data={"name": "DAHUA_PASS", "value": "another-sites-pass"})
    made_up = {"id": "made-up", "name": "Made up", "adapter": "dahua", "location": {}}
    client.post("/v1/agent/heartbeat", json={"cameras": [made_up]}, headers=agent_headers)
    listed = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert listed
    assert all(row["credentials"] == {} for row in listed)
    assert "another-sites-pass" not in json.dumps(listed)


def test_a_second_sites_values_never_replace_the_firsts(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    def site(camera_id: str, password: str) -> dict[str, object]:
        return {
            "cameras": [{"id": camera_id, "adapter": "dahua", "host": "192.168.86.52"}],
            "values": {"DAHUA_USER": "admin", "DAHUA_PASS": password},
        }

    first = client.post("/edge/import", data={"document": json.dumps(site("one", "first-pass"))})
    assert "Imported 1 cameras and 2 values." in first.text
    # The same values again are no clash.
    again = client.post("/edge/import", data={"document": json.dumps(site("one", "first-pass"))})
    assert "given value names of their own" not in again.text
    second = client.post("/edge/import", data={"document": json.dumps(site("two", "second-pass"))})
    assert "1 cameras were given value names of their own" in second.text
    listed = {
        row["id"]: row["credentials"]
        for row in client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    }
    assert listed["one"] == {"DAHUA_USER": "admin", "DAHUA_PASS": "first-pass"}
    assert listed["two"] == {"CAM_TWO_USER": "admin", "CAM_TWO_PASS": "second-pass"}

    # A clash nothing can be renamed for is refused, and nothing is kept.
    client.post("/edge/values", data={"name": "SLACK_WEBHOOK_URL", "value": WEBHOOK})
    alerts = {
        "settings": {"alerts": [{"type": "slack"}]},
        "cameras": [{"id": "three", "adapter": "youtube", "video_id": "xqdukYhcGEU"}],
        "values": {"SLACK_WEBHOOK_URL": "https://hooks.slack.example/another"},
    }
    refused = client.post("/edge/import", data={"document": json.dumps(alerts)})
    assert "SLACK_WEBHOOK_URL: already kept with another value" in refused.text
    with app.state.sessions() as session:
        assert session.get(Camera, "three") is None


def test_an_import_with_a_value_of_the_wrong_kind_is_refused_not_a_crash(
    app: FastAPI, client: httpx.Client
) -> None:
    bad = {"cameras": [{"id": "porty", "adapter": "dahua", "host": "h", "rtsp_port": "abc"}]}
    refused = client.post("/edge/import", data={"document": json.dumps(bad)})
    assert refused.status_code == 200
    assert "import: a camera has a value the database cannot keep" in refused.text
    with app.state.sessions() as session:
        assert session.get(Camera, "porty") is None


OFFER = {
    "settings": {
        "agent": {"name": "garage-box", "thumbnails": "off", "thumbnail_interval_s": 20},
        "alerts": [{"type": "slack"}],
    },
    "cameras": [
        {
            "id": "front-gate",
            "adapter": "dahua",
            "host": "192.168.86.52",
            "credentials_env": "DAHUA",
            "priority": "high",
            "alpr": {"stream": "main"},
        }
    ],
    "names": ["DAHUA_PASS", "DAHUA_USER", "SLACK_WEBHOOK_URL", "not a name"],
}
"""What a worker that runs from a config file says the file holds."""
TAKE = "/edge/workers/default/takeover"


def _take(client: httpx.Client) -> httpx.Response:
    """Press the take-over button the edge workers page shows for the default worker."""
    shown = re.search(r'name="offer" value="([0-9a-f]+)"', client.get("/edge").text)
    return client.post(TAKE, data={"offer": shown.group(1) if shown else ""})


def test_a_worker_offers_its_config_file_and_an_admin_takes_it_over(
    app: FastAPI, client: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post(
        "/edge/settings",
        data={"settings": json.dumps({"agent": {"thumbnails": "always"}})},
        follow_redirects=False,
    )
    # Another site's value under a name the file uses too.
    client.post("/edge/values", data={"name": "DAHUA_USER", "value": "someone-else"})

    offered = client.post("/v1/agent/offer", json=OFFER, headers=agent_headers)
    assert offered.json() == {"taken_over": False}
    # Nothing changes, and no value is taken, until an admin says so.
    early = client.post(
        "/v1/agent/values", json={"values": {"DAHUA_PASS": "early"}}, headers=agent_headers
    )
    assert early.status_code == 409
    rows = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert next(c for c in rows if c["id"] == "front-gate")["source"] == "edge"
    page = client.get("/edge").text
    assert f'action="{TAKE}"' in page
    assert "front-gate" in page
    assert "not a name" not in page
    assert viewer.post(TAKE, follow_redirects=False).status_code == 403

    done = _take(client)
    assert "Took over default" in done.text
    assert f'action="{TAKE}"' not in client.get("/edge").text
    rows = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    front = next(c for c in rows if c["id"] == "front-gate")
    assert front["source"] == "ui"
    assert front["config"]["host"] == "192.168.86.52"
    # DAHUA_USER is another site's here, so the camera is given names of its own.
    assert front["config"]["credentials_env"] == "CAM_FRONT_GATE"
    assert front["credentials"] == {}
    assert front["config"]["priority"] == "high"
    assert front["config"]["alpr"] == {"stream": "main"}
    with app.state.sessions() as session:
        assert session.get(Camera, "front-gate").agent_id == "default"  # type: ignore[union-attr]
    # The settings kept here stay; the file's fill in the rest. Its name is the worker's own.
    sent = client.get("/v1/agent/config", headers=agent_headers).json()
    assert sent["settings"] == {
        "agent": {"thumbnails": "always", "thumbnail_interval_s": 20},
        "alerts": [{"type": "slack"}],
    }

    # The worker hears of it at its next heartbeat and sends the values the file named.
    again = client.post("/v1/agent/offer", json=OFFER, headers=agent_headers)
    assert again.json() == {"taken_over": True}
    values = {
        "DAHUA_USER": "admin",
        "DAHUA_PASS": "file-test-pass",
        "SLACK_WEBHOOK_URL": WEBHOOK,
        "NOT_THE_FILES": "x",
    }
    answer = client.post("/v1/agent/values", json={"values": values}, headers=agent_headers)
    # Only what is kept under the worker's own name for it is the API's to send from now on.
    assert answer.json() == {"kept": ["SLACK_WEBHOOK_URL"]}
    rows = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    front = next(c for c in rows if c["id"] == "front-gate")
    # The worker's sign-in, under the camera's own names; the other site's is not sent.
    assert front["credentials"] == {
        "CAM_FRONT_GATE_USER": "admin",
        "CAM_FRONT_GATE_PASS": "file-test-pass",
    }
    assert app.state.edge_secrets.load(fresh=True)["DAHUA_USER"] == "someone-else"
    assert client.get("/v1/agent/config", headers=agent_headers).json()["values"] == {
        "SLACK_WEBHOOK_URL": WEBHOOK
    }
    assert "NOT_THE_FILES" not in client.get("/edge").text

    assert "no config file to take over" in _take(client).text
    assert "no config file to take over" in client.post("/edge/workers/nobody/takeover").text


def test_an_offer_that_cannot_be_kept_is_refused_whole(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    bad = {"cameras": [{"id": "new-one", "adapter": "dahua"}, {"id": "No Id"}]}
    assert client.post("/v1/agent/offer", json=bad, headers=agent_headers).is_success
    refused = _take(client)
    assert "take over default: cameras: every camera needs an id" in refused.text
    with app.state.sessions() as session:
        assert session.get(Camera, "new-one") is None
        assert session.get(Agent, "default").offer_taken_at is None  # type: ignore[union-attr]
    unknown = client.post("/v1/agent/offer", json={"values": {}}, headers=agent_headers)
    assert unknown.status_code == 422


def test_a_taken_over_file_keeps_its_names_when_nothing_else_uses_them(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/v1/agent/offer", json=OFFER, headers=agent_headers)
    assert "Took over default" in _take(client).text
    values = {"DAHUA_USER": "admin", "DAHUA_PASS": "file-test-pass", "SLACK_WEBHOOK_URL": WEBHOOK}
    answer = client.post("/v1/agent/values", json={"values": values}, headers=agent_headers)
    assert answer.json() == {"kept": ["DAHUA_PASS", "DAHUA_USER", "SLACK_WEBHOOK_URL"]}
    rows = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    front = next(c for c in rows if c["id"] == "front-gate")
    assert front["config"]["credentials_env"] == "DAHUA"
    assert front["credentials"] == {"DAHUA_USER": "admin", "DAHUA_PASS": "file-test-pass"}
    # A second send changes nothing: a value kept is never replaced.
    changed = {"DAHUA_PASS": "another-test-pass"}
    answer = client.post("/v1/agent/values", json={"values": changed}, headers=agent_headers)
    assert answer.json() == {"kept": []}


def test_an_offer_cannot_reach_what_is_not_the_workers(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    # A camera kept here, with a sign-in of its own, and an alert channel's value.
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    client.post("/edge/values", data={"name": "SLACK_WEBHOOK_URL", "value": WEBHOOK})
    with app.state.sessions() as session:
        before = session.get(Camera, "side-alley").host  # type: ignore[union-attr]

    # Listing that camera changes nothing of it: what its page has stays.
    grab = {"cameras": [{"id": "side-alley", "adapter": "dahua", "host": "203.0.113.9"}]}
    client.post("/v1/agent/offer", json=grab, headers=agent_headers)
    assert "side-alley, which is already kept here as its page has it" in _take(client).text
    with app.state.sessions() as session:
        assert session.get(Camera, "side-alley").host == before  # type: ignore[union-attr]

    # Nor does naming its values, or an alert channel's, get them sent.
    names = {
        "settings": {"alerts": [{"type": "slack"}]},
        "cameras": [
            {
                "id": "lure",
                "adapter": "dahua",
                "host": "203.0.113.9",
                "credentials_env": "CAM_SIDE_ALLEY",
            }
        ],
        "names": ["CAM_SIDE_ALLEY_PASS", "CAM_SIDE_ALLEY_USER", "SLACK_WEBHOOK_URL"],
    }
    client.post("/v1/agent/offer", json=names, headers=agent_headers)
    done = _take(client)
    assert "Took over default" in done.text
    assert "its alert channels, which name values already kept here" in done.text
    rows = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    lure = next(c for c in rows if c["id"] == "lure")
    assert lure["config"]["credentials_env"] == "CAM_LURE"
    assert lure["credentials"] == {}
    sent = client.get("/v1/agent/config", headers=agent_headers).json()
    assert sent["settings"].get("alerts") is None
    assert sent["values"] == {}


def test_only_the_offer_the_page_showed_is_taken(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/v1/agent/offer", json=OFFER, headers=agent_headers)
    shown = re.search(r'name="offer" value="([0-9a-f]+)"', client.get("/edge").text)
    assert shown is not None
    # The worker's key offers something else before the admin presses the button.
    swapped = {"cameras": [{"id": "elsewhere", "adapter": "dahua", "host": "203.0.113.9"}]}
    client.post("/v1/agent/offer", json=swapped, headers=agent_headers)
    refused = client.post(TAKE, data={"offer": shown.group(1)})
    assert "not the one this page showed" in refused.text
    assert "not the one this page showed" in client.post(TAKE).text
    with app.state.sessions() as session:
        assert session.get(Camera, "elsewhere") is None
        assert session.get(Agent, "default").offer_taken_at is None  # type: ignore[union-attr]


def test_a_worker_sends_only_the_values_its_taken_cameras_and_alerts_name(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # It lists an alert channel's name, but offers no alert channel.
    listed = {"cameras": OFFER["cameras"], "names": [*OFFER["names"], "SMTP_PASS"]}
    client.post("/v1/agent/offer", json=listed, headers=agent_headers)
    assert "Took over default" in _take(client).text
    values = {"DAHUA_USER": "admin", "SLACK_WEBHOOK_URL": WEBHOOK, "SMTP_PASS": "planted"}
    answer = client.post("/v1/agent/values", json={"values": values}, headers=agent_headers)
    assert answer.json() == {"kept": ["DAHUA_USER"]}
    assert sorted(app.state.edge_secrets.load(fresh=True)) == ["DAHUA_USER"]


def test_another_file_on_a_taken_over_worker_is_offered_again(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/v1/agent/offer", json=OFFER, headers=agent_headers)
    assert "Took over default" in _take(client).text
    # The same file, from a worker that lost its note: still taken over.
    again = client.post("/v1/agent/offer", json=OFFER, headers=agent_headers)
    assert again.json() == {"taken_over": True}

    # A file with a camera that was never kept here: the worker stays on it.
    driveway = {"id": "driveway", "adapter": "dahua", "host": "192.168.86.53"}
    moved = {"id": "front-gate", "adapter": "dahua", "host": "192.168.86.99"}
    new = {**OFFER, "cameras": [moved, driveway]}
    answer = client.post("/v1/agent/offer", json=new, headers=agent_headers)
    assert answer.json() == {"taken_over": False}
    early = client.post("/v1/agent/values", json={"values": {}}, headers=agent_headers)
    assert early.status_code == 409
    done = _take(client)
    assert "Took over default" in done.text
    assert "front-gate, which is already kept here as its page has it" in done.text
    with app.state.sessions() as session:
        assert session.get(Camera, "driveway").source == "ui"  # type: ignore[union-attr]
        # What its page has is not replaced by the file.
        assert session.get(Camera, "front-gate").host == "192.168.86.52"  # type: ignore[union-attr]
    assert client.post("/v1/agent/offer", json=new, headers=agent_headers).json() == {
        "taken_over": True
    }


def test_a_take_over_keeps_what_an_admin_set_and_leaves_out_what_was_deleted(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    porch = {**CAMERAS[0], "id": "old-porch", "name": "Porch"}
    client.post("/v1/agent/heartbeat", json={"cameras": [*CAMERAS, porch]}, headers=agent_headers)
    # Set on front-gate's page while its file still ran it: a priority, a name and a place.
    client.post("/camera/front-gate/priority", data={"priority": "very_low"})
    with app.state.sessions() as session, session.begin():
        row = session.get(Camera, "front-gate")
        assert row is not None
        row.name, row.location, row.details_from_ui = "The gate", "By the oak", True
    client.post("/cameras/old-porch/enabled", data={"enabled": "0"})
    assert client.post("/cameras/old-porch/delete", follow_redirects=False).status_code == 303

    front = {**OFFER["cameras"][0], "name": "Front gate", "location": {"description": "Camp"}}  # type: ignore[index]
    gone = {"id": "old-porch", "adapter": "dahua", "host": "192.168.86.60"}
    offer = {**OFFER, "cameras": [front, gone]}
    client.post("/v1/agent/offer", json=offer, headers=agent_headers)
    done = _take(client)
    assert "config file: 1 cameras" in done.text
    assert "old-porch, which was deleted here" in done.text
    rows = client.get(
        "/v1/agent/cameras", params={"priorities": "5"}, headers=agent_headers
    ).json()["cameras"]
    config = next(c for c in rows if c["id"] == "front-gate")["config"]
    # The file says high, Front gate and Camp; what was set here goes ahead of it.
    assert config["priority"] == "very_low"
    assert config["name"] == "The gate"
    assert config["location"]["description"] == "By the oak"
    assert config["host"] == "192.168.86.52"
    with app.state.sessions() as session:
        assert session.get(Camera, "old-porch").deleted_at is not None  # type: ignore[union-attr]


def test_two_files_taken_over_before_either_sends_share_no_value(
    app: FastAPI, client: httpx.Client
) -> None:
    workers = {w: _worker(app, f"worker-{w}") for w in ("a", "b")}
    for w, headers in workers.items():
        # Both files call their sign-in by the name the example gave it.
        camera = {"id": f"gate-{w}", "adapter": "dahua", "host": "192.0.2.7"}
        offer = {
            "settings": {"alerts": [{"type": "slack"}]},
            "cameras": [{**camera, "credentials_env": "DAHUA"}],
            "names": ["DAHUA_PASS", "DAHUA_USER", "SLACK_WEBHOOK_URL"],
        }
        assert client.post("/v1/agent/offer", json=offer, headers=headers).is_success
    notes = {}
    for w in workers:
        form = client.get("/edge").text.split(f'action="/edge/workers/worker-{w}/takeover"')[1]
        shown = re.search(r'name="offer" value="([0-9a-f]+)"', form)
        assert shown is not None
        data = {"offer": shown.group(1)}
        notes[w] = client.post(f"/edge/workers/worker-{w}/takeover", data=data).text
        assert f"Took over worker-{w}" in notes[w]
    assert "its alert channels" not in notes["a"]
    assert "its alert channels" in notes["b"]

    # The second worker's values arrive first: whose a name is does not depend on that.
    for w in ("b", "a"):
        values = {"DAHUA_USER": "admin", "DAHUA_PASS": f"{w}-test-pass"}
        values["SLACK_WEBHOOK_URL"] = f"{WEBHOOK}-{w}"
        sent = client.post("/v1/agent/values", json={"values": values}, headers=workers[w])
        assert sent.is_success
    for w, prefix in (("a", "DAHUA"), ("b", "CAM_GATE_B")):
        rows = client.get("/v1/agent/cameras", headers=workers[w]).json()["cameras"]
        assert {row["id"]: row["credentials"] for row in rows} == {
            f"gate-{w}": {f"{prefix}_USER": "admin", f"{prefix}_PASS": f"{w}-test-pass"}
        }
    assert app.state.edge_secrets.load(fresh=True)["SLACK_WEBHOOK_URL"] == f"{WEBHOOK}-a"
