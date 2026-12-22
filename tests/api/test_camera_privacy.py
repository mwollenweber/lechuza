"""Tests for what the camera pages tell a visitor about how a camera is reached: nothing."""

from __future__ import annotations

import httpx

from tests.api.test_agent_api import CAMERAS

DAHUA = {
    "id": "side-alley",
    "name": "Side alley",
    "adapter": "dahua",
    "location": "Camp St alley",
    "address": "1300 Perdido St, New Orleans, LA",
    "host": "192.168.86.52",
    "rtsp_port": "8554",
    "http_port": "8080",
    "channel": "1",
    "username": "admin",
    "password": "camera-test-pass",
    "main_stream": "always",
    "retention_days": "30",
    "analytics_alpr": "1",
}
NEST = {
    "id": "back-yard",
    "name": "Back yard",
    "adapter": "nest",
    "device_id": "AVPHwEuNESTDEVICEID0123456789",
    "location": "Back yard, facing the gate",
    "address": "1340 Poydras St, New Orleans, LA",
    "retention_days": "30",
}
SECRETS = (
    "192.168.86.52",
    "8554",
    "8080",
    "SIDECAM",
    "AVPHwEuNESTDEVICEID0123456789",
    "Camp St alley",
    "Eleonore at Camp",
    "1300 Perdido St",
    "1340 Poydras St",
)


def _cameras(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    for form in (DAHUA, NEST):
        made = client.post("/cameras/new", data=form, follow_redirects=False)
        assert made.status_code == 303, made.text


def test_a_visitor_sees_no_connection_details_or_agents(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    pages = [
        "/cameras",
        "/camera/side-alley/config",
        "/camera/back-yard/config",
        "/camera/front-gate/config",
        "/camera/side-alley",
        "/camera/back-yard/plates",
    ]
    for path in pages:
        got = anon.get(path)
        assert got.status_code == 200, path
        for secret in SECRETS:
            assert secret not in got.text, (path, secret)
        assert "agent" not in got.text.split("<main>")[1].replace("edge agent", ""), path
        assert "<form" not in got.text.split("<main>")[1], path

    # A visitor still learns what a camera does and how long it keeps sightings.
    for path in ("/camera/side-alley/config", "/camera/front-gate/config"):
        summary = anon.get(path).text
        assert "&lt;hidden&gt;, New Orleans, LA" in summary
        assert "<th>retention</th>" in summary
        assert "<th>analytics</th>" in summary
    assert "edge.local.yaml" not in anon.get("/camera/side-alley/config").text
    assert "edge.local.yaml" in anon.get("/camera/front-gate/config").text


def test_accounts_still_see_and_edit_the_connection(
    client: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    listing = client.get("/cameras").text
    assert "192.168.86.52" in listing
    assert "<th>agent</th>" in listing
    for http in (client, viewer):
        config = http.get("/camera/side-alley/config").text
        assert 'name="host" value="192.168.86.52"' in config
        assert "CAM_SIDE_ALLEY_USER" in config
        assert "camera-test-pass" not in config
        assert "agent:" in config
        nest = http.get("/camera/back-yard/config").text
        assert 'value="AVPHwEuNESTDEVICEID0123456789"' in nest
    # Only an admin's form can be submitted.
    assert (
        '<button class="ok" type="submit">Save</button>'
        in client.get("/camera/side-alley/config").text
    )
    assert 'type="submit">Save' not in viewer.get("/camera/side-alley/config").text
    saved = client.post(
        "/camera/side-alley/config", data={**DAHUA, "host": "192.168.86.99"}, follow_redirects=False
    )
    assert saved.status_code == 303
    assert "192.168.86.99" in client.get("/cameras").text
