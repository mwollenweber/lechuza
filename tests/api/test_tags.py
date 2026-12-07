"""Tests for identity nicknames and jobs, and tags on pictures, identities and plates."""

from __future__ import annotations

import uuid

import httpx

from tests.api.helpers import new_identity
from tests.api.test_agent_api import CAMERAS
from tests.api.test_faces import _person_event
from tests.api.test_plate_rules import _post


def _tag(client: httpx.Client, kind: str, target: str, names: str) -> httpx.Response:
    return client.post(
        "/tags/add",
        data={"kind": kind, "target": target, "names": names, "back": "/tags"},
        follow_redirects=False,
    )


def test_identity_job_and_nicknames(client: httpx.Client) -> None:
    pat = new_identity(client, first_name="Pat", last_name="Smith", job="Mail carrier")
    profile = client.get(f"/identity/{pat}").text
    assert 'value="Mail carrier"' in profile
    client.post(
        f"/identity/{pat}",
        data={"first_name": "Pat", "nicknames": "Patty, P", "job": "Courier"},
        follow_redirects=False,
    )
    profile = client.get(f"/identity/{pat}").text
    assert "“Patty, P”" in profile
    assert 'value="Courier"' in profile
    listing = client.get("/identities").text
    assert "“Patty, P”" in listing
    assert "· Courier" in listing


def test_tag_pictures_identities_and_plates(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    car = _post(client, agent_headers, "995GXB", "995GX8")
    face = _person_event(client, agent_headers)
    pat = new_identity(client, first_name="Pat")

    # Comma-separated, case and spacing folded, repeats skipped.
    assert _tag(client, "event", car, "Delivery,  Night  Shift").status_code == 303
    assert _tag(client, "event", car, "delivery").status_code == 303
    assert _tag(client, "identity", pat, "Delivery, neighbor").status_code == 303
    assert _tag(client, "plate", "995 gx8", "delivery").status_code == 303
    assert _tag(client, "event", face, "neighbor").status_code == 303

    event_page = client.get(f"/event/{car}").text
    assert 'href="/tag/delivery"' in event_page
    assert 'href="/tag/night%20shift"' in event_page
    assert 'href="/tag/delivery"' in client.get(f"/identity/{pat}").text
    assert 'href="/tag/delivery"' in client.get("/plate/995GX8").text
    assert 'href="/tag/delivery"' in client.get("/timeline?show=all").text
    assert 'href="/tag/neighbor"' in client.get("/identities").text

    tags = client.get("/tags").text
    assert "night shift" in tags
    tagged = client.get("/tag/Delivery").text
    assert f"/identity/{pat}" in tagged
    assert 'href="/plate/995GX8"' in tagged
    assert f"/event/{car}" in tagged
    assert f"/event/{face}" not in tagged

    # Visitors see tags but cannot change them.
    assert 'href="/tag/delivery"' in anon.get(f"/event/{car}").text
    assert 'action="/tags/add"' not in anon.get(f"/event/{car}").text
    refused = anon.post(
        "/tags/add",
        data={"kind": "plate", "target": "995GX8", "names": "x"},
        follow_redirects=False,
    )
    assert refused.headers["location"].startswith("/login")

    # Remove one; bad input is refused.
    tag_id = event_page.split("/tags/")[1].split("/remove")[0]
    removed = client.post(f"/tags/{tag_id}/remove", data={"back": f"/event/{car}"})
    assert removed.status_code == 200
    assert client.get(f"/event/{car}").text.count('class="tag"') == 1
    assert client.post("/tags/999999/remove").status_code == 404
    assert _tag(client, "event", str(uuid.uuid7()), "x").status_code == 400
    assert _tag(client, "camera", "front-gate", "x").status_code == 400
    assert _tag(client, "plate", "995GX8", " , ").status_code == 400

    # Deleting a picture takes its tags with it.
    client.post(f"/event/{car}/delete", data={})
    assert f"/event/{car}" not in client.get("/tag/delivery").text


def test_merge_carries_tags(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    pat = new_identity(client, first_name="Pat")
    other = new_identity(client, first_name="Patricia")
    _tag(client, "identity", pat, "neighbor")
    _tag(client, "identity", other, "neighbor, dog walker")
    client.post(
        "/identities/merge",
        data={"pick": [f"identity:{pat}", f"identity:{other}"]},
        follow_redirects=False,
    )
    survivor = pat if client.get(f"/identity/{pat}").status_code == 200 else other
    profile = client.get(f"/identity/{survivor}").text
    assert profile.count('href="/tag/neighbor"') == 1
    assert 'href="/tag/dog%20walker"' in profile
