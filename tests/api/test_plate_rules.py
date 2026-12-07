"""Tests for hiding, hot-listing, and marking plates as errors from the plate page."""

from __future__ import annotations

import uuid

import httpx

from tests.api.test_agent_api import CAMERAS, EVENT


def _post(client: httpx.Client, headers: dict[str, str], text: str, normalized: str) -> str:
    event_id = str(uuid.uuid7())
    body = {
        **EVENT,
        "event_id": event_id,
        "hotlist_hits": [],
        "plate": {**EVENT["plate"], "text": text, "normalized": normalized},
        "reads": [{**EVENT["reads"][0], "text": text}],  # type: ignore[index]
    }  # type: ignore[dict-item]
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return event_id


def test_hide_hotlist_error_and_undo(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _post(client, agent_headers, "995GXB", "995GX8")
    _post(client, agent_headers, "995GXB", "995GX8")
    _post(client, agent_headers, "ABC1234", "A8C1234")
    page = client.get("/plate/995GX8").text
    assert page.count('class="thumb"') == 2  # one clickable crop per sighting
    assert "/plate.jpg" in page
    assert "Hide plate" in page
    assert "Add to hot list" in page
    assert "Mark as error" in page
    assert "No rules for this plate" in page

    # Hide: gone from timeline, search, camera page and landing; plate page still works.
    hide = client.post(
        "/plate/995GX8/rule", data={"kind": "ignore", "note": "my car"}, follow_redirects=False
    )
    assert hide.status_code == 303
    assert hide.headers["location"] == "/plate/995GX8"
    assert "995GXB" not in client.get("/timeline?show=all").text
    assert "995GXB" not in client.get("/search", params={"q": "995"}).text
    assert "995GX8" not in client.get("/camera/front-gate/plates").text
    assert "ABC1234" in client.get("/timeline?show=all").text
    plate = client.get("/plate/995GX8").text
    assert "hidden" in plate
    assert "my car" in plate
    assert "2 sightings" in plate
    lists = client.get("/v1/agent/plates", headers=agent_headers).json()
    assert lists == {"hotlists": [], "ignore": ["995GXB"]}
    assert "hidden" in client.get("/plates").text

    # Hot list: appears in the agent's lists with the note.
    client.post(
        "/plate/A8C1234/rule",
        data={"kind": "hotlist", "hotlist": "stolen", "note": "case 1"},
        follow_redirects=False,
    )
    lists = client.get("/v1/agent/plates", headers=agent_headers).json()
    assert lists["hotlists"] == [{"name": "stolen", "plates": ["ABC1234"], "note": "case 1"}]
    assert "hot list: stolen" in client.get("/plate/A8C1234").text
    dup = client.post("/plate/A8C1234/rule", data={"kind": "hotlist", "hotlist": "stolen"})
    assert dup.status_code == 400
    assert (
        client.post("/plate/A8C1234/rule", data={"kind": "hotlist", "hotlist": ""}).status_code
        == 400
    )
    assert client.post("/plate/A8C1234/rule", data={"kind": "nope"}).status_code == 400

    # Error: sightings labeled wrong with the corrected text, plate hidden, edge ignores it.
    client.post(
        "/plate/A8C1234/rule",
        data={"kind": "error", "true_text": "abc 1284"},
        follow_redirects=False,
    )
    plate = client.get("/plate/A8C1234").text
    assert "marked as error" in plate
    assert "wrong: ABC 1284" in plate
    assert "ABC1234" not in client.get("/timeline?show=all").text
    lists = client.get("/v1/agent/plates", headers=agent_headers).json()
    assert sorted(lists["ignore"]) == ["995GXB", "ABC1234"]

    # Undo the hide: the plate returns to the listings.
    rules_page = client.get("/plates").text
    assert rules_page.count("undo") == 3
    rule_id = client.get("/plate/995GX8").text.split("/plates/rules/")[1].split("/")[0]
    undo = client.post(
        f"/plates/rules/{rule_id}/remove", data={"back": "/plate/995GX8"}, follow_redirects=False
    )
    assert undo.status_code == 303
    assert undo.headers["location"] == "/plate/995GX8"
    assert "995GXB" in client.get("/timeline?show=all").text
    assert client.post("/plates/rules/999999/remove").status_code == 404


def test_hide_from_timeline(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = _post(client, agent_headers, "995GXB", "995GX8")
    _post(client, agent_headers, "ABC1234", "A8C1234")
    page = client.get("/timeline?show=all").text
    assert 'formaction="/plate/995GX8/rule"' in page
    assert 'formaction="/plate/995GX8/rule"' not in anon.get("/timeline?show=all").text

    # The button submits the card's label form with kind=ignore; back returns to the timeline.
    hide = client.post(
        "/plate/995GX8/rule",
        data={
            "event_id": event_id,
            "back": "/timeline?show=all",
            "true_text": "",
            "kind": "ignore",
        },
        follow_redirects=False,
    )
    assert hide.status_code == 303
    assert hide.headers["location"] == "/timeline?show=all"
    timeline = client.get("/timeline?show=all").text
    assert "995GXB" not in timeline
    assert "ABC1234" in timeline
    lists = client.get("/v1/agent/plates", headers=agent_headers).json()
    assert lists["ignore"] == ["995GXB"]
    hidden = client.get("/timeline?show=hidden").text
    assert "995GXB" in hidden
    assert "unhide on plate page" in hidden
    assert "ABC1234" not in hidden
    # An off-site back falls back to the plate page.
    other = client.post(
        "/plate/A8C1234/rule",
        data={"kind": "ignore", "back": "//evil.example"},
        follow_redirects=False,
    )
    assert other.headers["location"] == "/plate/A8C1234"


def test_hidden_plate_in_frame_reads_hides_sighting(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _post(client, agent_headers, "995GXB", "995GX8")
    # Best read is one character off; another frame on the track read the hidden plate.
    body = {
        **EVENT,
        "event_id": str(uuid.uuid7()),
        "hotlist_hits": [],
        "plate": {**EVENT["plate"], "text": "995GXR", "normalized": "995GXR"},
        "reads": [
            {"seq": 100, "text": "995GXR", "ocr_confidence": 0.9, "detection_confidence": 0.8},
            {"seq": 101, "text": "995 GXB", "ocr_confidence": 0.8, "detection_confidence": 0.8},
        ],
    }  # type: ignore[dict-item]
    assert client.post("/v1/agent/events", json=body, headers=agent_headers).status_code == 201
    _post(client, agent_headers, "ABC1234", "A8C1234")
    assert "995GXR" in client.get("/timeline?show=all").text

    client.post("/plate/995GX8/rule", data={"kind": "ignore"}, follow_redirects=False)
    timeline = client.get("/timeline?show=all").text
    assert "995GXR" not in timeline
    assert "ABC1234" in timeline
    assert "995GXR" not in client.get("/search", params={"q": "995"}).text
    assert "995GXR" not in client.get("/camera/front-gate/plates").text
    # The off-by-one plate's own page still lists the sighting.
    assert "1 sighting" in client.get("/plate/995GXR").text
