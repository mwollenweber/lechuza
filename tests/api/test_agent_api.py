"""Tests for the agent endpoints: heartbeat, uploads, events."""

from __future__ import annotations

import uuid

import httpx

EVENT = {
    "camera_id": "front-gate",
    "kind": "vehicle",
    "motion": "passing",
    "track_id": 3,
    "started_at": "2026-11-05T14:00:00+00:00",
    "ended_at": "2026-11-05T14:00:03+00:00",
    "stream": "main",
    "frame_seq": 120,
    "hits": 5,
    "plate": {
        "text": "995GXB",
        "normalized": "995GX8",
        "ocr_confidence": 0.91,
        "char_confidences": [0.9] * 6,
    },
    "reads": [{"seq": 100, "text": "995GXB", "ocr_confidence": 0.9, "detection_confidence": 0.8}],
    "model_versions": {"plate_detector": "d", "plate_ocr": "o"},
    "thresholds": {"min_ocr_confidence": 0.5},
    "hotlist_hits": [
        {
            "hotlist": "stolen",
            "plate": "995 GXB",
            "normalized": "995GX8",
            "note": "n",
            "channels": ["slack"],
        }
    ],
}

CAMERAS = [
    {
        "id": "front-gate",
        "name": "Front gate",
        "location": {"description": "Eleonore at Camp", "lat": 29.9, "lon": -90.1},
        "adapter": "dahua",
        "retention_days": 7,
        "analytics_alpr": True,
    }
]


def test_heartbeat_requires_key(client: httpx.Client) -> None:
    assert client.post("/v1/agent/heartbeat", json={"cameras": []}).status_code == 401
    bad = client.post("/v1/agent/heartbeat", json={"cameras": []}, headers={"X-Agent-Key": "nope"})
    assert bad.status_code == 403


def test_heartbeat_registers_cameras(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    body = {"agent": {"name": "laptop", "version": "0.1.0"}, "cameras": CAMERAS}
    response = client.post("/v1/agent/heartbeat", json=body, headers=agent_headers)
    assert response.status_code == 200
    answer = response.json()
    assert (answer["agent_id"], answer["cameras"]) == ("default", 1)
    # The version of the settings a worker would be sent now.
    config = client.get("/v1/agent/config", headers=agent_headers).json()
    assert answer["config"] == config["version"] != ""
    assert config["settings"] == {}
    assert config["values"] == {}
    page = client.get("/camera/front-gate")
    assert page.status_code == 200
    assert "Front gate" in page.text
    assert "Eleonore at Camp" in page.text


def test_uploads_presign_three_keys(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    event_id = str(uuid.uuid7())
    response = client.post(
        "/v1/agent/uploads",
        json={
            "camera_id": "front-gate",
            "event_id": event_id,
            "started_at": "2026-11-05T14:00:00+00:00",
            "files": ["plate.jpg", "frame.jpg"],
        },
        headers=agent_headers,
    )
    assert response.status_code == 200
    data = response.json()
    assert set(data["urls"]) == {"plate.jpg", "frame.jpg"}
    assert data["keys"]["plate.jpg"] == f"crops/front-gate/2026/11/05/{event_id}/plate.jpg"
    assert "X-Amz-Signature" in data["urls"]["plate.jpg"]


def test_event_round_trip_and_idempotency(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = str(uuid.uuid7())
    body = {
        **EVENT,
        "event_id": event_id,
        "keys": {
            name: f"crops/front-gate/2026/11/05/{event_id}/{name}"
            for name in ("plate.jpg", "frame.jpg")
        },
    }
    first = client.post("/v1/agent/events", json=body, headers=agent_headers)
    assert first.status_code == 201
    assert first.json()["created"] is True
    again = client.post("/v1/agent/events", json=body, headers=agent_headers)
    assert again.status_code == 201
    assert again.json()["created"] is False

    timeline = client.get("/timeline?show=all").text
    assert "995GXB" in timeline
    assert "passing" in timeline
    assert "Front gate" in timeline
    plate = client.get("/plate/995-gxb").text
    assert "1 sighting" in plate
    hits = client.get("/hits").text
    assert "stolen" in hits
    assert "slack" in hits
    camera = client.get("/camera/front-gate").text
    assert "995GXB" in camera  # the camera's default view is its timeline
    assert 'class="subnav"' in camera
    assert "995GX8" in client.get("/camera/front-gate/plates").text
    search = client.get("/search", params={"q": "gxb"}).text
    assert "995GXB" in search
    assert "Nothing matches" in client.get("/search", params={"q": "zzz"}).text

    detail = client.get(f"/event/{event_id}").text
    assert "Plate sighning" not in detail
    assert "Plate sighting" in detail
    assert "Not a plate" in detail
    img = client.get(f"/img/{event_id}/plate.jpg", follow_redirects=False)
    assert img.status_code == 302
    assert f"crops/front-gate/2026/11/05/{event_id}/plate.jpg" in img.headers["location"]
    # The same URL comes back and the browser may keep it, so views do not re-fetch from S3.
    assert img.headers["cache-control"].startswith("private, max-age=")
    again = client.get(f"/img/{event_id}/plate.jpg", follow_redirects=False)
    assert again.headers["location"] == img.headers["location"]
    assert client.get(f"/img/{event_id}/annotated.jpg").status_code == 404
    assert client.get(f"/img/{uuid.uuid7()}/plate.jpg").status_code == 404


def test_event_for_unknown_camera_creates_it(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    body = {**EVENT, "event_id": str(uuid.uuid7()), "camera_id": "side-alley", "hotlist_hits": []}
    assert client.post("/v1/agent/events", json=body, headers=agent_headers).status_code == 201
    assert "side-alley" in client.get("/").text


def test_health_endpoints(client: httpx.Client) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").status_code == 200


def test_plate_text_keeps_only_plate_characters(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    plate = {**EVENT["plate"], "text": "995'<GXB>"}  # type: ignore[dict-item]
    body = {**EVENT, "event_id": str(uuid.uuid7()), "plate": plate, "hotlist_hits": []}
    assert client.post("/v1/agent/events", json=body, headers=agent_headers).status_code == 201
    page = client.get("/plate/995GX8").text
    assert "995GXB" in page
    assert "995&#39;" not in page


def test_event_keys_must_be_the_ones_issued_for_it(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = str(uuid.uuid7())
    issued = client.post(
        "/v1/agent/uploads",
        json={
            "camera_id": "front-gate",
            "event_id": event_id,
            "started_at": EVENT["started_at"],
            "files": ["plate.jpg"],
        },
        headers=agent_headers,
    ).json()["keys"]
    other = str(uuid.uuid7())
    for keys in (
        {"plate.jpg": "enroll/someone/photo.jpg"},
        {"plate.jpg": issued["plate.jpg"].replace(event_id, other)},
        {"frame.jpg": issued["plate.jpg"]},
        {"notes.txt": issued["plate.jpg"]},
    ):
        body = {**EVENT, "event_id": event_id, "hotlist_hits": [], "keys": keys}
        resp = client.post("/v1/agent/events", json=body, headers=agent_headers)
        assert resp.status_code == 422, keys
    body = {**EVENT, "event_id": event_id, "hotlist_hits": [], "keys": issued}
    assert client.post("/v1/agent/events", json=body, headers=agent_headers).status_code == 201
