"""Tests for the edge API client, spool and uplink against a mocked API."""

# pylint: disable=redefined-outer-name,too-many-return-statements,too-many-branches

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import get_args, get_type_hints

import httpx
import pytest

from api.routes.agent import IMAGE_NAMES
from api.schemas import UploadRequest
from api.storage import MORE_PICTURES as API_PICTURES
from edge.api_client import MORE_IMAGES, ApiClient, ApiError, EventSpool, Uplink
from edge.police import MORE_PICTURES as EDGE_PICTURES


def _event_dir(root: Path, camera: str, event_id: str) -> Path:
    directory = root / camera / event_id
    directory.mkdir(parents=True)
    record = {
        "event_id": event_id,
        "camera_id": camera,
        "started_at": "2026-11-05T14:00:00.000+00:00",
        "ended_at": "2026-11-05T14:00:03.000+00:00",
        "plate": {"text": "995GXB", "normalized": "995GX8", "ocr_confidence": 0.9},
    }
    (directory / "event.json").write_text(json.dumps(record))
    for name in ("plate.jpg", "frame.jpg", "annotated.jpg"):
        (directory / name).write_bytes(b"\xff\xd8" + name.encode() + b"\xff\xd9")
    return directory


class FakeApi:
    """Records what the edge sends; can be told to fail."""

    def __init__(self) -> None:
        self.heartbeats: list[dict[str, object]] = []
        self.events: list[dict[str, object]] = []
        self.puts: dict[str, bytes] = {}
        self.plates: dict[str, object] = {"hotlists": [], "ignore": []}
        self.registry: list[dict[str, object]] = []
        self.heartbeat_status = 200
        self.face_hits: list[dict[str, object]] | None = None
        """The face hot list alerts owed; ``None`` for an API that predates them (a 404)."""
        self.face_hit_polls = 0
        self.acked: list[list[str]] = []
        self.ack_status = 200
        self.fail = False
        self.refuse_files: set[str] = set()
        """File names ``/uploads`` answers 422 to, as an API that does not know them does."""

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.fail:
            return httpx.Response(503)
        if request.headers.get("X-Agent-Key") != "k" and request.url.host == "api":
            return httpx.Response(401)
        path = request.url.path
        if path == "/v1/agent/heartbeat":
            if self.heartbeat_status != 200:
                return httpx.Response(self.heartbeat_status)
            self.heartbeats.append(json.loads(request.content))
            return httpx.Response(200, json={"agent_id": "default", "cameras": 1})
        if path == "/v1/agent/plates":
            return httpx.Response(200, json=self.plates)
        if path == "/v1/agent/cameras":
            return httpx.Response(200, json={"cameras": self.registry})
        if path == "/v1/agent/face-hits" and self.face_hits is not None:
            self.face_hit_polls += 1
            return httpx.Response(200, json={"hits": self.face_hits})
        if path == "/v1/agent/face-hits/ack" and self.face_hits is not None:
            if self.ack_status != 200:
                return httpx.Response(self.ack_status)
            ids = json.loads(request.content)["event_ids"]
            self.acked.append(ids)
            self.face_hits = [h for h in self.face_hits if h["event_id"] not in ids]
            return httpx.Response(200, json={"acknowledged": len(ids)})
        if path == "/v1/agent/uploads":
            body = json.loads(request.content)
            files = body["files"]
            if self.refuse_files & set(files):
                return httpx.Response(422)
            return httpx.Response(
                200,
                json={
                    "urls": {f: f"http://s3/{body['event_id']}/{f}?sig=1" for f in files},
                    "keys": {f: f"crops/{body['camera_id']}/{body['event_id']}/{f}" for f in files},
                    "expires_in": 300,
                },
            )
        if path == "/v1/agent/events":
            self.events.append(json.loads(request.content))
            return httpx.Response(201, json={"event_id": "x", "created": True})
        if request.url.host == "s3" and request.method == "PUT":
            assert request.headers["content-type"] == "image/jpeg"
            self.puts[path] = request.content
            return httpx.Response(200)
        return httpx.Response(404)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeApi, ApiClient]:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    fake = FakeApi()
    client = ApiClient(
        "http://api", client=httpx.Client(transport=httpx.MockTransport(fake.handler))
    )
    return fake, client


def test_key_must_come_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LECHUZA_AGENT_KEY", raising=False)
    with pytest.raises(ValueError, match="LECHUZA_AGENT_KEY"):
        ApiClient("http://api")


def test_send_event_uploads_images_then_posts_record(
    tmp_path: Path, api: tuple[FakeApi, ApiClient]
) -> None:
    fake, client = api
    directory = _event_dir(tmp_path, "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a15")
    assert client.send_event(directory) == "01a1a83b-512b-7635-a7f7-ff282a5c8a15"
    assert len(fake.puts) == 3
    record = fake.events[0]
    assert (
        record["keys"]["plate.jpg"] == "crops/front/01a1a83b-512b-7635-a7f7-ff282a5c8a15/plate.jpg"
    )
    assert record["plate"]["text"] == "995GXB"


def _police_dir(root: Path, event_id: str) -> Path:
    """A police vehicle event with its best picture and two more."""
    directory = _event_dir(root, "front", event_id)
    (directory / "plate.jpg").rename(directory / "vehicle.jpg")
    for name in ("vehicle-2.jpg", "vehicle-3.jpg"):
        (directory / name).write_bytes(b"\xff\xd8" + name.encode() + b"\xff\xd9")
    return directory


def test_send_event_uploads_a_police_vehicles_other_pictures(
    tmp_path: Path, api: tuple[FakeApi, ApiClient]
) -> None:
    fake, client = api
    client.send_event(_police_dir(tmp_path, "01a1a83b-512b-7635-a7f7-ff282a5c8a17"))
    assert len(fake.puts) == 5
    assert set(fake.events[0]["keys"]) == {
        "vehicle.jpg",
        "frame.jpg",
        "annotated.jpg",
        "vehicle-2.jpg",
        "vehicle-3.jpg",
    }


def test_an_api_that_refuses_the_other_pictures_still_gets_the_event(
    tmp_path: Path, api: tuple[FakeApi, ApiClient]
) -> None:
    # An API deployed before the extra pictures answers 422 to their names.
    fake, client = api
    fake.refuse_files = {"vehicle-2.jpg", "vehicle-3.jpg", "vehicle-4.jpg"}
    client.send_event(_police_dir(tmp_path, "01a1a83b-512b-7635-a7f7-ff282a5c8a18"))
    assert len(fake.puts) == 3
    assert set(fake.events[0]["keys"]) == {"vehicle.jpg", "frame.jpg", "annotated.jpg"}
    # Any other refusal is still an error: nothing was left out to try again without.
    fake.refuse_files = {"plate.jpg"}
    with pytest.raises(ApiError, match="422"):
        client.send_event(_event_dir(tmp_path, "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a19"))


def test_failures_raise_api_error(tmp_path: Path, api: tuple[FakeApi, ApiClient]) -> None:
    fake, client = api
    fake.fail = True
    with pytest.raises(ApiError, match="503"):
        client.send_event(_event_dir(tmp_path, "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a16"))
    with pytest.raises(ApiError, match="503"):
        client.heartbeat({"name": "x"}, [])


def test_spool_scan_skips_sent(tmp_path: Path) -> None:
    root = tmp_path / "alpr"
    a = _event_dir(root, "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a11")
    b = _event_dir(root, "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a12")
    spool = EventSpool(root)
    spool.enqueue(a)
    spool.done(a)
    assert (a / ".sent").exists()
    assert spool.scan() == 1
    assert spool.next() == b
    spool.enqueue(b)  # duplicates are ignored
    assert spool.pending() == 1
    spool.defer(b)
    assert spool.next() == b


def test_spool_scan_covers_faces_and_police_too(tmp_path: Path) -> None:
    # A face or police event left unsent at shutdown must be found again on restart.
    plate = _event_dir(tmp_path / "alpr", "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a12")
    face = _event_dir(tmp_path / "faces", "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a11")
    police = _event_dir(tmp_path / "police", "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a13")
    spool = EventSpool(tmp_path / "alpr", tmp_path / "faces", tmp_path / "police")
    assert spool.scan() == 3
    assert spool.next() == face  # oldest first, whichever root it is in
    spool.done(face)
    assert spool.next() == plate
    spool.done(plate)
    assert spool.next() == police


def test_uplink_drains_spool_and_retries(tmp_path: Path, api: tuple[FakeApi, ApiClient]) -> None:
    fake, client = api
    root = tmp_path / "alpr"
    spool = EventSpool(root)
    spool.enqueue(_event_dir(root, "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a21"))
    spool.enqueue(_event_dir(root, "front", "01a1a83b-512b-7635-a7f7-ff282a5c8a22"))
    fake.fail = True
    uplink = Uplink(
        client,
        spool,
        {"name": "t"},
        lambda: [{"id": "front"}],
        heartbeat_s=0.05,
        backoff_max_s=0.05,
    )
    uplink.start()
    time.sleep(0.3)
    assert uplink.stats().failed >= 1
    assert uplink.stats().sent == 0
    fake.fail = False
    deadline = time.monotonic() + 5
    while uplink.stats().sent < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    uplink.stop()
    stats = uplink.stats()
    assert stats.sent == 2
    assert stats.pending == 0
    assert stats.heartbeats >= 1
    assert len(fake.events) == 2
    assert fake.heartbeats[-1]["cameras"] == [{"id": "front"}]


def test_uplink_applies_plate_rules(tmp_path: Path, api: tuple[FakeApi, ApiClient]) -> None:
    fake, client = api
    fake.plates = {
        "hotlists": [{"name": "w", "plates": ["ABC1234"], "note": ""}],
        "ignore": ["995GXB"],
    }
    received: list[dict[str, object]] = []
    uplink = Uplink(
        client,
        EventSpool(tmp_path),
        {"name": "t"},
        list,
        on_plates=received.append,
        heartbeat_s=0.05,
    )
    uplink.start()
    deadline = time.monotonic() + 5
    while not received and time.monotonic() < deadline:
        time.sleep(0.02)
    uplink.stop()
    assert received[0] == fake.plates


def test_uplink_applies_registry_after_a_rejected_heartbeat(
    tmp_path: Path, api: tuple[FakeApi, ApiClient]
) -> None:
    fake, client = api
    # One camera onboarded in the UI makes the API refuse the heartbeat. The
    # registry is still read, so disabling that camera there takes effect.
    fake.heartbeat_status = 422
    fake.registry = [{"id": "side", "enabled": False, "source": "ui", "config": {}}]
    received: list[list[dict[str, object]]] = []
    uplink = Uplink(
        client,
        EventSpool(tmp_path),
        {"name": "t"},
        list,
        on_registry=received.append,
        heartbeat_s=0.05,
    )
    uplink.start()
    deadline = time.monotonic() + 5
    while not received and time.monotonic() < deadline:
        time.sleep(0.02)
    uplink.stop()
    assert received[0] == fake.registry
    stats = uplink.stats()
    assert stats.heartbeats == 0
    assert "HTTP 422" in stats.last_error


def test_uplink_skips_registry_when_the_api_is_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = ApiClient(
        "http://api", client=httpx.Client(transport=httpx.MockTransport(unreachable))
    )
    received: list[list[dict[str, object]]] = []
    uplink = Uplink(client, EventSpool(tmp_path), {"name": "t"}, list, on_registry=received.append)
    uplink._heartbeat()  # pylint: disable=protected-access
    assert not received
    assert "ConnectError" in uplink.stats().last_error


def test_a_cameras_response_without_a_list_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # The edge stops UI cameras the list leaves out, so a body of the wrong shape
    # must fail like an HTTP error rather than read as an empty list.
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    bodies: list[object] = [{}, {"cameras": None}, [], {"cameras": "x"}]
    for body in bodies:
        client = ApiClient(
            "http://api",
            client=httpx.Client(
                transport=httpx.MockTransport(lambda r, b=body: httpx.Response(200, json=b))
            ),
        )
        with pytest.raises(ApiError, match="no cameras list"):
            client.cameras()
    client = ApiClient(
        "http://api",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"<html>"))
        ),
    )
    with pytest.raises(ApiError, match="not JSON"):
        client.cameras()
    client = ApiClient(
        "http://api",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"cameras": []}))
        ),
    )
    assert client.cameras() == []


def test_the_edge_and_the_api_name_a_vehicles_other_pictures_alike() -> None:
    # A name only one side knows makes the API refuse the upload with 422, and the
    # edge then drops every extra picture without saying more than a warning.
    accepted = set(get_args(get_args(get_type_hints(UploadRequest)["files"])[0]))
    assert MORE_IMAGES == EDGE_PICTURES == API_PICTURES
    assert set(MORE_IMAGES) <= accepted
    assert set(MORE_IMAGES) <= IMAGE_NAMES


def test_heartbeat_carries_the_health_report(
    tmp_path: Path, api: tuple[FakeApi, ApiClient]
) -> None:
    fake, client = api
    uplink = Uplink(
        client, EventSpool(tmp_path), {"name": "t"}, list, health=lambda: {"status": "ok"}
    )
    uplink._heartbeat()  # pylint: disable=protected-access
    assert fake.heartbeats[-1]["health"] == {"status": "ok"}
    # A report that could not be built leaves the field out.
    uplink = Uplink(client, EventSpool(tmp_path), {"name": "t"}, list, health=lambda: None)
    uplink._heartbeat()  # pylint: disable=protected-access
    assert "health" not in fake.heartbeats[-1]


def test_an_api_that_refuses_the_health_report_gets_heartbeats_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    sent: list[dict[str, object]] = []

    def old_api(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/agent/heartbeat":
            return httpx.Response(404)
        body = json.loads(request.content)
        if "health" in body:
            return httpx.Response(422)  # extra="forbid" before the report existed
        sent.append(body)
        return httpx.Response(200, json={"agent_id": "default", "cameras": 0})

    client = ApiClient("http://api", client=httpx.Client(transport=httpx.MockTransport(old_api)))
    now = [0.0]
    built: list[int] = []

    def report() -> dict[str, object]:
        built.append(1)
        return {"status": "ok"}

    uplink = Uplink(
        client, EventSpool(tmp_path), {"name": "t"}, list, health=report, clock=lambda: now[0]
    )
    uplink._heartbeat()  # pylint: disable=protected-access
    assert len(sent) == 1
    assert uplink.stats().heartbeats == 1
    # For an hour the report is not even built; then it is tried again.
    now[0] = 600.0
    uplink._heartbeat()  # pylint: disable=protected-access
    assert len(built) == 1
    assert len(sent) == 2
    now[0] = 3700.0
    uplink._heartbeat()  # pylint: disable=protected-access
    assert len(built) == 2
    assert len(sent) == 3


def _beats(uplink: Uplink, fake: FakeApi, count: int) -> None:
    """Run the uplink until the API has had ``count`` heartbeats, then stop it."""
    uplink.start()
    deadline = time.monotonic() + 5
    while len(fake.heartbeats) < count and time.monotonic() < deadline:
        time.sleep(0.02)
    uplink.stop()


def test_uplink_queues_face_hot_list_hits_and_acknowledges_them(
    tmp_path: Path, api: tuple[FakeApi, ApiClient]
) -> None:
    fake, client = api
    fake.face_hits = [{"event_id": "e1", "hotlist": "zeta"}, {"event_id": "e2", "hotlist": "zeta"}]
    queued: list[list[str]] = []

    def queue(hits: list[dict[str, object]]) -> list[str]:
        queued.append([str(h["event_id"]) for h in hits])
        return queued[-1]

    uplink = Uplink(
        client, EventSpool(tmp_path), {"name": "t"}, list, on_face_hits=queue, heartbeat_s=0.05
    )
    _beats(uplink, fake, 3)
    # Handed over once, acknowledged, and not offered again; an empty list is not passed on.
    assert queued == [["e1", "e2"]]
    assert fake.acked == [["e1", "e2"]]
    assert fake.face_hit_polls >= 2


def test_face_hits_not_acknowledged_are_offered_again_at_the_next_heartbeat(
    tmp_path: Path, api: tuple[FakeApi, ApiClient]
) -> None:
    fake, client = api
    fake.face_hits = [{"event_id": "e1", "hotlist": "zeta"}]
    fake.ack_status = 503
    offered: list[list[str]] = []

    def queue(hits: list[dict[str, object]]) -> list[str]:
        offered.append([str(h["event_id"]) for h in hits])
        if len(offered) == 2:
            fake.ack_status = 200  # the API is back for the second acknowledgement
        return offered[-1]

    uplink = Uplink(
        client, EventSpool(tmp_path), {"name": "t"}, list, on_face_hits=queue, heartbeat_s=0.05
    )
    _beats(uplink, fake, 4)
    assert offered == [["e1"], ["e1"]]
    assert fake.acked == [["e1"]]


def test_face_hits_start_once_an_api_that_predates_them_is_updated(
    tmp_path: Path, api: tuple[FakeApi, ApiClient], caplog: pytest.LogCaptureFixture
) -> None:
    fake, client = api
    queued: list[str] = []

    def queue(hits: list[dict[str, object]]) -> list[str]:
        ids = [str(h["event_id"]) for h in hits]
        queued.extend(ids)
        return ids

    uplink = Uplink(client, EventSpool(tmp_path), {"name": "t"}, list, on_face_hits=queue)
    with caplog.at_level("INFO", logger="edge.api_client"):
        for _ in range(3):
            uplink._heartbeat()  # pylint: disable=protected-access
    assert not queued
    # Said once, not at every heartbeat.
    assert caplog.text.count("the API has no face hot list alerts yet") == 1

    # The API is updated while the edge runs: no restart is needed.
    fake.face_hits = [{"event_id": "e1", "hotlist": "zeta"}]
    uplink._heartbeat()  # pylint: disable=protected-access
    assert queued == ["e1"]
    assert fake.acked == [["e1"]]


def test_a_bad_face_hit_does_not_stop_the_uplink(
    tmp_path: Path, api: tuple[FakeApi, ApiClient]
) -> None:
    fake, client = api
    fake.face_hits = [{"event_id": "e1"}]

    def broken(hits: list[dict[str, object]]) -> list[str]:
        msg = f"boom on {len(hits)}"
        raise RuntimeError(msg)

    uplink = Uplink(
        client, EventSpool(tmp_path), {"name": "t"}, list, on_face_hits=broken, heartbeat_s=0.05
    )
    _beats(uplink, fake, 3)
    assert len(fake.heartbeats) >= 3
    assert not fake.acked


def test_a_face_hits_response_without_a_list_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    for body in ({}, {"hits": None}, []):
        client = ApiClient(
            "http://api",
            client=httpx.Client(
                transport=httpx.MockTransport(lambda r, b=body: httpx.Response(200, json=b))
            ),
        )
        with pytest.raises(ApiError, match="no hits list"):
            client.face_hits()
