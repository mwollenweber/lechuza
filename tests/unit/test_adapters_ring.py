"""Tests for the Ring adapter, its live view, and how the agent runs a Ring camera."""

# pylint: disable=protected-access,unused-argument

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from aiortc import (
    AudioStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from websockets.asyncio.server import ServerConnection, serve

from common.ring.client import LiveView, RingDevice
from edge.adapters import CaptureSource
from edge.adapters.base import AdapterError, MissingCredentialsError, StreamProfile
from edge.adapters.ring import ApiRing, RingCamera
from edge.agent import CameraRunner, build_adapter
from edge.api_client import ApiClient, ApiError, RingApiError
from edge.config import (
    RING_CONNECT_AFTER_S,
    AgentConfig,
    ApiConfig,
    RingCameraConfig,
    camera_from_registry,
)
from edge.logsetup import configure_logging
from edge.ring import webrtc
from edge.ring.capture import RingCapture
from edge.ring.webrtc import RingLiveError, RingLiveStream
from tests.unit.fakes import FakeCapture, FakeCaptureFactory

DEVICE = 12345


class FakeApi:
    """Stands in for the lechuza API's Ring endpoints; records every call."""

    base_url = "http://api"

    def __init__(
        self, *errors: ApiError, answers: dict[str, dict[str, object]] | None = None
    ) -> None:
        self.errors = list(errors)
        self.answers = answers or {
            "device": {"name": "Porch", "kind": "stickup_cam_v4", "online": True, "battery": False},
            "live": {"device_id": str(DEVICE), "ticket": "ticket-1"},
        }
        self.calls: list[tuple[str, str, dict[str, object] | None]] = []

    def ring(
        self, camera_id: str, action: str, body: dict[str, object] | None = None
    ) -> dict[str, object]:
        self.calls.append((camera_id, action, body))
        if self.errors:
            raise self.errors.pop(0)
        return self.answers.get(action, {})


def _camera(api: FakeApi) -> RingCamera:
    return RingCamera("porch", str(DEVICE), ApiRing(api))  # type: ignore[arg-type]


def _refused(status: int, reason: str, message: str = "") -> RingApiError:
    return RingApiError("/v1/agent/ring/porch/x", status, reason, message)


# -- the API-backed client and the adapter ---------------------------------------


def test_a_live_view_and_the_device_come_from_the_api() -> None:
    api = FakeApi()
    ring = ApiRing(api)  # type: ignore[arg-type]
    live = ring.live("porch")
    assert (live.device_id, live.ticket) == ("12345", "ticket-1")
    assert "ticket-1" not in repr(live)
    device = ring.device("porch")
    assert device == RingDevice(device_id="", name="Porch", kind="stickup_cam_v4")
    assert api.calls == [("porch", "live", {}), ("porch", "device", None)]
    assert "ticket" not in repr(ring)


def test_the_api_client_reads_the_reason_a_ring_call_was_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(200, json={"name": "Porch", "kind": "x", "online": True})
        detail = {"reason": "NOT_CONNECTED", "message": "connect the Ring account"}
        return httpx.Response(409, json={"detail": detail})

    client = ApiClient("http://api", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert client.ring("porch", "device")["name"] == "Porch"
    with pytest.raises(RingApiError) as caught:
        client.ring("porch", "live", {})
    assert (caught.value.status, caught.value.reason) == (409, "NOT_CONNECTED")
    assert "connect the Ring account" in str(caught.value)
    assert seen == [("GET", "/v1/agent/ring/porch/device"), ("POST", "/v1/agent/ring/porch/live")]


def test_ring_needs_the_api() -> None:
    config = RingCameraConfig(id="porch", adapter="ring", device_id="12345")
    with pytest.raises(MissingCredentialsError, match="api"):
        build_adapter(config)


def test_cameras_of_one_agent_share_one_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    api = ApiConfig(url="http://shared-ring-test")
    first = build_adapter(RingCameraConfig(id="a", adapter="ring", device_id="1"), api)
    second = build_adapter(RingCameraConfig(id="b", adapter="ring", device_id="2"), api)
    assert isinstance(first, RingCamera)
    assert isinstance(second, RingCamera)
    assert first._client is second._client


def test_stream_url_is_a_label_without_secrets() -> None:
    camera = _camera(FakeApi())
    assert camera.stream_url(StreamProfile.SUB) == "ring://12345"
    assert camera.stream_url(StreamProfile.MAIN) == "ring://12345"
    assert isinstance(camera, CaptureSource)
    assert "ticket" not in repr(camera)


def test_health_and_system_info() -> None:
    api = FakeApi()
    status = _camera(api).health()
    assert status.ok
    assert status.model == "stickup_cam_v4"
    assert api.calls == [("porch", "device", None)]  # the camera ID; the API picks the device
    assert _camera(api).system_info() == {
        "model": "stickup_cam_v4",
        "name": "Porch",
        "power": "wired",
    }


def test_health_reports_an_offline_camera_and_why_the_api_refused() -> None:
    offline = FakeApi(
        answers={"device": {"name": "Porch", "kind": "cam", "online": False, "battery": True}}
    )
    status = _camera(offline).health()
    assert not status.ok
    assert "offline" in status.detail
    assert _camera(offline).system_info()["power"] == "battery"
    refused = _camera(FakeApi(_refused(409, "NOT_ONBOARDED", "onboard it in the UI"))).health()
    assert not refused.ok
    assert "NOT_ONBOARDED" in refused.detail
    assert "onboard" in refused.detail
    with pytest.raises(AdapterError, match="device lookup failed"):
        _camera(FakeApi(ApiError("/v1/agent/ring/porch/device: ConnectError"))).system_info()


def test_snapshot_is_unsupported() -> None:
    with pytest.raises(AdapterError, match="snapshot"):
        _camera(FakeApi()).snapshot()


# -- config -----------------------------------------------------------------------


def test_registry_entry_builds_a_ring_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    config = camera_from_registry(
        {"id": "porch", "adapter": "ring", "device_id": "12345", "main_stream": "always"}
    )
    assert isinstance(config, RingCameraConfig)
    adapter = build_adapter(config, ApiConfig())
    assert isinstance(adapter, RingCamera)
    assert adapter.device_id == "12345"


@pytest.mark.parametrize("device_id", ["", "abc", "12 34", "1" * 21])
def test_device_id_must_be_a_number(device_id: str) -> None:
    with pytest.raises(ValueError, match="device_id"):
        camera_from_registry({"id": "porch", "adapter": "ring", "device_id": device_id})


# -- the camera runner --------------------------------------------------------------


class CapturingRing(RingCamera):
    """A Ring adapter whose live views are fakes, recording what was opened."""

    def __init__(self, factory: FakeCaptureFactory) -> None:
        super().__init__("porch", str(DEVICE), ApiRing(FakeApi()))  # type: ignore[arg-type]
        self.factory = factory

    def open_capture(self, url: str) -> FakeCapture:  # type: ignore[override]
        return self.factory(url)


def test_runner_opens_one_live_view_for_both_profiles(tmp_path: Path) -> None:
    config = RingCameraConfig(
        id="porch",
        adapter="ring",
        device_id="12345",
        detection={"enabled": False},  # type: ignore[arg-type]
        analytics={"alpr": False, "face": False},  # type: ignore[arg-type]
    )
    factory = FakeCaptureFactory([FakeCapture(3, hang_after=True)])
    settings = AgentConfig(data_dir=tmp_path, health_interval_s=60, metrics_port=0)
    runner = CameraRunner(config, settings, CapturingRing(factory))
    assert runner.profiles() == [StreamProfile.SUB]
    assert runner.connect_after_s == RING_CONNECT_AFTER_S
    runner.start()
    try:
        deadline = time.monotonic() + 5
        while not factory.opened and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        for capture in factory.captures:
            capture.release()
        runner.stop()
    assert factory.opened == ["ring://12345"]
    assert runner.reader(StreamProfile.MAIN) is runner.readers[StreamProfile.SUB]


# -- the live view, against a local "Ring" -----------------------------------------


class LoopbackRing:
    """Ring's tickets, its signalling server and a camera, all local.

    The camera is an aiortc peer sending test video. It lives on its own
    event loop thread, as Ring's servers would. One object is the ticket
    source, the ``connect`` function and the socket it returns.
    """

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.asked: list[str] = []
        self.closed = False
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.peer: RTCPeerConnection | None = None
        self._inbox: asyncio.Queue[str | None] | None = None
        self._edge_loop: asyncio.AbstractEventLoop | None = None

    # the API: what one live view needs

    def live(self, camera_id: str) -> LiveView:
        self.asked.append(camera_id)
        return LiveView(str(DEVICE), "ticket-1")

    # the signalling socket

    async def connect(self, url: str) -> LoopbackRing:
        self.urls.append(url)
        self._inbox = asyncio.Queue()
        self._edge_loop = asyncio.get_running_loop()
        return self

    async def send(self, message: str) -> None:
        if self.closed:
            raise ConnectionError("socket closed")
        data = json.loads(message)
        self.sent.append(data)
        if data["method"] == "live_view":
            answering = asyncio.run_coroutine_threadsafe(
                self._answer(data["body"]["sdp"]), self.loop
            )
            self.answered(await asyncio.wrap_future(answering))

    async def recv(self) -> str:
        assert self._inbox is not None
        message = await self._inbox.get()
        if message is None:
            raise ConnectionError("socket closed")
        return message

    async def close(self) -> None:
        self.closed = True
        assert self._inbox is not None
        self._inbox.put_nowait(None)

    # the server and the camera behind it

    def answered(self, answer: str) -> None:
        """What Ring sends once the camera has answered; variants override this."""
        self.push("session_created", session_id="s1")
        self.push("sdp", session_id="s1", sdp=answer, type="answer")

    def push(self, method: str, **body: object) -> None:
        """Send the edge one message; callable from any thread."""
        assert self._inbox is not None
        assert self._edge_loop is not None
        message = json.dumps({"method": method, "body": {"doorbot_id": DEVICE, **body}})
        self._edge_loop.call_soon_threadsafe(self._inbox.put_nowait, message)

    def methods(self) -> list[str]:
        return [message["method"] for message in self.sent]

    def last(self, method: str) -> dict[str, Any]:
        return next(m for m in reversed(self.sent) if m["method"] == method)

    async def _answer(self, offer: str) -> str:
        # No STUN server: the camera is on this machine.
        peer = self.peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        await peer.setRemoteDescription(RTCSessionDescription(sdp=offer, type="offer"))
        peer.addTrack(AudioStreamTrack())
        peer.addTrack(VideoStreamTrack())
        await peer.setLocalDescription(await peer.createAnswer())
        return str(peer.localDescription.sdp)

    def shut(self) -> None:
        async def finish() -> None:
            if self.peer is not None:
                await self.peer.close()
            # A camera the edge never connected to is still waiting on ICE.
            waiting = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for task in waiting:
                task.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)

        asyncio.run_coroutine_threadsafe(finish(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)
        self.loop.close()


async def _connected(live: RingLiveStream) -> None:
    """Wait for media to connect; also lets the connection settle before it is closed."""
    assert live._pc is not None
    deadline = time.monotonic() + 10
    while live._pc.connectionState != "connected" and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert live._pc.connectionState == "connected"


async def _until(done: Any, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not done() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert done()


def test_capture_delivers_bgr_frames_and_ends_the_live_view() -> None:
    ring = LoopbackRing()
    try:
        capture = RingCapture(ring, "porch", connect=ring.connect, open_timeout=20)
        assert capture.isOpened()
        ok, image = capture.read()
        assert ok
        assert image.shape == (480, 640, 3)
        assert str(image.dtype) == "uint8"
        capture.release()
        assert not capture.isOpened()
        assert capture.read() == (False, None)
    finally:
        ring.shut()
    assert ring.asked == ["porch"]
    assert len(ring.urls) == 1
    assert "token=ticket-1" in ring.urls[0]
    offer = ring.sent[0]
    assert offer["method"] == "live_view"
    assert offer["body"]["doorbot_id"] == DEVICE
    assert offer["body"]["type"] == "offer"
    assert offer["body"]["stream_options"] == {"audio_enabled": True, "video_enabled": True}
    assert ring.last("activate_session")["body"] == {"doorbot_id": DEVICE, "session_id": "s1"}
    assert ring.last("stream_options")["body"]["video_enabled"] is True
    assert {m["dialog_id"] for m in ring.sent} == {offer["dialog_id"]}
    # The live view is ended at Ring, not left to time out.
    assert ring.sent[-1]["method"] == "close"
    assert ring.sent[-1]["body"]["session_id"] == "s1"
    assert ring.closed
    assert "ticket-1" not in repr(capture)


def test_capture_fails_read_when_ring_ends_the_live_view() -> None:
    ring = LoopbackRing()
    try:
        capture = RingCapture(ring, "porch", connect=ring.connect, open_timeout=20)
        assert capture.isOpened()
        assert capture.read()[0]
        ring.push("close", session_id="s1", reason={"code": 6, "text": "live view ended"})
        deadline = time.monotonic() + 10
        ok = True
        while ok and time.monotonic() < deadline:
            ok, _ = capture.read()
        assert not ok
        capture.release()
    finally:
        ring.shut()
    assert ring.closed


def test_capture_of_a_camera_ring_cannot_reach_is_not_opened(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Offline(LoopbackRing):
        def answered(self, answer: str) -> None:
            self.push("session_created", session_id="s1")
            self.push("close", session_id="s1", reason={"code": 9, "text": "camera offline"})

    ring = Offline()
    try:
        capture = RingCapture(ring, "porch", connect=ring.connect, open_timeout=20)
        assert not capture.isOpened()
        assert capture.read() == (False, None)
        capture.release()
    finally:
        ring.shut()
    assert "camera offline" in caplog.text
    assert "ticket-1" not in caplog.text
    assert ring.closed


def test_capture_the_api_refuses_opens_no_socket(caplog: pytest.LogCaptureFixture) -> None:
    class NotConnected(LoopbackRing):
        def live(self, camera_id: str) -> LiveView:
            raise _refused(409, "NOT_CONNECTED", "connect the Ring account at /cameras/ring first")

    ring = NotConnected()
    try:
        capture = RingCapture(ring, "porch", connect=ring.connect, open_timeout=20)
        assert not capture.isOpened()
        capture.release()
    finally:
        ring.shut()
    assert not ring.urls
    assert "NOT_CONNECTED" in caplog.text


async def test_an_answer_shaped_like_rings_still_connects() -> None:
    class RingLike(LoopbackRing):
        """Answers ``sendrecv``, before the session has an ID, with its candidates apart."""

        def answered(self, answer: str) -> None:
            index, kept, candidates = -1, [], []
            for line in answer.replace("a=sendonly", "a=sendrecv").splitlines():
                if line.startswith("m="):
                    index += 1
                if line.startswith("a=candidate:"):
                    candidates.append((index, line.removeprefix("a=")))
                elif line != "a=end-of-candidates":
                    kept.append(line)
            assert candidates
            self.push("sdp", sdp="\r\n".join(kept) + "\r\n", type="answer")
            self.push("ice", ice="", mlineindex=0)
            self.push("ice", ice="candidate:not a candidate", mlineindex=0)
            for mline, candidate in candidates:
                self.push("ice", ice=candidate, mlineindex=mline)
            self.push("session_created", session_id="s1")

    ring = RingLike()
    try:
        async with RingLiveStream(ring, "porch", connect=ring.connect) as live:
            await _connected(live)
            assert live.video is not None
            assert live.session_id == "s1"
            assert live._pc is not None
            assert {t.currentDirection for t in live._pc.getTransceivers()} == {"recvonly"}
            # Held until Ring named the session, then sent with its ID.
            await _until(lambda: "stream_options" in ring.methods())
            assert ring.last("activate_session")["body"]["session_id"] == "s1"
    finally:
        ring.shut()
    assert ring.closed


async def test_the_socket_is_pinged_and_only_this_cameras_messages_count() -> None:
    ring = LoopbackRing()
    try:
        async with RingLiveStream(ring, "porch", connect=ring.connect, ping_seconds=0.05) as live:
            await _connected(live)
            ring.push("close", doorbot_id=999, reason={"code": 6, "text": "another camera"})
            ring.push("close", session_id="other", reason={"code": 6, "text": "another session"})
            ring.push("notification", session_id="s1", text="camera connected")
            ring.push("ping", session_id="s1")
            await _until(lambda: {"ping", "pong"} <= set(ring.methods()))
            assert not live.ended.is_set()
            assert ring.last("ping")["body"] == {"doorbot_id": DEVICE, "session_id": "s1"}
    finally:
        ring.shut()


async def test_no_answer_gives_up_and_closes_the_socket() -> None:
    class Silent(LoopbackRing):
        async def _answer(self, offer: str) -> str:
            return ""

        def answered(self, answer: str) -> None:
            self.push("session_created", session_id="s1")

    ring = Silent()
    try:
        with pytest.raises(TimeoutError, match="no answer"):
            async with RingLiveStream(ring, "porch", connect=ring.connect, answer_timeout=0.3):
                pytest.fail("the live view must not open")
    finally:
        ring.shut()
    assert ring.closed
    assert ring.sent[-1]["method"] == "close"


async def test_a_dropped_socket_ends_the_attempt() -> None:
    class Dropping(LoopbackRing):
        def answered(self, answer: str) -> None:
            assert self._inbox is not None
            self._inbox.put_nowait(None)

    ring = Dropping()
    try:
        with pytest.raises(RingLiveError, match="ConnectionError"):
            async with RingLiveStream(ring, "porch", connect=ring.connect):
                pytest.fail("the live view must not open")
    finally:
        ring.shut()
    assert ring.closed
    assert "close" not in ring.methods()  # Ring never named a session to close


async def test_the_signalling_socket_names_rings_app_and_carries_messages() -> None:
    agents: list[str] = []

    async def server(socket: ServerConnection) -> None:
        assert socket.request is not None
        agents.append(socket.request.headers["User-Agent"])
        await socket.send(str(await socket.recv()).upper())

    async with serve(server, "127.0.0.1", 0) as listening:
        port = listening.sockets[0].getsockname()[1]
        socket = await webrtc.connect_signalling(f"ws://127.0.0.1:{port}/ws?token=ticket-1")
        await socket.send("ping")
        assert await socket.recv() == "PING"
        await socket.close()
    assert agents == ["android:com.ringapp"]


async def test_the_ticket_is_not_logged_even_at_debug(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("DEBUG", json_lines=False)

    async def server(socket: ServerConnection) -> None:
        await socket.wait_closed()

    async with serve(server, "127.0.0.1", 0) as listening:
        port = listening.sockets[0].getsockname()[1]
        socket = await webrtc.connect_signalling(f"ws://127.0.0.1:{port}/ws?token=ticket-1")
        await socket.close()
    logging.getLogger("edge").debug("still at debug")
    logged = capsys.readouterr().err
    assert "still at debug" in logged
    assert "ticket-1" not in logged


async def test_a_socket_that_does_not_open_never_quotes_its_address() -> None:
    async with serve(lambda socket: socket.close(), "127.0.0.1", 0) as listening:
        port = listening.sockets[0].getsockname()[1]
    # Nothing listens there now.
    with pytest.raises(RingLiveError, match="did not open") as caught:
        await webrtc.connect_signalling(f"ws://127.0.0.1:{port}/ws?token=ticket-1")
    assert "ticket-1" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_offer_asks_to_receive_audio_then_h264_video() -> None:
    async def run() -> str:
        pc = webrtc.new_peer_connection()
        try:
            return await webrtc.build_offer(pc)
        finally:
            await pc.close()

    sdp = asyncio.run(run())
    kinds = [line.split(" ")[0] for line in sdp.splitlines() if line.startswith("m=")]
    assert kinds == ["m=audio", "m=video"]
    video = sdp.split("m=video", 1)[1]
    assert "H264/90000" in video
    assert "VP8" not in video
    assert sdp.count("a=recvonly") == 2
    candidates = webrtc.local_candidates(sdp)
    assert candidates
    assert all(text.startswith("candidate:") and index in (0, 1) for index, text in candidates)


OFFER = (
    "v=0\r\n"
    "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=recvonly\r\na=rtpmap:111 opus/48000/2\r\n"
    "m=video 9 UDP/TLS/RTP/SAVPF 99\r\na=recvonly\r\na=rtpmap:99 H264/90000\r\n"
)


def test_answer_directions_fit_a_receive_only_offer() -> None:
    answer = OFFER.replace("a=recvonly", "a=sendrecv")
    fixed = webrtc.answer_directions(OFFER, answer)
    assert fixed == OFFER.replace("a=recvonly", "a=sendonly")
    # Media the offer would also send is left as Ring answered it.
    two_way = OFFER.replace("a=recvonly", "a=sendrecv", 1)
    assert webrtc.answer_directions(two_way, answer).count("a=sendrecv") == 1
    proper = OFFER.replace("a=recvonly", "a=sendonly")
    assert webrtc.answer_directions(OFFER, proper) == proper


def test_candidates_are_listed_with_their_media_section() -> None:
    sdp = (
        "v=0\r\na=candidate:0 1 udp 1 10.0.0.1 1 typ host\r\n"
        "m=audio 9 X 111\r\na=candidate:1 1 udp 2 10.0.0.2 5000 typ host\r\n"
        "m=video 9 X 99\r\na=candidate:2 1 udp 3 10.0.0.2 5002 typ host\r\na=mid:1\r\n"
    )
    assert webrtc.local_candidates(sdp) == [
        (0, "candidate:1 1 udp 2 10.0.0.2 5000 typ host"),
        (1, "candidate:2 1 udp 3 10.0.0.2 5002 typ host"),
    ]


def test_a_log_line_about_an_answer_names_codecs_and_nothing_secret() -> None:
    sdp = OFFER + "a=ice-pwd:secret\r\na=fingerprint:sha-256 AA:BB\r\n"
    described = webrtc.describe_media(sdp)
    assert "H264/90000" in described
    assert "m=audio" in described
    assert "secret" not in described
    assert "AA:BB" not in described
