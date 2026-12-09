"""Tests for the Nest adapter, its WebRTC capture, and how the agent runs a Nest camera."""

# pylint: disable=protected-access,unused-argument

from __future__ import annotations

import asyncio
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from aiortc import AudioStreamTrack, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack

from common.nest.http import HttpError
from common.nest.sdm import CameraUnavailableError, Device, WebRtcSession
from edge.adapters import CaptureSource
from edge.adapters.base import AdapterError, MissingCredentialsError, StreamProfile
from edge.adapters.nest import ApiSdm, NestCamera
from edge.agent import CameraRunner, build_adapter
from edge.api_client import ApiError, NestApiError
from edge.config import AgentConfig, ApiConfig, NestCameraConfig, camera_from_registry
from edge.nest import webrtc
from edge.nest.capture import NestCapture
from tests.unit.fakes import FakeCapture, FakeCaptureFactory


class FakeApi:
    """Stands in for the lechuza API's Nest proxy endpoints; records every call."""

    base_url = "http://api"

    def __init__(
        self, *errors: ApiError, answers: dict[str, dict[str, object]] | None = None
    ) -> None:
        self.errors = list(errors)
        self.answers = answers or {}
        self.calls: list[tuple[str, str, dict[str, object] | None]] = []

    def nest(
        self, camera_id: str, action: str, body: dict[str, object] | None = None
    ) -> dict[str, object]:
        self.calls.append((camera_id, action, body))
        if self.errors:
            raise self.errors.pop(0)
        return self.answers.get(action, {})


class FakeSdm:
    """Answers device lookups; tests set ``device`` or ``error``."""

    def __init__(self, device: Device | None = None, error: HttpError | None = None) -> None:
        self.device = device or Device(
            name="door",
            device_type="sdm.devices.types.DOORBELL",
            display_name="Front door",
            protocols=("WEB_RTC",),
        )
        self.error = error
        self.looked_up: list[str] = []

    def get_device(self, device: str) -> Device:
        self.looked_up.append(device)
        if self.error is not None:
            raise self.error
        return self.device


def _camera(sdm: FakeSdm) -> NestCamera:
    return NestCamera("door", "dev1", sdm)  # type: ignore[arg-type]


def _nest_error(status: int, reason: str, message: str = "") -> NestApiError:
    return NestApiError("/v1/agent/nest/door/x", status, reason, message)


# -- the API-backed SDM client and the adapter ---------------------------------

EXPIRES = "2026-11-10T19:05:00.123456789Z"


def test_sessions_go_through_the_api_and_no_token_is_asked_for() -> None:
    api = FakeApi(
        answers={
            "webrtc/generate": {
                "answer_sdp": "v=0\r\n",
                "media_session_id": "m1",
                "expires_at": EXPIRES,
            },
            "webrtc/extend": {"media_session_id": "m2", "expires_at": "2026-11-10T19:10:00Z"},
            "device": {
                "device_type": "sdm.devices.types.CAMERA",
                "display_name": "Backyard",
                "protocols": ["WEB_RTC"],
                "max_resolution": [1920, 1080],
                "video_codecs": ["H264"],
            },
        }
    )
    sdm = ApiSdm(api)  # type: ignore[arg-type]
    live = sdm.generate_webrtc("backyard", "offer")
    assert (live.answer_sdp, live.media_session_id) == ("v=0\r\n", "m1")
    assert live.expires_at == datetime(2026, 11, 10, 19, 5, 0, 123456, tzinfo=UTC)
    renewed = sdm.extend_webrtc("backyard", live)
    assert renewed.media_session_id == "m2"
    assert renewed.answer_sdp == live.answer_sdp
    sdm.stop_webrtc("backyard", renewed)
    device = sdm.get_device("backyard")
    assert device.supports_webrtc
    assert device.max_resolution == (1920, 1080)
    assert api.calls == [
        ("backyard", "webrtc/generate", {"offer_sdp": "offer"}),
        ("backyard", "webrtc/extend", {"media_session_id": "m1"}),
        ("backyard", "webrtc/stop", {"media_session_id": "m2"}),
        ("backyard", "device", None),
    ]
    assert "token" not in repr(sdm)


def test_api_errors_become_the_sdm_clients_exceptions() -> None:
    session = WebRtcSession("", "m1", datetime.now(UTC))
    offline = ApiSdm(FakeApi(_nest_error(409, "FAILED_PRECONDITION", "camera offline")))  # type: ignore[arg-type]
    with pytest.raises(CameraUnavailableError, match="offline"):
        offline.extend_webrtc("door", session)
    refused = ApiSdm(FakeApi(_nest_error(409, "NOT_ONBOARDED", "onboard it")))  # type: ignore[arg-type]
    with pytest.raises(HttpError) as caught:
        refused.generate_webrtc("door", "offer")
    assert (caught.value.status, caught.value.reason) == (409, "NOT_ONBOARDED")
    down = ApiSdm(FakeApi(ApiError("/v1/agent/nest/door/device: ConnectError")))  # type: ignore[arg-type]
    with pytest.raises(HttpError) as caught:
        down.get_device("door")
    assert caught.value.reason == "NETWORK_ERROR"


def test_throttled_calls_are_retried_then_given_up() -> None:
    slept: list[float] = []
    throttled = _nest_error(429, "RESOURCE_EXHAUSTED")
    api = FakeApi(throttled, answers={"webrtc/stop": {}})
    sdm = ApiSdm(api, sleep=slept.append, retry_delays=(1.0, 2.0))  # type: ignore[arg-type]
    sdm.stop_webrtc("door", WebRtcSession("", "m1", datetime.now(UTC)))
    assert slept == [1.0]
    always = FakeApi(throttled, throttled, throttled)
    sdm = ApiSdm(always, sleep=slept.append, retry_delays=(1.0, 2.0))  # type: ignore[arg-type]
    with pytest.raises(HttpError, match="RESOURCE_EXHAUSTED"):
        sdm.stop_webrtc("door", WebRtcSession("", "m1", datetime.now(UTC)))
    assert len(always.calls) == 3


def test_nest_needs_the_api() -> None:
    config = NestCameraConfig(id="door", adapter="nest", device_id="dev1")
    with pytest.raises(MissingCredentialsError, match="api"):
        build_adapter(config)


def test_cameras_of_one_agent_share_one_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    api = ApiConfig(url="http://shared-test")
    first = build_adapter(NestCameraConfig(id="a", adapter="nest", device_id="d1"), api)
    second = build_adapter(NestCameraConfig(id="b", adapter="nest", device_id="d2"), api)
    assert isinstance(first, NestCamera)
    assert isinstance(second, NestCamera)
    assert first._client is second._client


def test_stream_url_is_a_label_without_secrets() -> None:
    camera = _camera(FakeSdm())
    assert camera.stream_url(StreamProfile.SUB) == "nest://dev1"
    assert camera.stream_url(StreamProfile.MAIN) == "nest://dev1"
    assert isinstance(camera, CaptureSource)


def test_health_reports_why_the_api_refused() -> None:
    refused = FakeSdm(error=HttpError(409, "NOT_ONBOARDED", "onboard it in the UI"))
    status = _camera(refused).health()
    assert not status.ok
    assert "NOT_ONBOARDED" in status.detail
    assert "onboard" in status.detail


def test_health_and_system_info() -> None:
    sdm = FakeSdm()
    status = _camera(sdm).health()
    assert status.ok
    assert status.model == "DOORBELL"
    assert sdm.looked_up == ["door"]  # the camera ID; the API picks the device
    assert _camera(sdm).system_info()["name"] == "Front door"


def test_health_reports_api_errors_and_missing_webrtc() -> None:
    denied = _camera(FakeSdm(error=HttpError(403, "PERMISSION_DENIED", "no"))).health()
    assert not denied.ok
    assert "PERMISSION_DENIED" in denied.detail
    rtsp_only = FakeSdm(Device("n", "sdm.devices.types.CAMERA", "Old", protocols=("RTSP",)))
    status = _camera(rtsp_only).health()
    assert not status.ok
    assert "WebRTC" in status.detail
    with pytest.raises(AdapterError):
        _camera(FakeSdm(error=HttpError(0, "NETWORK_ERROR", "down"))).system_info()


def test_snapshot_is_unsupported() -> None:
    with pytest.raises(AdapterError, match="snapshot"):
        _camera(FakeSdm()).snapshot()


# -- config -------------------------------------------------------------------


def test_registry_entry_builds_a_nest_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    config = camera_from_registry(
        {"id": "door", "adapter": "nest", "device_id": "AVPH-1_x", "main_stream": "always"}
    )
    assert isinstance(config, NestCameraConfig)
    adapter = build_adapter(config, ApiConfig())
    assert isinstance(adapter, NestCamera)
    assert adapter.device_id == "AVPH-1_x"


def test_device_id_is_validated() -> None:
    with pytest.raises(ValueError, match="device_id"):
        camera_from_registry({"id": "door", "adapter": "nest", "device_id": "a/b"})


# -- the camera runner --------------------------------------------------------


class CapturingNest(NestCamera):
    """A Nest adapter whose sessions are fakes, recording what was opened."""

    def __init__(self, factory: FakeCaptureFactory) -> None:
        super().__init__("door", "dev1", FakeSdm())  # type: ignore[arg-type]
        self.factory = factory

    def open_capture(self, url: str) -> FakeCapture:  # type: ignore[override]
        return self.factory(url)


def test_runner_opens_one_session_for_both_profiles(tmp_path: Path) -> None:
    config = NestCameraConfig(
        id="door",
        adapter="nest",
        device_id="dev1",
        detection={"enabled": False},  # type: ignore[arg-type]
        analytics={"alpr": False, "face": False},  # type: ignore[arg-type]
    )
    factory = FakeCaptureFactory([FakeCapture(3, hang_after=True)])
    settings = AgentConfig(data_dir=tmp_path, health_interval_s=60, metrics_port=0)
    runner = CameraRunner(config, settings, CapturingNest(factory))
    assert runner.profiles() == [StreamProfile.SUB]
    runner.start()
    try:
        deadline = time.monotonic() + 5
        while not factory.opened and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        for capture in factory.captures:
            capture.release()
        runner.stop()
    assert factory.opened == ["nest://dev1"]
    assert runner.reader(StreamProfile.MAIN) is runner.readers[StreamProfile.SUB]


# -- the WebRTC capture, against a loopback "camera" --------------------------


class LoopbackSdm:
    """Fake SdmClient whose camera is a local aiortc peer sending test video.

    The peer lives on its own event loop thread, as Google's servers would.
    """

    def __init__(self, lifetime: float = 300.0, honour_extend: bool = True) -> None:
        self.lifetime = lifetime
        self.honour_extend = honour_extend
        self.calls: list[str] = []
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.peer: RTCPeerConnection | None = None

    async def _answer(self, offer: str) -> str:
        peer = self.peer = RTCPeerConnection()
        await peer.setRemoteDescription(RTCSessionDescription(sdp=offer, type="offer"))
        peer.addTrack(AudioStreamTrack())
        peer.addTrack(VideoStreamTrack())
        await peer.setLocalDescription(await peer.createAnswer())
        return str(peer.localDescription.sdp)

    def _expiry(self) -> datetime:
        return datetime.now(UTC) + timedelta(seconds=self.lifetime)

    def generate_webrtc(self, device: str, offer_sdp: str) -> WebRtcSession:
        self.calls.append("generate")
        webrtc.validate_offer(offer_sdp)
        answer = asyncio.run_coroutine_threadsafe(self._answer(offer_sdp), self.loop).result(10)
        return WebRtcSession(answer, "m1", self._expiry())

    def extend_webrtc(self, device: str, session: WebRtcSession) -> WebRtcSession:
        self.calls.append("extend")
        expiry = self._expiry() if self.honour_extend else session.expires_at
        return WebRtcSession(session.answer_sdp, session.media_session_id, expiry)

    def stop_webrtc(self, device: str, session: WebRtcSession) -> None:
        self.calls.append("stop")

    def close(self) -> None:
        if self.peer is not None:
            asyncio.run_coroutine_threadsafe(self.peer.close(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


def test_capture_delivers_bgr_frames_and_stops_the_session() -> None:
    sdm = LoopbackSdm()
    try:
        capture = NestCapture(sdm, "enterprises/p/devices/cam", open_timeout=20)  # type: ignore[arg-type]
        assert capture.isOpened()
        ok, image = capture.read()
        assert ok
        assert image.shape == (480, 640, 3)
        assert str(image.dtype) == "uint8"
        # Release with a frame already queued: read() must still fail afterwards.
        deadline = time.monotonic() + 10
        while capture._frames.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not capture._frames.empty()
        capture.release()
        assert not capture.isOpened()
        ok, _ = capture.read()
        assert not ok
    finally:
        sdm.close()
    assert sdm.calls == ["generate", "stop"]


def test_capture_fails_read_when_the_session_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(webrtc, "EXTEND_LEAD_SECONDS", 1.0)
    sdm = LoopbackSdm(lifetime=1.5, honour_extend=False)  # a battery camera
    try:
        capture = NestCapture(sdm, "enterprises/p/devices/cam", open_timeout=20)  # type: ignore[arg-type]
        assert capture.isOpened()
        deadline = time.monotonic() + 10
        ok = True
        while ok and time.monotonic() < deadline:
            ok, _ = capture.read()
        assert not ok
        capture.release()
    finally:
        sdm.close()
    assert sdm.calls == ["generate", "extend", "stop"]


def test_first_frame_gets_longer_than_later_frames() -> None:
    class Silent(LoopbackSdm):
        async def _answer(self, offer: str) -> str:
            answer = await super()._answer(offer)
            assert self.peer is not None
            for sender in self.peer.getSenders():
                if sender.track is not None and sender.track.kind == "video":
                    sender.replaceTrack(None)  # negotiated, but no video ever flows
            return answer

    sdm = Silent()
    try:
        capture = NestCapture(  # type: ignore[arg-type]
            sdm, "enterprises/p/devices/cam", read_timeout=0.5, first_frame_timeout=3.0
        )
        started = time.monotonic()
        assert capture.read() == (False, None)
        assert time.monotonic() - started >= 2.5
        capture.release()
    finally:
        sdm.close()


def test_capture_that_cannot_negotiate_is_not_opened() -> None:
    class Refusing(LoopbackSdm):
        def generate_webrtc(self, device: str, offer_sdp: str) -> WebRtcSession:
            raise HttpError(400, "FAILED_PRECONDITION", "offline")

    sdm = Refusing()
    try:
        capture = NestCapture(sdm, "enterprises/p/devices/cam", open_timeout=10)  # type: ignore[arg-type]
        assert not capture.isOpened()
        assert capture.read() == (False, None)
        capture.release()
    finally:
        sdm.close()


def test_offer_meets_nest_constraints() -> None:
    async def run() -> str:
        pc = webrtc.new_peer_connection()
        try:
            return await webrtc.build_offer(pc)
        finally:
            await pc.close()

    sdp = asyncio.run(run())
    kinds = [line.split(" ")[0] for line in sdp.splitlines() if line.startswith("m=")]
    assert kinds == ["m=audio", "m=video", "m=application"]
    video = sdp.split("m=video", 1)[1].split("m=application", 1)[0]
    assert "H264/90000" in video
    assert "VP8" not in video


def _as_nest_answers(sdp: str) -> str:
    """Reshape an aiortc answer like Nest's: H264 on the offer's first payload type
    with its second's profile, and that payload type's RTX only."""
    dropped = ("a=rtpmap:101 ", "a=rtpmap:102 ", "a=fmtp:101 ", "a=fmtp:102 ", "a=rtcp-fb:101 ")
    lines = []
    for line in sdp.splitlines():
        if line.startswith("m=video"):
            lines.append(" ".join([*line.split()[:3], "99", "100"]))
        elif line.startswith("a=fmtp:99 "):
            lines.append(line.replace("42001f", "42e01f"))
        elif not line.startswith(dropped):
            lines.append(line)
    return "\r\n".join(lines) + "\r\n"


async def test_both_rtx_payload_types_nest_sends_are_negotiated() -> None:
    class NestLike(LoopbackSdm):
        async def _answer(self, offer: str) -> str:
            return _as_nest_answers(await super()._answer(offer))

    sdm = NestLike()
    try:
        async with webrtc.NestLiveStream(  # type: ignore[arg-type]
            sdm, "enterprises/p/devices/cam", keepalive=False
        ) as live:
            assert live._pc is not None
            video = next(t for t in live._pc.getTransceivers() if t.kind == "video")
            negotiated = {codec.payloadType: codec.mimeType for codec in video._codecs}
            # The Nest-shaped answer must connect, not only negotiate. Waiting for it also
            # lets the connection settle so closing it leaves no task pending.
            deadline = time.monotonic() + 10
            while live._pc.connectionState != "connected" and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert live._pc.connectionState == "connected"
    finally:
        sdm.close()
    # Nest sends padding as 100 and retransmissions as 102, both for H264 on 101.
    # aiortc kept only the first while the codec preferences were still set.
    assert negotiated == {101: "video/H264", 100: "video/rtx", 102: "video/rtx"}


@pytest.mark.parametrize(
    ("sdp", "message"),
    [
        ("v=0\r\nm=video 9 X 96\r\nm=audio 9 X 111\r\nm=application 9 X x\r\n", "m-lines"),
        (
            "v=0\r\nm=audio 9 X 111\r\na=sendrecv\r\na=rtpmap:111 opus/48000/2\r\n"
            "m=video 9 X 96\r\nm=application 9 X x\r\n",
            "recvonly",
        ),
    ],
)
def test_validate_offer_rejects(sdp: str, message: str) -> None:
    with pytest.raises(webrtc.OfferError, match=message):
        webrtc.validate_offer(sdp)
