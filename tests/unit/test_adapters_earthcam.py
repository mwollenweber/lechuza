"""Tests for the EarthCam HLS adapter, its config and its paced capture."""

# pylint: disable=protected-access,unused-argument

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import httpx
import pytest
from pydantic import ValidationError

from edge import capture as capture_module
from edge.adapters.base import AdapterError, CameraAdapter, CaptureSource, StreamProfile
from edge.adapters.earthcam import (
    OPEN_TIMEOUT_MS,
    USER_AGENT,
    EarthCamCamera,
    PacedCapture,
    page_url,
    parse_stream,
)
from edge.agent import CameraRunner, build_adapter, camera_payload
from edge.config import AgentConfig, EarthCamCameraConfig, camera_from_registry
from tests.unit.fakes import FakeAdapter

PAGE = "usa/louisiana/neworleans/bourbonstreet"
STREAM = "https://videos-3.earthcam.com/fecnetwork/4280.flv/playlist.m3u8?t=TOKEN&td=1"


def _page(cams: dict[str, dict[str, object]]) -> str:
    """A camera page as EarthCam builds it: JSON with escaped slashes in a script."""
    blob = json.dumps({"cam": cams, "other": {"a": 1}}).replace("/", "\\/")
    return (
        "<html><script>\nvar js_cam_list = [];\n"
        f"\tvar json_base\t\t\t\t\t= {blob};\nvar after = 1;\n</script></html>"
    )


BOURBON = {
    "cam_name": "bourbonstreet",
    "title": "New Orleans Bourbon Street",
    "city": "New Orleans",
    "state": "LA",
    "timezone": "America/Chicago",
    "stream": STREAM,
}


# --- parse_stream ---------------------------------------------------------


def test_parse_finds_the_cams_stream() -> None:
    other = {**BOURBON, "cam_name": "catsmeow2", "stream": STREAM.replace("4280", "4282")}
    stream = parse_stream(_page({"catsmeow2": other, "bourbonstreet": BOURBON}), "bourbonstreet")
    assert stream.url == STREAM
    assert stream.title == "New Orleans Bourbon Street"
    assert stream.location == "New Orleans, LA"
    assert stream.timezone == "America/Chicago"


def test_parse_names_the_cams_a_page_has() -> None:
    with pytest.raises(AdapterError, match="it lists bourbonstreet"):
        parse_stream(_page({"bourbonstreet": BOURBON}), "frenchmen")


def test_parse_without_a_camera_list() -> None:
    with pytest.raises(AdapterError, match="no camera list"):
        parse_stream("<html>offline</html>", "bourbonstreet")


def test_parse_with_broken_json() -> None:
    with pytest.raises(AdapterError, match="not JSON"):
        parse_stream("var json_base = {broken", "bourbonstreet")


@pytest.mark.parametrize(
    "url",
    [
        "http://videos-3.earthcam.com/x.m3u8",  # not HTTPS
        "https://videos.example.com/x.m3u8",  # not EarthCam's
        "https://earthcam.com.example.com/x.m3u8",  # only looks like it
        "file:///etc/passwd",
        None,
    ],
)
def test_parse_refuses_a_stream_off_earthcam(url: str | None) -> None:
    with pytest.raises(AdapterError, match="no HTTPS stream"):
        parse_stream(_page({"bourbonstreet": {**BOURBON, "stream": url}}), "bourbonstreet")


def test_page_url() -> None:
    assert page_url(f"/{PAGE}/", "bourbonstreet") == (
        f"https://www.earthcam.com/{PAGE}/?cam=bourbonstreet"
    )


# --- the adapter ----------------------------------------------------------


class _Recorder:
    """Stands in for ``open_ffmpeg_capture`` and remembers how it was called."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, str], dict[str, int]]] = []

    def __call__(self, url: str, options: dict[str, str], **timeouts: int) -> _FakeHls:
        self.calls.append((url, options, timeouts))
        return _FakeHls([])


def _camera(handler: Any, recorder: _Recorder | None = None) -> EarthCamCamera:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return EarthCamCamera(
        "bourbon",
        PAGE,
        "bourbonstreet",
        http_client=client,
        capture_factory=recorder or _Recorder(),
    )


def test_open_fetches_a_fresh_token_and_sends_the_page_as_referer() -> None:
    tokens = iter(["one", "two"])
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        cam = {**BOURBON, "stream": STREAM.replace("TOKEN", next(tokens))}
        return httpx.Response(200, text=_page({"bourbonstreet": cam}))

    recorder = _Recorder()
    cam = _camera(handler, recorder)
    label = cam.stream_url(StreamProfile.MAIN)
    assert label == "earthcam://bourbonstreet"
    first = cam.open_capture(label)
    cam.open_capture(label)
    assert isinstance(first, PacedCapture)
    assert [c[0] for c in recorder.calls] == [
        STREAM.replace("TOKEN", "one"),
        STREAM.replace("TOKEN", "two"),
    ]
    _, options, timeouts = recorder.calls[0]
    assert options == {"referer": cam.page_url, "user_agent": USER_AGENT}
    assert timeouts["open_timeout_ms"] == OPEN_TIMEOUT_MS
    assert str(seen[0].url) == f"https://www.earthcam.com/{PAGE}/?cam=bourbonstreet"


def test_the_label_and_repr_carry_no_token() -> None:
    cam = _camera(lambda _r: httpx.Response(200, text=_page({"bourbonstreet": BOURBON})))
    cam.resolve()
    assert "TOKEN" not in cam.stream_url(StreamProfile.SUB)
    assert "TOKEN" not in repr(cam)
    assert "TOKEN" not in json.dumps(cam.system_info())


def test_a_page_error_fails_the_open() -> None:
    cam = _camera(lambda _r: httpx.Response(403, text="Forbidden"))
    with pytest.raises(AdapterError, match="HTTP 403"):
        cam.open_capture(cam.stream_url(StreamProfile.SUB))


def test_a_network_error_fails_the_open() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with pytest.raises(AdapterError, match="ConnectTimeout"):
        _camera(handler).resolve()


def test_health_and_system_info() -> None:
    cam = _camera(lambda _r: httpx.Response(200, text=_page({"bourbonstreet": BOURBON})))
    assert not cam.system_info()
    status = cam.health()
    assert status.ok
    assert status.detail == "New Orleans Bourbon Street"
    assert cam.system_info() == {
        "title": "New Orleans Bourbon Street",
        "location": "New Orleans, LA",
        "timezone": "America/Chicago",
    }
    gone = _camera(lambda _r: httpx.Response(200, text=_page({})))
    assert not gone.health().ok


def test_snapshot_unsupported() -> None:
    cam = _camera(lambda _r: httpx.Response(200, text=""))
    with pytest.raises(AdapterError):
        cam.snapshot()


def test_is_a_capture_source() -> None:
    cam = _camera(lambda _r: httpx.Response(200, text=""))
    assert isinstance(cam, CameraAdapter)
    assert isinstance(cam, CaptureSource)


# --- paced capture --------------------------------------------------------


class _FakeHls:
    """A capture that returns frames with given timestamps (ms), all at once."""

    def __init__(self, pts_ms: list[float], fps: float = 20.0) -> None:
        self._pts = list(pts_ms)
        self._fps = fps
        self._now = 0.0
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802  # pylint: disable=invalid-name
        return True

    def read(self) -> tuple[bool, object]:
        if not self._pts:
            return False, None
        self._now = self._pts.pop(0)
        return True, object()

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self._now
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        return 0.0

    def release(self) -> None:
        self.released = True


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(round(seconds, 3))
        self.now += seconds


def test_frames_are_handed_out_at_their_timestamps() -> None:
    clock = _Clock()
    paced = PacedCapture(_FakeHls([0, 50, 100, 150]), clock=clock, sleep=clock.sleep)
    for _ in range(4):
        assert paced.read()[0]
    assert clock.slept == [0.05, 0.05, 0.05]
    assert not paced.read()[0]


def test_a_stall_restarts_the_clock_instead_of_racing() -> None:
    clock = _Clock()
    paced = PacedCapture(_FakeHls([0, 50, 100, 150]), clock=clock, sleep=clock.sleep)
    paced.read()
    clock.now += 10.0  # the next segment arrived ten seconds late
    paced.read()
    paced.read()
    assert clock.slept == [0.05]


def test_a_timestamp_jump_does_not_hold_frames() -> None:
    clock = _Clock()
    paced = PacedCapture(_FakeHls([0, 50, 60_000, 60_050]), clock=clock, sleep=clock.sleep)
    for _ in range(4):
        paced.read()
    assert clock.slept == [0.05, 0.05]


def test_timestamps_that_restart_are_followed_again() -> None:
    # The nominal rate (25 fps) differs from the real one (20 fps), so
    # counting on from the old timestamps would pace at the wrong rate.
    clock = _Clock()
    paced = PacedCapture(
        _FakeHls([60_000, 60_050, 0, 50, 100], fps=25.0), clock=clock, sleep=clock.sleep
    )
    for _ in range(5):
        paced.read()
    assert clock.slept == [0.05, 0.05, 0.05]


def test_without_timestamps_frames_follow_the_frame_rate() -> None:
    clock = _Clock()
    paced = PacedCapture(_FakeHls([0, 0, 0], fps=25.0), clock=clock, sleep=clock.sleep)
    for _ in range(3):
        paced.read()
    assert clock.slept == [0.04, 0.04]


def test_paced_capture_passes_open_and_release_through() -> None:
    inner = _FakeHls([])
    paced = PacedCapture(inner)
    assert paced.isOpened()
    paced.release()
    assert inner.released


# --- open_ffmpeg_capture options ------------------------------------------


def test_options_apply_to_one_open_only(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_capture(url: str, backend: int, params: list[int]) -> str:
        seen.append(os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"])
        return url

    monkeypatch.setattr(capture_module.cv2, "VideoCapture", fake_capture)
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
    capture_module.open_ffmpeg_capture("https://x/p.m3u8", {"referer": "https://page/"})
    capture_module.open_ffmpeg_capture("rtsp://cam/main")
    base = capture_module.FFMPEG_CAPTURE_OPTIONS
    assert seen == [f"{base}|referer;https://page/", base]
    assert os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] == base


def test_a_plain_open_does_not_wait_for_an_open_with_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An open with options that hangs holds the lock; RTSP cameras must still open.
    monkeypatch.setattr(capture_module.cv2, "VideoCapture", lambda url, *_: url)
    opened: list[object] = []
    with capture_module._options_lock:  # pylint: disable=protected-access
        thread = threading.Thread(
            target=lambda: opened.append(capture_module.open_ffmpeg_capture("rtsp://cam/main")),
            daemon=True,
        )
        thread.start()
        thread.join(timeout=5)
    assert opened == ["rtsp://cam/main"]


def test_options_with_separators_are_refused() -> None:
    with pytest.raises(ValueError, match="referer"):
        capture_module.open_ffmpeg_capture("https://x", {"referer": "a|b"})


def test_the_adapters_own_options_reach_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_capture(url: str, backend: int, params: list[int]) -> _FakeHls:
        seen.append(os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"])
        return _FakeHls([])

    monkeypatch.setattr(capture_module.cv2, "VideoCapture", fake_capture)
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, text=_page({"bourbonstreet": BOURBON}))
        )
    )
    cam = EarthCamCamera("bourbon", PAGE, "bourbonstreet", http_client=client)
    cam.open_capture(cam.stream_url(StreamProfile.SUB))
    assert seen[0].endswith(f"|referer;{cam.page_url}|user_agent;{USER_AGENT}")


# --- config and agent -----------------------------------------------------


def _entry(**extra: object) -> dict[str, object]:
    return {"id": "bourbon", "adapter": "earthcam", "page": PAGE, "cam": "bourbonstreet", **extra}


def test_face_is_off_unless_asked() -> None:
    config = camera_from_registry(_entry())
    assert isinstance(config, EarthCamCameraConfig)
    assert config.analytics.face is False
    assert config.analytics.police is True
    kept = camera_from_registry(_entry(analytics={"alpr": True}))
    assert (kept.analytics.alpr, kept.analytics.face) == (True, False)
    asked = camera_from_registry(_entry(analytics={"face": True}))
    assert asked.analytics.face is True


@pytest.mark.parametrize(
    "fields",
    [
        {"page": "https://www.earthcam.com/usa/x"},
        {"page": "usa/../etc"},
        {"cam": "bourbon street"},
        {"cam": ""},
    ],
)
def test_page_and_cam_are_plain_names(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        camera_from_registry(_entry(**fields))


def test_build_adapter_and_heartbeat() -> None:
    config = camera_from_registry(_entry(name="Bourbon Street"))
    adapter = build_adapter(config)
    assert isinstance(adapter, EarthCamCamera)
    assert adapter.page_url.endswith(f"{PAGE}/?cam=bourbonstreet")
    payload = camera_payload(config)
    assert payload["adapter"] == "earthcam"
    assert payload["analytics_face"] is False


def test_runner_reads_one_stream_through_the_adapter(tmp_path: Path) -> None:
    config = camera_from_registry(
        _entry(detection={"enabled": False}, analytics={"alpr": False, "police": False})
    )
    settings = AgentConfig(data_dir=tmp_path)
    runner = CameraRunner(config, settings, FakeAdapter())  # type: ignore[arg-type]
    assert runner.single_stream
    assert runner.profiles() == [StreamProfile.SUB]
    cam = _camera(lambda _r: httpx.Response(200, text=""))
    runner = CameraRunner(config, settings, cam)  # type: ignore[arg-type]
    assert runner._factory == cam.open_capture  # pylint: disable=comparison-with-callable
