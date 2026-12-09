"""Tests for the YouTube adapter, its paced capture, and how the agent runs it."""

# pylint: disable=protected-access

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest
import yt_dlp

from edge.adapters import CameraAdapter, CaptureSource
from edge.adapters.base import AdapterError, StreamProfile
from edge.adapters.youtube import (
    RESOLVE_COOLDOWN_MAX_S,
    RESOLVE_COOLDOWN_S,
    PacedCapture,
    ResolvedStream,
    YouTubeCamera,
    pick_format,
    resolve_with_ytdlp,
)
from edge.agent import CameraRunner, build_adapter
from edge.config import (
    YOUTUBE_CONNECT_AFTER_S,
    AgentConfig,
    YouTubeCameraConfig,
    camera_from_registry,
)
from tests.unit.fakes import FakeCapture, FakeCaptureFactory

VIDEO_ID = "xqdukYhcGEU"
SIGNED = "https://manifest.googlevideo.com/api/manifest/hls_playlist/sig/SECRET/index.m3u8"


def _fmt(height: int, **extra: Any) -> dict[str, Any]:
    return {
        "protocol": "m3u8_native",
        "vcodec": "avc1.4D401F",
        "width": height * 16 // 9,
        "height": height,
        "fps": 30.0,
        "tbr": float(height),
        "url": f"https://manifest.googlevideo.com/{height}/index.m3u8",
        **extra,
    }


FORMATS = [
    {"protocol": "m3u8_native", "vcodec": "none", "url": "https://x/audio.m3u8"},
    _fmt(144),
    _fmt(480),
    _fmt(720),
    _fmt(1080),
]


class FakeResolver:
    """Answers resolves from a script of streams and errors; records the calls."""

    def __init__(self, *answers: ResolvedStream | AdapterError) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, int]] = []

    def __call__(self, video_id: str, max_height: int) -> ResolvedStream:
        self.calls.append((video_id, max_height))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, AdapterError):
            raise answer
        return answer


def _stream(**extra: Any) -> ResolvedStream:
    fields: dict[str, Any] = {
        "url": SIGNED,
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "title": "New Orleans Street View",
        "channel": "EarthCam",
    }
    return ResolvedStream(**{**fields, **extra})


class FakeYdl:
    """Stands in for ``yt_dlp.YoutubeDL``; returns ``info`` or raises ``error``."""

    info: dict[str, Any] | None = None
    error: Exception | None = None
    seen: ClassVar[list[tuple[dict[str, Any], str]]] = []

    def __init__(self, options: dict[str, Any]) -> None:
        self.options = options

    def __enter__(self) -> FakeYdl:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def extract_info(self, url: str, download: bool = True) -> dict[str, Any] | None:
        assert download is False
        FakeYdl.seen.append((self.options, url))
        if FakeYdl.error is not None:
            raise FakeYdl.error
        return FakeYdl.info


@pytest.fixture(name="ydl")
def _ydl(monkeypatch: pytest.MonkeyPatch) -> type[FakeYdl]:
    FakeYdl.info, FakeYdl.error, FakeYdl.seen = None, None, []
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYdl)
    return FakeYdl


# -- choosing a rendition ---------------------------------------------------


def test_pick_format_takes_the_tallest_that_fits() -> None:
    chosen = pick_format(FORMATS, 720)
    assert chosen is not None
    assert chosen["height"] == 720


def test_pick_format_takes_the_shortest_when_none_fits() -> None:
    chosen = pick_format([_fmt(720), _fmt(1080)], 480)
    assert chosen is not None
    assert chosen["height"] == 720


def test_pick_format_prefers_h264_then_the_lower_frame_rate() -> None:
    formats = [
        _fmt(1080, vcodec="vp09.00.40.08", url="vp9"),
        _fmt(1080, fps=60.0, tbr=9000.0, url="h264-60"),
        _fmt(1080, url="h264-30"),
    ]
    chosen = pick_format(formats, 1080)
    assert chosen is not None
    assert chosen["url"] == "h264-30"


def test_pick_format_ignores_audio_and_non_hls() -> None:
    formats = [
        {"protocol": "m3u8_native", "vcodec": "none", "url": "audio"},
        {**_fmt(1080), "protocol": "https"},
        {**_fmt(720), "url": ""},
    ]
    assert pick_format(formats, 1080) is None


# -- resolving through yt-dlp -----------------------------------------------


def test_resolve_returns_the_chosen_rendition(ydl: type[FakeYdl]) -> None:
    ydl.info = {
        "is_live": True,
        "title": "New Orleans Street View",
        "channel": "EarthCam",
        "formats": FORMATS,
    }
    stream = resolve_with_ytdlp(VIDEO_ID, 720)
    assert stream == ResolvedStream(
        url="https://manifest.googlevideo.com/720/index.m3u8",
        width=1280,
        height=720,
        fps=30.0,
        title="New Orleans Street View",
        channel="EarthCam",
    )
    options, url = ydl.seen[0]
    assert url == f"https://www.youtube.com/watch?v={VIDEO_ID}"
    # Nothing is downloaded, cached on disk, or printed.
    assert options["skip_download"] is True
    assert options["cachedir"] is False
    assert options["quiet"] is True


def test_resolve_refuses_a_video_that_is_not_live(ydl: type[FakeYdl]) -> None:
    ydl.info = {"is_live": False, "live_status": "was_live", "formats": FORMATS}
    with pytest.raises(AdapterError, match="not live now \\(status was_live\\)"):
        resolve_with_ytdlp(VIDEO_ID, 1080)


def test_resolve_refuses_a_stream_without_hls_video(ydl: type[FakeYdl]) -> None:
    ydl.info = {"is_live": True, "formats": [FORMATS[0]]}
    with pytest.raises(AdapterError, match="no HLS video"):
        resolve_with_ytdlp(VIDEO_ID, 1080)


def test_resolve_shortens_a_youtube_refusal(ydl: type[FakeYdl]) -> None:
    ydl.error = yt_dlp.utils.DownloadError(
        "ERROR: [youtube] xqdukYhcGEU: Sign in to confirm you're not a bot. " + "x" * 500 + "\nmore"
    )
    with pytest.raises(AdapterError) as caught:
        resolve_with_ytdlp(VIDEO_ID, 1080)
    message = str(caught.value)
    assert message.startswith("youtube xqdukYhcGEU: [youtube] xqdukYhcGEU: Sign in")
    assert "more" not in message
    assert len(message) < 240


# -- pacing ------------------------------------------------------------------


class Clock:
    """A clock that only moves when the code under test sleeps, or a test says so."""

    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_paced_capture_spreads_a_burst_over_the_frame_interval() -> None:
    clock = Clock()
    paced = PacedCapture(FakeCapture(4), 10.0, clock=clock, sleep=clock.sleep)
    for _ in range(4):
        ok, _image = paced.read()
        assert ok
    # The first frame goes straight through; each later one waits its turn.
    assert clock.slept == pytest.approx([0.1, 0.1, 0.1])


def test_paced_capture_does_not_wait_for_a_frame_that_is_late() -> None:
    clock = Clock()
    paced = PacedCapture(FakeCapture(3), 10.0, clock=clock, sleep=clock.sleep)
    paced.read()
    clock.now += 5.0  # the network stalled for a segment
    paced.read()
    assert not clock.slept
    paced.read()  # the schedule restarted from the late frame
    assert clock.slept == pytest.approx([0.1])


def test_paced_capture_passes_failure_and_release_through() -> None:
    clock = Clock()
    inner = FakeCapture(0)
    paced = PacedCapture(inner, 30.0, clock=clock, sleep=clock.sleep)
    assert paced.isOpened()
    assert paced.read() == (False, None)
    assert not clock.slept
    paced.release()
    assert inner.released


# -- the adapter -------------------------------------------------------------


def test_adapter_is_a_capture_source_with_a_label_url() -> None:
    camera = YouTubeCamera("street", VIDEO_ID, resolver=FakeResolver(_stream()))
    assert isinstance(camera, CameraAdapter)
    assert isinstance(camera, CaptureSource)
    assert camera.stream_url(StreamProfile.SUB) == f"youtube://{VIDEO_ID}"
    assert camera.stream_url(StreamProfile.MAIN) == f"youtube://{VIDEO_ID}"
    assert "SECRET" not in repr(camera)


def test_open_capture_resolves_afresh_and_opens_the_signed_url() -> None:
    resolver = FakeResolver(_stream())
    factory = FakeCaptureFactory([FakeCapture(1), FakeCapture(1)])
    camera = YouTubeCamera(
        "street", VIDEO_ID, max_height=720, resolver=resolver, capture_factory=factory
    )
    label = camera.stream_url(StreamProfile.SUB)
    capture = camera.open_capture(label)
    camera.open_capture(label)
    assert isinstance(capture, PacedCapture)
    assert capture.isOpened()
    # Signed URLs expire, so every (re)connect asks again.
    assert resolver.calls == [(VIDEO_ID, 720), (VIDEO_ID, 720)]
    assert factory.opened == [SIGNED, SIGNED]


def test_health_reports_the_last_resolve_without_asking_youtube() -> None:
    resolver = FakeResolver(_stream(height=720))
    camera = YouTubeCamera(
        "street", VIDEO_ID, resolver=resolver, capture_factory=FakeCaptureFactory([FakeCapture(0)])
    )
    before = camera.health()
    assert before.ok
    assert before.detail == "not resolved yet"
    camera.open_capture("")
    after = camera.health()
    assert after.ok
    assert after.detail == "live, 720p"
    assert len(resolver.calls) == 1


def test_a_refused_resolve_cools_down_before_youtube_is_asked_again() -> None:
    now = [0.0]
    resolver = FakeResolver(
        AdapterError("youtube x: bot check"), AdapterError("youtube x: bot check"), _stream()
    )
    camera = YouTubeCamera(
        "street",
        VIDEO_ID,
        resolver=resolver,
        capture_factory=FakeCaptureFactory([FakeCapture(0)]),
        clock=lambda: now[0],
    )
    with pytest.raises(AdapterError, match="bot check"):
        camera.open_capture("")
    assert not camera.health().ok
    assert camera.health().detail == "youtube x: bot check"

    now[0] += RESOLVE_COOLDOWN_S - 1
    with pytest.raises(AdapterError, match="asking YouTube again in 1s"):
        camera.open_capture("")
    assert len(resolver.calls) == 1  # the cooldown answered, not YouTube

    now[0] += 1
    with pytest.raises(AdapterError, match="bot check"):
        camera.open_capture("")
    assert len(resolver.calls) == 2

    now[0] += RESOLVE_COOLDOWN_S * 2 - 1  # the second failure doubled the wait
    with pytest.raises(AdapterError, match="asking YouTube again"):
        camera.open_capture("")
    now[0] += 1
    camera.open_capture("")
    assert camera.health().ok
    assert len(resolver.calls) == 3


def test_the_cooldown_stops_growing_at_its_maximum() -> None:
    now = [0.0]
    resolver = FakeResolver(AdapterError("youtube x: gone"))
    camera = YouTubeCamera("street", VIDEO_ID, resolver=resolver, clock=lambda: now[0])
    for _ in range(12):
        with pytest.raises(AdapterError):
            camera.system_info()
        now[0] = camera._retry_at
    now[0] -= RESOLVE_COOLDOWN_MAX_S
    assert camera._retry_at - now[0] == RESOLVE_COOLDOWN_MAX_S


def test_system_info_and_snapshot() -> None:
    camera = YouTubeCamera("street", VIDEO_ID, resolver=FakeResolver(_stream()))
    assert camera.system_info() == {
        "model": "youtube",
        "name": "New Orleans Street View",
        "channel": "EarthCam",
        "resolution": "1920x1080",
    }
    with pytest.raises(AdapterError, match="no snapshot"):
        camera.snapshot()


# -- config and the agent ----------------------------------------------------


def test_config_accepts_a_youtube_camera_from_the_registry() -> None:
    camera = camera_from_registry({"id": "street", "adapter": "youtube", "video_id": VIDEO_ID})
    assert isinstance(camera, YouTubeCameraConfig)
    assert camera.max_height == 1080


@pytest.mark.parametrize(
    "video_id", ["", "short", f"https://www.youtube.com/watch?v={VIDEO_ID}", VIDEO_ID + "x"]
)
def test_config_wants_the_bare_video_id(video_id: str) -> None:
    with pytest.raises(ValueError, match="video_id"):
        YouTubeCameraConfig(id="street", adapter="youtube", video_id=video_id)


def test_build_adapter_needs_no_credentials_or_api() -> None:
    config = YouTubeCameraConfig(id="street", adapter="youtube", video_id=VIDEO_ID, max_height=480)
    adapter = build_adapter(config)
    assert isinstance(adapter, YouTubeCamera)
    assert (adapter.camera_id, adapter.video_id, adapter.max_height) == ("street", VIDEO_ID, 480)


def test_runner_opens_one_stream_through_the_adapter(tmp_path: Path) -> None:
    config = YouTubeCameraConfig(
        id="street",
        adapter="youtube",
        video_id=VIDEO_ID,
        detection={"enabled": False},  # type: ignore[arg-type]
        analytics={"alpr": False, "face": False},  # type: ignore[arg-type]
    )
    settings = AgentConfig(data_dir=tmp_path)
    adapter = YouTubeCamera("street", VIDEO_ID, resolver=FakeResolver(_stream()))
    runner = CameraRunner(config, settings, adapter)
    assert runner._factory == adapter.open_capture  # pylint: disable=comparison-with-callable
    assert runner.single_stream
    assert runner.profiles() == [StreamProfile.SUB]
    assert runner.connect_after_s == max(settings.stale_after_s, YOUTUBE_CONNECT_AFTER_S)
