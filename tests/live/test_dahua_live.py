"""Live tests against the Dahua camera on the LAN.

Run with ``uv run pytest --live tests/live`` and ``DAHUA_USER`` / ``DAHUA_PASS``
exported. Every call here is read-only: ``magicBox.cgi`` queries,
``snapshot.cgi``, and RTSP playback. Nothing changes a camera setting.
"""

# pylint: disable=redefined-outer-name

from __future__ import annotations

import time

import pytest

from edge.adapters.base import StreamProfile
from edge.adapters.dahua import DahuaCamera
from edge.capture import StreamReader, open_ffmpeg_capture
from vision.image import decode_jpeg

pytestmark = pytest.mark.live

EXPECTED_MODEL = "SD3C405DB-GNY-AW-PV"
EXPECTED_SHAPES = {StreamProfile.SUB: (576, 704), StreamProfile.MAIN: (1440, 2560)}
OPEN_DEADLINE_S = 5.0


@pytest.fixture
def camera(live_dahua_env: dict[str, str]) -> DahuaCamera:
    return DahuaCamera.from_env("front", live_dahua_env["host"])


def test_magicbox_reports_expected_model(camera: DahuaCamera) -> None:
    info = camera.system_info()
    assert EXPECTED_MODEL in (info.get("type") or info.get("deviceType") or "")
    assert info.get("version"), info


def test_snapshot_decodes(camera: DahuaCamera) -> None:
    frame = decode_jpeg(camera.snapshot())
    assert frame.ndim == 3


@pytest.mark.parametrize("profile", [StreamProfile.SUB, StreamProfile.MAIN])
def test_rtsp_stream_opens_within_deadline(camera: DahuaCamera, profile: StreamProfile) -> None:
    reader = StreamReader(
        f"front/{profile.value}", camera.stream_url(profile), capture_factory=open_ffmpeg_capture
    )
    started = time.monotonic()
    reader.start()
    try:
        while reader.latest() is None:
            assert time.monotonic() - started < OPEN_DEADLINE_S, "no frame within deadline"
            time.sleep(0.05)
        latest = reader.latest()
        assert latest is not None
        assert latest.image.shape[:2] == EXPECTED_SHAPES[profile]
        time.sleep(2.0)
        stats = reader.stats()
        assert stats.connected
        assert stats.fps > 5, stats
    finally:
        reader.stop()
