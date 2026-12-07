"""Fake RTSP capture used by capture and agent tests; no camera, no FFmpeg."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

import numpy as np

from edge.adapters.base import HealthStatus, StreamProfile


def frame_of(seq: int, shape: tuple[int, int, int] = (576, 704, 3)) -> np.ndarray:
    """A frame whose top-left pixel encodes ``seq`` so tests can tell frames apart."""
    img = np.zeros(shape, dtype=np.uint8)
    img[0, 0] = (seq % 256, 0, 0)
    return img


class FakeCapture:
    """Yields ``frames`` successful reads, then fails (or blocks if ``hang``)."""

    def __init__(self, frames: int, *, opened: bool = True, hang_after: bool = False) -> None:
        self._remaining = frames
        self._opened = opened
        self._hang_after = hang_after
        self.released = False
        self.seq = 0
        self._unblock = threading.Event()

    def isOpened(self) -> bool:  # noqa: N802  # pylint: disable=invalid-name
        return self._opened

    def read(self) -> tuple[bool, Any]:
        if self._remaining > 0:
            self._remaining -= 1
            self.seq += 1
            return True, frame_of(self.seq)
        if self._hang_after:
            # Simulates a wedged socket: block until the test releases us.
            self._unblock.wait()
        return False, None

    def release(self) -> None:
        self.released = True
        self._unblock.set()


class FakeCaptureFactory:
    """Hands out captures from a script, recording every open attempt."""

    def __init__(self, script: Iterator[FakeCapture] | list[FakeCapture]) -> None:
        self._script = iter(script)
        self.opened: list[str] = []
        self.captures: list[FakeCapture] = []
        self.exhausted = threading.Event()

    def __call__(self, url: str) -> FakeCapture:
        self.opened.append(url)
        try:
            capture = next(self._script)
        except StopIteration:
            self.exhausted.set()
            capture = FakeCapture(0, opened=False)
        self.captures.append(capture)
        return capture


class FakeAdapter:
    """Adapter stand-in with canned URLs and health."""

    def __init__(self, camera_id: str = "cam", ok: bool = True) -> None:
        self.camera_id = camera_id
        self.ok = ok
        self.health_calls = 0

    def stream_url(self, profile: StreamProfile) -> str:
        return f"rtsp://user:secret@fake/{profile.value}"

    def system_info(self) -> dict[str, str]:
        return {"type": "FAKE"}

    def snapshot(self) -> bytes:
        return b"\xff\xd8\xff\xd9"

    def health(self) -> HealthStatus:
        self.health_calls += 1
        return HealthStatus(ok=self.ok, model="FAKE", firmware="1.0", latency_ms=1.0)
