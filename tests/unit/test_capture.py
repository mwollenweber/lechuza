"""Tests for the reconnecting RTSP reader using a fake capture backend."""

from __future__ import annotations

import logging
import threading
import time

import pytest

from edge.capture import Backoff, CapturedFrame, FrameSampler, StreamReader
from tests.unit.fakes import FakeCapture, FakeCaptureFactory

URL = "rtsp://user:secret@cam.test:554/cam/realmonitor?channel=1&subtype=1"


def _wait_for(predicate: object, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return
        time.sleep(0.01)
    msg = "condition not met in time"
    raise AssertionError(msg)


def _fast_backoff() -> Backoff:
    return Backoff(initial=0.01, maximum=0.05)


def test_backoff_grows_and_resets() -> None:
    backoff = Backoff(initial=1, maximum=8, factor=2)
    assert [backoff.next_delay() for _ in range(5)] == [1, 2, 4, 8, 8]
    backoff.reset()
    assert backoff.next_delay() == 1


def test_reader_delivers_latest_frame_and_counts() -> None:
    factory = FakeCaptureFactory([FakeCapture(5), FakeCapture(0, opened=False)])
    reader = StreamReader("t/sub", URL, capture_factory=factory, backoff=_fast_backoff())
    reader.start()
    _wait_for(lambda: reader.stats().frames == 5)
    latest = reader.latest()
    assert latest is not None
    assert latest.seq == 5
    assert latest.image[0, 0, 0] == 5
    reader.stop()
    assert not reader.is_alive()
    assert factory.captures[0].released


def test_reader_reconnects_after_read_failure() -> None:
    factory = FakeCaptureFactory([FakeCapture(3), FakeCapture(2), FakeCapture(0, opened=False)])
    reader = StreamReader("t/sub", URL, capture_factory=factory, backoff=_fast_backoff())
    reader.start()
    _wait_for(lambda: reader.stats().frames == 5)
    _wait_for(lambda: len(factory.opened) >= 3)
    reader.stop()
    assert reader.stats().reconnects >= 2
    assert all(c.released for c in factory.captures[:2])


def test_reader_retries_when_open_fails() -> None:
    factory = FakeCaptureFactory([FakeCapture(0, opened=False)] * 3 + [FakeCapture(2)])
    reader = StreamReader("t/sub", URL, capture_factory=factory, backoff=_fast_backoff())
    reader.start()
    _wait_for(lambda: reader.stats().frames == 2)
    reader.stop()
    assert len(factory.opened) >= 4


def test_reader_survives_backend_exception(caplog: pytest.LogCaptureFixture) -> None:
    calls = {"n": 0}

    def flaky(_url: str) -> FakeCapture:
        calls["n"] += 1
        if calls["n"] == 1:
            msg = "ffmpeg exploded"
            raise RuntimeError(msg)
        return FakeCapture(1)

    reader = StreamReader("t/sub", URL, capture_factory=flaky, backoff=_fast_backoff())
    with caplog.at_level(logging.ERROR):
        reader.start()
        _wait_for(lambda: reader.stats().frames >= 1)
        reader.stop()
    assert any("capture backend raised" in r.message for r in caplog.records)


def test_logs_never_contain_the_password(caplog: pytest.LogCaptureFixture) -> None:
    factory = FakeCaptureFactory([FakeCapture(1), FakeCapture(0, opened=False)])
    reader = StreamReader("t/sub", URL, capture_factory=factory, backoff=_fast_backoff())
    with caplog.at_level(logging.DEBUG):
        reader.start()
        _wait_for(lambda: reader.stats().reconnects >= 1)
        reader.stop()
    text = "\n".join(f"{r.getMessage()} {getattr(r, 'url', '')}" for r in caplog.records)
    assert "secret" not in text
    assert "user:***@" in text
    assert "secret" not in repr(reader)


def test_stalled_detects_wedged_read() -> None:
    now = [100.0]
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True)])
    reader = StreamReader(
        "t/sub", URL, capture_factory=factory, backoff=_fast_backoff(), clock=lambda: now[0]
    )
    reader.start()
    _wait_for(lambda: reader.stats().frames == 1)
    assert not reader.stalled(30)
    now[0] += 31
    assert reader.stalled(30)
    reader.abandon()
    assert not reader.stalled(30)  # abandoned readers are never reported as stalled
    factory.captures[0].release()
    reader.join(2)
    assert not reader.is_alive()


def test_reconnect_after_a_long_silence_is_not_stalled() -> None:
    # A Nest session that ends is noticed only after its read timeout, and the
    # next one takes seconds to deliver a frame. The new session gets the full
    # allowance from its own start, not from the old session's last frame.
    now = [100.0]
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True), FakeCapture(0, hang_after=True)])
    reader = StreamReader(
        "t/sub", URL, capture_factory=factory, backoff=_fast_backoff(), clock=lambda: now[0]
    )
    reader.start()
    _wait_for(lambda: reader.stats().frames == 1)
    now[0] += 31
    factory.captures[0].release()  # the first session's read fails; the reader reconnects
    _wait_for(lambda: len(factory.captures) == 2 and reader.stats().connected)
    assert not reader.stalled(30)
    now[0] += 31
    assert reader.stalled(30)  # a new session that never delivers is still a wedge
    assert not reader.stalled(30, connect_s=60)  # ... but only once its own allowance runs out
    now[0] += 30
    assert reader.stalled(30, connect_s=60)
    reader.abandon()
    factory.captures[1].release()
    reader.join(2)
    assert not reader.is_alive()


def test_frames_after_a_slow_start_get_the_between_frames_allowance() -> None:
    """The connect allowance covers only the wait for a session's first frame."""
    now = [100.0]
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True)])
    reader = StreamReader(
        "t/sub", URL, capture_factory=factory, backoff=_fast_backoff(), clock=lambda: now[0]
    )
    reader.start()
    _wait_for(lambda: reader.stats().frames == 1)
    now[0] += 31
    assert reader.stalled(30, connect_s=180)
    reader.abandon()
    factory.captures[0].release()
    reader.join(2)
    assert not reader.is_alive()


def test_fps_reflects_recent_frames() -> None:
    now = [0.0]
    factory = FakeCaptureFactory([FakeCapture(10, hang_after=True)])
    reader = StreamReader(
        "t/sub", URL, capture_factory=factory, backoff=_fast_backoff(), clock=lambda: now[0]
    )
    reader.start()
    _wait_for(lambda: reader.stats().frames == 10)
    # All frames arrived at the same fake instant, so the span is zero.
    assert reader.stats().fps == 0.0
    now[0] += 5.0
    # With no new frame inside the freshness window the rate reports zero.
    assert reader.stats().fps == 0.0
    reader.abandon()
    factory.captures[0].release()
    reader.join(2)


def test_backoff_resets_after_healthy_session() -> None:
    class Recording(Backoff):
        resets = 0

        def reset(self) -> None:
            self.resets += 1
            super().reset()

    backoff = Recording(initial=0.01, maximum=0.04)
    now = [0.0]

    class Advancing(FakeCapture):
        def read(self) -> tuple[bool, object]:
            now[0] += 1.0  # each frame is a second apart on the fake clock
            return super().read()

    factory = FakeCaptureFactory([Advancing(0, opened=False), Advancing(20, hang_after=True)])
    reader = StreamReader(
        "t/sub",
        URL,
        capture_factory=factory,
        backoff=backoff,
        healthy_after_s=10,
        clock=lambda: now[0],
    )
    reader.start()
    _wait_for(lambda: reader.stats().frames == 20)
    # Exactly one reset: after the session passed the healthy threshold.
    assert backoff.resets == 1
    reader.abandon()
    factory.captures[1].release()
    reader.join(2)


def test_stalled_detects_open_that_never_returns() -> None:
    """A camera that accepts the connection but never answers RTSP wedges the open call."""
    now = [100.0]
    release = threading.Event()

    def hanging_factory(_url: str) -> FakeCapture:
        release.wait(5)
        return FakeCapture(0, opened=False)

    reader = StreamReader(
        "t/sub", URL, capture_factory=hanging_factory, backoff=_fast_backoff(), clock=lambda: now[0]
    )
    reader.start()
    try:
        _wait_for(lambda: reader._opening_since is not None)  # pylint: disable=protected-access
        assert not reader.stalled(30)
        now[0] += 31
        assert reader.stalled(30)
        # A slow open (a Nest session waiting out Google's quota) gets the
        # connect allowance, not the between-frames one.
        assert not reader.stalled(30, connect_s=180)
        now[0] += 150
        assert reader.stalled(30, connect_s=180)
    finally:
        reader.abandon()
        release.set()
        reader.join(2)


class _SeqReader:
    """Stands in for a reader: ``latest`` returns whatever ``seq`` is set."""

    def __init__(self, seq: int = 0) -> None:
        self.seq = seq

    def latest(self) -> CapturedFrame | None:
        if self.seq == 0:
            return None
        return CapturedFrame(image=None, captured_at=0.0, monotonic=0.0, seq=self.seq)  # type: ignore[arg-type]


def test_sampler_takes_every_nth_frame() -> None:
    sampler = FrameSampler(every_nth_frame=2)
    reader = _SeqReader()
    assert sampler.next(None) is None
    assert sampler.next(reader) is None  # type: ignore[arg-type]
    taken = []
    for seq in range(1, 8):
        reader.seq = seq
        frame = sampler.next(reader)  # type: ignore[arg-type]
        if frame is not None:
            taken.append(frame.seq)
    assert taken == [2, 4, 6]


def test_sampler_starts_over_when_the_reader_is_replaced() -> None:
    # A replacement reader counts from 1 again; frames from it must be
    # analysed at once, not skipped until it passes the old reader's count.
    sampler = FrameSampler(every_nth_frame=2)
    old = _SeqReader(1_794_600)
    assert sampler.next(old).seq == 1_794_600  # type: ignore[arg-type,union-attr]
    new = _SeqReader(2)
    assert sampler.next(new).seq == 2  # type: ignore[arg-type,union-attr]
    new.seq = 3
    assert sampler.next(new) is None  # type: ignore[arg-type]
    new.seq = 4
    assert sampler.next(new).seq == 4  # type: ignore[arg-type,union-attr]
