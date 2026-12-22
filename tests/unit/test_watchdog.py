"""Tests for the watchdog that makes the agent exit (and Docker restart it) when unhealthy."""

# pylint: disable=protected-access

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

from edge.adapters.base import StreamProfile
from edge.agent import Agent, CameraRunner
from edge.capture import CapturedFrame
from edge.config import (
    AgentConfig,
    DahuaCameraConfig,
    EdgeConfig,
    NestCameraConfig,
    StreamPolicy,
    WatchdogConfig,
)
from edge.metrics import render
from edge.watchdog import HEALTH_FILE, ErrorCounter, Watchdog, read_health
from tests.unit.fakes import FakeAdapter, FakeCapture, FakeCaptureFactory, frame_of

WD = WatchdogConfig(
    interval_s=0.05,
    startup_grace_s=60,
    no_frames_s=300,
    stall_s=120,
    wedge_limit=3,
    error_limit=5,
    window_s=600,
)


class Clock:
    """A settable monotonic clock."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeReader:
    """Just enough of StreamReader for the silence check."""

    def __init__(self) -> None:
        self.frame: CapturedFrame | None = None

    def deliver(self, at: float, seq: int = 1) -> None:
        self.frame = CapturedFrame(frame_of(seq), time.time(), at, seq)

    def latest(self) -> CapturedFrame | None:
        return self.frame


class AliveThread(threading.Thread):
    """A thread that reports started and alive (or dead) without running."""

    def __init__(self, name: str, *, alive: bool = True) -> None:
        super().__init__(name=name, daemon=True)
        self._alive = alive

    @property
    def ident(self) -> int | None:  # type: ignore[override]
        return 1

    def is_alive(self) -> bool:
        return self._alive


def _runner(tmp_path: Path, clock: Clock) -> tuple[CameraRunner, FakeReader]:
    camera = DahuaCameraConfig(
        id="front",
        adapter="dahua",
        host="h",
        main_stream=StreamPolicy.ON_DEMAND,
        detection={"enabled": False},  # type: ignore[arg-type]
        analytics={"alpr": False, "face": False},  # type: ignore[arg-type]
    )
    runner = CameraRunner(
        camera,
        AgentConfig(data_dir=tmp_path),
        FakeAdapter("front"),
        capture_factory=FakeCaptureFactory([]),
        clock=clock,
    )
    reader = FakeReader()
    runner.readers[StreamProfile.SUB] = reader  # type: ignore[assignment]
    runner.activity.started()
    # Pretend the runner thread is running.
    runner.is_alive = lambda: True  # type: ignore[method-assign]
    return runner, reader


def _watchdog(
    tmp_path: Path,
    clock: Clock,
    runners: list[CameraRunner],
    services: list[threading.Thread] | None = None,
) -> tuple[Watchdog, list[str]]:
    failures: list[str] = []
    dog = Watchdog(
        WD,
        runners=lambda: runners,
        services=lambda: services or [],
        health_path=tmp_path / HEALTH_FILE,
        on_fail=failures.append,
        errors=ErrorCounter(clock),
        clock=clock,
    )
    dog.started_at = clock.now
    return dog, failures


def test_healthy_agent_never_trips(tmp_path: Path) -> None:
    clock = Clock()
    runner, reader = _runner(tmp_path, clock)
    dog, failures = _watchdog(tmp_path, clock, [runner], [AliveThread("uplink")])
    for _ in range(100):
        clock.now += 10
        reader.deliver(clock.now)
        runner.activity.ticked()
        assert not dog.check_once()
    assert not failures
    report = read_health(tmp_path / HEALTH_FILE)
    assert report is not None
    assert report.ok


def test_no_frames_ignored_during_grace_then_trips(tmp_path: Path) -> None:
    clock = Clock()
    runner, _ = _runner(tmp_path, clock)
    dog, failures = _watchdog(tmp_path, clock, [runner])
    dog.config = WD.model_copy(update={"startup_grace_s": 400})
    clock.now += 350  # silent longer than no_frames_s, but still in grace
    runner.activity.ticked()
    assert not dog.check_once()
    clock.now += 60  # grace over
    runner.activity.ticked()
    assert dog.check_once()
    assert len(failures) == 1
    assert "front/sub: no frames" in failures[0]
    report = read_health(tmp_path / HEALTH_FILE)
    assert report is not None
    assert not report.ok


def test_frames_that_stop_trip_after_threshold(tmp_path: Path) -> None:
    clock = Clock()
    runner, reader = _runner(tmp_path, clock)
    dog, failures = _watchdog(tmp_path, clock, [runner])
    clock.now += 100
    reader.deliver(clock.now)
    assert not dog.check_once()
    # The reader is replaced and the new one never delivers: silence keeps counting.
    runner.readers[StreamProfile.SUB] = FakeReader()  # type: ignore[assignment]
    clock.now += 299
    runner.activity.ticked()
    assert not dog.check_once()
    clock.now += 2
    runner.activity.ticked()
    assert dog.check_once()
    assert "no frames for 301s" in failures[0]


def test_nest_stream_is_allowed_its_connect_allowance_more_silence(tmp_path: Path) -> None:
    # One hung Nest open (180 s) and then a slow, healthy one can pass
    # no_frames_s without anything being wrong.
    clock = Clock()
    camera = NestCameraConfig(
        id="yard",
        adapter="nest",
        device_id="dev-1",
        detection={"enabled": False},  # type: ignore[arg-type]
        analytics={"alpr": False, "face": False},  # type: ignore[arg-type]
    )
    runner = CameraRunner(
        camera,
        AgentConfig(data_dir=tmp_path),
        FakeAdapter("yard"),
        capture_factory=FakeCaptureFactory([]),
        clock=clock,
    )
    reader = FakeReader()
    runner.readers[StreamProfile.SUB] = reader  # type: ignore[assignment]
    runner.activity.started()
    runner.is_alive = lambda: True  # type: ignore[method-assign]
    dog, failures = _watchdog(tmp_path, clock, [runner])
    clock.now += 100
    reader.deliver(clock.now)
    assert not dog.check_once()
    clock.now += 301  # past no_frames_s
    runner.activity.ticked()
    assert not dog.check_once()
    clock.now += 150  # past no_frames_s plus the extra connect allowance
    runner.activity.ticked()
    assert dog.check_once()
    assert "no frames for 451s" in failures[0]


def test_wedge_storm_trips(tmp_path: Path) -> None:
    clock = Clock()
    runner, reader = _runner(tmp_path, clock)
    dog, failures = _watchdog(tmp_path, clock, [runner])
    reader.deliver(clock.now)
    runner._count_restart()
    runner._count_restart()
    assert not dog.check_once()
    runner._count_restart()
    assert dog.check_once()
    assert "3 readers replaced" in failures[0]


def test_old_wedges_age_out(tmp_path: Path) -> None:
    clock = Clock()
    runner, reader = _runner(tmp_path, clock)
    dog, _ = _watchdog(tmp_path, clock, [runner])
    runner._count_restart()
    runner._count_restart()
    clock.now += 700
    reader.deliver(clock.now)
    runner.activity.ticked()
    runner._count_restart()
    assert not dog.check_once()


def test_stalled_supervision_loop_trips(tmp_path: Path) -> None:
    clock = Clock()
    runner, reader = _runner(tmp_path, clock)
    dog, failures = _watchdog(tmp_path, clock, [runner])
    clock.now += 121
    reader.deliver(clock.now)
    assert dog.check_once()
    assert "supervision loop stalled" in failures[0]


def test_dead_runner_worker_and_service_trip(tmp_path: Path) -> None:
    clock = Clock()
    runner, reader = _runner(tmp_path, clock)
    reader.deliver(clock.now)
    runner.workers = lambda: [AliveThread("alpr:front", alive=False)]  # type: ignore[method-assign]
    dog, failures = _watchdog(tmp_path, clock, [runner], [AliveThread("uplink", alive=False)])
    assert dog.check_once()
    assert "uplink thread exited" in failures[0]
    assert "alpr:front exited" in failures[0]

    runner.is_alive = lambda: False  # type: ignore[method-assign]
    assert any("runner thread exited" in p for p in dog.check())


def test_unstarted_threads_are_ignored(tmp_path: Path) -> None:
    clock = Clock()
    camera = DahuaCameraConfig(id="new", adapter="dahua", host="h")
    runner = CameraRunner(
        camera,
        AgentConfig(data_dir=tmp_path),
        FakeAdapter(),
        capture_factory=FakeCaptureFactory([]),
    )
    unstarted = threading.Thread(target=lambda: None, name="uplink")
    dog, _ = _watchdog(tmp_path, clock, [runner], [unstarted])
    assert not dog.check()


def test_error_burst_trips(tmp_path: Path) -> None:
    clock = Clock()
    runner, reader = _runner(tmp_path, clock)
    reader.deliver(clock.now)
    dog, failures = _watchdog(tmp_path, clock, [runner])
    logger = logging.getLogger("edge.test_watchdog_errors")
    logger.addHandler(dog.errors)
    try:
        for _ in range(4):
            logger.error("nest session failed")
        logger.warning("not counted")
        assert not dog.check_once()
        logger.error("nest session failed")
        assert dog.check_once()
    finally:
        logger.removeHandler(dog.errors)
    assert "5 errors logged" in failures[0]


def test_errors_age_out() -> None:
    clock = Clock()
    counter = ErrorCounter(clock)
    record = logging.LogRecord("edge.x", logging.ERROR, "", 0, "boom", None, None)
    counter.handle(record)
    assert counter.count(600) == 1
    clock.now += 601
    assert counter.count(600) == 0


def test_a_standing_problem_counts_once_the_startup_grace_has_passed(tmp_path: Path) -> None:
    # An agent with no cameras in its file and no registry read yet has no runner to check.
    clock = Clock()
    failures: list[str] = []
    dog = Watchdog(
        WD,
        runners=list,
        services=list,
        standing=lambda: ["no cameras"],
        health_path=tmp_path / HEALTH_FILE,
        on_fail=failures.append,
        errors=ErrorCounter(clock),
        clock=clock,
    )
    dog.started_at = clock.now
    assert not dog.check_once()
    clock.now += WD.startup_grace_s + 1
    assert dog.check_once()
    assert failures == ["no cameras"]
    report = read_health(tmp_path / HEALTH_FILE)
    assert report is not None
    assert (report.ok, report.problems) == (False, ["no cameras"])


def test_agent_fails_and_wakes_wait_when_frames_never_arrive(tmp_path: Path) -> None:
    """End to end: a stream that never opens makes the running agent ask to exit."""
    cfg = EdgeConfig(
        api=None,
        agent=AgentConfig(
            data_dir=tmp_path,
            thumbnails="off",
            metrics_port=0,
            watchdog=WatchdogConfig(interval_s=0.05, startup_grace_s=0, no_frames_s=0.3),
        ),
        cameras=[
            DahuaCameraConfig(
                id="front",
                adapter="dahua",
                host="h",
                main_stream=StreamPolicy.ON_DEMAND,
                detection={"enabled": False},  # type: ignore[arg-type]
                analytics={"alpr": False, "face": False},  # type: ignore[arg-type]
            )
        ],
    )
    agent = Agent(
        cfg,
        adapter_factory=lambda c: FakeAdapter(c.id),
        capture_factory=FakeCaptureFactory([FakeCapture(0, opened=False)] * 1000),
        senders=[],
    )
    agent.start()
    try:
        agent.wait(5)
        assert agent.failure is not None
        assert "front/sub: no frames" in agent.failure
        text = render(agent.samples())
    finally:
        agent.stop()
    assert "lechuza_watchdog_ok 0" in text
    assert 'lechuza_stream_silent_seconds{camera="front",stream="sub"}' in text


def test_watchdog_disabled_starts_no_thread(tmp_path: Path) -> None:
    cfg = EdgeConfig(
        api=None,
        agent=AgentConfig(
            data_dir=tmp_path, metrics_enabled=False, watchdog=WatchdogConfig(enabled=False)
        ),
        cameras=[
            DahuaCameraConfig(
                id="front",
                adapter="dahua",
                host="h",
                detection={"enabled": False},  # type: ignore[arg-type]
                analytics={"alpr": False, "face": False},  # type: ignore[arg-type]
            )
        ],
    )
    agent = Agent(
        cfg,
        adapter_factory=lambda c: FakeAdapter(c.id),
        capture_factory=FakeCaptureFactory([]),
        senders=[],
    )
    agent.start()
    try:
        assert agent.watchdog is None
    finally:
        agent.stop()
    # The health file says the watchdog is off, for an `edge health` without the settings.
    report = read_health(tmp_path / HEALTH_FILE)
    assert report is not None
    assert (report.ok, report.watchdog) == (True, False)


@pytest.fixture(autouse=True)
def _no_leaked_handlers() -> None:
    before = list(logging.getLogger().handlers)
    yield
    for handler in logging.getLogger().handlers:
        if isinstance(handler, ErrorCounter) and handler not in before:
            logging.getLogger().removeHandler(handler)
