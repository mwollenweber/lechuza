"""Tests for the camera runner and the agent, driven by fakes."""

# pylint: disable=protected-access,unused-argument

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

from edge.adapters.base import StreamProfile
from edge.agent import Agent, CameraRunner, build_adapter
from edge.alerts import FaceAlert, Notification
from edge.config import (
    AgentConfig,
    ApiConfig,
    DahuaCameraConfig,
    EdgeConfig,
    NestCameraConfig,
    StreamPolicy,
)
from edge.metrics import render
from edge.turns import InferenceTurns
from tests.unit.fakes import FakeAdapter, FakeCapture, FakeCaptureFactory


def _wait_for(predicate: object, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return
        time.sleep(0.01)
    msg = "condition not met in time"
    raise AssertionError(msg)


def _config(tmp_path: Path, thumbnails: str = "always", **camera: object) -> EdgeConfig:
    camera.setdefault("detection", {"enabled": False})
    camera.setdefault("analytics", {"alpr": False, "face": False})
    return EdgeConfig(
        api=None,
        agent=AgentConfig(
            data_dir=tmp_path,
            thumbnails=thumbnails,  # type: ignore[arg-type]
            thumbnail_interval_s=0.2,
            health_interval_s=0.3,
            stale_after_s=5,
            metrics_port=0,
        ),
        cameras=[DahuaCameraConfig(id="front", adapter="dahua", host="h", **camera)],  # type: ignore[arg-type]
    )


def test_runner_opens_both_streams_and_writes_thumbnail(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    factory = FakeCaptureFactory([FakeCapture(3, hang_after=True), FakeCapture(3, hang_after=True)])
    runner = CameraRunner(cfg.cameras[0], cfg.agent, FakeAdapter("front"), capture_factory=factory)
    runner.start()
    try:
        _wait_for(lambda: runner.thumbnail.written >= 1)
        _wait_for(lambda: len(factory.opened) == 2)
    finally:
        for capture in factory.captures:
            capture.release()
        runner.stop()
    assert sorted(url.rsplit("/", 1)[-1] for url in factory.opened) == ["main", "sub"]
    assert CameraRunner.thumbnail_path(tmp_path, "front").exists()
    assert runner.last_health is not None
    assert runner.last_health.ok


def test_a_stopping_runner_does_not_wait_for_a_turn(tmp_path: Path) -> None:
    class Objects:
        """An object backend that finds nothing and counts its frames."""

        calls = 0

        def predict(self, frame: object) -> list[object]:
            self.calls += 1
            return []

    cfg = _config(
        tmp_path,
        thumbnails="off",
        main_stream=StreamPolicy.ON_DEMAND,
        detection={"every_nth_frame": 1},
        analytics={"alpr": False, "face": False, "police": False},
    )
    turns = InferenceTurns(1)
    assert turns.queue((0, 0)) is None  # the only turn, never given back
    backend = Objects()
    factory = FakeCaptureFactory([FakeCapture(3, hang_after=True)])
    runner = CameraRunner(
        cfg.cameras[0],
        cfg.agent,
        FakeAdapter("front"),
        capture_factory=factory,
        object_backend_factory=lambda _config: backend,  # type: ignore[arg-type,return-value]
        turns=turns,
    )
    runner.start()
    try:
        _wait_for(lambda: turns.waiting == 1)
        assert backend.calls == 0
    finally:
        for capture in factory.captures:
            capture.release()
        runner.stop()
    assert not runner.is_alive()
    assert not any(worker.is_alive() for worker in runner.workers())
    assert turns.waiting == 0
    assert backend.calls >= 1


def test_runner_on_demand_opens_only_sub(tmp_path: Path) -> None:
    cfg = _config(tmp_path, main_stream=StreamPolicy.ON_DEMAND)
    runner = CameraRunner(
        cfg.cameras[0], cfg.agent, FakeAdapter(), capture_factory=FakeCaptureFactory([])
    )
    assert runner.profiles() == [StreamProfile.SUB]


def test_runner_replaces_wedged_reader(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _config(tmp_path, main_stream=StreamPolicy.ON_DEMAND)
    now = [1000.0]
    wedged = FakeCapture(1, hang_after=True)
    factory = FakeCaptureFactory([wedged, FakeCapture(2, hang_after=True)])
    runner = CameraRunner(
        cfg.cameras[0], cfg.agent, FakeAdapter(), capture_factory=factory, clock=lambda: now[0]
    )
    runner.readers[StreamProfile.SUB] = reader = runner._start_reader(StreamProfile.SUB)
    _wait_for(lambda: reader.stats().frames == 1)
    with caplog.at_level(logging.ERROR):
        runner.tick()
        assert runner.hung_restarts == 0
        now[0] += cfg.agent.stale_after_s + 1
        runner.tick()
    assert runner.hung_restarts == 1
    assert any("wedged" in r.message for r in caplog.records)
    replacement = runner.readers[StreamProfile.SUB]
    assert replacement is not reader
    _wait_for(lambda: replacement.stats().frames == 2)
    for capture in factory.captures:
        capture.release()
    replacement.stop()
    reader.join(2)


def test_runner_gives_a_nest_session_the_connect_allowance(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    camera = NestCameraConfig(
        id="yard",
        adapter="nest",
        device_id="dev-1",
        detection={"enabled": False},  # type: ignore[arg-type]
        analytics={"alpr": False, "face": False},  # type: ignore[arg-type]
    )
    now = [1000.0]
    slow = FakeCapture(0, hang_after=True)  # opens, then no first frame yet
    factory = FakeCaptureFactory([slow])
    runner = CameraRunner(
        camera, cfg.agent, FakeAdapter(), capture_factory=factory, clock=lambda: now[0]
    )
    runner.readers[StreamProfile.SUB] = reader = runner._start_reader(StreamProfile.SUB)
    _wait_for(lambda: reader.stats().connected)
    now[0] += cfg.agent.stale_after_s + 1
    runner.tick()
    assert runner.hung_restarts == 0
    assert runner.readers[StreamProfile.SUB] is reader
    now[0] += cfg.agent.nest_connect_after_s
    runner.tick()
    assert runner.hung_restarts == 1
    for capture in factory.captures:
        capture.release()
    runner.readers[StreamProfile.SUB].abandon()
    reader.join(2)


def test_runner_gives_a_slow_nest_open_the_connect_allowance(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    camera = NestCameraConfig(
        id="yard",
        adapter="nest",
        device_id="dev-1",
        detection={"enabled": False},  # type: ignore[arg-type]
        analytics={"alpr": False, "face": False},  # type: ignore[arg-type]
    )
    now = [1000.0]
    release = threading.Event()
    opening = threading.Event()

    def slow_open(_url: str) -> FakeCapture:  # a session waiting out Google's quota
        opening.set()
        release.wait(5)
        return FakeCapture(0, opened=False)

    runner = CameraRunner(
        camera, cfg.agent, FakeAdapter(), capture_factory=slow_open, clock=lambda: now[0]
    )
    runner.readers[StreamProfile.SUB] = reader = runner._start_reader(StreamProfile.SUB)
    try:
        assert opening.wait(5)
        now[0] += cfg.agent.stale_after_s + 1
        runner.tick()
        assert runner.hung_restarts == 0
        assert runner.readers[StreamProfile.SUB] is reader
        now[0] += cfg.agent.nest_connect_after_s
        runner.tick()
        assert runner.hung_restarts == 1
    finally:
        release.set()
        runner.readers[StreamProfile.SUB].abandon()
        reader.join(2)


def test_runner_keeps_the_short_limit_for_an_rtsp_session(tmp_path: Path) -> None:
    # A Dahua open takes seconds; a session with no first frame after
    # stale_after_s is a wedge and must not wait out the Nest allowance.
    cfg = _config(tmp_path, main_stream=StreamPolicy.ON_DEMAND)
    now = [1000.0]
    factory = FakeCaptureFactory([FakeCapture(0, hang_after=True)])
    runner = CameraRunner(
        cfg.cameras[0], cfg.agent, FakeAdapter(), capture_factory=factory, clock=lambda: now[0]
    )
    runner.readers[StreamProfile.SUB] = reader = runner._start_reader(StreamProfile.SUB)
    _wait_for(lambda: reader.stats().connected)
    now[0] += cfg.agent.stale_after_s + 1
    runner.tick()
    assert runner.hung_restarts == 1
    assert runner.readers[StreamProfile.SUB] is not reader
    for capture in factory.captures:
        capture.release()
    runner.readers[StreamProfile.SUB].abandon()
    reader.join(2)


def test_runner_skips_stale_thumbnail(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _config(tmp_path, main_stream=StreamPolicy.ON_DEMAND)
    now = [0.0]
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True)])
    runner = CameraRunner(
        cfg.cameras[0], cfg.agent, FakeAdapter(), capture_factory=factory, clock=lambda: now[0]
    )
    reader = runner._start_reader(StreamProfile.SUB)
    _wait_for(lambda: reader.stats().frames == 1)
    now[0] += 100
    with caplog.at_level(logging.WARNING):
        runner._write_thumbnail()
    assert runner.thumbnail.written == 0
    assert any("stale" in r.message for r in caplog.records)
    factory.captures[0].release()
    reader.stop()


def test_agent_lifecycle_and_metrics(tmp_path: Path) -> None:
    cfg = _config(tmp_path, main_stream=StreamPolicy.ON_DEMAND)
    factory = FakeCaptureFactory([FakeCapture(2, hang_after=True)])
    agent = Agent(
        cfg, adapter_factory=lambda c: FakeAdapter(c.id), capture_factory=factory, senders=[]
    )
    agent.start()
    try:
        assert agent.metrics is not None
        _wait_for(lambda: agent.runners[0].thumbnail.written >= 1)
        text = render(agent.samples())
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()
        agent.stop()  # idempotent
    assert 'lechuza_frames_decoded_total{camera="front",stream="sub"} 2' in text
    assert 'lechuza_thumbnails_written_total{camera="front"}' in text
    assert "lechuza_agent_uptime_seconds" in text
    assert "secret" not in text


def test_build_adapter_dahua_needs_env(monkeypatch: pytest.MonkeyPatch, dahua_env: None) -> None:
    cam = DahuaCameraConfig(id="front", adapter="dahua", host="192.0.2.9", credentials_env="DAHUA")
    adapter = build_adapter(cam)
    assert adapter.camera_id == "front"
    assert adapter.stream_url(StreamProfile.MAIN).startswith("rtsp://unit-user:")


def test_thumbnails_only_while_vehicle_present(tmp_path: Path) -> None:
    from edge.alpr import AlprWorker, PlateEventStore  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    cfg = _config(tmp_path, thumbnails="on_detection", main_stream=StreamPolicy.ON_DEMAND)
    now = [100.0]
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True)])
    runner = CameraRunner(
        cfg.cameras[0], cfg.agent, FakeAdapter(), capture_factory=factory, clock=lambda: now[0]
    )
    # Attach a worker without starting it; the runner only reads last_vehicle_at.
    runner.alpr = AlprWorker(
        "front", cfg.cameras[0].alpr, lambda: None, PlateEventStore(tmp_path / "alpr", "front")
    )
    reader = runner._start_reader(StreamProfile.SUB)
    _wait_for(lambda: reader.stats().frames == 1)
    runner.tick()
    assert runner.thumbnail.written == 0  # no vehicle yet
    runner.alpr.last_vehicle_at = now[0]
    runner.tick()
    assert runner.thumbnail.written == 1
    now[0] += 0.1
    runner.tick()
    assert runner.thumbnail.written == 1  # interval not elapsed
    now[0] += 0.2
    runner.tick()
    assert runner.thumbnail.written == 2  # still within presence window
    # Past the presence window, short of stale_after_s: a tick later than that
    # replaces the reader, and the replacement would outlive this test.
    now[0] += 3.0
    runner.tick()
    assert runner.thumbnail.written == 2  # vehicle gone
    assert runner.readers[StreamProfile.SUB] is reader
    factory.captures[0].release()
    reader.stop()


def test_thumbnails_off(tmp_path: Path) -> None:
    cfg = _config(tmp_path, thumbnails="off", main_stream=StreamPolicy.ON_DEMAND)
    runner = CameraRunner(
        cfg.cameras[0], cfg.agent, FakeAdapter(), capture_factory=FakeCaptureFactory([])
    )
    assert not runner._thumbnail_due(1000.0)


def test_thumbnail_triggers_on_person_from_detector(tmp_path: Path) -> None:
    from edge.detect import DetectionWorker  # noqa: PLC0415  # pylint: disable=import-outside-toplevel
    from vision.objects import RawObject  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    cfg = _config(tmp_path, thumbnails="on_detection", main_stream=StreamPolicy.ON_DEMAND)
    now = [100.0]
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True)])
    runner = CameraRunner(
        cfg.cameras[0], cfg.agent, FakeAdapter(), capture_factory=factory, clock=lambda: now[0]
    )

    class PersonBackend:
        def predict(self, frame: object) -> list[RawObject]:  # pylint: disable=unused-argument
            return [RawObject("person", 0.9, 10, 10, 50, 120)]

    runner.detector = DetectionWorker(
        "front",
        cfg.cameras[0].detection,
        cfg.cameras[0].zones,
        lambda: None,
        backend_factory=lambda _c: PersonBackend(),
        clock=lambda: now[0],
    )
    assert runner.detector._load()  # pylint: disable=protected-access
    reader = runner._start_reader(StreamProfile.SUB)
    _wait_for(lambda: reader.stats().frames == 1)
    runner.tick()
    assert runner.thumbnail.written == 0
    latest = reader.latest()
    assert latest is not None
    runner.detector.process(latest)
    runner.tick()
    assert runner.thumbnail.written == 1
    factory.captures[0].release()
    reader.stop()


def test_thumbnail_triggers_respect_configured_categories(tmp_path: Path) -> None:
    cfg = _config(tmp_path, thumbnails="on_detection", main_stream=StreamPolicy.ON_DEMAND)
    cfg.agent.thumbnail_triggers = ["person"]
    runner = CameraRunner(
        cfg.cameras[0], cfg.agent, FakeAdapter(), capture_factory=FakeCaptureFactory([])
    )
    from edge.alpr import AlprWorker, PlateEventStore  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    runner.alpr = AlprWorker(
        "front", cfg.cameras[0].alpr, lambda: None, PlateEventStore(tmp_path / "alpr", "front")
    )
    runner.alpr.last_vehicle_at = 1000.0
    assert not runner._something_present(1000.0)  # pylint: disable=protected-access


def test_the_agent_sends_the_face_hot_list_hits_the_api_hands_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    cfg = _config(tmp_path)
    cfg.api = ApiConfig(url="http://api.test", public_url="https://lechuza.test/")

    class Kept:
        """A channel that keeps what it is given."""

        name = "kept"

        def __init__(self) -> None:
            self.alerts: list[Notification] = []

        def send(self, alert: Notification) -> None:
            self.alerts.append(alert)

    kept = Kept()
    agent = Agent(cfg, adapter_factory=lambda c: FakeAdapter(c.id), senders=[kept])
    hit: dict[str, object] = {
        "event_id": "e9",
        "hotlist": "zeta",
        "person": "Pat Roe",
        "camera_id": "front",
        "seen_at": "2026-12-28T15:00:00+00:00",
    }
    # The uplink asks the API after each heartbeat and gives what it gets to the agent.
    assert agent.uplink is not None
    handed = agent.uplink._on_face_hits  # pylint: disable=protected-access
    assert handed is not None
    assert handed([hit]) == ["e9"]
    assert agent.queue_face_hits([hit]) == ["e9"]  # offered again: handled, not sent twice
    agent.alerts.start()
    agent.alerts.stop()  # delivers what is queued
    assert len(kept.alerts) == 1
    alert = kept.alerts[0]
    assert isinstance(alert, FaceAlert)
    assert alert.summary().startswith("Face hot list 'zeta': Pat Roe seen at front on")
    assert alert.url == "https://lechuza.test/event/e9"
