"""Tests for the edge side of the camera registry: parsing and reconciling."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from edge.adapters.base import MissingCredentialsError
from edge.agent import REGISTRY_FILE, Agent, CameraRunner, build_uplink
from edge.api_client import EventSpool
from edge.config import (
    AgentConfig,
    ApiConfig,
    CameraConfig,
    DahuaCameraConfig,
    EdgeConfig,
    LocationConfig,
    WatchdogConfig,
    camera_from_registry,
)
from edge.turns import RANK
from tests.unit.fakes import FakeAdapter, FakeCapture, FakeCaptureFactory


def test_camera_from_registry_validates_like_the_config_file() -> None:
    cam = camera_from_registry(
        {
            "id": "side-alley",
            "name": "Side alley",
            "adapter": "dahua",
            "host": "192.168.86.60",
            "rtsp_port": 554,
            "http_port": 80,
            "channel": 1,
            "credentials_env": "SIDE",
            "location": {"description": "alley", "lat": None, "lon": None},
            "retention_days": 14,
            "main_stream": "always",
            "analytics": {"alpr": True, "face": False},
        }
    )
    assert isinstance(cam, DahuaCameraConfig)
    assert cam.credentials_env == "SIDE"
    assert cam.analytics.alpr is True
    with pytest.raises(ValueError, match="environment variables"):
        camera_from_registry({"id": "x", "adapter": "dahua", "host": "h", "password": "p"})
    generic = camera_from_registry(
        {"id": "g", "adapter": "generic", "sub_url_env": "G_SUB", "main_url_env": None}
    )
    assert generic.adapter == "generic"


SIDE: dict[str, object] = {
    "id": "side",
    "enabled": True,
    "source": "ui",
    "config": {
        "id": "side",
        "adapter": "dahua",
        "host": "192.0.2.5",
        "credentials_env": "SIDE",
        "main_stream": "on_demand",
        "detection": {"enabled": False},
        "analytics": {"face": False},
    },
}
"""A camera onboarded in the UI, as the registry lists it."""


def _agent(tmp_path: Path, factory: FakeCaptureFactory, api: ApiConfig | None = None) -> Agent:
    cfg = EdgeConfig(
        api=api,
        agent=AgentConfig(data_dir=tmp_path, metrics_port=0, thumbnails="off"),
        cameras=[
            DahuaCameraConfig(
                id="front",
                adapter="dahua",
                host="h",
                main_stream="on_demand",
                detection={"enabled": False},
                analytics={"face": False},
            )  # type: ignore[arg-type]
        ],
    )
    return Agent(
        cfg, adapter_factory=lambda c: FakeAdapter(c.id), capture_factory=factory, senders=[]
    )


def test_registry_disables_enables_and_onboards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(6)])
    agent = _agent(tmp_path, factory)
    agent.start()
    try:
        assert [r.config.id for r in agent.runners] == ["front"]
        agent.apply_registry([{"id": "front", "enabled": False, "source": "edge", "config": {}}])
        assert not agent.runners
        agent.apply_registry([{"id": "front", "enabled": True, "source": "edge", "config": {}}])
        assert [r.config.id for r in agent.runners] == ["front"]
        assert agent.runners[0].is_alive()
        agent.apply_registry(
            [{"id": "front", "enabled": True, "source": "edge", "config": {}}, SIDE]
        )
        assert sorted(r.config.id for r in agent.runners) == ["front", "side"]
        # Unknown cameras not onboarded in the UI are ignored.
        agent.apply_registry(
            [SIDE, {"id": "ghost", "enabled": True, "source": "edge", "config": {}}]
        )
        assert sorted(r.config.id for r in agent.runners) == ["front", "side"]
        # A bad registry entry is reported and skipped.
        agent.apply_registry(
            [
                SIDE,
                {
                    "id": "bad",
                    "enabled": True,
                    "source": "ui",
                    "config": {"id": "bad", "adapter": "dahua", "host": "h", "password": "x"},
                },
            ]
        )
        assert sorted(r.config.id for r in agent.runners) == ["front", "side"]
        from edge.metrics import render  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        agent.apply_registry([{**SIDE, "enabled": False}])
        text = render(agent.samples())
        assert 'lechuza_camera_enabled{camera="side"} 0.0' in text
        assert 'lechuza_camera_enabled{camera="front"} 1.0' in text
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def stop_uplink(agent: Agent) -> None:
    """Stop a started agent's own uplink, so only the test tells the agent about its registry.

    For an agent whose API does not answer. With heartbeats an hour apart, the uplink's
    first failed heartbeat already means the registry will be too old by the next, so it
    calls ``registry_lost(False)`` from its own thread. That can land after the test has
    applied a registry, and then stops cameras the test expects: shared ones, or any
    camera when the call began before the first registry was applied. On a worker that
    runs for real, only the uplink reads and loses the registry, one after the other.
    """
    uplink = agent.uplink
    assert uplink is not None
    uplink.stop()
    assert not uplink.is_alive()


def test_heartbeat_reports_ui_cameras_while_they_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(4)])
    # Nothing listens on port 9, and the uplink is stopped below: the registry
    # is applied by the test alone.
    api = ApiConfig(url="http://127.0.0.1:9", heartbeat_s=3600)
    agent = _agent(tmp_path, factory, api)
    assert agent.uplink is not None
    heartbeat = agent.uplink._cameras  # pylint: disable=protected-access

    def reported() -> list[object]:
        # What the agent's own uplink would send now, so the wiring is tested too.
        ids = [p["id"] for p in heartbeat()]
        assert ids == [c.id for c in agent.reported_cameras()]
        return ids

    agent.start()
    side = {
        "id": "side",
        "enabled": True,
        "source": "ui",
        "config": {
            "id": "side",
            "adapter": "dahua",
            "host": "192.0.2.5",
            "credentials_env": "SIDE",
            "main_stream": "on_demand",
            "detection": {"enabled": False},
            "analytics": {"face": False},
        },
    }
    try:
        stop_uplink(agent)
        assert reported() == ["front"]
        agent.apply_registry([side])
        assert reported() == ["front", "side"]
        # Switched off in the UI: no longer reported, so the API stops counting it.
        agent.apply_registry([{**side, "enabled": False}])
        assert reported() == ["front"]
        # A config-file camera is still reported while off; its heartbeat keeps its row.
        agent.apply_registry([{"id": "front", "enabled": False, "source": "edge", "config": {}}])
        assert reported() == ["front"]
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_build_uplink_reads_the_cameras_at_each_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    built: dict[str, Callable[[], list[dict[str, object]]]] = {}

    def fake_uplink(*args: object, **_: object) -> object:
        built["cameras"] = args[3]  # type: ignore[assignment]
        return object()

    monkeypatch.setattr("edge.agent.Uplink", fake_uplink)
    front = DahuaCameraConfig(id="front", adapter="dahua", host="h")
    side = DahuaCameraConfig(id="side", adapter="dahua", host="h2")
    cameras = [front]
    build_uplink(ApiConfig(), EventSpool(Path("a"), Path("f")), "edge", lambda: cameras)
    assert [p["id"] for p in built["cameras"]()] == ["front"]
    cameras.append(side)
    assert [p["id"] for p in built["cameras"]()] == ["front", "side"]
    # A plain list is still accepted, as the backfill command passes one.
    build_uplink(ApiConfig(), EventSpool(Path("a"), Path("f")), "edge", [front])
    assert [p["id"] for p in built["cameras"]()] == ["front"]


def _side_config(**changes: object) -> dict[str, object]:
    return {**SIDE, "config": {**SIDE["config"], **changes}}  # type: ignore[dict-item]


def test_registry_edits_restart_a_ui_camera_with_its_new_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(8)])
    agent = _agent(tmp_path, factory)
    agent.start()
    try:
        agent.apply_registry([SIDE])
        first = next(r for r in agent.runners if r.config.id == "side")
        # The same settings again leave the running camera alone.
        agent.apply_registry([SIDE])
        assert next(r for r in agent.runners if r.config.id == "side") is first
        agent.apply_registry([_side_config(host="192.0.2.9", retention_days=7)])
        second = next(r for r in agent.runners if r.config.id == "side")
        assert second is not first
        assert not first.is_alive()
        assert second.is_alive()
        assert (second.config.host, second.config.retention_days) == ("192.0.2.9", 7)  # type: ignore[union-attr]
        # A bad edit is refused and the camera keeps running on its last good settings.
        agent.apply_registry([_side_config(password="x")])
        assert next(r for r in agent.runners if r.config.id == "side") is second
        # An edit made while the camera is off is taken when it is switched back on.
        agent.apply_registry([{**_side_config(host="192.0.2.10"), "enabled": False}])
        assert [r.config.id for r in agent.runners] == ["front"]
        agent.apply_registry([_side_config(host="192.0.2.10")])
        third = next(r for r in agent.runners if r.config.id == "side")
        assert third.config.host == "192.0.2.10"  # type: ignore[union-attr]
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_a_renamed_ui_camera_keeps_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(4)])
    agent = _agent(tmp_path, factory)
    agent.start()
    try:
        agent.apply_registry([SIDE])
        first = next(r for r in agent.runners if r.config.id == "side")
        renamed = _side_config(
            name="Side alley", location={"description": "alley", "lat": 29.95, "lon": -90.07}
        )
        agent.apply_registry([renamed])
        runner = next(r for r in agent.runners if r.config.id == "side")
        assert runner is first
        assert runner.is_alive()
        assert runner.config.name == "Side alley"
        assert runner.config.location.description == "alley"
        assert next(c for c in agent.reported_cameras() if c.id == "side").name == "Side alley"
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_an_edit_that_cannot_start_keeps_the_camera_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(4)])

    def adapter(camera: CameraConfig) -> FakeAdapter:
        if getattr(camera, "credentials_env", "") == "NOWHERE":
            msg = "NOWHERE_USER is not set"
            raise MissingCredentialsError(msg)
        return FakeAdapter(camera.id)

    cfg = _agent(tmp_path, factory).config
    agent = Agent(cfg, adapter_factory=adapter, capture_factory=factory, senders=[])
    agent.start()
    try:
        agent.apply_registry([SIDE])
        first = next(r for r in agent.runners if r.config.id == "side")
        # Valid settings, but this host has no credentials for them.
        agent.apply_registry([_side_config(credentials_env="NOWHERE")])
        assert next(r for r in agent.runners if r.config.id == "side") is first
        assert first.is_alive()
        assert first.config.credentials_env == "SIDE"  # type: ignore[union-attr]
        # Once the edit is fixed, it is taken at the next poll.
        agent.apply_registry([_side_config(host="192.0.2.9")])
        second = next(r for r in agent.runners if r.config.id == "side")
        assert second is not first
        assert not first.is_alive()
        assert second.config.host == "192.0.2.9"  # type: ignore[union-attr]
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_a_ui_camera_moved_to_another_agent_stops_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(4)])
    agent = _agent(tmp_path, factory)
    agent.start()
    try:
        agent.apply_registry([SIDE])
        side = next(r for r in agent.runners if r.config.id == "side")
        # The registry lists only this agent's cameras; a config-file camera is kept
        # even when it is not listed, since its heartbeat creates its row.
        agent.apply_registry([])
        assert [r.config.id for r in agent.runners] == ["front"]
        assert not side.is_alive()
        assert [c.id for c in agent.reported_cameras()] == ["front"]
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_an_edge_with_an_api_needs_no_cameras_in_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    with pytest.raises(ValueError, match="set api"):
        EdgeConfig(api=None, cameras=[])
    cfg = EdgeConfig(
        api=ApiConfig(url="http://127.0.0.1:9", heartbeat_s=3600),
        agent=AgentConfig(data_dir=tmp_path, metrics_port=0, thumbnails="off"),
    )
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(2)])
    agent = Agent(
        cfg, adapter_factory=lambda c: FakeAdapter(c.id), capture_factory=factory, senders=[]
    )
    agent.start()
    try:
        stop_uplink(agent)
        assert not agent.runners
        agent.apply_registry([SIDE])
        assert [r.config.id for r in agent.runners] == ["side"]
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_a_rename_reaches_the_workers_that_send_alerts(tmp_path: Path) -> None:
    # The plate, police and personnel workers hold their own copy of the name and
    # location for alerts; a rename that set only the runner's left alerts on the old ones.
    camera = camera_from_registry(
        {
            "id": "side",
            "name": "Side",
            "adapter": "dahua",
            "host": "192.0.2.5",
            "location": {"description": "yard"},
            "analytics": {"alpr": True, "face": False},
        }
    )
    runner = CameraRunner(
        camera,
        AgentConfig(data_dir=tmp_path),
        FakeAdapter("side"),
        capture_factory=FakeCaptureFactory([]),
    )
    workers = (runner.alpr, runner.police, runner.personnel)
    assert all(w is not None and (w.camera_name, w.location) == ("Side", "yard") for w in workers)
    runner.relabel(
        camera.model_copy(
            update={"name": "Side alley", "location": LocationConfig(description="alley")}
        )
    )
    assert runner.config.name == "Side alley"
    assert all(
        w is not None and (w.camera_name, w.location) == ("Side alley", "alley") for w in workers
    )


def test_an_edited_camera_does_not_start_beside_a_runner_still_stopping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(6)])
    agent = _agent(tmp_path, factory)
    agent.start()
    release = threading.Event()
    straggler = threading.Thread(target=release.wait, daemon=True)
    straggler.start()
    try:
        agent.apply_registry([SIDE])
        first = next(r for r in agent.runners if r.config.id == "side")
        # One of its workers is still writing its last event when the wait runs out.
        first.workers = lambda: [straggler]  # type: ignore[method-assign]
        edited = _side_config(host="192.0.2.9")
        agent.apply_registry([edited])
        assert [r.config.id for r in agent.runners] == ["front"]
        agent.apply_registry([edited])
        assert [r.config.id for r in agent.runners] == ["front"]
        release.set()
        straggler.join(5)
        # Once the old one has ended, the camera starts with the edited settings.
        agent.apply_registry([edited])
        second = next(r for r in agent.runners if r.config.id == "side")
        assert second is not first
        assert second.is_alive()
        assert second.config.host == "192.0.2.9"  # type: ignore[union-attr]
    finally:
        release.set()
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_a_standing_refusal_is_an_error_once_and_a_warning_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The watchdog restarts the agent on a burst of errors, and the registry offers
    # the same refused row again at every poll.
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(4)])

    def adapter(camera: CameraConfig) -> FakeAdapter:
        if getattr(camera, "credentials_env", "") == "NOWHERE":
            msg = "NOWHERE_USER is not set"
            raise MissingCredentialsError(msg)
        return FakeAdapter(camera.id)

    cfg = _agent(tmp_path, factory).config
    agent = Agent(cfg, adapter_factory=adapter, capture_factory=factory, senders=[])
    agent.start()

    def errors() -> int:
        return sum(r.levelno >= logging.ERROR for r in caplog.records)

    def warnings() -> int:
        return sum(
            r.levelno == logging.WARNING and "same settings" in r.getMessage()
            for r in caplog.records
        )

    try:
        agent.apply_registry([SIDE])
        first = next(r for r in agent.runners if r.config.id == "side")
        with caplog.at_level(logging.WARNING, logger="edge.agent"):
            # An edit that fails validation.
            for _ in range(4):
                agent.apply_registry([_side_config(password="x")])
            assert (errors(), warnings()) == (1, 3)
            # A different bad edit is news; so is one that validates but cannot start.
            agent.apply_registry([_side_config(password="y")])
            assert errors() == 2
            for _ in range(4):
                agent.apply_registry([_side_config(credentials_env="NOWHERE")])
            assert (errors(), warnings()) == (3, 6)
            # A new camera that cannot start here is reported the same way.
            nokey = {
                "id": "nokey",
                "enabled": True,
                "source": "ui",
                "config": {**SIDE["config"], "id": "nokey", "credentials_env": "NOWHERE"},  # type: ignore[dict-item]
            }
            for _ in range(4):
                agent.apply_registry([SIDE, nokey])
            assert (errors(), warnings()) == (4, 9)
        assert next(r for r in agent.runners if r.config.id == "side") is first
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def _ui_only(tmp_path: Path, **agent_settings: object) -> EdgeConfig:
    """An edge with an API it cannot reach and no cameras in its file."""
    return EdgeConfig(
        api=ApiConfig(url="http://127.0.0.1:9", heartbeat_s=3600),
        agent=AgentConfig(data_dir=tmp_path, metrics_port=0, thumbnails="off", **agent_settings),  # type: ignore[arg-type]
    )


def test_an_edge_restarted_without_the_api_runs_the_cameras_it_last_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(6)])

    def started() -> Agent:
        agent = Agent(
            _ui_only(tmp_path),
            adapter_factory=lambda c: FakeAdapter(c.id),
            capture_factory=factory,
            senders=[],
        )
        agent.start()
        return agent

    agent = started()
    try:
        assert not agent.runners
        agent.apply_registry([SIDE])
        assert json.loads((tmp_path / REGISTRY_FILE).read_text()) == {"cameras": [SIDE]}
        agent.stop()
        # The API is still out of reach; the cameras come from the saved registry.
        agent = started()
        assert [r.config.id for r in agent.runners] == ["side"]
        assert agent.runners[0].is_alive()
        # A camera that was disabled stays off across the restart.
        agent.apply_registry([{**SIDE, "enabled": False}])
        agent.stop()
        agent = started()
        assert not agent.runners
        # A file that cannot be read is passed over.
        agent.stop()
        (tmp_path / REGISTRY_FILE).write_text("{not json")
        agent = started()
        assert not agent.runners
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_an_edge_with_no_cameras_and_no_registry_is_not_healthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A wrong agent key or an API out of reach left such an edge idle, with nothing
    # for the watchdog to check and a health file that said all was well.
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    watchdog = WatchdogConfig(interval_s=0.05, startup_grace_s=0)
    agent = Agent(_ui_only(tmp_path, watchdog=watchdog), senders=[])
    agent.start()
    try:
        agent.wait(5)
        assert agent.failure is not None
        assert "no camera registry has been read" in agent.failure
    finally:
        agent.stop()
    # Once a registry has been read, an edge with nothing assigned to it is healthy.
    (tmp_path / REGISTRY_FILE).write_text(json.dumps({"cameras": []}))
    agent = Agent(_ui_only(tmp_path, watchdog=watchdog), senders=[])
    agent.start()
    try:
        agent.wait(0.5)
        assert agent.failure is None
    finally:
        agent.stop()


def _front(enabled: bool = True, **config: object) -> dict[str, object]:
    """The config-file camera as the registry lists it, with whatever was set on its page."""
    return {
        "id": "front",
        "enabled": enabled,
        "source": "edge",
        "config": {"id": "front", **config},
    }


def test_a_config_file_camera_takes_the_priority_the_registry_names(tmp_path: Path) -> None:
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(6)])
    agent = _agent(tmp_path, factory)
    agent.start()

    def priority() -> str:
        return next(cam.priority for cam, _source, _running in agent.known_cameras())

    try:
        runner = agent.runners[0]
        assert priority() == "medium"
        agent.apply_registry([_front(priority="very_high")])
        # The same runner, still alive: only its place in the queue changed.
        assert agent.runners == [runner]
        assert runner.is_alive()
        assert runner.config.priority == "very_high"
        assert priority() == "very_high"
        assert runner.turns._rank == RANK["very_high"]  # pylint: disable=protected-access
        # Nothing else of the row is taken: the file decides the rest.
        agent.apply_registry([_front(priority="low", host="elsewhere", name="Renamed")])
        assert runner.config.priority == "low"
        assert runner.config.name == ""
        assert isinstance(runner.config, DahuaCameraConfig)
        assert runner.config.host == "h"
        # A priority this agent does not know, or none, is the file's again.
        agent.apply_registry([_front(priority="urgent")])
        assert priority() == "medium"
        agent.apply_registry([_front(priority="high")])
        agent.apply_registry([_front()])
        assert priority() == "medium"
        assert agent.runners == [runner]
        # A camera that is off takes it too, and starts with it.
        agent.apply_registry([_front(enabled=False, priority="high")])
        assert not agent.runners
        assert priority() == "high"
        agent.apply_registry([_front(priority="high")])
        assert agent.runners[0].config.priority == "high"
        assert agent.runners[0].turns._rank == RANK["high"]  # pylint: disable=protected-access
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_a_restarted_edge_keeps_the_priority_it_last_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(6)])
    api = ApiConfig(url="http://api.test", heartbeat_s=3600)
    agent = _agent(tmp_path, factory, api)
    agent.start()
    try:
        agent.apply_registry([_front(priority="very_low")])
        agent.stop()
        # The API is out of reach; the priority comes from the saved registry.
        agent = _agent(tmp_path, factory, api)
        agent.start()
        assert agent.runners[0].config.priority == "very_low"
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()
