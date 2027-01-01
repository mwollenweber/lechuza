"""The camera runner wires a police worker only when the analytics flag is on."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from edge.agent import Agent, CameraRunner, camera_payload, event_roots
from edge.alerts import AlertDispatcher, PoliceAlert
from edge.config import (
    AgentConfig,
    ApiConfig,
    DahuaCameraConfig,
    EdgeConfig,
    PersonnelConfig,
    PoliceConfig,
)
from edge.metrics import Sample
from edge.police import AlertCooldown
from tests.unit.fakes import FakeAdapter


class _Reader:
    def __init__(self) -> None:
        self.model_versions = {"text_reader": "fake"}

    def read(self, image: object) -> list[object]:  # pylint: disable=unused-argument
        return []


def _config(
    tmp_path: Path,
    *,
    police: bool,
    alert: bool = False,
    api: ApiConfig | None = None,
    personnel: PersonnelConfig | None = None,
) -> EdgeConfig:
    return EdgeConfig(
        api=api,
        agent=AgentConfig(data_dir=tmp_path, metrics_port=0),
        cameras=[
            DahuaCameraConfig(
                id="front",
                name="Front gate",
                adapter="dahua",
                host="h",
                location={"description": "Eleonore St"},  # type: ignore[arg-type]
                analytics={"alpr": False, "face": False, "police": police},  # type: ignore[arg-type]
                police=PoliceConfig(alert=alert, personnel=personnel or PersonnelConfig()),
            )
        ],
    )


def test_police_worker_exists_only_when_enabled(tmp_path: Path) -> None:
    built: list[PoliceConfig] = []

    def factory(config: PoliceConfig) -> _Reader:
        built.append(config)
        return _Reader()

    on = _config(tmp_path, police=True)
    runner = CameraRunner(
        on.cameras[0], on.agent, FakeAdapter("front"), text_backend_factory=factory
    )
    assert runner.police is not None
    assert runner.police in runner.workers()
    assert runner.police.store.directory == tmp_path / "police" / "front"
    assert runner.police._load()  # pylint: disable=protected-access
    assert built == [on.cameras[0].police]
    names = {s.name for s in runner.samples() if isinstance(s, Sample)}
    assert {
        "lechuza_police_events_total",
        "lechuza_police_appearance_scored_total",
        "lechuza_police_ready",
        "lechuza_police_inference_ms",
    } <= names
    assert camera_payload(on.cameras[0])["analytics_police"] is True

    off = _config(tmp_path, police=False)
    quiet = CameraRunner(off.cameras[0], off.agent, FakeAdapter("front"))
    assert quiet.police is None
    assert not any(s.name.startswith("lechuza_police") for s in quiet.samples())
    assert camera_payload(off.cameras[0])["analytics_police"] is False
    assert event_roots(tmp_path) == [tmp_path / "alpr", tmp_path / "faces", tmp_path / "police"]


def test_police_worker_gets_the_dispatcher_camera_details_and_event_link(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "test-key")
    api = ApiConfig(url="http://127.0.0.1:8001", public_url="https://lechuza.test")
    with caplog.at_level(logging.WARNING):
        agent = Agent(
            _config(tmp_path, police=True, alert=True, api=api),
            adapter_factory=lambda c: FakeAdapter(c.id),
            text_backend_factory=lambda _c: _Reader(),
            senders=[],
        )
    police = agent.runners[0].police
    assert police is not None
    assert police._alerts is agent.alerts  # pylint: disable=protected-access
    assert police.camera_name == "Front gate"
    assert police.location == "Eleonore St"
    assert police._event_url == "https://lechuza.test"  # pylint: disable=protected-access
    assert agent.runners[0].event_url == "https://lechuza.test"
    names = {s.name for s in agent.runners[0].samples() if isinstance(s, Sample)}
    assert {"lechuza_police_alerts_total", "lechuza_police_alerts_suppressed_total"} <= names
    # Alerts wanted, no channel to send them to: said when the camera's runner is built.
    assert any(
        "no alert channels" in r.getMessage() and r.camera == "front"  # type: ignore[attr-defined]
        for r in caplog.records
    )

    # Without the opt-in the worker keeps no dispatcher, and disconnected there is no link.
    caplog.clear()
    quiet = Agent(
        _config(tmp_path / "quiet", police=True),
        adapter_factory=lambda c: FakeAdapter(c.id),
        text_backend_factory=lambda _c: _Reader(),
        senders=[],
    )
    assert quiet.runners[0].police is not None
    assert quiet.runners[0].police._alerts is None  # pylint: disable=protected-access
    assert quiet.runners[0].event_url == ""
    # Personnel alerts are on by default; with no channels that is not worth a warning.
    assert not any("no alert channels" in r.getMessage() for r in caplog.records)
    # Turned on in the config file, they are expected, and the missing channels are said.
    Agent(
        _config(tmp_path / "asked", police=True, personnel=PersonnelConfig(alert=True)),
        adapter_factory=lambda c: FakeAdapter(c.id),
        text_backend_factory=lambda _c: _Reader(),
        senders=[],
    )
    assert any("no alert channels" in r.getMessage() for r in caplog.records)


def test_a_camera_rebuilt_from_the_registry_keeps_its_cooldown_and_is_checked_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = Agent(
        _config(tmp_path, police=True, alert=True),
        adapter_factory=lambda c: FakeAdapter(c.id),
        text_backend_factory=lambda _c: _Reader(),
        senders=[],
    )
    first = agent.runners[0]
    assert first.police is not None
    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING):
            agent.apply_registry([{"id": "front", "enabled": False}])
            agent.apply_registry([{"id": "front", "enabled": True}])
        second = agent.runners[0]
        assert second is not first
        assert second.police is not None
        assert second.police.cooldown is first.police.cooldown
        assert any("no alert channels" in r.getMessage() for r in caplog.records)
    finally:
        agent.stop()


class _Slow(threading.Thread):
    """A worker that takes a while to queue its last alert after being told to stop."""

    def __init__(self, done: list[str], seconds: float) -> None:
        super().__init__(daemon=True)
        self.done = done
        self.seconds = seconds

    def run(self) -> None:
        time.sleep(self.seconds)
        self.done.append("worker")


class _Runner(threading.Thread):
    """A runner that ends at once when told to, leaving its worker winding down."""

    def __init__(self, worker: threading.Thread) -> None:
        super().__init__(daemon=True)
        self.worker = worker
        self.config = SimpleNamespace(id="front")
        self.stopping = threading.Event()

    def request_stop(self) -> None:
        self.stopping.set()

    def run(self) -> None:
        self.stopping.wait(5)

    def workers(self) -> list[threading.Thread]:
        return [self.worker]


def test_stopping_waits_for_the_workers_not_only_the_runners(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The dispatcher is stopped after this returns, so the workers' last alerts must be in."""
    done: list[str] = []
    runner = _Runner(_Slow(done, 0.3))
    runner.worker.start()
    runner.start()
    Agent._stop_cameras([runner], budget_s=5)  # type: ignore[list-item]  # pylint: disable=protected-access
    assert done == ["worker"]
    assert not runner.is_alive()

    # Past the budget it gives up and says which cameras may lose their last alerts.
    stuck = _Runner(_Slow(done, 2.0))
    stuck.worker.start()
    stuck.start()
    with caplog.at_level(logging.WARNING):
        Agent._stop_cameras([stuck], budget_s=0.1)  # type: ignore[list-item]  # pylint: disable=protected-access
    assert any(
        "still stopping" in r.getMessage() and r.cameras == ["front"]  # type: ignore[attr-defined]
        for r in caplog.records
    )


def test_a_held_alert_is_sent_while_the_police_workers_get_no_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, police=True, alert=True, personnel=PersonnelConfig(alert=True))
    dispatcher = AlertDispatcher([])
    queued: list[object] = []
    monkeypatch.setattr(dispatcher, "enqueue", queued.append)
    now = [100.0]
    vehicles, people = AlertCooldown(), AlertCooldown()
    # Its workers never run, as when every turn at inference goes to another camera.
    runner = CameraRunner(
        config.cameras[0],
        config.agent,
        FakeAdapter("front"),
        text_backend_factory=lambda _c: _Reader(),
        alerts=dispatcher,
        police_cooldown=vehicles,
        personnel_cooldown=people,
        clock=lambda: now[0],
    )
    assert runner.police is not None
    assert runner.personnel is not None
    limits = {
        "car": (vehicles, runner.police.config.alert_cooldown_s),
        "person": (people, runner.personnel.settings.alert_cooldown_s),
    }
    for label, (cooldown, cooldown_s) in limits.items():
        for event_id in ("sent", "held"):
            alert = PoliceAlert(
                "front", "Front gate", "", "", event_id, 1.0, "markings", ("POLICE",), label
            )
            cooldown.offer(alert, now[0], cooldown_s)

    runner.tick()
    assert not queued  # both cooldowns are still running
    now[0] += max(cooldown_s for _, cooldown_s in limits.values())
    runner.tick()
    runner.tick()  # sent once
    assert all(isinstance(a, PoliceAlert) and a.delayed for a in queued)
    assert [(a.label, a.event_id) for a in queued if isinstance(a, PoliceAlert)] == [
        ("car", "held"),
        ("person", "held"),
    ]
