"""Tests for the edge side of the camera registry: parsing and reconciling."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from edge.agent import Agent, build_uplink
from edge.api_client import EventSpool
from edge.config import (
    AgentConfig,
    ApiConfig,
    DahuaCameraConfig,
    EdgeConfig,
    camera_from_registry,
)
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
            [
                {"id": "front", "enabled": True, "source": "edge", "config": {}},
                {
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
                },
            ]
        )
        assert sorted(r.config.id for r in agent.runners) == ["front", "side"]
        # Unknown cameras not onboarded in the UI are ignored.
        agent.apply_registry([{"id": "ghost", "enabled": True, "source": "edge", "config": {}}])
        assert sorted(r.config.id for r in agent.runners) == ["front", "side"]
        # A bad registry entry is reported and skipped.
        agent.apply_registry(
            [
                {
                    "id": "bad",
                    "enabled": True,
                    "source": "ui",
                    "config": {"id": "bad", "adapter": "dahua", "host": "h", "password": "x"},
                }
            ]
        )
        assert sorted(r.config.id for r in agent.runners) == ["front", "side"]
        from edge.metrics import render  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        agent.apply_registry([{"id": "side", "enabled": False, "source": "ui", "config": {}}])
        text = render(agent.samples())
        assert 'lechuza_camera_enabled{camera="side"} 0.0' in text
        assert 'lechuza_camera_enabled{camera="front"} 1.0' in text
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


def test_heartbeat_reports_ui_cameras_while_they_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIDE_USER", "u")
    monkeypatch.setenv("SIDE_PASS", "p")
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(4)])
    # Nothing listens on port 9: the uplink's one heartbeat fails and the
    # registry is applied by the test alone.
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
