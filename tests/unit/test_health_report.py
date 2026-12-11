"""Tests for the health report each heartbeat carries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from api.routes.agent import read_health
from api.schemas import AgentHealthIn
from edge.config import AgentConfig, CameraConfig, EdgeConfig, SlackAlertConfig
from edge.health_report import MAX_PROBLEMS, MAX_TEXT, HealthReporter, camera_health, config
from edge.metrics import Sample


def _camera(**extra: object) -> CameraConfig:
    raw = {
        "id": "front",
        "adapter": "dahua",
        "host": "192.0.2.10",
        "credentials_env": "SECRET_CAM_CREDS",
        "analytics": {"alpr": True, "face": False, "police": True},
        **extra,
    }
    camera: CameraConfig = TypeAdapter(CameraConfig).validate_python(raw)
    return camera


def _edge(tmp_path: Path) -> EdgeConfig:
    return EdgeConfig(
        agent=AgentConfig(name="t", data_dir=tmp_path),
        alerts=[SlackAlertConfig(type="slack", url_env="SECRET_SLACK_VAR")],
        cameras=[_camera()],
    )


SAMPLES = [
    Sample("lechuza_agent_uptime_seconds", 50.0),
    Sample("lechuza_uplink_pending_events", 3),
    Sample("lechuza_uplink_sent_total", 10, "counter"),
    Sample("lechuza_uplink_failed_total", 2, "counter"),
    Sample("lechuza_alerts_delivered_total", 4, "counter"),
    Sample("lechuza_errors_logged_recent", 1),
    Sample("lechuza_decode_fps", 12.46, labels={"camera": "front", "stream": "main"}),
    Sample("lechuza_stream_connected", 1.0, labels={"camera": "front", "stream": "main"}),
    Sample("lechuza_last_frame_age_seconds", 0.04, labels={"camera": "front", "stream": "main"}),
    Sample("lechuza_rtsp_reconnects_total", 2, labels={"camera": "front", "stream": "main"}),
    Sample("lechuza_stream_connected", 0.0, labels={"camera": "front", "stream": "sub"}),
    Sample("lechuza_last_frame_age_seconds", -1.0, labels={"camera": "front", "stream": "sub"}),
    Sample("lechuza_stream_silent_seconds", 9.0, labels={"camera": "front", "stream": "sub"}),
    Sample("lechuza_reader_hung_restarts_total", 1, labels={"camera": "front"}),
    Sample("lechuza_detector_ready", 1.0, labels={"camera": "front"}),
    Sample("lechuza_detection_inference_ms", 21.34, labels={"camera": "front"}),
    Sample("lechuza_detection_frames_analysed_total", 99, labels={"camera": "front"}),
    Sample("lechuza_detections_total", 5, labels={"camera": "front", "category": "vehicle"}),
    Sample("lechuza_alpr_ready", -1.0, labels={"camera": "front"}),
    Sample("lechuza_alpr_events_total", 7, labels={"camera": "front"}),
    Sample("lechuza_alpr_reads_total", 70, labels={"camera": "front"}),
    Sample("lechuza_camera_enabled", 1.0, labels={"camera": "front"}),
    Sample("lechuza_camera_enabled", 0.0, labels={"camera": "side"}),
]


def test_cameras_fold_each_cameras_streams_and_analysis() -> None:
    front, side = camera_health(SAMPLES)
    assert front == {
        "id": "front",
        "enabled": True,
        "hung_restarts": 1,
        "streams": [
            {
                "stream": "main",
                "fps": 12.46,
                "connected": True,
                "last_frame_age_s": 0.0,
                "reconnects": 2,
            },
            {"stream": "sub", "connected": False, "last_frame_age_s": None},
        ],
        "analysis": [
            {"kind": "alpr", "ready": -1, "events": 7},
            {"kind": "detection", "ready": 1, "inference_ms": 21.3, "frames_analysed": 99},
        ],
    }
    assert side == {"id": "side", "enabled": False, "hung_restarts": 0}


def test_config_says_what_runs_and_nothing_secret(tmp_path: Path) -> None:
    edge = _edge(tmp_path)
    summary = config(edge, [(edge.cameras[0], "file", True)])
    text = json.dumps(summary)
    for secret in ("192.0.2.10", "SECRET_CAM_CREDS", "SECRET_SLACK_VAR"):
        assert secret not in text
    assert summary["alerts"] == ["slack"]
    (camera,) = summary["cameras"]  # type: ignore[misc]
    assert camera["analytics"] == ["alpr", "police"]
    assert camera["source"] == "file"
    assert camera["running"] is True
    # A change anywhere in a camera's config shows in its fingerprint.
    moved = config(edge, [(_camera(host="192.0.2.11"), "file", True)])
    assert moved["cameras"][0]["fingerprint"] != camera["fingerprint"]  # type: ignore[index]


def test_the_report_is_what_the_api_reads(tmp_path: Path) -> None:
    edge = _edge(tmp_path)
    ticks = iter([0.0, 10.0])
    used = iter([1.0, 6.0])
    reporter = HealthReporter(
        edge,
        samples=lambda: SAMPLES,
        problems=lambda: ["x" * 1000] * (MAX_PROBLEMS + 5),
        cameras=lambda: [(edge.cameras[0], "file", True)],
        started_at=0.0,
        clock=lambda: next(ticks),
        cpu=lambda: next(used),
    )
    assert reporter.build()["host"]["process_cpu_percent"] is None  # type: ignore[index]
    report = reporter.build()
    assert report["host"]["process_cpu_percent"] == 50.0  # type: ignore[index]
    assert report["status"] == "failing"
    problems = report["problems"]
    assert isinstance(problems, list)
    assert len(problems) == MAX_PROBLEMS
    assert all(len(p) <= MAX_TEXT for p in problems)
    assert report["uplink"] == {"pending": 3, "sent": 10, "failed": 2}
    # The API takes every field the edge sends.
    read = read_health(json.loads(json.dumps(report)))
    assert isinstance(read, AgentHealthIn)
    assert read.cameras[0].streams[0].fps == 12.46
    assert read.config is not None
    assert read.config.cameras[0].id == "front"
    assert read.config.cameras[0].detectors["alpr"].on
    assert read.host.disk_free_gb is not None


def test_no_watchdog_is_unknown_and_a_failing_report_is_none(tmp_path: Path) -> None:
    edge = _edge(tmp_path)
    reporter = HealthReporter(
        edge, samples=list, problems=lambda: None, cameras=list, started_at=0.0
    )
    assert reporter.report()["status"] == "unknown"  # type: ignore[index]

    def broken() -> list[Sample]:
        raise RuntimeError("boom")

    reporter = HealthReporter(
        edge, samples=broken, problems=lambda: [], cameras=list, started_at=0.0
    )
    assert reporter.report() is None


@pytest.mark.parametrize(
    "raw",
    [
        {"status": "on fire"},
        {"cameras": "front"},
        {"config": {"blob": "x" * 70_000}},
        {"config": {"alerts": 5}},
    ],
)
def test_the_api_drops_a_report_it_cannot_read(raw: dict[str, object]) -> None:
    assert read_health(raw) is None


def test_the_api_ignores_fields_it_does_not_know() -> None:
    read = read_health({"status": "ok", "gpu": {"temp": 50}, "host": {"fans": 2, "cpus": 4}})
    assert read is not None
    assert read.host.cpus == 4
