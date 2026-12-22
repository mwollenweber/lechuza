"""Tests for the edge CLI's config handling and subcommands."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from edge import cli
from edge.watchdog import HealthReport, write_health


def test_bad_config_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "edge.yaml"
    # With an API the cameras can all come from the UI; without one, none is a bad config.
    path.write_text("api: null\ncameras: []\n")
    assert cli.main(["run", "--config", str(path)]) == 2
    assert "bad config" in capsys.readouterr().err


def test_missing_file_exits_2(tmp_path: Path) -> None:
    assert cli.main(["run", "--config", str(tmp_path / "nope.yaml")]) == 2


def test_missing_credentials_exit_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DAHUA_USER", raising=False)
    monkeypatch.delenv("DAHUA_PASS", raising=False)
    path = tmp_path / "edge.yaml"
    path.write_text(
        f"agent: {{metrics_port: 0, data_dir: '{tmp_path / 'data'}'}}\napi: null\n"
        "cameras:\n  - {id: c, adapter: dahua, host: 192.0.2.1}\n"
    )
    assert cli.main(["run", "--config", str(path), "--text-logs"]) == 1


def test_backfill_without_api_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "edge.yaml"
    config.write_text(
        f"agent: {{data_dir: '{tmp_path / 'data'}'}}\napi: null\ncameras:\n"
        "  - {id: front, adapter: dahua, host: 192.0.2.1}\n"
    )
    assert cli.main(["backfill", "--config", str(config)]) == 2
    assert "no api configured" in capsys.readouterr().err


def test_purge_removes_expired_local_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    event_dir = data / "alpr" / "front" / "01a1a83b-512b-7635-a7f7-ff282a5c8a15"
    event_dir.mkdir(parents=True)
    (event_dir / "event.json").write_text(json.dumps({"expires_at": "2000-01-01T00:00:00+00:00"}))
    keep = data / "alpr" / "front" / "01a1a83b-512b-7635-a7f7-ff282a5c8a16"
    keep.mkdir(parents=True)
    (keep / "event.json").write_text(json.dumps({"expires_at": "2999-01-01T00:00:00+00:00"}))
    police = data / "police" / "front" / "01a1a83b-512b-7635-a7f7-ff282a5c8a17"
    police.mkdir(parents=True)
    (police / "event.json").write_text(json.dumps({"expires_at": "2000-01-01T00:00:00+00:00"}))
    config = tmp_path / "edge.yaml"
    config.write_text(
        f"agent: {{data_dir: '{data}'}}\napi: null\ncameras:\n"
        "  - {id: front, adapter: dahua, host: 192.0.2.1}\n"
    )
    assert cli.main(["purge", "--config", str(config)]) == 0
    assert "removed 2 expired" in capsys.readouterr().err
    assert not event_dir.exists()
    assert not police.exists()
    assert keep.exists()


def test_subcommand_required() -> None:
    with pytest.raises(SystemExit):
        cli.main([])


def test_metrics_port_in_use_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import socket  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    monkeypatch.setenv("DAHUA_USER", "u")
    monkeypatch.setenv("DAHUA_PASS", "p")
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen()
    port = holder.getsockname()[1]
    path = tmp_path / "edge.yaml"
    path.write_text(
        f"agent: {{metrics_port: {port}, data_dir: '{tmp_path / 'data'}'}}\napi: null\ncameras:\n"
        "  - {id: c, adapter: dahua, host: 192.0.2.1}\n"
    )
    try:
        assert cli.main(["run", "--config", str(path), "--text-logs", "--run-for", "0.1"]) == 1
    finally:
        holder.close()


def _health_config(tmp_path: Path, watchdog: str = "{}") -> Path:
    config = tmp_path / "edge.yaml"
    config.write_text(
        f"agent: {{data_dir: '{tmp_path / 'data'}', watchdog: {watchdog}}}\napi: null\n"
        "cameras:\n  - {id: front, adapter: dahua, host: 192.0.2.1}\n"
    )
    return config


def test_health_reports_ok_unhealthy_stale_and_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _health_config(tmp_path)
    health = tmp_path / "data" / "health.json"
    assert cli.main(["health", "--config", str(config)]) == 1
    assert "no health file" in capsys.readouterr().out

    write_health(health, HealthReport(True, time.time(), []))
    assert cli.main(["health", "--config", str(config)]) == 0
    assert capsys.readouterr().out.strip() == "ok"

    write_health(health, HealthReport(False, time.time(), ["camera front/sub: no frames"]))
    assert cli.main(["health", "--config", str(config)]) == 1
    assert "no frames" in capsys.readouterr().out

    write_health(health, HealthReport(True, time.time() - 600, []))
    assert cli.main(["health", "--config", str(config)]) == 1
    assert "last check" in capsys.readouterr().out


def test_health_passes_when_watchdog_disabled(tmp_path: Path) -> None:
    config = _health_config(tmp_path, "{enabled: false}")
    assert cli.main(["health", "--config", str(config)]) == 0


def test_run_exits_3_when_watchdog_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingAgent:
        failure: str | None = None

        def __init__(self, _config: object, **_how: object) -> None:
            self.stopped = False

        def start(self) -> None:
            self.failure = "camera front/sub: no frames for 301s"

        def wait(self, _timeout: float | None = None) -> None:
            return None

        def stop(self) -> None:
            self.stopped = True

    killed: list[float] = []
    monkeypatch.setattr(cli, "Agent", FailingAgent)
    monkeypatch.setattr(cli, "_exit_after", killed.append)
    config = _health_config(tmp_path)
    assert cli.main(["run", "--config", str(config), "--text-logs"]) == cli.EXIT_UNHEALTHY
    assert killed == [30.0]
