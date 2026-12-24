"""The health report each heartbeat carries: how the edge host and its cameras are doing.

Three parts, none of them about any sighting:

- Health: the watchdog's last verdict and problems, errors logged
  recently, and the uplink's and alert dispatcher's counters.
- Performance: the host's load, memory and disk, this process's CPU and
  memory, and each camera's streams (connected, frames per second, age of
  the newest frame) and analysis (model loaded, time per frame).
- Config: the settings that decide what the edge does, with no address,
  password, key, URL or environment variable name: per camera its adapter,
  analytics, streams and models, and a fingerprint of the whole config so
  a change shows without the config itself leaving the host.

The per-camera numbers are read from the same samples ``/metrics`` serves,
so the two never disagree. Building the report must never stop a
heartbeat: :meth:`HealthReporter.report` catches what it raises.
"""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import re
import shutil
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from edge.config import CameraConfig, EdgeConfig
from edge.metrics import Sample

log = logging.getLogger(__name__)

REPORT_VERSION = 1
"""Bumped when a field changes meaning; the API ignores fields it does not know."""

MAX_PROBLEMS = 20
MAX_TEXT = 300
"""Longest problem or error text sent; longer ones are cut."""

_ANALYSIS = re.compile(r"^lechuza_(\w+?)_(inference_ms|ready|frames_analysed_total|events_total)$")
_ANALYSIS_FIELD = {
    "inference_ms": "inference_ms",
    "ready": "ready",
    "frames_analysed_total": "frames_analysed",
    "events_total": "events",
}
_STREAM_FIELD = {
    "lechuza_stream_connected": "connected",
    "lechuza_decode_fps": "fps",
    "lechuza_last_frame_age_seconds": "last_frame_age_s",
    "lechuza_rtsp_reconnects_total": "reconnects",
    "lechuza_frames_decoded_total": "frames",
}


def _cut(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 1] + "…"


def _meminfo() -> dict[str, float]:
    """``/proc/meminfo`` in megabytes, which only Linux has; empty elsewhere."""
    out: dict[str, float] = {}
    try:
        lines = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
    except OSError:
        return out
    for line in lines:
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            out[key] = int(parts[0]) / 1024  # kB
    return out


def _process_memory_mb() -> float | None:
    """This process's resident memory, from ``/proc`` (Linux only)."""
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
    except OSError, ValueError, IndexError:
        return None
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def host(data_dir: Path, cpu_percent: float | None) -> dict[str, object]:
    """The host's load, memory and the disk holding ``data_dir``, and this process's share."""
    try:
        load: list[float] | None = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        load = None
    memory = _meminfo()
    disk_total = disk_free = None
    try:
        usage = shutil.disk_usage(data_dir if data_dir.exists() else Path.cwd())
    except OSError:
        pass
    else:
        disk_total, disk_free = usage.total / 2**30, usage.free / 2**30
    process_mb = _process_memory_mb()
    return {
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}"[:128],
        "python": platform.python_version(),
        "cpus": os.cpu_count() or 1,
        "load": load,
        "memory_total_mb": round(memory["MemTotal"]) if "MemTotal" in memory else None,
        "memory_available_mb": (
            round(memory["MemAvailable"]) if "MemAvailable" in memory else None
        ),
        "process_memory_mb": round(process_mb, 1) if process_mb is not None else None,
        "process_cpu_percent": round(cpu_percent, 1) if cpu_percent is not None else None,
        "disk_total_gb": round(disk_total, 1) if disk_total is not None else None,
        "disk_free_gb": round(disk_free, 1) if disk_free is not None else None,
    }


def _stream_value(field: str, value: float) -> object:
    """A stream metric as the report holds it."""
    if field == "connected":
        return value > 0
    if field == "last_frame_age_s":
        return None if value < 0 else round(value, 1)
    if field == "fps":
        return round(value, 2)
    return int(value)


def camera_health(samples: Iterable[Sample]) -> list[dict[str, object]]:
    """Each camera's streams and analysis, folded from its metric samples."""
    by_camera: dict[str, dict[str, object]] = {}
    streams: dict[tuple[str, str], dict[str, object]] = {}
    analysis: dict[tuple[str, str], dict[str, object]] = {}
    for sample in samples:
        camera = sample.labels.get("camera")
        if not camera or "category" in sample.labels:
            continue
        entry = by_camera.setdefault(camera, {"id": camera, "hung_restarts": 0})
        if sample.name in _STREAM_FIELD and "stream" in sample.labels:
            key = (camera, sample.labels["stream"])
            stream = streams.setdefault(key, {"stream": key[1]})
            field = _STREAM_FIELD[sample.name]
            stream[field] = _stream_value(field, sample.value)
        elif sample.name == "lechuza_camera_enabled":
            entry["enabled"] = sample.value > 0
        elif sample.name == "lechuza_reader_hung_restarts_total":
            entry["hung_restarts"] = int(sample.value)
        elif sample.name == "lechuza_detector_ready":
            analysis.setdefault((camera, "detection"), {"kind": "detection"})["ready"] = int(
                sample.value
            )
        elif match := _ANALYSIS.match(sample.name):
            kind, field = match.group(1), _ANALYSIS_FIELD[match.group(2)]
            row = analysis.setdefault((camera, kind), {"kind": kind})
            row[field] = round(sample.value, 1) if field == "inference_ms" else int(sample.value)
    for (camera, _), stream in sorted(streams.items()):
        by_camera[camera].setdefault("streams", []).append(stream)  # type: ignore[attr-defined]
    for (camera, _), row in sorted(analysis.items()):
        by_camera[camera].setdefault("analysis", []).append(row)  # type: ignore[attr-defined]
    return [by_camera[camera] for camera in sorted(by_camera)]


def fingerprint(text: str) -> str:
    """A short digest that changes when the text does and reveals nothing of it."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def camera_config(camera: CameraConfig, *, source: str, running: bool) -> dict[str, object]:
    """What a camera is set to do: no host, URL, device id or variable name."""
    analytics = [name for name in ("alpr", "face", "police") if getattr(camera.analytics, name)]
    detectors: dict[str, dict[str, object]] = {
        "detection": {
            "on": camera.detection.enabled,
            "stream": camera.detection.stream,
            "every_nth_frame": camera.detection.every_nth_frame,
            "model": camera.detection.model,
        },
        "alpr": {
            "on": camera.analytics.alpr,
            "stream": camera.alpr.stream,
            "every_nth_frame": camera.alpr.every_nth_frame,
            "model": camera.alpr.detector_model,
        },
        "face": {
            "on": camera.analytics.face,
            "stream": camera.face.stream,
            "every_nth_frame": camera.face.every_nth_frame,
        },
        "police": {
            "on": camera.analytics.police,
            "stream": camera.police.stream,
            "every_nth_frame": camera.police.every_nth_frame,
            "alert": camera.police.alert,
        },
    }
    return {
        "id": camera.id,
        "adapter": camera.adapter,
        "source": source,
        "running": running,
        "main_stream": str(camera.main_stream),
        "priority": camera.priority,
        "analytics": analytics,
        "retention_days": camera.retention_days,
        "detectors": detectors,
        "fingerprint": fingerprint(camera.model_dump_json()),
    }


def config(
    edge: EdgeConfig, configured: Iterable[tuple[CameraConfig, str, bool]]
) -> dict[str, object]:
    """The agent's settings and each camera's, with a fingerprint of the whole.

    Args:
        edge: The config file as loaded.
        configured: Every camera the agent knows, with where it came from
            (``file`` or ``registry``) and whether it runs now.
    """
    settings = edge.agent
    rows = [camera_config(cam, source=source, running=run) for cam, source, run in configured]
    return {
        "fingerprint": fingerprint(edge.model_dump_json()),
        "heartbeat_s": edge.api.heartbeat_s if edge.api is not None else None,
        "thumbnails": settings.thumbnails,
        "metrics": settings.metrics_enabled,
        "log_level": settings.log_level,
        "watchdog": {
            "on": settings.watchdog.enabled,
            "no_frames_s": settings.watchdog.no_frames_s,
            "error_limit": settings.watchdog.error_limit,
            "window_s": settings.watchdog.window_s,
        },
        "alerts": sorted({alert.type for alert in edge.alerts}),
        "hotlist_max_distance": edge.hotlist.max_distance,
        "cameras": rows,
    }


class HealthReporter:
    """Builds the report a heartbeat carries; one per agent, since it keeps CPU time between calls.

    Args:
        edge: The config file as loaded.
        samples: The agent's metric samples (``Agent.samples``).
        problems: The watchdog's last problems, or ``None`` with no watchdog running.
        cameras: Every camera the agent knows, with its source and whether it runs.
        started_at: When the agent started (``time.time()``).
        clock: Seconds that only go forward, for tests.
        cpu: This process's CPU seconds so far, for tests.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        edge: EdgeConfig,
        *,
        samples: Callable[[], list[Sample]],
        problems: Callable[[], list[str] | None],
        cameras: Callable[[], list[tuple[CameraConfig, str, bool]]],
        started_at: float,
        clock: Callable[[], float] = time.monotonic,
        cpu: Callable[[], float] = time.process_time,
    ) -> None:
        self._edge = edge
        self._samples = samples
        self._problems = problems
        self._cameras = cameras
        self._started_at = started_at
        self._clock = clock
        self._cpu = cpu
        self._last: tuple[float, float] | None = None

    def _cpu_percent(self) -> float | None:
        """CPU this process used since the last report, as a share of one core."""
        now, used = self._clock(), self._cpu()
        last, self._last = self._last, (now, used)
        if last is None or now <= last[0]:
            return None
        return 100.0 * (used - last[1]) / (now - last[0])

    def build(self) -> dict[str, object]:
        """The report; raises what its parts raise."""
        samples = self._samples()
        values = {s.name: s.value for s in samples if not s.labels}
        problems = self._problems()
        status = "unknown" if problems is None else ("failing" if problems else "ok")
        return {
            "version": REPORT_VERSION,
            "status": status,
            "problems": [_cut(p) for p in (problems or [])[:MAX_PROBLEMS]],
            "errors_recent": int(values.get("lechuza_errors_logged_recent", 0)),
            "uptime_s": round(time.time() - self._started_at, 1),
            "host": host(self._edge.agent.data_dir, self._cpu_percent()),
            "uplink": {
                "pending": int(values.get("lechuza_uplink_pending_events", 0)),
                "sent": int(values.get("lechuza_uplink_sent_total", 0)),
                "failed": int(values.get("lechuza_uplink_failed_total", 0)),
            },
            "alerts": {
                "queued": int(values.get("lechuza_alerts_queued_total", 0)),
                "delivered": int(values.get("lechuza_alerts_delivered_total", 0)),
                "failed": int(values.get("lechuza_alerts_failed_total", 0)),
            },
            "cameras": camera_health(samples),
            "config": config(self._edge, self._cameras()),
        }

    def report(self) -> dict[str, object] | None:
        """The report, or ``None`` if building it failed; the heartbeat then goes without it."""
        try:
            return self.build()
        except Exception:  # pylint: disable=broad-exception-caught
            log.exception("building the health report failed; the heartbeat goes without it")
            return None
