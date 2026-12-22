"""The watchdog: exit the agent when it stops doing its job, so Docker restarts it.

On 2026-11-14 a reader hung while opening its stream, the supervisor never
saw it as wedged, and the agent ran for seven hours decoding nothing while
the management-channel probe kept reporting the camera healthy. In-process
recovery had already been tried (readers replaced after wedging) and was not
enough, so the watchdog takes the blunter route: when any check fails it asks
the agent to stop and the process exits non-zero. ``restart: unless-stopped``
then starts a fresh container; events waiting to be sent are on disk and the
next start resends them.

Docker does not restart a container for failing its HEALTHCHECK, which is
why exiting is the mechanism. The health file written on every check exists
so ``edge health`` (the image's HEALTHCHECK) can show the state in
``docker compose ps``, and so a watchdog that has itself hung reads as
unhealthy.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from edge.config import WatchdogConfig
from edge.metrics import Sample

if TYPE_CHECKING:
    from edge.agent import CameraRunner

log = logging.getLogger(__name__)

HEALTH_FILE = "health.json"
"""Name of the health file under ``agent.data_dir``."""


class ErrorCounter(logging.Handler):
    """Count ERROR (and worse) log records over a sliding window.

    Any part of the agent that logs an error (a Nest session failure, a
    WebRTC task destroyed while pending, a wedged reader) is evidence that
    something is wrong; a burst of them means the agent should start over.

    Args:
        clock: Monotonic clock, injectable for tests.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(level=logging.ERROR)
        self._clock = clock
        self._times: deque[float] = deque()
        self._count_lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        """Record the time of one error; the watchdog's own records are skipped."""
        if record.name == __name__:
            return
        with self._count_lock:
            self._times.append(self._clock())

    def count(self, window_s: float, now: float | None = None) -> int:
        """Errors logged within the last ``window_s`` seconds."""
        now = self._clock() if now is None else now
        with self._count_lock:
            while self._times and now - self._times[0] > window_s:
                self._times.popleft()
            return len(self._times)


class Activity:
    """What one camera runner has done lately, kept for the watchdog.

    Frame times are kept per stream across reader replacements, so a stream
    that wedges, is replaced, and never recovers keeps counting up; a
    reader's own frame age starts over with each new reader.

    Args:
        clock: Monotonic clock, injectable for tests.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self.started_at: float | None = None
        """When the runner began; silence before the first frame counts from here."""
        self.last_tick: float | None = None
        """When the runner's supervision loop last completed a pass."""
        self._last_frame: dict[str, float] = {}
        self._restarts: deque[float] = deque()

    def started(self) -> None:
        """The runner has started."""
        self.started_at = self.last_tick = self._clock()

    def ticked(self) -> None:
        """The supervision loop completed a pass."""
        self.last_tick = self._clock()

    def restarted(self) -> None:
        """A reader was replaced (wedged or died)."""
        with self._lock:
            self._restarts.append(self._clock())

    def restarts_within(self, window_s: float, now: float | None = None) -> int:
        """Readers replaced in the last ``window_s`` seconds."""
        now = self._clock() if now is None else now
        with self._lock:
            while self._restarts and now - self._restarts[0] > window_s:
                self._restarts.popleft()
            return len(self._restarts)

    def silence(
        self, latest: Mapping[str, float | None], now: float | None = None
    ) -> dict[str, float]:
        """Seconds since each stream last delivered a frame.

        Args:
            latest: Per stream, the monotonic time of the current reader's
                latest frame, or ``None`` before it has one.
            now: Time to measure against; defaults to the clock.

        Returns:
            Silence per stream; empty before :meth:`started`.
        """
        now = self._clock() if now is None else now
        if self.started_at is None:
            return {}
        out: dict[str, float] = {}
        with self._lock:
            for stream, at in latest.items():
                if at is not None:
                    self._last_frame[stream] = max(self._last_frame.get(stream, at), at)
                reference = self._last_frame.get(stream, self.started_at)
                out[stream] = max(0.0, now - reference)
        return out


@dataclass(frozen=True)
class HealthReport:
    """What the health file holds."""

    ok: bool
    checked_at: float
    """Wall-clock time of the check (``time.time()``)."""
    problems: list[str]
    interval_s: float | None = None
    """Seconds between checks, as the agent ran them. A worker sent its settings by
    the API knows them only while it runs, so ``edge health`` reads them here."""
    watchdog: bool = True
    """False when the agent runs with its watchdog off: there are no checks to be late."""


def write_health(path: Path, report: HealthReport) -> None:
    """Replace the health file atomically; a failed write is logged, not raised."""
    tmp = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(
            json.dumps(
                {
                    "ok": report.ok,
                    "checked_at": report.checked_at,
                    "problems": report.problems,
                    "interval_s": report.interval_s,
                    "watchdog": report.watchdog,
                    "pid": os.getpid(),
                }
            )
        )
        tmp.replace(path)
    except OSError as exc:
        log.warning("health file not written: %s", exc, extra={"path": str(path)})


def read_health(path: Path) -> HealthReport | None:
    """The last report, or ``None`` when the file is missing or unreadable."""
    try:
        raw = json.loads(path.read_text())
        return HealthReport(
            ok=bool(raw["ok"]),
            checked_at=float(raw["checked_at"]),
            problems=[str(p) for p in raw.get("problems", [])],
            interval_s=float(raw["interval_s"]) if raw.get("interval_s") else None,
            watchdog=bool(raw.get("watchdog", True)),
        )
    except OSError, ValueError, KeyError, TypeError:
        return None


class Watchdog(threading.Thread):
    """Check the agent periodically and call ``on_fail`` once when it is unhealthy.

    Args:
        config: Thresholds.
        runners: Returns the camera runners that currently exist.
        services: Returns the agent's other threads (uplink, alert dispatcher).
        standing: Returns problems of the agent as a whole that no runner or
            thread shows, such as having no cameras to run. Asked only once
            the startup grace has passed.
        health_path: Where the health file is written.
        on_fail: Called once, with a summary, when a check fails.
        errors: Error counter; one is created when omitted.
        clock: Monotonic clock, injectable for tests.
        wall: Wall clock for the health file, injectable for tests.
    """

    def __init__(
        self,
        config: WatchdogConfig,
        *,
        runners: Callable[[], Iterable[CameraRunner]],
        services: Callable[[], Iterable[threading.Thread]],
        standing: Callable[[], Iterable[str]] | None = None,
        health_path: Path,
        on_fail: Callable[[str], None],
        errors: ErrorCounter | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(name="watchdog", daemon=True)
        self.config = config
        self._runners = runners
        self._services = services
        self._standing = standing
        self.health_path = health_path
        self._on_fail = on_fail
        self.errors = errors or ErrorCounter(clock)
        self._clock = clock
        self._wall = wall
        self._stop = threading.Event()
        self.started_at = clock()
        self.last_problems: list[str] = []
        self.failed = False

    def stop(self, timeout: float | None = 5.0) -> None:
        """Stop checking and detach the error counter."""
        self._stop.set()
        logging.getLogger().removeHandler(self.errors)
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def run(self) -> None:
        """Check every ``interval_s`` until a check fails or :meth:`stop` is called."""
        logging.getLogger().addHandler(self.errors)
        self.started_at = self._clock()
        log.info(
            "watchdog started",
            extra={
                "no_frames_s": self.config.no_frames_s,
                "startup_grace_s": self.config.startup_grace_s,
            },
        )
        write_health(self.health_path, HealthReport(True, self._wall(), [], self.config.interval_s))
        while not self._stop.wait(self.config.interval_s):
            if self.check_once():
                return

    def check_once(self) -> bool:
        """Run the checks, write the health file, and fail if needed.

        Returns:
            ``True`` if the agent was told to stop.
        """
        problems = self.check()
        self.last_problems = problems
        write_health(
            self.health_path,
            HealthReport(not problems, self._wall(), problems, self.config.interval_s),
        )
        if not problems or self._stop.is_set():
            return False
        self.failed = True
        log.critical(
            "watchdog: agent unhealthy, exiting so it restarts", extra={"problems": problems}
        )
        self._on_fail("; ".join(problems))
        return True

    def samples(self) -> list[Sample]:
        """Metrics: the last verdict, recent errors, and each stream's silence."""
        out = [
            Sample(
                "lechuza_watchdog_ok",
                float(not self.last_problems),
                "gauge",
                "Last watchdog check passed (the agent exits when one fails)",
            ),
            Sample(
                "lechuza_errors_logged_recent",
                self.errors.count(self.config.window_s),
                "gauge",
                "ERROR log records within the watchdog window",
            ),
        ]
        for runner in self._runners():
            out.extend(
                Sample(
                    "lechuza_stream_silent_seconds",
                    silent,
                    "gauge",
                    "Seconds since the stream last delivered a frame, across reader replacements",
                    {"camera": runner.config.id, "stream": stream},
                )
                for stream, silent in runner.stream_silence().items()
            )
        return out

    def check(self) -> list[str]:
        """Every problem found now; empty when the agent is healthy."""
        cfg = self.config
        now = self._clock()
        problems: list[str] = []
        errors = self.errors.count(cfg.window_s, now)
        if errors >= cfg.error_limit:
            problems.append(f"{errors} errors logged in {cfg.window_s:.0f}s")
        problems.extend(
            f"{service.name} thread exited"
            for service in self._services()
            if service.ident is not None and not service.is_alive()
        )
        in_grace = now - self.started_at < cfg.startup_grace_s
        if self._standing is not None and not in_grace:
            problems.extend(self._standing())
        for runner in self._runners():
            problems.extend(self._check_runner(runner, now, in_grace=in_grace))
        return problems

    def _check_runner(self, runner: CameraRunner, now: float, *, in_grace: bool) -> list[str]:
        cfg = self.config
        camera = runner.config.id
        activity = runner.activity
        if activity.started_at is None:
            return []  # not started yet (just enabled from the registry)
        if not runner.is_alive():
            return [f"camera {camera}: runner thread exited"]
        problems: list[str] = []
        if activity.last_tick is not None and now - activity.last_tick > cfg.stall_s:
            problems.append(
                f"camera {camera}: supervision loop stalled for {now - activity.last_tick:.0f}s"
            )
        problems.extend(
            f"camera {camera}: {worker.name} exited (model load or crash)"
            for worker in runner.workers()
            if worker.ident is not None and not worker.is_alive()
        )
        wedges = activity.restarts_within(cfg.window_s, now)
        if wedges >= cfg.wedge_limit:
            problems.append(f"camera {camera}: {wedges} readers replaced in {cfg.window_s:.0f}s")
        if not in_grace:
            # no_frames_s assumes a reader is replaced after stale_after_s. A
            # camera given longer to connect (Nest) gets that much more, so one
            # hung open followed by a slow, healthy one does not end the agent.
            limit = cfg.no_frames_s + runner.connect_after_s - runner.settings.stale_after_s
            for stream, silent in runner.stream_silence(now).items():
                if silent > limit:
                    problems.append(f"camera {camera}/{stream}: no frames for {silent:.0f}s")
        return problems
