"""What the admin health page reports: how the API, its database and the edge are doing.

Three kinds of numbers, none of them about any one sighting:

- Requests: how long the API took to answer, kept in memory for the last
  few thousand requests (``RequestLog``). A request is filed under the
  route that served it (``/plate/{raw}``), never its URL, so the log holds
  no plate, name or search. The time includes any wait for a slot
  (``api.admission``), since that is what the reader waited.
- The process and its lanes: uptime, memory, threads, the connection
  pool, and how full each lane is right now.
- The database and the edge: sizes, how fresh each agent's and camera's
  heartbeat is, how long sightings take to arrive, and the work waiting
  for the face worker and the retention job. Each agent's last health
  report (``edge.health_report``) adds its host's load, memory and disk,
  each camera's frame rate and model timings, and its settings.
- The edge workers as one answer (``fleet``): whether they are healthy,
  and for each its load, its memory and the cameras it runs. When they are
  not, the page offers to add a worker to share the cameras.

The request log lives in the API process, like the lanes' counts: the host
runs one API process, and a restart starts the log again.
"""

from __future__ import annotations

import math
import os
import platform
import resource
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import QueuePool

from api.edgeconf import LIVE_S
from api.models import Agent, Camera, Event, FaceMatch
from api.schemas import AgentHealthIn, HostHealthIn

KEPT_REQUESTS = 5000
"""Requests the log remembers; older ones fall off the end."""

WINDOW_S = 300.0
"""Seconds of requests the page's rates and timings cover."""

SLOWEST_ROUTES = 12
"""Routes listed, slowest first."""

STALE_S = 300.0
"""Seconds without a heartbeat before an agent or a running camera is shown as late.

An edge sends one every minute (``edge.config``), so this is five missed.
"""

LARGEST_TABLES = 12

BUSY_PERCENT = 70.0
"""Load from which a worker is shown as busy; it is still healthy."""

OVERLOADED_PERCENT = 90.0
"""Load from which a worker is overloaded: about as many threads want a CPU as it has."""

LOW_MEMORY_SHARE = 0.1
"""Share of a worker's memory left free below which it is overloaded."""

LOW_DISK_SHARE = 0.1
"""Share of a worker's disk left free below which it is low on disk."""

LOW_DISK_SHARE_MAX_GB = 20.0
"""The most that share comes to: a large disk with this much free is not nearly full."""

LOW_DISK_GB = 2.0
"""Free disk below which a worker is low on disk, however large the disk: about
what one image rebuild takes. A full disk stops it writing sightings."""

NO_ROUTE = "(no route)"
"""Filed under this: a request refused before it reached a route, or a path no route serves."""


@dataclass(frozen=True)
class Timings:
    """How a set of requests went: how many, how fast, and how many failed."""

    count: int = 0
    per_minute: float = 0.0
    median_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    slowest_ms: float = 0.0
    errors: int = 0
    """Answered 5xx, other than the 503 of a full lane."""
    refused: int = 0
    """Answered 429 (over a rate) or 503 (a full lane, or counts not ready)."""


@dataclass(frozen=True)
class RouteTimings:
    """One route's requests within the window."""

    route: str
    count: int
    median_ms: float
    p95_ms: float
    slowest_ms: float
    errors: int


def _percentile(ordered: list[float], share: float) -> float:
    """The value ``share`` of the way up an ascending list (nearest rank); 0 for an empty one."""
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, max(0, math.ceil(share * len(ordered)) - 1))]


def _is_error(status: int) -> bool:
    return status >= 500 and status != 503


def _is_refused(status: int) -> bool:
    return status in {429, 503}


class RequestLog:
    """The last ``kept`` requests: when each ended, its route, its status and how long it took.

    Written from the event loop and read from a worker thread, so both
    take the lock. Memory is bounded by ``kept``.

    Args:
        kept: Requests remembered.
        clock: Seconds that only go forward, for tests.
    """

    def __init__(
        self, *, kept: int = KEPT_REQUESTS, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._clock = clock
        self._served: deque[tuple[float, str, int, float]] = deque(maxlen=kept)
        self._lock = threading.Lock()
        self.total = 0
        """Requests since the process started."""
        self.errors = 0
        self.refused = 0

    def record(self, route: str | None, status: int, seconds: float) -> None:
        """File one answered request under its route."""
        with self._lock:
            self._served.append((self._clock(), route or NO_ROUTE, status, seconds))
            self.total += 1
            self.errors += _is_error(status)
            self.refused += _is_refused(status)

    def _within(self, window_s: float) -> list[tuple[float, str, int, float]]:
        oldest = self._clock() - window_s
        with self._lock:
            return [served for served in self._served if served[0] >= oldest]

    def timings(self, window_s: float = WINDOW_S) -> Timings:
        """How the requests of the last ``window_s`` seconds went."""
        served = self._within(window_s)
        took = sorted(seconds * 1000 for _, _, _, seconds in served)
        return Timings(
            count=len(served),
            per_minute=len(served) * 60 / window_s,
            median_ms=_percentile(took, 0.5),
            p95_ms=_percentile(took, 0.95),
            p99_ms=_percentile(took, 0.99),
            slowest_ms=took[-1] if took else 0.0,
            errors=sum(_is_error(status) for _, _, status, _ in served),
            refused=sum(_is_refused(status) for _, _, status, _ in served),
        )

    def routes(self, window_s: float = WINDOW_S, top: int = SLOWEST_ROUTES) -> list[RouteTimings]:
        """The routes of the last ``window_s`` seconds, the slowest (by 95th percentile) first."""
        by_route: dict[str, list[tuple[int, float]]] = {}
        for _, route, status, seconds in self._within(window_s):
            by_route.setdefault(route, []).append((status, seconds * 1000))
        rows = []
        for route, served in by_route.items():
            took = sorted(ms for _, ms in served)
            rows.append(
                RouteTimings(
                    route=route,
                    count=len(served),
                    median_ms=_percentile(took, 0.5),
                    p95_ms=_percentile(took, 0.95),
                    slowest_ms=took[-1],
                    errors=sum(_is_error(status) for status, _ in served),
                )
            )
        rows.sort(key=lambda r: (-r.p95_ms, r.route))
        return rows[:top]


@dataclass(frozen=True)
class Process:
    """The API process and the host it runs on."""

    started_at: datetime
    uptime_s: float
    python: str
    threads: int
    memory_mb: float | None
    """Memory in use now; ``None`` where the host does not say (not Linux)."""
    peak_memory_mb: float
    cpus: int
    load: tuple[float, float, float] | None
    """Load averages over 1, 5 and 15 minutes; ``None`` where the host has none."""


def _memory_mb() -> float | None:
    """Resident memory from ``/proc``, which only Linux has."""
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
    except OSError, ValueError, IndexError:
        return None
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def process(started_at: datetime) -> Process:
    """The process's uptime, memory and threads, and the host's load.

    Args:
        started_at: When the application was built.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Kilobytes on Linux, bytes on macOS.
    peak_mb = peak / 2**20 if sys.platform == "darwin" else peak / 2**10
    try:
        load: tuple[float, float, float] | None = os.getloadavg()
    except OSError:
        load = None
    return Process(
        started_at=started_at,
        uptime_s=(datetime.now(tz=UTC) - started_at).total_seconds(),
        python=platform.python_version(),
        threads=threading.active_count(),
        memory_mb=_memory_mb(),
        peak_memory_mb=peak_mb,
        cpus=os.cpu_count() or 1,
        load=load,
    )


@dataclass(frozen=True)
class Pool:
    """The API's database connections: how many are out, of how many it may open."""

    in_use: int
    idle: int
    limit: int


def pool(engine: Engine) -> Pool | None:
    """The engine's connection pool, or ``None`` for a pool that keeps no counts."""
    queue = engine.pool
    if not isinstance(queue, QueuePool):
        return None
    # The pool's own limit: its size plus the overflow it may open (private, but
    # the only place the limit is; -1 means no limit).
    overflow = int(getattr(queue, "_max_overflow", 0))
    return Pool(
        in_use=queue.checkedout(),
        idle=queue.checkedin(),
        limit=queue.size() + max(overflow, 0),
    )


@dataclass(frozen=True)
class Table:
    """One table's size on disk, indexes included, and about how many rows it holds."""

    name: str
    rows: int
    """Postgres's own estimate, kept current by autovacuum; not an exact count."""
    megabytes: float


@dataclass(frozen=True)
class Database:
    """Postgres as the API sees it."""

    ping_ms: float
    """Round trip of a query that reads nothing."""
    version: str
    migration: str
    megabytes: float
    connections: int
    """Every connection to this database: the API's, the worker's and any other."""
    tables: list[Table]


def database(session: Session) -> Database:
    """Sizes and a round-trip time, read with the request's session."""
    began = time.monotonic()
    session.execute(text("SELECT 1"))
    ping_ms = (time.monotonic() - began) * 1000
    version, megabytes, connections = session.execute(
        text(
            "SELECT current_setting('server_version'),"
            " pg_database_size(current_database()) / 1048576.0,"
            " (SELECT count(*) FROM pg_stat_activity WHERE datname = current_database())"
        )
    ).one()
    migration = session.scalar(text("SELECT version_num FROM alembic_version LIMIT 1"))
    tables = session.execute(
        text(
            "SELECT relname, n_live_tup, pg_total_relation_size(relid) / 1048576.0"
            " FROM pg_stat_user_tables"
            " ORDER BY pg_total_relation_size(relid) DESC, relname LIMIT :top"
        ),
        {"top": LARGEST_TABLES},
    )
    return Database(
        ping_ms=ping_ms,
        version=str(version),
        migration=str(migration or ""),
        megabytes=float(megabytes),
        connections=int(connections),
        tables=[Table(str(name), int(rows), float(size)) for name, rows, size in tables],
    )


@dataclass(frozen=True)
class AgentHealth:
    """One edge agent and how long ago it last reported."""

    agent_id: str
    """What the pages call it. Not ``Agent.name``: that comes from the settings
    document every worker shares, so workers mostly all report the same one."""
    version: str
    last_seen_at: datetime | None
    late: bool
    report: AgentHealthIn | None = None
    """The last health report the agent sent; ``None`` from an edge that sends none."""
    report_at: datetime | None = None
    report_late: bool = False
    """The report is older than ``STALE_S``: the numbers in it are not current."""


def read_report(raw: dict[str, object] | None) -> AgentHealthIn | None:
    """A stored health report, or ``None`` for none or one no longer readable."""
    if raw is None:
        return None
    try:
        return AgentHealthIn.model_validate(raw)
    except ValidationError:
        return None


@dataclass(frozen=True)
class CameraHealth:
    """One camera: its heartbeat, its newest sighting, and its last day's work."""

    camera_id: str
    name: str
    enabled: bool
    last_seen_at: datetime | None
    late: bool
    """Enabled, and no heartbeat for ``STALE_S`` seconds or ever."""
    last_sighting_at: datetime | None
    sightings_24h: int


@dataclass(frozen=True)
class Ingest:
    """Sightings arriving from the edge, and the work they leave waiting."""

    last_hour: int
    last_day: int
    median_delay_s: float | None
    """Seconds from the end of a sighting to its being stored, over the last day's;
    ``None`` with none stored. A backfill stores old sightings and raises it."""
    p95_delay_s: float | None
    faces_pending: int
    """Faces the worker has not looked at yet."""
    oldest_pending_at: datetime | None
    overdue: int
    """Sightings past their expiry that the retention job has not deleted yet."""
    agents: list[AgentHealth]
    cameras: list[CameraHealth]


def _late(last_seen_at: datetime | None, now: datetime) -> bool:
    return last_seen_at is None or (now - last_seen_at).total_seconds() > STALE_S


def ingest(session: Session, *, now: datetime | None = None) -> Ingest:
    """What arrived in the last hour and day, per camera, and what is still waiting.

    Every count is of sightings by the time they were seen, which is what
    the indexes are on; none scans the whole table.

    Args:
        session: The request's database session.
        now: The moment to count back from, for tests.
    """
    now = now or datetime.now(tz=UTC)
    day_ago = now - timedelta(days=1)
    delay = func.extract("epoch", Event.created_at - Event.ended_at)
    last_hour, last_day, median, p95 = session.execute(
        select(
            func.count().filter(Event.started_at >= now - timedelta(hours=1)),
            func.count(),
            func.percentile_cont(0.5).within_group(delay),
            func.percentile_cont(0.95).within_group(delay),
        ).where(Event.started_at >= day_ago)
    ).one()
    pending, oldest = session.execute(
        select(func.count(), func.min(FaceMatch.created_at)).where(FaceMatch.status == "pending")
    ).one()
    overdue = session.scalar(select(func.count()).where(Event.expires_at < now))
    newest = (
        select(func.max(Event.started_at))
        .where(Event.camera_id == Camera.id)
        .correlate(Camera)
        .scalar_subquery()
    )
    in_day = (
        select(func.count())
        .where(Event.camera_id == Camera.id, Event.started_at >= day_ago)
        .correlate(Camera)
        .scalar_subquery()
    )
    cameras = session.execute(
        select(Camera.id, Camera.name, Camera.enabled, Camera.last_seen_at, newest, in_day)
        .where(Camera.deleted_at.is_(None))
        .order_by(Camera.id)
    )
    agents = session.execute(
        select(Agent.id, Agent.version, Agent.last_seen_at, Agent.health, Agent.health_at).order_by(
            Agent.id
        )
    )
    return Ingest(
        last_hour=int(last_hour),
        last_day=int(last_day),
        median_delay_s=float(median) if median is not None else None,
        p95_delay_s=float(p95) if p95 is not None else None,
        faces_pending=int(pending),
        oldest_pending_at=oldest,
        overdue=int(overdue or 0),
        agents=[
            AgentHealth(
                agent_id=str(i),
                version=str(version),
                last_seen_at=seen,
                late=_late(seen, now),
                report=read_report(report),
                report_at=report_at,
                report_late=report is not None and _late(report_at, now),
            )
            for i, version, seen, report, report_at in agents
        ],
        cameras=[
            CameraHealth(
                camera_id=str(i),
                name=str(name) or str(i),
                enabled=bool(enabled),
                last_seen_at=seen,
                late=bool(enabled) and _late(seen, now),
                last_sighting_at=last,
                sightings_24h=int(count or 0),
            )
            for i, name, enabled, seen, last, count in cameras
        ],
    )


def load_percent(host: HostHealthIn) -> float | None:
    """A worker's load as a share of its CPUs, or ``None`` when its report has neither.

    The host's 5-minute load average over its CPU count, so 100 is every
    CPU busy and more is work waiting for one. The 5-minute average rather
    than the 1-minute: a verdict that offers to add a worker should not
    change with one busy minute. A host with no load average (not Unix) is
    measured by the agent's own CPU time instead.
    """
    if not host.cpus:
        return None
    if host.load:
        return 100.0 * host.load[min(1, len(host.load) - 1)] / host.cpus
    if host.process_cpu_percent is not None:
        return host.process_cpu_percent / host.cpus
    return None


def memory_percent(host: HostHealthIn) -> float | None:
    """The share of a worker's memory in use, or ``None`` when its host does not say."""
    if not host.memory_total_mb or host.memory_available_mb is None:
        return None
    return 100.0 * (1 - host.memory_available_mb / host.memory_total_mb)


def disk_low(free_gb: float | None, total_gb: float | None) -> bool:
    """Whether a worker's disk is nearly full.

    It is when less than ``LOW_DISK_SHARE`` of it (at most
    ``LOW_DISK_SHARE_MAX_GB``), or less than ``LOW_DISK_GB``, is free; ``False``
    when its host does not say how much is free.
    """
    if free_gb is None:
        return False
    share = min(LOW_DISK_SHARE_MAX_GB, LOW_DISK_SHARE * (total_gb or 0.0))
    return free_gb < max(LOW_DISK_GB, share)


@dataclass(frozen=True)
class WorkerCamera:
    """An enabled camera, as a worker holds it."""

    camera_id: str
    name: str
    pinned: bool
    """Only this worker may run it (``Camera.agent_id``); a new worker cannot take it."""


@dataclass(frozen=True)
class Worker:
    """One edge worker: whether it is healthy, how loaded it is, and what it runs."""

    agent: AgentHealth
    state: str
    """``healthy``, ``overloaded``, ``low on disk``, ``failing``, ``stopped``, or
    ``not started`` for a worker that was added and has never reported."""
    problems: list[str]
    """Why it is not healthy, as sentences about it; empty when it is."""
    disk_problem: str | None
    """The one of ``problems`` that says its disk is nearly full: another worker
    does not mend it."""
    load_percent: float | None
    """``load_percent`` of its last report; ``None`` with none, or one too old to go by."""
    memory_percent: float | None
    disk_free_gb: float | None
    """Free space on the disk holding its sightings, from the same report as the load."""
    disk_total_gb: float | None
    cameras: list[WorkerCamera]
    """The enabled cameras it holds: those pinned to it, and its share of the rest."""

    @property
    def running(self) -> bool:
        """Heard from lately, so it is given cameras."""
        return self.state not in {"stopped", "not started"}

    @property
    def healthy(self) -> bool:
        """Running, with nothing wrong."""
        return self.state == "healthy"

    @property
    def disk_low(self) -> bool:
        """Its disk is nearly full (``disk_low``)."""
        return disk_low(self.disk_free_gb, self.disk_total_gb)

    @property
    def busy(self) -> bool:
        """Loaded enough to show, short of overloaded."""
        return self.load_percent is not None and self.load_percent >= BUSY_PERCENT


@dataclass(frozen=True)
class Fleet:
    """The edge workers together: the answer to "are they healthy?"."""

    workers: list[Worker]
    waiting: list[WorkerCamera]
    """Enabled cameras any worker may run that no running worker has taken in time."""
    arriving: list[WorkerCamera]
    """The same, but only just let go, added or switched on: a running worker takes
    them at its next poll, so they are shown and are not a problem."""
    problems: list[str]
    """Everything that makes the workers unhealthy; empty when they are healthy."""
    next_worker_id: str
    """An id no worker has, for the one the page offers to add."""

    @property
    def healthy(self) -> bool:
        """Nothing is wrong."""
        return not self.problems

    @property
    def offer_worker(self) -> bool:
        """Something is wrong that another worker could mend: not only a nearly full disk."""
        disk = {w.disk_problem for w in self.workers if w.disk_problem}
        return any(p not in disk for p in self.problems)

    @property
    def running(self) -> list[Worker]:
        """The workers heard from lately."""
        return [w for w in self.workers if w.running]

    @property
    def cameras(self) -> int:
        """Cameras being run now."""
        return sum(len(w.cameras) for w in self.running)

    @property
    def shared(self) -> int:
        """Enabled cameras any worker may run: what a new worker takes a share of."""
        held = sum(not c.pinned for w in self.workers for c in w.cameras)
        return held + len(self.waiting) + len(self.arriving)

    @property
    def pinned(self) -> int:
        """Enabled cameras only one worker may run: a new worker takes none of them."""
        return sum(c.pinned for w in self.workers for c in w.cameras)

    @property
    def load_percent(self) -> float | None:
        """The running workers' mean load; ``None`` when none of them reports one."""
        loads = [w.load_percent for w in self.running if w.load_percent is not None]
        return sum(loads) / len(loads) if loads else None


def next_worker_id(taken: set[str]) -> str:
    """``worker-N`` for the first N, from one more than the workers there are, that is free."""
    number = len(taken) + 1
    while f"worker-{number}" in taken:
        number += 1
    return f"worker-{number}"


def count(number: int, noun: str) -> str:
    """``1 camera``, ``2 cameras``."""
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _disk_problem(name: str, free_gb: float | None, total_gb: float | None) -> str | None:
    """What to say of a worker whose disk is nearly full; ``None`` when it is not."""
    if free_gb is None or not disk_low(free_gb, total_gb):
        return None
    of = f" of {total_gb:.0f} GB" if total_gb else ""
    return (
        f"{name} has {free_gb:.1f} GB{of} disk free; when it fills, "
        "sightings are lost. Free space on its computer"
    )


def worker(agent: AgentHealth, cameras: list[WorkerCamera], now: datetime) -> Worker:
    """One worker's verdict: not started, stopped, failing, overloaded or low on disk, else healthy.

    The first of those that applies is its state; ``problems`` lists every reason.
    """
    name = agent.agent_id
    report = agent.report if not agent.report_late else None
    load = load_percent(report.host) if report else None
    memory = memory_percent(report.host) if report else None
    disk_free = report.host.disk_free_gb if report else None
    disk_total = report.host.disk_total_gb if report else None
    problems: list[str] = []
    disk_problem: str | None = None
    if agent.last_seen_at is None:
        state = "not started"
        if cameras:
            # Only pinned ones: no other worker may read them, so they are not read.
            names = ", ".join(c.name for c in cameras)
            problems.append(
                f"{name} has not started, and {count(len(cameras), 'camera')} only it may run "
                f"{'is' if len(cameras) == 1 else 'are'} not being read: {names}"
            )
    elif (now - agent.last_seen_at).total_seconds() > LIVE_S:
        state = "stopped"
        quiet = duration((now - agent.last_seen_at).total_seconds())
        problems.append(f"{name} has not reported for {quiet}")
        load = memory = disk_free = disk_total = None
    else:
        if report and report.status == "failing":
            why = f": {report.problems[0]}" if report.problems else ""
            problems.append(f"{name}'s self-check is failing{why}")
        if load is not None and load >= OVERLOADED_PERCENT:
            problems.append(f"{name} is at {load:.0f}% load")
        if memory is not None and memory > 100.0 * (1 - LOW_MEMORY_SHARE):
            problems.append(f"{name} has {100 - memory:.0f}% of its memory free")
        disk_problem = _disk_problem(name, disk_free, disk_total)
        if disk_problem:
            problems.append(disk_problem)
        if not problems:
            state = "healthy"
        elif report and report.status == "failing":
            state = "failing"
        elif problems == [disk_problem]:
            state = "low on disk"
        else:
            state = "overloaded"
    return Worker(
        agent=agent,
        state=state,
        problems=problems,
        disk_problem=disk_problem,
        load_percent=load,
        memory_percent=memory,
        disk_free_gb=disk_free,
        disk_total_gb=disk_total,
        cameras=cameras,
    )


def _shared_out(
    session: Session, live: set[str], now: datetime
) -> tuple[dict[str, list[WorkerCamera]], list[WorkerCamera], list[WorkerCamera]]:
    """The enabled cameras by the worker that holds them, those waiting, and those arriving."""
    held: dict[str, list[WorkerCamera]] = {}
    waiting: list[WorkerCamera] = []
    arriving: list[WorkerCamera] = []
    rows = session.execute(
        select(
            Camera.id,
            Camera.name,
            Camera.agent_id,
            Camera.runner_id,
            func.greatest(Camera.last_seen_at, Camera.updated_at),
        )
        .where(Camera.deleted_at.is_(None), Camera.enabled)
        .order_by(Camera.id)
    )
    for camera_id, name, pinned_to, runner, touched_at in rows:
        camera = WorkerCamera(str(camera_id), str(name) or str(camera_id), pinned_to is not None)
        if pinned_to is not None:
            held.setdefault(str(pinned_to), []).append(camera)
        elif runner is not None and runner in live:
            held.setdefault(str(runner), []).append(camera)
        elif live and (now - touched_at).total_seconds() <= LIVE_S:
            arriving.append(camera)
        else:
            waiting.append(camera)
    return held, waiting, arriving


def fleet(session: Session, agents: list[AgentHealth], *, now: datetime | None = None) -> Fleet:
    """Whether the edge workers are healthy, and what each runs and how loaded it is.

    A worker is running while it has been heard from within ``LIVE_S``
    seconds, the rule that shares the cameras out (``queries.cameras_for``).
    The workers are healthy when at least one is running, none has stopped,
    is failing its self-check, is overloaded or is low on disk, and no enabled camera is
    waiting for a worker. A worker that was added and has not started yet
    is a problem only when cameras are pinned to it, since nothing reads them.

    A camera no worker holds is not waiting at once. Workers ask for their
    cameras once a minute, so one that was just added, switched on or let go
    by another worker is taken at a running worker's next poll. It counts as
    waiting ``LIVE_S`` seconds after it was last read or changed, or at once
    when no worker is running to take it.

    Args:
        session: The request's database session.
        agents: Every agent, as ``ingest`` read them.
        now: The moment to judge from, for tests.
    """
    now = now or datetime.now(tz=UTC)
    live = {
        a.agent_id
        for a in agents
        if a.last_seen_at is not None and (now - a.last_seen_at).total_seconds() <= LIVE_S
    }
    held, waiting, arriving = _shared_out(session, live, now)
    workers = [worker(a, held.get(a.agent_id, []), now) for a in agents]
    problems: list[str] = []
    if not workers:
        problems.append("No worker has been added yet")
    elif not live:
        problems.append("No worker is running")
    problems.extend(p for w in workers for p in w.problems)
    if waiting:
        names = ", ".join(c.name for c in waiting)
        problems.append(f"{count(len(waiting), 'camera')} waiting for a worker: {names}")
    return Fleet(
        workers=workers,
        waiting=waiting,
        arriving=arriving,
        problems=problems,
        next_worker_id=next_worker_id({a.agent_id for a in agents}),
    )


def duration(seconds: float) -> str:
    """A length of time in its two largest units: ``3d 4h``, ``2h 5m``, ``41s``."""
    whole = max(0, int(seconds))
    days, rest = divmod(whole, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
