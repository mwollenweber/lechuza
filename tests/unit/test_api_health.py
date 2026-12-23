"""Tests for the health page's request log, lane counts and worker verdicts: no database needed."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from api import health
from api.admission import BusyError, Lane
from api.schemas import AgentHealthIn, HostHealthIn


class Clock:
    """Seconds that move only when a test says so."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_timings_cover_the_window_and_count_errors_and_refusals() -> None:
    clock = Clock()
    log = health.RequestLog(clock=clock)
    log.record("/timeline", 200, 9.0)  # too old to be in the window below
    clock.now += 600
    for n in range(1, 101):
        log.record("/timeline", 200, n / 1000)
    log.record("/stats", 500, 0.2)
    log.record("/stats", 503, 0.001)
    log.record(None, 429, 0.001)

    timings = log.timings(300)
    assert timings.count == 103
    assert timings.per_minute == pytest.approx(103 / 5)
    assert timings.median_ms == pytest.approx(50.0)
    assert timings.p95_ms == pytest.approx(96.0)  # the 98th of 103, two refusals first
    assert timings.slowest_ms == pytest.approx(200.0)
    assert (timings.errors, timings.refused) == (1, 2)  # a full lane's 503 is not an error
    assert (log.total, log.errors, log.refused) == (104, 1, 2)
    assert health.RequestLog(clock=clock).timings() == health.Timings()


def test_routes_are_listed_slowest_first_under_their_template() -> None:
    clock = Clock()
    log = health.RequestLog(clock=clock)
    for seconds in (0.010, 0.020, 0.030):
        log.record("/plate/{raw}", 200, seconds)
    log.record("/stats", 500, 0.5)
    log.record(None, 404, 0.001)

    routes = log.routes()
    assert len(routes) == 3
    slow, plate, none = routes[0], routes[1], routes[2]
    assert (slow.route, slow.count, slow.errors) == ("/stats", 1, 1)
    assert (plate.route, plate.count) == ("/plate/{raw}", 3)
    assert plate.median_ms == pytest.approx(20.0)
    assert plate.slowest_ms == pytest.approx(30.0)
    assert none.route == health.NO_ROUTE
    assert [r.route for r in log.routes(top=1)] == ["/stats"]


def test_the_log_forgets_the_oldest_requests() -> None:
    log = health.RequestLog(kept=3, clock=Clock())
    for status in (500, 200, 200, 200):
        log.record("/timeline", status, 0.01)
    assert log.timings().count == 3
    assert log.timings().errors == 0  # the error fell off the end
    assert (log.total, log.errors) == (4, 1)  # but is still in the totals since the start


def test_duration_names_the_two_largest_units() -> None:
    assert health.duration(41.9) == "41s"
    assert health.duration(125) == "2m 5s"
    assert health.duration(2 * 3600 + 5 * 60 + 9) == "2h 5m"
    assert health.duration(3 * 86400 + 4 * 3600) == "3d 4h"
    assert health.duration(-5) == "0s"


def test_a_lane_reports_its_load_and_what_it_refused() -> None:
    async def scenario() -> None:
        lane = Lane(slots=1, max_waiting=1)
        assert lane.load().busy == 0
        release = asyncio.Event()

        async def hold() -> None:
            async with lane.admit():
                await release.wait()

        first = asyncio.create_task(hold())
        second = asyncio.create_task(hold())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        load = lane.load()
        assert (load.slots, load.busy, load.waiting, load.max_waiting) == (1, 1, 1, 1)
        with pytest.raises(BusyError):
            async with lane.admit():
                pass
        assert lane.load().refused == 1
        release.set()
        await asyncio.gather(first, second)
        load = lane.load()
        assert (load.busy, load.waiting, load.refused) == (0, 0, 1)

    asyncio.run(scenario())


NOW = datetime(2026, 12, 22, 18, 0, tzinfo=UTC)


def _agent(
    *,
    quiet_s: float | None = 20.0,
    report: dict[str, object] | None = None,
    report_age_s: float = 20.0,
) -> health.AgentHealth:
    """An agent last heard from ``quiet_s`` seconds ago (never, for ``None``)."""
    seen = NOW - timedelta(seconds=quiet_s) if quiet_s is not None else None
    return health.AgentHealth(
        agent_id="worker-1",
        name="porch",
        version="0.1.0",
        last_seen_at=seen,
        late=seen is None or quiet_s > health.STALE_S,  # type: ignore[operator]
        report=AgentHealthIn.model_validate(report) if report is not None else None,
        report_at=NOW - timedelta(seconds=report_age_s) if report is not None else None,
        report_late=report is not None and report_age_s > health.STALE_S,
    )


def _host(load: float, *, cpus: int = 4, free_mb: float = 6000) -> dict[str, object]:
    host = {"cpus": cpus, "load": [9.9, load, 0.1], "memory_total_mb": 8000}
    return {"host": {**host, "memory_available_mb": free_mb}, "status": "ok"}


def test_load_is_the_five_minute_average_as_a_share_of_the_cpus() -> None:
    assert health.load_percent(HostHealthIn(cpus=8, load=[4.0, 2.0, 1.0])) == pytest.approx(25.0)
    assert health.load_percent(HostHealthIn(cpus=2, load=[3.0])) == pytest.approx(150.0)
    # No load average: the agent's own CPU time, which is a share of one core.
    assert health.load_percent(HostHealthIn(cpus=4, process_cpu_percent=180.0)) == pytest.approx(
        45.0
    )
    assert health.load_percent(HostHealthIn(cpus=4)) is None
    assert health.load_percent(HostHealthIn(load=[1.0, 1.0, 1.0])) is None
    assert health.memory_percent(
        HostHealthIn(memory_total_mb=8000, memory_available_mb=2000)
    ) == pytest.approx(75.0)
    assert health.memory_percent(HostHealthIn(memory_total_mb=8000)) is None


def test_a_worker_is_healthy_until_it_stops_fails_or_is_overloaded() -> None:
    fine = health.worker(_agent(report=_host(1.2)), [], NOW)
    assert (fine.state, fine.problems, fine.running) == ("healthy", [], True)
    assert fine.load_percent == pytest.approx(30.0)
    assert fine.memory_percent == pytest.approx(25.0)
    assert not fine.busy

    busy = health.worker(_agent(report=_host(3.0)), [], NOW)
    assert (busy.state, busy.busy) == ("healthy", True)

    hot = health.worker(_agent(report=_host(3.8)), [], NOW)
    assert hot.state == "overloaded"
    assert hot.problems == ["porch is at 95% load"]

    full = health.worker(_agent(report=_host(0.4, free_mb=400)), [], NOW)
    assert full.state == "overloaded"
    assert full.problems == ["porch has 5% of its memory free"]

    failing = {**_host(3.8), "status": "failing", "problems": ["camera gate: no frames for 300s"]}
    broken = health.worker(_agent(report=failing), [], NOW)
    assert broken.state == "failing"
    assert broken.problems == [
        "porch's self-check is failing: camera gate: no frames for 300s",
        "porch is at 95% load",
    ]

    # Silent for longer than the cameras are left with it: stopped, whatever it last said.
    gone = health.worker(_agent(quiet_s=health.LIVE_S + 1, report=_host(0.4)), [], NOW)
    assert (gone.state, gone.running, gone.load_percent) == ("stopped", False, None)
    assert gone.problems == ["porch has not reported for 3m 1s"]

    # Added and never started: shown, and not a problem of its own.
    new = health.worker(_agent(quiet_s=None), [], NOW)
    assert (new.state, new.running, new.problems) == ("not started", False, [])

    # Unless cameras are pinned to it: no other worker may read them.
    gate = health.WorkerCamera("gate", "Gate", pinned=True)
    pinned = health.worker(_agent(quiet_s=None), [gate], NOW)
    assert pinned.state == "not started"
    assert pinned.problems == [
        "porch has not started, and 1 camera only it may run is not being read: Gate"
    ]


def test_a_worker_with_no_report_or_an_old_one_is_healthy_with_no_load() -> None:
    silent = health.worker(_agent(), [], NOW)
    assert (silent.state, silent.load_percent, silent.memory_percent) == ("healthy", None, None)
    # A report that stopped arriving says nothing about now, overload included.
    old = health.worker(_agent(report=_host(3.9), report_age_s=health.STALE_S + 1), [], NOW)
    assert (old.state, old.load_percent) == ("healthy", None)


def test_the_next_worker_id_is_one_nobody_has() -> None:
    assert health.next_worker_id(set()) == "worker-1"
    assert health.next_worker_id({"porch"}) == "worker-2"
    assert health.next_worker_id({"porch", "worker-2", "worker-3"}) == "worker-4"
