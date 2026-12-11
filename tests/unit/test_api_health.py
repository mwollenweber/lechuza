"""Tests for the health page's request log and its lane counts: no database needed."""

from __future__ import annotations

import asyncio

import pytest

from api import health
from api.admission import BusyError, Lane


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
