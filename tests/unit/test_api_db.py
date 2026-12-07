"""The API's request limit keeps every admitted request a connection and a thread."""

from __future__ import annotations

import pytest

from api import db


def test_admitted_requests_always_get_a_connection_and_a_thread() -> None:
    limit = db.max_in_flight()
    assert limit >= 1
    assert limit * 2 <= db.POOL_SIZE + db.POOL_OVERFLOW
    assert limit < db.THREADS


def test_small_pools_still_admit_one_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "POOL_SIZE", 1)
    monkeypatch.setattr(db, "POOL_OVERFLOW", 0)
    assert db.max_in_flight() == 1


def test_the_edge_and_the_pages_each_keep_slots_within_the_limit() -> None:
    agent, pages = db.lane_sizes()
    assert agent >= 1
    assert pages > agent  # people's pages are most of the work
    assert agent + pages <= db.max_in_flight()
