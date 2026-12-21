"""The map's period and its basemap setting: what a request and the environment may say."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from api import localtime, mapview
from api.main import content_security_policy
from api.settings import Settings, map_style, origin

NOW = datetime(2026, 12, 20, 15, 30, tzinfo=ZoneInfo("America/Chicago"))


def test_a_preset_counts_days_back_from_now() -> None:
    for days in mapview.PRESETS:
        span = mapview.period(days=days, now=NOW)
        assert span.end == NOW
        assert span.end - span.start == timedelta(days=days)


def test_an_unknown_preset_is_the_default() -> None:
    span = mapview.period(days=10_000, now=NOW)
    assert span.end - span.start == timedelta(days=mapview.DEFAULT_DAYS)


def test_typed_times_are_in_the_display_timezone() -> None:
    span = mapview.period(start="2026-12-01T08:00", end="2026-12-02T20:30", days=1, now=NOW)
    assert span.start == datetime(2026, 12, 1, 8, 0, tzinfo=localtime.zone())
    assert span.end == datetime(2026, 12, 2, 20, 30, tzinfo=localtime.zone())
    assert span.start.utcoffset() == timedelta(hours=-6)


def test_one_typed_bound_fills_in_the_other() -> None:
    until_now = mapview.period(start="2026-12-19T00:00", now=NOW)
    assert until_now.end == NOW
    week_before = mapview.period(end="2026-12-10T00:00", now=NOW)
    assert week_before.end - week_before.start == timedelta(days=mapview.DEFAULT_DAYS)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2026-12-02T00:00", "2026-12-01T00:00"),
        ("2026-12-01T00:00", "2026-12-01T00:00"),
        ("last tuesday", ""),
        ("", "2026-13-45T00:00"),
    ],
)
def test_a_period_that_cannot_be_read_is_refused(start: str, end: str) -> None:
    with pytest.raises(ValueError, match=r"period ends before|not a date and time"):
        mapview.period(start=start, end=end, now=NOW)


def test_a_typed_period_is_at_most_a_year() -> None:
    span = mapview.period(start="2025-12-20T15:30", end="2026-12-20T15:30", now=NOW)
    assert span.end - span.start == timedelta(days=365)
    with pytest.raises(ValueError, match="longer than 366 days"):
        mapview.period(start="2024-01-01T00:00", now=NOW)


def test_the_basemap_defaults_to_openfreemap_and_must_be_https() -> None:
    assert map_style("") == Settings.map_style
    assert origin(Settings.map_style) == "https://tiles.openfreemap.org"
    assert (
        map_style(" https://maps.example.org/style.json ") == "https://maps.example.org/style.json"
    )
    for bad in ("http://maps.example.org/style.json", "https://a b/style.json", "style.json"):
        with pytest.raises(ValueError, match="LECHUZA_MAP_STYLE"):
            map_style(bad)


def test_the_map_policy_adds_only_the_library_the_tiles_and_workers() -> None:
    plain = content_security_policy("https://bucket.example")
    mapped = content_security_policy("https://bucket.example", map_tiles="https://tiles.example")
    assert "cdnjs" not in plain
    assert "worker-src" not in plain
    added = set(mapped.split("; ")) - set(plain.split("; "))
    assert added == {
        "script-src 'self' https://cdnjs.cloudflare.com",
        "connect-src 'self' https://tiles.example",
        "style-src 'self' 'unsafe-inline' https://cdnjs.cloudflare.com",
        "img-src 'self' https://bucket.example https://tiles.example data: blob:",
        "worker-src blob:",
        "child-src blob:",
    }
