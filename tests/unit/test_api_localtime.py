"""Tests for the display timezone: what a stored time looks like on a page."""

from __future__ import annotations

import importlib.util
import zoneinfo
from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from api import localtime
from api.settings import Settings

WINTER = datetime(2026, 11, 12, 16, 1, 15, tzinfo=UTC)
SUMMER = datetime(2026, 7, 4, 16, 1, 15, tzinfo=UTC)


def test_times_show_in_the_default_zone_with_its_name() -> None:
    assert localtime.zone_name() == "America/Chicago"
    assert localtime.show(WINTER) == "2026-11-12 10:01:15 CST"
    assert localtime.show(SUMMER) == "2026-07-04 11:01:15 CDT"
    assert localtime.abbreviation(WINTER) == "CST"


def test_a_time_near_midnight_shows_the_local_date() -> None:
    late = datetime(2026, 11, 12, 0, 20, tzinfo=UTC)
    assert localtime.show(late, "%Y-%m-%d") == "2026-11-11"
    assert localtime.show(late, "%A %Y-%m-%d") == "Wednesday 2026-11-11"


def test_the_zone_is_the_one_configured(display_zone: Callable[[str], None]) -> None:
    display_zone("America/New_York")
    assert localtime.show(WINTER) == "2026-11-12 11:01:15 EST"
    display_zone("UTC")
    assert localtime.show(WINTER) == "2026-11-12 16:01:15 UTC"


def test_the_settings_read_the_zone_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LECHUZA_SECRETS_ID", raising=False)
    monkeypatch.setenv("LECHUZA_TIMEZONE", "America/New_York")
    assert Settings.from_env().timezone == "America/New_York"
    # Compose passes an empty value when the variable is unset on the host.
    monkeypatch.setenv("LECHUZA_TIMEZONE", "")
    assert Settings.from_env().timezone == localtime.DEFAULT_ZONE


def test_an_unknown_zone_falls_back_to_utc_and_says_so_once(
    display_zone: Callable[[str], None], caplog: pytest.LogCaptureFixture
) -> None:
    display_zone("Mars/Olympus_Mons")
    assert localtime.zone_name() == "UTC"
    assert localtime.show(WINTER) == "2026-11-12 16:01:15 UTC"
    assert localtime.show(SUMMER) == "2026-07-04 16:01:15 UTC"
    assert caplog.text.count("unknown timezone") == 1


def test_a_host_with_no_timezone_database_says_so_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def missing(key: str) -> zoneinfo.ZoneInfo:
        raise zoneinfo.ZoneInfoNotFoundError(key)

    monkeypatch.setattr(zoneinfo, "ZoneInfo", missing)
    # A private copy of the module, so the zone other tests configured is kept.
    spec = importlib.util.spec_from_file_location("localtime_copy", localtime.__file__)
    assert spec
    assert spec.loader
    fresh = importlib.util.module_from_spec(spec)
    # Importing loads no zone, so it has nothing to warn about.
    spec.loader.exec_module(fresh)
    assert "unknown timezone" not in caplog.text
    fresh.configure("America/Chicago")  # what create_app does
    assert fresh.show(WINTER) == "2026-11-12 16:01:15 UTC"
    assert fresh.zone_name() == "UTC"
    assert caplog.text.count("unknown timezone") == 1


def test_the_default_zone_is_used_when_none_was_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(localtime, "_configured", [])
    assert localtime.zone_name() == localtime.DEFAULT_ZONE
    assert localtime.show(WINTER) == "2026-11-12 10:01:15 CST"


def test_a_time_never_recorded_shows_as_nothing() -> None:
    assert localtime.show(None) == ""
