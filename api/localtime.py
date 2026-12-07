"""The timezone the pages show times in and the stats count days in.

Timestamps are stored in UTC. A camera stamps its frames with its own
wall clock, so a card that printed UTC beside the frame showed two
different times for one sighting, and a stats "day" that turned over at
UTC midnight split one local evening across two days. Everything a page
shows goes through here instead.

The zone is ``Settings.timezone`` (``LECHUZA_TIMEZONE``, an IANA name
such as ``America/Chicago``). ``create_app`` hands it to ``configure``
once at startup, where a name that cannot be loaded is reported once; the
stats queries and the template filter, which are not handed the
settings, read it from here. Its default, ``DEFAULT_ZONE``, is the zone
of the deployment's cameras, the same assumption ``HIDDEN_LOCATION`` in
``api.routes.ui`` already makes.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

log = logging.getLogger(__name__)

DEFAULT_ZONE = "America/Chicago"
DEFAULT_FORMAT = "%Y-%m-%d %H:%M:%S %Z"


_configured: list[tuple[tzinfo, str]] = []
"""The zone and its name once ``configure`` has run; empty before, so importing loads nothing."""


def configure(name: str = DEFAULT_ZONE) -> tuple[tzinfo, str]:
    """Set the display timezone, or UTC when ``name`` cannot be loaded.

    Args:
        name: An IANA timezone name, ``Settings.timezone`` at startup.

    Returns:
        The zone now in use and the name Postgres knows it by.
    """
    try:
        loaded: tuple[tzinfo, str] = ZoneInfo(name), name
    except ZoneInfoNotFoundError, ValueError:
        # A typo, or a host with no timezone database. Pages that say UTC
        # and mean it are better than an API that does not start.
        log.warning("unknown timezone, showing UTC", extra={"timezone": name})
        loaded = UTC, "UTC"
    _configured[:] = [loaded]
    return loaded


def _current() -> tuple[tzinfo, str]:
    # Code that runs without create_app, a test or a script, gets the default.
    return _configured[0] if _configured else configure()


def zone() -> tzinfo:
    """The display timezone, or UTC when the configured one could not be loaded."""
    return _current()[0]


def zone_name() -> str:
    """The display timezone's name as Postgres takes it in ``timezone(name, ts)``."""
    return _current()[1]


def abbreviation(at: datetime | None = None) -> str:
    """The zone's short name at ``at`` (now by default), such as ``CST`` or ``CDT``."""
    moment = at or datetime.now(tz=UTC)
    return moment.astimezone(zone()).tzname() or zone_name()


def show(value: datetime | None, fmt: str = DEFAULT_FORMAT) -> str:
    """Format a stored time in the display timezone.

    Args:
        value: A timezone-aware time, or ``None`` for a time never recorded.
        fmt: A ``strftime`` format; ``%Z`` gives the zone's short name.

    Returns:
        The formatted local time, or an empty string for ``None``.
    """
    if value is None:
        return ""
    return value.astimezone(zone()).strftime(fmt)
