"""Logging configuration: JSON lines, with secret values redacted.

Log records carry ids and counters, never credentials, plate text, subject
names, or image bytes. The redacting filter is a backstop for the first of
those: any configured secret value that reaches a message is replaced.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterable
from datetime import UTC, datetime

_STANDARD_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {
    "message",
    "asctime",
    "taskName",
}


class RedactingFilter(logging.Filter):
    """Replace known secret values in log messages and arguments with ``***``.

    Args:
        secrets: Values to redact. Empty strings are ignored.
    """

    def __init__(self, secrets: Iterable[str]) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s]

    def add(self, secrets: Iterable[str]) -> None:
        """Redact these values too, from now on."""
        known = set(self._secrets)
        # A new list, not an append: a record being scrubbed keeps reading the old one.
        self._secrets = self._secrets + [s for s in secrets if s and s not in known]

    def _scrub(self, value: object) -> object:
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, "***")
        return value

    def filter(self, record: logging.LogRecord) -> bool:
        """Scrub the record in place; always lets it through."""
        if not self._secrets:
            return True
        record.msg = self._scrub(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(self._scrub(a) for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: self._scrub(v) for k, v in record.args.items()}
        for key, value in list(record.__dict__.items()):
            if key not in _STANDARD_ATTRS:
                setattr(record, key, self._scrub(value))
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with any ``extra`` fields included."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise the record as one JSON object."""
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(
            {
                key: value
                for key, value in record.__dict__.items()
                if key not in _STANDARD_ATTRS and not key.startswith("_")
            }
        )
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class TextFormatter(logging.Formatter):
    """Human-readable single-line format that still shows ``extra`` fields."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        """Format the record and append ``key=value`` extras."""
        base = super().format(record)
        extras = {
            k: v
            for k, v in record.__dict__.items()
            if k not in _STANDARD_ATTRS and not k.startswith("_")
        }
        if extras:
            base += " " + " ".join(f"{k}={v}" for k, v in extras.items())
        return base


_late: list[str] = []
"""Values to redact that arrived after start-up, kept for a handler installed later."""


def redact(secrets: Iterable[str]) -> None:
    """Keep these values out of the log from now on.

    A worker is sent its cameras' sign-ins while it runs, after the log was
    set up. They are added to every redacting filter already installed.
    """
    new = [s for s in secrets if s and s not in _late]
    if not new:
        return
    _late.extend(new)
    for handler in logging.getLogger().handlers:
        for installed in handler.filters:
            if isinstance(installed, RedactingFilter):
                installed.add(new)


def configure_logging(
    level: str = "INFO", *, json_lines: bool = True, secrets: Iterable[str] = ()
) -> None:
    """Install a single stderr handler on the root logger.

    Args:
        level: Root log level name.
        json_lines: Emit JSON lines when true, plain text otherwise.
        secrets: Values that must never appear in output.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if json_lines else TextFormatter())
    handler.addFilter(RedactingFilter([*secrets, *_late]))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    # httpx logs every request at INFO; the adapter already logs outcomes, so
    # only its warnings and errors are worth the uplink.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # At DEBUG websockets logs each handshake's URL, which for Ring holds the
    # live-view ticket, and every message.
    logging.getLogger("websockets").setLevel(logging.WARNING)
