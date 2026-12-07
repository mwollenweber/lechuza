"""Tests for JSON logging and secret redaction."""

from __future__ import annotations

import json
import logging

from edge.logsetup import JsonFormatter, RedactingFilter, TextFormatter, configure_logging


def _record(msg: str, *args: object, **extra: object) -> logging.LogRecord:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, msg, args or None, None)
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_json_formatter_includes_extras() -> None:
    line = JsonFormatter().format(_record("hello %s", "world", camera="front", bytes=12))
    payload = json.loads(line)
    assert payload["msg"] == "hello world"
    assert payload["camera"] == "front"
    assert payload["bytes"] == 12
    assert payload["level"] == "INFO"
    assert payload["ts"].endswith("+00:00")


def test_redacting_filter_scrubs_message_args_and_extras() -> None:
    flt = RedactingFilter(["hunter2", ""])
    record = _record("pw=%s", "hunter2", url="rtsp://u:hunter2@cam/x")
    assert flt.filter(record)
    assert "hunter2" not in record.getMessage()
    assert record.__dict__["url"] == "rtsp://u:***@cam/x"


def test_text_formatter_appends_extras() -> None:
    out = TextFormatter().format(_record("msg", camera="front"))
    assert out.endswith("msg camera=front")


def test_configure_logging_quiets_httpx() -> None:
    configure_logging("DEBUG", json_lines=True)
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger().level == logging.DEBUG
