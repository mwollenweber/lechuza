"""Writes must come from this site: Origin decides, Referer stands in, neither is refused."""

from __future__ import annotations

import pytest
from fastapi import Request

from api import csrf, users


def _request(method: str, path: str, **headers: str) -> Request:
    raw = [(b"host", b"lechuza.example.org")]
    raw += [(k.replace("_", "-").encode(), v.encode()) for k, v in headers.items()]
    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": raw,
            "client": ("203.0.113.9", 1234),
        }
    )


@pytest.mark.parametrize(
    ("headers", "same"),
    [
        ({"origin": "https://lechuza.example.org"}, True),
        ({"origin": "https://retina.example.org"}, False),  # a sibling subdomain
        ({"origin": "https://lechuza.example.org.evil.test"}, False),
        ({"origin": "null"}, False),
        ({"referer": "https://lechuza.example.org/timeline"}, True),
        ({"referer": "https://example.org/"}, False),
        ({}, False),  # no Origin and no Referer: refused, unlike before
        # Origin decides when present, even against a same-host Referer.
        ({"origin": "https://evil.test", "referer": "https://lechuza.example.org/"}, False),
    ],
)
def test_same_origin(headers: dict[str, str], same: bool) -> None:
    assert users.same_origin(_request("POST", "/login", **headers)) is same


def test_reads_and_the_agent_api_are_not_checked() -> None:
    assert not csrf.refused(_request("GET", "/timeline", origin="https://evil.test"))
    assert not csrf.refused(_request("HEAD", "/"))
    assert not csrf.refused(_request("POST", "/v1/agent/events"))
    assert csrf.refused(_request("POST", "/logout"))
    assert csrf.refused(_request("POST", "/login", origin="https://retina.example.org"))
    assert not csrf.refused(_request("POST", "/login", origin="https://lechuza.example.org"))
