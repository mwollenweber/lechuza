"""Address lookup for the camera forms: what the geocoder is sent, how often, and what is kept."""

# pylint: disable=redefined-outer-name

from __future__ import annotations

import http.client
import io
import json
import logging
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from api import geocode
from api.geocode import GeocodeError, Geocoder, Place
from api.settings import Settings, geocoder_url

URL = "https://geocoder.example/search"
ADDRESS = "1300 Perdido St, New Orleans, LA"
MATCH = {
    "lat": "29.9520",
    "lon": "-90.0768",
    "display_name": "1300, Perdido Street, New Orleans, Louisiana, 70112, United States",
    "licence": "Data © OpenStreetMap contributors, ODbL 1.0. http://osm.org/copyright",
}
VARIABLES_TF = Path(__file__).resolve().parents[2] / "infra" / "aws" / "terraform" / "variables.tf"


class Sender:
    """Stands in for the network: keeps each request and gives a canned answer."""

    def __init__(self, answer: object = None, error: Exception | None = None) -> None:
        self.answer = [MATCH] if answer is None else answer
        self.error = error
        self.requests: list[urllib.request.Request] = []
        self.timeouts: list[float] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> bytes:
        self.requests.append(request)
        self.timeouts.append(timeout)
        if self.error is not None:
            raise self.error
        if isinstance(self.answer, bytes):
            return self.answer
        return json.dumps(self.answer).encode()

    def asked(self) -> dict[str, list[str]]:
        """The query of the one request that was sent."""
        assert len(self.requests) == 1
        return parse_qs(urlsplit(self.requests[0].full_url).query)


class Clock:
    """Time that moves only when something sleeps, or a test says so."""

    def __init__(self, *, sleeping_passes_time: bool = True) -> None:
        self.now = 100.0
        self.slept: list[float] = []
        self._passes = sleeping_passes_time

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        if self._passes:
            self.now += seconds


def test_lookups_are_off_unless_an_endpoint_is_named() -> None:
    assert Settings.geocoder_url is None
    assert geocoder_url("") is None
    assert geocoder_url("  ") is None
    send = Sender()
    off = Geocoder(None, send=send)
    assert off.host == ""
    with pytest.raises(GeocodeError, match="not set up"):
        off.lookup(ADDRESS)
    assert not send.requests


def test_the_endpoint_is_an_https_search_url() -> None:
    public = "https://nominatim.openstreetmap.org/search"
    assert geocoder_url(f" {public} ") == public
    assert geocoder_url("https://geo.example:8443/nominatim/search") is not None
    for bad in (
        "http://nominatim.openstreetmap.org/search",  # the address would travel in the clear
        "https://nominatim.openstreetmap.org",  # the site, not its search endpoint
        "https://nominatim.openstreetmap.org/",
        f"{public}?format=json",
        f"{public}#results",
        "https://user:secret@geo.example/search",
        "https://a b/search",
        "nominatim.openstreetmap.org/search",
    ):
        with pytest.raises(ValueError, match="LECHUZA_GEOCODER_URL"):
            geocoder_url(bad)


def test_the_settings_read_it_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LECHUZA_SECRETS_ID", raising=False)
    monkeypatch.setenv("LECHUZA_GEOCODER_URL", URL)
    assert Settings.from_env().geocoder_url == URL
    # Compose passes an empty value when the variable is unset on the host.
    monkeypatch.setenv("LECHUZA_GEOCODER_URL", "")
    assert Settings.from_env().geocoder_url is None


def test_terraform_leaves_lookups_off_and_the_api_accepts_its_default() -> None:
    # On unless someone turned it off would send addresses nobody chose to send.
    block = VARIABLES_TF.read_text().split('variable "geocoder_url"', 1)[1].split("\n}", 1)[0]
    found = re.search(r'^\s*default\s*=\s*"([^"]*)"', block, re.MULTILINE)
    assert found is not None
    assert found.group(1) == ""
    assert geocoder_url(found.group(1)) is None


def test_a_lookup_sends_the_address_once_and_says_which_application_asks() -> None:
    send = Sender()
    place = Geocoder(URL, send=send).lookup(f"  {ADDRESS.replace(' ', '   ')}\n")
    assert place == Place(29.952, -90.0768, MATCH["display_name"], MATCH["licence"])
    assert len(send.requests) == 1
    request = send.requests[0]
    assert request.get_method() == "GET"
    assert request.full_url.split("?")[0] == URL
    # The address, how to answer, and one match: nothing about the site or its admin.
    assert send.asked() == {"q": [ADDRESS], "format": ["jsonv2"], "limit": ["1"]}
    assert request.get_header("User-agent") == geocode.USER_AGENT
    assert geocode.USER_AGENT.startswith("lechuza ")
    assert send.timeouts == [geocode.TIMEOUT_S]
    assert Geocoder(URL).host == "geocoder.example"


def test_a_match_near_the_map_centre_is_preferred_not_required() -> None:
    send = Sender()
    Geocoder(URL, near=(29.9511, -90.0715), send=send).lookup(ADDRESS)
    asked = send.asked()
    # Longitude first, then latitude: west, south, east, north.
    assert asked["viewbox"] == ["-90.5715,29.4511,-89.5715,30.4511"]
    assert "bounded" not in asked  # a filter would lose an address in another city
    corner = Sender()
    Geocoder(URL, near=(89.9, 179.9), send=corner).lookup(ADDRESS)
    assert corner.asked()["viewbox"] == ["179.4000,89.4000,180.0000,90.0000"]


def test_what_the_service_calls_the_place_is_kept_short_and_on_one_line() -> None:
    long = {**MATCH, "display_name": "Perdido\nStreet " + "x" * 500, "licence": 7}
    place = Geocoder(URL, send=Sender([long])).lookup(ADDRESS)
    assert place.name.startswith("Perdido Street xxx")
    assert len(place.name) == geocode.MAX_TEXT
    assert place.credit == ""
    bare = Geocoder(URL, send=Sender([{"lat": 29.952, "lon": -90.0768}])).lookup(ADDRESS)
    assert bare == Place(29.952, -90.0768, "", "")


def test_no_match_says_so_and_how_to_go_on() -> None:
    with pytest.raises(GeocodeError, match=r"geocoder\.example found no match.*city and state"):
        Geocoder(URL, send=Sender([])).lookup(ADDRESS)


@pytest.mark.parametrize(
    "answer",
    [
        b"<html>busy</html>",
        b"\xff\xfe",
        {"lat": "29.95", "lon": "-90.07"},  # an object, not a list of matches
        ["29.95,-90.07"],
        [{"lon": "-90.07"}],
        [{"lat": None, "lon": "-90.07"}],
        [{"lat": "north", "lon": "-90.07"}],
        [{"lat": "91", "lon": "-90.07"}],
        [{"lat": "29.95", "lon": "-190"}],
        [{"lat": "nan", "lon": "-90.07"}],
        [{"lat": "inf", "lon": "-90.07"}],
        b"[" + b" " * geocode.MAX_REPLY_BYTES + b"]",  # longer than is read
        b"[" * 60_000,  # nested past what the parser takes
    ],
)
def test_an_answer_that_is_not_a_place_is_refused(answer: object) -> None:
    with pytest.raises(GeocodeError, match="could not be read") as refused:
        Geocoder(URL, send=Sender(answer)).lookup(ADDRESS)
    assert ADDRESS not in str(refused.value)


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (urllib.error.HTTPError(f"{URL}?q=secret", 429, "Too Many", Message(), None), "HTTP 429"),
        (urllib.error.HTTPError(f"{URL}?q=secret", 302, "Found", Message(), None), "HTTP 302"),
        (urllib.error.URLError("name not known"), "could not be reached"),
        (TimeoutError("timed out"), "could not be reached"),
        (ConnectionResetError(), "could not be reached"),
        (http.client.IncompleteRead(b"[{", 500), "could not be reached"),
        (http.client.BadStatusLine("garbage"), "could not be reached"),
        (http.client.LineTooLong("header line"), "could not be reached"),
    ],
)
def test_a_service_that_refuses_or_is_down_is_named_and_the_address_stays_out_of_the_error(
    error: Exception, said: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    with pytest.raises(GeocodeError, match=said) as refused:
        Geocoder(URL, send=Sender(error=error)).lookup(ADDRESS)
    assert "geocoder.example" in str(refused.value)
    assert "type the latitude and longitude" in str(refused.value)
    # The exception that carries the request's URL is not chained to the one shown.
    assert refused.value.__cause__ is None
    assert refused.value.__suppress_context__
    assert _logged(caplog)
    assert ADDRESS not in _logged(caplog)
    assert "secret" not in _logged(caplog)


def test_a_refusal_closes_the_answer_it_came_with() -> None:
    class Answer(io.BytesIO):
        closed_by_lookup = False

        def close(self) -> None:
            Answer.closed_by_lookup = True
            super().close()

    error = urllib.error.HTTPError(URL, 503, "Busy", Message(), Answer(b"busy"))
    with pytest.raises(GeocodeError, match="HTTP 503"):
        Geocoder(URL, send=Sender(error=error)).lookup(ADDRESS)
    assert Answer.closed_by_lookup


def _logged(caplog: pytest.LogCaptureFixture) -> str:
    """Everything the records hold, the fields passed as ``extra`` included."""
    return "\n".join(repr(vars(record)) for record in caplog.records)


def test_neither_the_address_nor_the_place_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    Geocoder(URL, near=(29.9511, -90.0715), send=Sender()).lookup(ADDRESS)
    logged = _logged(caplog)
    assert "address looked up" in logged
    for kept_out in (ADDRESS, "Perdido", "29.952", "-90.0768"):
        assert kept_out not in logged


def test_an_empty_or_overlong_address_is_not_sent() -> None:
    send = Sender()
    geocoder = Geocoder(URL, send=send)
    with pytest.raises(GeocodeError, match="type a street address"):
        geocoder.lookup(" \n ")
    with pytest.raises(GeocodeError, match=f"at most {geocode.MAX_ADDRESS}"):
        geocoder.lookup("9" * (geocode.MAX_ADDRESS + 1))
    assert not send.requests
    geocoder.lookup("9" * geocode.MAX_ADDRESS)
    assert len(send.requests) == 1


def test_lookups_are_sent_at_least_a_second_apart() -> None:
    clock = Clock()
    sent: list[float] = []

    def send(_request: urllib.request.Request, _timeout: float) -> bytes:
        sent.append(clock.now)
        return json.dumps([MATCH]).encode()

    geocoder = Geocoder(URL, send=send, clock=clock, sleep=clock.sleep)
    for _ in range(3):
        geocoder.lookup(ADDRESS)
    assert clock.slept == [geocode.MIN_INTERVAL_S, geocode.MIN_INTERVAL_S]
    assert sent == [100.0, 101.0, 102.0]
    # Once a second has gone by, the next one goes out at once.
    clock.now += 5
    geocoder.lookup(ADDRESS)
    assert len(clock.slept) == 2
    assert sent[-1] == 107.0


def test_a_lookup_that_would_wait_too_long_is_refused_and_takes_no_turn() -> None:
    # Sleeping passes no time here: every lookup arrives at the same moment.
    clock = Clock(sleeping_passes_time=False)
    send = Sender()
    geocoder = Geocoder(URL, send=send, clock=clock, sleep=clock.sleep)
    for _ in range(4):
        geocoder.lookup(ADDRESS)
    assert clock.slept == [1.0, 2.0, 3.0]
    with pytest.raises(GeocodeError, match="waiting; try again"):
        geocoder.lookup(ADDRESS)
    assert len(send.requests) == 4
    # The refused one booked nothing: a second later the wait is three seconds again.
    clock.now += 1
    geocoder.lookup(ADDRESS)
    assert clock.slept[-1] == geocode.MAX_WAIT_S


class _Service(BaseHTTPRequestHandler):
    """A geocoder on the loopback: answers /search, redirects /moved and overflows /long."""

    seen: list[tuple[str, str]]

    def do_GET(self) -> None:  # pylint: disable=invalid-name  # the name http.server calls
        self.seen.append((self.path, self.headers.get("User-Agent", "")))
        body = json.dumps([MATCH]).encode()
        if self.path.startswith("/moved"):
            self.send_response(302)
            self.send_header("Location", "/search?" + urlsplit(self.path).query)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.startswith("/long"):
            body = b"[" + b" " * geocode.MAX_REPLY_BYTES + body[1:]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test run's output clear of access lines."""


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, list[tuple[str, str]]]]:
    """The loopback geocoder's base URL and the requests it has seen."""
    # A proxy named in the environment is not for the loopback.
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    seen: list[tuple[str, str]] = []
    handler = type("Handler", (_Service,), {"seen": seen})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_over_a_real_connection_the_address_arrives_with_lechuzas_name(
    service: tuple[str, list[tuple[str, str]]],
) -> None:
    base, seen = service
    place = Geocoder(f"{base}/search").lookup(ADDRESS)
    assert (place.lat, place.lon) == (29.952, -90.0768)
    ((path, agent),) = seen
    assert parse_qs(urlsplit(path).query)["q"] == [ADDRESS]
    assert agent == geocode.USER_AGENT


def test_a_redirect_is_not_followed_so_the_address_goes_to_no_other_place(
    service: tuple[str, list[tuple[str, str]]],
) -> None:
    base, seen = service
    with pytest.raises(GeocodeError, match="HTTP 302"):
        Geocoder(f"{base}/moved").lookup(ADDRESS)
    assert [path.split("?")[0] for path, _agent in seen] == ["/moved"]


def test_an_answer_longer_than_is_read_is_refused(
    service: tuple[str, list[tuple[str, str]]],
) -> None:
    base, _seen = service
    with pytest.raises(GeocodeError, match="could not be read"):
        Geocoder(f"{base}/long").lookup(ADDRESS)
