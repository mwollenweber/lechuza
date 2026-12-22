"""A street address to a latitude and longitude, for the camera forms.

The map needs coordinates, and coordinates are not what anyone knows a
place by, so the camera forms ask for a street address as well and keep
it with the camera (``camera.address``, shown to admins only). Turning one
into a point means asking a geocoder, and lechuza has none of its own: the
address is sent to the service named by ``LECHUZA_GEOCODER_URL``, the
search endpoint of a Nominatim server (https://nominatim.org). Unset,
which is the default, nothing is sent anywhere: the address is kept as
typed and the coordinates are an admin's to type.

The service is told the address an admin typed, the area the map opens on
(so a match near the deployment is preferred), and that the request comes
from lechuza. The address is not logged here; it is kept on the camera's
row, with the latitude and longitude, once the admin saves the form.

The public server at nominatim.openstreetmap.org has a usage policy:
https://operations.osmfoundation.org/policies/nominatim/. The parts this
module is responsible for are at most one request a second, a User-Agent
that names the application, no lookup that nobody asked for (one for each
new address an admin submits on a form, and none while they type),
and a way to stop using the service without a new release (unset the
variable). The policy also asks that no personal data be sent; whether a
camera's address is that is for whoever runs the site to decide.

The spacing between requests is kept in the API process's memory. The host
runs one API process, so that is the whole site's rate.

Calls block, so the async routes run them in the thread pool.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlencode, urlsplit

log = logging.getLogger(__name__)

USER_AGENT = "lechuza (+https://github.com/mwollenweber/lechuza)"
"""Names the application, as the usage policy asks, and nothing about the deployment."""

MIN_INTERVAL_S = 1.0
"""Seconds between requests; the public server's absolute maximum is one a second."""

MAX_WAIT_S = 3.0
"""Longest a lookup waits for its turn. Past it the lookup is refused, since the
request holds a page slot and a database connection meanwhile."""

TIMEOUT_S = 6.0
"""Seconds the service has to answer."""

MAX_ADDRESS = 200
"""Longest address sent, in characters."""

MAX_REPLY_BYTES = 64 * 1024
"""Most of an answer that is read; one match is a few hundred bytes."""

MAX_TEXT = 200
"""Longest place name or attribution line kept from an answer; both are shown on the form."""

NEAR_DEGREES = 0.5
"""Half the side of the box around the map's centre in which a match is preferred:
about 55 km north to south."""


class GeocodeError(ValueError):
    """An address that was not turned into coordinates. The message is shown on the form."""


@dataclass(frozen=True)
class Place:
    """Where the geocoder put an address."""

    lat: float
    lon: float
    name: str
    """The place as the geocoder names it, so an admin can tell a wrong match."""
    credit: str
    """The attribution the geocoder asks for, shown with the match."""


def _opener() -> urllib.request.OpenerDirector:
    """An opener for HTTP and HTTPS that follows no redirect.

    A redirect would send the address on to a host nobody configured, so
    the handler that follows them is left out and a 3xx answer reaches the
    caller as an HTTP error. A proxy named in the environment is still used.
    """
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        urllib.request.UnknownHandler(),
    ):
        opener.add_handler(handler)
    return opener


_OPENER = _opener()


def _send(request: urllib.request.Request, timeout: float) -> bytes:
    """Send ``request`` and return the start of the answer, one byte past the most that is read."""
    with _OPENER.open(request, timeout=timeout) as reply:
        body: bytes = reply.read(MAX_REPLY_BYTES + 1)
    return body


def _text(value: object) -> str:
    """A string from an answer, on one line and cut to ``MAX_TEXT``; ``""`` for anything else."""
    return " ".join(value.split())[:MAX_TEXT] if isinstance(value, str) else ""


def _read(raw: bytes) -> Place | None:
    """The first match in a Nominatim ``jsonv2`` answer, or ``None`` when it has none.

    Raises:
        ValueError: If the answer is not such a list, or its match has no
            usable latitude and longitude.
    """
    if len(raw) > MAX_REPLY_BYTES:
        raise ValueError("answer too long")
    matches = json.loads(raw)
    if not isinstance(matches, list):
        raise ValueError("answer is not a list")
    if not matches:
        return None
    match = matches[0]
    if not isinstance(match, dict):
        raise ValueError("match is not an object")
    try:
        lat, lon = float(match["lat"]), float(match["lon"])
    except (KeyError, TypeError) as exc:
        raise ValueError("match has no coordinates") from exc
    # A NaN fails both comparisons, so it is refused with the rest.
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("coordinates out of range")
    return Place(lat, lon, _text(match.get("display_name")), _text(match.get("licence")))


class Geocoder:
    """Looks addresses up at one Nominatim search endpoint, no faster than its policy allows.

    Safe to share between request threads.
    """

    def __init__(
        self,
        url: str | None,
        *,
        near: tuple[float, float] | None = None,
        send: Callable[[urllib.request.Request, float], bytes] = _send,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Set the service up.

        Args:
            url: The search endpoint (``Settings.geocoder_url``); ``None`` turns lookups off.
            near: Latitude and longitude that matches are preferred around.
            send: Sends a request and returns the answer's bytes; tests pass a stand-in.
            clock: Monotonic seconds.
            sleep: Waits that many seconds.
        """
        self._url = url
        self._near = near
        self._send = send
        self._clock = clock
        self._sleep = sleep
        self._next = -math.inf
        self._lock = threading.Lock()

    @property
    def host(self) -> str:
        """Name of the host addresses are sent to; ``""`` when lookups are off."""
        return (urlsplit(self._url).hostname or "") if self._url else ""

    def _turn(self) -> float | None:
        """Book the next free second; how long to wait for it, or ``None`` if that is too long."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            if start - now > MAX_WAIT_S:
                return None
            self._next = start + MIN_INTERVAL_S
            return start - now

    def _request(self, address: str) -> urllib.request.Request:
        params = {"q": address, "format": "jsonv2", "limit": "1"}
        if self._near is not None:
            lat, lon = self._near
            # x is longitude and y latitude. A boost, not a filter: an address
            # that names another city is still found there.
            params["viewbox"] = ",".join(
                f"{value:.4f}"
                for value in (
                    max(lon - NEAR_DEGREES, -180.0),
                    max(lat - NEAR_DEGREES, -90.0),
                    min(lon + NEAR_DEGREES, 180.0),
                    min(lat + NEAR_DEGREES, 90.0),
                )
            )
        # The scheme was checked when the settings were read: https only.
        return urllib.request.Request(  # noqa: S310
            f"{self._url}?{urlencode(params)}",
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            method="GET",
        )

    def lookup(self, address: str) -> Place:
        """Ask the service where ``address`` is.

        Blocks for as long as the service takes, up to ``TIMEOUT_S``, after
        waiting up to ``MAX_WAIT_S`` for a turn.

        Args:
            address: A street address as an admin typed it.

        Returns:
            The service's best match.

        Raises:
            GeocodeError: If lookups are off, the address is empty or too long,
                too many lookups are waiting, the service could not be asked
                or gave an answer that could not be read, or nothing matched.
        """
        address = " ".join(address.split())
        fallback = "type the latitude and longitude instead"
        if not self._url:
            raise GeocodeError(f"address: address lookup is not set up here; {fallback}")
        if not address:
            raise GeocodeError("address: type a street address to look up")
        if len(address) > MAX_ADDRESS:
            raise GeocodeError(f"address: at most {MAX_ADDRESS} characters")
        wait = self._turn()
        if wait is None:
            raise GeocodeError("address: other lookups are waiting; try again in a few seconds")
        if wait > 0:
            self._sleep(wait)
        # Nothing below logs or raises the address, or an exception that carries
        # the request's URL: the address is in its query string.
        try:
            place = _read(self._send(self._request(address), TIMEOUT_S))
        except urllib.error.HTTPError as exc:
            # Its answer is still open; nothing more is read from it.
            exc.close()
            log.warning("address lookup refused", extra={"geocoder": self.host, "status": exc.code})
            msg = f"address: {self.host} refused the lookup (HTTP {exc.code}); {fallback}"
            raise GeocodeError(msg) from None
        except (OSError, http.client.HTTPException) as exc:
            # No answer, or none that HTTP can read: DNS, TLS, a reset, a timeout,
            # a garbled status line or headers, a body cut short.
            log.warning(
                "address lookup failed", extra={"geocoder": self.host, "error": type(exc).__name__}
            )
            raise GeocodeError(f"address: {self.host} could not be reached; {fallback}") from None
        except ValueError, RecursionError:
            # Not JSON, not a list of matches, or nested past what the parser takes.
            log.warning("address lookup answer not understood", extra={"geocoder": self.host})
            msg = f"address: {self.host} gave an answer that could not be read; {fallback}"
            raise GeocodeError(msg) from None
        if place is None:
            msg = (
                f"address: {self.host} found no match; check the address, "
                f"add the city and state, or {fallback}"
            )
            raise GeocodeError(msg)
        log.info("address looked up", extra={"geocoder": self.host})
        return place
