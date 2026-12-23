"""Sign in to a Ring account, list its cameras, and ask for a live-view ticket.

Signing in exchanges the account's email, password and verification code
for a refresh token; the password is used for that one request and is never
kept. Ring issues a new refresh token each time an access token is made, so
whoever holds the grant must save every new one (``TokenProvider.on_rotate``).

Calls block, so async callers should run them with asyncio.to_thread.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

from common.nest.http import HttpError, request_json

log = logging.getLogger(__name__)

OAUTH_URL: Final = "https://oauth.ring.com/oauth/token"
CLIENT_ID: Final = "ring_official_android"
"""The OAuth client of Ring's Android app; Ring issues no client IDs of its own to others."""
API_BASE: Final = "https://api.ring.com/clients_api"
APP_API_BASE: Final = "https://prd-api-us.prd.rings.solutions/api/v1"
SIGNALLING_URL: Final = "wss://api.prod.signalling.ring.devices.a2z.com:443/ws"
USER_AGENT: Final = "android:com.ringapp"
"""Ring's signalling server closes a socket that sends no User-Agent."""
API_VERSION: Final = "11"
DEVICE_MODEL: Final = "lechuza"
"""What this client is called under Authorized Client Devices in Ring's Control Center."""

CAMERA_GROUPS: Final = ("doorbots", "authorized_doorbots", "stickup_cams")
"""The lists of ``ring_devices`` that hold cameras: doorbells, doorbells shared
with the account, and every other camera. Chimes and alarm parts are left out."""
SHARED_GROUP: Final = "authorized_doorbots"

# Refresh this many seconds before the access token's stated expiry.
EXPIRY_MARGIN_SECONDS: Final = 60
_REFUSED_GRANT: Final = frozenset({400, 401})

Requester = Callable[..., dict[str, Any]]


class RingError(RuntimeError):
    """Ring answered with something this client cannot use."""


class RingAuthError(RingError):
    """Ring refused a sign-in, or no longer accepts the saved grant."""


class GrantRefusedError(RingAuthError):
    """Ring refused the refresh token: the account must be connected again."""


class TwoFactorRequiredError(RingAuthError):
    """Ring wants the account's verification code before it signs anyone in.

    Attributes:
        how: Where the code is, in words: ``sent by sms to ...`` or
            ``from your authenticator app``.
    """

    def __init__(self, how: str) -> None:
        super().__init__(f"Ring asks for the verification code {how}")
        self.how = how


class AccessTokens(Protocol):
    """Anything that hands out a current bearer token for Ring's API."""

    def access_token(self) -> str:
        """Return a token valid for at least the next minute."""

    def invalidate(self) -> None:
        """Forget the current token, which Ring just refused."""


@dataclass(frozen=True, slots=True)
class RingDevice:
    """A camera or doorbell on a Ring account.

    Attributes:
        device_id: Ring's number for the device, as text; live view names it.
        name: What the owner called it in the Ring app.
        kind: Ring's model code, for example ``stickup_cam_v4``.
        battery: Whether it reports a battery. A camera on battery wakes for
            every live view and is drained by a constant one.
        online: Whether Ring can reach it.
        shared: Whether another account owns it and shares it with this one.
    """

    device_id: str
    name: str
    kind: str
    battery: bool = False
    online: bool = True
    shared: bool = False


@dataclass(frozen=True, slots=True)
class LiveView:
    """What one live view needs: the camera to ask for, and a ticket to ask with.

    Attributes:
        device_id: Ring's number for the camera.
        ticket: Opens Ring's signalling socket; a secret, left out of ``repr``.
    """

    device_id: str
    ticket: str = field(repr=False)


def _two_factor_prompt(body: str) -> str:
    """Where Ring says the verification code is, from the body of its 412."""
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return "Ring sent you"
    state = str(data.get("tsv_state") or "")
    if state == "totp":
        return "from your authenticator app"
    phone = str(data.get("phone") or "")
    if state and phone:
        return f"sent by {state} to {phone}"
    return "Ring sent you"


def _grant_headers(hardware_id: str, code: str = "") -> dict[str, str]:
    return {
        "User-Agent": USER_AGENT,
        "hardware_id": hardware_id,
        "2fa-support": "true",
        "2fa-code": code,
    }


def sign_in(
    email: str,
    password: str,
    hardware_id: str,
    code: str = "",
    requester: Requester = request_json,
) -> str:
    """Exchange an account's email, password and verification code for a refresh token.

    Every Ring account has two-step verification. A first call without a
    code makes Ring send one (or names the authenticator app) and raises
    :class:`TwoFactorRequiredError`; a second call with the code signs in.

    Args:
        email: The Ring account's email address.
        password: Its password; sent to Ring once and not kept.
        hardware_id: A UUID that names this client to Ring; the same one must
            be sent with the code and with every later refresh.
        code: The verification code, once Ring has asked for it.
        requester: HTTP function, injectable for tests.

    Returns:
        The refresh token.

    Raises:
        TwoFactorRequiredError: If Ring wants a verification code.
        RingAuthError: If Ring refuses the sign-in or cannot be reached. The
            message never holds the password or the code.
    """
    try:
        body = requester(
            "POST",
            OAUTH_URL,
            headers=_grant_headers(hardware_id, code),
            json_body={
                "client_id": CLIENT_ID,
                "scope": "client",
                "grant_type": "password",
                "username": email,
                "password": password,
            },
        )
    except HttpError as exc:
        raise _sign_in_error(exc) from None
    token = body.get("refresh_token")
    if not token:
        raise RingAuthError("Ring signed in but returned no refresh token")
    return str(token)


def _sign_in_error(exc: HttpError) -> RingAuthError:
    """What a refused sign-in means, without anything the person typed."""
    if exc.status == 412:
        return TwoFactorRequiredError(_two_factor_prompt(exc.body))
    if exc.status == 400 and exc.reason.startswith("Verification Code"):
        return RingAuthError("Ring did not accept that verification code; ask for a new one")
    if exc.status == 429:
        return RingAuthError(
            "Ring is refusing sign-ins for now (too many attempts); wait ten minutes"
        )
    if exc.status in _REFUSED_GRANT:
        return RingAuthError("Ring did not accept that email and password")
    if exc.status == 0:
        return RingAuthError("Ring could not be reached; try again")
    return RingAuthError(f"Ring refused the sign-in (HTTP {exc.status})")


class TokenProvider:
    """Caches an access token and makes a new one from the refresh token when it expires.

    Ring answers each refresh with a new refresh token and stops accepting
    the old one soon after, so ``on_rotate`` is called with every new one
    for the holder to save.

    Thread-safe, because API requests run in worker threads.

    Args:
        refresh_token: The grant from :func:`sign_in`, or the last rotated one.
        hardware_id: The UUID the grant was made with.
        on_rotate: Called with each new refresh token, while the provider is
            locked. An exception from it is logged and the token kept in memory.
        requester: HTTP function, injectable for tests.
        clock: Monotonic clock, injectable for tests.
    """

    def __init__(
        self,
        refresh_token: str,
        hardware_id: str,
        *,
        on_rotate: Callable[[str], None] | None = None,
        requester: Requester = request_json,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._refresh_token = refresh_token
        self._hardware_id = hardware_id
        self._on_rotate = on_rotate
        self._requester = requester
        self._clock = clock
        self._lock = threading.Lock()
        self._access_token = ""
        self._expires_at = 0.0

    def __repr__(self) -> str:
        """Return a representation without any token material."""
        return f"TokenProvider(hardware_id={self._hardware_id!r})"

    @property
    def refresh_token(self) -> str:
        """The refresh token in use now."""
        with self._lock:
            return self._refresh_token

    def access_token(self) -> str:
        """Return a valid access token, making a new one if it is missing or about to expire.

        Returns:
            Bearer token for Ring's API.

        Raises:
            GrantRefusedError: If Ring no longer accepts the grant.
            RingError: If Ring's answer holds no token.
            common.nest.http.HttpError: If Ring cannot be reached or fails otherwise.
        """
        with self._lock:
            if not (self._access_token and self._clock() < self._expires_at):
                self._refresh_locked()
            return self._access_token

    def invalidate(self) -> None:
        """Forget the access token, so the next call makes a new one."""
        with self._lock:
            self._access_token = ""

    def _refresh_locked(self) -> None:
        try:
            body = self._requester(
                "POST",
                OAUTH_URL,
                headers=_grant_headers(self._hardware_id),
                json_body={
                    "client_id": CLIENT_ID,
                    "scope": "client",
                    "grant_type": "refresh_token",
                    "refresh_token": self._refresh_token,
                },
            )
        except HttpError as exc:
            if exc.status in _REFUSED_GRANT:
                raise GrantRefusedError("Ring no longer accepts the saved sign-in") from None
            raise
        token = body.get("access_token")
        if not token:
            raise RingError("Ring's token refresh returned no access token")
        lifetime = int(body.get("expires_in", 3600))
        self._access_token = str(token)
        self._expires_at = self._clock() + max(lifetime - EXPIRY_MARGIN_SECONDS, 0)
        rotated = str(body.get("refresh_token") or "")
        if rotated and rotated != self._refresh_token:
            self._refresh_token = rotated
            self._rotated(rotated)
        log.debug("refreshed ring access token, valid for %ss", lifetime)

    def _rotated(self, token: str) -> None:
        if self._on_rotate is None:
            return
        try:
            self._on_rotate(token)
        except Exception:  # pylint: disable=broad-exception-caught
            # Kept in memory, so streaming goes on; a restart before the next
            # rotation is saved would need the account connected again.
            log.exception("ring refresh token rotated but could not be saved")


def parse_devices(body: dict[str, Any]) -> list[RingDevice]:
    """The cameras in a ``ring_devices`` response, in Ring's order.

    Args:
        body: The decoded response: lists of devices by group.

    Returns:
        Every doorbell and camera with a usable id; other devices are left out.
    """
    found: list[RingDevice] = []
    for group in CAMERA_GROUPS:
        entries = body.get(group)
        for raw in entries if isinstance(entries, list) else []:
            if not isinstance(raw, dict) or not str(raw.get("id") or "").isdigit():
                continue
            alerts = raw.get("alerts")
            connection = alerts.get("connection") if isinstance(alerts, dict) else None
            found.append(
                RingDevice(
                    device_id=str(raw["id"]),
                    name=str(raw.get("description") or raw["id"]),
                    kind=str(raw.get("kind") or ""),
                    battery=raw.get("battery_life") is not None,
                    online=connection != "offline",
                    shared=group == SHARED_GROUP,
                )
            )
    return found


class RingClient:
    """Blocking client for the Ring calls lechuza needs: the cameras and a live-view ticket.

    Args:
        tokens: Source of bearer tokens.
        hardware_id: The UUID the grant was made with.
        requester: HTTP function, injectable for tests.
    """

    def __init__(
        self, tokens: AccessTokens, hardware_id: str, requester: Requester = request_json
    ) -> None:
        self._tokens = tokens
        self._hardware_id = hardware_id
        self._requester = requester
        self._lock = threading.Lock()
        self._session_made = False

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._tokens.access_token()}",
            "User-Agent": USER_AGENT,
            "hardware_id": self._hardware_id,
        }

    def _request(
        self, method: str, url: str, json_body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """One authorized call; a token Ring refuses early is replaced and the call made again."""
        try:
            return self._requester(method, url, headers=self._headers(), json_body=json_body)
        except HttpError as exc:
            if exc.status != 401:
                raise
        self._tokens.invalidate()
        return self._requester(method, url, headers=self._headers(), json_body=json_body)

    def _session(self) -> None:
        """Register this client with Ring once, as its apps do before any other call."""
        with self._lock:
            if self._session_made:
                return
            self._request(
                "POST",
                f"{API_BASE}/session",
                {
                    "device": {
                        "hardware_id": self._hardware_id,
                        "metadata": {"api_version": API_VERSION, "device_model": DEVICE_MODEL},
                        "os": "android",
                    }
                },
            )
            self._session_made = True

    def devices(self) -> list[RingDevice]:
        """Every camera and doorbell on the account, and those shared with it.

        Raises:
            GrantRefusedError: If Ring no longer accepts the grant.
            common.nest.http.HttpError: If Ring refuses or cannot be reached.
        """
        self._session()
        return parse_devices(self._request("GET", f"{API_BASE}/ring_devices"))

    def ticket(self) -> str:
        """A ticket that opens Ring's signalling socket, where live views are set up.

        The ticket is for the whole account: Ring does not issue one for a
        single camera.

        Raises:
            GrantRefusedError: If Ring no longer accepts the grant.
            RingError: If Ring's answer holds no ticket.
            common.nest.http.HttpError: If Ring refuses or cannot be reached.
        """
        self._session()
        body = self._request("POST", f"{APP_API_BASE}/clap/ticket/request/signalsocket", {})
        ticket = body.get("ticket")
        if not ticket:
            raise RingError("Ring returned no live-view ticket")
        return str(ticket)


def signalling_url(ticket: str, client_id: str) -> str:
    """The address of Ring's signalling socket for one live view.

    Args:
        ticket: From :meth:`RingClient.ticket`; a secret, so the result must
            not be logged.
        client_id: A fresh UUID for this connection.

    Returns:
        The ``wss://`` URL to connect to.
    """
    query = urllib.parse.urlencode(
        {
            "api_version": "4.0",
            "auth_type": "ring_solutions",
            "client_id": f"ring_site-{client_id}",
            "token": ticket,
        }
    )
    return f"{SIGNALLING_URL}?{query}"
