"""Tests for the Ring client: sign-in, token rotation, the camera list and tickets."""

# pylint: disable=unused-argument

from __future__ import annotations

import json
import urllib.parse
from typing import Any

import pytest

from common.nest.http import HttpError
from common.ring import client as ring
from common.ring.client import (
    GrantRefusedError,
    LiveView,
    RingAuthError,
    RingClient,
    RingError,
    TokenProvider,
    TwoFactorRequiredError,
)

Call = tuple[str, str, dict[str, Any]]


class FakeRing:
    """Stands in for Ring's HTTP endpoints; answers by URL and records every call."""

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.errors: list[HttpError] = []
        """Raised by the next calls, whatever they ask for."""
        self.api_errors: list[HttpError] = []
        """Raised by the next calls that are not to the token endpoint."""
        self.refuse_grant = False
        """Whether the token endpoint refuses the refresh token."""
        self.refreshes = 0
        self.devices: dict[str, Any] = {
            "doorbots": [
                {
                    "id": 111,
                    "description": "Front door",
                    "kind": "doorbell_v4",
                    "battery_life": 80,
                    "alerts": {"connection": "online"},
                }
            ],
            "authorized_doorbots": [{"id": 222, "description": "Mum's door", "kind": "lpd_v2"}],
            "stickup_cams": [
                {
                    "id": 333,
                    "description": "Driveway",
                    "kind": "stickup_cam_v4",
                    "battery_life": None,
                    "alerts": {"connection": "offline"},
                },
                {"description": "no id"},
            ],
            "chimes": [{"id": 444, "description": "Hall chime", "kind": "chime"}],
        }

    def __call__(self, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((method, url, kwargs))
        if self.errors:
            raise self.errors.pop(0)
        if self.api_errors and url != ring.OAUTH_URL:
            raise self.api_errors.pop(0)
        if url == ring.OAUTH_URL:
            if kwargs["json_body"]["grant_type"] == "password":
                return {"access_token": "access-0", "refresh_token": "grant-0", "expires_in": 3600}
            if self.refuse_grant:
                raise HttpError(401, "invalid_grant", "token is invalid or expired")
            self.refreshes += 1
            return {
                "access_token": f"access-{self.refreshes}",
                "refresh_token": f"grant-{self.refreshes}",
                "expires_in": 3600,
            }
        if url.endswith("/ring_devices"):
            return self.devices
        if url.endswith("/signalsocket"):
            return {"ticket": "ticket-1"}
        return {}

    def paths(self) -> list[str]:
        return [urllib.parse.urlsplit(url).path for _, url, _ in self.calls]


# -- signing in -----------------------------------------------------------------


def test_sign_in_returns_the_refresh_token() -> None:
    fake = FakeRing()
    token = ring.sign_in("me@example.com", "hunter2", "hw-1", "123456", requester=fake)
    assert token == "grant-0"
    method, url, kwargs = fake.calls[0]
    assert (method, url) == ("POST", ring.OAUTH_URL)
    assert kwargs["json_body"] == {
        "client_id": "ring_official_android",
        "scope": "client",
        "grant_type": "password",
        "username": "me@example.com",
        "password": "hunter2",
    }
    assert kwargs["headers"]["hardware_id"] == "hw-1"
    assert kwargs["headers"]["2fa-support"] == "true"
    assert kwargs["headers"]["2fa-code"] == "123456"
    assert "hunter2" not in url


@pytest.mark.parametrize(
    ("body", "how"),
    [
        ({"tsv_state": "sms", "phone": "+1xxxxxxxx89"}, "sent by sms to +1xxxxxxxx89"),
        ({"tsv_state": "totp"}, "from your authenticator app"),
        ({"error": "Verification Code required", "tsv_state": "email", "phone": ""}, "Ring sent"),
        ("not json", "Ring sent you"),
    ],
)
def test_sign_in_says_where_the_verification_code_is(body: object, how: str) -> None:
    fake = FakeRing()
    raw = body if isinstance(body, str) else json.dumps(body)
    fake.errors.append(HttpError(412, "", "", raw))
    with pytest.raises(TwoFactorRequiredError) as caught:
        ring.sign_in("me@example.com", "hunter2", "hw-1", requester=fake)
    assert how in caught.value.how
    assert how in str(caught.value)
    assert fake.calls[0][2]["headers"]["2fa-code"] == ""


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (HttpError(400, "Verification Code is invalid or expired", ""), "verification code"),
        (HttpError(401, "invalid_grant", "bad credentials"), "email and password"),
        (HttpError(400, "invalid_grant", ""), "email and password"),
        (HttpError(429, "", "slow down"), "too many attempts"),
        (HttpError(0, "NETWORK_ERROR", "POST /oauth/token: timed out"), "could not be reached"),
        (HttpError(503, "", "down"), "HTTP 503"),
    ],
)
def test_a_refused_sign_in_says_why_and_repeats_nothing_typed(
    error: HttpError, message: str
) -> None:
    fake = FakeRing()
    fake.errors.append(error)
    with pytest.raises(RingAuthError, match=message) as caught:
        ring.sign_in("me@example.com", "hunter2", "hw-1", "123456", requester=fake)
    assert not isinstance(caught.value, TwoFactorRequiredError)
    assert "hunter2" not in str(caught.value)
    assert "123456" not in str(caught.value)
    assert caught.value.__cause__ is None  # the HTTP error may quote the request


def test_sign_in_without_a_refresh_token_fails() -> None:
    with pytest.raises(RingAuthError, match="no refresh token"):
        ring.sign_in("me@example.com", "pw", "hw-1", requester=lambda *a, **k: {})


# -- tokens ---------------------------------------------------------------------


def test_each_refresh_hands_the_new_refresh_token_to_its_holder() -> None:
    fake = FakeRing()
    now = [0.0]
    saved: list[str] = []
    tokens = TokenProvider(
        "grant-0", "hw-1", on_rotate=saved.append, requester=fake, clock=lambda: now[0]
    )
    assert tokens.access_token() == "access-1"
    assert tokens.access_token() == "access-1"  # cached
    assert fake.refreshes == 1
    assert fake.calls[0][2]["json_body"]["refresh_token"] == "grant-0"
    assert fake.calls[0][2]["headers"]["hardware_id"] == "hw-1"
    now[0] = 3600 - ring.EXPIRY_MARGIN_SECONDS + 1
    assert tokens.access_token() == "access-2"
    assert fake.calls[1][2]["json_body"]["refresh_token"] == "grant-1"
    assert saved == ["grant-1", "grant-2"]
    assert tokens.refresh_token == "grant-2"
    tokens.invalidate()
    assert tokens.access_token() == "access-3"
    assert "grant" not in repr(tokens)
    assert "access" not in repr(tokens)


def test_a_rotation_that_cannot_be_saved_keeps_the_token_in_use() -> None:
    def failing(token: str) -> None:
        raise RuntimeError("secrets manager is down")

    fake = FakeRing()
    tokens = TokenProvider("grant-0", "hw-1", on_rotate=failing, requester=fake)
    assert tokens.access_token() == "access-1"
    assert tokens.refresh_token == "grant-1"


@pytest.mark.parametrize("status", [400, 401])
def test_a_refused_grant_is_told_apart_from_an_outage(status: int) -> None:
    fake = FakeRing()
    fake.errors.append(HttpError(status, "invalid_grant", "token expired"))
    tokens = TokenProvider("grant-0", "hw-1", requester=fake)
    with pytest.raises(GrantRefusedError):
        tokens.access_token()
    fake.errors.append(HttpError(503, "", "down"))
    with pytest.raises(HttpError):
        tokens.access_token()
    with pytest.raises(RingError, match="no access token"):
        TokenProvider("grant-0", "hw-1", requester=lambda *a, **k: {}).access_token()


# -- cameras and tickets ----------------------------------------------------------


def _client(fake: FakeRing) -> RingClient:
    return RingClient(TokenProvider("grant-0", "hw-1", requester=fake), "hw-1", requester=fake)


def test_devices_lists_cameras_and_doorbells_only() -> None:
    fake = FakeRing()
    devices = _client(fake).devices()
    assert [(d.device_id, d.name, d.kind) for d in devices] == [
        ("111", "Front door", "doorbell_v4"),
        ("222", "Mum's door", "lpd_v2"),
        ("333", "Driveway", "stickup_cam_v4"),
    ]
    assert [d.battery for d in devices] == [True, False, False]
    assert [d.online for d in devices] == [True, True, False]
    assert [d.shared for d in devices] == [False, True, False]
    assert not ring.parse_devices({"doorbots": "nonsense", "stickup_cams": [7, {"id": "x"}]})


def test_the_client_registers_once_and_sends_the_token_as_a_header() -> None:
    fake = FakeRing()
    client = _client(fake)
    client.devices()
    assert client.ticket() == "ticket-1"
    assert fake.paths() == [
        "/oauth/token",
        "/clients_api/session",
        "/clients_api/ring_devices",
        "/api/v1/clap/ticket/request/signalsocket",
    ]
    session = fake.calls[1][2]
    assert session["headers"]["Authorization"] == "Bearer access-1"
    assert session["json_body"]["device"]["hardware_id"] == "hw-1"
    for _, url, _ in fake.calls:
        assert "access-1" not in url


def test_a_token_ring_refuses_early_is_replaced_once() -> None:
    fake = FakeRing()
    client = _client(fake)
    client.devices()
    fake.api_errors.append(HttpError(401, "", "expired"))
    assert client.ticket() == "ticket-1"
    assert fake.refreshes == 2
    assert fake.calls[-1][2]["headers"]["Authorization"] == "Bearer access-2"
    fake.api_errors.extend([HttpError(401, "", "no"), HttpError(401, "", "still no")])
    with pytest.raises(HttpError):
        client.ticket()
    assert fake.refreshes == 3  # one new token, not one for every refusal


def test_a_missing_ticket_is_an_error() -> None:
    tokens = TokenProvider("grant-0", "hw-1", requester=FakeRing())
    empty = RingClient(tokens, "hw-1", requester=lambda *a, **k: {})
    with pytest.raises(RingError, match="no live-view ticket"):
        empty.ticket()


def test_signalling_url_holds_the_ticket_and_live_view_hides_it() -> None:
    url = ring.signalling_url("tick et&1", "abc")
    parts = urllib.parse.urlsplit(url)
    assert (parts.scheme, parts.path) == ("wss", "/ws")
    assert urllib.parse.parse_qs(parts.query) == {
        "api_version": ["4.0"],
        "auth_type": ["ring_solutions"],
        "client_id": ["ring_site-abc"],
        "token": ["tick et&1"],
    }
    assert "ticket-1" not in repr(LiveView("12345", "ticket-1"))
