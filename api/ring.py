"""The Ring account: its grant in Secrets Manager, and live-view tickets for the edge.

An admin signs in to Ring in the UI with the account's email, password and
verification code. The password is sent to Ring once and never kept. What
Ring returns, a refresh token, is kept in one Secrets Manager secret
(``lechuza/ring`` unless ``RING_SECRET_ID`` says otherwise), never in the
database or a file. Ring replaces the refresh token each time an access
token is made from it, so the secret is rewritten about once an hour while
a Ring camera runs.

Only the API reads that secret, and no Ring token ever leaves the API. A
Ring token can do whatever the Ring app can: change settings, read
recordings, and more than cameras on an account with an alarm. The edge gets
a ticket instead (``/v1/agent/ring/{camera_id}/live``): it opens Ring's
signalling socket, where a live view is set up, and nothing else. Video then
flows from Ring to the edge directly.

Ring issues a ticket for the whole account, not for one camera. See
``docs/DECISIONS.md`` for what that leaves an edge worker able to do.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Final

from common.nest.http import request_json
from common.ring.client import (
    GrantRefusedError,
    Requester,
    RingClient,
    RingDevice,
    TokenProvider,
    sign_in,
)

log = logging.getLogger(__name__)

DEFAULT_SECRET_ID: Final = "lechuza/ring"  # noqa: S105 - a secret's name, not a value
DEVICES_CACHE_S: Final = 60.0
"""Seconds the account's camera list is reused. Every Ring camera's health
check on every edge asks for it; Ring's own apps ask about as often."""
_HARDWARE_NAMESPACE: Final = uuid.UUID("5b6d0f0c-1f3a-4d2e-9a54-6c0f5d3e7a11")


class RingStoreError(RuntimeError):
    """Secrets Manager could not be read or written."""


class RingNotReadyError(RuntimeError):
    """No Ring account is connected."""


@dataclass(frozen=True)
class RingAccount:
    """A Ring account's email and the grant Ring issued for it.

    ``repr`` leaves out the refresh token.
    """

    email: str
    hardware_id: str
    refresh_token: str = field(default="", repr=False)

    @property
    def connected(self) -> bool:
        """Whether Ring has issued a grant for this account."""
        return bool(self.refresh_token)

    def to_json(self) -> str:
        """The secret's value."""
        return json.dumps(
            {
                "email": self.email,
                "hardware_id": self.hardware_id,
                "refresh_token": self.refresh_token,
            }
        )

    @classmethod
    def from_json(cls, text: str) -> RingAccount:
        """Parse the secret's value.

        Raises:
            RingStoreError: If the value is not the expected JSON object.
        """
        try:
            data = json.loads(text)
            return cls(
                email=str(data["email"]),
                hardware_id=str(data["hardware_id"]),
                refresh_token=str(data.get("refresh_token") or ""),
            )
        except (ValueError, KeyError, TypeError) as exc:
            msg = "the ring secret is not a JSON object with email, hardware_id, refresh_token"
            raise RingStoreError(msg) from exc


class _Live:
    """The grant in use: its account as last saved, and the client built on it.

    Args:
        account: The account as the secret holds it.
        requester: HTTP function for Ring's endpoints.
        rotated: Called with this object each time Ring replaces the refresh token.
    """

    def __init__(
        self, account: RingAccount, requester: Requester, rotated: Callable[[_Live], None]
    ) -> None:
        self.account = account
        self.devices: tuple[float, list[RingDevice]] | None = None
        self._rotated = rotated
        tokens = TokenProvider(
            account.refresh_token,
            account.hardware_id,
            on_rotate=self._rotate,
            requester=requester,
        )
        self.client = RingClient(tokens, account.hardware_id, requester=requester)

    def _rotate(self, token: str) -> None:
        self.account = replace(self.account, refresh_token=token)
        self._rotated(self)


class RingStore:
    """Reads and writes the Ring secret, and makes Ring's calls with the grant in it.

    Args:
        secret_id: Secret name or ARN.
        endpoint_url: LocalStack endpoint locally; ``None`` on AWS.
        client: Injected Secrets Manager client for tests.
        requester: HTTP function for Ring's endpoints, injectable for tests.
        clock: Monotonic clock, injectable for tests.
    """

    def __init__(
        self,
        secret_id: str = DEFAULT_SECRET_ID,
        endpoint_url: str | None = None,
        *,
        client: Any = None,  # noqa: ANN401 - a boto3 client has no public type
        requester: Requester = request_json,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.secret_id = secret_id
        self.requester = requester
        self._endpoint_url = endpoint_url
        self._client = client
        self._clock = clock
        self._lock = threading.Lock()
        self._live: _Live | None = None
        self._refused = ""
        """The refresh token Ring last refused; not tried again until the secret holds another."""

    def _sm(self) -> Any:  # noqa: ANN401 - a boto3 client has no public type
        if self._client is None:
            import boto3  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

            self._client = boto3.client("secretsmanager", endpoint_url=self._endpoint_url)
        return self._client

    def load(self) -> RingAccount | None:
        """Return the saved account, or ``None`` if none is connected.

        Raises:
            RingStoreError: If Secrets Manager fails or the value is malformed.
        """
        client = self._sm()
        try:
            response = client.get_secret_value(SecretId=self.secret_id)
        except client.exceptions.ResourceNotFoundException:
            return None
        except Exception as exc:  # pylint: disable=broad-exception-caught
            msg = f"could not read secret {self.secret_id}: {type(exc).__name__}"
            raise RingStoreError(msg) from exc
        account = RingAccount.from_json(response.get("SecretString") or "{}")
        return account if account.connected else None

    def _write(self, account: RingAccount) -> None:
        client = self._sm()
        value = account.to_json()
        try:
            try:
                client.put_secret_value(SecretId=self.secret_id, SecretString=value)
            except client.exceptions.ResourceNotFoundException:
                client.create_secret(
                    Name=self.secret_id,
                    SecretString=value,
                    Description="lechuza: Ring account grant",
                )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            msg = f"could not write secret {self.secret_id}: {type(exc).__name__}"
            raise RingStoreError(msg) from exc

    def hardware_id(self, email: str) -> str:
        """The UUID this site names itself with to Ring for one account.

        Made from the secret's name and the email, so the request that makes
        Ring send a verification code and the one that carries it name the
        same client, and connecting again does not add another entry to the
        account's list of authorized devices.
        """
        return str(uuid.uuid5(_HARDWARE_NAMESPACE, f"{self.secret_id}:{email.lower()}"))

    def connect(self, email: str, password: str, code: str = "") -> RingAccount:
        """Sign in to Ring and save the grant; the password is not kept.

        Args:
            email: The Ring account's email address.
            password: Its password.
            code: The verification code, once Ring has asked for it.

        Returns:
            The connected account.

        Raises:
            common.ring.client.TwoFactorRequiredError: If Ring wants a code first.
            RingAuthError: If Ring refuses the sign-in.
            RingStoreError: If the grant cannot be saved. The account that was
                connected before, if any, stays connected.
        """
        hardware_id = self.hardware_id(email)
        token = sign_in(email, password, hardware_id, code, requester=self.requester)
        account = RingAccount(email=email, hardware_id=hardware_id, refresh_token=token)
        with self._lock:
            self._write(account)
            self._live = None
            self._refused = ""
        log.info("ring account connected", extra={"secret": self.secret_id})
        return account

    def disconnect(self) -> None:
        """Forget the grant. Ring keeps it valid until it is removed there too.

        Raises:
            RingStoreError: If Secrets Manager refuses.
        """
        with self._lock:
            if self.load() is not None:
                self._write(RingAccount(email="", hardware_id="", refresh_token=""))
            self._live = None
        log.info("ring account disconnected", extra={"secret": self.secret_id})

    def _keep(self, live: _Live) -> None:
        """Save the refresh token Ring just replaced a grant's with.

        Skipped for a grant that is no longer the one in use: the account was
        connected again or disconnected meanwhile, and the secret is its now.
        """
        with self._lock:
            if self._live is live:
                self._write(live.account)

    def _ring(self) -> _Live:
        """The client for the connected account, built from the secret when there is none.

        Raises:
            RingNotReadyError: If no account is connected.
            GrantRefusedError: If Ring has already refused the grant the secret holds.
            RingStoreError: If Secrets Manager fails.
        """
        with self._lock:
            if self._live is None:
                account = self.load()
                if account is None:
                    msg = "connect the Ring account at /cameras/ring first"
                    raise RingNotReadyError(msg)
                if account.refresh_token == self._refused:
                    msg = "Ring no longer accepts the saved sign-in; connect the account again"
                    raise GrantRefusedError(msg)
                self._live = _Live(account, self.requester, self._keep)
            return self._live

    def _call[T](self, call: Callable[[_Live], T]) -> T:
        """Make one Ring call; a refused grant is read again from the secret once.

        The grant in memory goes stale if a rotation could not be saved before
        a restart, or if the account was connected again meanwhile. Reading
        the secret again picks up a newer grant. If it holds the refused one,
        the refusal stands, and Ring is not asked again until an admin
        connects the account: every Ring camera's health check comes through
        here, and Ring locks out a client that keeps failing.
        """
        live = self._ring()
        try:
            return call(live)
        except GrantRefusedError:
            with self._lock:
                if self._live is live:
                    self._live = None
                self._refused = live.account.refresh_token
        return call(self._ring())

    def devices(self, *, fresh: bool = False) -> list[RingDevice]:
        """Every camera on the connected account, wired ones first, then by name.

        Args:
            fresh: Ask Ring now, not the list kept for a minute.

        Raises:
            RingNotReadyError: If no account is connected.
            common.ring.client.GrantRefusedError: If Ring no longer accepts the grant.
            common.nest.http.HttpError: If Ring refuses or cannot be reached.
        """

        def read(live: _Live) -> list[RingDevice]:
            now = self._clock()
            kept = live.devices
            if not fresh and kept is not None and now - kept[0] < DEVICES_CACHE_S:
                return list(kept[1])
            found = sorted(
                live.client.devices(), key=lambda d: (d.battery, d.name.lower(), d.device_id)
            )
            live.devices = (now, found)
            return list(found)

        return self._call(read)

    def device(self, device_id: str) -> RingDevice | None:
        """One camera of the connected account, or ``None`` if the account has no such camera.

        Raises:
            RingNotReadyError: If no account is connected.
            common.ring.client.GrantRefusedError: If Ring no longer accepts the grant.
            common.nest.http.HttpError: If Ring refuses or cannot be reached.
        """
        return next((d for d in self.devices() if d.device_id == device_id), None)

    def ticket(self) -> str:
        """A ticket for Ring's signalling socket, for one live view.

        Raises:
            RingNotReadyError: If no account is connected.
            common.ring.client.GrantRefusedError: If Ring no longer accepts the grant.
            common.nest.http.HttpError: If Ring refuses or cannot be reached.
        """
        return self._call(lambda live: live.client.ticket())
