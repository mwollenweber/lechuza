"""The Google Nest account: credentials in Secrets Manager, SDM calls for the edge.

An admin enters the Device Access project ID, OAuth client ID and client
secret in the UI and authorizes the cameras with Google there. Everything,
including the resulting refresh token, is kept in one Secrets Manager secret
(``lechuza/nest`` unless ``NEST_SECRET_ID`` says otherwise), never in the
database or a file.

Only the API reads that secret, and no Google token ever leaves the API. An
access token for the SDM scope can command every device the account shares,
not only cameras, so the edge does not get one. It asks the API to start,
extend and stop a WebRTC session for one onboarded camera instead
(``/v1/agent/nest/{camera_id}/...``); the API makes the SDM call and returns
only the session's SDP answer and media session ID. Video still flows from
Google to the edge directly.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from common.nest.auth import DEFAULT_REDIRECT_URI, Requester, TokenProvider
from common.nest.http import request_json
from common.nest.sdm import Device, SdmClient, WebRtcSession

log = logging.getLogger(__name__)

DEFAULT_SECRET_ID = "lechuza/nest"  # noqa: S105 - a secret's name, not a value


class NestStoreError(RuntimeError):
    """Secrets Manager could not be read or written."""


class NestNotReadyError(RuntimeError):
    """No Nest account is saved, or it has not been authorized with Google yet."""


@dataclass(frozen=True)
class NestAccount:
    """A Device Access project and, once authorized, its refresh token.

    ``repr`` leaves out the client secret and refresh token.
    """

    project_id: str
    client_id: str
    client_secret: str = field(repr=False)
    refresh_token: str = field(default="", repr=False)
    redirect_uri: str = DEFAULT_REDIRECT_URI

    @property
    def authorized(self) -> bool:
        """Whether Google has granted this project access to cameras."""
        return bool(self.refresh_token)

    def to_json(self) -> str:
        """The secret's value."""
        return json.dumps(
            {
                "project_id": self.project_id,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": self.refresh_token,
                "redirect_uri": self.redirect_uri,
            }
        )

    @classmethod
    def from_json(cls, text: str) -> NestAccount:
        """Parse the secret's value.

        Raises:
            NestStoreError: If the value is not the expected JSON object.
        """
        try:
            data = json.loads(text)
            return cls(
                project_id=str(data["project_id"]),
                client_id=str(data["client_id"]),
                client_secret=str(data["client_secret"]),
                refresh_token=str(data.get("refresh_token") or ""),
                redirect_uri=str(data.get("redirect_uri") or DEFAULT_REDIRECT_URI),
            )
        except (ValueError, KeyError, TypeError) as exc:
            msg = "the nest secret is not a JSON object with project_id, client_id, client_secret"
            raise NestStoreError(msg) from exc


class NestStore:
    """Reads and writes the Nest secret and mints access tokens from it.

    Args:
        secret_id: Secret name or ARN.
        endpoint_url: LocalStack endpoint locally; ``None`` on AWS.
        client: Injected Secrets Manager client for tests.
        requester: HTTP function for Google's endpoints, injectable for tests.
    """

    def __init__(
        self,
        secret_id: str = DEFAULT_SECRET_ID,
        endpoint_url: str | None = None,
        *,
        client: Any = None,  # noqa: ANN401 - a boto3 client has no public type
        requester: Requester = request_json,
    ) -> None:
        self.secret_id = secret_id
        self.requester = requester
        self._endpoint_url = endpoint_url
        self._client = client
        self._lock = threading.Lock()
        self._tokens: tuple[NestAccount, TokenProvider] | None = None
        self._sdm: tuple[NestAccount, SdmClient] | None = None

    def _sm(self) -> Any:  # noqa: ANN401 - a boto3 client has no public type
        if self._client is None:
            import boto3  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

            self._client = boto3.client("secretsmanager", endpoint_url=self._endpoint_url)
        return self._client

    def load(self) -> NestAccount | None:
        """Return the saved account, or ``None`` if the secret does not exist yet.

        Raises:
            NestStoreError: If Secrets Manager fails or the value is malformed.
        """
        client = self._sm()
        try:
            response = client.get_secret_value(SecretId=self.secret_id)
        except client.exceptions.ResourceNotFoundException:
            return None
        except Exception as exc:  # pylint: disable=broad-exception-caught
            msg = f"could not read secret {self.secret_id}: {type(exc).__name__}"
            raise NestStoreError(msg) from exc
        return NestAccount.from_json(response.get("SecretString") or "{}")

    def save(self, account: NestAccount) -> None:
        """Write the account, creating the secret on first use.

        Raises:
            NestStoreError: If Secrets Manager refuses.
        """
        client = self._sm()
        value = account.to_json()
        try:
            try:
                client.put_secret_value(SecretId=self.secret_id, SecretString=value)
            except client.exceptions.ResourceNotFoundException:
                client.create_secret(
                    Name=self.secret_id,
                    SecretString=value,
                    Description="lechuza: Google Nest Device Access credentials",
                )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            msg = f"could not write secret {self.secret_id}: {type(exc).__name__}"
            raise NestStoreError(msg) from exc
        log.info("nest account saved", extra={"secret": self.secret_id})

    def authorized_account(self) -> NestAccount:
        """The saved account, which must be authorized.

        Raises:
            NestNotReadyError: If nothing is saved or Google has not been asked yet.
            NestStoreError: If Secrets Manager fails.
        """
        account = self.load()
        if account is None or not account.authorized:
            msg = "connect the Google Nest account at /cameras/nest first"
            raise NestNotReadyError(msg)
        return account

    def tokens(self, account: NestAccount) -> TokenProvider:
        """The token cache for ``account``, kept while the account is unchanged."""
        with self._lock:
            if self._tokens is None or self._tokens[0] != account:
                provider = TokenProvider(
                    account.client_id,
                    account.client_secret,
                    account.refresh_token,
                    requester=self.requester,
                )
                self._tokens = (account, provider)
            return self._tokens[1]

    def _sdm_client(self) -> tuple[str, SdmClient]:
        """The project ID and one SDM client per account, shared by every request.

        Sharing keeps one command rate limiter for Google's per-project and
        per-device quotas. The client does not retry throttled commands: a
        request waiting minutes would outlive the edge's HTTP timeout, so a
        throttled command goes back to the edge as a 429 and the edge retries.

        Raises:
            NestNotReadyError: If the account is not authorized.
            NestStoreError: If Secrets Manager fails.
        """
        account = self.authorized_account()
        tokens = self.tokens(account)
        with self._lock:
            if self._sdm is None or self._sdm[0] != account:
                client = SdmClient(tokens, requester=self.requester, retry_delays=())
                self._sdm = (account, client)
            return account.project_id, self._sdm[1]

    @staticmethod
    def _resource(project_id: str, device_id: str) -> str:
        return f"enterprises/{project_id}/devices/{device_id}"

    def devices(self) -> list[Device]:
        """Every device the authorized account shares, cameras first.

        Raises:
            NestNotReadyError: If the account is not authorized.
            common.nest.http.HttpError: If Google refuses.
        """
        project_id, client = self._sdm_client()
        found = client.list_devices(project_id)
        return sorted(found, key=lambda d: (not d.supports_webrtc, d.display_name.lower()))

    def device(self, device_id: str) -> Device:
        """One device as Google reports it; costs no command quota.

        Raises:
            NestNotReadyError: If the account is not authorized.
            common.nest.http.HttpError: If Google refuses.
        """
        project_id, client = self._sdm_client()
        return client.get_device(self._resource(project_id, device_id))

    def generate_webrtc(self, device_id: str, offer_sdp: str) -> WebRtcSession:
        """Start a WebRTC session for one camera with the edge's SDP offer.

        Raises:
            NestNotReadyError: If the account is not authorized.
            common.nest.sdm.CameraUnavailableError: If Google reports the camera offline.
            common.nest.http.HttpError: If Google refuses or throttles.
        """
        project_id, client = self._sdm_client()
        return client.generate_webrtc(self._resource(project_id, device_id), offer_sdp)

    def extend_webrtc(self, device_id: str, media_session_id: str) -> WebRtcSession:
        """Extend a session by another five minutes.

        Raises:
            NestNotReadyError: If the account is not authorized.
            common.nest.sdm.CameraUnavailableError: If Google reports the camera offline.
            common.nest.http.HttpError: If Google refuses or throttles.
        """
        project_id, client = self._sdm_client()
        current = WebRtcSession("", media_session_id, datetime.now(tz=UTC))
        return client.extend_webrtc(self._resource(project_id, device_id), current)

    def stop_webrtc(self, device_id: str, media_session_id: str) -> None:
        """Stop a session.

        Raises:
            NestNotReadyError: If the account is not authorized.
            common.nest.sdm.CameraUnavailableError: If Google reports the camera offline.
            common.nest.http.HttpError: If Google refuses or throttles.
        """
        project_id, client = self._sdm_client()
        current = WebRtcSession("", media_session_id, datetime.now(tz=UTC))
        client.stop_webrtc(self._resource(project_id, device_id), current)

    @staticmethod
    def with_token(account: NestAccount, refresh_token: str) -> NestAccount:
        """The account after Google granted access."""
        return replace(account, refresh_token=refresh_token)
