"""Dahua camera adapter: RTSP for video, CGI for read-only device information.

The CGI calls are limited to ``magicBox.cgi`` queries and ``snapshot.cgi``.
Nothing here writes a setting to the camera. Credentials come from
``DAHUA_USER`` / ``DAHUA_PASS`` (or another prefix) in the environment and are
masked in every log line and error message.
"""

from __future__ import annotations

import logging
import time
from typing import Final
from urllib.parse import quote

import httpx

from edge.adapters.base import (
    AdapterError,
    Credentials,
    HealthStatus,
    StreamProfile,
    credentials_from_env,
)

log = logging.getLogger(__name__)

DEFAULT_RTSP_PORT: Final = 554
DEFAULT_HTTP_PORT: Final = 80
DEFAULT_TIMEOUT_S: Final = 5.0

# Dahua numbers the full-resolution stream subtype 0 and the sub stream 1.
_SUBTYPE: Final = {StreamProfile.MAIN: 0, StreamProfile.SUB: 1}

JPEG_MAGIC: Final = b"\xff\xd8"


def parse_cgi_response(text: str) -> dict[str, str]:
    """Parse the ``key=value`` lines a Dahua CGI endpoint returns.

    Args:
        text: Raw response body.

    Returns:
        A mapping of keys to values with surrounding whitespace removed. Lines
        without ``=`` are ignored.
    """
    result: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        result[key.strip()] = value.strip()
    return result


class DahuaCamera:
    """Adapter for a Dahua IP camera using RTSP plus the HTTP CGI API.

    Args:
        camera_id: Identifier used in logs, file paths, and events.
        host: Camera IP address or hostname.
        credentials: Camera login. Use :func:`from_env` to read it from the
            environment.
        rtsp_port: RTSP port, normally 554.
        http_port: HTTP port for the CGI API, normally 80.
        channel: Camera channel, 1 for a single-lens device.
        timeout_s: HTTP timeout for CGI calls.
        http_client: Optional preconfigured client; tests inject a mock
            transport here. When omitted, a client with Digest auth is built.
    """

    def __init__(
        self,
        camera_id: str,
        host: str,
        credentials: Credentials,
        *,
        rtsp_port: int = DEFAULT_RTSP_PORT,
        http_port: int = DEFAULT_HTTP_PORT,
        channel: int = 1,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.host = host
        self.rtsp_port = rtsp_port
        self.http_port = http_port
        self.channel = channel
        self._credentials = credentials
        self._info: dict[str, str] | None = None
        self._client = http_client or httpx.Client(
            base_url=f"http://{host}:{http_port}",
            auth=httpx.DigestAuth(credentials.user, credentials.password),
            timeout=timeout_s,
        )

    @classmethod
    def from_env(
        cls,
        camera_id: str,
        host: str,
        *,
        env_prefix: str = "DAHUA",
        rtsp_port: int = DEFAULT_RTSP_PORT,
        http_port: int = DEFAULT_HTTP_PORT,
        channel: int = 1,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> DahuaCamera:
        """Build an adapter with credentials from ``{env_prefix}_USER`` / ``_PASS``.

        Args:
            camera_id: Identifier used in logs, file paths, and events.
            host: Camera IP address or hostname.
            env_prefix: Environment variable prefix holding the login.
            rtsp_port: RTSP port.
            http_port: HTTP port for the CGI API.
            channel: Camera channel.
            timeout_s: HTTP timeout for CGI calls.

        Returns:
            The configured adapter.

        Raises:
            MissingCredentialsError: If the variables are unset.
        """
        return cls(
            camera_id,
            host,
            credentials_from_env(env_prefix),
            rtsp_port=rtsp_port,
            http_port=http_port,
            channel=channel,
            timeout_s=timeout_s,
        )

    def __repr__(self) -> str:
        return f"DahuaCamera(camera_id={self.camera_id!r}, host={self.host!r})"

    def stream_url(self, profile: StreamProfile) -> str:
        """Return the RTSP URL for the main or sub stream with credentials embedded.

        Args:
            profile: Which stream to address.

        Returns:
            ``rtsp://user:pass@host:port/cam/realmonitor?channel=N&subtype=S``.
            The caller must mask it before logging.
        """
        user = quote(self._credentials.user, safe="")
        password = quote(self._credentials.password, safe="")
        return (
            f"rtsp://{user}:{password}@{self.host}:{self.rtsp_port}"
            f"/cam/realmonitor?channel={self.channel}&subtype={_SUBTYPE[profile]}"
        )

    def _get(self, path: str, params: dict[str, str]) -> httpx.Response:
        try:
            response = self._client.get(path, params=params)
        except httpx.HTTPError as exc:
            # httpx error strings can echo the request URL; ours has no creds
            # (Digest auth lives in headers), so the class name is enough.
            msg = f"{self.camera_id}: CGI request failed: {type(exc).__name__}"
            raise AdapterError(msg) from exc
        if response.status_code != httpx.codes.OK:
            msg = f"{self.camera_id}: CGI {path} returned HTTP {response.status_code}"
            raise AdapterError(msg)
        return response

    def magic_box(self, action: str, **params: str) -> dict[str, str]:
        """Call a read-only ``magicBox.cgi`` action and parse its response.

        Args:
            action: The ``action`` query parameter, for example ``getSystemInfo``.
            **params: Extra query parameters.

        Returns:
            Parsed ``key=value`` pairs.

        Raises:
            AdapterError: On transport failure or a non-200 status.
        """
        response = self._get("/cgi-bin/magicBox.cgi", {"action": action, **params})
        return parse_cgi_response(response.text)

    def system_info(self) -> dict[str, str]:
        """Return device type, firmware version, serial number, and related fields.

        Combines ``getSystemInfo``, ``getDeviceType`` and ``getSoftwareVersion``
        so the caller gets a flat mapping with ``deviceType`` and ``version``
        keys regardless of which endpoint the firmware populates.

        Returns:
            Parsed fields from the three queries.

        Raises:
            AdapterError: If any query fails.
        """
        info = self.magic_box("getSystemInfo")
        info.update(self.magic_box("getDeviceType"))
        info.update(self.magic_box("getSoftwareVersion"))
        return info

    def snapshot(self) -> bytes:
        """Fetch a JPEG snapshot of the configured channel via ``snapshot.cgi``.

        Returns:
            JPEG bytes.

        Raises:
            AdapterError: If the request fails or the body is not a JPEG.
        """
        response = self._get("/cgi-bin/snapshot.cgi", {"channel": str(self.channel)})
        if not response.content.startswith(JPEG_MAGIC):
            msg = f"{self.camera_id}: snapshot.cgi did not return a JPEG"
            raise AdapterError(msg)
        return response.content

    def health(self) -> HealthStatus:
        """Probe the CGI API and report model, firmware, and latency.

        The full ``system_info`` is fetched once and cached; later probes
        make a single ``getDeviceType`` call. Every call pays a Digest
        challenge round trip, so this keeps the periodic probe to two HTTP
        requests instead of six.

        Returns:
            A status that is ``ok`` only when the camera answered.
        """
        started = time.monotonic()
        try:
            if self._info is None:
                self._info = self.system_info()
            else:
                self._info.update(self.magic_box("getDeviceType"))
        except AdapterError as exc:
            log.warning("camera health probe failed", extra={"camera": self.camera_id})
            return HealthStatus(ok=False, detail=str(exc))
        info = self._info
        latency_ms = (time.monotonic() - started) * 1000
        return HealthStatus(
            ok=True,
            model=info.get("type") or info.get("deviceType"),
            firmware=info.get("version"),
            latency_ms=latency_ms,
            detail="cgi ok",
        )

    def close(self) -> None:
        """Release the HTTP client."""
        self._client.close()
