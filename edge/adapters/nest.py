"""Google Nest adapter: WebRTC video and device information through the lechuza API.

A Nest camera has no RTSP URL and nothing on the LAN to talk to; video comes
from Google's servers over WebRTC. The adapter therefore opens its own
capture (:meth:`NestCamera.open_capture`) instead of handing OpenCV a URL,
and :meth:`NestCamera.stream_url` returns a ``nest://`` label that carries no
secret and is used only in logs.

The edge holds no Nest credentials and no Google token. The Google account
is connected in the UI and kept in Secrets Manager by the API, and every SDM
call goes through the API (``/v1/agent/nest/{camera_id}/...``): the edge
sends its SDP offer and gets back Google's answer and the media session ID.
An access token for the SDM scope can command every device on the account,
so it stays in the API. The API also checks that the camera was onboarded
in the UI and belongs to this agent, and it picks the device ID itself.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from common.nest.http import HttpError
from common.nest.sdm import (
    RETRY_DELAYS_SECONDS,
    CameraUnavailableError,
    Device,
    WebRtcSession,
    parse_timestamp,
)
from edge.adapters.base import AdapterError, HealthStatus, StreamProfile
from edge.api_client import ApiClient, ApiError, NestApiError
from edge.capture import Capture

log = logging.getLogger(__name__)


class ApiSdm:
    """The SDM calls a Nest camera needs, made by the lechuza API for this agent.

    Shaped like :class:`common.nest.sdm.SdmClient`, with the camera ID in
    place of the device resource name, so the WebRTC code does not change.
    API failures come back as the exceptions ``SdmClient`` raises: Google
    reporting the camera offline is :class:`CameraUnavailableError`, anything
    else :class:`HttpError`. A throttled command is retried here, since the
    API does not hold a request open for minutes.

    Thread-safe: every Nest camera on the agent shares one instance.

    Args:
        api: Client for the agent endpoints.
        sleep: Sleep function between retries, injectable for tests.
        retry_delays: Seconds before each retry of a throttled command.
    """

    def __init__(
        self,
        api: ApiClient,
        *,
        sleep: Callable[[float], None] = time.sleep,
        retry_delays: tuple[float, ...] = RETRY_DELAYS_SECONDS,
    ) -> None:
        self._api = api
        self._sleep = sleep
        self._retry_delays = retry_delays

    def __repr__(self) -> str:
        return f"ApiSdm(api={self._api.base_url!r})"

    def _call(
        self, camera_id: str, action: str, body: dict[str, object] | None = None
    ) -> dict[str, object]:
        for delay in (*self._retry_delays, None):
            try:
                return self._api.nest(camera_id, action, body)
            except NestApiError as exc:
                if exc.reason == "FAILED_PRECONDITION":
                    raise CameraUnavailableError(exc.message or "camera unavailable") from exc
                if exc.reason == "RESOURCE_EXHAUSTED" and delay is not None:
                    log.warning("throttled by Google; retrying in %.0fs", delay)
                    self._sleep(delay)
                    continue
                raise HttpError(exc.status, exc.reason, exc.message) from exc
            except ApiError as exc:
                raise HttpError(0, "NETWORK_ERROR", str(exc)) from exc
        raise AssertionError("unreachable")  # pragma: no cover

    def get_device(self, device: str) -> Device:
        """What Google reports about the camera; costs no command quota.

        Args:
            device: The camera ID.

        Returns:
            The parsed device.
        """
        data = self._call(device, "device")
        res = data.get("max_resolution")
        return Device(
            name=device,
            device_type=str(data.get("device_type", "")),
            display_name=str(data.get("display_name", "")),
            protocols=tuple(str(p) for p in _strings(data.get("protocols"))),
            max_resolution=(int(res[0]), int(res[1])) if isinstance(res, list) else None,
            video_codecs=tuple(_strings(data.get("video_codecs"))),
        )

    def generate_webrtc(self, device: str, offer_sdp: str) -> WebRtcSession:
        """Start a live stream with ``offer_sdp``; the API returns Google's answer.

        Args:
            device: The camera ID.
            offer_sdp: SDP offer meeting Nest's constraints (see edge.nest.webrtc).

        Returns:
            The negotiated session.
        """
        data = self._call(device, "webrtc/generate", {"offer_sdp": offer_sdp})
        return WebRtcSession(
            answer_sdp=str(data["answer_sdp"]),
            media_session_id=str(data["media_session_id"]),
            expires_at=parse_timestamp(str(data["expires_at"])),
        )

    def extend_webrtc(self, device: str, session: WebRtcSession) -> WebRtcSession:
        """Extend a session by another five minutes.

        Args:
            device: The camera ID.
            session: The active session.

        Returns:
            The session with updated media_session_id and expires_at.
        """
        data = self._call(device, "webrtc/extend", {"media_session_id": session.media_session_id})
        return WebRtcSession(
            answer_sdp=session.answer_sdp,
            media_session_id=str(data.get("media_session_id", session.media_session_id)),
            expires_at=parse_timestamp(str(data["expires_at"])),
        )

    def stop_webrtc(self, device: str, session: WebRtcSession) -> None:
        """Stop a session.

        Args:
            device: The camera ID.
            session: The active session.
        """
        self._call(device, "webrtc/stop", {"media_session_id": session.media_session_id})


def _strings(value: object) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else []


class NestCamera:
    """A Google Nest camera reached through the Smart Device Management API.

    Nest offers one stream, so both profiles name the same WebRTC session;
    the camera runner opens it once.

    Args:
        camera_id: Identifier used in logs, file paths, and events; the API
            looks the device up by it.
        device_id: SDM device ID from the registry, used only in log labels.
        client: The agent's shared :class:`ApiSdm`.
    """

    def __init__(self, camera_id: str, device_id: str, client: ApiSdm) -> None:
        self.camera_id = camera_id
        self.device_id = device_id
        self._client = client

    def __repr__(self) -> str:
        return f"NestCamera(camera_id={self.camera_id!r}, device_id={self.device_id!r})"

    def _device(self) -> str:
        # The API resolves the camera to its device; the edge names only the camera.
        return self.camera_id

    # pylint: disable-next=unused-argument
    def stream_url(self, profile: StreamProfile) -> str:  # noqa: ARG002 - one stream
        """Return a log label for the camera's single WebRTC stream."""
        return f"nest://{self.device_id}"

    # pylint: disable-next=unused-argument
    def open_capture(self, url: str) -> Capture:  # noqa: ARG002 - the label is not dialled
        """Negotiate a WebRTC session through the API and return it as a capture."""
        # Imported here so aiortc and PyAV load only on hosts with a Nest camera:
        # on macOS PyAV and OpenCV each bundle libavdevice, and the Objective-C
        # runtime warns about the duplicate classes when both are loaded.
        from edge.nest.capture import NestCapture  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        return NestCapture(self._client, self._device())

    def system_info(self) -> dict[str, str]:
        """Return the device type and name Google reports.

        Raises:
            AdapterError: If the API or Google refuses.
        """
        try:
            device = self._client.get_device(self._device())
        except HttpError as exc:
            msg = f"{self.camera_id}: SDM device lookup failed: {exc}"
            raise AdapterError(msg) from exc
        return {
            "model": device.device_type.rsplit(".", 1)[-1],
            "name": device.display_name,
            "protocols": ",".join(device.protocols),
        }

    def snapshot(self) -> bytes:
        """Snapshots are unsupported; the agent uses the decoded stream instead.

        Raises:
            AdapterError: Always. SDM images exist only for event notifications.
        """
        msg = f"{self.camera_id}: nest adapter has no snapshot endpoint"
        raise AdapterError(msg)

    def health(self) -> HealthStatus:
        """Ask the SDM API for the device; this costs no command quota."""
        started = time.monotonic()
        try:
            device = self._client.get_device(self._device())
        except HttpError as exc:
            detail = f"{exc.reason or exc.status}: {exc.message}" if exc.message else exc.reason
            return HealthStatus(ok=False, detail=f"SDM via API: {detail or exc.status}")
        latency = (time.monotonic() - started) * 1000
        if not device.supports_webrtc:
            protocols = ",".join(device.protocols) or "none"
            return HealthStatus(ok=False, detail=f"camera does not offer WebRTC ({protocols})")
        return HealthStatus(
            ok=True, model=device.device_type.rsplit(".", 1)[-1], latency_ms=latency
        )
