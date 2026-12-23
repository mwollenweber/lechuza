"""Ring adapter: WebRTC video and device information through the lechuza API.

A Ring camera has no RTSP URL and nothing on the LAN to talk to; its video
comes from Ring's servers over WebRTC, the way Ring's own apps get it. The
adapter therefore opens its own capture (:meth:`RingCamera.open_capture`)
instead of handing OpenCV a URL, and :meth:`RingCamera.stream_url` returns a
``ring://`` label that carries no secret and is used only in logs.

The edge holds no Ring credentials. The Ring account is connected in the UI
and kept in Secrets Manager by the API. For each live view the edge asks the
API (``POST /v1/agent/ring/{camera_id}/live``), which checks that the camera
was onboarded in the UI and belongs to this agent, and answers with the
camera's device number and a ticket for Ring's signalling socket. The edge
opens that socket itself and negotiates the video. The account's tokens,
which also reach Ring's other APIs, never leave the API.
"""

from __future__ import annotations

import logging
import time

from common.ring.client import LiveView, RingDevice
from edge.adapters.base import AdapterError, HealthStatus, StreamProfile
from edge.api_client import ApiClient, ApiError
from edge.capture import Capture

log = logging.getLogger(__name__)


class ApiRing:
    """What a Ring camera needs from Ring, asked of the lechuza API for this agent.

    Thread-safe: every Ring camera on the agent shares one instance.

    Args:
        api: Client for the agent endpoints.
    """

    def __init__(self, api: ApiClient) -> None:
        self._api = api

    def __repr__(self) -> str:
        return f"ApiRing(api={self._api.base_url!r})"

    def device(self, camera_id: str) -> RingDevice:
        """What Ring reports about the camera.

        Args:
            camera_id: The camera, as the registry names it.

        Returns:
            The device. Its ``device_id`` is empty: the API does not send it here.

        Raises:
            ApiError: If the API refuses or cannot be reached.
        """
        data = self._api.ring(camera_id, "device")
        return RingDevice(
            device_id="",
            name=str(data.get("name", "")),
            kind=str(data.get("kind", "")),
            battery=bool(data.get("battery", False)),
            online=bool(data.get("online", True)),
        )

    def live(self, camera_id: str) -> LiveView:
        """Get what one live view of the camera needs.

        Args:
            camera_id: The camera, as the registry names it.

        Returns:
            The camera's device number and a ticket for Ring's signalling socket.

        Raises:
            ApiError: If the API refuses or cannot be reached.
        """
        data = self._api.ring(camera_id, "live", {})
        return LiveView(device_id=str(data["device_id"]), ticket=str(data["ticket"]))


class RingCamera:
    """A Ring camera or video doorbell, viewed through its owner's Ring account.

    Ring offers one live view, so both profiles name the same WebRTC session;
    the camera runner opens it once.

    Args:
        camera_id: Identifier used in logs, file paths, and events; the API
            looks the device up by it.
        device_id: Ring's number for the camera, from the registry, used only
            in log labels.
        client: The agent's shared :class:`ApiRing`.
    """

    def __init__(self, camera_id: str, device_id: str, client: ApiRing) -> None:
        self.camera_id = camera_id
        self.device_id = device_id
        self._client = client

    def __repr__(self) -> str:
        return f"RingCamera(camera_id={self.camera_id!r}, device_id={self.device_id!r})"

    # pylint: disable-next=unused-argument
    def stream_url(self, profile: StreamProfile) -> str:  # noqa: ARG002 - one stream
        """Return a log label for the camera's single live view."""
        return f"ring://{self.device_id}"

    # pylint: disable-next=unused-argument
    def open_capture(self, url: str) -> Capture:  # noqa: ARG002 - the label is not dialled
        """Start a live view through the API and return it as a capture."""
        # Imported here so aiortc and PyAV load only on hosts with a Ring camera:
        # on macOS PyAV and OpenCV each bundle libavdevice, and the Objective-C
        # runtime warns about the duplicate classes when both are loaded.
        from edge.ring.capture import RingCapture  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        return RingCapture(self._client, self.camera_id)

    def system_info(self) -> dict[str, str]:
        """Return the model and name Ring reports.

        Raises:
            AdapterError: If the API or Ring refuses.
        """
        try:
            device = self._client.device(self.camera_id)
        except ApiError as exc:
            msg = f"{self.camera_id}: Ring device lookup failed: {exc}"
            raise AdapterError(msg) from exc
        return {
            "model": device.kind,
            "name": device.name,
            "power": "battery" if device.battery else "wired",
        }

    def snapshot(self) -> bytes:
        """Snapshots are unsupported; the agent uses the decoded stream instead.

        Raises:
            AdapterError: Always.
        """
        msg = f"{self.camera_id}: ring adapter has no snapshot endpoint"
        raise AdapterError(msg)

    def health(self) -> HealthStatus:
        """Ask the API what Ring reports about the camera; this starts no live view."""
        started = time.monotonic()
        try:
            device = self._client.device(self.camera_id)
        except ApiError as exc:
            return HealthStatus(ok=False, detail=f"Ring via API: {exc}")
        latency = (time.monotonic() - started) * 1000
        if not device.online:
            return HealthStatus(ok=False, model=device.kind, detail="Ring reports it offline")
        return HealthStatus(ok=True, model=device.kind, latency_ms=latency)
