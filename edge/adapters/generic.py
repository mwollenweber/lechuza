"""Generic adapter for any camera that exposes a bare RTSP URL.

The URL is read from an environment variable because it normally carries the
camera password. There is no management channel, so health and snapshot are
best-effort no-ops.
"""

from __future__ import annotations

import os

from edge.adapters.base import AdapterError, HealthStatus, MissingCredentialsError, StreamProfile


class GenericCamera:
    """A camera known only by its RTSP URL(s).

    Args:
        camera_id: Identifier used in logs, file paths, and events.
        sub_url: RTSP URL for the detection stream.
        main_url: RTSP URL for the full-resolution stream; defaults to ``sub_url``.
    """

    def __init__(self, camera_id: str, sub_url: str, main_url: str | None = None) -> None:
        self.camera_id = camera_id
        self._urls = {StreamProfile.SUB: sub_url, StreamProfile.MAIN: main_url or sub_url}

    @classmethod
    def from_env(
        cls, camera_id: str, sub_url_var: str, main_url_var: str | None = None
    ) -> GenericCamera:
        """Build an adapter from RTSP URLs stored in environment variables.

        Args:
            camera_id: Identifier used in logs, file paths, and events.
            sub_url_var: Name of the variable holding the detection stream URL.
            main_url_var: Name of the variable holding the main stream URL.

        Returns:
            The configured adapter.

        Raises:
            MissingCredentialsError: If a named variable is unset.
        """
        sub_url = os.environ.get(sub_url_var, "")
        if not sub_url:
            msg = f"camera URL missing from environment: {sub_url_var}"
            raise MissingCredentialsError(msg)
        main_url = os.environ.get(main_url_var, "") if main_url_var else ""
        if main_url_var and not main_url:
            msg = f"camera URL missing from environment: {main_url_var}"
            raise MissingCredentialsError(msg)
        return cls(camera_id, sub_url, main_url or None)

    def __repr__(self) -> str:
        return f"GenericCamera(camera_id={self.camera_id!r})"

    def stream_url(self, profile: StreamProfile) -> str:
        """Return the configured URL for ``profile``."""
        return self._urls[profile]

    def system_info(self) -> dict[str, str]:
        """Return an empty mapping; a bare RTSP camera has no management API."""
        return {}

    def snapshot(self) -> bytes:
        """Snapshots are unsupported; the agent uses the decoded stream instead.

        Raises:
            AdapterError: Always.
        """
        msg = f"{self.camera_id}: generic adapter has no snapshot endpoint"
        raise AdapterError(msg)

    def health(self) -> HealthStatus:
        """Report healthy; stream liveness is measured by the capture loop."""
        return HealthStatus(ok=True, detail="no management channel; relying on stream")
