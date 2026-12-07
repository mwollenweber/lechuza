"""Common types for camera adapters.

Every adapter resolves credentials from the environment, never from config
files, and every URL that could carry a password goes through :func:`mask_url`
before it is logged.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from edge.capture import Capture


class StreamProfile(StrEnum):
    """Which of a camera's streams to open."""

    SUB = "sub"
    """Low-resolution stream used for detection."""
    MAIN = "main"
    """Full-resolution stream used only for event crops."""


class AdapterError(RuntimeError):
    """A camera could not be reached or returned something unusable."""


class MissingCredentialsError(AdapterError):
    """Credentials were not present in the environment.

    The message names the variables, never their values.
    """


@dataclass(frozen=True)
class Credentials:
    """A camera username and password.

    ``repr`` and ``str`` mask the password so an accidental log line or
    traceback never carries it.
    """

    user: str
    password: str = field(repr=False)

    def __str__(self) -> str:
        return f"Credentials(user={self.user!r}, password='***')"


def credentials_from_env(prefix: str) -> Credentials:
    """Read ``{prefix}_USER`` and ``{prefix}_PASS`` from the environment.

    Args:
        prefix: Variable name prefix, for example ``DAHUA``.

    Returns:
        The credentials.

    Raises:
        MissingCredentialsError: If either variable is unset or empty.
    """
    user_var, pass_var = f"{prefix}_USER", f"{prefix}_PASS"
    user, password = os.environ.get(user_var, ""), os.environ.get(pass_var, "")
    missing = [name for name, value in ((user_var, user), (pass_var, password)) if not value]
    if missing:
        msg = f"camera credentials missing from environment: {', '.join(missing)}"
        raise MissingCredentialsError(msg)
    return Credentials(user=user, password=password)


_URL_CREDENTIALS = re.compile(r"^(?P<scheme>[a-z][a-z0-9+.-]*://)(?P<user>[^:/@]*):(?P<pw>[^@]*)@")


def mask_url(url: str) -> str:
    """Replace the password in a ``scheme://user:password@host`` URL with ``***``.

    Args:
        url: Any URL; ones without embedded credentials are returned unchanged.

    Returns:
        The URL safe for logging.
    """
    return _URL_CREDENTIALS.sub(lambda m: f"{m['scheme']}{m['user']}:***@", url)


@dataclass(frozen=True)
class HealthStatus:
    """Result of a camera health probe."""

    ok: bool
    """Whether the camera answered the probe."""
    model: str | None = None
    """Device type string, if the adapter can read it."""
    firmware: str | None = None
    """Firmware version string, if the adapter can read it."""
    latency_ms: float | None = None
    """Round-trip time of the probe, if it completed."""
    detail: str = ""
    """Free text for the log; never contains credentials."""


@runtime_checkable
class CameraAdapter(Protocol):
    """What the agent needs from any camera, regardless of vendor.

    Adapters do read-only work: build stream URLs, fetch device information
    and a snapshot, and answer a health probe. They never change a camera
    setting.
    """

    camera_id: str

    def stream_url(self, profile: StreamProfile) -> str:
        """Return the RTSP URL for ``profile``, credentials embedded.

        The caller must pass the result through :func:`mask_url` before
        logging it.
        """

    def system_info(self) -> dict[str, str]:
        """Return vendor-specific device information (model, firmware, serial).

        Returns an empty dict for adapters that have no management channel.
        """

    def snapshot(self) -> bytes:
        """Return a JPEG of the current view, or raise :class:`AdapterError`."""

    def health(self) -> HealthStatus:
        """Probe the camera's management channel without changing anything."""


@runtime_checkable
class CaptureSource(Protocol):
    """An adapter whose video OpenCV cannot open from a URL (for example WebRTC).

    The camera runner opens such a camera's streams with :meth:`open_capture`
    instead of the FFmpeg backend.
    """

    def open_capture(self, url: str) -> Capture:
        """Open a session for the URL :meth:`CameraAdapter.stream_url` returned."""
