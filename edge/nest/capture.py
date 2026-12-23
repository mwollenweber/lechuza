"""A Nest WebRTC session presented as the capture interface :class:`StreamReader` reads.

OpenCV cannot open a Nest camera: Google offers only WebRTC, negotiated
through the Smart Device Management API. :class:`NestCapture` runs one
:class:`NestLiveStream` on a private event loop in a background thread and
hands the reader decoded BGR frames through ``read()`` (see
:class:`edge.webrtc_capture.WebRtcCapture`). When the session ends (a battery
camera after its first five minutes, a failed connection, an API error)
``read()`` fails, the reader releases the capture, and its usual backoff
opens a new session.
"""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import Final

from common.nest.sdm import LiveStreamCommands
from edge.config import NEST_OPEN_TIMEOUT_S
from edge.nest.webrtc import NestLiveStream
from edge.webrtc_capture import FIRST_FRAME_TIMEOUT_S, READ_TIMEOUT_S, LiveStream, WebRtcCapture

OPEN_TIMEOUT_S: Final = NEST_OPEN_TIMEOUT_S
"""Longest wait for a session; see :data:`edge.config.NEST_OPEN_TIMEOUT_S`."""

__all__ = ["FIRST_FRAME_TIMEOUT_S", "OPEN_TIMEOUT_S", "READ_TIMEOUT_S", "NestCapture"]


class NestCapture(WebRtcCapture):
    """One live WebRTC session to one Nest camera.

    Args:
        client: SDM client holding the project's credentials and rate limiter.
        device: Device resource name, ``enterprises/<project>/devices/<id>``.
        open_timeout: Seconds to wait for the session to deliver a video track.
        read_timeout: Seconds ``read()`` waits for a frame before failing.
        first_frame_timeout: The same wait for the session's first frame,
            which includes ICE connectivity checks.
    """

    kind = "nest"

    def __init__(
        self,
        client: LiveStreamCommands,
        device: str,
        *,
        open_timeout: float = OPEN_TIMEOUT_S,
        read_timeout: float = READ_TIMEOUT_S,
        first_frame_timeout: float = FIRST_FRAME_TIMEOUT_S,
    ) -> None:
        self._client = client
        self._device = device
        super().__init__(
            device.rsplit("/", 1)[-1],
            open_timeout=open_timeout,
            read_timeout=read_timeout,
            first_frame_timeout=first_frame_timeout,
        )

    def _live(self) -> AbstractAsyncContextManager[LiveStream]:
        return NestLiveStream(self._client, self._device)
