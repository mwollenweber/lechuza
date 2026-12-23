"""A Ring live view presented as the capture interface :class:`StreamReader` reads.

OpenCV cannot open a Ring camera: its video comes from Ring's servers over
WebRTC, set up on Ring's signalling socket. :class:`RingCapture` runs one
:class:`RingLiveStream` on a private event loop in a background thread and
hands the reader decoded BGR frames through ``read()`` (see
:class:`edge.webrtc_capture.WebRtcCapture`). When the live view ends (Ring
ends every one after a while, a camera goes offline, the socket drops)
``read()`` fails, the reader releases the capture, and its usual backoff
opens a new live view.
"""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import Final

from edge.config import RING_OPEN_TIMEOUT_S
from edge.ring.webrtc import Connect, LiveTickets, RingLiveStream, connect_signalling
from edge.webrtc_capture import FIRST_FRAME_TIMEOUT_S, READ_TIMEOUT_S, LiveStream, WebRtcCapture

OPEN_TIMEOUT_S: Final = RING_OPEN_TIMEOUT_S
"""Longest wait for a live view; see :data:`edge.config.RING_OPEN_TIMEOUT_S`."""


class RingCapture(WebRtcCapture):
    """One live view of one Ring camera.

    Args:
        tickets: Source of the camera's device and a signalling ticket.
        camera_id: The camera, as ``tickets`` knows it.
        connect: Opens Ring's signalling socket, injectable for tests.
        open_timeout: Seconds to wait for the live view to deliver a video track.
        read_timeout: Seconds ``read()`` waits for a frame before failing.
        first_frame_timeout: The same wait for the live view's first frame,
            which includes ICE connectivity checks.
    """

    kind = "ring"

    def __init__(
        self,
        tickets: LiveTickets,
        camera_id: str,
        *,
        connect: Connect = connect_signalling,
        open_timeout: float = OPEN_TIMEOUT_S,
        read_timeout: float = READ_TIMEOUT_S,
        first_frame_timeout: float = FIRST_FRAME_TIMEOUT_S,
    ) -> None:
        self._tickets = tickets
        self._camera_id = camera_id
        self._connect = connect
        super().__init__(
            camera_id,
            open_timeout=open_timeout,
            read_timeout=read_timeout,
            first_frame_timeout=first_frame_timeout,
        )

    def _live(self) -> AbstractAsyncContextManager[LiveStream]:
        return RingLiveStream(self._tickets, self._camera_id, connect=self._connect)
