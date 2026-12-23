"""A WebRTC session presented as the capture interface :class:`StreamReader` reads.

OpenCV cannot open a camera whose maker offers only WebRTC (Google Nest,
Ring). :class:`WebRtcCapture` runs one live session on a private event loop
in a background thread and hands the reader decoded BGR frames through
``read()``. When the session ends (the maker's time limit, a failed
connection, an API error) ``read()`` fails, the reader releases the capture,
and its usual backoff opens a new session.

A subclass says how its camera's session is negotiated (:meth:`WebRtcCapture._live`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import queue
import threading
import time
from contextlib import AbstractAsyncContextManager
from typing import Any, ClassVar, Final, Protocol, cast

from aiortc import MediaStreamTrack
from aiortc.mediastreams import MediaStreamError
from av import VideoFrame

from vision.image import Frame

log = logging.getLogger(__name__)

READ_TIMEOUT_S: Final = 15.0
"""Seconds without a frame before ``read()`` fails and the reader reconnects."""
FIRST_FRAME_TIMEOUT_S: Final = 45.0
"""Wait for a session's first frame. ICE to Google's media servers has been
seen to take more than 15 s on this network; giving up early only starts a
slower new session."""
_POLL_S: Final = 0.5


class LiveStream(Protocol):
    """A negotiated session: its video track, and when it can no longer continue."""

    video: MediaStreamTrack | None
    ended: asyncio.Event


class WebRtcCapture:
    """One live WebRTC session to one camera.

    A subclass sets what its session needs on itself before it calls this
    initializer, which starts the session and waits for it to open.

    Args:
        label: Names the camera in the thread's name and in ``repr``.
        open_timeout: Seconds to wait for the session to deliver a video track.
        read_timeout: Seconds ``read()`` waits for a frame before failing.
        first_frame_timeout: The same wait for the session's first frame,
            which includes ICE connectivity checks.
    """

    kind: ClassVar[str] = "webrtc"
    """The camera's maker, in the thread's name and in log lines."""

    def __init__(
        self,
        label: str,
        *,
        open_timeout: float,
        read_timeout: float = READ_TIMEOUT_S,
        first_frame_timeout: float = FIRST_FRAME_TIMEOUT_S,
    ) -> None:
        self._label = label
        self._read_timeout = read_timeout
        self._first_frame_timeout = first_frame_timeout
        self._got_frame = False
        self._frames: queue.Queue[Frame] = queue.Queue(maxsize=1)
        self._opened = threading.Event()
        self._done = threading.Event()
        self._released = threading.Event()
        self._loop = asyncio.new_event_loop()
        self._task: asyncio.Task[None] | None = None
        self._thread = threading.Thread(target=self._run, name=f"{self.kind}:{label}", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + open_timeout
        while not (self._opened.is_set() or self._done.is_set()):
            if time.monotonic() >= deadline:
                log.warning("%s session did not open in %.0fs", self.kind, open_timeout)
                break
            self._opened.wait(_POLL_S)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._label!r})"

    def _live(self) -> AbstractAsyncContextManager[LiveStream]:
        """Negotiate the camera's session; entered and left on the background loop."""
        raise NotImplementedError

    def isOpened(self) -> bool:  # noqa: N802  # pylint: disable=invalid-name
        """Whether the session is live and delivering video."""
        return self._opened.is_set() and not self._done.is_set()

    def read(self) -> tuple[bool, Any]:
        """Return the newest decoded frame, waiting up to the read timeout.

        Returns:
            ``(True, frame)`` with a BGR image, or ``(False, None)`` once the
            session has ended or no frame arrived in time.
        """
        timeout = self._read_timeout if self._got_frame else self._first_frame_timeout
        waited = 0.0
        while waited < timeout:
            if self._released.is_set():
                return False, None
            try:
                image = self._frames.get(timeout=_POLL_S)
            except queue.Empty:
                if self._done.is_set():
                    return False, None
                waited += _POLL_S
                continue
            if self._released.is_set():
                # The pump may queue one last frame while release() cancels it.
                return False, None
            self._got_frame = True
            return True, image
        log.warning("no %s frame in %.0fs", self.kind, timeout)
        return False, None

    def release(self) -> None:
        """Stop the session and wait for the background thread to finish.

        ``read()`` fails from here on, even for a frame queued before the
        session stopped.
        """
        self._released.set()
        if not self._done.is_set():
            with contextlib.suppress(RuntimeError):  # the loop already closed
                self._loop.call_soon_threadsafe(self._cancel)
        self._thread.join(timeout=15.0)
        with contextlib.suppress(queue.Empty):
            self._frames.get_nowait()

    # -- background thread ----------------------------------------------------

    def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()

    def _run(self) -> None:
        try:
            self._task = self._loop.create_task(self._session())
            with contextlib.suppress(asyncio.CancelledError):
                self._loop.run_until_complete(self._task)
        finally:
            self._done.set()
            self._loop.close()

    async def _session(self) -> None:
        try:
            async with self._live() as live:
                self._opened.set()
                pump = asyncio.create_task(self._pump(live))
                ended = asyncio.create_task(live.ended.wait())
                try:
                    await asyncio.wait({pump, ended}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in (pump, ended):
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, MediaStreamError):
                            await task
        except Exception:  # pylint: disable=broad-exception-caught
            # Quota, an offline camera or a failed negotiation: the reader retries.
            log.exception("%s session failed", self.kind)

    async def _pump(self, live: LiveStream) -> None:
        if live.video is None:  # pragma: no cover - the session waits for it
            return
        while True:
            frame = await live.video.recv()
            if not isinstance(frame, VideoFrame):
                continue
            image = cast("Frame", frame.to_ndarray(format="bgr24"))
            # Keep only the newest frame, like the RTSP reader does.
            with contextlib.suppress(queue.Empty):
                self._frames.get_nowait()
            self._frames.put_nowait(image)
