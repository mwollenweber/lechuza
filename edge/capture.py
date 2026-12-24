"""RTSP capture with automatic reconnect.

A :class:`StreamReader` owns one RTSP session on a background thread. It reads
every frame the decoder produces (dropping, never queueing, so the decoder
stays current) and keeps only the latest one for consumers. When the camera
reboots or the Wi-Fi drops, the read fails, the session is released, and the
reader reconnects with exponential backoff. Nothing is ever written to disk
here; raw video stays in memory on the edge host.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol

import cv2

from edge.adapters.base import mask_url
from vision.image import Frame

log = logging.getLogger(__name__)

FFMPEG_CAPTURE_OPTIONS: Final = "rtsp_transport;tcp|timeout;5000000|stimeout;5000000"
"""Value for ``OPENCV_FFMPEG_CAPTURE_OPTIONS``.

TCP transport because UDP corrupts HEVC frames over this Wi-Fi link. The
socket timeout is given under both its FFmpeg 4 name (``stimeout``) and its
FFmpeg 5+ name (``timeout``); whichever the bundled FFmpeg knows is applied
and the other is ignored.
"""

OPEN_TIMEOUT_MS: Final = 5000
READ_TIMEOUT_MS: Final = 5000
FRESH_FRAME_WINDOW_S: Final = 2.0
_FPS_WINDOW: Final = 200


class Capture(Protocol):
    """The subset of ``cv2.VideoCapture`` the reader uses; tests fake this."""

    def isOpened(self) -> bool:  # noqa: N802  # pylint: disable=invalid-name
        """Whether the session opened successfully."""

    def read(self) -> tuple[bool, Any]:
        """Grab and decode the next frame."""

    def release(self) -> None:
        """Close the session."""


CaptureFactory = Callable[[str], Capture]
"""Opens a capture for an RTSP URL. The default uses OpenCV's FFmpeg backend."""


_OPTIONS_ENV: Final = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
_options_lock = threading.Lock()
"""OpenCV reads FFmpeg options only from the environment, when a capture opens.
An open that adds options changes the variable for its own open and puts it
back, holding this lock so two such opens do not mix their options. Plain opens
do not take it: a hung open would otherwise stop every camera's reconnect, and
the worst a plain open can see is another camera's HTTP Referer and User-Agent."""


def open_ffmpeg_capture(
    url: str,
    options: Mapping[str, str] | None = None,
    *,
    open_timeout_ms: int = OPEN_TIMEOUT_MS,
    read_timeout_ms: int = READ_TIMEOUT_MS,
) -> Capture:
    """Open ``url`` with OpenCV's FFmpeg backend, TCP transport, and timeouts.

    Args:
        url: RTSP URL, credentials embedded, or another URL FFmpeg can open.
        options: Extra FFmpeg options for this open only, for example an HTTP
            ``referer``. Keys and values may not contain ``;`` or ``|``, the
            separators of OpenCV's option string.
        open_timeout_ms: Longest wait for the session to open.
        read_timeout_ms: Longest wait for one frame.

    Returns:
        The capture; check ``isOpened()`` before use.

    Raises:
        ValueError: If an option would break the option string.
    """
    extra = ""
    if options:
        for key, value in options.items():
            if any(sep in key + value for sep in ";|"):
                msg = f"capture option {key!r} contains ';' or '|'"
                raise ValueError(msg)
        extra = "|".join(f"{key};{value}" for key, value in options.items())
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        open_timeout_ms,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        read_timeout_ms,
    ]
    os.environ.setdefault(_OPTIONS_ENV, FFMPEG_CAPTURE_OPTIONS)
    if not extra:
        return cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
    with _options_lock:
        base = os.environ[_OPTIONS_ENV]
        os.environ[_OPTIONS_ENV] = f"{base}|{extra}"
        try:
            return cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
        finally:
            os.environ[_OPTIONS_ENV] = base


@dataclass(frozen=True)
class CapturedFrame:
    """One decoded frame with the time it arrived."""

    image: Frame
    captured_at: float
    """Wall-clock time (``time.time()``)."""
    monotonic: float
    """``time.monotonic()`` reading, for age calculations."""
    seq: int
    """Frame counter for this reader, starting at 1."""


class FrameSampler:
    """Picks every nth new frame from whichever reader currently serves a stream.

    ``seq`` counts per reader, so when the agent replaces a wedged reader the
    new one starts again at 1. The sampler forgets the last ``seq`` whenever
    the reader object changes; comparing against the old reader's count would
    skip every frame until the new reader caught up, hours later.
    """

    def __init__(self, every_nth_frame: int) -> None:
        self._every_nth = every_nth_frame
        self._reader: object | None = None
        self._last_seq = 0

    def next(self, reader: StreamReader | None) -> CapturedFrame | None:
        """The reader's latest frame if it is due for analysis, else ``None``."""
        if reader is None:
            return None
        if reader is not self._reader:
            self._reader = reader
            self._last_seq = 0
        latest = reader.latest()
        if latest is None or latest.seq - self._last_seq < self._every_nth:
            return None
        self._last_seq = latest.seq
        return latest

    def newest(self, reader: StreamReader | None, taken: CapturedFrame) -> CapturedFrame:
        """The reader's latest frame in place of ``taken``, for a worker that had to wait."""
        latest = reader.latest() if reader is not None and reader is self._reader else None
        if latest is None or latest.seq <= taken.seq:
            return taken
        self._last_seq = latest.seq
        return latest


@dataclass(frozen=True)
class StreamStats:
    """Snapshot of a reader's counters for the metrics endpoint."""

    frames: int
    reconnects: int
    fps: float
    last_frame_age_s: float | None
    connected: bool


class Backoff:
    """Exponential delay between reconnect attempts.

    Args:
        initial: First delay in seconds.
        maximum: Cap on the delay.
        factor: Multiplier applied after each call to :meth:`next_delay`.
    """

    def __init__(self, initial: float = 1.0, maximum: float = 30.0, factor: float = 2.0) -> None:
        self.initial = initial
        self.maximum = maximum
        self.factor = factor
        self._current = initial

    def next_delay(self) -> float:
        """Return the delay to wait now and grow the next one."""
        delay = self._current
        self._current = min(self.maximum, self._current * self.factor)
        return delay

    def reset(self) -> None:
        """Go back to the initial delay after a session proves healthy."""
        self._current = self.initial


class StreamReader(threading.Thread):
    """Background thread that keeps one RTSP stream decoded and reconnected.

    Args:
        name: Thread and log name, for example ``front-gate/sub``.
        url: RTSP URL with credentials; only its masked form is ever logged.
        capture_factory: How to open the URL; tests inject a fake.
        backoff: Reconnect delay policy.
        healthy_after_s: Seconds of continuous frames after which the backoff
            resets, so a flapping link does not reconnect in a tight loop.
        clock: Monotonic clock, injectable for tests.
    """

    def __init__(
        self,
        name: str,
        url: str,
        *,
        capture_factory: CaptureFactory = open_ffmpeg_capture,
        backoff: Backoff | None = None,
        healthy_after_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name=f"rtsp:{name}", daemon=True)
        self.stream_name = name
        self.masked_url = mask_url(url)
        self._url = url
        self._factory = capture_factory
        self._backoff = backoff or Backoff()
        self._healthy_after_s = healthy_after_s
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: CapturedFrame | None = None
        self._frames = 0
        self._reconnects = 0
        self._connected = False
        self._frame_times: deque[float] = deque(maxlen=_FPS_WINDOW)

    def __repr__(self) -> str:
        return f"StreamReader({self.stream_name!r}, {self.masked_url!r})"

    # -- public API ---------------------------------------------------------

    def latest(self) -> CapturedFrame | None:
        """Return the most recent frame, or ``None`` before the first one."""
        with self._lock:
            return self._latest

    def stats(self) -> StreamStats:
        """Return counters and the decode rate over the recent window."""
        now = self._clock()
        with self._lock:
            age = None if self._latest is None else now - self._latest.monotonic
            fps = self._fps_locked(now)
            return StreamStats(
                frames=self._frames,
                reconnects=self._reconnects,
                fps=fps,
                last_frame_age_s=age,
                connected=self._connected,
            )

    def stalled(self, max_age_s: float, connect_s: float | None = None) -> bool:
        """Whether the reader is stuck opening, or connected but gone quiet.

        A read that blocks past the FFmpeg timeout should not happen, but a
        wedged socket is exactly the failure a Wi-Fi camera produces, so the
        supervisor polls this and replaces the reader when it is true.

        Getting a session going is slower than keeping one going: a Nest open
        can wait out Google's command quota, and its first frame waits on ICE.
        So the open call and the wait for a session's first frame get
        ``connect_s``; once frames flow, each gap gets ``max_age_s``.

        Args:
            max_age_s: Allowed seconds between frames of a session.
            connect_s: Allowed seconds stuck in the open call, and from a
                session's start to its first frame. Defaults to ``max_age_s``.

        Returns:
            ``True`` if the reader is alive and has exceeded either allowance.
        """
        if not self.is_alive() or self._stop.is_set():
            return False
        if connect_s is None:
            connect_s = max_age_s
        now = self._clock()
        with self._lock:
            if self._opening_since is not None:
                # The open call itself can hang (a camera that accepts the
                # TCP connection and never answers RTSP); that is a wedge too.
                return now - self._opening_since > connect_s
            if not self._connected:
                return False
            latest = self._latest
            if latest is None or latest.monotonic < self._session_started:
                # No frame yet from this session. The latest one, if any, is
                # from the session before, which may have ended in a long
                # silence (a Nest read waits 15 s before it gives up).
                return now - self._session_started > connect_s
            return now - latest.monotonic > max_age_s

    def stop(self, timeout: float | None = 10.0) -> None:
        """Ask the thread to exit and wait for it.

        Args:
            timeout: Seconds to wait for the thread; ``None`` waits forever.
        """
        self._stop.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def abandon(self) -> None:
        """Signal stop without waiting; used when the read call is wedged."""
        self._stop.set()

    # -- thread body --------------------------------------------------------

    def run(self) -> None:
        """Reconnect loop; exits only when :meth:`stop` is called."""
        log.info("stream reader starting", extra={"stream": self.stream_name})
        while not self._stop.is_set():
            capture = self._open()
            if capture is None:
                self._wait_before_retry()
                continue
            try:
                self._read_loop(capture)
            finally:
                capture.release()
                with self._lock:
                    self._connected = False
            if not self._stop.is_set():
                with self._lock:
                    self._reconnects += 1
                self._wait_before_retry()
        log.info("stream reader stopped", extra={"stream": self.stream_name})

    def _open(self) -> Capture | None:
        log.info("opening stream", extra={"stream": self.stream_name, "url": self.masked_url})
        with self._lock:
            self._opening_since = self._clock()
        try:
            capture = self._factory(self._url)
        except Exception:  # pylint: disable=broad-exception-caught
            # Any backend failure is a retry, not a crash of the reader thread.
            log.exception("capture backend raised", extra={"stream": self.stream_name})
            return None
        finally:
            with self._lock:
                self._opening_since = None
        if not capture.isOpened():
            capture.release()
            log.warning("stream did not open", extra={"stream": self.stream_name})
            return None
        with self._lock:
            self._connected = True
            self._session_started = self._clock()
            self._frame_times.clear()
        return capture

    def _read_loop(self, capture: Capture) -> None:
        backoff_reset = False
        while not self._stop.is_set():
            ok, image = capture.read()
            if not ok or image is None:
                log.warning("stream read failed, reconnecting", extra={"stream": self.stream_name})
                return
            now = self._clock()
            with self._lock:
                self._frames += 1
                self._frame_times.append(now)
                self._latest = CapturedFrame(
                    image=image, captured_at=time.time(), monotonic=now, seq=self._frames
                )
                session_age = now - self._session_started
            if not backoff_reset and session_age >= self._healthy_after_s:
                self._backoff.reset()
                backoff_reset = True

    def _wait_before_retry(self) -> None:
        delay = self._backoff.next_delay()
        log.info(
            "retrying stream in %.1fs", delay, extra={"stream": self.stream_name, "delay_s": delay}
        )
        self._stop.wait(delay)

    _session_started: float = 0.0
    _opening_since: float | None = None

    def _fps_locked(self, now: float) -> float:
        times = self._frame_times
        if len(times) < 2 or now - times[-1] > FRESH_FRAME_WINDOW_S:
            return 0.0
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 0 else 0.0
