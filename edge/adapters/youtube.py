"""YouTube adapter: a public live stream read as HLS, resolved with yt-dlp.

A YouTube live stream has no fixed video URL. The watch page leads to an HLS
manifest whose URLs are signed, tied to the requesting address, and expire
after a few hours. The adapter therefore opens its own capture
(:meth:`YouTubeCamera.open_capture`): every (re)connect asks YouTube for a
fresh manifest, picks one video rendition, and hands that URL to FFmpeg.
:meth:`YouTubeCamera.stream_url` returns a ``youtube://`` label that carries
only the public video ID and is used in logs.

There are no credentials. The stream must be public and live; a finished
broadcast or an ordinary video is refused, because it would replay old
footage as if it were happening now.

HLS delivers video a segment at a time (about 5 s on the feed this was built
against), so FFmpeg hands over a segment's frames in a burst and then waits.
The capture paces them back out at the stream's frame rate; without that the
detector, which samples the latest frame, would see a few frames per segment.
Frames also trail the scene, by the tens of seconds HLS usually runs behind
live; the lag was not measured.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

from edge.adapters.base import AdapterError, HealthStatus, StreamProfile
from edge.capture import Capture, CaptureFactory, open_ffmpeg_capture

log = logging.getLogger(__name__)

DEFAULT_MAX_HEIGHT: Final = 1080
DEFAULT_FPS: Final = 30.0
RESOLVE_SOCKET_TIMEOUT_S: Final = 10.0
HLS_OPEN_TIMEOUT_MS: Final = 15_000
HLS_READ_TIMEOUT_MS: Final = 20_000
"""A read waits for the next segment to be published, so it gets several
segment lengths before the stream counts as dead."""
RESOLVE_COOLDOWN_S: Final = 30.0
RESOLVE_COOLDOWN_MAX_S: Final = 900.0
"""Wait after a refused resolve before YouTube is asked again; doubles per
failure up to the maximum. The stream reader retries every 30 s at most, and
that many requests from an address YouTube's bot check has already refused
keep the refusal in place."""
_PACE_RESET_S: Final = 1.0
_DETAIL_MAX: Final = 200


@dataclass(frozen=True)
class ResolvedStream:
    """One video rendition of a live stream, as YouTube offered it just now."""

    url: str
    """HLS playlist URL. Signed and short-lived: never logged, never stored."""
    width: int
    height: int
    fps: float
    title: str = ""
    channel: str = ""


Resolver = Callable[[str, int], ResolvedStream]
"""Finds the rendition to read for ``(video_id, max_height)``; raises
:class:`AdapterError` when the video is not a watchable live stream."""


class _QuietLogger:
    """Routes yt-dlp's messages to debug so they never reach stdout."""

    def debug(self, msg: str) -> None:
        log.debug("yt-dlp: %s", msg)

    def warning(self, msg: str) -> None:
        log.debug("yt-dlp warning: %s", msg)

    def error(self, msg: str) -> None:
        log.debug("yt-dlp error: %s", msg)


def _short(message: str) -> str:
    """First line of an error message, cut to a length fit for a log field."""
    lines = message.strip().splitlines()
    first = lines[0] if lines else ""
    return first.removeprefix("ERROR: ")[:_DETAIL_MAX]


def pick_format(formats: list[dict[str, Any]], max_height: int) -> dict[str, Any] | None:
    """Choose the HLS video rendition to read.

    The tallest rendition no taller than ``max_height`` wins; if every one is
    taller, the shortest. At equal height H.264 is preferred (every FFmpeg
    build decodes it), then the lower frame rate, then the higher bitrate.

    Args:
        formats: The ``formats`` list of a yt-dlp info dict.
        max_height: Tallest picture wanted, in pixels.

    Returns:
        The chosen format dict, or ``None`` if there is no HLS video rendition.
    """
    video = [
        f
        for f in formats
        if str(f.get("protocol", "")).startswith("m3u8")
        and f.get("vcodec") not in (None, "none")
        and f.get("height")
        and f.get("url")
    ]
    if not video:
        return None

    def preference(f: dict[str, Any]) -> tuple[bool, float, float]:
        h264 = str(f.get("vcodec", "")).startswith("avc1")
        return (h264, -float(f.get("fps") or DEFAULT_FPS), float(f.get("tbr") or 0.0))

    fitting = [f for f in video if int(f["height"]) <= max_height]
    if fitting:
        return max(fitting, key=lambda f: (int(f["height"]), *preference(f)))
    return min(video, key=lambda f: (int(f["height"]), *(-p for p in preference(f))))


def resolve_with_ytdlp(video_id: str, max_height: int) -> ResolvedStream:
    """Ask YouTube for the live stream's current HLS renditions and pick one.

    Makes a few HTTPS requests to ``www.youtube.com``. Nothing is downloaded
    or cached on disk.

    Args:
        video_id: The 11-character YouTube video ID.
        max_height: Tallest picture wanted, in pixels.

    Returns:
        The chosen rendition.

    Raises:
        AdapterError: If YouTube refuses, the video is not live right now, or
            it offers no HLS video.
    """
    # Imported here so yt-dlp (about a thousand extractor modules) loads only
    # on hosts that have a YouTube camera.
    import yt_dlp  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    options = {
        "quiet": True,
        "no_warnings": True,
        "logger": _QuietLogger(),
        "skip_download": True,
        "noplaylist": True,
        "cachedir": False,
        "socket_timeout": RESOLVE_SOCKET_TIMEOUT_S,
        "retries": 1,
        "extractor_retries": 1,
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    except yt_dlp.utils.YoutubeDLError as exc:
        msg = f"youtube {video_id}: {_short(str(exc))}"
        raise AdapterError(msg) from exc
    if not isinstance(info, dict) or not info.get("is_live"):
        status = info.get("live_status") if isinstance(info, dict) else None
        msg = f"youtube {video_id}: not live now (status {status or 'unknown'})"
        raise AdapterError(msg)
    chosen = pick_format(list(info.get("formats") or []), max_height)
    if chosen is None:
        msg = f"youtube {video_id}: no HLS video rendition offered"
        raise AdapterError(msg)
    return ResolvedStream(
        url=str(chosen["url"]),
        width=int(chosen.get("width") or 0),
        height=int(chosen["height"]),
        fps=float(chosen.get("fps") or DEFAULT_FPS),
        title=str(info.get("title") or ""),
        channel=str(info.get("channel") or info.get("uploader") or ""),
    )


def open_hls_capture(url: str) -> Capture:
    """Open an HLS playlist with FFmpeg, with timeouts sized for segments."""
    return open_ffmpeg_capture(
        url, open_timeout_ms=HLS_OPEN_TIMEOUT_MS, read_timeout_ms=HLS_READ_TIMEOUT_MS
    )


class PacedCapture:
    """Hands out a capture's frames no faster than the stream's frame rate.

    Each frame is due one frame interval after the one before. A frame that
    arrives early waits; one that arrives more than a second late (the
    network stalled) is passed straight on and the schedule restarts from it.

    Args:
        inner: The capture to read from.
        fps: Frame rate to pace at.
        clock: Monotonic clock, injectable for tests.
        sleep: Sleep function, injectable for tests.
    """

    def __init__(
        self,
        inner: Capture,
        fps: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._inner = inner
        self._interval = 1.0 / fps if fps > 0 else 1.0 / DEFAULT_FPS
        self._clock = clock
        self._sleep = sleep
        self._due: float | None = None

    def isOpened(self) -> bool:  # noqa: N802  # pylint: disable=invalid-name
        """Whether the underlying session opened."""
        return self._inner.isOpened()

    def read(self) -> tuple[bool, Any]:
        """Return the next frame once it is due."""
        ok, image = self._inner.read()
        if not ok:
            return ok, image
        now = self._clock()
        due = self._due
        if due is None or now - due > _PACE_RESET_S:
            due = now
        elif due > now:
            self._sleep(due - now)
        self._due = due + self._interval
        return ok, image

    def release(self) -> None:
        """Close the underlying session."""
        self._inner.release()


class YouTubeCamera:
    """A public YouTube live stream.

    YouTube offers several renditions, but the adapter reads one: two HLS
    sessions would not be frame-aligned, and boxes found on one could not be
    cropped from the other. Both profiles name the same stream and the camera
    runner opens it once.

    Args:
        camera_id: Identifier used in logs, file paths, and events.
        video_id: The 11-character video ID, the ``v=`` part of the watch URL.
        max_height: Tallest rendition to read, in pixels.
        resolver: Finds the rendition; tests inject a fake.
        capture_factory: Opens the HLS URL; tests inject a fake.
        clock: Monotonic clock, injectable for tests.
    """

    def __init__(
        self,
        camera_id: str,
        video_id: str,
        *,
        max_height: int = DEFAULT_MAX_HEIGHT,
        resolver: Resolver = resolve_with_ytdlp,
        capture_factory: CaptureFactory = open_hls_capture,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera_id = camera_id
        self.video_id = video_id
        self.max_height = max_height
        self._resolver = resolver
        self._capture_factory = capture_factory
        self._lock = threading.Lock()
        self._resolved: ResolvedStream | None = None
        self._error = ""
        self._clock = clock
        self._failures = 0
        self._retry_at = 0.0

    def __repr__(self) -> str:
        return f"YouTubeCamera(camera_id={self.camera_id!r}, video_id={self.video_id!r})"

    # pylint: disable-next=unused-argument
    def stream_url(self, profile: StreamProfile) -> str:  # noqa: ARG002 - one stream
        """Return a log label for the stream; it holds only the public video ID."""
        return f"youtube://{self.video_id}"

    def _resolve(self) -> ResolvedStream:
        with self._lock:
            wait = self._retry_at - self._clock()
            if wait > 0:
                msg = f"{self._error} (asking YouTube again in {wait:.0f}s)"
                raise AdapterError(msg)
        try:
            resolved = self._resolver(self.video_id, self.max_height)
        except AdapterError as exc:
            with self._lock:
                self._failures += 1
                cooldown = min(
                    RESOLVE_COOLDOWN_MAX_S, RESOLVE_COOLDOWN_S * 2 ** (self._failures - 1)
                )
                self._retry_at = self._clock() + cooldown
                self._resolved, self._error = None, str(exc)
            raise
        with self._lock:
            self._failures, self._retry_at = 0, 0.0
            self._resolved, self._error = resolved, ""
        return resolved

    # pylint: disable-next=unused-argument
    def open_capture(self, url: str) -> Capture:  # noqa: ARG002 - the label is not dialled
        """Resolve a fresh HLS URL and open it, paced to the stream's frame rate.

        Raises:
            AdapterError: If the stream cannot be resolved, or a resolve
                failed recently and its cooldown is still running; the
                reader retries.
        """
        resolved = self._resolve()
        log.info(
            "youtube stream resolved",
            extra={
                "camera": self.camera_id,
                "width": resolved.width,
                "height": resolved.height,
                "fps": resolved.fps,
            },
        )
        return PacedCapture(self._capture_factory(resolved.url), resolved.fps)

    def system_info(self) -> dict[str, str]:
        """Return the stream's title, channel and picture size, asking YouTube now.

        Raises:
            AdapterError: If the stream cannot be resolved.
        """
        resolved = self._resolve()
        return {
            "model": "youtube",
            "name": resolved.title,
            "channel": resolved.channel,
            "resolution": f"{resolved.width}x{resolved.height}",
        }

    def snapshot(self) -> bytes:
        """Snapshots are unsupported; the agent uses the decoded stream instead.

        Raises:
            AdapterError: Always.
        """
        msg = f"{self.camera_id}: youtube adapter has no snapshot endpoint"
        raise AdapterError(msg)

    def health(self) -> HealthStatus:
        """Report how the last resolve went, without a request to YouTube.

        Each (re)connect resolves the stream, so that outcome is current
        enough, and a request a minute per camera would invite YouTube's bot
        check. Stream liveness itself is measured by the capture loop.
        """
        with self._lock:
            resolved, error = self._resolved, self._error
        if error:
            return HealthStatus(ok=False, detail=error)
        if resolved is None:
            return HealthStatus(ok=True, model="youtube", detail="not resolved yet")
        return HealthStatus(ok=True, model="youtube", detail=f"live, {resolved.height}p")
