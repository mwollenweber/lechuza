"""EarthCam public webcams, read over HLS.

EarthCam shows each camera on a page under ``www.earthcam.com``, for example
``usa/louisiana/neworleans/bourbonstreet/?cam=bourbonstreet``. The page sets
``var json_base = {"cam": {<cam_name>: {..., "stream": <url>}}}``; ``stream``
is an HLS playlist on ``videos-N.earthcam.com`` with a short-lived token in
its query. The playlist server answers 403 unless the request carries the
page as Referer, as the site's own player sends it.

The adapter fetches the page every time a reader opens, so a reconnect gets a
fresh token, and opens the playlist with OpenCV's FFmpeg backend with that
Referer. :meth:`EarthCamCamera.stream_url` returns a label,
``earthcam://<cam>``, so no token reaches a log line.

HLS delivers a whole segment at once, faster than real time, while the
reader keeps only the newest frame. :class:`PacedCapture` therefore hands
frames out at the pace of their timestamps, as a camera would.

EarthCam owns these feeds. Use them only as EarthCam's terms or a
permission from EarthCam allow.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlsplit

import cv2
import httpx

from edge.adapters.base import AdapterError, HealthStatus, StreamProfile
from edge.capture import Capture, open_ffmpeg_capture

log = logging.getLogger(__name__)

EARTHCAM_HOST: Final = "www.earthcam.com"
STREAM_HOST_SUFFIX: Final = ".earthcam.com"
"""A page's stream URL must point at a host under this domain, over HTTPS."""
USER_AGENT: Final = "Mozilla/5.0 (Lechuza edge)"
"""Starts like a browser's, which the site expects, and says what is asking. No ``;``:
OpenCV's FFmpeg option string uses it as a separator and cannot escape it."""
PAGE_TIMEOUT_S: Final = 10.0
OPEN_TIMEOUT_MS: Final = 15_000
"""Opening fetches the playlist and a first segment of 1080p video."""
READ_TIMEOUT_MS: Final = 15_000
"""A read can wait for the next segment to be published."""
MAX_DRIFT_S: Final = 3.0
"""Frames further than this behind or ahead of their timestamps restart the pacing clock."""
_JSON_BASE: Final = "var json_base"


@dataclass(frozen=True)
class EarthCamStream:
    """What the page says about one camera."""

    cam: str
    url: str
    """The tokenised HLS playlist URL; never log it."""
    title: str = ""
    location: str = ""
    timezone: str = ""


def page_url(page: str, cam: str) -> str:
    """The camera's page: ``https://www.earthcam.com/<page>/?cam=<cam>``."""
    return f"https://{EARTHCAM_HOST}/{page.strip('/')}/?cam={cam}"


def parse_stream(html: str, cam: str) -> EarthCamStream:
    """Find ``cam``'s stream in a camera page.

    Args:
        html: The page.
        cam: The camera's ``cam_name``, as in the page's ``?cam=`` query.

    Returns:
        The camera's stream.

    Raises:
        AdapterError: If the page has no such camera, or its stream is not an
            HTTPS URL on an EarthCam host.
    """
    start = html.find(_JSON_BASE)
    brace = html.find("{", start) if start >= 0 else -1
    if brace < 0:
        msg = f"earthcam {cam}: page has no camera list"
        raise AdapterError(msg)
    try:
        base, _ = json.JSONDecoder().raw_decode(html, brace)
    except ValueError as exc:
        msg = f"earthcam {cam}: camera list is not JSON"
        raise AdapterError(msg) from exc
    cams = base.get("cam") if isinstance(base, dict) else None
    entry = cams.get(cam) if isinstance(cams, dict) else None
    if not isinstance(entry, dict):
        names = sorted(cams) if isinstance(cams, dict) else []
        msg = f"earthcam {cam}: not on this page (it lists {', '.join(names) or 'nothing'})"
        raise AdapterError(msg)
    url = entry.get("stream")
    parts = urlsplit(url) if isinstance(url, str) else None
    if (
        parts is None
        or parts.scheme != "https"
        or not (parts.hostname or "").endswith(STREAM_HOST_SUFFIX)
    ):
        msg = f"earthcam {cam}: page gives no HTTPS stream on an EarthCam host"
        raise AdapterError(msg)
    place = ", ".join(str(entry[k]) for k in ("city", "state") if entry.get(k))
    return EarthCamStream(
        cam=cam,
        url=str(url),
        title=str(entry.get("title") or ""),
        location=place,
        timezone=str(entry.get("timezone") or ""),
    )


class PacedCapture:
    """Hand out an HLS capture's frames at the pace of their timestamps.

    The first frame anchors stream time to the clock; each later frame is
    held until its timestamp comes due. When the stream stalls (frames fall
    more than ``max_drift_s`` behind) or its timestamps jump forward or back
    by more than that, the anchor moves to the current frame rather than
    racing to catch up or counting on from stale timestamps.

    Args:
        capture: The underlying capture.
        clock: Monotonic clock.
        sleep: Waits; tests pass a fake.
        max_drift_s: How far a frame may be off its timestamp before re-anchoring.
    """

    def __init__(
        self,
        capture: Capture,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        max_drift_s: float = MAX_DRIFT_S,
    ) -> None:
        self._capture = capture
        self._clock = clock
        self._sleep = sleep
        self._max_drift = max_drift_s
        fps = float(self._get(cv2.CAP_PROP_FPS))
        self._frame_s = 1.0 / fps if 1.0 <= fps <= 120.0 else 1.0 / 25.0
        self._anchor: tuple[float, float] | None = None
        """(clock, stream seconds) of the frame the pacing is measured from."""
        self._last_pts = -1.0

    def _get(self, prop: int) -> float:
        get = getattr(self._capture, "get", None)
        return float(get(prop)) if get is not None else 0.0

    def isOpened(self) -> bool:  # noqa: N802  # pylint: disable=invalid-name
        """Whether the underlying session opened."""
        return self._capture.isOpened()

    def read(self) -> tuple[bool, Any]:
        """Read the next frame, waiting until its timestamp is due."""
        ok, image = self._capture.read()
        if not ok:
            return ok, image
        pts = self._get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        now = self._clock()
        if pts < self._last_pts - self._max_drift:
            # The timestamps restarted (an encoder restart or a discontinuity).
            # Follow them again; counting from the old ones would pace at the
            # nominal rate for the rest of the session, and drift if it is wrong.
            self._last_pts = pts
            self._anchor = (now, pts)
            return ok, image
        if pts <= self._last_pts:
            # No usable timestamp: count frames at the nominal rate instead.
            pts = self._last_pts + self._frame_s
        self._last_pts = pts
        if self._anchor is None:
            self._anchor = (now, pts)
            return ok, image
        wall0, pts0 = self._anchor
        wait = wall0 + (pts - pts0) - now
        if abs(wait) > self._max_drift:
            self._anchor = (now, pts)
        elif wait > 0:
            self._sleep(wait)
        return ok, image

    def release(self) -> None:
        """Close the underlying session."""
        self._capture.release()


class EarthCamCamera:
    """One EarthCam webcam, read over HLS with a fresh token per session.

    EarthCam offers one stream per camera; ``sub`` and ``main`` both read it.

    Args:
        camera_id: Identifier used in logs, file paths, and events.
        page: Path of the camera's page under ``www.earthcam.com``.
        cam: The camera's ``cam_name`` on that page.
        http_client: Fetches the page; tests inject one.
        capture_factory: Opens the playlist; tests inject one.
    """

    def __init__(
        self,
        camera_id: str,
        page: str,
        cam: str,
        *,
        http_client: httpx.Client | None = None,
        capture_factory: Callable[..., Capture] = open_ffmpeg_capture,
    ) -> None:
        self.camera_id = camera_id
        self.cam = cam
        self.page_url = page_url(page, cam)
        self._client = http_client or httpx.Client(
            timeout=PAGE_TIMEOUT_S,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=False,
        )
        self._open = capture_factory
        self._last: EarthCamStream | None = None

    def __repr__(self) -> str:
        return f"EarthCamCamera(camera_id={self.camera_id!r}, cam={self.cam!r})"

    def resolve(self) -> EarthCamStream:
        """Fetch the page and return the camera's current stream.

        Raises:
            AdapterError: If the page cannot be fetched or does not list the camera.
        """
        try:
            response = self._client.get(self.page_url)
        except httpx.HTTPError as exc:
            msg = f"earthcam {self.cam}: page fetch failed ({type(exc).__name__})"
            raise AdapterError(msg) from exc
        if response.status_code != httpx.codes.OK:
            msg = f"earthcam {self.cam}: page answered HTTP {response.status_code}"
            raise AdapterError(msg)
        stream = parse_stream(response.text, self.cam)
        self._last = stream
        return stream

    # pylint: disable-next=unused-argument
    def stream_url(self, profile: StreamProfile) -> str:  # noqa: ARG002 - one stream
        """Return a log label for the camera's single stream; it carries no token."""
        return f"earthcam://{self.cam}"

    # pylint: disable-next=unused-argument
    def open_capture(self, url: str) -> Capture:  # noqa: ARG002 - the label is not dialled
        """Fetch a fresh playlist URL and open it, paced to real time."""
        stream = self.resolve()
        capture = self._open(
            stream.url,
            {"referer": self.page_url, "user_agent": USER_AGENT},
            open_timeout_ms=OPEN_TIMEOUT_MS,
            read_timeout_ms=READ_TIMEOUT_MS,
        )
        return PacedCapture(capture)

    def system_info(self) -> dict[str, str]:
        """Return what the page last said about the camera; empty before the first fetch."""
        stream = self._last
        if stream is None:
            return {}
        info = {"title": stream.title, "location": stream.location, "timezone": stream.timezone}
        return {k: v for k, v in info.items() if v}

    def snapshot(self) -> bytes:
        """Snapshots are unsupported; the agent uses the decoded stream instead.

        Raises:
            AdapterError: Always.
        """
        msg = f"{self.camera_id}: earthcam adapter has no snapshot endpoint"
        raise AdapterError(msg)

    def health(self) -> HealthStatus:
        """Fetch the page and check that it still lists the camera with a stream."""
        started = time.monotonic()
        try:
            stream = self.resolve()
        except AdapterError as exc:
            return HealthStatus(ok=False, detail=str(exc))
        return HealthStatus(
            ok=True,
            model="EarthCam",
            latency_ms=(time.monotonic() - started) * 1000,
            detail=stream.title,
        )
