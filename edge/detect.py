"""Vehicle and person detection on sampled frames, with presence tracking.

The worker samples one frame in N from a stream reader, runs the object
detector, applies the camera's zones, and keeps the last time each category
(vehicle, person) was seen. The runner uses that to decide when a thumbnail
is worth writing; the log gets one line when something appears and one when
it has gone, not one per frame.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from edge.capture import CapturedFrame, FrameSampler, StreamReader
from edge.config import DetectionConfig, ZonesConfig
from edge.turns import CameraTurns
from vision.objects import Category, ObjectBackend, ObjectDetection, ObjectDetector, RfDetrBackend
from vision.parking import StaticFilter
from vision.zones import Zone, ZoneFilter

log = logging.getLogger(__name__)

ObjectBackendFactory = Callable[[DetectionConfig], ObjectBackend]
CATEGORIES: tuple[Category, ...] = ("vehicle", "person")
BOX_CURRENT_S: Final = 1.0
"""Seconds the last frame's boxes show where things are; older ones show where they were."""
BOX_AGE_LIMIT_S: Final = 10.0
"""Longest the last frame's boxes are handed out, however slowly detection runs."""


def default_object_backend(config: DetectionConfig) -> ObjectBackend:
    """Build the RF-DETR backend named by ``config``."""
    return RfDetrBackend(config.model, threads=config.onnx_threads)


@dataclass(frozen=True)
class DetectionStats:
    """Counters for the metrics endpoint."""

    frames_analysed: int
    detections: dict[str, int]
    present: dict[str, bool]
    inference_ms: float
    ready: bool
    failed: bool
    parked_now: int = 0


class DetectionWorker(threading.Thread):
    """Run vehicle and person detection on sampled frames from one reader.

    Args:
        camera_id: For logs.
        config: Detection settings.
        zones: Camera zones applied to every detection.
        reader: Returns the reader to sample from, or ``None`` while it is not up.
        backend_factory: Builds the detector; tests inject a fake.
        turns: The camera's turns at inference; never waits when omitted.
        clock: Monotonic clock.
    """

    def __init__(
        self,
        camera_id: str,
        config: DetectionConfig,
        zones: ZonesConfig,
        reader: Callable[[], StreamReader | None],
        *,
        backend_factory: ObjectBackendFactory = default_object_backend,
        turns: CameraTurns | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name=f"detect:{camera_id}", daemon=True)
        self._turns = turns if turns is not None else CameraTurns()
        self.camera_id = camera_id
        self.config = config
        self._zones = ZoneFilter(
            include=Zone(zones.include) if zones.include else None,
            exclude=[Zone(z) for z in zones.exclude],
        )
        self._reader = reader
        self._backend_factory = backend_factory
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._detector: ObjectDetector | None = None
        self._sampler = FrameSampler(config.every_nth_frame)
        self._frames = 0
        self._counts: dict[str, int] = dict.fromkeys(CATEGORIES, 0)
        self._last_seen: dict[str, float] = {}
        self._announced: set[str] = set()
        self._static = StaticFilter(parked_after_s=config.parked_after_s)
        self._parked_now = 0
        self._latest: tuple[float, int, int, list[ObjectDetection]] | None = None
        self._took_s: deque[float] = deque([0.0, 0.0], maxlen=2)
        """Seconds each of the last two frames took from sampled to analysed: its
        wait for a turn and the model pass."""
        self._inference_ms = 0.0
        self._failed = False

    # -- queries --------------------------------------------------------------

    def last_seen(self, category: str) -> float | None:
        """Monotonic time ``category`` was last detected, or ``None``."""
        with self._lock:
            return self._last_seen.get(category)

    def boxes_current(self) -> bool:
        """Whether the last frame's boxes are new enough to hold what they were drawn round.

        :meth:`latest_objects` hands out older ones too. Whatever is in such
        a box now may be another vehicle or person, so a caller that adds up
        what it sees over several frames must not take them for one. Ask
        before taking the boxes: new ones may arrive in between, never older.
        """
        with self._lock:
            latest = self._latest
        return latest is not None and self._clock() - latest[0] <= BOX_CURRENT_S

    def latest_objects(
        self, category: Category, max_age_s: float = BOX_CURRENT_S
    ) -> tuple[int, int, list[ObjectDetection]] | None:
        """Objects of one category seen in the last analysed frame, with that frame's size.

        Parked objects are not among them: once a vehicle has sat still for
        ``parked_after_s`` it leaves this list, so the workers that cut
        crops from these boxes stop spending inference on it.

        A detector that waits for its turn (``edge.turns``) or runs on a busy
        host gives boxes further apart than ``max_age_s``. They are then kept
        until the next are due, twice what the slower of the last two frames
        took, and :data:`BOX_AGE_LIMIT_S` at most: older boxes show where
        things were, but with none the analyses that cut their crops from
        them would stop between one detection and the next. See
        :meth:`boxes_current` for telling them apart.

        Args:
            category: ``vehicle`` or ``person``.
            max_age_s: Ignore results older than this, or than the detector's
                own pace allows when that is longer.

        Returns:
            ``(width, height, objects)`` or ``None`` when nothing recent exists.
        """
        with self._lock:
            latest = self._latest
            took = max(self._took_s)
        limit = max(max_age_s, min(2 * took, BOX_AGE_LIMIT_S))
        if latest is None or self._clock() - latest[0] > limit:
            return None
        _, width, height, found = latest
        return width, height, [d for d in found if d.category == category]

    def latest_persons(
        self, max_age_s: float = BOX_CURRENT_S
    ) -> tuple[int, int, list[ObjectDetection]] | None:
        """People seen in the last analysed frame; see :meth:`latest_objects`."""
        return self.latest_objects("person", max_age_s)

    def present(self, category: str, now: float | None = None) -> bool:
        """Whether ``category`` was seen within ``presence_s`` of ``now``."""
        seen = self.last_seen(category)
        if seen is None:
            return False
        return (self._clock() if now is None else now) - seen <= self.config.presence_s

    def stats(self) -> DetectionStats:
        """Snapshot of the counters."""
        now = self._clock()
        with self._lock:
            return DetectionStats(
                frames_analysed=self._frames,
                detections=dict(self._counts),
                present={
                    c: (c in self._last_seen and now - self._last_seen[c] <= self.config.presence_s)
                    for c in CATEGORIES
                },
                inference_ms=self._inference_ms,
                ready=self._detector is not None,
                failed=self._failed,
                parked_now=self._parked_now,
            )

    def stop(self, timeout: float | None = 30.0) -> None:
        """Stop the thread."""
        self._stop.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    # -- thread body ------------------------------------------------------------

    def run(self) -> None:
        """Load the model, then sample and analyse frames until stopped."""
        if not self._load():
            return
        while not self._stop.is_set():
            latest = self._sampler.next(self._reader())
            if latest is None:
                self._stop.wait(0.02)
                continue
            due = self._clock()
            with self._turns.take(first=True):
                # The frame may have aged while waiting; where things are now matters more.
                self.process(self._sampler.newest(self._reader(), latest), due=due)
            self._announce_departures()

    def _load(self) -> bool:
        try:
            backend = self._backend_factory(self.config)
        except Exception:  # pylint: disable=broad-exception-caught
            # A missing model must not take the capture threads down.
            log.exception("object detector failed to load", extra={"camera": self.camera_id})
            with self._lock:
                self._failed = True
            return False
        detector = ObjectDetector(
            backend, min_confidence=self.config.min_confidence, model=self.config.model
        )
        with self._lock:
            self._detector = detector
        log.info(
            "object detector ready",
            extra={"camera": self.camera_id, "models": detector.model_versions},
        )
        return True

    def process(  # pylint: disable=too-many-locals
        self, captured: CapturedFrame, *, due: float | None = None
    ) -> list[ObjectDetection]:
        """Detect in one frame, apply zones, and update presence.

        Args:
            captured: The sampled frame.
            due: When a frame was sampled for this analysis, if it then waited
                for a turn; the boxes are kept that much longer (see
                :meth:`latest_objects`).

        Returns:
            Detections that passed the zones.
        """
        detector = self._detector
        if detector is None:
            return []
        started = self._clock()
        height, width = captured.image.shape[:2]
        in_zone = [
            d for d in detector.detect(captured.image) if self._zones.allows(d.box, width, height)
        ]
        elapsed_ms = (self._clock() - started) * 1000
        now = self._clock()
        took_s = now - (started if due is None else due)
        # Only this thread writes _took_s, so it is read without the lock.
        slower_s = max(took_s, *self._took_s)
        # A car that has sat still for parked_after_s is parked: it is not
        # "vehicle present" for thumbnails or announcements. Frames further
        # apart than the filter remembers would make it new in each of them.
        found = [
            d
            for d, is_active in zip(
                in_zone,
                self._static.active([d.box for d in in_zone], now, pace_s=slower_s),
                strict=True,
            )
            if is_active
        ]
        self._parked_now = len(in_zone) - len(found)
        log.debug(
            "detection frame analysed",
            extra={
                "camera": self.camera_id,
                "seq": captured.seq,
                "objects": [(d.label, round(d.confidence, 2)) for d in found],
                "inference_ms": round(elapsed_ms, 1),
            },
        )
        with self._lock:
            self._latest = (now, width, height, found)
            self._took_s.append(took_s)
            self._frames += 1
            self._inference_ms = (
                elapsed_ms if self._frames == 1 else 0.9 * self._inference_ms + 0.1 * elapsed_ms
            )
            for det in found:
                self._counts[det.category] += 1
                self._last_seen[det.category] = now
        for category in CATEGORIES:
            members = [d for d in found if d.category == category]
            if members and category not in self._announced:
                self._announced.add(category)
                best = max(members, key=lambda d: d.confidence)
                log.info(
                    "%s detected",
                    category,
                    extra={
                        "camera": self.camera_id,
                        "seq": captured.seq,
                        "count": len(members),
                        "label": best.label,
                        "confidence": round(best.confidence, 2),
                        "box": f"{best.box.x1},{best.box.y1}-{best.box.x2},{best.box.y2}",
                    },
                )
        return found

    def _announce_departures(self) -> None:
        now = self._clock()
        for category in list(self._announced):
            if not self.present(category, now):
                self._announced.discard(category)
                log.info("%s left frame", category, extra={"camera": self.camera_id})
