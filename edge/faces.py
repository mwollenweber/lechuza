"""Face detection on the edge: faces inside person boxes, one event per track.

The sub-stream detector says where people are; this worker cuts those
regions out of the chosen stream (the main stream, for resolution), runs
SCRFD on each, tracks the faces, and when a track ends writes one event
with the best face crop. No embedding is computed here; that is the cloud
worker's job. Everything stays local until the uplink sends it.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from edge.api_client import EventSpool
from edge.capture import CapturedFrame, FrameSampler, StreamReader
from edge.config import FaceConfig, ZonesConfig
from edge.detect import DetectionWorker
from vision.alpr import Box
from vision.crops import crop, draw_box
from vision.faces import FaceBackend, FaceDetection, FaceDetector, InsightFaceBackend
from vision.facetrack import FaceTracker, TrackedFace
from vision.image import encode_jpeg
from vision.zones import Zone, ZoneFilter

log = logging.getLogger(__name__)

FaceBackendFactory = Callable[[FaceConfig], FaceBackend]
EVENT_FILES = ("face.jpg", "frame.jpg", "annotated.jpg", "event.json")


def default_face_backend(config: FaceConfig) -> FaceBackend:
    """Build the InsightFace detector (detection model only)."""
    return InsightFaceBackend(with_embedding=False, threads=config.onnx_threads)


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class FaceEvent:
    """A written person event."""

    event_id: str
    directory: Path
    record: dict[str, object]


class FaceEventStore:
    """Write person events for one camera to disk.

    Args:
        root: The ``faces`` directory under the agent's data dir.
        camera_id: Camera the events belong to.
        retention_days: Sets ``expires_at`` on each event.
    """

    def __init__(self, root: Path, camera_id: str, *, retention_days: int = 30) -> None:
        self.directory = root / camera_id
        self.events_file = self.directory / "events.jsonl"
        self.camera_id = camera_id
        self.retention_days = retention_days

    def write(
        self,
        track: TrackedFace,
        *,
        stream: str,
        model_versions: dict[str, str],
        thresholds: dict[str, float],
    ) -> FaceEvent:
        """Persist a finished face track as one event."""
        best = track.best
        event_id = str(uuid.uuid7())
        directory = self.directory / event_id
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "face.jpg").write_bytes(encode_jpeg(best.crop, quality=95))
        (directory / "frame.jpg").write_bytes(encode_jpeg(best.frame, quality=90))
        annotated = draw_box(best.frame, best.detection.box, "face")
        (directory / "annotated.jpg").write_bytes(encode_jpeg(annotated, quality=85))
        record: dict[str, object] = {
            "event_id": event_id,
            "camera_id": self.camera_id,
            "kind": "person",
            "motion": "passing",
            "track_id": track.track_id,
            "started_at": _iso(track.started_at),
            "ended_at": _iso(track.ended_at),
            "stream": stream,
            "frame_seq": best.seq,
            "hits": track.hits,
            "face": best.detection.to_dict(),
            "model_versions": model_versions,
            "thresholds": thresholds,
            "expires_at": _iso(
                track.ended_at + timedelta(days=self.retention_days).total_seconds()
            ),
            "hotlist_hits": [],
            "files": {name: name for name in EVENT_FILES if name != "event.json"},
        }
        (directory / "event.json").write_text(json.dumps(record, indent=2))
        with self.events_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return FaceEvent(event_id=event_id, directory=directory, record=record)


@dataclass(frozen=True)
class FaceStats:
    """Counters for the metrics endpoint."""

    frames_analysed: int
    faces: int
    events: int
    inference_ms: float
    tracks_active: int
    ready: bool
    failed: bool


class FaceWorker(threading.Thread):
    """Find faces in person boxes on sampled frames and emit one event per track.

    Args:
        camera_id: For logs and the event store.
        config: Face settings.
        zones: Camera zones; a face outside them is ignored.
        reader: Returns the reader of the analysed stream, or ``None``.
        persons: The detection worker, for where people are.
        store: Where events are written.
        spool: Queue of events to send; ``None`` keeps events local.
        backend_factory: Builds the detector; tests inject a fake.
        clock: Monotonic clock.
    """

    def __init__(
        self,
        camera_id: str,
        config: FaceConfig,
        zones: ZonesConfig,
        reader: Callable[[], StreamReader | None],
        *,
        persons: DetectionWorker | None,
        store: FaceEventStore,
        spool: EventSpool | None = None,
        backend_factory: FaceBackendFactory = default_face_backend,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name=f"faces:{camera_id}", daemon=True)
        self.camera_id = camera_id
        self.config = config
        self.store = store
        self._zones = ZoneFilter(
            include=Zone(zones.include) if zones.include else None,
            exclude=[Zone(z) for z in zones.exclude],
        )
        self._reader = reader
        self._persons = persons
        self._spool = spool
        self._backend_factory = backend_factory
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._detector: FaceDetector | None = None
        self._tracker = FaceTracker(
            max_missed_frames=config.max_missed_frames,
            min_hits=config.min_hits,
            max_jump_fraction=config.max_jump_fraction,
            on_track_confirmed=self._log_confirmed,
        )
        self._sampler = FrameSampler(config.every_nth_frame)
        self._frames = 0
        self._faces = 0
        self._events = 0
        self._inference_ms = 0.0
        self._failed = False
        self.last_face_at: float | None = None

    def stats(self) -> FaceStats:
        """Snapshot of the counters."""
        with self._lock:
            return FaceStats(
                frames_analysed=self._frames,
                faces=self._faces,
                events=self._events,
                inference_ms=self._inference_ms,
                tracks_active=self._tracker.active,
                ready=self._detector is not None,
                failed=self._failed,
            )

    def stop(self, timeout: float | None = 30.0) -> None:
        """Stop, flushing open tracks to disk first."""
        self._stop.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def run(self) -> None:
        """Load the detector, then sample and analyse frames until stopped."""
        if not self._load():
            return
        while not self._stop.is_set():
            latest = self._sampler.next(self._reader())
            if latest is None:
                self._stop.wait(0.02)
                continue
            self.process(latest)
        self.finish()

    def _load(self) -> bool:
        try:
            backend = self._backend_factory(self.config)
        except Exception:  # pylint: disable=broad-exception-caught
            # A missing model pack must not take the capture threads down.
            log.exception("face detector failed to load", extra={"camera": self.camera_id})
            with self._lock:
                self._failed = True
            return False
        detector = FaceDetector(
            backend, min_score=self.config.min_score, min_size=self.config.min_size
        )
        with self._lock:
            self._detector = detector
        log.info(
            "face detector ready",
            extra={"camera": self.camera_id, "models": detector.model_versions},
        )
        return True

    def person_regions(self, width: int, height: int) -> list[Box]:
        """Person boxes from the detector, scaled to the analysed frame and padded."""
        if self._persons is None:
            return []
        latest = self._persons.latest_persons()
        if latest is None:
            return []
        src_w, src_h, persons = latest
        sx, sy = width / max(1, src_w), height / max(1, src_h)
        regions: list[Box] = []
        for person in persons:
            b = person.box
            scaled = Box(int(b.x1 * sx), int(b.y1 * sy), int(b.x2 * sx), int(b.y2 * sy))
            regions.append(scaled.expand(self.config.person_padding, width, height))
        return regions

    def process(self, captured: CapturedFrame) -> list[FaceEvent]:
        """Find faces in the people of one frame, track them, write ended tracks."""
        detector = self._detector
        if detector is None:
            return []
        height, width = captured.image.shape[:2]
        started = self._clock()
        faces: list[FaceDetection] = []
        for region in self.person_regions(width, height):
            if region.area == 0:
                continue
            found = detector.detect(crop(captured.image, region), offset=(region.x1, region.y1))
            faces.extend(f for f in found if self._zones.allows(f.box, width, height))
        elapsed_ms = (self._clock() - started) * 1000
        if faces:
            self.last_face_at = self._clock()
            log.info(
                "face detected",
                extra={
                    "camera": self.camera_id,
                    "seq": captured.seq,
                    "count": len(faces),
                    "largest_px": faces[0].size,
                    "score": round(faces[0].score, 2),
                },
            )
        with self._lock:
            finished = self._tracker.update(
                faces, captured.image, captured_at=captured.captured_at, seq=captured.seq
            )
            self._frames += 1
            self._faces += len(faces)
            self._inference_ms = (
                elapsed_ms if self._frames == 1 else 0.9 * self._inference_ms + 0.1 * elapsed_ms
            )
        return self._write(finished)

    def finish(self) -> list[FaceEvent]:
        """End every open track and write its event."""
        with self._lock:
            finished = self._tracker.flush()
        return self._write(finished)

    def _write(self, finished: list[TrackedFace]) -> list[FaceEvent]:
        if self._detector is None:
            return []
        events: list[FaceEvent] = []
        for track in finished:
            try:
                event = self.store.write(
                    track,
                    stream=self.config.stream,
                    model_versions=self._detector.model_versions,
                    thresholds=self._detector.thresholds,
                )
            except OSError:
                log.exception("face event write failed", extra={"camera": self.camera_id})
                continue
            events.append(event)
            with self._lock:
                self._events += 1
            if self._spool is not None:
                self._spool.enqueue(event.directory)
            log.info(
                "face event: person left frame, best face chosen",
                extra={
                    "camera": self.camera_id,
                    "event_id": event.event_id,
                    "track_id": track.track_id,
                    "hits": track.hits,
                    "face_px": track.best.detection.size,
                    "dir": str(event.directory),
                },
            )
        return events

    def _log_confirmed(self, track: TrackedFace) -> None:
        log.info(
            "face track confirmed: seen in %d consecutive frames, tracking",
            track.hits,
            extra={"camera": self.camera_id, "track_id": track.track_id},
        )
