"""Face detection on the edge: faces inside person boxes, one event per track.

The sub-stream detector says where people are; this worker cuts those
regions out of the chosen stream (the main stream, for resolution), runs
SCRFD on each, tracks the faces, and when a track ends writes one event
with the best face crop. No embedding is computed here; that is the cloud
worker's job. Everything stays local until the uplink sends it.

When police personnel detection runs on the camera (``edge.personnel``), a
finished face is matched to the person it was found on and its event
carries that person's police verdict. A face whose person is still in view
is held until the person leaves, or for ``personnel.face_hold_s``: lettering
on the back of a vest is read after the face has gone.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from edge.api_client import EventSpool
from edge.capture import CapturedFrame, FrameSampler, StreamReader
from edge.config import FaceConfig, ZonesConfig
from edge.detect import DetectionWorker
from edge.turns import CameraTurns
from vision.alpr import Box
from vision.crops import crop, draw_box
from vision.faces import FaceBackend, FaceDetection, FaceDetector, InsightFaceBackend
from vision.facetrack import FaceTracker, TrackedFace
from vision.image import encode_jpeg
from vision.personnel import FaceLink
from vision.zones import Zone, ZoneFilter

log = logging.getLogger(__name__)

FaceBackendFactory = Callable[[FaceConfig], FaceBackend]
EVENT_FILES = ("face.jpg", "frame.jpg", "annotated.jpg", "event.json")
MAX_HELD = 8
"""Finished faces kept waiting for their person's verdict; each holds a full frame."""


class PersonPolice(Protocol):
    """Says whether the person a face was found on is police; ``edge.personnel`` does."""

    def police_for(self, at: float, x: float, y: float, *, final: bool = False) -> FaceLink:
        """See :meth:`edge.personnel.PersonnelWorker.police_for`."""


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
        police: Mapping[str, object] | None = None,
    ) -> FaceEvent:
        """Persist a finished face track as one event.

        ``police`` is the verdict on the person the face was found on, when
        that person was judged police (``edge.personnel``).
        """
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
            **({"police": dict(police)} if police is not None else {}),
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
    held: int = 0
    """Finished faces waiting for their person's police verdict."""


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
        police: The camera's police personnel worker, asked about the person
            each finished face was found on; ``None`` when it does not run.
        police_hold_s: Longest a finished face waits for that answer.
        backend_factory: Builds the detector; tests inject a fake.
        turns: The camera's turns at inference; never waits when omitted.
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
        police: PersonPolice | None = None,
        police_hold_s: float = 60.0,
        backend_factory: FaceBackendFactory = default_face_backend,
        turns: CameraTurns | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name=f"faces:{camera_id}", daemon=True)
        self._turns = turns if turns is not None else CameraTurns()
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
        self._police = police
        self._police_hold_s = police_hold_s
        self._held: list[tuple[TrackedFace, float]] = []
        """Finished faces whose person is still in view, each with its deadline."""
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
                held=len(self._held),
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
                # A stalled stream must not keep held faces from being written.
                self.release_held()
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
            with self._turns.take():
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
        """End every open track and write its event, and every held face's.

        The camera stops police personnel detection first, so each person's
        verdict is final by now.
        """
        with self._lock:
            finished = self._tracker.flush()
        return self._write(finished, final=True)

    def _link(self, track: TrackedFace, *, final: bool) -> FaceLink:
        """Ask the personnel worker about the person ``track``'s best face was found on."""
        assert self._police is not None  # noqa: S101 - callers check
        best = track.best
        height, width = best.frame.shape[:2]
        box = best.detection.box
        return self._police.police_for(
            best.captured_at,
            (box.x1 + box.x2) / 2 / max(1, width),
            (box.y1 + box.y2) / 2 / max(1, height),
            final=final,
        )

    def _write(self, finished: list[TrackedFace], *, final: bool = False) -> list[FaceEvent]:
        """Write the finished faces whose person's verdict is settled; hold the rest."""
        if self._detector is None:
            return []
        events: list[FaceEvent] = []
        for track in finished:
            police: Mapping[str, object] | None = None
            if self._police is not None:
                link = self._link(track, final=final)
                if not link.settled:
                    with self._lock:
                        self._held.append((track, self._clock() + self._police_hold_s))
                    continue
                police = link.police
            event = self._store(track, police)
            if event is not None:
                events.append(event)
        events.extend(self.release_held(force=final))
        return events

    def release_held(self, *, force: bool = False) -> list[FaceEvent]:
        """Write the held faces whose person has left, or whose wait is over.

        A face past its deadline, or pushed out by newer ones beyond
        :data:`MAX_HELD`, is written with the person's verdict so far.

        Args:
            force: Write every held face now.
        """
        if self._police is None or not self._held:
            return []
        with self._lock:
            held, self._held = self._held, []
        now = self._clock()
        overflow = len(held) - MAX_HELD
        events: list[FaceEvent] = []
        waiting: list[tuple[TrackedFace, float]] = []
        for index, (track, deadline) in enumerate(held):
            link = self._link(track, final=force or now >= deadline or index < overflow)
            if not link.settled:
                waiting.append((track, deadline))
                continue
            event = self._store(track, link.police)
            if event is not None:
                events.append(event)
        with self._lock:
            self._held = waiting + self._held
        return events

    def _store(self, track: TrackedFace, police: Mapping[str, object] | None) -> FaceEvent | None:
        assert self._detector is not None  # noqa: S101 - callers check
        try:
            event = self.store.write(
                track,
                stream=self.config.stream,
                model_versions=self._detector.model_versions,
                thresholds=self._detector.thresholds,
                police=police,
            )
        except OSError:
            log.exception("face event write failed", extra={"camera": self.camera_id})
            return None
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
                "police": police is not None,
                "dir": str(event.directory),
            },
        )
        return event

    def _log_confirmed(self, track: TrackedFace) -> None:
        log.info(
            "face track confirmed: seen in %d consecutive frames, tracking",
            track.hits,
            extra={"camera": self.camera_id, "track_id": track.track_id},
        )
