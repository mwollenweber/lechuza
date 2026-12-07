"""Face tracking: one record per person passing, with the best face crop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import norfair
import numpy as np
from norfair.filter import OptimizedKalmanFilterFactory

from vision.alpr import Box
from vision.crops import crop, crop_quality
from vision.faces import FaceDetection
from vision.image import Frame

FACE_CROP_PADDING = 0.35
"""Context kept around the face so the embedder can align it."""


@dataclass(frozen=True)
class BestFace:
    """The face chosen to represent a track, with its pixels."""

    detection: FaceDetection
    seq: int
    captured_at: float
    crop: Frame
    frame: Frame
    quality: float


@dataclass
class TrackedFace:
    """One person's face across the frames it was visible in."""

    track_id: int
    started_at: float
    ended_at: float
    hits: int = 0
    first_box: Box | None = field(default=None, repr=False)
    last_box: Box | None = field(default=None, repr=False)
    _best: BestFace | None = field(default=None, repr=False)

    @property
    def best(self) -> BestFace:
        """The largest, sharpest face on the track."""
        if self._best is None:  # pragma: no cover - a track always has one hit
            msg = "track has no faces"
            raise ValueError(msg)
        return self._best

    def record(self, detection: FaceDetection, frame: Frame, captured_at: float, seq: int) -> None:
        """Add a detection, keeping pixels only if it beats the current best."""
        self.hits += 1
        self.ended_at = captured_at
        if self.first_box is None:
            self.first_box = detection.box
        self.last_box = detection.box
        face = crop(frame, detection.box, FACE_CROP_PADDING)
        quality = crop_quality(face) * detection.score
        if self._best is None or quality > self._best.quality:
            self._best = BestFace(detection, seq, captured_at, face, frame, quality)


class FaceTracker:
    """Group face detections into tracks and report each track once it ends.

    Args:
        max_missed_frames: Analysed frames without a match before a track ends.
        min_hits: Matches needed before a track counts.
        max_jump_fraction: Largest centre move between analysed frames, as a
            fraction of frame width.
        on_track_confirmed: Called once when a track reaches ``min_hits``.
    """

    def __init__(
        self,
        *,
        max_missed_frames: int = 10,
        min_hits: int = 2,
        max_jump_fraction: float = 0.15,
        on_track_confirmed: Callable[[TrackedFace], None] | None = None,
    ) -> None:
        self._on_confirmed = on_track_confirmed
        self._max_jump_fraction = max_jump_fraction
        self._max_jump_px = 1.0
        self._min_hits = min_hits
        self._tracker = norfair.Tracker(
            distance_function=self._distance,
            distance_threshold=1.0,
            hit_counter_max=max_missed_frames,
            initialization_delay=min(max(0, min_hits - 1), max_missed_frames - 1),
            filter_factory=OptimizedKalmanFilterFactory(R=1.0, Q=10.0),
        )
        # Keyed by the number Norfair gives every object it creates, which it
        # never reuses. id(obj) would be: Norfair frees an ended object and
        # creates new ones in the same update, so a new face could take the
        # freed address and be added to the old one's track.
        self._open: dict[int, TrackedFace] = {}

    def _distance(self, detection: norfair.Detection, obj: norfair.tracker.TrackedObject) -> float:
        jump = float(np.linalg.norm(detection.points.mean(axis=0) - obj.estimate.mean(axis=0)))
        return jump / self._max_jump_px

    @property
    def active(self) -> int:
        """Tracks currently alive."""
        return len(self._open)

    def update(
        self, faces: list[FaceDetection], frame: Frame, *, captured_at: float, seq: int
    ) -> list[TrackedFace]:
        """Feed one analysed frame's faces and return tracks that just ended."""
        self._max_jump_px = max(1.0, frame.shape[1] * self._max_jump_fraction)
        detections = [
            norfair.Detection(points=face.box.as_points(), data=(seq, i))
            for i, face in enumerate(faces)
        ]
        self._tracker.update(detections)
        seen: set[int] = set()
        for obj in self._tracker.tracked_objects:
            key = int(obj.initializing_id)
            seen.add(key)
            matched_seq, index = obj.last_detection.data
            if matched_seq != seq:
                continue
            track = self._open.get(key)
            if track is None:
                track = TrackedFace(track_id=0, started_at=captured_at, ended_at=captured_at)
                self._open[key] = track
            if obj.id is not None:
                track.track_id = int(obj.id)
            track.record(faces[index], frame, captured_at, seq)
            if track.hits == self._min_hits and self._on_confirmed is not None:
                self._on_confirmed(track)
        ended = [self._open.pop(key) for key in list(self._open) if key not in seen]
        return self._confirmed(ended)

    def flush(self) -> list[TrackedFace]:
        """End every open track."""
        ended = list(self._open.values())
        self._open.clear()
        return self._confirmed(ended)

    def _confirmed(self, tracks: list[TrackedFace]) -> list[TrackedFace]:
        return sorted((t for t in tracks if t.hits >= self._min_hits), key=lambda t: t.started_at)
