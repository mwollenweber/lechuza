"""Plate tracking: turn per-frame reads into one record per passing vehicle.

Norfair associates reads across frames. Box overlap is a poor match rule at
5 analysed frames per second, where a car can move its own length between
frames, so the distance is the centroid jump as a fraction of the frame
width, predicted by a responsive Kalman filter, with a bonus when the OCR
text agrees. A track is reported when it has gone ``max_missed_frames``
analysed frames without a match; the record carries every read on the track
plus the single best one with its crop and full frame, so an event can show
exactly what the OCR saw.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import norfair
import numpy as np
from norfair.filter import OptimizedKalmanFilterFactory

from vision.alpr import Box, PlateRead
from vision.crops import crop, crop_quality
from vision.image import Frame

CROP_PADDING = 0.15
"""Context around the plate kept in the crop, as a fraction of the box."""


@dataclass(frozen=True)
class ReadSummary:
    """A read without pixels, kept for every frame on the track."""

    seq: int
    captured_at: float
    text: str
    normalized: str
    ocr_confidence: float
    detection_confidence: float

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {
            "seq": self.seq,
            "captured_at": self.captured_at,
            "text": self.text,
            "normalized": self.normalized,
            "ocr_confidence": round(self.ocr_confidence, 4),
            "detection_confidence": round(self.detection_confidence, 4),
        }


@dataclass(frozen=True)
class BestRead:
    """The read chosen to represent a track, with its pixels."""

    read: PlateRead
    seq: int
    captured_at: float
    crop: Frame
    frame: Frame
    quality: float


@dataclass
class TrackedPlate:
    """One vehicle's plate across the frames it was visible in."""

    track_id: int
    started_at: float
    ended_at: float
    hits: int = 0
    reads: list[ReadSummary] = field(default_factory=list)
    first_box: Box | None = field(default=None, repr=False)
    last_box: Box | None = field(default=None, repr=False)
    _best: BestRead | None = field(default=None, repr=False)

    @property
    def best(self) -> BestRead:
        """The highest-confidence read; ties go to the sharper, larger crop."""
        if self._best is None:  # pragma: no cover - a track always has one hit
            msg = "track has no reads"
            raise ValueError(msg)
        return self._best

    def record(self, read: PlateRead, frame: Frame, captured_at: float, seq: int) -> None:
        """Add a read, keeping pixels only if it beats the current best."""
        self.hits += 1
        self.ended_at = captured_at
        if self.first_box is None:
            self.first_box = read.box
        self.last_box = read.box
        self.reads.append(
            ReadSummary(
                seq=seq,
                captured_at=captured_at,
                text=read.text,
                normalized=read.normalized,
                ocr_confidence=read.ocr_confidence,
                detection_confidence=read.detection_confidence,
            )
        )
        plate = crop(frame, read.box, CROP_PADDING)
        quality = crop_quality(plate)
        key = (round(read.ocr_confidence, 2), quality)
        current = self._best
        if current is None or key > (round(current.read.ocr_confidence, 2), current.quality):
            self._best = BestRead(
                read=read,
                seq=seq,
                captured_at=captured_at,
                crop=plate,
                frame=frame,
                quality=quality,
            )


class PlateTracker:
    """Group plate reads into tracks and report each track once it ends.

    Args:
        max_missed_frames: Analysed frames without a match before a track ends.
        min_hits: Matches needed before a track counts; filters single-frame blips.
        max_jump_fraction: Largest centroid move between analysed frames that
            still continues a track, as a fraction of the frame width.
        on_track_confirmed: Called once when a track reaches ``min_hits``.
    """

    def __init__(
        self,
        *,
        max_missed_frames: int = 10,
        min_hits: int = 2,
        max_jump_fraction: float = 0.25,
        on_track_confirmed: Callable[[TrackedPlate], None] | None = None,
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
            # High process noise so the estimate follows a fast car instead of
            # lagging behind it; the default is tuned for slow pedestrians.
            filter_factory=OptimizedKalmanFilterFactory(R=1.0, Q=10.0),
        )
        # Keyed by the number Norfair gives every object it creates, which it
        # never reuses. id(obj) would be: Norfair frees an ended object and
        # creates new ones in the same update, so a new plate could take the
        # freed address and be added to the old one's track.
        self._open: dict[int, TrackedPlate] = {}

    def _distance(self, detection: norfair.Detection, obj: norfair.tracker.TrackedObject) -> float:
        jump = float(np.linalg.norm(detection.points.mean(axis=0) - obj.estimate.mean(axis=0)))
        distance = jump / self._max_jump_px
        if detection.data[2] and obj.last_detection.data[2] == detection.data[2]:
            distance *= 0.5
        return distance

    @property
    def active(self) -> int:
        """Number of tracks currently alive."""
        return len(self._open)

    @property
    def confirmed_active(self) -> int:
        """Number of alive tracks that have reached ``min_hits``."""
        return sum(1 for t in self._open.values() if t.hits >= self._min_hits)

    def update(
        self, reads: list[PlateRead], frame: Frame, *, captured_at: float, seq: int
    ) -> list[TrackedPlate]:
        """Feed one analysed frame's reads and return tracks that just ended.

        Args:
            reads: Plates read in this frame; may be empty.
            frame: The frame the reads came from.
            captured_at: Wall-clock time of the frame.
            seq: Frame sequence number from the capture.

        Returns:
            Tracks that ended on this update, oldest first.
        """
        self._max_jump_px = max(1.0, frame.shape[1] * self._max_jump_fraction)
        detections = [
            norfair.Detection(points=read.box.as_points(), data=(seq, i, read.normalized))
            for i, read in enumerate(reads)
        ]
        self._tracker.update(detections)
        # Walk every object Norfair holds, including ones still initializing,
        # so the first read on a track is kept rather than lost to the
        # initialization delay. Objects are keyed by initializing_id because
        # the id is only assigned once the track is confirmed.
        seen: set[int] = set()
        for obj in self._tracker.tracked_objects:
            key = int(obj.initializing_id)
            seen.add(key)
            matched_seq, index, _ = obj.last_detection.data
            if matched_seq != seq:
                continue
            track = self._open.get(key)
            if track is None:
                track = TrackedPlate(track_id=0, started_at=captured_at, ended_at=captured_at)
                self._open[key] = track
            if obj.id is not None:
                track.track_id = int(obj.id)
            track.record(reads[index], frame, captured_at, seq)
            if track.hits == self._min_hits and self._on_confirmed is not None:
                self._on_confirmed(track)
        ended = [self._open.pop(key) for key in list(self._open) if key not in seen]
        return self._confirmed(ended)

    def _confirmed(self, tracks: list[TrackedPlate]) -> list[TrackedPlate]:
        confirmed = [t for t in tracks if t.hits >= self._min_hits]
        return sorted(confirmed, key=lambda t: t.started_at)

    def flush(self) -> list[TrackedPlate]:
        """End every open track, for example at shutdown."""
        ended = list(self._open.values())
        self._open.clear()
        return self._confirmed(ended)
