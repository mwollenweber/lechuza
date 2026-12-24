"""Parked-car handling.

A stationary car produces track after track as detection flickers, and a
plate event for each. The owner wants a plate reported when a car passes,
once when it stops, and once when it leaves. :class:`ParkedRegistry`
classifies a finished track by how far it moved and remembers where cars
are parked; :class:`StaticFilter` does the same for raw detections so a
parked car does not count as "vehicle present".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from vision.alpr import Box

Point = tuple[float, float]


class Motion(StrEnum):
    """How a tracked plate moved; recorded on the event."""

    PASSING = "passing"
    PARKED = "parked"
    DEPARTING = "departing"


def similar_plates(a: str, b: str) -> bool:
    """Whether two normalized reads plausibly belong to the same plate.

    Equal, or same length with at most two differing characters, or one is
    a substring of the other (the OCR drops a leading character often).
    """
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) <= 2


def _distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class ParkedCar:
    """A car known to be stationary at a spot."""

    normalized: str
    center: Point
    first_seen: float
    last_seen: float


class ParkedRegistry:
    """Classify finished tracks and remember parked cars per camera.

    Args:
        min_move: Centre displacement, as a fraction of frame width, below
            which a track is stationary. A stationary track this close to a
            parked car is that car even when the read differs.
        radius: How close (same units) a later track must be to count as
            the same parking spot.
        memory_s: Forget a parked car not seen for this long.
    """

    def __init__(
        self, *, min_move: float = 0.03, radius: float = 0.06, memory_s: float = 28_800.0
    ) -> None:
        self.min_move = min_move
        self.radius = radius
        self.memory_s = memory_s
        self._parked: list[ParkedCar] = []

    @property
    def parked_count(self) -> int:
        """Cars currently believed parked."""
        return len(self._parked)

    @property
    def cars(self) -> list[ParkedCar]:
        """The parked cars, for saving across a restart."""
        return list(self._parked)

    def restore(self, cars: list[ParkedCar]) -> None:
        """Replace the parked cars with ones saved earlier.

        Args:
            cars: What :attr:`cars` returned before the restart. Ones not
                seen for ``memory_s`` are dropped at the next track.
        """
        self._parked = list(cars)

    def _expire(self, now: float) -> None:
        self._parked = [p for p in self._parked if now - p.last_seen <= self.memory_s]

    def _find(self, normalized: str, center: Point) -> ParkedCar | None:
        candidates = [
            p
            for p in self._parked
            if _distance(p.center, center) <= self.radius
            and similar_plates(p.normalized, normalized)
        ]
        return min(candidates, key=lambda p: _distance(p.center, center)) if candidates else None

    def _occupant(self, center: Point) -> ParkedCar | None:
        """The parked car whose plate sits at ``center``, whatever it reads as."""
        candidates = [p for p in self._parked if _distance(p.center, center) < self.min_move]
        return min(candidates, key=lambda p: _distance(p.center, center)) if candidates else None

    def classify(
        self, normalized: str, start: Point, end: Point, *, started_at: float, ended_at: float
    ) -> Motion | None:
        """Classify a finished track.

        Args:
            normalized: The track's best read, normalized.
            start: Centre of the first box as frame fractions.
            end: Centre of the last box.
            started_at: Wall-clock start.
            ended_at: Wall-clock end.

        Returns:
            The motion to report, or ``None`` when the track is a parked car
            already reported and still in place: a similar read within
            ``radius`` of it, or any read within ``min_move`` of it.
        """
        self._expire(ended_at)
        if _distance(start, end) >= self.min_move:
            parked = self._find(normalized, start)
            if parked is not None:
                self._parked.remove(parked)
                return Motion.DEPARTING
            return Motion.PASSING
        parked = self._find(normalized, end)
        if parked is not None:
            parked.last_seen = ended_at
            # Follow the plate: the car may have been moved up a little.
            parked.center = end
            if len(normalized) > len(parked.normalized):
                parked.normalized = normalized
            return None
        # The OCR reads a parked car's plate differently from one track to
        # the next, often by more than similar_plates allows, so a still
        # plate where a parked car's plate already sits is that car. A car
        # that takes the spot later is reported as it drives in.
        parked = self._occupant(end)
        if parked is not None:
            parked.last_seen = ended_at
            return None
        self._parked.append(ParkedCar(normalized, end, started_at, ended_at))
        return Motion.PARKED


def _iou(a: Box, b: Box) -> float:
    x1, y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    x2, y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a.area + b.area - inter
    return inter / union if union else 0.0


@dataclass
class _Static:
    box: Box
    first_seen: float
    last_seen: float


class StaticFilter:
    """Tell moving detections from ones that have sat still too long.

    Args:
        parked_after_s: A box seen in the same place for this long is parked.
        forget_after_s: Forget a box not refreshed for this long, or for longer
            when frames are analysed further apart (``pace_s``).
        iou_threshold: Overlap that counts as the same place.
    """

    def __init__(
        self,
        *,
        parked_after_s: float = 20.0,
        forget_after_s: float = 3.0,
        iou_threshold: float = 0.6,
    ) -> None:
        self.parked_after_s = parked_after_s
        self.forget_after_s = forget_after_s
        self.iou_threshold = iou_threshold
        self._known: list[_Static] = []

    def _best_match(self, box: Box) -> _Static | None:
        scored = [(_iou(k.box, box), k) for k in self._known]
        best = max(scored, key=lambda pair: pair[0], default=None)
        return best[1] if best is not None and best[0] >= self.iou_threshold else None

    def active(self, boxes: list[Box], now: float, *, pace_s: float = 0.0) -> list[bool]:
        """For each box, whether it should count as a moving object.

        Args:
            boxes: Everything detected in one frame.
            now: Monotonic time of the frame.
            pace_s: Seconds a frame takes to analyse at present. A box is
                kept for at least two of them, so one missed detection does
                not make a parked car new, however slow the detector is.
        """
        keep_s = max(self.forget_after_s, 2 * pace_s)
        self._known = [k for k in self._known if now - k.last_seen <= keep_s]
        result: list[bool] = []
        for box in boxes:
            match = self._best_match(box)
            if match is not None:
                match.box = box
                match.last_seen = now
                result.append(now - match.first_seen < self.parked_after_s)
            else:
                self._known.append(_Static(box, now, now))
                result.append(True)
        return result
