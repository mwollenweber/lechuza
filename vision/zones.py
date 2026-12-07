"""Detection zones: polygons in normalized frame coordinates.

Zones are stored as fractions of frame width and height so one config
works for the sub stream and the main stream alike. A detection counts
only if its box centre lies inside the include zone (when one is set) and
outside every exclusion zone. This is how a camera ignores street signs,
the owner's own driveway, or an OSD overlay.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from vision.alpr import Box

Point = tuple[float, float]


@dataclass(frozen=True)
class Zone:
    """A polygon with vertices as ``(x, y)`` fractions in ``[0, 1]``.

    Args:
        points: At least three vertices in order around the polygon.

    Raises:
        ValueError: If fewer than three points are given or any lies outside
            the unit square.
    """

    points: tuple[Point, ...]

    def __init__(self, points: Sequence[Sequence[float]]) -> None:
        if len(points) < 3:
            msg = "a zone needs at least three points"
            raise ValueError(msg)
        clean: list[Point] = []
        for x, y in points:
            if not (0 <= x <= 1 and 0 <= y <= 1):
                msg = f"zone points must be between 0 and 1, got ({x}, {y})"
                raise ValueError(msg)
            clean.append((float(x), float(y)))
        object.__setattr__(self, "points", tuple(clean))

    def contains(self, x: float, y: float) -> bool:
        """Ray-casting point-in-polygon test on normalized coordinates."""
        inside = False
        n = len(self.points)
        for i in range(n):
            x1, y1 = self.points[i]
            x2, y2 = self.points[(i + 1) % n]
            crosses = (y1 > y) != (y2 > y)
            if crosses and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
        return inside


@dataclass(frozen=True)
class ZoneFilter:
    """Combine an optional include zone with any number of exclusion zones.

    Args:
        include: Detections must be centred inside this; ``None`` means anywhere.
        exclude: Detections centred inside any of these are dropped.
    """

    include: Zone | None = None
    exclude: tuple[Zone, ...] = field(default_factory=tuple)

    def __init__(self, include: Zone | None = None, exclude: Sequence[Zone] = ()) -> None:
        object.__setattr__(self, "include", include)
        object.__setattr__(self, "exclude", tuple(exclude))

    def allows(self, box: Box, width: int, height: int) -> bool:
        """Whether a box in a ``width`` by ``height`` frame passes the zones."""
        cx = (box.x1 + box.x2) / 2 / width
        cy = (box.y1 + box.y2) / 2 / height
        if self.include is not None and not self.include.contains(cx, cy):
            return False
        return not any(zone.contains(cx, cy) for zone in self.exclude)
