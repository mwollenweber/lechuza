"""Tests for vision.zones: normalized polygons that gate detections."""

from __future__ import annotations

import pytest

from vision.alpr import Box
from vision.zones import Zone, ZoneFilter

SQUARE = Zone([(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)])


def test_zone_contains_normalized_points() -> None:
    assert SQUARE.contains(0.2, 0.2)
    assert not SQUARE.contains(0.5, 0.5)
    assert not SQUARE.contains(0.2, 0.31)


def test_zone_needs_three_points_in_range() -> None:
    with pytest.raises(ValueError, match="three"):
        Zone([(0, 0), (1, 1)])
    with pytest.raises(ValueError, match="0 and 1"):
        Zone([(0, 0), (1.5, 0), (1, 1)])


def test_filter_drops_boxes_centred_in_exclusion() -> None:
    flt = ZoneFilter(exclude=[SQUARE])
    inside = Box(300, 300, 500, 400)  # centre (400, 350) of 2000x1000 -> (0.2, 0.35): outside
    assert flt.allows(inside, 2000, 1000)
    sign = Box(300, 150, 500, 250)  # centre (0.2, 0.2): inside the square
    assert not flt.allows(sign, 2000, 1000)


def test_filter_requires_include_zone_when_set() -> None:
    road = Zone([(0, 0.4), (1, 0.4), (1, 1), (0, 1)])
    flt = ZoneFilter(include=road, exclude=[SQUARE])
    assert flt.allows(Box(0, 800, 100, 900), 2000, 1000)
    assert not flt.allows(Box(0, 100, 100, 200), 2000, 1000)
    assert not flt.allows(Box(300, 150, 500, 250), 2000, 1000)


def test_filter_with_nothing_configured_allows_everything() -> None:
    assert ZoneFilter().allows(Box(0, 0, 10, 10), 100, 100)
