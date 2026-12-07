"""Tests for vision.facequality."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vision.facequality import measure
from vision.image import blur, resize_to_width


def test_blur_lowers_sharpness_and_side_is_the_shorter_one(frame: NDArray[np.uint8]) -> None:
    crop = frame[300:500, 0:140]
    sharp = measure(crop)
    assert sharp.side == 140
    assert measure(blur(crop, 15)).sharpness < sharp.sharpness / 10


def test_only_the_face_in_the_middle_counts(frame: NDArray[np.uint8]) -> None:
    # A smeared face in front of a busy background is still a smeared face.
    crop = frame[300:500, 0:140].copy()
    crop[40:160, 28:112] = 128
    assert measure(crop).sharpness == 0.0


def test_an_enlarged_small_face_scores_below_the_same_face_at_full_size(
    frame: NDArray[np.uint8],
) -> None:
    crop = frame[300:500, 0:140]
    tiny = resize_to_width(crop, 35)
    assert measure(tiny).side == 35
    assert measure(tiny).sharpness < measure(crop).sharpness


def test_a_degenerate_crop_is_measured_not_raised() -> None:
    assert measure(np.zeros((2, 2, 3), dtype=np.uint8)).sharpness == 0.0
