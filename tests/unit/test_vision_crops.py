"""Tests for vision.crops."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vision.alpr import Box
from vision.crops import crop, crop_quality, draw_box


def test_crop_with_padding_stays_inside(frame: NDArray[np.uint8]) -> None:
    out = crop(frame, Box(0, 0, 100, 50), padding=0.5)
    assert out.shape == (75, 150, 3)
    out = crop(frame, Box(650, 540, 704, 576), padding=0.5)
    assert out.shape[0] <= 576 - 522
    assert out.shape[1] <= 704 - 623


def test_crop_quality_rewards_sharp_and_large(frame: NDArray[np.uint8]) -> None:
    big = crop(frame, Box(0, 0, 400, 300))
    small = crop(frame, Box(0, 0, 100, 75))
    assert crop_quality(big) > crop_quality(small)


def test_draw_box_does_not_mutate_input(frame: NDArray[np.uint8]) -> None:
    before = frame.copy()
    out = draw_box(frame, Box(10, 10, 100, 60), "ABC123")
    assert np.array_equal(frame, before)
    assert not np.array_equal(out, before)
