"""Tests for vision.crops."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vision.alpr import Box
from vision.crops import crop, crop_quality, cut_off, draw_box, subject_quality
from vision.image import blur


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


def _view(*, sharp_car: bool, busy_background: bool) -> tuple[NDArray[np.uint8], Box]:
    """A padded crop of a textured car on a background, and where the car is in it."""
    rng = np.random.default_rng(7)
    car = np.kron(rng.integers(0, 256, size=(25, 50, 1)), np.ones((8, 8, 3))).astype(np.uint8)
    if not sharp_car:
        car = blur(car, 31)  # smeared by its own motion
    image = np.full((280, 480, 3), 90, dtype=np.uint8)
    if busy_background:
        image = rng.integers(0, 256, size=image.shape, dtype=np.uint8)  # foliage, paving
    image[40:240, 40:440] = car
    return image, Box(40, 40, 440, 240)


def test_subject_quality_ranks_the_vehicle_not_its_background() -> None:
    sharp, box = _view(sharp_car=True, busy_background=False)
    smeared, _ = _view(sharp_car=False, busy_background=True)
    # The whole-crop measure is decided by the background and picks the smeared car.
    assert crop_quality(smeared) > crop_quality(sharp)
    assert subject_quality(sharp, box) > 4 * subject_quality(smeared, box)


def test_subject_quality_compares_views_of_different_sizes() -> None:
    sharp, box = _view(sharp_car=True, busy_background=False)
    car = crop(sharp, box)
    half = np.ascontiguousarray(car[::2, ::2])
    enlarged = np.kron(half, np.ones((2, 2, 1))).astype(np.uint8)[: car.shape[0], : car.shape[1]]
    # As many pixels as the sharp view but half the detail: size alone does not win.
    assert subject_quality(car) > subject_quality(blur(enlarged, 9))
    assert subject_quality(car) > subject_quality(half)  # the same view, smaller
    assert subject_quality(car[:1]) == 0.0
    assert subject_quality(sharp, Box(900, 900, 950, 950)) == 0.0  # nothing of it in the crop


def test_cut_off_is_a_box_at_the_frames_edge() -> None:
    assert not cut_off(Box(400, 500, 1100, 800), 2560, 1440)
    assert cut_off(Box(0, 500, 700, 800), 2560, 1440)  # entering on the left
    assert cut_off(Box(1900, 500, 2560, 800), 2560, 1440)  # leaving on the right
    assert cut_off(Box(400, 1100, 1100, 1440), 2560, 1440)  # its wheels below the frame
    assert not cut_off(Box(30, 500, 700, 800), 2560, 1440)
