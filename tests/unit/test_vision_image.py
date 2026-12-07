"""Tests for vision.image: resizing and JPEG encoding of frames."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from vision import image


def test_resize_to_width_keeps_aspect_ratio(frame: NDArray[np.uint8]) -> None:
    out = image.resize_to_width(frame, 320)
    assert out.shape[1] == 320
    # 704x576 scaled to 320 wide is 261.8 high; rounding gives 262.
    assert out.shape[0] == 262
    assert out.dtype == np.uint8


def test_resize_to_width_never_upscales(frame: NDArray[np.uint8]) -> None:
    out = image.resize_to_width(frame, 2000)
    assert out.shape == frame.shape
    assert out is frame


def test_resize_rejects_bad_width(frame: NDArray[np.uint8]) -> None:
    with pytest.raises(ValueError, match="width"):
        image.resize_to_width(frame, 0)


def test_encode_jpeg_round_trip(frame: NDArray[np.uint8]) -> None:
    data = image.encode_jpeg(frame, quality=90)
    assert data[:2] == b"\xff\xd8"  # JPEG start-of-image marker
    assert data[-2:] == b"\xff\xd9"  # end-of-image marker
    decoded = image.decode_jpeg(data)
    assert decoded.shape == frame.shape
    # The white block must survive compression nearly untouched.
    assert decoded[150, 300].min() > 240


def test_encode_jpeg_quality_changes_size(frame: NDArray[np.uint8]) -> None:
    small = image.encode_jpeg(frame, quality=30)
    large = image.encode_jpeg(frame, quality=95)
    assert len(small) < len(large)


def test_decode_jpeg_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="decode"):
        image.decode_jpeg(b"not a jpeg")


def test_sharpness_prefers_focused_frame(frame: NDArray[np.uint8]) -> None:
    blurred = image.blur(frame, 15)
    assert image.sharpness(frame) > image.sharpness(blurred)
