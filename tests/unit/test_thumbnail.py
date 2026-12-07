"""Tests for the atomic thumbnail writer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from edge.thumbnail import ThumbnailWriter
from vision.image import decode_jpeg


def test_thumbnail_is_written_atomically_and_downscaled(
    tmp_path: Path, frame: NDArray[np.uint8]
) -> None:
    path = tmp_path / "thumbs" / "cam" / "latest.jpg"
    writer = ThumbnailWriter(path, width=320)
    size = writer.write(frame)
    assert path.exists()
    assert size == path.stat().st_size
    assert not list(path.parent.glob("*.tmp"))
    decoded = decode_jpeg(path.read_bytes())
    assert decoded.shape[1] == 320
    assert writer.written == 1


def test_thumbnail_overwrites_previous(tmp_path: Path, frame: NDArray[np.uint8]) -> None:
    path = tmp_path / "latest.jpg"
    writer = ThumbnailWriter(path)
    writer.write(frame)
    first = path.read_bytes()
    writer.write(np.zeros_like(frame))
    assert path.read_bytes() != first
    assert writer.written == 2
