"""Tests for the scene text reader: the bundled OCR models on synthetic lettering."""

# pylint: disable=redefined-outer-name

from __future__ import annotations

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from vision.text import RapidOcrBackend


@pytest.fixture(scope="module")
def reader() -> RapidOcrBackend:
    try:
        return RapidOcrBackend(min_confidence=0.5, threads=2)
    except ImportError:  # pragma: no cover - the edge extra is installed in CI
        pytest.skip("rapidocr not installed")
    return None  # pragma: no cover - skip raises


def _lettered(*words: tuple[str, int, int, float]) -> NDArray[np.uint8]:
    image = np.full((360, 640, 3), 30, dtype=np.uint8)
    for text, x, y, scale in words:
        cv2.putText(
            image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 8, cv2.LINE_AA
        )
    return image


def test_reads_painted_words_with_boxes(reader: RapidOcrBackend) -> None:
    reads = reader.read(_lettered(("POLICE", 60, 200, 4.0), ("NOPD", 360, 330, 2.0)))
    by_text = {r.text.upper(): r for r in reads}
    assert "POLICE" in by_text
    assert "NOPD" in by_text
    assert by_text["POLICE"].confidence > 0.9
    police = by_text["POLICE"].box
    assert police.x1 < 100
    assert police.y2 > 150
    assert reader.model_versions["text_reader"] == "PP-OCRv6-small"
    assert reader.model_versions["rapidocr"] != "unknown"


def test_blank_and_empty_images_read_nothing(reader: RapidOcrBackend) -> None:
    assert reader.read(np.zeros((200, 300, 3), dtype=np.uint8)) == []
    assert reader.read(np.zeros((0, 0, 3), dtype=np.uint8)) == []
