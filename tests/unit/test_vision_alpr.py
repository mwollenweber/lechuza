"""Tests for vision.alpr: plate geometry, normalization, and the recognizer wrapper."""

# pylint: disable=unused-argument

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from vision.alpr import Box, PlateRecognizer, RawPlate, normalize_plate


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ABC 1234", "A8C1234"),
        ("abc-1234", "A8C1234"),
        ("O0I1B8", "001188"),
        ("  LA 123 ", "LA123"),
        ("___", ""),
        ("", ""),
    ],
)
def test_normalize_plate(text: str, expected: str) -> None:
    assert normalize_plate(text) == expected


def test_box_geometry_and_clamp() -> None:
    box = Box(10, 20, 110, 70)
    assert box.width == 100
    assert box.height == 50
    assert box.area == 5000
    assert box.clamp(50, 40) == Box(10, 20, 50, 40)
    assert Box(-5, -5, 10, 10).clamp(100, 100) == Box(0, 0, 10, 10)


def test_box_expand_keeps_inside_frame() -> None:
    box = Box(100, 100, 200, 150)
    grown = box.expand(0.5, 1000, 1000)
    assert grown == Box(50, 75, 250, 175)
    assert Box(0, 0, 100, 50).expand(0.5, 1000, 1000) == Box(0, 0, 150, 75)


def test_box_rejects_inverted_corners() -> None:
    with pytest.raises(ValueError, match="corner"):
        Box(10, 10, 5, 20)


class FakeBackend:
    """Returns whatever raw plates it was given, ignoring the frame."""

    def __init__(self, plates: list[RawPlate]) -> None:
        self.plates = plates
        self.calls = 0

    def predict(self, frame: NDArray[np.uint8]) -> list[RawPlate]:
        self.calls += 1
        return self.plates


def _raw(text: str, det: float, chars: tuple[float, ...]) -> RawPlate:
    return RawPlate(
        x1=10, y1=10, x2=60, y2=30, detection_confidence=det, text=text, char_confidences=chars
    )


def test_recognizer_maps_backend_output(frame: NDArray[np.uint8]) -> None:
    backend = FakeBackend([_raw("ABC_123", 0.9, (0.9, 0.8, 0.95, 0.7, 0.99, 0.98, 0.97))])
    rec = PlateRecognizer(backend, min_detection_confidence=0.4, min_ocr_confidence=0.5)
    reads = rec.recognize(frame)
    assert len(reads) == 1
    read = reads[0]
    assert read.text == "ABC123"
    assert read.normalized == "A8C123"
    assert read.ocr_confidence == pytest.approx(0.7)  # the weakest character bounds the read
    assert read.box == Box(10, 10, 60, 30)
    assert read.detection_confidence == pytest.approx(0.9)


def test_recognizer_filters_by_thresholds(frame: NDArray[np.uint8]) -> None:
    backend = FakeBackend(
        [
            _raw("GOOD123", 0.9, (0.9,) * 7),
            _raw("LOWDET1", 0.2, (0.9,) * 7),
            _raw("LOWOCR1", 0.9, (0.9, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9)),
            _raw("", 0.9, ()),
        ]
    )
    rec = PlateRecognizer(backend, min_detection_confidence=0.4, min_ocr_confidence=0.5)
    assert [r.text for r in rec.recognize(frame)] == ["GOOD123"]


def test_recognizer_clamps_boxes_to_frame(frame: NDArray[np.uint8]) -> None:
    raw = RawPlate(
        x1=-4,
        y1=560,
        x2=800,
        y2=600,
        detection_confidence=0.9,
        text="X1Y2Z3",
        char_confidences=(0.9,) * 6,
    )
    rec = PlateRecognizer(FakeBackend([raw]))
    reads = rec.recognize(frame)
    assert len(reads) == 1
    read = reads[0]
    assert read.box == Box(0, 560, 704, 576)


def test_recognizer_applies_plate_rules(frame: NDArray[np.uint8]) -> None:
    backend = FakeBackend(
        [
            _raw("F", 0.9, (0.9,)),
            _raw("654", 0.9, (0.9,) * 3),
            _raw("ONEWAY", 0.9, (0.9,) * 6),
            _raw("LA12345", 0.9, (0.9,) * 7),
        ]
    )
    rec = PlateRecognizer(backend)
    assert [r.text for r in rec.recognize(frame)] == ["LA12345"]
    assert [(t, r.split(" (")[0]) for t, r in rec.rejected] == [
        ("F", "too short"),
        ("654", "too short"),
        ("ONEWAY", "no digit"),
    ]


def test_recognizer_sets_short_serials_aside_for_the_caller(frame: NDArray[np.uint8]) -> None:
    backend = FakeBackend(
        [
            _raw("A12", 0.9, (0.9,) * 3),
            _raw("654", 0.9, (0.9,) * 3),
            _raw("B77", 0.9, (0.9, 0.2, 0.9)),
            _raw("LA12345", 0.9, (0.9,) * 7),
        ]
    )
    rec = PlateRecognizer(backend, short_serial=lambda text: text[0].isalpha())
    assert [r.text for r in rec.recognize(frame)] == ["LA12345"]
    # A12 waits for the caller; 654 is not wanted, and B77 is too weak a read to keep.
    assert [r.text for r in rec.short] == ["A12"]
    assert [t for t, _ in rec.rejected] == ["654"]
    backend.plates = []
    assert not rec.recognize(frame)
    assert not rec.short


def test_recognizer_reports_model_versions_and_thresholds() -> None:
    rec = PlateRecognizer(FakeBackend([]), min_detection_confidence=0.3, min_ocr_confidence=0.6)
    assert rec.thresholds["min_detection_confidence"] == 0.3
    assert rec.thresholds["min_chars"] == 4
    assert rec.thresholds["max_chars"] == 8
    assert rec.thresholds["require_digit"] == 1.0
    assert "fast-alpr" in rec.model_versions
