"""Tests for vision.objects: vehicle and person detection behind a typed wrapper."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vision.alpr import Box
from vision.objects import ObjectDetector, RawObject, category_of


class FakeBackend:
    def __init__(self, objects: list[RawObject]) -> None:
        self.objects = objects

    def predict(self, frame: NDArray[np.uint8]) -> list[RawObject]:  # pylint: disable=unused-argument
        return self.objects


def test_category_mapping() -> None:
    assert category_of("car") == "vehicle"
    assert category_of("truck") == "vehicle"
    assert category_of("bus") == "vehicle"
    assert category_of("motorcycle") == "vehicle"
    assert category_of("person") == "person"
    assert category_of("stop sign") is None
    assert category_of("bicycle") is None


def test_detector_keeps_only_interesting_confident_objects(frame: NDArray[np.uint8]) -> None:
    backend = FakeBackend(
        [
            RawObject("car", 0.9, 0, 198, 41, 275),
            RawObject("person", 0.6, 300, 100, 340, 300),
            RawObject("stop sign", 0.95, 137, 178, 201, 327),
            RawObject("car", 0.3, 650, 99, 699, 147),
            RawObject("truck", 0.8, -10, -10, 800, 700),
        ]
    )
    detector = ObjectDetector(backend, min_confidence=0.5)
    found = detector.detect(frame)
    assert [(d.category, d.label) for d in found] == [
        ("vehicle", "car"),
        ("person", "person"),
        ("vehicle", "truck"),
    ]
    assert found[2].box == Box(0, 0, 704, 576)  # clamped to the frame
    assert found[0].box == Box(0, 198, 41, 275)
    assert "open-image-models" in detector.model_versions
    assert detector.thresholds == {"min_confidence": 0.5}
