"""Tests for the edge face worker with fake detectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from edge.api_client import EventSpool
from edge.capture import CapturedFrame
from edge.config import DetectionConfig, FaceConfig, ZonesConfig
from edge.detect import DetectionWorker
from edge.faces import FaceEventStore, FaceWorker
from vision.faces import RawFace
from vision.objects import RawObject


def _frame(seq: int, shape: tuple[int, int, int] = (1440, 2560, 3)) -> NDArray[np.uint8]:
    return np.random.default_rng(seq).integers(0, 256, size=shape, dtype=np.uint8)


class PersonBackend:
    """One person walking across the sub stream, then gone."""

    def __init__(self, frames: int) -> None:
        self.frames = frames
        self.calls = 0

    def predict(self, frame: NDArray[np.uint8]) -> list[RawObject]:  # pylint: disable=unused-argument
        self.calls += 1
        if self.calls > self.frames:
            return []
        x = 100 + self.calls * 20
        return [RawObject("person", 0.9, x, 150, x + 80, 400)]


class FaceInCropBackend:
    """A face at a fixed place inside whatever crop it is given."""

    def __init__(self) -> None:
        self.crops: list[tuple[int, int]] = []

    def detect(self, image: NDArray[np.uint8]) -> list[RawFace]:
        self.crops.append(image.shape[:2])
        return [RawFace(40, 30, 140, 150, 0.9)]


def test_faces_are_found_inside_person_boxes_and_one_event_is_written(tmp_path: Path) -> None:
    now = [100.0]

    def clock() -> float:
        return now[0]

    detector = DetectionWorker(
        "front",
        DetectionConfig(every_nth_frame=1),
        ZonesConfig(),
        lambda: None,
        backend_factory=lambda _c: PersonBackend(frames=4),
        clock=clock,
    )
    assert detector._load()  # pylint: disable=protected-access
    faces_backend = FaceInCropBackend()
    spool = EventSpool(tmp_path / "faces")
    worker = FaceWorker(
        "front",
        FaceConfig(every_nth_frame=1, max_missed_frames=2, min_hits=2),
        ZonesConfig(),
        lambda: None,
        persons=detector,
        store=FaceEventStore(tmp_path / "faces", "front", retention_days=7),
        spool=spool,
        backend_factory=lambda _c: faces_backend,
        clock=clock,
    )
    assert worker._load()  # pylint: disable=protected-access
    events = []
    for seq in range(1, 9):
        detector.process(CapturedFrame(_frame(seq, (576, 704, 3)), 1000.0 + seq, now[0], seq))
        events += worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, now[0], seq))
        now[0] += 0.2
    events += worker.finish()
    assert len(events) == 1
    # The crop handed to the detector is the person box scaled to the main stream, padded.
    assert faces_backend.crops[0][1] > 80 * 2560 / 704
    record = json.loads((events[0].directory / "event.json").read_text())
    assert record["kind"] == "person"
    assert record["face"]["size"] >= 100
    assert record["face"]["box"]["x1"] > 100 * 2560 / 704  # full-frame coordinates
    assert "face_detector" in record["model_versions"]
    assert record["thresholds"]["min_size"] == 40.0
    for name in ("face.jpg", "frame.jpg", "annotated.jpg"):
        assert (events[0].directory / name).exists()
    assert spool.pending() == 1
    assert worker.stats().events == 1
    assert worker.stats().faces == 4
    assert worker.last_face_at is not None


def test_no_people_means_no_detection_calls(tmp_path: Path) -> None:
    faces_backend = FaceInCropBackend()
    worker = FaceWorker(
        "front",
        FaceConfig(every_nth_frame=1),
        ZonesConfig(),
        lambda: None,
        persons=None,
        store=FaceEventStore(tmp_path / "faces", "front"),
        backend_factory=lambda _c: faces_backend,
    )
    assert worker._load()  # pylint: disable=protected-access
    assert not worker.process(CapturedFrame(_frame(1), 1.0, 1.0, 1))
    assert not faces_backend.crops


def test_backend_failure_is_reported(tmp_path: Path) -> None:
    def broken(_config: FaceConfig) -> FaceInCropBackend:
        msg = "no model"
        raise RuntimeError(msg)

    worker = FaceWorker(
        "front",
        FaceConfig(),
        ZonesConfig(),
        lambda: None,
        persons=None,
        store=FaceEventStore(tmp_path / "faces", "front"),
        backend_factory=broken,
    )
    worker.start()
    worker.join(5)
    assert worker.stats().failed


def test_face_config_requires_detection_and_main_stream(tmp_path: Path) -> None:
    from edge.config import load_config  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    path = tmp_path / "edge.yaml"
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    analytics: {face: true}\n"
        "    detection: {enabled: false}\n"
    )
    with pytest.raises(ValueError, match=r"detection\.enabled"):
        load_config(path)
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    main_stream: on_demand\n"
    )
    with pytest.raises(ValueError, match=r"face\.stream"):
        load_config(path)
