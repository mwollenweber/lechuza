"""Tests for face detection filtering, embedding, and tracking with fake backends."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from vision.alpr import Box
from vision.faces import (
    FaceDetection,
    FaceDetector,
    FaceEmbedder,
    InsightFaceBackend,
    RawFace,
    cosine_similarity,
    pad_crop,
)
from vision.facetrack import FaceTracker


class FakeFaces:
    def __init__(self, faces: list[RawFace]) -> None:
        self.faces = faces

    def detect(self, image: NDArray[np.uint8]) -> list[RawFace]:  # pylint: disable=unused-argument
        return self.faces


def test_detector_filters_and_offsets() -> None:
    backend = FakeFaces(
        [
            RawFace(10, 10, 90, 100, 0.95),
            RawFace(200, 200, 230, 240, 0.9),  # too small
            RawFace(300, 300, 400, 420, 0.3),  # too weak
            RawFace(-20, 5, 60, 90, 0.8),  # clamped, still big enough
        ]
    )
    detector = FaceDetector(backend, min_score=0.5, min_size=40)
    image = np.zeros((600, 500, 3), dtype=np.uint8)
    faces = detector.detect(image, offset=(1000, 400))
    assert [f.box for f in faces] == [Box(1010, 410, 1090, 500), Box(1000, 405, 1060, 490)]
    assert faces[0].size == 80
    assert "face_detector" in detector.model_versions
    assert detector.thresholds == {"min_score": 0.5, "min_size": 40.0}


class FakeEmbed:
    def __init__(self, vector: NDArray[np.float32] | None) -> None:
        self.vector = vector

    def embed(self, crop: NDArray[np.uint8]) -> NDArray[np.float32] | None:  # pylint: disable=unused-argument
        return self.vector


def test_embedder_normalises_and_rejects_bad_shapes() -> None:
    raw = np.full(512, 2.0, dtype=np.float32)
    vector = FaceEmbedder(FakeEmbed(raw)).embed(np.zeros((112, 112, 3), dtype=np.uint8))
    assert vector is not None
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-6
    assert FaceEmbedder(FakeEmbed(None)).embed(np.zeros((112, 112, 3), dtype=np.uint8)) is None
    assert (
        FaceEmbedder(FakeEmbed(np.zeros(10, dtype=np.float32))).embed(
            np.zeros((1, 1, 3), dtype=np.uint8)
        )
        is None
    )
    assert (
        FaceEmbedder(FakeEmbed(np.zeros(512, dtype=np.float32))).embed(
            np.zeros((1, 1, 3), dtype=np.uint8)
        )
        is None
    )


class NeedsMargin:
    """Finds a face only in a picture ``min_side`` wide or more, like SCRFD on a tight crop."""

    def __init__(self, min_side: int) -> None:
        self.min_side = min_side
        self.sides: list[int] = []

    def embed(self, crop: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        self.sides.append(crop.shape[1])
        if crop.shape[1] < self.min_side:
            return None
        return np.full(512, 3.0, dtype=np.float32)


def test_embedder_pads_a_tight_crop_until_a_face_is_found() -> None:
    crop = np.full((100, 80, 3), 200, dtype=np.uint8)
    backend = NeedsMargin(min_side=250)
    scored = FaceEmbedder(backend).embed_scored(crop)
    assert scored is not None
    vector, quality = scored
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-6
    assert abs(quality - 3.0 * 512**0.5) < 1e-3  # the length before normalising
    assert backend.sides == [80, 280]  # as given, then a border of the longer side

    # A crop that works as given is not padded, and a hopeless one runs out of retries.
    easy = NeedsMargin(min_side=10)
    assert FaceEmbedder(easy).embed(crop) is not None
    assert easy.sides == [80]
    hopeless = NeedsMargin(min_side=10_000)
    assert FaceEmbedder(hopeless).embed(crop) is None
    assert hopeless.sides == [80, 280, 180]
    assert FaceEmbedder(NeedsMargin(min_side=250), pad_retries=()).embed(crop) is None


def test_pad_crop_keeps_the_picture_in_the_middle() -> None:
    crop = np.full((100, 80, 3), 200, dtype=np.uint8)
    padded = pad_crop(crop, 0.5)
    assert padded.shape == (200, 180, 3)
    assert padded.dtype == np.uint8
    assert (padded[50:150, 50:130] == 200).all()
    assert int(padded.sum()) == int(crop.sum())  # the border is black


def test_cosine_similarity() -> None:
    a = np.zeros(512, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(512, dtype=np.float32)
    b[1] = 1.0
    assert cosine_similarity(a, a) == 1.0
    assert cosine_similarity(a, b) == 0.0
    assert cosine_similarity(a, np.zeros(512, dtype=np.float32)) == 0.0


def _frame() -> NDArray[np.uint8]:
    rng = np.random.default_rng(3)
    return rng.integers(0, 256, size=(1440, 2560, 3), dtype=np.uint8)


def test_face_tracker_groups_a_walk_into_one_track() -> None:
    tracker = FaceTracker(max_missed_frames=3, min_hits=2)
    frame = _frame()
    finished = []
    for i in range(10):
        face = FaceDetection(Box(400 + i * 30, 300, 480 + i * 30, 400), 0.9 if i != 5 else 0.99)
        finished += tracker.update([face], frame, captured_at=100.0 + i, seq=i)
    for i in range(10, 15):
        finished += tracker.update([], frame, captured_at=100.0 + i, seq=i)
    assert len(finished) == 1
    track = finished[0]
    assert track.hits == 10
    assert track.best.seq == 5  # the most confident detection, same size as the rest
    assert track.best.crop.shape[0] > 100
    assert tracker.active == 0


def test_face_tracker_drops_single_frame_blips() -> None:
    tracker = FaceTracker(max_missed_frames=2, min_hits=2)
    frame = _frame()
    tracker.update([FaceDetection(Box(100, 100, 180, 190), 0.9)], frame, captured_at=1, seq=0)
    finished = []
    for i in range(1, 6):
        finished += tracker.update([], frame, captured_at=1 + i, seq=i)
    assert not finished
    assert not tracker.flush()


def test_a_new_face_never_joins_the_track_of_one_that_just_left() -> None:
    # Norfair frees an ended object and creates new ones in the same update.
    # Two empty frames make the next face arrive in exactly that update, when
    # a freed object's id() can be handed to the new one.
    tracker = FaceTracker(max_missed_frames=1, min_hits=2)
    frame = _frame()
    finished = []
    seq = 0
    for round_ in range(30):
        x = 50 if round_ % 2 == 0 else 550
        face = FaceDetection(Box(x, 100, x + 80, 190), 0.9)
        for _ in range(3):
            seq += 1
            finished += tracker.update([face], frame, captured_at=float(seq), seq=seq)
        for _ in range(2):
            seq += 1
            finished += tracker.update([], frame, captured_at=float(seq), seq=seq)
    finished += tracker.flush()
    assert len(finished) == 30
    assert all(t.hits == 3 for t in finished)
    assert all(t.first_box == t.last_box for t in finished)  # one face each, never two


class _PackWithoutAgeModel:
    """Stands in for insightface's FaceAnalysis when genderage.onnx is missing."""

    def __init__(self, **_: object) -> None:
        self.models = {"detection": object(), "recognition": object()}

    def prepare(self, **_: object) -> None:
        pass


def test_the_worker_refuses_to_start_without_the_age_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    insightface_app = pytest.importorskip("insightface.app")
    monkeypatch.setattr(insightface_app, "FaceAnalysis", _PackWithoutAgeModel)
    with pytest.raises(RuntimeError, match="genderage"):
        InsightFaceBackend(with_embedding=True)
    InsightFaceBackend(with_embedding=False)  # the edge needs only the detector
