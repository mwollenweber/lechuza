"""Tests for vision.tracking: one car crossing the frame yields one track."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vision.alpr import Box, PlateRead
from vision.tracking import PlateTracker


def _read(x: int, text: str = "ABC123", conf: float = 0.9) -> PlateRead:
    return PlateRead(
        box=Box(x, 300, x + 80, 330),
        detection_confidence=0.9,
        text=text,
        normalized=text,
        ocr_confidence=conf,
        char_confidences=(conf,) * len(text),
    )


def _frame() -> NDArray[np.uint8]:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(576, 704, 3), dtype=np.uint8)


def test_one_car_crossing_is_one_track() -> None:
    tracker = PlateTracker(max_missed_frames=3, min_hits=2)
    frame = _frame()
    finished = []
    for i in range(12):
        finished += tracker.update([_read(50 + i * 40)], frame, captured_at=100.0 + i * 0.2, seq=i)
    assert finished == []  # still alive while detections keep coming
    for i in range(12, 17):
        finished += tracker.update([], frame, captured_at=100.0 + i * 0.2, seq=i)
    assert len(finished) == 1
    track = finished[0]
    assert track.hits == 12
    assert track.started_at == 100.0
    assert track.ended_at == 100.0 + 11 * 0.2
    assert track.best.read.text == "ABC123"
    assert len(track.reads) == 12
    assert tracker.active == 0


def test_single_frame_blip_is_not_a_track() -> None:
    tracker = PlateTracker(max_missed_frames=3, min_hits=2)
    frame = _frame()
    finished = tracker.update([_read(100)], frame, captured_at=1.0, seq=0)
    for i in range(1, 8):
        finished += tracker.update([], frame, captured_at=1.0 + i, seq=i)
    assert finished == []


def test_two_cars_apart_in_time_are_two_tracks() -> None:
    tracker = PlateTracker(max_missed_frames=2, min_hits=2)
    frame = _frame()
    finished = []
    for i in range(6):
        finished += tracker.update([_read(50 + i * 30, "CAR0001")], frame, captured_at=i, seq=i)
    for i in range(6, 12):
        finished += tracker.update([], frame, captured_at=i, seq=i)
    for i in range(12, 18):
        finished += tracker.update(
            [_read(50 + (i - 12) * 30, "CAR0002")], frame, captured_at=i, seq=i
        )
    finished += tracker.flush()
    assert [t.best.read.text for t in finished] == ["CAR0001", "CAR0002"]
    assert finished[0].track_id != finished[1].track_id


def test_two_cars_side_by_side_are_two_tracks() -> None:
    tracker = PlateTracker(max_missed_frames=2, min_hits=2)
    frame = _frame()
    for i in range(6):
        left = PlateRead(
            Box(20 + i * 10, 100, 100 + i * 10, 130), 0.9, "LEFT001", "LEFT001", 0.9, (0.9,) * 7
        )
        right = PlateRead(
            Box(500 + i * 10, 400, 580 + i * 10, 430), 0.9, "RGHT002", "RGHT002", 0.9, (0.9,) * 7
        )
        tracker.update([left, right], frame, captured_at=i, seq=i)
    finished = tracker.flush()
    assert sorted(t.best.read.text for t in finished) == ["LEFT001", "RGHT002"]


def test_best_read_prefers_highest_ocr_confidence() -> None:
    tracker = PlateTracker(max_missed_frames=2, min_hits=2)
    frame = _frame()
    reads = [_read(50, "AB0123", 0.6), _read(90, "ABC123", 0.95), _read(130, "ABC128", 0.8)]
    for i, read in enumerate(reads):
        tracker.update([read], frame, captured_at=i, seq=i)
    (track,) = tracker.flush()
    assert track.best.read.text == "ABC123"
    assert track.best.seq == 1
    assert track.best.crop.shape[:2] > (0, 0)
    assert track.best.frame.shape == frame.shape
    # Majority text across reads is reported too, so disagreement is visible.
    assert [r.text for r in track.reads] == ["AB0123", "ABC123", "ABC128"]


def test_confirmation_callback_fires_once_at_min_hits() -> None:
    confirmed: list[int] = []
    tracker = PlateTracker(
        max_missed_frames=2, min_hits=3, on_track_confirmed=lambda t: confirmed.append(t.hits)
    )
    frame = _frame()
    for i in range(6):
        tracker.update([_read(50 + i * 30)], frame, captured_at=i, seq=i)
    assert confirmed == [3]


def test_confirmed_active_counts_only_confirmed_tracks() -> None:
    tracker = PlateTracker(max_missed_frames=3, min_hits=2)
    frame = _frame()
    tracker.update([_read(50)], frame, captured_at=0, seq=0)
    assert tracker.active == 1
    assert tracker.confirmed_active == 0
    tracker.update([_read(90)], frame, captured_at=1, seq=1)
    assert tracker.confirmed_active == 1


def test_a_new_car_never_joins_the_track_of_one_that_just_left() -> None:
    # Norfair frees an ended object and creates new ones in the same update.
    # Two empty frames make the next car arrive in exactly that update, when
    # a freed object's id() can be handed to the new one.
    tracker = PlateTracker(max_missed_frames=1, min_hits=2)
    frame = _frame()
    finished = []
    seq = 0
    for round_ in range(30):
        x, text = (50, "AAA111") if round_ % 2 == 0 else (550, "BBB222")
        for _ in range(3):
            seq += 1
            finished += tracker.update([_read(x, text)], frame, captured_at=float(seq), seq=seq)
        for _ in range(2):
            seq += 1
            finished += tracker.update([], frame, captured_at=float(seq), seq=seq)
    finished += tracker.flush()
    assert len(finished) == 30
    assert all(t.hits == 3 for t in finished)
    assert all(t.first_box == t.last_box for t in finished)  # one car each, never two
