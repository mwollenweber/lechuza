"""Tests for parked-car handling: motion classification and static-object filtering."""

from __future__ import annotations

from vision.alpr import Box
from vision.parking import Motion, ParkedRegistry, StaticFilter, similar_plates


def test_similar_plates() -> None:
    assert similar_plates("37499", "37499")
    assert similar_plates("37499", "37489")  # one OCR slip
    assert similar_plates("37499", "C37499")  # dropped leading character
    assert not similar_plates("37499", "ABC123")
    assert not similar_plates("", "37499")


def test_passing_car_is_reported_every_time() -> None:
    registry = ParkedRegistry(min_move=0.03)
    for i in range(3):
        motion = registry.classify(
            "995GX8", (0.1, 0.5), (0.9, 0.5), started_at=100.0 * i, ended_at=100.0 * i + 3
        )
        assert motion is Motion.PASSING


def test_parked_car_reported_once_until_it_departs() -> None:
    registry = ParkedRegistry(min_move=0.03)
    spot = (0.2, 0.6)
    assert registry.classify("37499", spot, spot, started_at=0, ended_at=60) is Motion.PARKED
    # Tracks keep re-forming on the same stationary car: suppressed.
    for i in range(1, 30):
        assert (
            registry.classify("37499", spot, (0.21, 0.6), started_at=100 * i, ended_at=100 * i + 50)
            is None
        )
    # OCR wobble on the same car is still the same car.
    assert registry.classify("C37499", spot, spot, started_at=5000, ended_at=5050) is None
    assert registry.parked_count == 1
    # It drives off: one departure event, then the spot is free.
    assert (
        registry.classify("37499", spot, (0.8, 0.6), started_at=6000, ended_at=6003)
        is Motion.DEPARTING
    )
    assert registry.parked_count == 0
    assert registry.classify("37499", spot, spot, started_at=7000, ended_at=7060) is Motion.PARKED


def test_misread_parked_car_is_not_reported_again() -> None:
    # Reads of one parked car from the front-gate camera, 2026-11-06, with
    # the characters changed: each one differed too much from the last to
    # pass similar_plates.
    registry = ParkedRegistry(min_move=0.03)
    spot = (0.535, 0.248)
    assert registry.classify("C0DK11", spot, spot, started_at=0, ended_at=2) is Motion.PARKED
    reads = ["GCDKK1", "CC0KK9", "669KKK", "G60KK", "660KKK", "680KK", "400KKK", "300KKR"]
    for i, text in enumerate(reads, start=1):
        near = (spot[0] + 0.001 * (i % 3), spot[1])
        assert registry.classify(text, near, near, started_at=60 * i, ended_at=60 * i + 1) is None
    assert registry.parked_count == 1


def test_different_plate_beside_a_parked_car_is_its_own_car() -> None:
    registry = ParkedRegistry(min_move=0.03, radius=0.06)
    spot, beside = (0.2, 0.6), (0.25, 0.6)
    assert registry.classify("37499", spot, spot, started_at=0, ended_at=60) is Motion.PARKED
    assert registry.classify("ABC123", beside, beside, started_at=100, ended_at=160) is (
        Motion.PARKED
    )
    # Neither car pushes the other out, so neither is reported a second time.
    assert registry.classify("37499", spot, spot, started_at=200, ended_at=260) is None
    assert registry.classify("ABC123", beside, beside, started_at=300, ended_at=360) is None
    assert registry.parked_count == 2


def test_passing_car_misread_does_not_remove_parked_car() -> None:
    registry = ParkedRegistry(min_move=0.03)
    spot = (0.2, 0.6)
    assert registry.classify("37499", spot, spot, started_at=0, ended_at=60) is Motion.PARKED
    # A different plate driving past the spot is passing, not the parked car leaving.
    assert (
        registry.classify("ABC123", spot, (0.8, 0.6), started_at=100, ended_at=103)
        is Motion.PASSING
    )
    assert registry.classify("XYZ789", spot, spot, started_at=200, ended_at=260) is None


def test_parked_entry_expires_after_memory() -> None:
    registry = ParkedRegistry(min_move=0.03, memory_s=3600)
    spot = (0.2, 0.6)
    assert registry.classify("37499", spot, spot, started_at=0, ended_at=60) is Motion.PARKED
    assert registry.classify("37499", spot, spot, started_at=100, ended_at=160) is None
    assert (
        registry.classify("37499", spot, spot, started_at=10_000, ended_at=10_060) is Motion.PARKED
    )


def test_static_filter_marks_long_still_objects_inactive() -> None:
    flt = StaticFilter(parked_after_s=20.0, forget_after_s=3.0)
    box = Box(100, 100, 200, 160)
    # Refreshed once a second, like a 5 fps worker would: active until 20 s.
    seen = [
        flt.active([Box(100 + (t % 2), 100, 200 + (t % 2), 160)], now=float(t))[0]
        for t in range(23)
    ]
    assert seen[:20] == [True] * 20
    assert seen[20:] == [False] * 3
    moving = Box(400, 100, 500, 160)
    assert flt.active([box, moving], now=23.0) == [False, True]
    # Gone for longer than forget_after_s, then back: counts as new.
    assert not flt.active([], now=24.0)
    assert flt.active([box], now=28.0) == [True]
