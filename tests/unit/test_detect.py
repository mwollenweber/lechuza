"""Tests for the vehicle/person detection worker, with a fake backend."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from numpy.typing import NDArray

from edge.capture import CapturedFrame
from edge.config import DetectionConfig, ZonesConfig
from edge.detect import BOX_AGE_LIMIT_S, DetectionWorker
from vision.objects import RawObject


def _frame() -> NDArray[np.uint8]:
    return np.zeros((576, 704, 3), dtype=np.uint8)


class ScriptedBackend:
    """Returns a different object list on each call."""

    def __init__(self, script: list[list[RawObject]]) -> None:
        self.script = script
        self.calls = 0

    def predict(self, frame: NDArray[np.uint8]) -> list[RawObject]:  # pylint: disable=unused-argument
        objects = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return objects


CAR = RawObject("car", 0.9, 300, 300, 400, 360)
PERSON = RawObject("person", 0.8, 100, 100, 140, 250)
SIGN = RawObject("stop sign", 0.95, 137, 178, 201, 327)


def _worker(
    backend: ScriptedBackend, zones: ZonesConfig | None = None, **cfg: object
) -> DetectionWorker:
    now = [1000.0]
    worker = DetectionWorker(
        "front",
        DetectionConfig(every_nth_frame=1, presence_s=2.0, **cfg),  # type: ignore[arg-type]
        zones or ZonesConfig(),
        lambda: None,
        backend_factory=lambda _c: backend,
        clock=lambda: now[0],
    )
    worker.clock_ref = now  # type: ignore[attr-defined]
    return worker


def test_presence_and_announcements(caplog: pytest.LogCaptureFixture) -> None:
    worker = _worker(ScriptedBackend([[CAR, SIGN], [CAR, PERSON], [PERSON], []]))
    now = worker.clock_ref  # type: ignore[attr-defined]
    assert worker._load()  # pylint: disable=protected-access
    with caplog.at_level(logging.INFO):
        found = worker.process(CapturedFrame(_frame(), 1.0, now[0], 1))
        assert [d.label for d in found] == ["car"]
        assert worker.present("vehicle")
        assert not worker.present("person")
        now[0] += 0.2
        worker.process(CapturedFrame(_frame(), 1.2, now[0], 2))
        assert worker.present("person")
        now[0] += 0.2
        worker.process(CapturedFrame(_frame(), 1.4, now[0], 3))
        worker._announce_departures()  # pylint: disable=protected-access
        assert worker.present("vehicle")  # within presence_s
        now[0] += 3.0
        worker.process(CapturedFrame(_frame(), 4.4, now[0], 4))
        worker._announce_departures()  # pylint: disable=protected-access
        assert not worker.present("vehicle")
        assert not worker.present("person")
    messages = [r.getMessage() for r in caplog.records]
    assert messages.count("vehicle detected") == 1
    assert messages.count("person detected") == 1
    assert "vehicle left frame" in messages
    assert "person left frame" in messages
    stats = worker.stats()
    assert stats.frames_analysed == 4
    assert stats.detections == {"vehicle": 2, "person": 2}


def test_zones_apply_to_detections() -> None:
    zones = ZonesConfig(
        exclude=[[[0.4, 0.5], [0.6, 0.5], [0.6, 0.65], [0.4, 0.65]]]
    )  # covers the car
    worker = _worker(ScriptedBackend([[CAR, PERSON]]), zones)
    assert worker._load()  # pylint: disable=protected-access
    found = worker.process(CapturedFrame(_frame(), 1.0, 1000.0, 1))
    assert [d.category for d in found] == ["person"]


def test_boxes_are_kept_as_long_as_detection_takes() -> None:
    worker = _worker(ScriptedBackend([[PERSON]]))
    now = worker.clock_ref  # type: ignore[attr-defined]
    assert worker._load()  # pylint: disable=protected-access

    def analysed(seq: int, waited: float = 0.0) -> None:
        worker.process(CapturedFrame(_frame(), float(seq), now[0], seq), due=now[0] - waited)

    def fresh(after: float) -> bool:
        now[0] += after
        return worker.latest_persons() is not None

    analysed(1)
    assert fresh(1.0)
    assert not fresh(0.1)
    # A frame that waited three seconds for its turn: the next may be as far off.
    analysed(2, waited=3.0)
    assert fresh(5.9)
    assert not fresh(0.2)
    # One quick frame does not shorten it; the slower of the last two counts.
    analysed(3)
    assert fresh(5.9)
    analysed(4)
    assert not fresh(1.1)
    # However slow, boxes are not handed out for ever.
    analysed(5, waited=60.0)
    assert fresh(BOX_AGE_LIMIT_S)
    assert not fresh(0.1)


def test_only_new_boxes_are_current() -> None:
    worker = _worker(ScriptedBackend([[PERSON]]))
    now = worker.clock_ref  # type: ignore[attr-defined]
    assert worker._load()  # pylint: disable=protected-access
    assert not worker.boxes_current()
    worker.process(CapturedFrame(_frame(), 1.0, now[0], 1), due=now[0] - 3.0)
    now[0] += 1.0
    assert worker.boxes_current()
    now[0] += 0.1
    assert not worker.boxes_current()
    assert worker.latest_persons() is not None


@pytest.mark.parametrize("gap", [1.0, 5.0, 12.0])
def test_a_still_object_is_parked_however_far_apart_detections_are(gap: float) -> None:
    worker = _worker(ScriptedBackend([[PERSON]] * 20))
    now = worker.clock_ref  # type: ignore[attr-defined]
    assert worker._load()  # pylint: disable=protected-access
    for seq in range(1, int(48 / gap) + 2):
        worker.process(CapturedFrame(_frame(), float(seq), now[0], seq), due=now[0] - gap)
        now[0] += gap
    assert worker.stats().parked_now == 1
    # The stream stopped for ten minutes; detection itself is quick. That is a new object.
    now[0] += 600
    worker.process(CapturedFrame(_frame(), 0.0, now[0], 98))
    worker.process(CapturedFrame(_frame(), 0.0, now[0], 99))
    assert worker.stats().parked_now == 0


def test_backend_failure_is_reported() -> None:
    def broken(_config: DetectionConfig) -> ScriptedBackend:
        msg = "no model"
        raise RuntimeError(msg)

    worker = DetectionWorker(
        "front", DetectionConfig(), ZonesConfig(), lambda: None, backend_factory=broken
    )
    worker.start()
    worker.join(5)
    assert worker.stats().failed


def test_parked_vehicle_stops_counting_as_present() -> None:
    worker = _worker(ScriptedBackend([[CAR]]), parked_after_s=5.0)
    now = worker.clock_ref  # type: ignore[attr-defined]
    assert worker._load()  # pylint: disable=protected-access
    for i in range(8):
        now[0] += 1.0
        worker.process(CapturedFrame(_frame(), float(i), now[0], i))
        if i < 4:
            assert worker.present("vehicle")
    assert not worker.present("vehicle", now[0])
    assert worker.stats().parked_now == 1
