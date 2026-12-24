"""Tests for the police worker behind a detector so slow that its boxes grow old."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from edge.capture import CapturedFrame
from edge.detect import DetectionWorker
from edge.police import PoliceWorker
from tests.unit.test_police_worker import (
    SUB,
    ScriptedLooks,
    ScriptedReader,
    _detector,
    _frame,
    _worker,
)
from vision.objects import RawObject


class StandingCar:
    """One dark car in the same place in every frame the detector is given."""

    def predict(self, frame: NDArray[np.uint8]) -> list[RawObject]:  # pylint: disable=unused-argument
        return [RawObject("car", 0.88, 130, 200, 450, 320)]


def _slow_detector(
    tmp_path: Path, now: list[float], lines: list[str], looks: ScriptedLooks | None = None
) -> tuple[DetectionWorker, PoliceWorker]:
    """A police worker behind a detector whose only pass so far took three seconds."""
    detector = _detector(StandingCar(), lambda: now[0])  # type: ignore[arg-type]
    worker, _ = _worker(tmp_path, ScriptedReader([lines]), detector, lambda: now[0], looks=looks)
    detector.process(CapturedFrame(_frame(1, SUB), now[0], now[0], 1), due=now[0] - 3.0)
    return detector, worker


def test_traffic_through_an_old_box_is_not_flashing_lights(tmp_path: Path) -> None:
    now = [100.0]
    looks = ScriptedLooks([0.99])
    _, worker = _slow_detector(tmp_path, now, [], looks)
    events = []
    for seq in range(2, 14):
        now[0] += 0.5
        # A blue car, a dark one, another blue one: 1.5 s each in the box.
        blue = int((now[0] - 100) / 1.5) % 2 == 0
        assert worker.vehicle_regions(2560, 1440)  # the old box is still handed out
        frame = CapturedFrame(_frame(seq, blue_roof=blue), now[0], now[0], seq)
        events += worker.process(frame)
    assert not events + worker.finish()
    assert worker.stats().crops_read == 12
    assert len(looks.crops) == 2  # only while the box was current


def test_slow_detections_do_not_join_into_a_strobe(tmp_path: Path) -> None:
    now = [100.0]
    detector, worker = _slow_detector(tmp_path, now, [])
    events, seq = [], 1
    for cycle in range(5):
        for _ in range(12):  # six seconds, of which the box is current for one
            now[0] += 0.5
            seq += 1
            frame = CapturedFrame(_frame(seq, blue_roof=cycle % 2 == 0), now[0], now[0], seq)
            events += worker.process(frame)
        detector.process(CapturedFrame(_frame(seq, SUB), now[0], now[0], seq), due=now[0] - 6.0)
    assert not events + worker.finish()


def test_lettering_is_still_read_in_an_old_box(tmp_path: Path) -> None:
    now = [100.0]
    _, worker = _slow_detector(tmp_path, now, ["NOPD"])
    now[0] += 2.0
    for seq in range(2, 6):
        now[0] += 0.5
        worker.process(CapturedFrame(_frame(seq), now[0], now[0], seq))
    (event,) = worker.finish()
    assert event.record["police"]["reason"] == "markings"  # type: ignore[index]
