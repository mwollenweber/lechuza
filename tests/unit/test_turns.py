"""Tests for the turns cameras take at inference."""

from __future__ import annotations

import threading
import time
from typing import get_args

import numpy as np
import pytest

from edge.capture import CapturedFrame, FrameSampler
from edge.config import AgentConfig, CameraConfig, camera_from_registry
from edge.turns import RANK, CameraTurns, InferenceTurns, Priority, default_slots


def _until(turns: InferenceTurns, waiting: int) -> None:
    deadline = time.monotonic() + 5
    while turns.waiting != waiting:
        assert time.monotonic() < deadline
        time.sleep(0.001)


def _order(turns: InferenceTurns, queue: list[tuple[str, CameraTurns, bool]]) -> list[str]:
    """Queue each in turn behind a held slot, let go, and return the order they ran in."""
    ran: list[str] = []

    def work(name: str, camera: CameraTurns, first: bool) -> None:
        with camera.take(first=first):
            ran.append(name)

    threads = [threading.Thread(target=work, args=args) for args in queue]
    with CameraTurns(turns).take():
        for count, thread in enumerate(threads, 1):
            thread.start()
            _until(turns, count)
    for thread in threads:
        thread.join(5)
    return ran


def test_a_free_turn_goes_to_the_highest_priority_and_detection_first() -> None:
    turns = InferenceTurns(1)
    low, normal, high = (CameraTurns(turns, p) for p in ("low", "medium", "high"))
    ran = _order(
        turns,
        [
            ("low detect", low, True),
            ("normal plates", normal, False),
            ("high plates", high, False),
            ("high faces", high, False),
            ("high detect", high, True),
            ("normal detect", normal, True),
        ],
    )
    assert ran == [
        "high detect",
        "high plates",
        "high faces",
        "normal detect",
        "normal plates",
        "low detect",
    ]


def test_a_waiter_passed_over_too_long_goes_first() -> None:
    now = [0.0]
    turns = InferenceTurns(1, max_wait_s=5, clock=lambda: now[0])
    low, high = CameraTurns(turns, "low"), CameraTurns(turns, "high")

    ran: list[str] = []

    def work(name: str, camera: CameraTurns) -> None:
        with camera.take():
            ran.append(name)

    threads = [
        threading.Thread(target=work, args=("low", low)),
        threading.Thread(target=work, args=("high", high)),
    ]
    with CameraTurns(turns).take():
        threads[0].start()
        _until(turns, 1)
        now[0] = 5.0
        threads[1].start()
        _until(turns, 2)
    for thread in threads:
        thread.join(5)
    assert ran == ["low", "high"]
    assert low.wait_ms > 0


def test_a_queue_that_is_all_overdue_still_goes_by_priority_every_other_turn() -> None:
    now = [0.0]
    turns = InferenceTurns(1, max_wait_s=5, clock=lambda: now[0])
    low, high = CameraTurns(turns, "low"), CameraTurns(turns, "high")

    ran: list[str] = []

    def work(name: str, camera: CameraTurns) -> None:
        with camera.take():
            ran.append(name)

    lows = [threading.Thread(target=work, args=(f"low {n}", low)) for n in range(3)]
    highs = [threading.Thread(target=work, args=(f"high {n}", high)) for n in range(2)]
    with CameraTurns(turns).take():
        for count, thread in enumerate(lows, 1):
            thread.start()
            _until(turns, count)
        now[0] = 5.0
        for count, thread in enumerate(highs, 4):
            thread.start()
            _until(turns, count)
    for thread in lows + highs:
        thread.join(5)
    # Were everybody overdue to go first, both high ones would run last.
    assert ran == ["low 0", "high 0", "low 1", "high 1", "low 2"]


def _overdue_order(first: Priority, then: Priority) -> list[str]:
    """Two analyses of ``first`` wait past the limit, then two of ``then`` come: who runs when."""
    now = [0.0]
    turns = InferenceTurns(1, max_wait_s=5, clock=lambda: now[0])
    ran: list[str] = []

    def work(priority: Priority) -> None:
        with CameraTurns(turns, priority).take():
            ran.append(priority)

    threads = [threading.Thread(target=work, args=(p,)) for p in (first, first, then, then)]
    with CameraTurns(turns).take():
        for count, thread in enumerate(threads, 1):
            if count == 3:
                now[0] = 60.0
            thread.start()
            _until(turns, count)
    for thread in threads:
        thread.join(5)
    return ran


def test_very_high_goes_before_everyone_however_long_they_waited() -> None:
    assert _overdue_order("high", "very_high") == ["very_high"] * 2 + ["high"] * 2


def test_very_low_runs_only_when_nobody_else_waits() -> None:
    assert _overdue_order("very_low", "low") == ["low"] * 2 + ["very_low"] * 2


def test_an_overdue_low_still_gets_its_turn_behind_a_very_low_one() -> None:
    now = [0.0]
    turns = InferenceTurns(1, max_wait_s=5, clock=lambda: now[0])
    assert turns.queue((RANK["medium"], 1)) is None
    spare = turns.queue((RANK["very_low"], 1))
    low = turns.queue((RANK["low"], 1))
    now[0] = 5.0
    medium = turns.queue((RANK["medium"], 1))
    assert spare is not None
    assert low is not None
    assert medium is not None
    served = []
    for _ in range(3):
        turns.release()
        served.append([w.granted for w in (low, medium, spare)])
    assert served == [[True, False, False], [True, True, False], [True, True, True]]


@pytest.mark.parametrize("level", get_args(Priority))
def test_detection_does_not_starve_the_other_analyses_of_its_own_priority(level: Priority) -> None:
    now = [0.0]
    turns = InferenceTurns(1, max_wait_s=5, clock=lambda: now[0])
    rank = RANK[level]
    assert turns.queue((rank, 0)) is None
    plates = turns.queue((rank, 1))
    now[0] = 5.0
    detections = [turns.queue((rank, 0)) for _ in range(2)]
    assert plates is not None
    turns.release()
    assert plates.granted
    assert not any(w is None or w.granted for w in detections)


def test_overdue_analyses_of_very_high_cameras_go_before_a_longer_overdue_high_one() -> None:
    now = [0.0]
    turns = InferenceTurns(1, max_wait_s=5, clock=lambda: now[0])
    assert turns.queue((RANK["medium"], 0)) is None
    high = turns.queue((RANK["high"], 0))
    plates = turns.queue((RANK["very_high"], 1))
    now[0] = 5.0
    detection = turns.queue((RANK["very_high"], 0))
    assert high is not None
    assert plates is not None
    assert detection is not None
    served = []
    for _ in range(3):
        turns.release()
        served.append([w.granted for w in (plates, detection, high)])
    assert served == [[True, False, False], [True, True, False], [True, True, True]]


def test_a_stopping_camera_stops_waiting_and_gives_back_no_turn_it_never_had() -> None:
    turns = InferenceTurns(1)
    camera, other = CameraTurns(turns), CameraTurns(turns)
    ran = threading.Event()

    def work() -> None:
        with camera.take():
            ran.set()

    waiter = threading.Thread(target=work)
    with other.take():
        waiter.start()
        _until(turns, 1)
        camera.stop()
        # It goes on while the only turn is still held, and so does what it takes next.
        assert ran.wait(5)
        waiter.join(5)
        assert turns.waiting == 0
        with camera.take():
            pass

    # There is still one turn, not two: the next to ask while it is held waits.
    done = threading.Event()

    def second() -> None:
        with other.take():
            done.set()

    thread = threading.Thread(target=second)
    with other.take():
        thread.start()
        _until(turns, 1)
        assert not done.is_set()
    thread.join(5)
    assert done.is_set()


def test_a_waiter_handed_a_turn_as_it_leaves_keeps_it() -> None:
    turns = InferenceTurns(1)
    assert turns.queue((1, 1)) is None
    handed = turns.queue((1, 1))
    assert handed is not None
    turns.release()
    turns.leave(handed)
    assert turns.wait(handed)[0]

    left = turns.queue((1, 1))
    assert left is not None
    turns.leave(left)
    assert not turns.wait(left)[0]
    assert turns.waiting == 0
    turns.release()
    assert turns.queue((1, 1)) is None


def test_no_more_than_the_slots_run_at_once_and_an_error_gives_the_turn_back() -> None:
    turns = InferenceTurns(2)
    lock = threading.Lock()
    running = [0, 0]

    def work(priority: Priority) -> None:
        camera = CameraTurns(turns, priority)
        for _ in range(20):
            with camera.take():
                with lock:
                    running[0] += 1
                    running[1] = max(running)
                time.sleep(0.0005)
                with lock:
                    running[0] -= 1

    threads = [threading.Thread(target=work, args=(p,)) for p in ("high", "medium", "low") * 2]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert running == [0, 2]

    camera = CameraTurns(turns)
    for _ in range(3):
        with pytest.raises(RuntimeError), camera.take():
            raise RuntimeError
    with camera.take(), camera.take():
        assert turns.waiting == 0


@pytest.mark.parametrize(("cpus", "slots"), [(1, 2), (4, 2), (8, 3), (12, 5), (None, 2)])
def test_default_slots(monkeypatch: pytest.MonkeyPatch, cpus: int | None, slots: int) -> None:
    monkeypatch.setattr("os.process_cpu_count", lambda: cpus)
    assert default_slots() == slots
    assert InferenceTurns(AgentConfig().inference_slots).slots == slots
    assert InferenceTurns(7).slots == 7


def test_priority_is_a_camera_setting() -> None:
    entry: dict[str, object] = {"id": "gate", "adapter": "dahua", "host": "192.0.2.1"}
    plain: CameraConfig = camera_from_registry(entry)
    assert plain.priority == "medium"
    assert camera_from_registry({**entry, "priority": "normal"}).priority == "medium"
    for level in get_args(Priority):
        assert camera_from_registry({**entry, "priority": level}).priority == level
    assert camera_from_registry({**entry, "priority": "high"}).priority == "high"
    with pytest.raises(ValueError, match="priority"):
        camera_from_registry({**entry, "priority": "urgent"})


def test_a_worker_that_waited_takes_the_newest_frame() -> None:
    class Reader:
        """A reader whose latest frame the test sets."""

        def __init__(self) -> None:
            self.seq = 5

        def latest(self) -> CapturedFrame:
            return CapturedFrame(np.zeros((2, 2, 3), np.uint8), 0.0, 0.0, self.seq)

    reader, sampler = Reader(), FrameSampler(5)
    taken = sampler.next(reader)  # type: ignore[arg-type]
    assert taken is not None
    assert sampler.newest(reader, taken) is taken  # type: ignore[arg-type]
    reader.seq = 9
    assert sampler.newest(reader, taken).seq == 9  # type: ignore[arg-type]
    assert sampler.next(reader) is None  # type: ignore[arg-type]
    # A reader replaced meanwhile counts from its own start.
    assert sampler.newest(Reader(), taken) is taken  # type: ignore[arg-type]


def test_a_camera_given_a_new_priority_queues_at_it_from_then_on() -> None:
    turns = InferenceTurns(1)
    front, side = CameraTurns(turns, "medium"), CameraTurns(turns, "medium")
    assert _order(turns, [("front", front, False), ("side", side, False)]) == ["front", "side"]
    side.set_priority("high")
    assert _order(turns, [("front", front, False), ("side", side, False)]) == ["side", "front"]
    side.set_priority("very_low")
    front.set_priority("low")
    assert _order(turns, [("side", side, False), ("front", front, False)]) == ["front", "side"]
