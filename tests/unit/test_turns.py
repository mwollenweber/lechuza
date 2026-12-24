"""Tests for the turns cameras take at inference."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from edge.capture import CapturedFrame, FrameSampler
from edge.config import AgentConfig, CameraConfig, camera_from_registry
from edge.turns import CameraTurns, InferenceTurns, Priority, default_slots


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
    low, normal, high = (CameraTurns(turns, p) for p in ("low", "normal", "high"))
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

    threads = [threading.Thread(target=work, args=(p,)) for p in ("high", "normal", "low") * 2]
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
    assert plain.priority == "normal"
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
