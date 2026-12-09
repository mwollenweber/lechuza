"""Tests for the edge ALPR worker and event store, with a fake backend."""

# pylint: disable=unused-argument,protected-access

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from edge import alpr as alpr_module
from edge.alerts import Alert, AlertDispatcher
from edge.alpr import AlprWorker, PlateEventStore
from edge.api_client import EventSpool
from edge.capture import CapturedFrame
from edge.config import AlprConfig
from edge.hotlist import HotlistWatcher
from edge.parking_store import ParkedCarStore
from vision.alpr import Box, RawPlate
from vision.image import decode_jpeg
from vision.text import TextRead


def _frame(seq: int) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seq)
    return rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)


class MovingPlateBackend:
    """A plate that moves across the frame for ``frames`` calls, then nothing."""

    def __init__(self, frames: int, text: str = "LA12345") -> None:
        self.frames = frames
        self.text = text
        self.calls = 0

    def predict(self, frame: NDArray[np.uint8]) -> list[RawPlate]:
        self.calls += 1
        if self.calls > self.frames:
            return []
        x = 100 + self.calls * 60
        conf = 0.95 if self.calls == 3 else 0.8  # third frame is the best read
        return [RawPlate(x, 400, x + 160, 440, 0.9, self.text, (conf,) * len(self.text))]


def _worker(tmp_path: Path, backend: MovingPlateBackend, **cfg: object) -> AlprWorker:
    config = AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=1, **cfg)  # type: ignore[arg-type]
    store = PlateEventStore(tmp_path / "alpr", "front")
    return AlprWorker("front", config, lambda: None, store, backend_factory=lambda _c: backend)


def test_one_car_gives_one_event_with_files_and_record(tmp_path: Path) -> None:
    backend = MovingPlateBackend(frames=5)
    worker = _worker(tmp_path, backend)
    assert worker._load()
    events = []
    for seq in range(1, 10):
        events += worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, float(seq), seq))
    assert len(events) == 1
    event = events[0]
    for name in ("frame.jpg", "plate.jpg", "annotated.jpg", "event.json"):
        assert (event.directory / name).exists(), name
    record = json.loads((event.directory / "event.json").read_text())
    assert record["plate"]["text"] == "LA12345"
    assert record["plate"]["normalized"] == "LA12345"
    assert record["hits"] == 5
    assert len(record["reads"]) == 5
    assert record["frame_seq"] == 3  # the highest-confidence read
    assert record["model_versions"]["plate_detector"] == "yolo-v9-t-640-license-plate-end2end"
    assert record["thresholds"]["min_ocr_confidence"] == 0.5
    assert record["thresholds"]["min_chars"] == 4
    assert record["thresholds"]["max_chars"] == 8
    assert record["started_at"].endswith("+00:00")
    plate = decode_jpeg((event.directory / "plate.jpg").read_bytes())
    assert plate.shape[0] > 40  # padded crop
    assert plate.shape[1] > 160
    lines = (tmp_path / "alpr" / "front" / "events.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["event_id"] == event.event_id
    stats = worker.stats()
    assert stats.frames_analysed == 9
    assert stats.reads == 5
    assert stats.events == 1
    assert stats.inference_ms >= 0


def test_finish_flushes_open_track(tmp_path: Path) -> None:
    worker = _worker(tmp_path, MovingPlateBackend(frames=50))
    assert worker._load()
    for seq in range(1, 4):
        assert not worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, float(seq), seq))
    assert len(worker.finish()) == 1


def test_worker_thread_samples_every_nth_frame(tmp_path: Path) -> None:
    class FakeReader:
        def __init__(self) -> None:
            self.seq = 0
            self.image = _frame(0)

        def latest(self) -> CapturedFrame:
            self.seq += 1
            return CapturedFrame(self.image, time.time(), time.monotonic(), self.seq)

    reader = FakeReader()
    backend = MovingPlateBackend(frames=4)
    config = AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=5)
    store = PlateEventStore(tmp_path / "alpr", "front")
    worker = AlprWorker("front", config, lambda: reader, store, backend_factory=lambda _c: backend)  # type: ignore[arg-type,return-value]
    worker.start()
    deadline = time.monotonic() + 5
    while worker.stats().events < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    worker.stop()
    assert worker.stats().events == 1
    assert not worker.is_alive()


def test_worker_keeps_analysing_after_the_reader_is_replaced(tmp_path: Path) -> None:
    # The agent replaces a wedged reader with a new one whose seq starts at 1
    # again; the worker must analyse its frames rather than wait for it to
    # pass the old reader's count.
    class CountingReader:
        def __init__(self, start: int) -> None:
            self.seq = start
            self.image = _frame(0)

        def latest(self) -> CapturedFrame:
            self.seq += 1
            return CapturedFrame(self.image, time.time(), time.monotonic(), self.seq)

    current = CountingReader(start=1_000_000)
    backend = MovingPlateBackend(frames=0)
    config = AlprConfig(every_nth_frame=1)
    store = PlateEventStore(tmp_path / "alpr", "front")
    worker = AlprWorker("front", config, lambda: current, store, backend_factory=lambda _c: backend)  # type: ignore[arg-type,return-value]
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while backend.calls < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        current = CountingReader(start=0)
        before = backend.calls
        deadline = time.monotonic() + 5
        while backend.calls < before + 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert backend.calls >= before + 3
        assert current.seq < 1_000_000
    finally:
        worker.stop()


def test_backend_failure_is_reported_not_raised(tmp_path: Path) -> None:
    def broken(_config: AlprConfig) -> MovingPlateBackend:
        msg = "no model"
        raise RuntimeError(msg)

    store = PlateEventStore(tmp_path / "alpr", "front")
    worker = AlprWorker("front", AlprConfig(), lambda: None, store, backend_factory=broken)
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
    assert worker.stats().failed
    assert not worker.stats().ready


def test_plate_text_can_be_kept_out_of_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    worker = _worker(tmp_path, MovingPlateBackend(frames=3, text="SECRET7"), log_plate_text=False)
    with caplog.at_level(logging.INFO):
        assert worker._load()
        for seq in range(1, 8):
            worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, float(seq), seq))
    text = "\n".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    assert "SECRET7" not in text
    assert "plate event" in text


def test_verbose_plate_logging_by_default(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    worker = _worker(tmp_path, MovingPlateBackend(frames=3, text="LA12345"))
    with caplog.at_level(logging.DEBUG):
        assert worker._load()
        for seq in range(1, 8):
            worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, float(seq), seq))
    messages = [r.getMessage() for r in caplog.records]
    assert sum(m == "plate detected" for m in messages) == 3
    assert any(m.startswith("plate track confirmed") for m in messages)
    assert any(m.startswith("plate event") for m in messages)
    assert sum(m == "alpr frame analysed" for m in messages) == 7
    detected = next(r for r in caplog.records if r.getMessage() == "plate detected")
    assert detected.__dict__["text"] == "LA12345"
    event = next(r for r in caplog.records if r.getMessage().startswith("plate event"))
    assert event.__dict__["text"] == "LA12345"
    assert event.__dict__["all_reads"] == ["LA12345"]


def test_stop_is_safe_before_start(tmp_path: Path) -> None:
    worker = _worker(tmp_path, MovingPlateBackend(frames=0))
    worker.stop()
    assert threading.active_count() >= 1


class StationaryPlateBackend:
    """The same read in the same place on every frame, like a street sign."""

    def predict(self, frame: NDArray[np.uint8]) -> list[RawPlate]:
        return [RawPlate(480, 290, 650, 360, 0.9, "ON3WAY", (0.9,) * 6)]


def test_exclusion_zone_drops_sign(tmp_path: Path) -> None:
    worker = _worker(
        tmp_path,
        StationaryPlateBackend(),
        exclude_zones=[[[0.17, 0.18], [0.27, 0.18], [0.27, 0.27], [0.17, 0.27]]],
    )
    assert worker._load()
    for seq in range(1, 6):
        worker.process(
            CapturedFrame(np.zeros((1440, 2560, 3), dtype=np.uint8), 1000.0 + seq, float(seq), seq)
        )
    assert worker.stats().reads == 0
    assert worker.stats().tracks_active == 0


def test_stationary_reads_are_muted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    worker = _worker(tmp_path, StationaryPlateBackend())
    assert worker._load()
    with caplog.at_level(logging.DEBUG):
        for seq in range(1, 11):
            worker.process(
                CapturedFrame(
                    np.zeros((1440, 2560, 3), dtype=np.uint8), 1000.0 + seq, float(seq), seq
                )
            )
    detected = [r for r in caplog.records if r.getMessage() == "plate detected"]
    assert len(detected) == 10
    assert sum(r.levelno == logging.INFO for r in detected) == 2
    assert sum(r.levelno == logging.DEBUG for r in detected) == 8
    assert any("muting" in r.getMessage() for r in caplog.records)


class RecordingSender:
    name = "memory"

    def __init__(self) -> None:
        self.alerts: list[Alert] = []

    def send(self, alert: Alert) -> None:
        self.alerts.append(alert)


def test_hotlist_hit_is_recorded_and_alerted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    hotlist = tmp_path / "hotlist.yaml"
    hotlist.write_text("lists:\n  - name: stolen\n    plates: ['LA 12345']\n    note: reported\n")
    sender = RecordingSender()
    dispatcher = AlertDispatcher([sender], retry_delay_s=0.01)
    dispatcher.start()
    spool = EventSpool(tmp_path / "alpr")
    store = PlateEventStore(tmp_path / "alpr", "front", retention_days=7)
    worker = AlprWorker(
        "front",
        AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=1),
        lambda: None,
        store,
        hotlists=HotlistWatcher(hotlist),
        alerts=dispatcher,
        spool=spool,
        camera_name="Front gate",
        location="Eleonore at Camp",
        backend_factory=lambda _c: MovingPlateBackend(frames=3),
    )
    assert worker._load()
    with caplog.at_level(logging.INFO):
        events = []
        for seq in range(1, 8):
            events += worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, float(seq), seq))
    dispatcher.stop()
    assert len(events) == 1
    record = events[0].record
    assert record["hotlist_hits"] == [
        {"hotlist": "stolen", "plate": "LA 12345", "normalized": "LA12345", "note": "reported"}
    ]
    assert record["expires_at"] > record["ended_at"]
    assert spool.pending() == 1
    assert spool.next() == events[0].directory
    assert worker.hotlist_hits == 1
    assert any("HOT LIST HIT" in r.getMessage() for r in caplog.records)
    assert len(sender.alerts) == 1
    alert = sender.alerts[0]
    assert alert.plate == "LA12345"
    assert alert.matched_plate == "LA 12345"
    assert alert.camera_name == "Front gate"
    assert alert.plate_image is not None
    assert alert.plate_image.exists()


def test_ignore_list_drops_reads_before_tracking(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    hotlist = tmp_path / "hotlist.yaml"
    hotlist.write_text("ignore:\n  - 'LA 12345'\n")
    worker = _worker(tmp_path, MovingPlateBackend(frames=5))
    worker._hotlists = HotlistWatcher(hotlist)
    assert worker._load()
    with caplog.at_level(logging.DEBUG):
        events = []
        for seq in range(1, 10):
            events += worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, float(seq), seq))
    assert not events
    assert worker.stats().reads == 0
    assert worker.stats().ignored == 5
    assert worker.last_vehicle_at is None  # no thumbnail trigger either
    assert not any(r.getMessage() == "plate detected" for r in caplog.records)
    ignored = [r for r in caplog.records if r.getMessage() == "plate read ignored, on ignore list"]
    assert len(ignored) == 5


def test_rejected_reads_are_warned_once_per_minute(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class SignBackend:
        def predict(self, frame: NDArray[np.uint8]) -> list[RawPlate]:
            return [RawPlate(480, 290, 650, 360, 0.9, "ONEWAY", (0.9,) * 6)]

    worker = _worker(tmp_path, SignBackend())  # type: ignore[arg-type]
    assert worker._load()
    with caplog.at_level(logging.DEBUG):
        for seq in range(1, 6):
            worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, float(seq), seq))
    rejected = [r for r in caplog.records if "non-conforming plate read rejected" in r.getMessage()]
    assert len(rejected) == 5
    assert sum(r.levelno == logging.WARNING for r in rejected) == 1
    assert "no digit" in rejected[0].getMessage()
    assert worker.stats().rejected == 5
    assert worker.stats().reads == 0


class ParkedThenLeavingBackend:
    """A plate that sits still across three detection gaps, then drives off."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, frame: NDArray[np.uint8]) -> list[RawPlate]:
        self.calls += 1
        c = self.calls
        still = [RawPlate(600, 500, 760, 540, 0.9, "37499", (0.9,) * 5)]
        # Gaps of six empty frames end the track each time (max_missed_frames=2).
        if c <= 4 or 11 <= c <= 14 or 21 <= c <= 24:
            return still
        if 31 <= c <= 36:  # departs: box slides right
            x = 600 + (c - 31) * 120  # first frame is at the parking spot
            return [RawPlate(x, 500, x + 160, 540, 0.9, "37499", (0.9,) * 5)]
        return []


def test_parked_car_is_reported_on_arrival_and_departure_only(tmp_path: Path) -> None:
    worker = _worker(tmp_path, ParkedThenLeavingBackend())  # type: ignore[arg-type]
    assert worker._load()
    events = []
    for seq in range(1, 45):
        events += worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, float(seq), seq))
    events += worker.finish()
    assert [e.record["motion"] for e in events] == ["parked", "departing"]
    assert worker.stats().parked_suppressed == 2
    assert worker.stats().parked_cars == 0


class StillPlateBackend:
    """A plate that sits still for four frames, then is not detected."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, frame: NDArray[np.uint8]) -> list[RawPlate]:
        self.calls += 1
        if self.calls > 4:
            return []
        return [RawPlate(600, 500, 760, 540, 0.9, "37499", (0.9,) * 5)]


def _parked_run(tmp_path: Path, start: float) -> tuple[AlprWorker, list[str]]:
    config = AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=1)
    store = PlateEventStore(tmp_path / "alpr", "front")
    worker = AlprWorker(
        "front",
        config,
        lambda: None,
        store,
        parked_store=ParkedCarStore(store.directory / "parked.db"),
        backend_factory=lambda _c: StillPlateBackend(),
    )
    assert worker._load()
    events = []
    for seq in range(1, 10):
        events += worker.process(CapturedFrame(_frame(seq), start + seq, float(seq), seq))
    return worker, [str(e.record["motion"]) for e in events]


def test_parked_car_is_not_reported_again_after_a_restart(tmp_path: Path) -> None:
    _, motions = _parked_run(tmp_path, 1000.0)
    assert motions == ["parked"]
    # A new worker on the same data directory, as after an agent restart.
    worker, motions = _parked_run(tmp_path, 2000.0)
    assert not motions
    assert worker.stats().parked_suppressed == 1
    assert worker.stats().parked_cars == 1
    # Not seen for longer than memory_s (8 hours): forgotten, so reported again.
    _, motions = _parked_run(tmp_path, 2000.0 + 9 * 3600)
    assert motions == ["parked"]


def test_unreadable_parked_store_does_not_stop_the_worker(tmp_path: Path) -> None:
    (tmp_path / "alpr" / "front").mkdir(parents=True)
    (tmp_path / "alpr" / "front" / "parked.db").write_bytes(b"not a database" * 100)
    _, motions = _parked_run(tmp_path, 1000.0)
    assert motions == ["parked"]


class LegendReader:
    """A text reader that returns the same lines for every plate crop, on the plate.

    With ``off_plate`` the lines sit in the crop's bottom padding instead,
    where a plate frame's lettering would be.
    """

    def __init__(self, *lines: str, off_plate: bool = False) -> None:
        self.lines = lines
        self.off_plate = off_plate
        self.widths: list[int] = []

    def read(self, image: NDArray[np.uint8]) -> list[TextRead]:
        self.widths.append(image.shape[1])
        height, width = image.shape[:2]
        top = height - 8 if self.off_plate else height // 4
        return [
            TextRead(text, 0.9, Box(width // 4, top + i, 3 * width // 4, top + i + 4))
            for i, text in enumerate(self.lines)
        ]


def _run(worker: AlprWorker, frames: int = 10) -> list[dict[str, object]]:
    assert worker._load()
    events = []
    for seq in range(1, frames):
        events += worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, float(seq), seq))
    return [json.loads((e.directory / "event.json").read_text()) for e in events]


def _legend_worker(
    tmp_path: Path, text: str, reader: LegendReader, **government: object
) -> AlprWorker:
    config = AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=1, government=government)  # type: ignore[arg-type]
    return AlprWorker(
        "front",
        config,
        lambda: None,
        PlateEventStore(tmp_path / "alpr", "front"),
        backend_factory=lambda _c: MovingPlateBackend(frames=5, text=text),
        legend_factory=lambda _c: reader,
    )


def test_public_plate_is_named_on_its_event(tmp_path: Path) -> None:
    reader = LegendReader("Louisiana", "PUBLIC", "123456")
    worker = _legend_worker(tmp_path, "123456", reader)
    (record,) = _run(worker)
    assert record["plate"]["text"] == "123456"  # type: ignore[index]
    assert record["plate_class"] == {
        "kind": "public",
        "legend": "PUBLIC",
        "evidence": "legend",
        "confidence": 0.9,
        "serial_fits": True,
        "police": True,
        # Only the line the kind rests on is kept, not everything on the crop.
        "reads": [{"text": "PUBLIC", "confidence": 0.9}],
    }
    assert reader.widths == [480]  # read once, on the best crop, enlarged
    assert worker.stats().government_plates == 1


def test_public_plate_is_not_police_when_the_camera_says_so(tmp_path: Path) -> None:
    reader = LegendReader("PUBLIC")
    (record,) = _run(_legend_worker(tmp_path, "123456", reader, police=["state_police"]))
    assert record["plate_class"]["kind"] == "public"  # type: ignore[index]
    assert record["plate_class"]["police"] is False  # type: ignore[index]


def test_ordinary_plate_carries_no_class(tmp_path: Path) -> None:
    worker = _legend_worker(tmp_path, "LA12345", LegendReader("Louisiana"))
    (record,) = _run(worker)
    assert "plate_class" not in record
    assert worker.stats().government_plates == 0


def test_short_state_police_serial_is_kept_when_the_plate_reads_state_police(
    tmp_path: Path,
) -> None:
    worker = _legend_worker(tmp_path, "A12", LegendReader("A 12", "STATE POLICE"))
    (record,) = _run(worker)
    assert record["plate"]["text"] == "A12"  # type: ignore[index]
    assert record["plate_class"]["kind"] == "state_police"  # type: ignore[index]
    assert record["plate_class"]["police"] is True  # type: ignore[index]
    assert worker.stats().rejected == 0


def test_short_read_without_the_legend_is_still_rejected(tmp_path: Path) -> None:
    reader = LegendReader("Louisiana")
    worker = _legend_worker(tmp_path, "A12", reader)
    assert not _run(worker)
    assert worker.stats().rejected == 5
    # The legend is read in two frames, then the answer stands while the text is in view.
    assert len(reader.widths) == 2


def test_confirmed_short_serial_is_read_once_per_pass_and_once_for_the_event(
    tmp_path: Path,
) -> None:
    reader = LegendReader("STATE POLICE")
    (record,) = _run(_legend_worker(tmp_path, "A12", reader))
    assert record["plate_class"]["kind"] == "state_police"  # type: ignore[index]
    assert len(reader.widths) == 2  # the first frame, and the best crop at the end


def test_short_read_outside_the_zones_is_not_read(tmp_path: Path) -> None:
    reader = LegendReader("STATE POLICE")
    zone = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.2], [0.0, 0.2]]  # the plate passes below it
    config = AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=1, include_zone=zone)
    worker = AlprWorker(
        "front",
        config,
        lambda: None,
        PlateEventStore(tmp_path / "alpr", "front"),
        backend_factory=lambda _c: MovingPlateBackend(frames=5, text="A12"),
        legend_factory=lambda _c: reader,
    )
    assert not _run(worker)
    assert not reader.widths


def test_short_track_whose_best_crop_loses_the_legend_is_not_stored(tmp_path: Path) -> None:
    class Once(LegendReader):
        def read(self, image: NDArray[np.uint8]) -> list[TextRead]:
            reads = super().read(image)
            return reads if len(self.widths) == 1 else []

    worker = _legend_worker(tmp_path, "A12", Once("STATE POLICE"))
    assert not _run(worker)
    assert worker.stats().events == 0


def test_state_police_legend_beside_an_ordinary_serial_is_named_but_not_police(
    tmp_path: Path,
) -> None:
    # A dealer's frame or a sticker in the padded crop reads STATE POLICE too.
    (record,) = _run(_legend_worker(tmp_path, "123ABC", LegendReader("STATE POLICE")))
    assert record["plate_class"]["kind"] == "state_police"  # type: ignore[index]
    assert record["plate_class"]["serial_fits"] is False  # type: ignore[index]
    assert record["plate_class"]["police"] is False  # type: ignore[index]


def test_default_legend_reader_is_shared_between_cameras(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[tuple[float, int]] = []

    class Reader:
        def __init__(self, *, min_confidence: float, threads: int) -> None:
            built.append((min_confidence, threads))

        def read(self, image: NDArray[np.uint8]) -> list[TextRead]:
            return [TextRead("PUBLIC", 0.9, Box(0, 0, 1, 1))]

    monkeypatch.setattr(alpr_module, "RapidOcrBackend", Reader)
    monkeypatch.setattr(alpr_module, "_SHARED_READERS", {})
    config = AlprConfig().government
    first = alpr_module.default_legend_backend(config)
    assert alpr_module.default_legend_backend(config) is first
    other = alpr_module.default_legend_backend(config.model_copy(update={"onnx_threads": 1}))
    assert other is not first
    assert built == [(0.5, 2), (0.5, 1)]
    assert first.read(_frame(1))[0].text == "PUBLIC"


def test_government_plates_off_reads_no_legend(tmp_path: Path) -> None:
    reader = LegendReader("PUBLIC")
    (record,) = _run(_legend_worker(tmp_path, "123456", reader, enabled=False))
    assert "plate_class" not in record
    assert not reader.widths


def test_legend_reader_that_fails_to_load_leaves_plates_read(tmp_path: Path) -> None:
    def broken(_config: object) -> LegendReader:
        raise RuntimeError("no model")

    config = AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=1)
    worker = AlprWorker(
        "front",
        config,
        lambda: None,
        PlateEventStore(tmp_path / "alpr", "front"),
        backend_factory=lambda _c: MovingPlateBackend(frames=5, text="123456"),
        legend_factory=broken,  # type: ignore[arg-type]
    )
    (record,) = _run(worker)
    assert "plate_class" not in record


def _frames_at(worker: AlprWorker, times: list[float]) -> list[dict[str, object]]:
    assert worker._load()
    events = []
    for seq, at in enumerate(times, start=1):
        events += worker.process(CapturedFrame(_frame(seq), at, at, seq))
    events += worker.finish()
    return [json.loads((e.directory / "event.json").read_text()) for e in events]


class FragmentBackend(MovingPlateBackend):
    """A too-short read whose text changes every frame, as a fragment's does."""

    def predict(self, frame: NDArray[np.uint8]) -> list[RawPlate]:
        self.text = f"A{self.calls + 1}"
        return super().predict(frame)


def test_short_reads_are_read_at_most_once_per_interval(tmp_path: Path) -> None:
    reader = LegendReader("Louisiana")
    config = AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=1)
    worker = AlprWorker(
        "front",
        config,
        lambda: None,
        PlateEventStore(tmp_path / "alpr", "front"),
        backend_factory=lambda _c: FragmentBackend(frames=5),
        legend_factory=lambda _c: reader,
    )
    # Five new texts 0.2 s apart: read at 0.0 and 0.6 only, though each text is new.
    assert not _frames_at(worker, [1000.0, 1000.2, 1000.4, 1000.6, 1000.8])
    assert len(reader.widths) == 2
    assert worker.stats().rejected == 5


def test_state_police_legend_off_the_plate_names_nothing(tmp_path: Path) -> None:
    reader = LegendReader("STATE POLICE", off_plate=True)
    (record,) = _run(_legend_worker(tmp_path, "LA12345", reader))
    assert "plate_class" not in record
    # A fragment fits the State Police serial, so only the position check stops it.
    short = _legend_worker(tmp_path, "A12", LegendReader("STATE POLICE", off_plate=True))
    assert not _run(short)


class FragmentBesideTroopCarBackend:
    """A large fragment whose text changes every frame beside a smaller, steady ``A12``."""

    def __init__(self, frames: int) -> None:
        self.frames = frames
        self.calls = 0

    def predict(self, frame: NDArray[np.uint8]) -> list[RawPlate]:
        self.calls += 1
        if self.calls > self.frames:
            return []
        x = 100 + self.calls * 40
        return [
            RawPlate(x, 300, x + 300, 350, 0.9, f"B{self.calls}", (0.8, 0.8)),
            RawPlate(x + 450, 400, x + 610, 440, 0.9, "A12", (0.9,) * 3),
        ]


class TallCropReader(LegendReader):
    """Reads STATE POLICE only on the troop car's plate, the taller crop of the two."""

    def read(self, image: NDArray[np.uint8]) -> list[TextRead]:
        lines = super().read(image)
        return lines if image.shape[0] > 100 else []


def test_changing_fragment_does_not_take_every_short_read(tmp_path: Path) -> None:
    reader = TallCropReader("STATE POLICE")
    config = AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=1)
    worker = AlprWorker(
        "front",
        config,
        lambda: None,
        PlateEventStore(tmp_path / "alpr", "front"),
        backend_factory=lambda _c: FragmentBesideTroopCarBackend(frames=8),
        legend_factory=lambda _c: reader,
    )
    # The fragment is larger and new every frame; A12 is steady, so it is read second.
    (record,) = _frames_at(worker, [1000.0 + i * 0.2 for i in range(8)])
    assert record["plate"]["text"] == "A12"  # type: ignore[index]
    assert record["plate_class"]["kind"] == "state_police"  # type: ignore[index]


def test_short_read_interval_ignores_wall_clock_steps(tmp_path: Path) -> None:
    reader = LegendReader("Louisiana")
    config = AlprConfig(max_missed_frames=2, min_hits=2, every_nth_frame=1)
    worker = AlprWorker(
        "front",
        config,
        lambda: None,
        PlateEventStore(tmp_path / "alpr", "front"),
        backend_factory=lambda _c: FragmentBackend(frames=3),
        legend_factory=lambda _c: reader,
    )
    assert worker._load()
    # The wall clock steps back an hour after the first frame; the monotonic clock does not.
    for seq, (wall, mono) in enumerate([(5000.0, 1.0), (1400.0, 1.6), (1400.6, 2.2)], start=1):
        worker.process(CapturedFrame(_frame(seq), wall, mono, seq))
    assert len(reader.widths) == 3
