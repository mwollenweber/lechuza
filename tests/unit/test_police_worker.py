"""Tests for the edge police worker with fake detectors and text readers."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from edge.alerts import AlertDispatcher, Notification, PoliceAlert
from edge.api_client import EventSpool
from edge.capture import CapturedFrame
from edge.config import DetectionConfig, LightsConfig, PoliceConfig, ZonesConfig, load_config
from edge.detect import DetectionWorker
from edge.police import AlertCooldown, PoliceEvent, PoliceEventStore, PoliceWorker
from vision.alpr import Box
from vision.objects import RawObject
from vision.text import TextRead

SUB = (576, 704, 3)
MAIN = (1440, 2560, 3)


def _frame(
    seq: int,
    shape: tuple[int, int, int] = MAIN,
    *,
    blue_roof: bool = False,
    blue_above: bool = False,
    sky_roof: bool = False,
    dash_sign: bool = False,
) -> NDArray[np.uint8]:
    image = np.full(shape, 60, dtype=np.uint8)
    image[0, 0] = (seq % 256, 0, 0)
    if sky_roof:
        # The sky mirrored in the windscreen: as bright, but paler and nearer cyan
        # (OpenCV hue 100, saturation 150) than a lamp.
        image[505:620, 500:1800] = (240, 193, 99)
    if blue_roof:
        # A bright saturated blue strip where the vehicle's roof will be (see CarBackend).
        image[505:535, 500:1800] = (255, 40, 0)  # the box is y 500-800 on the main stream
    if dash_sign:
        # The lit sign of a ride-hail car behind the windscreen: lamp blue, but a dot,
        # about a hundredth of the roof band.
        image[540:560, 1000:1100] = (255, 40, 0)
    if blue_above:
        # The same strip just above the box: inside the reader's padding, not on the vehicle.
        image[475:495, 500:1800] = (255, 40, 0)
    return image


class CarBackend:
    """One car driving across the sub stream for ``frames`` frames, then gone."""

    def __init__(self, frames: int, label: str = "car") -> None:
        self.frames = frames
        self.label = label
        self.calls = 0

    def predict(self, frame: NDArray[np.uint8]) -> list[RawObject]:  # pylint: disable=unused-argument
        self.calls += 1
        if self.calls > self.frames:
            return []
        x = 100 + self.calls * 15
        return [RawObject(self.label, 0.88, x, 200, x + 200, 320)]


class ScriptedReader:
    """Returns the lines scripted for each call, recording the crops it was given.

    Lines are placed in the middle of the crop, on the vehicle, unless
    ``in_padding`` puts them in its top-left corner, outside the vehicle box.
    """

    def __init__(self, lines: list[list[str]], *, in_padding: bool = False) -> None:
        self.lines = lines
        self.in_padding = in_padding
        self.crops: list[tuple[int, int]] = []
        self.model_versions = {"text_reader": "fake-ocr"}

    def read(self, image: NDArray[np.uint8]) -> list[TextRead]:
        self.crops.append(image.shape[:2])
        index = min(len(self.crops) - 1, len(self.lines) - 1)
        height, width = image.shape[:2]
        cx, cy = (5, 5) if self.in_padding else (width // 2, height // 2)
        box = Box(cx - 5, cy - 5, cx + 5, cy + 5)
        return [TextRead(text=t, confidence=0.93, box=box) for t in self.lines[index]]


class ScriptedLooks:
    """Returns the scripted probability for each crop it is asked about."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.crops: list[tuple[int, int]] = []
        self.model_versions = {"appearance_encoder": "fake-clip", "appearance_head": "zero-shot:t"}

    def score(self, image: NDArray[np.uint8]) -> float:
        self.crops.append(image.shape[:2])
        return self.scores[min(len(self.crops) - 1, len(self.scores) - 1)]


def _detector(backend: CarBackend, clock: object) -> DetectionWorker:
    detector = DetectionWorker(
        "front",
        DetectionConfig(every_nth_frame=1),
        ZonesConfig(),
        lambda: None,
        backend_factory=lambda _c: backend,
        clock=clock,  # type: ignore[arg-type]
    )
    assert detector._load()  # pylint: disable=protected-access
    return detector


class Recorder:
    """An alert channel that keeps what it was given."""

    name = "recorder"

    def __init__(self) -> None:
        self.sent: list[Notification] = []

    def send(self, alert: Notification) -> None:
        self.sent.append(alert)


def _worker(
    tmp_path: Path,
    reader: ScriptedReader,
    detector: DetectionWorker | None,
    clock: object,
    alerts: AlertDispatcher | None = None,
    cooldown: AlertCooldown | None = None,
    looks: ScriptedLooks | None = None,
    **cfg: object,
) -> tuple[PoliceWorker, EventSpool]:
    spool = EventSpool(tmp_path / "police")
    worker = PoliceWorker(
        "front",
        PoliceConfig(every_nth_frame=1, max_missed_frames=2, min_hits=2, **cfg),  # type: ignore[arg-type]
        ZonesConfig(),
        lambda: None,
        vehicles=detector,
        store=PoliceEventStore(tmp_path / "police", "front", retention_days=7),
        spool=spool,
        alerts=alerts,
        camera_name="Front gate",
        location="Eleonore St at Camp St",
        event_url="https://lechuza.test/",
        cooldown=cooldown,
        backend_factory=lambda _c: reader,
        appearance_factory=lambda _c: looks,
        clock=clock,  # type: ignore[arg-type]
    )
    assert worker._load()  # pylint: disable=protected-access
    return worker, spool


def _delivered(dispatcher: AlertDispatcher, recorder: Recorder, count: int) -> list[PoliceAlert]:
    """Run the dispatcher until ``count`` alerts reached the channel and stop it."""
    dispatcher.start()
    deadline = time.monotonic() + 5
    while dispatcher.stats().delivered < count and time.monotonic() < deadline:
        time.sleep(0.01)
    dispatcher.stop()
    assert all(isinstance(a, PoliceAlert) for a in recorder.sent)
    return [a for a in recorder.sent if isinstance(a, PoliceAlert)]


def _drive(
    worker: PoliceWorker, detector: DetectionWorker, now: list[float], frames: int = 8, **kw: object
):  # type: ignore[no-untyped-def]
    events = []
    for seq in range(1, frames + 1):
        detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
        events += worker.process(CapturedFrame(_frame(seq, **kw), 1000.0 + seq, now[0], seq))  # type: ignore[arg-type]
        now[0] += 0.2
    return events + worker.finish()


def test_lettering_on_a_vehicle_writes_one_police_event(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    now = [100.0]
    detector = _detector(CarBackend(frames=4), lambda: now[0])
    reader = ScriptedReader([["4WD"], ["NOPD", "1234"], ["N0PD"], []])
    worker, spool = _worker(tmp_path, reader, detector, lambda: now[0])
    with caplog.at_level(logging.INFO):
        events = _drive(worker, detector, now)
    assert len(events) == 1
    # The crop handed to the reader is the vehicle box scaled to the main stream, padded, then
    # shrunk to max_crop_width.
    assert reader.crops[0][1] == 640
    record = json.loads((events[0].directory / "event.json").read_text())
    assert record["kind"] == "vehicle"
    assert record["police"]["police"] is True
    assert record["police"]["reason"] == "markings"
    assert record["police"]["markings"] == ["NOPD"]
    assert record["police"]["score"] == 0.93
    assert record["police"]["lights"]["lit"] is False
    assert record["police"]["vehicle"]["label"] == "car"
    assert record["police"]["vehicle"]["box"]["x1"] > 100 * 2560 / 704  # main-stream coordinates
    assert {r["text"] for r in record["police"]["reads"]} == {"4WD", "NOPD", "1234", "N0PD"}
    assert record["model_versions"]["text_reader"] == "fake-ocr"
    assert record["model_versions"]["object_detector"] == "rf-detr-nano-384-coco"
    assert record["thresholds"]["min_text_confidence"] == 0.5
    # The four frames are a second apart, so each is a picture of its own: the best
    # as vehicle.jpg and the other three beside it.
    pictures = [p["file"] for p in record["pictures"]]
    assert pictures == ["vehicle.jpg", "vehicle-2.jpg", "vehicle-3.jpg", "vehicle-4.jpg"]
    assert record["pictures"][0]["frame_seq"] == record["frame_seq"]
    assert len({p["frame_seq"] for p in record["pictures"]}) == 4
    assert record["files"] == {
        n: n for n in ("vehicle.jpg", "frame.jpg", "annotated.jpg", *pictures)
    }
    for name in record["files"]:
        assert (events[0].directory / name).stat().st_size > 0
    assert spool.pending() == 1
    stats = worker.stats()
    assert stats.events == 1
    assert stats.crops_read == 4
    assert stats.markings == 2
    assert stats.reads == 4
    assert worker.last_police_at is not None
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("POLICE VEHICLE: NOPD" in r.getMessage() for r in warnings)


def test_flashing_blue_lights_alone_are_enough_but_a_plain_car_leaves_nothing(
    tmp_path: Path,
) -> None:
    now = [100.0]
    detector = _detector(CarBackend(frames=6, label="truck"), lambda: now[0])
    reader = ScriptedReader([[]])
    worker, spool = _worker(tmp_path, reader, detector, lambda: now[0])
    events = []
    for seq in range(1, 10):
        detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
        lit = seq % 2 == 1  # a strobe: on, off, on, off
        events += worker.process(
            CapturedFrame(_frame(seq, blue_roof=lit), 1000.0 + seq, now[0], seq)
        )
        now[0] += 0.2
    events += worker.finish()
    assert len(events) == 1
    police = events[0].record["police"]
    assert police["reason"] == "lights"
    assert police["markings"] == []
    assert police["lights"]["flashing"] is True
    assert police["lights"]["blue_peak"] > 0.004
    assert police["vehicle"]["label"] == "truck"
    assert spool.pending() == 1
    limits = events[0].record["thresholds"]
    assert limits["lights_min_saturation"] == 150.0
    assert (limits["lights_min_blue_hue"], limits["lights_max_blue_hue"]) == (108.0, 122.0)
    assert limits["lights_min_value"] == 200.0

    # Steady blue on the roof (paint) and no lettering: no event.
    detector2 = _detector(CarBackend(frames=6), lambda: now[0])
    worker2, spool2 = _worker(tmp_path / "second", ScriptedReader([[]]), detector2, lambda: now[0])
    assert not _drive(worker2, detector2, now, frames=9, blue_roof=True)
    assert spool2.pending() == 0
    assert worker2.stats().events == 0
    assert worker2.stats().frames_analysed == 9


def test_lettering_beside_the_vehicle_is_not_its_lettering(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(CarBackend(frames=4), lambda: now[0])
    # A sign or a parked unit in the crop's padding reads NOPD in every frame.
    reader = ScriptedReader([["NOPD"]], in_padding=True)
    worker, spool = _worker(tmp_path, reader, detector, lambda: now[0])
    assert not _drive(worker, detector, now)
    assert reader.crops  # the crops were read; the lines fell outside the vehicle
    assert worker.stats().markings == 0
    assert spool.pending() == 0


def test_a_marking_read_in_one_frame_only_does_not_decide(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(CarBackend(frames=4), lambda: now[0])
    reader = ScriptedReader([["4WD"], ["NOPD"], ["4WD"], []])
    worker, _ = _worker(tmp_path, reader, detector, lambda: now[0])
    assert not _drive(worker, detector, now)
    assert worker.stats().markings == 1

    now = [100.0]
    detector = _detector(CarBackend(frames=4), lambda: now[0])
    reader = ScriptedReader([["4WD"], ["NOPD"], ["4WD"], []])
    one, _ = _worker(tmp_path / "one", reader, detector, lambda: now[0], min_marking_frames=1)
    events = _drive(one, detector, now)
    assert len(events) == 1
    assert events[0].record["thresholds"]["min_marking_frames"] == 1.0


def test_long_lines_are_cut_before_the_event_is_written(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(CarBackend(frames=4), lambda: now[0])
    long_line = "NOPD " + "X" * 100
    reader = ScriptedReader([[long_line], ["NOPD"], ["NOPD"], []])
    worker, _ = _worker(tmp_path, reader, detector, lambda: now[0])
    events = _drive(worker, detector, now)
    assert len(events) == 1
    texts = [r["text"] for r in events[0].record["police"]["reads"]]
    assert long_line[:64] in texts
    assert max(len(t) for t in texts) == 64


def test_a_look_alike_with_no_lettering_or_lights_is_not_police(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    now = [100.0]
    detector = _detector(CarBackend(frames=4, label="truck"), lambda: now[0])
    looks = ScriptedLooks([0.97, 0.2, 0.95, 0.96])  # a median of 0.955, over the threshold
    worker, spool = _worker(
        tmp_path,
        ScriptedReader([[]]),
        detector,
        lambda: now[0],
        looks=looks,
        appearance={"enabled": True, "threshold": 0.9, "min_samples": 2},
    )
    with caplog.at_level(logging.DEBUG):
        events = _drive(worker, detector, now)
    # Looks alone never make a police vehicle: nothing written, sent or counted.
    assert not events
    assert spool.pending() == 0
    assert worker.stats().events == 0
    assert worker.stats().appearance_scored == 4
    assert looks.crops[0][1] > 640  # the scorer gets the full crop; it resizes itself
    assert not any("POLICE VEHICLE" in r.getMessage() for r in caplog.records)
    left = [r for r in caplog.records if r.getMessage() == "vehicle left frame, not police"]
    assert left[0].appearance == {"score": 0.955, "peak": 0.97, "samples": 4, "matched": True}


def test_lettering_on_a_look_alike_decides_with_the_looks_as_evidence(
    tmp_path: Path,
) -> None:
    now = [100.0]
    detector = _detector(CarBackend(frames=4), lambda: now[0])
    worker, spool = _worker(
        tmp_path,
        ScriptedReader([["NOPD"]]),
        detector,
        lambda: now[0],
        looks=ScriptedLooks([0.97, 0.2, 0.95, 0.96]),
        appearance={"enabled": True, "threshold": 0.9, "min_samples": 2},
    )
    lettered = _drive(worker, detector, now)
    assert len(lettered) == 1
    police = lettered[0].record["police"]
    assert police["reason"] == "markings"
    assert police["appearance"] == {"score": 0.955, "peak": 0.97, "samples": 4, "matched": True}
    assert lettered[0].record["model_versions"]["appearance_encoder"] == "fake-clip"
    assert lettered[0].record["model_versions"]["appearance_head"] == "zero-shot:t"
    assert lettered[0].record["thresholds"]["appearance_threshold"] == 0.9
    assert lettered[0].record["thresholds"]["appearance_min_samples"] == 2.0
    assert lettered[0].record["thresholds"]["lights_flash_window"] == 12.0
    assert lettered[0].record["thresholds"]["lights_min_bar_fraction"] == 0.2
    assert lettered[0].record["thresholds"]["lights_min_red_fraction"] == 0.05
    assert spool.pending() == 1


def test_appearance_off_scores_nothing_and_records_null(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(CarBackend(frames=4), lambda: now[0])
    worker, _ = _worker(tmp_path, ScriptedReader([["NOPD"]]), detector, lambda: now[0])
    events = _drive(worker, detector, now)
    assert events[0].record["police"]["appearance"] is None
    assert "appearance_threshold" not in events[0].record["thresholds"]
    assert "appearance_encoder" not in events[0].record["model_versions"]
    assert worker.stats().appearance_scored == 0


def test_a_missing_encoder_fails_the_worker_loudly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def no_encoder(_config: PoliceConfig) -> ScriptedLooks:
        msg = "models/x.onnx is missing; run `edge fetch-models`"
        raise FileNotFoundError(msg)

    worker = PoliceWorker(
        "front",
        PoliceConfig(appearance={"enabled": True}),  # type: ignore[arg-type]
        ZonesConfig(),
        lambda: None,
        vehicles=None,
        store=PoliceEventStore(tmp_path / "police", "front"),
        backend_factory=lambda _c: ScriptedReader([[]]),
        appearance_factory=no_encoder,
    )
    with caplog.at_level(logging.ERROR):
        assert not worker._load()  # pylint: disable=protected-access
    assert worker.stats().failed
    assert not worker.stats().ready
    assert any("edge fetch-models" in r.getMessage() for r in caplog.records)


def test_a_ride_hail_sign_going_on_and_off_is_not_a_police_vehicle(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # What the sightings labeled "not police" in December 2026 had: an Uber or Lyft
    # sign on the dashboard, flickering on camera and walked in front of.
    def flicker(worker: PoliceWorker, detector: DetectionWorker) -> list[PoliceEvent]:
        events = []
        for seq in range(1, 10):
            detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
            image = _frame(seq, dash_sign=seq % 2 == 1)
            events += worker.process(CapturedFrame(image, 1000.0 + seq, now[0], seq))
            now[0] += 0.2
        return events + worker.finish()

    def turned_away() -> list[logging.LogRecord]:
        return [r for r in caplog.records if "a beacon, not lights" in r.getMessage()]

    now = [100.0]
    detector = _detector(CarBackend(frames=6), lambda: now[0])
    with caplog.at_level(logging.INFO, logger="edge.police"):
        worker, spool = _worker(tmp_path, ScriptedReader([[]]), detector, lambda: now[0])
        assert not flicker(worker, detector)
    assert spool.pending() == 0
    assert worker.stats().events == 0
    # No event, but a log line with the figures, so a unit with one small lamp and no
    # lettering read can be found.
    (line,) = turned_away()
    assert line.levelno == logging.INFO
    assert line.lights["flashing"] is True  # type: ignore[attr-defined]
    assert line.lights["beacon"] is True  # type: ignore[attr-defined]
    assert 0.004 < line.lights["blue_peak"] < 0.2  # type: ignore[attr-defined]

    # With the limit off, as before 2026-12-14, the same pass was a police vehicle.
    caplog.clear()
    detector2 = _detector(CarBackend(frames=6), lambda: now[0])
    with caplog.at_level(logging.INFO, logger="edge.police"):
        worker2, _ = _worker(
            tmp_path / "any",
            ScriptedReader([[]]),
            detector2,
            lambda: now[0],
            lights=LightsConfig(min_bar_fraction=0),
        )
        events = flicker(worker2, detector2)
    assert [e.record["police"]["reason"] for e in events] == ["lights"]
    assert events[0].record["police"]["lights"]["beacon"] is False
    assert not turned_away()


def test_sky_flickering_in_a_windscreen_is_not_flashing_blue(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # What the vehicles wrongly called police on 2026-12-07 had: the sky mirrored in
    # glass and paint, coming and going as the car or the leaves over it moved.
    def flicker(worker: PoliceWorker, detector: DetectionWorker) -> list[PoliceEvent]:
        events = []
        for seq in range(1, 10):
            detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
            image = _frame(seq, sky_roof=seq % 2 == 1)
            events += worker.process(CapturedFrame(image, 1000.0 + seq, now[0], seq))
            now[0] += 0.2
        return events + worker.finish()

    def turned_away() -> list[logging.LogRecord]:
        return [r for r in caplog.records if "outside a lamp's colour" in r.getMessage()]

    now = [100.0]
    detector = _detector(CarBackend(frames=6), lambda: now[0])
    with caplog.at_level(logging.INFO, logger="edge.police"):
        worker, spool = _worker(tmp_path, ScriptedReader([[]]), detector, lambda: now[0])
        assert not flicker(worker, detector)
    assert spool.pending() == 0
    assert worker.stats().events == 0
    # No event, but a log line says the colour limits are what turned it away, so a
    # light bar the camera rendered as cyan can be found the same way.
    (line,) = turned_away()
    assert line.levelno == logging.INFO
    assert line.lights["any_blue_flashing"] is True  # type: ignore[attr-defined]
    assert line.lights["flashing"] is False  # type: ignore[attr-defined]
    assert line.lights["blue_peak"] == 0.0  # type: ignore[attr-defined]
    assert line.lights["any_blue_peak"] > 0.004  # type: ignore[attr-defined]

    # With the colour limits this replaced, the same pass was a police vehicle.
    caplog.clear()
    loose = LightsConfig(min_blue_hue=95, min_saturation=110)
    detector2 = _detector(CarBackend(frames=6), lambda: now[0])
    with caplog.at_level(logging.INFO, logger="edge.police"):
        worker2, _ = _worker(
            tmp_path / "loose", ScriptedReader([[]]), detector2, lambda: now[0], lights=loose
        )
        events = flicker(worker2, detector2)
    assert [e.record["police"]["reason"] for e in events] == ["lights"]
    assert events[0].record["police"]["lights"]["any_blue_flashing"] is True
    assert not turned_away()


def test_a_site_file_with_looser_colour_limits_is_told_so_at_start(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # A site file copied from edge.example.yaml before 2026-12-07 sets
    # min_saturation: 110, and the file wins over the new default.
    def warned(name: str, **limits: int) -> list[object]:
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="edge.police"):
            _worker(
                tmp_path / name, ScriptedReader([[]]), None, time.monotonic, **limits_as(limits)
            )
        return [
            r.limits  # type: ignore[attr-defined]
            for r in caplog.records
            if r.levelno == logging.WARNING and "looser than a lamp's blue" in r.getMessage()
        ]

    def limits_as(limits: dict[str, int]) -> dict[str, object]:
        return {"lights": LightsConfig(**limits)} if limits else {}

    assert not warned("defaults")
    assert warned("pinned", min_saturation=110) == [
        {"min_saturation": {"set": 110, "default": 150}}
    ]
    assert warned("old", min_saturation=110, min_blue_hue=95) == [
        {
            "min_saturation": {"set": 110, "default": 150},
            "min_blue_hue": {"set": 95, "default": 108},
        }
    ]
    # Stricter than a lamp's is the site's choice.
    assert not warned("strict", min_saturation=200, min_blue_hue=112, max_blue_hue=120)
    # The example file's limit before 2026-12-14 takes in the violet of a Lyft sign.
    assert warned("violet", max_blue_hue=135) == [{"max_blue_hue": {"set": 135, "default": 122}}]


def _strobe(
    worker: PoliceWorker, detector: DetectionWorker, now: list[float], **kw: bool
) -> list[object]:
    events = []
    for seq in range(1, 10):
        detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
        lit = seq % 2 == 1
        image = _frame(seq, **{k: v and lit for k, v in kw.items()})
        events += worker.process(CapturedFrame(image, 1000.0 + seq, now[0], seq))
        now[0] += 0.2
    return events + worker.finish()


def test_flashing_blue_on_a_vehicle_that_reads_uber_or_lyft_is_not_police(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    now = [100.0]
    for name in ("Uber", "LYFT"):
        # A strip of lamp blue as large as a light bar's, going on and off, and the
        # service's name read on the vehicle in two frames, as lettering must be.
        detector = _detector(CarBackend(frames=6), lambda: now[0])
        reader = ScriptedReader([[name], [name], []])
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="edge.police"):
            worker, spool = _worker(tmp_path / name, reader, detector, lambda: now[0])
            assert not _strobe(worker, detector, now, blue_roof=True)
        assert spool.pending() == 0
        (line,) = [r for r in caplog.records if "names a ride-hail service" in r.getMessage()]
        assert {s["marking"] for s in line.signs} == {name.upper()}  # type: ignore[attr-defined]
        assert line.sign_frames == 2  # type: ignore[attr-defined]
        assert line.lights["flashing"] is True  # type: ignore[attr-defined]
        assert line.lights["beacon"] is False  # type: ignore[attr-defined]

    # The same pass with nothing read, with the name read in one frame only (a misread,
    # or a ride-hail car passing in front of a unit), or with the list emptied, is a
    # police vehicle.
    detector = _detector(CarBackend(frames=6), lambda: now[0])
    worker, _ = _worker(tmp_path / "bare", ScriptedReader([[]]), detector, lambda: now[0])
    assert len(_strobe(worker, detector, now, blue_roof=True)) == 1
    detector = _detector(CarBackend(frames=6), lambda: now[0])
    worker, _ = _worker(tmp_path / "once", ScriptedReader([["Uber"], []]), detector, lambda: now[0])
    (once,) = _strobe(worker, detector, now, blue_roof=True)
    assert once.record["police"]["reason"] == "lights"  # type: ignore[attr-defined]
    detector = _detector(CarBackend(frames=6), lambda: now[0])
    worker, _ = _worker(
        tmp_path / "off",
        ScriptedReader([["Uber"], ["Uber"], []]),
        detector,
        lambda: now[0],
        lights=LightsConfig(unless=[]),
    )
    assert len(_strobe(worker, detector, now, blue_roof=True)) == 1


def test_blue_above_the_box_or_on_a_small_vehicle_is_not_a_strobe(tmp_path: Path) -> None:
    now = [100.0]
    # Blue that comes and goes in the padding above the vehicle: sky, not its roof.
    detector = _detector(CarBackend(frames=6), lambda: now[0])
    worker, spool = _worker(tmp_path, ScriptedReader([[]]), detector, lambda: now[0])
    assert not _strobe(worker, detector, now, blue_above=True)
    assert spool.pending() == 0

    # A real strobe on a vehicle too small to read gives no light samples at all.
    detector2 = _detector(CarBackend(frames=6), lambda: now[0])
    worker2, spool2 = _worker(
        tmp_path / "small", ScriptedReader([[]]), detector2, lambda: now[0], min_vehicle_px=2000
    )
    assert not _strobe(worker2, detector2, now, blue_roof=True)
    assert spool2.pending() == 0


def test_blue_above_the_vehicle_is_not_its_lights(tmp_path: Path) -> None:
    """The reader's padding above the roof is sky or street: a strobe there is not the car's."""
    now = [100.0]
    detector = _detector(CarBackend(frames=6), lambda: now[0])
    worker, spool = _worker(tmp_path, ScriptedReader([[]]), detector, lambda: now[0])
    events = []
    for seq in range(1, 10):
        detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
        events += worker.process(
            CapturedFrame(_frame(seq, blue_above=seq % 2 == 1), 1000.0 + seq, now[0], seq)
        )
        now[0] += 0.2
    events += worker.finish()
    assert not events
    assert spool.pending() == 0


def _assert_alert_describes(alert: PoliceAlert, event: PoliceEvent) -> None:
    """``alert`` carries the camera, the evidence, the link and the crop of ``event``."""
    assert alert.event_id == event.event_id
    assert alert.camera_id == "front"
    assert alert.camera_name == "Front gate"
    assert alert.location == "Eleonore St at Camp St"
    assert alert.markings == ("NOPD",)
    assert alert.reason == "markings"
    assert alert.score == 0.93
    assert alert.label == "car"
    assert alert.seen_at == event.record["started_at"]
    assert alert.url == f"https://lechuza.test/event/{event.event_id}"
    assert alert.vehicle_image == event.directory / "vehicle.jpg"
    assert alert.vehicle_image is not None
    assert alert.vehicle_image.is_file()


def test_police_alert_is_sent_once_per_cooldown_and_what_it_held_follows(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    now = [100.0]
    recorder = Recorder()
    dispatcher = AlertDispatcher([recorder])
    reader = ScriptedReader([["NOPD"]])
    worker, _ = _worker(
        tmp_path, reader, None, lambda: now[0], dispatcher, alert=True, alert_cooldown_s=600
    )

    def one_pass() -> None:
        detector = _detector(CarBackend(frames=4), lambda: now[0])
        worker._vehicles = detector  # pylint: disable=protected-access
        passes.extend(_drive(worker, detector, now))

    passes: list[PoliceEvent] = []
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            # Three passes of a marked unit inside ten minutes: one alert, two held back.
            one_pass()
            now[0] += 60
        assert len(passes) == 3
        assert worker.stats().alerts == 1
        # The second pass was held, then dropped for the third: only it is lost for good.
        assert worker.stats().alerts_suppressed == 1
        assert not worker.send_held()  # the cooldown is still running
        # The cooldown ends: the newest held event goes out at the next frame, with the count of
        # the other one, and starts a new cooldown that holds the pass seen then.
        now[0] += 600
        one_pass()
        assert worker.stats().alerts == 2
        assert worker.stats().alerts_suppressed == 1
        # Nothing new arrives; the held pass is sent once that cooldown ends too.
        assert not worker.send_held()
        now[0] += 600
        assert worker.send_held()
        assert not worker.send_held()  # sent once
    assert worker.stats().events == 4
    assert worker.stats().alerts == 3
    # Every event is either sent or counted as dropped, never both.
    assert worker.stats().alerts + worker.stats().alerts_suppressed == worker.stats().events
    first, second, third = _delivered(dispatcher, recorder, 3)
    _assert_alert_describes(first, passes[0])
    assert first.suppressed == 0
    assert not first.delayed
    assert second.event_id == passes[2].event_id
    assert second.suppressed == 1
    assert second.delayed
    assert second.seen_at == passes[2].record["started_at"]
    assert "1 more police vehicle event since the last alert" in second.details()
    assert "Held by the alert cooldown and sent when it ended" in second.details()
    assert third.event_id == passes[3].event_id
    assert third.suppressed == 0
    assert third.delayed
    held = [r for r in caplog.records if r.getMessage() == "police alert held back by the cooldown"]
    assert [r.held for r in held] == [1, 2, 1]  # type: ignore[attr-defined]
    queued = [r for r in caplog.records if r.getMessage() == "police alert queued"]
    assert [r.delayed for r in queued] == [False, True, True]  # type: ignore[attr-defined]
    assert [r.channels for r in queued] == [["recorder"]] * 3  # type: ignore[attr-defined]


def test_a_newer_event_after_the_cooldown_carries_the_held_count(tmp_path: Path) -> None:
    """An event that ends the cooldown before any frame has sent the held one supersedes it."""
    now = [100.0]
    recorder = Recorder()
    dispatcher = AlertDispatcher([recorder])
    worker, _ = _worker(
        tmp_path, ScriptedReader([["NOPD"]]), None, lambda: now[0], dispatcher, alert=True
    )

    def new_car() -> DetectionWorker:
        detector = _detector(CarBackend(frames=4), lambda: now[0])
        worker._vehicles = detector  # pylint: disable=protected-access
        return detector

    first = _drive(worker, new_car(), now)
    held = _drive(worker, new_car(), now)  # inside the cooldown
    detector = new_car()
    for seq in range(1, 5):  # the car is still in view when the frames stop
        detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
        assert not worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, now[0], seq))
        now[0] += 0.2
    now[0] += 600
    last = worker.finish()  # the track ends after the cooldown, with no frame in between
    assert len(first) == len(held) == len(last) == 1
    alerts = _delivered(dispatcher, recorder, 2)
    assert [a.event_id for a in alerts] == [first[0].event_id, last[0].event_id]
    assert alerts[1].suppressed == 1  # the held pass, superseded and counted
    assert not alerts[1].delayed
    assert not worker.send_held(force=True)  # nothing is left held


def test_police_alerts_are_off_by_default_and_every_event_alerts_without_a_cooldown(
    tmp_path: Path,
) -> None:
    now = [100.0]
    recorder = Recorder()
    dispatcher = AlertDispatcher([recorder])
    detector = _detector(CarBackend(frames=4), lambda: now[0])
    worker, _ = _worker(tmp_path, ScriptedReader([["NOPD"]]), detector, lambda: now[0], dispatcher)
    assert len(_drive(worker, detector, now)) == 1
    assert worker.stats().alerts == 0
    assert dispatcher.stats().queued == 0  # the event is stored and logged, not sent

    eager, _ = _worker(
        tmp_path / "eager",
        ScriptedReader([[]]),
        None,
        lambda: now[0],
        dispatcher,
        alert=True,
        alert_cooldown_s=0,
    )
    for _ in range(2):
        detector = _detector(CarBackend(frames=6, label="truck"), lambda: now[0])
        eager._vehicles = detector  # pylint: disable=protected-access
        for seq in range(1, 10):
            detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
            eager.process(
                CapturedFrame(_frame(seq, blue_roof=seq % 2 == 1), 1000.0 + seq, now[0], seq)
            )
            now[0] += 0.2
        eager.finish()
    assert eager.stats().events == 2
    assert eager.stats().alerts == 2
    alerts = _delivered(dispatcher, recorder, 2)
    assert [a.suppressed for a in alerts] == [0, 0]
    assert alerts[0].markings == ()
    assert alerts[0].reason == "lights"
    assert alerts[0].label == "truck"
    assert "flashing blue lights" in alerts[0].summary()


def test_small_vehicles_are_not_read_and_no_vehicles_means_no_reads(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(CarBackend(frames=4), lambda: now[0])
    reader = ScriptedReader([["NOPD"]])
    worker, _ = _worker(tmp_path, reader, detector, lambda: now[0], min_vehicle_px=2000)
    assert not _drive(worker, detector, now)
    assert not reader.crops  # too small on the analysed stream to read
    assert worker.stats().crops_read == 0

    alone, _ = _worker(tmp_path / "alone", ScriptedReader([["NOPD"]]), None, lambda: now[0])
    assert not alone.process(CapturedFrame(_frame(1), 1.0, 1.0, 1))
    assert alone.stats().frames_analysed == 1


def test_backend_failure_is_reported(tmp_path: Path) -> None:
    def broken(_config: PoliceConfig) -> ScriptedReader:
        msg = "no OCR"
        raise RuntimeError(msg)

    worker = PoliceWorker(
        "front",
        PoliceConfig(),
        ZonesConfig(),
        lambda: None,
        vehicles=None,
        store=PoliceEventStore(tmp_path / "police", "front"),
        backend_factory=broken,
    )
    worker.start()
    worker.join(5)
    assert worker.stats().failed
    assert not worker.stats().ready


def test_police_config_defaults_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "edge.yaml"
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    analytics: {police: true}\n"
    )
    config = load_config(path).cameras[0]
    assert config.analytics.police
    assert config.police.markings == [
        "NOPD",
        "POLICE",
        "SHERIFF",
        "OPSO",
        "LSP",
        "STATE POLICE",
        "STATE TROOPER",
    ]
    assert config.police.stream == "main"
    assert config.police.lights.min_samples == 4
    assert config.police.lights.min_swings == 3
    assert config.police.min_marking_frames == 2
    assert not config.police.appearance.enabled
    assert config.police.appearance.model == "tinyclip-vit-39m-16"
    assert config.police.appearance.model_path() == Path("models/tinyclip-vit-39m-16-image.onnx")
    assert config.police.appearance.threshold == 0.9
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    analytics: {police: true}\n"
        "    police: {appearance: {enabled: true, model: clip-huge, models_dir: /m}}\n"
    )
    with pytest.raises(ValueError, match=r"appearance\.model must be one of"):
        load_config(path)
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    analytics: {police: true}\n"
        "    police: {appearance: {enabled: true, models_dir: /m, head: /h.npz}}\n"
    )
    looks = load_config(path).cameras[0].police.appearance
    assert looks.model_path() == Path("/m/tinyclip-vit-39m-16-image.onnx")
    assert looks.head == Path("/h.npz")

    assert config.police.alert is False
    assert config.police.alert_cooldown_s == 600
    path.write_text(
        "api: {url: 'http://127.0.0.1:8001', public_url: 'https://lechuza.test/'}\n"
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    analytics: {police: true}\n"
        "    police: {alert: true, alert_cooldown_s: 0}\n"
    )
    linked = load_config(path)
    assert linked.cameras[0].police.alert is True
    assert linked.cameras[0].police.alert_cooldown_s == 0
    assert linked.api is not None
    assert linked.api.event_url == "https://lechuza.test"
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    police: {alert_cooldown_s: -1}\n"
    )
    with pytest.raises(ValueError, match="alert_cooldown_s"):
        load_config(path)
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    analytics: {police: true}\n"
        "    police: {markings: [' nopd ', 'NOPD', '']}\n"
    )
    assert load_config(path).cameras[0].police.markings == ["nopd"]
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    analytics: {police: true}\n"
        "    police: {markings: ['']}\n"
    )
    with pytest.raises(ValueError, match="at least one word"):
        load_config(path)
    words = ", ".join(f"W{i}" for i in range(17))
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    analytics: {police: true}\n"
        f"    police: {{markings: [{words}]}}\n"
    )
    with pytest.raises(ValueError, match="at most 16 words"):
        load_config(path)
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n"
        "    analytics: {face: false, police: true}\n    detection: {enabled: false}\n"
    )
    with pytest.raises(ValueError, match=r"police analytics need detection\.enabled"):
        load_config(path)
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    main_stream: on_demand\n"
        "    analytics: {face: false, police: true}\n"
    )
    with pytest.raises(ValueError, match=r"police\.stream"):
        load_config(path)
    path.write_text("cameras:\n  - id: c\n    adapter: dahua\n    host: h\n")
    assert load_config(path).cameras[0].analytics.police  # on by default since 2026-12-07


def test_default_police_turns_itself_off_where_the_camera_cannot_run_it(tmp_path: Path) -> None:
    """Only an explicit ``police: true`` is refused; the default never stops the edge."""
    path = tmp_path / "edge.yaml"
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    analytics: {police: false}\n"
    )
    assert not load_config(path).cameras[0].analytics.police
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n"
        "    analytics: {face: false}\n    detection: {enabled: false}\n"
    )
    assert not load_config(path).cameras[0].analytics.police
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    main_stream: on_demand\n"
        "    analytics: {face: false}\n"
    )
    assert not load_config(path).cameras[0].analytics.police
    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    main_stream: on_demand\n"
        "    analytics: {face: false}\n    police: {stream: sub}\n"
    )
    assert load_config(path).cameras[0].analytics.police  # the sub stream is always open


def test_the_cooldown_outlives_the_worker_it_was_handed_to(tmp_path: Path) -> None:
    """A camera rebuilt with the agent's cooldown does not page again for the same unit."""
    now = [100.0]
    recorder = Recorder()
    dispatcher = AlertDispatcher([recorder])
    cooldown = AlertCooldown()
    workers = []
    for name in ("before", "after"):
        detector = _detector(CarBackend(frames=4), lambda: now[0])
        worker, _ = _worker(
            tmp_path / name,
            ScriptedReader([["NOPD"]]),
            detector,
            lambda: now[0],
            dispatcher,
            cooldown,
            alert=True,
        )
        assert len(_drive(worker, detector, now)) == 1
        workers.append(worker)
    before, after = workers[0], workers[1]
    assert before.stats().alerts == 1
    assert after.stats().alerts == 0  # held: the first worker's alert started the cooldown
    assert cooldown.held_count == 1
    assert after.send_held(force=True)  # what a stopping worker does
    alerts = _delivered(dispatcher, recorder, 2)
    assert [a.delayed for a in alerts] == [False, True]
