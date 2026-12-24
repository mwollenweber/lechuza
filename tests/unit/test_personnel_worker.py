"""Tests for the edge police personnel worker, and the face events that carry its verdict."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from edge.alerts import AlertDispatcher, Notification, PoliceAlert
from edge.api_client import EventSpool
from edge.capture import CapturedFrame
from edge.config import (
    DEFAULT_NEGATIONS,
    DEFAULT_NEGATIONS_BEFORE,
    DEFAULT_PERSON_MARKINGS,
    DEFAULT_PERSON_PAIRED,
    DetectionConfig,
    FaceConfig,
    PersonnelConfig,
    PoliceConfig,
    ZonesConfig,
    load_config,
)
from edge.detect import DetectionWorker
from edge.faces import MAX_HELD, FaceEventStore, FaceWorker
from edge.models import needed_models
from edge.personnel import (
    LINK_MEMORY_S,
    PersonnelEvent,
    PersonnelEventStore,
    PersonnelWorker,
)
from vision.alpr import Box
from vision.faces import RawFace
from vision.objects import RawObject
from vision.personnel import LOOKS, FaceLink, person_markings
from vision.text import TextRead

SUB = (576, 704, 3)
MAIN = (1440, 2560, 3)


def _frame(seq: int, shape: tuple[int, int, int] = MAIN) -> NDArray[np.uint8]:
    image = np.full(shape, 60, dtype=np.uint8)
    image[0, 0] = (seq % 256, 0, 0)
    return image


class PersonBackend:
    """One person walking across the sub stream for ``frames`` frames, then gone."""

    def __init__(self, frames: int, width: int = 80) -> None:
        self.frames = frames
        self.width = width
        self.calls = 0

    def predict(self, frame: NDArray[np.uint8]) -> list[RawObject]:  # pylint: disable=unused-argument
        self.calls += 1
        if self.calls > self.frames:
            return []
        x = 100 + self.calls * 10
        return [RawObject("person", 0.9, x, 150, x + self.width, 400)]


class ScriptedReader:
    """Returns the lines scripted for each call, in the middle of the crop or in its corner."""

    def __init__(self, lines: list[list[str]], *, in_padding: bool = False) -> None:
        self.lines = lines
        self.in_padding = in_padding
        self.crops: list[tuple[int, int]] = []
        self.model_versions = {"text_reader": "fake-ocr"}

    def read(self, image: NDArray[np.uint8]) -> list[TextRead]:
        self.crops.append(image.shape[:2])
        index = min(len(self.crops) - 1, len(self.lines) - 1)
        height, width = image.shape[:2]
        cx, cy = (2, 2) if self.in_padding else (width // 2, height // 2)
        box = Box(max(0, cx - 2), max(0, cy - 2), cx + 2, cy + 2)
        return [TextRead(text=t, confidence=0.91, box=box) for t in self.lines[index]]


class ScriptedLooks:
    """Returns the same probability per look for every crop it is asked about."""

    def __init__(self, **scores: float) -> None:
        self.scores = {look: scores.get(look, 0.0) for look in LOOKS}
        self.crops: list[tuple[int, int]] = []
        self.model_versions = {"looks_head_uniform": "zero-shot:t"}

    def score(self, image: NDArray[np.uint8]) -> dict[str, float]:
        self.crops.append(image.shape[:2])
        return dict(self.scores)


def _detector(backend: PersonBackend, clock: object) -> DetectionWorker:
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


def _worker(
    tmp_path: Path,
    reader: ScriptedReader,
    detector: DetectionWorker | None,
    clock: object,
    scorer: ScriptedLooks | None = None,
    alerts: AlertDispatcher | None = None,
    **personnel: object,
) -> tuple[PersonnelWorker, EventSpool]:
    spool = EventSpool(tmp_path / "police")
    config = PoliceConfig(
        every_nth_frame=1,
        max_missed_frames=2,
        min_hits=2,
        personnel=PersonnelConfig(**personnel),  # type: ignore[arg-type]
    )
    worker = PersonnelWorker(
        "front",
        config,
        ZonesConfig(),
        lambda: None,
        persons=detector,
        store=PersonnelEventStore(tmp_path / "police", "front", retention_days=7),
        spool=spool,
        alerts=alerts,
        camera_name="Front gate",
        location="Eleonore St at Camp St",
        event_url="https://lechuza.test/",
        backend_factory=lambda _c: reader,
        looks_factory=lambda _c: scorer,
        clock=clock,  # type: ignore[arg-type]
    )
    assert worker._load()  # pylint: disable=protected-access
    return worker, spool


def _drive(worker: PersonnelWorker, detector: DetectionWorker, now: list[float], frames: int = 8):  # type: ignore[no-untyped-def]
    events = []
    for seq in range(1, frames + 1):
        detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
        events += worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, now[0], seq))
        now[0] += 0.2
    return events + worker.finish()


def test_lettering_on_a_person_writes_one_officer_event(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    reader = ScriptedReader([["NIKE"], ["POLICE", "ICE"], ["P0LICE", "1CE"], []])
    worker, spool = _worker(tmp_path, reader, detector, lambda: now[0])
    events = _drive(worker, detector, now)
    assert len(events) == 1
    record = json.loads((events[0].directory / "event.json").read_text())
    assert record["kind"] == "officer"
    police = record["police"]
    assert police["subject"] == "person"
    assert police["police"] is True
    assert police["reason"] == "markings"
    assert police["markings"] == ["POLICE", "ICE"]
    assert police["score"] == 0.91
    assert police["looks"] is None  # the looks signal is off
    assert {r["text"] for r in police["reads"]} == {"NIKE", "POLICE", "ICE", "P0LICE", "1CE"}
    assert police["person"]["label"] == "person"
    assert police["person"]["box"]["x1"] > 100 * 2560 / 704  # main-stream coordinates
    assert record["thresholds"]["min_marking_frames"] == 2.0
    assert record["model_versions"]["text_reader"] == "fake-ocr"
    for name in ("person.jpg", "frame.jpg", "annotated.jpg"):
        assert (events[0].directory / name).exists()
    assert spool.pending() == 1
    stats = worker.stats()
    assert (stats.events, stats.crops_read, stats.markings, stats.looks_scored) == (1, 4, 4, 0)
    assert worker.last_police_at is not None


def test_a_vest_that_reads_only_police_is_an_officer_and_alerts_by_default(
    tmp_path: Path,
) -> None:
    now = [100.0]
    recorder = Recorder()
    dispatcher = AlertDispatcher([recorder])
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    reader = ScriptedReader([["POLICE"], ["POLICE"], ["POLICE"], []])
    worker, _ = _worker(tmp_path, reader, detector, lambda: now[0], alerts=dispatcher)
    (event,) = _drive(worker, detector, now)
    assert event.record["police"]["markings"] == ["POLICE"]  # type: ignore[index]
    assert worker.stats().alerts == 1


@pytest.mark.parametrize(
    "lines",
    [
        [["NIKE"], ["JUST DO IT"], [], []],  # nothing configured was read
        [["ICE"], [], [], []],  # one frame is one misread, not a marking
        [["ABOLISH", "ICE"], ["ABOLISH ICE"], ["ABOLISH", "ICE"], []],  # a slogan
        [["ICE OUT"], ["ICE OUT"], ["ICE OUT"], []],  # a protest shirt, read in every frame
        [["REAL ESTATE AGENT"], ["REAL ESTATE AGENT"], []],  # a job title
        [["NICE"], ["OFFICE"], ["JUSTICE"], []],  # words that only contain a marking
    ],
)
def test_a_person_without_police_lettering_leaves_no_record(
    tmp_path: Path, lines: list[list[str]]
) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    worker, spool = _worker(tmp_path, ScriptedReader(lines), detector, lambda: now[0])
    assert not _drive(worker, detector, now)
    assert spool.pending() == 0
    assert not (tmp_path / "police").exists()


def test_lettering_beside_the_person_and_small_people_are_not_read(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    beside = ScriptedReader([["NOPD"]], in_padding=True)
    worker, _ = _worker(tmp_path, beside, detector, lambda: now[0], person_padding=0.5)
    assert not _drive(worker, detector, now)
    assert beside.crops  # the sign beside them was read, and dropped

    now = [100.0]
    # 12 px on the sub stream is 43 px on the main stream: too small to read.
    detector = _detector(PersonBackend(frames=4, width=12), lambda: now[0])
    far = ScriptedReader([["NOPD"]])
    worker, _ = _worker(tmp_path, far, detector, lambda: now[0])
    assert not _drive(worker, detector, now)
    assert not far.crops
    assert worker.stats().crops_read == 0


def test_a_look_makes_an_officer_event_and_can_be_evidence_only(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    looks = ScriptedLooks(uniform=0.7, tactical=0.96, badge=0.2)
    worker, _ = _worker(
        tmp_path,
        ScriptedReader([[]]),
        detector,
        lambda: now[0],
        looks,
        looks={"enabled": True, "decide": True},
    )
    (event,) = _drive(worker, detector, now)
    police = event.record["police"]
    assert police["reason"] == "tactical"
    assert police["markings"] == []
    assert police["score"] == 0.96
    assert police["looks"]["tactical"] == {
        "score": 0.96,
        "peak": 0.96,
        "samples": 4,
        "matched": True,
    }
    assert police["looks"]["uniform"]["matched"] is False
    assert event.record["thresholds"]["looks_threshold"] == 0.9
    assert event.record["model_versions"]["looks_head_uniform"] == "zero-shot:t"
    assert worker.stats().looks_scored == 4
    # The looks are of the person box itself, not of the padding around it.
    assert looks.crops[0][1] < 300

    # Evidence only is the default: a look alone makes no event.
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    worker, _ = _worker(
        tmp_path / "evidence",
        ScriptedReader([[]]),
        detector,
        lambda: now[0],
        ScriptedLooks(tactical=0.99),
        looks={"enabled": True},
    )
    assert not _drive(worker, detector, now)


def test_a_failed_reader_or_looks_encoder_is_reported(tmp_path: Path) -> None:
    def broken(_config: PoliceConfig) -> ScriptedReader:
        msg = "no model"
        raise RuntimeError(msg)

    store = PersonnelEventStore(tmp_path / "police", "front")
    for factories in (
        {"backend_factory": broken},
        {"backend_factory": lambda _c: ScriptedReader([[]]), "looks_factory": broken},
    ):
        worker = PersonnelWorker(
            "front",
            PoliceConfig(),
            ZonesConfig(),
            lambda: None,
            persons=None,
            store=store,
            **factories,  # type: ignore[arg-type]
        )
        worker.start()
        worker.join(5)
        assert worker.stats().failed


def test_the_person_a_face_is_on_is_looked_up_while_tracked_and_after(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    reader = ScriptedReader([["FBI"], ["FBI"], [], []])
    worker, _ = _worker(tmp_path, reader, detector, lambda: now[0])
    for seq in range(1, 3):
        detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
        worker.process(CapturedFrame(_frame(seq), 1000.0 + seq, now[0], seq))
    # At 1002 the person is x 120 to 200 of 704 and y 150 to 400 of 576 on the sub stream.
    x, y = 160 / 704, 200 / 576
    tracked = worker.police_for(1002.0, x, y)
    assert not tracked.settled  # still in view: they may yet show more
    assert tracked.police is not None
    assert tracked.police["subject"] == "face"
    assert tracked.police["markings"] == ["FBI"]
    assert tracked.police["person_event"] is None  # no event until they leave
    assert "police" not in tracked.police
    assert worker.police_for(1002.0, x, y, final=True).settled
    assert worker.police_for(1002.0, 0.9, y) == FaceLink(settled=True)  # nobody stands there
    (event,) = worker.finish()
    left = worker.police_for(1002.0, x, y)
    assert left.settled
    assert left.police is not None
    assert left.police["person_event"] == event.event_id
    now[0] += LINK_MEMORY_S + 1
    assert worker.police_for(1002.0, x, y) == FaceLink(settled=True)  # forgotten


class FaceInCropBackend:
    """A face at a fixed place inside whatever crop it is given."""

    def detect(self, image: NDArray[np.uint8]) -> list[RawFace]:  # pylint: disable=unused-argument
        return [RawFace(40, 30, 140, 150, 0.9)]


class ScriptedPolice:
    """Stands in for the personnel worker: answers from a list, then with the last answer."""

    def __init__(self, *answers: FaceLink) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[float, float, float, bool]] = []

    def police_for(self, at: float, x: float, y: float, *, final: bool = False) -> FaceLink:
        self.asked.append((at, x, y, final))
        answer = self.answers[0] if len(self.answers) == 1 else self.answers.pop(0)
        if final and not answer.settled:
            return FaceLink(settled=True, police=answer.police)
        return answer


def _face_worker(
    tmp_path: Path, detector: DetectionWorker, clock: object, police: object, hold_s: float = 60.0
) -> FaceWorker:
    worker = FaceWorker(
        "front",
        FaceConfig(every_nth_frame=1, max_missed_frames=2, min_hits=2),
        ZonesConfig(),
        lambda: None,
        persons=detector,
        store=FaceEventStore(tmp_path / "faces", "front", retention_days=7),
        police=police,  # type: ignore[arg-type]
        police_hold_s=hold_s,
        backend_factory=lambda _c: FaceInCropBackend(),
        clock=clock,  # type: ignore[arg-type]
    )
    assert worker._load()  # pylint: disable=protected-access
    return worker


def _walk(
    faces: FaceWorker, detector: DetectionWorker, now: list[float], frames: int = 8, start: int = 1
):  # type: ignore[no-untyped-def]
    events = []
    for seq in range(start, start + frames):
        detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
        events += faces.process(CapturedFrame(_frame(seq), 1000.0 + seq, now[0], seq))
        now[0] += 0.2
    return events


VERDICT = {"subject": "face", "score": 0.91, "reason": "markings", "markings": ["ICE"]}


def test_a_face_event_carries_the_verdict_on_its_person(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    police = ScriptedPolice(FaceLink(settled=True, police={**VERDICT, "person_event": "abc"}))
    faces = _face_worker(tmp_path, detector, lambda: now[0], police)
    (event,) = _walk(faces, detector, now)
    assert event.record["police"] == {**VERDICT, "person_event": "abc"}
    assert json.loads((event.directory / "event.json").read_text())["police"]["markings"] == ["ICE"]
    # Asked with the middle of the best face, as fractions of its frame, at its time.
    at, x, y, final = police.asked[0]
    assert 1001.0 <= at <= 1004.0
    assert 0.0 < x < 1.0
    assert 0.0 < y < 1.0
    assert not final


def test_a_face_whose_person_is_not_police_has_no_verdict(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    faces = _face_worker(tmp_path, detector, lambda: now[0], ScriptedPolice(FaceLink(settled=True)))
    (event,) = _walk(faces, detector, now)
    assert "police" not in event.record


def test_a_face_waits_for_its_person_to_leave_and_then_takes_their_verdict(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    # Still in view and nothing read yet; then they turn, and the vest reads POLICE.
    police = ScriptedPolice(FaceLink(settled=False))
    faces = _face_worker(tmp_path, detector, lambda: now[0], police)
    assert not _walk(faces, detector, now)
    assert faces.stats().held == 1
    assert faces.stats().events == 0
    police.answers = [FaceLink(settled=True, police=VERDICT)]
    (event,) = faces.release_held()
    assert event.record["police"] == VERDICT
    assert faces.stats().held == 0
    assert not faces.release_held()


def test_a_held_face_is_written_with_the_verdict_so_far_when_its_wait_is_over(
    tmp_path: Path,
) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    police = ScriptedPolice(FaceLink(settled=False, police=VERDICT))
    faces = _face_worker(tmp_path, detector, lambda: now[0], police, hold_s=30.0)
    assert not _walk(faces, detector, now)
    now[0] += 29.0
    assert not faces.release_held()
    now[0] += 2.0
    (event,) = faces.release_held()
    assert police.asked[-1][3]  # asked for a final answer
    assert event.record["police"] == VERDICT


def test_stopping_writes_every_held_face(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    faces = _face_worker(tmp_path, detector, lambda: now[0], ScriptedPolice(FaceLink(False)))
    assert not _walk(faces, detector, now)
    (event,) = faces.finish()
    assert "police" not in event.record
    assert faces.stats().held == 0


def test_only_a_few_faces_are_held_at_once(tmp_path: Path) -> None:
    now = [100.0]
    backend = PersonBackend(frames=4)
    detector = _detector(backend, lambda: now[0])
    faces = _face_worker(tmp_path, detector, lambda: now[0], ScriptedPolice(FaceLink(False)))
    written = []
    for visit in range(MAX_HELD + 2):
        backend.calls = 0  # the same person walks through again
        written += _walk(faces, detector, now, start=1 + visit * 8)
    assert faces.stats().held == MAX_HELD
    assert len(written) == 2  # the oldest were written to make room


def test_the_two_workers_together_tag_the_face_of_an_officer(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    reader = ScriptedReader([["SHERIFF"], ["SHERIFF"], ["SHERIFF"], []])
    personnel, _ = _worker(tmp_path, reader, detector, lambda: now[0])
    faces = _face_worker(tmp_path, detector, lambda: now[0], personnel)
    officers, sightings = [], []
    for seq in range(1, 9):
        detector.process(CapturedFrame(_frame(seq, SUB), 1000.0 + seq, now[0], seq))
        frame = CapturedFrame(_frame(seq), 1000.0 + seq, now[0], seq)
        officers += personnel.process(frame)
        sightings += faces.process(frame)
        now[0] += 0.2
    # Stopped in the order the camera stops them: personnel first.
    officers += personnel.finish()
    sightings += faces.finish()
    (officer,) = officers
    (face,) = sightings
    assert face.record["kind"] == "person"
    assert face.record["police"]["subject"] == "face"
    assert face.record["police"]["markings"] == ["SHERIFF"]
    assert face.record["police"]["person_event"] == officer.event_id


def test_personnel_settings_load_from_the_config_file(tmp_path: Path) -> None:
    path = tmp_path / "edge.yaml"
    path.write_text("cameras:\n  - id: c\n    adapter: dahua\n    host: h\n")
    camera = load_config(path).cameras[0]
    personnel = camera.police.personnel
    assert personnel.enabled
    assert personnel.markings == list(DEFAULT_PERSON_MARKINGS)
    assert {"NOPD", "POLICE", "FBI", "HSI", "SHERIFF"} <= set(personnel.markings)
    # Words common on shirts and civilian jackets count only beside another marking.
    assert personnel.paired == list(DEFAULT_PERSON_PAIRED)
    assert {"ICE", "AGENT"} <= set(personnel.paired)
    assert not {"ICE", "AGENT"} & set(personnel.markings)
    assert personnel.alert  # officer alerts go to whatever channels alerts: lists
    assert personnel.unless == list(DEFAULT_NEGATIONS)
    assert "NO" not in personnel.unless
    assert personnel.unless_before == list(DEFAULT_NEGATIONS_BEFORE)
    assert not personnel.looks.enabled
    assert not needed_models([camera])  # lettering needs no encoder

    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    police:\n      personnel:\n"
        "        markings: [ice, ICE, ' Border Patrol ']\n        unless: []\n"
        "        looks: {enabled: true, decide: false}\n"
    )
    camera = load_config(path).cameras[0]
    assert camera.police.personnel.markings == ["ice", "Border Patrol"]
    assert camera.police.personnel.unless == []
    assert list(needed_models([camera])) == [camera.police.appearance.model_path()]

    path.write_text(
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    police:\n      personnel:\n"
        "        markings: []\n"
    )
    with pytest.raises(ValueError, match="markings"):
        load_config(path)


@pytest.mark.parametrize(
    ("lines", "found"),
    [
        (["ERO"], []),  # three letters the street cameras read off things that are not police
        (["ICE-ERO"], []),  # and ICE alone is a paired word
        (["HSI"], ["HSI"]),
        (["BORDER PATROL"], ["BORDER PATROL"]),
        (["U.S. BORDER PATROL"], ["BORDER PATROL"]),
        (["BORDER", "PATROL"], []),  # the two words count only read together on one line
        (["NEIGHBORHOOD PATROL"], []),
        (["NO BORDER PATROL"], []),  # a sign
        (["ABOLISH", "BORDER PATROL"], []),
        (["FEDERALAGENT"], ["FEDERALAGENT", "FEDERAL"]),  # FEDERAL AGENT as the reader joins it
        (["FEDERAL AGENT"], ["AGENT", "FEDERAL"]),
        (["FEDERAL"], []),
        (["SRT"], []),  # a special response team's patch, three letters again: paired
        (["ICE", "SRT"], ["ICE", "SRT"]),
    ],
)
def test_the_default_words_on_a_person(lines: list[str], found: list[str]) -> None:
    personnel = PersonnelConfig()
    assert "ERO" not in {*personnel.markings, *personnel.paired}
    markings = person_markings(
        [TextRead(text=line, confidence=0.9, box=Box(0, 0, 10, 10)) for line in lines],
        personnel.markings,
        paired=personnel.paired,
        unless=personnel.unless,
        unless_before=personnel.unless_before,
    )
    assert [m.marking for m in markings] == found


class Recorder:
    """An alert channel that keeps what it was given."""

    name = "recorder"

    def __init__(self) -> None:
        self.sent: list[Notification] = []

    def send(self, alert: Notification) -> None:
        self.sent.append(alert)


def _delivered(dispatcher: AlertDispatcher, recorder: Recorder, count: int) -> list[PoliceAlert]:
    dispatcher.start()
    deadline = time.monotonic() + 5
    while dispatcher.stats().delivered < count and time.monotonic() < deadline:
        time.sleep(0.01)
    dispatcher.stop()
    assert all(isinstance(a, PoliceAlert) for a in recorder.sent)
    return recorder.sent  # type: ignore[return-value]


def test_an_officer_alert_is_sent_once_per_cooldown_and_what_it_held_follows(
    tmp_path: Path,
) -> None:
    now = [100.0]
    recorder = Recorder()
    dispatcher = AlertDispatcher([recorder])
    worker, _ = _worker(
        tmp_path,
        ScriptedReader([["POLICE", "ICE"]]),
        None,
        lambda: now[0],
        alerts=dispatcher,
        alert=True,
        alert_cooldown_s=600,
    )
    passes: list[PersonnelEvent] = []

    def one_pass() -> None:
        detector = _detector(PersonBackend(frames=4), lambda: now[0])
        worker._persons = detector  # pylint: disable=protected-access
        passes.extend(_drive(worker, detector, now))

    # Three agents walk past inside ten minutes: one alert, the newest of the rest held.
    for _ in range(3):
        one_pass()
        now[0] += 60
    assert len(passes) == 3
    assert worker.stats().alerts == 1
    assert worker.stats().alerts_suppressed == 1
    assert not worker.send_held()  # the cooldown is still running
    now[0] += 600
    assert worker.send_held()
    assert not worker.send_held()  # sent once
    assert worker.stats().alerts + worker.stats().alerts_suppressed == worker.stats().events

    sent = _delivered(dispatcher, recorder, 2)
    assert len(sent) == 2
    first, second = sent[0], sent[1]
    assert first.event_type == "police.officer"
    assert first.event_id == passes[0].event_id
    assert first.markings == ("POLICE", "ICE")
    assert first.url == f"https://lechuza.test/event/{passes[0].event_id}"
    assert first.image == passes[0].directory / "person.jpg"
    assert first.image is not None
    assert first.image.is_file()
    assert first.summary().startswith(
        "Police officer (POLICE, ICE) seen at Front gate (Eleonore St at Camp St) on "
    )
    assert first.payload()["type"] == "police.officer"
    assert (first.suppressed, first.delayed) == (0, False)
    assert second.event_id == passes[2].event_id
    assert (second.suppressed, second.delayed) == (1, True)
    assert "1 more police officer event since the last alert" in second.details()


def test_no_officer_alert_once_turned_off(tmp_path: Path) -> None:
    now = [100.0]
    recorder = Recorder()
    dispatcher = AlertDispatcher([recorder])
    detector = _detector(PersonBackend(frames=4), lambda: now[0])
    worker, _ = _worker(
        tmp_path,
        ScriptedReader([["NOPD"]]),
        detector,
        lambda: now[0],
        alerts=dispatcher,
        alert=False,
    )
    assert len(_drive(worker, detector, now)) == 1
    assert worker.stats().alerts == 0
    assert not worker.send_held(force=True)
    assert dispatcher.stats().queued == 0


def test_looks_are_not_scored_in_an_old_box_but_lettering_is_read(tmp_path: Path) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=9), lambda: now[0])
    looks = ScriptedLooks()
    reader = ScriptedReader([["POLICE"]])
    worker, _ = _worker(tmp_path, reader, detector, lambda: now[0], looks)
    detector.process(CapturedFrame(_frame(1, SUB), now[0], now[0], 1), due=now[0] - 3.0)
    for seq in range(2, 8):
        now[0] += 0.5
        worker.process(CapturedFrame(_frame(seq), now[0], now[0], seq))
    assert len(reader.crops) == 6
    assert len(looks.crops) == 2
    (event,) = worker.finish()
    assert event.record["police"]["reason"] == "markings"  # type: ignore[index]


@pytest.mark.parametrize("lettered_first", [True, False])
def test_a_face_in_an_old_box_is_not_taken_for_the_officers(
    tmp_path: Path, lettered_first: bool
) -> None:
    now = [100.0]
    detector = _detector(PersonBackend(frames=9), lambda: now[0])
    # An officer and a bystander, one after the other in the same old box.
    lines = [["POLICE"], ["POLICE"], []] if lettered_first else [[], [], ["POLICE"]]
    worker, _ = _worker(tmp_path, ScriptedReader(lines), detector, lambda: now[0])
    detector.process(CapturedFrame(_frame(1, SUB), now[0], now[0], 1), due=now[0] - 5.0)
    x, y = 150 / SUB[1], 170 / SUB[0]  # the head of whoever is in the box
    for seq in range(2, 14):
        now[0] += 0.5
        worker.process(CapturedFrame(_frame(seq), now[0], now[0], seq))
    at_first, much_later = worker.police_for(101.0, x, y), worker.police_for(now[0], x, y)
    assert (at_first.police is not None) == lettered_first
    assert much_later.police is None
    (event,) = worker.finish()  # the officer is recorded either way
    assert event.record["police"]["reason"] == "markings"  # type: ignore[index]
    ended = worker.police_for(101.0, x, y)
    assert ended.settled
    assert (ended.police is not None) == lettered_first
