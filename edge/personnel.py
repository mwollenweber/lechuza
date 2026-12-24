"""Police personnel detection on the edge: lettering and looks on person boxes.

The sub-stream detector says where people are; this worker cuts those
regions out of the chosen stream (the main stream, for resolution), reads
the lettering on each with the scene text reader, scores how the person is
dressed when the looks signal is on (``vision.personnel``), and tracks the
person across frames. When a track ends the evidence is judged
(``vision.personnel.judge_person``) and, for an officer or agent, one event
of kind ``officer`` is written with the best crop of the person. A person
who is not judged police leaves no record.

The face worker asks this one about the person each finished face belongs
to (:meth:`PersonnelWorker.police_for`), so the face event of an officer
carries the verdict too. Nobody is identified here: the verdict is about
clothing and lettering.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from edge.alerts import AlertDispatcher, PoliceAlert
from edge.api_client import EventSpool
from edge.capture import CapturedFrame, FrameSampler, StreamReader
from edge.config import PoliceConfig, ZonesConfig
from edge.detect import DetectionWorker
from edge.police import AlertCooldown, TextBackendFactory, default_text_backend
from edge.turns import CameraTurns
from vision.alpr import Box
from vision.appearance import MODELS, ClipImageEmbedder
from vision.crops import crop, draw_box
from vision.image import Frame, encode_jpeg, resize_to_width
from vision.objects import ObjectDetection
from vision.personnel import (
    ClipPersonLooks,
    FaceLink,
    LooksBackend,
    PersonObservation,
    PersonTracker,
    PersonVerdict,
    TrackedPerson,
    judge_person,
    load_looks_heads,
    person_markings,
    summarize_looks,
)
from vision.police import MAX_READ_CHARS, reads_inside
from vision.text import TextBackend, TextRead
from vision.zones import Zone, ZoneFilter

log = logging.getLogger(__name__)

LooksBackendFactory = Callable[[PoliceConfig], LooksBackend | None]
EVENT_FILES = ("person.jpg", "frame.jpg", "annotated.jpg", "event.json")
REASON_LABELS = {
    "uniform": "POLICE uniform",
    "tactical": "POLICE tactical",
    "badge": "POLICE badge",
}
"""What the annotated frame says for a verdict without a read word."""
LINK_MEMORY_S = 30.0
"""Seconds an ended person is remembered, for a face of theirs that ends after them."""


def default_looks_backend(config: PoliceConfig) -> LooksBackend | None:
    """Load the pinned encoder and the looks heads when ``personnel.looks`` is on; else ``None``.

    Raises:
        ModelFileError: The encoder is not on disk or is not the pinned file;
            ``edge fetch-models`` puts it there.
        FileNotFoundError: A look has no head.
    """
    looks = config.personnel.looks
    if not looks.enabled:
        return None
    spec = MODELS[config.appearance.model]
    heads = load_looks_heads(spec.name, looks.heads_dir)
    embedder = ClipImageEmbedder(spec, config.appearance.model_path(), threads=config.onnx_threads)
    return ClipPersonLooks(embedder, heads, model=spec.name, model_versions=embedder.model_versions)


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class PersonnelEvent:
    """A written police personnel event."""

    event_id: str
    directory: Path
    record: dict[str, object]


class PersonnelEventStore:
    """Write police personnel events for one camera to disk.

    Args:
        root: The ``police`` directory under the agent's data dir, shared
            with the vehicle events.
        camera_id: Camera the events belong to.
        retention_days: Sets ``expires_at`` on each event.
    """

    def __init__(self, root: Path, camera_id: str, *, retention_days: int = 30) -> None:
        self.directory = root / camera_id
        self.events_file = self.directory / "events.jsonl"
        self.camera_id = camera_id
        self.retention_days = retention_days

    def write(
        self,
        track: TrackedPerson,
        verdict: PersonVerdict,
        *,
        stream: str,
        model_versions: dict[str, str],
        thresholds: dict[str, float],
    ) -> PersonnelEvent:
        """Persist a finished track as one ``officer`` event carrying the verdict."""
        best = track.best
        event_id = str(uuid.uuid7())
        directory = self.directory / event_id
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "person.jpg").write_bytes(encode_jpeg(best.crop, quality=92))
        (directory / "frame.jpg").write_bytes(encode_jpeg(best.frame, quality=90))
        label = (
            " ".join(("POLICE", *verdict.markings))
            if verdict.markings
            else REASON_LABELS.get(verdict.reason, "POLICE")
        )
        annotated = draw_box(best.frame, best.detection.box, label)
        (directory / "annotated.jpg").write_bytes(encode_jpeg(annotated, quality=85))
        record: dict[str, object] = {
            "event_id": event_id,
            "camera_id": self.camera_id,
            "kind": "officer",
            "motion": "passing",
            "track_id": track.track_id,
            "started_at": _iso(track.started_at),
            "ended_at": _iso(track.ended_at),
            "stream": stream,
            "frame_seq": best.seq,
            "hits": track.hits,
            "police": {
                "subject": "person",
                **verdict.to_dict(),
                "reads": [
                    {"text": r.text[:MAX_READ_CHARS], "confidence": round(r.confidence, 4)}
                    for r in track.reads
                ],
                "person": {
                    "label": track.label,
                    "confidence": round(best.detection.confidence, 4),
                    "box": best.detection.box.to_dict(),
                },
            },
            "model_versions": model_versions,
            "thresholds": thresholds,
            "expires_at": _iso(
                track.ended_at + timedelta(days=self.retention_days).total_seconds()
            ),
            "hotlist_hits": [],
            "files": {name: name for name in EVENT_FILES if name != "event.json"},
        }
        (directory / "event.json").write_text(json.dumps(record, indent=2))
        with self.events_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return PersonnelEvent(event_id=event_id, directory=directory, record=record)


@dataclass(frozen=True)
class PersonnelStats:
    """Counters for the metrics endpoint."""

    frames_analysed: int
    crops_read: int
    reads: int
    markings: int
    looks_scored: int
    """Crops run through the looks encoder."""
    events: int
    alerts: int
    """Alerts queued for the channels."""
    alerts_suppressed: int
    """Events the cooldown held and then dropped for a newer one."""
    inference_ms: float
    tracks_active: int
    ready: bool
    failed: bool


@dataclass(frozen=True)
class _Ended:
    """A person who left, kept briefly for a face of theirs that ends later."""

    track: TrackedPerson
    at: float
    """Monotonic time the track ended."""
    police: dict[str, object] | None


def face_block(verdict: PersonVerdict, person_event: str | None) -> dict[str, object] | None:
    """The ``police`` block of a face event for its person's verdict; ``None`` if not police."""
    if not verdict.police:
        return None
    block = verdict.to_dict()
    del block["police"]
    return {"subject": "face", **block, "person_event": person_event}


class PersonnelWorker(threading.Thread):
    """Read lettering and looks on the people of sampled frames; one event per officer.

    Args:
        camera_id: For logs and the event store.
        config: Police detection settings; ``config.personnel`` holds what is
            particular to people.
        zones: Camera zones; a person outside them is ignored.
        reader: Returns the reader of the analysed stream, or ``None``.
        persons: The detection worker, for where people are.
        store: Where events are written.
        spool: Queue of events to send; ``None`` keeps events local.
        alerts: Where personnel events are sent when ``personnel.alert`` is on.
        camera_name: Human name for alerts.
        location: Camera location for alerts.
        event_url: Base of the event pages linked from alerts; empty for no link.
        cooldown: The camera's personnel alert cooldown, kept by the agent
            across rebuilt workers.
        backend_factory: Builds the text reader; tests inject a fake.
        looks_factory: Builds the looks scorer, or ``None`` when
            ``personnel.looks`` is off; tests inject a fake.
        turns: The camera's turns at inference; never waits when omitted.
        clock: Monotonic clock.
    """

    def __init__(  # pylint: disable=too-many-locals  # one parameter per shared service
        self,
        camera_id: str,
        config: PoliceConfig,
        zones: ZonesConfig,
        reader: Callable[[], StreamReader | None],
        *,
        persons: DetectionWorker | None,
        store: PersonnelEventStore,
        spool: EventSpool | None = None,
        alerts: AlertDispatcher | None = None,
        camera_name: str = "",
        location: str = "",
        event_url: str = "",
        cooldown: AlertCooldown | None = None,
        backend_factory: TextBackendFactory = default_text_backend,
        looks_factory: LooksBackendFactory = default_looks_backend,
        turns: CameraTurns | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name=f"personnel:{camera_id}", daemon=True)
        self._turns = turns if turns is not None else CameraTurns()
        self.camera_id = camera_id
        self.config = config
        self.settings = config.personnel
        self.store = store
        self._zones = ZoneFilter(
            include=Zone(zones.include) if zones.include else None,
            exclude=[Zone(z) for z in zones.exclude],
        )
        self._reader = reader
        self._persons = persons
        self._spool = spool
        self._alerts = alerts if config.personnel.alert else None
        self.camera_name = camera_name
        self.location = location
        self._event_url = event_url.rstrip("/")
        self.cooldown = cooldown if cooldown is not None else AlertCooldown()
        self._alerts_sent = 0
        self._suppressed = 0
        self._backend_factory = backend_factory
        self._looks_factory = looks_factory
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._reader_backend: TextBackend | None = None
        self._looks: LooksBackend | None = None
        self._tracker = PersonTracker(
            max_missed_frames=config.max_missed_frames,
            min_hits=config.min_hits,
            max_jump_fraction=config.max_jump_fraction,
        )
        self._judging: list[TrackedPerson] = []
        """Tracks that just ended and whose verdict is being written; still unsettled."""
        self._ended: list[_Ended] = []
        self._sampler = FrameSampler(config.every_nth_frame)
        self._frames = 0
        self._crops = 0
        self._reads = 0
        self._markings = 0
        self._looks_scored = 0
        self._events = 0
        self._inference_ms = 0.0
        self._failed = False
        self.last_police_at: float | None = None
        """Monotonic time a police personnel event was last written."""

    @property
    def model_versions(self) -> dict[str, str]:
        """What produced the verdicts, recorded on every event."""
        backend = self._reader_backend
        versions = dict(getattr(backend, "model_versions", {})) if backend is not None else {}
        versions.setdefault("text_reader", type(backend).__name__ if backend else "none")
        if self._looks is not None:
            versions.update(getattr(self._looks, "model_versions", {}))
            versions.setdefault("looks_encoder", type(self._looks).__name__)
        if self._persons is not None:
            versions["object_detector"] = self._persons.config.model
        return versions

    @property
    def thresholds(self) -> dict[str, float]:
        """Limits in effect, recorded on every event."""
        limits = {
            "min_text_confidence": self.config.min_text_confidence,
            "min_marking_frames": float(self.settings.min_marking_frames),
            "min_person_px": float(self.settings.min_person_px),
        }
        if self._looks is not None:
            limits["looks_threshold"] = self.settings.looks.threshold
            limits["looks_min_samples"] = float(self.settings.looks.min_samples)
        return limits

    def stats(self) -> PersonnelStats:
        """Snapshot of the counters."""
        with self._lock:
            return PersonnelStats(
                frames_analysed=self._frames,
                crops_read=self._crops,
                reads=self._reads,
                markings=self._markings,
                looks_scored=self._looks_scored,
                events=self._events,
                alerts=self._alerts_sent,
                alerts_suppressed=self._suppressed,
                inference_ms=self._inference_ms,
                tracks_active=self._tracker.active,
                ready=self._reader_backend is not None,
                failed=self._failed,
            )

    def stop(self, timeout: float | None = 30.0) -> None:
        """Stop, judging open tracks first."""
        self._stop.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def run(self) -> None:
        """Load the reader, then sample and analyse frames until stopped."""
        if not self._load():
            return
        while not self._stop.is_set():
            latest = self._sampler.next(self._reader())
            if latest is None:
                self.send_held()
                self._stop.wait(0.02)
                continue
            self.process(latest)
        self.finish()
        # Before the agent stops the dispatcher, so what was held is not lost to a restart.
        self.send_held(force=True)

    def _load(self) -> bool:
        try:
            backend = self._backend_factory(self.config)
        except Exception:  # pylint: disable=broad-exception-caught
            # A missing OCR package must not take the capture threads down.
            log.exception("text reader failed to load", extra={"camera": self.camera_id})
            with self._lock:
                self._failed = True
            return False
        try:
            looks = self._looks_factory(self.config)
        except Exception:  # pylint: disable=broad-exception-caught
            # The operator turned the signal on and its encoder or a head is not
            # there: say so and stop, rather than run without it.
            log.exception(
                "looks encoder or heads failed to load; run `edge fetch-models`",
                extra={"camera": self.camera_id, "model": self.config.appearance.model},
            )
            with self._lock:
                self._failed = True
            return False
        with self._lock:
            self._reader_backend = backend
            self._looks = looks
        log.info(
            "police personnel detection ready",
            extra={
                "camera": self.camera_id,
                "models": self.model_versions,
                "markings": self.settings.markings,
                "looks": looks is not None,
            },
        )
        return True

    def person_regions(self, width: int, height: int) -> list[ObjectDetection]:
        """Person boxes from the detector, scaled to the analysed frame and inside the zones."""
        if self._persons is None:
            return []
        latest = self._persons.latest_persons()
        if latest is None:
            return []
        src_w, src_h, persons = latest
        sx, sy = width / max(1, src_w), height / max(1, src_h)
        regions: list[ObjectDetection] = []
        for person in persons:
            b = person.box
            scaled = Box(int(b.x1 * sx), int(b.y1 * sy), int(b.x2 * sx), int(b.y2 * sy)).clamp(
                width, height
            )
            if scaled.area == 0 or not self._zones.allows(scaled, width, height):
                continue
            regions.append(
                ObjectDetection(
                    category=person.category,
                    label=person.label,
                    confidence=person.confidence,
                    box=scaled,
                )
            )
        return regions

    def observe(  # pylint: disable=too-many-locals
        self, image: Frame, person: ObjectDetection, *, current: bool = True
    ) -> PersonObservation:
        """Read the lettering and score the looks of one person.

        The crop is padded for context, but only lines whose centre lies on
        the person count, and a frame in which a negating word is read with
        them gives no marking (``personnel.unless``). With an old box
        (``current`` false) only the lettering is read: somebody else may be
        in it by now, and looks are judged over a track's frames.
        """
        settings = self.settings
        cut = crop(image, person.box, settings.person_padding)
        large_enough = person.box.width >= settings.min_person_px
        reads: list[TextRead] = []
        looks: dict[str, float] | None = None
        reader = self._reader_backend
        if reader is not None and large_enough:
            reads = self._read(reader, cut, person.box, image.shape[1], image.shape[0])
            with self._lock:
                self._crops += 1
            if self._looks is not None and current:
                # The looks are of the person, not of the padding around them.
                looks = self._looks.score(crop(image, person.box))
                with self._lock:
                    self._looks_scored += 1
        markings = person_markings(
            reads,
            settings.markings,
            paired=settings.paired,
            unless=settings.unless,
            unless_before=settings.unless_before,
        )
        height, width = image.shape[:2]
        padding = settings.person_padding
        region = person.box.expand(padding, width, height) if padding else person.box
        b = person.box
        return PersonObservation(
            detection=person,
            crop=cut,
            reads=reads,
            markings=markings,
            light=None,
            looks=looks,
            # The picture is ranked by the person, not by the padding around them.
            subject=Box(b.x1 - region.x1, b.y1 - region.y1, b.x2 - region.x1, b.y2 - region.y1),
            current=current,
        )

    def _read(
        self, reader: TextBackend, cut: Frame, box: Box, width: int, height: int
    ) -> list[TextRead]:
        """Read the padded crop ``cut`` of ``box`` and keep the lines centred on the person."""
        padding = self.settings.person_padding
        region = box.expand(padding, width, height) if padding else box.clamp(width, height)
        shrunk = resize_to_width(cut, self.settings.max_crop_width)
        on_person = Box(
            box.x1 - region.x1, box.y1 - region.y1, box.x2 - region.x1, box.y2 - region.y1
        )
        return reads_inside(reader.read(shrunk), on_person, shrunk.shape[1] / max(1, cut.shape[1]))

    def process(self, captured: CapturedFrame) -> list[PersonnelEvent]:
        """Observe the people of one frame, track them, judge ended tracks."""
        if self._reader_backend is None:
            return []
        height, width = captured.image.shape[:2]
        started = self._clock()
        seen: list[PersonObservation] = []
        current = self._persons is not None and self._persons.boxes_current()
        for person in self.person_regions(width, height):
            with self._turns.take():
                seen.append(self.observe(captured.image, person, current=current))
        elapsed_ms = (self._clock() - started) * 1000
        reads = sum(len(obs.reads) for obs in seen)
        markings = [m for obs in seen for m in obs.markings]
        if markings:
            log.info(
                "police marking read on a person",
                extra={
                    "camera": self.camera_id,
                    "seq": captured.seq,
                    "markings": sorted({m.marking for m in markings}),
                    "confidence": round(max(m.confidence for m in markings), 2),
                },
            )
        with self._lock:
            finished = self._tracker.update(
                seen, captured.image, captured_at=captured.captured_at, seq=captured.seq
            )
            self._frames += 1
            self._reads += reads
            self._markings += len(markings)
            self._inference_ms = (
                elapsed_ms if self._frames == 1 else 0.9 * self._inference_ms + 0.1 * elapsed_ms
            )
            self._judging.extend(finished)
        events = self._write(finished)
        self.send_held()
        return events

    def finish(self) -> list[PersonnelEvent]:
        """End every open track and judge it."""
        with self._lock:
            finished = self._tracker.flush()
            self._judging.extend(finished)
        return self._write(finished)

    def verdict(self, track: TrackedPerson) -> PersonVerdict:
        """Judge one track, ended or not, with the configured limits."""
        looks = self.settings.looks
        return judge_person(
            track.markings,
            summarize_looks(track.looks, threshold=looks.threshold, min_samples=looks.min_samples)
            if self._looks is not None
            else None,
            marked_frames=track.marked_frames,
            min_marked_frames=self.settings.min_marking_frames,
            looks_decide=looks.decide,
        )

    def _for_face(
        self, track: TrackedPerson, verdict: PersonVerdict, person_event: str | None = None
    ) -> dict[str, object] | None:
        """The ``police`` block for the face of ``track``'s person; see :func:`face_block`.

        Lettering read in an old box makes an event, but it may be on
        somebody who took the person's place, so it names no face.
        """
        sure = track.sure_marked_frames >= self.settings.min_marking_frames
        if verdict.reason == "markings" and not sure:
            return None
        return face_block(verdict, person_event)

    def police_for(self, at: float, x: float, y: float, *, final: bool = False) -> FaceLink:
        """What is known about the person whose box held the point ``(x, y)`` at time ``at``.

        The face worker calls this for a finished face, with the centre of
        its best detection as fractions of the frame and that frame's
        wall-clock time. While the person is still tracked the answer is
        unsettled and carries the verdict so far; once they have left it is
        settled with the final one, for :data:`LINK_MEMORY_S`. With several
        people whose head band holds the point, the one whose head is
        nearest it is taken (:meth:`vision.personnel.TrackedPerson.covers`).

        Args:
            at: Wall-clock time of the face.
            x: Horizontal centre of the face as a fraction of the frame width.
            y: Vertical centre as a fraction of the frame height.
            final: Treat a person still tracked as settled; the caller is
                stopping and will not ask again.
        """
        with self._lock:
            self._forget(self._clock())
            candidates: list[tuple[float, TrackedPerson, _Ended | None]] = []
            # A track being judged has left the tracker and is not yet among the
            # ended: it counts as open, or a face asked about meanwhile would
            # be told there is no such person.
            for track in (*self._tracker.open_tracks, *self._judging):
                distance = track.covers(at, x, y)
                if distance is not None:
                    candidates.append((distance, track, None))
            for gone in self._ended:
                distance = gone.track.covers(at, x, y)
                if distance is not None:
                    candidates.append((distance, gone.track, gone))
            if not candidates:
                return FaceLink(settled=True)
            _, track, ended = min(candidates, key=lambda c: c[0])
            if ended is not None:
                return FaceLink(settled=True, police=ended.police)
            return FaceLink(settled=final, police=self._for_face(track, self.verdict(track)))

    def _forget(self, now: float) -> None:
        self._ended = [e for e in self._ended if now - e.at <= LINK_MEMORY_S]

    def _remember(self, track: TrackedPerson, police: dict[str, object] | None) -> None:
        """Keep an ended person's path, not their pixels, for late faces."""
        track.forget_pixels()
        with self._lock:
            now = self._clock()
            self._forget(now)
            self._judging = [t for t in self._judging if t is not track]
            self._ended.append(_Ended(track=track, at=now, police=police))

    def _write(self, finished: list[TrackedPerson]) -> list[PersonnelEvent]:
        if self._reader_backend is None:
            with self._lock:
                self._judging.clear()
            return []
        events: list[PersonnelEvent] = []
        for track in finished:
            verdict = self.verdict(track)
            if not verdict.police:
                log.debug(
                    "person left frame, not police",
                    extra={
                        "camera": self.camera_id,
                        "track_id": track.track_id,
                        "hits": track.hits,
                    },
                )
                self._remember(track, None)
                continue
            try:
                event = self.store.write(
                    track,
                    verdict,
                    stream=self.config.stream,
                    model_versions=self.model_versions,
                    thresholds=self.thresholds,
                )
            except OSError:
                log.exception("personnel event write failed", extra={"camera": self.camera_id})
                # The verdict stands for the person's face even though the event is lost.
                self._remember(track, self._for_face(track, verdict))
                continue
            self._remember(track, self._for_face(track, verdict, event.event_id))
            events.append(event)
            with self._lock:
                self._events += 1
                self.last_police_at = self._clock()
            if self._spool is not None:
                self._spool.enqueue(event.directory)
            log.warning(
                "POLICE PERSONNEL: %s",
                ", ".join(verdict.markings) or verdict.reason,
                extra={
                    "camera": self.camera_id,
                    "event_id": event.event_id,
                    "track_id": track.track_id,
                    "reason": verdict.reason,
                    "score": round(verdict.score, 2),
                    "markings": list(verdict.markings),
                    "hits": track.hits,
                    "dir": str(event.directory),
                },
            )
            self._alert(event, verdict)
        return events

    def _alert(self, event: PersonnelEvent, verdict: PersonVerdict) -> None:
        """Send the event to the alert channels unless the camera's cooldown is running.

        As for vehicles: an event inside the cooldown is held in place of any
        held before it, and :meth:`send_held` sends the newest, with the
        count, once the cooldown ends. A line of officers walking past is so
        one message an interval, not one per person.
        """
        if self._alerts is None:
            return
        alert = PoliceAlert(
            camera_id=self.camera_id,
            camera_name=self.camera_name,
            location=self.location,
            seen_at=str(event.record["started_at"]),
            event_id=event.event_id,
            score=round(verdict.score, 4),
            reason=verdict.reason,
            markings=verdict.markings,
            label="person",
            url=f"{self._event_url}/event/{event.event_id}" if self._event_url else "",
            vehicle_image=event.directory / "person.jpg",
            of="person",
        )
        ready, superseded = self.cooldown.offer(
            alert, self._clock(), self.settings.alert_cooldown_s
        )
        if superseded:
            with self._lock:
                self._suppressed += 1
        if ready is None:
            log.info(
                "police personnel alert held back by the cooldown",
                extra={
                    "camera": self.camera_id,
                    "event_id": event.event_id,
                    "held": self.cooldown.held_count,
                },
            )
            return
        self._send(ready)

    def send_held(self, *, force: bool = False) -> bool:
        """Send the newest held alert once the cooldown has ended, or now with ``force``.

        Returns:
            Whether an alert was queued.
        """
        if self._alerts is None:
            return False
        held = self.cooldown.release(self._clock(), self.settings.alert_cooldown_s, force=force)
        if held is None:
            return False
        self._send(held)
        return True

    def _send(self, alert: PoliceAlert) -> None:
        assert self._alerts is not None  # noqa: S101 - callers check
        with self._lock:
            self._alerts_sent += 1
        self._alerts.enqueue(alert)
        log.info(
            "police personnel alert queued",
            extra={
                "camera": self.camera_id,
                "event_id": alert.event_id,
                "channels": self._alerts.channel_names,
                "suppressed": alert.suppressed,
                "delayed": alert.delayed,
            },
        )
