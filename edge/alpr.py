"""Plate recognition on the edge: analyse sampled frames, track, write events.

Everything stays on the local disk under ``<data_dir>/alpr/<camera_id>/``:
one directory per event holding the full frame, the plate crop, an
annotated frame and ``event.json``, plus an append-only ``events.jsonl``
and ``parked.db``, the cars known to be parked there.
Log lines carry ids and confidences, never the plate text.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from edge.alerts import Alert, AlertDispatcher
from edge.api_client import EventSpool
from edge.capture import CapturedFrame, FrameSampler, StreamReader
from edge.config import AlprConfig, GovernmentPlatesConfig, ZonesConfig
from edge.hotlist import HotlistHit, HotlistWatcher
from edge.parking_store import ParkedCarStore
from vision.alpr import FastAlprBackend, PlateBackend, PlateRead, PlateRecognizer
from vision.crops import crop, draw_box
from vision.govplates import (
    PlateClass,
    classify_plate,
    legend_image,
    plate_region,
    state_police_serial,
)
from vision.image import Frame, encode_jpeg
from vision.parking import Motion, ParkedRegistry
from vision.text import RapidOcrBackend, TextBackend, TextRead
from vision.tracking import CROP_PADDING, PlateTracker, TrackedPlate
from vision.zones import Zone, ZoneFilter

log = logging.getLogger(__name__)

BackendFactory = Callable[[AlprConfig], PlateBackend]
"""Builds the detector-plus-OCR backend; tests inject a fake."""

LegendFactory = Callable[[GovernmentPlatesConfig], TextBackend]
"""Builds the text reader for plate legends; tests inject a fake."""

MAX_LEGEND_READS = 12
"""Text lines kept on an event from the plate crop; a plate has a handful."""

SHORT_LEGEND_TTL_S = 60.0
"""A short serial confirmed as STATE POLICE and not seen for this long must be read again."""

EVENT_FILES = ("frame.jpg", "plate.jpg", "annotated.jpg", "event.json")
STATIONARY_AFTER = 3
"""Consecutive same-place reads of one text before its log lines drop to DEBUG."""
STATIONARY_TOLERANCE = 0.01
# A non-conforming read is logged at WARNING once per text per this interval.
REJECT_LOG_INTERVAL_S = 60.0
"""Centre movement, as a fraction of the frame, that still counts as the same place."""


def default_backend(config: AlprConfig) -> PlateBackend:
    """Build the fast-alpr backend named by ``config``."""
    return FastAlprBackend(config.detector_model, config.ocr_model, threads=config.onnx_threads)


def default_legend_backend(config: GovernmentPlatesConfig) -> TextBackend:
    """Build the RapidOCR reader that reads what is printed on a plate."""
    return RapidOcrBackend(min_confidence=config.min_text_confidence, threads=config.onnx_threads)


@dataclass(frozen=True)
class Legend:
    """What the text reader found on a plate crop, and the kind of plate that makes it."""

    plate_class: PlateClass
    reads: list[TextRead]
    police: bool
    """Whether the camera's config counts this kind as a police vehicle. Never true for a
    STATE POLICE legend over a serial that is not a troop letter and a car number."""

    @property
    def confirms_short_serial(self) -> bool:
        """True when a serial shorter than ``plate_rules.min_chars`` may be kept for this."""
        return self.plate_class.kind == "state_police" and self.plate_class.serial_fits

    def to_dict(self) -> dict[str, object]:
        """The event record's ``plate_class``."""
        return {
            **self.plate_class.to_dict(),
            "police": self.police,
            "reads": [
                {"text": r.text[:64], "confidence": round(r.confidence, 4)}
                for r in self.reads[:MAX_LEGEND_READS]
            ],
        }


@dataclass(frozen=True)
class PlateEvent:
    """A written event: its id, directory, and the JSON record."""

    event_id: str
    directory: Path
    record: dict[str, object]


class PlateEventStore:
    """Write plate events for one camera to disk.

    Args:
        root: The ``alpr`` directory under the agent's data dir.
        camera_id: Camera the events belong to.
        retention_days: Sets ``expires_at`` on each event.
    """

    def __init__(
        self,
        root: Path,
        camera_id: str,
        *,
        retention_days: int = 30,
    ) -> None:
        self.directory = root / camera_id
        self.events_file = self.directory / "events.jsonl"
        self.camera_id = camera_id
        self.retention_days = retention_days

    def write(
        self,
        track: TrackedPlate,
        *,
        stream: str,
        model_versions: dict[str, str],
        thresholds: dict[str, float],
        motion: str = "passing",
        hotlist_hits: list[dict[str, object]] | None = None,
        legend: Legend | None = None,
    ) -> PlateEvent:
        """Persist a finished track as one event.

        Args:
            track: The track with its best read and pixels.
            stream: Which stream the frames came from.
            model_versions: Recorded on the event for traceability.
            thresholds: Recorded on the event for traceability.
            motion: ``passing``, ``parked`` or ``departing``.
            hotlist_hits: Matches made before writing, stored with the event.
            legend: Set when the plate is a State Police or a public plate.

        Returns:
            The written event.
        """
        best = track.best
        event_id = str(uuid.uuid7())
        directory = self.directory / event_id
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "frame.jpg").write_bytes(encode_jpeg(best.frame, quality=90))
        (directory / "plate.jpg").write_bytes(encode_jpeg(best.crop, quality=95))
        annotated = draw_box(best.frame, best.read.box, best.read.text)
        (directory / "annotated.jpg").write_bytes(encode_jpeg(annotated, quality=85))
        record: dict[str, object] = {
            "event_id": event_id,
            "camera_id": self.camera_id,
            "kind": "vehicle",
            "motion": motion,
            "track_id": track.track_id,
            "started_at": _iso(track.started_at),
            "ended_at": _iso(track.ended_at),
            "stream": stream,
            "frame_seq": best.seq,
            "hits": track.hits,
            "plate": best.read.to_dict(),
            "reads": [r.to_dict() for r in track.reads],
            "crop_quality": round(best.quality, 2),
            "model_versions": model_versions,
            "thresholds": thresholds,
            "expires_at": _iso(
                track.ended_at + timedelta(days=self.retention_days).total_seconds()
            ),
            "hotlist_hits": hotlist_hits or [],
            **({"plate_class": legend.to_dict()} if legend is not None else {}),
            "files": {name: name for name in EVENT_FILES if name != "event.json"},
        }
        (directory / "event.json").write_text(json.dumps(record, indent=2))
        with self.events_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return PlateEvent(event_id=event_id, directory=directory, record=record)


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class AlprStats:
    """Counters for the metrics endpoint."""

    frames_analysed: int
    reads: int
    events: int
    inference_ms: float
    tracks_active: int
    ready: bool
    failed: bool
    ignored: int = 0
    rejected: int = 0
    parked_suppressed: int = 0
    parked_cars: int = 0
    government_plates: int = 0


class AlprWorker(threading.Thread):
    """Run plate recognition on sampled frames from one stream reader.

    Args:
        camera_id: For logs and the event store.
        config: ALPR settings.
        reader: Returns the reader to sample from, or ``None`` while it is not up.
        store: Where events are written.
        zones: Camera-level zones, merged with the ALPR-specific ones.
        hotlists: Hot list source; every event's plate is matched against it.
        alerts: Where hot list hits are sent.
        spool: Queue of events to send to the API; ``None`` keeps events local.
        parked_store: Where parked cars are kept across restarts; ``None``
            keeps them in memory only.
        camera_name: Human name for alerts.
        location: Camera location for alerts.
        backend_factory: Builds the detector and OCR; tests inject a fake.
        legend_factory: Builds the text reader that reads the legend on a
            plate crop (``alpr.government``); ``None`` names no plate's kind.
        clock: Monotonic clock for latency measurement.
    """

    def __init__(
        self,
        camera_id: str,
        config: AlprConfig,
        reader: Callable[[], StreamReader | None],
        store: PlateEventStore,
        *,
        zones: ZonesConfig | None = None,
        hotlists: HotlistWatcher | None = None,
        alerts: AlertDispatcher | None = None,
        spool: EventSpool | None = None,
        parked_store: ParkedCarStore | None = None,
        camera_name: str = "",
        location: str = "",
        backend_factory: BackendFactory = default_backend,
        legend_factory: LegendFactory | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name=f"alpr:{camera_id}", daemon=True)
        self._legend_factory = legend_factory if config.government.enabled else None
        self._legend_reader: TextBackend | None = None
        self._government_plates = 0
        self._short_legends: dict[str, tuple[Legend, float]] = {}
        """Short serials whose plate read STATE POLICE: the legend and when last seen."""
        self._last_short_read: float | None = None
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.location = location
        self.config = config
        self.store = store
        self._hotlists = hotlists
        self._alerts = alerts
        self._spool = spool
        self.hotlist_hits = 0
        self._ignored = 0
        self._rejected = 0
        self._rejected_log: dict[str, float] = {}
        self._parking = ParkedRegistry(
            min_move=config.parking.min_move,
            radius=config.parking.radius,
            memory_s=config.parking.memory_s,
        )
        self._parked_store = parked_store
        self._restore_parked()
        self._parked_suppressed = 0
        self._frame_width = 1
        self._reader = reader
        self._backend_factory = backend_factory
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._recognizer: PlateRecognizer | None = None
        self._tracker = PlateTracker(
            max_missed_frames=config.max_missed_frames,
            min_hits=config.min_hits,
            max_jump_fraction=config.max_jump_fraction,
            on_track_confirmed=self._log_track_confirmed,
        )
        self._zones = ZoneFilter(
            include=Zone(config.include_zone) if config.include_zone else None,
            exclude=[Zone(z) for z in config.exclude_zones],
        )
        if zones is not None:
            self._zones = ZoneFilter(
                include=self._zones.include or (Zone(zones.include) if zones.include else None),
                exclude=[*self._zones.exclude, *(Zone(z) for z in zones.exclude)],
            )
        self._stationary: dict[str, tuple[float, float, int]] = {}
        self.last_vehicle_at: float | None = None
        """Monotonic time a confirmed plate track was last seen in frame."""
        self._sampler = FrameSampler(config.every_nth_frame)
        self._frames = 0
        self._reads = 0
        self._events = 0
        self._inference_ms = 0.0
        self._failed = False

    def stats(self) -> AlprStats:
        """Snapshot of the counters."""
        with self._lock:
            return AlprStats(
                frames_analysed=self._frames,
                reads=self._reads,
                events=self._events,
                inference_ms=self._inference_ms,
                tracks_active=self._tracker.active,
                ready=self._recognizer is not None,
                failed=self._failed,
                ignored=self._ignored,
                rejected=self._rejected,
                parked_suppressed=self._parked_suppressed,
                parked_cars=self._parking.parked_count,
                government_plates=self._government_plates,
            )

    def stop(self, timeout: float | None = 30.0) -> None:
        """Stop, flushing open tracks to disk first.

        Args:
            timeout: Seconds to wait for the thread.
        """
        self._stop.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def run(self) -> None:
        """Load models, then sample and analyse frames until stopped."""
        if not self._load():
            return
        while not self._stop.is_set():
            latest = self._sampler.next(self._reader())
            if latest is None:
                self._stop.wait(0.02)
                continue
            self.process(latest)
        self.finish()

    def _load(self) -> bool:
        try:
            backend = self._backend_factory(self.config)
        except Exception:  # pylint: disable=broad-exception-caught
            # A missing model or a broken ONNX runtime must not take the
            # capture threads down with it; the metrics show the failure.
            log.exception("ALPR backend failed to load", extra={"camera": self.camera_id})
            with self._lock:
                self._failed = True
            return False
        recognizer = PlateRecognizer(
            backend,
            min_detection_confidence=self.config.min_detection_confidence,
            min_ocr_confidence=self.config.min_ocr_confidence,
            rules=self.config.plate_rules.rules(),
            detector_model=self.config.detector_model,
            ocr_model=self.config.ocr_model,
            short_serial=state_police_serial if self._load_legend_reader() else None,
        )
        with self._lock:
            self._recognizer = recognizer
        log.info(
            "ALPR ready",
            extra={"camera": self.camera_id, "models": recognizer.model_versions},
        )
        return True

    def _load_legend_reader(self) -> bool:
        if self._legend_factory is None:
            return False
        try:
            self._legend_reader = self._legend_factory(self.config.government)
        except Exception:  # pylint: disable=broad-exception-caught
            # Plates are still read without it; only their kind goes unnamed.
            log.exception("plate legend reader failed to load", extra={"camera": self.camera_id})
            return False
        return True

    def _read_legend(self, frame: Frame, read: PlateRead) -> Legend | None:
        """Read what is printed on the plate ``read`` found in ``frame`` and name its kind."""
        reader = self._legend_reader
        if reader is None:
            return None
        government = self.config.government
        plate = crop(frame, read.box, CROP_PADDING)
        image = legend_image(plate, government.crop_width)
        try:
            reads = reader.read(image)
        except Exception:  # pylint: disable=broad-exception-caught
            # One crop the reader chokes on must not cost the plate event.
            log.exception("plate legend not read", extra={"camera": self.camera_id})
            return None
        height, width = frame.shape[:2]
        scale = image.shape[1] / plate.shape[1] if plate.shape[1] else 1.0
        plate_class = classify_plate(
            read.text,
            reads,
            serial_confidence=read.ocr_confidence,
            public_serial_alone=government.public_serial_alone,
            plate_box=plate_region(read.box, width, height, CROP_PADDING, scale),
        )
        if plate_class is None:
            return None
        # STATE POLICE over a serial of another format is more likely a plate
        # frame or a sticker on an ordinary plate than a marked unit: name it,
        # but do not call it police.
        police = plate_class.kind in government.police and (
            plate_class.kind != "state_police" or plate_class.serial_fits
        )
        return Legend(plate_class, reads, police=police)

    def _confirm_short(
        self, recognizer: PlateRecognizer, captured: CapturedFrame
    ) -> list[PlateRead]:
        """The too-short reads of this frame whose plate reads STATE POLICE.

        A State Police serial is a troop letter and a car number, shorter
        than ``plate_rules.min_chars``; so is a fragment of any other plate.
        The legend tells them apart, and the rest are rejected as before.

        The text reader is slow and fragments are common, so it runs on few
        of them: reads outside the zones are rejected unread, a serial
        already confirmed is kept without another read, and of the rest at
        most one, the largest, is read every ``short_read_interval_s``.
        """
        now = captured.captured_at
        self._short_legends = {
            text: entry
            for text, entry in self._short_legends.items()
            if now - entry[1] <= SHORT_LEGEND_TTL_S
        }
        height, width = captured.image.shape[:2]
        kept: list[PlateRead] = []
        unconfirmed: list[PlateRead] = []
        for read in recognizer.short:
            entry = self._short_legends.get(read.normalized)
            if entry is not None and self._zones.allows(read.box, width, height):
                self._short_legends[read.normalized] = (entry[0], now)
                kept.append(read)
            else:
                unconfirmed.append(read)
        candidate = self._short_candidate(unconfirmed, now, width, height)
        if candidate is not None:
            self._last_short_read = now
            legend = self._read_legend(captured.image, candidate)
            if legend is not None and legend.confirms_short_serial:
                self._short_legends[candidate.normalized] = (legend, now)
                kept.append(candidate)
                unconfirmed.remove(candidate)
        for read in unconfirmed:
            reason = f"too short ({len(read.text)} < {recognizer.rules.min_chars})"
            self._log_rejected(read.text, reason, captured.seq)
        return kept

    def _short_candidate(
        self, reads: list[PlateRead], now: float, width: int, height: int
    ) -> PlateRead | None:
        """The short read to spend a legend read on this frame, if any is due."""
        interval = self.config.government.short_read_interval_s
        if self._last_short_read is not None and now - self._last_short_read < interval:
            return None
        inside = [r for r in reads if self._zones.allows(r.box, width, height)]
        return max(inside, key=lambda r: r.box.area, default=None)

    def _track_legend(self, track: TrackedPlate) -> tuple[Legend | None, bool]:
        """The legend for a finished track's event, and whether the event is written at all.

        A track whose best read is a short serial carries the legend that
        confirmed it, so it is not read again. If that legend is gone, the
        best crop is read once more, and a short serial whose plate does
        not read STATE POLICE is not written: it would bypass ``min_chars``.
        """
        best = track.best.read
        carried = None
        for summary in track.reads:
            entry = self._short_legends.pop(summary.normalized, None)
            if entry is not None and (carried is None or summary.normalized == best.normalized):
                carried = entry[0]
        if len(best.text) >= self.config.plate_rules.min_chars:
            return self._read_legend(track.best.frame, best), True
        legend = carried or self._read_legend(track.best.frame, best)
        if legend is None or not legend.confirms_short_serial:
            return None, False
        return legend, True

    def process(self, captured: CapturedFrame) -> list[PlateEvent]:  # pylint: disable=too-many-locals
        """Analyse one frame: recognise, track, and write any ended tracks.

        Args:
            captured: The sampled frame.

        Returns:
            Events written on this call.
        """
        recognizer = self._recognizer
        if recognizer is None:
            return []
        started = self._clock()
        height, width = captured.image.shape[:2]
        self._frame_width = width
        reads = []
        matcher = self._hotlists.matcher() if self._hotlists is not None else None
        recognized = recognizer.recognize(captured.image)
        for text, reason in recognizer.rejected:
            self._log_rejected(text, reason, captured.seq)
        # Before the zone check below, which then drops nothing it adds.
        recognized += self._confirm_short(recognizer, captured)
        for read in recognized:
            if not self._zones.allows(read.box, width, height):
                log.debug(
                    "plate read ignored, outside zones",
                    extra={
                        "camera": self.camera_id,
                        "seq": captured.seq,
                        "text": self._plate_field(read.text),
                    },
                )
                continue
            entry = matcher.ignored(read.normalized) if matcher is not None else None
            if entry is not None:
                self._ignored += 1
                log.debug(
                    "plate read ignored, on ignore list",
                    extra={
                        "camera": self.camera_id,
                        "seq": captured.seq,
                        "text": self._plate_field(read.text),
                        "entry": entry,
                    },
                )
                continue
            reads.append(read)
        elapsed_ms = (self._clock() - started) * 1000
        log.debug(
            "alpr frame analysed",
            extra={
                "camera": self.camera_id,
                "seq": captured.seq,
                "plates": len(reads),
                "inference_ms": round(elapsed_ms, 1),
            },
        )
        seen_now: set[str] = set()
        for read in reads:
            seen_now.add(read.normalized)
            # A sign or a parked car produces the same read in the same place
            # frame after frame; log it a few times, then only at DEBUG.
            level = logging.DEBUG if self._is_stationary(read, width, height) else logging.INFO
            log.log(
                level,
                "plate detected",
                extra={
                    "camera": self.camera_id,
                    "seq": captured.seq,
                    "text": self._plate_field(read.text),
                    "ocr_confidence": round(read.ocr_confidence, 3),
                    "detection_confidence": round(read.detection_confidence, 3),
                    "box": f"{read.box.x1},{read.box.y1}-{read.box.x2},{read.box.y2}",
                    "size": f"{read.box.width}x{read.box.height}",
                },
            )
        self._stationary = {k: v for k, v in self._stationary.items() if k in seen_now}
        with self._lock:
            finished = self._tracker.update(
                reads, captured.image, captured_at=captured.captured_at, seq=captured.seq
            )
            self._frames += 1
            self._reads += len(reads)
            if self._tracker.confirmed_active:
                self.last_vehicle_at = self._clock()
            # Exponential moving average so the metric is stable at a glance.
            self._inference_ms = (
                elapsed_ms if self._frames == 1 else 0.9 * self._inference_ms + 0.1 * elapsed_ms
            )
        return self._write(finished)

    def finish(self) -> list[PlateEvent]:
        """End every open track and write its event."""
        with self._lock:
            finished = self._tracker.flush()
        return self._write(finished)

    def _write(self, finished: list[TrackedPlate]) -> list[PlateEvent]:
        if self._recognizer is None:
            return []
        events: list[PlateEvent] = []
        for track in finished:
            motion = self._classify_motion(track)
            if motion is None:
                self._parked_suppressed += 1
                log.debug(
                    "parked car still in place, no new event",
                    extra={
                        "camera": self.camera_id,
                        "track_id": track.track_id,
                        "text": self._plate_field(track.best.read.text),
                    },
                )
                continue
            legend, keep = self._track_legend(track)
            if not keep:
                reason = "short serial without a STATE POLICE legend"
                self._log_rejected(track.best.read.text, reason, track.best.seq)
                continue
            hits = self._match_hotlists(track)
            try:
                event = self.store.write(
                    track,
                    stream=self.config.stream,
                    model_versions=self._recognizer.model_versions,
                    thresholds=self._recognizer.thresholds,
                    motion=motion.value,
                    hotlist_hits=[h.record for h in hits],
                    legend=legend,
                )
            except OSError:
                log.exception("plate event write failed", extra={"camera": self.camera_id})
                continue
            events.append(event)
            with self._lock:
                self._events += 1
                self._government_plates += legend is not None
            if self._spool is not None:
                self._spool.enqueue(event.directory)
            self._alert_hotlists(track, event, hits)
            texts = sorted({r.text for r in track.reads})
            log.info(
                "plate event (%s): best read chosen",
                motion.value,
                extra={
                    "camera": self.camera_id,
                    "event_id": event.event_id,
                    "track_id": track.track_id,
                    "motion": motion.value,
                    "text": self._plate_field(track.best.read.text),
                    "all_reads": [self._plate_field(t) for t in texts],
                    "hits": track.hits,
                    "ocr_confidence": round(track.best.read.ocr_confidence, 3),
                    "duration_s": round(track.ended_at - track.started_at, 1),
                    **({"plate_class": legend.plate_class.kind} if legend else {}),
                    "dir": str(event.directory),
                },
            )
        if finished:
            self._save_parked()
        return events

    def _restore_parked(self) -> None:
        if self._parked_store is None:
            return
        try:
            cars = self._parked_store.load()
        except sqlite3.Error, OSError:
            # Without the saved cars each parked car is reported once more.
            log.exception("parked cars not restored", extra={"camera": self.camera_id})
            return
        self._parking.restore(cars)
        log.info("parked cars restored", extra={"camera": self.camera_id, "cars": len(cars)})

    def _save_parked(self) -> None:
        if self._parked_store is None:
            return
        try:
            self._parked_store.save(self._parking.cars)
        except sqlite3.Error, OSError:
            log.exception("parked cars not saved", extra={"camera": self.camera_id})

    def _classify_motion(self, track: TrackedPlate) -> Motion | None:
        first, last = track.first_box, track.last_box
        if first is None or last is None:
            return Motion.PASSING
        width = max(1, self._frame_width)
        height = max(1, int(width * 9 / 16))
        start = ((first.x1 + first.x2) / 2 / width, (first.y1 + first.y2) / 2 / height)
        end = ((last.x1 + last.x2) / 2 / width, (last.y1 + last.y2) / 2 / height)
        return self._parking.classify(
            track.best.read.normalized,
            start,
            end,
            started_at=track.started_at,
            ended_at=track.ended_at,
        )

    def _match_hotlists(self, track: TrackedPlate) -> list[HotlistHit]:
        if self._hotlists is None:
            return []
        return self._hotlists.matcher().match(track.best.read.normalized)

    def _alert_hotlists(
        self, track: TrackedPlate, event: PlateEvent, hits: list[HotlistHit]
    ) -> None:
        read = track.best.read
        channels = self._alerts.channel_names if self._alerts else []
        for hit in hits:
            self.hotlist_hits += 1
            log.warning(
                "HOT LIST HIT: plate %s matched '%s' on list '%s'",
                self._plate_field(read.text),
                hit.plate,
                hit.hotlist,
                extra={
                    "camera": self.camera_id,
                    "event_id": event.event_id,
                    "hotlist": hit.hotlist,
                    "note": hit.note,
                    "channels": channels,
                },
            )
            if self._alerts is not None:
                self._alerts.enqueue(
                    Alert(
                        hotlist=hit.hotlist,
                        note=hit.note,
                        plate=read.text,
                        matched_plate=hit.plate,
                        camera_id=self.camera_id,
                        camera_name=self.camera_name,
                        location=self.location,
                        seen_at=str(event.record["started_at"]),
                        event_id=event.event_id,
                        confidence=read.ocr_confidence,
                        plate_image=event.directory / "plate.jpg",
                    )
                )

    def _log_track_confirmed(self, track: TrackedPlate) -> None:
        log.info(
            "plate track confirmed: seen in %d consecutive frames, tracking",
            track.hits,
            extra={
                "camera": self.camera_id,
                "track_id": track.track_id,
                "text": self._plate_field(track.best.read.text),
                "ocr_confidence": round(track.best.read.ocr_confidence, 3),
            },
        )

    def _log_rejected(self, text: str, reason: str, seq: int) -> None:
        """Warn once per text per minute; the same sign every frame is not news."""
        self._rejected += 1
        now = self._clock()
        last = self._rejected_log.get(text)
        level = (
            logging.DEBUG
            if last is not None and now - last < REJECT_LOG_INTERVAL_S
            else logging.WARNING
        )
        if level == logging.WARNING:
            self._rejected_log[text] = now
        log.log(
            level,
            "non-conforming plate read rejected: %s",
            reason,
            extra={"camera": self.camera_id, "seq": seq, "text": self._plate_field(text)},
        )

    def _is_stationary(self, read: PlateRead, width: int, height: int) -> bool:
        cx = (read.box.x1 + read.box.x2) / 2 / width
        cy = (read.box.y1 + read.box.y2) / 2 / height
        px, py, count = self._stationary.get(read.normalized, (cx, cy, 0))
        moved = abs(cx - px) > STATIONARY_TOLERANCE or abs(cy - py) > STATIONARY_TOLERANCE
        count = 1 if moved else count + 1
        self._stationary[read.normalized] = (cx, cy, count)
        if count == STATIONARY_AFTER:
            log.info(
                "plate not moving, muting further reads of it to DEBUG",
                extra={"camera": self.camera_id, "text": self._plate_field(read.text)},
            )
        return count >= STATIONARY_AFTER

    def _plate_field(self, text: str) -> str:
        if self.config.log_plate_text:
            return text
        return f"<{len(text)} chars>"
