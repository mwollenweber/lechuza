"""Police vehicle detection on the edge: lettering, lights and looks on vehicle boxes.

The sub-stream detector says where vehicles are; this worker cuts those
regions out of the chosen stream (the main stream, for resolution), reads
the lettering on each with the scene text reader, measures the blue and red
on the roof, scores how much the crop looks like a police unit when the
appearance signal is on (``vision.appearance``), and tracks the vehicle
across frames. When a track ends the evidence is judged
(``vision.police.judge``) and, for a police vehicle, one event is written
with the best crop and up to three more pictures of the pass. The best is
the view in which the vehicle itself is sharpest, whole and largest
(``vision.crops.subject_quality``), a frame the lettering was read in
first. Only a configured word read on the vehicle or flashing
blue lights make one; the appearance score is recorded on such an event as
evidence and never makes one. A vehicle that is not police leaves no record.
Everything stays local until the uplink sends it; with ``police.alert``
on, the event also goes to the alert channels, at most one per
``alert_cooldown_s`` per camera; the newest event the cooldown held is
sent, with the count, when it ends.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from edge.alerts import AlertDispatcher, PoliceAlert
from edge.api_client import EventSpool
from edge.capture import CapturedFrame, FrameSampler, StreamReader
from edge.config import PoliceConfig, ZonesConfig
from edge.detect import DetectionWorker
from edge.turns import CameraTurns
from vision.alpr import Box
from vision.appearance import (
    MODELS,
    AppearanceBackend,
    ClipAppearance,
    ClipImageEmbedder,
    LinearHead,
    bundled_head_path,
)
from vision.crops import crop, draw_box
from vision.image import Frame, encode_jpeg, resize_to_width
from vision.objects import ObjectDetection
from vision.police import (
    LAMP_BLUE_HUE,
    LAMP_SATURATION,
    MAX_READ_CHARS,
    LightSample,
    Observation,
    TrackedVehicle,
    VehicleTracker,
    Verdict,
    find_markings,
    judge,
    light_sample,
    reads_inside,
    summarize_appearance,
    summarize_lights,
)
from vision.text import RapidOcrBackend, TextBackend, TextRead
from vision.zones import Zone, ZoneFilter

log = logging.getLogger(__name__)

TextBackendFactory = Callable[[PoliceConfig], TextBackend]
AppearanceBackendFactory = Callable[[PoliceConfig], AppearanceBackend | None]
EVENT_FILES = ("vehicle.jpg", "frame.jpg", "annotated.jpg", "event.json")
MORE_PICTURES = ("vehicle-2.jpg", "vehicle-3.jpg", "vehicle-4.jpg")
"""File names of the other pictures kept of a pass, best first; ``vehicle.jpg`` is the best."""
REASON_LABELS = {"lights": "POLICE lights"}
"""What the annotated frame says for a verdict without a read word."""


def default_text_backend(config: PoliceConfig) -> TextBackend:
    """Build the RapidOCR reader with the config's threshold and thread count."""
    return RapidOcrBackend(min_confidence=config.min_text_confidence, threads=config.onnx_threads)


def default_appearance_backend(config: PoliceConfig) -> AppearanceBackend | None:
    """Load the pinned encoder and the head when ``police.appearance`` is on; else ``None``.

    Raises:
        ModelFileError: The encoder is not on disk or is not the pinned file;
            ``edge fetch-models`` puts it there.
    """
    settings = config.appearance
    if not settings.enabled:
        return None
    spec = MODELS[settings.model]
    head = LinearHead.load(settings.head or bundled_head_path(settings.model))
    embedder = ClipImageEmbedder(spec, settings.model_path(), threads=config.onnx_threads)
    return ClipAppearance(embedder, head)


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class PoliceEvent:
    """A written police vehicle event."""

    event_id: str
    directory: Path
    record: dict[str, object]


class PoliceEventStore:
    """Write police vehicle events for one camera to disk.

    Args:
        root: The ``police`` directory under the agent's data dir.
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
        track: TrackedVehicle,
        verdict: Verdict,
        *,
        stream: str,
        model_versions: dict[str, str],
        thresholds: dict[str, float],
    ) -> PoliceEvent:
        """Persist a finished track as one vehicle event carrying the police verdict.

        ``vehicle.jpg`` is the best view of the pass; up to three more, taken
        at other moments of it, are written beside it (:data:`MORE_PICTURES`).
        """
        best = track.best
        event_id = str(uuid.uuid7())
        directory = self.directory / event_id
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "vehicle.jpg").write_bytes(encode_jpeg(best.crop, quality=92))
        (directory / "frame.jpg").write_bytes(encode_jpeg(best.frame, quality=90))
        label = (
            " ".join(("POLICE", *verdict.markings))
            if verdict.markings
            else REASON_LABELS.get(verdict.reason, "POLICE")
        )
        annotated = draw_box(best.frame, best.detection.box, label)
        (directory / "annotated.jpg").write_bytes(encode_jpeg(annotated, quality=85))
        pictures = self._write_pictures(directory, track)
        record: dict[str, object] = {
            "event_id": event_id,
            "camera_id": self.camera_id,
            "kind": "vehicle",
            "motion": "passing",
            "track_id": track.track_id,
            "started_at": _iso(track.started_at),
            "ended_at": _iso(track.ended_at),
            "stream": stream,
            "frame_seq": best.seq,
            "hits": track.hits,
            "pictures": pictures,
            "police": {
                **verdict.to_dict(),
                "reads": [
                    {"text": r.text[:MAX_READ_CHARS], "confidence": round(r.confidence, 4)}
                    for r in track.reads
                ],
                "vehicle": {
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
            "files": {
                name: name
                for name in (*EVENT_FILES, *(str(p["file"]) for p in pictures[1:]))
                if name != "event.json"
            },
        }
        (directory / "event.json").write_text(json.dumps(record, indent=2))
        with self.events_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return PoliceEvent(event_id=event_id, directory=directory, record=record)

    @staticmethod
    def _write_pictures(directory: Path, track: TrackedVehicle) -> list[dict[str, object]]:
        """Write the other pictures kept of the pass; describe them all, the best first."""
        best = track.best
        shots = [("vehicle.jpg", best.seq, best.captured_at, best.quality)]
        for name, shot in zip(MORE_PICTURES, track.alternates, strict=False):
            (directory / name).write_bytes(encode_jpeg(shot.crop, quality=92))
            shots.append((name, shot.seq, shot.captured_at, shot.quality))
        return [
            {
                "file": name,
                "frame_seq": seq,
                "captured_at": _iso(captured_at),
                "quality": round(quality, 2),
            }
            for name, seq, captured_at, quality in shots
        ]


class AlertCooldown:
    """One camera's police alert cooldown and the alert it holds.

    The agent keeps one per camera and hands it to each police worker it
    builds for that camera, so turning a camera off and on in the registry
    does not restart the cooldown and page again for a unit still parked in
    view. It does not survive the agent restarting.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_alert_at: float | None = None
        self._held: PoliceAlert | None = None
        """The newest alert the cooldown held, sent when it ends."""
        self._held_count = 0
        """Events held since the last alert, :attr:`_held` among them."""

    @property
    def held_count(self) -> int:
        """Events held since the last alert."""
        with self._lock:
            return self._held_count

    def offer(
        self, alert: PoliceAlert, now: float, cooldown_s: float
    ) -> tuple[PoliceAlert | None, bool]:
        """Pass ``alert`` if the cooldown is over, else hold it in place of the one held.

        Returns:
            The alert to send now, carrying the count of the events held
            before it, or ``None`` when it is held; and whether an alert
            that was held will now never be sent.
        """
        with self._lock:
            superseded = self._held is not None
            if self._cooling(now, cooldown_s):
                self._held = alert
                self._held_count += 1
                return None, superseded
            earlier = self._held_count
            self._sent(now)
        return replace(alert, suppressed=earlier), superseded

    def release(self, now: float, cooldown_s: float, *, force: bool = False) -> PoliceAlert | None:
        """The held alert, marked delayed, once the cooldown is over (or now with ``force``)."""
        with self._lock:
            held = self._held
            if held is None or (not force and self._cooling(now, cooldown_s)):
                return None
            earlier = self._held_count - 1
            self._sent(now)
        return replace(held, suppressed=earlier, delayed=True)

    def _cooling(self, now: float, cooldown_s: float) -> bool:
        last = self._last_alert_at
        return last is not None and now - last < cooldown_s

    def _sent(self, now: float) -> None:
        self._last_alert_at = now
        self._held = None
        self._held_count = 0


@dataclass(frozen=True)
class PoliceStats:
    """Counters for the metrics endpoint."""

    frames_analysed: int
    crops_read: int
    reads: int
    markings: int
    appearance_scored: int
    """Crops run through the appearance encoder."""
    events: int
    alerts: int
    """Alerts handed to the dispatcher."""
    alerts_suppressed: int
    """Events the cooldown held and then dropped for a newer one: never sent on their own.

    With ``alerts`` and the one alert possibly still held, it adds up to the
    events that could alert."""
    inference_ms: float
    tracks_active: int
    ready: bool
    failed: bool


def _describe(verdict: Verdict) -> str:
    if verdict.markings:
        return ", ".join(verdict.markings)
    return "flashing blue lights"


class PoliceWorker(threading.Thread):
    """Read lettering and lights on the vehicles of sampled frames; one event per police vehicle.

    Args:
        camera_id: For logs and the event store.
        config: Police detection settings.
        zones: Camera zones; a vehicle outside them is ignored.
        reader: Returns the reader of the analysed stream, or ``None``.
        vehicles: The detection worker, for where vehicles are.
        store: Where events are written.
        spool: Queue of events to send; ``None`` keeps events local.
        alerts: Where police events are sent when ``config.alert`` is on.
        camera_name: Human name for alerts.
        location: Camera location for alerts.
        event_url: Base of the event pages linked from alerts; empty for no link.
        cooldown: The camera's alert cooldown, kept by the agent across rebuilt
            workers; a fresh one when omitted.
        backend_factory: Builds the text reader; tests inject a fake.
        appearance_factory: Builds the appearance scorer, or ``None`` when
            ``police.appearance`` is off; tests inject a fake.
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
        vehicles: DetectionWorker | None,
        store: PoliceEventStore,
        spool: EventSpool | None = None,
        alerts: AlertDispatcher | None = None,
        camera_name: str = "",
        location: str = "",
        event_url: str = "",
        cooldown: AlertCooldown | None = None,
        backend_factory: TextBackendFactory = default_text_backend,
        appearance_factory: AppearanceBackendFactory = default_appearance_backend,
        turns: CameraTurns | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name=f"police:{camera_id}", daemon=True)
        self._turns = turns if turns is not None else CameraTurns()
        self.camera_id = camera_id
        self.config = config
        self.store = store
        self._alerts = alerts if config.alert else None
        self.camera_name = camera_name
        self.location = location
        self._event_url = event_url.rstrip("/")
        self._zones = ZoneFilter(
            include=Zone(zones.include) if zones.include else None,
            exclude=[Zone(z) for z in zones.exclude],
        )
        self._reader = reader
        self._vehicles = vehicles
        self._spool = spool
        self._backend_factory = backend_factory
        self._appearance_factory = appearance_factory
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._reader_backend: TextBackend | None = None
        self._appearance: AppearanceBackend | None = None
        self._tracker = VehicleTracker(
            max_missed_frames=config.max_missed_frames,
            min_hits=config.min_hits,
            max_jump_fraction=config.max_jump_fraction,
            on_track_confirmed=self._log_confirmed,
        )
        self._sampler = FrameSampler(config.every_nth_frame)
        self._frames = 0
        self._crops = 0
        self._reads = 0
        self._markings = 0
        self._appearance_scored = 0
        self._events = 0
        self._alerts_sent = 0
        self._suppressed = 0
        """Held events dropped for a newer one, ever; a counter for the metrics."""
        self.cooldown = cooldown if cooldown is not None else AlertCooldown()
        self._inference_ms = 0.0
        self._failed = False
        self.last_police_at: float | None = None
        """Monotonic time a police vehicle event was last written."""

    @property
    def model_versions(self) -> dict[str, str]:
        """What produced the verdicts, recorded on every event."""
        backend = self._reader_backend
        versions = dict(getattr(backend, "model_versions", {})) if backend is not None else {}
        versions.setdefault("text_reader", type(backend).__name__ if backend else "none")
        if self._appearance is not None:
            versions.update(getattr(self._appearance, "model_versions", {}))
            versions.setdefault("appearance_encoder", type(self._appearance).__name__)
        if self._vehicles is not None:
            versions["object_detector"] = self._vehicles.config.model
        return versions

    @property
    def thresholds(self) -> dict[str, float]:
        """Limits in effect, recorded on every event."""
        lights = self.config.lights
        limits = {
            "min_text_confidence": self.config.min_text_confidence,
            "min_marking_frames": float(self.config.min_marking_frames),
            "min_vehicle_px": float(self.config.min_vehicle_px),
            "lights_min_value": float(lights.min_value),
            "lights_min_saturation": float(lights.min_saturation),
            "lights_min_blue_hue": float(lights.min_blue_hue),
            "lights_max_blue_hue": float(lights.max_blue_hue),
            "lights_min_fraction": lights.min_fraction,
            "lights_flash_ratio": lights.flash_ratio,
            "lights_min_samples": float(lights.min_samples),
            "lights_min_swings": float(lights.min_swings),
            "lights_flash_window": float(lights.flash_window),
            "lights_min_bar_fraction": lights.min_bar_fraction,
            "lights_min_red_fraction": lights.min_red_fraction,
        }
        if self._appearance is not None:
            limits["appearance_threshold"] = self.config.appearance.threshold
            limits["appearance_min_samples"] = float(self.config.appearance.min_samples)
        return limits

    def stats(self) -> PoliceStats:
        """Snapshot of the counters."""
        with self._lock:
            return PoliceStats(
                frames_analysed=self._frames,
                crops_read=self._crops,
                reads=self._reads,
                markings=self._markings,
                appearance_scored=self._appearance_scored,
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
            appearance = self._appearance_factory(self.config)
        except Exception:  # pylint: disable=broad-exception-caught
            # The operator turned the signal on and its encoder is not there (or
            # is not the pinned file): say so and stop, rather than run without it.
            log.exception(
                "appearance encoder failed to load; run `edge fetch-models`",
                extra={"camera": self.camera_id, "model": self.config.appearance.model},
            )
            with self._lock:
                self._failed = True
            return False
        with self._lock:
            self._reader_backend = backend
            self._appearance = appearance
        log.info(
            "police detection ready",
            extra={
                "camera": self.camera_id,
                "models": self.model_versions,
                "markings": self.config.markings,
                "appearance": appearance is not None,
            },
        )
        self._warn_of_loose_lights()
        return True

    def _warn_of_loose_lights(self) -> None:
        """Say so when the site's colour limits let through more than a lamp's blue.

        A site file copied from ``edge.example.yaml`` before 2026-12-07 sets
        ``min_saturation: 110``, and one copied before 2026-12-14 sets
        ``max_blue_hue: 135``, which takes in the violet of a Lyft sign. A value
        in the file wins over the default.
        """
        lights = self.config.lights
        floors = (
            ("min_saturation", lights.min_saturation, LAMP_SATURATION),
            ("min_blue_hue", lights.min_blue_hue, LAMP_BLUE_HUE[0]),
        )
        loose = {
            name: {"set": value, "default": default}
            for name, value, default in floors
            if value < default
        }
        if lights.max_blue_hue > LAMP_BLUE_HUE[1]:
            loose["max_blue_hue"] = {"set": lights.max_blue_hue, "default": LAMP_BLUE_HUE[1]}
        if loose:
            log.warning(
                "police.lights colour limits are looser than a lamp's blue: the sky mirrored "
                "in glass or the violet of a Lyft sign can count as lights; take the settings "
                "out of the site's edge.yaml to get the defaults",
                extra={"camera": self.camera_id, "limits": loose},
            )

    def vehicle_regions(self, width: int, height: int) -> list[ObjectDetection]:
        """Vehicle boxes from the detector, scaled to the analysed frame and inside the zones."""
        if self._vehicles is None:
            return []
        latest = self._vehicles.latest_objects("vehicle")
        if latest is None:
            return []
        src_w, src_h, vehicles = latest
        sx, sy = width / max(1, src_w), height / max(1, src_h)
        regions: list[ObjectDetection] = []
        for vehicle in vehicles:
            b = vehicle.box
            scaled = Box(int(b.x1 * sx), int(b.y1 * sy), int(b.x2 * sx), int(b.y2 * sy)).clamp(
                width, height
            )
            if scaled.area == 0 or not self._zones.allows(scaled, width, height):
                continue
            regions.append(
                ObjectDetection(
                    category=vehicle.category,
                    label=vehicle.label,
                    confidence=vehicle.confidence,
                    box=scaled,
                )
            )
        return regions

    def observe(  # pylint: disable=too-many-locals
        self, image: Frame, vehicle: ObjectDetection, *, current: bool = True
    ) -> Observation:
        """Read the lettering, measure the lights and score the looks of one vehicle.

        The crop is padded for context, but only lines whose centre lies on
        the vehicle itself count: a sign or a parked unit beside it is not
        its lettering.

        With an old box (``current`` false) only the lettering is read. It
        names a police unit whichever vehicle is in the box by now. Lights
        and looks are judged over a track's frames, and different vehicles
        passing through one old box would look like one that flashes; a
        ride-hail sign would clear another vehicle's lights.
        """
        padding = self.config.vehicle_padding
        height, width = image.shape[:2]
        cut = crop(image, vehicle.box, padding)
        region = vehicle.box.expand(padding, width, height) if padding else vehicle.box
        b = vehicle.box
        on_vehicle = Box(b.x1 - region.x1, b.y1 - region.y1, b.x2 - region.x1, b.y2 - region.y1)
        large_enough = min(vehicle.box.width, vehicle.box.height) >= self.config.min_vehicle_px
        # The roof band is measured on the box itself: the padding above it is
        # sky or background, and its share of the band changes as the box moves.
        # A vehicle too small to read gives no sample: its band is a few pixels.
        light = self.light(crop(image, vehicle.box)) if large_enough and current else None
        reads: list[TextRead] = []
        appearance: float | None = None
        reader = self._reader_backend
        if reader is not None and large_enough:
            reads = self._read(reader, cut, on_vehicle)
            with self._lock:
                self._crops += 1
            if self._appearance is not None and current:
                appearance = self._appearance.score(cut)
                with self._lock:
                    self._appearance_scored += 1
        return Observation(
            detection=vehicle,
            crop=cut,
            reads=reads,
            markings=find_markings(reads, self.config.markings),
            light=light,
            appearance=appearance,
            subject=on_vehicle,
            signs=find_markings(reads, self.config.lights.unless) if current else [],
            current=current,
        )

    def _read(self, reader: TextBackend, cut: Frame, on_vehicle: Box) -> list[TextRead]:
        """Read the padded crop ``cut`` and keep the lines centred on ``on_vehicle`` in it."""
        shrunk = resize_to_width(cut, self.config.max_crop_width)
        return reads_inside(reader.read(shrunk), on_vehicle, shrunk.shape[1] / max(1, cut.shape[1]))

    def light(self, body: Frame) -> LightSample:
        """Blue and red on the roof of ``body``, the vehicle box without padding."""
        lights = self.config.lights
        return light_sample(
            body,
            band=lights.band,
            min_value=lights.min_value,
            min_saturation=lights.min_saturation,
            min_blue_hue=lights.min_blue_hue,
            max_blue_hue=lights.max_blue_hue,
        )

    def process(self, captured: CapturedFrame) -> list[PoliceEvent]:
        """Observe the vehicles of one frame, track them, judge ended tracks."""
        if self._reader_backend is None:
            return []
        height, width = captured.image.shape[:2]
        started = self._clock()
        seen: list[Observation] = []
        current = self._vehicles is not None and self._vehicles.boxes_current()
        for vehicle in self.vehicle_regions(width, height):
            with self._turns.take():
                seen.append(self.observe(captured.image, vehicle, current=current))
        elapsed_ms = (self._clock() - started) * 1000
        reads = sum(len(obs.reads) for obs in seen)
        markings = [m for obs in seen for m in obs.markings]
        if markings:
            log.info(
                "police marking read",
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
        log.debug(
            "police frame analysed",
            extra={
                "camera": self.camera_id,
                "seq": captured.seq,
                "vehicles": len(seen),
                "reads": reads,
                "inference_ms": round(elapsed_ms, 1),
            },
        )
        events = self._write(finished)
        self.send_held()
        return events

    def finish(self) -> list[PoliceEvent]:
        """End every open track and judge it."""
        with self._lock:
            finished = self._tracker.flush()
        return self._write(finished)

    def verdict(self, track: TrackedVehicle) -> Verdict:
        """Judge one ended track with the configured light and appearance limits."""
        lights = self.config.lights
        looks = self.config.appearance
        return judge(
            track.markings,
            summarize_lights(
                track.lights,
                min_fraction=lights.min_fraction,
                flash_ratio=lights.flash_ratio,
                min_samples=lights.min_samples,
                min_swings=lights.min_swings,
                window=lights.flash_window,
                min_bar_fraction=lights.min_bar_fraction,
                min_red_fraction=lights.min_red_fraction,
            ),
            summarize_appearance(
                track.appearance, threshold=looks.threshold, min_samples=looks.min_samples
            )
            if self._appearance is not None
            else None,
            marked_frames=track.marked_frames,
            min_marked_frames=self.config.min_marking_frames,
            signs=track.signs,
            sign_frames=track.sign_frames,
        )

    def _write(self, finished: list[TrackedVehicle]) -> list[PoliceEvent]:
        if self._reader_backend is None:
            return []
        events: list[PoliceEvent] = []
        for track in finished:
            verdict = self.verdict(track)
            if verdict.lights.any_blue_flashing and not verdict.lights.flashing:
                # The colour limits alone turned this away as lights. Mostly the sky in
                # a windscreen; a real light bar the camera rendered as cyan lands here
                # too, and this line is where it can be found.
                log.info(
                    "blue went on and off on a vehicle, outside a lamp's colour: not lights",
                    extra={
                        "camera": self.camera_id,
                        "track_id": track.track_id,
                        "hits": track.hits,
                        "police": verdict.police,
                        "lights": verdict.lights.to_dict(),
                    },
                )
            if verdict.lights.flashing and not verdict.lights.beacon and not verdict.police:
                # Flashing blue large enough to count, on a vehicle that read UBER or LYFT
                # in at least min_marking_frames frames.
                log.info(
                    "blue went on and off on a vehicle that names a ride-hail service: not lights",
                    extra={
                        "camera": self.camera_id,
                        "track_id": track.track_id,
                        "hits": track.hits,
                        "signs": [m.to_dict() for m in track.signs],
                        "sign_frames": track.sign_frames,
                        "lights": verdict.lights.to_dict(),
                    },
                )
            if verdict.lights.beacon and not verdict.police:
                # Blue strobed but stayed small with no red: the lit sign of a ride-hail
                # car. A unit whose only lamp is small (a cart, a motorcycle) and whose
                # lettering was not read lands here too, and this line is where to find it.
                log.info(
                    "small blue went on and off on a vehicle, with no red: a beacon, not lights",
                    extra={
                        "camera": self.camera_id,
                        "track_id": track.track_id,
                        "hits": track.hits,
                        "lights": verdict.lights.to_dict(),
                    },
                )
            if not verdict.police:
                log.debug(
                    "vehicle left frame, not police",
                    extra={
                        "camera": self.camera_id,
                        "track_id": track.track_id,
                        "hits": track.hits,
                        "lights": verdict.lights.to_dict(),
                        "appearance": verdict.appearance.to_dict() if verdict.appearance else None,
                    },
                )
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
                log.exception("police event write failed", extra={"camera": self.camera_id})
                continue
            events.append(event)
            with self._lock:
                self._events += 1
            self.last_police_at = self._clock()
            if self._spool is not None:
                self._spool.enqueue(event.directory)
            log.warning(
                "POLICE VEHICLE: %s",
                _describe(verdict),
                extra={
                    "camera": self.camera_id,
                    "event_id": event.event_id,
                    "track_id": track.track_id,
                    "reason": verdict.reason,
                    "score": round(verdict.score, 2),
                    "markings": list(verdict.markings),
                    "lights": verdict.lights.to_dict(),
                    "appearance": verdict.appearance.to_dict() if verdict.appearance else None,
                    "label": track.label,
                    "hits": track.hits,
                    "dir": str(event.directory),
                },
            )
            self._alert(event, track, verdict)
        return events

    def _alert(self, event: PoliceEvent, track: TrackedVehicle, verdict: Verdict) -> None:
        """Send the event to the alert channels unless the camera's cooldown is running.

        An event inside the cooldown is held in place of any held before it;
        :meth:`send_held` sends it, with the count, once the cooldown ends. A
        unit parked in view with its lights on is so one message an
        interval, not one per pass of the tracker, and the last sighting of
        a burst is never left unsent.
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
            label=track.label,
            url=f"{self._event_url}/event/{event.event_id}" if self._event_url else "",
            vehicle_image=event.directory / "vehicle.jpg",
        )
        ready, superseded = self.cooldown.offer(alert, self._clock(), self.config.alert_cooldown_s)
        if superseded:
            with self._lock:
                self._suppressed += 1
        if ready is None:
            log.info(
                "police alert held back by the cooldown",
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
        held = self.cooldown.release(self._clock(), self.config.alert_cooldown_s, force=force)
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
            "police alert queued",
            extra={
                "camera": self.camera_id,
                "event_id": alert.event_id,
                "channels": self._alerts.channel_names,
                "suppressed": alert.suppressed,
                "delayed": alert.delayed,
            },
        )

    def _log_confirmed(self, track: TrackedVehicle) -> None:
        log.debug(
            "vehicle track confirmed: seen in %d consecutive frames, reading it",
            track.hits,
            extra={"camera": self.camera_id, "track_id": track.track_id, "label": track.label},
        )
