# pylint: disable=too-many-lines  # ~1010 lines; move CameraRunner.samples out when next touched
"""The edge agent: one camera runner per configured camera, plus metrics.

Each :class:`CameraRunner` owns the RTSP readers for its camera, writes a
thumbnail of the latest sub-stream frame on a timer, probes the camera's
management channel on a slower timer, and replaces a reader whose read call
has wedged. :class:`Agent` wires the runners to the config and the metrics
endpoint and handles shutdown.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import assert_never

from edge.adapters.base import (
    CameraAdapter,
    CaptureSource,
    HealthStatus,
    MissingCredentialsError,
    StreamProfile,
    mask_url,
)
from edge.adapters.dahua import DahuaCamera
from edge.adapters.earthcam import EarthCamCamera
from edge.adapters.generic import GenericCamera
from edge.adapters.nest import ApiSdm, NestCamera
from edge.adapters.ring import ApiRing, RingCamera
from edge.adapters.youtube import YouTubeCamera
from edge.alerts import (
    AlertDispatcher,
    AlertSender,
    EmailSender,
    FaceHitAlerts,
    SlackSender,
    WebhookSender,
)
from edge.alpr import (
    AlprWorker,
    BackendFactory,
    LegendFactory,
    PlateEventStore,
    default_backend,
    default_legend_backend,
)
from edge.api_client import ApiClient, ApiRejectedError, EventSpool, Uplink
from edge.capture import CaptureFactory, StreamReader, open_ffmpeg_capture
from edge.config import (
    RING_CONNECT_AFTER_S,
    YOUTUBE_CONNECT_AFTER_S,
    AgentConfig,
    AlertConfig,
    ApiConfig,
    CameraConfig,
    DahuaCameraConfig,
    EarthCamCameraConfig,
    EdgeConfig,
    EmailAlertConfig,
    GenericCameraConfig,
    NestCameraConfig,
    RingCameraConfig,
    SlackAlertConfig,
    StreamPolicy,
    WebhookAlertConfig,
    YouTubeCameraConfig,
    camera_from_registry,
)
from edge.detect import CATEGORIES, DetectionWorker, ObjectBackendFactory, default_object_backend
from edge.faces import FaceBackendFactory, FaceEventStore, FaceWorker, default_face_backend
from edge.health_report import HealthReporter
from edge.hotlist import HotlistWatcher
from edge.metrics import MetricsServer, Sample
from edge.parking_store import ParkedCarStore
from edge.personnel import PersonnelEventStore, PersonnelWorker
from edge.police import (
    AlertCooldown,
    PoliceEventStore,
    PoliceWorker,
    TextBackendFactory,
    default_text_backend,
)
from edge.remote import file_mark, mark_taken_over
from edge.remote import keep as keep_values
from edge.retention import Purger
from edge.thumbnail import ThumbnailWriter
from edge.turns import RANK, CameraTurns, InferenceTurns
from edge.watchdog import HEALTH_FILE, Activity, HealthReport, Watchdog, write_health

REVISION_ENV = "LECHUZA_REVISION"
"""Set in the image to the commit it was built from (``edge/Dockerfile``)."""

log = logging.getLogger(__name__)

AdapterFactory = Callable[[CameraConfig], CameraAdapter]

VEHICLE_PRESENCE_S = 2.0
"""Seconds after the last confirmed plate read during which a vehicle counts as in frame."""

CAMERAS_STOP_S = 20.0
"""Seconds ``Agent.stop`` waits, for all cameras together, for their runners and workers.

The workers' last events and alerts (a police alert the cooldown held, a
hot list hit from a final track) are queued as they stop, so the dispatcher
is stopped only after them. With ``ALERTS_STOP_S`` this stays inside the
edge container's ``stop_grace_period`` (infra/edge/compose.yml)."""
ALERTS_STOP_S = 15.0
"""Seconds ``Agent.stop`` gives the dispatcher to deliver what is queued."""

REGISTRY_FILE = "registry.json"
"""The API's camera registry as last read, under the data dir.

An edge that restarts while the API is out of reach starts its cameras from
this file. It holds what ``GET /v1/agent/cameras`` returned: settings and the
names of environment variables, never a secret."""

EVENT_ROOTS = ("alpr", "faces", "police")
"""Directories under the data dir that hold ``<camera>/<event>/`` records, one per event kind."""


def event_roots(data_dir: Path) -> list[Path]:
    """Every directory the spool scans for unsent events."""
    return [data_dir / name for name in EVENT_ROOTS]


_nest_sources: dict[tuple[str, str], ApiSdm] = {}
_nest_lock = threading.Lock()


def nest_source(api: ApiConfig) -> ApiSdm:
    """The API-backed SDM client every Nest camera of this agent shares.

    The API holds the Google account and makes every SDM call; one shared
    client keeps one HTTP connection pool to it.
    """
    key = (api.url, api.key_env)
    with _nest_lock:
        if key not in _nest_sources:
            _nest_sources[key] = ApiSdm(ApiClient(api.url, api.key_env))
        return _nest_sources[key]


_ring_sources: dict[tuple[str, str], ApiRing] = {}
_ring_lock = threading.Lock()


def ring_source(api: ApiConfig) -> ApiRing:
    """The API-backed Ring client every Ring camera of this agent shares.

    The API holds the Ring account; one shared client keeps one HTTP
    connection pool to it.
    """
    key = (api.url, api.key_env)
    with _ring_lock:
        if key not in _ring_sources:
            _ring_sources[key] = ApiRing(ApiClient(api.url, api.key_env))
        return _ring_sources[key]


def build_adapter(config: CameraConfig, api: ApiConfig | None = None) -> CameraAdapter:
    """Create the adapter a camera config asks for, with credentials from the environment.

    Args:
        config: One camera entry from the edge config.
        api: The API Nest and Ring cameras stream through; they need it.

    Returns:
        A ready adapter.

    Raises:
        MissingCredentialsError: If the named environment variables are unset,
            or a Nest or Ring camera runs without an API.
    """
    if isinstance(config, DahuaCameraConfig):
        return DahuaCamera.from_env(
            config.id,
            config.host,
            env_prefix=config.credentials_env,
            rtsp_port=config.rtsp_port,
            http_port=config.http_port,
            channel=config.channel,
        )
    if isinstance(config, GenericCameraConfig):
        return GenericCamera.from_env(config.id, config.sub_url_env, config.main_url_env)
    if isinstance(config, NestCameraConfig):
        if api is None:
            msg = f"camera {config.id}: Nest cameras stream through the API; set api"
            raise MissingCredentialsError(msg)
        return NestCamera(config.id, config.device_id, nest_source(api))
    if isinstance(config, RingCameraConfig):
        if api is None:
            msg = f"camera {config.id}: Ring cameras stream through the API; set api"
            raise MissingCredentialsError(msg)
        return RingCamera(config.id, config.device_id, ring_source(api))
    if isinstance(config, EarthCamCameraConfig):
        return EarthCamCamera(config.id, config.page, config.cam)
    if isinstance(config, YouTubeCameraConfig):
        return YouTubeCamera(config.id, config.video_id, max_height=config.max_height)
    assert_never(config)


def _differs_only_in_labels(new: CameraConfig, old: CameraConfig) -> bool:
    """True when two settings of one camera differ in name or location and nothing else."""
    return new == old.model_copy(update={"name": new.name, "location": new.location})


def _still_running(runner: CameraRunner) -> bool:
    """True while a runner or one of its workers has not ended."""
    return any(thread.is_alive() for thread in (runner, *runner.workers()))


def camera_payload(config: CameraConfig) -> dict[str, object]:
    """What the heartbeat tells the API about a camera."""
    return {
        "id": config.id,
        "name": config.name,
        "location": {
            "description": config.location.description,
            "lat": config.location.lat,
            "lon": config.location.lon,
        },
        "adapter": config.adapter,
        "retention_days": config.retention_days,
        "analytics_alpr": config.analytics.alpr,
        "analytics_face": config.analytics.face,
        "analytics_police": config.analytics.police,
    }


def agent_version() -> str:
    """The package version and, in a built image, the commit: ``0.1.0+564c992``.

    Sent with every heartbeat, so ``python -m api.agents list`` shows which
    build each site runs and whether an automatic update reached it.
    """
    version = metadata.version("lechuza")
    revision = os.environ.get(REVISION_ENV, "").strip()[:12]
    return f"{version}+{revision}" if revision else version


def build_uplink(
    api: ApiConfig | None,
    spool: EventSpool,
    name: str,
    cameras: list[CameraConfig] | Callable[[], list[CameraConfig]],
    *,
    on_registry: Callable[[list[dict[str, object]]], None] | None = None,
    on_plates: Callable[[dict[str, object]], None] | None = None,
    health: Callable[[], dict[str, object] | None] | None = None,
    on_config: Callable[[str], None] | None = None,
    on_registry_lost: Callable[[bool], None] | None = None,
    on_face_hits: Callable[[list[dict[str, object]]], list[str]] | None = None,
    on_heartbeat: Callable[[], None] | None = None,
) -> Uplink | None:
    """Create the uplink thread when an API is configured.

    Args:
        api: Where the API is and which variable holds the agent key.
        spool: Events waiting to be sent.
        name: The agent's name, sent with every heartbeat.
        cameras: The cameras each heartbeat reports, or a function that
            returns them at the time of each heartbeat.
        on_registry: Called after each heartbeat with the API's cameras.
        on_plates: Called after each heartbeat with the UI's hot lists.
        health: Returns the health report each heartbeat carries.
        on_config: Called after each heartbeat with the settings version.
        on_registry_lost: Called when the registry no longer holds (see ``Uplink``).
        on_face_hits: Called after each heartbeat with the face hot list
            alerts the API owes; returns the ids of those it queued.
        on_heartbeat: Called after each heartbeat the API took.

    Returns:
        The uplink thread, not started, or None when no API is configured.

    Raises:
        ValueError: If the agent key variable is unset.
    """
    if api is None:
        return None
    client = ApiClient(api.url, api.key_env)
    listed = cameras if callable(cameras) else functools.partial(list, cameras)
    return Uplink(
        client,
        spool,
        {"name": name, "version": agent_version()},
        lambda: [camera_payload(c) for c in listed()],
        on_registry=on_registry,
        on_config=on_config,
        on_plates=on_plates,
        on_face_hits=on_face_hits,
        health=health,
        heartbeat_s=api.heartbeat_s,
        on_registry_lost=on_registry_lost,
        on_heartbeat=on_heartbeat,
    )


def build_senders(configs: list[AlertConfig]) -> list[AlertSender]:
    """Build alert channels from config; URLs and passwords come from the environment.

    Raises:
        ValueError: If a named environment variable is unset.
    """
    senders: list[AlertSender] = []
    for cfg in configs:
        if isinstance(cfg, SlackAlertConfig):
            senders.append(SlackSender(cfg.url_env))
        elif isinstance(cfg, WebhookAlertConfig):
            senders.append(WebhookSender(cfg.url_env))
        elif isinstance(cfg, EmailAlertConfig):
            senders.append(
                EmailSender(
                    cfg.smtp_host,
                    cfg.smtp_port,
                    cfg.from_addr,
                    cfg.to,
                    username_env=cfg.username_env,
                    password_env=cfg.password_env,
                    starttls=cfg.starttls,
                )
            )
    return senders


class CameraRunner(threading.Thread):
    """Supervise one camera's streams and periodic work.

    Args:
        config: The camera's config entry.
        settings: Host-wide agent settings.
        adapter: Adapter built for the camera.
        capture_factory: How RTSP sessions are opened; tests inject a fake. An
            adapter that opens its own sessions (Nest, Ring, YouTube) is used
            instead of the FFmpeg default.
        backend_factory: Builds the ALPR models when ``analytics.alpr`` is on.
        object_backend_factory: Builds the vehicle/person detector.
        face_backend_factory: Builds the face detector when ``analytics.face`` is on.
        text_backend_factory: Builds the text reader when ``analytics.police`` is on.
        legend_backend_factory: Builds the text reader that reads plate legends
            when ``analytics.alpr`` is on and ``alpr.government`` is enabled.
        spool: Shared queue of events to send to the API.
        hotlists: Shared hot list source.
        alerts: Shared alert dispatcher.
        event_url: Base of the event pages linked from alerts (``ApiConfig.event_url``).
        police_cooldown: The camera's police alert cooldown, which outlives this runner.
        personnel_cooldown: The same for police personnel alerts.
        turns: The agent's turns at inference; without them no analysis waits.
        clock: Monotonic clock, injectable for tests.
    """

    def __init__(  # pylint: disable=too-many-locals  # one parameter per shared service
        self,
        config: CameraConfig,
        settings: AgentConfig,
        adapter: CameraAdapter,
        *,
        capture_factory: CaptureFactory = open_ffmpeg_capture,
        backend_factory: BackendFactory = default_backend,
        object_backend_factory: ObjectBackendFactory = default_object_backend,
        face_backend_factory: FaceBackendFactory = default_face_backend,
        text_backend_factory: TextBackendFactory = default_text_backend,
        legend_backend_factory: LegendFactory = default_legend_backend,
        spool: EventSpool | None = None,
        hotlists: HotlistWatcher | None = None,
        alerts: AlertDispatcher | None = None,
        event_url: str = "",
        police_cooldown: AlertCooldown | None = None,
        personnel_cooldown: AlertCooldown | None = None,
        turns: InferenceTurns | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name=f"camera:{config.id}", daemon=True)
        self.config = config
        self.settings = settings
        self.adapter = adapter
        self.event_url = event_url
        self.turns = CameraTurns(turns, config.priority)
        self.police_cooldown = police_cooldown
        self.personnel_cooldown = personnel_cooldown
        if isinstance(adapter, CaptureSource) and capture_factory is open_ffmpeg_capture:
            capture_factory = adapter.open_capture
        self._factory = capture_factory
        # Nest, Ring, EarthCam and YouTube have one stream; every profile reads the sub reader.
        self.single_stream = isinstance(
            config,
            NestCameraConfig | RingCameraConfig | EarthCamCameraConfig | YouTubeCameraConfig,
        )
        connect_after_s = settings.stale_after_s
        if isinstance(config, NestCameraConfig):
            connect_after_s = settings.nest_connect_after_s
        elif isinstance(config, RingCameraConfig):
            connect_after_s = max(settings.stale_after_s, RING_CONNECT_AFTER_S)
        elif isinstance(config, YouTubeCameraConfig):
            connect_after_s = max(settings.stale_after_s, YOUTUBE_CONNECT_AFTER_S)
        self.connect_after_s = connect_after_s
        """Seconds a reader may take to open and to deliver a session's first frame."""
        self._clock = clock
        self._stop = threading.Event()
        self.readers: dict[StreamProfile, StreamReader] = {}
        self.thumbnail = ThumbnailWriter(
            self.thumbnail_path(settings.data_dir, config.id), width=settings.thumbnail_width
        )
        self.detector: DetectionWorker | None = None
        if config.detection.enabled:
            det_profile = StreamProfile(config.detection.stream)
            self.detector = DetectionWorker(
                config.id,
                config.detection,
                config.zones,
                lambda: self.reader(det_profile),
                backend_factory=object_backend_factory,
                turns=self.turns,
                clock=clock,
            )
        # Before the face worker, which asks it about the person each face is on.
        self.personnel: PersonnelWorker | None = (
            self._personnel_worker(spool, alerts, text_backend_factory, clock)
            if config.analytics.police and config.police.personnel.enabled
            else None
        )
        self.faces: FaceWorker | None = (
            self._face_worker(spool, face_backend_factory, clock) if config.analytics.face else None
        )
        self.police: PoliceWorker | None = (
            self._police_worker(spool, alerts, text_backend_factory, clock)
            if config.analytics.police
            else None
        )
        self.alpr: AlprWorker | None = (
            self._alpr_worker(
                spool,
                hotlists,
                alerts,
                backend_factory,
                legend_factory=legend_backend_factory,
                clock=clock,
            )
            if config.analytics.alpr
            else None
        )
        self.hung_restarts = 0
        self.activity = Activity(clock)
        """Start, ticks, frames and reader replacements, for the watchdog."""
        self.last_health: HealthStatus | None = None
        self._last_thumbnail = float("-inf")
        self._next_health = 0.0

    def _face_worker(
        self,
        spool: EventSpool | None,
        backend_factory: FaceBackendFactory,
        clock: Callable[[], float],
    ) -> FaceWorker:
        config, settings = self.config, self.settings
        profile = StreamProfile(config.face.stream)
        return FaceWorker(
            config.id,
            config.face,
            config.zones,
            lambda: self.reader(profile),
            persons=self.detector,
            store=FaceEventStore(
                settings.data_dir / "faces", config.id, retention_days=config.retention_days
            ),
            spool=spool,
            police=self.personnel,
            police_hold_s=config.police.personnel.face_hold_s,
            backend_factory=backend_factory,
            turns=self.turns,
            clock=clock,
        )

    def _personnel_worker(
        self,
        spool: EventSpool | None,
        alerts: AlertDispatcher | None,
        backend_factory: TextBackendFactory,
        clock: Callable[[], float],
    ) -> PersonnelWorker:
        config, settings = self.config, self.settings
        profile = StreamProfile(config.police.stream)
        return PersonnelWorker(
            config.id,
            config.police,
            config.zones,
            lambda: self.reader(profile),
            persons=self.detector,
            store=PersonnelEventStore(
                settings.data_dir / "police", config.id, retention_days=config.retention_days
            ),
            spool=spool,
            alerts=alerts,
            camera_name=config.name,
            location=config.location.description,
            event_url=self.event_url,
            cooldown=self.personnel_cooldown,
            backend_factory=backend_factory,
            turns=self.turns,
            clock=clock,
        )

    def _alpr_worker(
        self,
        spool: EventSpool | None,
        hotlists: HotlistWatcher | None,
        alerts: AlertDispatcher | None,
        backend_factory: BackendFactory,
        *,
        legend_factory: LegendFactory,
        clock: Callable[[], float],
    ) -> AlprWorker:
        config, settings = self.config, self.settings
        profile = StreamProfile(config.alpr.stream)
        return AlprWorker(
            config.id,
            config.alpr,
            lambda: self.reader(profile),
            PlateEventStore(
                settings.data_dir / "alpr", config.id, retention_days=config.retention_days
            ),
            zones=config.zones,
            hotlists=hotlists,
            alerts=alerts,
            spool=spool,
            parked_store=ParkedCarStore(settings.data_dir / "alpr" / config.id / "parked.db"),
            camera_name=config.name,
            location=config.location.description,
            backend_factory=backend_factory,
            legend_factory=legend_factory,
            turns=self.turns,
            clock=clock,
        )

    def _police_worker(
        self,
        spool: EventSpool | None,
        alerts: AlertDispatcher | None,
        backend_factory: TextBackendFactory,
        clock: Callable[[], float],
    ) -> PoliceWorker:
        config, settings = self.config, self.settings
        profile = StreamProfile(config.police.stream)
        return PoliceWorker(
            config.id,
            config.police,
            config.zones,
            lambda: self.reader(profile),
            vehicles=self.detector,
            store=PoliceEventStore(
                settings.data_dir / "police", config.id, retention_days=config.retention_days
            ),
            spool=spool,
            alerts=alerts,
            camera_name=config.name,
            location=config.location.description,
            event_url=self.event_url,
            cooldown=self.police_cooldown,
            backend_factory=backend_factory,
            turns=self.turns,
            clock=clock,
        )

    @staticmethod
    def thumbnail_path(data_dir: Path, camera_id: str) -> Path:
        """Where the latest thumbnail for ``camera_id`` lives under ``data_dir``."""
        return data_dir / "thumbs" / camera_id / "latest.jpg"

    def reader(self, profile: StreamProfile) -> StreamReader | None:
        """The reader serving ``profile``, or ``None`` while it is not open."""
        if self.single_stream:
            profile = StreamProfile.SUB
        return self.readers.get(profile)

    def profiles(self) -> list[StreamProfile]:
        """Streams this runner keeps open continuously."""
        profiles = [StreamProfile.SUB]
        if self.config.main_stream is StreamPolicy.ALWAYS and not self.single_stream:
            profiles.append(StreamProfile.MAIN)
        return profiles

    def stop(self, timeout: float | None = 15.0) -> None:
        """Stop the runner and its readers.

        Args:
            timeout: Seconds to wait for the runner thread.
        """
        self.request_stop()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def request_stop(self) -> None:
        """Tell the runner to stop without waiting; it stops its workers as it ends."""
        self._stop.set()

    def relabel(self, config: CameraConfig) -> None:
        """Take a new name and location without restarting.

        The workers that send alerts hold their own copy of both, so they are
        given the new ones too.

        Args:
            config: The camera's settings, differing from the current ones in
                name and location only.
        """
        self.config = config
        for worker in (self.alpr, self.police, self.personnel):
            if worker is not None:
                worker.camera_name = config.name
                worker.location = config.location.description

    def reprioritize(self, config: CameraConfig) -> None:
        """Take a new priority without restarting.

        Args:
            config: The camera's settings, differing from the current ones in
                priority only.
        """
        self.config = config
        self.turns.set_priority(config.priority)

    def workers(self) -> list[threading.Thread]:
        """The analysis threads this camera runs (detection, ALPR, faces, police)."""
        threads = (self.detector, self.alpr, self.faces, self.police, self.personnel)
        return [w for w in threads if w is not None]

    def stream_silence(self, now: float | None = None) -> dict[str, float]:
        """Seconds since each kept-open stream last delivered a frame; see :class:`Activity`."""
        latest: dict[str, float | None] = {}
        for profile in self.profiles():
            reader = self.readers.get(profile)
            frame = reader.latest() if reader is not None else None
            latest[profile.value] = None if frame is None else frame.monotonic
        return self.activity.silence(latest, now)

    def run(self) -> None:
        """Start readers, then loop over supervision, thumbnails, and health."""
        self.activity.started()
        for profile in self.profiles():
            self._start_reader(profile)
        for worker in self.workers():
            worker.start()
        try:
            while not self._stop.is_set():
                self.tick()
                self._stop.wait(1.0)
        finally:
            # No analysis of a stopping camera waits for a turn: each worker ends
            # after the frame it is on, which is many turns on a full street.
            self.turns.stop()
            # Personnel before the faces: a held face is written with its person's
            # final verdict. The detector last: the others read its boxes.
            for stopping in (self.police, self.personnel, self.faces, self.alpr, self.detector):
                if stopping is not None:
                    stopping.stop()
            for reader in self.readers.values():
                reader.stop()

    def tick(self) -> None:
        """One pass of supervision and timed work; called once a second."""
        self._supervise()
        now = self._clock()
        if self._thumbnail_due(now):
            self._last_thumbnail = now
            self._write_thumbnail()
        if now >= self._next_health:
            self._next_health = now + self.settings.health_interval_s
            self._probe_health()
        # The police workers send these too, but not while they wait for a turn at
        # inference, which on a busy host may not come.
        for worker in (self.police, self.personnel):
            if worker is not None:
                worker.send_held()
        self.activity.ticked()

    def _start_reader(self, profile: StreamProfile) -> StreamReader:
        url = self.adapter.stream_url(profile)
        reader = StreamReader(
            f"{self.config.id}/{profile.value}",
            url,
            capture_factory=self._factory,
            clock=self._clock,
        )
        self.readers[profile] = reader
        reader.start()
        log.info(
            "stream session started",
            extra={"camera": self.config.id, "stream": profile.value, "url": mask_url(url)},
        )
        return reader

    def _supervise(self) -> None:
        for profile, reader in list(self.readers.items()):
            if reader.stalled(self.settings.stale_after_s, self.connect_after_s):
                log.error(
                    "stream wedged, replacing reader",
                    extra={"camera": self.config.id, "stream": profile.value},
                )
                reader.abandon()
                self._count_restart()
                self._start_reader(profile)
            elif not reader.is_alive() and not self._stop.is_set():
                log.error(
                    "stream reader died, restarting",
                    extra={"camera": self.config.id, "stream": profile.value},
                )
                self._count_restart()
                self._start_reader(profile)

    def _count_restart(self) -> None:
        self.hung_restarts += 1
        self.activity.restarted()

    def _thumbnail_due(self, now: float) -> bool:
        policy = self.settings.thumbnails
        if policy == "off" or now - self._last_thumbnail < self.settings.thumbnail_interval_s:
            return False
        if policy == "always":
            return True
        return self._something_present(now)

    def _something_present(self, now: float) -> bool:
        """Whether a configured trigger (vehicle, person) is in frame right now."""
        triggers = self.settings.thumbnail_triggers
        if self.detector is not None and any(self.detector.present(c, now) for c in triggers):
            return True
        # A confirmed plate track is a vehicle even if the detector missed it.
        if (
            "vehicle" in triggers
            and self.alpr is not None
            and self.alpr.last_vehicle_at is not None
        ):
            return now - self.alpr.last_vehicle_at <= VEHICLE_PRESENCE_S
        return False

    def _write_thumbnail(self) -> None:
        reader = self.readers.get(StreamProfile.SUB)
        latest = reader.latest() if reader else None
        if latest is None:
            log.debug("no frame yet for thumbnail", extra={"camera": self.config.id})
            return
        age = self._clock() - latest.monotonic
        if age > self.settings.stale_after_s:
            log.warning(
                "skipping thumbnail, latest frame is stale",
                extra={"camera": self.config.id, "frame_age_s": round(age, 1)},
            )
            return
        try:
            size = self.thumbnail.write(latest.image)
        except OSError, ValueError:
            log.exception("thumbnail write failed", extra={"camera": self.config.id})
            return
        log.info(
            "thumbnail written",
            extra={"camera": self.config.id, "bytes": size, "frame_seq": latest.seq},
        )

    def _probe_health(self) -> None:
        self.last_health = self.adapter.health()
        status = self.last_health
        log.log(
            logging.INFO if status.ok else logging.WARNING,
            "camera health",
            extra={
                "camera": self.config.id,
                "ok": status.ok,
                "model": status.model,
                "firmware": status.firmware,
                "latency_ms": None if status.latency_ms is None else round(status.latency_ms, 1),
                "detail": status.detail,
                # The probe only proves the camera answers; this shows whether video arrives.
                "frame_silence_s": {k: round(v, 1) for k, v in self.stream_silence().items()},
            },
        )

    def samples(self) -> list[Sample]:
        """Metrics for this camera's readers and timers."""
        out: list[Sample] = []
        for profile, reader in self.readers.items():
            stats = reader.stats()
            labels = {"camera": self.config.id, "stream": profile.value}
            out.extend(
                (
                    Sample(
                        "lechuza_frames_decoded_total",
                        stats.frames,
                        "counter",
                        "Frames decoded",
                        labels,
                    ),
                    Sample(
                        "lechuza_rtsp_reconnects_total",
                        stats.reconnects,
                        "counter",
                        "RTSP reconnects",
                        labels,
                    ),
                    Sample(
                        "lechuza_decode_fps",
                        stats.fps,
                        "gauge",
                        "Decode rate over recent frames",
                        labels,
                    ),
                    Sample(
                        "lechuza_stream_connected",
                        float(stats.connected),
                        "gauge",
                        "RTSP session open",
                        labels,
                    ),
                    Sample(
                        "lechuza_last_frame_age_seconds",
                        -1.0 if stats.last_frame_age_s is None else stats.last_frame_age_s,
                        "gauge",
                        "Seconds since the last decoded frame (-1 before the first)",
                        labels,
                    ),
                )
            )
        camera = {"camera": self.config.id}
        out.append(
            Sample(
                "lechuza_thumbnails_written_total",
                self.thumbnail.written,
                "counter",
                "Thumbnails written",
                camera,
            )
        )
        out.append(
            Sample(
                "lechuza_reader_hung_restarts_total",
                self.hung_restarts,
                "counter",
                "Readers replaced after wedging",
                camera,
            )
        )
        out.append(
            Sample(
                "lechuza_inference_wait_ms",
                self.turns.wait_ms,
                "gauge",
                "Wait for a turn at inference, per analysis (EWMA)",
                camera,
            )
        )
        if self.detector is not None:
            det = self.detector.stats()
            out.append(
                Sample(
                    "lechuza_detection_frames_analysed_total",
                    det.frames_analysed,
                    "counter",
                    "Frames run through object detection",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_detection_inference_ms",
                    det.inference_ms,
                    "gauge",
                    "Object detection time per analysed frame (EWMA)",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_detector_ready",
                    -1.0 if det.failed else float(det.ready),
                    "gauge",
                    "Object detector loaded (1), loading (0), failed (-1)",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_detection_parked_objects",
                    det.parked_now,
                    "gauge",
                    "Detected objects judged parked (still) in the last frame",
                    camera,
                )
            )
            for category in CATEGORIES:
                labels = {**camera, "category": category}
                out.append(
                    Sample(
                        "lechuza_detections_total",
                        det.detections[category],
                        "counter",
                        "Objects detected inside the zones",
                        labels,
                    )
                )
                out.append(
                    Sample(
                        "lechuza_present",
                        float(det.present[category]),
                        "gauge",
                        "Category currently in frame",
                        labels,
                    )
                )
        if self.alpr is not None:
            alpr = self.alpr.stats()
            out.extend(
                (
                    Sample(
                        "lechuza_alpr_frames_analysed_total",
                        alpr.frames_analysed,
                        "counter",
                        "Frames run through plate detection",
                        camera,
                    ),
                    Sample(
                        "lechuza_alpr_reads_total",
                        alpr.reads,
                        "counter",
                        "Plate reads above thresholds",
                        camera,
                    ),
                    Sample(
                        "lechuza_alpr_events_total",
                        alpr.events,
                        "counter",
                        "Plate events written",
                        camera,
                    ),
                    Sample(
                        "lechuza_alpr_inference_ms",
                        alpr.inference_ms,
                        "gauge",
                        "Detection plus OCR time per analysed frame (EWMA)",
                        camera,
                    ),
                    Sample(
                        "lechuza_alpr_tracks_active",
                        alpr.tracks_active,
                        "gauge",
                        "Plates currently being tracked",
                        camera,
                    ),
                    Sample(
                        "lechuza_alpr_ready",
                        -1.0 if alpr.failed else float(alpr.ready),
                        "gauge",
                        "Models loaded (1), loading (0), failed (-1)",
                        camera,
                    ),
                )
            )
            out.append(
                Sample(
                    "lechuza_alpr_parked_suppressed_total",
                    alpr.parked_suppressed,
                    "counter",
                    "Tracks of an already-reported parked car, not emitted",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_alpr_government_plates_total",
                    alpr.government_plates,
                    "counter",
                    "Plate events whose legend read STATE POLICE or PUBLIC",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_alpr_parked_cars",
                    alpr.parked_cars,
                    "gauge",
                    "Cars currently believed parked",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_alpr_rejected_reads_total",
                    alpr.rejected,
                    "counter",
                    "Plate reads rejected by the format rules",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_alpr_ignored_reads_total",
                    alpr.ignored,
                    "counter",
                    "Plate reads dropped by the ignore list",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_hotlist_hits_total",
                    self.alpr.hotlist_hits,
                    "counter",
                    "Plate events that matched a hot list",
                    camera,
                )
            )
        if self.faces is not None:
            face = self.faces.stats()
            out.append(
                Sample(
                    "lechuza_face_frames_analysed_total",
                    face.frames_analysed,
                    "counter",
                    "Frames searched for faces",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_face_detections_total",
                    face.faces,
                    "counter",
                    "Faces detected inside the zones",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_face_events_total",
                    face.events,
                    "counter",
                    "Face events written",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_face_inference_ms",
                    face.inference_ms,
                    "gauge",
                    "Face detection time per analysed frame (EWMA)",
                    camera,
                )
            )
            out.append(
                Sample(
                    "lechuza_face_ready",
                    -1.0 if face.failed else float(face.ready),
                    "gauge",
                    "Face detector loaded (1), loading (0), failed (-1)",
                    camera,
                )
            )
        if self.police is not None:
            police = self.police.stats()
            out.extend(
                (
                    Sample(
                        "lechuza_police_frames_analysed_total",
                        police.frames_analysed,
                        "counter",
                        "Frames whose vehicles were read for police lettering and lights",
                        camera,
                    ),
                    Sample(
                        "lechuza_police_crops_read_total",
                        police.crops_read,
                        "counter",
                        "Vehicle crops run through the text reader",
                        camera,
                    ),
                    Sample(
                        "lechuza_police_markings_total",
                        police.markings,
                        "counter",
                        "Text reads that matched a configured police marking",
                        camera,
                    ),
                    Sample(
                        "lechuza_police_appearance_scored_total",
                        police.appearance_scored,
                        "counter",
                        "Vehicle crops scored by the appearance encoder (0 when the signal is off)",
                        camera,
                    ),
                    Sample(
                        "lechuza_police_events_total",
                        police.events,
                        "counter",
                        "Police vehicle events written",
                        camera,
                    ),
                    Sample(
                        "lechuza_police_alerts_total",
                        police.alerts,
                        "counter",
                        "Police vehicle alerts queued for the channels",
                        camera,
                    ),
                    Sample(
                        "lechuza_police_alerts_suppressed_total",
                        police.alerts_suppressed,
                        "counter",
                        "Police vehicle events the alert cooldown held and dropped for a newer one",
                        camera,
                    ),
                    Sample(
                        "lechuza_police_inference_ms",
                        police.inference_ms,
                        "gauge",
                        "Text reading plus light measurement per analysed frame (EWMA)",
                        camera,
                    ),
                    Sample(
                        "lechuza_police_ready",
                        -1.0 if police.failed else float(police.ready),
                        "gauge",
                        "Text reader loaded (1), loading (0), failed (-1)",
                        camera,
                    ),
                )
            )
        if self.personnel is not None:
            personnel = self.personnel.stats()
            out.extend(
                (
                    Sample(
                        "lechuza_personnel_frames_analysed_total",
                        personnel.frames_analysed,
                        "counter",
                        "Frames whose people were read for police lettering and looks",
                        camera,
                    ),
                    Sample(
                        "lechuza_personnel_crops_read_total",
                        personnel.crops_read,
                        "counter",
                        "Person crops run through the text reader",
                        camera,
                    ),
                    Sample(
                        "lechuza_personnel_markings_total",
                        personnel.markings,
                        "counter",
                        "Text reads on people that matched a configured police marking",
                        camera,
                    ),
                    Sample(
                        "lechuza_personnel_looks_scored_total",
                        personnel.looks_scored,
                        "counter",
                        "Person crops scored by the looks encoder (0 when the signal is off)",
                        camera,
                    ),
                    Sample(
                        "lechuza_personnel_events_total",
                        personnel.events,
                        "counter",
                        "Police personnel events written",
                        camera,
                    ),
                    Sample(
                        "lechuza_personnel_alerts_total",
                        personnel.alerts,
                        "counter",
                        "Police personnel alerts queued for the channels",
                        camera,
                    ),
                    Sample(
                        "lechuza_personnel_alerts_suppressed_total",
                        personnel.alerts_suppressed,
                        "counter",
                        "Personnel events the alert cooldown held and dropped for a newer one",
                        camera,
                    ),
                    Sample(
                        "lechuza_personnel_inference_ms",
                        personnel.inference_ms,
                        "gauge",
                        "Text reading plus looks scoring per analysed frame (EWMA)",
                        camera,
                    ),
                    Sample(
                        "lechuza_personnel_ready",
                        -1.0 if personnel.failed else float(personnel.ready),
                        "gauge",
                        "Text reader loaded (1), loading (0), failed (-1)",
                        camera,
                    ),
                )
            )
        health = -1.0 if self.last_health is None else float(self.last_health.ok)
        out.append(
            Sample(
                "lechuza_camera_health_ok",
                health,
                "gauge",
                "Last management-channel probe (-1 = not yet)",
                camera,
            )
        )
        return out


class Agent:
    """Run every configured camera until stopped.

    Args:
        config: Validated edge configuration.
        adapter_factory: Builds an adapter per camera; tests inject fakes.
        capture_factory: Opens RTSP sessions; tests inject fakes.
        backend_factory: Builds the ALPR models; tests inject fakes.
        object_backend_factory: Builds the vehicle/person detector; tests inject fakes.
        face_backend_factory: Builds the face detector; tests inject fakes.
        text_backend_factory: Builds the text reader for police detection; tests inject fakes.
        senders: Alert channels; built from ``config.alerts`` when omitted.
    """

    def __init__(  # noqa: PLR0915  # pylint: disable=too-many-statements  # one per shared service
        self,
        config: EdgeConfig,
        *,
        adapter_factory: AdapterFactory = build_adapter,
        capture_factory: CaptureFactory = open_ffmpeg_capture,
        backend_factory: BackendFactory = default_backend,
        object_backend_factory: ObjectBackendFactory = default_object_backend,
        face_backend_factory: FaceBackendFactory = default_face_backend,
        text_backend_factory: TextBackendFactory = default_text_backend,
        senders: list[AlertSender] | None = None,
        config_version: str = "",
        stored: bool = True,
        offer: dict[str, object] | None = None,
    ) -> None:
        self.config = config
        self._offer = offer
        """What the config file this agent runs from holds, for the API to take over
        (``edge.cli.file_offer``); ``None`` for an agent that runs from no file."""
        self._offer_unknown = False
        """The API last answered 404: it predates the offer. Said once in the log."""
        self._config_version = config_version
        """The version of the settings this agent started on, when the API sent
        them (``edge.remote``). The agent exits to be restarted when the API has another."""
        self._stored = stored
        """Whether this agent runs from a config file. One that does not keeps
        nothing it is sent on disk, the camera registry included."""
        self._credentials: dict[str, object] = {}
        """Each camera's secret values as last sent, to restart it when they change."""
        self.started_at = time.time()
        self.spool = EventSpool(*event_roots(config.agent.data_dir))
        self.hotlists = HotlistWatcher(config.hotlist.file, config.hotlist.max_distance)
        self.health = HealthReporter(
            config,
            samples=self.samples,
            problems=self._watchdog_problems,
            cameras=self.known_cameras,
            started_at=self.started_at,
        )
        # The heartbeat reads the cameras when it is sent, so a camera onboarded
        # in the UI is reported once it runs here. Without that the API never
        # marks it seen and the explanation page leaves it out of its count.
        self.uplink = build_uplink(
            config.api,
            self.spool,
            config.agent.name,
            self.reported_cameras,
            on_registry=self.apply_registry,
            on_plates=self.hotlists.set_remote,
            health=self.health.report,
            on_config=self._settings_version,
            on_registry_lost=self.registry_lost,
            on_face_hits=self.queue_face_hits,
            on_heartbeat=self._offer_file if offer is not None else None,
        )
        if self.uplink is None:
            log.warning("no api configured; events stay on this host")
        self.alerts = AlertDispatcher(
            senders if senders is not None else build_senders(config.alerts)
        )
        self._face_hits = FaceHitAlerts(
            self.alerts, config.api.event_url if config.api is not None else ""
        )
        """Sends the face hot list hits the API's worker finds, on these same channels."""
        self._police_cooldowns: dict[str, AlertCooldown] = {}
        """Each camera's police alert cooldown, kept across its runners."""
        self._personnel_cooldowns: dict[str, AlertCooldown] = {}
        """The same for police personnel alerts: an officer on foot is not
        held back by a unit parked in view, nor the other way round."""
        if adapter_factory is build_adapter:
            adapter_factory = functools.partial(build_adapter, api=config.api)
        self._adapter_factory = adapter_factory
        self._capture_factory = capture_factory
        self._backend_factory = backend_factory
        self._object_backend_factory = object_backend_factory
        self._face_backend_factory = face_backend_factory
        self._text_backend_factory = text_backend_factory
        self.turns = InferenceTurns(config.agent.inference_slots)
        """Shared by every camera, so a high-priority one goes ahead of the others."""
        self._lock = threading.RLock()
        self._configs: dict[str, CameraConfig] = {c.id: c for c in config.cameras}
        self._from_file: frozenset[str] = frozenset(self._configs)
        self._file_priority = {c.id: c.priority for c in config.cameras}
        """Each config-file camera's priority as the file has it; the registry may set another."""
        self._disabled: set[str] = set()
        self._runners: dict[str, CameraRunner] = {}
        self._stopping: dict[str, CameraRunner] = {}
        """Runners told to stop that had not ended when the wait ran out. A
        camera is not started again while its old runner is here and alive."""
        self._refused: dict[str, object] = {}
        """Each camera's registry settings as last refused, so the same
        refusal is logged as an error once and not at every poll."""
        self._last_registry: list[dict[str, object]] = []
        """The registry as last applied."""
        self._registry_read = False
        """Whether a registry has been applied, from the API or from the file."""
        self._registry_saved = ""
        """What ``REGISTRY_FILE`` was last written with, to write it only on a change."""
        for camera in config.cameras:
            self._runners[camera.id] = self._make_runner(camera)
        self.metrics: MetricsServer | None = None
        self.watchdog: Watchdog | None = None
        self.purger = Purger(event_roots(config.agent.data_dir), on_removed=self.spool.forget)
        """Deletes events past their retention, and sent ones sooner when the disk is low."""
        self.failure: str | None = None
        """Why the watchdog asked the agent to exit; ``None`` while healthy."""
        self._stop = threading.Event()
        self._wake = threading.Event()

    @property
    def runners(self) -> list[CameraRunner]:
        """Runners that currently exist (enabled cameras)."""
        with self._lock:
            return list(self._runners.values())

    def reported_cameras(self) -> list[CameraConfig]:
        """The cameras a heartbeat reports, read when it is sent.

        Every camera in the config file is reported, as before, since the
        heartbeat is what creates its row in the API. A camera onboarded in
        the UI is reported only while it runs here: the API counts a camera
        as running from its heartbeats.

        Returns:
            The config-file cameras, then the running UI-onboarded ones.
        """
        with self._lock:
            return [
                cam
                for cam_id, cam in self._configs.items()
                if cam_id in self._from_file or cam_id in self._runners
            ]

    def known_cameras(self) -> list[tuple[CameraConfig, str, bool]]:
        """Every camera this agent knows, with ``file`` or ``registry`` and whether it runs."""
        with self._lock:
            return [
                (cam, "file" if cam_id in self._from_file else "registry", cam_id in self._runners)
                for cam_id, cam in self._configs.items()
            ]

    def _watchdog_problems(self) -> list[str] | None:
        """The watchdog's last problems; ``None`` while no watchdog runs."""
        watchdog = self.watchdog
        return None if watchdog is None else list(watchdog.last_problems)

    @staticmethod
    def _stop_cameras(runners: list[CameraRunner], budget_s: float = CAMERAS_STOP_S) -> None:
        """Stop every runner and wait, within one budget, for it and its workers to end.

        All are told first, so they wind down together; the wait covers the
        workers too, since a runner that is slow to end must not let the
        dispatcher stop before its workers have queued their last alerts.
        """
        for runner in runners:
            runner.request_stop()
        deadline = time.monotonic() + budget_s
        for runner in runners:
            for thread in (runner, *runner.workers()):
                if thread.is_alive() and thread is not threading.current_thread():
                    thread.join(max(0.0, deadline - time.monotonic()))
        late = [r.config.id for r in runners if any(t.is_alive() for t in (r, *r.workers()))]
        if late:
            log.warning(
                "cameras still stopping; their last alerts may not be sent",
                extra={"cameras": late, "budget_s": budget_s},
            )

    def _make_runner(self, camera: CameraConfig) -> CameraRunner:
        # Here rather than at start-up, so a camera from the registry is checked too.
        police = camera.police
        personnel = police.personnel
        # Personnel alerts are on by default, so only an explicit setting means someone
        # expects them; a default with no channels is not worth a warning on every start.
        asked_for_personnel = personnel.alert and "alert" in personnel.model_fields_set
        wants_alerts = police.alert or (personnel.enabled and asked_for_personnel)
        if camera.analytics.police and wants_alerts and not self.alerts.senders:
            log.warning(
                "police alerts are on but no alert channels are configured; nothing will be sent",
                extra={"camera": camera.id},
            )
        return CameraRunner(
            camera,
            self.config.agent,
            self._adapter_factory(camera),
            capture_factory=self._capture_factory,
            backend_factory=self._backend_factory,
            object_backend_factory=self._object_backend_factory,
            face_backend_factory=self._face_backend_factory,
            text_backend_factory=self._text_backend_factory,
            spool=self.spool,
            hotlists=self.hotlists,
            alerts=self.alerts,
            event_url=self.config.api.event_url if self.config.api is not None else "",
            police_cooldown=self._police_cooldowns.setdefault(camera.id, AlertCooldown()),
            personnel_cooldown=self._personnel_cooldowns.setdefault(camera.id, AlertCooldown()),
            turns=self.turns,
        )

    def apply_registry(self, registry: list[dict[str, object]], *, remember: bool = True) -> None:
        """Reconcile running cameras with the API's registry.

        A camera onboarded in the UI starts here; one disabled there stops;
        one re-enabled starts again. Editing a UI camera's settings restarts
        it with the new ones, and a UI camera the registry no longer lists
        (moved to another agent) stops and is forgotten. Cameras from the
        config file keep their local settings but obey the registry's enabled
        flag, and take its priority when it names one.

        Args:
            registry: Rows from ``GET /v1/agent/cameras``.
            remember: Keep the rows in ``REGISTRY_FILE`` for the next start;
                false when they were read from that file.
        """
        if self._stop.is_set():
            return
        with self._lock:
            self._last_registry = list(registry)
        listed: set[str] = set()
        for row in registry:
            listed.add(str(row.get("id", "")))
            with self._lock:
                self._apply_row(row)
        self._forget_unlisted(listed)
        with self._lock:
            self._registry_read = True
        if remember:
            self._remember_registry(registry)

    def queue_face_hits(self, hits: list[dict[str, object]]) -> list[str]:
        """Queue an alert for each face hot list hit the API hands back at a heartbeat.

        Returns:
            The event ids handled, for the uplink to acknowledge (``FaceHitAlerts``).
        """
        return self._face_hits(hits)

    def registry_lost(self, revoked: bool) -> None:
        """Stop the cameras the API may now give another worker.

        A worker cut off from the API stops its shared cameras before the API
        hands them to another, so no camera runs twice and no sighting is
        posted twice; a worker alone keeps them, since no other could take
        them. A worker whose key was refused (removed on the API's /edge
        page) stops every camera the API gave it. The next registry read
        starts them again.
        """
        with self._lock:
            kept = (
                set()
                if revoked
                else {str(r.get("id", "")) for r in self._last_registry if not r.get("shared")}
            )
        # Not a registry read: the watchdog still asks for one.
        self._forget_unlisted(kept)

    def _apply_row(self, row: dict[str, object]) -> None:
        """Start, stop or update one camera from its registry row; call with the lock held."""
        camera_id = str(row.get("id", ""))
        enabled = bool(row.get("enabled", True))
        raw = row.get("config")
        credentials = row.get("credentials")
        # The camera's sign-in, held in the environment where its adapter looks for it.
        resigned = False
        if isinstance(credentials, dict) and credentials:
            keep_values(credentials)
            resigned = self._credentials.get(camera_id) not in (None, credentials)
            self._credentials[camera_id] = credentials
        if resigned:
            self._refused.pop(camera_id, None)
        if camera_id in self._refused and self._refused[camera_id] != raw:
            # Edited since they were refused: a refusal of the new settings is news.
            del self._refused[camera_id]
        known = self._configs.get(camera_id)
        if camera_id in self._from_file:
            known = self._registry_priority(camera_id, raw)
        elif row.get("source") == "ui":
            known = self._registry_config(camera_id, raw, known, enabled=enabled, resigned=resigned)
        if known is None:
            return
        runner = self._runners.get(camera_id)
        if not enabled and runner is not None:
            log.info("camera disabled in registry, stopping", extra={"camera": camera_id})
            del self._runners[camera_id]
            self._disabled.add(camera_id)
            self._retire(camera_id, runner)
        elif enabled and runner is None:
            if self._still_stopping(camera_id):
                log.warning(
                    "camera is still stopping; it starts at a later poll",
                    extra={"camera": camera_id},
                )
                return
            log.info("camera enabled in registry, starting", extra={"camera": camera_id})
            self._disabled.discard(camera_id)
            try:
                runner = self._make_runner(known)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                # Missing credentials on this host: report, keep the rest running.
                self._report_refusal(camera_id, raw, "camera could not start", exc)
                return
            self._refused.pop(camera_id, None)
            self._runners[camera_id] = runner
            runner.start()

    def _registry_priority(self, camera_id: str, raw: object) -> CameraConfig:
        """Give a config-file camera the priority its registry row names; call with the lock held.

        An admin sets it on the camera's page, and it goes ahead of the file's.
        A row that names none, or one this agent does not know, leaves the
        camera at the file's. The camera keeps running: only its place in the
        queue for inference changes. Nothing else of the row is read, since
        the file decides the rest.
        """
        known = self._configs[camera_id]
        asked = raw.get("priority") if isinstance(raw, dict) else None
        priority = asked if asked in RANK else self._file_priority[camera_id]
        if priority == known.priority:
            return known
        config = known.model_copy(update={"priority": priority})
        self._configs[camera_id] = config
        runner = self._runners.get(camera_id)
        if runner is not None:
            runner.reprioritize(config)
        message = "set in registry" if asked in RANK else "back to the config file's"
        log.info("camera priority %s", message, extra={"camera": camera_id, "priority": priority})
        return config

    def _registry_config(
        self,
        camera_id: str,
        raw: object,
        known: CameraConfig | None,
        *,
        enabled: bool,
        resigned: bool = False,
    ) -> CameraConfig | None:
        """Take a UI camera's settings from its registry row; call with the lock held.

        A change to the name or location only is handed to the running camera
        and its workers, so its stream and tracks are kept. Any other change
        replaces the runner: the new one is built before the old one stops, so
        an edit that cannot start on this host (its credentials are not set
        here, say) leaves the camera running on its last good settings, as
        does a row that fails validation. Both are retried at the next poll.
        A camera that is off takes the new settings when it starts. A new
        sign-in (``resigned``) replaces the runner as a change of settings does.

        The replacement starts only once the old runner and its workers have
        ended. If they have not within the wait, the caller starts the camera
        at a later poll, when they have: two runners on one camera would both
        read it and write the same event directories.
        """
        try:
            config = camera_from_registry(dict(raw) if isinstance(raw, dict) else {})
        except ValueError as exc:
            self._report_refusal(camera_id, raw, "registry camera rejected", exc)
            return known
        if known is None:
            log.info("camera onboarded from registry", extra={"camera": camera_id})
        elif config != known or resigned:
            runner = self._runners.get(camera_id)
            if runner is not None and not resigned and _differs_only_in_labels(config, known):
                log.info("camera renamed in registry", extra={"camera": camera_id})
                runner.relabel(config)
            elif runner is not None and enabled:
                try:
                    replacement = self._make_runner(config)
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    self._report_refusal(
                        camera_id,
                        raw,
                        "camera settings changed in registry but cannot start; "
                        "keeping the last good settings",
                        exc,
                    )
                    return known
                log.info(
                    "camera settings changed in registry, restarting", extra={"camera": camera_id}
                )
                del self._runners[camera_id]
                if self._retire(camera_id, runner):
                    self._refused.pop(camera_id, None)
                    self._runners[camera_id] = replacement
                    replacement.start()
            elif runner is not None:
                # Disabled in the same edit: the caller stops it.
                log.info("camera settings changed in registry", extra={"camera": camera_id})
        self._configs[camera_id] = config
        return config

    def _report_refusal(self, camera_id: str, raw: object, message: str, exc: Exception) -> None:
        """Log that a camera's registry row cannot be used; call with the lock held.

        The registry offers the same row again at every poll. Only its first
        refusal is an error, with the traceback; the repeats are warnings. The
        watchdog restarts the agent on a burst of errors, and a few standing
        bad edits must not add up to one.
        """
        if camera_id in self._refused and self._refused[camera_id] == raw:
            log.warning(
                "%s (the same settings as at the last poll)",
                message,
                extra={"camera": camera_id, "error": str(exc)},
            )
            return
        self._refused[camera_id] = raw
        log.error(message, extra={"camera": camera_id}, exc_info=exc)

    def _retire(self, camera_id: str, runner: CameraRunner) -> bool:
        """Stop a runner already taken out of ``_runners``; call with the lock held.

        Returns:
            Whether it and its workers have ended. One that has not is kept in
            ``_stopping``, so the camera is not started again beside it.
        """
        runner.stop()
        if not _still_running(runner):
            return True
        log.warning("camera is slow to stop", extra={"camera": camera_id})
        self._stopping[camera_id] = runner
        return False

    def _still_stopping(self, camera_id: str) -> bool:
        """Whether a retired runner of this camera has yet to end; call with the lock held."""
        old = self._stopping.get(camera_id)
        if old is None:
            return False
        if _still_running(old):
            return True
        del self._stopping[camera_id]
        return False

    def _forget_unlisted(self, listed: set[str]) -> None:
        """Stop and forget UI cameras the registry no longer offers this agent."""
        with self._lock:
            gone = [c for c in self._configs if c not in self._from_file and c not in listed]
            for camera_id in gone:
                log.info("camera no longer assigned here, stopping", extra={"camera": camera_id})
                del self._configs[camera_id]
                self._disabled.discard(camera_id)
                self._refused.pop(camera_id, None)
                self._credentials.pop(camera_id, None)
                runner = self._runners.pop(camera_id, None)
                if runner is not None:
                    self._retire(camera_id, runner)

    def _remember_registry(self, registry: list[dict[str, object]]) -> None:
        """Keep the registry on disk, so the next start knows its cameras without the API."""
        if not self._stored:
            return
        path = self.config.agent.data_dir / REGISTRY_FILE
        try:
            # Never a camera's sign-in: only what the config file would have held.
            plain = [{k: v for k, v in row.items() if k != "credentials"} for row in registry]
            body = json.dumps({"cameras": plain}, sort_keys=True)
            if body == self._registry_saved:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial")
            partial.write_text(body)
            partial.replace(path)
        except (OSError, TypeError, ValueError) as exc:
            log.warning("camera registry not saved", extra={"error": str(exc)})
            return
        self._registry_saved = body

    def _restore_registry(self) -> None:
        """Start from the registry as last read, until the API answers.

        Without it, an edge whose cameras all come from the UI would run none
        of them after a restart while the API is out of reach. What the file
        holds may be out of date by then (a camera moved or disabled since);
        the first poll that succeeds corrects it.
        """
        path = self.config.agent.data_dir / REGISTRY_FILE
        if not self._stored:
            # Left by a version that ran from a config file: a worker keeps none.
            path.unlink(missing_ok=True)
            return
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.warning("saved camera registry not read", extra={"error": str(exc)})
            return
        rows = data.get("cameras") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            log.warning("saved camera registry not read", extra={"error": "no cameras list"})
            return
        log.info("applying the saved camera registry", extra={"cameras": len(rows)})
        self.apply_registry([row for row in rows if isinstance(row, dict)], remember=False)

    def _offer_file(self) -> None:
        """Offer the config file to the API and, once an admin takes it over, let go of it.

        Every setting is then kept by the API, so the agent hands over the
        secret values the file named, notes in its data dir that the file is
        no longer to be run from, and exits to be restarted without it. If a
        step fails nothing is noted, and the next heartbeat tries again.

        Raises:
            ApiError: If the API does not take the offer or the values.
        """
        if self.uplink is None or self._offer is None or self.failure is not None:
            return
        try:
            taken = self.uplink.client.offer(self._offer)
        except ApiRejectedError as exc:
            if exc.status != 404:
                raise
            if not self._offer_unknown:
                self._offer_unknown = True
                log.info("the API predates config file offers; still running from the file")
            return
        if not taken:
            return
        names = self._offer.get("names")
        values = {
            name: os.environ[name]
            for name in (names if isinstance(names, list) else [])
            if isinstance(name, str) and os.environ.get(name)
        }
        kept = self.uplink.client.send_values(values) if values else []
        mark_taken_over(self.config.agent.data_dir, kept, file_mark(self._offer))
        log.info("the API took over the config file; restarting without it", extra={"kept": kept})
        self.fail("the API took over the config file")

    def _settings_version(self, version: str) -> None:
        """Exit to be restarted when the API's settings are no longer those started on.

        The settings reach every part of the agent (its alert channels, its
        watchdog, how often it reports), so a worker takes new ones by
        starting again: Docker restarts it and it asks for them.
        """
        if self._config_version and version != self._config_version and self.failure is None:
            log.info("settings changed on the server; restarting to take them")
            self.fail("settings changed on the server")

    def _standing_problems(self) -> list[str]:
        """Problems the watchdog cannot see in any runner: this agent has nothing to run.

        With no camera in the config file, the cameras come from the registry.
        Until one has been read, from the API or the saved file, a wrong agent
        key or an API out of reach leaves the agent idle, and it must not
        report itself healthy.
        """
        with self._lock:
            idle = self.uplink is not None and not self._from_file and not self._registry_read
        if not idle:
            return []
        return ["no cameras: the config file lists none and no camera registry has been read"]

    def samples(self) -> list[Sample]:
        """All metrics: agent uptime plus every runner's samples."""
        out = [
            Sample(
                "lechuza_agent_uptime_seconds",
                time.time() - self.started_at,
                "gauge",
                "Agent uptime",
            )
        ]
        if self.uplink is not None:
            up = self.uplink.stats()
            out.append(
                Sample(
                    "lechuza_uplink_pending_events",
                    up.pending,
                    "gauge",
                    "Events waiting to be sent to the API",
                )
            )
            out.append(
                Sample("lechuza_uplink_sent_total", up.sent, "counter", "Events sent to the API")
            )
            out.append(
                Sample(
                    "lechuza_uplink_failed_total",
                    up.failed,
                    "counter",
                    "Event send attempts that failed",
                )
            )
            out.append(
                Sample(
                    "lechuza_uplink_heartbeats_total",
                    up.heartbeats,
                    "counter",
                    "Heartbeats delivered",
                )
            )
        stats = self.alerts.stats()
        out.append(
            Sample(
                "lechuza_alerts_queued_total",
                stats.queued,
                "counter",
                "Alerts queued (hot list hits and police vehicles)",
            )
        )
        out.append(
            Sample(
                "lechuza_alerts_delivered_total",
                stats.delivered,
                "counter",
                "Alerts delivered",
            )
        )
        out.append(
            Sample(
                "lechuza_alerts_failed_total",
                stats.failed,
                "counter",
                "Alerts dropped after retries",
            )
        )
        if self.watchdog is not None:
            out.extend(self.watchdog.samples())
        for runner in self.runners:
            out.extend(runner.samples())
        with self._lock:
            disabled = sorted(self._disabled)
        enabled_flag = "Camera enabled in the registry"
        out.extend(
            Sample("lechuza_camera_enabled", 0.0, "gauge", enabled_flag, {"camera": camera_id})
            for camera_id in disabled
        )
        out.extend(
            Sample("lechuza_camera_enabled", 1.0, "gauge", enabled_flag, {"camera": r.config.id})
            for r in self.runners
        )
        return out

    def start(self) -> None:
        """Start the metrics endpoint and every camera runner."""
        settings = self.config.agent
        if settings.metrics_enabled:
            self.metrics = MetricsServer(settings.metrics_bind, settings.metrics_port, self.samples)
            self.metrics.start()
        self.alerts.start()
        if self.uplink is not None:
            # Before the uplink starts: its first poll must be applied after the file.
            self._restore_registry()
            self.spool.scan()
            self.uplink.start()
        self.purger.start()
        for runner in self.runners:
            if not runner.is_alive():
                runner.start()
        if settings.watchdog.enabled:
            self.watchdog = Watchdog(
                settings.watchdog,
                runners=lambda: self.runners,
                services=self._services,
                standing=self._standing_problems,
                health_path=settings.data_dir / HEALTH_FILE,
                on_fail=self.fail,
            )
            self.watchdog.start()
        else:
            # Says so to `edge health`, which may not know the settings this agent was sent.
            write_health(
                settings.data_dir / HEALTH_FILE,
                HealthReport(True, time.time(), [], watchdog=False),
            )
        log.info(
            "agent started",
            extra={"agent": settings.name, "cameras": [r.config.id for r in self.runners]},
        )

    def _services(self) -> list[threading.Thread]:
        services: list[threading.Thread] = [self.alerts]
        if self.uplink is not None:
            services.append(self.uplink)
        return services

    def fail(self, reason: str) -> None:
        """Record why the agent must exit and wake :meth:`wait`; the caller then stops it."""
        if self.failure is None:
            self.failure = reason
        self._wake.set()

    def wait(self, timeout: float | None = None) -> None:
        """Block until :meth:`stop` or :meth:`fail` is called, or ``timeout`` seconds pass."""
        self._wake.wait(timeout)

    def stop(self) -> None:
        """Stop runners and the metrics endpoint; safe to call twice."""
        if self._stop.is_set():
            return
        self._stop.set()
        self._wake.set()
        if self.watchdog is not None:
            self.watchdog.stop()
        self._stop_cameras(self.runners)
        if self.alerts.is_alive():
            self.alerts.stop(ALERTS_STOP_S)
        if self.metrics is not None:
            self.metrics.stop()
        if self.uplink is not None and self.uplink.is_alive():
            self.uplink.stop()
        if self.purger.is_alive():
            self.purger.stop()
        log.info("agent stopped")
