"""Pydantic request and response bodies for the agent API."""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Any, ClassVar, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from api.geocode import MAX_ADDRESS
from api.models import Priority

_NOT_PLATE = re.compile(r"[^A-Za-z0-9 ._-]")
"""Characters a plate read may not carry: it is shown in pages and confirm prompts."""
_NOT_LETTERING = re.compile(r"[^A-Za-z0-9 .,'&#/_-]")
"""Characters a line of lettering read on a vehicle may not carry; it is shown in pages."""
MAX_POLICE_READS = 40
"""Text lines kept per police event; the edge keeps the same number."""
MAX_LETTERING_CHARS = 64
"""Longest line of lettering kept; longer lines are cut, not refused, so the event is stored."""
MAX_POLICE_MARKINGS = 16
"""Distinct marking words kept per police event; the edge config allows no more."""


class LocationIn(BaseModel):
    """Camera location as the edge config holds it."""

    model_config = ConfigDict(extra="forbid")

    description: str = ""
    lat: float | None = None
    lon: float | None = None


class CameraIn(BaseModel):
    """A camera as reported by its agent's heartbeat."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    name: str = ""
    location: LocationIn = LocationIn()
    adapter: str = ""
    retention_days: int = Field(default=30, ge=1)
    analytics_alpr: bool = False
    analytics_face: bool = True
    analytics_police: bool = False
    face_cluster_unknowns: bool = False


class AgentIn(BaseModel):
    """Agent identity sent with every heartbeat."""

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    version: str = ""


class Heartbeat(BaseModel):
    """Body of ``POST /v1/agent/heartbeat``.

    ``health`` is read on its own with :class:`AgentHealthIn` once the
    cameras are registered: a report of the wrong shape is dropped, never
    the heartbeat.
    """

    model_config = ConfigDict(extra="forbid")

    agent: AgentIn = AgentIn()
    cameras: list[CameraIn]
    health: dict[str, Any] | None = None


MAX_HEALTH_BYTES = 64 * 1024
"""Largest health report stored; a larger one is dropped."""
_HEALTH_TEXT = 300


class _Report(BaseModel):
    """Part of a health report.

    Fields this API does not know are ignored, so a newer edge's report is still read.
    """

    model_config = ConfigDict(extra="ignore")


class HostHealthIn(_Report):
    """The edge host and the agent's process."""

    platform: str = Field(default="", max_length=128)
    python: str = Field(default="", max_length=32)
    cpus: int = Field(default=0, ge=0)
    load: list[float] | None = Field(default=None, max_length=3)
    memory_total_mb: float | None = None
    memory_available_mb: float | None = None
    process_memory_mb: float | None = None
    process_cpu_percent: float | None = None
    disk_total_gb: float | None = None
    disk_free_gb: float | None = None


class StreamHealthIn(_Report):
    """One of a camera's streams."""

    stream: str = Field(max_length=16)
    connected: bool = False
    fps: float = 0.0
    last_frame_age_s: float | None = None
    reconnects: int = 0
    frames: int = 0


class AnalysisHealthIn(_Report):
    """One kind of analysis on a camera: detection, alpr, face, police, personnel."""

    kind: str = Field(max_length=32)
    ready: int | None = None
    """1 loaded, 0 loading, -1 failed."""
    inference_ms: float | None = None
    frames_analysed: int | None = None
    events: int | None = None


class CameraHealthIn(_Report):
    """How one camera on the edge is doing."""

    id: str = Field(max_length=64)
    enabled: bool | None = None
    hung_restarts: int = 0
    streams: list[StreamHealthIn] = Field(default_factory=list, max_length=4)
    analysis: list[AnalysisHealthIn] = Field(default_factory=list, max_length=12)


class CountsIn(_Report):
    """Counters of the uplink or the alert dispatcher."""

    pending: int = 0
    sent: int = 0
    queued: int = 0
    delivered: int = 0
    failed: int = 0


class DetectorSettingsIn(_Report):
    """How one kind of analysis is set on a camera."""

    on: bool = False
    stream: str = Field(default="", max_length=16)
    every_nth_frame: int | None = None
    model: str = Field(default="", max_length=128)


class CameraSettingsIn(_Report):
    """What a camera on the edge is set to do; no address, URL or secret."""

    id: str = Field(max_length=64)
    adapter: str = Field(default="", max_length=16)
    source: str = Field(default="", max_length=16)
    running: bool = False
    main_stream: str = Field(default="", max_length=32)
    priority: str = Field(default="", max_length=16)
    analytics: list[str] = Field(default_factory=list, max_length=8)
    retention_days: int | None = None
    detectors: dict[str, DetectorSettingsIn] = Field(default_factory=dict, max_length=12)
    fingerprint: str = Field(default="", max_length=64)


class WatchdogSettingsIn(_Report):
    """The edge watchdog's thresholds."""

    on: bool = False
    no_frames_s: float | None = None
    error_limit: int | None = None
    window_s: float | None = None


class EdgeSettingsIn(_Report):
    """The settings in force on an edge, with a fingerprint of its whole config."""

    fingerprint: str = Field(default="", max_length=64)
    heartbeat_s: float | None = None
    thumbnails: str = Field(default="", max_length=32)
    metrics: bool | None = None
    log_level: str = Field(default="", max_length=16)
    watchdog: WatchdogSettingsIn | None = None
    alerts: list[str] = Field(default_factory=list, max_length=8)
    hotlist_max_distance: int | None = None
    cameras: list[CameraSettingsIn] = Field(default_factory=list, max_length=64)


class AgentHealthIn(_Report):
    """The health report an edge sends with each heartbeat (``edge.health_report``)."""

    version: int = 1
    status: Literal["ok", "failing", "unknown"] = "unknown"
    problems: list[str] = Field(default_factory=list, max_length=20)
    errors_recent: int = 0
    uptime_s: float = 0.0
    host: HostHealthIn = HostHealthIn()
    uplink: CountsIn = CountsIn()
    alerts: CountsIn = CountsIn()
    cameras: list[CameraHealthIn] = Field(default_factory=list, max_length=64)
    config: EdgeSettingsIn | None = None

    @field_validator("problems")
    @classmethod
    def _cut_problems(cls, problems: list[str]) -> list[str]:
        return [p[:_HEALTH_TEXT] for p in problems]


class HeartbeatOut(BaseModel):
    """Response to a heartbeat."""

    agent_id: str
    cameras: int
    config: str = ""
    """Fingerprint of the settings a worker would be sent now (``GET /v1/agent/config``);
    empty when it could not be worked out. A worker that started on another restarts."""


class EdgeConfigOut(BaseModel):
    """Response to ``GET /v1/agent/config``: what a worker runs on, besides its cameras."""

    settings: dict[str, object]
    """The ``agent``, ``hotlist``, ``alerts`` and ``api`` parts of the edge config."""
    values: dict[str, str]
    """The secret values the alert channels refer to, by name."""
    version: str


class UploadRequest(BaseModel):
    """Body of ``POST /v1/agent/uploads``: which files an event will upload."""

    model_config = ConfigDict(extra="forbid")

    camera_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    event_id: uuid.UUID
    started_at: datetime
    files: list[
        Literal[
            "plate.jpg",
            "face.jpg",
            "vehicle.jpg",
            "person.jpg",
            "frame.jpg",
            "annotated.jpg",
            "vehicle-2.jpg",
            "vehicle-3.jpg",
            "vehicle-4.jpg",
        ]
    ]


class UploadOut(BaseModel):
    """Presigned PUT URLs and the keys they write."""

    urls: dict[str, str]
    keys: dict[str, str]
    expires_in: int


class PlateIn(BaseModel):
    """The chosen plate read."""

    model_config = ConfigDict(extra="ignore")

    text: str = Field(max_length=16)
    normalized: str = Field(max_length=16)
    ocr_confidence: float
    char_confidences: list[float] = Field(default_factory=list)

    @field_validator("text")
    @classmethod
    def _plate_characters(cls, value: str) -> str:
        # OCR emits letters, digits and padding; anything else is dropped rather
        # than refusing the event, so a quote or bracket never reaches a page.
        return _NOT_PLATE.sub("", value)


class HotlistHitIn(BaseModel):
    """A hot list match made on the edge."""

    model_config = ConfigDict(extra="ignore")

    hotlist: str = Field(max_length=64)
    plate: str = Field(max_length=32)
    normalized: str = Field(max_length=16)
    note: str = Field(default="", max_length=256)
    channels: list[str] = Field(default_factory=list)


class FaceIn(BaseModel):
    """The face the edge chose for a person event."""

    model_config = ConfigDict(extra="ignore")

    box: dict[str, int]
    score: float
    size: int


class LetteringIn(BaseModel):
    """One line of text the edge read on a vehicle."""

    model_config = ConfigDict(extra="ignore")

    text: str
    confidence: float = Field(default=0.0, ge=0, le=1)

    @field_validator("text", mode="before")
    @classmethod
    def _lettering_characters(cls, value: object) -> object:
        # Cut rather than refuse: the edge sends whatever the reader produced, and
        # one long line (a slogan, a web address) must not refuse the event, which
        # would be sent again forever.
        if not isinstance(value, str):
            return value
        return _NOT_LETTERING.sub("", value).strip()[:MAX_LETTERING_CHARS].strip()


class PlateClassIn(BaseModel):
    """The edge's reading of the plate's legend: a State Police, a public or an officer's plate.

    ``police`` is the edge's setting for the kind (``alpr.government.police``):
    whether a plate of this kind makes a police vehicle sighting.
    """

    model_config = ConfigDict(extra="ignore")

    kind: Literal[
        "state_police",
        "public",
        "fop",
        "law_officer",
        "retired_law_officer",
        "fallen_officer",
        "k9s4cops",
    ]
    evidence: Literal["legend", "letters", "serial"] = "legend"
    confidence: float = Field(default=0.0, ge=0, le=1)
    police: bool = False
    reads: list[LetteringIn] = Field(default_factory=list)

    @field_validator("reads")
    @classmethod
    def _first_reads(cls, value: list[LetteringIn]) -> list[LetteringIn]:
        return value[:MAX_POLICE_READS]


class LightsIn(BaseModel):
    """What the edge measured on the vehicle's roof; see ``vision.police``."""

    model_config = ConfigDict(extra="ignore")

    blue_peak: float = Field(default=0.0, ge=0, le=1)
    red_peak: float = Field(default=0.0, ge=0, le=1)
    samples: int = Field(default=0, ge=0)
    lit: bool = False
    flashing: bool = False
    swings: int = Field(default=0, ge=0)
    burst: int = Field(default=0, ge=0)


class AppearanceIn(BaseModel):
    """What the edge's appearance encoder said about the vehicle; see ``vision.police``."""

    model_config = ConfigDict(extra="ignore")

    score: float = Field(default=0.0, ge=0, le=1)
    peak: float = Field(default=0.0, ge=0, le=1)
    samples: int = Field(default=0, ge=0)
    matched: bool = False


class PoliceVehicleIn(BaseModel):
    """The detector's view of the vehicle the verdict is about."""

    model_config = ConfigDict(extra="ignore")

    label: str = Field(default="", max_length=16, pattern=r"^[a-z ]*$")
    confidence: float = Field(default=0.0, ge=0, le=1)
    box: dict[str, int] = Field(default_factory=dict)


PERSON_LOOKS = ("uniform", "tactical", "badge")
"""The looks the edge scores on a person; see ``vision.personnel.LOOKS``."""


class PoliceIn(BaseModel):
    """The edge's police verdict: on a vehicle, on a person, or on a person's face.

    ``subject`` says which. A ``vehicle`` verdict comes on a vehicle event
    and rests on lettering or lights. A ``person`` verdict comes on an
    ``officer`` event and rests on lettering read on the person or on how
    they are dressed. A ``face`` verdict comes on a person (face) event and
    repeats the verdict on the person the face was found on.
    """

    model_config = ConfigDict(extra="ignore")

    subject: Literal["vehicle", "person", "face"] = "vehicle"
    score: float = Field(ge=0, le=1)
    reason: Literal["markings", "lights", "appearance", "uniform", "tactical", "badge"]
    markings: list[str] = Field(default_factory=list)
    reads: list[LetteringIn] = Field(default_factory=list)
    lights: LightsIn = LightsIn()
    appearance: AppearanceIn | None = None
    """Present when the edge ran the appearance signal on the vehicle, whatever the reason."""
    vehicle: PoliceVehicleIn = PoliceVehicleIn()
    looks: dict[Literal["uniform", "tactical", "badge"], AppearanceIn] | None = None
    """Per look, what the edge's looks encoder said about the person, when it ran."""
    person: PoliceVehicleIn | None = None
    """The detector's view of the person a ``person`` verdict is about."""
    person_event: uuid.UUID | None = None
    """On a ``face`` verdict, the ``officer`` event holding the evidence, when one was written."""

    @model_validator(mode="after")
    def _reason_fits_subject(self) -> PoliceIn:
        on_vehicle = self.subject == "vehicle"
        if (self.reason in ("lights", "appearance")) and not on_vehicle:
            msg = f"reason {self.reason} is for vehicles"
            raise ValueError(msg)
        if self.reason in PERSON_LOOKS and on_vehicle:
            msg = f"reason {self.reason} is for people"
            raise ValueError(msg)
        return self

    @field_validator("markings")
    @classmethod
    def _marking_words(cls, value: list[str]) -> list[str]:
        words = [_NOT_LETTERING.sub("", w).strip()[:16] for w in value]
        return list(dict.fromkeys(w for w in words if w))[:MAX_POLICE_MARKINGS]

    @field_validator("reads")
    @classmethod
    def _first_reads(cls, value: list[LetteringIn]) -> list[LetteringIn]:
        # Extra lines are dropped rather than refusing the whole event.
        return value[:MAX_POLICE_READS]


class EventIn(BaseModel):
    """Body of ``POST /v1/agent/events``: the edge's event.json plus S3 keys."""

    model_config = ConfigDict(extra="ignore")

    event_id: uuid.UUID
    camera_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    kind: Literal["vehicle", "person", "officer"] = "vehicle"
    """``person`` is a face sighting; ``officer`` a person judged police, by their body crop."""
    motion: str = "passing"
    track_id: int = 0
    started_at: datetime
    ended_at: datetime
    stream: str = ""
    frame_seq: int = 0
    hits: int = 0
    plate: PlateIn | None = None
    plate_class: PlateClassIn | None = None
    """Set on a plate sighting whose plate the edge read as a government plate."""
    face: FaceIn | None = None
    police: PoliceIn | None = None
    reads: list[dict[str, object]] = Field(default_factory=list)
    model_versions: dict[str, str] = Field(default_factory=dict)
    thresholds: dict[str, float] = Field(default_factory=dict)
    expires_at: datetime | None = None
    keys: dict[str, str] = Field(default_factory=dict)
    hotlist_hits: list[HotlistHitIn] = Field(default_factory=list)


class EventOut(BaseModel):
    """Response to an event post."""

    event_id: uuid.UUID
    created: bool


class CameraOut(BaseModel):
    """A camera as the edge should run it; the agent polls this list."""

    id: str
    enabled: bool
    source: str
    config: dict[str, object]
    credentials: dict[str, str] = {}
    """The secret values the camera's config refers to, by name; held in memory only."""
    shared: bool = False
    """Given from the cameras any worker may run, while other workers are running: one
    of them takes it over once this one goes silent, so this one stops it first."""


class CamerasOut(BaseModel):
    """Response to ``GET /v1/agent/cameras``."""

    cameras: list[CameraOut]


MAX_SDP = 64 * 1024
"""Bound on an SDP offer; real Nest offers are a few kilobytes."""


class NestDeviceOut(BaseModel):
    """Response to ``GET /v1/agent/nest/{camera_id}/device``: what Google reports."""

    device_type: str
    display_name: str
    protocols: list[str]
    max_resolution: tuple[int, int] | None = None
    video_codecs: list[str] = []


class NestOfferIn(BaseModel):
    """Body of ``POST /v1/agent/nest/{camera_id}/webrtc/generate``."""

    model_config = ConfigDict(extra="forbid")

    offer_sdp: str = Field(min_length=1, max_length=MAX_SDP)


class NestSessionIn(BaseModel):
    """Body of the extend and stop calls: the session Google issued."""

    model_config = ConfigDict(extra="forbid")

    media_session_id: str = Field(min_length=1, max_length=1024)


class NestSessionOut(BaseModel):
    """A live WebRTC session; ``answer_sdp`` is empty after an extension."""

    answer_sdp: str = ""
    media_session_id: str
    expires_at: datetime


class RingDeviceOut(BaseModel):
    """Response to ``GET /v1/agent/ring/{camera_id}/device``: what Ring reports."""

    name: str
    kind: str
    online: bool
    battery: bool


class RingLiveOut(BaseModel):
    """Response to ``POST /v1/agent/ring/{camera_id}/live``: what one live view needs.

    ``ticket`` opens Ring's signalling socket and is a secret; ``device_id``
    is the camera the registry holds, which the edge asks that socket for.
    """

    device_id: str
    ticket: str


_YOUTUBE_LINK = re.compile(
    r"^(?:https?://)?(?:www\.|m\.)?"
    r"(?:youtube\.com/(?:watch\?(?:[^#]*&)?v=|live/|embed/)|youtu\.be/)"
    r"(?P<id>[A-Za-z0-9_-]{11})(?:[?&#/].*)?$"
)


def youtube_video_id(value: str) -> str:
    """The video ID in a YouTube watch, live, embed or short link.

    Args:
        value: What was typed into the form: a link or a bare video ID.

    Returns:
        The 11-character ID if ``value`` is a YouTube link, else ``value``
        trimmed, for the form's own checks to accept or refuse.
    """
    match = _YOUTUBE_LINK.match(value.strip())
    return match["id"] if match else value.strip()


_EARTHCAM_LINK = re.compile(
    r"^(?:https?://)?(?:www\.)?earthcam\.com/(?P<page>[a-z0-9_-]+(?:/[a-z0-9_-]+)*)/?"
    r"\?(?:[^#]*&)?cam=(?P<cam>[A-Za-z0-9_-]{1,64})(?:[&#].*)?$"
)


def earthcam_camera(value: str) -> tuple[str, str] | None:
    """The page path and camera name in an EarthCam camera link.

    Args:
        value: What was typed into the form, for example
            ``https://www.earthcam.com/usa/louisiana/neworleans/bourbonstreet/?cam=bourbonstreet``.

    Returns:
        ``(page, cam)``, such as ``("usa/louisiana/neworleans/bourbonstreet",
        "bourbonstreet")``, or ``None`` if ``value`` is not such a link.
    """
    match = _EARTHCAM_LINK.match(value.strip())
    return (match["page"], match["cam"]) if match else None


_CONNECTION: dict[str, tuple[tuple[str, ...], str]] = {
    "dahua": (("host",), "host: required for a Dahua camera"),
    "generic": (("sub_url_env",), "sub_url: required for a camera reached by its stream address"),
    "nest": (
        ("device_id",),
        "device_id: pick the Nest camera (connect the account at /cameras/nest first)",
    ),
    "ring": (
        ("device_id",),
        "device_id: pick the Ring camera (connect the account at /cameras/ring first)",
    ),
    "youtube": (
        ("video_id",),
        "video_id: required for a YouTube live stream (the v= part of its link)",
    ),
    "earthcam": (
        ("page", "cam"),
        "earthcam_link: required for an EarthCam camera (its link with ?cam=)",
    ),
}
"""For each kind of camera: the form fields that reach it, and what to say when one is empty."""


def _require_connection(cleaned: dict[str, object]) -> None:
    """Refuse a camera form that lacks what reaching a camera of its kind takes.

    Raises:
        ValueError: Naming the field to fill in.
    """
    adapter = str(cleaned.get("adapter") or "dahua")
    fields, problem = _CONNECTION.get(adapter, ((), ""))
    filled = all(cleaned.get(name) for name in fields)
    # Ring numbers its cameras; anything else was not picked from the account's list.
    if not filled or (adapter == "ring" and not str(cleaned["device_id"]).isdigit()):
        raise ValueError(problem)


def _where(raw: dict[str, str]) -> dict[str, str]:
    """A camera form's location and street address, tidied, both of which it must have.

    Raises:
        ValueError: If either is missing. The message is shown on the form.
    """
    location = " ".join(raw.get("location", "").split())
    address = " ".join(raw.get("address", "").split())
    if not location:
        msg = "location: required; say where the camera is and what it faces"
        raise ValueError(msg)
    if not address:
        msg = "address: required; the street address the camera is at"
        raise ValueError(msg)
    return {"location": location, "address": address}


class CameraForm(BaseModel):
    """The onboarding form, validated before it becomes a camera row.

    A camera's sign-in is not part of it: the routes take the user name,
    password and stream addresses off the form first and keep them as secret
    values (``api.edgeconf.connection``), leaving the names they are kept under. A camera must
    have a location and a street address; its owner is an account's id,
    which the routes check and fill in.
    """

    model_config = ConfigDict(extra="ignore")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    name: str = Field(default="", max_length=128)
    adapter: Literal["dahua", "generic", "nest", "ring", "earthcam", "youtube"] = "dahua"
    location: str = Field(min_length=1, max_length=256)
    address: str = Field(min_length=1, max_length=MAX_ADDRESS)
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    owner_id: int | None = Field(default=None, ge=1)
    host: str = Field(default="", max_length=128)
    rtsp_port: int = Field(default=554, ge=1, le=65535)
    http_port: int = Field(default=80, ge=1, le=65535)
    channel: int = Field(default=1, ge=1, le=64)
    credentials_env: str = Field(default="DAHUA", pattern=r"^[A-Z][A-Z0-9_]{0,62}$")
    sub_url_env: str = Field(default="", pattern=r"^([A-Z][A-Z0-9_]{0,62})?$")
    main_url_env: str = Field(default="", pattern=r"^([A-Z][A-Z0-9_]{0,62})?$")
    device_id: str = Field(default="", pattern=r"^([A-Za-z0-9_-]{1,256})?$")
    video_id: str = Field(default="", pattern=r"^([A-Za-z0-9_-]{11})?$")
    max_height: int = Field(default=1080, ge=144, le=4320)
    page: str = Field(default="", max_length=200, pattern=r"^([a-z0-9_-]+(/[a-z0-9_-]+)*)?$")
    cam: str = Field(default="", pattern=r"^([A-Za-z0-9_-]{1,64})?$")
    main_stream: Literal["always", "on_demand"] = "always"
    retention_days: int = Field(default=30, ge=1, le=3650)
    analytics_alpr: bool = False
    analytics_face: bool = True
    analytics_police: bool = True
    face_cluster_unknowns: bool = False
    agent_id: str | None = None

    FLAGS: ClassVar[tuple[str, ...]] = (
        "analytics_alpr",
        "analytics_face",
        "analytics_police",
        "face_cluster_unknowns",
    )
    """The form's checkboxes. A browser sends nothing for an unticked one."""

    @classmethod
    def flags(cls, raw: dict[str, str]) -> dict[str, str]:
        """Every checkbox as a submitted form left it, for showing that form again.

        A flag missing from ``raw`` is a box the operator unticked. Filled from
        the defaults or the stored row instead, it would come back ticked on
        the page that reports an error, and be saved so on the next submit.

        Args:
            raw: The submitted form fields.

        Returns:
            Each flag with what was submitted for it, or ``""`` if nothing was.
        """
        return {flag: raw.get(flag, "") for flag in cls.FLAGS}

    @classmethod
    def blank(cls, **raw: str) -> dict[str, str]:
        """Form values to render, with defaults for anything missing."""
        defaults = {
            "id": "",
            "name": "",
            "adapter": "dahua",
            "location": "",
            "address": "",
            # Not a column: the address the coordinates on the form were looked up from
            # (api.routes.ui), so that saving what was found does not ask again.
            "address_checked": "",
            "lat": "",
            "lon": "",
            "owner_id": "",
            "host": "",
            "rtsp_port": "554",
            "http_port": "80",
            "channel": "1",
            "credentials_env": "DAHUA",
            "sub_url_env": "",
            "device_id": "",
            "video_id": "",
            "max_height": "1080",
            "earthcam_link": "",
            "page": "",
            "cam": "",
            "main_url_env": "",
            "main_stream": "always",
            "retention_days": "30",
            "analytics_alpr": "",
            "analytics_face": "1",
            "analytics_police": "1",
            "face_cluster_unknowns": "",
            "agent_id": "",
        }
        if raw.get("adapter") in ("youtube", "earthcam"):
            # A public stream watches passers-by; faces start off, as on the edge.
            defaults["analytics_face"] = ""
        return {**defaults, **raw}

    @classmethod
    def from_form(cls, raw: dict[str, str]) -> CameraForm:
        """Parse urlencoded form fields; empty strings mean "unset".

        Raises:
            ValueError: If a URL or password-like value was typed into the form.
        """
        link = raw.get("earthcam_link", "").strip()
        raw = {k: v for k, v in raw.items() if k != "earthcam_link"}
        if link:
            # The camera's public EarthCam link holds no secret; keep its page and name.
            found = earthcam_camera(link)
            if found is None:
                msg = (
                    "earthcam_link: paste the camera's link from www.earthcam.com, "
                    "with its ?cam= part"
                )
                raise ValueError(msg)
            raw = {**raw, "page": found[0], "cam": found[1]}
        if raw.get("video_id"):
            # A pasted watch link is public and holds no secret; keep its ID.
            raw = {**raw, "video_id": youtube_video_id(raw["video_id"])}
            if not re.fullmatch(r"[A-Za-z0-9_-]{11}", raw["video_id"]):
                msg = "video_id: paste the stream's YouTube link or its 11-character video ID"
                raise ValueError(msg)
        for key, value in raw.items():
            if "://" in value or ("@" in value and key.endswith("_env")):
                msg = f"{key}: a web address or a password does not belong in this field"
                raise ValueError(msg)
        cleaned: dict[str, object] = {k: v for k, v in raw.items() if v != ""}
        for flag in cls.FLAGS:
            cleaned[flag] = raw.get(flag, "") in ("1", "on", "true")
        _require_connection(cleaned)
        cleaned.setdefault("credentials_env", "DAHUA")
        # After the connection, as on the form: how to reach the camera, then where it is.
        cleaned.update(_where(raw))
        return cls.model_validate(cleaned)

    def to_columns(self) -> dict[str, object]:
        """Column values for the camera row."""
        return self.model_dump()


class CameraDetailsForm(BaseModel):
    """Name, location, address and owner of a camera from an edge config file, edited in the UI.

    The connection, analytics and retention stay in the edge config file;
    these fields are registry-only and the edge does not read them back.
    """

    model_config = ConfigDict(extra="ignore")

    name: str = Field(default="", max_length=128)
    location: str = Field(min_length=1, max_length=256)
    address: str = Field(min_length=1, max_length=MAX_ADDRESS)
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    owner_id: int | None = Field(default=None, ge=1)

    @classmethod
    def from_form(cls, raw: dict[str, str]) -> CameraDetailsForm:
        """Parse urlencoded form fields; an empty latitude, longitude or owner means "unset".

        Raises:
            ValueError: If the location or the street address is missing.
        """
        raw = {**raw, **_where(raw)}
        return cls.model_validate({k: v for k, v in raw.items() if v != "" or k == "name"})


MAX_ZONE_POINTS = 64
"""Most vertices one zone polygon may have on the settings form."""

MAX_EXCLUDE_ZONES = 16
"""Most exclusion polygons a camera may have on the settings form."""


def parse_polygon(text: str, what: str) -> list[list[float]]:
    """A zone polygon typed as ``x,y`` pairs separated by spaces.

    The rules are those of ``vision.zones.Zone``, which the API image does
    not carry: at least three points, each a fraction of the frame.

    Args:
        text: For example ``0.1,0.2 0.9,0.2 0.9,0.8``.
        what: The form field, to name in an error.

    Returns:
        The points in the order typed.

    Raises:
        ValueError: If the text is not such a polygon.
    """
    points: list[list[float]] = []
    for pair in text.split():
        try:
            x, y = (float(part) for part in pair.split(","))
        except ValueError:
            msg = f"{what}: write each point as x,y with points separated by spaces"
            raise ValueError(msg) from None
        if not (0 <= x <= 1 and 0 <= y <= 1):
            msg = f"{what}: points are fractions of the frame, between 0 and 1"
            raise ValueError(msg)
        points.append([x, y])
    if len(points) < 3:
        msg = f"{what}: a zone needs at least three points"
        raise ValueError(msg)
    if len(points) > MAX_ZONE_POINTS:
        msg = f"{what}: a zone has at most {MAX_ZONE_POINTS} points"
        raise ValueError(msg)
    return points


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def show_polygon(points: object) -> str:
    """A stored polygon as ``parse_polygon`` reads it; ``""`` for anything else."""
    if not isinstance(points, list):
        return ""
    pairs: list[str] = []
    for point in points:
        if not (isinstance(point, list) and len(point) == 2 and all(map(_is_number, point))):
            return ""
        pairs.append(f"{point[0]:g},{point[1]:g}")
    return " ".join(pairs)


class CameraSettingsForm(BaseModel):
    """Priority, zones and detection settings of a camera onboarded in the UI.

    They are kept in the camera's ``settings`` under ``priority``, ``zones`` and
    ``detection``, as an entry of the edge config file holds them, and reach
    the edge with the rest of the camera (``Camera.edge_config``). The limits
    are those of ``ZonesConfig`` and ``DetectionConfig`` in ``edge/config.py``
    or tighter, so the edge does not refuse what this form accepts.
    """

    model_config = ConfigDict(extra="ignore")

    priority: Priority = "medium"
    zones_include: list[list[float]] | None = None
    zones_exclude: list[list[list[float]]] = Field(default_factory=list)
    detection_enabled: bool = True
    detection_stream: Literal["main", "sub"] = "sub"
    detection_every_nth_frame: int = Field(default=5, ge=1, le=1000)
    detection_min_confidence: float = Field(default=0.5, ge=0, le=1)
    detection_presence_s: float = Field(default=2.0, gt=0, le=3600)
    detection_parked_after_s: float = Field(default=20.0, gt=0, le=86400)

    @classmethod
    def blank(cls, settings: dict[str, object] | None = None) -> dict[str, str]:
        """Form values to render: the stored settings, with the edge's defaults for the rest.

        A stored value the form could not have written (a row edited by hand)
        is shown as its default rather than failing the page.
        """
        stored = dict(settings or {})
        zones = stored.get("zones")
        zones = zones if isinstance(zones, dict) else {}
        detection = stored.get("detection")
        detection = detection if isinstance(detection, dict) else {}
        exclude = zones.get("exclude")
        lines = [show_polygon(p) for p in exclude] if isinstance(exclude, list) else []

        def number(key: str, default: float) -> str:
            value = detection.get(key, default)
            return f"{value if _is_number(value) else default:g}"

        priority = stored.get("priority")
        return {
            "priority": str(priority) if priority in get_args(Priority) else "medium",
            "zones_include": show_polygon(zones.get("include")),
            "zones_exclude": "\n".join(line for line in lines if line),
            "detection_enabled": "" if detection.get("enabled", True) is False else "1",
            "detection_stream": "main" if detection.get("stream") == "main" else "sub",
            "detection_every_nth_frame": number("every_nth_frame", 5),
            "detection_min_confidence": number("min_confidence", 0.5),
            "detection_presence_s": number("presence_s", 2.0),
            "detection_parked_after_s": number("parked_after_s", 20.0),
        }

    @classmethod
    def from_form(cls, raw: dict[str, str]) -> CameraSettingsForm:
        """Parse urlencoded form fields; an empty zone means "none".

        Raises:
            ValueError: If a zone is not a polygon of fractions, or there are too many.
        """
        cleaned: dict[str, object] = {
            k: v.strip()
            for k, v in raw.items()
            if (k.startswith("detection_") or k == "priority") and v.strip()
        }
        # A browser sends nothing for an unticked box.
        cleaned["detection_enabled"] = raw.get("detection_enabled", "") in ("1", "on", "true")
        include = raw.get("zones_include", "").strip()
        if include:
            cleaned["zones_include"] = parse_polygon(include, "zones_include")
        lines = [line for line in raw.get("zones_exclude", "").splitlines() if line.strip()]
        if len(lines) > MAX_EXCLUDE_ZONES:
            msg = f"zones_exclude: at most {MAX_EXCLUDE_ZONES} zones"
            raise ValueError(msg)
        cleaned["zones_exclude"] = [parse_polygon(line, "zones_exclude") for line in lines]
        return cls.model_validate(cleaned)

    def zones(self) -> dict[str, object]:
        """The ``zones`` entry of the edge config; empty when no zone is set."""
        out: dict[str, object] = {}
        if self.zones_include is not None:
            out["include"] = self.zones_include
        if self.zones_exclude:
            out["exclude"] = self.zones_exclude
        return out

    def detection(self) -> dict[str, object]:
        """The keys of the edge config's ``detection`` entry that this form sets."""
        return {
            "enabled": self.detection_enabled,
            "stream": self.detection_stream,
            "every_nth_frame": self.detection_every_nth_frame,
            "min_confidence": self.detection_min_confidence,
            "presence_s": self.detection_presence_s,
            "parked_after_s": self.detection_parked_after_s,
        }


class HotlistOut(BaseModel):
    """A hot list assembled from plate rules."""

    name: str
    plates: list[str]
    note: str = ""


class PlateListsOut(BaseModel):
    """Response to ``GET /v1/agent/plates``: lists the edge merges with its hotlist.yaml."""

    hotlists: list[HotlistOut]
    ignore: list[str]
