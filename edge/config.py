# pylint: disable=too-many-lines  # ~1005 lines; move the alert channels out when next touched
"""Edge agent configuration loaded from YAML.

The file carries only non-secret settings. Credentials and RTSP URLs are
named by environment variable so a committed config can never leak a
password; the loader rejects keys that look like inline secrets.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Final, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from edge.turns import Priority
from vision.appearance import DEFAULT_MODEL as DEFAULT_APPEARANCE_MODEL
from vision.appearance import MODELS as APPEARANCE_MODELS
from vision.govplates import LEGEND_WIDTH, PlateKind
from vision.plates import PlateRules
from vision.zones import Zone

NEST_OPEN_TIMEOUT_S: Final = 150.0
"""Longest a Nest capture waits for a session to open. Generous because the SDM
client waits out Google's per-minute command quota and retries throttled calls
for up to 105 s. Here, not in ``edge.nest``, so the config can check
``nest_connect_after_s`` against it without loading aiortc."""
RING_OPEN_TIMEOUT_S: Final = 75.0
"""Longest a Ring capture waits for a live view to open: a ticket from the API,
Ring's signalling socket, its answer (a camera on battery has to wake first)
and the video track."""
RING_CONNECT_AFTER_S: Final = 120.0
"""Seconds a Ring reader may spend opening, or waiting for a new live view's
first frame, before it is treated as wedged. Above the capture's own limits
(75 s to open, 45 s to the first frame), so it only catches a capture that
hangs past them."""
YOUTUBE_CONNECT_AFTER_S: Final = 90.0
"""Seconds a YouTube reader may spend opening, or waiting for a new session's
first frame. Opening asks YouTube for the stream (several requests, 10 s
timeout each), then loads a playlist and a first segment of about 5 s."""

DEFAULT_MARKINGS: Final = (
    "NOPD",
    "POLICE",
    "SHERIFF",
    "OPSO",
    "LSP",
    "STATE POLICE",
    "STATE TROOPER",
)
"""Words on a marked unit in New Orleans: the city police, the Orleans sheriff, and the
Louisiana State Police (LSP), whose units read STATE POLICE and whose officers are
state troopers. A marking of several words matches only when they are read together."""
DEFAULT_SIGNS: Final = ("UBER", "LYFT")
"""Words on the lit sign of a ride-hail car. Read on a vehicle, they mean its flashing
blue is that sign and not a light bar (``police.lights.unless``)."""
MAX_MARKINGS: Final = 16
"""Most marking words a camera may list; the API keeps no more per event."""
DEFAULT_PERSON_MARKINGS: Final = (
    "NOPD",
    "POLICE",
    "SHERIFF",
    "OPSO",
    "FBI",
    "HSI",
    "DEA",
    "ATF",
    "CBP",
    "TROOPER",
    "BORDER PATROL",
    "FEDERALAGENT",
)
"""Words that mark an officer or agent by themselves: POLICE, as on the back of a duty
vest, and the agency names printed on vests and jackets (HSI is an arm of ICE). POLICE
alone also matches a private guard's SECURITY POLICE jacket; a vest that reads only POLICE
is worth that. BORDER PATROL needs both words together on one line; FEDERALAGENT is FEDERAL
AGENT as the reader often joins it. ERO, the other arm of ICE, is left out: street cameras
read it off things that are not police (``docs/DECISIONS.md``, 2026-12-22)."""
DEFAULT_PERSON_PAIRED: Final = ("ICE", "AGENT", "SWAT", "MARSHAL", "FEDERAL", "DEPUTY", "SRT")
"""Words that mark an officer only beside another marking read on the person in the
same frame (POLICE ICE, FEDERAL AGENT, DEPUTY MARSHAL). Alone they are on protest
shirts (ICE OUT), job titles (REAL ESTATE AGENT) and names (MARSHALL, which MARSHAL
matches as a prefix). SRT, a response team's patch, is three letters alone, as ERO was."""
DEFAULT_NEGATIONS: Final = ("ABOLISH", "DEFUND", "MELT", "FUCK", "CHINGA", "STOP")
"""Words that, read on the same person in the same frame as a marking, mean a
slogan on a shirt or a sign (ABOLISH ICE, DEFUND POLICE), not a uniform."""
DEFAULT_NEGATIONS_BEFORE: Final = ("NO", "NOT", "ANTI")
"""Words that cancel a marking only when read right before it in the same line
(NO ICE). Anywhere else on a person they mean nothing: a vest that reads POLICE
may also read BADGE NO 4521."""

FORBIDDEN_KEYS = frozenset(
    {
        "user",
        "username",
        "password",
        "pass",
        "rtsp_url",
        "sub_url",
        "main_url",
        "url",
        "webhook_url",
    }
)
"""Keys that would mean a secret was written into the config file."""


class StreamPolicy(StrEnum):
    """When to keep the main (full-resolution) stream open."""

    ALWAYS = "always"
    """Keep a second RTSP session open continuously."""
    ON_DEMAND = "on_demand"
    """Open the main stream only to upgrade a crop (phase 2)."""


class AnalyticsConfig(BaseModel):
    """Per-camera analytics switches.

    Plate recognition is off until an operator enables it. Face recognition
    is on by default (changed 2026-11-05 at the owner's direction; the design
    originally had it off). Police vehicle detection is on by default too
    (changed 2026-12-07 at the owner's direction): it reads lettering on every
    passing vehicle, which costs CPU. Left unset, it turns itself off on a
    camera that cannot run it (detection off, or the main stream not always
    open); set to true there, the config is refused instead.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    alpr: bool = False
    face: bool = True
    police: bool = True


class PlateRulesConfig(BaseModel):
    """What a read must look like to count as a plate; see ``vision.plates``."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    min_chars: int = Field(default=4, ge=1, le=10)
    max_chars: int = Field(default=8, ge=1, le=12)
    require_digit: bool = True
    """Standard plates always carry a digit; all-letter reads are usually signs."""
    require_letter: bool = False

    def rules(self) -> PlateRules:
        """The validator's view of these settings."""
        return PlateRules(
            min_chars=self.min_chars,
            max_chars=self.max_chars,
            require_digit=self.require_digit,
            require_letter=self.require_letter,
        )


class ParkingConfig(BaseModel):
    """How parked cars are reported: once on arrival, once on departure, never in between."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    min_move: float = Field(default=0.03, gt=0, le=1)
    """Track displacement (fraction of frame width) below which a car is stationary.

    A stationary track this close to a parked car is that car even when the read differs.
    """
    radius: float = Field(default=0.06, gt=0, le=1)
    """How close a later sighting must be to count as the same parking spot."""
    memory_s: float = Field(default=28_800.0, gt=0)
    """Forget a parked car not seen for this long."""


class GovernmentPlatesConfig(BaseModel):
    """Government and police plates: State Police, public and officers' prestige plates.

    The edge reads what is printed on the plate crop of each finished plate
    track with the scene text reader and names the plate's kind
    (``vision.govplates``). The API makes a sighting of a kind listed under
    ``police`` a police vehicle sighting.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = True
    """False loads no text reader in the plate worker and names no plate."""
    police: list[PlateKind] = [
        "state_police",
        "public",
        "fop",
        "law_officer",
        "retired_law_officer",
    ]
    """The kinds that make a police vehicle sighting. A public plate is on every
    government vehicle, a city truck or a school bus as well as a patrol car: take
    ``public`` out to have those plates named and tagged but not called police.
    ``fop``, ``law_officer`` and ``retired_law_officer`` are on officers' own
    vehicles. ``fallen_officer`` (an officer's family) and ``k9s4cops`` (anyone
    who gives to the charity) are named and tagged but left out by default."""
    public_serial_alone: bool = False
    """True names a six-digit read a public plate with none of ``PUBLIC`` read beside
    it. Other states' plates, and a read that lost its letters, are six digits too."""
    min_text_confidence: float = Field(default=0.5, ge=0, le=1)
    """Lines the text reader scores below this are not read as a legend."""
    crop_width: int = Field(default=LEGEND_WIDTH, ge=64, le=1920)
    """Plate crops narrower than this are enlarged before the legend is read."""
    onnx_threads: int = Field(default=2, ge=0)
    """ONNX Runtime threads for the text reader; 0 keeps its default."""


class AlprConfig(BaseModel):
    """Plate recognition settings; used only when ``analytics.alpr`` is on."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    stream: Literal["main", "sub"] = "main"
    """Which stream to analyse. Plates in the 704x576 sub stream are too small to read."""
    every_nth_frame: int = Field(default=5, ge=1)
    """Analyse one frame in this many; 5 gives 5 fps from a 25 fps stream."""
    onnx_threads: int = Field(default=2, ge=0)
    """ONNX Runtime threads per model session; 0 lets it take every core (see vision/onnx.py)."""
    detector_model: str = "yolo-v9-t-640-license-plate-end2end"
    ocr_model: str = "cct-xs-v2-global-model"
    min_detection_confidence: float = Field(default=0.4, ge=0, le=1)
    min_ocr_confidence: float = Field(default=0.5, ge=0, le=1)
    """A read is kept only if its weakest character clears this."""
    plate_rules: PlateRulesConfig = PlateRulesConfig()
    government: GovernmentPlatesConfig = GovernmentPlatesConfig()
    parking: ParkingConfig = ParkingConfig()
    max_missed_frames: int = Field(default=10, ge=1)
    """Analysed frames without a match before a track ends and its event is written."""
    min_hits: int = Field(default=2, ge=1)
    """Reads needed before a track counts; filters single-frame false positives."""
    max_jump_fraction: float = Field(default=0.25, gt=0, le=1)
    """Largest centroid move between analysed frames, as a fraction of frame width."""
    log_plate_text: bool = True
    """Put plate text in log lines; set false to log only character counts."""
    include_zone: list[list[float]] | None = None
    """Polygon of (x, y) fractions; plates outside it are ignored. None means anywhere."""
    exclude_zones: list[list[list[float]]] = Field(default_factory=list)
    """Polygons of (x, y) fractions; plates centred inside any are ignored (signs, driveway)."""

    @field_validator("include_zone")
    @classmethod
    def _valid_include(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        if value is not None:
            Zone(value)  # raises ValueError with a clear message
        return value

    @field_validator("exclude_zones")
    @classmethod
    def _valid_excludes(cls, value: list[list[list[float]]]) -> list[list[list[float]]]:
        for polygon in value:
            Zone(polygon)
        return value


class ZonesConfig(BaseModel):
    """Camera-level zones shared by detection and plate recognition."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    include: list[list[float]] | None = None
    """Polygon of (x, y) fractions; detections outside it are ignored."""
    exclude: list[list[list[float]]] = Field(default_factory=list)
    """Polygons of (x, y) fractions; detections centred inside any are ignored."""

    @field_validator("include")
    @classmethod
    def _valid_include(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        if value is not None:
            Zone(value)
        return value

    @field_validator("exclude")
    @classmethod
    def _valid_excludes(cls, value: list[list[list[float]]]) -> list[list[list[float]]]:
        for polygon in value:
            Zone(polygon)
        return value


class DetectionConfig(BaseModel):
    """Vehicle and person detection on the sub stream; on by default."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = True
    stream: Literal["main", "sub"] = "sub"
    every_nth_frame: int = Field(default=5, ge=1)
    onnx_threads: int = Field(default=2, ge=0)
    """ONNX Runtime threads per model session; 0 lets it take every core (see vision/onnx.py)."""
    model: str = "rf-detr-nano-384-coco"
    min_confidence: float = Field(default=0.5, ge=0, le=1)
    presence_s: float = Field(default=2.0, gt=0)
    """Seconds after the last sighting during which a category still counts as present."""
    parked_after_s: float = Field(default=20.0, gt=0)
    """An object still for this long is parked and no longer counts as present."""


class LocationConfig(BaseModel):
    """Where a camera is; stamped on every event."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    description: str = ""
    """Human-readable place, for example a street corner."""
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)


class FaceConfig(BaseModel):
    """Face detection settings; used only when ``analytics.face`` is on."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    stream: Literal["main", "sub"] = "main"
    """Faces are found inside person boxes cut from this stream."""
    every_nth_frame: int = Field(default=5, ge=1)
    onnx_threads: int = Field(default=2, ge=0)
    """ONNX Runtime threads per model session; 0 lets it take every core (see vision/onnx.py)."""
    min_score: float = Field(default=0.5, ge=0, le=1)
    min_size: int = Field(default=40, ge=16)
    """Shorter side of the face box in pixels on the analysed stream."""
    person_padding: float = Field(default=0.2, ge=0, le=1)
    """Context around a person box before looking for a face."""
    max_missed_frames: int = Field(default=10, ge=1)
    min_hits: int = Field(default=2, ge=1)
    max_jump_fraction: float = Field(default=0.15, gt=0, le=1)


class LightsConfig(BaseModel):
    """How emergency lights are told from paint and reflections; see ``vision.police``."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    band: float = Field(default=0.4, gt=0, le=1)
    """Top fraction of the unpadded vehicle box searched: the roof and the light bar."""
    min_value: int = Field(default=200, ge=0, le=255)
    """HSV value (brightness) a pixel needs to count as lit; a lamp is brighter than paint."""
    min_saturation: int = Field(default=150, ge=0, le=255)
    """HSV saturation a pixel needs; a lamp is near a pure colour, the sky mirrored in
    glass or paint is washed out."""
    min_blue_hue: int = Field(default=108, ge=0, le=179)
    """Lowest OpenCV hue (half of degrees) that is a lamp's blue; the sky, and its
    reflection in a windscreen, sits just below (around 100)."""
    max_blue_hue: int = Field(default=122, ge=0, le=179)
    """Highest OpenCV hue that is a lamp's blue; above it is violet, the colour of a
    Lyft sign."""
    min_fraction: float = Field(default=0.004, gt=0, le=1)
    """Fraction of the band one solid blue patch must cover for the lights to count as on."""
    flash_ratio: float = Field(default=0.6, ge=0, le=1)
    """How far below its peak, as a fraction of the peak, the blue must drop to count as off."""
    min_samples: int = Field(default=4, ge=2)
    """Analysed frames of the vehicle needed before lights can count as flashing."""
    min_swings: int = Field(default=3, ge=1)
    """Changes between on and off needed to count as flashing; shade to sun is one."""
    flash_window: int = Field(default=12, ge=2)
    """Consecutive analysed frames those changes must fall within: a strobe changes every
    few frames, a long pass through shade and past traffic a few times a minute."""
    min_bar_fraction: float = Field(default=0.2, ge=0, le=1)
    """Fraction of the band flashing blue must reach at its peak to make a police vehicle
    by itself: a light bar and its glow. Below it the blue is as small as the lit Uber or
    Lyft sign on a dashboard, and counts only with red beside it. 0 takes every strobe."""
    min_red_fraction: float = Field(default=0.05, gt=0, le=1)
    """Fraction of the band lit red must reach for a smaller flashing blue to count: the
    red half of a marked unit's bar, which a ride-hail sign does not have. The red must
    itself flash by the same test as blue; red that stays lit is paint."""
    unless: list[str] = Field(default_factory=lambda: list(DEFAULT_SIGNS))
    """Words that, read anywhere on a vehicle, mean its lights are a ride-hail sign's:
    flashing blue never makes that vehicle police. Matched as markings are, and like them
    must be read in ``min_marking_frames`` frames. May be empty."""

    @field_validator("unless")
    @classmethod
    def _tidy_unless(cls, value: list[str]) -> list[str]:
        return _tidy_words(value, "lights.unless", required=False)

    @model_validator(mode="after")
    def _limits_can_be_met(self) -> Self:
        # ``min_swings`` changes on consecutive frames span ``min_swings`` frames,
        # so a window that short can still hold them; a shorter one never can.
        if self.flash_window < self.min_swings:
            msg = "lights: flash_window must be at least min_swings, or nothing can flash"
            raise ValueError(msg)
        if self.max_blue_hue < self.min_blue_hue:
            msg = "lights: max_blue_hue must be at least min_blue_hue, or no pixel is blue"
            raise ValueError(msg)
        return self


class AppearanceConfig(BaseModel):
    """Evidence beside the police verdict: does the vehicle look like a police unit?

    Off by default. When on, the agent needs the pinned image encoder on
    disk (``edge fetch-models`` puts it there; nothing downloads at run
    time) and scores every crop it reads; see ``vision.appearance``. The
    score is recorded on a vehicle the lettering or the lights made police;
    looks alone never make one (since 2026-12-07).
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    model: str = DEFAULT_APPEARANCE_MODEL
    """Which pinned encoder; the names are the keys of ``vision.appearance.MODELS``."""
    models_dir: Path = Path("models")
    """Where ``edge fetch-models`` writes the encoder and the agent reads it."""
    head: Path | None = None
    """A head from ``scripts/police_head.py``; ``None`` is the shipped zero-shot head."""
    threshold: float = Field(default=0.9, gt=0, lt=1)
    """A track whose median crop probability reaches this looks like a police unit."""
    min_samples: int = Field(default=2, ge=1)
    """Scored crops of the vehicle needed before it can be said to look like one."""

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        if value not in APPEARANCE_MODELS:
            msg = f"appearance.model must be one of {sorted(APPEARANCE_MODELS)}, not {value!r}"
            raise ValueError(msg)
        return value

    def model_path(self) -> Path:
        """The encoder file for ``model`` under ``models_dir``."""
        return self.models_dir / APPEARANCE_MODELS[self.model].file


def _tidy_words(value: list[str], what: str, *, required: bool = True) -> list[str]:
    """Strip, deduplicate without regard to case, and bound a list of words."""
    seen: dict[str, str] = {}
    for word in (w.strip() for w in value):
        if word:
            seen.setdefault(word.upper(), word)
    words = list(seen.values())
    if required and not words:
        msg = f"{what}: at least one word is required"
        raise ValueError(msg)
    if any(len(w) > 16 for w in words):
        msg = f"{what}: a word may have at most 16 characters"
        raise ValueError(msg)
    if len(words) > MAX_MARKINGS:
        msg = f"{what}: at most {MAX_MARKINGS} words"
        raise ValueError(msg)
    return words


class PersonLooksConfig(BaseModel):
    """How a person is dressed: a uniform, tactical kit, a badge; see ``vision.personnel``.

    Off by default. When on, the agent needs the pinned image encoder on
    disk (``edge fetch-models``; the encoder is ``police.appearance.model``
    under ``police.appearance.models_dir``) and one head per look. The
    shipped heads are trained on press photographs and were not measured
    on this site's cameras.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    decide: bool = False
    """True lets a matched look make a person police without any lettering.
    False, the default, records the looks on a person the lettering made
    police and nothing more, as ``police.appearance`` does for vehicles: about one civilian
    crop in a hundred held out reached each look's threshold, and a camera sees mostly those."""
    heads_dir: Path | None = None
    """Where the heads from ``scripts/police_head.py`` are; ``None`` is the shipped ones."""
    threshold: float = Field(default=0.9, gt=0, lt=1)
    """A track whose median crop probability for a look reaches this shows that look."""
    min_samples: int = Field(default=3, ge=1)
    """Scored crops of the person needed before a look can match."""


class PersonnelConfig(BaseModel):
    """Police personnel detection on person boxes; runs when ``analytics.police`` is on.

    The stream, frame sampling, text confidence, thread count and tracker
    limits are the ones of ``police``; only what differs for people is here.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = True
    markings: list[str] = Field(default_factory=lambda: list(DEFAULT_PERSON_MARKINGS), min_length=1)
    """Words that mark an officer alone; a read matches a whole word, case and 0/O folded."""
    paired: list[str] = Field(default_factory=lambda: list(DEFAULT_PERSON_PAIRED))
    """Words that mark an officer only beside a second distinct marking read in the same frame."""
    unless: list[str] = Field(default_factory=lambda: list(DEFAULT_NEGATIONS))
    """A frame in which one of these is also read on the person gives no marking."""
    unless_before: list[str] = Field(default_factory=lambda: list(DEFAULT_NEGATIONS_BEFORE))
    """One of these read right before a marking in the same line cancels that marking."""
    min_marking_frames: int = Field(default=2, ge=1)
    """Analysed frames a marking must be read in before lettering decides the verdict."""
    person_padding: float = Field(default=0.05, ge=0, le=1)
    """Context around a person box before reading it."""
    min_person_px: int = Field(default=64, ge=16)
    """Width of the person box on the analysed stream below which the crop is not read."""
    max_crop_width: int = Field(default=480, ge=64)
    """Crops wider than this are shrunk before reading."""
    looks: PersonLooksConfig = PersonLooksConfig()
    face_hold_s: float = Field(default=60.0, ge=0)
    """Longest a finished face waits for its person's verdict before its event is
    written with what is known so far; a person still in view may yet turn and
    show lettering."""

    alert: bool = True
    """Send each police personnel event to the channels under ``alerts:``; on by default.
    Nothing is sent while ``alerts:`` lists no channels."""
    alert_cooldown_s: int = Field(default=600, ge=0)
    """Seconds after a personnel alert from this camera during which further
    personnel events are held; the newest goes out when it ends, with the
    count of the rest. Separate from the vehicle cooldown. 0 alerts on every event."""

    @field_validator("markings")
    @classmethod
    def _tidy_markings(cls, value: list[str]) -> list[str]:
        return _tidy_words(value, "personnel.markings")

    @field_validator("paired")
    @classmethod
    def _tidy_paired(cls, value: list[str]) -> list[str]:
        return _tidy_words(value, "personnel.paired", required=False)

    @field_validator("unless")
    @classmethod
    def _tidy_unless(cls, value: list[str]) -> list[str]:
        return _tidy_words(value, "personnel.unless", required=False)

    @field_validator("unless_before")
    @classmethod
    def _tidy_unless_before(cls, value: list[str]) -> list[str]:
        return _tidy_words(value, "personnel.unless_before", required=False)


class PoliceConfig(BaseModel):
    """Police detection settings; used only when ``analytics.police`` is on.

    Vehicles are judged by the settings here, people by ``personnel``.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    stream: Literal["main", "sub"] = "main"
    """Vehicle crops are cut from this stream; lettering needs the main stream's resolution."""
    every_nth_frame: int = Field(default=5, ge=1)
    onnx_threads: int = Field(default=2, ge=0)
    """ONNX Runtime threads per model session; 0 lets it take every core (see vision/onnx.py)."""
    markings: list[str] = Field(default_factory=lambda: list(DEFAULT_MARKINGS), min_length=1)
    """Words that mark a police vehicle; a read matches a whole word, case and 0/O folded."""
    min_text_confidence: float = Field(default=0.5, ge=0, le=1)
    """Text lines the reader scores below this are dropped before matching."""
    min_marking_frames: int = Field(default=2, ge=1)
    """Analysed frames a marking must be read in before lettering decides the verdict."""
    vehicle_padding: float = Field(default=0.1, ge=0, le=1)
    """Context around a vehicle box before reading it."""
    min_vehicle_px: int = Field(default=120, ge=16)
    """Shorter side of the vehicle box on the analysed stream below which the crop is not read."""
    max_crop_width: int = Field(default=640, ge=64)
    """Crops wider than this are shrunk before reading; door lettering stays legible."""
    lights: LightsConfig = LightsConfig()
    appearance: AppearanceConfig = AppearanceConfig()
    personnel: PersonnelConfig = PersonnelConfig()
    max_missed_frames: int = Field(default=8, ge=1)
    """Analysed frames without a match before a track ends and its verdict is made."""
    min_hits: int = Field(default=2, ge=1)
    max_jump_fraction: float = Field(default=0.25, gt=0, le=1)
    alert: bool = False
    """Send each police vehicle event to the channels under ``alerts:``; off by default."""
    alert_cooldown_s: int = Field(default=600, ge=0)
    """Seconds after an alert from this camera during which further police events are
    held, not sent; when it ends the newest held one is sent with the count of the
    rest. 0 alerts on every event."""

    @field_validator("markings")
    @classmethod
    def _tidy_markings(cls, value: list[str]) -> list[str]:
        return _tidy_words(value, "markings")


class _CameraBase(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    """Short identifier used in paths and events; lowercase, digits, dashes."""
    name: str = ""
    location: LocationConfig = LocationConfig()
    retention_days: int = Field(default=30, ge=1)
    """Events and their files are deleted this many days after they happen."""
    priority: Priority = "medium"
    """Whose inference goes first when the host cannot keep up with every camera; see
    ``edge.turns``. Between cameras of one priority the turns are shared.
    ``normal``, the old name of ``medium``, is still read."""
    main_stream: StreamPolicy = StreamPolicy.ALWAYS
    analytics: AnalyticsConfig = AnalyticsConfig()
    zones: ZonesConfig = ZonesConfig()
    detection: DetectionConfig = DetectionConfig()
    alpr: AlprConfig = AlprConfig()
    face: FaceConfig = FaceConfig()
    police: PoliceConfig = PoliceConfig()

    @field_validator("priority", mode="before")
    @classmethod
    def _old_priority_name(cls, value: object) -> object:
        return "medium" if value == "normal" else value

    @model_validator(mode="after")
    def _streams_are_open(self) -> Self:
        if (
            self.analytics.alpr
            and self.alpr.stream == "main"
            and self.main_stream is not StreamPolicy.ALWAYS
        ):
            msg = f"camera {self.id}: alpr.stream is main but main_stream is not 'always'"
            raise ValueError(msg)
        if (
            self.analytics.face
            and self.face.stream == "main"
            and self.main_stream is not StreamPolicy.ALWAYS
        ):
            msg = f"camera {self.id}: face.stream is main but main_stream is not 'always'"
            raise ValueError(msg)
        if self.analytics.face and not self.detection.enabled:
            msg = (
                f"camera {self.id}: face analytics need detection.enabled "
                "(faces are found in person boxes)"
            )
            raise ValueError(msg)
        if "police" not in self.analytics.model_fields_set and (
            not self.detection.enabled
            or (self.police.stream == "main" and self.main_stream is not StreamPolicy.ALWAYS)
        ):
            # On only by default: a camera that cannot run it keeps loading, without it.
            self.analytics = self.analytics.model_copy(update={"police": False})
        if (
            self.analytics.police
            and self.police.stream == "main"
            and self.main_stream is not StreamPolicy.ALWAYS
        ):
            msg = f"camera {self.id}: police.stream is main but main_stream is not 'always'"
            raise ValueError(msg)
        if self.analytics.police and not self.detection.enabled:
            msg = (
                f"camera {self.id}: police analytics need detection.enabled "
                "(lettering and lights are looked for in vehicle boxes)"
            )
            raise ValueError(msg)
        return self


class DahuaCameraConfig(_CameraBase):
    """A Dahua camera reached by RTSP and the CGI API."""

    adapter: Literal["dahua"]
    host: str
    rtsp_port: int = 554
    http_port: int = 80
    channel: int = 1
    credentials_env: str = "DAHUA"
    """Prefix of the ``_USER`` / ``_PASS`` environment variables."""


class GenericCameraConfig(_CameraBase):
    """Any camera known only by RTSP URLs held in environment variables."""

    adapter: Literal["generic"]
    sub_url_env: str
    main_url_env: str | None = None


class NestCameraConfig(_CameraBase):
    """A Google Nest camera streamed over WebRTC through the Smart Device Management API.

    Nest offers a single stream, so ``sub`` and ``main`` both read it and
    ``main_stream`` has no effect.

    The Google account is connected in the UI (``/cameras/nest``) and the
    camera must be onboarded there; the API makes the SDM calls, so the edge
    needs ``api`` configured and no credentials of its own.
    """

    adapter: Literal["nest"]
    device_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,256}$")
    """SDM device ID, as the UI's Google Nest page lists it; not a secret."""


class RingCameraConfig(_CameraBase):
    """A Ring camera or video doorbell, streamed over WebRTC from Ring's servers.

    Ring offers a single live view, so ``sub`` and ``main`` both read it and
    ``main_stream`` has no effect.

    The Ring account is connected in the UI (``/cameras/ring``) and the
    camera must be onboarded there; the API holds the account, so the edge
    needs ``api`` configured and no credentials of its own.
    """

    adapter: Literal["ring"]
    device_id: str = Field(pattern=r"^[0-9]{1,20}$")
    """Ring's number for the camera, as the UI's Ring page lists it; not a secret."""


class EarthCamCameraConfig(_CameraBase):
    """A public EarthCam webcam, read over HLS from the camera's EarthCam page.

    EarthCam offers a single stream, so ``sub`` and ``main`` both read it and
    ``main_stream`` has no effect. Nothing secret is involved: the stream
    token comes from the public page each time a reader opens.

    Face recognition is off unless ``analytics.face`` is set: these cameras
    watch public places full of passers-by.
    """

    adapter: Literal["earthcam"]
    page: str = Field(pattern=r"^[a-z0-9_-]+(/[a-z0-9_-]+)*$", max_length=200)
    """Path of the camera's page under www.earthcam.com,
    e.g. ``usa/louisiana/neworleans/bourbonstreet``."""
    cam: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    """The camera's name on that page, as in its ``?cam=`` query, e.g. ``bourbonstreet``."""

    @model_validator(mode="before")
    @classmethod
    def _face_off_unless_asked(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        analytics = data.get("analytics")
        if analytics is None:
            return {**data, "analytics": {"face": False}}
        if isinstance(analytics, dict) and "face" not in analytics:
            return {**data, "analytics": {**analytics, "face": False}}
        return data


class YouTubeCameraConfig(_CameraBase):
    """A public YouTube live stream, read as HLS.

    The edge reads one rendition, so ``sub`` and ``main`` both read it and
    ``main_stream`` has no effect. There are no credentials; the stream must
    be public and live.

    Face recognition is off unless ``analytics.face`` is set, as for EarthCam:
    a public live stream usually watches a public place full of passers-by.
    """

    adapter: Literal["youtube"]
    video_id: str = Field(pattern=r"^[A-Za-z0-9_-]{11}$")
    """The ``v=`` part of the watch URL; public, not a secret."""
    max_height: int = Field(default=1080, ge=144)
    """Tallest rendition to read, in pixels. Lower it to save CPU and bandwidth."""

    @model_validator(mode="before")
    @classmethod
    def _face_off_unless_asked(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        analytics = data.get("analytics")
        if analytics is None:
            return {**data, "analytics": {"face": False}}
        if isinstance(analytics, dict) and "face" not in analytics:
            return {**data, "analytics": {**analytics, "face": False}}
        return data


CameraConfig = Annotated[
    DahuaCameraConfig
    | GenericCameraConfig
    | NestCameraConfig
    | RingCameraConfig
    | EarthCamCameraConfig
    | YouTubeCameraConfig,
    Field(discriminator="adapter"),
]


class WatchdogConfig(BaseModel):
    """Self-checks that make the agent exit non-zero, so Docker restarts it.

    Docker's ``restart: unless-stopped`` acts only when the process exits; it
    ignores an unhealthy HEALTHCHECK. The agent therefore exits itself when it
    stops doing its job, rather than trying to repair every failure in place.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = True
    interval_s: float = Field(default=10.0, gt=0)
    """Seconds between checks; the health file is rewritten each time."""
    startup_grace_s: float = Field(default=180.0, ge=0)
    """Seconds after start (model loading, first connects) before frame checks apply."""
    no_frames_s: float = Field(default=300.0, gt=0)
    """Seconds a kept-open stream may go without a decoded frame before the agent exits."""
    stall_s: float = Field(default=120.0, gt=0)
    """Seconds a camera runner's supervision loop may go without ticking."""
    wedge_limit: int = Field(default=6, ge=1)
    """Reader replacements per camera within ``window_s`` that make the agent exit."""
    error_limit: int = Field(default=30, ge=1)
    """ERROR log records within ``window_s`` that make the agent exit."""
    window_s: float = Field(default=600.0, gt=0)
    exit_grace_s: float = Field(default=30.0, gt=0)
    """Seconds a failing agent gets to shut down cleanly before it is killed outright."""


class AgentConfig(BaseModel):
    """Host-wide settings for the edge agent."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str = "edge"
    data_dir: Path = Path("var/edge")
    thumbnails: Literal["on_detection", "always", "off"] = "on_detection"
    """When to write the per-camera thumbnail: only while something in
    ``thumbnail_triggers`` is in frame, every interval regardless, or never."""
    thumbnail_triggers: list[Literal["vehicle", "person"]] = ["vehicle", "person"]
    thumbnail_interval_s: float = Field(default=10.0, gt=0)
    """Minimum seconds between thumbnails."""
    thumbnail_width: int = Field(default=320, gt=0)
    health_interval_s: float = Field(default=60.0, gt=0)
    stale_after_s: float = Field(default=30.0, gt=0)
    """Seconds without a frame before a reader is treated as wedged. On most
    cameras it is also the limit for a stuck open and for a new session's
    first frame; Nest, Ring and YouTube cameras get longer for those."""
    nest_connect_after_s: float = Field(default=180.0, gt=NEST_OPEN_TIMEOUT_S)
    """Seconds a Nest reader may spend opening, or waiting for a new session's
    first frame, before it is treated as wedged. Must be above the capture's own
    limits (150 s to open, 45 s to the first frame): the capture normally gives
    up first and the reader reconnects, so this only catches a capture that
    hangs past them. The watchdog allows a Nest stream this much more silence."""
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    """When the agent gives up and exits so Docker restarts it."""
    inference_slots: int = Field(default=0, ge=0, le=256)
    """Analyses run at once across every camera; the rest wait their turn, highest
    camera ``priority`` first. 0 takes half the CPUs less one, at least two."""
    metrics_bind: str = "127.0.0.1"
    metrics_enabled: bool = True
    metrics_port: int = Field(default=9100, ge=0, le=65535)
    """Port for the LAN metrics endpoint; ``0`` lets the OS pick one."""
    log_level: str = "INFO"
    log_json: bool = True


class HotlistConfig(BaseModel):
    """Where the hot list file lives and how strictly it matches."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    file: Path = Path("hotlist.yaml")
    """YAML with ``lists: [{name, plates, note}]``; reloaded when it changes."""
    max_distance: int = Field(default=0, ge=0, le=2)
    """Characters allowed to differ between a read and an entry (same length)."""


class SlackAlertConfig(BaseModel):
    """Slack incoming webhook."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    type: Literal["slack"]
    url_env: str = "SLACK_WEBHOOK_URL"
    """Environment variable holding the incoming webhook URL."""


class WebhookAlertConfig(BaseModel):
    """Generic JSON POST."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    type: Literal["webhook"]
    url_env: str = "ALERT_WEBHOOK_URL"
    """Environment variable holding the URL."""


class EmailAlertConfig(BaseModel):
    """SMTP email with the plate crop attached."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    type: Literal["email"]
    smtp_host: str
    smtp_port: int = 587
    starttls: bool = True
    from_addr: str
    to: list[str] = Field(min_length=1)
    username_env: str | None = "SMTP_USER"
    password_env: str | None = "SMTP_PASS"  # noqa: S105 - a variable name, not a value


AlertConfig = Annotated[
    SlackAlertConfig | WebhookAlertConfig | EmailAlertConfig, Field(discriminator="type")
]


class ApiConfig(BaseModel):
    """Where the edge posts events. Omit the block to run disconnected."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    url: str = "http://127.0.0.1:8001"
    key_env: str = "LECHUZA_AGENT_KEY"
    """Environment variable holding the agent's API key."""
    heartbeat_s: float = Field(default=60.0, gt=0)
    public_url: str = ""
    """Where the owner opens the pages, for the links in alerts; ``url`` when empty."""

    @property
    def event_url(self) -> str:
        """Base of the event pages linked from alerts, without a trailing slash."""
        return (self.public_url or self.url).rstrip("/")


class EdgeConfig(BaseModel):
    """Top-level edge configuration."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    agent: AgentConfig = AgentConfig()
    api: ApiConfig | None = ApiConfig()
    hotlist: HotlistConfig = HotlistConfig()
    alerts: list[AlertConfig] = Field(default_factory=list)
    cameras: list[CameraConfig] = Field(default_factory=list)
    """Cameras defined on this host. May be empty when ``api`` is set: the
    edge then runs the cameras onboarded for it in the UI."""

    @field_validator("cameras")
    @classmethod
    def _unique_ids(cls, cameras: list[CameraConfig]) -> list[CameraConfig]:
        seen: set[str] = set()
        for camera in cameras:
            if camera.id in seen:
                msg = f"duplicate camera id: {camera.id}"
                raise ValueError(msg)
            seen.add(camera.id)
        return cameras

    @model_validator(mode="after")
    def _has_cameras_somewhere(self) -> Self:
        if not self.cameras and self.api is None:
            msg = (
                "cameras: list at least one camera, "
                "or set api to run the cameras onboarded in the UI"
            )
            raise ValueError(msg)
        return self


def load_config(path: Path) -> EdgeConfig:
    """Read and validate an edge config file.

    Args:
        path: YAML file.

    Returns:
        The validated configuration.

    Raises:
        ValueError: If the file is not a mapping or fails validation.
        OSError: If the file cannot be read.
    """
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        msg = f"{path}: expected a mapping at the top level"
        raise ValueError(msg)
    reject_inline_secrets(raw)
    return EdgeConfig.model_validate(raw)


def reject_inline_secrets(raw: dict[str, object]) -> None:
    """Fail fast if any camera entry carries a key that would hold a secret.

    This runs before pydantic so the error names only the offending keys;
    pydantic's own errors are configured to hide input values as well.

    Args:
        raw: The parsed YAML mapping.

    Raises:
        ValueError: Naming the forbidden keys found.
    """
    entries: list[object] = []
    for key in ("cameras", "alerts"):
        value = raw.get(key)
        if isinstance(value, list):
            entries.extend(value)
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        bad = sorted(FORBIDDEN_KEYS.intersection(k.lower() for k in entry if isinstance(k, str)))
        if bad:
            msg = (
                f"config must not contain {', '.join(bad)}; "
                "put credentials in environment variables and name them instead"
            )
            raise ValueError(msg)


def camera_from_registry(config: dict[str, object]) -> CameraConfig:
    """Validate a camera entry received from the API's registry.

    The same rules as the config file apply: no inline secrets, only
    variable names.

    Args:
        config: The ``config`` mapping from ``GET /v1/agent/cameras``.

    Returns:
        The validated camera config.

    Raises:
        ValueError: If the entry is malformed or carries a secret.
    """
    reject_inline_secrets({"cameras": [config]})
    adapter = TypeAdapter(CameraConfig)
    return adapter.validate_python({k: v for k, v in config.items() if v is not None})
