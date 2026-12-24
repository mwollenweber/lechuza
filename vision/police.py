"""Police vehicle evidence: lettering on the body, emergency lights on the roof, and looks.

Two signals make a vehicle a police vehicle, and nothing else does.
Lettering: the scene text reader (``vision.text``) reads what is painted on
a vehicle crop and the words are compared with a configured list
(``edge.config.DEFAULT_MARKINGS``: NOPD, POLICE, SHERIFF, OPSO, and LSP,
STATE POLICE and STATE TROOPER for Louisiana State Police units) after
folding the digits OCR confuses with letters. Lights: the top band of the
crop is searched for a solid patch of bright blue in the colour of a lamp
(deep and saturated, :data:`LAMP_BLUE_HUE`; the paler blue of sky mirrored
in glass and paint is not it), and a run of samples in which that patch
goes on and off again and again within a few frames is a strobe. A strobe
makes a police vehicle only when it is a light bar's: the blue covers a
large share of the band at its peak (:data:`BAR_BLUE_SHARE`) or lit red
shows beside it (:data:`BAR_RED_SHARE`). A small blue dot going on and off
with no red is the lit Uber or Lyft sign on a dashboard, and so is any
strobe on a vehicle one of those names (``police.lights.unless``) was read
on. (The API adds a third ground, where the plates are: a plate an admin
tagged ``police``.)

Appearance (optional, ``vision.appearance``) is evidence only: a small CLIP
image encoder and a linear head give the probability that the crop looks
like a police unit, and it is recorded beside a verdict the other two
reached. Looks alone never make a verdict: a civilian Explorer looks like
an unmarked one. One :class:`VehicleTracker` groups the per-frame
observations of a vehicle so a verdict rests on its whole pass, not one
frame.

Make and model are not recognised: the pipeline records the detector's
label (car, truck) and the box shape as context, nothing more.
"""

from __future__ import annotations

import re
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Final

import cv2
import norfair
import numpy as np
from norfair.filter import OptimizedKalmanFilterFactory

from vision.alpr import Box
from vision.crops import CUT_OFF_FACTOR, cut_off, subject_quality
from vision.image import Frame
from vision.objects import ObjectDetection
from vision.text import TextRead

_FOLD = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"})
_NOT_WORD = re.compile(r"[^A-Z0-9]+")
PREFIX_MATCH_FROM: Final = 5
"""A marking this long or longer also matches the start of a longer word (SHERIFFS, POLICEMAN)."""
LIGHTS_ONLY_SCORE: Final = 0.7
"""Confidence given to a verdict that rests on flashing lights alone."""
STEADY_LIGHTS_SCORE: Final = 0.3
"""Confidence of steady blue on the roof, which is not enough by itself."""
FLASH_WINDOW: Final = 12
"""Consecutive samples a strobe's on/off changes must fall within; two to four seconds."""
MAX_READ_CHARS: Final = 64
"""Longest text line kept from a read; the API keeps the same (``api.schemas``)."""
LAMP_BLUE_HUE: Final = (108, 122)
"""OpenCV hues (0 to 179, half of degrees) a blue lamp shows: 216 to 244 degrees.

Above it is violet, the colour of a Lyft sign: in the saved pictures of the
lights-only sightings of 2026-12-08 to 2026-12-14, 99% of the lit pixels on
light bars sat at hue 122 or below, and the ride-hail signs that glow violet
sat at 123 and above (``docs/DECISIONS.md``, 2026-12-14).

A blue emergency LED is deep blue, around 225 to 240 degrees. The sky, and
so the sky mirrored in a windscreen, a window or silver paint, is the paler
blue around 200 degrees: over the 47 vehicles the flashing rule wrongly
called police on 2026-12-07, the bright bluish pixels sat at hue 99 in the
middle and 107 at the 99.9th percentile, and none at 108 or above was also
as saturated as :data:`LAMP_SATURATION`."""
LAMP_SATURATION: Final = 150
"""HSV saturation (0 to 255) a pixel needs to be a lamp's blue or red.

A lamp is close to a pure colour; a reflection of the sky is washed out
(median saturation 137 over the same 47 vehicles, 182 at the 99th
percentile, at hues below a lamp's)."""
BAR_BLUE_SHARE: Final = 0.2
"""Share of the roof band flashing blue must reach at its peak to be a light bar's by itself.

Over the 174 vehicles the flashing rule called police from 2026-12-08 to
2026-12-14, the lit sign of a ride-hail car behind its windscreen (Uber's
blue, Lyft's violet) and blue paint in the sun peaked between 0.005 and
0.09 of the band; a light bar, with the glow it throws over its own roof
at night, peaked at 0.2 and above in every sighting an admin labeled
police but two (``docs/DECISIONS.md``, 2026-12-14)."""
BAR_RED_SHARE: Final = 0.05
"""Share of the roof band lit red must reach for a smaller flashing blue to be a light bar's.

A marked unit's bar shows red beside the blue (0.06 to 0.34 of the band on
the units whose blue stayed small in the same sightings); a ride-hail sign
has none, and what else is red in the band, a brake light or a neon sign in
the glass, stayed at 0.024 or below."""
ANY_BLUE_HUE: Final = (95, 135)
"""OpenCV hues of any bright blue, a lamp's or the sky's: the colour test before 2026-12-07.

Measured beside the lamp's blue and never part of a verdict
(:attr:`LightSample.any_blue`): it shows what the lamp test turned away."""
ANY_BLUE_SATURATION: Final = 110
"""HSV saturation of any bright blue; with :data:`ANY_BLUE_HUE`, the test before 2026-12-07."""


def fold(text: str) -> str:
    """Upper-case ``text`` with look-alike digits turned into letters and punctuation to spaces.

    ``N0PD`` becomes ``NOPD`` and ``SHERIFF'S`` becomes ``SHERIFF S``, so a
    read is compared word by word with the configured markings.
    """
    return _NOT_WORD.sub(" ", text.upper()).translate(_FOLD).strip()


@dataclass(frozen=True)
class Marking:
    """A configured word found in a text read."""

    marking: str
    """The configured word, as configured."""
    text: str
    """The line the reader produced."""
    confidence: float

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {"marking": self.marking, "text": self.text, "confidence": round(self.confidence, 4)}


def _word_matches(word: str, key: str) -> bool:
    return word == key or (len(key) >= PREFIX_MATCH_FROM and word.startswith(key))


def _has_phrase(words: Sequence[str], keys: Sequence[str]) -> bool:
    """True when ``keys`` match consecutive words of ``words``, each as one-word markings do."""
    span = len(keys)
    return any(
        all(_word_matches(w, k) for w, k in zip(words[i : i + span], keys, strict=True))
        for i in range(len(words) - span + 1)
    )


def find_markings(reads: Sequence[TextRead], markings: Sequence[str]) -> list[Marking]:
    """The configured markings present in ``reads``, one entry per read and marking.

    A marking matches a whole word of the folded read, or the start of a
    longer word when the marking has at least :data:`PREFIX_MATCH_FROM`
    characters. No edit distance: ``POLICY`` must not read as ``POLICE``.
    A marking of several words (``STATE POLICE``) matches when its words
    are read in order, next to each other, on one line; each word matches
    as a one-word marking would.
    """
    wanted = [(fold(m).split(), m) for m in markings if fold(m)]
    found: list[Marking] = []
    for read in reads:
        words = fold(read.text).split()
        for keys, marking in wanted:
            if _has_phrase(words, keys):
                found.append(Marking(marking=marking, text=read.text, confidence=read.confidence))
    return found


def reads_inside(reads: Sequence[TextRead], box: Box, scale: float = 1.0) -> list[TextRead]:
    """The reads whose centre lies inside ``box``, so lettering beside the vehicle is dropped.

    Args:
        reads: Text lines, in the coordinates of the image that was read.
        box: The vehicle, in the coordinates of the crop before it was resized.
        scale: Width of the image that was read divided by the crop's width.
    """
    kept: list[TextRead] = []
    for read in reads:
        cx = (read.box.x1 + read.box.x2) / 2 / scale
        cy = (read.box.y1 + read.box.y2) / 2 / scale
        if box.x1 <= cx <= box.x2 and box.y1 <= cy <= box.y2:
            kept.append(read)
    return kept


@dataclass(frozen=True)
class LightSample:
    """The largest solid patch of lit blue, and of lit red, as fractions of the roof band."""

    blue: float
    red: float
    any_blue: float = 0.0
    """The same for bright blue of any shade (:data:`ANY_BLUE_HUE`); as
    :func:`light_sample` measures it, never less than ``blue``. Evidence only: a lamp
    overexposed to cyan and the sky in a windscreen both show here and not in ``blue``."""


def _largest_patch(mask: np.ndarray) -> int:
    """Pixels in the largest connected patch of ``mask``; 0 when it is empty."""
    if not mask.any():
        return 0
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def _patch_share(mask: np.ndarray) -> float:
    return _largest_patch(mask) / float(mask.size)


def light_sample(
    image: Frame,
    *,
    band: float = 0.4,
    min_value: int = 200,
    min_saturation: int = LAMP_SATURATION,
    min_blue_hue: int = LAMP_BLUE_HUE[0],
    max_blue_hue: int = LAMP_BLUE_HUE[1],
) -> LightSample:
    """Measure the largest bright lamp-blue patch, and red one, in the top ``band`` of a crop.

    OpenCV's hue runs 0 to 179: a blue lamp sits around 112 to 120, the sky
    around 100, red wraps around 0. A pixel counts only when it is bright,
    saturated and, for blue, within ``min_blue_hue`` to ``max_blue_hue``:
    the sky mirrored in a windscreen or in silver paint is bright and
    bluish too, but paler and nearer cyan, and it flickers as a car moves
    or as leaves move over a parked one, which a looser colour test read
    as a strobe. A blue paint job is dark in shade. Only the largest
    connected patch counts, not every such pixel in the band: a lamp is one
    solid patch, while the scattered bluish pixels of compression noise, a
    windscreen or the traffic behind a distant car add up to as much
    without being a light.

    The sample also carries ``any_blue``, the same patch measured with the
    wider colour test this one replaced (:data:`ANY_BLUE_HUE`,
    :data:`ANY_BLUE_SATURATION`, or the limits given when they are wider
    still). It decides nothing; it records what the lamp test turned away.
    """
    if image.size == 0:
        return LightSample(0.0, 0.0)
    rows = max(1, int(image.shape[0] * band))
    hsv = cv2.cvtColor(np.ascontiguousarray(image[:rows]), cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (val >= min_value) & (sat >= min_saturation)
    blue = lit & (hue >= min_blue_hue) & (hue <= max_blue_hue)
    red = lit & ((hue <= 8) | (hue >= 172))
    any_blue = (
        (val >= min_value)
        & (sat >= min(min_saturation, ANY_BLUE_SATURATION))
        & (hue >= min(min_blue_hue, ANY_BLUE_HUE[0]))
        & (hue <= max(max_blue_hue, ANY_BLUE_HUE[1]))
    )
    return LightSample(
        blue=_patch_share(blue), red=_patch_share(red), any_blue=_patch_share(any_blue)
    )


@dataclass(frozen=True)
class Lights:
    """What a track's light samples add up to."""

    blue_peak: float
    red_peak: float
    samples: int
    lit: bool
    """Blue reached ``min_fraction`` of the roof band in at least one sample."""
    flashing: bool
    """Blue went on and off again and again within a few samples: a strobe, not paint."""
    beacon: bool = False
    """The flashing blue stayed small and no red was lit beside it: the sign on a
    ride-hail car's dashboard, not a light bar. Such a vehicle is not police."""
    swings: int = 0
    """Times the blue changed between on and off across the samples."""
    burst: int = 0
    """Most of those changes that fell within one window of consecutive samples."""
    any_blue_peak: float = 0.0
    """Peak of bright blue of any shade (:attr:`LightSample.any_blue`); evidence only."""
    any_blue_flashing: bool = False
    """Bright blue of any shade passed the same on and off test. With ``flashing``
    false, the lamp's colour limits are what turned the vehicle away: the sky
    flickering in its glass, or a lamp the camera did not render as deep blue."""
    red_swings: int = 0
    """Times the red changed between on and off across the samples."""
    red_flashing: bool = False
    """Red passed blue's own on and off test (``min_swings`` changes within one
    window): a bar's red strobing. Only such red counts beside a small blue; red
    that stays lit, and is dimmed once or twice by something passing in front of
    it or by shade, is paint."""

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {
            "blue_peak": round(self.blue_peak, 4),
            "red_peak": round(self.red_peak, 4),
            "samples": self.samples,
            "lit": self.lit,
            "flashing": self.flashing,
            "beacon": self.beacon,
            "swings": self.swings,
            "burst": self.burst,
            "any_blue_peak": round(self.any_blue_peak, 4),
            "any_blue_flashing": self.any_blue_flashing,
            "red_swings": self.red_swings,
            "red_flashing": self.red_flashing,
        }


def _changes(blues: Sequence[float | None], off_level: float, min_fraction: float) -> list[int]:
    """The samples at which blue went from on to off or back; see :func:`summarize_lights`."""
    changed: list[int] = []
    state = None
    for index, blue in enumerate(blues):
        if blue is None:
            continue  # not measured, but the frame still counts towards the window
        if blue <= off_level:
            now = False
        elif blue >= min_fraction:
            now = True
        else:
            continue  # neither clearly on nor clearly off
        if state is not None and now != state:
            changed.append(index)
        state = now
    return changed


def _burst(changed: Sequence[int], window: int) -> int:
    """The most changes that fall within ``window`` consecutive samples."""
    return max(
        (
            sum(1 for later in changed[i:] if later - first < window)
            for i, first in enumerate(changed)
        ),
        default=0,
    )


def _is_beacon(blue: float, red: float, min_bar_fraction: float, min_red_fraction: float) -> bool:
    """True when flashing blue is too small, with too little flashing red, to be a light bar's."""
    return blue < min_bar_fraction and red < min_red_fraction


def summarize_lights(  # pylint: disable=too-many-locals
    samples: Sequence[LightSample | None],
    *,
    min_fraction: float = 0.004,
    flash_ratio: float = 0.6,
    min_samples: int = 4,
    min_swings: int = 3,
    window: int = FLASH_WINDOW,
    min_bar_fraction: float = BAR_BLUE_SHARE,
    min_red_fraction: float = BAR_RED_SHARE,
) -> Lights:
    """Judge a run of samples: lit when blue peaks high enough, flashing when it goes on and off.

    Each sample is "off" when its blue is at most ``(1 - flash_ratio)`` of
    the peak and "on" when it is above that and at least ``min_fraction``.
    A strobe changes between the two again and again within a few samples;
    a blue car driving out of shade into sun changes once, so it is lit but
    not flashing. The changes must fall within ``window`` consecutive
    samples: three spread over a minute-long pass are a car moving through
    shade and past other traffic, not a strobe.

    Flashing blue is a ``beacon``, and so not a police vehicle's, when its
    peak stays below ``min_bar_fraction`` of the band and red never reaches
    ``min_red_fraction`` while flashing (by the same on and off test as
    blue, ``red_flashing``): the lit Uber or Lyft
    sign behind a windscreen is a small blue or violet dot that flickers
    on camera and is hidden each time someone walks in front of it, while
    a light bar is wide, throws its glow over the roof, and on a marked
    unit has red strobing beside the blue. Red that stays lit is paint.

    The same test is run on each sample's ``any_blue`` and reported as
    ``any_blue_peak`` and ``any_blue_flashing``. Those two are evidence
    and no part of ``lit`` or ``flashing``.

    Args:
        samples: One per analysed frame of the vehicle; ``None`` for a frame in
            which its lights were not measured. Such a frame is no sample but
            takes its place in ``window``, so changes either side of a long
            gap are not taken for a strobe.
        min_fraction: Blue fraction of the band that counts as a light.
        flash_ratio: How far below the peak, as a fraction of it, blue must
            drop to count as off.
        min_samples: Fewer samples than this never count as flashing.
        min_swings: Changes between on and off needed to count as flashing.
        window: Consecutive samples those changes must fall within.
        min_bar_fraction: Peak blue fraction at which flashing blue is a
            light bar's whatever else is seen; 0 takes every strobe.
        min_red_fraction: Peak red fraction at which a smaller flashing
            blue is a light bar's too, when that red is flashing.
    """
    measured = sum(s is not None for s in samples)
    if not measured:
        return Lights(0.0, 0.0, 0, lit=False, flashing=False)
    enough = measured >= min_samples

    def measure(blues: Sequence[float | None]) -> tuple[float, list[int], int]:
        peak = max(b for b in blues if b is not None)
        changed = _changes(blues, (1.0 - flash_ratio) * peak, min_fraction)
        return peak, changed, _burst(changed, window)

    peak, changed, burst = measure([s.blue if s else None for s in samples])
    any_peak, _, any_burst = measure([s.any_blue if s else None for s in samples])
    lit = peak >= min_fraction
    red_peak, red_changed, red_burst = measure([s.red if s else None for s in samples])
    flashing = lit and enough and burst >= min_swings
    # Red lit beside the blue, and itself strobing: steady red is paint, and one
    # pedestrian or pole passing in front of it is two changes, not a strobe.
    red_flashing = red_peak >= min_fraction and enough and red_burst >= min_swings
    red = red_peak if red_flashing else 0.0
    return Lights(
        blue_peak=peak,
        red_peak=red_peak,
        samples=measured,
        lit=lit,
        flashing=flashing,
        beacon=flashing and _is_beacon(peak, red, min_bar_fraction, min_red_fraction),
        swings=len(changed),
        burst=burst,
        any_blue_peak=any_peak,
        any_blue_flashing=any_peak >= min_fraction and enough and any_burst >= min_swings,
        red_swings=len(red_changed),
        red_flashing=red_flashing,
    )


@dataclass(frozen=True)
class Appearance:
    """What a track's appearance scores add up to."""

    score: float
    """Median probability over the scored crops; one odd frame does not decide."""
    peak: float
    samples: int
    matched: bool
    """``score`` reached the threshold over at least ``min_samples`` crops."""

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {
            "score": round(self.score, 4),
            "peak": round(self.peak, 4),
            "samples": self.samples,
            "matched": self.matched,
        }


def summarize_appearance(
    samples: Sequence[float], *, threshold: float = 0.9, min_samples: int = 2
) -> Appearance:
    """Judge a run of per-crop probabilities by their median.

    Args:
        samples: One probability per scored crop of the vehicle.
        threshold: Median at or above which the vehicle looks like a police unit.
        min_samples: Fewer scored crops than this never match.
    """
    if not samples:
        return Appearance(0.0, 0.0, 0, matched=False)
    score = float(np.median(samples))
    return Appearance(
        score=score,
        peak=max(samples),
        samples=len(samples),
        matched=len(samples) >= min_samples and score >= threshold,
    )


@dataclass(frozen=True)
class Verdict:
    """Whether a tracked vehicle is a police vehicle, and on what grounds."""

    police: bool
    score: float
    markings: tuple[str, ...]
    """Distinct configured words read on it, in reading order."""
    lights: Lights
    reason: str
    """``markings``, ``lights`` or ``none``."""
    appearance: Appearance | None = None
    """What the appearance signal said, when it ran; evidence only, never the reason."""

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {
            "police": self.police,
            "score": round(self.score, 4),
            "markings": list(self.markings),
            "lights": self.lights.to_dict(),
            "reason": self.reason,
            "appearance": self.appearance.to_dict() if self.appearance is not None else None,
        }


def judge(
    markings: Sequence[Marking],
    lights: Lights,
    appearance: Appearance | None = None,
    *,
    marked_frames: int = 1,
    min_marked_frames: int = 1,
    signs: Sequence[Marking] = (),
    sign_frames: int = 1,
) -> Verdict:
    """Combine the signals: a configured word read on the vehicle decides, then flashing blue.

    Nothing else makes a police vehicle, and flashing blue does only when
    it is a light bar's and not a dashboard sign's (:attr:`Lights.beacon`),
    and never on a vehicle that names itself a ride-hail car: ``signs`` are
    the words of ``police.lights.unless`` (UBER, LYFT) read on it, which
    turn away its lights however large. They are held to lettering's
    standard: read in at least ``min_marked_frames`` frames (``sign_frames``),
    so one misread, or a sign on a car passing in front, does not clear a
    unit's light bar. Lettering still decides on such a
    vehicle: the words are not a police unit's, so both are not read on one.
    Lettering decides only when it was read in at least
    ``min_marked_frames`` of the vehicle's frames (``marked_frames``), so
    one misread, or one frame where a sign or a parked unit showed through,
    is not enough. A non-match keeps the
    steady-lights score. Appearance is recorded on the verdict as evidence
    and never changes it, however much the vehicle looks like a police unit.
    """
    distinct = tuple(dict.fromkeys(m.marking for m in markings))
    if markings and marked_frames >= min_marked_frames:
        return Verdict(
            police=True,
            score=max(m.confidence for m in markings),
            markings=distinct,
            lights=lights,
            reason="markings",
            appearance=appearance,
        )
    named = bool(signs) and sign_frames >= min_marked_frames
    if lights.flashing and not lights.beacon and not named:
        return Verdict(
            police=True,
            score=LIGHTS_ONLY_SCORE,
            markings=(),
            lights=lights,
            reason="lights",
            appearance=appearance,
        )
    return Verdict(
        police=False,
        score=STEADY_LIGHTS_SCORE if lights.lit else 0.0,
        markings=(),
        lights=lights,
        reason="none",
        appearance=appearance,
    )


@dataclass(frozen=True)
class Observation:
    """One analysed frame's view of one vehicle."""

    detection: ObjectDetection
    """The vehicle, in the coordinates of the analysed frame."""
    crop: Frame
    reads: list[TextRead]
    markings: list[Marking]
    light: LightSample | None
    """``None`` when the vehicle was too small to measure; a tiny roof band is noise."""
    appearance: float | None = None
    """Probability the crop looks like a police unit, when the appearance signal ran on it."""
    subject: Box | None = None
    """Where the detection lies inside ``crop``, which is padded; ``None`` when the
    crop is the detection's box and nothing more."""
    signs: Sequence[Marking] = ()
    """Words of ``police.lights.unless`` (UBER, LYFT) read on the vehicle in this frame."""
    current: bool = True
    """Whether the box was drawn just now. False for an old one, which may hold another
    vehicle by now: its lights are not measured, and the track notes the gap."""


@dataclass(frozen=True)
class BestCrop:
    """The crop chosen to represent a track, with its frame."""

    detection: ObjectDetection
    seq: int
    captured_at: float
    crop: Frame
    frame: Frame
    quality: float


@dataclass(frozen=True, eq=False)
class Shot:
    """One of the pictures kept of a track: a crop without its frame.

    Compared by identity: the generated equality would compare ``crop``, a
    numpy array, whose truth value is ambiguous.
    """

    detection: ObjectDetection
    seq: int
    captured_at: float
    crop: Frame
    quality: float


MAX_SHOTS: Final = 4
"""Pictures kept of a vehicle's pass, the best among them."""
SHOT_GAP_S: Final = 1.0
"""Seconds between two kept pictures, so they are different views and not
neighbouring frames of the same one."""
MARKING_GAIN: Final = 2.0
"""What a frame the lettering was read in gains: it is the one to show."""


MAX_READS_KEPT: Final = 40
"""Distinct text lines kept on a track; a long parked pass does not grow the record forever."""
MAX_SAMPLES_KEPT: Final = 120
"""Light and appearance samples kept on a track, the latest; minutes of a stopped vehicle."""


def _samples[T]() -> deque[T]:
    return deque(maxlen=MAX_SAMPLES_KEPT)


@dataclass
class TrackedVehicle:
    """One vehicle across the frames it was visible in, with everything read on it."""

    track_id: int
    started_at: float
    ended_at: float
    hits: int = 0
    marked_frames: int = 0
    """Observations in which a configured marking was read."""
    sign_frames: int = 0
    """Observations in which a word of ``police.lights.unless`` (UBER, LYFT) was read."""
    first_box: Box | None = field(default=None, repr=False)
    last_box: Box | None = field(default=None, repr=False)
    labels: Counter[str] = field(default_factory=Counter, repr=False)
    markings: list[Marking] = field(default_factory=list, repr=False)
    """One per configured word read, in reading order, with its most confident read."""
    signs: list[Marking] = field(default_factory=list, repr=False)
    """One per word of ``police.lights.unless`` read, kept as :attr:`markings` are, so
    a sign read after :data:`MAX_READS_KEPT` lines still counts."""
    reads: list[TextRead] = field(default_factory=list, repr=False)
    lights: deque[LightSample | None] = field(default_factory=_samples, repr=False)
    """``None`` for a frame seen through an old box (:attr:`Observation.current`)."""
    appearance: deque[float] = field(default_factory=_samples, repr=False)
    _best: BestCrop | None = field(default=None, repr=False)
    _shots: list[Shot] = field(default_factory=list, repr=False)

    shots_kept: ClassVar[int] = MAX_SHOTS
    """Pictures kept of a track, the best among them."""

    @property
    def best(self) -> BestCrop:
        """The view that showed the most: lettering first, then a sharp, whole, large subject."""
        if self._best is None:  # pragma: no cover - a track always has one hit
            msg = "track has no observations"
            raise ValueError(msg)
        return self._best

    @property
    def alternates(self) -> list[Shot]:
        """The other pictures kept, best first: views at least :data:`SHOT_GAP_S` apart."""
        best = self._best
        others = [s for s in self._shots if best is None or s.seq != best.seq]
        return sorted(others, key=lambda s: (-s.quality, s.seq))

    @property
    def label(self) -> str:
        """The detector label seen most often (car, truck, bus, motorcycle)."""
        return self.labels.most_common(1)[0][0] if self.labels else ""

    def record(self, seen: Observation, frame: Frame, captured_at: float, seq: int) -> None:
        """Add one observation, keeping pixels only if they beat the current best."""
        self.hits += 1
        self.ended_at = captured_at
        box = seen.detection.box
        if self.first_box is None:
            self.first_box = box
        self.last_box = box
        self.labels[seen.detection.label] += 1
        for found in seen.markings:
            _keep_marking(self.markings, found)
        for found in seen.signs:
            _keep_marking(self.signs, found)
        if seen.markings:
            self.marked_frames += 1
        if seen.signs:
            self.sign_frames += 1
        known = {r.text for r in self.reads}
        for read in seen.reads:
            if read.text not in known and len(self.reads) < MAX_READS_KEPT:
                self.reads.append(read)
                known.add(read.text)
        if seen.light is not None or not seen.current:
            self.lights.append(seen.light)
        if seen.appearance is not None:
            self.appearance.append(seen.appearance)
        quality = subject_quality(seen.crop, seen.subject) * seen.detection.confidence
        if cut_off(box, frame.shape[1], frame.shape[0]):
            quality *= CUT_OFF_FACTOR
        if seen.markings:
            quality *= MARKING_GAIN
        if self._best is None or quality > self._best.quality:
            self._best = BestCrop(seen.detection, seq, captured_at, seen.crop, frame, quality)
        self._keep_shot(Shot(seen.detection, seq, captured_at, seen.crop, quality))

    def _keep_shot(self, shot: Shot) -> None:
        """Keep ``shot`` if it beats the pictures taken near it, or the worst one kept.

        The best view of the track is always among those kept: only a
        better one ever takes a picture's place.
        """
        near = [s for s in self._shots if abs(s.captured_at - shot.captured_at) < SHOT_GAP_S]
        if near:
            if shot.quality <= max(s.quality for s in near):
                return
            self._shots = [s for s in self._shots if s not in near]
        elif len(self._shots) >= self.shots_kept:
            worst = min(self._shots, key=lambda s: s.quality)
            if shot.quality <= worst.quality:
                return
            self._shots.remove(worst)
        self._shots.append(shot)


def _keep_marking(kept: list[Marking], found: Marking) -> None:
    """Keep one entry per configured word in ``kept``, so a long pass does not grow it."""
    for i, old in enumerate(kept):
        if old.marking == found.marking:
            if found.confidence > old.confidence:
                kept[i] = found
            return
    kept.append(found)


class TrackKeeper[T: TrackedVehicle]:
    """Group per-frame observations into tracks of type ``T`` and report each once it ends.

    :class:`VehicleTracker` keeps vehicles; ``vision.personnel.PersonTracker``
    keeps people, on a richer track.

    Args:
        max_missed_frames: Analysed frames without a match before a track ends.
        min_hits: Matches needed before a track counts.
        max_jump_fraction: Largest centre move between analysed frames, as a
            fraction of frame width.
        on_track_confirmed: Called once when a track reaches ``min_hits``.
    """

    def __init__(
        self,
        *,
        max_missed_frames: int = 8,
        min_hits: int = 2,
        max_jump_fraction: float = 0.25,
        on_track_confirmed: Callable[[T], None] | None = None,
    ) -> None:
        self._on_confirmed = on_track_confirmed
        self._max_jump_fraction = max_jump_fraction
        self._max_jump_px = 1.0
        self._min_hits = min_hits
        self._tracker = norfair.Tracker(
            distance_function=self._distance,
            distance_threshold=1.0,
            hit_counter_max=max_missed_frames,
            initialization_delay=min(max(0, min_hits - 1), max_missed_frames - 1),
            filter_factory=OptimizedKalmanFilterFactory(R=1.0, Q=10.0),
        )
        # Keyed by the number Norfair gives every object it creates, which it
        # never reuses. id(obj) would be: Norfair frees an ended object and
        # creates new ones in the same update, so a new vehicle could take the
        # freed address and be added to the old vehicle's track.
        self._open: dict[int, T] = {}

    def _distance(self, detection: norfair.Detection, obj: norfair.tracker.TrackedObject) -> float:
        jump = float(np.linalg.norm(detection.points.mean(axis=0) - obj.estimate.mean(axis=0)))
        return jump / self._max_jump_px

    @property
    def active(self) -> int:
        """Tracks currently alive."""
        return len(self._open)

    def _new_track(self, captured_at: float) -> T:
        """A fresh track starting at ``captured_at``."""
        raise NotImplementedError

    def update(
        self, seen: Sequence[Observation], frame: Frame, *, captured_at: float, seq: int
    ) -> list[T]:
        """Feed one analysed frame's observations and return tracks that just ended."""
        self._max_jump_px = max(1.0, frame.shape[1] * self._max_jump_fraction)
        detections = [
            norfair.Detection(points=obs.detection.box.as_points(), data=(seq, i))
            for i, obs in enumerate(seen)
        ]
        self._tracker.update(detections)
        alive: set[int] = set()
        for obj in self._tracker.tracked_objects:
            key = int(obj.initializing_id)
            alive.add(key)
            matched_seq, index = obj.last_detection.data
            if matched_seq != seq:
                continue
            track = self._open.get(key)
            if track is None:
                track = self._new_track(captured_at)
                self._open[key] = track
            if obj.id is not None:
                track.track_id = int(obj.id)
            track.record(seen[index], frame, captured_at, seq)
            if track.hits == self._min_hits and self._on_confirmed is not None:
                self._on_confirmed(track)
        ended = [self._open.pop(key) for key in list(self._open) if key not in alive]
        return self._confirmed(ended)

    def flush(self) -> list[T]:
        """End every open track."""
        ended = list(self._open.values())
        self._open.clear()
        return self._confirmed(ended)

    def _confirmed(self, tracks: list[T]) -> list[T]:
        return sorted((t for t in tracks if t.hits >= self._min_hits), key=lambda t: t.started_at)


class VehicleTracker(TrackKeeper[TrackedVehicle]):
    """Group per-frame vehicle observations into tracks and report each once it ends."""

    def _new_track(self, captured_at: float) -> TrackedVehicle:
        return TrackedVehicle(track_id=0, started_at=captured_at, ended_at=captured_at)
