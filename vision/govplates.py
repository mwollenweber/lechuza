"""Government and police plates: tell a plate's series from what is printed on it.

Louisiana issues two plate series that only government vehicles carry
(sources in ``docs/DECISIONS.md``, 2026-12-09):

* Louisiana State Police marked units: the troop letter and the car number
  (``A 12``) over the legend ``STATE POLICE``.
* Public plates, which R.S. 49:121 requires on vehicles of the state and
  its political subdivisions: six digits with ``PUBLIC`` stacked letter by
  letter to the left of the serial.

The plate OCR in ``vision.alpr`` reads the serial only, so the legend is
read from the plate crop with the scene text reader (``vision.text``). The
legend decides the kind. The crop is padded, and a dealer's frame or a
sticker beside an ordinary plate can read STATE POLICE too, so
``serial_fits`` says whether the serial agrees and callers should not call
a plate police when it does not. The serial alone decides nothing unless the caller says so:
six digits are also what other states' plates and a read that dropped its
letters look like.

A public plate says the vehicle belongs to a government body, not that it is
a police vehicle: city trucks, school buses and fire engines carry them too.

It also issues prestige plates that only police officers, or people close to
them, may buy for their own vehicles (``docs/DECISIONS.md``, 2026-12-10, from
the Office of Motor Vehicles' special plates viewer). Each has a two-letter
prefix stacked to the left of the number and a legend along the bottom;
:data:`OFFICER_PLATES` lists them. These are private vehicles, not marked
units: an officer's own car, or a supporter's.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import cv2

from vision.image import Frame
from vision.plates import normalize_plate, tidy_plate
from vision.police import fold
from vision.text import TextRead

PlateKind = Literal[
    "state_police",
    "public",
    "fop",
    "law_officer",
    "retired_law_officer",
    "fallen_officer",
    "k9s4cops",
]

KINDS: Final[tuple[PlateKind, ...]] = (
    "state_police",
    "public",
    "fop",
    "law_officer",
    "retired_law_officer",
    "fallen_officer",
    "k9s4cops",
)

STATE_POLICE_LEGEND: Final = "STATE POLICE"
PUBLIC_LEGEND: Final = "PUBLIC"

STATE_POLICE_SERIAL: Final = re.compile(r"[A-Z]\d{1,4}")
"""A troop letter and a car number, as the plate OCR returns them: ``A12``."""
PUBLIC_SERIAL: Final = re.compile(r"\d{6}")
"""Six digits and no letter, before look-alike letters are folded onto digits."""

MIN_STACKED_LETTERS: Final = 3
"""Letters of the stacked ``PUBLIC`` that must be read, in order, beside a six-digit serial.

The text reader finds lines, and a column of single letters is six lines of
one character: it returns some of them and never the word."""


@dataclass(frozen=True)
class OfficerPlate:
    """A prestige plate series for police officers or their supporters, told by its legend.

    Args:
        kind: The series' name here.
        legend: The legend printed along the bottom, as printed.
        words: Sets of words, any one of which read on the crop names the
            series. Words are compared after :func:`vision.police.fold`.
        prefixes: The two-letter prefix and how many digits follow it, per
            plate size (a motorcycle plate has one digit fewer).
    """

    kind: PlateKind
    legend: str
    words: tuple[frozenset[str], ...]
    prefixes: tuple[tuple[str, int], ...]

    def serial_fits(self, text: str) -> bool:
        """True when ``text`` is the series' number, with or without its stacked prefix.

        The prefix is stacked letter over letter beside the number, and the
        plate OCR may read it, drop it, or trade a letter for a look-alike
        digit, so both sides are compared in their normalized form.
        """
        read = normalize_plate(text)
        return any(
            re.fullmatch(rf"(?:{normalize_plate(prefix)})?\d{{{digits}}}", read) is not None
            for prefix, digits in self.prefixes
        )


OFFICER_PLATES: Final[tuple[OfficerPlate, ...]] = (
    OfficerPlate(
        "fop",
        "FRATERNAL ORDER OF POLICE",
        (
            frozenset({"FRATERNAL", "POLICE"}),
            frozenset({"FRATERNAL", "ORDER"}),
            frozenset({"ORDER", "POLICE"}),
        ),
        (("FP", 4), ("FB", 3)),
    ),
    # Before the officer plates: its legend says LAW ENFORCEMENT too.
    OfficerPlate(
        "k9s4cops",
        "SUPPORTING LAW ENFORCEMENT K9 UNITS",
        (
            frozenset({"K9", "UNITS"}),
            frozenset({"K9", "COPS"}),
            frozenset({"SUPPORTING", "UNITS"}),
            frozenset({"SUPPORTING", "K9"}),
        ),
        (("CK", 4),),
    ),
    OfficerPlate(
        "law_officer",
        "LAW ENFORCEMENT OFFICER",
        (frozenset({"ENFORCEMENT", "OFFICER"}),),
        (("LO", 4),),
    ),
    # After law_officer, whose legend also holds LAW and OFFICER.
    OfficerPlate(
        "retired_law_officer",
        "RETIRED LAW OFFICER",
        (frozenset({"LAW", "OFFICER"}), frozenset({"RETIRED", "OFFICER"})),
        (("RL", 4), ("RO", 3)),
    ),
    OfficerPlate(
        "fallen_officer",
        "GONE BUT NOT FORGOTTEN",
        (frozenset({"GONE", "FORGOTTEN"}), frozenset({"NOT", "FORGOTTEN"})),
        (("PD", 4),),
    ),
)
"""Louisiana's prestige plates for police officers and their supporters, in the order tried.

* ``fop``: Fraternal Order of Police, for members in good standing
  (R.S. 47:463.81). ``FP`` and four digits; ``FB`` and three on a motorcycle.
* ``law_officer``: Commissioned Police Officer, legend LAW ENFORCEMENT OFFICER.
  ``LO`` and four digits.
* ``retired_law_officer``: Retired Law Officer, RETIRED stacked down the left
  edge and LAW OFFICER along the bottom. ``RL`` and four digits; ``RO`` and
  three on a motorcycle.
* ``fallen_officer``: Family of Officer Killed, legend GONE BUT NOT FORGOTTEN.
  ``PD`` and four digits. A family member's car, not an officer's.
* ``k9s4cops``: K9s4COPS, legend SUPPORTING LAW ENFORCEMENT K9 UNITS. ``CK``
  and four digits. Anyone may buy it; the fee goes to the charity.
"""

SERIAL_CHECKED: Final[frozenset[PlateKind]] = frozenset(
    {"state_police", *(plate.kind for plate in OFFICER_PLATES)}
)
"""Kinds that make a police sighting only when the serial fits too.

The crop is padded, and a dealer's frame or a frame sold to members can
carry the same words beside an ordinary plate. A public plate's stacked
legend is not printed on frames, so its legend alone decides."""

LEGEND_WIDTH: Final = 480
"""Plate crops narrower than this are enlarged before the legend is read."""


@dataclass(frozen=True)
class PlateClass:
    """A plate recognised as a government plate, and on what evidence.

    Args:
        kind: ``state_police`` or ``public``.
        legend: The legend the kind is named for, as printed.
        evidence: ``legend`` when the words were read, ``letters`` when only
            some of the stacked letters of ``PUBLIC`` were, beside a
            six-digit serial, and ``serial`` when the serial alone decided.
        confidence: The weakest text read the verdict rests on; for
            ``serial`` the caller's confidence in the plate read.
        serial_fits: Whether the serial has the series' format.
        lines: The text reads the verdict rests on, and no other line of
            the crop: a dealer's frame or a sticker is not evidence.
    """

    kind: PlateKind
    legend: str
    evidence: Literal["legend", "letters", "serial"]
    confidence: float
    serial_fits: bool
    lines: tuple[TextRead, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {
            "kind": self.kind,
            "legend": self.legend,
            "evidence": self.evidence,
            "confidence": round(self.confidence, 4),
            "serial_fits": self.serial_fits,
        }


def state_police_serial(text: str) -> bool:
    """True when ``text`` is a troop letter and a car number, the State Police format."""
    return STATE_POLICE_SERIAL.fullmatch(tidy_plate(text)) is not None


def public_serial(text: str) -> bool:
    """True when ``text`` is six digits as read, the public plate format.

    Pass the read itself, not its normalized form: normalizing turns
    ``123 BIO`` into six digits.
    """
    return PUBLIC_SERIAL.fullmatch(tidy_plate(text)) is not None


def legend_image(plate: Frame, width: int = LEGEND_WIDTH) -> Frame:
    """The plate crop, enlarged to ``width`` when it is narrower.

    The legend is about an eighth of the plate's height: a few pixels on a
    crop cut from a street camera, too small for the text detector as it is.
    """
    height, current = plate.shape[:2]
    if current == 0 or height == 0 or current >= width:
        return plate
    scale = width / current
    return cv2.resize(  # type: ignore[return-value]
        plate, (width, max(1, round(height * scale))), interpolation=cv2.INTER_CUBIC
    )


def _stacked_letters(reads: Sequence[TextRead]) -> list[TextRead]:
    """The single-letter reads that spell letters of ``PUBLIC`` in order, top to bottom.

    Only a letter read as a letter counts: a lone digit, from a
    registration sticker for one, is not folded onto its look-alike.
    """
    singles = sorted(
        (r for r in reads if len(r.text.strip()) == 1 and r.text.strip().isalpha()),
        key=lambda r: r.box.y1,
    )
    position = 0
    used: list[TextRead] = []
    for read in singles:
        found = PUBLIC_LEGEND.find(read.text.strip().upper(), position)
        if found >= 0:
            position = found + 1
            used.append(read)
    return used


def _worded_plate(serial: str, words: dict[str, TextRead]) -> PlateClass | None:
    """A State Police or an officer's prestige plate, named by words of its legend.

    Args:
        serial: The plate as the plate OCR read it.
        words: Each folded word read on the crop, with the best line it was read on.
    """
    if "STATE" in words and "POLICE" in words:
        found = frozenset({"STATE", "POLICE"})
        kind: PlateKind = "state_police"
        legend = STATE_POLICE_LEGEND
        fits = state_police_serial(serial)
    else:
        plate = next(
            (p for p in OFFICER_PLATES if any(needed <= words.keys() for needed in p.words)),
            None,
        )
        if plate is None:
            return None
        found = next(needed for needed in plate.words if needed <= words.keys())
        kind, legend, fits = plate.kind, plate.legend, plate.serial_fits(serial)
    lines = tuple(dict.fromkeys(words[word] for word in sorted(found)))
    return PlateClass(
        kind=kind,
        legend=legend,
        evidence="legend",
        confidence=min(line.confidence for line in lines),
        serial_fits=fits,
        lines=lines,
    )


def classify_plate(
    serial: str,
    reads: Sequence[TextRead],
    *,
    serial_confidence: float = 0.0,
    public_serial_alone: bool = False,
) -> PlateClass | None:
    """Say whether a plate is a State Police, a public or a police officer's prestige plate.

    Args:
        serial: The plate as the plate OCR read it, not normalized.
        reads: The text lines read on the plate crop.
        serial_confidence: The plate read's confidence, recorded when the
            serial alone decides.
        public_serial_alone: Count a six-digit serial as a public plate
            with no legend read. Off by default; see the module docstring.

    Returns:
        The class, or ``None`` for any other plate.
    """
    words: dict[str, TextRead] = {}
    for read in reads:
        for word in fold(read.text).split():
            if word not in words or read.confidence > words[word].confidence:
                words[word] = read
    worded = _worded_plate(serial, words)
    if worded is not None:
        return worded
    six_digits = public_serial(serial)
    if PUBLIC_LEGEND in words:
        return PlateClass(
            kind="public",
            legend=PUBLIC_LEGEND,
            evidence="legend",
            confidence=words[PUBLIC_LEGEND].confidence,
            serial_fits=six_digits,
            lines=(words[PUBLIC_LEGEND],),
        )
    if not six_digits:
        return None
    letters = _stacked_letters(reads)
    if len(letters) >= MIN_STACKED_LETTERS:
        return PlateClass(
            kind="public",
            legend=PUBLIC_LEGEND,
            evidence="letters",
            confidence=min(letter.confidence for letter in letters),
            serial_fits=True,
            lines=tuple(letters),
        )
    if public_serial_alone:
        return PlateClass(
            kind="public",
            legend=PUBLIC_LEGEND,
            evidence="serial",
            confidence=serial_confidence,
            serial_fits=True,
        )
    return None
