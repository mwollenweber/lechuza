"""Government plates: tell a State Police or a public plate from what is printed on it.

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
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import cv2

from vision.alpr import Box
from vision.image import Frame
from vision.plates import tidy_plate
from vision.police import fold
from vision.text import TextRead

PlateKind = Literal["state_police", "public"]

KINDS: Final[tuple[PlateKind, ...]] = ("state_police", "public")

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


def plate_region(box: Box, width: int, height: int, padding: float, scale: float = 1.0) -> Box:
    """Where the plate ``box`` lies in its padded crop, after the crop is scaled by ``scale``.

    Args:
        box: The plate in frame pixels.
        width: Frame width.
        height: Frame height.
        padding: The padding the crop was cut with (``vision.crops.crop``).
        scale: The factor :func:`legend_image` enlarged the crop by.

    Returns:
        The plate in the pixel coordinates of the image the text reader saw.
    """
    region = box.expand(padding, width, height) if padding else box.clamp(width, height)
    return Box(
        round((box.x1 - region.x1) * scale),
        round((box.y1 - region.y1) * scale),
        round((box.x2 - region.x1) * scale),
        round((box.y2 - region.y1) * scale),
    )


def _centre_inside(read: TextRead, plate: Box) -> bool:
    x = (read.box.x1 + read.box.x2) / 2
    y = (read.box.y1 + read.box.y2) / 2
    return plate.x1 <= x <= plate.x2 and plate.y1 <= y <= plate.y2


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


def _words(reads: Iterable[TextRead]) -> dict[str, TextRead]:
    """Each folded word in ``reads`` with the most confident line it was read on."""
    words: dict[str, TextRead] = {}
    for read in reads:
        for word in fold(read.text).split():
            if word not in words or read.confidence > words[word].confidence:
                words[word] = read
    return words


def classify_plate(
    serial: str,
    reads: Sequence[TextRead],
    *,
    serial_confidence: float = 0.0,
    public_serial_alone: bool = False,
    plate_box: Box | None = None,
) -> PlateClass | None:
    """Say whether a plate is a State Police or a public plate.

    Args:
        serial: The plate as the plate OCR read it, not normalized.
        reads: The text lines read on the plate crop.
        serial_confidence: The plate read's confidence, recorded when the
            serial alone decides.
        public_serial_alone: Count a six-digit serial as a public plate
            with no legend read. Off by default; see the module docstring.
        plate_box: The plate in the coordinates of ``reads``. When given,
            ``STATE`` and ``POLICE`` count only from lines whose centre lies
            on the plate: the crop is padded, and a plate frame or a sticker
            beside a plate can read STATE POLICE too. That matters most for
            a too-short read, whose serial fits the State Police format
            whatever plate it is a fragment of.

    Returns:
        The class, or ``None`` for any other plate.
    """
    words = _words(reads)
    on_plate = (
        words if plate_box is None else _words(r for r in reads if _centre_inside(r, plate_box))
    )
    if "STATE" in on_plate and "POLICE" in on_plate:
        lines = tuple(dict.fromkeys((on_plate["STATE"], on_plate["POLICE"])))
        return PlateClass(
            kind="state_police",
            legend=STATE_POLICE_LEGEND,
            evidence="legend",
            confidence=min(line.confidence for line in lines),
            serial_fits=state_police_serial(serial),
            lines=lines,
        )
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
