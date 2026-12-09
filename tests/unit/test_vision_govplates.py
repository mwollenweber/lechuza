"""Tests for telling State Police and public plates from their legend."""

from __future__ import annotations

import numpy as np
import pytest

from vision.alpr import Box
from vision.govplates import (
    classify_plate,
    legend_image,
    plate_region,
    public_serial,
    state_police_serial,
)
from vision.text import TextRead


def _line(text: str, confidence: float = 0.9, y: int = 0) -> TextRead:
    return TextRead(text=text, confidence=confidence, box=Box(0, y, 10, y + 10))


@pytest.mark.parametrize(
    ("text", "fits"),
    [("A12", True), ("L 7", True), ("B1234", True), ("AB12", False), ("123456", False)],
)
def test_state_police_serial_is_a_troop_letter_and_a_car_number(text: str, fits: bool) -> None:
    assert state_police_serial(text) is fits


@pytest.mark.parametrize(
    ("text", "fits"),
    # 123 BIO is six digits only after normalizing, which is why the read itself is passed.
    [("123456", True), ("123 456", True), ("12345", False), ("123BIO", False), ("1234567", False)],
)
def test_public_serial_is_six_digits_as_read(text: str, fits: bool) -> None:
    assert public_serial(text) is fits


def test_state_police_legend_makes_a_state_police_plate() -> None:
    reads = [_line("Louisiana"), _line("A 12"), _line("STATE POLICE", 0.8)]
    found = classify_plate("A12", reads)
    assert found is not None
    assert (found.kind, found.evidence, found.serial_fits) == ("state_police", "legend", True)
    assert found.confidence == 0.8
    assert found.to_dict()["legend"] == "STATE POLICE"
    # Only the line the kind rests on is evidence, not the rest of the crop.
    assert [line.text for line in found.lines] == ["STATE POLICE"]


def test_state_police_legend_may_be_split_and_misread_and_the_serial_need_not_fit() -> None:
    # The anniversary plate prints a line above the legend; 0 for O is folded.
    reads = [_line("1936 90th ANNIVERSARY 2026"), _line("STATE", 0.7), _line("P0LICE", 0.6)]
    found = classify_plate("XA12Z", reads)
    assert found is not None
    assert (found.kind, found.serial_fits, found.confidence) == ("state_police", False, 0.6)


def test_police_alone_is_not_a_state_police_plate() -> None:
    assert classify_plate("A123", [_line("SUPPORT POLICE")]) is None
    assert classify_plate("A123", [_line("STATE OF LOUISIANA")]) is None


def test_public_read_as_a_word_makes_a_public_plate() -> None:
    found = classify_plate("123456", [_line("Louisiana"), _line("PUBLIC", 0.7)])
    assert found is not None
    assert (found.kind, found.evidence, found.confidence) == ("public", "legend", 0.7)
    # The legend decides even when the serial was misread.
    misread = classify_plate("12345G", [_line("PUBLIC")])
    assert misread is not None
    assert misread.serial_fits is False


def test_stacked_letters_beside_six_digits_make_a_public_plate() -> None:
    # What the text reader returns for the stacked legend: some single letters, no word.
    reads = [_line("B", 0.9, y=40), _line("P", 0.8, y=0), _line("U", 0.7, y=20), _line("123456")]
    found = classify_plate("123456", reads)
    assert found is not None
    assert (found.kind, found.evidence, found.confidence) == ("public", "letters", 0.7)
    # Two letters are too few, letters out of order do not spell it, and without
    # six digits the letters are noise.
    assert classify_plate("123456", [_line("P", y=0), _line("U", y=20)]) is None
    backwards = [_line("C", y=0), _line("L", y=20), _line("B", y=40), _line("P", y=60)]
    assert classify_plate("123456", backwards) is None
    assert classify_plate("123ABC", reads) is None
    # A lone digit, as on a registration sticker, is not its look-alike letter.
    sticker = [_line("P", y=0), _line("8", y=20), _line("1", y=40), _line("123456")]
    assert classify_plate("123456", sticker) is None
    assert [line.text for line in found.lines] == ["P", "U", "B"]


def test_six_digits_alone_decide_only_when_asked() -> None:
    assert classify_plate("123456", [_line("Louisiana")]) is None
    found = classify_plate(
        "123456", [_line("Louisiana")], serial_confidence=0.85, public_serial_alone=True
    )
    assert found is not None
    assert (found.kind, found.evidence, found.confidence) == ("public", "serial", 0.85)
    assert classify_plate("123ABC", [], public_serial_alone=True) is None


def test_ordinary_plate_has_no_class() -> None:
    assert classify_plate("123ABC", [_line("Louisiana"), _line("Sportsman's Paradise")]) is None


def test_legend_image_enlarges_small_crops_only() -> None:
    small = np.zeros((60, 120, 3), dtype=np.uint8)
    assert legend_image(small, 480).shape == (240, 480, 3)
    large = np.zeros((300, 600, 3), dtype=np.uint8)
    assert legend_image(large, 480) is large
    assert legend_image(np.zeros((0, 0, 3), dtype=np.uint8)).size == 0


def test_plate_region_is_the_plate_inside_its_padded_and_scaled_crop() -> None:
    # A 160x40 plate padded by 0.15: 24 px either side, 6 above and below.
    box = Box(200, 400, 360, 440)
    assert plate_region(box, 1280, 720, 0.15) == Box(24, 6, 184, 46)
    assert plate_region(box, 1280, 720, 0.15, scale=2.0) == Box(48, 12, 368, 92)
    # At the frame's edge the padding is cut off on that side.
    assert plate_region(Box(0, 0, 100, 20), 1280, 720, 0.15) == Box(0, 0, 100, 20)


def test_state_police_counts_only_on_the_plate() -> None:
    plate = Box(20, 10, 200, 60)
    frame_text = [_line("A 12"), TextRead("STATE POLICE", 0.9, Box(30, 64, 190, 72))]
    assert classify_plate("A12", frame_text, plate_box=plate) is None
    on_plate = [TextRead("STATE POLICE", 0.9, Box(30, 48, 190, 56))]
    found = classify_plate("A12", on_plate, plate_box=plate)
    assert found is not None
    assert found.kind == "state_police"
    # One word on the plate and one off it is not the legend either.
    split = [
        TextRead("STATE", 0.9, Box(30, 48, 90, 56)),
        TextRead("POLICE", 0.9, Box(100, 64, 190, 72)),
    ]
    assert classify_plate("A12", split, plate_box=plate) is None
