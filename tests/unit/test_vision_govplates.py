"""Tests for telling State Police and public plates from their legend."""

from __future__ import annotations

import numpy as np
import pytest

from vision.alpr import Box
from vision.govplates import (
    classify_plate,
    legend_image,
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


@pytest.mark.parametrize(
    ("serial", "lines", "kind", "legend"),
    [
        ("FP1234", ["FRATERNAL ORDER OF POLICE"], "fop", "FRATERNAL ORDER OF POLICE"),
        ("1234", ["FP", "FRATERNAL ORDER", "OF P0LICE"], "fop", "FRATERNAL ORDER OF POLICE"),
        ("FB123", ["Louisiana", "FRATERNAL ORDER OF POLICE"], "fop", "FRATERNAL ORDER OF POLICE"),
        ("LO1234", ["Law Enforcement Officer"], "law_officer", "LAW ENFORCEMENT OFFICER"),
        ("L01234", ["LAW ENFORCEMENT", "OFFICER"], "law_officer", "LAW ENFORCEMENT OFFICER"),
        ("RL1234", ["RETIRED", "LAW OFFICER"], "retired_law_officer", "RETIRED LAW OFFICER"),
        ("R0123", ["LAW OFFICER"], "retired_law_officer", "RETIRED LAW OFFICER"),
        ("PD1234", ["Gone But Not Forgotten"], "fallen_officer", "GONE BUT NOT FORGOTTEN"),
        (
            "CK1234",
            ["K9's 4 COPS", "SUPPORTING LAW ENFORCEMENT K9 UNITS"],
            "k9s4cops",
            "SUPPORTING LAW ENFORCEMENT K9 UNITS",
        ),
    ],
)
def test_officer_plates_are_named_by_their_legend(
    serial: str, lines: list[str], kind: str, legend: str
) -> None:
    found = classify_plate(serial, [_line(text) for text in lines])
    assert found is not None
    assert (found.kind, found.legend, found.evidence, found.serial_fits) == (
        kind,
        legend,
        "legend",
        True,
    )
    assert found.to_dict()["kind"] == kind


def test_officer_plate_legend_beside_another_serial_does_not_fit() -> None:
    # A Fraternal Order of Police frame round an ordinary plate.
    framed = classify_plate("123ABC", [_line("FRATERNAL ORDER OF POLICE")])
    assert framed is not None
    assert (framed.kind, framed.serial_fits) == ("fop", False)
    # Another series' prefix is not this one's.
    wrong = classify_plate("CK1234", [_line("FRATERNAL ORDER OF POLICE")])
    assert wrong is not None
    assert wrong.serial_fits is False


def test_commissioned_plate_with_enforcement_misread_is_told_by_its_prefix() -> None:
    # LAW and OFFICER are the retired plate's legend too: the LO prefix decides.
    found = classify_plate("LO1234", [_line("LAW ENFORCEMENI OFFICER")])
    assert found is not None
    assert (found.kind, found.serial_fits) == ("law_officer", True)
    # With no prefix to decide, the words are the retired plate's.
    retired = classify_plate("RL1234", [_line("LAW OFFICER")])
    assert retired is not None
    assert (retired.kind, retired.serial_fits) == ("retired_law_officer", True)
    unknown = classify_plate("123ABC", [_line("LAW OFFICER")])
    assert unknown is not None
    assert (unknown.kind, unknown.serial_fits) == ("retired_law_officer", False)


@pytest.mark.parametrize("serial", ["BOB1", "B1O8", "FPBOB1", "FP12O4"])
def test_look_alike_letters_are_not_an_officer_plates_digits(serial: str) -> None:
    # A vanity plate in a members' frame: normalized, BOB1 would be four digits.
    framed = classify_plate(serial, [_line("FP"), _line("FRATERNAL ORDER OF POLICE")])
    assert framed is not None
    assert (framed.kind, framed.serial_fits) == ("fop", False)


def test_digits_alone_fit_only_with_the_prefix_read_on_the_crop() -> None:
    legend = _line("FRATERNAL ORDER OF POLICE", y=60)
    # Four digits are every series' number, and a fragment of many other plates.
    bare = classify_plate("1234", [legend])
    assert bare is not None
    assert (bare.kind, bare.serial_fits) == ("fop", False)
    # The stacked prefix, read as two lines of one letter, F above P.
    stacked = classify_plate("1234", [_line("P", y=30), _line("F", y=10), legend])
    assert stacked is not None
    assert stacked.serial_fits is True
    upside_down = classify_plate("1234", [_line("P", y=10), _line("F", y=30), legend])
    assert upside_down is not None
    assert upside_down.serial_fits is False
    # Another series' prefix, and a lone look-alike digit, are not this one's.
    other = classify_plate("1234", [_line("LO"), legend])
    assert other is not None
    assert other.serial_fits is False
    digit = classify_plate("123", [_line("F", y=10), _line("8", y=30), legend])
    assert digit is not None
    assert digit.serial_fits is False
    # A look-alike digit in a two-character line is the letter: L0 is LO.
    officer = classify_plate("1234", [_line("L0"), _line("LAW ENFORCEMENT OFFICER")])
    assert officer is not None
    assert (officer.kind, officer.serial_fits) == ("law_officer", True)


def test_one_word_of_an_officer_legend_is_not_enough() -> None:
    for text in ("POLICE", "OFFICER", "LAW", "FORGOTTEN", "K9", "ORDER"):
        assert classify_plate("FP1234", [_line(text)]) is None


def test_officer_plate_confidence_is_its_weakest_word() -> None:
    reads = [_line("FRATERNAL", 0.6), _line("ORDER OF POLICE", 0.9)]
    found = classify_plate("FP1234", reads)
    assert found is not None
    assert found.confidence == 0.6
    assert {line.text for line in found.lines} == {"FRATERNAL", "ORDER OF POLICE"}
