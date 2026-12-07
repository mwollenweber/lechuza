"""Tests for plate format rules."""

from __future__ import annotations

import pytest

from vision.plates import PlateRules, check_plate


@pytest.mark.parametrize(
    "text",
    ["995GXB", "123ABC", "ABC1234", "LA12345", "WZY3183", "7ABC123", "A1B2C3D4"],
)
def test_conforming_plates_pass(text: str) -> None:
    assert check_plate(text) is None


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("F", "too short"),
        ("654", "too short"),
        ("ABC123456", "too long"),
        ("ONEWAY", "no digit"),
        ("STOP", "no digit"),
        ("1111111", "repeated"),
        ("AAAAAA", "repeated"),
        ("", "too short"),
    ],
)
def test_non_conforming_plates_fail(text: str, reason: str) -> None:
    result = check_plate(text)
    assert result is not None
    assert reason in result


def test_rules_are_configurable() -> None:
    rules = PlateRules(min_chars=2, max_chars=7, require_digit=False, require_letter=True)
    assert check_plate("ONEWAY", rules) is None
    assert check_plate("1234567", rules) == "no letter"
    assert check_plate("A1", rules) is None
    assert check_plate("A1234567", rules) == "too long (8 > 7)"
