"""Plate format rules: what a string must look like to count as a plate.

US standard passenger plates carry six or seven characters (Louisiana's
current series is ``123 ABC``), AAMVA recommends a seven-character maximum,
personalized plates reach eight in a few states, and every standard plate
mixes letters and digits. A read outside those bounds is almost always a
street sign, a bumper sticker, or an OCR fragment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_CONFUSIONS = str.maketrans({"O": "0", "I": "1", "B": "8"})
NOT_ALNUM = re.compile(r"[^A-Z0-9]")


def tidy_plate(text: str) -> str:
    """Uppercase a plate string and strip everything that is not a letter or digit.

    This is the plate as read, without its spacing: no character is traded
    for a look-alike. A read whose tidied form differs from its normalized
    form is one where ``normalize_plate`` folded a letter onto a digit.
    """
    return NOT_ALNUM.sub("", text.upper())


def normalize_plate(text: str) -> str:
    """Collapse a plate string into a search form.

    Uppercases, strips everything that is not a letter or digit, and maps the
    OCR confusions O/0, I/1 and B/8 onto the digit so a mis-read still matches.

    Args:
        text: Raw OCR text, padding characters included.

    Returns:
        The normalized string, possibly empty.
    """
    return tidy_plate(text).translate(_CONFUSIONS)


@dataclass(frozen=True)
class PlateRules:
    """Bounds a plate read must satisfy.

    Args:
        min_chars: Shortest acceptable plate. Four excludes fragments while
            keeping short personalized plates.
        max_chars: Longest acceptable plate; eight covers every US state.
        require_digit: Reject all-letter strings. Standard plates always
            have a digit; only vanity plates do not, and all-letter reads
            are the common false positive (STOP, ONE WAY).
        require_letter: Reject all-digit strings.
    """

    min_chars: int = 4
    max_chars: int = 8
    require_digit: bool = True
    require_letter: bool = False


DEFAULT_RULES = PlateRules()


def check_plate(text: str, rules: PlateRules = DEFAULT_RULES) -> str | None:
    """Return why ``text`` is not a plausible plate, or ``None`` if it is.

    Args:
        text: The read with padding removed, letters and digits only.
        rules: Bounds to apply.

    Returns:
        A short reason such as ``"too short (1 < 4)"``, or ``None``.
    """
    if len(text) < rules.min_chars:
        return f"too short ({len(text)} < {rules.min_chars})"
    if len(text) > rules.max_chars:
        return f"too long ({len(text)} > {rules.max_chars})"
    if len(set(text)) == 1:
        return "repeated single character"
    if rules.require_digit and not any(c.isdigit() for c in text):
        return "no digit"
    if rules.require_letter and not any(c.isalpha() for c in text):
        return "no letter"
    return None
