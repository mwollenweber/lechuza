"""The Google Analytics measurement ID: read from the environment, checked at startup."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from api.settings import Settings, ga_measurement_id

VARIABLES_TF = Path(__file__).resolve().parents[2] / "infra" / "aws" / "terraform" / "variables.tf"


def test_the_terraform_default_is_lechuzas_stream_and_the_api_accepts_it() -> None:
    # A default the API refused would stop it at startup on the next deploy.
    block = VARIABLES_TF.read_text().split('variable "ga_measurement_id"', 1)[1].split("\n}", 1)[0]
    found = re.search(r'^\s*default\s*=\s*"([^"]*)"', block, re.MULTILINE)
    assert found is not None
    assert found.group(1) == "G-7PREXY6S71"
    assert ga_measurement_id(found.group(1)) == "G-7PREXY6S71"


def test_unset_or_blank_sends_google_nothing() -> None:
    assert ga_measurement_id("") is None
    assert ga_measurement_id("  ") is None


def test_a_ga4_id_is_kept() -> None:
    assert ga_measurement_id(" G-AB12CD34EF ") == "G-AB12CD34EF"


@pytest.mark.parametrize(
    "value", ["UA-12345-1", "g-ab12cd34", "G-", 'G-AB12"><script>', "G-AB12 CD34"]
)
def test_anything_else_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="LECHUZA_GA_ID"):
        ga_measurement_id(value)


def test_the_settings_read_it_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LECHUZA_SECRETS_ID", raising=False)
    monkeypatch.setenv("LECHUZA_GA_ID", "G-AB12CD34EF")
    assert Settings.from_env().ga_measurement_id == "G-AB12CD34EF"
    # Compose passes an empty value when the variable is unset on the host.
    monkeypatch.setenv("LECHUZA_GA_ID", "")
    assert Settings.from_env().ga_measurement_id is None
