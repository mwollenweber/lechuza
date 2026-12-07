"""Tests for credential handling and URL masking shared by every adapter."""

# pylint: disable=unused-argument

from __future__ import annotations

import pytest

from edge.adapters.base import Credentials, MissingCredentialsError, credentials_from_env, mask_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "rtsp://mjw:s3cret@192.168.86.52:554/cam/realmonitor?channel=1&subtype=0",
            "rtsp://mjw:***@192.168.86.52:554/cam/realmonitor?channel=1&subtype=0",
        ),
        ("rtsp://mjw:p%40ss%3Aword@cam/x", "rtsp://mjw:***@cam/x"),
        ("rtsp://192.168.86.52/cam/realmonitor", "rtsp://192.168.86.52/cam/realmonitor"),
        (
            "http://192.168.86.52/cgi-bin/magicBox.cgi?action=getSystemInfo",
            "http://192.168.86.52/cgi-bin/magicBox.cgi?action=getSystemInfo",
        ),
        ("", ""),
    ],
)
def test_mask_url(url: str, expected: str) -> None:
    assert mask_url(url) == expected


def test_credentials_never_show_password() -> None:
    creds = Credentials(user="mjw", password="hunter2")
    assert "hunter2" not in repr(creds)
    assert "hunter2" not in str(creds)
    assert creds.password == "hunter2"


def test_credentials_from_env(dahua_env: None) -> None:
    creds = credentials_from_env("DAHUA")
    assert creds.user == "unit-user"
    assert creds.password == "unit-secret-pw"


def test_credentials_from_env_names_missing_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DAHUA_USER", raising=False)
    monkeypatch.setenv("DAHUA_PASS", "x")
    with pytest.raises(MissingCredentialsError) as info:
        credentials_from_env("DAHUA")
    assert "DAHUA_USER" in str(info.value)
    assert "DAHUA_PASS" not in str(info.value)
    assert "x" not in str(info.value).split("DAHUA_USER", maxsplit=1)[0]
