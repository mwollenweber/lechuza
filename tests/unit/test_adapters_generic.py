"""Tests for the bare-RTSP adapter."""

from __future__ import annotations

import pytest

from edge.adapters.base import AdapterError, MissingCredentialsError, StreamProfile
from edge.adapters.generic import GenericCamera


def test_from_env_uses_named_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAM2_SUB", "rtsp://u:p@cam2/sub")
    monkeypatch.setenv("CAM2_MAIN", "rtsp://u:p@cam2/main")
    cam = GenericCamera.from_env("cam2", "CAM2_SUB", "CAM2_MAIN")
    assert cam.stream_url(StreamProfile.SUB) == "rtsp://u:p@cam2/sub"
    assert cam.stream_url(StreamProfile.MAIN) == "rtsp://u:p@cam2/main"
    assert not cam.system_info()
    assert cam.health().ok
    assert "u:p" not in repr(cam)


def test_main_defaults_to_sub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAM2_SUB", "rtsp://cam2/only")
    cam = GenericCamera.from_env("cam2", "CAM2_SUB")
    assert cam.stream_url(StreamProfile.MAIN) == "rtsp://cam2/only"


def test_missing_variable_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAM2_SUB", raising=False)
    with pytest.raises(MissingCredentialsError, match="CAM2_SUB"):
        GenericCamera.from_env("cam2", "CAM2_SUB")


def test_snapshot_unsupported() -> None:
    with pytest.raises(AdapterError):
        GenericCamera("cam2", "rtsp://cam2/x").snapshot()
