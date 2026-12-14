"""Tests for edge config loading and its refusal to hold secrets."""

from __future__ import annotations

from pathlib import Path

import pytest

from edge.config import (
    AgentConfig,
    DahuaCameraConfig,
    GenericCameraConfig,
    LightsConfig,
    StreamPolicy,
    load_config,
)
from vision.police import LAMP_BLUE_HUE, LAMP_SATURATION

GOOD = """
agent:
  name: laptop
  data_dir: var/edge
  thumbnail_interval_s: 10
cameras:
  - id: front-gate
    name: Front gate
    adapter: dahua
    host: 192.168.86.52
    credentials_env: DAHUA
  - id: side
    adapter: generic
    sub_url_env: SIDE_RTSP_SUB
    main_stream: on_demand
    analytics: {face: false}
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "edge.yaml"
    path.write_text(text)
    return path


def test_load_good_config(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, GOOD))
    assert cfg.agent.name == "laptop"
    assert cfg.api is not None
    assert cfg.api.url == "http://127.0.0.1:8001"
    assert load_config(_write(tmp_path, GOOD + "api: null\n")).api is None
    assert cfg.agent.thumbnail_interval_s == 10
    front, side = cfg.cameras
    assert isinstance(front, DahuaCameraConfig)
    assert front.rtsp_port == 554
    assert front.main_stream is StreamPolicy.ALWAYS
    assert front.analytics.alpr is False
    assert front.analytics.face is True
    assert isinstance(side, GenericCameraConfig)
    assert side.main_stream is StreamPolicy.ON_DEMAND


@pytest.mark.parametrize("key", ["password", "user", "rtsp_url", "Pass"])
def test_inline_secrets_are_rejected(tmp_path: Path, key: str) -> None:
    text = f"cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    {key}: hunter2\n"
    with pytest.raises(ValueError, match="environment variables") as info:
        load_config(_write(tmp_path, text))
    assert "hunter2" not in str(info.value)


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    text = "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    colour: blue\n"
    with pytest.raises(ValueError, match="colour"):
        load_config(_write(tmp_path, text))


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    text = "cameras:\n  - {id: c, adapter: dahua, host: h}\n  - {id: c, adapter: dahua, host: h}\n"
    with pytest.raises(ValueError, match="duplicate"):
        load_config(_write(tmp_path, text))


def test_bad_id_is_rejected(tmp_path: Path) -> None:
    text = "cameras:\n  - {id: 'Front Gate', adapter: dahua, host: h}\n"
    with pytest.raises(ValueError, match="id"):
        load_config(_write(tmp_path, text))


def test_at_least_one_camera_without_an_api(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cameras"):
        load_config(_write(tmp_path, "api: null\ncameras: []\n"))


def test_with_an_api_the_cameras_may_all_come_from_the_ui(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path, "cameras: []\n")).cameras == []
    assert load_config(_write(tmp_path, "agent: {name: site}\n")).cameras == []


def test_top_level_must_be_mapping(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mapping"):
        load_config(_write(tmp_path, "- just\n- a list\n"))


def test_alpr_defaults_and_opt_in(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, GOOD))
    front = cfg.cameras[0]
    assert front.analytics.alpr is False
    assert front.alpr.stream == "main"
    assert front.alpr.every_nth_frame == 5
    assert front.alpr.detector_model == "yolo-v9-t-640-license-plate-end2end"
    assert front.alpr.ocr_model == "cct-xs-v2-global-model"


def test_alpr_on_main_needs_main_stream_always(tmp_path: Path) -> None:
    text = (
        "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n    main_stream: on_demand\n"
        "    analytics: {alpr: true, face: false}\n"
    )
    with pytest.raises(ValueError, match="main_stream"):
        load_config(_write(tmp_path, text))
    ok = text + "    alpr: {stream: sub}\n"
    assert load_config(_write(tmp_path, ok)).cameras[0].alpr.stream == "sub"


def test_zones_are_validated(tmp_path: Path) -> None:
    head = "cameras:\n  - id: c\n    adapter: dahua\n    host: h\n"
    good = head + (
        "    alpr:\n"
        "      exclude_zones: [[[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]]\n"
        "      include_zone: [[0, 0.3], [1, 0.3], [1, 1], [0, 1]]\n"
    )
    cfg = load_config(_write(tmp_path, good))
    assert len(cfg.cameras[0].alpr.exclude_zones) == 1
    bad = head + "    alpr: {exclude_zones: [[[0.1, 0.1], [2, 0.1], [0.2, 0.2]]]}\n"
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_config(_write(tmp_path, bad))
    two = head + "    alpr: {include_zone: [[0.1, 0.1], [0.2, 0.1]]}\n"
    with pytest.raises(ValueError, match="three"):
        load_config(_write(tmp_path, two))


def test_detection_defaults_and_camera_zones(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, GOOD))
    front = cfg.cameras[0]
    assert front.detection.enabled is True
    assert front.detection.stream == "sub"
    assert front.detection.model == "rf-detr-nano-384-coco"
    assert front.zones.include is None
    assert cfg.agent.thumbnails == "on_detection"
    assert cfg.agent.thumbnail_triggers == ["vehicle", "person"]
    text = GOOD + "    zones: {exclude: [[[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]]}\n"
    assert len(load_config(_write(tmp_path, text)).cameras[-1].zones.exclude) == 1


def test_location_hotlist_and_alerts(tmp_path: Path) -> None:
    text = GOOD.replace(
        "    name: Front gate\n",
        "    name: Front gate\n"
        "    location: {description: 'Eleonore at Camp', lat: 29.9, lon: -90.1}\n"
        "    retention_days: 7\n",
    ) + (
        "hotlist: {file: lists.yaml, max_distance: 1}\n"
        "alerts:\n"
        "  - {type: slack, url_env: MY_SLACK}\n"
        "  - {type: webhook}\n"
        "  - {type: email, smtp_host: smtp.test, from_addr: a@test, to: [b@test]}\n"
    )
    cfg = load_config(_write(tmp_path, text))
    front = cfg.cameras[0]
    assert front.location.description == "Eleonore at Camp"
    assert front.location.lat == pytest.approx(29.9)
    assert front.retention_days == 7
    assert cfg.hotlist.max_distance == 1
    assert [a.type for a in cfg.alerts] == ["slack", "webhook", "email"]
    assert cfg.alerts[0].url_env == "MY_SLACK"  # type: ignore[union-attr]


def test_alert_urls_must_come_from_env(tmp_path: Path) -> None:
    text = GOOD + "alerts:\n  - {type: slack, webhook_url: 'https://hooks.slack.com/x'}\n"
    with pytest.raises(ValueError, match="environment variables") as info:
        load_config(_write(tmp_path, text))
    assert "hooks.slack.com" not in str(info.value)


def test_plate_rules_config(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, GOOD))
    rules = cfg.cameras[0].alpr.plate_rules.rules()
    assert (rules.min_chars, rules.max_chars, rules.require_digit, rules.require_letter) == (
        4,
        8,
        True,
        False,
    )
    text = GOOD + "    alpr: {plate_rules: {min_chars: 2, require_digit: false}}\n"
    loose = load_config(_write(tmp_path, text)).cameras[-1].alpr.plate_rules.rules()
    assert loose.min_chars == 2
    assert loose.require_digit is False


def test_nest_connect_allowance_must_exceed_the_nest_open_timeout() -> None:
    # At or below the capture's own 150 s open limit, healthy Nest reconnects
    # would be replaced as wedged.
    assert AgentConfig().nest_connect_after_s == 180
    with pytest.raises(ValueError, match="nest_connect_after_s"):
        AgentConfig(nest_connect_after_s=150)


def test_police_lights_are_strict_by_default_and_the_window_must_hold_the_swings() -> None:
    lights = LightsConfig()
    assert lights.min_value == 200
    # The colour of a lamp, not of the sky in a windscreen; the same as vision.police.
    assert lights.min_saturation == LAMP_SATURATION == 150
    assert (lights.min_blue_hue, lights.max_blue_hue) == LAMP_BLUE_HUE == (108, 122)
    with pytest.raises(ValueError, match="max_blue_hue must be at least min_blue_hue"):
        LightsConfig(min_blue_hue=120, max_blue_hue=110)
    with pytest.raises(ValueError, match="min_blue_hue"):
        LightsConfig(min_blue_hue=180)
    assert lights.min_swings == 3
    assert lights.flash_window == 12
    assert lights.min_bar_fraction == 0.2
    assert lights.min_red_fraction == 0.05
    assert LightsConfig(min_bar_fraction=0).min_bar_fraction == 0
    assert lights.unless == ["UBER", "LYFT"]
    assert LightsConfig(unless=[" uber ", "Uber", ""]).unless == ["uber"]
    assert not LightsConfig(unless=[]).unless
    assert LightsConfig(min_swings=5, flash_window=6).flash_window == 6
    # Changes on consecutive frames fit a window as long as their count.
    assert LightsConfig(min_swings=12).flash_window == 12
    # A window shorter than the swings it must hold could never count a strobe.
    with pytest.raises(ValueError, match="flash_window must be at least min_swings"):
        LightsConfig(min_swings=4, flash_window=3)
