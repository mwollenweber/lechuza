"""Tests for the admin-only form that sets a UI camera's zones and detection settings."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI

from api.models import Camera
from api.schemas import CameraSettingsForm, parse_polygon, show_polygon
from api.users import VIEW_ONLY_HEADER
from edge.config import camera_from_registry
from tests.api.test_agent_api import CAMERAS
from tests.api.test_cameras import FORM

SETTINGS = {
    "zones_include": "0.1,0.2 0.9,0.2 0.9,0.9 0.1,0.9",
    "zones_exclude": "0,0 0.3,0 0.3,0.4\n\n0.6,0.6 1,0.6 1,1 0.6,1\n",
    "detection_enabled": "1",
    "detection_stream": "sub",
    "detection_every_nth_frame": "3",
    "detection_min_confidence": "0.65",
    "detection_presence_s": "4",
    "detection_parked_after_s": "45",
}
SAVE = "/camera/side-alley/settings"
FORM_TAG = f'action="{SAVE}"'


def _stored(app: FastAPI, camera_id: str = "side-alley") -> dict[str, object]:
    with app.state.sessions() as session:
        return dict(session.get(Camera, camera_id).settings or {})


def _registry(client: httpx.Client, headers: dict[str, str]) -> dict[str, object]:
    cameras = client.get("/v1/agent/cameras", headers=headers).json()["cameras"]
    return next(c for c in cameras if c["id"] == "side-alley")["config"]


def test_an_admin_sets_zones_and_detection_and_the_edge_receives_them(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    page = client.get("/camera/side-alley/config").text
    assert FORM_TAG in page
    # Before anything is saved the form shows the edge's defaults.
    assert 'name="detection_min_confidence" value="0.5"' in page

    saved = client.post(SAVE, data=SETTINGS, follow_redirects=False)
    assert saved.status_code == 303
    assert saved.headers["location"] == "/camera/side-alley/config"

    config = _registry(client, agent_headers)
    assert config["zones"] == {
        "include": [[0.1, 0.2], [0.9, 0.2], [0.9, 0.9], [0.1, 0.9]],
        "exclude": [
            [[0.0, 0.0], [0.3, 0.0], [0.3, 0.4]],
            [[0.6, 0.6], [1.0, 0.6], [1.0, 1.0], [0.6, 1.0]],
        ],
    }
    assert config["detection"] == {
        "enabled": True,
        "stream": "sub",
        "every_nth_frame": 3,
        "min_confidence": 0.65,
        "presence_s": 4.0,
        "parked_after_s": 45.0,
    }
    # The edge takes the entry as it takes one from its config file.
    camera = camera_from_registry(config)
    assert camera.zones.include == [[0.1, 0.2], [0.9, 0.2], [0.9, 0.9], [0.1, 0.9]]
    assert len(camera.zones.exclude) == 2
    assert camera.detection.every_nth_frame == 3
    assert camera.detection.parked_after_s == 45.0

    page = client.get("/camera/side-alley/config").text
    assert 'name="zones_include" value="0.1,0.2 0.9,0.2 0.9,0.9 0.1,0.9"' in page
    assert "0,0 0.3,0 0.3,0.4\n0.6,0.6 1,0.6 1,1 0.6,1</textarea>" in page
    assert 'name="detection_min_confidence" value="0.65"' in page

    # Emptying the zones removes them; the edge then watches the whole frame.
    cleared = client.post(
        SAVE, data={**SETTINGS, "zones_include": "", "zones_exclude": ""}, follow_redirects=False
    )
    assert cleared.status_code == 303
    config = _registry(client, agent_headers)
    assert "zones" not in config
    assert camera_from_registry(config).zones.include is None


def test_only_a_signed_in_admin_may_see_or_save_the_settings(
    app: FastAPI, client: httpx.Client, viewer: httpx.Client, anon: httpx.Client
) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    assert client.post(SAVE, data=SETTINGS, follow_redirects=False).status_code == 303
    before = _stored(app)
    changed = {**SETTINGS, "zones_include": "", "detection_every_nth_frame": "9"}

    # Not signed in: sent to the sign-in page.
    refused = anon.post(SAVE, data=changed, follow_redirects=False)
    assert refused.status_code == 303
    assert refused.headers["location"].startswith("/login")
    # Signed in without the admin role.
    assert viewer.post(SAVE, data=changed, follow_redirects=False).status_code == 403
    # An admin's session from another site, or with no word of where the form came from.
    cross = client.post(
        SAVE, data=changed, headers={"Origin": "http://elsewhere.test"}, follow_redirects=False
    )
    assert cross.status_code == 403
    # An admin's cookie from an address that may only view: it does not count there.
    away = client.post(SAVE, data=changed, headers={VIEW_ONLY_HEADER: "1"}, follow_redirects=False)
    assert away.status_code == 403
    assert _stored(app) == before

    # Nobody but an admin is shown the form or the values in it.
    for http in (viewer, anon):
        page = http.get("/camera/side-alley/config").text
        assert FORM_TAG not in page
        assert "zones_include" not in page
        assert "0.1,0.2" not in page
    away_page = client.get("/camera/side-alley/config", headers={VIEW_ONLY_HEADER: "1"}).text
    assert FORM_TAG not in away_page
    assert "0.1,0.2" not in away_page
    assert FORM_TAG in client.get("/camera/side-alley/config").text


@pytest.mark.parametrize(
    ("field", "value", "said"),
    [
        ("zones_include", "0.1,0.2 0.9,0.2", "at least three points"),
        ("zones_include", "0.1,0.2 0.9,0.2 1.5,0.9", "between 0 and 1"),
        ("zones_include", "0.1,0.2 0.9,0.2 nan,0.9", "between 0 and 1"),
        ("zones_include", "0.1 0.2 0.9", "x,y"),
        ("zones_exclude", "0,0 0.3,0 0.3,0.4\n0,0 1,1", "at least three points"),
        ("zones_exclude", "\n".join(["0,0 1,0 1,1"] * 17), "at most 16"),
        ("detection_min_confidence", "1.5", "detection_min_confidence"),
        ("detection_every_nth_frame", "0", "detection_every_nth_frame"),
        ("detection_presence_s", "inf", "detection_presence_s"),
        ("detection_stream", "both", "detection_stream"),
    ],
)
def test_a_bad_setting_is_refused_and_shown_as_typed(
    app: FastAPI, client: httpx.Client, field: str, value: str, said: str
) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    bad = client.post(SAVE, data={**SETTINGS, field: value})
    assert bad.status_code == 200
    assert said in bad.text
    assert not _stored(app)
    # What was typed in the other fields is still on the page.
    assert 'name="detection_parked_after_s" value="45"' in bad.text


def test_detection_cannot_be_off_while_face_recognition_is_on(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/cameras/new", data={**FORM, "analytics_face": "1"}, follow_redirects=False)
    off = {k: v for k, v in SETTINGS.items() if k != "detection_enabled"}
    refused = client.post(SAVE, data=off)
    assert "face recognition needs detection" in refused.text
    # The box comes back as submitted, unticked.
    box = next(line for line in refused.text.splitlines() if 'name="detection_enabled"' in line)
    assert "checked" not in box
    assert not _stored(app)

    # With face recognition off, detection may go off; the edge accepts the camera.
    assert (
        client.post("/camera/side-alley/config", data=FORM, follow_redirects=False).status_code
        == 303
    )
    assert client.post(SAVE, data=off, follow_redirects=False).status_code == 303
    camera = camera_from_registry(_registry(client, agent_headers))
    assert camera.detection.enabled is False
    # And face recognition cannot then be turned back on from the other form.
    back_on = client.post("/camera/side-alley/config", data={**FORM, "analytics_face": "1"})
    assert "face recognition needs detection" in back_on.text
    with app.state.sessions() as session:
        assert session.get(Camera, "side-alley").analytics_face is False


def test_detection_on_the_main_stream_needs_it_always_open(
    app: FastAPI, client: httpx.Client
) -> None:
    client.post("/cameras/new", data={**FORM, "main_stream": "on_demand", "analytics_alpr": ""})
    refused = client.post(SAVE, data={**SETTINGS, "detection_stream": "main"})
    assert "main stream must be always open" in refused.text
    assert not _stored(app)


def test_a_single_stream_camera_may_detect_on_main_with_main_on_demand(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    # A YouTube camera has one stream, read for main and sub alike.
    stream = {
        **FORM,
        "id": "street",
        "adapter": "youtube",
        "host": "",
        "video_id": "xqdukYhcGEU",
        "main_stream": "on_demand",
        "analytics_alpr": "",
    }
    assert client.post("/cameras/new", data=stream, follow_redirects=False).status_code == 303
    saved = client.post(
        "/camera/street/settings",
        data={**SETTINGS, "detection_stream": "main"},
        follow_redirects=False,
    )
    assert saved.status_code == 303
    cameras = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    config = next(c for c in cameras if c["id"] == "street")["config"]
    assert camera_from_registry(config).detection.stream == "main"
    # And the other form saves it too.
    again = client.post("/camera/street/config", data=stream, follow_redirects=False)
    assert again.status_code == 303


def test_the_settings_form_says_zones_reach_every_analysis(client: httpx.Client) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    page = client.get("/camera/side-alley/config").text
    assert "The zones apply to plate reading, face recognition and police detection" in page


def test_other_extra_settings_are_kept(app: FastAPI, client: httpx.Client) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    with app.state.sessions() as session:
        session.get(Camera, "side-alley").settings = {
            "alpr": {"min_hits": 3},
            "detection": {"model": "rf-detr-nano-384-coco", "onnx_threads": 1},
        }
        session.commit()
    assert client.post(SAVE, data=SETTINGS, follow_redirects=False).status_code == 303
    stored = _stored(app)
    assert stored["alpr"] == {"min_hits": 3}
    detection = stored["detection"]
    assert isinstance(detection, dict)
    assert detection["onnx_threads"] == 1
    assert detection["model"] == "rf-detr-nano-384-coco"
    assert detection["min_confidence"] == 0.65


def test_a_camera_from_an_edge_config_file_has_no_settings_form(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    assert "/camera/front-gate/settings" not in client.get("/camera/front-gate/config").text
    refused = client.post("/camera/front-gate/settings", data=SETTINGS)
    assert "edge config file" in refused.text
    assert not _stored(app, "front-gate")
    assert client.post("/camera/no-such/settings", data=SETTINGS).status_code == 404


def test_polygons_read_back_as_they_are_shown() -> None:
    points = parse_polygon("0.1,0.25  1,0 0.5,1", "zone")
    assert points == [[0.1, 0.25], [1.0, 0.0], [0.5, 1.0]]
    assert parse_polygon(show_polygon(points), "zone") == points
    # A stored value the form could not have written is shown as empty or default.
    assert show_polygon("0.1,0.2") == ""
    assert show_polygon([[0.1, 0.2], [0.3]]) == ""
    blank = CameraSettingsForm.blank({"zones": "x", "detection": {"min_confidence": "high"}})
    assert blank["zones_include"] == ""
    assert blank["detection_min_confidence"] == "0.5"
    assert blank["detection_enabled"] == "1"


def test_priority_is_set_on_the_form_and_the_default_is_not_sent(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    assert '<option value="medium" selected>' in client.get("/camera/side-alley/config").text

    client.post(SAVE, data={**SETTINGS, "priority": "high"}, follow_redirects=False)
    config = _registry(client, agent_headers)
    assert config["priority"] == "high"
    assert camera_from_registry(config).priority == "high"
    assert '<option value="high" selected>' in client.get("/camera/side-alley/config").text

    refused = client.post(SAVE, data={**SETTINGS, "priority": "urgent"})
    assert "priority" in refused.text
    assert _stored(app)["priority"] == "high"

    # An edge older than the setting refuses a camera that names it, so medium is left out.
    client.post(SAVE, data={**SETTINGS, "priority": "medium"}, follow_redirects=False)
    config = _registry(client, agent_headers)
    assert "priority" not in config
    assert camera_from_registry(config).priority == "medium"


@pytest.mark.parametrize(("level", "nearest"), [("very_high", "high"), ("very_low", "low")])
def test_a_worker_that_does_not_know_a_priority_is_sent_the_nearest(
    app: FastAPI,
    client: httpx.Client,
    agent_headers: dict[str, str],
    level: str,
    nearest: str,
) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    client.post(SAVE, data={**SETTINGS, "priority": level}, follow_redirects=False)
    assert _stored(app)["priority"] == level
    assert f'<option value="{level}" selected>' in client.get("/camera/side-alley/config").text

    assert _registry(client, agent_headers)["priority"] == nearest
    rows = client.get(
        "/v1/agent/cameras", params={"priorities": "5"}, headers=agent_headers
    ).json()["cameras"]
    config = next(c for c in rows if c["id"] == "side-alley")["config"]
    assert camera_from_registry(config).priority == level


PRIORITY = "/camera/front-gate/priority"


def _file_camera(client: httpx.Client, headers: dict[str, str]) -> dict[str, object]:
    cameras = client.get("/v1/agent/cameras", params={"priorities": "5"}, headers=headers).json()[
        "cameras"
    ]
    return next(c for c in cameras if c["id"] == "front-gate")["config"]


def test_an_admin_sets_the_priority_of_a_camera_from_an_edge_config_file(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    page = client.get("/camera/front-gate/config").text
    assert f'action="{PRIORITY}"' in page
    assert '<option value="" selected>' in page
    assert "priority" not in _file_camera(client, agent_headers)

    saved = client.post(PRIORITY, data={"priority": "very_high"}, follow_redirects=False)
    assert saved.status_code == 303
    assert _stored(app, "front-gate") == {"priority": "very_high"}
    assert _file_camera(client, agent_headers)["priority"] == "very_high"
    assert '<option value="very_high" selected>' in client.get("/camera/front-gate/config").text
    # A heartbeat from the file does not take it away.
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    assert _file_camera(client, agent_headers)["priority"] == "very_high"

    # Medium is sent too: it has to go ahead of a file that says otherwise.
    client.post(PRIORITY, data={"priority": "medium"}, follow_redirects=False)
    assert _file_camera(client, agent_headers)["priority"] == "medium"

    refused = client.post(PRIORITY, data={"priority": "urgent"})
    assert "priority" in refused.text
    assert _stored(app, "front-gate") == {"priority": "medium"}

    # Empty goes back to the file's.
    client.post(PRIORITY, data={"priority": ""}, follow_redirects=False)
    assert "priority" not in _file_camera(client, agent_headers)
    assert '<option value="" selected>' in client.get("/camera/front-gate/config").text
    assert client.post("/camera/no-such/priority", data={"priority": "high"}).status_code == 404


def test_only_an_admin_may_see_or_save_a_file_camera_priority(
    app: FastAPI,
    client: httpx.Client,
    viewer: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    high = {"priority": "high"}
    refused = anon.post(PRIORITY, data=high, follow_redirects=False)
    assert refused.status_code == 303
    assert refused.headers["location"].startswith("/login")
    assert viewer.post(PRIORITY, data=high, follow_redirects=False).status_code == 403
    away = client.post(PRIORITY, data=high, headers={VIEW_ONLY_HEADER: "1"}, follow_redirects=False)
    assert away.status_code == 403
    assert not _stored(app, "front-gate")
    for http in (viewer, anon):
        assert f'action="{PRIORITY}"' not in http.get("/camera/front-gate/config").text

    # A camera onboarded here keeps its priority with its other settings.
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    assert (
        'action="/camera/side-alley/priority"' not in client.get("/camera/side-alley/config").text
    )
    assert "onboarded here" in client.post("/camera/side-alley/priority", data=high).text
    assert "priority" not in _stored(app)


ANALYSIS = "/camera/side-alley/analysis"


def test_an_admin_sets_the_other_analysis_settings_as_json(
    app: FastAPI, client: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    client.post(SAVE, data=SETTINGS, follow_redirects=False)
    document = {
        "alpr": {"every_nth_frame": 3, "min_ocr_confidence": 0.6},
        "police": {"min_marking_frames": 4},
        "detection": {"onnx_threads": 1},
    }
    saved = client.post(ANALYSIS, data={"analysis": json.dumps(document)}, follow_redirects=False)
    assert saved.status_code == 303
    config = _registry(client, agent_headers)
    assert config["alpr"] == document["alpr"]
    assert config["police"] == document["police"]
    # The form's detection settings and zones stay as they were.
    assert config["detection"]["onnx_threads"] == 1
    assert config["detection"]["every_nth_frame"] == 3
    assert "zones" in config
    edge = camera_from_registry(config)
    assert edge.alpr.every_nth_frame == 3
    assert edge.police.min_marking_frames == 4
    assert "min_ocr_confidence" in client.get("/camera/side-alley/config").text

    # Saving the form keeps what was typed as JSON.
    client.post(SAVE, data=SETTINGS, follow_redirects=False)
    assert _registry(client, agent_headers)["detection"]["onnx_threads"] == 1
    assert _registry(client, agent_headers)["alpr"] == document["alpr"]

    before = _stored(app)
    for typed, said in [
        ("{not json", "not JSON"),
        ('{"zones": {}}', "zones cannot be set here"),
        ('{"detection": {"stream": "main"}}', "detection.stream is set on the form above"),
        ('{"alpr": 3}', "alpr is an object of settings"),
        ("[1]", "a JSON object"),
        # Python reads these; the database would refuse them.
        ('{"alpr": {"min_ocr_confidence": NaN}}', "must be a finite one"),
        ('{"police": {"min_marking_frames": 1e999}}', "must be a finite one"),
    ]:
        refused = client.post(ANALYSIS, data={"analysis": typed})
        assert said in refused.text
        assert _stored(app) == before
    assert viewer.post(ANALYSIS, data={"analysis": "{}"}, follow_redirects=False).status_code == 403
    for http in (viewer,):
        assert f'action="{ANALYSIS}"' not in http.get("/camera/side-alley/config").text

    # Empty goes back to the edge's defaults, and leaves the form's settings.
    client.post(ANALYSIS, data={"analysis": ""}, follow_redirects=False)
    config = _registry(client, agent_headers)
    assert "alpr" not in config
    assert "police" not in config
    assert "onnx_threads" not in config["detection"]
    assert config["detection"]["every_nth_frame"] == 3

    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    assert "edge config file" in client.post("/camera/front-gate/analysis", data={}).text
