"""Tests for onboarding, listing, enabling and disabling cameras, and the agent's registry view."""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import boto3
import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select

from api import queries
from api.auth import bootstrap_agent
from api.models import Camera, Event
from api.settings import Settings
from api.storage import event_key
from common.nest.http import HttpError
from common.nest.sdm import CameraUnavailableError
from edge.adapters.nest import ApiSdm
from edge.api_client import ApiClient
from edge.config import EarthCamCameraConfig, YouTubeCameraConfig, camera_from_registry
from tests.api.conftest import AGENT_KEY
from tests.api.helpers import seen
from tests.api.test_agent_api import CAMERAS, EVENT

FORM = {
    "id": "side-alley",
    "name": "Side alley",
    "adapter": "dahua",
    "location": "Camp St alley",
    "address": "1300 Perdido St, New Orleans, LA",
    "lat": "29.9",
    "lon": "-90.1",
    "host": "192.168.86.60",
    "rtsp_port": "554",
    "http_port": "80",
    "channel": "1",
    "username": "admin",
    "password": "camera-test-pass",
    "main_stream": "always",
    "retention_days": "14",
    "analytics_alpr": "1",
    "agent_id": "default",
}


def test_onboard_list_toggle(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    assert "Onboard a camera" in client.get("/cameras/new").text
    created = client.post("/cameras/new", data=FORM, follow_redirects=False)
    assert created.status_code == 303
    assert created.headers["location"] == "/cameras"

    page = client.get("/cameras").text
    assert "Side alley" in page
    assert "Camp St alley" in page
    assert "onboarded here" in page
    assert "edge config" in page  # the heartbeat camera
    assert page.count("enabled</span>") == 2

    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    side = next(c for c in registry if c["id"] == "side-alley")
    assert side["enabled"] is True
    assert side["source"] == "ui"
    assert side["config"]["host"] == "192.168.86.60"
    # The sign-in typed on the form is kept as secret values under the camera's own
    # names, and sent with the camera to the worker that runs it.
    assert side["config"]["credentials_env"] == "CAM_SIDE_ALLEY"
    assert side["credentials"] == {
        "CAM_SIDE_ALLEY_USER": "admin",
        "CAM_SIDE_ALLEY_PASS": "camera-test-pass",
    }
    assert "camera-test-pass" not in client.get("/camera/side-alley/config").text
    # The form did not tick police, so the edge is told to leave it off.
    assert side["config"]["analytics"] == {"alpr": True, "face": False, "police": False}
    assert side["config"]["retention_days"] == 14
    assert "password" not in str(side["config"])

    off = client.post("/cameras/side-alley/enabled", data={"enabled": "0"}, follow_redirects=False)
    assert off.status_code == 303
    page = client.get("/cameras").text
    assert "disabled</span>" in page
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert next(c for c in registry if c["id"] == "side-alley")["enabled"] is False
    client.post("/cameras/side-alley/enabled", data={"enabled": "1"})
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert next(c for c in registry if c["id"] == "side-alley")["enabled"] is True
    assert client.post("/cameras/nope/enabled", data={"enabled": "1"}).status_code == 404


def test_heartbeat_does_not_overwrite_ui_cameras_or_enabled(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    client.post("/cameras/side-alley/enabled", data={"enabled": "0"})
    body = {
        "cameras": [*CAMERAS, {"id": "side-alley", "name": "Overwritten", "adapter": "generic"}]
    }
    client.post("/v1/agent/heartbeat", json=body, headers=agent_headers)
    page = client.get("/cameras").text
    assert "Side alley" in page
    assert "Overwritten" not in page
    client.post("/cameras/front-gate/enabled", data={"enabled": "0"})
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert next(c for c in registry if c["id"] == "front-gate")["enabled"] is False


NEST_DEVICE = {
    "name": "enterprises/proj-1/devices/AVPH-back_1",
    "type": "sdm.devices.types.CAMERA",
    "traits": {
        "sdm.devices.traits.Info": {"customName": "Backyard"},
        "sdm.devices.traits.CameraLiveStream": {
            "supportedProtocols": ["WEB_RTC"],
            "maxVideoResolution": {"width": 1920, "height": 1080},
        },
    },
}


class FakeGoogle:
    """Google's token and SDM endpoints, as the API's NestStore calls them.

    ``command_error`` makes the next executeCommand fail with that error.
    """

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.bearers: set[str] = set()
        self.command_error: Exception | None = None

    def __call__(self, method: str, url: str, **kwargs: object) -> dict[str, object]:
        form = kwargs.get("form_body") or {}
        assert isinstance(form, dict)
        if url.endswith("/token"):
            self.calls.append(form["grant_type"])
            if form["grant_type"] == "authorization_code":
                assert form["code"] == "4/abc"
                return {"refresh_token": "rt-1", "access_token": "at-0", "expires_in": 3599}
            assert form["refresh_token"] == "rt-1"
            return {"access_token": "at-1", "expires_in": 3599}
        headers = kwargs.get("headers") or {}
        assert isinstance(headers, dict)
        self.bearers.add(str(headers.get("Authorization", "")))
        if url.endswith(":executeCommand"):
            return self._command(url, kwargs.get("json_body"))
        if url.endswith("/devices/AVPH-back_1"):
            self.calls.append("device")
            return NEST_DEVICE
        self.calls.append("devices")
        assert url.endswith("/enterprises/proj-1/devices")
        return {
            "devices": [
                NEST_DEVICE,
                {
                    "name": "enterprises/proj-1/devices/therm",
                    "type": "sdm.devices.types.THERMOSTAT",
                    "traits": {"sdm.devices.traits.Info": {"customName": "Hall"}},
                },
            ]
        }

    def _command(self, url: str, body: object) -> dict[str, object]:
        assert isinstance(body, dict)
        command = str(body["command"]).rsplit(".", 1)[-1]
        self.calls.append(f"{url.rsplit('/', 1)[-1]} {command}")
        if self.command_error is not None:
            error, self.command_error = self.command_error, None
            raise error
        if command == "GenerateWebRtcStream":
            assert body["params"] == {"offerSdp": "v=0 offer"}
            return {
                "results": {
                    "answerSdp": "v=0 answer",
                    "mediaSessionId": "ms-1",
                    "expiresAt": "2026-11-10T19:05:00Z",
                }
            }
        if command == "ExtendWebRtcStream":
            return {"results": {"mediaSessionId": "ms-2", "expiresAt": "2026-11-10T19:10:00Z"}}
        return {}


def test_onboard_nest_camera_in_the_ui(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    google = FakeGoogle()
    app.state.nest.requester = google
    # The token handout is gone; nothing on the agent API returns a Google token.
    assert client.post("/v1/agent/nest/token", headers=agent_headers).status_code in (404, 405)
    assert client.get("/v1/agent/nest/backyard/device", headers=agent_headers).status_code == 404
    assert "not connected" in client.get("/cameras/nest").text

    # 1: project and OAuth client go to Secrets Manager, not the database.
    saved = client.post(
        "/cameras/nest/credentials",
        data={"project_id": "proj-1", "client_id": "cid-1", "client_secret": "csec-1"},
        follow_redirects=False,
    )
    assert saved.status_code == 303
    secret = json.loads(
        boto3.client("secretsmanager").get_secret_value(SecretId="lechuza/nest")["SecretString"]
    )
    assert secret["client_secret"] == "csec-1"
    page = client.get("/cameras/nest").text
    assert "csec-1" not in page
    assert "nestservices.google.com/partnerconnections/proj-1/auth" in page

    # 2: the pasted redirect is exchanged for a refresh token.
    bad = client.post("/cameras/nest/authorize", data={"redirect": "https://www.google.com/?x=1"})
    assert "no code" in bad.text
    done = client.post(
        "/cameras/nest/authorize",
        data={"redirect": "https://www.google.com/?code=4/abc&scope=x"},
        follow_redirects=False,
    )
    assert done.status_code == 303
    page = client.get("/cameras/nest").text
    assert "connected" in page
    assert "Backyard" in page
    assert "rt-1" not in page
    assert "/cameras/new?adapter=nest&amp;device_id=AVPH-back_1&amp;name=Backyard" in page

    # Re-saving with a blank secret keeps the secret and the grant.
    client.post("/cameras/nest/credentials", data={"project_id": "proj-1", "client_id": "cid-1"})
    assert client.app.state.nest.load().refresh_token == "rt-1"  # type: ignore[attr-defined]

    # 3: the camera is picked from Google's list and onboarded.
    form = client.get("/cameras/new?adapter=nest&device_id=AVPH-back_1&name=Backyard").text
    assert '<option value="AVPH-back_1" selected>Backyard (camera)</option>' in form
    assert 'name="name" value="Backyard"' in form
    missing = client.post("/cameras/new", data={**FORM, "id": "door", "adapter": "nest"})
    assert "device_id" in missing.text
    created = client.post(
        "/cameras/new",
        data={**FORM, "id": "backyard", "adapter": "nest", "device_id": "AVPH-back_1"},
        follow_redirects=False,
    )
    assert created.status_code == 303
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    config = next(c for c in registry if c["id"] == "backyard")["config"]
    assert config["adapter"] == "nest"
    assert config["device_id"] == "AVPH-back_1"
    assert "host" not in config
    assert "credentials_env" not in config
    assert "onboarded as backyard" in client.get("/cameras/nest").text


def test_onboard_youtube_live_stream_in_the_ui(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    assert 'href="/cameras/new?adapter=youtube"' in client.get("/cameras/new").text
    page = client.get("/cameras/new?adapter=youtube").text
    assert 'name="adapter" value="youtube"' in page
    assert 'name="video_id"' in page
    assert 'name="host"' not in page  # only what a YouTube stream needs is asked for
    stream = {**FORM, "id": "street", "adapter": "youtube", "host": ""}

    missing = client.post("/cameras/new", data=stream)
    assert "video_id: required" in missing.text
    wrong = client.post("/cameras/new", data={**stream, "video_id": "https://example.com/x"})
    assert "paste the stream" in wrong.text
    short = client.post("/cameras/new", data={**stream, "video_id": "abc"})
    assert "paste the stream" in short.text

    # A pasted watch link is accepted and stored as the bare ID.
    created = client.post(
        "/cameras/new",
        data={
            **stream,
            "video_id": "https://www.youtube.com/watch?v=xqdukYhcGEU&t=5s",
            "max_height": "720",
        },
        follow_redirects=False,
    )
    assert created.status_code == 303
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    config = next(c for c in registry if c["id"] == "street")["config"]
    assert config["adapter"] == "youtube"
    assert config["video_id"] == "xqdukYhcGEU"
    assert config["max_height"] == 720
    assert "host" not in config
    assert "credentials_env" not in config
    assert "sub_url_env" not in config
    # The edge accepts the entry as the registry sends it.
    camera = camera_from_registry(config)
    assert isinstance(camera, YouTubeCameraConfig)
    assert (camera.video_id, camera.max_height) == ("xqdukYhcGEU", 720)

    form = client.get("/camera/street/config").text
    assert 'value="xqdukYhcGEU"' in form
    assert '<option value="youtube" selected' in form
    assert '<option value="720" selected' in form
    edited = client.post(
        "/camera/street/config",
        data={**stream, "video_id": "dQw4w9WgXcQ", "max_height": "480"},
        follow_redirects=False,
    )
    assert edited.status_code == 303
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    config = next(c for c in registry if c["id"] == "street")["config"]
    assert (config["video_id"], config["max_height"]) == ("dQw4w9WgXcQ", 480)


def test_onboard_earthcam_webcam_in_the_ui(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    assert 'href="/cameras/new?adapter=earthcam"' in client.get("/cameras/new").text
    page = client.get("/cameras/new?adapter=earthcam").text
    assert 'name="adapter" value="earthcam"' in page
    assert 'name="earthcam_link"' in page
    webcam = {**FORM, "id": "nola-bourbon", "adapter": "earthcam", "host": ""}
    webcam.pop("analytics_alpr")

    missing = client.post("/cameras/new", data=webcam)
    assert "earthcam_link: required" in missing.text
    wrong = client.post("/cameras/new", data={**webcam, "earthcam_link": "https://example.com/x"})
    assert "paste the camera&#39;s link" in wrong.text
    # The form comes back as it was sent: police, left unticked, is not ticked again.
    assert 'name="analytics_police" value="1" checked' not in wrong.text
    assert 'name="analytics_police" value="1" checked' in page

    link = "https://www.earthcam.com/usa/louisiana/neworleans/bourbonstreet/?cam=bourbonstreet"
    created = client.post(
        "/cameras/new",
        data={**webcam, "earthcam_link": link, "analytics_alpr": "1", "analytics_police": "1"},
        follow_redirects=False,
    )
    assert created.status_code == 303
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    row = next(c for c in registry if c["id"] == "nola-bourbon")
    assert (row["source"], row["enabled"]) == ("ui", True)
    config = row["config"]
    assert config["adapter"] == "earthcam"
    assert config["page"] == "usa/louisiana/neworleans/bourbonstreet"
    assert config["cam"] == "bourbonstreet"
    # Faces stay off (the box was not ticked); police is left to the edge's default.
    assert config["analytics"] == {"alpr": True, "face": False}
    assert "host" not in config
    camera = camera_from_registry(config)
    assert isinstance(camera, EarthCamCameraConfig)
    assert (camera.analytics.alpr, camera.analytics.face, camera.analytics.police) == (
        True,
        False,
        True,
    )

    form = client.get("/camera/nola-bourbon/config").text
    assert '<option value="earthcam" selected' in form
    assert f'value="{link}"' in form
    # Unticking police in the UI reaches the edge as an explicit off.
    edited = client.post(
        "/camera/nola-bourbon/config",
        data={**webcam, "earthcam_link": link, "analytics_alpr": "1"},
        follow_redirects=False,
    )
    assert edited.status_code == 303
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    config = next(c for c in registry if c["id"] == "nola-bourbon")["config"]
    assert config["analytics"] == {"alpr": True, "face": False, "police": False}
    assert camera_from_registry(config).analytics.police is False

    # An edit that fails shows the form as it was sent, not as the row is stored.
    client.post(
        "/camera/nola-bourbon/config",
        data={**webcam, "earthcam_link": link, "analytics_police": "1"},
    )
    failed = client.post(
        "/camera/nola-bourbon/config", data={**webcam, "earthcam_link": "https://example.com/x"}
    )
    assert "paste the camera&#39;s link" in failed.text
    assert 'name="analytics_police" value="1" checked' not in failed.text


def _onboard_backyard(app: FastAPI, client: httpx.Client) -> FakeGoogle:
    """Connect the Nest account and onboard Backyard, as an admin does in the UI."""
    google = FakeGoogle()
    app.state.nest.requester = google
    client.post(
        "/cameras/nest/credentials",
        data={"project_id": "proj-1", "client_id": "cid-1", "client_secret": "csec-1"},
    )
    client.post("/cameras/nest/authorize", data={"redirect": "https://www.google.com/?code=4/abc"})
    created = client.post(
        "/cameras/new",
        data={**FORM, "id": "backyard", "adapter": "nest", "device_id": "AVPH-back_1"},
        follow_redirects=False,
    )
    assert created.status_code == 303
    return google


def test_edge_streams_nest_through_the_api_without_a_token(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    google = _onboard_backyard(app, client)
    base = "/v1/agent/nest/backyard"
    device = client.get(f"{base}/device", headers=agent_headers)
    assert device.status_code == 200
    assert device.json()["display_name"] == "Backyard"
    assert device.json()["max_resolution"] == [1920, 1080]
    live = client.post(
        f"{base}/webrtc/generate", json={"offer_sdp": "v=0 offer"}, headers=agent_headers
    )
    assert live.status_code == 200
    assert live.headers["cache-control"] == "no-store"
    assert live.json()["answer_sdp"].startswith("v=0 answer")
    assert live.json()["media_session_id"] == "ms-1"
    renewed = client.post(
        f"{base}/webrtc/extend", json={"media_session_id": "ms-1"}, headers=agent_headers
    )
    assert renewed.json()["media_session_id"] == "ms-2"
    stopped = client.post(
        f"{base}/webrtc/stop", json={"media_session_id": "ms-2"}, headers=agent_headers
    )
    assert stopped.status_code == 204
    for response in (device, live, renewed):
        assert "at-1" not in response.text
        assert "rt-1" not in response.text
    # The API picked the device from the registry and used its own token.
    assert google.calls[-3:] == [
        "AVPH-back_1:executeCommand GenerateWebRtcStream",
        "AVPH-back_1:executeCommand ExtendWebRtcStream",
        "AVPH-back_1:executeCommand StopWebRtcStream",
    ]
    assert google.bearers == {"Bearer at-1"}
    assert client.get(f"{base}/device").status_code == 401

    # Google's refusals come back as reasons the edge maps to its exceptions.
    google.command_error = HttpError(400, "FAILED_PRECONDITION", "camera offline")
    offline = client.post(
        f"{base}/webrtc/generate", json={"offer_sdp": "v=0 offer"}, headers=agent_headers
    )
    assert offline.status_code == 409
    assert offline.json()["detail"]["reason"] == "FAILED_PRECONDITION"
    google.command_error = HttpError(429, "RESOURCE_EXHAUSTED", "slow down")
    throttled = client.post(
        f"{base}/webrtc/extend", json={"media_session_id": "ms-2"}, headers=agent_headers
    )
    assert throttled.status_code == 429
    assert throttled.headers["retry-after"] == "60"

    # Changing the client drops the grant that belonged to the old one.
    client.post(
        "/cameras/nest/credentials",
        data={"project_id": "proj-1", "client_id": "cid-2", "client_secret": "csec-2"},
    )
    refused = client.post(
        f"{base}/webrtc/generate", json={"offer_sdp": "v=0 offer"}, headers=agent_headers
    )
    assert refused.status_code == 409
    assert refused.json()["detail"]["reason"] == "NOT_CONNECTED"


def test_nest_calls_reach_only_onboarded_cameras_of_the_agent(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    """An agent key reaches the Nest devices an admin onboarded for it, and nothing else."""
    from api.auth import hash_key  # noqa: PLC0415  # pylint: disable=import-outside-toplevel
    from api.models import Agent  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    with app.state.sessions() as session:
        session.add(Agent(id="other", name="other", api_key_hash=hash_key("other-agent-key-0123")))
        session.add(
            Camera(
                id="porch", source="ui", adapter="nest", device_id="AVPH-porch", agent_id="other"
            )
        )
        session.add(Camera(id="shed", source="ui", adapter="nest", device_id="AVPH-shed"))
        session.commit()
    offer = {"offer_sdp": "v=0 offer"}
    # Another agent's camera is invisible, not forbidden.
    other = client.post("/v1/agent/nest/porch/webrtc/generate", json=offer, headers=agent_headers)
    assert other.status_code == 404
    # A Nest camera from an edge config file names its own device; the API refuses it.
    client.post(
        "/v1/agent/heartbeat",
        json={"cameras": [{"id": "garage", "adapter": "nest"}]},
        headers=agent_headers,
    )
    edge_only = client.post(
        "/v1/agent/nest/garage/webrtc/generate", json=offer, headers=agent_headers
    )
    assert edge_only.status_code == 409
    assert edge_only.json()["detail"]["reason"] == "NOT_ONBOARDED"
    # A disabled camera cannot start or extend a session, but can stop one.
    client.post("/cameras/shed/enabled", data={"enabled": "0"})
    disabled = client.post("/v1/agent/nest/shed/webrtc/generate", json=offer, headers=agent_headers)
    assert disabled.json()["detail"]["reason"] == "DISABLED"
    stop = client.post(
        "/v1/agent/nest/shed/webrtc/stop", json={"media_session_id": "m"}, headers=agent_headers
    )
    # Past the camera checks; here it stops at the unconnected account.
    assert stop.json()["detail"]["reason"] == "NOT_CONNECTED"
    # Path and body are validated before anything reaches Google.
    bad_id = client.post("/v1/agent/nest/..%2Fx/webrtc/generate", json=offer, headers=agent_headers)
    assert bad_id.status_code in (404, 422)
    huge = client.post(
        "/v1/agent/nest/shed/webrtc/generate",
        json={"offer_sdp": "x" * (64 * 1024 + 1)},
        headers=agent_headers,
    )
    assert huge.status_code == 422


def test_nest_pages_need_an_admin(anon: httpx.Client) -> None:
    assert anon.get("/cameras/nest", follow_redirects=False).status_code in (303, 307)
    refused = anon.post(
        "/cameras/nest/credentials", data={"project_id": "p"}, follow_redirects=False
    )
    assert refused.status_code == 303
    assert refused.headers["location"].startswith("/login")


def test_form_rejects_secrets_and_duplicates(client: httpx.Client) -> None:
    bad = client.post("/cameras/new", data={**FORM, "host": "rtsp://u:p@cam/x"})
    assert bad.status_code == 200
    assert "does not belong in this field" in bad.text
    unsigned = client.post("/cameras/new", data={**FORM, "password": ""})
    assert "type the camera&#39;s user name and password" in unsigned.text
    assert "rtsp://u:p@cam" not in bad.text.replace("rtsp://u:p@cam/x", "")  # not echoed elsewhere
    assert client.post("/cameras/new", data={**FORM, "id": "Bad Id"}).status_code == 200
    assert client.post("/cameras/new", data=FORM, follow_redirects=False).status_code == 303
    dup = client.post("/cameras/new", data=FORM)
    assert "already exists" in dup.text
    generic = client.post(
        "/cameras/new", data={**FORM, "id": "gen", "adapter": "generic", "host": ""}
    )
    assert "sub_url: type the camera&#39;s stream address" in generic.text
    web = {**FORM, "id": "gen", "adapter": "generic", "host": "", "sub_url": "http://cam/x"}
    assert "a stream address starts rtsp://" in client.post("/cameras/new", data=web).text
    address = "rtsp://viewer:stream-test-pass@192.168.86.70/stream2"
    ok = client.post("/cameras/new", data={**web, "sub_url": address}, follow_redirects=False)
    assert ok.status_code == 303
    listed = client.get("/v1/agent/cameras", headers={"X-Agent-Key": AGENT_KEY}).json()["cameras"]
    gen = next(c for c in listed if c["id"] == "gen")
    assert gen["config"]["sub_url_env"] == "CAM_GEN_SUB_URL"
    assert gen["config"]["main_url_env"] is None
    assert gen["credentials"] == {"CAM_GEN_SUB_URL": address}
    assert "stream-test-pass" not in client.get("/camera/gen/config").text


def test_camera_views_navbar_and_config(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    home = client.get("/").text
    # The navbar has one cameras entry with a dropdown, not a link per camera.
    nav = home.split("<nav>")[1].split("</nav>")[0]
    links = [a.split('"')[0] for a in nav.split('href="')[1:]]
    # The four pages everyone gets come first, then an account's own.
    assert links[:6] == ["/about", "/timeline", "/map", "/stats", "/hits", "/plates"]
    assert 'href="/cameras">cameras' in nav
    assert 'class="dropdown"' in nav
    assert nav.count('href="/camera/') == 2  # both cameras, inside the dropdown
    assert "+ onboard a camera" in nav

    timeline = client.get("/camera/side-alley").text
    assert 'class="subnav"' in timeline
    assert "No events to show" in timeline
    assert "/camera/side-alley/config" in timeline
    config = client.get("/camera/side-alley/config").text
    assert "Disable camera" in config
    assert 'name="host" value="192.168.86.60"' in config
    saved = client.post(
        "/camera/side-alley/config",
        data={
            **FORM,
            "name": "Side alley (renamed)",
            "host": "192.168.86.61",
            "retention_days": "9",
        },
        follow_redirects=False,
    )
    assert saved.status_code == 303
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    side = next(c for c in registry if c["id"] == "side-alley")
    assert side["config"]["host"] == "192.168.86.61"
    assert side["config"]["retention_days"] == 9
    assert "Side alley (renamed)" in client.get("/cameras").text
    bad = client.post("/camera/side-alley/config", data={**FORM, "host": "http://x"})
    assert "does not belong in this field" in bad.text
    # Edge-config cameras: name and location are editable, the rest is read-only.
    front = client.get("/camera/front-gate/config").text
    assert "edge config file" in front
    assert 'name="host"' not in front
    off = client.post(
        "/cameras/front-gate/enabled",
        data={"enabled": "0", "back": "/camera/front-gate/config"},
        follow_redirects=False,
    )
    assert off.headers["location"] == "/camera/front-gate/config"
    assert "disabled" in client.get("/camera/front-gate/config").text


# The edge camera's details as an admin saves them on its configuration page.
GATE = {
    "name": "Front gate",
    "location": "Gate on Camp St",
    "address": "1340 Poydras St, New Orleans, LA",
}


def test_edge_camera_details_editable(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    page = client.get("/camera/front-gate/config").text
    assert 'name="location"' in page
    assert "until saved here" in page
    saved = client.post(
        "/camera/front-gate/config",
        data={**GATE, "lat": "29.95", "lon": ""},
        follow_redirects=False,
    )
    assert saved.status_code == 303
    # The next heartbeat must not put the config file's values back.
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    page = client.get("/camera/front-gate/config").text
    assert 'value="Gate on Camp St"' in page
    assert 'name="lat" value="29.95"' in page
    assert 'name="lon" value=""' in page
    assert "no longer overrides" in page
    assert 'name="address" value="1340 Poydras St, New Orleans, LA"' in page
    bad = client.post("/camera/front-gate/config", data={**GATE, "name": "x", "lat": "200"})
    assert bad.status_code == 200
    assert "lat: Input should be less than or equal to 90" in bad.text
    assert 'name="lat" value="29.95"' in client.get("/camera/front-gate/config").text
    # A camera must have a location and a street address; nothing is saved without them.
    for missing in ("location", "address"):
        refused = client.post("/camera/front-gate/config", data={**GATE, "name": "x", missing: ""})
        assert refused.status_code == 200
        assert f"{missing}: required" in refused.text
    assert 'name="name" value="Front gate"' in client.get("/camera/front-gate/config").text
    assert client.post("/camera/nope/config", data={"name": "x"}).status_code == 404


def test_unknown_face_grouping_toggle(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    page = client.get("/camera/front-gate/config").text
    assert "Group unknown faces" in page
    on = client.post(
        "/cameras/front-gate/cluster",
        data={"enabled": "1", "back": "/camera/front-gate/config"},
        follow_redirects=False,
    )
    assert on.status_code == 303
    page = client.get("/camera/front-gate/config").text
    assert "Stop grouping unknown faces" in page
    assert "grouping unknown faces" in page
    # The edge heartbeat must not reset the switch.
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    assert "Stop grouping unknown faces" in client.get("/camera/front-gate/config").text
    assert client.post("/cameras/nope/cluster", data={"enabled": "1"}).status_code == 404


def test_the_config_page_keeps_unknown_face_grouping_on_save(client: httpx.Client) -> None:
    created = client.post(
        "/cameras/new",
        data={**FORM, "analytics_face": "1", "face_cluster_unknowns": "1"},
        follow_redirects=False,
    )
    assert created.status_code == 303

    def shown() -> dict[str, str]:
        """The form as the page shows it; a browser sends the box only when it is ticked."""
        page = client.get("/camera/side-alley/config").text
        box = next(line for line in page.splitlines() if 'name="face_cluster_unknowns"' in line)
        ticked = {"face_cluster_unknowns": "1"} if "checked" in box else {}
        return {**FORM, "analytics_face": "1", **ticked}

    assert "face_cluster_unknowns" in shown()
    # Saving the form as shown keeps the camera grouping unknown faces.
    saved = client.post("/camera/side-alley/config", data=shown(), follow_redirects=False)
    assert saved.status_code == 303
    assert "Stop grouping unknown faces" in client.get("/camera/side-alley/config").text
    # Unticking the box and saving turns grouping off, and the page then shows it unticked.
    unticked = {k: v for k, v in shown().items() if k != "face_cluster_unknowns"}
    saved = client.post("/camera/side-alley/config", data=unticked, follow_redirects=False)
    assert saved.status_code == 303
    assert "Stop grouping unknown faces" not in client.get("/camera/side-alley/config").text
    assert "face_cluster_unknowns" not in shown()


def test_a_failed_save_shows_the_boxes_as_they_were_submitted(client: httpx.Client) -> None:
    created = client.post(
        "/cameras/new",
        data={**FORM, "analytics_face": "1", "face_cluster_unknowns": "1"},
        follow_redirects=False,
    )
    assert created.status_code == 303
    # Grouping and plates unticked (a browser leaves those fields out), and a port
    # that fails validation.
    submitted = {k: v for k, v in FORM.items() if k != "analytics_alpr"}
    bad = client.post(
        "/camera/side-alley/config",
        data={**submitted, "analytics_face": "1", "rtsp_port": "99999"},
    )
    assert bad.status_code == 200
    assert "rtsp_port: Input should be less than or equal to 65535" in bad.text

    def box(name: str) -> str:
        return next(line for line in bad.text.splitlines() if f'name="{name}"' in line)

    assert "checked" not in box("face_cluster_unknowns")
    assert "checked" not in box("analytics_alpr")
    assert "checked" in box("analytics_face")
    # Nothing was saved: the camera still groups unknown faces.
    assert "Stop grouping unknown faces" in client.get("/camera/side-alley/config").text


def test_visitors_see_no_camera_location(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    hidden = "&lt;hidden&gt;, New Orleans, LA"
    for path in (
        "/",
        "/cameras",
        "/camera/front-gate",
        "/camera/front-gate/config",
        "/camera/side-alley/config",
    ):
        page = anon.get(path).text
        for secret in ("Eleonore at Camp", "Camp St alley", "1300 Perdido St", "29.9", "-90.1"):
            assert secret not in page, (path, secret)
        # A visitor's home page is the explanation, which names no camera's location.
        assert (hidden in page) == (path != "/"), path
    # Signed in, the real location and coordinates are still shown.
    page = client.get("/cameras").text
    assert "Eleonore at Camp" in page
    assert "Camp St alley" in page
    assert hidden not in page


def test_the_edge_client_streams_through_the_real_routes(
    app: FastAPI, client: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The edge's ApiSdm against the API itself: the contract both sides rely on."""
    google = _onboard_backyard(app, client)
    monkeypatch.setenv("LECHUZA_AGENT_KEY", AGENT_KEY)
    sdm = ApiSdm(ApiClient("http://test", client=client), retry_delays=())
    device = sdm.get_device("backyard")
    assert device.supports_webrtc
    assert device.max_resolution == (1920, 1080)
    live = sdm.generate_webrtc("backyard", "v=0 offer")
    assert live.media_session_id == "ms-1"
    assert live.expires_at.tzinfo is not None
    renewed = sdm.extend_webrtc("backyard", live)
    assert renewed.expires_at > live.expires_at
    sdm.stop_webrtc("backyard", renewed)
    assert google.calls[-1] == "AVPH-back_1:executeCommand StopWebRtcStream"
    google.command_error = HttpError(400, "FAILED_PRECONDITION", "camera offline")
    with pytest.raises(CameraUnavailableError):
        sdm.generate_webrtc("backyard", "v=0 offer")
    with pytest.raises(HttpError) as refused:
        sdm.get_device("front-gate")
    assert refused.value.status == 404


def test_an_admin_deletes_a_disabled_camera_and_its_sightings_stay(
    app: FastAPI,
    client: httpx.Client,
    viewer: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    settings: Settings,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    gone_id = seen(client, agent_headers, 0, face=True, camera="side-alley")
    kept_id = seen(client, agent_headers, 0, face=True)
    s3 = boto3.client("s3")
    with app.state.sessions() as session:
        frames = {
            event_id: session.get_one(Event, uuid.UUID(event_id)).frame_s3_key
            for event_id in (gone_id, kept_id)
        }
    for key in frames.values():
        s3.put_object(Bucket=settings.s3_bucket, Key=key, Body=b"jpeg")

    # Only an admin, and only once the camera is disabled.
    assert "Delete</button>" not in client.get("/cameras").text
    assert client.post("/cameras/side-alley/delete", follow_redirects=False).status_code == 409
    client.post("/cameras/side-alley/enabled", data={"enabled": "0"})
    assert "Delete</button>" in client.get("/cameras").text
    assert "Delete camera" in client.get("/camera/side-alley/config").text
    assert "Delete</button>" not in viewer.get("/cameras").text
    assert viewer.post("/cameras/side-alley/delete", follow_redirects=False).status_code == 403
    done = anon.post("/cameras/side-alley/delete", follow_redirects=False)
    assert done.headers["location"].startswith("/login")
    assert client.get("/camera/side-alley").status_code == 200

    done = client.post("/cameras/side-alley/delete", follow_redirects=False)
    assert done.status_code == 303
    assert done.headers["location"] == "/cameras"
    assert "Side alley" not in client.get("/cameras").text
    assert client.get("/camera/side-alley").status_code == 404
    # Only the camera goes: what it saw stays, with its images, until it expires.
    assert all(client.get(f"/event/{event_id}").status_code == 200 for event_id in frames)
    with app.state.sessions() as session:
        assert session.execute(
            select(Camera.host, Camera.credentials_env, Camera.agent_id).where(
                Camera.deleted_at.is_not(None)
            )
        ).all() == [("", "", None)]
    listed = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert {c["id"]: c["enabled"] for c in listed} == {"front-gate": True, "side-alley": False}
    keys = {o["Key"] for o in s3.list_objects_v2(Bucket=settings.s3_bucket).get("Contents", [])}
    assert set(frames.values()) <= keys
    assert client.post("/cameras/side-alley/delete", follow_redirects=False).status_code == 404


def test_a_sighting_names_its_deleted_camera_without_linking_to_it(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/cameras/new", data=FORM, follow_redirects=False)
    gone_id = seen(client, agent_headers, 0, face=True, camera="side-alley")
    seen(client, agent_headers, 0, face=True)
    client.post("/cameras/side-alley/enabled", data={"enabled": "0"})
    assert client.post("/cameras/side-alley/delete", follow_redirects=False).status_code == 303
    for path in (f"/event/{gone_id}", "/timeline", "/"):
        page = client.get(path).text
        assert "Side alley <span" in page, path
        assert 'href="/camera/side-alley"' not in page, path
    # A camera that still has its page is linked as before.
    assert 'href="/camera/front-gate"' in client.get("/timeline").text


def test_the_edge_cannot_bring_a_deleted_camera_back(
    client: httpx.Client, agent_headers: dict[str, str], settings: Settings
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/cameras/front-gate/enabled", data={"enabled": "0"})
    assert client.post("/cameras/front-gate/delete", follow_redirects=False).status_code == 303

    # The config file still lists it: the heartbeat does not register it again,
    # and the edge is told to stop it.
    beat = client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    assert beat.status_code == 200
    assert client.get("/camera/front-gate").status_code == 404
    listed = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert [(c["id"], c["enabled"]) for c in listed] == [("front-gate", False)]

    # A sighting it still had queued is answered as done, but dropped with its images.
    at = datetime.now(tz=UTC).replace(microsecond=0)
    event_id = str(uuid.uuid7())
    named = {"camera_id": "front-gate", "event_id": event_id, "started_at": at.isoformat()}
    upload = client.post(
        "/v1/agent/uploads", json={**named, "files": ["frame.jpg"]}, headers=agent_headers
    ).json()
    s3 = boto3.client("s3")
    s3.put_object(Bucket=settings.s3_bucket, Key=upload["keys"]["frame.jpg"], Body=b"jpeg")
    late = client.post(
        "/v1/agent/events",
        json={
            **EVENT,
            **named,
            "ended_at": (at + timedelta(seconds=3)).isoformat(),
            "hotlist_hits": [],
            "keys": upload["keys"],
        },
        headers=agent_headers,
    )
    assert late.status_code == 201
    assert late.json()["created"] is False
    assert client.get(f"/event/{event_id}").status_code == 404
    assert client.get("/camera/front-gate").status_code == 404
    assert "Contents" not in s3.list_objects_v2(Bucket=settings.s3_bucket)

    # Onboarding the id again brings the camera back.
    client.post("/cameras/new", data={**FORM, "id": "front-gate"}, follow_redirects=False)
    assert client.get("/camera/front-gate").status_code == 200
    seen(client, agent_headers, 0, camera="front-gate", plate="ABC123")
    listed = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert [(c["id"], c["enabled"]) for c in listed] == [("front-gate", True)]


def test_a_deleted_camera_binds_only_the_agent_it_ran_on(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    with app.state.sessions() as session:
        bootstrap_agent(session, "garage", "garage-agent-key-0123456789")
        session.commit()
    other = {"X-Agent-Key": "garage-agent-key-0123456789"}
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/cameras/front-gate/enabled", data={"enabled": "0"})
    assert client.post("/cameras/front-gate/delete", follow_redirects=False).status_code == 303

    # The agent it ran on is told to stop it; another agent hears nothing of it.
    listed = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert [(c["id"], c["enabled"]) for c in listed] == [("front-gate", False)]
    assert client.get("/v1/agent/cameras", headers=other).json()["cameras"] == []

    # Another agent with a camera of the same id registers and runs its own.
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=other)
    assert client.get("/camera/front-gate").status_code == 200
    seen(client, other, 0, plate="ABC123")
    listed = client.get("/v1/agent/cameras", headers=other).json()["cameras"]
    assert [(c["id"], c["enabled"]) for c in listed] == [("front-gate", True)]
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    listed = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert [(c["id"], c["enabled"]) for c in listed] == [("front-gate", False)]


def test_a_delete_waits_for_a_sighting_being_stored_and_keeps_it(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str], settings: Settings
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    client.post("/cameras/front-gate/enabled", data={"enabled": "0"})
    at = datetime.now(tz=UTC).replace(microsecond=0)
    event_id = uuid.uuid7()
    key = event_key("front-gate", at, str(event_id), "frame.jpg")
    s3 = boto3.client("s3")
    s3.put_object(Bucket=settings.s3_bucket, Key=key, Body=b"jpeg")

    # A sighting as the agent route stores it, not yet committed.
    with app.state.sessions() as storing, ThreadPoolExecutor(1) as pool:
        storing.execute(
            select(Camera.id)
            .where(Camera.id == "front-gate")
            .with_for_update(read=True, key_share=True)
        )
        storing.add(
            Event(
                id=event_id,
                camera_id="front-gate",
                kind="vehicle",
                started_at=at,
                ended_at=at,
                frame_s3_key=key,
                model_versions={},
                thresholds={},
                expires_at=at + timedelta(days=7),
            )
        )
        storing.flush()
        deleting = pool.submit(client.post, "/cameras/front-gate/delete", follow_redirects=False)
        with pytest.raises(TimeoutError):
            deleting.result(timeout=1)
        storing.commit()
        assert deleting.result(timeout=10).status_code == 303

    assert client.get(f"/event/{event_id}").status_code == 200
    assert [o["Key"] for o in s3.list_objects_v2(Bucket=settings.s3_bucket)["Contents"]] == [key]


def test_a_sighting_waits_for_a_delete_and_is_dropped(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    at = datetime.now(tz=UTC).replace(microsecond=0)
    sighting = {
        **EVENT,
        "event_id": str(uuid.uuid7()),
        "started_at": at.isoformat(),
        "ended_at": (at + timedelta(seconds=3)).isoformat(),
        "hotlist_hits": [],
    }
    beat = {"cameras": CAMERAS}

    # A delete under way: neither the sighting nor a heartbeat fails or
    # registers the camera again once it commits.
    with app.state.sessions() as deleting, ThreadPoolExecutor(2) as pool:
        queries.delete_camera(deleting, "front-gate")
        late = pool.submit(client.post, "/v1/agent/events", json=sighting, headers=agent_headers)
        beating = pool.submit(client.post, "/v1/agent/heartbeat", json=beat, headers=agent_headers)
        with pytest.raises(TimeoutError):
            late.result(timeout=1)
        assert not beating.done()
        deleting.commit()
        assert late.result(timeout=10).status_code == 201
        assert late.result().json()["created"] is False
        assert beating.result(timeout=10).status_code == 200

    assert client.get("/camera/front-gate").status_code == 404
