"""Tests for connecting a Ring account, onboarding its cameras, and the edge's Ring calls."""

# pylint: disable=protected-access

from __future__ import annotations

import asyncio
import json

import boto3
import httpx
import pytest
from fastapi import FastAPI

from api.models import Agent, Camera
from api.ring import RingStore
from api.routes import ui
from common.nest.http import HttpError
from common.ring import client as ring_client
from edge.adapters.ring import ApiRing, RingCamera
from edge.api_client import ApiClient, RingApiError
from edge.config import RingCameraConfig, camera_from_registry
from tests.api.conftest import AGENT_KEY
from tests.api.test_cameras import FORM
from tests.unit.test_ring_client import FakeRing

EMAIL = "owner@example.com"
PASSWORD = "ring-test-pass"
SIGN_IN = {"email": EMAIL, "password": PASSWORD, "code": "123 456"}
CODE_WANTED = json.dumps({"tsv_state": "sms", "phone": "+1xxxxxxxx89"})


def _secret() -> dict[str, str]:
    """What Secrets Manager holds for the Ring account."""
    value = boto3.client("secretsmanager").get_secret_value(SecretId="lechuza/ring")
    saved: dict[str, str] = json.loads(value["SecretString"])
    return saved


def _grants(ring: FakeRing) -> list[dict[str, str]]:
    """The bodies of every request to Ring's token endpoint."""
    return [k["json_body"] for _, url, k in ring.calls if url == ring_client.OAUTH_URL]


def _connect(app: FastAPI, client: httpx.Client) -> FakeRing:
    """Sign in to the Ring account, as an admin does in the UI."""
    ring = FakeRing()
    app.state.ring.requester = ring
    assert client.post("/cameras/ring/connect", data=SIGN_IN, follow_redirects=False).is_redirect
    return ring


def _onboard_driveway(app: FastAPI, client: httpx.Client) -> FakeRing:
    """Connect the Ring account and onboard Driveway, as an admin does in the UI."""
    ring = _connect(app, client)
    created = client.post(
        "/cameras/new",
        data={**FORM, "id": "driveway", "adapter": "ring", "device_id": "333"},
        follow_redirects=False,
    )
    assert created.status_code == 303
    return ring


def test_connect_the_ring_account(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    ring = FakeRing()
    app.state.ring.requester = ring
    assert "not connected" in client.get("/cameras/ring").text
    assert "Connect your Ring account" in client.get("/cameras/new?adapter=ring").text
    assert client.get("/v1/agent/ring/driveway/device", headers=agent_headers).status_code == 404

    # 1: email and password alone make Ring send a verification code.
    ring.errors.append(HttpError(412, "", "", CODE_WANTED))
    asked = client.post("/cameras/ring/connect", data={"email": EMAIL, "password": PASSWORD})
    assert asked.status_code == 200
    assert "Ring asks for the verification code sent by sms to +1xxxxxxxx89" in asked.text
    assert f'name="email" value="{EMAIL}"' in asked.text
    assert PASSWORD not in asked.text
    assert app.state.ring.load() is None  # nothing is kept between the two steps

    # 2: the password again, with the code, signs in. Only Ring's grant is kept.
    done = client.post("/cameras/ring/connect", data=SIGN_IN, follow_redirects=False)
    assert done.status_code == 303
    assert done.headers["location"] == "/cameras/ring"
    first, second = (k["headers"] for _, _, k in ring.calls[:2])
    assert (first["2fa-code"], second["2fa-code"]) == ("", "123456")
    assert first["hardware_id"] == second["hardware_id"]
    assert _secret() == {
        "email": EMAIL,
        "hardware_id": first["hardware_id"],
        "refresh_token": "grant-0",
    }

    # The account's cameras are listed, wired ones first; no token reaches the page.
    page = client.get("/cameras/ring").text
    assert "connected" in page
    assert EMAIL in page
    assert page.index("Driveway") < page.index("Front door")
    assert "Mum&#39;s door <span" in page
    assert "(shared with this account)" in page
    assert "Hall chime" not in page
    assert "/cameras/new?adapter=ring&amp;device_id=333&amp;name=Driveway" in page
    for secret in ("grant-", "access-", PASSWORD):
        assert secret not in page
    # Listing them made an access token; the refresh token Ring replaced it with is saved.
    assert _secret()["refresh_token"] == "grant-1"


def test_onboard_a_ring_camera_from_the_accounts_list(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _connect(app, client)
    form = client.get("/cameras/new?adapter=ring&device_id=333&name=Driveway").text
    assert '<option value="333" selected>Driveway (offline)</option>' in form
    assert ">Front door (battery)</option>" in form
    assert 'name="name" value="Driveway"' in form
    for device_id in ("", "AVPH-back_1"):
        refused = client.post(
            "/cameras/new", data={**FORM, "id": "door", "adapter": "ring", "device_id": device_id}
        )
        assert "device_id: pick the Ring camera" in refused.text
    created = client.post(
        "/cameras/new",
        data={**FORM, "id": "driveway", "adapter": "ring", "device_id": "333"},
        follow_redirects=False,
    )
    assert created.status_code == 303
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    config = next(c for c in registry if c["id"] == "driveway")["config"]
    assert config["adapter"] == "ring"
    assert config["device_id"] == "333"
    assert "host" not in config
    assert "credentials_env" not in config
    assert isinstance(camera_from_registry(config), RingCameraConfig)
    assert "onboarded as driveway" in client.get("/cameras/ring").text

    # Its settings page shows the camera Ring knows it by, and saving keeps it a Ring camera.
    settings = client.get("/camera/driveway/config").text
    assert '<option value="ring" selected' in settings
    assert 'name="device_id" value="333"' in settings
    ring_camera = {**FORM, "id": "driveway", "adapter": "ring"}
    edited = client.post(
        "/camera/driveway/config",
        data={**ring_camera, "device_id": "111", "name": "Front door"},
        follow_redirects=False,
    )
    assert edited.status_code == 303
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()["cameras"]
    assert next(c for c in registry if c["id"] == "driveway")["config"]["device_id"] == "111"
    unpicked = client.post("/camera/driveway/config", data={**ring_camera, "device_id": "x"})
    assert "device_id: pick the Ring camera" in unpicked.text


@pytest.mark.parametrize("adapter", ["ring", "nest"])
def test_a_form_shown_again_asks_for_the_cameras_off_the_event_loop(
    client: httpx.Client, monkeypatch: pytest.MonkeyPatch, adapter: str
) -> None:
    """A slow Ring or Google must not hold up every other request."""
    on_loop: list[bool] = []

    def devices(_store: object) -> tuple[list[object], str]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)
        else:
            on_loop.append(True)
        return [], "slow today"

    monkeypatch.setattr(ui, f"_{adapter}_devices", devices)
    shown = client.post("/cameras/new", data={"adapter": adapter, "name": ""})
    assert "give the camera a name" in shown.text
    assert "slow today" in shown.text
    assert on_loop == [False]


def test_a_refused_sign_in_changes_nothing(app: FastAPI, client: httpx.Client) -> None:
    ring = FakeRing()
    app.state.ring.requester = ring
    blank = client.post("/cameras/ring/connect", data={"email": EMAIL, "password": ""})
    assert "type the Ring account" in blank.text
    assert not ring.calls
    ring.errors.append(HttpError(401, "invalid_grant", "bad credentials"))
    wrong = client.post("/cameras/ring/connect", data={"email": EMAIL, "password": "nope"})
    assert wrong.status_code == 200
    assert "Ring did not accept that email and password" in wrong.text
    assert "not connected" in wrong.text
    # A failed attempt to sign in again leaves the connected account connected.
    assert client.post("/cameras/ring/connect", data=SIGN_IN, follow_redirects=False).is_redirect
    ring.errors.append(HttpError(400, "Verification Code is invalid or expired", ""))
    stale = client.post("/cameras/ring/connect", data=SIGN_IN)
    assert "did not accept that verification code" in stale.text
    # The page still lists the account's cameras, with the grant it already had.
    assert "Driveway" in stale.text
    assert _secret()["refresh_token"] == "grant-1"
    assert app.state.ring.load().email == EMAIL


def test_edge_gets_a_ticket_for_a_live_view_and_no_token(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    now = [0.0]
    app.state.ring._clock = lambda: now[0]
    ring = _onboard_driveway(app, client)
    base = "/v1/agent/ring/driveway"
    device = client.get(f"{base}/device", headers=agent_headers)
    assert device.status_code == 200
    assert device.json() == {
        "name": "Driveway",
        "kind": "stickup_cam_v4",
        "online": False,
        "battery": False,
    }
    live = client.post(f"{base}/live", json={}, headers=agent_headers)
    assert live.status_code == 200
    assert live.headers["cache-control"] == "no-store"
    assert live.json() == {"device_id": "333", "ticket": "ticket-1"}
    for response in (device, live):
        assert "grant-" not in response.text
        assert "access-" not in response.text
    assert client.get(f"{base}/device").status_code == 401
    assert client.post(f"{base}/live", json={}).status_code == 401

    # Health checks share one camera list for a minute; Ring is not asked for each.
    for _ in range(3):
        assert client.get(f"{base}/device", headers=agent_headers).status_code == 200
    assert ring.paths().count("/clients_api/ring_devices") == 1

    # Ring's refusals come back as reasons the edge can report.
    ring.api_errors.append(HttpError(429, "", "slow down"))
    throttled = client.post(f"{base}/live", json={}, headers=agent_headers)
    assert throttled.status_code == 429
    assert throttled.headers["retry-after"] == "60"
    ring.api_errors.append(HttpError(500, "", "oops"))
    failed = client.post(f"{base}/live", json={}, headers=agent_headers)
    assert failed.status_code == 502
    assert failed.json()["detail"]["reason"] == "UPSTREAM"

    # A camera removed from the Ring account is reported, not streamed.
    now[0] += 61
    ring.devices = {"stickup_cams": []}
    gone = client.get(f"{base}/device", headers=agent_headers)
    assert gone.status_code == 409
    assert gone.json()["detail"]["reason"] == "FAILED_PRECONDITION"


def test_a_grant_ring_refuses_is_not_tried_again_until_the_account_is_connected(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    ring = _onboard_driveway(app, client)
    live = "/v1/agent/ring/driveway/live"
    assert client.post(live, json={}, headers=agent_headers).status_code == 200
    # Ring withdraws the sign-in: the access token stops working and so does the grant.
    ring.refuse_grant = True
    ring.api_errors.append(HttpError(401, "", "token revoked"))
    refused = client.post(live, json={}, headers=agent_headers)
    assert refused.status_code == 409
    assert refused.json()["detail"]["reason"] == "NOT_CONNECTED"
    # Every Ring camera's health check lands here; Ring is not asked again and again.
    asked = len(ring.calls)
    for _ in range(3):
        again = client.get("/v1/agent/ring/driveway/device", headers=agent_headers)
        assert again.json()["detail"]["reason"] == "NOT_CONNECTED"
    assert len(ring.calls) == asked
    page = client.get("/cameras/ring").text
    assert "no longer accepts the saved sign-in" in page
    # Signing in again makes it work, with the new grant.
    ring.refuse_grant = False
    assert client.post("/cameras/ring/connect", data=SIGN_IN, follow_redirects=False).is_redirect
    assert client.post(live, json={}, headers=agent_headers).status_code == 200
    assert _grants(ring)[-1]["refresh_token"] == "grant-0"


def test_the_rotated_grant_survives_a_restart(app: FastAPI, client: httpx.Client) -> None:
    ring = _onboard_driveway(app, client)
    assert app.state.ring.ticket() == "ticket-1"
    assert _secret()["refresh_token"] == "grant-1"
    # A new process reads the secret and carries on from the newest refresh token.
    restarted = RingStore("lechuza/ring", None, requester=ring)
    assert restarted.ticket() == "ticket-1"
    assert _grants(ring)[-1] == {
        "client_id": "ring_official_android",
        "scope": "client",
        "grant_type": "refresh_token",
        "refresh_token": "grant-1",
    }
    assert _secret()["refresh_token"] == "grant-2"
    # The first process holds a stale grant now; it reads the secret again when Ring refuses.
    assert restarted.hardware_id(EMAIL) == app.state.ring.hardware_id(EMAIL.upper())
    assert restarted.hardware_id(EMAIL) != restarted.hardware_id("other@example.com")


def test_disconnecting_forgets_the_grant(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _onboard_driveway(app, client)
    gone = client.post("/cameras/ring/disconnect", follow_redirects=False)
    assert gone.status_code == 303
    assert _secret()["refresh_token"] == ""
    assert "not connected" in client.get("/cameras/ring").text
    refused = client.post("/v1/agent/ring/driveway/live", json={}, headers=agent_headers)
    assert refused.status_code == 409
    assert refused.json()["detail"]["reason"] == "NOT_CONNECTED"
    # The camera stays onboarded, and says what to do, on the form it was picked from.
    assert "connect the Ring account" in client.get("/cameras/new?adapter=ring").text


def test_the_edge_adapter_works_through_the_real_routes(
    app: FastAPI, client: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The edge's ApiRing against the API itself: the contract both sides rely on."""
    ring = _onboard_driveway(app, client)
    monkeypatch.setenv("LECHUZA_AGENT_KEY", AGENT_KEY)
    camera = RingCamera("driveway", "333", ApiRing(ApiClient("http://test", client=client)))
    live = camera._client.live("driveway")
    assert (live.device_id, live.ticket) == ("333", "ticket-1")
    # Ring reports Driveway offline, and the health check says so.
    offline = camera.health()
    assert not offline.ok
    assert "offline" in offline.detail
    ring.devices["stickup_cams"][0]["alerts"]["connection"] = "online"
    app.state.ring._live.devices = None  # the minute the list is kept for has passed
    healthy = camera.health()
    assert healthy.ok
    assert healthy.model == "stickup_cam_v4"
    assert camera.system_info() == {
        "model": "stickup_cam_v4",
        "name": "Driveway",
        "power": "wired",
    }
    stranger = RingCamera("front-gate", "1", camera._client)
    refused = stranger.health()
    assert not refused.ok
    assert "NOT_FOUND" in refused.detail
    with pytest.raises(RingApiError) as caught:
        stranger._client.live("front-gate")
    assert caught.value.status == 404


def test_ring_calls_reach_only_onboarded_cameras_of_the_agent(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    """An agent key reaches the Ring cameras an admin onboarded for it, and nothing else."""
    from api.auth import hash_key  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    with app.state.sessions() as session:
        session.add(Agent(id="other", name="other", api_key_hash=hash_key("other-agent-key-0123")))
        session.add(
            Camera(id="porch", source="ui", adapter="ring", device_id="1", agent_id="other")
        )
        session.add(Camera(id="shed", source="ui", adapter="ring", device_id="2"))
        session.add(Camera(id="yard", source="ui", adapter="nest", device_id="AVPH-yard"))
        session.commit()
    # Another agent's camera is invisible, not forbidden; so is a camera of another kind.
    for camera in ("porch", "yard", "nowhere"):
        other = client.post(f"/v1/agent/ring/{camera}/live", json={}, headers=agent_headers)
        assert other.status_code == 404, camera
    # A Ring camera from an edge config file names its own device; the API refuses it.
    client.post(
        "/v1/agent/heartbeat",
        json={"cameras": [{"id": "garage", "adapter": "ring"}]},
        headers=agent_headers,
    )
    edge_only = client.post("/v1/agent/ring/garage/live", json={}, headers=agent_headers)
    assert edge_only.status_code == 409
    assert edge_only.json()["detail"]["reason"] == "NOT_ONBOARDED"
    # A disabled camera gets no live view; asking about it is still allowed.
    client.post("/cameras/shed/enabled", data={"enabled": "0"})
    disabled = client.post("/v1/agent/ring/shed/live", json={}, headers=agent_headers)
    assert disabled.json()["detail"]["reason"] == "DISABLED"
    asked = client.get("/v1/agent/ring/shed/device", headers=agent_headers)
    # Past the camera checks; here it stops at the unconnected account.
    assert asked.json()["detail"]["reason"] == "NOT_CONNECTED"
    bad_id = client.post("/v1/agent/ring/..%2Fx/live", json={}, headers=agent_headers)
    assert bad_id.status_code in (404, 422)


def test_ring_pages_need_an_admin(anon: httpx.Client, viewer: httpx.Client) -> None:
    assert anon.get("/cameras/ring", follow_redirects=False).status_code in (303, 307)
    for path in ("/cameras/ring/connect", "/cameras/ring/disconnect"):
        refused = anon.post(path, data=SIGN_IN, follow_redirects=False)
        assert refused.status_code == 303, path
        assert refused.headers["location"].startswith("/login")
        assert viewer.post(path, data=SIGN_IN, follow_redirects=False).status_code == 403, path
    assert viewer.get("/cameras/ring").status_code == 403
