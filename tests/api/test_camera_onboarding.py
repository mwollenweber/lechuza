"""Tests for onboarding a camera: one workflow for every kind, its address and its owner."""

from __future__ import annotations

import httpx
from fastapi import FastAPI
from sqlalchemy import select

from api.models import Camera, User
from tests.api.test_agent_api import CAMERAS
from tests.api.test_cameras import FORM


def _accounts(app: FastAPI) -> dict[str, int]:
    """Every account's id, by username."""
    with app.state.sessions() as session:
        return {u.username: u.id for u in session.scalars(select(User))}


def _camera(app: FastAPI) -> Camera:
    """The camera the tests onboard, as stored."""
    with app.state.sessions() as session:
        camera = session.get(Camera, "side-alley")
        assert camera is not None
        return camera


def test_onboarding_is_one_workflow_for_every_kind_of_camera(client: httpx.Client) -> None:
    # One way in: the cameras page has no button of its own for a Nest camera.
    cameras = client.get("/cameras").text
    assert 'href="/cameras/new"' in cameras
    assert "/cameras/nest" not in cameras
    assert "/cameras/ring" not in cameras

    # Step 1 asks what kind of camera it is, and nothing else yet.
    kinds = client.get("/cameras/new").text
    for kind in ("dahua", "generic", "nest", "ring", "youtube", "earthcam"):
        assert f'href="/cameras/new?adapter={kind}"' in kinds, kind
    assert "<form" not in kinds.split("<main>")[1]
    assert "What kind of camera is it?" in kinds
    # A kind nobody offers is the same question again.
    assert "What kind of camera is it?" in client.get("/cameras/new?adapter=betamax").text

    # Every kind then takes the same steps, each asking only what that kind needs.
    asks = {
        "dahua": ("host", "username", "password", "rtsp_port"),
        "generic": ("sub_url", "main_url"),
        "nest": ("device_id",),
        "ring": ("device_id",),
        "youtube": ("video_id", "max_height"),
        "earthcam": ("earthcam_link",),
    }
    for kind, fields in asks.items():
        page = client.get(f"/cameras/new?adapter={kind}").text
        assert f'name="adapter" value="{kind}"' in page, kind
        for step in ("Connect it", "Say where it is", "Choose what it looks for"):
            assert step in page, (kind, step)
        for field in ("name", "address", "location", "lat", "lon", "owner_id", "agent_id"):
            assert f'name="{field}"' in page, (kind, field)
        for other, theirs in asks.items():
            for field in theirs:
                assert (f'name="{field}"' in page) == (field in fields), (kind, other, field)
    # A public stream watches passers-by, so faces start unticked there and ticked elsewhere.
    assert (
        'name="analytics_face" value="1" checked' in client.get("/cameras/new?adapter=dahua").text
    )
    assert 'name="analytics_face" value="1" >' in client.get("/cameras/new?adapter=youtube").text
    # A Nest camera's first step is the Google account, reached from the same page.
    nest = client.get("/cameras/new?adapter=nest").text
    assert "Connect your Google account" in nest
    assert 'href="/cameras/new?adapter=nest"' in client.get("/cameras/nest").text
    # A Ring camera's first step is the Ring account, reached the same way.
    ring = client.get("/cameras/new?adapter=ring").text
    assert "Connect your Ring account" in ring
    assert 'href="/cameras/new?adapter=ring"' in client.get("/cameras/ring").text


def test_a_camera_gets_its_id_from_its_name_and_belongs_to_whoever_onboards_it(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    typed = {k: v for k, v in FORM.items() if k != "id"}
    unnamed = client.post("/cameras/new", data={**typed, "name": " "})
    assert unnamed.status_code == 200
    assert "name: give the camera a name" in unnamed.text
    for missing in ("location", "address"):
        refused = client.post("/cameras/new", data={**typed, missing: ""})
        assert refused.status_code == 200
        assert f"{missing}: required" in refused.text
        assert 'name="host" value="192.168.86.60"' in refused.text  # nothing typed is lost
    assert client.post("/cameras/new", data=typed, follow_redirects=False).status_code == 303

    camera = _camera(app)
    assert camera.owner_id == _accounts(app)["admin"]
    assert camera.address == "1300 Perdido St, New Orleans, LA"
    # The address is the registry's own: the edge is not sent it.
    registry = client.get("/v1/agent/cameras", headers=agent_headers).json()
    assert "1300 Perdido St" not in str(registry)


def test_an_admin_sees_the_address_and_names_the_owner(
    app: FastAPI, client: httpx.Client, viewer: httpx.Client
) -> None:
    assert client.post("/cameras/new", data=FORM, follow_redirects=False).status_code == 303
    accounts = _accounts(app)
    # An admin sees the address and the owner; a signed-in viewer the owner only.
    listed = client.get("/cameras").text
    assert "1300 Perdido St, New Orleans, LA" in listed
    assert "<td>admin</td>" in listed
    config = client.get("/camera/side-alley/config").text
    assert 'name="address" value="1300 Perdido St, New Orleans, LA"' in config
    assert f'<option value="{accounts["admin"]}" selected>admin (you)</option>' in config
    for path in ("/cameras", "/camera/side-alley/config"):
        seen_by_viewer = viewer.get(path).text
        assert "1300 Perdido St" not in seen_by_viewer, path
    assert "<td>admin</td>" in viewer.get("/cameras").text
    assert "owner: admin" in viewer.get("/camera/side-alley/config").text

    # An admin hands the camera to another account, or to nobody; a stranger is refused.
    saved = client.post(
        "/camera/side-alley/config",
        data={**FORM, "owner_id": str(accounts["viewer"])},
        follow_redirects=False,
    )
    assert saved.status_code == 303
    assert "<td>viewer</td>" in client.get("/cameras").text
    stranger = client.post("/camera/side-alley/config", data={**FORM, "owner_id": "99999"})
    assert stranger.status_code == 200
    assert "owner_id: no such account" in stranger.text
    # Deleting the account leaves the camera, without an owner.
    gone = client.post(f"/users/{accounts['viewer']}/delete", follow_redirects=False)
    assert gone.status_code == 303
    assert _camera(app).owner_id is None


def test_a_heartbeat_without_a_place_leaves_a_camera_the_place_it_has(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    """An existing camera's default place (migration 0029) outlasts its edge's heartbeats."""
    bare = {**CAMERAS[0], "id": "side-alley", "location": {"description": ""}}
    client.post("/v1/agent/heartbeat", json={"cameras": [bare]}, headers=agent_headers)
    assert (_camera(app).lat, _camera(app).lon) == (None, None)
    with app.state.sessions() as session, session.begin():
        camera = session.get(Camera, "side-alley")
        assert camera is not None
        camera.location, camera.lat, camera.lon = "New Orleans, LA", 29.9511, -90.0715
        camera.place_is_default = True  # as migration 0029 leaves it
    client.post("/v1/agent/heartbeat", json={"cameras": [bare]}, headers=agent_headers)
    camera = _camera(app)
    assert (camera.location, camera.lat, camera.lon) == ("New Orleans, LA", 29.9511, -90.0715)
    # A config file that does give a place still decides it.
    placed = {**bare, "location": {"description": "Camp St alley", "lat": 29.92, "lon": -90.1}}
    client.post("/v1/agent/heartbeat", json={"cameras": [placed]}, headers=agent_headers)
    camera = _camera(app)
    assert (camera.location, camera.lat, camera.lon) == ("Camp St alley", 29.92, -90.1)
    assert not camera.place_is_default
    # A real place the file then leaves out is taken off the map, not kept.
    client.post("/v1/agent/heartbeat", json={"cameras": [bare]}, headers=agent_headers)
    camera = _camera(app)
    assert (camera.location, camera.lat, camera.lon) == ("", None, None)


def test_an_id_made_from_a_name_never_brings_a_deleted_camera_back(
    app: FastAPI, client: httpx.Client
) -> None:
    typed = {k: v for k, v in FORM.items() if k != "id"}
    assert client.post("/cameras/new", data=typed, follow_redirects=False).status_code == 303
    client.post("/cameras/side-alley/enabled", data={"enabled": "0"})
    assert client.post("/cameras/side-alley/delete", follow_redirects=False).status_code == 303

    # Another camera of the same name gets an id of its own; the deleted one stays deleted.
    assert client.post("/cameras/new", data=typed, follow_redirects=False).status_code == 303
    # And a third, while the second is live, is not refused over an id nobody typed.
    assert client.post("/cameras/new", data=typed, follow_redirects=False).status_code == 303
    with app.state.sessions() as session:
        old = session.get_one(Camera, "side-alley")
        assert old.deleted_at is not None
        live = session.scalars(
            select(Camera.id).where(Camera.deleted_at.is_(None), Camera.id.startswith("side-alley"))
        ).all()
    assert sorted(live) == ["side-alley-2", "side-alley-3"]
