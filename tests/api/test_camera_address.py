"""A street address on the camera forms: kept with the camera, and looked up when it is new."""

# pylint: disable=redefined-outer-name

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from api.geocode import Geocoder
from api.main import create_app
from api.models import Camera
from api.settings import Settings
from tests.api.conftest import ADMIN_PASSWORD, ADMIN_USER, SAME_ORIGIN, login
from tests.api.test_agent_api import CAMERAS
from tests.api.test_cameras import FORM

ENDPOINT = "https://geocoder.example/search"
ADDRESS = "701 Loyola Ave, New Orleans, LA"
MATCH = {
    "lat": "29.9520",
    "lon": "-90.0768",
    "display_name": "701, Loyola Avenue, New Orleans, Louisiana, 70113, United States",
    "licence": "Data © OpenStreetMap contributors, ODbL 1.0. http://osm.org/copyright",
}
FOUND = ('name="lat" value="29.952"', 'name="lon" value="-90.0768"')
CONFIG = "/camera/front-gate/config"
# The edge camera's form as its configuration page first shows it (CAMERAS).
DETAILS = {"name": "Front gate", "location": "Eleonore at Camp", "lat": "29.9", "lon": "-90.1"}


@dataclass
class Service:
    """Stands in for the geocoder: keeps what it was asked and answers as told."""

    answer: object = field(default_factory=lambda: [MATCH])
    error: Exception | None = None
    asked: list[dict[str, list[str]]] = field(default_factory=list)

    def __call__(self, request: urllib.request.Request, _timeout: float) -> bytes:
        self.asked.append(parse_qs(urlsplit(request.full_url).query))
        if self.error is not None:
            raise self.error
        return json.dumps(self.answer).encode()


@dataclass
class Site:
    """A site with a geocoder named, its signed-in admin, and what the geocoder was asked."""

    app: FastAPI
    admin: httpx.Client
    service: Service

    def camera(self, camera_id: str) -> Camera | None:
        with self.app.state.sessions() as session:
            return session.scalars(select(Camera).where(Camera.id == camera_id)).first()


@pytest.fixture
def site(settings: Settings, agent_headers: dict[str, str]) -> Iterator[Site]:
    """Lookups on, answered by a stand-in a second apart from nothing, and one edge camera."""
    application = create_app(replace(settings, geocoder_url=ENDPOINT))
    service = Service()
    application.state.geocoder = Geocoder(
        ENDPOINT, near=settings.map_center, send=service, sleep=lambda _seconds: None
    )
    try:
        with TestClient(application, base_url="http://test", headers=SAME_ORIGIN) as admin:
            login(admin, ADMIN_USER, ADMIN_PASSWORD)
            admin.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
            yield Site(application, admin, service)
    finally:
        application.state.engine.dispose()


def test_without_a_geocoder_the_address_is_kept_as_typed_and_nothing_is_asked(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    for url in (CONFIG, "/cameras/new?adapter=dahua"):
        page = client.get(url).text
        assert 'name="address"' in page, url
        assert "LECHUZA_GEOCODER_URL" in page, url  # how an admin turns the lookup on
    saved = client.post(
        CONFIG, data={**DETAILS, "address": f"  {ADDRESS} "}, follow_redirects=False
    )
    assert saved.status_code == 303
    page = client.get(CONFIG).text
    assert f'name="address" value="{ADDRESS}"' in page
    assert 'name="lat" value="29.9"' in page  # the coordinates are the admin's to type


def test_a_new_address_is_looked_up_and_shown_before_anything_is_saved(site: Site) -> None:
    page = site.admin.get(CONFIG).text
    assert 'name="address" value=""' in page
    assert "geocoder.example" in page  # where the address will go
    assert "LECHUZA_GEOCODER_URL" not in page

    shown = site.admin.post(CONFIG, data={**DETAILS, "address": f" {ADDRESS} "})
    assert shown.status_code == 200
    assert all(part in shown.text for part in FOUND)
    assert f"Found <b>{MATCH['display_name']}</b>" in shown.text
    assert "nothing is saved yet" in shown.text
    assert "OpenStreetMap contributors" in shown.text  # the attribution the service asks for
    # The address stays in its box, marked as looked up, so saving the form does not ask again.
    assert f'name="address" value="{ADDRESS}"' in shown.text
    assert f'name="address_checked" value="{ADDRESS}"' in shown.text
    # One request: the address, and the map's centre to prefer a match near it.
    (asked,) = site.service.asked
    assert asked["q"] == [ADDRESS]
    lat, lon = site.app.state.settings.map_center
    assert asked["viewbox"] == [f"{lon - 0.5:.4f},{lat - 0.5:.4f},{lon + 0.5:.4f},{lat + 0.5:.4f}"]
    camera = site.camera("front-gate")
    assert camera is not None
    assert (camera.address, camera.lat, camera.lon) == ("", 29.9, -90.1)

    found = {"address": ADDRESS, "address_checked": ADDRESS, "lat": "29.952", "lon": "-90.0768"}
    saved = site.admin.post(CONFIG, data={**DETAILS, **found}, follow_redirects=False)
    assert saved.status_code == 303
    camera = site.camera("front-gate")
    assert camera is not None
    assert (camera.address, camera.lat, camera.lon) == (ADDRESS, 29.952, -90.0768)
    assert len(site.service.asked) == 1

    # The address a camera already has is not asked about again, whatever else changes:
    # an admin may move the pin by hand.
    moved = {**DETAILS, "address": ADDRESS, "lat": "29.9521", "lon": "-90.0769"}
    assert site.admin.post(CONFIG, data=moved, follow_redirects=False).status_code == 303
    camera = site.camera("front-gate")
    assert camera is not None
    assert (camera.lat, camera.lon) == (29.9521, -90.0769)
    assert len(site.service.asked) == 1
    # A new address is.
    site.service.answer = [{**MATCH, "lat": "29.9584", "lon": "-90.0644"}]
    again = site.admin.post(CONFIG, data={**moved, "address": "Jackson Square"})
    assert again.status_code == 200
    assert 'name="lat" value="29.9584"' in again.text
    assert [a["q"] for a in site.service.asked] == [[ADDRESS], ["Jackson Square"]]
    camera = site.camera("front-gate")
    assert camera is not None
    assert camera.address == ADDRESS


def test_a_new_camera_keeps_what_was_typed_while_its_address_is_looked_up(site: Site) -> None:
    typed = {k: v for k, v in FORM.items() if k not in ("lat", "lon")} | {"address": ADDRESS}
    shown = site.admin.post("/cameras/new", data=typed)
    assert shown.status_code == 200
    assert all(part in shown.text for part in FOUND)
    assert "nothing is saved yet" in shown.text
    assert 'name="name" value="Side alley"' in shown.text
    assert 'name="host" value="192.168.86.60"' in shown.text
    assert 'name="analytics_alpr" value="1" checked' in shown.text
    # Face recognition was left unticked on the form that was sent, and stays so.
    assert 'name="analytics_face" value="1" >' in shown.text
    assert site.camera("side-alley") is None

    made = site.admin.post(
        "/cameras/new",
        data={**typed, "address_checked": ADDRESS, "lat": "29.952", "lon": "-90.0768"},
        follow_redirects=False,
    )
    assert made.status_code == 303
    camera = site.camera("side-alley")
    assert camera is not None
    assert (camera.lat, camera.lon, camera.analytics_face) == (29.952, -90.0768, False)
    assert camera.address == ADDRESS
    assert len(site.service.asked) == 1

    # Its configuration form, every setting of a camera onboarded here, takes one too.
    site.service.answer = [{**MATCH, "lat": "29.9584", "lon": "-90.0644"}]
    again = site.admin.post(
        "/camera/side-alley/config", data={**typed, "address": "Jackson Square"}
    )
    assert again.status_code == 200
    assert 'name="lat" value="29.9584"' in again.text
    assert 'name="lon" value="-90.0644"' in again.text
    assert 'name="credentials_env" value="SIDE"' in again.text
    camera = site.camera("side-alley")
    assert camera is not None
    assert (camera.address, camera.lat, camera.lon) == (ADDRESS, 29.952, -90.0768)


def test_an_address_that_is_not_found_stays_in_the_box_and_saves_nothing(site: Site) -> None:
    site.service.answer = []
    missed = site.admin.post(CONFIG, data={**DETAILS, "location": "Moved", "address": ADDRESS})
    assert missed.status_code == 200
    assert "address: geocoder.example found no match" in missed.text
    assert f'name="address" value="{ADDRESS}"' in missed.text  # there to be corrected
    assert 'name="location" value="Moved"' in missed.text
    assert 'name="lat" value="29.9"' in missed.text
    assert "nothing is saved yet" not in missed.text

    site.service.error = urllib.error.URLError("no route")
    down = site.admin.post(CONFIG, data={**DETAILS, "location": "Moved", "address": ADDRESS})
    assert down.status_code == 200
    assert "geocoder.example could not be reached; type the latitude and longitude" in down.text
    camera = site.camera("front-gate")
    assert camera is not None
    assert (camera.location, camera.lat, camera.lon) == ("Eleonore at Camp", 29.9, -90.1)


def test_only_an_admin_has_an_address_looked_up(site: Site) -> None:
    made = site.admin.post(
        "/users/new",
        data={"username": "viewer", "password": "viewer-password-1", "role": "user"},
        follow_redirects=False,
    )
    assert made.status_code == 303
    with (
        TestClient(site.app, base_url="http://test", headers=SAME_ORIGIN) as viewer,
        TestClient(site.app, base_url="http://test", headers=SAME_ORIGIN) as visitor,
    ):
        login(viewer, "viewer", "viewer-password-1")
        for someone in (viewer, visitor):
            assert 'name="address"' not in someone.get(CONFIG).text
            for url in (CONFIG, "/cameras/new"):
                sent = someone.post(url, data={"address": ADDRESS}, follow_redirects=False)
                assert sent.status_code in (303, 403), url
    assert site.service.asked == []


def test_what_the_service_calls_a_place_is_shown_as_text(site: Site) -> None:
    site.service.answer = [{**MATCH, "display_name": "<script>alert(1)</script>", "licence": "<b>"}]
    shown = site.admin.post(CONFIG, data={**DETAILS, "address": ADDRESS})
    assert shown.status_code == 200
    assert "Found <b>&lt;script&gt;alert(1)&lt;/script&gt;</b>" in shown.text
    assert "<script>alert" not in shown.text
    assert "<small>&lt;b&gt;</small>" in shown.text
