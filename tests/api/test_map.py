"""Tests for the map: where a plate, a person or the police were seen over a period."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import update

from api import localtime, mapview, users
from api.main import create_app
from api.models import Camera
from api.routes.ui import VISITOR_SEARCH_DAYS
from api.settings import Settings
from tests.api.conftest import SAME_ORIGIN
from tests.api.helpers import seen
from tests.api.test_agent_api import CAMERAS
from tests.api.test_police import STARTED, _police_event

BACK = {
    "id": "back-yard",
    "name": "Back yard",
    "location": {"description": "Camp at Eleonore", "lat": 29.91, "lon": -90.11},
    "adapter": "dahua",
    "retention_days": 7,
    "analytics_alpr": True,
}
# A camera nobody gave coordinates: it cannot be drawn.
ALLEY = {**BACK, "id": "alley", "name": "Alley", "location": {"description": "the alley"}}
# Two cameras a block apart, at coordinates as exact as real ones are. Both
# are nearest the same point of the visitors' grid.
SIDE = {
    **BACK,
    "id": "side-door",
    "name": "Side door",
    "location": {"description": "Royal at Dumaine", "lat": 29.96042, "lon": -90.06377},
}
NEXT = {
    **BACK,
    "id": "next-door",
    "name": "Next door",
    "location": {"description": "Royal at St Philip", "lat": 29.96113, "lon": -90.06289},
}
# Nothing a visitor is sent may hold any of these.
EXACT = ("29.96042", "90.06377", "29.96113", "90.06289", "Royal", "Eleonore", "Camp")


def _just_now() -> datetime:
    """A moment ago, for today's sighting: ``seen`` puts day 0 at noon, which is
    still to come in the morning, and the map's period ends now."""
    return datetime.now(tz=UTC) - timedelta(minutes=5)


def _cameras(client: httpx.Client, headers: dict[str, str]) -> None:
    body = {"cameras": [*CAMERAS, BACK, ALLEY]}
    assert client.post("/v1/agent/heartbeat", json=body, headers=headers).status_code == 200


def _map(client: httpx.Client, **params: str | int) -> dict[str, Any]:
    response = client.get("/map/sightings", params=params)
    assert response.status_code == 200, response.text
    found: dict[str, Any] = response.json()
    return found


def _places(found: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {f["id"]: f["properties"] for f in found["features"]}


def test_a_plate_is_shown_at_each_camera_that_saw_it(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    newest = seen(client, agent_headers, 0, at=_just_now(), plate="ABC1234")
    older = seen(client, agent_headers, 2, plate="ABC1234")
    back = seen(client, agent_headers, 3, plate="ABC1234", camera="back-yard")
    seen(client, agent_headers, 1, plate="ABC1234", camera="alley")
    other = seen(client, agent_headers, 1, plate="XYZ9876")

    found = _map(client, subject="plate", q="abc 1234", days=7)
    assert found["type"] == "FeatureCollection"
    assert found["total"] == 4
    places = _places(found)
    gate = places["front-gate"]
    assert found["features"][1]["geometry"] == {"type": "Point", "coordinates": [-90.1, 29.9]}
    assert gate["count"] == 2
    assert gate["location"] == "Eleonore at Camp"
    assert [s["id"] for s in gate["sightings"]] == [newest, older]  # newest first
    assert gate["sightings"][0]["label"] == "ABC1234"
    assert gate["first_seen"] < gate["last_seen"]
    assert [s["id"] for s in places["back-yard"]["sightings"]] == [back]
    # The camera without coordinates is counted, and named as left off the map.
    assert "alley" not in places
    assert found["unplaced"] == [{"camera": "alley", "name": "Alley", "count": 1}]

    # Part of a plate, and wildcards, as in the search box.
    assert _map(client, subject="plate", q="c12")["total"] == 4
    assert _map(client, subject="plate", q="X?Z*6")["total"] == 1
    # One character off is another car: not matched here, unlike the search box.
    assert _map(client, subject="plate", q="ABC1Z34")["total"] == 0
    assert _map(client, subject="plate", q="**")["total"] == 0
    # With no plate named, every plate; a camera that saw none is still drawn.
    everything = _map(client, subject="plate")
    assert everything["total"] == 5
    assert other in [s["id"] for s in _places(everything)["front-gate"]["sightings"]]
    nothing = _places(_map(client, subject="plate", q="XYZ9876"))["back-yard"]
    assert nothing["count"] == 0
    assert nothing["sightings"] == []
    assert nothing["first_seen"] == ""


def test_the_period_narrows_what_is_shown(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    seen(client, agent_headers, 0, at=_just_now(), plate="ABC1234")
    seen(client, agent_headers, 3, plate="ABC1234", camera="back-yard")
    seen(client, agent_headers, 20, plate="ABC1234")

    assert _map(client, subject="plate", days=1)["total"] == 1
    assert _map(client, subject="plate", days=7)["total"] == 2
    assert _map(client, subject="plate", days=30)["total"] == 3
    assert _map(client, subject="plate", days=12)["total"] == 2  # not a preset: the default

    # From and To are times in the display timezone, as the page's inputs write them.
    noon = datetime.now(tz=localtime.zone()).replace(hour=12, minute=0, second=0, microsecond=0)
    start = (noon - timedelta(days=3, hours=1)).strftime(mapview.INPUT_FORMAT)
    end = (noon - timedelta(days=2)).strftime(mapview.INPUT_FORMAT)
    found = _map(client, subject="plate", start=start, end=end, days=30)
    assert found["total"] == 1
    assert (found["start"], found["end"]) == (start, end)
    assert _places(found)["back-yard"]["count"] == 1
    # Up to, not including, the end.
    at_noon = (noon - timedelta(days=3)).strftime(mapview.INPUT_FORMAT)
    assert _map(client, subject="plate", start=start, end=at_noon)["total"] == 0

    backwards = client.get("/map/sightings", params={"start": end, "end": start})
    assert backwards.status_code == 400
    assert "ends before it starts" in backwards.json()["error"]
    assert client.get("/map/sightings", params={"start": "yesterday"}).status_code == 400
    assert client.get("/map/sightings", params={"identity": "nobody"}).status_code == 400
    too_long = client.get(
        "/map/sightings", params={"start": "2020-01-01T00:00", "end": "2026-01-01T00:00"}
    )
    assert too_long.status_code == 400
    assert "longer than 366 days" in too_long.json()["error"]


def test_exact_matches_only_that_plate_as_its_page_does(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    seen(client, agent_headers, 0, at=_just_now(), plate="XYZ12")
    seen(client, agent_headers, 1, plate="QXYZ123")
    # Without exact, any plate that contains it; the plate page's link asks for that plate only.
    assert _map(client, subject="plate", q="XYZ12")["total"] == 2
    found = _map(client, subject="plate", q="xyz 12", exact="true")
    assert found["total"] == 1
    assert found["exact"] is True
    assert _map(client, subject="plate", q="XYZ1", exact="true")["total"] == 0


def test_only_named_people_are_offered_unless_linked(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    first = seen(client, agent_headers, 1, face=True)
    second = seen(client, agent_headers, 2, face=True)
    for event, name in ((first, "Pat Courier"), (second, "Unnamed For Now")):
        made = client.post(
            f"/face/{event}/assign", data={"new_name": name, "back": "/"}, follow_redirects=False
        )
        assert made.status_code == 303
    page = client.get("/map").text
    unnamed = page.split(">Unnamed For Now</option>")[0].rsplit('value="', 1)[1].split('"')[0]
    renamed = client.post(
        f"/identity/{unnamed}",
        data={"first_name": "", "last_name": "", "nicknames": ""},
        follow_redirects=False,
    )
    assert renamed.status_code in (200, 303), renamed.text
    page = client.get("/map").text
    assert ">Pat Courier</option>" in page
    assert f'value="{unnamed}"' not in page  # nobody has named them
    # A link from the person's page still offers them.
    assert f'value="{unnamed}"' in client.get("/map", params={"identity": unnamed}).text
    assert client.get("/map", params={"identity": "nobody"}).status_code == 200


def test_faces_are_shown_for_everyone_or_for_one_person(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    pat = seen(client, agent_headers, 1, face=True)
    stranger = seen(client, agent_headers, 2, face=True, camera="back-yard")
    seen(client, agent_headers, 1, plate="ABC1234")
    named = client.post(
        f"/face/{pat}/assign", data={"new_name": "Pat Courier", "back": "/"}, follow_redirects=False
    )
    assert named.status_code == 303

    everyone = _map(client, subject="face")
    assert everyone["total"] == 2  # the car is not a face
    assert _places(everyone)["back-yard"]["sightings"][0]["id"] == stranger

    # The page offers the person by name; the map then shows only them.
    page = client.get("/map")
    assert page.status_code == 200
    option = page.text.split(">Pat Courier</option>")[0].rsplit('value="', 1)[1]
    identity = option.split('"')[0]
    only = _map(client, subject="face", identity=identity)
    assert only["total"] == 1
    assert _places(only)["front-gate"]["sightings"] == [
        {"id": pat, "at": _places(only)["front-gate"]["last_seen"], "label": "Pat Courier"}
    ]
    assert _places(only)["back-yard"]["count"] == 0
    assert _map(client, subject="face", q="courier")["total"] == 1

    # A hidden person is not on the map, and not offered.
    hidden = client.post(
        f"/identity/{identity}/hidden", data={"hidden": "1"}, follow_redirects=False
    )
    assert hidden.status_code == 303
    assert _map(client, subject="face", identity=identity)["total"] == 0
    assert _map(client, subject="face")["total"] == 1
    assert "Pat Courier</option>" not in client.get("/map").text


def test_police_are_shown_until_labeled_not_police(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    cruiser = _police_event(client, agent_headers, camera="back-yard")
    seen(client, agent_headers, 0, at=_just_now(), plate="ABC1234")
    when = datetime.fromisoformat(STARTED).astimezone(localtime.zone())
    span = {
        "start": (when - timedelta(hours=1)).strftime(mapview.INPUT_FORMAT),
        "end": (when + timedelta(hours=1)).strftime(mapview.INPUT_FORMAT),
    }

    found = _map(client, subject="police", **span)
    assert found["total"] == 1
    assert _places(found)["back-yard"]["sightings"] == [
        {"id": cruiser, "at": localtime.show(when), "label": "police vehicle"}
    ]
    assert _places(found)["front-gate"]["count"] == 0

    wrong = client.post(
        "/label", data={"event_id": cruiser, "verdict": "not_police"}, follow_redirects=False
    )
    assert wrong.status_code == 303
    assert _map(client, subject="police", **span)["total"] == 0


def test_a_hidden_plate_is_not_on_the_map(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    seen(client, agent_headers, 0, at=_just_now(), plate="ABC1234")
    assert _map(client, subject="plate", q="ABC1234")["total"] == 1
    ruled = client.post("/plate/ABC1234/rule", data={"kind": "ignore"}, follow_redirects=False)
    assert ruled.status_code == 303
    assert _map(client, subject="plate", q="ABC1234")["total"] == 0


def _block(client: httpx.Client, headers: dict[str, str]) -> None:
    """The two cameras a block apart and one without coordinates, each with a sighting or none."""
    body = {"cameras": [*CAMERAS, SIDE, NEXT, ALLEY]}
    assert client.post("/v1/agent/heartbeat", json=body, headers=headers).status_code == 200
    seen(client, headers, 0, at=_just_now(), plate="XYZ9876", camera="side-door")
    seen(client, headers, 1, plate="XYZ9876", camera="alley")
    # What a visitor's map shows: the police, at the same two cameras.
    _police_event(client, headers, camera="side-door", at=_just_now())
    _police_event(client, headers, camera="alley", at=_just_now() - timedelta(days=1))


def test_a_visitor_is_shown_each_camera_within_a_square_not_at_its_place(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _block(client, agent_headers)
    # Away from home the proxy marks every request view-only: a visitor, signed in or not.
    for headers in ({}, {users.VIEW_ONLY_HEADER: "1"}):
        page = anon.get("/map", headers=headers)
        assert page.status_code == 200
        response = anon.get("/map/sightings?subject=police", headers=headers)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        for secret in EXACT:
            assert secret not in response.text, secret
            assert secret not in page.text, secret
        found = response.json()
        assert found["total"] == 2
        assert found["grid"] == mapview.VISITOR_GRID
        places = {f["id"]: f for f in found["features"]}
        # Both cameras at the point of the grid nearest them, and so at one point.
        for camera in ("side-door", "next-door"):
            assert places[camera]["geometry"] == {"type": "Point", "coordinates": [-90.06, 29.96]}
            assert places[camera]["properties"]["location"] == ""
        assert places["side-door"]["properties"]["count"] == 1
        assert places["side-door"]["properties"]["name"] == "Side door"
        # A camera without coordinates is counted and named, as for an account.
        assert found["unplaced"] == [{"camera": "alley", "name": "Alley", "count": 1}]
    # The same answer whatever is asked: the point depends on the camera alone.
    for query in ("subject=face", "subject=police&days=30", "subject=plate&q=XYZ&days=1"):
        asked = anon.get(f"/map/sightings?{query}").json()
        assert {tuple(f["geometry"]["coordinates"]) for f in asked["features"]} == {
            (-90.06, 29.96),
            (-90.1, 29.9),
        }, query


def test_a_visitors_map_shows_the_police_and_no_plate_or_person(
    client: httpx.Client, viewer: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _block(client, agent_headers)
    seen(client, agent_headers, 0, at=_just_now(), face=True, camera="side-door")
    # Whatever a visitor asks for, a plate or a person by name, the answer is the police.
    for query in ("", "subject=plate", "subject=plate&q=XYZ9876&exact=1", "subject=face"):
        found = anon.get(f"/map/sightings?{query}").json()
        assert (found["subject"], found["total"]) == ("police", 2), query
        labels = {s["label"] for f in found["features"] for s in f["properties"]["sightings"]}
        assert labels == {"police vehicle"}, query
        assert "XYZ9876" not in str(found), query
    # Away from home an account is a visitor too.
    away = viewer.get("/map/sightings?subject=plate", headers={users.VIEW_ONLY_HEADER: "1"})
    assert away.json()["subject"] == "police"

    page = anon.get("/map").text
    assert 'data-subject="police" aria-pressed="true">' in page
    for off in ("plate", "face"):
        assert f'data-subject="{off}" aria-pressed="false" disabled' in page
    assert 'data-subjects="police"' in page
    assert page.count("<option") == 1  # "all faces": no person is offered to look up
    # An admin's page offers all three, plates first, and an admin is given what they ask for.
    admin = client.get("/map").text
    assert 'data-subjects="plate face police"' in admin
    assert "disabled" not in admin.split('id="map-subjects"')[1].split("</div>")[0]
    assert _map(client, subject="plate")["subject"] == "plate"
    assert _map(client, subject="face")["total"] == 1
    # Any other account maps the police only: where a plate or a person was is an admin's to ask.
    account = viewer.get("/map").text
    assert 'data-subjects="police"' in account
    assert account.count("<option") == 1
    for query in ("subject=plate&q=XYZ9876&exact=1", "subject=face"):
        found = viewer.get(f"/map/sightings?{query}").json()
        assert (found["subject"], found["total"]) == ("police", 2), query
        assert "XYZ9876" not in str(found), query


def test_a_default_place_is_not_drawn_on_a_visitors_map(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _block(client, agent_headers)
    # As migration 0029 leaves a camera it gave the default place.
    with app.state.sessions() as session, session.begin():
        session.execute(
            update(Camera).where(Camera.id == "side-door").values(place_is_default=True)
        )
    # A visitor is not shown the point, which is not where the camera is: the camera is
    # counted and named as one without coordinates.
    found = anon.get("/map/sightings?subject=police").json()
    assert "side-door" not in _places(found)
    assert {u["camera"] for u in found["unplaced"]} == {"side-door", "alley"}
    assert found["total"] == 2
    # An account is shown it at the point, marked as the default.
    places = _places(_map(client, subject="police"))
    assert places["side-door"]["default_place"] is True
    assert places["next-door"]["default_place"] is False
    page = client.get("/camera/side-door/config").text
    assert "not where the camera is" in page
    # A heartbeat with the same place keeps the mark; one with a new place is a real place.
    body = {"cameras": [*CAMERAS, SIDE, NEXT, ALLEY]}
    assert client.post("/v1/agent/heartbeat", json=body, headers=agent_headers).status_code == 200
    assert _places(_map(client, subject="police"))["side-door"]["default_place"] is True
    moved = {**SIDE, "location": {**SIDE["location"], "lat": 29.9605}}
    body = {"cameras": [*CAMERAS, moved, NEXT, ALLEY]}
    assert client.post("/v1/agent/heartbeat", json=body, headers=agent_headers).status_code == 200
    assert "side-door" in _places(anon.get("/map/sightings?subject=police").json())


def test_a_new_latitude_or_longitude_clears_a_default_place() -> None:
    camera = Camera(id="cam", lat=29.9511, lon=-90.0715)
    camera.place_is_default = True
    camera.lat, camera.lon = 29.9511, -90.0715
    assert camera.place_is_default is True
    camera.lon = -90.07
    assert camera.place_is_default is False


def test_an_account_is_shown_each_camera_where_it_is(
    client: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _block(client, agent_headers)
    # The view-only role included.
    for http in (client, viewer):
        found = _map(http, subject="plate")
        assert found["grid"] is None
        side = {f["id"]: f for f in found["features"]}["side-door"]
        assert side["geometry"] == {"type": "Point", "coordinates": [-90.06377, 29.96042]}
        assert side["properties"]["location"] == "Royal at Dumaine"
    # Away from home an account is a visitor, and is shown what one is.
    away = viewer.get("/map/sightings", headers={users.VIEW_ONLY_HEADER: "1"})
    assert away.json()["grid"] == mapview.VISITOR_GRID
    assert "29.96042" not in away.text


def test_visitors_are_linked_to_the_map(
    client: httpx.Client, viewer: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    seen(client, agent_headers, 0, at=_just_now(), plate="XYZ9876")
    link = 'href="/map?subject=plate&q=XYZ9876&exact=1&days=30"'
    for http in (anon, viewer, client):
        assert 'href="/map"' in http.get("/timeline").text
    # A plate's own map is an account's: a visitor's map shows the police only.
    for http in (viewer, client):
        assert link in http.get("/plate/XYZ9876").text
    assert "/map?subject=plate" not in anon.get("/plate/XYZ9876").text
    # Only an admin is told how to put a camera on the map; the script reads this.
    assert 'data-admin="1"' in client.get("/map").text
    for http in (anon, viewer):
        assert 'data-admin=""' in http.get("/map").text


def test_a_visitors_map_reaches_back_as_far_as_a_visitors_search(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    for days_ago in (0, 20, 45):
        _police_event(client, agent_headers, at=_just_now() - timedelta(days=days_ago))
    assert _map(client, subject="police", days=90)["total"] == 3
    # A longer preset, or an earlier From, is cut to the days a visitor may look back.
    now = datetime.now(tz=localtime.zone())
    typed = (now - timedelta(days=60)).strftime(mapview.INPUT_FORMAT)
    for params in ({"days": 90}, {"start": typed}):
        found = _map(anon, subject="police", **params)
        assert found["total"] == 2, params
        began = datetime.strptime(found["start"], mapview.INPUT_FORMAT).replace(
            tzinfo=localtime.zone()
        )
        assert abs(began - (now - timedelta(days=VISITOR_SEARCH_DAYS))) < timedelta(minutes=5)
    # A period that ended before those days has nothing a visitor may be shown.
    older = anon.get(
        "/map/sightings",
        params={"start": typed, "end": (now - timedelta(days=40)).strftime(mapview.INPUT_FORMAT)},
    )
    assert older.status_code == 400
    assert f"only the last {VISITOR_SEARCH_DAYS} days" in older.json()["error"]

    # The page offers a visitor no longer preset, and says why.
    page = anon.get("/map").text
    assert 'data-days="30"' in page
    assert 'data-days="90"' not in page
    assert f"Only the last {VISITOR_SEARCH_DAYS} days are shown" in page
    account = client.get("/map").text
    assert 'data-days="90"' in account
    assert "days are shown" not in account


def test_the_map_opens_on_the_configured_centre_with_or_without_cameras(
    settings: Settings, anon: httpx.Client
) -> None:
    # No camera at all: the page still names a place to open on (New Orleans).
    page = anon.get("/map").text
    assert 'data-lat="29.9511" data-lon="-90.0715"' in page
    assert anon.get("/map/sightings").json()["features"] == []
    application = create_app(replace(settings, map_center=(41.8781, -87.6298)))
    try:
        with TestClient(application, base_url="http://test", headers=SAME_ORIGIN) as elsewhere:
            assert 'data-lat="41.8781" data-lon="-87.6298"' in elsewhere.get("/map").text
    finally:
        application.state.engine.dispose()


def test_only_the_map_page_may_load_the_map_library(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    page = client.get("/map")
    policy = page.headers["content-security-policy"]
    assert "script-src 'self' https://cdnjs.cloudflare.com;" in policy
    assert "connect-src 'self' https://tiles.openfreemap.org;" in policy
    assert "worker-src blob:" in policy
    assert "frame-ancestors 'none'" in policy
    # Pinned by hash, and nothing the policy would block.
    assert page.text.count('integrity="sha384-') == 2
    assert "<script>" not in page.text
    assert 'data-style="https://tiles.openfreemap.org/styles/dark"' in page.text
    # Every other page keeps the site's own policy.
    for url in ("/timeline", "/map/sightings"):
        other = client.get(url).headers["content-security-policy"]
        assert "cdnjs" not in other, url
        assert "openfreemap" not in other, url
    assert client.get("/static/map.js").status_code == 200


def test_the_about_page_says_what_the_map_shows_and_loads(anon: httpx.Client) -> None:
    about = anon.get("/about").text
    assert "a square about a kilometre across" in about
    # The two hosts a visitor's browser asks when the map opens.
    assert "cdnjs.cloudflare.com" in about
    assert "background from tiles.openfreemap.org" in about
