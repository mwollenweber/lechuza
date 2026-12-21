"""Tests for the map: where a plate, a person or the police were seen over a period."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from api import localtime, mapview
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


def test_the_map_is_for_signed_in_accounts(
    client: httpx.Client, viewer: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _cameras(client, agent_headers)
    seen(client, agent_headers, 0, at=_just_now(), plate="XYZ9876")
    # A visitor is never told where a camera is, so gets neither the page nor its data.
    for url in ("/map", "/map/sightings?subject=plate"):
        refused = anon.get(url, follow_redirects=False)
        assert refused.status_code == 303, url
        assert refused.headers["location"].startswith("/login?next=/map")
        assert "29.9" not in refused.text
    assert 'href="/map"' not in anon.get("/timeline").text
    assert "on the map" not in anon.get("/plate/XYZ9876").text

    # The view-only role may look.
    assert viewer.get("/map").status_code == 200
    assert viewer.get("/map/sightings").json()["total"] == 1
    assert 'href="/map"' in viewer.get("/timeline").text
    link = 'href="/map?subject=plate&q=XYZ9876&exact=1&days=30"'
    assert link in viewer.get("/plate/XYZ9876").text
    assert viewer.get("/map/sightings").headers["cache-control"] == "no-store"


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
