"""Tests for search: partial, wildcard and close plate matches, names and tags."""

from __future__ import annotations

import uuid

import httpx

from tests.api.helpers import police_plate, seen
from tests.api.test_agent_api import CAMERAS, EVENT
from tests.api.test_faces import _person_event
from tests.api.test_plate_rules import _post
from tests.api.test_tags import _tag


def _matched(page: str, event_id: str) -> str:
    """The "matched on" reason on one result card."""
    card = page.split(f'id="{event_id}"')[1].split("</section>", maxsplit=1)[0]
    return card.split("matched on <b>")[1].split("</b>")[0]


def test_search_returns_a_timeline_of_every_kind_of_match(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    car = str(uuid.uuid7())
    reads = [{**EVENT["reads"][0], "seq": i, "text": t} for i, t in enumerate(("995GXB", "995GX3"))]  # type: ignore[index]
    body = {**EVENT, "event_id": car, "hotlist_hits": [], "reads": reads}
    assert client.post("/v1/agent/events", json=body, headers=agent_headers).status_code == 201
    other = _post(client, agent_headers, "ABC1234", "A8C1234")
    face = _person_event(client, agent_headers)
    named = client.post(
        f"/face/{face}/assign",
        data={"new_name": "Pat Courier", "back": "/"},
        follow_redirects=False,
    )
    assert named.status_code == 303
    assert _tag(client, "event", car, "night shift").status_code == 303

    def search(q: str) -> str:
        page = client.get("/search", params={"q": q})
        assert page.status_code == 200
        return page.text

    page = search("gxb")  # any part of the plate
    assert car in page
    assert other not in page
    assert _matched(page, car) == "plate"
    assert "1 sighting matching" in page
    assert 'class="day"' in page

    page = search("995 gx3")  # only a frame read says this; the best read is one off too
    assert _matched(page, car) == "a frame read"

    page = search("A8C1Z34")  # one character wrong
    assert other in page
    assert car not in page
    assert _matched(page, other) == "close plate"
    assert other not in search("A8CZZ34")  # two wrong is not close

    page = search("9*gx")  # wildcards
    assert car in page
    assert other not in page
    page = search("a?c1")
    assert other in page
    assert car not in page

    page = search("pat cour")  # a person's name
    assert face in page
    assert car not in page
    assert _matched(page, face) == "name"

    page = search("NIGHT")  # a tag, any case
    assert car in page
    assert _matched(page, car) == "tag"

    assert "Nothing matches" in search("zzz")
    assert "Nothing matches" in search("*?")


def test_a_visitor_searches_only_the_last_30_days(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    police_plate(client, "QRS4567")  # a visitor's search finds police sightings only
    recent = seen(client, agent_headers, 2, plate="QRS4567")
    old = seen(client, agent_headers, 45, plate="QRS4567")

    visitor = anon.get("/search", params={"q": "QRS4567"}).text
    assert recent in visitor
    assert old not in visitor
    assert "Only the last 30 days are searched" in visitor

    account = client.get("/search", params={"q": "QRS4567"}).text
    assert recent in account
    assert old in account
    assert "Only the last 30 days" not in account
