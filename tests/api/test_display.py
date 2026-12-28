"""Tests for what the cards and pages print: local times, model lines, plate forms, previews."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import httpx

from api.storage import event_key
from tests.api.helpers import police_plate
from tests.api.test_agent_api import CAMERAS, EVENT

AT = datetime(2026, 11, 5, 14, 0, 0, tzinfo=UTC)
"""08:00 in New Orleans, the default display timezone."""


def _plate(client: httpx.Client, headers: dict[str, str], **overrides: object) -> str:
    body = {**EVENT, "event_id": str(uuid.uuid7()), "hotlist_hits": [], **overrides}
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return str(body["event_id"])


def _face(client: httpx.Client, headers: dict[str, str], **overrides: object) -> str:
    event_id = str(uuid.uuid7())
    body = {
        **EVENT,
        "event_id": event_id,
        "kind": "person",
        "plate": None,
        "reads": [],
        "hotlist_hits": [],
        "model_versions": {"face_detector": "buffalo_l/scrfd_10g (det_10g.onnx)"},
        "thresholds": {"min_score": 0.5, "min_size": 40.0},
        "face": {"box": {"x1": 1, "y1": 1, "x2": 90, "y2": 90}, "score": 0.9, "size": 90},
        "keys": {n: event_key("front-gate", AT, event_id, n) for n in ("face.jpg", "frame.jpg")},
        **overrides,
    }
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return event_id


def _card(page: str, event_id: str) -> str:
    return page.split(f'id="{event_id}"', 1)[1].split("</section>", 1)[0]


def test_times_are_shown_in_the_cameras_timezone(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    police_plate(client)  # a visitor is shown police sightings only
    event_id = _plate(client, agent_headers)
    # The frame is stamped 08:00 by the camera; the card says the same, and in which zone.
    local = "2026-11-05 08:00:00 CST"
    for page in (
        anon.get("/timeline").text,
        anon.get(f"/event/{event_id}").text,
        anon.get("/plate/995GX8").text,
        client.get("/").text,
        client.get("/camera/front-gate/plates").text,
    ):
        assert local in page
        assert "14:00:00" not in page


def test_the_identities_page_shows_local_time(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _face(client, agent_headers)
    page = client.get("/identities").text
    assert "2026-11-05 08:00:00 CST" in page
    assert "14:00:00" not in page


def test_search_groups_sightings_by_local_day(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # 23:40 and 00:20 UTC are 17:40 and 18:20 on one New Orleans evening.
    for at in (datetime(2026, 11, 5, 23, 40, tzinfo=UTC), datetime(2026, 11, 6, 0, 20, tzinfo=UTC)):
        _plate(
            client,
            agent_headers,
            started_at=at.isoformat(),
            ended_at=(at + timedelta(seconds=3)).isoformat(),
        )
    # Signed in: a visitor's search reaches back only 30 days, and these dates are fixed.
    page = client.get("/search", params={"q": "995GXB"}).text
    assert page.count('<h3 class="day">') == 1
    assert '<h3 class="day">Thursday 2026-11-05</h3>' in page


def test_a_face_card_names_face_models_and_never_prints_none(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    face = _face(client, agent_headers)
    bare = _face(client, agent_headers, model_versions={}, thresholds={})
    plate = _plate(client, agent_headers)
    # An admin's timeline: plain faces and plates are shown to nobody else.
    page = client.get("/timeline").text

    card = _card(page, face)
    assert "buffalo_l/scrfd_10g (det_10g.onnx) · score ≥ 0.5, face ≥ 40.0 px" in card
    assert "None" not in card
    assert "ocr ≥" not in card
    # An event that recorded no models or limits prints no line for them.
    assert "None" not in _card(page, bare)
    assert "≥" not in _card(page, bare)
    # A plate card keeps its line; EVENT records no detection limit, so none is shown.
    assert "d + o · ocr ≥ 0.5" in _card(page, plate)
    assert "None" not in _card(page, plate)

    # The sighting's own page leaves out what was not recorded, too.
    bare_page = client.get(f"/event/{bare}").text
    assert "None" not in bare_page
    assert "thresholds" not in bare_page
    assert "buffalo_l/scrfd_10g (det_10g.onnx) · thresholds" in client.get(f"/event/{face}").text


def test_a_plate_is_named_as_read_and_the_folded_form_is_explained(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    for tagged in ("995GX8", "ZFP462", "ZFP467"):
        police_plate(client, tagged)  # a visitor is shown police plates only
    folded = _plate(client, agent_headers)  # read 995GXB, filed as 995GX8
    same = _plate(
        client, agent_headers, plate={**EVENT["plate"], "text": "ZFP462", "normalized": "ZFP462"}
    )
    page = anon.get("/timeline").text
    assert "filed as 995GX8" in _card(page, folded)
    assert "B and 8 look alike" in _card(page, folded)
    assert "normalized" not in page
    assert "filed as" not in _card(page, same)  # nothing to explain when the two agree

    plate_page = anon.get("/plate/995GX8").text
    assert "<title>Plate 995GXB · lechuza</title>" in plate_page
    assert "filed as 995GX8" in plate_page
    assert "<title>Plate ZFP462 · lechuza</title>" in anon.get("/plate/ZFP462").text
    assert "filed as" not in anon.get("/plate/ZFP462").text
    assert "filed as 995GX8" in anon.get(f"/event/{folded}").text
    assert "filed as" not in anon.get(f"/event/{same}").text

    # A dash dropped from the read is not a look-alike traded for another.
    dashed = _plate(
        client, agent_headers, plate={**EVENT["plate"], "text": "ZFP-467", "normalized": "ZFP467"}
    )
    assert "filed as" not in _card(anon.get("/timeline").text, dashed)
    assert "filed as" not in anon.get("/plate/ZFP467").text
    assert "filed as" not in anon.get(f"/event/{dashed}").text


def test_pages_describe_themselves_to_search_engines_and_link_previews(
    anon: httpx.Client,
) -> None:
    for path, title in (("/timeline", "Timeline"), ("/stats", "Stats"), ("/login", "Sign in")):
        page = anon.get(path).text
        assert '<meta name="description" content="A public log of where cameras' in page
        assert f'<meta property="og:title" content="{title} · lechuza">' in page
        assert '<meta property="og:description" content="A public log of where cameras' in page
        assert '<meta name="twitter:card" content="summary">' in page
