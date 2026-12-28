"""Tests for police vehicle events: ingest, the police timeline view, tags, search and labels."""

from __future__ import annotations

import html
import threading
import uuid
from datetime import datetime, timedelta

import boto3
import httpx
import pytest
from fastapi import FastAPI

from api import police as police_rules
from api import queries, tags
from api.models import Event, PlateRead
from api.storage import event_key
from tests.api.conftest import BUCKET
from tests.api.test_agent_api import CAMERAS, EVENT
from tests.api.test_plate_rules import _post

STARTED = "2026-12-04T15:00:00+00:00"
POLICE = {
    "score": 0.93,
    "reason": "markings",
    "markings": ["NOPD"],
    "reads": [
        {"text": "NOPD", "confidence": 0.93},
        {"text": "N<O>PD 1234", "confidence": 0.71},  # angle brackets never reach a page
    ],
    "lights": {"blue_peak": 0.012, "red_peak": 0.0, "samples": 6, "lit": True, "flashing": True},
    "vehicle": {
        "label": "car",
        "confidence": 0.88,
        "box": {"x1": 400, "y1": 500, "x2": 1100, "y2": 800},
    },
}


def _police_event(
    client: httpx.Client,
    headers: dict[str, str],
    police: dict[str, object] | None = None,
    camera: str = "front-gate",
    more: tuple[str, ...] = (),
    at: datetime | None = None,
) -> str:
    """Post a vehicle sighting carrying a police verdict and the vehicle crop; returns its id.

    It is at ``STARTED`` unless ``at`` gives the moment.
    """
    event_id = str(uuid.uuid7())
    started = at or datetime.fromisoformat(STARTED)
    body = {
        "event_id": event_id,
        "camera_id": camera,
        "kind": "vehicle",
        "motion": "passing",
        "track_id": 7,
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(seconds=4)).isoformat(),
        "stream": "main",
        "frame_seq": 88,
        "hits": 6,
        "plate": None,
        "reads": [],
        "police": police or POLICE,
        "model_versions": {
            "text_reader": "PP-OCRv6-small",
            "object_detector": "rf-detr-nano-384-coco",
        },
        "thresholds": {"min_text_confidence": 0.5, "min_vehicle_px": 120.0},
        "hotlist_hits": [],
        "keys": {
            name: event_key(camera, started, event_id, name)
            for name in ("vehicle.jpg", "frame.jpg", "annotated.jpg", *more)
        },
    }
    response = client.post("/v1/agent/events", json=body, headers=headers)
    assert response.status_code == 201, response.text
    assert response.json()["created"] is True
    assert client.post("/v1/agent/events", json=body, headers=headers).json()["created"] is False
    return event_id


def test_police_event_is_stored_tagged_and_shown(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    cameras = [{**CAMERAS[0], "analytics_police": True}]
    client.post("/v1/agent/heartbeat", json={"cameras": cameras}, headers=agent_headers)
    police = _police_event(client, agent_headers)
    plate = _post(client, agent_headers, "995GXB", "995GX8")

    view = client.get("/timeline?show=all&kind=police").text
    assert "police vehicle" in view
    assert "NOPD" in view
    assert "flashing blue" in view
    assert 'href="/tag/police"' in view
    assert 'href="/tag/nopd"' in view
    assert "N&lt;O&gt;PD" not in view
    assert "NOPD 1234" in view  # the odd characters were dropped, the line kept
    assert f'id="{police}"' in view
    assert f'id="{plate}"' not in view  # a plain plate sighting is not a police one
    assert "Not police" in view  # the admin's verdict buttons
    assert "Not a plate" not in view.split(f'id="{police}"')[1].split("</section>")[0]
    everything = client.get("/timeline?show=all").text
    assert f'id="{police}"' in everything
    assert f'id="{plate}"' in everything
    vehicles = client.get("/timeline?show=all&kind=vehicle").text
    assert f'id="{police}"' in vehicles
    assert "text ≥ 0.5" in vehicles

    # Visitors see the sighting and its evidence, without the forms.
    public = anon.get("/timeline?show=all&kind=police").text
    assert "police vehicle" in public
    assert 'action="/label"' not in public

    # Found by its tags, like anything else tagged.
    for query in ("nopd", "police", "NOPD"):
        page = client.get("/search", params={"q": query}).text
        assert f'id="{police}"' in page, query
        assert "matched on <b>tag</b>" in page
    tagged = client.get("/tag/nopd").text
    assert f"/event/{police}" in tagged
    # And by what was judged police: a vehicle, not a person.
    assert f"/event/{police}" in client.get("/tag/vehicle").text
    assert f"/event/{police}" not in client.get("/tag/human").text

    detail = client.get(f"/event/{police}").text
    assert "Police vehicle sighting" in detail
    assert "2 lines read on the vehicle" in detail
    assert "Not police" in detail
    assert "PP-OCRv6-small" in detail
    assert "Not a plate" not in detail
    assert "Plate sighting" not in detail
    assert "Plate sighting" in client.get(f"/event/{plate}").text

    # The crop is served under the usual name, from the vehicle.jpg key.
    img = client.get(f"/img/{police}/plate.jpg", follow_redirects=False)
    assert img.status_code == 302
    assert f"/{police}/vehicle.jpg" in img.headers["location"]

    # Cameras list and configuration name the analytics.
    assert ">police</span>" in client.get("/cameras").text
    assert "police vehicles" in client.get("/camera/front-gate/config").text


def test_not_police_verdict_and_lights_only_event(
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    lights = {
        **POLICE,
        "score": 0.7,
        "reason": "lights",
        "markings": [],
        "reads": [],
        "vehicle": {"label": "truck", "confidence": 0.8, "box": {}},
    }
    event = _police_event(client, agent_headers, lights)
    view = client.get("/timeline?show=all&kind=police").text
    assert "lights only" in view
    assert "truck" in view
    assert 'href="/tag/police"' in view
    assert 'href="/tag/nopd"' not in view
    # A police sighting takes police verdicts only, so it never counts as a plate read.
    plate_verdict = client.post(
        "/label",
        data={"event_id": event, "verdict": "wrong", "back": f"/event/{event}"},
        follow_redirects=False,
    )
    assert plate_verdict.status_code == 400
    labeled = client.post(
        "/label",
        data={"event_id": event, "verdict": "not_police", "back": f"/event/{event}"},
        follow_redirects=False,
    )
    assert labeled.status_code == 303
    detail = client.get(f"/event/{event}").text
    assert ">not police</span>" in detail
    assert ">wrong</span>" not in detail  # the verdict's own wording, not the plate reader's
    # Labeled a false positive, it is no police sighting: a visitor's link to it is a 404.
    assert anon.get(f"/event/{event}").status_code == 404

    def no_faces(*_args: object, **_kwargs: object) -> list[object]:
        raise AssertionError("the police timeline has no face cards to pick for")

    # The admin's police view has no face cards, so it loads nothing for their pickers.
    monkeypatch.setattr(queries, "unknown_faces", no_faces)
    monkeypatch.setattr(queries, "identities", no_faces)
    assert client.get("/timeline?show=all&kind=police").status_code == 200
    header = client.get("/timeline?show=all&kind=police").text
    # The header counts the police verdict: one false positive, so the detector scores 0%.
    assert "labeled <b>1</b>" in header
    assert "not police <b>1</b>" in header
    assert "accuracy <b>0%" in header
    assert client.get("/timeline?show=unlabeled&kind=police").text.count('class="card event') == 0


def test_a_not_police_sighting_leaves_everyone_elses_timeline(
    client: httpx.Client,
    anon: httpx.Client,
    viewer: httpx.Client,
    agent_headers: dict[str, str],
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event = _police_event(client, agent_headers)
    # Until it is labeled, everyone sees it.
    for other in (anon, viewer):
        assert f'id="{event}"' in other.get("/timeline?kind=police").text
        assert f'id="{event}"' in other.get("/camera/front-gate").text
    assert f"/event/{event}" in viewer.get("/").text
    client.post("/label", data={"event_id": event, "verdict": "not_police"}, follow_redirects=False)
    # A false positive leaves every timeline view of everyone but an admin.
    for other in (anon, viewer):
        for url in (
            "/timeline",
            "/timeline?kind=police",
            "/timeline?kind=vehicle",
            "/timeline?show=unlabeled",
            "/camera/front-gate",
            "/camera/front-gate?kind=police",
        ):
            assert f'id="{event}"' not in other.get(url).text, url
    assert f'id="{event}"' not in viewer.get("/timeline?show=hidden").text
    # Nor is it among a view-only account's latest events on the home page.
    assert f"/event/{event}" not in viewer.get("/").text
    assert f"/event/{event}" in client.get("/").text
    for url in ("/timeline", "/timeline?kind=police", "/camera/front-gate"):
        assert f'id="{event}"' in client.get(url).text, url
    assert ">not police</span>" in client.get("/timeline?kind=police").text
    # Labeled a police vehicle after all, it is back for everyone.
    client.post("/label", data={"event_id": event, "verdict": "police"}, follow_redirects=False)
    assert f'id="{event}"' in anon.get("/timeline?kind=police").text
    client.post("/label", data={"event_id": event, "verdict": "not_police"}, follow_redirects=False)
    assert f'id="{event}"' not in anon.get("/timeline?kind=police").text
    # Nor does its own page open from a link: only the police are shown to a visitor.
    assert anon.get(f"/event/{event}").status_code == 404
    assert ">not police</span>" in client.get(f"/event/{event}").text


def test_a_long_line_of_lettering_is_cut_not_refused(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    long_line = "NOPD " + "8" * 100
    event = _police_event(
        client,
        agent_headers,
        {**POLICE, "reads": [{"text": long_line, "confidence": 0.9}]},
    )
    detail = client.get(f"/event/{event}").text
    assert f"<td>{long_line[:64]}</td>" in detail
    assert long_line[:65] not in detail


def test_a_plate_tagged_police_makes_its_sightings_police(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    earlier = _post(client, agent_headers, "NOLA 77", "N0LA77")
    other = _post(client, agent_headers, "ABC 123", "A8C123")
    assert f'id="{earlier}"' not in client.get("/timeline?kind=police").text

    def tag(names: str) -> None:
        added = client.post(
            "/tags/add",
            data={"kind": "plate", "target": "NOLA 77", "names": names, "back": "/plate/N0LA77"},
            follow_redirects=False,
        )
        assert added.status_code == 303

    # Any other tag on the plate changes nothing.
    tag("neighbour")
    assert f'id="{earlier}"' not in client.get("/timeline?kind=police").text

    # Tagged police: the sightings already stored become police vehicle sightings.
    tag("police")
    view = client.get("/timeline?kind=police").text
    assert f'id="{earlier}"' in view
    assert f'id="{other}"' not in view
    assert "plate tagged police" in view
    assert ">flashing blue</span>" not in view
    assert f'id="{earlier}"' in anon.get("/timeline?kind=police").text
    detail = client.get(f"/event/{earlier}").text
    assert "the plate is tagged police" in detail  # the badge's title says why
    assert 'href="/tag/police"' in detail
    # It is still a plate read: it takes the plate verdicts, not the police ones.
    assert "Not a plate" in detail
    assert "Not police" not in detail
    refused = client.post("/label", data={"event_id": earlier, "verdict": "not_police"})
    assert refused.status_code == 400

    # And so does every later sighting of the plate, as it arrives.
    later = _post(client, agent_headers, "NOLA 77", "N0LA77")
    view = client.get("/timeline?kind=police").text
    assert f'id="{later}"' in view
    assert f"/event/{later}" in client.get("/tag/police").text
    # Tagging it again adds nothing twice.
    tag("police")
    assert client.get(f"/event/{later}").text.count('href="/tag/police"') == 1

    # A sighting the edge judged police keeps the edge's verdict.
    lettered = _police_event(client, agent_headers)
    assert "lettering" in client.get(f"/event/{lettered}").text

    # Untagged, the plate's sightings are plain plate reads again; the edge's verdict stays.
    plate_page = client.get("/plate/N0LA77").text
    chip = plate_page.split('href="/tag/police"')[1]
    tag_id = chip.split("/tags/")[1].split("/remove")[0]
    assert client.post(f"/tags/{tag_id}/remove", follow_redirects=False).status_code == 303
    view = client.get("/timeline?kind=police").text
    assert f'id="{earlier}"' not in view
    assert f'id="{later}"' not in view
    assert f'id="{lettered}"' in view
    assert 'href="/tag/police"' not in client.get(f"/event/{later}").text
    assert f'id="{later}"' in client.get("/timeline?kind=vehicle").text
    after = _post(client, agent_headers, "NOLA 77", "N0LA77")
    assert f'id="{after}"' not in client.get("/timeline?kind=police").text


def test_look_alike_event_from_an_older_edge_shows_its_appearance_evidence(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    # Edges since 2026-12-07 never send this reason; an older one's events still show.
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    looks = {
        **POLICE,
        "score": 0.5,
        "reason": "appearance",
        "markings": [],
        "reads": [],
        "lights": {
            "blue_peak": 0.0,
            "red_peak": 0.0,
            "samples": 5,
            "lit": False,
            "flashing": False,
        },
        "appearance": {"score": 0.96, "peak": 0.97, "samples": 5, "matched": True},
        "vehicle": {"label": "truck", "confidence": 0.8, "box": {}},
    }
    event = _police_event(client, agent_headers, looks)
    view = client.get("/timeline?show=all&kind=police").text
    assert "police look-alike" in view
    assert "looks only" in view
    assert "looks police 0.96" in view
    assert 'href="/tag/police"' in view
    detail = client.get(f"/event/{event}").text
    assert "appearance encoder" in detail  # the badge's title says which signal decided

    # Lettering with the looks recorded as evidence shows both.
    lettered = _police_event(
        client,
        agent_headers,
        {**POLICE, "appearance": {"score": 0.93, "peak": 0.99, "samples": 3, "matched": True}},
    )
    page = client.get(f"/event/{lettered}").text
    assert "lettering" in page
    assert "looks police 0.93" in page
    assert ">look-alike</span>" in page

    # Verdicts made without the signal carry no appearance block.
    plain = _police_event(client, agent_headers)
    assert "looks police" not in client.get(f"/event/{plain}").text


def test_police_body_is_validated(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = str(uuid.uuid7())
    body = {**EVENT, "event_id": event_id, "plate": None, "reads": [], "hotlist_hits": []}
    bad_reason = client.post(
        "/v1/agent/events",
        json={**body, "police": {**POLICE, "reason": "hunch"}},
        headers=agent_headers,
    )
    assert bad_reason.status_code == 422
    bad_looks = client.post(
        "/v1/agent/events",
        json={**body, "police": {**POLICE, "appearance": {"score": 1.5}}},
        headers=agent_headers,
    )
    assert bad_looks.status_code == 422
    bad_key = client.post(
        "/v1/agent/events",
        json={**body, "police": POLICE, "keys": {"vehicle.jpg": "crops/elsewhere/vehicle.jpg"}},
        headers=agent_headers,
    )
    assert bad_key.status_code == 422
    # A person event never carries a police verdict.
    person = client.post(
        "/v1/agent/events",
        json={
            **body,
            "kind": "person",
            "police": POLICE,
            "face": {"box": {"x1": 1, "y1": 1, "x2": 90, "y2": 90}, "score": 0.9, "size": 90},
        },
        headers=agent_headers,
    )
    assert person.status_code == 201
    assert f'id="{event_id}"' not in client.get("/timeline?show=all&kind=police").text


def test_long_lettering_and_extra_lines_are_trimmed_not_refused(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    """A refused event is retried by the edge forever, so overlong evidence is cut instead."""
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    crowded = {
        **POLICE,
        "markings": [f"W{i}" for i in range(20)],
        "reads": [{"text": f"LINE{i:02d} " + "X" * 100, "confidence": 0.6} for i in range(50)],
    }
    event = _police_event(client, agent_headers, crowded)
    detail = client.get(f"/event/{event}").text
    assert "40 lines read on the vehicle" in detail
    assert "LINE00 " + "X" * 57 + "<" in detail  # 64 characters, then the end of the cell
    assert "LINE40" not in detail
    assert f"/event/{event}" in client.get("/tag/w15").text
    assert f"/event/{event}" not in client.get("/tag/w16").text


def test_police_verdicts_are_refused_on_a_plate_sighting(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = str(uuid.uuid7())
    body = {**EVENT, "event_id": event_id}
    assert client.post("/v1/agent/events", json=body, headers=agent_headers).status_code == 201
    refused = client.post(
        "/label", data={"event_id": event_id, "verdict": "police"}, follow_redirects=False
    )
    assert refused.status_code == 400
    plate = client.post(
        "/label", data={"event_id": event_id, "verdict": "correct"}, follow_redirects=False
    )
    assert plate.status_code == 303


def test_police_tags_are_named_like_tags_typed_in_the_ui(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event = _police_event(client, agent_headers, {**POLICE, "markings": ["Sheriff  Office"]})
    detail = client.get(f"/event/{event}").text
    assert 'href="/tag/sheriff%20office"' in detail
    assert f'href="/event/{event}"' in client.get("/tag/sheriff office").text


def _tag_plate(client: httpx.Client, plate: str, names: str) -> None:
    added = client.post(
        "/tags/add",
        data={"kind": "plate", "target": plate, "names": names, "back": "/tags"},
        follow_redirects=False,
    )
    assert added.status_code == 303, added.text


def _untag_plate(client: httpx.Client, normalized: str, name: str) -> None:
    chip = client.get(f"/plate/{normalized}").text.split(f'href="/tag/{name}"')[1]
    tag_id = chip.split("/tags/")[1].split("/remove")[0]
    assert client.post(f"/tags/{tag_id}/remove", follow_redirects=False).status_code == 303


def test_untagging_a_plate_keeps_a_police_tag_an_admin_put_on_the_picture(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    by_hand = _post(client, agent_headers, "NOLA 77", "N0LA77")
    plain = _post(client, agent_headers, "NOLA 77", "N0LA77")
    added = client.post(
        "/tags/add",
        data={"kind": "event", "target": by_hand, "names": "police", "back": "/tags"},
        follow_redirects=False,
    )
    assert added.status_code == 303
    _tag_plate(client, "NOLA 77", "police")
    view = client.get("/timeline?kind=police").text
    assert f'id="{by_hand}"' in view
    assert f'id="{plain}"' in view
    assert 'href="/tag/vehicle"' in client.get(f"/event/{plain}").text

    _untag_plate(client, "N0LA77", "police")
    view = client.get("/timeline?kind=police").text
    assert f'id="{by_hand}"' not in view
    assert f'id="{plain}"' not in view
    # The tag the verdict put on goes with it; the one an admin put on stays.
    assert 'href="/tag/police"' not in client.get(f"/event/{plain}").text
    assert 'href="/tag/vehicle"' not in client.get(f"/event/{plain}").text
    assert 'href="/tag/police"' in client.get(f"/event/{by_hand}").text
    assert f'href="/event/{by_hand}"' in client.get("/tag/police").text


def test_the_police_view_accuracy_measures_the_detector(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    right = _police_event(client, agent_headers)
    false_positive = _police_event(client, agent_headers)
    tagged = _post(client, agent_headers, "NOLA 77", "N0LA77")
    _tag_plate(client, "NOLA 77", "police")
    assert "accuracy <b>n/a" in client.get("/timeline?kind=police").text

    for event, verdict in ((right, "police"), (false_positive, "not_police"), (tagged, "correct")):
        labeled = client.post(
            "/label", data={"event_id": event, "verdict": verdict}, follow_redirects=False
        )
        assert labeled.status_code == 303, labeled.text
    # Police and Not police count; the tagged plate's read verdict does not.
    view = client.get("/timeline?kind=police").text
    assert "accuracy <b>50%" in view
    assert "police <b>1</b>" in view
    assert "not police <b>1</b>" in view
    assert "labeled <b>2</b>" in view
    # Everywhere else the header is the plate reader's, as before.
    assert "accuracy <b>100%" in client.get("/timeline").text
    assert "correct <b>1</b>" in client.get("/timeline").text


def test_a_sighting_stored_while_its_plate_is_tagged_still_becomes_police(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    sessions = app.state.sessions
    finished = threading.Event()
    failures: list[BaseException] = []

    def tag_the_plate() -> None:
        try:
            with sessions() as session:
                tags.add_tags(session, "plate", "NOLA 77", "police")
                session.commit()
        except BaseException as exc:  # pylint: disable=broad-exception-caught
            failures.append(exc)
        finally:
            finished.set()

    event_id = uuid.uuid7()
    started = datetime.fromisoformat(STARTED)
    # A sighting arrives: the plate is not tagged yet, and its transaction is still open.
    arriving = sessions()
    try:
        assert not police_rules.plate_is_police(arriving, "N0LA77")
        tagger = threading.Thread(target=tag_the_plate)
        tagger.start()
        # Tagging waits for the sighting rather than passing it by unseen.
        assert not finished.wait(0.5)
        arriving.add(
            Event(
                id=event_id,
                camera_id="front-gate",
                kind="vehicle",
                started_at=started,
                ended_at=started + timedelta(seconds=4),
                model_versions={},
                thresholds={},
                expires_at=started + timedelta(days=30),
                plate=PlateRead(
                    text="NOLA77", normalized="N0LA77", confidence=0.9, per_char_conf=[], reads=[]
                ),
            )
        )
        arriving.commit()
    finally:
        arriving.close()
    tagger.join(timeout=10)
    assert finished.is_set()
    assert not failures
    view = client.get("/timeline?kind=police").text
    assert f'id="{event_id}"' in view
    assert "plate tagged police" in view


PICTURES = ("vehicle.jpg", "frame.jpg", "annotated.jpg", "vehicle-2.jpg", "vehicle-3.jpg")


def test_the_edge_is_given_somewhere_to_put_a_vehicles_other_pictures(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    asked = {
        "camera_id": "front-gate",
        "event_id": str(uuid.uuid7()),
        "started_at": STARTED,
        "files": list(PICTURES),
    }
    upload = client.post("/v1/agent/uploads", json=asked, headers=agent_headers)
    assert upload.status_code == 200, upload.text
    assert set(upload.json()["urls"]) == set(PICTURES)


def _in_bucket(event_id: str) -> None:
    """Put a stand-in for each of the event's pictures in the bucket."""
    started = datetime.fromisoformat(STARTED)
    for name in PICTURES:
        key = event_key("front-gate", started, event_id, name)
        boto3.client("s3").put_object(Bucket=BUCKET, Key=key, Body=b"\xff\xd8" + name.encode())


def test_a_police_vehicles_other_pictures_are_shown_on_its_page(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    one = _police_event(client, agent_headers)
    three = _police_event(client, agent_headers, more=PICTURES[3:])
    # The detail view offers every picture, the best first; a sighting with one has no strip.
    for reader in (client, anon):
        detail = reader.get(f"/event/{three}").text
        assert "3 pictures of this pass" in detail
        shown = [f"/img/{three}/{n}" for n in ("plate.jpg", "vehicle-2.jpg", "vehicle-3.jpg")]
        places = [detail.index(f'href="{url}" target="_blank" data-shows="crop"') for url in shown]
        assert places == sorted(places)
        assert "vehicle-4.jpg" not in detail
        assert "pictures of this pass" not in reader.get(f"/event/{one}").text
    # A visitor's images count against the day's allowance: the strip loads none of
    # them until clicked. An account's come from the bucket and are shown inline.
    assert f'<img src="/img/{three}/vehicle-2.jpg"' in client.get(f"/event/{three}").text
    assert f'<img src="/img/{three}/vehicle-2.jpg"' not in anon.get(f"/event/{three}").text


def test_a_police_vehicles_other_pictures_are_served_and_deleted_with_it(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    one = _police_event(client, agent_headers)
    three = _police_event(client, agent_headers, more=PICTURES[3:])
    _in_bucket(three)

    # A visitor is sent the bytes, an account a presigned URL, as for the other images.
    seen = anon.get(f"/img/{three}/vehicle-2.jpg", follow_redirects=False)
    assert seen.status_code == 200
    assert seen.content == b"\xff\xd8vehicle-2.jpg"
    account = client.get(f"/img/{three}/vehicle-3.jpg", follow_redirects=False)
    assert account.status_code == 302
    assert "vehicle-3.jpg" in account.headers["location"]
    for reader in (client, anon):
        assert reader.get(f"/img/{three}/vehicle-4.jpg", follow_redirects=False).status_code == 404
        assert reader.get(f"/img/{one}/vehicle-2.jpg", follow_redirects=False).status_code == 404
        assert reader.get(f"/img/{three}/vehicle-5.jpg", follow_redirects=False).status_code == 404

    # Deleting the sighting removes every picture of it from the bucket.
    prefix = f"crops/front-gate/2026/12/04/{three}/"
    bucket = boto3.client("s3")
    assert bucket.list_objects_v2(Bucket=BUCKET, Prefix=prefix)["KeyCount"] == len(PICTURES)
    assert client.post(f"/event/{three}/delete", follow_redirects=False).status_code == 303
    assert bucket.list_objects_v2(Bucket=BUCKET, Prefix=prefix).get("KeyCount", 0) == 0


def test_an_extra_picture_must_be_under_the_events_own_key(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    other = _police_event(client, agent_headers, more=("vehicle-2.jpg",))
    started = datetime.fromisoformat(STARTED)
    event_id = str(uuid.uuid7())
    body = {
        "event_id": event_id,
        "camera_id": "front-gate",
        "kind": "vehicle",
        "started_at": STARTED,
        "ended_at": STARTED,
        "police": POLICE,
        "keys": {
            "vehicle.jpg": event_key("front-gate", started, event_id, "vehicle.jpg"),
            "vehicle-2.jpg": event_key("front-gate", started, other, "vehicle-2.jpg"),
        },
    }
    assert client.post("/v1/agent/events", json=body, headers=agent_headers).status_code == 422


LEGENDS = {
    "state_police": "STATE POLICE",
    "public": "PUBLIC",
    "fop": "FRATERNAL ORDER OF POLICE",
    "fallen_officer": "GONE BUT NOT FORGOTTEN",
}


def _plate_class(kind: str, *, police: bool = True) -> dict[str, object]:
    legend = LEGENDS[kind]
    return {
        "kind": kind,
        "legend": legend,
        "evidence": "legend",
        "confidence": 0.93,
        "serial_fits": True,
        "police": police,
        "reads": [{"text": "Louisiana", "confidence": 0.99}, {"text": legend, "confidence": 0.93}],
    }


def _government(
    client: httpx.Client,
    headers: dict[str, str],
    text: str,
    kind: str,
    *,
    police: bool = True,
) -> str:
    """Post a plate sighting whose plate the edge read as a government plate; returns its id."""
    event_id = str(uuid.uuid7())
    body = {
        **EVENT,
        "event_id": event_id,
        "hotlist_hits": [],
        "plate": {**EVENT["plate"], "text": text, "normalized": text},  # type: ignore[dict-item]
        "reads": [],
        "plate_class": _plate_class(kind, police=police),
    }
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return event_id


def test_a_state_police_plate_makes_a_police_vehicle_sighting(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    trooper = _government(client, agent_headers, "A123", "state_police")
    plain = _post(client, agent_headers, "995GXB", "995GX8")
    view = client.get("/timeline?kind=police").text
    assert f'id="{trooper}"' in view
    assert f'id="{plain}"' not in view
    assert "State Police plate" in view
    assert f'id="{trooper}"' in anon.get("/timeline?kind=police").text
    detail = client.get(f"/event/{trooper}").text
    assert "the plate itself reads STATE POLICE" in detail
    assert 'href="/tag/police"' in detail
    assert "state police plate" in detail
    assert f"/event/{trooper}" in client.get("/tag/police").text
    assert f"/event/{trooper}" in client.get("/tag/state police plate").text
    # It is a plate read, like a sighting of a plate tagged police.
    assert "Not a plate" in detail


def test_the_police_view_tells_police_plates_from_lettering_and_lights(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    lettered = _police_event(client, agent_headers)
    lit = _police_event(client, agent_headers, {**POLICE, "reason": "lights", "markings": []})
    trooper = _government(client, agent_headers, "A123", "state_police")
    member = _government(client, agent_headers, "FP1234", "fop")
    tagged = _post(client, agent_headers, "995GXB", "995GX8")
    _tag_plate(client, "995GXB", "police")
    sightings = (lettered, lit, trooper, member, tagged)

    def listed(http: httpx.Client, url: str) -> set[str]:
        page = http.get(url).text
        return {event for event in sightings if f'id="{event}"' in page}

    # A visitor is not shown the car with an officer's prestige plate: it is somebody's own.
    for http, private in ((client, {member}), (anon, set())):
        for path in ("/timeline", "/camera/front-gate"):
            assert listed(http, f"{path}?kind=police") == set(sightings) - {member} | private
            assert listed(http, f"{path}?kind=police&who=vehicles") == {lettered, lit}
            assert listed(http, f"{path}?kind=police&who=plates") == {trooper, tagged} | private
            assert listed(http, f"{path}?kind=police&who=people") == set()

    page = html.unescape(anon.get("/timeline?kind=police&who=plates").text)
    form = page.split('class="card timeline-filter"')[1].split("</form>")[0]
    assert 'href="/timeline?show=all&kind=police&who=plates" class="on"' in form
    assert 'href="/timeline?show=all&kind=police&who=vehicles" class=""' in form


def test_an_officer_prestige_plate_makes_a_police_vehicle_sighting(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    member = _government(client, agent_headers, "FP1234", "fop")
    # A fallen officer's family: the edge names it but does not call it police.
    family = _government(client, agent_headers, "PD1234", "fallen_officer", police=False)
    view = client.get("/timeline?kind=police").text
    assert f'id="{member}"' in view
    assert f'id="{family}"' not in view
    assert "FOP plate" in view
    detail = client.get(f"/event/{member}").text
    assert "Fraternal Order of Police plate" in detail
    assert f"/event/{member}" in client.get("/tag/fop plate").text
    assert f"/event/{family}" in client.get("/tag/fallen officer plate").text
    assert 'href="/tag/police"' not in client.get(f"/event/{family}").text


def test_a_public_plate_is_police_unless_the_edge_or_an_admin_says_otherwise(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    cruiser = _government(client, agent_headers, "123456", "public")
    truck = _government(client, agent_headers, "654321", "public")
    # A camera with public taken out of alpr.government.police: named, tagged, not police.
    named = _government(client, agent_headers, "222333", "public", police=False)
    view = client.get("/timeline?kind=police").text
    assert f'id="{cruiser}"' in view
    assert f'id="{truck}"' in view
    assert f'id="{named}"' not in view
    assert "public plate" in view
    tagged = client.get("/tag/public plate").text
    assert all(f"/event/{e}" in tagged for e in (cruiser, truck, named))
    assert 'href="/tag/police"' not in client.get(f"/event/{named}").text
    # A police plate's sighting is a vehicle's; a plate only named is not police at all.
    vehicles = client.get("/tag/vehicle").text
    assert f"/event/{cruiser}" in vehicles
    assert f"/event/{truck}" in vehicles
    assert f"/event/{named}" not in vehicles

    # The truck is the water board's: tagged not police, its sightings stop being police,
    # stored and later, and stay public plates.
    _tag_plate(client, "654321", "not police")
    view = client.get("/timeline?kind=police").text
    assert f'id="{truck}"' not in view
    assert f'id="{cruiser}"' in view
    assert 'href="/tag/police"' not in client.get(f"/event/{truck}").text
    assert 'href="/tag/vehicle"' not in client.get(f"/event/{truck}").text
    later = _government(client, agent_headers, "654321", "public")
    assert f'id="{later}"' not in client.get("/timeline?kind=police").text
    assert f"/event/{later}" in client.get("/tag/public plate").text

    # A plate an admin tagged police stays police when it is also tagged not police:
    # the stored sighting trades the legend's verdict for the tag's, as a new one would.
    _tag_plate(client, "654321", "police")
    assert f'id="{truck}"' in client.get("/timeline?kind=police").text
    assert client.get(f"/event/{truck}").text.count('href="/tag/vehicle"') == 1
    both = _government(client, agent_headers, "777888", "public")
    _tag_plate(client, "777888", "police")
    _tag_plate(client, "777888", "not police")
    assert f'id="{both}"' in client.get("/timeline?kind=police").text
    assert "plate tagged police" in client.get(f"/event/{both}").text
    assert client.get(f"/event/{both}").text.count('href="/tag/police"') == 1

    # Tagging and untagging a government plate police leaves the legend's verdict alone.
    _tag_plate(client, "123456", "police")
    _untag_plate(client, "123456", "police")
    assert f'id="{cruiser}"' in client.get("/timeline?kind=police").text


def test_a_plate_class_of_an_unknown_kind_is_refused(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    body = {
        **EVENT,
        "event_id": str(uuid.uuid7()),
        "hotlist_hits": [],
        "plate_class": {**_plate_class("public"), "kind": "sheriff"},
    }
    assert client.post("/v1/agent/events", json=body, headers=agent_headers).status_code == 422
