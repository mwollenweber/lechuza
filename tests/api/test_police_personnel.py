"""Tests for police personnel: officer events, verdicts on faces, labels, and tags on people."""

# pylint: disable=redefined-outer-name,unused-argument,unused-import

from __future__ import annotations

import html
import uuid
from datetime import UTC, datetime, timedelta

import boto3
import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from api import police as police_rules
from api import queries, retention
from api.db import make_engine, make_session_factory
from api.models import Camera, Event, FaceMatch, Tag
from api.settings import Settings
from api.storage import event_key
from tests.api.conftest import BUCKET
from tests.api.helpers import seen
from tests.api.test_agent_api import CAMERAS, EVENT
from tests.api.test_faces import _crop, _face_key, _match, jobs  # noqa: F401
from tests.api.test_police import _police_event
from worker.face import FaceJobs

STARTED = "2026-12-08T15:00:00+00:00"
LOOKS = {
    "uniform": {"score": 0.62, "peak": 0.8, "samples": 5, "matched": False},
    "tactical": {"score": 0.95, "peak": 0.99, "samples": 5, "matched": True},
    "badge": {"score": 0.1, "peak": 0.3, "samples": 5, "matched": False},
}
OFFICER = {
    "subject": "person",
    "police": True,
    "score": 0.91,
    "reason": "markings",
    "markings": ["POLICE", "ICE"],
    "reads": [{"text": "POLICE", "confidence": 0.91}, {"text": "ICE<script>", "confidence": 0.8}],
    "looks": LOOKS,
    "person": {
        "label": "person",
        "confidence": 0.9,
        "box": {"x1": 400, "y1": 300, "x2": 700, "y2": 1100},
    },
}
FACE_VERDICT = {
    "subject": "face",
    "score": 0.91,
    "reason": "markings",
    "markings": ["POLICE", "ICE"],
    "looks": None,
    "person_event": None,
}


def _officer_body(police: dict[str, object] | None, kind: str = "officer") -> dict[str, object]:
    event_id = str(uuid.uuid7())
    started = datetime.fromisoformat(STARTED)
    return {
        "event_id": event_id,
        "camera_id": "front-gate",
        "kind": kind,
        "motion": "passing",
        "track_id": 4,
        "started_at": STARTED,
        "ended_at": "2026-12-08T15:00:06+00:00",
        "stream": "main",
        "frame_seq": 40,
        "hits": 5,
        "plate": None,
        "reads": [],
        "police": police,
        "model_versions": {
            "text_reader": "PP-OCRv6-small",
            "object_detector": "rf-detr-nano-384-coco",
        },
        "thresholds": {"min_text_confidence": 0.5, "min_person_px": 64.0},
        "hotlist_hits": [],
        "keys": {
            name: event_key("front-gate", started, event_id, name)
            for name in (
                "vehicle.jpg" if kind == "vehicle" else "person.jpg",
                "frame.jpg",
                "annotated.jpg",
            )
        },
    }


def _officer(
    client: httpx.Client, headers: dict[str, str], police: dict[str, object] | None = None
) -> str:
    """Post an officer sighting carrying a police verdict and the body crop; returns its id."""
    body = _officer_body(police or OFFICER)
    response = client.post("/v1/agent/events", json=body, headers=headers)
    assert response.status_code == 201, response.text
    return str(body["event_id"])


def _face(
    client: httpx.Client,
    headers: dict[str, str],
    police: dict[str, object] | None = None,
    crop: bytes | None = None,
) -> str:
    """Post a face sighting, with the verdict on its person when ``police`` is given."""
    event_id = str(uuid.uuid7())
    if crop is not None:
        boto3.client("s3").put_object(Bucket=BUCKET, Key=_face_key(event_id), Body=crop)
    frame = event_key(
        "front-gate", datetime.fromisoformat(str(EVENT["started_at"])), event_id, "frame.jpg"
    )
    body = {
        **EVENT,
        "event_id": event_id,
        "kind": "person",
        "plate": None,
        "reads": [],
        "hotlist_hits": [],
        "face": {"box": {"x1": 1000, "y1": 400, "x2": 1100, "y2": 520}, "score": 0.9, "size": 100},
        "keys": {"face.jpg": _face_key(event_id), "frame.jpg": frame},
        **({"police": police} if police is not None else {}),
    }
    response = client.post("/v1/agent/events", json=body, headers=headers)
    assert response.status_code == 201, response.text
    return event_id


@pytest.fixture
def sessions(settings: Settings) -> sessionmaker[Session]:
    return make_session_factory(make_engine(settings.database_url))


def _tags(session: Session, *, event: str | None = None, identity: object = None) -> set[str]:
    column = Tag.event_id if event is not None else Tag.identity_id
    value = uuid.UUID(event) if event is not None else identity
    return set(session.scalars(select(Tag.name).where(column == value)))


def _label(client: httpx.Client, event_id: str, verdict: str) -> httpx.Response:
    return client.post(
        "/label", data={"event_id": event_id, "verdict": verdict}, follow_redirects=False
    )


def test_an_officer_event_is_stored_tagged_and_shown(
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    grant = client.post(
        "/v1/agent/uploads",
        json={
            "camera_id": "front-gate",
            "event_id": str(uuid.uuid7()),
            "started_at": STARTED,
            "files": ["person.jpg", "frame.jpg"],
        },
        headers=agent_headers,
    )
    assert grant.status_code == 200
    assert grant.json()["keys"]["person.jpg"].endswith("/person.jpg")

    officer = _officer(client, agent_headers)
    with sessions() as session:
        event = session.get(Event, uuid.UUID(officer))
        assert event is not None
        assert event.kind == "officer"
        assert event.crop_s3_key is not None
        assert event.crop_s3_key.endswith("/person.jpg")
        assert event.face is None  # nothing is matched to anyone
        assert event.police is not None
        assert event.police.subject == "person"
        assert event.police.markings == ["POLICE", "ICE"]
        assert event.police.looks == LOOKS
        assert event.police.vehicle["label"] == "person"
        assert [r["text"] for r in event.police.reads] == ["POLICE", "ICEscript"]
        assert {(t.name, t.auto) for t in event.tags} == {
            ("police", True),
            ("human", True),
            ("ice", True),
        }

    view = client.get("/timeline?show=all&kind=police").text
    assert "police officer" in view
    assert "POLICE · ICE" in view
    assert "tactical 0.95" in view
    assert "person crop" in view
    assert "this is a police officer or agent" in view
    assert "<script>" not in view
    assert f'id="{officer}"' in client.get("/timeline?show=all").text
    assert f'id="{officer}"' not in client.get("/timeline?show=all&kind=person").text
    assert f'id="{officer}"' not in client.get("/timeline?show=all&kind=vehicle").text
    page = client.get(f"/event/{officer}").text
    assert "Police officer sighting" in page
    assert "2 lines read on the person" in page
    assert (
        f'id="{officer}"' in client.get("/tag/ice").text or officer in client.get("/tag/ice").text
    )
    assert "police officer" in client.get("/").text or officer in client.get("/timeline").text

    # A false positive leaves the visitor's timelines, as a vehicle's does; the tags stay.
    assert f'id="{officer}"' in anon.get("/timeline?show=all&kind=police").text
    assert _label(client, officer, "not_police").status_code == 303
    assert f'id="{officer}"' not in anon.get("/timeline?show=all&kind=police").text
    assert f'id="{officer}"' not in anon.get("/timeline?show=all").text
    assert f'id="{officer}"' in client.get("/timeline?show=all&kind=police").text
    assert _label(client, officer, "correct").status_code == 400  # not a plate read
    with sessions() as session:
        assert _tags(session, event=officer) == {"police", "human", "ice"}


def test_a_look_alone_is_a_reason_and_is_said_to_be_the_weakest(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    officer = _officer(
        client, agent_headers, {**OFFICER, "reason": "tactical", "markings": [], "reads": []}
    )
    view = client.get("/timeline?show=all&kind=police").text
    assert f'id="{officer}"' in view
    assert "looks only: tactical gear" in view
    assert "the weakest signal" in view


def test_a_verdict_must_fit_its_event(
    client: httpx.Client, agent_headers: dict[str, str], sessions: sessionmaker[Session]
) -> None:
    def post(body: dict[str, object]) -> httpx.Response:
        return client.post("/v1/agent/events", json=body, headers=agent_headers)

    # An officer event is only kept for its verdict.
    assert post(_officer_body(None)).status_code == 422
    assert post(_officer_body({**OFFICER, "subject": "vehicle"})).status_code == 422
    # Lights are a vehicle's reason and a uniform a person's.
    assert post(_officer_body({**OFFICER, "reason": "lights"})).status_code == 422
    vehicle_in_uniform = {**OFFICER, "subject": "vehicle", "reason": "uniform"}
    assert post(_officer_body(vehicle_in_uniform, kind="vehicle")).status_code == 422
    assert post(_officer_body({**OFFICER, "looks": {"cape": LOOKS["badge"]}})).status_code == 422
    # A person's verdict on a vehicle event is dropped; the event is kept.
    stray = _officer_body(OFFICER, kind="vehicle")
    assert post(stray).status_code == 201
    # A face verdict needs a face.
    faceless = {
        **_officer_body({**FACE_VERDICT}, kind="person"),
        "keys": {},
    }
    assert post(faceless).status_code == 201
    with sessions() as session:
        for body in (stray, faceless):
            event = session.get(Event, uuid.UUID(str(body["event_id"])))
            assert event is not None
            assert event.police is None
            assert not event.tags


def test_a_face_carries_the_verdict_on_its_person(
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    officer = _officer(client, agent_headers)
    face = _face(client, agent_headers, {**FACE_VERDICT, "person_event": officer})
    plain = _face(client, agent_headers)
    with sessions() as session:
        event = session.get(Event, uuid.UUID(face))
        assert event is not None
        assert event.kind == "person"
        assert event.face is not None  # still a face sighting like any other
        assert event.police is not None
        assert event.police.subject == "face"
        assert event.police.person_event_id == uuid.UUID(officer)
        # Unconfirmed, the edge's word alone puts no tag on a face.
        assert _tags(session, event=face) == set()
        assert _tags(session, event=plain) == set()

    police_view = client.get("/timeline?show=all&kind=police").text
    assert f'id="{face}"' in police_view
    assert f'id="{plain}"' not in police_view
    assert "judged on the person, not the face" in client.get("/timeline?show=all&kind=person").text
    page = client.get(f"/event/{face}").text
    assert f'href="/event/{officer}">evidence</a>' in page
    assert 'value="not_police"' in page
    # Until an admin confirms it a visitor is shown no face at all: not as police, and
    # not as the plain face it would otherwise be, which is an admin's alone.
    assert f'id="{face}"' not in anon.get("/timeline?show=all&kind=police").text
    faces_view = anon.get("/timeline?show=all&kind=person").text
    assert f'id="{face}"' not in faces_view
    assert f'id="{plain}"' not in faces_view
    for hidden in (face, plain):
        assert anon.get(f"/event/{hidden}").status_code == 404
        assert anon.get(f"/img/{hidden}/plate.jpg").status_code == 404
    # A plain face takes no police verdict.
    assert _label(client, plain, "not_police").status_code == 400


def test_a_confirmed_face_shows_its_verdict_until_labeled_otherwise(
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    officer = _officer(client, agent_headers)
    face = _face(client, agent_headers, {**FACE_VERDICT, "person_event": officer})
    assert _label(client, face, "police").status_code == 303
    with sessions() as session:
        assert _tags(session, event=face) == {"police", "human", "ice"}
    assert f'id="{face}"' in anon.get("/timeline?show=all&kind=police").text
    faces_view = anon.get("/timeline?show=all&kind=person").text
    assert "police officer" in faces_view
    assert "judged on the person, not the face" in faces_view

    # Not police: a plain face again, without the badge or the tags, so a visitor is no
    # longer shown it; it stays where it was for the admin.
    assert _label(client, face, "not_police").status_code == 303
    assert f'id="{face}"' not in anon.get("/timeline?show=all&kind=police").text
    assert f'id="{face}"' not in anon.get("/timeline?show=all&kind=person").text
    assert anon.get(f"/event/{face}").status_code == 404
    assert f'id="{face}"' in client.get("/timeline?show=all&kind=person").text
    assert "police officer" in client.get(f"/event/{face}").text  # the admin sees what was said
    assert f'id="{face}"' in client.get("/timeline?show=all&kind=police").text
    with sessions() as session:
        assert _tags(session, event=face) == set()
    # And back again.
    assert _label(client, face, "police").status_code == 303
    with sessions() as session:
        assert _tags(session, event=face) == {"police", "human", "ice"}
    assert "police officer" in anon.get("/timeline?show=all&kind=person").text

    # The evidence link is only offered while the officer event exists; a face an admin
    # confirmed keeps its verdict without it.
    client.post(f"/event/{officer}/delete", follow_redirects=False)
    assert "evidence</a>" not in client.get(f"/event/{face}").text
    with sessions() as session:
        kept = session.get(Event, uuid.UUID(face))
        assert kept is not None
        assert kept.police is not None


def test_a_hand_tag_on_a_face_survives_a_not_police_label(
    client: httpx.Client, agent_headers: dict[str, str], sessions: sessionmaker[Session]
) -> None:
    face = _face(client, agent_headers, FACE_VERDICT)
    added = client.post(
        "/tags/add",
        data={"kind": "event", "target": face, "names": "protest, police"},
        follow_redirects=False,
    )
    assert added.status_code == 303
    _label(client, face, "police")  # the verdict's own tags join the admin's
    _label(client, face, "not_police")
    with sessions() as session:
        # Both tags are the admin's: the face carried none of the verdict's when they were added.
        assert _tags(session, event=face) == {"protest", "police"}


def _cluster(sessions: sessionmaker[Session]) -> None:
    with sessions() as session:
        camera = session.get(Camera, "front-gate")
        assert camera is not None
        camera.face_cluster_unknowns = True
        session.commit()


def test_a_person_is_tagged_police_while_a_face_of_theirs_is(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,  # noqa: F811
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _cluster(sessions)
    # The same face twice, first in plain clothes, then in a vest that reads POLICE ICE.
    first = _match(jobs, _face(client, agent_headers, crop=_crop(10)))
    assert first.status == "new"
    person = first.identity_id
    assert person is not None
    with sessions() as session:
        assert _tags(session, identity=person) == set()
    in_vest = _face(client, agent_headers, FACE_VERDICT, crop=_crop(10))
    assert _match(jobs, in_vest).identity_id == person
    with sessions() as session:
        # The edge's word alone tags nobody.
        assert _tags(session, identity=person) == set()
    assert f"/identity/{person}" not in client.get("/tag/police").text
    _label(client, in_vest, "police")
    with sessions() as session:
        tag = session.scalar(select(Tag).where(Tag.identity_id == person))
        assert tag is not None
        assert (tag.name, tag.auto) == ("police", True)
    assert f"/identity/{person}" in client.get("/tag/police").text

    # Somebody else, first seen in the vest and confirmed: tagged as they are made.
    vest_too = _face(client, agent_headers, FACE_VERDICT, crop=_crop(20))
    _label(client, vest_too, "police")
    other = _match(jobs, vest_too)
    assert other.status == "new"
    with sessions() as session:
        assert _tags(session, identity=other.identity_id) == {"police"}

    # The only police sighting was a false positive: the tag goes, and comes back with it.
    _label(client, in_vest, "not_police")
    with sessions() as session:
        assert _tags(session, identity=person) == set()
    _label(client, in_vest, "police")
    with sessions() as session:
        assert _tags(session, identity=person) == {"police"}

    # Detached by hand, the sighting takes the tag with it; attached to someone else, it brings it.
    detach = client.post(
        f"/face/{in_vest}/assign", data={"identity_id": ""}, follow_redirects=False
    )
    assert detach.status_code == 303
    with sessions() as session:
        assert _tags(session, identity=person) == set()
    named = client.post(
        f"/face/{in_vest}/assign", data={"new_name": "Pat Example"}, follow_redirects=False
    )
    assert named.status_code == 303
    with sessions() as session:
        match = session.get(FaceMatch, uuid.UUID(in_vest))
        assert match is not None
        assert match.identity_id not in (None, person)
        assert _tags(session, identity=match.identity_id) == {"police"}
        newcomer = match.identity_id

    # Deleting the sighting takes the tag off the person it was the only evidence for.
    client.post(f"/event/{in_vest}/delete", follow_redirects=False)
    with sessions() as session:
        assert _tags(session, identity=newcomer) == set()


def test_a_tag_an_admin_put_on_a_person_is_left_alone(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,  # noqa: F811
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _cluster(sessions)
    plain = _face(client, agent_headers, crop=_crop(10))
    person = _match(jobs, plain).identity_id
    client.post(
        "/tags/add",
        data={"kind": "identity", "target": str(person), "names": "police"},
        follow_redirects=False,
    )
    in_vest = _face(client, agent_headers, FACE_VERDICT, crop=_crop(10))
    _match(jobs, in_vest)
    _label(client, in_vest, "not_police")
    with sessions() as session:
        tag = session.scalar(select(Tag).where(Tag.identity_id == person))
        assert tag is not None
        assert (tag.name, tag.auto) == ("police", False)


def test_merging_people_and_expiry_keep_the_tag_true(
    client: httpx.Client,
    agent_headers: dict[str, str],
    settings: Settings,
    sessions: sessionmaker[Session],
    jobs: FaceJobs,  # noqa: F811
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _cluster(sessions)
    plain = _match(jobs, _face(client, agent_headers, crop=_crop(10))).identity_id
    soon = datetime.now(tz=UTC) + timedelta(days=1)
    in_vest = _face(client, agent_headers, FACE_VERDICT, crop=_crop(20))
    officer = _match(jobs, in_vest).identity_id
    _label(client, in_vest, "police")
    assert plain is not None
    assert officer is not None
    with sessions() as session:
        # Merged into the plain-clothes person, the officer's sighting tags the survivor.
        queries.merge_identities(session, officer, plain)
        session.commit()
        assert _tags(session, identity=plain) == {"police"}
        assert police_rules.identity_is_police(session, plain)
        event = session.get(Event, uuid.UUID(in_vest))
        assert event is not None
        event.expires_at = soon - timedelta(days=2)
        session.commit()
    # The nightly purge deletes the sighting; the person is no longer tagged for it.
    assert retention.purge(settings) >= 1
    with sessions() as session:
        assert session.get(Event, uuid.UUID(in_vest)) is None
        assert _tags(session, identity=plain) == set()


def test_labeling_an_officer_labels_the_faces_found_on_them(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,  # noqa: F811
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _cluster(sessions)
    officer = _officer(client, agent_headers)
    face = _face(client, agent_headers, {**FACE_VERDICT, "person_event": officer}, crop=_crop(10))
    person = _match(jobs, face).identity_id
    assert person is not None

    # Confirming the officer confirms the face: it is tagged, and so is its person.
    assert _label(client, officer, "police").status_code == 303
    with sessions() as session:
        assert _tags(session, event=face) == {"police", "human", "ice"}
        assert _tags(session, identity=person) == {"police"}

    # A false positive on the officer (a protest shirt) takes the tags off the face and
    # the person too, without anyone having to find the face.
    assert _label(client, officer, "not_police").status_code == 303
    with sessions() as session:
        assert _tags(session, event=face) == set()
        assert _tags(session, identity=person) == set()
        event = session.get(Event, uuid.UUID(face))
        assert event is not None
        assert event.label is not None
        assert event.label.verdict == "not_police"


def test_an_unconfirmed_face_loses_its_verdict_with_its_officer(
    client: httpx.Client,
    agent_headers: dict[str, str],
    settings: Settings,
    sessions: sessionmaker[Session],
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    officer = _officer(client, agent_headers)
    face = _face(client, agent_headers, {**FACE_VERDICT, "person_event": officer})
    confirmed = _face(client, agent_headers, {**FACE_VERDICT, "person_event": officer})
    _label(client, confirmed, "police")

    # Deleted as junk, the officer sighting takes the unconfirmed copy of its verdict along.
    client.post(f"/event/{officer}/delete", follow_redirects=False)
    with sessions() as session:
        plain = session.get(Event, uuid.UUID(face))
        assert plain is not None
        assert plain.police is None
        kept = session.get(Event, uuid.UUID(confirmed))
        assert kept is not None
        assert kept.police is not None
        assert _tags(session, event=confirmed) == {"police", "human", "ice"}
    assert f'id="{face}"' not in client.get("/timeline?show=all&kind=police").text

    # The same when the officer sighting expires.
    later = _officer(client, agent_headers)
    late_face = _face(client, agent_headers, {**FACE_VERDICT, "person_event": later})
    with sessions() as session:
        expired = session.get(Event, uuid.UUID(later))
        assert expired is not None
        expired.expires_at = datetime.now(tz=UTC) - timedelta(days=1)
        kept_face = session.get(Event, uuid.UUID(late_face))
        assert kept_face is not None
        kept_face.expires_at = datetime.now(tz=UTC) + timedelta(days=30)
        session.commit()
    assert retention.purge(settings) >= 1
    with sessions() as session:
        stays = session.get(Event, uuid.UUID(late_face))
        assert stays is not None
        assert stays.police is None


def test_the_police_view_narrows_to_vehicles_or_people_and_to_chosen_cameras(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    more = [{**CAMERAS[0], "id": name, "name": name} for name in ("back-yard", "alley")]
    client.post("/v1/agent/heartbeat", json={"cameras": [*CAMERAS, *more]}, headers=agent_headers)
    officer = _officer(client, agent_headers)  # at the front gate
    cruiser = _police_event(client, agent_headers)  # at the front gate
    patrol = _police_event(client, agent_headers, camera="back-yard")

    def listed(http: httpx.Client, query: str) -> set[str]:
        page = http.get(f"/timeline?kind=police{query}").text
        return {event for event in (officer, cruiser, patrol) if f'id="{event}"' in page}

    for http in (client, anon):
        assert listed(http, "") == {officer, cruiser, patrol}
        assert listed(http, "&who=vehicles") == {cruiser, patrol}
        assert listed(http, "&who=people") == {officer}
        assert listed(http, "&who=dogs") == {officer, cruiser, patrol}  # not a choice: all
        assert listed(http, "&cam=back-yard") == {patrol}
        assert listed(http, "&cam=front-gate&cam=back-yard") == {officer, cruiser, patrol}
        assert listed(http, "&cam=alley") == set()
        assert listed(http, "&who=vehicles&cam=front-gate") == {cruiser}
        # A camera that is not listed is no narrowing at all.
        assert listed(http, "&cam=nowhere") == {officer, cruiser, patrol}

    # The toggle and the cameras, with what is chosen marked, and each keeping the other.
    page = html.unescape(anon.get("/timeline?kind=police&who=people&cam=front-gate").text)
    form = page.split('class="card timeline-filter"')[1].split("</form>")[0]
    assert 'href="/timeline?show=all&kind=police&who=people&cam=front-gate" class="on"' in form
    assert 'href="/timeline?show=all&kind=police&who=vehicles&cam=front-gate" class=""' in form
    assert 'href="/timeline?show=all&kind=police&cam=front-gate" class=""' in form
    assert 'name="cam" value="front-gate" checked' in form
    assert 'name="cam" value="back-yard" >' in form
    assert 'name="who" value="people"' in form
    assert 'href="/timeline?show=all&kind=police&who=people">all cameras</a>' in form
    # The view links and an admin's forms come back to the same narrowing.
    assert "show=unlabeled&kind=police&who=people&cam=front-gate" in page
    page = html.unescape(client.get("/timeline?kind=police&who=people&cam=front-gate").text)
    assert 'name="back" value="/timeline?show=all&kind=police&who=people&cam=front-gate"' in page

    # Only the police view narrows to vehicles or people: the others have no such toggle
    # and ignore the link.
    page = client.get("/timeline?who=people").text
    assert 'aria-label="Police sightings of"' not in page
    assert 'name="who"' not in page
    assert f'id="{cruiser}"' in page
    # A camera's own page narrows to vehicles or people, and has no cameras to pick.
    page = html.unescape(client.get("/camera/front-gate?kind=police&who=vehicles").text)
    assert f'id="{cruiser}"' in page
    assert f'id="{officer}"' not in page
    assert 'href="/camera/front-gate?show=all&kind=police&who=people"' in page
    assert 'name="cam"' not in page


def test_every_timeline_narrows_to_plates_faces_or_police_and_to_chosen_cameras(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    more = [{**CAMERAS[0], "id": name, "name": name} for name in ("back-yard", "alley")]
    client.post("/v1/agent/heartbeat", json={"cameras": [*CAMERAS, *more]}, headers=agent_headers)
    plate = seen(client, agent_headers, 0, plate="ABC123")  # at the front gate
    far_plate = seen(client, agent_headers, 0, plate="XYZ789", camera="back-yard")
    face = seen(client, agent_headers, 0, face=True)
    far_face = seen(client, agent_headers, 0, face=True, camera="back-yard")
    officer = _officer(client, agent_headers)  # at the front gate
    cruiser = _police_event(client, agent_headers, camera="back-yard")  # no plate was read
    sightings = (plate, far_plate, face, far_face, officer, cruiser)

    def listed(http: httpx.Client, query: str, path: str = "/timeline") -> set[str]:
        page = http.get(f"{path}?show=all{query}").text
        return {event for event in sightings if f'id="{event}"' in page}

    # An admin narrows everything; a visitor narrows the police sightings, all they are shown.
    for http, shown in ((client, set(sightings)), (anon, {officer, cruiser})):
        assert listed(http, "") == shown
        assert listed(http, "&kind=plate") == {plate, far_plate} & shown
        assert listed(http, "&kind=person") == {face, far_face} & shown
        assert listed(http, "&kind=police") == {officer, cruiser}
        # Links from before the toggle: a vehicle is a plate read or a police vehicle.
        assert listed(http, "&kind=vehicle") == {plate, far_plate, cruiser} & shown
        assert listed(http, "&kind=dogs") == shown  # not a choice: everything
        # The cameras narrow every one of them.
        assert listed(http, "&cam=back-yard") == {far_plate, far_face, cruiser} & shown
        assert listed(http, "&cam=front-gate&cam=back-yard") == shown
        assert listed(http, "&cam=alley") == set()
        assert listed(http, "&kind=plate&cam=front-gate") == {plate} & shown
        assert listed(http, "&kind=person&cam=back-yard") == {far_face} & shown
        assert listed(http, "&kind=police&cam=front-gate") == {officer}
        # A camera that is not listed is no narrowing at all.
        assert listed(http, "&kind=plate&cam=nowhere") == {plate, far_plate} & shown
        # A camera's own page narrows the same way, to its own sightings.
        assert listed(http, "&kind=plate", "/camera/back-yard") == {far_plate} & shown
        assert listed(http, "&kind=person&cam=front-gate", "/camera/back-yard") == (
            {far_face} & shown
        )


def test_the_filter_card_marks_what_is_chosen_and_every_link_keeps_the_narrowing(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    more = [{**CAMERAS[0], "id": name, "name": name} for name in ("back-yard", "alley")]
    client.post("/v1/agent/heartbeat", json={"cameras": [*CAMERAS, *more]}, headers=agent_headers)
    seen(client, agent_headers, 0, plate="XYZ789", camera="back-yard")

    # The toggle and the cameras, with what is chosen marked, and each keeping the other.
    page = html.unescape(anon.get("/timeline?kind=plate&cam=back-yard").text)
    assert "<title>License plates" in page
    form = page.split('class="card timeline-filter"')[1].split("</form>")[0]
    assert 'href="/timeline?show=all&kind=plate&cam=back-yard" class="on"' in form
    assert 'href="/timeline?show=all&cam=back-yard" class=""' in form
    assert 'href="/timeline?show=all&kind=person&cam=back-yard" class=""' in form
    assert 'href="/timeline?show=all&kind=police&cam=back-yard" class=""' in form
    assert 'name="kind" value="plate"' in form
    assert 'name="cam" value="back-yard" checked' in form
    assert 'name="cam" value="front-gate" >' in form
    assert 'href="/timeline?show=all&kind=plate">all cameras</a>' in form
    assert 'aria-label="Police sightings of"' not in form
    # Everything is the choice until another is made, and has no kind to send.
    form = anon.get("/timeline").text.split('class="card timeline-filter"')[1].split("</form>")[0]
    assert 'href="/timeline?show=all" class="on"' in form
    assert 'name="kind"' not in form
    assert "all cameras</a>" not in form
    # The card is closed before the sightings, by a tag and not by one escaped into text: left
    # open, it takes in the first sighting's form, and the live refresh finds no sightings.
    for path, tag in (("/timeline", "form"), ("/camera/back-yard", "div")):
        for http in (client, anon):
            raw = http.get(path).text
            card = raw.split('class="card timeline-filter"')[1].split("<section ")[0]
            assert f"&lt;/{tag}&gt;" not in raw
            # The card's own opening tag is cut off by the split, so one more closes than opens.
            assert card.count(f"</{tag}>") == card.count(f"<{tag} ") + 1
    # The view links, the older page and an admin's forms come back to the same narrowing.
    assert "show=unlabeled&kind=plate&cam=back-yard" in page
    page = html.unescape(client.get("/timeline?kind=plate&cam=back-yard").text)
    assert 'name="back" value="/timeline?show=all&kind=plate&cam=back-yard"' in page
    page = html.unescape(client.get("/timeline?show=hidden&cam=back-yard").text)
    assert 'href="/timeline?show=hidden&kind=person&cam=back-yard"' in page
    # A camera's own page has the toggle and no cameras to pick; a search has neither.
    page = html.unescape(anon.get("/camera/front-gate?kind=person").text)
    assert 'href="/camera/front-gate?show=all&kind=plate" class=""' in page
    assert 'href="/camera/front-gate?show=all&kind=person" class="on"' in page
    assert 'name="cam"' not in page
    assert "<form" not in page.split("<main>")[1]  # nothing to submit, so no form
    assert 'class="card timeline-filter"' not in anon.get("/search", params={"q": "ABC"}).text
