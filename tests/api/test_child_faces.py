"""Tests for the child-face filter: faces that look like children's stay out of everything."""

# pylint: disable=redefined-outer-name

from __future__ import annotations

import uuid

import boto3
import httpx
import numpy as np
import pytest
from numpy.typing import NDArray
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from api import facefilter, queries
from api.db import make_engine, make_session_factory
from api.models import Embedding, FaceFilter, FaceMatch, Identity
from api.settings import Settings
from api.storage import Storage
from tests.api.test_agent_api import CAMERAS
from tests.api.test_face_quality import BrightnessEmbedder, _picture
from tests.api.test_faces import _face_key, _match, _person_event, _put
from vision.faces import FaceEmbedder
from worker.face import FaceJobs

ADULT, CHILD = 100, 150
"""Picture brightnesses of two people: an adult, and a child the fake puts at 8."""


class AgelessEmbedder(BrightnessEmbedder):
    """Finds faces but gives no age, as a worker whose age model did not load would."""

    def embed_with_age(
        self, crop: NDArray[np.uint8]
    ) -> tuple[NDArray[np.float32], float | None] | None:
        vector = self.embed(crop)
        return None if vector is None else (vector, None)


class AgedEmbedder(BrightnessEmbedder):
    """``BrightnessEmbedder`` that also estimates ages: 8 for the child, 35 for anyone else."""

    def embed_with_age(
        self, crop: NDArray[np.uint8]
    ) -> tuple[NDArray[np.float32], float | None] | None:
        vector = self.embed(crop)
        if vector is None:
            return None
        return vector, 8.0 if round(float(crop.mean()) / 50) * 50 == CHILD else 35.0


@pytest.fixture
def sessions(settings: Settings) -> sessionmaker[Session]:
    return make_session_factory(make_engine(settings.database_url))


@pytest.fixture
def jobs(settings: Settings, sessions: sessionmaker[Session]) -> FaceJobs:
    with sessions() as session:
        facefilter.face_filter(session).min_embedding = 0.8  # the fake's vectors have length 1
        queries.set_face_clustering(session, "front-gate", True)
        session.commit()
    return FaceJobs(sessions, Storage(settings.s3_bucket), FaceEmbedder(AgedEmbedder()))


@pytest.fixture
def cameras(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)


def _seen(client: httpx.Client, headers: dict[str, str], jobs: FaceJobs, person: int) -> str:
    event_id = _person_event(client, headers, _picture(person))
    _match(jobs, event_id)
    return event_id


def _face(sessions: sessionmaker[Session], event_id: str) -> FaceMatch:
    with sessions() as session:
        match = session.get(FaceMatch, uuid.UUID(event_id))
        assert match is not None
        return match


def _on(client: httpx.Client, url: str, event_id: str) -> bool:
    return f"/event/{event_id}" in client.get(url).text


def _set_min_age(sessions: sessionmaker[Session], age: int) -> None:
    with sessions() as session:
        facefilter.face_filter(session).min_age = age
        session.commit()


def _stored(settings: Settings) -> set[str]:
    """Every key in the bucket."""
    listing = boto3.client("s3").list_objects_v2(Bucket=settings.s3_bucket)
    return {o["Key"] for o in listing.get("Contents", [])}


def _save(client: httpx.Client, min_age: str) -> httpx.Response:
    form = {
        "enabled": "true",
        "min_side": "64",
        "min_sharpness": "140",
        "min_embedding": "0.8",
        "exclude_no_face": "true",
        "min_age": min_age,
    }
    return client.post("/faces/excluded/limits", data=form, follow_redirects=False)


@pytest.mark.usefixtures("cameras")
def test_a_childs_face_is_never_matched_grouped_or_shown(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    adult = _seen(client, agent_headers, jobs, ADULT)
    child = _seen(client, agent_headers, jobs, CHILD)
    again = _seen(client, agent_headers, jobs, CHILD)

    assert _face(sessions, adult).status == "new"
    assert _face(sessions, adult).quality["age"] == 35
    for event_id in (child, again):
        match = _face(sessions, event_id)
        assert (match.status, match.quality_reason, match.identity_id) == (
            "low_quality",
            "child",
            None,
        )
        assert match.quality["age"] == 8
    with sessions() as session:
        # Only the adult was grouped; the child's embedding was never kept.
        assert session.query(Identity).count() == 1
        assert session.query(Embedding).count() == 1
    for page in ("/timeline", "/timeline?kind=person", "/camera/front-gate", "/identities", "/"):
        assert not _on(client, page, child), page
    assert _on(client, "/timeline", adult)

    review = client.get("/faces/excluded?reason=child").text
    assert f"/event/{child}" in review
    assert f"/event/{adult}" not in review
    assert "looks like a child" in review
    assert "age about <b>8</b>" in review


@pytest.mark.usefixtures("cameras")
def test_the_child_filter_holds_with_the_quality_filter_off(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    with sessions() as session:
        facefilter.face_filter(session).enabled = False
        session.commit()
    child = _seen(client, agent_headers, jobs, CHILD)
    assert _face(sessions, child).quality_reason == "child"
    assert not _on(client, "/timeline", child)


@pytest.mark.usefixtures("cameras")
def test_children_already_in_identities_are_taken_out(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    _set_min_age(sessions, 0)  # as before the age check existed
    adult = _seen(client, agent_headers, jobs, ADULT)
    grouped = _seen(client, agent_headers, jobs, CHILD)
    named = _seen(client, agent_headers, jobs, CHILD)
    assert _face(sessions, grouped).status == "new"
    auto_id = _face(sessions, grouped).identity_id
    # Someone attached a child's sighting to a named person by hand.
    client.post(f"/face/{named}/assign", data={"new_name": "Sam Small"})
    named_id = _face(sessions, named).identity_id
    with sessions() as session:
        session.execute(update(FaceMatch).values(quality={}))  # no ages yet
        session.commit()
    _set_min_age(sessions, 18)

    assert jobs.consolidate().children == 2
    for event_id in (grouped, named):
        match = _face(sessions, event_id)
        assert (match.identity_id, match.status, match.quality_reason) == (
            None,
            "low_quality",
            "child",
        )
        assert not _on(client, "/timeline", event_id)
        assert not _on(client, "/identities", event_id)
    adult_match = _face(sessions, adult)
    assert (adult_match.status, adult_match.quality_reason) == ("new", None)
    assert adult_match.quality["age"] == 35
    with sessions() as session:
        # The unnamed group made from the child is gone with its exemplar; the
        # named person stays, without the child's sighting.
        assert session.get(Identity, auto_id) is None
        assert session.get(Identity, named_id) is not None
        keys = set(session.scalars(select(Embedding.source_key)))
        assert _face_key(grouped) not in keys
        assert _face_key(named) not in keys
    assert jobs.consolidate().children == 0  # every face has an age now


@pytest.mark.usefixtures("cameras")
def test_changing_the_youngest_age_applies_at_once(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    _set_min_age(sessions, 0)
    child = _seen(client, agent_headers, jobs, CHILD)
    assert _face(sessions, child).status == "new"
    assert _face(sessions, child).quality["age"] == 8  # estimated, though not acted on

    assert 'name="min_age" value="0"' in client.get("/faces/excluded").text
    assert _save(client, "18").status_code == 303
    match = _face(sessions, child)
    assert (match.identity_id, match.quality_reason) == (None, "child")
    with sessions() as session:
        assert session.query(Identity).count() == 0
        assert session.query(Embedding).count() == 0

    # Turned off again, the face goes back to be matched like any other.
    assert _save(client, "0").status_code == 303
    assert _face(sessions, child).status == "pending"
    jobs.consolidate()
    assert _face(sessions, child).quality_reason is None
    assert _on(client, "/timeline", child)

    page = _save(client, "200")
    assert page.status_code == 200
    assert "youngest age must be" in page.text


@pytest.mark.usefixtures("cameras")
def test_a_childs_photo_is_not_enrolled(
    settings: Settings, sessions: sessionmaker[Session], jobs: FaceJobs
) -> None:
    with sessions() as session:
        identity = Identity(id=uuid.uuid7(), kind="enrolled", first_name="Nora")
        session.add(identity)
        session.commit()
        identity_id = identity.id
    _put(settings, f"enroll/{identity_id}/child.jpg", _picture(CHILD))
    _put(settings, f"enroll/{identity_id}/adult.jpg", _picture(ADULT))
    assert not jobs.enroll(identity_id, f"enroll/{identity_id}/child.jpg")
    assert jobs.enroll(identity_id, f"enroll/{identity_id}/adult.jpg")
    with sessions() as session:
        assert session.query(Embedding).count() == 1
    # The refused photo is not kept: nothing points at it, so nothing else would delete it.
    assert _stored(settings) == {f"enroll/{identity_id}/adult.jpg"}


def test_is_child_needs_an_estimate_and_a_limit() -> None:
    limits = FaceFilter(min_age=18, enabled=False)
    assert facefilter.is_child(limits, {"age": 12.5})
    assert not facefilter.is_child(limits, {"age": 18.0})
    assert not facefilter.is_child(limits, {"age": None})
    assert not facefilter.is_child(limits, {})
    assert facefilter.quality_verdict(limits, "pending", {"age": 4.0}) == "child"
    limits.min_age = 0
    assert not facefilter.is_child(limits, {"age": 4.0})


@pytest.mark.usefixtures("cameras")
def test_an_excluded_childs_sighting_is_for_admins_only(
    client: httpx.Client,
    anon: httpx.Client,
    viewer: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    child = _seen(client, agent_headers, jobs, CHILD)
    blurred = _person_event(client, agent_headers, _picture(ADULT, smear=31))
    _match(jobs, blurred)
    assert _face(sessions, blurred).quality_reason == "blurry"
    for page in (f"/event/{child}", f"/img/{child}/plate.jpg"):
        assert anon.get(page, follow_redirects=False).status_code == 404, page
        assert viewer.get(page, follow_redirects=False).status_code == 404, page
        assert client.get(page, follow_redirects=False).status_code != 404, page
    # Any excluded face is kept from visitors by direct link, as a hidden one is. It is
    # nobody's but an admin's in any case: a face that is not a police face is shown to no one else.
    assert anon.get(f"/event/{blurred}").status_code == 404
    assert viewer.get(f"/event/{blurred}").status_code == 404
    assert client.get(f"/event/{blurred}").status_code == 200


@pytest.mark.usefixtures("cameras")
def test_faces_attached_or_put_back_by_hand_are_still_age_screened(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    _set_min_age(sessions, 0)
    named = _seen(client, agent_headers, jobs, CHILD)
    client.post(f"/face/{named}/assign", data={"new_name": "Sam Small"})
    assert _face(sessions, named).quality_override
    # A child's sighting matched someone and left an exemplar; it was then detached by hand.
    loose = _seen(client, agent_headers, jobs, CHILD)
    matched_id = _face(sessions, loose).identity_id
    assert matched_id is not None
    with sessions() as session:
        session.add(
            Embedding(
                identity_id=matched_id,
                vector=np.zeros(512, dtype=np.float32).tolist(),
                source="event",
                source_key=_face_key(loose),
                model_version="test",
                age_checked=True,
            )
        )
        session.commit()
    client.post(f"/face/{loose}/assign", data={"identity_id": ""})
    assert _face(sessions, loose).identity_id is None

    assert _save(client, "18").status_code == 303
    for event_id in (named, loose):
        match = _face(sessions, event_id)
        assert (match.identity_id, match.quality_reason) == (None, "child")
        assert not match.quality_override
    with sessions() as session:
        assert not set(session.scalars(select(Embedding.source_key))) & {
            _face_key(named),
            _face_key(loose),
        }

    # Lowered under their age, both go back to be matched, though one was attached by hand.
    assert _save(client, "5").status_code == 303
    assert {_face(sessions, e).status for e in (named, loose)} == {"pending"}


@pytest.mark.usefixtures("cameras")
def test_a_face_put_back_after_the_age_check_stays_and_can_be_enrolled(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    young_adult = _seen(client, agent_headers, jobs, CHILD)  # the model says 8; the admin knows
    client.post(f"/face/{young_adult}/include", data={"back": "/faces/excluded"})
    client.post(f"/face/{young_adult}/assign", data={"new_name": "Ari Adult"})
    match = _face(sessions, young_adult)
    assert (match.age_override, match.quality_reason) == (True, None)
    assert _save(client, "18").status_code == 303
    assert _face(sessions, young_adult).identity_id is not None  # left alone
    client.post(f"/event/{young_adult}/exemplar")
    assert jobs.enroll(match.identity_id, _face_key(young_adult), source="event")


@pytest.mark.usefixtures("cameras")
def test_a_face_excluded_as_a_childs_is_not_attached_until_it_is_put_back(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    child = _seen(client, agent_headers, jobs, CHILD)
    other = _seen(client, agent_headers, jobs, ADULT)
    # Attached as it is, the next rescreen would take it out again without a word.
    refused = client.post(f"/face/{child}/assign", data={"new_name": "Sam Small"})
    assert refused.status_code == 400
    assert "Show on timeline" in refused.text
    merged = client.post(f"/face/{child}/assign", data={"identity_id": f"face:{other}"})
    assert merged.status_code == 400
    match = _face(sessions, child)
    assert (match.identity_id, match.quality_reason, match.age_override) == (None, "child", False)
    with sessions() as session:
        assert session.query(Identity).filter(Identity.first_name == "Sam").count() == 0

    # Put back by an admin who judges it an adult's, it attaches and stays attached.
    client.post(f"/face/{child}/include", data={"back": "/faces/excluded"})
    assert (
        client.post(
            f"/face/{child}/assign", data={"new_name": "Sam Small"}, follow_redirects=False
        ).status_code
        == 303
    )
    jobs.consolidate()
    match = _face(sessions, child)
    assert match.identity_id is not None
    assert (match.quality_reason, match.age_override) == (None, True)


@pytest.mark.usefixtures("cameras")
def test_a_refused_photo_is_explained_on_the_identity_page(
    client: httpx.Client, settings: Settings, sessions: sessionmaker[Session], jobs: FaceJobs
) -> None:
    with sessions() as session:
        identity = Identity(id=uuid.uuid7(), kind="enrolled", first_name="Nora")
        session.add(identity)
        session.commit()
        identity_id = identity.id
    _put(settings, f"enroll/{identity_id}/child.jpg", _picture(CHILD))
    assert not jobs.enroll(identity_id, f"enroll/{identity_id}/child.jpg")
    page = client.get(f"/identity/{identity_id}").text
    assert "looks like a child&#39;s (age about 8, youngest allowed 18)" in page
    # Sending more photos clears it, for their own verdict.
    client.post(
        f"/identity/{identity_id}",
        files=[("photos", ("a.jpg", _picture(ADULT), "image/jpeg"))],
        data={"first_name": "Nora"},
    )
    with sessions() as session:
        refreshed = session.get(Identity, identity_id)
        assert refreshed is not None
        assert refreshed.enroll_note == ""


@pytest.mark.usefixtures("cameras")
def test_enrollment_photos_from_before_the_check_are_screened(
    client: httpx.Client, settings: Settings, sessions: sessionmaker[Session], jobs: FaceJobs
) -> None:
    with sessions() as session:
        identity = Identity(id=uuid.uuid7(), kind="enrolled", first_name="Nora")
        session.add(identity)
        for name in ("child", "adult"):
            session.add(
                Embedding(
                    identity_id=identity.id,
                    vector=np.zeros(512, dtype=np.float32).tolist(),
                    source="enroll",
                    source_key=f"enroll/{identity.id}/{name}.jpg",
                    model_version="test",
                )
            )
        session.commit()
        identity_id = identity.id
    _put(settings, f"enroll/{identity_id}/child.jpg", _picture(CHILD))
    _put(settings, f"enroll/{identity_id}/adult.jpg", _picture(ADULT))

    assert jobs.consolidate().children == 1
    with sessions() as session:
        left = session.execute(select(Embedding.source_key, Embedding.age_checked)).all()
        assert left == [(f"enroll/{identity_id}/adult.jpg", True)]
    assert _stored(settings) == {f"enroll/{identity_id}/adult.jpg"}  # the child's photo went too
    assert "looks like a child" in client.get(f"/identity/{identity_id}").text
    assert jobs.consolidate().children == 0


@pytest.mark.usefixtures("cameras")
def test_with_the_quality_filter_off_ages_still_leave_faces_to_be_measured(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    with sessions() as session:
        facefilter.face_filter(session).enabled = False
        queries.set_face_clustering(session, "front-gate", False)  # left unattached
        session.commit()
    blurred = _person_event(client, agent_headers, _picture(ADULT, smear=31))
    _match(jobs, blurred)
    with sessions() as session:
        session.execute(update(FaceMatch).values(quality={}))  # as before either check
        session.commit()
    jobs.consolidate()
    assert _face(sessions, blurred).quality == {"age": 35}  # aged, though the filter is off
    with sessions() as session:
        facefilter.face_filter(session).enabled = True
        session.commit()
    assert jobs.consolidate().excluded == 1
    assert _face(sessions, blurred).quality_reason == "blurry"


@pytest.mark.usefixtures("cameras")
def test_with_the_quality_filter_off_a_lost_rematch_is_picked_up(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    with sessions() as session:
        facefilter.face_filter(session).enabled = False
        session.commit()
    child = _seen(client, agent_headers, jobs, CHILD)
    with sessions() as session:
        facefilter.face_filter(session).min_age = 5
        assert facefilter.rescreen_faces(session)  # its job is never sent
        session.commit()
    assert _face(sessions, child).status == "pending"
    jobs.consolidate()
    match = _face(sessions, child)
    assert (match.status, match.quality_reason) == ("new", None)


@pytest.mark.usefixtures("cameras", "jobs")  # the limits the fake's faces clear
def test_a_face_without_an_age_is_not_marked_as_aged(
    client: httpx.Client,
    agent_headers: dict[str, str],
    settings: Settings,
    sessions: sessionmaker[Session],
) -> None:
    ageless = FaceJobs(sessions, Storage(settings.s3_bucket), FaceEmbedder(AgelessEmbedder()))
    seen = _person_event(client, agent_headers, _picture(CHILD))
    _match(ageless, seen)
    assert "age" not in _face(sessions, seen).quality
    with sessions() as session:
        assert facefilter.unaged_faces(session)  # still waiting for an age
    assert ageless.screen_ages() == 0
    assert "age" not in _face(sessions, seen).quality
