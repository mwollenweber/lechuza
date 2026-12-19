"""Tests for the face quality filter: exclusion, review, and the admin's limits."""

# pylint: disable=redefined-outer-name,too-many-locals

from __future__ import annotations

import uuid

import httpx
import numpy as np
import pytest
from numpy.typing import NDArray
from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from api import facefilter, queries
from api.db import make_engine, make_session_factory
from api.models import Camera, Embedding, FaceMatch, Identity
from api.settings import Settings
from api.storage import Storage
from tests.api.test_agent_api import CAMERAS
from tests.api.test_faces import _face_key, _match, _person_event, _unit
from vision.faces import FaceEmbedder
from vision.image import blur, encode_jpeg
from worker.face import FaceJobs


class BrightnessEmbedder:
    """Tells people apart by how bright the picture is; counts what it is asked to embed."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, crop: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        self.calls += 1
        person = round(float(crop.mean()) / 50) * 50
        if person == 200:  # a face turned away: the model makes little of it
            return 0.5 * _unit(9)
        return {100: _unit(1), 150: _unit(2)}.get(person)


def _picture(person: int, *, side: int = 120, smear: int = 0) -> bytes:
    """A textured face picture of ``person`` (its brightness), optionally blurred."""
    rng = np.random.default_rng(person)
    image = rng.integers(person - 40, person + 40, size=(side, side, 3)).astype(np.uint8)
    return encode_jpeg(blur(image, smear) if smear else image, quality=95)


@pytest.fixture
def sessions(settings: Settings) -> sessionmaker[Session]:
    return make_session_factory(make_engine(settings.database_url))


@pytest.fixture
def embedder() -> BrightnessEmbedder:
    return BrightnessEmbedder()


@pytest.fixture
def jobs(
    settings: Settings, sessions: sessionmaker[Session], embedder: BrightnessEmbedder
) -> FaceJobs:
    with sessions() as session:
        # The seeded limits, but for the embedding: the fake's vectors have length 1.
        facefilter.face_filter(session).min_embedding = 0.8
        session.commit()
    return FaceJobs(sessions, Storage(settings.s3_bucket), FaceEmbedder(embedder))


def _seen(
    client: httpx.Client,
    headers: dict[str, str],
    jobs: FaceJobs,
    data: bytes | None,
) -> tuple[str, str]:
    """Report a sighting with ``data`` as its crop (none if None), run the worker on it."""
    event_id = _person_event(client, headers, data)
    return event_id, _match(jobs, event_id).status


def _face(sessions: sessionmaker[Session], event_id: str) -> FaceMatch:
    with sessions() as session:
        match = session.get(FaceMatch, uuid.UUID(event_id))
        assert match is not None
        return match


def _on(client: httpx.Client, url: str, event_id: str) -> bool:
    return f"/event/{event_id}" in client.get(url).text


def test_poor_pictures_are_excluded_from_the_timeline_and_from_matching(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
    embedder: BrightnessEmbedder,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    with sessions() as session:
        queries.set_face_clustering(session, "front-gate", True)
        session.commit()
    clear, status = _seen(client, agent_headers, jobs, _picture(100))
    assert status == "new"
    asked = embedder.calls
    blurred, status = _seen(client, agent_headers, jobs, _picture(100, smear=31))
    assert status == "low_quality"
    small, _ = _seen(client, agent_headers, jobs, _picture(100, side=40))
    assert embedder.calls == asked  # turned away before the model saw them
    turned, _ = _seen(client, agent_headers, jobs, _picture(200))
    missing, status = _seen(client, agent_headers, jobs, None)
    assert status == "no_face"

    reasons = {
        e: _face(sessions, e).quality_reason for e in (clear, blurred, small, turned, missing)
    }
    assert reasons == {
        clear: None,
        blurred: "blurry",
        small: "small",
        turned: "unclear",
        missing: "no_face",
    }
    assert _face(sessions, small).quality["side"] == 40
    assert _face(sessions, turned).quality["embedding"] == 0.5
    with sessions() as session:
        # The blurred picture is of the same person, and was not matched to them.
        assert session.query(Identity).count() == 1
        assert session.query(Embedding).count() == 1
    for page in ("/timeline", "/timeline?kind=person", "/camera/front-gate", "/identities", "/"):
        assert _on(client, page, clear) or page == "/identities"
        for excluded in (blurred, small, turned, missing):
            assert not _on(client, page, excluded), (page, excluded)
    assert not _on(client, "/timeline?show=hidden", blurred)

    review = client.get("/faces/excluded").text
    assert all(f"/event/{e}" in review for e in (blurred, small, turned, missing))
    assert f"/event/{clear}" not in review
    assert "sharpness" in review
    only_small = client.get("/faces/excluded?reason=small").text
    assert f"/event/{small}" in only_small
    assert f"/event/{blurred}" not in only_small
    assert "kept off the timeline: blurry" in client.get(f"/event/{blurred}").text
    assert jobs.consolidate().excluded == 0  # nothing left to measure


def test_an_admin_reviews_exclusions_and_adjusts_the_limits(
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    clear, _ = _seen(client, agent_headers, jobs, _picture(100))
    blurred, _ = _seen(client, agent_headers, jobs, _picture(150, smear=31))
    soft, _ = _seen(client, agent_headers, jobs, _picture(150, smear=31))
    missing, _ = _seen(client, agent_headers, jobs, None)
    assert anon.get("/faces/excluded", follow_redirects=False).status_code == 303
    assert "excluded faces" not in anon.get("/").text
    assert "excluded faces" in client.get("/").text

    # One picture is put back by hand: shown as an unknown face, and not matched.
    shown = client.post(f"/face/{soft}/include", follow_redirects=False)
    assert shown.headers["location"] == "/faces/excluded"
    assert _on(client, "/timeline", soft)
    assert _on(client, "/identities", soft)
    assert not _on(client, "/faces/excluded", soft)
    match = _face(sessions, soft)
    assert (match.status, match.identity_id, match.quality_override) == ("unknown", None, True)

    def save(**limits: str) -> httpx.Response:
        form = {
            "enabled": "true",
            "min_side": "64",
            "min_sharpness": "140",
            "min_embedding": "0.8",
            "exclude_no_face": "true",
            **limits,
        }
        form = {k: v for k, v in form.items() if v}
        return client.post("/faces/excluded/limits", data=form, follow_redirects=False)

    # Stricter: the clear face fails at once, from its stored measurements.
    assert save(min_sharpness="90000").status_code == 303
    assert _face(sessions, clear).quality_reason == "blurry"
    assert not _on(client, "/timeline", clear)
    assert _on(client, "/timeline", soft)  # put back by hand: the filter leaves it alone
    # Looser: it comes back, and the blurred one goes back to the worker to be matched.
    assert save(min_sharpness="0").status_code == 303
    assert _on(client, "/timeline", clear)
    assert _face(sessions, blurred).status == "pending"
    assert "being checked again" in client.get("/faces/excluded").text
    jobs.consolidate()  # the queued job was lost (no queue here): the next pass matches it
    match = _face(sessions, blurred)
    assert (match.status, match.quality_reason) == ("unknown", None)
    assert _on(client, "/timeline", blurred)
    # Faces without a face are a setting of their own, and the whole filter can be turned off.
    assert not _on(client, "/timeline", missing)
    assert save(exclude_no_face="").status_code == 303
    assert _on(client, "/timeline", missing)
    assert save(min_sharpness="90000", enabled="").status_code == 303
    assert _on(client, "/timeline", clear)
    assert "Nothing excluded" in client.get("/faces/excluded").text

    for bad in ({"min_sharpness": "sharp"}, {"min_side": "-1"}, {"min_embedding": "500"}):
        page = save(**bad)
        assert page.status_code == 200
        assert "must be" in page.text
    with sessions() as session:
        assert facefilter.face_filter(session).min_sharpness == 90000


def test_attaching_an_excluded_face_by_hand_brings_it_back(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    blurred, _ = _seen(client, agent_headers, jobs, _picture(100, smear=31))
    client.post(f"/face/{blurred}/assign", data={"new_name": "Pat Courier"})
    match = _face(sessions, blurred)
    assert (match.status, match.quality_reason, match.quality_override) == ("assigned", None, True)
    assert _on(client, "/timeline", blurred)
    with sessions() as session:
        assert not facefilter.rescreen_faces(session)
        session.commit()
    assert _on(client, "/timeline", blurred)


def test_faces_from_before_the_filter_are_measured_unless_attached(
    client: httpx.Client,
    agent_headers: dict[str, str],
    settings: Settings,
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    with sessions() as session:
        facefilter.face_filter(session).enabled = False
        session.commit()
    clear, _ = _seen(client, agent_headers, jobs, _picture(100))
    blurred, status = _seen(client, agent_headers, jobs, _picture(150, smear=31))
    assert status == "unknown"  # the filter is off
    known, _ = _seen(client, agent_headers, jobs, _picture(150, smear=31))
    gone, _ = _seen(client, agent_headers, jobs, _picture(150, smear=31))
    client.post(f"/face/{known}/assign", data={"new_name": "Pat Courier"})
    with sessions() as session:
        # As the worker left faces before it measured them.
        session.execute(update(FaceMatch).values(quality={}, quality_override=False))
        facefilter.face_filter(session).enabled = True
        session.commit()
    Storage(settings.s3_bucket).delete([_face_key(gone)])

    assert jobs.consolidate().excluded == 1
    assert _face(sessions, blurred).quality_reason == "blurry"
    assert _face(sessions, blurred).status == "unknown"  # as it was, if the limits relent
    assert _face(sessions, clear).quality_reason is None
    assert _face(sessions, clear).quality["side"] == 120
    assert _face(sessions, known).quality == {}  # attached to someone: never revisited
    assert _face(sessions, gone).quality_reason is None  # unreadable: left alone
    assert not _on(client, "/timeline", blurred)
    assert jobs.consolidate().excluded == 0


def test_nest_cameras_have_a_sharpness_limit_of_their_own(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    blurred, status = _seen(client, agent_headers, jobs, _picture(100, smear=31))
    assert status == "low_quality"
    sharpness = _face(sessions, blurred).quality["sharpness"]
    with sessions() as session:
        limits = facefilter.face_filter(session)
        assert (limits.min_sharpness, limits.nest_min_sharpness) == (140, 60)
        assert limits.min_sharpness > sharpness
        assert facefilter.sharpness_limit(limits, "nest") == 60
        assert facefilter.sharpness_limit(limits, "dahua") == 140
        q = {"sharpness": sharpness}
        limits.nest_min_sharpness = sharpness - 1
        assert facefilter.quality_verdict(limits, "pending", q) == "blurry"
        assert facefilter.quality_verdict(limits, "pending", q, adapter="nest") is None
        session.commit()

    # Saving without the Nest field leaves it alone; the same picture from a
    # Nest camera clears the Nest limit and goes back to be matched.
    form = {"enabled": "true", "min_side": "64", "min_sharpness": "140", "min_embedding": "0.8"}

    def save() -> int:
        return client.post("/faces/excluded/limits", data=form, follow_redirects=False).status_code

    assert save() == 303
    with sessions() as session:
        assert facefilter.face_filter(session).nest_min_sharpness == sharpness - 1
        session.execute(update(Camera).where(Camera.id == "front-gate").values(adapter="nest"))
        session.commit()
    assert "Least sharpness, Nest" in client.get("/faces/excluded").text
    assert save() == 303
    assert _face(sessions, blurred).status == "pending"
    jobs.consolidate()
    assert _face(sessions, blurred).quality_reason is None
    assert _on(client, "/timeline", blurred)

    # A Nest limit out of range is refused like the others.
    page = client.post("/faces/excluded/limits", data={**form, "nest_min_sharpness": "-5"})
    assert "Nest sharpness must be" in page.text


def test_earthcam_cameras_have_a_sharpness_limit_of_their_own(
    client: httpx.Client,
    agent_headers: dict[str, str],
    sessions: sessionmaker[Session],
    jobs: FaceJobs,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    blurred, status = _seen(client, agent_headers, jobs, _picture(100, smear=31))
    assert status == "low_quality"
    sharpness = _face(sessions, blurred).quality["sharpness"]
    with sessions() as session:
        limits = facefilter.face_filter(session)
        assert limits.earthcam_min_sharpness == 40
        assert facefilter.sharpness_limit(limits, "earthcam") == 40
        assert facefilter.sharpness_limit(limits, "nest") == limits.nest_min_sharpness
        assert facefilter.sharpness_limit(limits, "dahua") == limits.min_sharpness
        limits.earthcam_min_sharpness = sharpness + 1
        q = {"sharpness": sharpness}
        assert facefilter.quality_verdict(limits, "pending", q, adapter="earthcam") == "blurry"
        session.commit()

    # Saving without the EarthCam field leaves it alone.
    form = {"enabled": "true", "min_side": "64", "min_sharpness": "140", "min_embedding": "0.8"}

    def save(**extra: str) -> int:
        data = {**form, **extra}
        return client.post("/faces/excluded/limits", data=data, follow_redirects=False).status_code

    assert save() == 303
    with sessions() as session:
        assert facefilter.face_filter(session).earthcam_min_sharpness == sharpness + 1
        session.execute(update(Camera).where(Camera.id == "front-gate").values(adapter="earthcam"))
        session.commit()

    # The page offers the field, and each row shows the limit that applied to it.
    page = client.get("/faces/excluded").text
    assert "Least sharpness, EarthCam" in page
    assert f"(limit {sharpness + 1:g})" in page

    # Lowered to half the picture's sharpness, the picture goes back to be matched.
    assert save(earthcam_min_sharpness=f"{sharpness / 2:g}") == 303
    with sessions() as session:
        assert facefilter.face_filter(session).earthcam_min_sharpness == pytest.approx(
            sharpness / 2, rel=1e-5
        )
    assert _face(sessions, blurred).status == "pending"
    jobs.consolidate()
    assert _face(sessions, blurred).quality_reason is None
    assert _on(client, "/timeline", blurred)

    # An EarthCam limit out of range is refused like the others.
    page = client.post("/faces/excluded/limits", data={**form, "earthcam_min_sharpness": "-5"})
    assert "EarthCam sharpness must be" in page.text
