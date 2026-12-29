"""Tests for face hot list alerts: owed by the worker, handed to the camera's edge, acknowledged."""

# pylint: disable=redefined-outer-name,unused-argument,unused-import
from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import boto3
import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from api import facealerts
from api.auth import hash_key
from api.db import make_engine, make_session_factory
from api.models import Agent, Camera, FaceAlert
from api.settings import Settings
from api.storage import event_key
from tests.api.conftest import BUCKET
from tests.api.helpers import new_identity
from tests.api.test_agent_api import CAMERAS, EVENT
from tests.api.test_faces import _crop, jobs  # noqa: F401
from worker.face import FaceJobs, purge_expired_identities

OTHER_AGENT = {"X-Agent-Key": "another-agents-key"}


def _sighting(
    client: httpx.Client,
    headers: dict[str, str],
    marker: int,
    *,
    ago: timedelta = timedelta(minutes=2),
    camera: str = "front-gate",
) -> tuple[str, str]:
    """Report a person whose face crop is ``marker``'s, seen ``ago``; returns its id and key."""
    event_id = str(uuid.uuid7())
    at = datetime.now(tz=UTC) - ago
    key = event_key(camera, at, event_id, "face.jpg")
    boto3.client("s3").put_object(Bucket=BUCKET, Key=key, Body=_crop(marker))
    body = {
        **EVENT,
        "event_id": event_id,
        "camera_id": camera,
        "started_at": at.isoformat(),
        "ended_at": (at + timedelta(seconds=3)).isoformat(),
        "kind": "person",
        "plate": None,
        "reads": [],
        "hotlist_hits": [],
        "face": {"box": {"x1": 1000, "y1": 400, "x2": 1100, "y2": 520}, "score": 0.9, "size": 100},
        "keys": {"face.jpg": key},
    }
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return event_id, key


def _enrolled(client: httpx.Client, embeds: FaceJobs, marker: int, **fields: str) -> str:
    """A person in the gallery whose face is ``marker``'s, from an enrollment photo."""
    identity = new_identity(client, **fields)
    key = f"enroll/{identity}/{uuid.uuid7()}.jpg"
    boto3.client("s3").put_object(Bucket=BUCKET, Key=key, Body=_crop(marker))
    assert embeds.enroll(uuid.UUID(identity), key)
    return identity


def _list(client: httpx.Client, identity: str, name: str) -> None:
    saved = client.post(f"/identity/{identity}", data={"hotlist": name}, follow_redirects=False)
    assert saved.status_code == 303


def _owed(client: httpx.Client, headers: dict[str, str]) -> list[dict[str, object]]:
    answer = client.get("/v1/agent/face-hits", headers=headers)
    assert answer.status_code == 200
    hits: list[dict[str, object]] = answer.json()["hits"]
    return hits


def _ack(client: httpx.Client, headers: dict[str, str], *event_ids: str) -> int:
    answer = client.post(
        "/v1/agent/face-hits/ack", json={"event_ids": list(event_ids)}, headers=headers
    )
    assert answer.status_code == 200
    marked: int = answer.json()["acknowledged"]
    return marked


@pytest.fixture
def worker(jobs: FaceJobs) -> FaceJobs:  # noqa: F811
    """The face worker of ``tests.api.test_faces``, with its fake embedder."""
    return jobs


@pytest.fixture
def listed(client: httpx.Client, agent_headers: dict[str, str], worker: FaceJobs) -> str:
    """Pat, enrolled with face 10 and on the face hot list ``zeta``; the camera is registered."""
    assert client.post(
        "/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers
    ).is_success
    pat = _enrolled(client, worker, 10, first_name="Pat", last_name="Roe")
    _list(client, pat, "zeta")
    return pat


def test_a_matched_face_on_a_hot_list_is_handed_to_the_cameras_edge_until_acknowledged(
    client: httpx.Client, agent_headers: dict[str, str], worker: FaceJobs, listed: str
) -> None:
    assert not _owed(client, agent_headers)
    event_id, key = _sighting(client, agent_headers, 10)
    assert not _owed(client, agent_headers)  # not matched yet: nothing is owed
    assert worker.match(uuid.UUID(event_id), key).status == "matched"

    (hit,) = _owed(client, agent_headers)
    assert hit["event_id"] == event_id
    assert (hit["hotlist"], hit["person"]) == ("zeta", "Pat Roe")
    assert (hit["camera_id"], hit["camera_name"]) == ("front-gate", "Front gate")
    assert hit["location"] == CAMERAS[0]["location"]["description"]  # type: ignore[index]
    assert float(str(hit["similarity"])) > 0.99
    assert datetime.fromisoformat(str(hit["seen_at"])) > datetime.now(tz=UTC) - timedelta(hours=1)
    # Offered again until the edge says it queued it.
    assert [h["event_id"] for h in _owed(client, agent_headers)] == [event_id]
    assert _ack(client, agent_headers, event_id) == 1
    assert not _owed(client, agent_headers)
    assert _ack(client, agent_headers, event_id, str(uuid.uuid7())) == 0  # once, and only its own
    # Matching the same sighting again owes nothing more.
    assert worker.match(uuid.UUID(event_id), key).status == "matched"
    assert not _owed(client, agent_headers)
    # The hit is on the admin's page too.
    assert f"/event/{event_id}" in client.get("/hits").text


def test_no_alert_is_owed_for_someone_off_the_lists_an_old_sighting_or_a_hand_attached_face(
    client: httpx.Client, agent_headers: dict[str, str], worker: FaceJobs, listed: str
) -> None:
    # Someone else, enrolled and on no list.
    _enrolled(client, worker, 20, first_name="Sam")
    event_id, key = _sighting(client, agent_headers, 20)
    assert worker.match(uuid.UUID(event_id), key).status == "matched"
    # Pat, but seen two hours ago: an edge that was offline sends its backlog late.
    event_id, key = _sighting(client, agent_headers, 10, ago=timedelta(hours=2))
    assert worker.match(uuid.UUID(event_id), key).status == "matched"
    # A face nobody matched, attached to Pat by an admin: the admin was there.
    event_id, key = _sighting(client, agent_headers, 30)
    assert worker.match(uuid.UUID(event_id), key).status == "unknown"
    attached = client.post(
        f"/face/{event_id}/assign", data={"identity_id": listed}, follow_redirects=False
    )
    assert attached.status_code == 303
    assert not _owed(client, agent_headers)


def test_a_person_in_view_is_one_alert_until_the_cooldown_ends(
    client: httpx.Client,
    agent_headers: dict[str, str],
    worker: FaceJobs,
    listed: str,
    settings: Settings,
) -> None:
    first, key = _sighting(client, agent_headers, 10)
    assert worker.match(uuid.UUID(first), key).status == "matched"
    again, key = _sighting(client, agent_headers, 10, ago=timedelta(minutes=1))
    assert worker.match(uuid.UUID(again), key).status == "matched"
    assert [h["event_id"] for h in _owed(client, agent_headers)] == [first]

    # Once the first alert is older than the cooldown, the next sighting owes one.
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        alert = session.get(FaceAlert, uuid.UUID(first))
        assert alert is not None
        alert.created_at -= facealerts.COOLDOWN + timedelta(seconds=1)
        session.commit()
    later, key = _sighting(client, agent_headers, 10, ago=timedelta(seconds=5))
    assert worker.match(uuid.UUID(later), key).status == "matched"
    assert [h["event_id"] for h in _owed(client, agent_headers)] == [first, later]


def test_an_alert_is_not_sent_for_someone_taken_off_the_list_or_after_an_hour(
    client: httpx.Client,
    agent_headers: dict[str, str],
    worker: FaceJobs,
    listed: str,
    settings: Settings,
) -> None:
    event_id, key = _sighting(client, agent_headers, 10)
    assert worker.match(uuid.UUID(event_id), key).status == "matched"
    assert len(_owed(client, agent_headers)) == 1
    # Off the list before the edge asked: nothing to send. Back on, under the list's new name.
    _list(client, listed, "")
    assert not _owed(client, agent_headers)
    _list(client, listed, "omega")
    assert [h["hotlist"] for h in _owed(client, agent_headers)] == ["omega"]
    # Not collected within the hour, it is never sent.
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        alert = session.get(FaceAlert, uuid.UUID(event_id))
        assert alert is not None
        alert.created_at -= facealerts.MAX_AGE
        session.commit()
    assert not _owed(client, agent_headers)


def test_an_unnamed_person_on_a_hot_list_is_kept_until_they_are_taken_off_it(
    client: httpx.Client, agent_headers: dict[str, str], worker: FaceJobs, settings: Settings
) -> None:
    assert client.post(
        "/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers
    ).is_success
    grouped = client.post(
        "/cameras/front-gate/cluster", data={"enabled": "1"}, follow_redirects=False
    )
    assert grouped.status_code == 303
    # Two strangers the worker gave a label to. One is put on a list, unnamed.
    first, key = _sighting(client, agent_headers, 10)
    stranger = worker.match(uuid.UUID(first), key)
    other, other_key = _sighting(client, agent_headers, 20)
    passer = worker.match(uuid.UUID(other), other_key)
    assert (stranger.status, passer.status) == ("new", "new")
    assert "unless named" in client.get(f"/identity/{stranger.identity_id}").text
    _list(client, str(stranger.identity_id), "zeta")

    # Neither is seen for a month. Only the one off the lists is forgotten.
    sessions = make_session_factory(make_engine(settings.database_url))
    a_month_on = datetime.now(tz=UTC) + timedelta(days=30)
    assert purge_expired_identities(sessions, a_month_on) == 1
    assert client.get(f"/identity/{passer.identity_id}").status_code == 404
    page = client.get(f"/identity/{stranger.identity_id}")
    assert page.status_code == 200
    assert "kept while on a hot list" in page.text
    assert "not while on a hot list" in page.text  # the exemplar's own date
    assert "unless named" not in page.text
    assert '<span class="stat">expires ' not in client.get("/identities").text
    # So the next sighting is still theirs, and its alert is owed.
    again, key = _sighting(client, agent_headers, 10)
    assert worker.match(uuid.UUID(again), key).identity_id == stranger.identity_id
    assert [h["event_id"] for h in _owed(client, agent_headers)] == [again]

    # Off the list, the rule for every unnamed face holds again: a week from the last sighting.
    _list(client, str(stranger.identity_id), "")
    assert "unless named" in client.get(f"/identity/{stranger.identity_id}").text
    assert purge_expired_identities(sessions, datetime.now(tz=UTC) + timedelta(days=6)) == 0
    assert purge_expired_identities(sessions, a_month_on) == 1
    assert client.get(f"/identity/{stranger.identity_id}").status_code == 404


def test_an_alert_goes_to_the_agent_that_runs_the_camera(
    client: httpx.Client,
    agent_headers: dict[str, str],
    worker: FaceJobs,
    listed: str,
    settings: Settings,
) -> None:
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        session.add(Agent(id="other", name="other", api_key_hash=hash_key("another-agents-key")))
        session.commit()
    event_id, key = _sighting(client, agent_headers, 10)
    assert worker.match(uuid.UUID(event_id), key).status == "matched"

    # Another agent is told nothing of it and cannot mark it sent.
    assert not _owed(client, OTHER_AGENT)
    assert _ack(client, OTHER_AGENT, event_id) == 0
    assert [h["event_id"] for h in _owed(client, agent_headers)] == [event_id]
    # Neither endpoint answers without an agent's key.
    assert client.get("/v1/agent/face-hits").status_code == 401
    assert client.post("/v1/agent/face-hits/ack", json={"event_ids": []}).status_code == 401
    assert client.get("/v1/agent/face-hits", headers={"X-Agent-Key": "nope"}).status_code == 403


def test_an_alert_on_a_shared_camera_goes_to_the_agent_running_it_now(
    client: httpx.Client,
    agent_headers: dict[str, str],
    worker: FaceJobs,
    listed: str,
    settings: Settings,
) -> None:
    sessions = make_session_factory(make_engine(settings.database_url))

    def run_by(runner: str | None) -> None:
        with sessions() as session:
            camera = session.get(Camera, "front-gate")
            assert camera is not None
            camera.agent_id, camera.runner_id = None, runner
            session.commit()

    with sessions() as session:
        camera = session.get(Camera, "front-gate")
        assert camera is not None
        first = camera.agent_id
        session.add(Agent(id="other", name="other", api_key_hash=hash_key("another-agents-key")))
        session.commit()
    assert first is not None
    event_id, key = _sighting(client, agent_headers, 10)
    assert worker.match(uuid.UUID(event_id), key).status == "matched"

    # Any agent may run the camera, but only the one that does is told or can mark it sent.
    run_by(first)
    assert [h["event_id"] for h in _owed(client, agent_headers)] == [event_id]
    assert not _owed(client, OTHER_AGENT)
    assert _ack(client, OTHER_AGENT, event_id) == 0
    # The other agent takes the camera over, and the alert still owed with it.
    run_by("other")
    assert not _owed(client, agent_headers)
    assert [h["event_id"] for h in _owed(client, OTHER_AGENT)] == [event_id]
    # Nobody runs it: whoever asks first sends it, rather than nobody.
    run_by(None)
    assert [h["event_id"] for h in _owed(client, agent_headers)] == [event_id]
    assert _ack(client, OTHER_AGENT, event_id) == 1
    assert not _owed(client, agent_headers)


def test_deleting_the_sighting_takes_its_alert_with_it(
    client: httpx.Client,
    agent_headers: dict[str, str],
    worker: FaceJobs,
    listed: str,
) -> None:
    event_id, key = _sighting(client, agent_headers, 10)
    assert worker.match(uuid.UUID(event_id), key).status == "matched"
    assert len(_owed(client, agent_headers)) == 1
    deleted = client.post(f"/event/{event_id}/delete", follow_redirects=False)
    assert deleted.status_code == 303
    assert not _owed(client, agent_headers)


@pytest.fixture
def alembic_cfg(database_url: str) -> Iterator[Config]:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.downgrade(cfg, "base")
    yield cfg
    command.downgrade(cfg, "base")


def test_migration_0032_adds_the_alerts_table_and_takes_it_away(
    alembic_cfg: Config, database_url: str
) -> None:
    command.upgrade(alembic_cfg, "0031")
    engine = create_engine(database_url)
    tables = "SELECT table_name FROM information_schema.tables WHERE table_name = 'face_alert'"
    with engine.connect() as conn:
        assert conn.execute(text(tables)).first() is None
    command.upgrade(alembic_cfg, "0032")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM face_alert")).scalar() == 0
    command.downgrade(alembic_cfg, "0031")
    with engine.connect() as conn:
        assert conn.execute(text(tables)).first() is None
    engine.dispose()
