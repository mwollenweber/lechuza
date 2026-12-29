"""Tests for person events, identities, and the face worker's handlers."""

# pylint: disable=redefined-outer-name,too-many-locals,unused-argument

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import boto3
import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from api import facefilter
from api.db import make_engine, make_session_factory
from api.models import Camera, Embedding, Event, FaceMatch, Identity
from api.settings import Settings
from api.storage import Storage, event_key
from tests.api.conftest import BUCKET
from tests.api.test_agent_api import CAMERAS, EVENT
from vision.faces import FaceEmbedder
from vision.image import encode_jpeg
from worker.face import (
    ConsolidateResult,
    FaceJobs,
    MatchResult,
    RetryLater,
    purge_expired_identities,
)

JPEG = encode_jpeg(np.zeros((120, 120, 3), dtype=np.uint8))


def _unit(seed: int) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


class KeyedEmbedder:
    """Returns a fixed vector per crop content: crops encode which person they are."""

    def __init__(self) -> None:
        self.by_pixel = {10: _unit(1), 20: _unit(2), 30: _unit(3), 50: _unit(1)}

    def embed(self, crop: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        marker = int(crop[crop.shape[0] // 2, crop.shape[1] // 2, 0])
        if marker == 40:  # a face too unclear to trust: a short vector
            return 0.5 * _unit(4)
        if marker == 50 and crop.shape[0] == 120:  # found only once the crop is padded
            return None
        return self.by_pixel.get(marker)


def _face_key(event_id: str, camera: str = "front-gate") -> str:
    """Where /uploads puts a face crop for an event that ``_person_event`` posted."""
    return event_key(camera, datetime.fromisoformat(str(EVENT["started_at"])), event_id, "face.jpg")


def _person_event(
    client: httpx.Client,
    headers: dict[str, str],
    crop: bytes | None = None,
    camera: str = "front-gate",
) -> str:
    """Post a person sighting; ``crop``, if given, is stored as its face crop."""
    event_id = str(uuid.uuid7())
    if crop is not None:
        boto3.client("s3").put_object(
            Bucket=BUCKET,
            Key=_face_key(event_id, camera),
            Body=crop,
        )
    frame = event_key(
        camera, datetime.fromisoformat(str(EVENT["started_at"])), event_id, "frame.jpg"
    )
    body = {
        **EVENT,
        "event_id": event_id,
        "camera_id": camera,
        "kind": "person",
        "plate": None,
        "reads": [],
        "hotlist_hits": [],
        "face": {"box": {"x1": 1000, "y1": 400, "x2": 1100, "y2": 520}, "score": 0.9, "size": 100},
        "keys": {"face.jpg": _face_key(event_id, camera), "frame.jpg": frame},
    }
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return event_id


def _match(jobs: FaceJobs, event_id: str) -> MatchResult:
    """Run the worker's match job on a sighting's own crop, as the queue would."""
    return jobs.match(uuid.UUID(event_id), _face_key(event_id))


def _crop(marker: int) -> bytes:
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    image[:, :, 0] = marker
    return encode_jpeg(image, quality=100)


@pytest.fixture
def jobs(settings: Settings) -> FaceJobs:
    sessions = make_session_factory(make_engine(settings.database_url))
    storage = Storage(settings.s3_bucket)
    with sessions() as session:
        # These crops are flat colours and the fake's vectors have length 1: neither
        # would clear the quality filter's limits (see test_face_quality.py).
        limits = facefilter.face_filter(session)
        limits.min_sharpness = limits.min_embedding = 0
        limits.exclude_no_face = False
        session.commit()
    return FaceJobs(
        sessions, storage, FaceEmbedder(KeyedEmbedder()), threshold=0.45, unknown_retention_days=7
    )


def _put(settings: Settings, key: str, data: bytes) -> None:
    boto3.client("s3").put_object(Bucket=settings.s3_bucket, Key=key, Body=data)


def test_person_event_creates_pending_match_and_unknown_is_discarded(
    client: httpx.Client, agent_headers: dict[str, str], settings: Settings, jobs: FaceJobs
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = _person_event(client, agent_headers, _crop(10))
    page = client.get("/timeline").text
    assert "unknown face" in page
    assert "pending" in page
    result = _match(jobs, event_id)
    assert result.status == "unknown"
    assert result.identity_id is None
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        assert session.query(Identity).count() == 0  # no embedding kept: clustering is off
        match = session.get(FaceMatch, uuid.UUID(event_id))
        assert match is not None
        assert match.status == "unknown"
        assert match.model_version.startswith("buffalo_l")
    gallery = client.get("/identities").text
    assert "Unmatched faces" not in gallery  # one list: the face is an unknown identity row
    assert f"Unknown {event_id[-4:].upper()}" in gallery
    assert f"/face/{event_id}/assign" in gallery


def test_clustering_groups_repeat_faces_and_names_stick(
    client: httpx.Client, agent_headers: dict[str, str], settings: Settings, jobs: FaceJobs
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        session.get(Camera, "front-gate").face_cluster_unknowns = True  # type: ignore[union-attr]
        session.commit()
    first = _match(jobs, _person_event(client, agent_headers, _crop(10)))
    assert first.status == "new"
    assert first.identity_id is not None
    second = _match(jobs, _person_event(client, agent_headers, _crop(10)))
    assert second.status == "matched"
    assert second.identity_id == first.identity_id
    assert second.similarity is not None
    assert second.similarity > 0.99
    other = _match(jobs, _person_event(client, agent_headers, _crop(20)))
    assert other.status == "new"
    assert other.identity_id != first.identity_id

    page = client.get("/identities").text
    assert page.count("(unnamed)") == 2
    profile = client.get(f"/identity/{first.identity_id}").text
    assert "2 sightings" in profile
    assert "unless named" in profile
    saved = client.post(
        f"/identity/{first.identity_id}",
        data={
            "first_name": "Mail",
            "last_name": "Carrier",
            "phone": "555-0100",
            "email": "m@example.test",
            "notes": "weekday mornings",
        },
        follow_redirects=False,
    )
    assert saved.status_code == 303
    profile = client.get(f"/identity/{first.identity_id}").text
    assert "Mail Carrier" in profile
    assert "555-0100" in profile
    assert "m@example.test" in profile
    assert "weekday mornings" in profile
    assert "unless named" not in profile  # a named identity no longer expires
    assert "Mail Carrier" in client.get("/timeline?show=all").text

    # Merge the second identity into the first: its sighting moves, it is gone.
    merged = client.post(
        f"/identity/{other.identity_id}/merge",
        data={"into": str(first.identity_id)},
        follow_redirects=False,
    )
    assert merged.status_code == 303
    assert "3 sightings" in client.get(f"/identity/{first.identity_id}").text
    assert client.get(f"/identity/{other.identity_id}").status_code == 404

    # A wrong match can be detached by hand; deleting the identity unlinks the rest.
    sightings = client.get(f"/identity/{first.identity_id}").text
    event_id = sightings.split("/face/")[1].split("/")[0]
    client.post(f"/face/{event_id}/assign", data={"identity_id": "", "back": "/identities"})
    assert "2 sightings" in client.get(f"/identity/{first.identity_id}").text
    deleted = client.post(f"/identity/{first.identity_id}/delete", follow_redirects=False)
    assert deleted.status_code == 303
    with sessions() as session:
        assert session.query(Identity).count() == 0
        statuses = {m.status for m in session.query(FaceMatch).all()}
        assert statuses == {"unlinked", "unknown"}


def test_merge_any_identities_and_unclaimed_faces(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str], settings: Settings
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    a, b, c = (_person_event(client, agent_headers) for _ in range(3))
    page = client.get("/identities").text
    assert f'value="face:{a}" form="merge"' in page
    assert 'form="merge"' not in anon.get("/identities").text

    # Two unclaimed faces become one new unnamed identity.
    merged = client.post(
        "/identities/merge", data={"pick": [f"face:{a}", f"face:{b}"]}, follow_redirects=False
    )
    assert merged.status_code == 303
    grouped = uuid.UUID(merged.headers["location"].rsplit("/", 1)[1])
    assert "2 sightings" in client.get(f"/identity/{grouped}").text

    # A named person, an unnamed group and a loose face: the named one survives.
    pat = client.post(
        "/identities/new", data={"first_name": "Pat", "last_name": "Smith"}, follow_redirects=False
    )
    pat_id = uuid.UUID(pat.headers["location"].rsplit("/", 1)[1])
    merged = client.post(
        "/identities/merge",
        data={"pick": [f"identity:{grouped}", f"face:{c}", f"identity:{pat_id}"]},
        follow_redirects=False,
    )
    assert merged.headers["location"] == f"/identity/{pat_id}"
    assert "3 sightings" in client.get(f"/identity/{pat_id}").text
    assert client.get(f"/identity/{grouped}").status_code == 404
    assert f"face:{c}" not in client.get("/identities").text

    # Fewer than two, junk, or a visitor: refused.
    assert (
        client.post("/identities/merge", data={"pick": [f"identity:{pat_id}"]}).status_code == 400
    )
    assert client.post("/identities/merge", data={"pick": ["face:x", "nope:1"]}).status_code == 400
    refused = anon.post(
        "/identities/merge",
        data={"pick": [f"identity:{pat_id}", f"face:{a}"]},
        follow_redirects=False,
    )
    assert refused.headers["location"].startswith("/login")

    # Merging an enrolled person into an expiring auto identity keeps it for good.
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        auto = Identity(
            id=uuid.uuid7(), kind="auto", expires_at=datetime.now(UTC) + timedelta(days=7)
        )
        session.add(auto)
        session.commit()
        auto_id = auto.id
    client.post(f"/identity/{pat_id}/merge", data={"into": str(auto_id)})
    with sessions() as session:
        kept = session.get(Identity, auto_id)
        assert kept is not None
        assert kept.kind == "enrolled"
        assert kept.expires_at is None
        assert kept.name == "Pat Smith"


def test_same_person_dropdown_offers_unclaimed_faces(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    a, b, c = (_person_event(client, agent_headers) for _ in range(3))
    page = client.get("/identities").text
    assert f'<option value="face:{b}">Unknown {b[-4:].upper()}' in page
    assert f'<option value="face:{b}">' in client.get(f"/event/{a}").text
    assert f'<option value="face:{b}">' in client.get("/timeline?kind=person").text

    # Picking another unclaimed face in a face's dropdown makes them one identity.
    paired = client.post(
        f"/face/{a}/assign",
        data={"identity_id": f"face:{b}", "back": "/identities"},
        follow_redirects=False,
    )
    assert paired.headers["location"] == "/identities"
    page = client.get("/identities").text
    assert f'value="face:{a}"' not in page
    assert f'value="face:{b}"' not in page
    identity_id = page.split('href="/identity/')[1].split('"')[0]
    profile = client.get(f"/identity/{identity_id}").text
    assert "2 sightings" in profile

    # An identity's page can take in an unclaimed face too.
    assert f'<option value="face:{c}">' in profile
    took = client.post(
        f"/identity/{identity_id}/merge", data={"into": f"face:{c}"}, follow_redirects=False
    )
    assert took.headers["location"] == f"/identity/{identity_id}"
    assert "3 sightings" in client.get(f"/identity/{identity_id}").text
    assert client.post(f"/face/{a}/assign", data={"identity_id": f"face:{a}"}).status_code == 400


def test_hide_faces_and_people(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    a, b, c = (_person_event(client, agent_headers) for _ in range(3))
    faces = client.get("/timeline?kind=person").text
    assert f'formaction="/face/{a}/hide"' in faces
    assert f'formaction="/face/{a}/hide"' not in anon.get("/timeline?kind=person").text

    # An unattached face: only that sighting is hidden.
    hid = client.post(
        f"/face/{a}/hide",
        data={"hidden": "true", "back": "/timeline?kind=person"},
        follow_redirects=False,
    )
    assert hid.headers["location"] == "/timeline?kind=person"
    shown = client.get("/timeline?kind=person&show=all").text
    assert f'id="{a}"' not in shown
    assert f'id="{b}"' in shown
    assert f'value="face:{a}"' not in client.get("/identities").text
    hidden_view = client.get("/timeline?kind=person&show=hidden").text
    assert f'id="{a}"' in hidden_view
    assert f'id="{b}"' not in hidden_view
    assert "Unhide" in hidden_view
    assert "this face is hidden" in client.get(f"/event/{a}").text

    # An attached face: the whole person, including later sightings.
    pat = (
        client.post("/identities/new", data={"first_name": "Pat"}, follow_redirects=False)
        .headers["location"]
        .rsplit("/", 1)[1]
    )
    client.post(f"/face/{c}/assign", data={"identity_id": pat})
    client.post(f"/face/{c}/hide", data={"hidden": "true"})
    d = _person_event(client, agent_headers)
    client.post(f"/face/{d}/assign", data={"identity_id": pat})
    shown = client.get("/timeline?kind=person&show=all").text
    assert f'id="{c}"' not in shown
    assert f'id="{d}"' not in shown
    assert "hidden" in client.get("/identities").text
    profile = client.get(f"/identity/{pat}").text
    assert "Unhide" in profile
    assert "2 sightings" in profile  # the profile still lists them

    # Undo both ways.
    client.post(f"/identity/{pat}/hidden", data={"hidden": "false"})
    client.post(f"/face/{a}/hide", data={"hidden": "false"})
    shown = client.get("/timeline?kind=person&show=all").text
    assert all(f'id="{e}"' in shown for e in (a, b, c, d))
    assert client.post(f"/face/{uuid.uuid7()}/hide", data={"hidden": "true"}).status_code == 400
    refused = anon.post(f"/face/{b}/hide", data={"hidden": "true"}, follow_redirects=False)
    assert refused.headers["location"].startswith("/login")


def test_enrollment_photos_embed_and_match(
    client: httpx.Client, agent_headers: dict[str, str], settings: Settings, jobs: FaceJobs
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    created = client.post(
        "/identities/new",
        data={"first_name": "Nora", "last_name": "Neighbour", "consent_note": "asked 2026-11-05"},
        files=[
            ("photos", ("a.jpg", _crop(30), "image/jpeg")),
            ("photos", ("b.jpg", _crop(30), "image/jpeg")),
            ("photos", ("c.txt", b"nope", "text/plain")),
        ],
        follow_redirects=False,
    )
    assert created.status_code == 303
    identity_id = created.headers["location"].rsplit("/", 1)[-1]
    keys = [
        o["Key"]
        for o in boto3.client("s3").list_objects_v2(Bucket=settings.s3_bucket).get("Contents", [])
    ]
    enroll_keys = [k for k in keys if k.startswith(f"enroll/{identity_id}/")]
    assert len(enroll_keys) == 2
    for key in enroll_keys:
        assert jobs.enroll(uuid.UUID(identity_id), key)
    assert jobs.enroll(uuid.UUID(identity_id), enroll_keys[0])  # idempotent
    assert "2 exemplars" in client.get(f"/identity/{identity_id}").text
    result = _match(jobs, _person_event(client, agent_headers, _crop(30)))
    assert result.status == "matched"
    assert str(result.identity_id) == identity_id
    assert "Nora Neighbour" in client.get("/timeline?show=all").text
    assert client.post("/identities/new", data={"first_name": "  "}).status_code == 400


def test_expired_auto_identities_are_purged(settings: Settings, jobs: FaceJobs) -> None:
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        old = Identity(
            id=uuid.uuid7(), kind="auto", expires_at=datetime.now(tz=UTC) - timedelta(days=1)
        )
        kept = Identity(id=uuid.uuid7(), kind="auto", first_name="Known", expires_at=None)
        # On a face hot list: past its date, and held for as long as it is listed.
        listed = Identity(
            id=uuid.uuid7(),
            kind="auto",
            hotlist="zeta",
            expires_at=datetime.now(tz=UTC) - timedelta(days=30),
        )
        session.add_all([old, kept, listed])
        session.commit()
        listed_id = listed.id
    assert purge_expired_identities(sessions) == 1
    with sessions() as session:
        assert sorted((i.name, i.hotlist) for i in session.query(Identity).all()) == [
            ("", "zeta"),
            ("Known", ""),
        ]
        # Taken off the list, it goes at the next purge like any unnamed face past its date.
        session.get(Identity, listed_id).hotlist = ""  # type: ignore[union-attr]
        session.commit()
    assert purge_expired_identities(sessions) == 1
    with sessions() as session:
        assert [i.name for i in session.query(Identity).all()] == ["Known"]
    del jobs


def test_match_handles_missing_crop_and_unknown_job(
    settings: Settings, jobs: FaceJobs, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = _person_event(client, agent_headers)
    assert _match(jobs, event_id).status == "no_face"
    assert jobs.handle({"type": "nope"}) is None
    with pytest.raises(RetryLater):
        jobs.match(uuid.uuid7(), "crops/x.jpg")


def test_faces_show_on_the_timeline_with_filter_and_attach(
    client: httpx.Client, agent_headers: dict[str, str], settings: Settings, jobs: FaceJobs
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = _person_event(client, agent_headers, _crop(10))
    everything = client.get("/timeline").text
    assert 'class="card event person"' in everything
    assert "unknown face" in everything
    assert "same person as" in everything
    assert "Not a plate" not in everything.split('id="' + event_id + '"')[1].split("</section>")[0]
    faces_only = client.get("/timeline?kind=person&show=all").text
    assert 'class="card event person"' in faces_only
    assert "995GXB" not in faces_only
    vehicles_only = client.get("/timeline?kind=vehicle&show=all").text
    assert 'class="card event person"' not in vehicles_only
    assert "unknown face" in client.get("/").text
    named = client.post(
        f"/face/{event_id}/assign",
        data={"new_name": "Pat Courier", "back": "/timeline?show=all"},
        follow_redirects=False,
    )
    assert named.status_code == 303
    page = client.get("/timeline?show=all").text
    assert "Pat Courier" in page
    assert "nobody attached" not in page.split('id="' + event_id + '"')[1].split("</section>")[0]
    # The crop opens the sighting's own page with its management actions.
    assert f'href="/event/{event_id}"' in page
    detail = client.get(f"/event/{event_id}").text
    assert "Face sighting" in detail
    assert "Detach from Pat Courier" in detail
    assert "Use as exemplar" in detail
    assert "Delete this sighting" in detail
    assert client.post(f"/event/{event_id}/exemplar", follow_redirects=False).status_code == 303
    assert client.get(f"/event/{uuid.uuid7()}").status_code == 404
    assert event_id in client.get("/timeline").text  # verified faces stay on the timeline
    assert event_id not in client.get("/timeline?show=unlabeled").text
    assert "Pat Courier" in client.get("/camera/front-gate?kind=person&show=all").text


def test_delete_face_sighting_and_exemplar(
    client: httpx.Client, agent_headers: dict[str, str], settings: Settings, jobs: FaceJobs
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        session.get(Camera, "front-gate").face_cluster_unknowns = True  # type: ignore[union-attr]
        session.commit()
    first_id = _person_event(client, agent_headers, _crop(10))
    first = _match(jobs, first_id)
    second_id = _person_event(client, agent_headers, _crop(10))
    _match(jobs, second_id)
    profile = client.get(f"/identity/{first.identity_id}").text
    assert "2 sightings" in profile
    assert profile.count('title="bad picture') == 2
    assert "Delete face" in client.get("/timeline?kind=person&show=all").text

    # Deleting the sighting removes the event, its S3 objects and the exemplar built from it.
    gone = client.post(
        f"/event/{first_id}/delete",
        data={"back": f"/identity/{first.identity_id}"},
        follow_redirects=False,
    )
    assert gone.status_code == 303
    assert gone.headers["location"] == f"/identity/{first.identity_id}"
    keys = {
        o["Key"]
        for o in boto3.client("s3").list_objects_v2(Bucket=settings.s3_bucket).get("Contents", [])
    }
    assert _face_key(first_id) not in keys
    assert _face_key(second_id) in keys
    profile = client.get(f"/identity/{first.identity_id}").text
    assert "1 sighting" in profile
    with sessions() as session:
        identity = session.get(Identity, first.identity_id)
        assert identity is not None
        assert [e.source_key for e in identity.embeddings] == []  # the only exemplar came from d1
    assert client.post(f"/event/{first_id}/delete").status_code == 404

    # Exemplars can be removed on their own; enrollment photos go with them.
    created = client.post(
        "/identities/new",
        data={"first_name": "Pat"},
        files=[("photos", ("a.jpg", _crop(20), "image/jpeg"))],
        follow_redirects=False,
    )
    pat = created.headers["location"].rsplit("/", 1)[-1]
    enroll_key = next(
        k
        for k in (
            o["Key"]
            for o in boto3.client("s3").list_objects_v2(Bucket=settings.s3_bucket)["Contents"]
        )
        if k.startswith(f"enroll/{pat}/")
    )
    assert jobs.enroll(uuid.UUID(pat), enroll_key)
    page = client.get(f"/identity/{pat}").text
    assert "1 exemplar" in page
    embedding_id = page.split("/embedding/")[1].split("/")[0]
    removed = client.post(f"/embedding/{embedding_id}/delete", follow_redirects=False)
    assert removed.status_code == 303
    assert "0 exemplars" in client.get(f"/identity/{pat}").text
    keys = {
        o["Key"]
        for o in boto3.client("s3").list_objects_v2(Bucket=settings.s3_bucket).get("Contents", [])
    }
    assert enroll_key not in keys
    assert client.post("/embedding/999999/delete").status_code == 404
    assert "Delete" in client.get("/identities").text


def _near(vector: NDArray[np.float32], seed: int, similarity: float) -> NDArray[np.float32]:
    """A unit vector at the given cosine similarity to ``vector``."""
    other = _unit(seed)
    other -= float(other @ vector) * vector
    other /= np.linalg.norm(other)
    return (similarity * vector + (1 - similarity**2) ** 0.5 * other).astype(np.float32)


def _identity(
    settings: Settings, vectors: list[NDArray[np.float32]], *, sightings: int = 0, **fields: str
) -> uuid.UUID:
    """Store an identity with these exemplars and that many sightings."""
    sessions = make_session_factory(make_engine(settings.database_url))
    version = FaceEmbedder(KeyedEmbedder()).model_version
    now = datetime.now(tz=UTC)
    with sessions() as session:
        kind = fields.pop("kind", "auto")
        keep = kind == "enrolled" or bool(fields)
        identity = Identity(
            id=uuid.uuid7(),
            kind=kind,
            expires_at=None if keep else now + timedelta(days=7),
            **fields,
        )
        session.add(identity)
        session.flush()
        for vector in vectors:
            session.add(
                Embedding(
                    identity_id=identity.id,
                    vector=vector.tolist(),
                    source="event",
                    model_version=version,
                    expires_at=identity.expires_at,
                )
            )
        if sightings and session.get(Camera, "cam") is None:
            session.add(Camera(id="cam", name="cam", adapter="generic"))
            session.flush()
        for _ in range(sightings):
            event = Event(
                id=uuid.uuid7(),
                camera_id="cam",
                kind="person",
                started_at=now,
                ended_at=now,
                model_versions={},
                thresholds={},
                expires_at=now + timedelta(days=30),
            )
            session.add(event)
            session.flush()
            session.add(
                FaceMatch(
                    event_id=event.id,
                    identity_id=identity.id,
                    threshold_used=0.45,
                    model_version=version,
                    bbox={},
                    status="matched",
                )
            )
        session.commit()
        return identity.id


def test_similar_unnamed_identities_are_merged(settings: Settings, jobs: FaceJobs) -> None:
    person, stranger = _unit(1), _unit(2)
    # One person under two unknowns. Exemplar against exemplar they fall short
    # of a match (about 0.42), but the means of each pair are alike (about 0.59).
    first = _identity(settings, [_near(person, 11, 0.65), _near(person, 12, 0.65)], sightings=3)
    second = _identity(settings, [_near(person, 13, 0.65), _near(person, 14, 0.65)], sightings=1)
    other = _identity(settings, [stranger], sightings=1)
    assert jobs.merge_similar() == 1
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        assert {i.id for i in session.query(Identity).all()} == {first, other}
        assert session.get(Identity, second) is None
        kept = session.get(Identity, first)
        assert kept is not None
        assert len(kept.embeddings) == 4  # the exemplars moved with the sightings
        assert session.query(FaceMatch).filter(FaceMatch.identity_id == first).count() == 4
        assert kept.expires_at is not None  # still an unknown, still expiring
    assert jobs.merge_similar() == 0  # nothing left to do
    assert jobs.consolidate() == ConsolidateResult(retried=0, recovered=0, merged=0)


def test_unknown_folds_into_a_known_person_and_known_people_stay_apart(
    settings: Settings, jobs: FaceJobs
) -> None:
    person = _unit(1)
    unknown = _identity(settings, [_near(person, 11, 0.9)], sightings=5)
    named = _identity(settings, [_near(person, 12, 0.9)], first_name="Ada")
    twin = _identity(settings, [_near(person, 13, 0.9)], first_name="Bea", kind="enrolled")
    assert jobs.merge_similar() == 1
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        # The unknown joined a known person although it had more sightings;
        # the two known people look alike and are left for an operator.
        assert session.get(Identity, unknown) is None
        assert {i.id for i in session.query(Identity).all()} == {named, twin}
        owner = session.query(FaceMatch).filter(FaceMatch.identity_id.is_not(None)).first()
        assert owner is not None
        assert owner.identity_id in {named, twin}
        assert session.query(FaceMatch).filter(FaceMatch.identity_id.is_(None)).count() == 0
        assert all(i.expires_at is None for i in session.query(Identity).all())


def test_merge_respects_the_threshold_and_other_models(settings: Settings, jobs: FaceJobs) -> None:
    person = _unit(1)
    _identity(settings, [person])
    _identity(settings, [_near(person, 11, 0.45)])  # alike, but not highly
    assert jobs.merge_similar() == 0
    jobs.merge_threshold = 0.4
    assert jobs.merge_similar() == 1
    # Vectors from another model are not comparable and are ignored.
    sessions = make_session_factory(make_engine(settings.database_url))
    stale = _identity(settings, [person])
    with sessions() as session:
        session.query(Embedding).filter(Embedding.identity_id == stale).update(
            {"model_version": "older"}
        )
        session.commit()
    assert jobs.merge_similar() == 0


def test_faceless_sightings_are_retried_once_and_grouped(
    client: httpx.Client, agent_headers: dict[str, str], settings: Settings, jobs: FaceJobs
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        session.get(Camera, "front-gate").face_cluster_unknowns = True  # type: ignore[union-attr]
        session.commit()
    seen = _match(jobs, _person_event(client, agent_headers, _crop(10)))
    assert seen.status == "new"
    # Two sightings the worker found no face in: one crop was not readable
    # yet, the other never will be.
    late = uuid.UUID(_person_event(client, agent_headers))
    never = uuid.UUID(_person_event(client, agent_headers))
    assert _match(jobs, str(late)).status == "no_face"
    assert _match(jobs, str(never)).status == "no_face"
    _put(settings, _face_key(str(late)), _crop(10))

    # The fixture event has a fixed date, so "now" is set to it: with the real
    # clock the sightings age out of the retry window a week after that date.
    seen_at = datetime.fromisoformat(str(EVENT["started_at"]))
    assert jobs.consolidate(seen_at) == ConsolidateResult(retried=2, recovered=1, merged=0)
    with sessions() as session:
        match = session.get(FaceMatch, late)
        assert match is not None
        assert (match.status, match.identity_id) == ("matched", seen.identity_id)
        assert session.get(FaceMatch, never).status == "no_face"  # type: ignore[union-attr]
    # Each is tried once per worker process; an old sighting is not tried at all.
    assert jobs.consolidate(seen_at) == ConsolidateResult(retried=0, recovered=0, merged=0)
    fresh = FaceJobs(sessions, Storage(settings.s3_bucket), FaceEmbedder(KeyedEmbedder()))
    later = seen_at + timedelta(days=30)
    assert fresh.retry_unmatched(later) == (0, 0)
    assert fresh.retry_unmatched(seen_at) == (1, 0)


def test_tight_crops_are_padded_and_unclear_faces_are_not_matched(
    client: httpx.Client, agent_headers: dict[str, str], settings: Settings, jobs: FaceJobs
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        session.get(Camera, "front-gate").face_cluster_unknowns = True  # type: ignore[union-attr]
        session.commit()
    with sessions() as session:
        facefilter.face_filter(session).min_embedding = 0.8
        session.commit()
    clear = _match(jobs, _person_event(client, agent_headers, _crop(10)))
    # The same person, in a crop the backend only reads once it has a margin.
    tight = _match(jobs, _person_event(client, agent_headers, _crop(50)))
    assert (tight.status, tight.identity_id) == ("matched", clear.identity_id)
    blur_id = _person_event(client, agent_headers, _crop(40))
    blur = _match(jobs, blur_id)
    assert (blur.status, blur.identity_id, blur.similarity) == ("low_quality", None, None)
    with sessions() as session:
        assert session.query(Identity).count() == 1  # no identity from the unclear face
    # It is excluded for review, not listed as an unclaimed face.
    assert f"/face/{blur_id}/assign" not in client.get("/identities").text
    assert f"/face/{blur_id}/include" in client.get("/faces/excluded").text
    assert jobs.retry_unmatched() == (0, 0)  # a verdict, not a failure to retry


def test_only_an_admin_sees_the_profile_of_a_person_tagged_police(
    client: httpx.Client, anon: httpx.Client, viewer: httpx.Client
) -> None:
    profile = {
        "job": "letter carrier",
        "phone": "555-0100",
        "email": "m@example.test",
        "consent_note": "asked in person",
        "notes": "weekday mornings",
    }
    created = client.post(
        "/identities/new",
        data={"first_name": "Mail", "last_name": "Carrier", "nicknames": "Mel", **profile},
        follow_redirects=False,
    )
    identity_id = created.headers["location"].rsplit("/", 1)[-1]
    tagged = client.post(
        "/tags/add",
        data={"kind": "identity", "target": identity_id, "names": "regular"},
        follow_redirects=False,
    )
    assert tagged.status_code == 303
    pages = (f"/identity/{identity_id}", "/identities", "/tag/regular")

    # Someone who is not tagged police is in the gallery for admins and nobody else.
    for reader in (anon, viewer):
        assert reader.get(pages[0]).status_code == 404
        for path in pages[1:]:
            assert "Mail Carrier" not in reader.get(path).text, path
    tagged = client.post(
        "/tags/add",
        data={"kind": "identity", "target": identity_id, "names": "police"},
        follow_redirects=False,
    )
    assert tagged.status_code == 303

    # A visitor, and an account that is not an admin, can tell who it is and learn nothing else.
    for reader in (anon, viewer):
        for path in pages:
            page = reader.get(path).text
            assert "Mail Carrier" in page, path
            assert "Mel" in page, path
            for field, value in profile.items():
                assert value not in page, (path, field)
        assert 'name="phone"' not in reader.get(pages[0]).text

    # An admin sees the whole profile.
    page = client.get(pages[0]).text
    for field, value in profile.items():
        assert value in page, field
    for path in pages[1:]:
        assert "letter carrier" in client.get(path).text, path
