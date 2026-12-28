"""Tests for timeline thumbnails: a small copy of the annotated frame, made and kept by the API."""

from __future__ import annotations

import io
import uuid
from datetime import datetime

import boto3
import httpx
from fastapi import FastAPI
from PIL import Image

from api.admission import RateLimiter
from api.images import THUMB_WIDTH, VISITOR_CACHE_S, ImageBudget, ThumbCache
from api.storage import event_key
from tests.api.conftest import BUCKET
from tests.api.helpers import police_plate
from tests.api.test_agent_api import CAMERAS, EVENT


def _frame(width: int = 2560, height: int = 1440) -> bytes:
    """A real JPEG the size of the front gate's frames, noisy enough to have some weight."""
    image = Image.effect_noise((width, height), 64).convert("RGB")
    out = io.BytesIO()
    image.save(out, "JPEG", quality=90)
    return out.getvalue()


FRAME = _frame()


def _sighting(
    client: httpx.Client, headers: dict[str, str], names: tuple[str, ...] = ("annotated.jpg",)
) -> str:
    """A police plate's sighting with the named frames in the bucket.

    A police plate, since a visitor is sent the pictures of police sightings only.
    """
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=headers)
    police_plate(client)
    event_id = str(uuid.uuid7())
    started = datetime.fromisoformat(str(EVENT["started_at"]))
    keys = {n: event_key("front-gate", started, event_id, n) for n in ("plate.jpg", *names)}
    body = {**EVENT, "event_id": event_id, "hotlist_hits": [], "keys": keys}
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    for name, key in keys.items():
        body = b"\xff\xd8" if name == "plate.jpg" else FRAME
        boto3.client("s3").put_object(Bucket=BUCKET, Key=key, Body=body)
    return event_id


def _size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as image:
        return image.size


def test_a_timeline_card_shows_a_thumbnail_and_links_the_full_frame(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    for http in (client, anon):
        page = http.get("/timeline").text
        assert f'<img src="/img/{event_id}/thumb.jpg"' in page
        assert f'href="/img/{event_id}/frame.jpg"' in page
        assert f'src="/img/{event_id}/annotated.jpg"' not in page


def test_a_visitor_is_sent_a_small_thumbnail_and_only_its_bytes_count(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    seen = anon.get(f"/img/{event_id}/thumb.jpg")
    assert seen.status_code == 200
    assert seen.headers["content-type"] == "image/jpeg"
    assert seen.headers["cache-control"] == f"private, max-age={VISITOR_CACHE_S}"
    assert _size(seen.content) == (THUMB_WIDTH, THUMB_WIDTH * 1440 // 2560)
    assert len(seen.content) * 5 < len(FRAME)
    assert app.state.visitor_images.budget.spent == len(seen.content)


def test_an_account_is_sent_the_thumbnail_uncounted(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    seen = client.get(f"/img/{event_id}/thumb.jpg", follow_redirects=False)
    assert seen.status_code == 200
    assert "location" not in seen.headers
    assert _size(seen.content)[0] == THUMB_WIDTH
    assert app.state.visitor_images.budget.spent == 0


def test_a_thumbnail_is_made_once_and_a_held_copy_is_not_sent_again(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    first = anon.get(f"/img/{event_id}/thumb.jpg")
    etag = first.headers["etag"]
    assert etag.endswith(f'-t{THUMB_WIDTH}"')
    thumbs = app.state.visitor_images.thumbs
    assert thumbs.size == len(first.content)

    # Kept in memory: the same bytes even with the bucket's copy gone.
    boto3.client("s3").delete_object(
        Bucket=BUCKET,
        Key=event_key(
            "front-gate",
            datetime.fromisoformat(str(EVENT["started_at"])),
            event_id,
            "annotated.jpg",
        ),
    )
    assert anon.get(f"/img/{event_id}/thumb.jpg").content == first.content

    held = anon.get(f"/img/{event_id}/thumb.jpg", headers={"If-None-Match": etag})
    assert held.status_code == 304
    assert held.headers["etag"] == etag
    assert app.state.visitor_images.budget.spent == 2 * len(first.content)


def test_a_held_thumbnail_is_checked_against_the_bucket_once_forgotten(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    etag = anon.get(f"/img/{event_id}/thumb.jpg").headers["etag"]
    # A restart, say: nothing kept, and today's allowance spent. The frame is
    # unchanged, so the browser is told so without a byte read or counted.
    app.state.visitor_images.thumbs = ThumbCache()
    app.state.visitor_images.budget = ImageBudget(0)
    held = anon.get(f"/img/{event_id}/thumb.jpg", headers={"If-None-Match": etag})
    assert held.status_code == 304
    assert held.headers["etag"] == etag
    assert app.state.visitor_images.thumbs.size == 0
    # Without a held copy, a spent allowance sends nothing.
    assert anon.get(f"/img/{event_id}/thumb.jpg").status_code == 429


def test_a_sighting_without_an_annotated_frame_gets_a_thumbnail_of_the_plain_one(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers, names=("frame.jpg",))
    assert _size(anon.get(f"/img/{event_id}/thumb.jpg").content)[0] == THUMB_WIDTH


def test_a_hidden_sightings_thumbnail_is_a_404_for_a_visitor(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    assert anon.get(f"/img/{event_id}/thumb.jpg").status_code == 200
    client.post("/plate/995GX8/rule", data={"kind": "ignore"}, follow_redirects=False)
    assert anon.get(f"/img/{event_id}/thumb.jpg").status_code == 404
    assert anon.get(f"/img/{uuid.uuid7()}/thumb.jpg").status_code == 404


def test_a_frame_that_is_not_an_image_is_a_502_that_names_nothing(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    started = datetime.fromisoformat(str(EVENT["started_at"]))
    key = event_key("front-gate", started, event_id, "annotated.jpg")
    boto3.client("s3").put_object(Bucket=BUCKET, Key=key, Body=b"not a jpeg")
    broken = anon.get(f"/img/{event_id}/thumb.jpg")
    assert broken.status_code == 502
    assert broken.headers["cache-control"] == "no-store"
    assert BUCKET not in broken.text


def test_a_frame_that_cannot_be_decoded_is_read_from_the_bucket_once(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    started = datetime.fromisoformat(str(EVENT["started_at"]))
    key = event_key("front-gate", started, event_id, "annotated.jpg")
    boto3.client("s3").put_object(Bucket=BUCKET, Key=key, Body=FRAME[: len(FRAME) // 2])
    assert anon.get(f"/img/{event_id}/thumb.jpg").status_code == 502
    # Gone from the bucket now: a second read would be a 404, not a 502.
    boto3.client("s3").delete_object(Bucket=BUCKET, Key=key)
    for http in (anon, client):
        again = http.get(f"/img/{event_id}/thumb.jpg")
        assert again.status_code == 502
        assert again.headers["cache-control"] == "no-store"
    assert app.state.visitor_images.budget.spent == 0


def test_a_kept_thumbnail_is_sent_without_waiting_in_the_image_lane(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    first = anon.get(f"/img/{event_id}/thumb.jpg")
    assert first.status_code == 200
    # No reads allowed in the lane at all: only what memory holds can be sent.
    app.state.gate.images_per_address = 0
    assert anon.get(f"/img/{event_id}/thumb.jpg").content == first.content
    assert client.get(f"/img/{event_id}/thumb.jpg").content == first.content
    held = anon.get(f"/img/{event_id}/thumb.jpg", headers={"If-None-Match": first.headers["etag"]})
    assert held.status_code == 304
    assert anon.get(f"/img/{_sighting(client, agent_headers)}/thumb.jpg").status_code == 429


def test_making_a_visitors_thumbnail_is_limited_like_a_full_frame(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    first, second, third = (_sighting(client, agent_headers) for _ in range(3))
    app.state.gate.frame_rate = RateLimiter(burst=1, per_second=0.0)
    assert anon.get(f"/img/{first}/thumb.jpg").status_code == 200
    refused = anon.get(f"/img/{second}/thumb.jpg")
    assert refused.status_code == 429
    assert "retry-after" in refused.headers
    # One already made costs no read, and an account's are not limited.
    assert anon.get(f"/img/{first}/thumb.jpg").status_code == 200
    assert client.get(f"/img/{third}/thumb.jpg").status_code == 200
    assert anon.get(f"/img/{third}/thumb.jpg").status_code == 200


def test_asking_whether_held_thumbnails_are_still_good_spends_no_frame_reads(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    etag = anon.get(f"/img/{event_id}/thumb.jpg").headers["etag"]
    # A restart: nothing kept, and one frame read left to this address.
    app.state.visitor_images.thumbs = ThumbCache()
    app.state.gate.frame_rate = RateLimiter(burst=1, per_second=0.0)
    for _ in range(3):
        held = anon.get(f"/img/{event_id}/thumb.jpg", headers={"If-None-Match": etag})
        assert held.status_code == 304
    # The one read is still there for a thumbnail that has to be made.
    assert anon.get(f"/img/{event_id}/thumb.jpg").status_code == 200
    assert anon.get(f"/img/{_sighting(client, agent_headers)}/thumb.jpg").status_code == 429


def test_a_spent_allowance_with_a_stale_held_copy_reads_and_shrinks_nothing(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    app.state.visitor_images.budget = ImageBudget(0)
    stale = f'"0123456789abcdef-t{THUMB_WIDTH}"'
    refused = anon.get(f"/img/{event_id}/thumb.jpg", headers={"If-None-Match": stale})
    assert refused.status_code == 429
    assert app.state.visitor_images.thumbs.size == 0


def test_deleting_a_sighting_drops_its_thumbnail(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    assert anon.get(f"/img/{event_id}/thumb.jpg").status_code == 200
    assert app.state.visitor_images.thumbs.size > 0
    deleted = client.post(f"/event/{event_id}/delete", follow_redirects=False)
    assert deleted.status_code == 303
    assert app.state.visitor_images.thumbs.size == 0


def test_a_thumbnail_of_the_plain_frame_is_not_called_annotated(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    plain = _sighting(client, agent_headers, names=("frame.jpg",))
    annotated = _sighting(client, agent_headers)
    page = client.get("/timeline").text
    assert f'src="/img/{plain}/thumb.jpg" loading="lazy" alt="frame"' in page
    assert f'src="/img/{annotated}/thumb.jpg" loading="lazy" alt="annotated frame"' in page
