"""Tests for images: a visitor is sent the bytes under a daily limit, an account a presigned URL."""

from __future__ import annotations

import io
import uuid
from datetime import datetime

import boto3
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.admission import Lane
from api.images import DAY_S, VISITOR_CACHE_S, ImageBudget
from api.storage import Fetched, event_key
from api.users import VIEW_ONLY_HEADER
from tests.api.conftest import BUCKET
from tests.api.helpers import police_plate
from tests.api.test_agent_api import CAMERAS, EVENT

JPEG = b"\xff\xd8" + b"frame" * 200
"""1002 bytes standing in for a frame."""


def _sighting(client: httpx.Client, headers: dict[str, str], *, stored: bool = True) -> str:
    """A police plate's sighting with its crop and frame in the bucket (or, not ``stored``, not).

    A police plate, since a visitor is sent the pictures of police sightings only.
    """
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=headers)
    police_plate(client)
    event_id = str(uuid.uuid7())
    started = datetime.fromisoformat(str(EVENT["started_at"]))
    keys = {n: event_key("front-gate", started, event_id, n) for n in ("plate.jpg", "frame.jpg")}
    body = {**EVENT, "event_id": event_id, "hotlist_hits": [], "keys": keys}
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    if stored:
        for key in keys.values():
            boto3.client("s3").put_object(Bucket=BUCKET, Key=key, Body=JPEG)
    return event_id


def test_a_visitor_is_sent_the_image_and_never_a_link_to_the_bucket(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    for name in ("plate.jpg", "frame.jpg"):
        seen = anon.get(f"/img/{event_id}/{name}", follow_redirects=False)
        assert seen.status_code == 200, name
        assert seen.content == JPEG
        assert seen.headers["content-type"] == "image/jpeg"
        assert seen.headers["cache-control"] == f"private, max-age={VISITOR_CACHE_S}"
        assert "location" not in seen.headers
    # Nothing a visitor is shown names the bucket or carries a signature.
    for url in ("/timeline", f"/event/{event_id}", "/plate/995GX8"):
        page = anon.get(url).text
        assert f"/img/{event_id}/plate.jpg" in page
        for leak in ("amazonaws", BUCKET, "X-Amz-", "crops/front-gate"):
            assert leak not in page, (url, leak)

    # An account is still redirected to a presigned URL, as before.
    account = client.get(f"/img/{event_id}/frame.jpg", follow_redirects=False)
    assert account.status_code == 302
    assert "X-Amz-Signature" in account.headers["location"]


def test_visitor_images_stop_at_the_days_limit_and_accounts_are_not_limited(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    now = [100 * DAY_S + 6 * 3600.0]  # 06:00 UTC
    budget = ImageBudget(2 * len(JPEG), address_share=1, clock=lambda: now[0])
    app.state.visitor_images.budget = budget

    for _ in range(2):
        assert anon.get(f"/img/{event_id}/frame.jpg").status_code == 200
    assert budget.spent == 2 * len(JPEG)
    refused = anon.get(f"/img/{event_id}/frame.jpg")
    assert refused.status_code == 429
    assert refused.headers["retry-after"] == str(18 * 3600)
    assert refused.headers["cache-control"] == "no-store"
    assert anon.get(f"/img/{event_id}/plate.jpg").status_code == 429  # crops count too
    assert budget.spent == 2 * len(JPEG)  # a refusal reads nothing from the bucket
    # Nor is anything looked up: an event that does not exist is refused the same.
    assert anon.get(f"/img/{uuid.uuid7()}/frame.jpg").status_code == 429
    # Pages still load, and an account still gets its link.
    assert anon.get("/timeline").status_code == 200
    assert client.get(f"/img/{event_id}/frame.jpg", follow_redirects=False).status_code == 302

    now[0] += 18 * 3600  # the next UTC day
    assert anon.get(f"/img/{event_id}/frame.jpg").status_code == 200


def test_a_missing_or_hidden_image_is_a_404_for_a_visitor(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    gone = _sighting(client, agent_headers, stored=False)
    assert anon.get(f"/img/{gone}/frame.jpg").status_code == 404
    assert anon.get(f"/img/{gone}/annotated.jpg").status_code == 404  # no such key on the event
    assert anon.get(f"/img/{uuid.uuid7()}/frame.jpg").status_code == 404
    assert anon.get(f"/img/{gone}/other.jpg").status_code == 404

    hidden = _sighting(client, agent_headers)
    assert anon.get(f"/img/{hidden}/frame.jpg").status_code == 200
    client.post("/plate/995GX8/rule", data={"kind": "ignore"}, follow_redirects=False)
    assert anon.get(f"/img/{hidden}/frame.jpg").status_code == 404
    assert app.state.visitor_images.budget.spent == len(JPEG)  # only the one that was sent


def test_a_bucket_failure_tells_a_visitor_nothing_about_the_bucket(
    app: FastAPI,
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_id = _sighting(client, agent_headers)

    def broken(key: str, if_none_match: str | None = None) -> Fetched:
        raise TimeoutError(f"could not reach {BUCKET} for {key} ({if_none_match})")

    monkeypatch.setattr(app.state.storage, "fetch", broken)
    failed = anon.get(f"/img/{event_id}/frame.jpg")
    assert failed.status_code == 502
    assert failed.json() == {"detail": "image unavailable"}
    assert failed.headers["cache-control"] == "no-store"
    assert app.state.visitor_images.budget.spent == 0


def test_the_days_limit_comes_from_the_settings(app: FastAPI) -> None:
    assert app.state.visitor_images.budget.bytes_per_day == 20_000_000_000


def test_one_address_cannot_spend_the_whole_days_limit(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    budget = ImageBudget(10 * len(JPEG), address_share=0.2)
    app.state.visitor_images.budget = budget

    for _ in range(2):
        assert anon.get(f"/img/{event_id}/frame.jpg").status_code == 200
    refused = anon.get(f"/img/{event_id}/frame.jpg")
    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) > 0
    # Everyone else still has the rest of the day's allowance.
    assert budget.spent == 2 * len(JPEG)
    assert budget.retry_after("198.51.100.7") == 0


def test_a_copy_the_browser_still_holds_is_not_sent_or_counted_again(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    first = anon.get(f"/img/{event_id}/frame.jpg")
    etag = first.headers["etag"]
    assert etag.startswith('"')
    budget = app.state.visitor_images.budget
    assert budget.spent == len(JPEG)

    again = anon.get(f"/img/{event_id}/frame.jpg", headers={"If-None-Match": etag})
    assert again.status_code == 304
    assert again.content == b""
    assert again.headers["etag"] == etag
    assert again.headers["cache-control"] == f"private, max-age={VISITOR_CACHE_S}"
    assert budget.spent == len(JPEG)

    # Another copy, or something that is not an ETag, gets the image.
    for held in ('"0123456789abcdef0123456789abcdef"', "*", 'W/"x", "y"'):
        other = anon.get(f"/img/{event_id}/frame.jpg", headers={"If-None-Match": held})
        assert (other.status_code, other.content) == (200, JPEG), held
    # A hidden sighting's image is gone even for a browser that holds it.
    client.post("/plate/995GX8/rule", data={"kind": "ignore"}, follow_redirects=False)
    hidden = anon.get(f"/img/{event_id}/frame.jpg", headers={"If-None-Match": etag})
    assert hidden.status_code == 404


def test_an_account_away_from_home_is_a_visitor(
    app: FastAPI, client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    away = {VIEW_ONLY_HEADER: "1"}

    # No presigned URL, which the bucket would refuse there, and the bytes count.
    seen = client.get(f"/img/{event_id}/frame.jpg", headers=away, follow_redirects=False)
    assert seen.status_code == 200
    assert seen.content == JPEG
    assert "location" not in seen.headers
    assert app.state.visitor_images.budget.spent == len(JPEG)
    # What is hidden from visitors is hidden from the session too.
    client.post("/plate/995GX8/rule", data={"kind": "ignore"}, follow_redirects=False)
    assert client.get(f"/img/{event_id}/frame.jpg", headers=away).status_code == 404
    assert client.get(f"/img/{event_id}/frame.jpg", follow_redirects=False).status_code == 302


def test_a_spent_limit_still_tells_a_browser_its_copy_is_good(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    etag = anon.get(f"/img/{event_id}/frame.jpg").headers["etag"]
    budget = ImageBudget(1, address_share=1)
    budget.spend(1)
    app.state.visitor_images.budget = budget

    assert anon.get(f"/img/{event_id}/frame.jpg").status_code == 429
    kept = anon.get(f"/img/{event_id}/frame.jpg", headers={"If-None-Match": etag})
    assert kept.status_code == 304
    assert kept.headers["etag"] == etag
    # Naming some other copy gets no bytes out of a spent allowance.
    other = anon.get(f"/img/{event_id}/frame.jpg", headers={"If-None-Match": '"0123abcd"'})
    assert other.status_code == 429
    assert other.content != JPEG
    assert budget.spent == 1


def test_a_made_up_cookie_away_from_home_does_not_get_past_the_limit(
    app: FastAPI, anon: httpx.Client
) -> None:
    app.state.visitor_images.budget = ImageBudget(0)
    nothing = f"/img/{uuid.uuid7()}/frame.jpg"  # 404 if it were looked up
    forged = {"Cookie": "lechuza_session=x"}
    assert anon.get(nothing, headers={**forged, VIEW_ONLY_HEADER: "1"}).status_code == 429
    # At home a cookie is taken at its word and the request is looked up.
    assert anon.get(nothing, headers=forged).status_code == 404


def test_one_address_fills_only_its_part_of_the_image_lane(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    app.state.gate.images_per_address = 0
    crowded = anon.get(f"/img/{event_id}/frame.jpg")
    assert crowded.status_code == 429
    assert "retry-after" in crowded.headers
    app.state.gate.images_per_address = 1
    for _ in range(3):  # one at a time is fine: a finished read is forgotten
        assert anon.get(f"/img/{event_id}/frame.jpg").status_code == 200


def test_reading_the_bucket_holds_no_page_slot(
    app: FastAPI,
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_id = _sighting(client, agent_headers)
    app.state.gate.ui_lane = Lane(slots=1, max_waiting=0)
    during: list[int] = []

    def slow(_key: str, _if_none_match: str | None = None) -> Fetched:
        # While the bucket is being read, the only page slot is free for a page.
        during.append(TestClient(app, base_url="http://test").get("/timeline").status_code)
        return Fetched('"abc"', len(JPEG), io.BytesIO(JPEG))

    monkeypatch.setattr(app.state.storage, "fetch", slow)
    assert anon.get(f"/img/{event_id}/frame.jpg").content == JPEG
    assert during == [200]


def test_image_reads_queue_in_their_own_lane_and_past_it_are_refused(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _sighting(client, agent_headers)
    app.state.gate.image_lane = Lane(slots=0, max_waiting=0)
    busy = anon.get(f"/img/{event_id}/frame.jpg")
    assert busy.status_code == 503
    assert "retry-after" in busy.headers
    assert anon.get("/timeline").status_code == 200  # pages are unaffected
