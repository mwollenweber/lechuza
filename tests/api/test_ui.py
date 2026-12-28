"""Tests for the pages: landing, labels, retention."""

from __future__ import annotations

import html
import re
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text

from api import queries, retention
from api.admission import RateLimiter
from api.settings import Settings
from api.storage import event_key
from tests.api.test_agent_api import CAMERAS, EVENT
from tests.api.test_police import POLICE


def _post_event(client: httpx.Client, headers: dict[str, str], **overrides: object) -> str:
    body = {**EVENT, "event_id": str(uuid.uuid7()), "hotlist_hits": [], **overrides}
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return str(body["event_id"])


def test_landing_page_is_navigation(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _post_event(client, agent_headers)
    page = client.get("/")
    assert page.status_code == 200
    assert 'href="/timeline"' in page.text
    assert 'href="/search"' in page.text
    assert 'href="/hits"' in page.text
    assert 'href="/camera/front-gate"' in page.text
    assert "Latest events" in page.text
    assert "<form" in page.text  # the search box
    assert 'class="event"' not in page.text  # no event cards on the landing page


def test_timeline_reads_are_collapsible_not_a_table(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    reads = [
        {"seq": i, "text": "995GXB", "ocr_confidence": 0.9, "detection_confidence": 0.8}
        for i in range(3)
    ]
    _post_event(client, agent_headers, reads=reads)
    page = client.get("/timeline").text
    assert "<details" in page
    assert "3 frame reads on this track" in page
    assert page.count("<table") == 1  # only inside the details element


def test_timeline_refreshes_itself_but_search_does_not(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _post_event(client, agent_headers)
    live = '<script src="/static/timeline.js" defer></script>'
    for url in ("/timeline", "/timeline?kind=person", "/camera/front-gate"):
        assert live in client.get(url).text, url
    assert live not in client.get("/search", params={"q": "995"}).text
    assert "setInterval(refresh" in client.get("/static/timeline.js").text


def test_a_cards_buttons_are_sent_by_the_page_so_labeling_keeps_the_readers_place(
    client: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = _post_event(client, agent_headers)
    # The script posts a card's form itself and redraws from the answer, which it takes
    # only when the server sent it to the form's own ``back``.
    script = client.get("/static/timeline.js").text
    assert "addEventListener('submit'" in script
    assert "namedItem('back')" in script
    # A refresh asked for before a post was answered is dropped, so a card just
    # labeled out of the view is not put back from the page as it was.
    assert "since !== answered" in script
    # Every card form names the page it is on, and a verdict comes back to it.
    for url in ("/timeline", "/timeline?show=all&kind=vehicle", "/camera/front-gate"):
        page = client.get(url).text
        back = re.search(r'<input type="hidden" name="back" value="([^"]+)">', page)
        assert back, url
        answer = client.post(
            "/label",
            data={"event_id": event_id, "verdict": "correct", "back": html.unescape(back[1])},
            follow_redirects=False,
        )
        assert answer.status_code == 303
        assert answer.headers["location"] == html.unescape(back[1])
        assert f'id="{event_id}"' in client.get(answer.headers["location"]).text


def test_pages_carry_a_strict_content_security_policy(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = _post_event(client, agent_headers)
    for resp in (client.get("/timeline"), anon.get("/login"), client.get("/nope")):
        policy = resp.headers["content-security-policy"]
        assert "script-src 'self';" in policy
        assert "frame-ancestors 'none'" in policy
        assert "img-src 'self' https://s3.amazonaws.com" in policy
        assert resp.headers["x-frame-options"] == "DENY"
    # Nothing the policy would block: no inline scripts or event handlers.
    pages = [
        "/",
        "/timeline",
        f"/event/{event_id}",
        "/identities",
        "/users",
        "/cameras/new",
        "/camera/front-gate/config",
    ]
    for url in pages:
        page = client.get(url).text
        assert "<script>" not in page, url
        assert not re.search(r"\son[a-z]+=", page), url
    # The page scripts need no sign-in: the sign-in page loads them too.
    script = anon.get("/static/lechuza.js")
    assert script.status_code == 200
    assert "data-confirm" in script.text or "dataset.confirm" in script.text


def test_labels_and_accuracy(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    first = _post_event(client, agent_headers)
    _post_event(client, agent_headers)
    assert "accuracy <b>n/a" in client.get("/timeline").text
    post = client.post(
        "/label",
        data={
            "event_id": first,
            "verdict": "wrong",
            "true_text": " 995gxb ",
            "back": "/timeline?show=all",
        },
        follow_redirects=False,
    )
    assert post.status_code == 303
    assert post.headers["location"] == "/timeline?show=all"
    page = client.get("/timeline?show=all").text
    assert "wrong: 995GXB" in page
    assert "accuracy <b>0%" in page
    # The Wrong editor opens on the saved correction, here and on the event page.
    assert 'name="true_text" value="995GXB"' in page
    assert 'name="true_text" value="995GXB"' in client.get(f"/event/{first}").text
    # Correct submits the editor's text too; it is not kept as a true plate.
    client.post(
        "/label",
        data={"event_id": first, "verdict": "correct", "true_text": "995GX8"},
        follow_redirects=False,
    )
    assert "correct: " not in client.get("/timeline?show=all").text
    assert "accuracy <b>100%" in client.get("/timeline?show=all").text
    assert client.get("/timeline?show=unlabeled").text.count('class="card event"') == 1
    # The default timeline keeps verified sightings; only "not a plate" moves to hidden.
    assert client.get("/timeline").text.count('class="card event"') == 2
    client.post("/label", data={"event_id": first, "verdict": "not_a_plate"})
    assert client.get("/timeline").text.count('class="card event"') == 1
    assert first in client.get("/timeline?show=hidden").text
    assert first not in client.get("/timeline?show=all").text
    assert (
        client.post(
            "/label", data={"event_id": str(uuid.uuid7()), "verdict": "correct"}
        ).status_code
        == 400
    )
    assert client.post("/label", data={"event_id": first, "verdict": "maybe"}).status_code == 400
    assert client.get("/timeline?camera=../x").status_code == 400
    assert client.get("/plate/" + "A" * 20).status_code == 400
    assert client.get("/camera/nope").status_code == 404


def test_retention_deletes_expired_events_and_objects(
    client: httpx.Client, agent_headers: dict[str, str], settings: Settings
) -> None:
    import boto3  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    s3 = boto3.client("s3")
    started = datetime.fromisoformat(str(EVENT["started_at"]))
    old_id, new_id = str(uuid.uuid7()), str(uuid.uuid7())
    old_key = event_key("front-gate", started, old_id, "plate.jpg")
    new_key = event_key("front-gate", started, new_id, "plate.jpg")
    s3.put_object(Bucket=settings.s3_bucket, Key=old_key, Body=b"x")
    s3.put_object(Bucket=settings.s3_bucket, Key=new_key, Body=b"x")
    past = (datetime.now(tz=UTC) - timedelta(days=1)).isoformat()
    future = (datetime.now(tz=UTC) + timedelta(days=1)).isoformat()
    _post_event(
        client, agent_headers, event_id=old_id, expires_at=past, keys={"plate.jpg": old_key}
    )
    kept = _post_event(
        client, agent_headers, event_id=new_id, expires_at=future, keys={"plate.jpg": new_key}
    )
    assert retention.purge(settings) == 1
    keys = {o["Key"] for o in s3.list_objects_v2(Bucket=settings.s3_bucket).get("Contents", [])}
    assert keys == {new_key}
    assert kept in client.get("/timeline?show=all").text


def _cards(page: str) -> list[str]:
    """The ids of the event cards on a page, top to bottom."""
    return re.findall(r'<section class="card event[^"]*" id="([^"]+)"', page)


def _older(page: str) -> str:
    """Where the page's "older" link goes; empty on the last page."""
    link = re.search(r'<a href="([^"]+)" rel="next">', page)
    return html.unescape(link[1]) if link else ""


def test_timelines_and_search_show_one_page_at_a_time(
    client: httpx.Client, agent_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(queries, "PAGE_SIZE", 2)
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # All five start at the same moment, so the order within and across pages falls to the id.
    ids = [_post_event(client, agent_headers) for _ in range(5)]
    for first in ("/timeline", "/camera/front-gate", "/search?q=995"):
        seen: list[list[str]] = []
        url = first
        while url:
            page = client.get(url).text
            assert ("« newest" in page) == bool(seen), url
            seen.append(_cards(page))
            url = _older(page)
        assert seen == [ids[4:2:-1], ids[2:0:-1], ids[:1]], first
    # A verdict given on a later page comes back to that page.
    second = client.get(_older(client.get("/timeline").text)).text
    assert f'name="back" value="/timeline?show=all&amp;after={ids[3]}"' in second
    assert "Sightings matching" in client.get("/search?q=995").text
    # Views are narrowed in the query, so what is left out leaves no gap on the page.
    client.post("/label", data={"event_id": ids[4], "verdict": "not_a_plate"})
    client.post("/label", data={"event_id": ids[3], "verdict": "correct"})
    assert _cards(client.get("/timeline").text) == [ids[3], ids[2]]
    assert _cards(client.get("/timeline?show=unlabeled").text) == [ids[2], ids[1]]
    assert _cards(client.get("/timeline?show=hidden").text) == [ids[4]]
    # A link made before its event was deleted goes back to the newest sightings.
    assert _cards(client.get(f"/timeline?after={uuid.uuid7()}").text) == [ids[3], ids[2]]
    assert client.get("/timeline?after=nope").status_code == 400


def test_a_signed_in_account_chooses_the_page_size(
    viewer: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(queries, "PAGE_SIZE", 1)
    monkeypatch.setattr(queries, "PAGE_SIZES", (1, 2, 3))
    anon.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # Recent, since a visitor's search reaches back only 30 days.
    at = datetime.now(tz=UTC).replace(microsecond=0) - timedelta(days=1)
    when = {"started_at": at.isoformat(), "ended_at": (at + timedelta(seconds=3)).isoformat()}
    # Marked police cars: an account that is not an admin is shown the police, not every plate.
    ids = [_post_event(anon, agent_headers, **when, police=POLICE) for _ in range(3)]
    views = ("/timeline", "/camera/front-gate", "/search?q=995")
    first = viewer.get("/timeline").text
    assert _cards(first) == ids[2:]
    assert 'name="size" value="1" class="on"' in first
    # The view-only role may choose too, and comes back to the page it was on.
    chosen = viewer.post(
        "/account/page-size",
        data={"size": "2", "back": "/camera/front-gate?show=all"},
        follow_redirects=False,
    )
    assert chosen.status_code == 303
    assert chosen.headers["location"] == "/camera/front-gate?show=all"
    for view in views:
        page = viewer.get(view).text
        assert _cards(page) == ids[2:0:-1], view
        assert 'name="size" value="2" class="on"' in page
        assert _cards(viewer.get(_older(page)).text) == ids[:1], view
    # Only the sizes on offer, and only back to this site.
    assert viewer.post("/account/page-size", data={"size": "500"}).status_code == 400
    away = viewer.post(
        "/account/page-size",
        data={"size": "3", "back": "https://example.com/"},
        follow_redirects=False,
    )
    assert away.headers["location"] == "/timeline"
    assert len(_cards(viewer.get("/timeline").text)) == 3
    # A visitor who is not signed in has no buttons, cannot choose, and a cookie changes nothing.
    assert "/account/page-size" not in anon.get("/timeline").text
    refused = anon.post("/account/page-size", data={"size": "2"}, follow_redirects=False)
    assert refused.status_code == 303
    assert refused.headers["location"].startswith("/login")
    assert "set-cookie" not in refused.headers
    anon.cookies.set("lechuza_page_size", "3")
    for view in views:
        assert _cards(anon.get(view).text) == ids[2:], view


def test_a_flood_of_page_loads_is_refused_while_the_edge_keeps_storing(
    app: FastAPI, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    app.state.gate.ui_rate = RateLimiter(burst=3, per_second=0.0)
    anon.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    assert [anon.get("/timeline").status_code for _ in range(5)] == [200, 200, 200, 429, 429]
    refused = anon.get("/search", params={"q": "995"})
    assert refused.status_code == 429
    assert refused.headers["retry-after"]
    assert anon.get("/healthz").status_code == 200
    _post_event(anon, agent_headers)  # asserts the 201


def test_api_statements_are_cancelled_after_a_while(app: FastAPI) -> None:
    with app.state.engine.connect() as conn:
        assert conn.execute(text("SHOW statement_timeout")).scalar() == "15s"


def test_back_never_leaves_the_site(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    event_id = _post_event(client, agent_headers)
    for back in ("//evil.example", "https://evil.example", "/\\evil.example"):
        resp = client.post(
            "/label",
            data={"event_id": event_id, "verdict": "correct", "back": back},
            follow_redirects=False,
        )
        assert resp.headers["location"] == "/timeline", back
        tagged = client.post(
            "/tags/add",
            data={"kind": "event", "target": event_id, "names": "x", "back": back},
            follow_redirects=False,
        )
        assert tagged.headers["location"] == "/tags", back


def test_no_openapi_document_or_docs_are_served(client: httpx.Client, anon: httpx.Client) -> None:
    # The document lists every route, the agent API's included; nobody is offered it.
    for path in ("/openapi.json", "/docs", "/redoc"):
        assert anon.get(path).status_code == 404, path
        assert client.get(path).status_code == 404, path
