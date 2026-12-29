"""Tests for accounts and roles: anyone views, only admins change anything.

Hot lists and hidden plates and people are the exception: only a signed-in
account sees them.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from urllib.parse import quote

import boto3
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import users
from api.storage import event_key
from tests.api.conftest import (
    ADMIN_PASSWORD,
    ADMIN_USER,
    BUCKET,
    VIEWER_PASSWORD,
    VIEWER_USER,
    login,
)
from tests.api.test_agent_api import CAMERAS, EVENT
from tests.api.test_police import POLICE

# Routes anyone may post to; everything else that changes state needs an admin.
# The page size is a cookie in the account's own browser, nothing stored here.
OPEN_POSTS = {"/login", "/logout", "/account/password", "/account/page-size"}
VIEW_PAGES = [
    "/",
    "/timeline",
    "/timeline?kind=person&show=all",
    "/search?q=995",
    "/map",
    "/plate/995GX8",
    "/identities",
    "/cameras",
    "/camera/front-gate",
    "/camera/front-gate/plates",
    "/camera/front-gate/config",
]
_PARAMS = {
    "raw": "995GX8",
    "camera_id": "front-gate",
    "rule_id": "1",
    "embedding_id": "1",
    "user_id": "1",
}


def _seed(http: httpx.Client, headers: dict[str, str]) -> str:
    """A sighting of a marked police car with its plate read: what every viewer is shown."""
    http.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=headers)
    event_id = str(uuid.uuid7())
    body = {**EVENT, "event_id": event_id, "hotlist_hits": [], "police": POLICE}
    assert http.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return event_id


def _write_routes(app: FastAPI) -> list[str]:
    """Every non-GET UI path, from the OpenAPI schema so no router is missed."""
    paths = []
    for path, methods in app.openapi()["paths"].items():
        if path.startswith("/v1/") or path in OPEN_POSTS or not set(methods) - {"get", "head"}:
            continue
        paths.append(re.sub(r"{(\w+)}", lambda m: _PARAMS.get(m.group(1), str(uuid.uuid4())), path))
    return paths


def test_anyone_can_view_without_signing_in(
    anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _seed(anon, agent_headers)
    for url in [*VIEW_PAGES, f"/event/{event_id}"]:
        page = anon.get(url)
        assert page.status_code == 200, url
        assert 'method="post"' not in page.text, f"{url} shows a write form to a visitor"
        assert "Sign in" in page.text, url
    assert "995GXB" in anon.get("/timeline").text
    # Visitors get the public views only, in the same order as signed-in accounts.
    nav = anon.get("/").text.split("<nav>")[1].split("</nav>")[0]
    links = [a.split('"')[0] for a in nav.split('href="')[1:]]
    assert links == [
        "/about",
        "/timeline",
        "/map",
        "/stats",
    ]
    assert "hot-list" not in anon.get("/plate/995GX8").text


# Pages that list hot lists or hidden things, for signed-in accounts only.
SIGNED_IN_PAGES = [
    "/hits",
    "/plates",
    "/timeline?show=hidden",
    "/timeline?show=hidden&kind=person",
    "/camera/front-gate?show=hidden",
]


def test_hot_lists_and_hidden_lists_need_a_sign_in(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _seed(anon, agent_headers)
    # EVENT's own hot list hit ("stolen"), which _seed leaves out.
    hit = {**EVENT, "event_id": str(uuid.uuid7())}
    assert anon.post("/v1/agent/events", json=hit, headers=agent_headers).status_code == 201
    client.post("/plate/995GX8/rule", data={"kind": "hotlist", "hotlist": "watch"})
    pat = client.post("/identities/new", data={"first_name": "Pat"}, follow_redirects=False)
    pat_id = pat.headers["location"].rsplit("/", 1)[1]
    client.post(f"/identity/{pat_id}/hidden", data={"hidden": "true"})

    for url in SIGNED_IN_PAGES:
        resp = anon.get(url, follow_redirects=False)
        assert resp.status_code == 303, url
        # Signing in comes back to the page that asked for it.
        assert resp.headers["location"] == "/login?next=" + quote(url, safe="/"), url
        assert client.get(url).status_code == 200, url

    landing = anon.get("/").text
    assert "/hits" not in landing
    assert "/plates" not in landing
    assert "stolen" not in landing
    assert "show=hidden" not in anon.get("/timeline").text
    assert "hot list: watch" not in anon.get("/plate/995GX8").text
    assert "hot list: watch" not in anon.get(f"/event/{event_id}").text
    assert pat_id not in anon.get("/identities").text
    assert anon.get(f"/identity/{pat_id}").status_code == 404
    assert client.get(f"/identity/{pat_id}").status_code == 200

    # A signed-in account sees all of it.
    assert "stolen" in client.get("/").text
    assert "show=hidden" in client.get("/timeline").text
    assert "hot list: watch" in client.get("/plate/995GX8").text
    assert "hot list: watch" in client.get(f"/event/{event_id}").text
    assert pat_id in client.get("/identities").text


def test_a_view_only_address_is_not_pointed_at_the_sign_in_page(
    anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    """The proxy refuses such an address ``/login``, so nothing should send it there."""
    event_id = _seed(anon, agent_headers)
    away = {users.VIEW_ONLY_HEADER: "1"}
    for url in [*VIEW_PAGES, f"/event/{event_id}", "/camera/front-gate/config"]:
        page = anon.get(url, headers=away)
        assert page.status_code == 200, url
        assert "viewing only" in page.text, url
        assert "/login" not in page.text, url
        assert "/login" in anon.get(url).text, url  # at home the link is still there
    for url in SIGNED_IN_PAGES:
        resp = anon.get(url, headers=away, follow_redirects=False)
        assert resp.status_code == 403, url
        assert "location" not in resp.headers, url
        assert "sign-in" in resp.json()["detail"], url


def test_a_session_counts_only_at_home(client: httpx.Client, agent_headers: dict[str, str]) -> None:
    """Away from home the proxy refuses sign-out and every write, so no page should offer them."""
    event_id = _seed(client, agent_headers)
    away = {users.VIEW_ONLY_HEADER: "1"}
    for url in [*VIEW_PAGES, f"/event/{event_id}"]:
        page = client.get(url, headers=away)
        assert page.status_code == 200, url
        assert "viewing only" in page.text, url
        for control in ('method="post"', "/logout", "/account", 'href="/users"', "/login"):
            assert control not in page.text, (url, control)
        assert "/logout" in client.get(url).text, url  # the session is intact at home
    for url in SIGNED_IN_PAGES:
        assert client.get(url, headers=away, follow_redirects=False).status_code == 403, url
        assert client.get(url).status_code == 200, url


def test_every_write_needs_an_admin(
    app: FastAPI, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _seed(anon, agent_headers)
    paths = _write_routes(app)
    assert "/label" in paths
    assert "/cameras/new" in paths
    assert "/users/new" in paths
    for path in paths:
        resp = anon.post(path, data={}, follow_redirects=False)
        assert resp.status_code == 303, path
        assert resp.headers["location"].startswith("/login"), path
    # The onboarding form is pointless without the role, so it is admin-only too.
    assert anon.get("/cameras/new", follow_redirects=False).status_code == 303
    assert anon.get("/users", follow_redirects=False).status_code == 303


def test_visitor_write_changes_nothing(anon: httpx.Client, agent_headers: dict[str, str]) -> None:
    event_id = _seed(anon, agent_headers)
    anon.post("/label", data={"event_id": event_id, "verdict": "wrong"})
    anon.post(f"/event/{event_id}/delete", data={})
    anon.post("/plate/995GX8/rule", data={"kind": "ignore"})
    assert "unlabeled" in anon.get(f"/event/{event_id}").text
    assert "995GXB" in anon.get("/timeline").text


def test_signed_in_user_views_but_cannot_write(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    event_id = _seed(client, agent_headers)
    assert (
        client.post(
            "/users/new",
            data={"username": "viewer", "password": "viewer-password-1", "role": "user"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    assert login(anon, "viewer", "viewer-password-1").status_code == 303
    page = anon.get("/timeline").text
    assert "viewer" in page
    assert 'method="post" action="/label"' not in page
    for path in _write_routes(app):
        assert anon.post(path, data={}, follow_redirects=False).status_code == 403, path
    assert anon.get("/users").status_code == 403
    assert anon.get(f"/event/{event_id}").status_code == 200
    # Signed-in users may still change their own password and sign out.
    assert anon.get("/account").status_code == 200
    anon.post("/logout")
    assert "viewer" not in anon.get("/timeline").text


def test_login_logout_and_bad_passwords(anon: httpx.Client) -> None:
    bad = login(anon, ADMIN_USER, "wrong-password-123")
    assert bad.status_code == 401
    assert "Wrong username or password" in bad.text
    assert login(anon, "nobody", "whatever-password").status_code == 401
    ok = anon.post(
        "/login",
        data={"username": ADMIN_USER, "password": ADMIN_PASSWORD, "next": "/plates"},
        follow_redirects=False,
    )
    assert ok.status_code == 303
    assert ok.headers["location"] == "/plates"
    cookie = ok.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=lax" in cookie
    assert 'action="/users/new"' in anon.get("/users").text
    anon.post("/logout")
    assert anon.get("/users", follow_redirects=False).status_code == 303


def test_login_never_redirects_off_site(anon: httpx.Client) -> None:
    for target in ("//evil.example", "https://evil.example", "/\\evil.example"):
        resp = anon.post(
            "/login",
            data={"username": ADMIN_USER, "password": ADMIN_PASSWORD, "next": target},
            follow_redirects=False,
        )
        assert resp.headers["location"] == "/", target


def test_cross_origin_posts_are_refused(client: httpx.Client) -> None:
    resp = client.post(
        "/plate/995GX8/rule",
        data={"kind": "ignore"},
        headers={"Origin": "https://evil.example"},
        follow_redirects=False,
    )
    assert resp.status_code == 403
    same = client.post(
        "/plate/995GX8/rule",
        data={"kind": "ignore"},
        headers={"Origin": "http://test"},
        follow_redirects=False,
    )
    assert same.status_code == 303


def test_every_write_needs_this_origin_sign_in_and_out_included(
    app: FastAPI, client: httpx.Client
) -> None:
    with TestClient(app, base_url="http://test") as bare:  # sends no Origin or Referer
        form = {"username": ADMIN_USER, "password": ADMIN_PASSWORD}
        assert bare.post("/login", data=form, follow_redirects=False).status_code == 403
        via_referer = bare.post(
            "/login", data=form, headers={"Referer": "http://test/login"}, follow_redirects=False
        )
        assert via_referer.status_code == 303  # signed in
    sibling = {"Origin": "https://retina.perdidoinstitute.com"}
    for path in ("/logout", "/account/password", "/login"):
        assert client.post(path, data={}, headers=sibling).status_code == 403, path
    assert client.get("/account").status_code == 200  # still signed in


def test_admin_manages_users_but_keeps_one_admin(client: httpx.Client) -> None:
    page = client.get("/users").text
    admin_id = re.search(r'action="/users/(\d+)/role"', page).group(1)  # type: ignore[union-attr]
    assert client.post(f"/users/{admin_id}/role", data={"role": "user"}).status_code == 400
    assert client.post(f"/users/{admin_id}/delete").status_code == 400
    short = client.post("/users/new", data={"username": "ann", "password": "short"})
    assert short.status_code == 400
    assert "at least 12 characters" in short.text
    client.post("/users/new", data={"username": "Ann", "password": "ann-password-123"})
    assert (
        client.post("/users/new", data={"username": "ann", "password": "x" * 12}).status_code == 400
    )
    page = client.get("/users").text
    ann_id = re.search(
        r'ann</td>\s*<td>\s*<form method="post" action="/users/(\d+)/role"', page
    ).group(1)  # type: ignore[union-attr]
    client.post(f"/users/{ann_id}/delete")
    assert "ann</td>" not in client.get("/users").text  # the row the pattern above found
    client.post("/users/new", data={"username": "bea", "password": "bea-password-123"})
    bea_id = re.search(
        r'bea</td>\s*<td>\s*<form method="post" action="/users/(\d+)/role"',
        client.get("/users").text,
    ).group(1)  # type: ignore[union-attr]
    client.post(f"/users/{bea_id}/role", data={"role": "admin"})
    # With a second admin the first may step down, and loses the admin pages at once.
    demote = client.post(f"/users/{admin_id}/role", data={"role": "user"}, follow_redirects=False)
    assert demote.status_code == 303
    assert client.get("/users").status_code == 403


def test_password_change_signs_everyone_out(client: httpx.Client, anon: httpx.Client) -> None:
    login(anon, ADMIN_USER, ADMIN_PASSWORD)
    wrong = client.post(
        "/account/password", data={"current": "nope", "password": "new-admin-password-1"}
    )
    assert wrong.status_code == 400
    changed = client.post(
        "/account/password",
        data={"current": ADMIN_PASSWORD, "password": "new-admin-password-1"},
        follow_redirects=False,
    )
    assert changed.status_code == 303
    assert anon.get("/users", follow_redirects=False).status_code == 303  # other session ended
    assert login(anon, ADMIN_USER, "new-admin-password-1").status_code == 303


def test_restart_does_not_reset_a_changed_password(
    app: FastAPI, client: httpx.Client, anon: httpx.Client
) -> None:
    client.post(
        "/account/password", data={"current": ADMIN_PASSWORD, "password": "changed-in-the-ui-1"}
    )
    with app.state.sessions() as session:
        from api.users import bootstrap_admin  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        bootstrap_admin(session, ADMIN_USER, ADMIN_PASSWORD)
        session.commit()
    assert login(anon, ADMIN_USER, ADMIN_PASSWORD).status_code == 401
    assert login(anon, ADMIN_USER, "changed-in-the-ui-1").status_code == 303


def test_agent_api_needs_no_user(anon: httpx.Client, agent_headers: dict[str, str]) -> None:
    resp = anon.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    assert resp.status_code == 200


def test_failed_sign_ins_are_limited_per_username(anon: httpx.Client) -> None:
    for _ in range(10):
        assert login(anon, ADMIN_USER, "wrong-password-123").status_code == 401
    # Locked: even the right password is refused, before it is checked.
    locked = login(anon, ADMIN_USER, ADMIN_PASSWORD)
    assert locked.status_code == 429
    assert "Too many failed sign-ins" in locked.text
    assert int(locked.headers["retry-after"]) > 0
    assert "lechuza_session" not in locked.headers.get("set-cookie", "")


@pytest.mark.usefixtures("viewer")
def test_failed_sign_ins_are_limited_per_address(anon: httpx.Client) -> None:
    # Spread over many usernames so no single one locks; the address does.
    statuses = [login(anon, f"guess{n}", "wrong-password-123").status_code for n in range(31)]
    assert statuses[:30] == [401] * 30
    assert statuses[30] == 429
    assert login(anon, VIEWER_USER, VIEWER_PASSWORD).status_code == 429


def test_a_good_sign_in_clears_the_username_count(anon: httpx.Client) -> None:
    for _ in range(9):
        login(anon, ADMIN_USER, "wrong-password-123")
    assert login(anon, ADMIN_USER, ADMIN_PASSWORD).status_code == 303
    anon.post("/logout")
    for _ in range(9):
        assert login(anon, ADMIN_USER, "wrong-password-123").status_code == 401
    assert login(anon, ADMIN_USER, ADMIN_PASSWORD).status_code == 303


def test_names_cannot_break_out_of_confirm_prompts(client: httpx.Client) -> None:
    name = "O'Brien'); alert(1)//"
    made = client.post("/identities/new", data={"first_name": name}, follow_redirects=False)
    assert made.status_code == 303
    page = client.get("/identities").text
    # The name sits in a data attribute, escaped as HTML, never in JavaScript.
    assert "confirm(" not in page
    assert 'data-confirm="Delete O&#39;Brien&#39;); alert(1)// and its embeddings?' in page


def _tagged_car_and_person(client: httpx.Client, headers: dict[str, str]) -> tuple[str, str, str]:
    """A police car's sighting, a face sighting and the identity it belongs to, tagged "delivery".

    The car is a marked police car and the person is tagged ``police`` by hand, so a
    visitor is shown the car and the person's page; the face itself shows nothing
    of the police, so it is shown to accounts only.
    """
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=headers)
    car, face = str(uuid.uuid7()), str(uuid.uuid7())
    started = datetime.fromisoformat(str(EVENT["started_at"]))
    person = {
        "kind": "person",
        "plate": None,
        "reads": [],
        "face": {"box": {"x1": 1000, "y1": 400, "x2": 1100, "y2": 520}, "score": 0.9, "size": 100},
    }
    marked = {**EVENT, "police": POLICE, "event_id": car}
    for body in (marked, {**EVENT, **person, "event_id": face}):
        body["hotlist_hits"] = []
        body["keys"] = {
            "frame.jpg": event_key("front-gate", started, str(body["event_id"]), "frame.jpg")
        }
        assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
        # The edge uploads the frame; a visitor's copy is read from the bucket.
        boto3.client("s3").put_object(
            Bucket=BUCKET, Key=body["keys"]["frame.jpg"], Body=b"\xff\xd8frame"
        )
    pat = client.post("/identities/new", data={"first_name": "Pat"}, follow_redirects=False)
    pat_id = pat.headers["location"].rsplit("/", 1)[1]
    client.post(f"/face/{face}/assign", data={"identity_id": pat_id})
    for kind, target in (
        ("event", car),
        ("event", face),
        ("identity", pat_id),
        ("plate", "995GX8"),
    ):
        client.post("/tags/add", data={"kind": kind, "target": target, "names": "delivery"})
    client.post("/tags/add", data={"kind": "identity", "target": pat_id, "names": "police"})
    return car, face, pat_id


def test_hidden_things_do_not_open_by_direct_link(
    client: httpx.Client, anon: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    car, face, pat_id = _tagged_car_and_person(client, agent_headers)
    links = [
        f"/event/{car}",
        f"/img/{car}/frame.jpg",
        f"/event/{face}",
        f"/img/{face}/frame.jpg",
        f"/identity/{pat_id}",
    ]

    # Nothing is hidden yet: visitors may open the police car and the person's page. The
    # face shows nothing of the police, so it opens for accounts only.
    for url in links:
        private = face in url
        expected = (404,) if private else (200, 302)
        assert anon.get(url, follow_redirects=False).status_code in expected, url
        assert viewer.get(url, follow_redirects=False).status_code in (200, 302), url
    tag = anon.get("/tag/delivery").text
    assert f"/event/{car}" in tag
    assert f"/identity/{pat_id}" in tag

    client.post("/plate/995GX8/rule", data={"kind": "ignore"})
    client.post(f"/identity/{pat_id}/hidden", data={"hidden": "true"})
    for url in links:
        assert anon.get(url, follow_redirects=False).status_code == 404, url
        for http in (client, viewer):
            assert http.get(url, follow_redirects=False).status_code in (200, 302), url
    tag = anon.get("/tag/delivery").text
    for secret in (car, face, pat_id, "995GX8"):
        assert secret not in tag, secret
    assert f"/event/{car}" in viewer.get("/tag/delivery").text
    for secret in (car, "delivery"):
        assert secret not in anon.get("/plate/995GX8").text, secret
    assert car in viewer.get("/plate/995GX8").text
