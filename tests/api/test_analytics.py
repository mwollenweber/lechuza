"""Google Analytics: on visitors' pages only, and only when a measurement ID is set."""

# pylint: disable=redefined-outer-name

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from api import users
from api.main import create_app
from api.models import Camera
from api.settings import Settings
from tests.api.conftest import ADMIN_PASSWORD, ADMIN_USER, SAME_ORIGIN, login

GA_ID = "G-TEST12345"
# What the proxy adds to a request from outside home (infra/aws/host/Caddyfile).
AWAY = {**SAME_ORIGIN, users.VIEW_ONLY_HEADER: "1"}
AT_HOME = {users.VIEW_ONLY_HEADER: "0"}
LOADER = f'<script async src="https://www.googletagmanager.com/gtag/js?id={GA_ID}"></script>'
SNIPPET = re.compile(r'<script src="/static/analytics\.js"[^>]*>')


def _snippet(page: str) -> str:
    """The analytics script element on a page, or "" when there is none."""
    found = SNIPPET.search(page)
    return found.group(0) if found else ""


def _policy(response: httpx.Response) -> str:
    return response.headers["content-security-policy"]


@pytest.fixture
def ga_clients(settings: Settings) -> Iterator[tuple[httpx.Client, httpx.Client]]:
    """A visitor from outside home and the signed-in admin, on a site with a measurement ID."""
    application = create_app(replace(settings, ga_measurement_id=GA_ID))
    try:
        with (
            TestClient(application, base_url="http://test", headers=AWAY) as visitor,
            TestClient(application, base_url="http://test", headers=SAME_ORIGIN) as admin,
        ):
            login(admin, ADMIN_USER, ADMIN_PASSWORD)
            yield visitor, admin
    finally:
        application.state.engine.dispose()


def test_visitors_pages_load_the_tag_without_inline_script(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    visitor, _ = ga_clients
    for url in ("/", "/about", "/timeline", "/stats", "/login", "/plate/ABC123"):
        page = visitor.get(url)
        assert page.status_code == 200, url
        assert LOADER in page.text, url
        assert f'data-ga-id="{GA_ID}"' in _snippet(page.text), url
        assert "<script>" not in page.text, url
        assert not re.search(r"\son[a-z]+=", page.text), url
    assert visitor.get("/static/analytics.js").status_code == 200


def test_the_policy_lets_the_tag_load_and_report(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    visitor, _ = ga_clients
    policy = _policy(visitor.get("/"))
    assert "script-src 'self' https://*.googletagmanager.com;" in policy
    assert "https://*.google-analytics.com" in policy.split("connect-src", 1)[1].split(";")[0]
    assert "frame-ancestors 'none'" in policy


def test_searches_load_no_tag(ga_clients: tuple[httpx.Client, httpx.Client]) -> None:
    # Google's site-search measurement reads a q in the URL by itself.
    visitor, _ = ga_clients
    for url in ("/search?q=995", "/search?q=Pat", "/search"):
        page = visitor.get(url)
        assert page.status_code == 200, url
        assert "googletagmanager" not in page.text, url
        assert "analytics.js" not in page.text, url
        assert "google" not in _policy(page), url


def test_the_map_loads_no_tag(ga_clients: tuple[httpx.Client, httpx.Client]) -> None:
    # Its URL names the plate or the person it shows, in a q Google would read.
    visitor, _ = ga_clients
    for url in ("/map", "/map?subject=plate&q=995GXB&exact=1", "/map?subject=face&days=30"):
        page = visitor.get(url)
        assert page.status_code == 200, url
        assert "googletagmanager" not in page.text, url
        assert "analytics.js" not in page.text, url
        assert "google" not in _policy(page), url
        # The map's own policy, which lets in its library and its tiles and nothing else.
        assert "https://cdnjs.cloudflare.com" in _policy(page), url


def test_accounts_are_not_counted(ga_clients: tuple[httpx.Client, httpx.Client]) -> None:
    _, admin = ga_clients
    for url in ("/", "/about", "/timeline", "/identities", "/plate/ABC123"):
        page = admin.get(url)
        assert "googletagmanager" not in page.text, url
        assert "analytics.js" not in page.text, url
        # Accounts' pages show hidden plates and people: no script from Google's hosts.
        assert "google" not in _policy(page), url
        assert "script-src 'self';" in _policy(page), url


def test_a_plate_page_is_reported_without_its_plate(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    visitor, _ = ga_clients
    snippet = _snippet(visitor.get("/plate/ABC123").text)
    assert 'data-ga-path="/plate/:plate"' in snippet
    assert 'data-ga-title="Plate · lechuza"' in snippet
    assert "ABC123" not in snippet


def test_a_persons_page_is_reported_without_their_name(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    visitor, admin = ga_clients
    made = admin.post(
        "/identities/new", data={"first_name": "Jane", "last_name": "Roe"}, follow_redirects=False
    )
    assert made.status_code == 303
    identity_id = made.headers["location"].rsplit("/", 1)[1]
    # A visitor may open the page of a person tagged police, and of nobody else.
    assert visitor.get(f"/identity/{identity_id}").status_code == 404
    tagged = admin.post(
        "/tags/add",
        data={"kind": "identity", "target": identity_id, "names": "police"},
        follow_redirects=False,
    )
    assert tagged.status_code == 303
    page = visitor.get(f"/identity/{identity_id}")
    assert page.status_code == 200
    assert "Roe" in page.text
    snippet = _snippet(page.text)
    assert 'data-ga-path="/identity/:id"' in snippet
    assert 'data-ga-title="Person · lechuza"' in snippet
    assert "Roe" not in snippet
    assert identity_id not in snippet


def test_other_pages_keep_their_path_with_a_listed_title(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    visitor, _ = ga_clients
    snippet = _snippet(visitor.get("/timeline?kind=person&q=ABC123&camera=front-gate").text)
    assert 'data-ga-path="/timeline?kind=person"' in snippet
    # The page's own title is never sent; the one listed for its route is.
    assert 'data-ga-title="Timeline · lechuza"' in snippet


def test_the_sign_in_page_does_not_report_where_the_visitor_came_from(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    # Pages at home link to /login?next=<that page>, a search included, and
    # the proxy refuses visitors the sign-in page; should one reach it anyway,
    # its next is not sent.
    visitor, _ = ga_clients
    for url in ("/login?next=/search%3Fq%3DRoe", "/login?next=/plate/ABC123"):
        snippet = _snippet(visitor.get(url).text)
        assert 'data-ga-path="/login"' in snippet, url
        assert "Roe" not in snippet, url
        assert "ABC123" not in snippet, url


def test_a_camera_page_is_reported_without_its_name(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    visitor, _ = ga_clients
    with visitor.app.state.sessions() as session:  # type: ignore[attr-defined]
        session.add(Camera(id="porch-cam", name="Elm Street porch", adapter="generic"))
        session.commit()
    for url, path, title in (
        ("/camera/porch-cam?kind=person", "/camera/:id?kind=person", "Camera"),
        ("/camera/porch-cam/plates", "/camera/:id/plates", "Camera plates"),
        ("/camera/porch-cam/config", "/camera/:id/config", "Camera configuration"),
    ):
        page = visitor.get(url)
        assert page.status_code == 200, url
        assert "Elm Street" in page.text, url
        snippet = _snippet(page.text)
        assert f'data-ga-path="{path}"' in snippet, url
        assert f'data-ga-title="{title} · lechuza"' in snippet, url
        assert "porch" not in snippet.lower(), url
    snippet = _snippet(visitor.get("/timeline?camera=porch-cam").text)
    assert 'data-ga-path="/timeline"' in snippet


def test_browsing_at_home_is_not_counted(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    # Not signed in, but at an address the proxy does not mark view-only.
    visitor, _ = ga_clients
    for url in ("/", "/about", "/timeline", "/plate/ABC123"):
        page = visitor.get(url, headers=AT_HOME)
        assert page.status_code == 200, url
        assert "googletagmanager" not in page.text, url
        assert "google" not in _policy(page), url


def test_a_shared_links_campaign_tags_are_kept(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    visitor, _ = ga_clients
    snippet = _snippet(visitor.get("/?utm_source=newsletter&q=Roe&utm_campaign=nov").text)
    assert 'data-ga-path="/?utm_source=newsletter&amp;utm_campaign=nov"' in snippet
    assert "Roe" not in snippet


def test_a_failed_sign_in_is_reported_without_where_it_was_going(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    visitor, _ = ga_clients
    page = visitor.post(
        "/login", data={"username": "nobody", "password": "wrong", "next": "/plate/ABC123"}
    )
    assert page.status_code == 401
    snippet = _snippet(page.text)
    assert 'data-ga-path="/login"' in snippet
    assert 'data-ga-title="Sign in · lechuza"' in snippet
    assert "ABC123" not in snippet


def test_the_about_page_says_so_to_everyone(
    ga_clients: tuple[httpx.Client, httpx.Client],
) -> None:
    for client in ga_clients:
        assert "Google Analytics" in client.get("/about").text


def test_without_an_id_nothing_comes_from_google(anon: httpx.Client) -> None:
    for url in ("/", "/about", "/timeline"):
        page = anon.get(url)
        assert "googletagmanager" not in page.text, url
        assert "Google Analytics" not in page.text, url
        policy = _policy(page)
        assert "script-src 'self';" in policy
        assert "connect-src 'self';" in policy
        assert "google" not in policy
