"""The license banner every page opens on, and the license text it links to."""

from __future__ import annotations

import httpx
import pytest

from api import terms

PAGES = ["/", "/about", "/timeline", "/stats", "/search?q=ABC"]


@pytest.mark.parametrize("path", PAGES)
def test_every_page_carries_the_banner(anon: httpx.Client, path: str) -> None:
    page = anon.get(path)
    assert page.status_code == 200
    # The script that lifts the banner is told which version is being agreed to.
    assert f'<script src="/static/consent.js" data-license-version="{terms.VERSION}">' in page.text
    assert 'id="license-gate"' in page.text
    assert "data-license-gate" in page.text
    assert 'href="/license"' in page.text
    for agency in ("NOPD", "LSP", "OPSO", "ICE", "or any other law enforcement agency"):
        assert agency in page.text
    # Surveillance companies as a class, on the banner and on the strip every page keeps.
    assert "by any surveillance company" in page.text
    assert "any other law enforcement agency or surveillance company" in page.text
    strip = page.text.split('<p class="prohibited"')[1].split("</p>")[0]
    assert "surveillance companies" in " ".join(strip.split())
    # The parties the license bars by name (section 1.10), and their people.
    for party in ("Project NOLA", "Flock Safety", "LA-SAFE", "DHS"):
        assert party in page.text
    words = " ".join(page.text.split())
    assert "employee, contractor or agent of the New Orleans Police Department (NOPD)" in words
    # Two boxes, both needed: the license, and not being law enforcement.
    assert page.text.count('<input type="checkbox" required>') == 2
    # The page is hidden until the reader agrees.
    assert "html:not(.agreed)" in page.text
    assert "noncommercial use and for news reporting" in page.text


def test_accounts_are_asked_too(client: httpx.Client) -> None:
    assert 'id="license-gate"' in client.get("/").text
    assert 'id="license-gate"' in client.get("/account").text


def test_the_sign_in_page_carries_the_banner(anon: httpx.Client) -> None:
    assert 'id="license-gate"' in anon.get("/login").text


def test_the_license_can_be_read_before_agreeing(anon: httpx.Client) -> None:
    response = anon.get("/license")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == terms.text()
    assert response.text.startswith("Lechuza Community License\nVersion ")
    assert "3. Prohibited Parties" in response.text


def test_the_script_is_served_under_the_sites_own_policy(anon: httpx.Client) -> None:
    script = anon.get("/static/consent.js")
    assert script.status_code == 200
    assert "script-src 'self'" in anon.get("/about").headers["content-security-policy"]


def test_a_copy_without_the_license_file_says_so(
    anon: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(terms, "text", lambda: None)
    assert anon.get("/license").status_code == 404
