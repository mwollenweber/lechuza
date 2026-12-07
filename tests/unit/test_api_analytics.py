"""What a page view tells Google Analytics: a page is reported by its route, never its URL."""

from __future__ import annotations

import pytest

from api.analytics import PageView, counted, page_view


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        ("/plate/{raw}", PageView("/plate/:plate", "Plate · lechuza")),
        ("/identity/{identity_id}", PageView("/identity/:id", "Person · lechuza")),
        ("/tag/{name}", PageView("/tag/:name", "Tag · lechuza")),
        ("/event/{event_id}", PageView("/event/:id", "Sighting · lechuza")),
        ("/camera/{camera_id}", PageView("/camera/:id", "Camera · lechuza")),
        ("/camera/{camera_id}/plates", PageView("/camera/:id/plates", "Camera plates · lechuza")),
    ],
)
def test_a_page_about_one_thing_is_reported_by_its_kind(route: str, expected: PageView) -> None:
    assert page_view(route, "after=17") == expected


def test_a_route_not_yet_listed_is_reported_by_its_template_as_a_page() -> None:
    assert page_view("/face/{event_id}", "") == PageView("/face/:event_id", "Page · lechuza")
    assert page_view("/files/{rest:path}", "") == PageView("/files/:rest", "Page · lechuza")
    # A page like the search page, whose own title repeats its query, sends no title of its own.
    assert page_view("/plates/find", "q=Roe") == PageView("/plates/find", "Page · lechuza")


def test_other_pages_keep_their_path_with_the_title_listed_for_them() -> None:
    assert page_view("/tags", "") == PageView("/tags", "Tags · lechuza")
    assert page_view("/", "q=Roe") == PageView("/", "Home · lechuza")
    assert page_view("/login", "next=%2Fsearch%3Fq%3DRoe") == PageView(
        "/login", "Sign in · lechuza"
    )


def test_the_query_keeps_only_known_parameters_with_known_values() -> None:
    query = "show=all&q=ABC123&kind=person&after=0190f1d2&camera=front-door&next=/plate/ABC123"
    assert page_view("/timeline", query) == PageView(
        "/timeline?show=all&kind=person", "Timeline · lechuza"
    )
    assert page_view("/timeline", "kind=Jane+Roe&show=Roe") == PageView(
        "/timeline", "Timeline · lechuza"
    )


def test_a_shared_links_campaign_tags_are_kept_with_any_value() -> None:
    query = "utm_source=newsletter&q=Roe&utm_medium=email&utm_campaign=nov+2026&gclid=abc&ref=x"
    assert page_view("/plate/{raw}", query) == PageView(
        "/plate/:plate?utm_source=newsletter&utm_medium=email&utm_campaign=nov+2026&gclid=abc",
        "Plate · lechuza",
    )


def test_searches_and_pages_without_a_route_are_not_counted() -> None:
    assert not counted("/search")
    assert not counted(None)
    assert counted("/")
    assert counted("/plate/{raw}")
