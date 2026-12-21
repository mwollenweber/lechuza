"""What a visitor's page view tells Google Analytics (``api/static/analytics.js``).

Google learns which kind of page was read, never which plate, person, tag,
camera or sighting it was about, or what was searched for. Everything sent
comes from the tables here, never from the URL or the page itself, so a page
or query parameter added later sends nothing about its subject until it is
listed:

- The path is the route that served the page. A route with a parameter
  (``/plate/{raw}``) has the parameter's name in place of its value.
- The title is the one ``_PAGES`` lists for the route; a route it does not
  list is titled "Page". A page's own title can repeat what it is about (a
  person's name, or a search), so it is never sent.
- The query keeps ``kind`` and ``show`` with their known values, and the
  campaign tags of a shared link (``utm_*``, ``gclid``), which come from
  whoever wrote the link, not from what the visitor browsed. A ``q``, a
  ``next`` (which holds the page a visitor came from) or an ``after`` (a
  sighting's ID) is never sent.

Search pages and the map load no tag at all, since Google's site-search
measurement reads a ``q`` in the URL on its own: a search's is what was
searched for, and the map's is the plate it was asked to show.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode

from api.queries import TIMELINE_KINDS, TIMELINE_SHOWS

SITE = "lechuza"

# A route's parameter, such as {raw} or {camera_id:path}.
_PARAMETER = re.compile(r"\{([^}:]+)(?::[^}]*)?\}")
# By route: the path its pages are reported under (None: the route, with each
# parameter's name in place of its value) and their title.
_PAGES: dict[str, tuple[str | None, str]] = {
    "/plate/{raw}": ("/plate/:plate", "Plate"),
    "/identity/{identity_id}": ("/identity/:id", "Person"),
    "/tag/{name}": ("/tag/:name", "Tag"),
    "/event/{event_id}": ("/event/:id", "Sighting"),
    "/camera/{camera_id}": ("/camera/:id", "Camera"),
    "/camera/{camera_id}/plates": ("/camera/:id/plates", "Camera plates"),
    "/camera/{camera_id}/config": ("/camera/:id/config", "Camera configuration"),
    "/": (None, "Home"),
    "/about": (None, "About"),
    "/timeline": (None, "Timeline"),
    "/stats": (None, "Stats"),
    "/tags": (None, "Tags"),
    "/cameras": (None, "Cameras"),
    "/cameras/new": (None, "Onboard a camera"),
    "/cameras/nest": (None, "Google Nest"),
    "/identities": (None, "Identities"),
    "/faces/excluded": (None, "Excluded faces"),
    "/login": (None, "Sign in"),
}
# The query parameters that are sent, with the values they may have.
_QUERY = {"kind": frozenset(TIMELINE_KINDS), "show": frozenset(TIMELINE_SHOWS)}
# A shared link's campaign tags, sent with any value.
_CAMPAIGN = frozenset(
    {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id", "gclid"}
)
_NOT_COUNTED = frozenset({"/search", "/map"})


@dataclass(frozen=True)
class PageView:
    """The path (with any query) and the title a page is reported under."""

    path: str
    title: str


def counted(route: str | None) -> bool:
    """Whether a visitor's page from ``route`` loads the tag at all.

    A page that no route served (``None``) is not counted: there is no
    template to report in place of its URL.
    """
    return route is not None and route not in _NOT_COUNTED


def page_view(route: str, query: str) -> PageView:
    """What to report for a page from ``route`` with ``query``.

    Args:
        route: The path template of the route that served the page, such as
            ``/plate/{raw}``; for a route without parameters, its path.
        query: The raw query string, without the ``?``.

    Returns:
        The path and title ``_PAGES`` lists for the route, and of the query
        only the allowed parameters with known values and the campaign tags.
    """
    reported, title = _PAGES.get(route, (None, "Page"))
    path = reported or _PARAMETER.sub(r":\1", route)
    kept = [(k, v) for k, v in parse_qsl(query) if k in _CAMPAIGN or v in _QUERY.get(k, ())]
    return PageView(path + (f"?{urlencode(kept)}" if kept else ""), f"{title} · {SITE}")
