"""Who is looking at a page, and which sightings they may be shown.

The site tracks the police and other law enforcement. Every plate and face
the cameras read is still stored, so that a law enforcement plate or person
identified later can be looked up among the sightings already made, but who
may see what is narrow:

* a ``VISITOR`` (nobody signed in) is shown the police at work and nothing
  else: marked vehicles, government and tagged plates, officers in uniform
  and the faces found on them;
* a ``USER`` (a signed-in account that is not an admin) is also shown the
  police sightings kept off the public pages (an officer's own vehicle, an
  officer out of uniform; see ``api.police.sighting``) and the sightings
  that matched a license plate hot list;
* an ``ADMIN`` is shown everything: every plate, every face, and the
  sightings of people on a face hot list (``Identity.hotlist``).

Every page that lists or opens a sighting asks :func:`shown_to` for the
condition its viewer's sightings must meet, so a new page cannot show a
visitor a face or a plate by forgetting to hide it.
"""

from __future__ import annotations

from enum import StrEnum

from sqlalchemy import ColumnElement, exists, select

from api import police
from api.models import Event, HotlistHit, Identity, Tag, User


class Audience(StrEnum):
    """Who a page is for, from the least to the most they may see."""

    VISITOR = "visitor"
    USER = "user"
    ADMIN = "admin"


def of(user: User | None) -> Audience:
    """The audience a request belongs to, from the account signed in on it."""
    if user is None:
        return Audience.VISITOR
    return Audience.ADMIN if user.role == "admin" else Audience.USER


def plate_hit() -> ColumnElement[bool]:
    """True for a sighting whose plate matched a hot list on the edge."""
    return exists(select(1).where(HotlistHit.event_id == Event.id).correlate(Event))


def shown_to(audience: Audience) -> ColumnElement[bool] | None:
    """The condition a sighting must meet to be shown to ``audience``.

    Returns:
        A condition on ``Event``, or ``None`` for an admin, who is shown
        every sighting. It says nothing about what an admin hid: a query
        leaves hidden plates and faces out as before.
    """
    if audience is Audience.ADMIN:
        return None
    if audience is Audience.USER:
        return police.sighting(off_duty=True) | plate_hit()
    return police.sighting(off_duty=False)


def police_person() -> ColumnElement[bool]:
    """True for a person in the gallery who carries the ``police`` tag.

    The only people anyone but an admin is shown.
    """
    return exists(
        select(1)
        .where(Tag.identity_id == Identity.id, Tag.name == police.POLICE_TAG)
        .correlate(Identity)
    )
