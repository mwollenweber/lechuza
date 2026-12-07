"""What the API itself decides about police vehicles: plates tagged police, and false positives.

The edge judges a vehicle by what it sees (a marking read, or flashing blue
lights). Two things are decided here instead, where the labels are: a plate
an admin tagged ``police`` makes its sightings police vehicle sightings, and
a police sighting an admin labeled "not police" is kept off everyone
else's timelines.
"""

from __future__ import annotations

from sqlalchemy import ColumnElement, Select, func, select
from sqlalchemy.orm import Session

from api.models import Event, Label, PlateRead, PoliceMatch, Tag

POLICE_TAG = "police"
"""On a plate, this tag makes every sighting of the plate a police vehicle sighting."""

_PLATE_LOCKS = 0x504C4954
"""First key of the advisory locks taken per plate; see :func:`_lock_plate`."""


def labeled_not_police() -> ColumnElement[bool]:
    """True when the event's latest label says the police verdict was a false positive."""
    latest = (
        select(Label.verdict)
        .where(Label.event_id == Event.id)
        .order_by(Label.id.desc())
        .limit(1)
        .scalar_subquery()
    )
    return func.coalesce(latest, "") == "not_police"


def _lock_plate(session: Session, normalized: str) -> None:
    """Hold a lock on the plate's police tag until the transaction ends.

    A sighting arriving and the plate being tagged or untagged run in
    separate transactions, and neither sees what the other has not yet
    committed: without the lock, a sighting stored while its plate is
    being tagged could miss both the check on arrival and the pass over
    stored sightings, and stay a plain plate read. With it, whichever comes
    second waits and then sees the other.
    """
    session.execute(select(func.pg_advisory_xact_lock(_PLATE_LOCKS, func.hashtext(normalized))))


def plate_is_police(session: Session, normalized: str) -> bool:
    """True when an admin tagged this plate ``police``; holds the plate's lock until commit."""
    _lock_plate(session, normalized)
    tagged = select(Tag.id).where(Tag.plate == normalized, Tag.name == POLICE_TAG).limit(1)
    return session.scalar(tagged) is not None


def mark_police_plate(event: Event) -> None:
    """Make a sighting of a plate tagged ``police`` a police vehicle sighting.

    The verdict's reason is ``plate`` and its score the plate read's
    confidence. A sighting the edge already judged police keeps the edge's
    verdict. The sighting is tagged ``police`` unless it already was, and
    the verdict remembers which, so :func:`plate_untagged` takes off only a
    tag this put there.
    """
    if event.plate is None or event.police is not None:
        return
    event.police = PoliceMatch(
        score=event.plate.confidence,
        reason="plate",
        markings=[],
        reads=[],
        lights={},
        appearance=None,
        vehicle={},
        tag_added=False,
    )
    if all(tag.name != POLICE_TAG for tag in event.tags):
        event.tags.append(Tag(name=POLICE_TAG))
        event.police.tag_added = True


def _sightings_of(normalized: str) -> Select[Event]:
    """The events whose plate read is ``normalized``."""
    return select(Event).join(PlateRead).where(PlateRead.normalized == normalized)


def plate_tagged(session: Session, normalized: str) -> None:
    """A plate was just tagged ``police``: its stored sightings become police sightings."""
    _lock_plate(session, normalized)
    for event in session.scalars(_sightings_of(normalized)).unique():
        mark_police_plate(event)


def plate_untagged(session: Session, normalized: str) -> None:
    """The tag came off a plate: undo :func:`mark_police_plate` on its sightings.

    A ``police`` tag on a sighting is taken off only when the verdict put it
    there; one an admin added to the picture by hand stays.
    """
    _lock_plate(session, normalized)
    for event in session.scalars(_sightings_of(normalized)).unique():
        police = event.police
        if police is None or police.reason != "plate":
            continue
        event.police = None
        if police.tag_added:
            for tag in [t for t in event.tags if t.name == POLICE_TAG]:
                event.tags.remove(tag)
