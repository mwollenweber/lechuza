"""Tags on pictures, identities and plates: adding, removing, counting, and what carries one."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from sqlalchemy import func, not_, select
from sqlalchemy.orm import Session

from api import police
from api.models import Event, Identity, PlateRead, Tag
from api.queries import _hidden, _hidden_plates
from vision.plates import normalize_plate

_TAG_SPACE = re.compile(r"\s+")


def tag_name(raw: str) -> str:
    """Tags are lower case with single spaces, at most 48 characters."""
    return _TAG_SPACE.sub(" ", raw.strip().lower())[:48].strip()


def tags_for_plate(session: Session, normalized: str) -> list[Tag]:
    """Tags on one plate, by name."""
    return list(session.scalars(select(Tag).where(Tag.plate == normalized).order_by(Tag.name)))


def add_tags(session: Session, kind: str, target: str, text: str) -> list[Tag]:
    """Tag a picture, identity or plate; ``text`` may hold several names separated by commas.

    Names already on the target are skipped. Tagging a plate ``police`` makes
    its sightings police vehicle sightings, and tagging it ``not police``
    keeps a public or State Police legend from doing so; see ``api.police``.

    Raises:
        ValueError: On an unknown kind, a missing target, or no usable name.
    """
    names = list(dict.fromkeys(n for n in (tag_name(p) for p in text.split(",")) if n))
    if not names:
        msg = "a tag name is required"
        raise ValueError(msg)
    column, value = _tag_target(session, kind, target)
    have = set(session.scalars(select(Tag.name).where(getattr(Tag, column) == value)))
    added = [Tag(name=n, **{column: value}) for n in names if n not in have]
    session.add_all(added)
    if kind == "plate" and any(tag.name == police.POLICE_TAG for tag in added):
        police.plate_tagged(session, str(value))
    if kind == "plate" and any(tag.name == police.NOT_POLICE_TAG for tag in added):
        police.plate_not_police(session, str(value))
    return added


def _tag_target(session: Session, kind: str, target: str) -> tuple[str, str | uuid.UUID]:
    """The ``tag`` column and value naming one target, after checking the target exists."""
    if kind == "plate":
        plate = normalize_plate(target)
        if not plate or len(plate) > 16:
            msg = "bad plate"
            raise ValueError(msg)
        return "plate", plate
    if kind not in ("event", "identity"):
        msg = "unknown tag kind"
        raise ValueError(msg)
    try:
        key = uuid.UUID(target)
    except ValueError as exc:
        msg = f"bad {kind} id"
        raise ValueError(msg) from exc
    if session.get(Event if kind == "event" else Identity, key) is None:
        msg = f"unknown {kind}"
        raise ValueError(msg)
    return f"{kind}_id", key


def remove_tag(session: Session, tag_id: int) -> Tag:
    """Take a tag off whatever carries it.

    Taking ``police`` off a plate takes the police verdict off the plate's
    sightings that had it only for the tag.

    Raises:
        ValueError: If the tag does not exist.
    """
    tag = session.get(Tag, tag_id)
    if tag is None:
        msg = "unknown tag"
        raise ValueError(msg)
    session.delete(tag)
    if tag.plate is not None and tag.name == police.POLICE_TAG:
        police.plate_untagged(session, tag.plate)
    return tag


@dataclass(frozen=True)
class TagCount:
    """A tag name and how many things carry it, by kind."""

    name: str
    pictures: int
    identities: int
    plates: int


def tag_counts(session: Session) -> list[TagCount]:
    """Every tag in use with its counts, by name."""
    rows = session.execute(
        select(
            Tag.name,
            func.count(Tag.event_id),
            func.count(Tag.identity_id),
            func.count(Tag.plate),
        )
        .group_by(Tag.name)
        .order_by(Tag.name)
    ).all()
    return [TagCount(name, int(e), int(i), int(p)) for name, e, i, p in rows]


@dataclass(frozen=True)
class Tagged:
    """Everything carrying one tag."""

    identities: list[Identity]
    plates: list[str]
    pictures: list[Event]


def tagged(session: Session, name: str, *, include_hidden: bool = True) -> Tagged:
    """The identities, plates and pictures carrying a tag, newest pictures first.

    Without ``include_hidden``, hidden people, plates and pictures are left out.
    """
    name = tag_name(name)
    people_stmt = select(Identity).join(Tag, Tag.identity_id == Identity.id).where(Tag.name == name)
    plates_stmt = (
        select(Tag.plate).where(Tag.name == name, Tag.plate.is_not(None)).order_by(Tag.plate)
    )
    pictures_stmt = (
        select(Event)
        .join(Tag, Tag.event_id == Event.id)
        .where(Tag.name == name)
        .order_by(Event.started_at.desc())
    )
    if not include_hidden:
        people_stmt = people_stmt.where(Identity.hidden.is_(False))
        plates_stmt = plates_stmt.where(Tag.plate.not_in(_hidden_plates()))
        pictures_stmt = pictures_stmt.outerjoin(PlateRead).where(not_(_hidden()))
    people = session.scalars(people_stmt)
    plates = session.scalars(plates_stmt)
    pictures = session.scalars(pictures_stmt)
    return Tagged(
        identities=sorted(people.unique(), key=lambda i: i.label.lower()),
        plates=[p for p in plates if p],
        pictures=list(pictures.unique()),
    )
