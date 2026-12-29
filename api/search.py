"""Search box: sightings matching part of a plate, a person's name, or a tag."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import ColumnElement, exists, func, not_, or_, select
from sqlalchemy.orm import Session

from api.audience import Audience, shown_to
from api.models import Event, FaceMatch, Identity, PlateRead, Tag
from api.queries import PAGE_SIZE, _frame_reads, _hidden, newest_first
from vision.plates import normalize_plate

_WILDCARD = re.compile(r"([*?])")
CLOSE_MIN = 4
"""Shortest plate query that also matches reads with one character wrong."""


@dataclass(frozen=True)
class SearchTerms:
    """A search box query split into what plates and what names and tags must match.

    ``plate`` is a LIKE pattern on the normalized plate, ``?`` standing for one
    character and ``*`` for any run; ``close`` are the same pattern with one
    character wrong, for OCR misreads; ``text`` is matched against people's
    names, nicknames and tags, ignoring case.
    """

    plate: str | None
    close: tuple[str, ...]
    text: str

    @classmethod
    def parse(cls, query: str) -> SearchTerms:
        """Build the patterns for one query."""
        parts = _WILDCARD.split(query.upper())
        body = "".join("%" if p == "*" else "_" if p == "?" else normalize_plate(p) for p in parts)
        plate = f"%{body}%" if body.strip("%_") else None
        needle = normalize_plate(query)
        close: tuple[str, ...] = ()
        if plate and body == needle and len(needle) >= CLOSE_MIN:
            close = tuple(f"%{needle[:i]}_{needle[i + 1 :]}%" for i in range(len(needle)))
        return cls(plate, close, " ".join(_WILDCARD.sub(" ", query).split()))

    def plate_patterns(self) -> tuple[str, ...]:
        """Exact and close plate patterns together."""
        return ((self.plate,) if self.plate else ()) + self.close


def _like(pattern: str, value: str) -> bool:
    """Python ``LIKE`` for the alphanumeric patterns ``SearchTerms`` builds."""
    rx = "".join(".*" if c == "%" else "." if c == "_" else re.escape(c) for c in pattern)
    return re.fullmatch(rx, value) is not None


def matching(
    session: Session,
    query: str,
    limit: int = PAGE_SIZE,
    before: Event | None = None,
    since: datetime | None = None,
    *,
    audience: Audience = Audience.ADMIN,
) -> list[Event]:
    """One page of the sightings that match the query, newest first.

    Only among the sightings ``audience`` is shown (``api.audience.shown_to``):
    for anyone but an admin a plate, a name or a tag finds the police
    sightings that carry it (and, for an account, the hot list hits) and
    nothing else, so the search cannot be used to look up anyone's plate or
    face.

    A plate matches when its best read or any frame read on its track contains
    the normalized query, with ``?`` and ``*`` wildcards, or the query with one
    character wrong. A face matches on its person's name or nicknames, and any
    sighting matches on a tag on it, its plate or its person. Hidden plates and
    faces are left out. ``before`` is the last sighting of the previous page;
    ``since``, when given, leaves out sightings that started before it.
    """
    terms = SearchTerms.parse(query)
    conditions: list[ColumnElement[bool]] = []
    patterns = terms.plate_patterns()
    if patterns:
        reads, normalized = _frame_reads()
        conditions.append(or_(*(PlateRead.normalized.like(p) for p in patterns)))
        conditions.append(
            exists(select(1).select_from(reads).where(or_(*(normalized.like(p) for p in patterns))))
        )
    if terms.text:
        conditions.append(
            func.concat_ws(" ", Identity.first_name, Identity.last_name).icontains(
                terms.text, autoescape=True
            )
        )
        conditions.append(Identity.nicknames.icontains(terms.text, autoescape=True))
        conditions.append(
            exists(
                select(1)
                .select_from(Tag)
                .where(Tag.name.icontains(terms.text, autoescape=True))
                .where(
                    (Tag.event_id == Event.id)
                    | (Tag.identity_id == FaceMatch.identity_id)
                    | (Tag.plate == PlateRead.normalized)
                )
            )
        )
    if not conditions:
        return []
    stmt = (
        select(Event)
        .outerjoin(PlateRead)
        .outerjoin(FaceMatch, FaceMatch.event_id == Event.id)
        .outerjoin(Identity, Identity.id == FaceMatch.identity_id)
        .where(or_(*conditions))
        .where(not_(_hidden()))
    )
    shown = shown_to(audience)
    if shown is not None:
        stmt = stmt.where(shown)
    if since is not None:
        stmt = stmt.where(Event.started_at >= since)
    return newest_first(session, stmt, before, limit)


def match_reasons(rows: list[Event], query: str) -> dict[uuid.UUID, str]:
    """Why each search result matched, for the badge on its card."""
    terms = SearchTerms.parse(query)
    text = terms.text.lower()
    reasons: dict[uuid.UUID, str] = {}
    for ev in rows:
        plate = ev.plate
        frames = [normalize_plate(str(r.get("text", ""))) for r in plate.reads] if plate else []
        identity = ev.face.identity if ev.face else None
        if plate and terms.plate and _like(terms.plate, plate.normalized):
            reasons[ev.id] = "plate"
        elif terms.plate and any(_like(terms.plate, f) for f in frames):
            reasons[ev.id] = "a frame read"
        elif plate and any(_like(p, v) for p in terms.close for v in (plate.normalized, *frames)):
            reasons[ev.id] = "close plate"
        elif (
            identity
            and text
            and (text in identity.name.lower() or text in identity.nicknames.lower())
        ):
            reasons[ev.id] = "name"
        else:
            reasons[ev.id] = "tag"
    return reasons
