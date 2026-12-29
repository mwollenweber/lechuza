"""What the API itself decides about police sightings: tagged plates, labels, and people.

The edge judges a vehicle or a person by what it sees (a marking read,
flashing blue lights, a uniform). Three things are decided here instead,
where the labels and the identities are: a plate an admin tagged ``police``
makes its sightings police vehicle sightings; a police sighting an admin
labeled "not police" is kept off everyone else's timelines, or, for a
face, stays as a face and loses its police tags; and a person in the
gallery carries the ``police`` tag while an admin-confirmed face sighting
of theirs is kept.

A fourth rests on the plate itself: the edge reads the legend printed on a
plate, and a sighting of a State Police plate, a public plate, or a prestige
plate sold only to police officers (Fraternal Order of Police, Commissioned
Police Officer, Retired Law Officer) is a police vehicle sighting
(:func:`mark_government_plate`). A public plate is
on every government vehicle, so a plate an admin tagged ``not police``
makes none.

Beside ``police``, each police sighting is tagged ``vehicle`` or ``human`` for
what was judged (:data:`SUBJECT_TAGS`), so the two can be told apart and listed
on their own; a plate's police sighting is a vehicle's.

A face's verdict is about the clothes of the person it was found on, and
lettering misfires on slogans and costumes, so it is never published on
the edge's word alone. Until an admin labels the face, or the officer
sighting it links to, Police, the face carries no police tag, its person
carries none for it, and nobody but an admin is shown it.

Who is shown which police sighting is decided by :func:`sighting`. A visitor
is shown the police at work: a marked vehicle, a government plate, a plate an
admin tagged, an officer in uniform and the face found on one. An account is
also shown the rest of what counts as police here: a vehicle with an
officer's prestige plate (:data:`PERSONAL_PLATE_REASONS`) and a face
attached to a person who carries the ``police`` tag, whatever they wore
(:func:`tagged_person`). Those say where one person's own car, or one person
off duty, was seen, so they are kept off the pages anyone can open.
"""

from __future__ import annotations

import uuid

from sqlalchemy import ColumnElement, Select, exists, func, not_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.models import Event, FaceMatch, Label, PlateRead, PoliceMatch, Tag

POLICE_TAG = "police"
"""On a plate, this tag makes every sighting of the plate a police vehicle sighting."""

NOT_POLICE_TAG = "not police"
"""On a plate, this tag keeps a government plate's legend from making its sightings police."""

GOVERNMENT_PLATES: dict[str, tuple[str, str, str]] = {
    "state_police": ("lsp_plate", "STATE POLICE", "state police plate"),
    "public": ("public_plate", "PUBLIC", "public plate"),
    "fop": ("fop_plate", "FRATERNAL ORDER OF POLICE", "fop plate"),
    "law_officer": ("officer_plate", "LAW ENFORCEMENT OFFICER", "law officer plate"),
    "retired_law_officer": ("retired_plate", "RETIRED LAW OFFICER", "retired officer plate"),
    "fallen_officer": ("fallen_plate", "GONE BUT NOT FORGOTTEN", "fallen officer plate"),
    "k9s4cops": ("k9_plate", "SUPPORTING LAW ENFORCEMENT K9 UNITS", "k9s4cops plate"),
}
"""Per kind of government plate (``vision.govplates``): the verdict's reason, the legend
shown as its marking, and the tag every sighting of such a plate carries."""

GOVERNMENT_REASONS = frozenset(reason for reason, _, _ in GOVERNMENT_PLATES.values())

PERSONAL_PLATE_REASONS = frozenset(
    GOVERNMENT_PLATES[kind][0]
    for kind in ("fop", "law_officer", "retired_law_officer", "fallen_officer", "k9s4cops")
)
"""The reasons of a verdict that rests on a prestige plate. Those plates are sold for an
officer's own vehicle, a retired officer's, a fallen officer's family's or a supporter's
(``vision.govplates``), so a sighting of one says where a private car was. It is a
police sighting for accounts and is never shown to a visitor (:func:`sighting`)."""

PLATE_REASONS = GOVERNMENT_REASONS | {"plate"}
"""The reasons of a verdict that rests on the license plate: its legend, or an admin's
``police`` tag on it. This is about one sighting, not the car: the edge stores the plate
read and the lettering or lights as two sightings, so a marked car whose plate is also
police can have one verdict of each sort."""

_PLATE_LOCKS = 0x504C4954
"""First key of the advisory locks taken per plate; see :func:`_lock_plate`."""


SUBJECT_KINDS = {"vehicle": "vehicle", "person": "officer", "face": "person"}
"""The event kind each police verdict subject comes on."""

VEHICLE_TAG = "vehicle"
HUMAN_TAG = "human"
SUBJECT_TAGS = {"vehicle": VEHICLE_TAG, "person": HUMAN_TAG, "face": HUMAN_TAG}
"""The tag a police sighting carries beside ``police`` for what was judged police: a
vehicle, or a person (an officer sighting, or the face found on one)."""


def _latest_label() -> ColumnElement[str]:
    """The verdict of the event's newest label, or an empty string."""
    latest = (
        select(Label.verdict)
        .where(Label.event_id == Event.id)
        .order_by(Label.id.desc())
        .limit(1)
        .scalar_subquery()
    )
    return func.coalesce(latest, "")


def _is_face() -> ColumnElement[bool]:
    # Correlated to the event alone, so a query that joins the faces itself can ask too.
    return exists(select(1).where(FaceMatch.event_id == Event.id).correlate(Event))


def labeled_not_police(*, faces: bool = False) -> ColumnElement[bool]:
    """True when the event's latest label says the police verdict was a false positive.

    A face sighting labeled so is still a face sighting and stays where it
    was, so it counts here only with ``faces``: on the police view, and when
    asking whether a person is still police.
    """
    labeled = _latest_label() == "not_police"
    if faces:
        return labeled
    return labeled & not_(_is_face())


def labeled_police() -> ColumnElement[bool]:
    """True when the event's latest label confirms its police verdict."""
    return _latest_label() == "police"


def unconfirmed_face() -> ColumnElement[bool]:
    """True for a face sighting with a police verdict that no admin has confirmed.

    Visitors see no police verdict on such a face, and the police view
    leaves it out for them.
    """
    has_verdict = exists(select(1).where(PoliceMatch.event_id == Event.id).correlate(Event))
    return _is_face() & has_verdict & not_(labeled_police())


def tagged_person() -> ColumnElement[bool]:
    """True for a face sighting attached to a person who carries the ``police`` tag.

    The sighting itself may show nothing of the police: the person was
    confirmed as an officer on another sighting (:func:`sync_identity`) or
    tagged by an admin. Accounts are shown it as a police sighting.
    """
    return exists(
        select(1)
        .select_from(FaceMatch)
        .join(Tag, Tag.identity_id == FaceMatch.identity_id)
        .where(FaceMatch.event_id == Event.id, Tag.name == POLICE_TAG)
        .correlate(Event)
    )


def sighting(*, off_duty: bool, unconfirmed: bool = False) -> ColumnElement[bool]:
    """True for a sighting that is shown as police.

    Left out, as on the police timeline: a sighting an admin labeled "not
    police", and a face whose verdict no admin has confirmed.

    Args:
        off_duty: Count a private vehicle with an officer's prestige plate
            (:data:`PERSONAL_PLATE_REASONS`) and a face attached to a person
            tagged ``police`` (:func:`tagged_person`). For accounts; without
            it this is what a visitor is shown.
        unconfirmed: Count a face whose verdict no admin has confirmed, and a
            sighting labeled "not police". For admins, who review them.
    """
    verdict = select(1).where(PoliceMatch.event_id == Event.id).correlate(Event)
    if not off_duty:
        verdict = verdict.where(PoliceMatch.reason.not_in(PERSONAL_PLATE_REASONS))
    judged: ColumnElement[bool] = exists(verdict)
    if not unconfirmed:
        judged = judged & not_(labeled_not_police(faces=True)) & not_(unconfirmed_face())
    if off_duty:
        return judged | tagged_person()
    return judged


def verdict_tags(police: PoliceMatch) -> list[str]:
    """The tag names a verdict puts on its sighting.

    ``police``, ``vehicle`` or ``human`` for what was judged (:data:`SUBJECT_TAGS`),
    and each marking read.
    """
    subject = SUBJECT_TAGS.get(police.subject or "vehicle", VEHICLE_TAG)
    marks = [POLICE_TAG, subject, *police.markings]
    names = (" ".join(m.lower().split())[:48] for m in marks)
    return list(dict.fromkeys(n for n in names if n))


def tag_sighting(event: Event) -> None:
    """Put the verdict's tags on its sighting, marked as the verdict's own."""
    if event.police is None:
        return
    have = {tag.name for tag in event.tags}
    for name in verdict_tags(event.police):
        if name not in have:
            event.tags.append(Tag(name=name, auto=True))


def tag_on_arrival(event: Event) -> None:
    """Tag a sighting the edge judged police as it is stored, unless it is a face.

    A face waits for an admin (:func:`relabeled`): its tags would say
    publicly that a person is police on lettering read on their clothes.
    """
    if event.police is not None and event.police.subject != "face":
        tag_sighting(event)


def lock_sighting(session: Session, event_id: uuid.UUID) -> bool:
    """Hold a sighting's row until the transaction ends; False when it is not stored.

    The newest label wins, so whoever labels a sighting on what its labels
    are now takes this first: an admin's click and the hourly recheck
    (``api.police_recheck``) then run one after the other, and the second
    sees the first's label. With an officer sighting and its faces, the
    officer sighting is locked first.
    """
    row = select(Event.id).where(Event.id == event_id).with_for_update()
    return session.scalar(row) is not None


def identity_is_police(session: Session, identity_id: uuid.UUID) -> bool:
    """True when an admin confirmed a face sighting of this person as police."""
    stmt = (
        select(Event.id)
        .join(FaceMatch, FaceMatch.event_id == Event.id)
        .join(PoliceMatch, PoliceMatch.event_id == Event.id)
        .where(FaceMatch.identity_id == identity_id, labeled_police())
        .limit(1)
    )
    return session.scalar(stmt) is not None


def sync_identity(session: Session, identity_id: uuid.UUID | None) -> None:
    """Make a person's ``police`` tag follow their confirmed sightings.

    The tag goes on while a face sighting attached to the person is
    labeled police, and comes off when none is left, unless an admin put
    it there by hand (``Tag.auto`` is false). Call it after anything that
    changes which sightings a person has or what they are labeled. The tag
    says the person was seen dressed or lettered as police; it does not
    name them.
    """
    if identity_id is None:
        return
    session.flush()
    tag = session.scalar(select(Tag).where(Tag.identity_id == identity_id, Tag.name == POLICE_TAG))
    if identity_is_police(session, identity_id):
        if tag is None:
            try:
                # A savepoint: the worker and an admin may both get here for the
                # same person, and the loser must not lose its whole transaction.
                with session.begin_nested():
                    session.add(Tag(name=POLICE_TAG, identity_id=identity_id, auto=True))
            except IntegrityError:
                pass
    elif tag is not None and tag.auto:
        session.delete(tag)
        session.flush()


def resync_identities(session: Session) -> None:
    """Take the ``police`` tag off every person whose police sightings are all gone.

    For the retention job: events expire without passing through
    :func:`sync_identity`.
    """
    tagged = select(Tag.identity_id).where(
        Tag.name == POLICE_TAG, Tag.identity_id.is_not(None), Tag.auto.is_(True)
    )
    for identity_id in list(session.scalars(tagged)):
        sync_identity(session, identity_id)


def faces_of(officer_id: uuid.UUID) -> Select[Event]:
    """The face sightings whose verdict rests on the officer sighting ``officer_id``."""
    return (
        select(Event)
        .join(PoliceMatch, PoliceMatch.event_id == Event.id)
        .where(PoliceMatch.subject == "face", PoliceMatch.person_event_id == officer_id)
    )


def relabeled(session: Session, event: Event, verdict: str) -> None:
    """A police sighting was just labeled ``police`` or ``not_police``.

    A vehicle sighting keeps its tags either way; it is the timelines that
    change (:func:`labeled_not_police`). A face sighting labeled "police"
    takes the verdict's tags and its person the ``police`` tag; labeled
    "not police" it is still a good face sighting, and the tags the
    verdict put on it come off while an admin's stay. An officer sighting
    passes its label on to the faces whose verdict rests on it, as a label
    of their own, so the person behind a false positive loses the tag too.
    """
    if event.police is None:
        return
    if event.kind == "officer":
        for face in session.scalars(faces_of(event.id)).unique():
            session.add(Label(event_id=face.id, verdict=verdict, true_text=""))
            relabeled(session, face, verdict)
        return
    if event.face is None:
        return
    if verdict == "not_police":
        for tag in [t for t in event.tags if t.auto]:
            event.tags.remove(tag)
    else:
        tag_sighting(event)
    sync_identity(session, event.face.identity_id)


def drop_orphaned_faces(session: Session) -> None:
    """Take the verdict off faces whose officer sighting is gone and that no admin confirmed.

    A face's verdict is a copy of its officer's; once an admin deletes the
    officer sighting, or it expires, an unconfirmed copy has no evidence
    left. A face an admin labeled police keeps its verdict and its tags.
    """
    officer = select(1).where(Event.id == PoliceMatch.person_event_id).correlate(PoliceMatch)
    orphans = select(PoliceMatch).where(
        PoliceMatch.subject == "face",
        PoliceMatch.person_event_id.is_not(None),
        not_(exists(officer)),
    )
    for verdict in list(session.scalars(orphans)):
        face = session.get(Event, verdict.event_id)
        if face is None or (face.label is not None and face.label.verdict == "police"):
            continue
        for tag in [t for t in face.tags if t.auto]:
            face.tags.remove(tag)
        face.police = None
        session.flush()
        if face.face is not None:
            sync_identity(session, face.face.identity_id)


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
    _tag_vehicle(event)


def _tag_vehicle(event: Event) -> None:
    """Tag a plate's police sighting ``vehicle``, as the verdict's own (``auto``)."""
    if all(tag.name != VEHICLE_TAG for tag in event.tags):
        event.tags.append(Tag(name=VEHICLE_TAG, auto=True))


def _untag_vehicle(event: Event) -> None:
    """Take off the ``vehicle`` tag :func:`_tag_vehicle` put on; one an admin added stays."""
    for tag in [t for t in event.tags if t.name == VEHICLE_TAG and t.auto]:
        event.tags.remove(tag)


def plate_is_not_police(session: Session, normalized: str) -> bool:
    """True when an admin tagged this plate ``not police``; holds the plate's lock until commit."""
    _lock_plate(session, normalized)
    tagged = select(Tag.id).where(Tag.plate == normalized, Tag.name == NOT_POLICE_TAG).limit(1)
    return session.scalar(tagged) is not None


def mark_government_plate(
    event: Event, kind: str, *, score: float, reads: list[dict[str, object]], police: bool
) -> None:
    """Tag a sighting of a government plate with its kind and, with ``police``, make it police.

    The sighting always takes the kind's tag (``state police plate``,
    ``public plate``). With ``police`` it becomes a police vehicle sighting
    whose reason names the kind, whose marking is the legend and whose
    score is the edge's confidence in the legend it read. A sighting that
    already has a verdict keeps it.

    Args:
        event: The plate sighting being stored.
        kind: A key of :data:`GOVERNMENT_PLATES`.
        score: The edge's confidence in what it read on the plate.
        reads: The text lines read on the plate crop, kept as evidence.
        police: The edge counts this kind as police and the plate is not
            tagged ``not police``.
    """
    reason, legend, kind_tag = GOVERNMENT_PLATES[kind]
    names = {tag.name for tag in event.tags}
    if kind_tag not in names:
        event.tags.append(Tag(name=kind_tag, auto=True))
    if not police or event.police is not None:
        return
    event.police = PoliceMatch(
        score=score,
        reason=reason,
        markings=[legend],
        reads=reads,
        lights={},
        appearance=None,
        vehicle={},
        tag_added=POLICE_TAG not in names,
    )
    if event.police.tag_added:
        event.tags.append(Tag(name=POLICE_TAG))
    _tag_vehicle(event)


def plate_not_police(session: Session, normalized: str) -> None:
    """A plate was just tagged ``not police``: its legend no longer makes sightings police.

    The verdicts :func:`mark_government_plate` put on the plate's stored
    sightings come off, with the ``police`` tag each added. The kind's tag
    stays: the plate is still a public plate. Taking ``not police`` off
    again changes later sightings only. A plate an admin also tagged
    ``police`` keeps its sightings police, for the tag, as a sighting
    arriving now would be.
    """
    tagged = plate_is_police(session, normalized)
    for event in session.scalars(_sightings_of(normalized)).unique():
        verdict = event.police
        if verdict is None or verdict.reason not in GOVERNMENT_REASONS:
            continue
        event.police = None
        if verdict.tag_added:
            for tag in [t for t in event.tags if t.name == POLICE_TAG]:
                event.tags.remove(tag)
        _untag_vehicle(event)
        if tagged:
            # Flushed first: the verdict taken off and the one put on share a primary key.
            session.flush()
            mark_police_plate(event)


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
        _untag_vehicle(event)
