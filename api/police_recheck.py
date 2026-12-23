"""Hold stored police sightings to the rules in force now: the lights limits and the words.

Lights first. The edge decides whether flashing blue is a light bar's when a vehicle
leaves the frame, with the limits it had then
(``police.lights.min_bar_fraction`` and ``min_red_fraction``; each event
records them in ``thresholds``). When the limits are tightened, the
sightings made before stay police, and the timeline, the map and the
stats go on showing the lit signs of ride-hail cars the new limits were
set to turn away. Two things are done about that here:

:func:`recheck`
    Takes the police verdict, and the tags it put there, off every
    unlabeled lights-only vehicle sighting that was judged under looser
    limits than its camera's newest and fails them. The sighting itself
    stays, as a plain vehicle sighting. A labeled sighting is never
    touched: an admin's word outranks the rule. The worker runs it hourly;
    ``python -m api.police_recheck`` runs it once.

:func:`score`
    Replays the limits over the lights-only sightings labeled "police" and
    "not police" and counts what they keep and drop, for the health page.
    It changes nothing, least of all the limits: moving one trades missed
    units against signs, which is the owner's call.

A camera's limits now are those of its newest police vehicle sighting that
records them; a camera with none yet is left alone by :func:`recheck` and
scored against :data:`DEFAULT_LIMITS`. Only the peaks of a pass are
stored, not its frames, so the size test is what is replayed. Whether the
red strobed (``red_flashing``) is known only for sightings made since
2026-12-14; an older one with enough red is given the benefit of the doubt
and kept.

Then the words. A word can leave the lists that mark a person
(``edge.config``) because on a street it was read off things that are not
police. The sightings it made stay stored as police, and an edge that has
not been updated goes on sending more.

:func:`recheck_words`
    Labels "not police" every unlabeled person sighting whose only
    markings are words of :data:`RETIRED_MARKINGS`, and the faces found on
    that person, as an admin's click on the sighting would. Nothing is
    deleted: the sighting, its pictures and its verdict stay. The label
    takes it off the map, the stats and every timeline but an admin's,
    where it shows as a false positive, and an admin who labels it
    "police" again is not overruled. A sighting on which one of
    :data:`NEW_MARKINGS` was read is left to an admin. Run with :func:`recheck`.
"""

from __future__ import annotations

import logging
import re
import sys
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Final

from sqlalchemy import ColumnElement, exists, not_, select
from sqlalchemy.orm import Session

from api.db import make_engine, make_session_factory
from api.models import Event, Label, PoliceMatch
from api.police import faces_of, lock_sighting, relabeled, verdict_tags
from api.settings import Settings

log = logging.getLogger(__name__)

BAR_KEY = "lights_min_bar_fraction"
RED_KEY = "lights_min_red_fraction"
RETIRED_MARKINGS: Final = frozenset({"ERO"})
"""Words that marked a person by themselves and no longer do; see :func:`recheck_words`.

ERO (an arm of ICE) left the edge's defaults on 2026-12-22: the street
cameras read those three letters off things that are not police
(``docs/DECISIONS.md``). A sighting with one of these beside another
marking is left alone, so an edge may still list one under
``police.personnel.paired``; listed under ``markings``, what it makes is
labeled here."""
NEW_MARKINGS: Final = ("BORDER PATROL", "FEDERALAGENT")
"""Words that mark a person by themselves since 2026-12-22 (``edge.config``).

An edge from before stored them among the lines it read and not among the
markings, so a sighting whose only marking is retired may still be an
officer by the words in force now. :func:`recheck_words` leaves it to an
admin. Words the edge knew then need no second look: it judged them."""
_NOT_WORD: Final = re.compile(r"[^A-Z0-9]+")
_FOLD: Final = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"})
_PREFIX_FROM: Final = 5
"""These three as in ``vision.police``; a test holds them together."""


@dataclass(frozen=True)
class Limits:
    """What flashing blue must reach to be a light bar's; see ``vision.police``."""

    min_bar_fraction: float
    min_red_fraction: float

    def looser_than(self, other: Limits) -> bool:
        """True when these would pass a vehicle that ``other`` turns away."""
        return (
            self.min_bar_fraction < other.min_bar_fraction
            or self.min_red_fraction < other.min_red_fraction
        )

    def keep(self, lights: dict[str, object]) -> bool:
        """Whether a pass with these recorded lights is a light bar's under these limits."""
        if _number(lights.get("blue_peak")) >= self.min_bar_fraction:
            return True
        strobed = lights.get("red_flashing", True) is not False
        return strobed and _number(lights.get("red_peak")) >= self.min_red_fraction


DEFAULT_LIMITS = Limits(min_bar_fraction=0.2, min_red_fraction=0.05)
"""The edge's defaults (``vision.police.BAR_BLUE_SHARE`` and ``BAR_RED_SHARE``), for
scoring a camera that has sent no sighting recording its own."""

NO_LIMITS = Limits(min_bar_fraction=0.0, min_red_fraction=0.0)
"""What a sighting from before the limits existed was judged under: every strobe passed."""


def _number(value: object) -> float:
    return float(value) if isinstance(value, int | float) else 0.0


def limits_of(thresholds: dict[str, float] | None) -> Limits | None:
    """The lights limits an event's ``thresholds`` record, if they record both."""
    if not thresholds or BAR_KEY not in thresholds or RED_KEY not in thresholds:
        return None
    return Limits(_number(thresholds[BAR_KEY]), _number(thresholds[RED_KEY]))


def current_limits(session: Session) -> dict[str, Limits]:
    """Per camera, the limits its newest police vehicle sighting was judged under."""
    rows = session.execute(
        select(Event.camera_id, Event.thresholds)
        .join(PoliceMatch, PoliceMatch.event_id == Event.id)
        .where(PoliceMatch.subject == "vehicle")
        .order_by(Event.started_at.desc())
    )
    found: dict[str, Limits] = {}
    for camera_id, thresholds in rows:
        if camera_id not in found and (limits := limits_of(thresholds)) is not None:
            found[camera_id] = limits
    return found


def _lights_only(*, labeled: bool) -> list[ColumnElement[bool]]:
    has_label = exists(select(1).where(Label.event_id == Event.id))
    return [
        PoliceMatch.subject == "vehicle",
        PoliceMatch.reason == "lights",
        has_label if labeled else not_(has_label),
    ]


def recheck(session: Session) -> int:
    """Take the verdict off unlabeled lights-only sightings the limits now turn away.

    Returns:
        The number of sightings that lost their police verdict. The caller commits.
    """
    now = current_limits(session)
    if not now:
        return 0
    events = session.scalars(
        select(Event)
        .join(PoliceMatch, PoliceMatch.event_id == Event.id)
        .where(Event.camera_id.in_(now), *_lights_only(labeled=False))
    ).unique()
    removed = 0
    for event in events:
        police = event.police
        if police is None:  # pragma: no cover - the join asks for one
            continue
        limits = now[event.camera_id]
        then = limits_of(event.thresholds) or NO_LIMITS
        if not then.looser_than(limits) or limits.keep(police.lights):
            continue
        # The figures go to the log: once the verdict is gone they are nowhere else.
        log.info(
            "police verdict removed: flashing blue is not a light bar's under the limits now",
            extra={
                "event_id": str(event.id),
                "camera": event.camera_id,
                "started_at": event.started_at.isoformat(),
                "lights": police.lights,
                "judged_under": [then.min_bar_fraction, then.min_red_fraction],
                "limits": [limits.min_bar_fraction, limits.min_red_fraction],
            },
        )
        names = set(verdict_tags(police))
        for tag in [t for t in event.tags if t.auto and t.name in names]:
            event.tags.remove(tag)
        event.police = None
        removed += 1
    session.flush()
    if removed:
        log.info("police recheck", extra={"removed": removed})
    return removed


def _only_retired(markings: Iterable[object] | None) -> bool:
    """True when ``markings`` names at least one word and every one is retired."""
    words = {" ".join(str(word).upper().split()) for word in markings or ()} - {""}
    return bool(words) and words <= RETIRED_MARKINGS


def _reads_new_marking(reads: Iterable[Mapping[str, object]] | None) -> bool:
    """True when a stored line of lettering holds one of :data:`NEW_MARKINGS`.

    Compared as ``vision.police.find_markings`` does, which the API image
    does not carry: digits that look like letters folded, the words next to
    each other on one line, a word of five letters or more also matching
    the start of a longer one.
    """
    for read in reads or ():
        words = _NOT_WORD.sub(" ", str(read.get("text", "")).upper()).translate(_FOLD).split()
        for marking in NEW_MARKINGS:
            keys = marking.split()
            for i in range(len(words) - len(keys) + 1):
                pairs = zip(words[i : i + len(keys)], keys, strict=True)
                if all(w == k or (len(k) >= _PREFIX_FROM and w.startswith(k)) for w, k in pairs):
                    return True
    return False


def _on_retired_words(session: Session, subject: str) -> list[uuid.UUID]:
    """The unlabeled ``subject`` sightings judged by lettering that is all retired words."""
    rows = session.execute(
        select(PoliceMatch.event_id, PoliceMatch.markings, PoliceMatch.reads).where(
            PoliceMatch.subject == subject,
            PoliceMatch.reason == "markings",
            not_(exists(select(1).where(Label.event_id == PoliceMatch.event_id))),
        )
    )
    return [
        event_id
        for event_id, markings, reads in rows
        if _only_retired(markings) and not _reads_new_marking(reads)
    ]


def _verdict(session: Session, event_id: uuid.UUID) -> str:
    """The verdict of the newest label on a sighting, or an empty string."""
    newest = select(Label.verdict).where(Label.event_id == event_id).order_by(Label.id.desc())
    return session.scalar(newest.limit(1)) or ""


def _label_not_police(session: Session, event_id: uuid.UUID) -> bool:
    """Label one locked sighting as an admin's click would, and say so in the log."""
    event = session.get(Event, event_id)
    if event is None:  # pragma: no cover - its row is locked
        return False
    log.info(
        "police sighting labeled not police: it rests on a word that no longer marks a person",
        extra={
            "event_id": str(event.id),
            "camera": event.camera_id,
            "started_at": event.started_at.isoformat(),
            "markings": list(event.police.markings) if event.police is not None else [],
        },
    )
    session.add(Label(event_id=event.id, verdict="not_police", true_text=""))
    relabeled(session, event, "not_police")
    return True


def _recheck_officer(session: Session, officer_id: uuid.UUID) -> bool:
    """Label one officer sighting, unless it is gone or an admin has spoken meanwhile."""
    if not lock_sighting(session, officer_id) or _verdict(session, officer_id):
        return False
    for face_id in sorted(face.id for face in session.scalars(faces_of(officer_id)).unique()):
        if lock_sighting(session, face_id) and _verdict(session, face_id) == "police":
            return False
    return _label_not_police(session, officer_id)


def _recheck_face(session: Session, face_id: uuid.UUID) -> bool:
    """Label one face whose officer sighting is not stored or is labeled "not police"."""
    officer_id = session.scalar(
        select(PoliceMatch.person_event_id).where(PoliceMatch.event_id == face_id)
    )
    if (
        officer_id is not None
        and lock_sighting(session, officer_id)
        and _verdict(session, officer_id) != "not_police"
    ):
        return False  # its officer sighting is unlabeled or confirmed: the face goes with it
    if not lock_sighting(session, face_id) or _verdict(session, face_id):
        return False
    return _label_not_police(session, face_id)


def recheck_words(session: Session) -> int:
    """Label "not police" the unlabeled person sightings that rest on retired words alone.

    An officer sighting takes the label and passes it to the faces found on
    that person (:func:`api.police.relabeled`), so their people lose the
    ``police`` tag with it. An officer sighting with a face an admin
    confirmed as police is left, faces and all: an admin's word outranks
    the rule. So is one on which a word was read that marks a person now
    and did not then (:data:`NEW_MARKINGS`). A face whose officer sighting
    is not stored, or is labeled "not police", takes the label by itself.

    Commits after each sighting. Each is locked and its labels read again
    before it is labeled, so an admin who labels it while this runs is not
    overruled, and is kept waiting for one sighting at most.

    Returns:
        The number of sightings labeled here; the faces that followed their
        officer are not counted.
    """
    labeled = 0
    for subject, one in (("person", _recheck_officer), ("face", _recheck_face)):
        for event_id in _on_retired_words(session, subject):
            labeled += one(session, event_id)
            session.commit()
    if labeled:
        log.info("police recheck: retired words", extra={"labeled": labeled})
    return labeled


@dataclass
class Score:
    """What the limits make of the labeled lights-only sightings."""

    police_kept: int = 0
    police_dropped: int = 0
    not_police_kept: int = 0
    not_police_dropped: int = 0
    limits: dict[str, Limits] = field(default_factory=dict[str, Limits])
    """The limits each camera with labeled sightings was scored against."""

    @property
    def labeled(self) -> int:
        """Every labeled lights-only sighting counted."""
        return (
            self.police_kept + self.police_dropped + self.not_police_kept + self.not_police_dropped
        )


def score(session: Session) -> Score:
    """Replay each camera's limits over its labeled lights-only sightings."""
    now = current_limits(session)
    result = Score()
    events = session.scalars(
        select(Event)
        .join(PoliceMatch, PoliceMatch.event_id == Event.id)
        .where(*_lights_only(labeled=True))
    ).unique()
    for event in events:
        label, police = event.label, event.police
        if label is None or police is None or label.verdict not in {"police", "not_police"}:
            continue
        limits = now.get(event.camera_id, DEFAULT_LIMITS)
        result.limits[event.camera_id] = limits
        kept = "kept" if limits.keep(police.lights) else "dropped"
        name = f"{label.verdict}_{kept}"
        setattr(result, name, getattr(result, name) + 1)
    return result


def run(settings: Settings) -> int:
    """Recheck once against the configured database; returns the number of sightings changed."""
    sessions = make_session_factory(make_engine(settings.database_url))
    with sessions() as session:
        changed = recheck(session) + recheck_words(session)
        session.commit()
    return changed


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    sys.exit(0 if run(Settings.from_env()) >= 0 else 1)
