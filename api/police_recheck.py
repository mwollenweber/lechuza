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
    "police" again is not overruled. Run with :func:`recheck`.
"""

from __future__ import annotations

import logging
import sys
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Final

from sqlalchemy import ColumnElement, exists, not_, select
from sqlalchemy.orm import Session

from api.db import make_engine, make_session_factory
from api.models import Event, Label, PoliceMatch
from api.police import faces_of, relabeled, verdict_tags
from api.settings import Settings

log = logging.getLogger(__name__)

BAR_KEY = "lights_min_bar_fraction"
RED_KEY = "lights_min_red_fraction"
_BATCH: Final = 500
RETIRED_MARKINGS: Final = frozenset({"ERO"})
"""Words that marked a person by themselves and no longer do; see :func:`recheck_words`.

ERO (an arm of ICE) left the edge's defaults on 2026-12-22: the street
cameras read those three letters off things that are not police
(``docs/DECISIONS.md``). A sighting with one of these beside another
marking is left alone, so an edge may still list one under
``police.personnel.paired``; listed under ``markings``, what it makes is
labeled here."""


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


def _on_retired_words(session: Session, subject: str) -> list[Event]:
    """The unlabeled ``subject`` sightings judged by lettering that is all retired words."""
    rows = session.execute(
        select(PoliceMatch.event_id, PoliceMatch.markings).where(
            PoliceMatch.subject == subject,
            PoliceMatch.reason == "markings",
            not_(exists(select(1).where(Label.event_id == PoliceMatch.event_id))),
        )
    )
    wanted = [event_id for event_id, markings in rows if _only_retired(markings)]
    found: list[Event] = []
    for i in range(0, len(wanted), _BATCH):
        batch = wanted[i : i + _BATCH]
        found += session.scalars(select(Event).where(Event.id.in_(batch))).unique()
    return found


def _verdict(session: Session, event_id: uuid.UUID) -> str:
    """The verdict of the newest label on a sighting, or an empty string."""
    newest = select(Label.verdict).where(Label.event_id == event_id).order_by(Label.id.desc())
    return session.scalar(newest.limit(1)) or ""


def _label_not_police(session: Session, event: Event) -> None:
    """Label one sighting as an admin's click would, and say so in the log."""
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


def recheck_words(session: Session) -> int:
    """Label "not police" the unlabeled person sightings that rest on retired words alone.

    An officer sighting takes the label and passes it to the faces found on
    that person (:func:`api.police.relabeled`), so their people lose the
    ``police`` tag with it. An officer sighting with a face an admin
    confirmed as police is left, faces and all: an admin's word outranks
    the rule. A face whose officer sighting is not stored, or is labeled
    "not police", takes the label by itself.

    Returns:
        The number of sightings labeled here; the faces that followed their
        officer are not counted. The caller commits.
    """
    labeled = 0
    for officer in _on_retired_words(session, "person"):
        faces = list(session.scalars(faces_of(officer.id)).unique())
        if any(_verdict(session, face.id) == "police" for face in faces):
            continue
        _label_not_police(session, officer)
        labeled += 1
    session.flush()
    for face in _on_retired_words(session, "face"):
        officer_id = face.police.person_event_id if face.police is not None else None
        if (
            officer_id is not None
            and session.get(Event, officer_id) is not None
            and _verdict(session, officer_id) != "not_police"
        ):
            continue  # its officer sighting is unlabeled or confirmed: the face goes with it
        _label_not_police(session, face)
        labeled += 1
    session.flush()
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
