"""Police personnel evidence: lettering on clothing and gear, and how a person is dressed.

The person counterpart of ``vision.police``. Two kinds of signal are
gathered on a person box and judged over the person's whole pass.

Lettering: the scene text reader (``vision.text``) reads the crop and the
words are compared with configured lists (:func:`person_markings`), with
the same folding and whole-word rule as on vehicles. Agency names that
rarely appear on anything but a uniform (NOPD, SHERIFF, FBI, HSI) count
alone. Words that also appear on slogans, costumes and civilian jobs
(POLICE, ICE, AGENT, SWAT) count only beside another marking read on the
person in the same frame: ``POLICE ICE`` is a vest, ``ICE OUT`` is a
shirt. A frame in which a negating word is also read on the person
(``ABOLISH ICE``, ``DEFUND POLICE``) gives no marking, and a word such as
``NO`` cancels only the marking it stands right before.

Looks (optional): the CLIP image encoder of ``vision.appearance`` with one
linear head per look in :data:`LOOKS`. ``uniform`` and ``tactical`` (the
helmet, plate carrier and rifle of a SWAT team) are scored on the whole
person, ``badge`` on the torso, where a badge or an agency name is large
enough to count for anything. The shipped heads are trained on labelled
crops of press photographs and measured on photographs held out
(``docs/DECISIONS.md``, 2026-12-22), not on this site's cameras; whether a
look can make a verdict by itself is the caller's choice
(:func:`judge_person`).

Nothing here identifies anyone. A verdict says that a person is dressed or
labelled as law enforcement, not who they are.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import ClassVar, Final, Protocol

import numpy as np

from vision.appearance import ImageEmbedder, LinearHead
from vision.image import Frame
from vision.police import (
    MAX_SAMPLES_KEPT,
    PREFIX_MATCH_FROM,
    Appearance,
    Marking,
    Observation,
    TrackedVehicle,
    TrackKeeper,
    find_markings,
    fold,
    summarize_appearance,
)
from vision.text import TextRead

LOOKS: Final = ("uniform", "tactical", "badge")
"""What a person can look like, each with a head of its own: a patrol uniform,
the militarised kit of a tactical team, and plain clothes marked as law
enforcement (a badge on the belt or on a chain, an agency polo, a raid
jacket), which keeps the name ``badge``."""
TORSO: Final = (0.12, 0.62)
"""Top and bottom of the torso as fractions of a person box's height: below
the head, above the legs. The badge head is scored on this band."""
PATH_KEPT: Final = 240
"""Positions kept on a person's track for matching faces to it; the latest."""
HEAD_BAND: Final = (-0.15, 0.35)
"""Where a face may be on a person, as fractions of their box's height from its top:
a little above it, where the detector cut through the head, down to the chest of
someone bending. A face lower than that belongs to somebody else."""
HEAD_SIDE: Final = 0.1
"""How far beside a person's box, as a fraction of its width, their face may be."""
HEAD_AT: Final = 0.1
"""Where the head's centre usually is, as a fraction of the box's height from its top."""
MATCH_TOLERANCE_S: Final = 2.0
"""How far apart in time a face and a person's position may be and still be compared."""


def negated(reads: Sequence[TextRead], negations: Sequence[str]) -> bool:
    """True when any of ``negations`` is a whole word of any read.

    The words on one person in one frame are taken together: OCR splits
    stacked lettering into lines, so ``ABOLISH`` and ``ICE`` arrive as two.
    """
    wanted = {fold(word) for word in negations} - {""}
    return any(word in wanted for read in reads for word in fold(read.text).split())


def _matches(word: str, key: str) -> bool:
    return word == key or (len(key) >= PREFIX_MATCH_FROM and word.startswith(key))


def _cancelled(text: str, marking: str, before: set[str]) -> bool:
    """True when ``marking`` is read in ``text`` only right after a word of ``before``.

    A marking of several words (``BORDER PATROL``) is found where its words
    stand together, as :func:`vision.police.find_markings` finds it, and the
    word before its first is the one that cancels it.
    """
    keys = fold(marking).split()
    words = fold(text).split()
    span = len(keys)
    places = [
        i
        for i in range(len(words) - span + 1)
        if all(_matches(w, k) for w, k in zip(words[i : i + span], keys, strict=True))
    ]
    return bool(places) and all(i > 0 and words[i - 1] in before for i in places)


def person_markings(
    reads: Sequence[TextRead],
    markings: Sequence[str],
    *,
    paired: Sequence[str] = (),
    unless: Sequence[str] = (),
    unless_before: Sequence[str] = (),
) -> list[Marking]:
    """The markings that make one frame's lettering on a person evidence of police.

    Args:
        reads: The lines read on the person in one frame.
        markings: Words that count alone (NOPD, SHERIFF, FBI).
        paired: Words that count only when at least two distinct configured
            words, from either list, are read on the person in this frame
            (``POLICE ICE``, ``FEDERAL AGENT``). Alone they are too common on
            shirts, signs and civilian jackets.
        unless: Words that, read anywhere on the person in this frame, mean a
            slogan: no marking at all (:func:`negated`).
        unless_before: Words that cancel a marking they stand right before in
            the same line (``NO ICE``), and nothing else, so ``BADGE NO 4521``
            on a vest that reads POLICE does not cancel it.

    Returns:
        One entry per read and marking, as :func:`vision.police.find_markings`.
    """
    if negated(reads, unless):
        return []
    before = {fold(word) for word in unless_before} - {""}
    found = [
        m
        for m in find_markings(reads, [*markings, *paired])
        if not _cancelled(m.text, m.marking, before)
    ]
    alone = {fold(word) for word in markings}
    if len({fold(m.marking) for m in found}) >= 2:
        return found
    return [m for m in found if fold(m.marking) in alone]


def torso(image: Frame) -> Frame:
    """The chest-to-waist band of a person crop; see :data:`TORSO`."""
    height = image.shape[0]
    top, bottom = int(height * TORSO[0]), max(int(height * TORSO[1]), int(height * TORSO[0]) + 1)
    return np.ascontiguousarray(image[top:bottom])


class LooksBackend(Protocol):
    """Scores how much a person crop shows each look in :data:`LOOKS`."""

    def score(self, image: Frame) -> dict[str, float]:
        """Probability in ``[0, 1]`` per look."""


def bundled_looks_head(look: str, model: str) -> Path:
    """The head shipped with the package for ``look`` and ``model``."""
    name = f"personnel-{look}-{model}.npz"
    with resources.as_file(resources.files("vision.heads") / name) as path:
        return Path(path)


def load_looks_heads(model: str, directory: Path | None = None) -> dict[str, LinearHead]:
    """One head per look, from ``directory`` or, without one, the package.

    Raises:
        FileNotFoundError: A head is missing; ``scripts/police_head.py prompts
            --subject <look>`` makes one from text, ``train --set`` from labelled crops.
    """
    heads: dict[str, LinearHead] = {}
    for look in LOOKS:
        path = (
            directory / f"personnel-{look}-{model}.npz"
            if directory is not None
            else bundled_looks_head(look, model)
        )
        if not path.is_file():
            msg = (
                f"no {look} head for {model} at {path}; "
                f"make one with `scripts/police_head.py prompts --subject {look}`"
            )
            raise FileNotFoundError(msg)
        heads[look] = LinearHead.load(path)
    return heads


class ClipPersonLooks:
    """An image encoder and one head per look: the :class:`LooksBackend` the edge runs.

    Args:
        embedder: The image encoder (``vision.appearance.ClipImageEmbedder``).
        heads: One head per look in :data:`LOOKS`, computed for that encoder.
        model: The encoder's name, checked against each head's.
        model_versions: What the encoder reports about itself, recorded on events.

    Raises:
        ValueError: A look has no head, or a head is for another encoder.
    """

    def __init__(
        self,
        embedder: ImageEmbedder,
        heads: Mapping[str, LinearHead],
        *,
        model: str = "",
        model_versions: Mapping[str, str] | None = None,
    ) -> None:
        missing = [look for look in LOOKS if look not in heads]
        if missing:
            msg = f"no head for {', '.join(missing)}"
            raise ValueError(msg)
        for look, head in heads.items():
            if head.model and model and head.model != model:
                msg = f"{look} head was computed for {head.model!r}, encoder is {model!r}"
                raise ValueError(msg)
        self._embedder = embedder
        self._heads = {look: heads[look] for look in LOOKS}
        self.model_versions = {
            **(model_versions or {}),
            **{
                f"looks_head_{look}": f"{head.kind}:{head.meta.get('id', 'unknown')}"
                for look, head in self._heads.items()
            },
        }

    def score(self, image: Frame) -> dict[str, float]:
        """Embed the person and the torso once each and apply the heads."""
        if image.size == 0:
            return dict.fromkeys(LOOKS, 0.0)
        whole = self._embedder.embed(image)
        chest = self._embedder.embed(torso(image))
        return {
            look: head.probability(chest if look == "badge" else whole)
            for look, head in self._heads.items()
        }


@dataclass(frozen=True)
class PersonObservation(Observation):
    """One analysed frame's view of one person."""

    looks: Mapping[str, float] | None = None
    """Probability per look, when the looks signal ran on the crop."""


def _looks() -> dict[str, deque[float]]:
    return {look: deque(maxlen=MAX_SAMPLES_KEPT) for look in LOOKS}


def _path() -> deque[tuple[float, float, float, float, float]]:
    return deque(maxlen=PATH_KEPT)


@dataclass
class TrackedPerson(TrackedVehicle):
    """One person across the frames they were visible in, with everything read on them."""

    shots_kept: ClassVar[int] = 1
    """An officer event carries one picture of the person."""

    looks: dict[str, deque[float]] = field(default_factory=_looks, repr=False)
    path: deque[tuple[float, float, float, float, float]] = field(default_factory=_path, repr=False)
    """``(captured_at, x1, y1, x2, y2)`` per observation in a current box, the box as
    fractions of the frame. Somebody else's face may be in an old box."""
    sure_marked_frames: int = 0
    """The :attr:`marked_frames` seen in a current box: the lettering is this person's."""

    def record(self, seen: Observation, frame: Frame, captured_at: float, seq: int) -> None:
        """Add one observation; see :meth:`vision.police.TrackedVehicle.record`."""
        super().record(seen, frame, captured_at, seq)
        if not seen.current:
            return  # no place and no looks: whoever is in the box now may be another person
        if seen.markings:
            self.sure_marked_frames += 1
        height, width = frame.shape[:2]
        box = seen.detection.box
        self.path.append(
            (
                captured_at,
                box.x1 / max(1, width),
                box.y1 / max(1, height),
                box.x2 / max(1, width),
                box.y2 / max(1, height),
            )
        )
        scores = seen.looks if isinstance(seen, PersonObservation) else None
        for look, score in (scores or {}).items():
            if look in self.looks:
                self.looks[look].append(score)

    def forget_pixels(self) -> None:
        """Drop the best crop and its frame; the path is all a finished track is kept for."""
        self._best = None
        self._shots.clear()

    def covers(self, at: float, x: float, y: float) -> float | None:
        """How far a face at ``(x, y)`` at time ``at`` is from this person's head, if theirs.

        The box compared is the one observed nearest to ``at``, when that is
        within :data:`MATCH_TOLERANCE_S`. The face must lie in the head band
        of the box (:data:`HEAD_BAND`, :data:`HEAD_SIDE`): a little above
        it, since the detector's box often cuts through the head, and never
        on the body, where a face is somebody else's. Coordinates are
        fractions of the frame, so a face found on one stream matches a
        person tracked on another.

        Returns:
            The distance from the face to where this person's head usually
            is (:data:`HEAD_AT`), across in box widths and down in box
            heights, so people near and far compare fairly; ``None`` when the face is outside
            the head band or no position is near enough in time.
        """
        if not self.path:
            return None
        when, x1, y1, x2, y2 = min(self.path, key=lambda p: abs(p[0] - at))
        width, height = max(x2 - x1, 1e-9), max(y2 - y1, 1e-9)
        side = width * HEAD_SIDE
        inside = (
            x1 - side <= x <= x2 + side
            and y1 + height * HEAD_BAND[0] <= y <= y1 + height * HEAD_BAND[1]
        )
        if abs(when - at) > MATCH_TOLERANCE_S or not inside:
            return None
        head_x, head_y = (x1 + x2) / 2, y1 + height * HEAD_AT
        return float(np.hypot((x - head_x) / width, (y - head_y) / height))


@dataclass(frozen=True)
class PersonVerdict:
    """Whether a tracked person is law enforcement, and on what grounds."""

    police: bool
    score: float
    markings: tuple[str, ...]
    """Distinct configured words read on the person, in reading order."""
    reason: str
    """``markings``, one of :data:`LOOKS`, or ``none``."""
    looks: Mapping[str, Appearance] | None = None
    """What each look's scores added up to, when the looks signal ran."""

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {
            "police": self.police,
            "score": round(self.score, 4),
            "markings": list(self.markings),
            "reason": self.reason,
            "looks": {look: seen.to_dict() for look, seen in self.looks.items()}
            if self.looks is not None
            else None,
        }


def summarize_looks(
    samples: Mapping[str, Sequence[float]], *, threshold: float = 0.9, min_samples: int = 3
) -> dict[str, Appearance]:
    """Judge each look's run of per-crop probabilities by its median."""
    return {
        look: summarize_appearance(
            list(samples.get(look, ())), threshold=threshold, min_samples=min_samples
        )
        for look in LOOKS
    }


def judge_person(
    markings: Sequence[Marking],
    looks: Mapping[str, Appearance] | None = None,
    *,
    marked_frames: int = 1,
    min_marked_frames: int = 1,
    looks_decide: bool = False,
) -> PersonVerdict:
    """Combine the signals: a configured word read on the person decides, then a matched look.

    Lettering decides only when it was read in at least
    ``min_marked_frames`` of the person's frames. Without it, the look with
    the highest median among those that matched decides when
    ``looks_decide`` is set; otherwise looks are recorded as evidence only,
    as on vehicles.
    """
    distinct = tuple(dict.fromkeys(m.marking for m in markings))
    if markings and marked_frames >= min_marked_frames:
        return PersonVerdict(
            police=True,
            score=max(m.confidence for m in markings),
            markings=distinct,
            reason="markings",
            looks=looks,
        )
    matched = [(seen.score, look) for look, seen in (looks or {}).items() if seen.matched]
    if looks_decide and matched:
        score, look = max(matched)
        return PersonVerdict(police=True, score=score, markings=(), reason=look, looks=looks)
    return PersonVerdict(police=False, score=0.0, markings=(), reason="none", looks=looks)


class PersonTracker(TrackKeeper[TrackedPerson]):
    """Group per-frame person observations into :class:`TrackedPerson` tracks."""

    def _new_track(self, captured_at: float) -> TrackedPerson:
        return TrackedPerson(track_id=0, started_at=captured_at, ended_at=captured_at)

    @property
    def open_tracks(self) -> list[TrackedPerson]:
        """The people being tracked now."""
        return list(self._open.values())


@dataclass(frozen=True)
class FaceLink:
    """What is known about the person a face belongs to, for the face's event."""

    settled: bool
    """Nothing more will be learned: the person left, or no tracked person holds the face."""
    police: Mapping[str, object] | None = None
    """The ``police`` block for the face event when the person is judged police."""
