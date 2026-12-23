"""Tests for police personnel evidence: lettering rules, looks, the verdict and the tracker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from vision.alpr import Box
from vision.appearance import DEFAULT_MODEL, EMBEDDING_DIM, LinearHead
from vision.objects import ObjectDetection
from vision.personnel import (
    LOOKS,
    ClipPersonLooks,
    PersonObservation,
    PersonTracker,
    TrackedPerson,
    judge_person,
    load_looks_heads,
    negated,
    person_markings,
    summarize_looks,
    torso,
)
from vision.police import Marking, find_markings
from vision.text import TextRead

WORDS = ["NOPD", "POLICE", "FBI", "AGENT", "ICE", "SHERIFF"]


def _read(text: str, confidence: float = 0.9) -> TextRead:
    return TextRead(text=text, confidence=confidence, box=Box(0, 0, 10, 10))


def _marking(word: str, confidence: float = 0.9) -> Marking:
    return Marking(marking=word, text=word, confidence=confidence)


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("POLICE ICE", ["POLICE", "ICE"]),
        ("1CE", ["ICE"]),  # the digit OCR confuses with I is folded
        ("FBI", ["FBI"]),
        ("FEDERAL AGENT", ["AGENT"]),
        ("AGENTS", ["AGENT"]),  # five letters or more also match the start of a word
        ("SHERIFF'S OFFICE", ["SHERIFF"]),
        ("NICE DAY", []),  # ICE is a whole word, never part of one
        ("POLICY", []),
        ("OFFICE", []),
        ("JUSTICE", []),
    ],
)
def test_the_words_asked_for_match_whole_words_only(text: str, found: list[str]) -> None:
    assert [m.marking for m in find_markings([_read(text)], WORDS)] == found


def test_a_negating_word_read_with_a_marking_is_a_slogan() -> None:
    unless = ["ABOLISH", "DEFUND", "NO"]
    # Stacked lettering arrives as separate lines; they are taken together.
    assert negated([_read("ABOLISH"), _read("ICE")], unless)
    assert negated([_read("Defund the police")], unless)
    assert negated([_read("NO ICE")], unless)
    assert not negated([_read("POLICE"), _read("ICE")], unless)
    assert not negated([_read("NOPD")], unless)  # NO is a whole word, not the start of NOPD
    assert not negated([_read("ABOLISH ICE")], [])


def test_the_torso_is_the_band_below_the_head_and_above_the_legs() -> None:
    person = np.zeros((200, 80, 3), dtype=np.uint8)
    person[24:124] = 255
    band = torso(person)
    assert band.shape == (100, 80, 3)
    assert band.min() == 255
    assert torso(np.zeros((1, 4, 3), dtype=np.uint8)).shape[0] == 1


def test_lettering_decides_once_it_was_read_in_enough_frames() -> None:
    verdict = judge_person([_marking("ICE", 0.8), _marking("POLICE", 0.95)], marked_frames=2)
    assert verdict.police
    assert verdict.reason == "markings"
    assert verdict.markings == ("ICE", "POLICE")
    assert verdict.score == 0.95
    once = judge_person([_marking("ICE")], marked_frames=1, min_marked_frames=2)
    assert not once.police
    assert once.reason == "none"
    assert not once.markings


def test_a_matched_look_decides_only_when_looks_may_decide() -> None:
    looks = summarize_looks(
        {"uniform": [0.95, 0.93, 0.97], "tactical": [0.99, 0.98, 0.99], "badge": [0.2, 0.3, 0.1]},
        threshold=0.9,
        min_samples=3,
    )
    assert looks["uniform"].matched
    assert looks["tactical"].matched
    assert not looks["badge"].matched
    verdict = judge_person([], looks, looks_decide=True)
    assert verdict.police
    assert verdict.reason == "tactical"  # the highest median among the matched looks
    assert verdict.score == pytest.approx(0.99)
    evidence_only = judge_person([], looks)
    assert not evidence_only.police
    assert evidence_only.looks is looks
    # Lettering comes first, and the looks are kept beside it.
    lettered = judge_person([_marking("NOPD")], looks)
    assert lettered.reason == "markings"
    assert lettered.to_dict()["looks"]["tactical"]["matched"] is True


def test_a_look_needs_enough_crops_and_a_high_median() -> None:
    few = summarize_looks({"uniform": [0.99, 0.99]}, threshold=0.9, min_samples=3)
    assert not few["uniform"].matched
    assert few["badge"].samples == 0
    one_odd_frame = summarize_looks({"uniform": [0.2, 0.3, 0.99]}, threshold=0.9, min_samples=3)
    assert not one_odd_frame["uniform"].matched
    assert not judge_person([], few).police


class OneHotEmbedder:
    """Embeds a bright image along one axis and a dark one along another."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, int]] = []

    def embed(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:
        self.shapes.append(image.shape[:2])
        vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        vector[0 if image.mean() > 200 else 1] = 1.0
        return vector


def _head(axis: int, model: str = "m") -> LinearHead:
    weight = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    weight[axis] = 1.0
    weight[1 - axis] = -1.0
    return LinearHead(weight=weight, bias=0.0, scale=10.0, meta={"model": model, "kind": "t"})


def test_looks_are_scored_on_the_person_and_the_badge_on_the_torso() -> None:
    embedder = OneHotEmbedder()
    backend = ClipPersonLooks(
        embedder, {"uniform": _head(0), "tactical": _head(1), "badge": _head(0)}, model="m"
    )
    person = np.zeros((200, 80, 3), dtype=np.uint8)
    person[24:124] = 255  # a dark figure with a bright torso
    scores = backend.score(person)
    assert embedder.shapes == [(200, 80), (100, 80)]
    assert scores["badge"] > 0.99  # the torso alone is bright
    assert scores["uniform"] < 0.01  # the whole person is mostly dark
    assert scores["tactical"] > 0.99
    assert set(backend.model_versions) == {f"looks_head_{look}" for look in LOOKS}
    assert backend.score(np.zeros((0, 0, 3), dtype=np.uint8)) == dict.fromkeys(LOOKS, 0.0)


def test_every_look_needs_a_head_for_the_encoder_in_use(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no head for tactical, badge"):
        ClipPersonLooks(OneHotEmbedder(), {"uniform": _head(0)})
    heads = {look: _head(0, model="other") for look in LOOKS}
    with pytest.raises(ValueError, match="computed for 'other'"):
        ClipPersonLooks(OneHotEmbedder(), heads, model="m")
    with pytest.raises(FileNotFoundError, match="--subject uniform"):
        load_looks_heads("m", tmp_path)
    for look in LOOKS:
        _head(0).save(tmp_path / f"personnel-{look}-m.npz")
    assert set(load_looks_heads("m", tmp_path)) == set(LOOKS)


def test_the_shipped_heads_are_trained_and_say_how_they_were_measured() -> None:
    heads = load_looks_heads(DEFAULT_MODEL)
    assert set(heads) == set(LOOKS)
    for look, head in heads.items():
        meta: dict[str, Any] = dict(head.meta)
        assert head.model == DEFAULT_MODEL
        assert head.kind == "trained"
        assert head.weight.shape == (EMBEDDING_DIM,)
        assert meta["subject"] == look
        # The edge scores the badge on the torso and the others on the whole person.
        assert meta["region"] == ("torso" if look == "badge" else "whole")
        assert meta["labels"]["other"] == "C"
        assert meta["police_crops"] >= 300
        assert meta["other_crops"] >= 1000
        held = meta["held_out"]
        assert held["threshold"] == 0.9
        assert held["auc"] > 0.97
        assert held["recall"] > 0.75
        assert held["false_positives"] < 0.02
        # With nothing to go on, a head leans against the look.
        assert head.probability(np.zeros(EMBEDDING_DIM, dtype=np.float32)) < 0.5


def _person(x: int, looks: dict[str, float] | None = None) -> PersonObservation:
    box = Box(x, 100, x + 100, 400)
    return PersonObservation(
        detection=ObjectDetection("person", "person", 0.9, box),
        crop=np.zeros((300, 100, 3), dtype=np.uint8),
        reads=[],
        markings=[],
        light=None,
        looks=looks,
    )


def test_a_tracked_person_keeps_their_looks_and_where_they_were() -> None:
    tracker = PersonTracker(max_missed_frames=2, min_hits=2)
    frame = np.zeros((1000, 2000, 3), dtype=np.uint8)
    ended: list = []
    for seq in range(1, 5):
        seen = [_person(200 + seq * 20, {"uniform": 0.9, "tactical": 0.1, "badge": 0.5})]
        ended += tracker.update(seen, frame, captured_at=1000.0 + seq, seq=seq)
    walking = tracker.open_tracks[0]
    assert len(tracker.open_tracks) == 1
    # At 1002 the box was x 240 to 340 of 2000 and y 100 to 400 of 1000.
    # The head is at (0.145, 0.13): 0.1 box widths across and 0.07 / 0.3 box heights down.
    assert walking.covers(1002.0, 0.14, 0.2) == pytest.approx(np.hypot(0.1, 0.07 / 0.3))
    assert walking.covers(1002.0, 0.14, 0.06) is not None  # a head the box cut through
    assert walking.covers(1002.0, 0.5, 0.2) is None  # beside them
    assert walking.covers(1002.0, 0.14, 0.3) is None  # on their body: somebody else's face
    assert walking.covers(1002.0, 0.14, 0.9) is None  # below them
    assert walking.covers(1010.0, 0.14, 0.2) is None  # too long after they were last seen
    for seq in range(5, 9):
        ended += tracker.update([], frame, captured_at=1000.0 + seq, seq=seq)
    (track,) = ended
    assert track.hits == 4
    assert list(track.looks["uniform"]) == [0.9] * 4
    assert len(track.path) == 4
    assert not track.alternates  # an officer event carries one picture, so one is kept
    track.forget_pixels()
    assert track.covers(1004.0, 0.16, 0.2) is not None  # the path outlives the pixels
    with pytest.raises(ValueError, match="no observations"):
        _ = track.best


def _standing(x1: float, y1: float, x2: float, y2: float) -> TrackedPerson:
    person = TrackedPerson(track_id=0, started_at=1000.0, ended_at=1000.0)
    person.path.append((1000.0, x1, y1, x2, y2))
    return person


def test_a_face_belongs_to_the_person_whose_head_it_is_at() -> None:
    # Someone near the camera, and someone smaller behind them whose head shows over a shoulder.
    near = _standing(0.30, 0.10, 0.60, 0.95)
    behind = _standing(0.42, 0.05, 0.48, 0.35)
    # The near person's face is on the far person's body, so it is not theirs; the
    # smaller box used to win here.
    assert behind.covers(1000.0, 0.45, 0.185) is None
    assert near.covers(1000.0, 0.45, 0.185) is not None
    # Where both heads could be, the nearer head wins, whatever the size of the box.
    near_distance = near.covers(1000.0, 0.45, 0.14)
    behind_distance = behind.covers(1000.0, 0.45, 0.14)
    assert near_distance is not None
    assert behind_distance is not None
    assert near_distance < behind_distance


@pytest.mark.parametrize(
    ("lines", "found"),
    [
        (["ICE OUT"], []),  # a protest shirt
        (["ICE OUT OF NOLA"], []),
        (["RESIST", "ICE"], []),
        (["NOT MY POLICE"], []),
        (["SECURITY POLICE"], []),  # a private guard's jacket
        (["REAL ESTATE AGENT"], []),
        (["MARSHALL"], []),  # a name, which MARSHAL matches as a prefix
        (["POLICE", "ICE"], ["POLICE", "ICE"]),  # a vest
        (["FEDERAL AGENT"], ["AGENT", "FEDERAL"]),
        (["POLICE", "BADGE NO 4521"], []),  # one paired word, and NO is not before it
        (["NOPD", "BADGE NO 4521"], ["NOPD"]),  # NO elsewhere on the vest cancels nothing
        (["NO NOPD"], []),  # NO right before the word does
        (["HSI"], ["HSI"]),  # an agency name counts alone
        (["ABOLISH", "POLICE ICE"], []),  # a slogan anywhere on the person
    ],
)
def test_common_words_count_only_beside_another_marking(lines: list[str], found: list[str]) -> None:
    markings = person_markings(
        [_read(line) for line in lines],
        ["NOPD", "SHERIFF", "FBI", "HSI"],
        paired=["POLICE", "ICE", "AGENT", "MARSHAL", "FEDERAL"],
        unless=["ABOLISH", "DEFUND"],
        unless_before=["NO", "NOT"],
    )
    assert [m.marking for m in markings] == found


@pytest.mark.parametrize(
    ("lines", "found"),
    [
        (["STATE POLICE"], ["STATE POLICE"]),
        (["NO STATE POLICE"], []),  # the word before the first of the two cancels both
        (["STATE NO POLICE"], []),  # not the two words together
        (["NO STATE POLICE", "STATE POLICE"], ["STATE POLICE"]),  # cancelled in one line only
        (["STATE POLICE", "BADGE NO 4521"], ["STATE POLICE"]),
        (["NOT STATE POLICE HERE STATE POLICE"], ["STATE POLICE"]),  # read once without it
    ],
)
def test_a_marking_of_several_words_is_cancelled_as_one(lines: list[str], found: list[str]) -> None:
    markings = person_markings(
        [_read(line) for line in lines], ["STATE POLICE"], unless_before=["NO", "NOT"]
    )
    assert [m.marking for m in markings] == found
