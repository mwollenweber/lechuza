"""Tests for scripts/police_head.py: fitting, held-out measurement and labelled sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from scripts import police_head
from vision.appearance import EMBEDDING_DIM, LinearHead
from vision.image import Frame

MODEL = "tinyclip-vit-39m-16"


class _ColourEmbedder:
    """Embeds a crop by its mean colour, so red and blue crops fall apart."""

    def __init__(self) -> None:
        self.calls = 0
        rng = np.random.default_rng(7)
        self._axes = rng.standard_normal((3, EMBEDDING_DIM)).astype(np.float32)

    def embed(self, image: Frame) -> NDArray[np.float32]:
        self.calls += 1
        vector = (image.reshape(-1, 3).mean(axis=0) / 255.0).astype(np.float32) @ self._axes
        return np.asarray(vector / np.linalg.norm(vector), dtype=np.float32)


def _crop(path: Path, colour: tuple[int, int, int], seed: int) -> None:
    noise = np.random.default_rng(seed).integers(-20, 20, (120, 60, 3))
    cv2.imwrite(str(path), np.clip(np.asarray(colour) + noise, 0, 255).astype(np.uint8))


def _make_set(root: Path, photos: int = 12) -> None:
    """A set of red people labelled T, blue ones C, and one of each other letter."""
    (root / "crops").mkdir(parents=True)
    rows = []
    for photo in range(photos):
        for place, (letter, colour) in enumerate((("T", (30, 30, 220)), ("C", (220, 30, 30)))):
            name = f"photo{photo:02d}_{place:02d}.jpg"
            _crop(root / "crops" / name, colour, seed=photo * 2 + place)
            rows.append({"crop": name, "label": letter})
    for place, letter in enumerate("UJX", start=2):
        name = f"photo00_{place:02d}.jpg"
        _crop(root / "crops" / name, (30, 220, 30), seed=100 + place)
        rows.append({"crop": name, "label": letter})
    (root / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def _args(*sets: Path, look: str = "tactical") -> argparse.Namespace:
    return argparse.Namespace(
        model=MODEL, encoder=Path("unused"), set=list(sets), look=look, l2=0.1
    )


def test_fit_logistic_separates_two_classes_of_unequal_size() -> None:
    rng = np.random.default_rng(1)
    few = rng.normal(1.0, 0.3, (10, 4)).astype(np.float32)
    many = rng.normal(-1.0, 0.3, (200, 4)).astype(np.float32)
    features = np.vstack([few, many])
    labels = np.r_[np.ones(10), np.zeros(200)]

    weight, bias = police_head.fit_logistic(features, labels, l2=0.1)

    scores = features @ weight + bias
    assert (scores[:10] > 0).all()
    assert (scores[10:] < 0).all()
    assert abs(bias) < 1.0  # the classes weigh the same, so the boundary sits between them


def test_groups_are_held_out_whole_and_the_split_never_changes() -> None:
    groups = [f"photo{n % 23}" for n in range(200)]
    held = police_head.fold_of(groups)
    assert set(held.tolist()) == set(range(police_head.FOLDS))
    for group in set(groups):
        assert len({int(held[i]) for i, name in enumerate(groups) if name == group}) == 1
    assert np.array_equal(police_head.fold_of(list(reversed(groups)))[::-1], held)


def test_held_out_logits_score_each_sample_with_a_head_that_never_saw_its_group() -> None:
    # Every group has a direction of its own that gives its label away, and one shared
    # direction that is only weakly informative. A head tested on its own training
    # groups would be perfect; held out, only the shared direction helps.
    rng = np.random.default_rng(3)
    groups, rows, labels = [], [], []
    for group in range(20):
        for _ in range(10):
            label = float(rng.integers(0, 2))
            row = rng.normal(0, 1, 22)
            row[group] = 6.0 if label else -6.0
            row[21] = (0.7 if label else -0.7) + rng.normal(0, 1)
            groups.append(f"g{group}")
            rows.append(row)
            labels.append(label)
    features, truth = np.asarray(rows, np.float32), np.asarray(labels)

    weight, bias = police_head.fit_logistic(features, truth, l2=0.1)
    seen = features @ weight + bias
    (held,) = police_head.held_out_logits([features], truth, groups, l2=0.1)

    assert police_head.auc(seen[truth == 1], seen[truth == 0]) > 0.99
    assert police_head.auc(held[truth == 1], held[truth == 0]) < 0.8


def test_auc_counts_ties_as_half() -> None:
    high, low = np.array([3.0, 2.0]), np.array([1.0, 0.0])
    assert police_head.auc(high, low) == 1.0
    assert police_head.auc(low, high) == 0.0
    assert police_head.auc(np.array([1.0]), np.array([1.0])) == 0.5
    assert police_head.auc(np.array([2.0, 0.0]), np.array([1.0])) == 0.5


def test_recall_at_a_false_positive_rate() -> None:
    negative = np.arange(1000, dtype=np.float64)
    positive = np.array([500.0, 989.0, 995.0, 2000.0])
    assert police_head.recall_at(positive, negative, 0.01) == 0.5
    assert police_head.recall_at(positive, negative, 0.5) == 1.0


def test_calibration_turns_overconfident_logits_into_probabilities() -> None:
    rng = np.random.default_rng(11)
    labels = (rng.random(4000) < 0.3).astype(np.float64)
    honest = rng.normal(np.where(labels == 1, 1.0, -1.0), 1.0)  # log-odds 2 * honest, classes even
    overconfident = 10.0 * honest + 3.0

    scale, shift = police_head.calibrate(overconfident, labels)

    assert scale == pytest.approx(0.2, rel=0.15)
    assert shift == pytest.approx(-0.6, abs=0.15)
    probability = police_head.sigmoid(scale * overconfident + shift)
    sure = probability >= 0.9
    # Weighted so the classes are equally common, nine in ten of the sure ones are positive.
    hits, misses = (sure & (labels == 1)).mean() / 0.3, (sure & (labels == 0)).mean() / 0.7
    assert hits / (hits + misses) == pytest.approx(0.95, abs=0.04)
    # Classes that the logits separate entirely still give a finite scale.
    scale, shift = police_head.calibrate(
        np.r_[np.full(50, 40.0), np.full(50, -40.0)],
        labels[:100] * 0 + np.r_[np.ones(50), np.zeros(50)],
    )
    assert 0 < scale < 10
    assert police_head.sigmoid(np.array([scale * 40.0 + shift]))[0] > 0.9


def test_read_set_keeps_only_the_letters_for_and_against_the_look(tmp_path: Path) -> None:
    _make_set(tmp_path, photos=2)
    names, labels = police_head.read_set(tmp_path, "T", "C")
    assert names == ["photo00_00.jpg", "photo00_01.jpg", "photo01_00.jpg", "photo01_01.jpg"]
    assert labels.tolist() == [1.0, 0.0, 1.0, 0.0]
    names, labels = police_head.read_set(tmp_path, "U", "C")
    assert names[-1] == "photo00_02.jpg"
    assert labels.sum() == 1.0
    assert police_head.photo_of("0a1b2c_x_07.jpg") == "0a1b2c_x"


def test_a_label_given_to_another_picture_is_refused(tmp_path: Path) -> None:
    _make_set(tmp_path, photos=1)
    crop = tmp_path / "crops" / "photo00_00.jpg"
    row = {"crop": crop.name, "label": "T", "sha256": police_head._sha256(crop)}  # pylint: disable=protected-access
    (tmp_path / "labels.jsonl").write_text(json.dumps(row))
    assert police_head.read_set(tmp_path, "T", "C")[0] == [crop.name]
    _crop(crop, (220, 30, 30), seed=9)
    with pytest.raises(SystemExit, match="not the picture that was labelled"):
        police_head.read_set(tmp_path, "T", "C")


def test_set_embeddings_are_computed_once_and_kept_in_the_set(tmp_path: Path) -> None:
    _make_set(tmp_path, photos=2)
    embedder = _ColourEmbedder()
    names = ["photo00_00.jpg", "photo00_01.jpg"]

    first = police_head.set_embeddings(embedder, tmp_path, names, MODEL)
    again = police_head.set_embeddings(embedder, tmp_path, list(reversed(names)), MODEL)
    more = police_head.set_embeddings(embedder, tmp_path, [*names, "photo01_00.jpg"], MODEL)

    assert first.shape == (2, EMBEDDING_DIM)
    assert np.array_equal(again, first[::-1])
    assert np.array_equal(more[:2], first)
    assert embedder.calls == 3  # the third crop only, the second time round
    # A shrunk copy and a torso are views of their own, kept beside the first.
    small = police_head.set_embeddings(embedder, tmp_path, names, MODEL, width=16)
    torso = police_head.set_embeddings(embedder, tmp_path, names, MODEL, chest=True)
    assert embedder.calls == 7
    assert small.shape == torso.shape == first.shape
    assert np.array_equal(police_head.set_embeddings(embedder, tmp_path, names, MODEL), first)
    assert embedder.calls == 7
    assert (tmp_path / f"embeddings-{MODEL}.npz").is_file()
    with pytest.raises(SystemExit, match="unreadable crop"):
        police_head.set_embeddings(embedder, tmp_path, ["missing_00.jpg"], MODEL)


def test_a_crop_cut_again_under_the_same_name_is_embedded_again(tmp_path: Path) -> None:
    _make_set(tmp_path, photos=1)
    embedder = _ColourEmbedder()
    name = "photo00_00.jpg"
    red = police_head.set_embeddings(embedder, tmp_path, [name], MODEL)
    _crop(tmp_path / "crops" / name, (220, 30, 30), seed=9)
    blue = police_head.set_embeddings(embedder, tmp_path, [name], MODEL)
    assert embedder.calls == 2
    assert not np.allclose(red, blue)


def test_a_head_trained_on_a_set_is_measured_calibrated_and_described(tmp_path: Path) -> None:
    first, second = tmp_path / "gear", tmp_path / "camera"
    _make_set(first)
    _make_set(second, photos=3)
    embedder = _ColourEmbedder()

    head = police_head.train_set_head(_args(first, second), embedder)

    red = np.zeros((120, 60, 3), np.uint8)
    red[:] = (30, 30, 220)
    blue = np.zeros((120, 60, 3), np.uint8)
    blue[:] = (220, 30, 30)
    assert head.probability(embedder.embed(red)) > 0.9
    assert head.probability(embedder.embed(blue)) < 0.5
    meta = head.meta
    assert meta["kind"] == "trained"
    assert meta["subject"] == "tactical"
    assert meta["police_crops"] == 15
    assert meta["other_crops"] == 15
    assert meta["photos"] == 15  # the same photo names in two sets are different photos
    assert meta["labels"] == {"police": "T", "other": "C"}
    assert meta["id"].endswith("-15p15o")
    assert meta["held_out"] == {
        "folds": 5,
        "auc": 1.0,
        "recall_at_1pct": 1.0,
        "threshold": 0.9,
        "recall": 1.0,
        "false_positives": 0.0,
        "small": {
            "128": {"auc": 1.0, "recall_at_1pct": 1.0},
            "64": {"auc": 1.0, "recall_at_1pct": 1.0},
        },
    }
    assert meta["region"] == "whole"
    assert meta["small_widths"] == [128, 64]
    assert embedder.calls == 2 + 30 * 3  # every crop as it is and at two smaller widths
    path = tmp_path / "head.npz"
    head.save(path)
    assert LinearHead.load(path).kind == "trained"


def _overlapping_set(root: Path) -> None:
    """150 photos of one T and one C whose shades of red overlap."""
    rng = np.random.default_rng(5)
    (root / "crops").mkdir(parents=True)
    rows = []
    for photo in range(150):
        for place, (letter, red) in enumerate((("T", 150), ("C", 105))):
            name = f"photo{photo:03d}_{place:02d}.jpg"
            shade = int(np.clip(red + rng.normal(0, 30), 0, 255))
            cv2.imwrite(str(root / "crops" / name), np.full((80, 40, 3), (60, 60, shade), np.uint8))
            rows.append({"crop": name, "label": letter})
    (root / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_what_is_reported_at_the_threshold_is_what_the_head_does(tmp_path: Path) -> None:
    # Overlapping classes: some of each kind fall on the wrong side of 0.9.
    root = tmp_path / "set"
    _overlapping_set(root)
    embedder = _ColourEmbedder()

    head = police_head.train_set_head(_args(root), embedder)

    held = head.meta["held_out"]
    assert 0.6 < held["auc"] < 0.95
    assert 0 < held["recall"] < 0.8
    assert held["false_positives"] < 0.1
    names, labels = police_head.read_set(root, "T", "C")
    vectors = police_head.set_embeddings(embedder, root, names, MODEL)
    reach = np.array([head.probability(vector) >= 0.9 for vector in vectors])
    assert reach[labels == 1].mean() == pytest.approx(held["recall"], abs=0.08)
    assert reach[labels == 0].mean() == pytest.approx(held["false_positives"], abs=0.05)


def test_a_shrunk_copy_is_narrow_and_a_small_crop_is_not_enlarged() -> None:
    image = np.random.default_rng(2).integers(0, 255, (400, 200, 3), dtype=np.uint8)
    assert police_head.shrunk(image, 64).shape == (128, 64, 3)
    assert police_head.shrunk(image[:100, :50], 64).shape == (100, 50, 3)
    # Compressed either way: the copy is not the picture it was made from.
    assert not np.array_equal(police_head.shrunk(image[:100, :50], 64), image[:100, :50])


def test_the_badge_head_is_trained_on_torsos_of_marked_plain_clothes(tmp_path: Path) -> None:
    # J and C differ only in the torso band; their heads and legs are alike.
    (tmp_path / "crops").mkdir()
    rows = []
    for photo in range(12):
        for place, letter in enumerate("JC"):
            image = np.full((200, 80, 3), 120, np.uint8)
            if letter == "J":
                image[24:124] = (30, 30, 220)  # the torso band: 12% to 62% of the height
            name = f"photo{photo:02d}_{place:02d}.jpg"
            cv2.imwrite(str(tmp_path / "crops" / name), image)
            rows.append({"crop": name, "label": letter})
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    embedder = _ColourEmbedder()

    head = police_head.train_set_head(_args(tmp_path, look="badge"), embedder)

    assert head.meta["region"] == "torso"
    assert head.meta["labels"] == {"police": "J", "other": "C"}
    assert head.meta["held_out"]["auc"] == 1.0
    marked = np.full((100, 80, 3), (30, 30, 220), np.uint8)
    plain = np.full((100, 80, 3), 120, np.uint8)
    assert head.probability(embedder.embed(marked)) > 0.9
    assert head.probability(embedder.embed(plain)) < 0.5


def test_a_set_without_both_kinds_of_crop_is_refused(tmp_path: Path) -> None:
    (tmp_path / "crops").mkdir()
    _crop(tmp_path / "crops" / "photo_00.jpg", (220, 30, 30), seed=1)
    (tmp_path / "labels.jsonl").write_text(json.dumps({"crop": "photo_00.jpg", "label": "C"}))
    with pytest.raises(SystemExit, match="labelled U and crops labelled C"):
        police_head.train_set_head(_args(tmp_path, look="uniform"), _ColourEmbedder())


def test_a_set_with_none_of_the_looks_letters_is_refused_by_name(tmp_path: Path) -> None:
    _make_set(tmp_path / "gear", photos=1)
    (tmp_path / "gear" / "labels.jsonl").write_text(
        json.dumps({"crop": "photo00_04.jpg", "label": "X"})
    )
    with pytest.raises(SystemExit, match="labelled T and crops labelled C"):
        police_head.train_set_head(_args(tmp_path / "gear"), _ColourEmbedder())
    # Beside a set that has them it adds nothing and does no harm.
    _make_set(tmp_path / "camera")
    both = [tmp_path / "gear", tmp_path / "camera"]
    assert police_head.train_set_head(_args(*both), _ColourEmbedder()).meta["photos"] == 12


def test_a_look_seen_in_one_photo_only_is_refused(tmp_path: Path) -> None:
    # Held out, that photo leaves nothing to fit the look on.
    _make_set(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "labels.jsonl").read_text().splitlines()]
    kept = [r for r in rows if r["label"] == "C" or r["crop"] == "photo00_00.jpg"]
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in kept))
    with pytest.raises(SystemExit, match="too few photos"):
        police_head.train_set_head(_args(tmp_path), _ColourEmbedder())


def test_a_head_that_ranks_the_look_below_the_rest_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_set(tmp_path)
    monkeypatch.setattr(police_head, "calibrate", lambda *_: (-0.16, 0.0))
    with pytest.raises(SystemExit, match="no head is written"):
        police_head.train_set_head(_args(tmp_path), _ColourEmbedder())


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--set", "a"],
        ["--set", "a", "--look", "tactical", "--police", "p", "--other", "o"],
        ["--police", "p"],
    ],
)
def test_train_takes_a_set_with_a_look_or_two_directories(
    extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    base = ["train", "--model", MODEL, "--encoder", "e.onnx", "--out", "head.npz"]
    with pytest.raises(SystemExit):
        police_head.main([*base, *extra])
    assert "error:" in capsys.readouterr().err
