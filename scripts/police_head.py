r"""Build the linear head behind the police appearance signal (``vision.appearance``).

Two ways to make one, both written as the same ``.npz`` the edge loads:

``prompts``
    Zero-shot. Runs the encoder's *text* tower (never shipped to the edge)
    over police prompts and private-vehicle prompts and stores the difference
    of the two mean class vectors, with the CLIP logit scale. Needs the text
    model and tokenizer of the same export the image encoder came from and
    the ``tokenizers`` package::

        uv run --with tokenizers scripts/police_head.py prompts \\
            --model tinyclip-vit-39m-16 --text-model text_model.onnx \\
            --tokenizer tokenizer.json --out vision/heads/police-tinyclip-vit-39m-16.npz

    ``--subject uniform``, ``tactical`` or ``badge`` makes the head for one
    look of a person (``vision.personnel``) instead, written as
    ``personnel-<look>-<model>.npz``.

``train``
    A logistic regression on the image embeddings of labelled crops: one
    directory of police vehicles (the cards admins marked Police) and one of
    others (Not police, plus ordinary passers-by). Needs the pinned image
    encoder on disk (``edge fetch-models``)::

        uv run scripts/police_head.py train --model tinyclip-vit-39m-16 \\
            --encoder models/tinyclip-vit-39m-16-image.onnx \\
            --police crops/police --other crops/other --out police-head.npz

    Point ``police.appearance.head`` at the result. The same command trains
    a head for a look of a person from body crops (torso crops for the
    badge): name it ``personnel-<look>-<model>.npz`` in the directory
    ``police.personnel.looks.heads_dir`` points at. Measured on public photos
    (``docs/DECISIONS.md``, 2026-12-04), a head trained on 20 crops of each
    kind already beat the zero-shot head; 160 of each was better again.

    ``--set`` in place of the two directories trains a look of a person
    from a labelled set made by ``scripts/person_set.py`` (``--look
    tactical``, ``uniform`` or ``badge``; :data:`LOOK_LETTERS` says which
    letters are the look and which are not)::

        uv run scripts/police_head.py train --model tinyclip-vit-39m-16 \\
            --encoder models/tinyclip-vit-39m-16-image.onnx \\
            --set ~/sets/gear --look tactical --l2 0.1 \\
            --out vision/heads/personnel-tactical-tinyclip-vit-39m-16.npz

    The head is first measured on crops it was not trained on: the photos
    are split five ways and each fifth is scored by a head fitted to the
    rest. Those held-out scores also set the head's scale and bias (Platt
    scaling), so that its output is a probability: of crops scored 0.9,
    about nine in ten show the look when both kinds are equally common.
    What that leaves at 0.9, the threshold the edge applies, is printed and
    kept in the head's metadata. Every crop is also learned from shrunk to
    128 and to 64 pixels wide and compressed, as a distant camera gives
    it. Embeddings are kept in the set directory under a hash of the crop's
    file, so a second run encodes only the crops that are new or changed.
    A set with too few photos to hold a fifth out is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vision.appearance import EMBEDDING_DIM, MODELS, ClipImageEmbedder, ImageEmbedder, LinearHead
from vision.image import Frame
from vision.personnel import torso

POLICE_PROMPTS = (
    "a photo of a police car",
    "a photo of a police SUV with a light bar on the roof",
    "a photo of a police vehicle",
    "a photo of a sheriff's patrol car",
    "a photo of an unmarked police car with a push bar and a spotlight",
    "a photo of a law enforcement vehicle",
)
OTHER_PROMPTS = (
    "a photo of a car",
    "a photo of a private car",
    "a photo of an SUV",
    "a photo of a pickup truck",
    "a photo of a taxi",
    "a photo of a van",
    "a photo of a family car in a driveway",
)
PERSON_OTHER_PROMPTS = (
    "a photo of a person",
    "a photo of a person in everyday clothes",
    "a photo of a pedestrian walking down the street",
    "a photo of a person in a t-shirt and jeans",
    "a photo of a delivery driver carrying a package",
    "a photo of a construction worker in a high-visibility vest",
    "a photo of a jogger",
    "a photo of a person in a jacket and a backpack",
)
SUBJECTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "vehicle": (POLICE_PROMPTS, OTHER_PROMPTS),
    "uniform": (
        (
            "a photo of a police officer in uniform",
            "a photo of a uniformed police officer on patrol",
            "a photo of a sheriff's deputy in uniform",
            "a photo of a law enforcement officer wearing a duty belt",
            "a photo of a police officer in a dark blue uniform shirt",
        ),
        PERSON_OTHER_PROMPTS,
    ),
    "tactical": (
        (
            "a photo of a SWAT officer in tactical gear",
            "a photo of a federal agent wearing a tactical vest and a helmet",
            "a photo of an officer in body armor carrying a rifle",
            "a photo of a masked agent in a plate carrier",
            "a photo of a police officer in riot gear",
            "a photo of an officer in camouflage and a ballistic vest",
        ),
        PERSON_OTHER_PROMPTS,
    ),
    "badge": (
        (
            "a photo of a police badge pinned to a shirt",
            "a photo of a metal law enforcement badge on a chest",
            "a photo of a badge hanging from a neck chain",
            "a photo of a sheriff's star on a uniform",
            "a photo of a badge clipped to a belt",
        ),
        (
            "a photo of a plain shirt",
            "a photo of a person's chest in a t-shirt",
            "a photo of a jacket with a zipper",
            "a photo of a shirt with a logo",
            "a photo of a name tag on a shirt",
            "a photo of a lanyard with an ID card",
        ),
    ),
}
"""Prompt pairs per subject: the vehicle head, and one head per person look
(``vision.personnel.LOOKS``). The badge prompts describe a torso, the part of
the person crop that head is scored on."""
LOGIT_SCALE = 100.0
"""CLIP's learned temperature: cosine similarities are multiplied by this before the softmax."""
CONTEXT_LENGTH = 77
LOOK_LETTERS: dict[str, tuple[str, str]] = {
    "tactical": ("T", "C"),
    "uniform": ("U", "C"),
    "badge": ("J", "C"),
}
"""Per look, the labels of a set (``scripts/person_set.py``) that show it and
those that do not. The badge head is trained on the torsos of people in
plain clothes marked as law enforcement: a badge on the belt or a chain, an
agency polo, a raid jacket. People with another look (a uniformed officer
for the tactical head) are left out: a head that scores them high is not
wrong about who they are, and holding it to tell a vest from a uniform cost
recall against civilians when it was tried (``docs/DECISIONS.md``,
2026-12-22)."""
TORSO_LOOKS = frozenset({"badge"})
"""Looks the edge scores on the torso of the crop (``vision.personnel.torso``)."""
SMALL_WIDTHS = (128, 64)
"""Each crop is also learned from shrunk to these widths and compressed, as a
person far from a camera arrives; 64 is the narrowest the edge reads
(``personnel.min_person_px``). Press photographs are sharper than that."""
SMALL_QUALITY = 60
OPERATING_PROBABILITY = 0.9
"""The threshold the edge applies to a look by default (``police.personnel.looks.threshold``);
a trained head is reported at it."""
FOLDS = 5


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tokenize(tokenizer: Path, prompts: list[str]) -> dict[str, NDArray[np.int64]]:
    """CLIP token ids padded with the end token to the context length, plus the attention mask."""
    # A tool of this script only; the edge never needs it.
    from tokenizers import Tokenizer  # noqa: PLC0415  # pylint: disable=import-outside-toplevel,import-error

    tok = Tokenizer.from_file(str(tokenizer))
    eos = tok.token_to_id("<|endoftext|>")
    ids = np.full((len(prompts), CONTEXT_LENGTH), eos, dtype=np.int64)
    mask = np.zeros((len(prompts), CONTEXT_LENGTH), dtype=np.int64)
    for row, prompt in enumerate(prompts):
        encoded = tok.encode(prompt).ids[:CONTEXT_LENGTH]
        ids[row, : len(encoded)] = encoded
        mask[row, : len(encoded)] = 1
    return {"input_ids": ids, "attention_mask": mask}


def _text_embeddings(text_model: Path, tokenizer: Path, prompts: list[str]) -> NDArray[np.float32]:
    """Unit-length text embeddings, one row per prompt."""
    import onnxruntime as ort  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    tokens = _tokenize(tokenizer, prompts)
    session = ort.InferenceSession(str(text_model), providers=["CPUExecutionProvider"])
    names = {i.name for i in session.get_inputs()}
    feed = {name: tensor for name, tensor in tokens.items() if name in names}
    out = np.asarray(session.run(["text_embeds"], feed)[0], dtype=np.float32)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def prompts_head(args: argparse.Namespace) -> LinearHead:
    """Zero-shot head: the difference of the police and other class vectors."""
    police_prompts, other_prompts = SUBJECTS[args.subject]
    police = _text_embeddings(args.text_model, args.tokenizer, list(police_prompts))
    other = _text_embeddings(args.text_model, args.tokenizer, list(other_prompts))
    classes = np.stack([police.mean(axis=0), other.mean(axis=0)])
    classes /= np.linalg.norm(classes, axis=1, keepdims=True)
    weight = (classes[0] - classes[1]).astype(np.float32)
    return LinearHead(
        weight=weight,
        bias=0.0,
        scale=LOGIT_SCALE,
        meta={
            "model": args.model,
            "kind": "zero-shot",
            "subject": args.subject,
            "id": f"prompts-{datetime.now(tz=UTC):%Y%m%d}",
            "police_prompts": list(police_prompts),
            "other_prompts": list(other_prompts),
            "text_model_sha256": _sha256(args.text_model),
            "tokenizer_sha256": _sha256(args.tokenizer),
            "made": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        },
    )


def _embed_dir(embedder: ClipImageEmbedder, folder: Path) -> NDArray[np.float32]:
    rows = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        image = cv2.imread(str(path))
        if image is None or image.size == 0:
            print(f"skipping unreadable {path}", file=sys.stderr)  # noqa: T201
            continue
        rows.append(embedder.embed(image))
    if not rows:
        msg = f"no readable images in {folder}"
        raise SystemExit(msg)
    return np.stack(rows)


def fit_logistic(
    features: NDArray[np.float32], labels: NDArray[np.float64], *, l2: float = 1.0, steps: int = 50
) -> tuple[NDArray[np.float32], float]:
    """L2-regularised logistic regression by Newton's method; returns ``(weight, bias)``.

    Classes are weighted so a few police crops among many ordinary ones
    count as much as the ordinary ones do.
    """
    n, dim = features.shape
    design = np.hstack([features.astype(np.float64), np.ones((n, 1))])
    positives = labels.sum()
    sample_weight = np.where(labels == 1, n / (2 * positives), n / (2 * (n - positives)))
    theta = np.zeros(dim + 1)
    ridge = np.full(dim + 1, l2)
    ridge[-1] = 0.0  # the bias is not shrunk
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-design @ theta))
        gradient = design.T @ (sample_weight * (p - labels)) + ridge * theta
        hessian = (design * (sample_weight * p * (1 - p))[:, None]).T @ design + np.diag(ridge)
        step = np.linalg.solve(hessian, gradient)
        theta -= step
        if float(np.abs(step).max()) < 1e-8:
            break
    return theta[:-1].astype(np.float32), float(theta[-1])


def train_head(args: argparse.Namespace) -> LinearHead:
    """A logistic regression on the embeddings of labelled crops."""
    embedder = ClipImageEmbedder(MODELS[args.model], args.encoder, threads=0)
    police = _embed_dir(embedder, args.police)
    other = _embed_dir(embedder, args.other)
    features = np.vstack([police, other])
    labels = np.r_[np.ones(len(police)), np.zeros(len(other))]
    weight, bias = fit_logistic(features, labels, l2=args.l2)
    scores = 1.0 / (1.0 + np.exp(-(features @ weight + bias)))
    print(  # noqa: T201
        f"trained on {len(police)} police and {len(other)} other crops; "
        f"training accuracy {float(((scores >= 0.5) == labels).mean()):.3f}",
        file=sys.stderr,
    )
    return LinearHead(
        weight=weight,
        bias=bias,
        scale=1.0,
        meta={
            "model": args.model,
            "kind": "trained",
            "id": f"labels-{datetime.now(tz=UTC):%Y%m%d}-{len(police)}p{len(other)}o",
            "police_crops": len(police),
            "other_crops": len(other),
            "l2": args.l2,
            "made": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        },
    )


def read_set(root: Path, positive: str, negative: str) -> tuple[list[str], NDArray[np.float64]]:
    """The crops of a labelled set that are for or against a look, and which they are.

    Args:
        root: A set directory made by ``scripts/person_set.py``.
        positive: Letters of ``labels.jsonl`` that show the look.
        negative: Letters that do not. Crops with any other letter are left out.

    Returns:
        Crop file names and, per crop, 1.0 for the look and 0.0 against it.

    Raises:
        SystemExit: A crop is not the picture that was labelled. Labels from
            before their hashes were kept are taken as they are.
    """
    names: list[str] = []
    labels: list[float] = []
    for line in (root / "labels.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["label"] in positive + negative:
            path = root / "crops" / str(row["crop"])
            if "sha256" in row and not (path.is_file() and _sha256(path) == row["sha256"]):
                msg = f"{path} is not the picture that was labelled; label the set again"
                raise SystemExit(msg)
            names.append(str(row["crop"]))
            labels.append(1.0 if row["label"] in positive else 0.0)
    return names, np.asarray(labels, dtype=np.float64)


def photo_of(crop: str) -> str:
    """The photo a crop was cut from: its name without the detection number."""
    return crop.rsplit("_", maxsplit=1)[0]


def shrunk(image: Frame, width: int) -> Frame:
    """A copy of a crop as a distant camera gives it: at most ``width`` wide, compressed hard."""
    height, wide = image.shape[:2]
    if wide > width:
        size = (width, max(2, round(height * width / wide)))
        image = np.asarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)
    _, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, SMALL_QUALITY])
    return np.asarray(cv2.imdecode(data, cv2.IMREAD_COLOR), dtype=np.uint8)


def set_embeddings(
    embedder: ImageEmbedder,
    root: Path,
    names: list[str],
    model: str,
    *,
    width: int = 0,
    chest: bool = False,
) -> NDArray[np.float32]:
    """Embeddings of the named crops of a set, kept in the set between runs.

    Args:
        embedder: The image encoder.
        root: The set directory.
        names: Crop file names under ``crops/``.
        model: The encoder's name; part of the cache file's name.
        width: Embed the crop shrunk to this width (:func:`shrunk`); 0 is the crop as it is.
        chest: Embed the torso of the crop, as the edge does for the badge.
    """
    cache = root / f"embeddings-{model}.npz"
    # By the file's content, not its name: cutting the set again can put another picture there.
    known: dict[str, NDArray[np.float32]] = {}
    if cache.is_file():
        with np.load(cache) as data:
            known = dict(zip((str(n) for n in data["names"]), data["vectors"], strict=True))
    view = f"{'torso' if chest else 'whole'}@{width}"
    keys: list[str] = []
    for name in names:
        path = root / "crops" / name
        if not path.is_file():
            msg = f"unreadable crop {path}"
            raise SystemExit(msg)
        keys.append(f"{view}:{_sha256(path)}")
    missing = {key: name for key, name in zip(keys, names, strict=True) if key not in known}
    for key, name in missing.items():
        image = cv2.imread(str(root / "crops" / name))
        if image is None or image.size == 0:
            msg = f"unreadable crop {root / 'crops' / name}"
            raise SystemExit(msg)
        if width:
            image = shrunk(np.asarray(image, dtype=np.uint8), width)
        known[key] = embedder.embed(torso(image) if chest else image)
    if missing:
        kept = sorted(known)
        np.savez(cache, names=np.array(kept), vectors=np.stack([known[key] for key in kept]))
    return np.stack([known[key] for key in keys])


def fold_of(groups: list[str], folds: int = FOLDS) -> NDArray[np.int64]:
    """Which fold each sample is held out in; samples of one group stay together.

    Groups are dealt out in the order of their names' hashes, so the split
    is the same on every run and does not follow the order of the photos.
    """
    order = sorted(set(groups), key=lambda group: hashlib.sha256(group.encode()).hexdigest())
    place = {group: index % folds for index, group in enumerate(order)}
    return np.asarray([place[group] for group in groups], dtype=np.int64)


def held_out_logits(
    views: Sequence[NDArray[np.float32]],
    labels: NDArray[np.float64],
    groups: list[str],
    *,
    l2: float,
    folds: int = FOLDS,
) -> list[NDArray[np.float64]]:
    """Each sample's logit, per view, from a head fitted without its group's fold.

    Args:
        views: The same samples embedded one or more ways (as they are, then
            shrunk); a fold's head is fitted to every view of the other folds.
        labels: 1.0 or 0.0 per sample.
        groups: Per sample, what must be held out together (its photo).
        l2: Ridge strength.
        folds: How many ways the groups are split.

    Raises:
        ValueError: Without one of the folds, only one of the two labels is left.
    """
    held = fold_of(groups, folds)
    logits = [np.zeros(len(labels), dtype=np.float64) for _ in views]
    for fold in range(folds):
        test = held == fold
        if len(set(labels[~test].tolist())) < 2:
            msg = "too few photos: every crop of one kind is held out at once"
            raise ValueError(msg)
        weight, bias = fit_logistic(
            np.vstack([view[~test] for view in views]), np.tile(labels[~test], len(views)), l2=l2
        )
        for view, out in zip(views, logits, strict=True):
            out[test] = view[test].astype(np.float64) @ weight.astype(np.float64) + bias
    return logits


def auc(positive: NDArray[np.float64], negative: NDArray[np.float64]) -> float:
    """Chance that a sample with the look scores above one without; ties count half."""
    above = (positive[:, None] > negative[None, :]).mean()
    level = (positive[:, None] == negative[None, :]).mean()
    return float(above + level / 2)


def recall_at(
    positive: NDArray[np.float64], negative: NDArray[np.float64], false_positives: float
) -> float:
    """Share of the positives above the score that the given share of negatives reach."""
    return float((positive > np.quantile(negative, 1.0 - false_positives)).mean())


def calibrate(logits: NDArray[np.float64], labels: NDArray[np.float64]) -> tuple[float, float]:
    """Platt scaling: ``(scale, shift)`` that turn held-out logits into probabilities.

    A head fitted to a few thousand crops in 512 dimensions is surer of
    itself than it should be. A logistic fit of the labels on the logits
    the samples got while held out, the two classes weighted alike, gives
    ``sigmoid(scale * logit + shift)`` its meaning back.
    """
    mean, spread = float(logits.mean()), max(float(logits.std()), 1e-9)
    # A light ridge keeps the fit finite when the held-out logits separate the classes.
    slope, offset = fit_logistic(((logits - mean) / spread)[:, None], labels, l2=0.01)
    scale = float(slope[0]) / spread
    return scale, offset - scale * mean


def sigmoid(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """The logistic function, safe for large logits."""
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0))), dtype=np.float64)


def train_set_head(args: argparse.Namespace, embedder: ImageEmbedder | None = None) -> LinearHead:
    """A head for one look from labelled sets, measured and calibrated on held-out photos."""
    positive, negative = LOOK_LETTERS[args.look]
    chest = args.look in TORSO_LOOKS
    if embedder is None:
        embedder = ClipImageEmbedder(MODELS[args.model], args.encoder, threads=0)
    widths = (0, *SMALL_WIDTHS)
    parts: list[list[NDArray[np.float32]]] = [[] for _ in widths]
    labelled = [(root, *read_set(root, positive, negative)) for root in args.set]
    labels = np.concatenate([truth for _, _, truth in labelled])
    if not 0 < labels.sum() < len(labels):
        msg = f"the sets need crops labelled {positive} and crops labelled {negative}"
        raise SystemExit(msg)
    groups: list[str] = []
    for root, names, _ in labelled:
        if not names:
            continue  # a set may hold only other looks
        for part, width in zip(parts, widths, strict=True):
            part.append(set_embeddings(embedder, root, names, args.model, width=width, chest=chest))
        # The people of one photo are held out together: they share its light and scene.
        groups += [f"{root.name}/{photo_of(name)}" for name in names]
    views = [np.vstack(part) for part in parts]
    try:
        logits = held_out_logits(views, labels, groups, l2=args.l2)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    # Calibrated on the crops as they are; the small copies are reported beside them.
    scale, shift = calibrate(logits[0], labels)
    if scale <= 0:
        msg = "held out, crops with the look score no higher than those without; no head is written"
        raise SystemExit(msg)
    held = sigmoid(scale * logits[0] + shift)
    with_look, without = held[labels == 1], held[labels == 0]
    measured: dict[str, object] = {
        "folds": FOLDS,
        "auc": round(auc(with_look, without), 4),
        "recall_at_1pct": round(recall_at(with_look, without, 0.01), 4),
        "threshold": OPERATING_PROBABILITY,
        "recall": round(float((with_look >= OPERATING_PROBABILITY).mean()), 4),
        "false_positives": round(float((without >= OPERATING_PROBABILITY).mean()), 4),
        "small": {
            str(width): {
                "auc": round(auc(small[labels == 1], small[labels == 0]), 4),
                "recall_at_1pct": round(recall_at(small[labels == 1], small[labels == 0], 0.01), 4),
            }
            for width, small in zip(SMALL_WIDTHS, logits[1:], strict=True)
        },
    }
    weight, bias = fit_logistic(np.vstack(views), np.tile(labels, len(views)), l2=args.l2)
    shown, others = int(labels.sum()), int((labels == 0).sum())
    print(  # noqa: T201
        f"{args.look}: {shown} crops with the look, {others} without, "
        f"from {len(set(groups))} photos; held out: {json.dumps(measured)}",
        file=sys.stderr,
    )
    return LinearHead(
        weight=weight,
        bias=scale * bias + shift,
        scale=scale,
        meta={
            "model": args.model,
            "kind": "trained",
            "subject": args.look,
            "id": f"labels-{datetime.now(tz=UTC):%Y%m%d}-{shown}p{others}o",
            "police_crops": shown,
            "other_crops": others,
            "photos": len(set(groups)),
            "labels": {"police": positive, "other": negative},
            "region": "torso" if chest else "whole",
            "small_widths": list(SMALL_WIDTHS),
            "l2": args.l2,
            "held_out": measured,
            "made": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        },
    )


def main(argv: list[str] | None = None) -> int:
    """Build a head and write it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    prompts = sub.add_parser("prompts", help="zero-shot head from text prompts")
    prompts.add_argument("--model", choices=sorted(MODELS), required=True)
    prompts.add_argument("--text-model", type=Path, required=True, help="text tower ONNX file")
    prompts.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json")
    prompts.add_argument(
        "--subject",
        choices=sorted(SUBJECTS),
        default="vehicle",
        help="what the head scores: a vehicle, or one look of a person",
    )
    prompts.add_argument("--out", type=Path, required=True)
    train = sub.add_parser("train", help="logistic regression on labelled crops")
    train.add_argument("--model", choices=sorted(MODELS), required=True)
    train.add_argument("--encoder", type=Path, required=True, help="pinned image encoder file")
    train.add_argument("--police", type=Path, help="directory of police crops")
    train.add_argument("--other", type=Path, help="directory of other crops")
    train.add_argument(
        "--set",
        type=Path,
        action="append",
        help="a labelled set from scripts/person_set.py, in place of --police and --other; "
        "may be given more than once",
    )
    train.add_argument("--look", choices=sorted(LOOK_LETTERS), help="with --set: the look to train")
    train.add_argument("--l2", type=float, default=1.0, help="ridge strength")
    train.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "train" and bool(args.set) == bool(args.police or args.other):
        parser.error("train takes either --set with --look, or --police with --other")
    if args.command == "train" and args.set and not args.look:
        parser.error("--set needs --look")
    if args.command == "train" and not args.set and not (args.police and args.other):
        parser.error("--police and --other go together")
    if args.command == "prompts":
        head = prompts_head(args)
    else:
        head = train_set_head(args) if args.set else train_head(args)
    if head.weight.shape != (EMBEDDING_DIM,):  # pragma: no cover - both towers are 512-d
        msg = f"head has {head.weight.shape[0]} dimensions, expected {EMBEDDING_DIM}"
        raise SystemExit(msg)
    head.save(args.out)
    print(f"wrote {args.out}: {json.dumps(dict(head.meta))}", file=sys.stderr)  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
