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
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vision.appearance import EMBEDDING_DIM, MODELS, ClipImageEmbedder, LinearHead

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
    train.add_argument("--police", type=Path, required=True, help="directory of police crops")
    train.add_argument("--other", type=Path, required=True, help="directory of other crops")
    train.add_argument("--l2", type=float, default=1.0, help="ridge strength")
    train.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    head = prompts_head(args) if args.command == "prompts" else train_head(args)
    if head.weight.shape != (EMBEDDING_DIM,):  # pragma: no cover - both towers are 512-d
        msg = f"head has {head.weight.shape[0]} dimensions, expected {EMBEDDING_DIM}"
        raise SystemExit(msg)
    head.save(args.out)
    print(f"wrote {args.out}: {json.dumps(dict(head.meta))}", file=sys.stderr)  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
