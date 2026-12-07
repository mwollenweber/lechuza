"""Vehicle appearance: whether a crop looks like a police unit, from a CLIP image encoder.

The third police signal, for unmarked and dark units that show neither
lettering nor lights. A small CLIP image encoder (:data:`MODELS`) turns the
vehicle crop into a unit vector and a linear head on that vector gives the
probability that the vehicle looks like a police unit. The head shipped in
``vision/heads/`` is zero-shot: the difference between the text embeddings
of police prompts and private-vehicle prompts, computed offline by
``scripts/police_head.py``, so no text encoder or tokenizer runs on the
edge. The same file format holds a head trained on the crops the owner
labels Police / Not police, once there are enough of them
(``docs/DECISIONS.md``, 2026-12-04).

The agent never downloads the encoder. ``edge fetch-models`` fetches it,
checks the SHA-256 of the download and of the file it writes against
:data:`MODELS`, and the loader checks that hash again before building a
session. A missing or altered file is an error, not a download.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata, resources
from pathlib import Path
from typing import Final, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from vision.image import Frame
from vision.onnx import session_options

log = logging.getLogger(__name__)

EMBEDDING_DIM: Final = 512
CLIP_MEAN: Final = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: Final = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class ModelSpec:
    """One pinned image encoder: where it comes from, what it hashes to, how it is fed.

    ``url`` is the artifact ``edge fetch-models`` downloads and
    ``source_sha256`` its hash. When ``extract`` is set the download is a
    combined text-and-image graph and only the image branch (the named
    inputs to the named outputs) is kept, so ``sha256`` and ``size`` are
    those of the extracted file the edge loads; otherwise they equal the
    source's.
    """

    name: str
    file: str
    """File name under the configured models directory."""
    url: str
    source_sha256: str
    source_size: int
    sha256: str
    size: int
    input_size: int
    normalize: bool
    """Subtract the CLIP mean and divide by its std; MobileCLIP takes plain 0..1 pixels."""
    interpolation: int
    license: str
    extract: tuple[tuple[str, ...], tuple[str, ...]] | None = None
    """``(inputs, outputs)`` of the image branch to keep from a combined graph."""


MODELS: Final[Mapping[str, ModelSpec]] = {
    "tinyclip-vit-39m-16": ModelSpec(
        name="tinyclip-vit-39m-16",
        file="tinyclip-vit-39m-16-image.onnx",
        url=(
            "https://huggingface.co/onnx-community/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M-ONNX"
            "/resolve/main/onnx/model.onnx"
        ),
        source_sha256="1fceb2a58ec3bfb7c75e7313571b5abc2c54a23d71a3039af92033480c7f098a",
        source_size=332_805_969,
        sha256="5ee50c531dcf29f22688f7ac2565218503f67a80cfadc9ad697c14922cf8e22c",
        size=154_580_716,
        input_size=224,
        normalize=True,
        interpolation=cv2.INTER_CUBIC,
        license="MIT (Microsoft TinyCLIP weights; ONNX export by onnx-community)",
        extract=(("pixel_values",), ("image_embeds",)),
    ),
}
DEFAULT_MODEL: Final = "tinyclip-vit-39m-16"


class ModelFileError(RuntimeError):
    """The encoder file is missing or is not the pinned one."""


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_file(spec: ModelSpec, path: Path) -> None:
    """Raise :class:`ModelFileError` unless ``path`` is exactly the pinned encoder."""
    if not path.is_file():
        msg = f"{spec.name}: {path} is missing; run `edge fetch-models` (the agent never downloads)"
        raise ModelFileError(msg)
    size = path.stat().st_size
    if size != spec.size:
        msg = f"{spec.name}: {path} is {size} bytes, expected {spec.size}; run `edge fetch-models`"
        raise ModelFileError(msg)
    found = sha256_of(path)
    if found != spec.sha256:
        msg = f"{spec.name}: {path} hashes to {found}, expected {spec.sha256}"
        raise ModelFileError(msg)


def extract_image_branch(spec: ModelSpec, source: Path, target: Path) -> None:
    """Keep only the image branch of a combined CLIP graph, written to ``target``.

    ``onnx.utils.extract_model`` is deterministic, so the result hashes to
    ``spec.sha256``; the caller verifies that.
    """
    if spec.extract is None:
        msg = f"{spec.name} is an image-only graph; nothing to extract"
        raise ValueError(msg)
    # Imported here: onnx comes with the edge extra (via insightface), not with the API.
    import onnx.utils  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    inputs, outputs = spec.extract
    onnx.utils.extract_model(
        str(source), str(target), list(inputs), list(outputs), check_model=False
    )


def prepare(image: Frame, spec: ModelSpec) -> NDArray[np.float32]:
    """Resize a BGR crop so its shorter side is the input size, centre-crop, lay it out NCHW.

    The same preprocessing the encoders were trained with. A vehicle crop is
    wider than tall, so the full height (roof and light bar included) is
    kept and the ends are trimmed; measured against letterboxing onto a
    square it separated police from private vehicles as well or better
    (``docs/DECISIONS.md``, 2026-12-04).
    """
    size = spec.input_size
    height, width = image.shape[:2]
    scale = size / max(1, min(height, width))
    resized = cv2.resize(
        image,
        (max(size, round(width * scale)), max(size, round(height * scale))),
        interpolation=spec.interpolation,
    )
    top = (resized.shape[0] - size) // 2
    left = (resized.shape[1] - size) // 2
    square = resized[top : top + size, left : left + size]
    rgb = np.asarray(cv2.cvtColor(square, cv2.COLOR_BGR2RGB), dtype=np.float32) / np.float32(255)
    if spec.normalize:
        mean = np.asarray(CLIP_MEAN, dtype=np.float32)
        std = np.asarray(CLIP_STD, dtype=np.float32)
        rgb = ((rgb - mean) / std).astype(np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


class ImageEmbedder(Protocol):
    """Turns an image into a unit vector."""

    def embed(self, image: Frame) -> NDArray[np.float32]:
        """A unit-length embedding of ``image``."""


class ClipImageEmbedder:
    """A pinned CLIP image encoder run through ONNX Runtime on the CPU.

    Args:
        spec: Which encoder, from :data:`MODELS`.
        path: The encoder file; verified against ``spec`` before loading.
        threads: ONNX Runtime threads for the session; 0 keeps its default
            (see ``vision.onnx``).

    Raises:
        ModelFileError: ``path`` is missing or is not the pinned file.
    """

    def __init__(self, spec: ModelSpec, path: Path, *, threads: int = 2) -> None:
        # Imported here so vision/ loads where onnxruntime is not installed (the API image).
        import onnxruntime as ort  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        verify_model_file(spec, path)
        log.info("loading appearance encoder", extra={"model": spec.name, "path": str(path)})
        self.spec = spec
        self._session = ort.InferenceSession(
            str(path), sess_options=session_options(threads), providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self._output = self._session.get_outputs()[0].name
        self.model_versions = {
            "appearance_encoder": spec.name,
            "onnxruntime": _package_version("onnxruntime"),
        }

    def embed(self, image: Frame) -> NDArray[np.float32]:
        """Run the encoder on one crop and normalise the result."""
        out = self._session.run([self._output], {self._input: prepare(image, self.spec)})[0][0]
        vector = np.asarray(out, dtype=np.float32)
        return np.asarray(vector / max(float(np.linalg.norm(vector)), 1e-12), dtype=np.float32)


@dataclass(frozen=True)
class LinearHead:
    """``probability = sigmoid(scale * weight . embedding + bias)``.

    A zero-shot head has ``weight`` equal to the difference of two prompt
    class vectors, ``bias`` 0 and ``scale`` the CLIP logit scale (100); a
    trained logistic regression has its coefficients, intercept and scale 1.
    ``meta`` records which model the head is for, how it was made and the
    prompts or label counts behind it.
    """

    weight: NDArray[np.float32]
    bias: float
    scale: float
    meta: Mapping[str, object]

    @property
    def model(self) -> str:
        """The encoder this head was computed against."""
        return str(self.meta.get("model", ""))

    @property
    def kind(self) -> str:
        """``zero-shot`` or ``trained``."""
        return str(self.meta.get("kind", ""))

    def probability(self, embedding: NDArray[np.float32]) -> float:
        """Probability in ``[0, 1]`` that ``embedding`` is a police unit."""
        logit = self.scale * float(np.dot(self.weight, embedding)) + self.bias
        return 1.0 / (1.0 + math.exp(-max(min(logit, 60.0), -60.0)))

    def save(self, path: Path) -> None:
        """Write the head as a small ``.npz``."""
        np.savez(
            path,
            weight=self.weight.astype(np.float32),
            bias=np.float32(self.bias),
            scale=np.float32(self.scale),
            meta=np.array(json.dumps(dict(self.meta))),
        )

    @classmethod
    def load(cls, path: Path) -> LinearHead:
        """Read a head written by :meth:`save`."""
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            weight = np.asarray(data["weight"], dtype=np.float32)
            if weight.shape != (EMBEDDING_DIM,):
                msg = f"{path}: head weight has shape {weight.shape}, expected ({EMBEDDING_DIM},)"
                raise ValueError(msg)
            return cls(
                weight=weight, bias=float(data["bias"]), scale=float(data["scale"]), meta=meta
            )


def bundled_head_path(model: str) -> Path:
    """The zero-shot head shipped with the package for ``model``."""
    name = f"police-{model}.npz"
    with resources.as_file(resources.files("vision.heads") / name) as path:
        return Path(path)


class AppearanceBackend(Protocol):
    """Scores how much a vehicle crop looks like a police unit."""

    def score(self, image: Frame) -> float:
        """Probability in ``[0, 1]``."""


class ClipAppearance:
    """An encoder and a head together: the :class:`AppearanceBackend` the edge runs.

    Args:
        embedder: The image encoder.
        head: The linear head; its ``model`` must be the embedder's.
    """

    def __init__(self, embedder: ClipImageEmbedder, head: LinearHead) -> None:
        if head.model and head.model != embedder.spec.name:
            msg = f"head was computed for {head.model!r}, encoder is {embedder.spec.name!r}"
            raise ValueError(msg)
        self._embedder = embedder
        self._head = head
        self.model_versions = {
            **embedder.model_versions,
            "appearance_head": f"{head.kind}:{head.meta.get('id', 'unknown')}",
        }

    def score(self, image: Frame) -> float:
        """Embed one crop and apply the head."""
        if image.size == 0:
            return 0.0
        return self._head.probability(self._embedder.embed(image))
