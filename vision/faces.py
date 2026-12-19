"""Face detection and embedding behind typed interfaces.

The edge uses only the detector (SCRFD from InsightFace's buffalo_l pack)
to find faces inside person boxes and pick the best crop. The cloud worker
uses the embedder (ArcFace w600k_r50) to turn a crop into a 512-float
vector and compare it with the gallery, and estimates the age of the face
with the pack's gender-age model (``genderage.onnx``), so that faces that
look like children's can be kept out (``api.facefilter``). The age is an
estimate, good to some years; the gender half of that model is never
read. The landmark models in the pack are never loaded.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from importlib import metadata
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from vision.alpr import Box
from vision.image import Frame
from vision.onnx import session_options

log = logging.getLogger(__name__)

MODEL_PACK: Final = "buffalo_l"
DETECTOR_MODEL: Final = "scrfd_10g (det_10g.onnx)"
EMBEDDER_MODEL: Final = "arcface_w600k_r50 (w600k_r50.onnx)"
EMBEDDING_SIZE: Final = 512


@dataclass(frozen=True)
class RawFace:
    """A detector result before filtering."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float


class FaceBackend(Protocol):
    """Finds faces in an image."""

    def detect(self, image: Frame) -> list[RawFace]:
        """Return every face in ``image``."""


@dataclass(frozen=True)
class FaceDetection:
    """One face, in the coordinates of the frame it was found in."""

    box: Box
    score: float

    @property
    def size(self) -> int:
        """The shorter side of the box in pixels."""
        return min(self.box.width, self.box.height)

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {"box": self.box.to_dict(), "score": round(self.score, 4), "size": self.size}


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


class FaceDetector:
    """Filter a backend's faces by confidence and size.

    Args:
        backend: The detector.
        min_score: Faces below this confidence are dropped.
        min_size: Faces whose shorter side is below this many pixels are
            dropped; a face that small cannot be embedded reliably.
    """

    def __init__(self, backend: FaceBackend, *, min_score: float = 0.5, min_size: int = 40) -> None:
        self._backend = backend
        self.min_score = min_score
        self.min_size = min_size
        self.model_versions: dict[str, str] = {
            "face_detector": f"{MODEL_PACK}/{DETECTOR_MODEL}",
            "insightface": _package_version("insightface"),
            "onnxruntime": _package_version("onnxruntime"),
        }

    @property
    def thresholds(self) -> dict[str, float]:
        """Thresholds in effect, recorded on every event."""
        return {"min_score": self.min_score, "min_size": float(self.min_size)}

    def detect(self, image: Frame, offset: tuple[int, int] = (0, 0)) -> list[FaceDetection]:
        """Detect faces in ``image`` and report them shifted by ``offset``.

        Args:
            image: A frame or a crop of one.
            offset: ``(x, y)`` of the crop's origin in the full frame, so the
                boxes come back in full-frame coordinates.

        Returns:
            Faces that clear the thresholds, largest first.
        """
        height, width = image.shape[:2]
        ox, oy = offset
        found: list[FaceDetection] = []
        for raw in self._backend.detect(image):
            if raw.score < self.min_score:
                continue
            box = Box(raw.x1, raw.y1, raw.x2, raw.y2).clamp(width, height)
            if min(box.width, box.height) < self.min_size:
                continue
            found.append(
                FaceDetection(Box(box.x1 + ox, box.y1 + oy, box.x2 + ox, box.y2 + oy), raw.score)
            )
        return sorted(found, key=lambda f: f.size, reverse=True)


class EmbeddingBackend(Protocol):
    """Turns a face crop into a unit-length embedding."""

    def embed(self, crop: Frame) -> NDArray[np.float32] | None:
        """Return the embedding of the most prominent face in ``crop``, or ``None``.

        The vector need not be unit length; its length is read as its quality.
        """


class AgeEmbeddingBackend(EmbeddingBackend, Protocol):
    """An embedding backend that also estimates the age of the face it embeds."""

    def embed_with_age(self, crop: Frame) -> tuple[NDArray[np.float32], float | None] | None:
        """Like ``embed``, with the estimated age in years of the same face, or ``None``."""


@dataclass(frozen=True)
class FaceReading:
    """What the embedder made of one face crop."""

    vector: NDArray[np.float32]
    """Unit-length embedding."""
    length: float
    """Length of the embedding before normalising; see ``FaceEmbedder.embed_scored``."""
    age: float | None
    """Estimated age in years, or ``None`` when the backend does not estimate it."""


PAD_RETRIES: Final = (1.0, 0.5)
"""Borders, as a share of the crop's longer side, tried when no face is found.

The edge uploads the face cut tight to its box, and the detector that runs
ahead of the embedder misses a face that fills the whole picture. A black
border gives it the margin it needs: on 59 front-gate crops recorded as
``no_face``, 44 embedded once padded (41 at 1.0, three more at 0.5).
"""


def pad_crop(crop: Frame, share: float) -> Frame:
    """``crop`` with a black border of ``share`` of its longer side on every edge."""
    border = max(1, round(max(crop.shape[:2]) * share))
    return np.pad(crop, ((border, border), (border, border), (0, 0)))


class FaceEmbedder:
    """Embed face crops and compare embeddings.

    Args:
        backend: Model that embeds a crop.
        pad_retries: Borders to retry with when the backend finds no face in
            the crop as given; empty turns the retries off.
    """

    def __init__(
        self, backend: EmbeddingBackend, *, pad_retries: tuple[float, ...] = PAD_RETRIES
    ) -> None:
        self._backend = backend
        self._pad_retries = pad_retries
        self.model_version = f"{MODEL_PACK}/{EMBEDDER_MODEL}"

    @property
    def estimates_age(self) -> bool:
        """Whether the backend estimates ages, so ``read`` can say whose face is a child's."""
        return hasattr(self._backend, "embed_with_age")

    def embed(self, crop: Frame) -> NDArray[np.float32] | None:
        """Unit-length embedding of the face in ``crop``, or ``None`` if none is found."""
        scored = self.embed_scored(crop)
        return None if scored is None else scored[0]

    def _raw(self, crop: Frame) -> tuple[NDArray[np.float32] | None, float | None]:
        """The backend's vector and age for ``crop``, either ``None`` when it finds no face."""
        with_age = getattr(self._backend, "embed_with_age", None)
        if with_age is None:
            return self._backend.embed(crop), None
        found = with_age(crop)
        return (None, None) if found is None else found

    def read(self, crop: Frame) -> FaceReading | None:
        """Unit-length embedding, its quality and the face's age, or ``None`` if no face is found.

        See ``embed_scored`` for the quality. The age comes from the same
        face as the embedding, including when a padded retry found it.
        """
        vector, age = self._raw(crop)
        for share in self._pad_retries:
            if vector is not None:
                break
            vector, age = self._raw(pad_crop(crop, share))
        if vector is None:
            return None
        norm = float(np.linalg.norm(vector))
        if norm == 0.0 or vector.shape != (EMBEDDING_SIZE,):
            return None
        return FaceReading((vector / norm).astype(np.float32), norm, age)

    def embed_scored(self, crop: Frame) -> tuple[NDArray[np.float32], float] | None:
        """Unit-length embedding and its quality, or ``None`` if no face is found.

        The quality is the length of the vector before normalising. ArcFace
        gives short vectors to faces it can make little of (profiles, blur,
        the back of a head), and those match strangers as readily as the
        same person, so callers can refuse them.
        """
        reading = self.read(crop)
        return None if reading is None else (reading.vector, reading.length)


def cosine_similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    """Cosine similarity of two embeddings; 1.0 is identical."""
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0


class InsightFaceBackend:
    """InsightFace buffalo_l as detector and embedder, CPU only.

    The library fetches the model pack once from its own GitHub release into
    ``~/.insightface``; the file hashes are in ``docs/MODELS.md``. The edge
    loads the detector only; the worker adds recognition and the age model.

    Args:
        det_size: Detector input size; faces are found inside person crops,
            so 640 is enough.
        with_embedding: Load the recognition and age models too (the
            worker) or only the detector (the edge).
        threads: ONNX Runtime threads per session; 0 keeps its default
            (see ``vision.onnx``).
    """

    def __init__(
        self, *, det_size: int = 640, with_embedding: bool = False, threads: int = 0
    ) -> None:
        # Imported here so vision/ loads without the 300 MB model pack present.
        from insightface.app import FaceAnalysis  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        modules = ["detection", "recognition", "genderage"] if with_embedding else ["detection"]
        log.info("loading face models", extra={"pack": MODEL_PACK, "modules": modules})
        # INSIGHTFACE_HOME points the cache at a persistent volume in containers.
        root = os.environ.get("INSIGHTFACE_HOME") or os.path.expanduser("~/.insightface")
        self._app = FaceAnalysis(
            name=MODEL_PACK,
            root=root,
            allowed_modules=modules,
            providers=["CPUExecutionProvider"],
            sess_options=session_options(threads),
        )
        self._app.prepare(ctx_id=-1, det_size=(det_size, det_size))
        if with_embedding and "genderage" not in self._app.models:
            # insightface skips a model file that is missing; without this one every
            # age is unknown and children's faces would be matched like anyone's.
            msg = f"the age model (genderage.onnx) is missing from the {MODEL_PACK} pack"
            raise RuntimeError(msg)

    def detect(self, image: Frame) -> list[RawFace]:
        """Run SCRFD on ``image``."""
        faces: list[RawFace] = []
        for face in self._app.get(image):
            x1, y1, x2, y2 = (round(float(v)) for v in face.bbox)
            faces.append(RawFace(x1, y1, x2, y2, float(face.det_score)))
        return faces

    def embed(self, crop: Frame) -> NDArray[np.float32] | None:
        """Embed the largest face in ``crop``; the vector is not normalised."""
        found = self.embed_with_age(crop)
        return None if found is None else found[0]

    def embed_with_age(self, crop: Frame) -> tuple[NDArray[np.float32], float | None] | None:
        """Embed the largest face in ``crop`` and estimate its age in years."""
        faces = self._app.get(crop)
        if not faces:
            return None
        best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        # The raw vector, not `normed_embedding`: its length is the quality signal.
        vector = getattr(best, "embedding", None)
        if vector is None:
            return None
        age = getattr(best, "age", None)
        return np.asarray(vector, dtype=np.float32), None if age is None else float(age)
