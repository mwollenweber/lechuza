"""Vehicle and person detection behind a small typed interface.

The real backend is the RF-DETR COCO model that ships with
open-image-models, run through ONNX Runtime on the CPU. Only the COCO
labels the pipeline cares about are kept and each is mapped to a category:
``vehicle`` or ``person``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import metadata
from typing import Final, Literal, Protocol, cast

from vision.alpr import Box
from vision.image import Frame
from vision.onnx import session_options

log = logging.getLogger(__name__)

Category = Literal["vehicle", "person"]

VEHICLE_LABELS: Final = frozenset({"car", "truck", "bus", "motorcycle"})
PERSON_LABELS: Final = frozenset({"person"})


def category_of(label: str) -> Category | None:
    """Map a COCO label to a pipeline category, or ``None`` if it is ignored."""
    if label in VEHICLE_LABELS:
        return "vehicle"
    if label in PERSON_LABELS:
        return "person"
    return None


@dataclass(frozen=True)
class RawObject:
    """What a backend returns for one object before filtering."""

    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


class ObjectBackend(Protocol):
    """Detects objects in a frame."""

    def predict(self, frame: Frame) -> list[RawObject]:
        """Return every object found in ``frame``."""


@dataclass(frozen=True)
class ObjectDetection:
    """One vehicle or person, after filtering."""

    category: Category
    label: str
    confidence: float
    box: Box

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {
            "category": self.category,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "box": self.box.to_dict(),
        }


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


class ObjectDetector:
    """Filter a backend's objects to confident vehicles and people.

    Args:
        backend: Detector; see :class:`RfDetrBackend`.
        min_confidence: Objects below this are dropped.
        model: Name recorded in ``model_versions``.
    """

    def __init__(
        self, backend: ObjectBackend, *, min_confidence: float = 0.5, model: str = "fake"
    ) -> None:
        self._backend = backend
        self.min_confidence = min_confidence
        self.model_versions: dict[str, str] = {
            "object_detector": model,
            "open-image-models": _package_version("open-image-models"),
            "onnxruntime": _package_version("onnxruntime"),
        }

    @property
    def thresholds(self) -> dict[str, float]:
        """Thresholds in effect, recorded on every event."""
        return {"min_confidence": self.min_confidence}

    def detect(self, frame: Frame) -> list[ObjectDetection]:
        """Return the vehicles and people in ``frame`` above the threshold, in backend order."""
        height, width = frame.shape[:2]
        found: list[ObjectDetection] = []
        for raw in self._backend.predict(frame):
            category = category_of(raw.label)
            if category is None or raw.confidence < self.min_confidence:
                continue
            found.append(
                ObjectDetection(
                    category=category,
                    label=raw.label,
                    confidence=raw.confidence,
                    box=Box(raw.x1, raw.y1, raw.x2, raw.y2).clamp(width, height),
                )
            )
        return found


class RfDetrBackend:
    """RF-DETR COCO detector from open-image-models as an :class:`ObjectBackend`.

    The model is fetched once by the library from its own GitHub release and
    cached under ``~/.cache``; name, URL and hash are in ``docs/MODELS.md``.

    Args:
        model: open-image-models detection model name.
        confidence: Threshold passed to the model itself.
        threads: ONNX Runtime threads for this session; 0 keeps its default
            (see ``vision.onnx``).
    """

    def __init__(
        self, model: str = "rf-detr-nano-384-coco", *, confidence: float = 0.4, threads: int = 0
    ) -> None:
        # Imported here so vision/ loads without the 120 MB model present.
        from open_image_models.detection.core.hub import (  # noqa: PLC0415  # pylint: disable=import-outside-toplevel
            DETECTION_MODELS,
            DetectionModelName,
            download_model,
        )
        from open_image_models.detection.core.rf_detr.inference import (  # noqa: PLC0415  # pylint: disable=import-outside-toplevel
            RFDETRDetector,
        )

        name = cast(DetectionModelName, model)
        spec = DETECTION_MODELS[name]
        log.info("loading object detector", extra={"model": model})
        self._detector = RFDETRDetector(
            download_model(name),
            spec.class_labels,
            conf_thresh=confidence,
            providers=["CPUExecutionProvider"],  # CPU by design; CoreML misbehaves, see DECISIONS
            sess_options=session_options(threads),
        )
        self.model = model

    def predict(self, frame: Frame) -> list[RawObject]:
        """Run the detector on one frame."""
        results = self._detector.predict(frame)
        out: list[RawObject] = []
        for det in results:
            bb = det.bounding_box
            out.append(
                RawObject(
                    label=str(det.label),
                    confidence=float(det.confidence),
                    x1=int(bb.x1),
                    y1=int(bb.y1),
                    x2=int(bb.x2),
                    y2=int(bb.y2),
                )
            )
        return out
