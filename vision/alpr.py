"""Plate detection and OCR behind a small typed interface.

The real backend is fast-alpr (YOLO-v9 plate detector plus the cct-xs-v2
global OCR model, both through ONNX Runtime). Tests inject a fake backend.
Every read carries the detection and OCR confidences so an event can record
exactly what produced it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib import metadata
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from vision.image import Frame
from vision.onnx import session_options
from vision.plates import DEFAULT_RULES, NOT_ALNUM, PlateRules, check_plate, normalize_plate

log = logging.getLogger(__name__)

__all__ = [
    "Box",
    "FastAlprBackend",
    "PlateBackend",
    "PlateRead",
    "PlateRecognizer",
    "RawPlate",
    "normalize_plate",
]

_NOT_ALNUM = NOT_ALNUM


@dataclass(frozen=True)
class Box:
    """Axis-aligned pixel box with inclusive top-left and exclusive bottom-right."""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            msg = f"bottom-right corner precedes top-left: {self}"
            raise ValueError(msg)

    @property
    def width(self) -> int:
        """Box width in pixels."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """Box height in pixels."""
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        """Box area in pixels."""
        return self.width * self.height

    def clamp(self, width: int, height: int) -> Box:
        """Clip the box to a ``width`` by ``height`` frame."""
        return Box(
            max(0, min(self.x1, width)),
            max(0, min(self.y1, height)),
            max(0, min(self.x2, width)),
            max(0, min(self.y2, height)),
        )

    def expand(self, fraction: float, width: int, height: int) -> Box:
        """Grow the box by ``fraction`` of its size on every side, clipped to the frame."""
        dx = round(self.width * fraction)
        dy = round(self.height * fraction)
        return Box(self.x1 - dx, self.y1 - dy, self.x2 + dx, self.y2 + dy).clamp(width, height)

    def as_points(self) -> NDArray[np.float64]:
        """Two corner points, the layout Norfair's IoU distance expects."""
        return np.array([[self.x1, self.y1], [self.x2, self.y2]], dtype=np.float64)

    def to_dict(self) -> dict[str, int]:
        """Plain mapping for JSON records."""
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}


@dataclass(frozen=True)
class RawPlate:
    """What a backend returns for one plate before thresholds are applied."""

    x1: int
    y1: int
    x2: int
    y2: int
    detection_confidence: float
    text: str
    char_confidences: tuple[float, ...]


class PlateBackend(Protocol):
    """Detects plates in a frame and reads them."""

    def predict(self, frame: Frame) -> list[RawPlate]:
        """Return every plate found in ``frame`` with its OCR result."""


@dataclass(frozen=True)
class PlateRead:
    """One plate detection with its OCR result, after thresholds."""

    box: Box
    detection_confidence: float
    text: str
    normalized: str
    ocr_confidence: float
    """The weakest per-character confidence; one bad character spoils the read."""
    char_confidences: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {
            "box": self.box.to_dict(),
            "detection_confidence": round(self.detection_confidence, 4),
            "text": self.text,
            "normalized": self.normalized,
            "ocr_confidence": round(self.ocr_confidence, 4),
            "char_confidences": [round(c, 4) for c in self.char_confidences],
        }


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


class PlateRecognizer:
    """Apply confidence thresholds to a backend's plates and type the result.

    Args:
        backend: Detector plus OCR; see :class:`FastAlprBackend`.
        min_detection_confidence: Plates detected below this are dropped.
        min_ocr_confidence: Reads whose weakest character is below this are dropped.
        rules: Plate format rules; non-conforming reads are dropped and
            reported in :attr:`rejected`.
        detector_model: Name recorded in ``model_versions``.
        ocr_model: Name recorded in ``model_versions``.
        short_serial: Says whether a read shorter than ``rules.min_chars``
            may still be a plate (a State Police serial is a letter and a
            car number). Such reads are set aside in :attr:`short` for the
            caller to confirm; without it they are rejected like any other.
    """

    def __init__(
        self,
        backend: PlateBackend,
        *,
        min_detection_confidence: float = 0.4,
        min_ocr_confidence: float = 0.5,
        rules: PlateRules = DEFAULT_RULES,
        detector_model: str = "fake",
        ocr_model: str = "fake",
        short_serial: Callable[[str], bool] | None = None,
    ) -> None:
        self._backend = backend
        self._short_serial = short_serial
        self.short: list[PlateRead] = []
        """Reads on the last call that failed only ``min_chars`` and that ``short_serial``
        accepted. They are not plates until the caller confirms them."""
        self.min_detection_confidence = min_detection_confidence
        self.min_ocr_confidence = min_ocr_confidence
        self.rules = rules
        self.rejected: list[tuple[str, str]] = []
        """``(text, reason)`` for reads that failed the plate rules on the last call."""
        self.model_versions: dict[str, str] = {
            "plate_detector": detector_model,
            "plate_ocr": ocr_model,
            "fast-alpr": _package_version("fast-alpr"),
            "fast-plate-ocr": _package_version("fast-plate-ocr"),
            "open-image-models": _package_version("open-image-models"),
            "onnxruntime": _package_version("onnxruntime"),
        }

    @property
    def thresholds(self) -> dict[str, float]:
        """Thresholds in effect, recorded on every event."""
        return {
            "min_detection_confidence": self.min_detection_confidence,
            "min_ocr_confidence": self.min_ocr_confidence,
            "min_chars": self.rules.min_chars,
            "max_chars": self.rules.max_chars,
            "require_digit": float(self.rules.require_digit),
            "require_letter": float(self.rules.require_letter),
        }

    def recognize(self, frame: Frame) -> list[PlateRead]:
        """Detect and read every plate in ``frame`` that clears the thresholds.

        Args:
            frame: BGR image.

        Returns:
            Reads in backend order.
        """
        height, width = frame.shape[:2]
        reads: list[PlateRead] = []
        self.rejected = []
        self.short = []
        for raw in self._backend.predict(frame):
            if raw.detection_confidence < self.min_detection_confidence:
                continue
            text = _NOT_ALNUM.sub("", raw.text.replace("_", "").upper())
            if not raw.char_confidences:
                continue
            reason = check_plate(text, self.rules)
            short = reason is not None and self._is_short_serial(text)
            if reason is not None and not short:
                self.rejected.append((text, reason))
                continue
            ocr_confidence = min(raw.char_confidences)
            if ocr_confidence < self.min_ocr_confidence:
                continue
            (self.short if short else reads).append(
                PlateRead(
                    box=Box(raw.x1, raw.y1, raw.x2, raw.y2).clamp(width, height),
                    detection_confidence=raw.detection_confidence,
                    text=text,
                    normalized=normalize_plate(text),
                    ocr_confidence=ocr_confidence,
                    char_confidences=raw.char_confidences,
                )
            )
        return reads

    def _is_short_serial(self, text: str) -> bool:
        """True when ``text`` fails the rules only for its length and the caller wants it."""
        if self._short_serial is None or len(text) >= self.rules.min_chars:
            return False
        lenient = replace(self.rules, min_chars=1)
        return check_plate(text, lenient) is None and self._short_serial(text)


class FastAlprBackend:
    """fast-alpr detector and OCR as a :class:`PlateBackend`.

    Models are fetched once by the library from its own GitHub releases and
    cached under ``~/.cache``; the pinned names, URLs and hashes are in
    ``docs/MODELS.md``.

    Args:
        detector_model: open-image-models plate detector name.
        ocr_model: fast-plate-ocr model name.
        detector_confidence: Threshold passed to the detector itself.
        threads: ONNX Runtime threads for each of the two sessions; 0 keeps
            its default (see ``vision.onnx``).
    """

    def __init__(
        self,
        detector_model: str = "yolo-v9-t-640-license-plate-end2end",
        ocr_model: str = "cct-xs-v2-global-model",
        *,
        detector_confidence: float = 0.25,
        threads: int = 0,
    ) -> None:
        from fast_alpr import ALPR  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        # Imported here so the rest of vision/ loads without the ONNX models.
        log.info("loading ALPR models", extra={"detector": detector_model, "ocr": ocr_model})
        # CPU only, per the design. On macOS onnxruntime would otherwise pick
        # CoreML, which cannot run the detector's end-to-end NMS node when a
        # frame has zero plates and then silently returns no detections at all.
        self._alpr = ALPR(
            detector_model=detector_model,
            ocr_model=ocr_model,
            detector_conf_thresh=detector_confidence,
            detector_providers=["CPUExecutionProvider"],
            detector_sess_options=session_options(threads),
            ocr_device="cpu",
            ocr_providers=["CPUExecutionProvider"],
            ocr_sess_options=session_options(threads),
        )
        self.detector_model = detector_model
        self.ocr_model = ocr_model

    def predict(self, frame: Frame) -> list[RawPlate]:
        """Run detection and OCR on ``frame``."""
        plates: list[RawPlate] = []
        for result in self._alpr.predict(frame):
            det = result.detection
            ocr = result.ocr
            if ocr is None:
                continue
            raw_conf = ocr.confidence
            chars = (
                tuple(float(c) for c in raw_conf)
                if isinstance(raw_conf, list)
                else (float(raw_conf),)
            )
            bb = det.bounding_box
            plates.append(
                RawPlate(
                    x1=int(bb.x1),
                    y1=int(bb.y1),
                    x2=int(bb.x2),
                    y2=int(bb.y2),
                    detection_confidence=float(det.confidence),
                    text=ocr.text,
                    char_confidences=chars,
                )
            )
        return plates
