"""Scene text reading behind a small typed interface.

The real backend is RapidOCR (PaddleOCR's PP-OCRv6 detector and recogniser
through ONNX Runtime, models bundled in the wheel). It reads words painted
on things, not plates: the ALPR models in ``vision.alpr`` stay in charge of
plates. Tests inject a fake backend.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import metadata
from typing import Protocol

import numpy as np

from vision.alpr import Box
from vision.image import Frame

log = logging.getLogger(__name__)

TEXT_MODEL = "PP-OCRv6-small"
"""The detector and recogniser pair the backend loads; see ``docs/MODELS.md``."""


@dataclass(frozen=True)
class TextRead:
    """One line of text found in an image, in that image's pixel coordinates."""

    text: str
    confidence: float
    box: Box

    def to_dict(self) -> dict[str, object]:
        """Plain mapping for JSON records."""
        return {
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "box": self.box.to_dict(),
        }


class TextBackend(Protocol):
    """Finds and reads text in an image."""

    def read(self, image: Frame) -> list[TextRead]:
        """Return every line of text found in ``image``."""


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


class RapidOcrBackend:
    """RapidOCR's bundled PP-OCRv6 models as a :class:`TextBackend`.

    The wheel ships the detector and recogniser, so nothing is downloaded at
    run time; names and hashes are in ``docs/MODELS.md``. The angle
    classifier is left off: lettering on a vehicle is not upside down.

    Args:
        min_confidence: Lines the recogniser scores below this are dropped.
        threads: ONNX Runtime threads per session; 0 keeps its default.
    """

    def __init__(self, *, min_confidence: float = 0.5, threads: int = 2) -> None:
        # Imported here so vision/ loads without the OCR models present.
        from rapidocr import RapidOCR  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        params: dict[str, object] = {
            "Global.use_cls": False,
            "Global.text_score": min_confidence,
            # Its own logger says "detection result is empty" at WARNING on every blank crop.
            "Global.log_level": "error",
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
        if threads > 0:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        log.info("loading text reader", extra={"model": TEXT_MODEL})
        self._engine = RapidOCR(params=params)
        self.model_versions = {
            "text_reader": TEXT_MODEL,
            "rapidocr": _package_version("rapidocr"),
            "onnxruntime": _package_version("onnxruntime"),
        }

    def read(self, image: Frame) -> list[TextRead]:
        """Run detection and recognition on one image."""
        if image.size == 0:
            return []
        result: object = self._engine(image)
        # RapidOCR returns one of several output types; with detection and
        # recognition on it is RapidOCROutput, read loosely here.
        texts = getattr(result, "txts", None)
        if not texts:
            return []
        scores = getattr(result, "scores", None) or ()
        boxes = np.asarray(getattr(result, "boxes", None))
        reads: list[TextRead] = []
        for index, text in enumerate(texts):
            quad = boxes[index]
            xs, ys = quad[:, 0], quad[:, 1]
            reads.append(
                TextRead(
                    text=str(text),
                    confidence=float(scores[index]) if index < len(scores) else 0.0,
                    box=Box(
                        int(xs.min()), int(ys.min()), int(np.ceil(xs.max())), int(np.ceil(ys.max()))
                    ),
                )
            )
        return reads
