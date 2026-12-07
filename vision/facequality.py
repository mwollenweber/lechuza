"""Decide from the pixels alone whether a face crop is worth matching.

Runs ahead of the embedder. The worker compares these measurements with
the limits an admin set (``api.queries.quality_verdict``) and turns away a
crop that is too small or too blurred before any model sees it, so it is
neither compared with the gallery nor shown on the timeline. Obstructed
faces are not judged here: the embedder already says so, by finding no
face or by returning a short vector (see ``FaceEmbedder.embed_scored``),
and the worker applies those two checks after this one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np

from vision.image import Frame, sharpness

FACE_SHARE: Final = 0.6
"""The middle of the crop that is face. The edge pads the face box by
``vision.facetrack.FACE_CROP_PADDING`` (0.35) on every side, so the face is
the central 1/1.7 of the picture and the rest is background, whose texture
(foliage, paving) would otherwise pass for detail in a smeared face."""

SHARPNESS_SIDE: Final = 64
"""Shorter side the face is scaled to before its sharpness is measured, so
scores of crops of different sizes compare. A small face is enlarged to
this, which lowers its score: it has no more detail than a blurred one."""


@dataclass(frozen=True)
class CropQuality:
    """What was measured on one face crop."""

    side: int
    """Shorter side of the crop in pixels, padding included."""
    sharpness: float
    """Variance of the Laplacian over the face, at ``SHARPNESS_SIDE`` pixels."""


def measure(crop: Frame) -> CropQuality:
    """Measure a face crop as the edge uploads it."""
    height, width = crop.shape[:2]
    dy, dx = round(height * (1 - FACE_SHARE) / 2), round(width * (1 - FACE_SHARE) / 2)
    face = crop[dy : height - dy, dx : width - dx]
    side = min(face.shape[:2])
    if side < 2:
        return CropQuality(side=min(height, width), sharpness=0.0)
    scale = SHARPNESS_SIDE / side
    size = (max(2, round(face.shape[1] * scale)), max(2, round(face.shape[0] * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    scaled = np.asarray(cv2.resize(face, size, interpolation=interpolation), dtype=np.uint8)
    return CropQuality(side=min(height, width), sharpness=sharpness(scaled))
