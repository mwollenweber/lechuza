"""Cropping, crop ranking, and annotation helpers."""

from __future__ import annotations

import math

import cv2
import numpy as np

from vision.alpr import Box
from vision.image import Frame, sharpness


def crop(frame: Frame, box: Box, padding: float = 0.0) -> Frame:
    """Cut ``box`` out of ``frame``, optionally padded by a fraction of its size.

    Args:
        frame: Source image.
        box: Region to cut.
        padding: Extra context on each side as a fraction of the box size.

    Returns:
        A copy of the region.
    """
    height, width = frame.shape[:2]
    region = box.expand(padding, width, height) if padding else box.clamp(width, height)
    return np.ascontiguousarray(frame[region.y1 : region.y2, region.x1 : region.x2])


def crop_quality(image: Frame) -> float:
    """Rank crops of the same object: sharper and larger scores higher.

    Args:
        image: The crop.

    Returns:
        A score meaningful only relative to other crops of the same object.
    """
    if image.size == 0:
        return 0.0
    return sharpness(image) * math.sqrt(image.shape[0] * image.shape[1])


def draw_box(frame: Frame, box: Box, label: str = "") -> Frame:
    """Return a copy of ``frame`` with ``box`` outlined and ``label`` above it."""
    out = frame.copy()
    thickness = max(2, frame.shape[1] // 800)
    cv2.rectangle(out, (box.x1, box.y1), (box.x2, box.y2), (0, 255, 0), thickness)
    if label:
        scale = max(0.6, frame.shape[1] / 1600)
        cv2.putText(
            out,
            label,
            (box.x1, max(0, box.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 255, 0),
            thickness,
            cv2.LINE_AA,
        )
    return out
