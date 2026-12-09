"""Cropping, crop ranking, and annotation helpers."""

from __future__ import annotations

import math
from typing import Final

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


SUBJECT_SIDE: Final = 256
"""Longer side a subject is scaled to before its sharpness is measured, so
views of different sizes compare. A small view is enlarged to this, which
lowers its score: it has no more detail than a blurred one. Sensor noise
and compression blocks, which score as detail at full size, average out of
a large view shrunk to it."""
MAX_SIZE_GAIN: Final = 2.0
"""Most a large view gains over one of :data:`SUBJECT_SIDE`; reached at four times that side."""
EDGE_MARGIN: Final = 0.01
"""Share of the frame's width or height within which a box counts as touching the edge."""
CUT_OFF_FACTOR: Final = 0.5
"""What a view cut by the frame's edge keeps of its score: part of the object is not in it."""


def subject_quality(image: Frame, subject: Box | None = None) -> float:
    """Rank views of one tracked object by the object, not by what surrounds it.

    :func:`crop_quality` measures the whole crop at its own size. On a crop
    padded for context that lets the background decide: a still, sharp
    background around a vehicle smeared by its own motion outscores a sharp
    vehicle in front of a plain wall, and the grain of a large crop counts
    as detail. Here only the pixels inside ``subject`` are measured, scaled
    to :data:`SUBJECT_SIDE`.

    Args:
        image: The crop.
        subject: Where the object lies inside ``image``; the whole of it when ``None``.

    Returns:
        A score meaningful only relative to other views of the same object.
    """
    if subject is not None:
        inside = subject.clamp(image.shape[1], image.shape[0])
        image = image[inside.y1 : inside.y2, inside.x1 : inside.x2]
    if image.size == 0 or min(image.shape[:2]) < 2:
        return 0.0
    longer = max(image.shape[:2])
    scale = SUBJECT_SIDE / longer
    size = (max(2, round(image.shape[1] * scale)), max(2, round(image.shape[0] * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    scaled = np.asarray(cv2.resize(image, size, interpolation=interpolation), dtype=np.uint8)
    return sharpness(scaled) * min(MAX_SIZE_GAIN, math.sqrt(longer / SUBJECT_SIDE))


def cut_off(box: Box, width: int, height: int) -> bool:
    """Whether ``box`` touches the edge of a ``width`` by ``height`` frame.

    An object entering or leaving the frame is boxed up to the edge, and
    the picture shows only the part of it that is in view.
    """
    dx, dy = max(1, round(width * EDGE_MARGIN)), max(1, round(height * EDGE_MARGIN))
    return box.x1 < dx or box.y1 < dy or box.x2 > width - dx or box.y2 > height - dy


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
