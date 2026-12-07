"""Frame utilities: resizing, JPEG codec, and a sharpness score.

These are thin, typed wrappers over OpenCV so the rest of the code never
touches ``cv2`` flags directly and the behaviour is pinned by tests.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

Frame = NDArray[np.uint8]
"""A BGR image as produced by OpenCV, shape ``(height, width, 3)``."""


def resize_to_width(frame: Frame, width: int) -> Frame:
    """Scale a frame so it is ``width`` pixels wide, keeping the aspect ratio.

    Frames that are already narrower are returned unchanged; thumbnails must
    never be upscaled because that only adds bytes, not detail.

    Args:
        frame: Source image.
        width: Target width in pixels; must be positive.

    Returns:
        The resized image, or ``frame`` itself when no shrink is needed.

    Raises:
        ValueError: If ``width`` is not positive.
    """
    if width <= 0:
        msg = f"width must be positive, got {width}"
        raise ValueError(msg)
    height, source_width = frame.shape[:2]
    if source_width <= width:
        return frame
    new_height = max(1, round(height * width / source_width))
    return np.asarray(
        cv2.resize(frame, (width, new_height), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )


def encode_jpeg(frame: Frame, quality: int = 85) -> bytes:
    """Encode a BGR frame as JPEG bytes.

    Args:
        frame: Image to encode.
        quality: JPEG quality from 1 to 100.

    Returns:
        The encoded JPEG file contents.

    Raises:
        ValueError: If OpenCV refuses to encode the frame.
    """
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        msg = "could not encode frame as JPEG"
        raise ValueError(msg)
    return bytes(buf.tobytes())


def decode_jpeg(data: bytes) -> Frame:
    """Decode JPEG bytes into a BGR frame.

    Args:
        data: JPEG file contents.

    Returns:
        The decoded image.

    Raises:
        ValueError: If the bytes are not a decodable image.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        msg = "could not decode bytes as an image"
        raise ValueError(msg)
    return np.asarray(decoded, dtype=np.uint8)


def blur(frame: Frame, kernel: int) -> Frame:
    """Gaussian-blur a frame; used by tests and by the crop picker's baseline.

    Args:
        frame: Image to blur.
        kernel: Odd kernel size in pixels.

    Returns:
        The blurred image.
    """
    return np.asarray(cv2.GaussianBlur(frame, (kernel, kernel), 0), dtype=np.uint8)


def sharpness(frame: Frame) -> float:
    """Score how in-focus a frame is; higher is sharper.

    Uses the variance of the Laplacian, which is cheap and good enough to rank
    crops of the same object against each other.

    Args:
        frame: Image to score.

    Returns:
        A non-negative score. Only comparisons between frames of similar
        content are meaningful.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
