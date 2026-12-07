"""Atomic thumbnail writer for the per-camera "latest frame" view."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from vision.image import Frame, encode_jpeg, resize_to_width

log = logging.getLogger(__name__)


class ThumbnailWriter:
    """Write a downscaled JPEG of a frame to a fixed path, atomically.

    The file is written to a temporary sibling and renamed into place so a
    reader (or, later, the S3 uploader) never sees a partial JPEG.

    Args:
        path: Destination file, for example ``var/edge/thumbs/front/latest.jpg``.
        width: Thumbnail width in pixels; height follows the aspect ratio.
        quality: JPEG quality.
    """

    def __init__(self, path: Path, *, width: int = 320, quality: int = 80) -> None:
        self.path = path
        self.width = width
        self.quality = quality
        self.written = 0

    def write(self, frame: Frame) -> int:
        """Encode ``frame`` and replace the file on disk.

        Args:
            frame: Full-size BGR frame.

        Returns:
            Number of bytes written.
        """
        data = encode_jpeg(resize_to_width(frame, self.width), quality=self.quality)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, self.path)
        self.written += 1
        return len(data)
