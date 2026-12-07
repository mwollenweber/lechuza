r"""Measure the bright blue in saved vehicle crops, to set or check the lamp colour limits.

For when the lights rule calls something police that is not, or misses a
unit that is (``docs/DECISIONS.md``, 2026-12-07). Give it the event
directories or pictures in question::

    uv run scripts/blue_pixels.py var/edge/police/front

Every ``vehicle.jpg`` under a directory is read (or the pictures named).
The pixels that are bright blue of any shade (``vision.police.ANY_BLUE_HUE``
and ``ANY_BLUE_SATURATION``, at the brightness of ``--min-value``) are
pooled over all the pictures, and the report gives their hue and saturation
at the median, the 99th and 99.9th percentiles and the highest, how many of
them a lamp's limits would count, and the largest solid patch per picture
under both tests. Hue is OpenCV's, 0 to 179: half of degrees.

Two limits on what it shows. A saved crop is one frame of a pass, the
sharpest, not the frames the blue was counted in. And it is the padded
crop: the edge measures the top of the vehicle box without the padding, so
``--band`` here covers a little more above the roof than the edge saw.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vision.police import (
    ANY_BLUE_HUE,
    ANY_BLUE_SATURATION,
    LAMP_BLUE_HUE,
    LAMP_SATURATION,
    light_sample,
)

PERCENTILES = (50.0, 99.0, 99.9, 100.0)


def pictures(paths: list[Path]) -> list[Path]:
    """The pictures to measure: each file named, and every ``vehicle.jpg`` under a directory."""
    found: list[Path] = []
    for path in paths:
        found += sorted(path.rglob("vehicle.jpg")) if path.is_dir() else [path]
    return found


def blue_pixels(image: NDArray[np.uint8], band: float, min_value: int) -> NDArray[np.uint8]:
    """The (hue, saturation) of each bright blue pixel of any shade in the top ``band``."""
    rows = max(1, int(image.shape[0] * band))
    hsv = cv2.cvtColor(np.ascontiguousarray(image[:rows]), cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    low, high = ANY_BLUE_HUE
    mask = (val >= min_value) & (sat >= ANY_BLUE_SATURATION) & (hue >= low) & (hue <= high)
    return np.stack([hue[mask], sat[mask]], axis=1)


def _percentiles(values: NDArray[np.uint8]) -> dict[str, float] | None:
    if values.size == 0:
        return None
    return {str(p): float(np.percentile(values, p)) for p in PERCENTILES}


def measure(paths: list[Path], *, band: float, min_value: int) -> dict[str, object]:
    """Pool the bright blue pixels of the pictures and summarise them.

    Args:
        paths: Pictures to read; one that cannot be read is listed, not fatal.
        band: Top fraction of each picture measured.
        min_value: HSV value a pixel needs to count as bright.

    Returns:
        A mapping fit for JSON: the counts, the percentiles of hue and
        saturation, and the largest patch under the lamp's limits and under
        the wider test, over all pictures and for the worst of them.
    """
    pooled: list[NDArray[np.uint8]] = []
    unreadable: list[str] = []
    lamp_patch: dict[str, float] = {}
    any_patch: dict[str, float] = {}
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            unreadable.append(str(path))
            continue
        pooled.append(blue_pixels(image, band, min_value))
        sample = light_sample(image, band=band, min_value=min_value)
        lamp_patch[str(path)] = round(sample.blue, 4)
        any_patch[str(path)] = round(sample.any_blue, 4)
    pixels = np.concatenate(pooled) if pooled else np.zeros((0, 2), dtype=np.uint8)
    hue, sat = pixels[:, 0], pixels[:, 1]
    as_lamp = (hue >= LAMP_BLUE_HUE[0]) & (hue <= LAMP_BLUE_HUE[1]) & (sat >= LAMP_SATURATION)
    report: dict[str, object] = {
        "pictures": len(lamp_patch),
        "unreadable": unreadable,
        "band": band,
        "min_value": min_value,
        "bright_blue_pixels": len(pixels),
        "counted_by_lamp_limits": int(as_lamp.sum()),
        "at_or_above_lamp_hue": int((hue >= LAMP_BLUE_HUE[0]).sum()),
        "hue": _percentiles(hue),
        "saturation": _percentiles(sat),
        "saturation_at_or_above_lamp_hue": _percentiles(sat[hue >= LAMP_BLUE_HUE[0]]),
    }
    if lamp_patch:
        report["largest_patch_lamp_limits"] = max(lamp_patch.values())
        report["largest_patch_any_blue"] = max(any_patch.values())
        report["pictures_lit_by_lamp_limits"] = sorted(p for p, v in lamp_patch.items() if v > 0)
    return report


def main(argv: list[str] | None = None) -> int:
    """Measure the pictures named on the command line and print the report as JSON."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", maxsplit=1)[0])
    parser.add_argument("paths", nargs="+", type=Path, help="pictures, or directories of events")
    parser.add_argument("--band", type=float, default=0.4, help="top fraction measured")
    parser.add_argument("--min-value", type=int, default=200, help="HSV value that is bright")
    args = parser.parse_args(argv)
    found = pictures(args.paths)
    if not found:
        print("no pictures found", file=sys.stderr)  # noqa: T201
        return 1
    report = measure(found, band=args.band, min_value=args.min_value)
    print(json.dumps(report, indent=2))  # noqa: T201
    return 0 if report["pictures"] else 1


if __name__ == "__main__":
    sys.exit(main())
