r"""Turn a folder of photos into a labelled set of person crops for the looks heads.

The looks heads (``vision.personnel``) score how a person is dressed. A head
trained on labelled crops does that better than the zero-shot one made from
text prompts (``docs/DECISIONS.md``, 2026-12-22); this script makes the
crops and collects the labels, ``scripts/police_head.py train --set`` fits
the head. A set is a directory outside the repository: photographs of
people are not committed.

``cut``
    Finds the people in every photo with the detector the edge runs and
    cuts each one out the way the edge cuts a person for the looks: the
    detector's box, no padding, people narrower than
    ``personnel.min_person_px`` left out. Writes ``crops/<photo>_<nn>.jpg``
    and one line per crop in ``crops.jsonl``::

        uv run scripts/person_set.py cut --photos ~/photos --set ~/sets/gear

``sheets``
    Lays the crops worth labelling out on numbered contact sheets, 60 to a
    sheet, the people of one photo side by side: ``sheets/sheet-000.jpg``
    and ``sheets/sheets.json``, which says which crop is in which cell::

        uv run scripts/person_set.py sheets --set ~/sets/gear

    The letters name a cell, not a crop, so sheets that would come out
    differently from the ones already there are refused: letters given to
    the old ones would land on other crops. So are sheets on which a crop
    of the same name is another picture now. ``--replace`` lays them out
    anyway, for a set whose letters are to be given again.

``labels``
    Takes the letters given to each cell and writes ``labels.jsonl``. The
    input is one or more JSON files, each a mapping of sheet name to five
    strings of twelve letters, row 1 first::

        {"sheet-000": ["JXJTCJJJTCTT", "UUUUTTTTCCCU", "...", "...", "..."]}

    A crop labelled more than once keeps its letter only when every label
    agrees; otherwise it becomes ``X``, and the agreement is printed::

        uv run scripts/person_set.py labels --set ~/sets/gear rows-a.json rows-b.json

    Each label is kept with a hash of the crop's file, and a crop that is
    not the picture its sheet showed stops the run.

    ``--unusable FILE`` names crops, one to a line, that a later look found
    wrong or neither one thing nor the other; they become ``X`` whatever
    the sheets say. Text after ``#`` is a note.

The letters (:data:`LETTERS`): ``T`` tactical kit (a plate carrier or
outer vest, a helmet, riot gear, a long gun), ``U`` a uniform without that
kit, ``J`` plain clothes marked as law enforcement (a raid jacket, an agency
polo, a badge on the belt), ``C`` a civilian, ``X`` not usable (a fragment,
a blur, cannot tell). ``.`` is an empty cell of the last sheet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np

from edge.config import DetectionConfig, PersonnelConfig
from vision.crops import crop
from vision.image import Frame
from vision.objects import ObjectDetector, RfDetrBackend

LETTERS: Final = {
    "T": "tactical kit",
    "U": "uniform, no tactical kit",
    "J": "plain clothes marked as law enforcement",
    "C": "civilian",
    "X": "not usable",
}
EMPTY: Final = "."
"""An empty cell on a partly filled sheet."""
PHOTO_SUFFIXES: Final = frozenset({".jpg", ".jpeg", ".png"})
MAX_SIDE: Final = 2560
"""Photos larger than the main stream's width are shrunk to it before detection."""
COLUMNS: Final = 12
ROWS: Final = 5
CELL: Final = (133, 256)
"""Width and height of a sheet cell: tall, as a standing person is."""


def photos_in(folder: Path) -> list[Path]:
    """The photos directly in ``folder``, in name order."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)


def load_photo(path: Path) -> Frame | None:
    """Read a photo, shrunk so its longer side is at most :data:`MAX_SIDE`."""
    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        return None
    height, width = image.shape[:2]
    if max(height, width) > MAX_SIDE:
        scale = MAX_SIDE / max(height, width)
        size = (round(width * scale), round(height * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return np.asarray(image, dtype=np.uint8)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every line of a JSON-lines file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    """Write ``rows`` as JSON lines."""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def cut_photos(
    photos: Sequence[Path], out: Path, detector: ObjectDetector, *, min_px: int
) -> list[dict[str, object]]:
    """Write the crop of every person the detector finds in ``photos``; one row per crop.

    Args:
        photos: The photos, in the order they are read.
        out: The set directory; crops go under ``crops/``.
        detector: Finds the people.
        min_px: People whose box is narrower or shorter than this are left out.

    Raises:
        ValueError: Two photos have the same name but for the suffix, so their
            crops would overwrite each other.
    """
    stems: dict[str, Path] = {}
    for path in photos:
        # Without case: a.jpg and A.png write the same file on a Mac's disk.
        other = stems.setdefault(path.stem.casefold(), path)
        if other != path:
            msg = f"{other.name} and {path.name} would write the same crops; rename one"
            raise ValueError(msg)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for count, path in enumerate(photos, start=1):
        image = load_photo(path)
        if image is None:
            print(f"skipping unreadable {path}", file=sys.stderr)  # noqa: T201
            continue
        height, width = image.shape[:2]
        # The number in a crop's name is the detection's place in the detector's output.
        for place, found in enumerate(detector.detect(image)):
            box = found.box
            if found.category != "person" or min(box.width, box.height) < min_px:
                continue
            name = f"{path.stem}_{place:02d}.jpg"
            cv2.imwrite(str(out / "crops" / name), crop(image, box), [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append(
                {
                    "crop": name,
                    "photo": path.stem,
                    "box": [box.x1, box.y1, box.x2, box.y2],
                    "frame": [width, height],
                    "confidence": round(found.confidence, 3),
                }
            )
        if count % 100 == 0:
            print(f"{count} of {len(photos)} photos, {len(rows)} people", file=sys.stderr)  # noqa: T201
    return rows


def cut(args: argparse.Namespace) -> int:
    """Cut the people out of every photo; see the module docstring."""
    detector = ObjectDetector(
        RfDetrBackend(threads=args.threads),
        min_confidence=DetectionConfig().min_confidence,
        model="rf-detr-nano-384-coco",
    )
    photos = photos_in(args.photos)
    try:
        rows = cut_photos(photos, args.set, detector, min_px=PersonnelConfig().min_person_px)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    write_jsonl(args.set / "crops.jsonl", rows)
    print(f"wrote {len(rows)} crops from {len(photos)} photos to {args.set}", file=sys.stderr)  # noqa: T201
    return 0


def choose(
    rows: Sequence[Mapping[str, Any]],
    *,
    per_photo: int,
    min_width: int,
    min_aspect: float,
    min_confidence: float,
) -> list[str]:
    """The crops worth labelling, the people of one photo together.

    A crop is kept when the detector was sure of it, it is wide enough to
    judge and it is taller than wide (a box wider than that is a fragment
    of someone at the edge of the picture). Of one photo the largest
    ``per_photo`` are kept. Photos come in an order fixed by their names'
    hashes, so a sheet mixes scenes and the order never changes.
    """
    kept: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in rows:
        x1, y1, x2, y2 = (int(v) for v in row["box"])
        width, height = x2 - x1, y2 - y1
        sure = float(row["confidence"]) >= min_confidence
        if sure and width >= min_width and height / max(1, width) >= min_aspect:
            kept[str(row["photo"])].append((width * height, str(row["crop"])))
    chosen: list[str] = []
    for photo in sorted(kept, key=lambda name: hashlib.sha256(name.encode()).hexdigest()):
        chosen += [name for _, name in sorted(kept[photo], reverse=True)[:per_photo]]
    return chosen


def cell_tag(place: int) -> str:
    """The tag drawn on cell ``place`` of a sheet: row number, column letter (``1a``..``5l``)."""
    row, column = divmod(place, COLUMNS)
    return f"{row + 1}{chr(ord('a') + column)}"


def draw_sheet(images: Sequence[Frame]) -> Frame:
    """One contact sheet: each image fitted into its cell, tagged in the corner."""
    cell_w, cell_h = CELL
    sheet = np.full((ROWS * cell_h, COLUMNS * cell_w, 3), 25, np.uint8)
    for place, image in enumerate(images):
        height, width = image.shape[:2]
        scale = min((cell_w - 4) / width, (cell_h - 4) / height)
        size = (max(1, int(width * scale)), max(1, int(height * scale)))
        small = cv2.resize(
            image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        )
        row, column = divmod(place, COLUMNS)
        top = row * cell_h + (cell_h - small.shape[0]) // 2
        left = column * cell_w + (cell_w - small.shape[1]) // 2
        sheet[top : top + small.shape[0], left : left + small.shape[1]] = small
        at = (column * cell_w + 3, row * cell_h + 15)
        cv2.putText(sheet, cell_tag(place), at, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(sheet, cell_tag(place), at, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for row in range(1, ROWS):
        cv2.line(sheet, (0, row * cell_h), (COLUMNS * cell_w, row * cell_h), (90, 90, 90), 1)
    for column in range(1, COLUMNS):
        cv2.line(sheet, (column * cell_w, 0), (column * cell_w, ROWS * cell_h), (60, 60, 60), 1)
    return sheet


def read_crop(path: Path) -> Frame:
    """A crop of the set; the run stops when it cannot be read."""
    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        msg = f"unreadable crop {path}"
        raise SystemExit(msg)
    return np.asarray(image, dtype=np.uint8)


def file_hash(path: Path) -> str:
    """SHA-256 of a crop's file; the run stops when there is none."""
    if not path.is_file():
        msg = f"unreadable crop {path}"
        raise SystemExit(msg)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_layout(old: Sequence[Mapping[str, Any]], new: Sequence[Mapping[str, Any]]) -> bool:
    """True when every cell of ``new`` shows the picture it shows in ``old``.

    Sheets from before the hashes were kept are compared by the crops' names.
    """
    return len(old) == len(new) and all(
        was["sheet"] == now["sheet"]
        and was["crops"] == now["crops"]
        and was.get("sha256", now["sha256"]) == now["sha256"]
        for was, now in zip(old, new, strict=True)
    )


def sheets(args: argparse.Namespace) -> int:
    """Lay the chosen crops out on contact sheets; see the module docstring."""
    root: Path = args.set
    chosen = choose(
        read_jsonl(root / "crops.jsonl"),
        per_photo=args.per_photo,
        min_width=args.min_width,
        min_aspect=args.min_aspect,
        min_confidence=args.min_confidence,
    )
    per_sheet = COLUMNS * ROWS
    index: list[dict[str, Any]] = []
    for page, start in enumerate(range(0, len(chosen), per_sheet)):
        names = chosen[start : start + per_sheet]
        hashes = [file_hash(root / "crops" / name) for name in names]
        index.append({"sheet": f"sheet-{page:03d}", "crops": names, "sha256": hashes})
    record = root / "sheets" / "sheets.json"
    if record.is_file() and not same_layout(json.loads(record.read_text()), index):
        if not args.replace:
            msg = (
                f"{record} lays the crops out differently, and letters already given to those "
                "sheets would land on other crops; --replace lays them out again, to be "
                "labelled again"
            )
            raise SystemExit(msg)
        # The record goes first: a run that stops half way must not leave it beside new pictures.
        record.unlink()
        for old in record.parent.glob("sheet-*.jpg"):
            old.unlink()
    record.parent.mkdir(exist_ok=True)
    for entry in index:
        images = [read_crop(root / "crops" / name) for name in entry["crops"]]
        cv2.imwrite(
            str(record.parent / f"{entry['sheet']}.jpg"),
            draw_sheet(images),
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
    record.write_text(json.dumps(index))
    print(f"{len(chosen)} crops on {len(index)} sheets in {root / 'sheets'}", file=sys.stderr)  # noqa: T201
    return 0


def cell_letters(sheet: str, rows: object, cells: int) -> str:
    """The letters of one sheet's filled cells, checked.

    Raises:
        ValueError: The rows are not five strings of twelve, a filled cell
            has no letter of :data:`LETTERS`, or an empty one has a letter.
    """
    if (
        not isinstance(rows, list)
        or len(rows) != ROWS
        or any(not isinstance(row, str) or len(row) != COLUMNS for row in rows)
    ):
        msg = f"{sheet}: expected {ROWS} strings of {COLUMNS} letters"
        raise ValueError(msg)
    letters = "".join(rows)
    wrong = sorted(set(letters[:cells]) - set(LETTERS))
    if wrong or set(letters[cells:]) - {EMPTY}:
        msg = f"{sheet}: letters must be one of {''.join(LETTERS)} ({EMPTY} for an empty cell)"
        raise ValueError(msg)
    return letters[:cells]


def gather_votes(
    index: Sequence[Mapping[str, Any]], files: Mapping[str, Mapping[str, object]]
) -> dict[str, list[str]]:
    """Every letter given to each crop, across the row files (``name -> sheet -> rows``).

    Raises:
        ValueError: A file names a sheet that does not exist, or its rows are malformed.
    """
    crops = {str(entry["sheet"]): [str(c) for c in entry["crops"]] for entry in index}
    votes: dict[str, list[str]] = defaultdict(list)
    for name, labelled in files.items():
        for sheet, rows in labelled.items():
            if sheet not in crops:
                msg = f"{name}: no sheet named {sheet}"
                raise ValueError(msg)
            letters = cell_letters(f"{name}: {sheet}", rows, len(crops[sheet]))
            for crop_name, letter in zip(crops[sheet], letters, strict=True):
                votes[crop_name].append(letter)
    return dict(votes)


def settle(votes: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """One letter per crop: the one every label agrees on, else ``X``."""
    return {name: letters[0] if len(set(letters)) == 1 else "X" for name, letters in votes.items()}


def agreement(votes: Mapping[str, Sequence[str]]) -> tuple[int, int, Counter[tuple[str, str]]]:
    """Of the crops labelled twice: how many, how many agree, and the pairs that differ."""
    twice = [tuple(sorted(letters)) for letters in votes.values() if len(letters) == 2]
    differ = Counter((a, b) for a, b in twice if a != b)
    return len(twice), len(twice) - sum(differ.values()), differ


def named_unusable(text: str) -> list[str]:
    """The crop names of an ``--unusable`` file: one to a line, ``#`` starts a note."""
    names = (line.split("#", maxsplit=1)[0].strip() for line in text.splitlines())
    return [name for name in names if name]


def hashes_shown(index: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Per crop, the hash of the picture its sheet showed; none for sheets that kept no hashes."""
    return {
        name: digest
        for entry in index
        if "sha256" in entry
        for name, digest in zip(entry["crops"], entry["sha256"], strict=True)
    }


def labels(args: argparse.Namespace) -> int:
    """Collect the letters of the labelled sheets into ``labels.jsonl``."""
    root: Path = args.set
    record = root / "sheets" / "sheets.json"
    if not record.is_file():
        msg = f"no {record}: run sheets first"
        raise SystemExit(msg)
    index = json.loads(record.read_text())
    try:
        votes = gather_votes(index, {str(p): json.loads(p.read_text()) for p in args.rows})
    except ValueError as error:
        raise SystemExit(str(error)) from error
    settled = settle(votes)
    for path in args.unusable:
        for name in named_unusable(path.read_text()):
            if name not in settled:
                msg = f"{path}: {name} is not a labelled crop"
                raise SystemExit(msg)
            settled[name] = "X"
    shown = hashes_shown(index)
    rows: list[dict[str, str]] = []
    for name in sorted(settled):
        row = {"crop": name, "label": settled[name]}
        if name in shown:
            if file_hash(root / "crops" / name) != shown[name]:
                msg = f"{name} is not the picture its sheet showed; lay the sheets out again"
                raise SystemExit(msg)
            row["sha256"] = shown[name]
        rows.append(row)
    write_jsonl(root / "labels.jsonl", rows)
    twice, same, differ = agreement(votes)
    counts = ", ".join(f"{letter} {n}" for letter, n in sorted(Counter(settled.values()).items()))
    print(f"wrote {len(settled)} labels to {root / 'labels.jsonl'}: {counts}", file=sys.stderr)  # noqa: T201
    if twice:
        pairs = ", ".join(f"{a}/{b} {n}" for (a, b), n in differ.most_common())
        print(  # noqa: T201
            f"labelled twice: {twice}, agreeing {same} ({same / twice:.1%}); differing: {pairs}",
            file=sys.stderr,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one step."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cutter = sub.add_parser("cut", help="cut the people out of a folder of photos")
    cutter.add_argument("--photos", type=Path, required=True, help="folder of .jpg and .png photos")
    cutter.add_argument("--set", type=Path, required=True, help="directory the set is written to")
    cutter.add_argument("--threads", type=int, default=0, help="detector threads; 0 is every core")
    sheeter = sub.add_parser("sheets", help="lay crops out on numbered sheets for labelling")
    sheeter.add_argument("--set", type=Path, required=True)
    sheeter.add_argument("--per-photo", type=int, default=4, help="largest people kept per photo")
    sheeter.add_argument("--min-width", type=int, default=80, help="narrower crops are left out")
    sheeter.add_argument("--min-aspect", type=float, default=1.2, help="least height over width")
    sheeter.add_argument("--min-confidence", type=float, default=0.6, help="detector confidence")
    sheeter.add_argument(
        "--replace",
        action="store_true",
        help="lay out again over sheets that differ; letters given to those no longer fit",
    )
    labeller = sub.add_parser("labels", help="collect the sheets' letters into labels.jsonl")
    labeller.add_argument("--set", type=Path, required=True)
    labeller.add_argument("rows", type=Path, nargs="+", help="JSON files of sheet name to rows")
    labeller.add_argument(
        "--unusable",
        type=Path,
        action="append",
        default=[],
        help="file of crop names, one to a line, that become X whatever the sheets say",
    )
    args = parser.parse_args(argv)
    return int({"cut": cut, "sheets": sheets, "labels": labels}[args.command](args))


if __name__ == "__main__":
    sys.exit(main())
