"""Tests for scripts/person_set.py: cutting people out of photos, contact sheets, labels."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import person_set
from vision.image import Frame
from vision.objects import ObjectDetector, RawObject


class _Backend:
    """Finds the same objects in every photo."""

    def __init__(self, objects: list[RawObject]) -> None:
        self.objects = objects

    def predict(self, frame: Frame) -> list[RawObject]:
        assert frame.size
        return self.objects


def _photo(path: Path, width: int = 400, height: int = 300) -> None:
    image = np.zeros((height, width, 3), np.uint8)
    image[:, : width // 2] = (0, 0, 255)
    cv2.imwrite(str(path), image)


def _row(crop: str, photo: str, width: int, height: int, confidence: float = 0.9) -> dict:
    return {
        "crop": crop,
        "photo": photo,
        "box": [0, 0, width, height],
        "frame": [1000, 1000],
        "confidence": confidence,
    }


def test_cut_photos_keeps_people_large_enough_and_names_them_by_detection(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    _photo(photos / "b.jpg")
    _photo(photos / "a.png")
    (photos / "broken.jpg").write_bytes(b"not a picture")
    (photos / "notes.txt").write_text("ignored")
    detector = ObjectDetector(
        _Backend(
            [
                RawObject("car", 0.9, 0, 0, 300, 200),
                RawObject("person", 0.9, 10, 20, 110, 220),
                RawObject("person", 0.9, 200, 20, 240, 220),  # 40 px wide: too narrow
                RawObject("person", 0.3, 10, 20, 110, 220),  # the detector is not sure
            ]
        )
    )
    found = person_set.photos_in(photos)
    assert [p.name for p in found] == ["a.png", "b.jpg", "broken.jpg"]

    rows = person_set.cut_photos(found, tmp_path / "set", detector, min_px=64)

    assert [row["crop"] for row in rows] == ["a_01.jpg", "b_01.jpg"]
    assert rows[0] == {
        "crop": "a_01.jpg",
        "photo": "a",
        "box": [10, 20, 110, 220],
        "frame": [400, 300],
        "confidence": 0.9,
    }
    crop = cv2.imread(str(tmp_path / "set" / "crops" / "a_01.jpg"))
    assert crop.shape == (200, 100, 3)


def test_two_photos_that_would_write_the_same_crops_are_refused(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    _photo(photos / "a.jpg")
    _photo(photos / "A.png")
    detector = ObjectDetector(_Backend([RawObject("person", 0.9, 10, 20, 110, 220)]))
    with pytest.raises(ValueError, match="would write the same crops"):
        person_set.cut_photos(person_set.photos_in(photos), tmp_path / "set", detector, min_px=64)
    assert not (tmp_path / "set").exists()


def test_load_photo_shrinks_a_photo_larger_than_the_main_stream(tmp_path: Path) -> None:
    _photo(tmp_path / "big.jpg", width=5120, height=1280)
    _photo(tmp_path / "small.jpg")
    big = person_set.load_photo(tmp_path / "big.jpg")
    small = person_set.load_photo(tmp_path / "small.jpg")
    assert big is not None
    assert small is not None
    assert big.shape[:2] == (640, 2560)
    assert small.shape[:2] == (300, 400)
    assert person_set.load_photo(tmp_path / "missing.jpg") is None


def test_choose_keeps_the_largest_usable_people_of_each_photo_together() -> None:
    rows = [
        _row("a_00.jpg", "a", 100, 200),
        _row("a_01.jpg", "a", 200, 400),
        _row("a_02.jpg", "a", 150, 300),
        _row("a_03.jpg", "a", 300, 310),  # wider than a person: a fragment
        _row("b_00.jpg", "b", 70, 300),  # too narrow to judge
        _row("b_01.jpg", "b", 100, 300, confidence=0.5),  # the detector was not sure
        _row("c_00.jpg", "c", 100, 300),
    ]
    pick = {"per_photo": 2, "min_width": 80, "min_aspect": 1.2, "min_confidence": 0.6}

    chosen = person_set.choose(rows, **pick)

    assert sorted(chosen) == ["a_01.jpg", "a_02.jpg", "c_00.jpg"]
    assert abs(chosen.index("a_01.jpg") - chosen.index("a_02.jpg")) == 1  # one photo, side by side
    assert chosen.index("a_01.jpg") < chosen.index("a_02.jpg")  # the largest first
    assert person_set.choose(list(reversed(rows)), **pick) == chosen  # the order is fixed


def test_cells_are_tagged_by_row_and_column() -> None:
    assert [person_set.cell_tag(place) for place in (0, 11, 12, 59)] == ["1a", "1l", "2a", "5l"]


def test_sheets_lay_the_crops_out_and_record_where_each_one_is(tmp_path: Path) -> None:
    root = tmp_path / "set"
    (root / "crops").mkdir(parents=True)
    rows = []
    for number in range(61):
        name = f"p{number:02d}_00.jpg"
        cv2.imwrite(str(root / "crops" / name), np.full((300, 120, 3), number, np.uint8))
        rows.append(_row(name, f"p{number:02d}", 120, 300))
    person_set.write_jsonl(root / "crops.jsonl", rows)

    assert person_set.main(["sheets", "--set", str(root)]) == 0

    index = json.loads((root / "sheets" / "sheets.json").read_text())
    assert [entry["sheet"] for entry in index] == ["sheet-000", "sheet-001"]
    assert [len(entry["crops"]) for entry in index] == [60, 1]
    assert sorted(name for entry in index for name in entry["crops"]) == [r["crop"] for r in rows]
    sheet = cv2.imread(str(root / "sheets" / "sheet-000.jpg"))
    assert sheet.shape == (5 * 256, 12 * 133, 3)


def test_sheets_that_would_come_out_differently_are_not_laid_over_the_old_ones(
    tmp_path: Path,
) -> None:
    root = tmp_path / "set"
    (root / "crops").mkdir(parents=True)
    rows = []
    for name in ("a", "b", "c"):
        cv2.imwrite(str(root / "crops" / f"{name}_00.jpg"), np.full((300, 120, 3), 9, np.uint8))
        rows.append(_row(f"{name}_00.jpg", name, 120, 300))
    person_set.write_jsonl(root / "crops.jsonl", rows[:2])
    lay_out = ["sheets", "--set", str(root)]
    assert person_set.main(lay_out) == 0
    record = root / "sheets" / "sheets.json"
    before = record.read_text()
    assert person_set.main(lay_out) == 0  # the same crops in the same cells
    assert record.read_text() == before

    person_set.write_jsonl(root / "crops.jsonl", rows)
    with pytest.raises(SystemExit, match="would land on other crops"):
        person_set.main(lay_out)
    assert record.read_text() == before

    assert person_set.main([*lay_out, "--replace"]) == 0
    assert len(json.loads(record.read_text())[0]["crops"]) == 3


def _shaded_set(root: Path, count: int) -> list[dict]:
    """A set of ``count`` crops, one to a photo, no two alike."""
    (root / "crops").mkdir(parents=True)
    rows = []
    for number in range(count):
        name = f"p{number:02d}_00.jpg"
        cv2.imwrite(str(root / "crops" / name), np.full((300, 120, 3), 3 * number, np.uint8))
        rows.append(_row(name, f"p{number:02d}", 120, 300))
    person_set.write_jsonl(root / "crops.jsonl", rows)
    return rows


def test_replacing_sheets_leaves_nothing_of_the_old_ones(tmp_path: Path) -> None:
    rows = _shaded_set(tmp_path, 61)
    lay_out = ["sheets", "--set", str(tmp_path)]
    assert person_set.main(lay_out) == 0
    folder = tmp_path / "sheets"
    assert (folder / "sheet-001.jpg").is_file()

    person_set.write_jsonl(tmp_path / "crops.jsonl", rows[:5])
    assert person_set.main([*lay_out, "--replace"]) == 0
    assert sorted(p.name for p in folder.iterdir()) == ["sheet-000.jpg", "sheets.json"]


def test_a_replacement_that_stops_half_way_leaves_no_record_to_label_by(tmp_path: Path) -> None:
    _shaded_set(tmp_path, 61)
    lay_out = ["sheets", "--set", str(tmp_path)]
    assert person_set.main(lay_out) == 0
    record = tmp_path / "sheets" / "sheets.json"
    last = json.loads(record.read_text())[1]["crops"][0]
    (tmp_path / "crops" / last).write_bytes(b"not a picture")  # on the second sheet

    with pytest.raises(SystemExit, match="unreadable crop"):
        person_set.main([*lay_out, "--replace"])
    assert not record.exists()
    letters = tmp_path / "rows.json"
    letters.write_text(json.dumps({"sheet-000": ["C" * 12] * 5}))
    with pytest.raises(SystemExit, match="run sheets first"):
        person_set.main(["labels", "--set", str(tmp_path), str(letters)])


def test_letters_do_not_pass_to_another_picture_of_the_same_name(tmp_path: Path) -> None:
    _shaded_set(tmp_path, 2)
    lay_out = ["sheets", "--set", str(tmp_path)]
    assert person_set.main(lay_out) == 0
    letters = tmp_path / "rows.json"
    letters.write_text(json.dumps({"sheet-000": ["TC" + "." * 10, *["." * 12] * 4]}))
    collect = ["labels", "--set", str(tmp_path), str(letters)]
    assert person_set.main(collect) == 0
    before = (tmp_path / "labels.jsonl").read_text()
    for row in person_set.read_jsonl(tmp_path / "labels.jsonl"):
        assert row["sha256"] == person_set.file_hash(tmp_path / "crops" / row["crop"])

    cv2.imwrite(str(tmp_path / "crops" / "p00_00.jpg"), np.full((300, 120, 3), 200, np.uint8))
    with pytest.raises(SystemExit, match=r"p00_00\.jpg is not the picture its sheet showed"):
        person_set.main(collect)
    assert (tmp_path / "labels.jsonl").read_text() == before
    with pytest.raises(SystemExit, match="would land on other crops"):
        person_set.main(lay_out)


def test_sheets_from_before_the_hashes_are_compared_by_name(tmp_path: Path) -> None:
    _shaded_set(tmp_path, 2)
    lay_out = ["sheets", "--set", str(tmp_path)]
    assert person_set.main(lay_out) == 0
    record = tmp_path / "sheets" / "sheets.json"
    index = json.loads(record.read_text())
    record.write_text(json.dumps([{"sheet": e["sheet"], "crops": e["crops"]} for e in index]))
    assert person_set.main(lay_out) == 0
    assert json.loads(record.read_text()) == index


def test_an_unreadable_crop_stops_the_sheets_by_name(tmp_path: Path) -> None:
    (tmp_path / "crops").mkdir()
    (tmp_path / "crops" / "a_00.jpg").write_bytes(b"not a picture")
    person_set.write_jsonl(tmp_path / "crops.jsonl", [_row("a_00.jpg", "a", 120, 300)])
    with pytest.raises(SystemExit, match=r"unreadable crop .*a_00\.jpg"):
        person_set.main(["sheets", "--set", str(tmp_path)])
    assert not (tmp_path / "sheets" / "sheets.json").exists()


def test_labels_are_collected_and_a_disagreement_becomes_unusable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "set"
    (root / "sheets").mkdir(parents=True)
    crops = [f"p_{n:02d}.jpg" for n in range(60)]
    last = ["q_00.jpg", "q_01.jpg"]
    (root / "sheets" / "sheets.json").write_text(
        json.dumps([{"sheet": "sheet-000", "crops": crops}, {"sheet": "sheet-001", "crops": last}])
    )
    first = tmp_path / "first.json"
    first.write_text(
        json.dumps(
            {
                "sheet-000": ["TUJCX" + "C" * 7, *["C" * 12] * 4],
                "sheet-001": ["TC" + "." * 10, *["." * 12] * 4],
            }
        )
    )
    second = tmp_path / "second.json"
    second.write_text(json.dumps({"sheet-000": ["TTJCX" + "C" * 7, *["C" * 12] * 4]}))

    assert person_set.main(["labels", "--set", str(root), str(first), str(second)]) == 0

    labels = {row["crop"]: row["label"] for row in person_set.read_jsonl(root / "labels.jsonl")}
    assert len(labels) == 62
    assert [labels[name] for name in crops[:5]] == ["T", "X", "J", "C", "X"]  # U against T: X
    assert [labels[name] for name in last] == ["T", "C"]
    report = capsys.readouterr().err
    assert "labelled twice: 60, agreeing 59 (98.3%)" in report
    assert "T/U 1" in report


def test_crops_named_unusable_become_x_whatever_the_sheets_say(tmp_path: Path) -> None:
    root = tmp_path / "set"
    (root / "sheets").mkdir(parents=True)
    crops = ["p_00.jpg", "p_01.jpg", "p_02.jpg"]
    (root / "sheets" / "sheets.json").write_text(
        json.dumps([{"sheet": "sheet-000", "crops": crops}])
    )
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps({"sheet-000": ["JCT" + "." * 9, *["." * 12] * 4]}))
    audit = tmp_path / "audit.txt"
    audit.write_text("# a cycling jersey, not plain clothes\np_00.jpg\n\np_02.jpg  # two people\n")

    assert person_set.main(["labels", "--set", str(root), str(rows), "--unusable", str(audit)]) == 0

    labels = {row["crop"]: row["label"] for row in person_set.read_jsonl(root / "labels.jsonl")}
    assert labels == {"p_00.jpg": "X", "p_01.jpg": "C", "p_02.jpg": "X"}
    audit.write_text("p_09.jpg\n")
    with pytest.raises(SystemExit, match=r"p_09\.jpg is not a labelled crop"):
        person_set.main(["labels", "--set", str(root), str(rows), "--unusable", str(audit)])


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (["C" * 12] * 4, "expected 5 strings of 12"),
        (["C" * 11, *["C" * 12] * 4], "expected 5 strings of 12"),
        (["CCQ" + "." * 9, *["." * 12] * 4], "letters must be one of"),
        (
            ["CC.C" + "." * 8, *["." * 12] * 4],
            "letters must be one of",
        ),  # a letter on an empty cell
        (["C." + "." * 10, *["." * 12] * 4], "letters must be one of"),  # a filled cell left empty
    ],
)
def test_malformed_rows_are_refused(rows: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        person_set.cell_letters("sheet-000", rows, cells=2)


def test_labels_for_a_sheet_that_does_not_exist_stop_the_run(tmp_path: Path) -> None:
    root = tmp_path / "set"
    (root / "sheets").mkdir(parents=True)
    (root / "sheets" / "sheets.json").write_text(json.dumps([{"sheet": "sheet-000", "crops": []}]))
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps({"sheet-007": ["." * 12] * 5}))
    with pytest.raises(SystemExit, match="no sheet named sheet-007"):
        person_set.main(["labels", "--set", str(root), str(rows)])
    assert not (root / "labels.jsonl").exists()
