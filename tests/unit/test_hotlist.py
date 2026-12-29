"""Tests for hot list loading and matching."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pytest

from edge.hotlist import Hotlist, HotlistMatcher, HotlistWatcher, load_hotlists
from vision.alpr import normalize_plate


def test_matcher_exact_on_normalized_form() -> None:
    matcher = HotlistMatcher([Hotlist("stolen", ["995 GXB", "abc-1234"], "test list")])
    hits = matcher.match("995GX8")
    assert len(hits) == 1
    assert hits[0].hotlist == "stolen"
    assert hits[0].plate == "995 GXB"
    assert hits[0].note == "test list"
    assert matcher.match("A8C1234")[0].plate == "abc-1234"
    assert matcher.match("ZZZ9999") == []


def test_matcher_tolerates_one_character_when_asked() -> None:
    strict = HotlistMatcher([Hotlist("w", ["ABC1234"])], max_distance=0)
    loose = HotlistMatcher([Hotlist("w", ["ABC1234"])], max_distance=1)
    assert strict.match("A8C1239") == []
    assert len(loose.match("A8C1239")) == 1
    assert loose.match("A8C12") == []  # length differs


def test_watcher_reloads_when_file_changes(tmp_path: Path) -> None:
    path = tmp_path / "hotlist.yaml"
    path.write_text("lists:\n  - name: a\n    plates: [AAA111]\n")
    watcher = HotlistWatcher(path)
    assert watcher.matcher().match("AAA111")
    assert not watcher.matcher().match(normalize_plate("BBB222"))
    time.sleep(0.01)
    path.write_text("lists:\n  - name: b\n    plates: [BBB222]\n    note: new\n")
    os.utime(path, (time.time() + 2, time.time() + 2))
    assert watcher.matcher().match(normalize_plate("BBB222"))[0].note == "new"
    assert not watcher.matcher().match("AAA111")


def test_watcher_tolerates_missing_or_bad_file(tmp_path: Path) -> None:
    watcher = HotlistWatcher(tmp_path / "nope.yaml")
    assert watcher.matcher().match("AAA111") == []
    bad = tmp_path / "bad.yaml"
    bad.write_text("lists: [this is not a list entry]\n")
    assert HotlistWatcher(bad).matcher().match("AAA111") == []


def test_watcher_loads_missing_file_once(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "hotlist.yaml"
    with caplog.at_level(logging.INFO, logger="edge.hotlist"):
        watcher = HotlistWatcher(path)
        for _ in range(5):
            watcher.matcher()
    # Only this module's lines: another thread may log one of its own meanwhile.
    logged = [r.getMessage() for r in caplog.records if r.name == "edge.hotlist"]
    assert logged == ["hot lists loaded"]
    path.write_text("lists:\n  - name: a\n    plates: [AAA111]\n")
    assert watcher.matcher().match("AAA111")


def test_ignore_list_matches_with_same_tolerance() -> None:
    matcher = HotlistMatcher([], max_distance=0, ignore=["ONE WAY", "abc-1234"])
    assert matcher.ignored(normalize_plate("ONEWAY")) == "ONE WAY"
    assert matcher.ignored("A8C1234") == "abc-1234"
    assert matcher.ignored("A8C1239") is None
    assert matcher.ignored_count == 2
    loose = HotlistMatcher([], max_distance=1, ignore=["ABC1234"])
    assert loose.ignored("A8C1239") == "ABC1234"


def test_file_ignore_section(tmp_path: Path) -> None:
    path = tmp_path / "hotlist.yaml"
    path.write_text(
        "lists:\n  - name: a\n    plates: [AAA111]\nignore:\n  - ONEWAY\n  - 'LA 555'\n"
    )
    loaded = load_hotlists(path)
    assert [h.name for h in loaded.lists] == ["a"]
    assert list(loaded.ignore) == ["ONEWAY", "LA 555"]
    watcher = HotlistWatcher(path)
    assert watcher.matcher().ignored("LA555") == "LA 555"
    assert watcher.matcher().match("AAA111")
    path.write_text("ignore: not-a-list\n")
    assert not list(load_hotlists(path).ignore)


def test_remote_rules_merge_with_the_file(tmp_path: Path) -> None:
    path = tmp_path / "hotlist.yaml"
    path.write_text("lists:\n  - name: local\n    plates: [AAA111]\nignore:\n  - ONEWAY\n")
    watcher = HotlistWatcher(path)
    watcher.set_remote(
        {
            "hotlists": [{"name": "stolen", "plates": ["ABC 1234"], "note": "case"}],
            "ignore": ["995GXB"],
        }
    )
    matcher = watcher.matcher()
    assert matcher.match("AAA111")[0].hotlist == "local"
    assert matcher.match("A8C1234")[0].hotlist == "stolen"
    assert matcher.match("A8C1234")[0].note == "case"
    assert matcher.ignored(normalize_plate("ONEWAY")) == "ONEWAY"
    assert matcher.ignored("995GX8") == "995GXB"
    # Removing the remote rules keeps the file's entries.
    watcher.set_remote({"hotlists": [], "ignore": []})
    assert watcher.matcher().ignored("995GX8") is None
    assert watcher.matcher().match("AAA111")
    # Garbage from the API is ignored, not fatal.
    watcher.set_remote({"hotlists": "nope", "ignore": 5})  # type: ignore[dict-item]
    assert watcher.matcher().match("AAA111")
