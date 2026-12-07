"""Tests for the on-disk store of parked cars."""

from __future__ import annotations

from pathlib import Path

from edge.parking_store import ParkedCarStore
from vision.parking import ParkedCar


def test_saved_cars_are_loaded_back_oldest_first(tmp_path: Path) -> None:
    store = ParkedCarStore(tmp_path / "alpr" / "front" / "parked.db")
    assert not store.load()
    later = ParkedCar("ABC123", (0.7, 0.3), 200.0, 260.0)
    earlier = ParkedCar("37499", (0.2, 0.6), 100.0, 900.0)
    store.save([later, earlier])
    assert ParkedCarStore(store.path).load() == [earlier, later]


def test_save_replaces_what_was_saved(tmp_path: Path) -> None:
    store = ParkedCarStore(tmp_path / "parked.db")
    store.save([ParkedCar("37499", (0.2, 0.6), 100.0, 900.0)])
    store.save([])
    assert not store.load()
