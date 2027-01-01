"""Expired local events are deleted, by hand and by the agent on its own."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from api.health import disk_low
from edge import retention
from edge.api_client import ApiClient, EventSpool, Uplink
from edge.retention import Purger, make_room, purge_expired, room_wanted

PAST = "2000-01-01T00:00:00+00:00"
FUTURE = "2999-01-01T00:00:00+00:00"


def _event(root: Path, name: str, expires_at: object) -> Path:
    directory = root / "front" / name
    directory.mkdir(parents=True)
    (directory / "event.json").write_text(json.dumps({"expires_at": expires_at}))
    return directory


def test_purge_removes_only_expired_events(tmp_path: Path) -> None:
    alpr, faces = tmp_path / "alpr", tmp_path / "faces"
    old = _event(alpr, "01a1a83b-512b-7635-a7f7-ff282a5c8a15", PAST)
    new = _event(faces, "01a1a83b-512b-7635-a7f7-ff282a5c8a16", FUTURE)
    naive = _event(faces, "01a1a83b-512b-7635-a7f7-ff282a5c8a17", "2000-01-01T00:00:00")
    unreadable = _event(alpr, "01a1a83b-512b-7635-a7f7-ff282a5c8a18", None)
    (unreadable / "event.json").write_text("{not json")
    no_expiry = alpr / "front" / "01a1a83b-512b-7635-a7f7-ff282a5c8a19"
    no_expiry.mkdir()
    (no_expiry / "event.json").write_text("{}")
    removed: list[Path] = []

    count = purge_expired(
        [alpr, faces, tmp_path / "police"], datetime.now(tz=UTC), on_removed=removed.append
    )

    assert count == 2
    assert not old.exists()
    assert not naive.exists()
    assert new.exists()
    assert unreadable.exists()
    assert no_expiry.exists()
    assert sorted(removed) == sorted([old, naive])


def test_purged_event_leaves_the_send_queue(tmp_path: Path) -> None:
    root = tmp_path / "alpr"
    old = _event(root, "01a1a83b-512b-7635-a7f7-ff282a5c8a15", PAST)
    new = _event(root, "01a1a83b-512b-7635-a7f7-ff282a5c8a16", FUTURE)
    spool = EventSpool(root)
    assert spool.scan() == 2

    purge_expired([root], on_removed=spool.forget)

    assert spool.pending() == 1
    assert spool.next() == new
    assert not old.exists()


def test_an_event_purged_while_it_is_sent_does_not_end_the_uplink(tmp_path: Path) -> None:
    root = tmp_path / "alpr"
    old = _event(root, "01a1a83b-512b-7635-a7f7-ff282a5c8a15", PAST)
    new = _event(root, "01a1a83b-512b-7635-a7f7-ff282a5c8a16", FUTURE)
    spool = EventSpool(root)
    spool.scan()

    class PurgedMidSend(ApiClient):
        """Accepts every event, and purges just before each send returns."""

        def __init__(self) -> None:  # pylint: disable=super-init-not-called
            pass

        def heartbeat(self, *_args: object, **_kwargs: object) -> dict[str, object]:
            return {}

        def send_event(self, directory: Path) -> str:
            purge_expired([root], on_removed=spool.forget)
            return directory.name

    uplink = Uplink(PurgedMidSend(), spool, {}, list)
    uplink.start()
    deadline = time.monotonic() + 5
    while uplink.stats().sent < 2 and uplink.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    alive = uplink.is_alive()
    uplink.stop(timeout=5)

    assert alive
    assert uplink.stats().sent == 2
    assert spool.pending() == 0
    assert not old.exists()
    assert (new / ".sent").exists()


def test_purger_runs_at_start_and_stops(tmp_path: Path) -> None:
    root = tmp_path / "faces"
    old = _event(root, "01a1a83b-512b-7635-a7f7-ff282a5c8a15", PAST)
    purger = Purger([root], interval_s=3600)
    purger.start()
    deadline = time.monotonic() + 5
    while old.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    purger.stop(timeout=5)

    assert not old.exists()
    assert not purger.is_alive()


GB = 2**30
EVENT_IDS = [f"01a1a83b-512b-7635-a7f7-ff282a5c8a{n:02x}" for n in range(16)]


def _sent(root: Path, name: str) -> Path:
    directory = _event(root, name, FUTURE)
    (directory / ".sent").write_text("")
    return directory


@pytest.fixture(name="disk")
def fake_disk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[float, float], None]:
    """Set a disk's size and free space in GB; each event deleted under tmp_path frees 1 GB."""

    def set_disk(total: float, free: float) -> None:
        before = len(list(tmp_path.glob("*/*/*/event.json")))

        def usage(_path: Path) -> object:
            freed = before - len(list(tmp_path.glob("*/*/*/event.json")))
            return SimpleNamespace(total=int(total * GB), free=int((free + freed) * GB))

        monkeypatch.setattr(retention.shutil, "disk_usage", usage)

    return set_disk


def test_a_low_disk_loses_its_oldest_sent_events_only(
    tmp_path: Path, disk: Callable[[float, float], None]
) -> None:
    # The front gate box on 2026-12-30: 3.6 GB free of 59, every event inside its retention.
    alpr, faces = tmp_path / "alpr", tmp_path / "faces"
    waiting = _event(alpr, EVENT_IDS[0], FUTURE)
    events = [_sent(faces if n % 2 else alpr, EVENT_IDS[n]) for n in range(1, 10)]
    disk(59, 3.6)
    removed: list[Path] = []

    assert purge_expired([alpr, faces]) == 0
    count = make_room([alpr, faces, tmp_path / "police"], on_removed=removed.append)

    assert count == 6  # 3.6 GB to the 8.85 GB wanted, at 1 GB each
    assert removed == events[:6]
    assert not any(e.exists() for e in events[:6])
    assert all(e.exists() for e in events[6:])
    assert waiting.exists()


def test_a_disk_with_room_keeps_its_events(
    tmp_path: Path, disk: Callable[[float, float], None]
) -> None:
    event = _sent(tmp_path / "alpr", EVENT_IDS[0])
    disk(59, 8)  # under the 8.85 GB wanted, not yet under the mark that starts a pass
    assert make_room([tmp_path / "alpr"]) == 0
    assert event.exists()


def test_unsent_events_are_kept_on_a_full_disk(
    tmp_path: Path, disk: Callable[[float, float], None], caplog: pytest.LogCaptureFixture
) -> None:
    waiting = _event(tmp_path / "alpr", EVENT_IDS[0], FUTURE)
    disk(59, 0.1)
    assert make_room([tmp_path / "alpr"]) == 0
    assert waiting.exists()
    assert "no sent events are left to delete" in caplog.text


@pytest.mark.parametrize("total_gb", [15, 30, 59, 200, 1000])
def test_room_is_made_before_the_api_calls_the_disk_low(total_gb: int) -> None:
    starts_at = room_wanted(total_gb * GB) * retention.ROOM_START / GB
    assert not disk_low(starts_at, total_gb)


def test_purger_makes_room_between_purges(
    tmp_path: Path, disk: Callable[[float, float], None]
) -> None:
    root = tmp_path / "faces"
    event = _sent(root, EVENT_IDS[0])
    disk(59, 50)
    purger = Purger([root], interval_s=3600, room_interval_s=0.01)
    purger.start()
    time.sleep(0.05)
    kept = event.exists()
    disk(59, 3.6)
    deadline = time.monotonic() + 5
    while event.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    purger.stop(timeout=5)

    assert kept
    assert not event.exists()
    assert not purger.is_alive()
