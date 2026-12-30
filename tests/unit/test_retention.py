"""Expired local events are deleted, by hand and by the agent on its own."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

from edge.api_client import ApiClient, EventSpool, Uplink
from edge.retention import Purger, purge_expired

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
