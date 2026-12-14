"""Tests for migration 0028: ``vehicle`` or ``human`` on stored police sightings."""

# pylint: disable=redefined-outer-name
from __future__ import annotations

from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, create_engine, text


@pytest.fixture
def alembic_cfg(database_url: str) -> Iterator[Config]:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.downgrade(cfg, "base")
    yield cfg
    command.downgrade(cfg, "base")


def _sighting(conn: Connection, event_id: str, kind: str, subject: str, tags: list[str]) -> None:
    conn.execute(
        text(
            "INSERT INTO event (id, camera_id, kind, track_id, started_at, ended_at, stream,"
            " frame_seq, hits, model_versions, thresholds, expires_at) VALUES"
            " (:id, 'cam', :kind, 0, now(), now(), '', 0, 0, '{}', '{}', now())"
        ),
        {"id": event_id, "kind": kind},
    )
    conn.execute(
        text(
            "INSERT INTO police_match (event_id, score, reason, markings, reads, lights,"
            " vehicle, subject, tag_added) VALUES"
            " (:id, 0.9, 'markings', '[]', '[]', '{}', '{}', :subject, false)"
        ),
        {"id": event_id, "subject": subject},
    )
    for name in tags:
        conn.execute(
            text("INSERT INTO tag (name, event_id, auto) VALUES (:name, :id, true)"),
            {"name": name, "id": event_id},
        )


def test_police_sightings_are_tagged_vehicle_or_human(
    alembic_cfg: Config, database_url: str
) -> None:
    command.upgrade(alembic_cfg, "0027")
    engine = create_engine(database_url)
    ids = {
        "car": "00000000-0000-7000-8000-000000000001",
        "officer": "00000000-0000-7000-8000-000000000002",
        "confirmed_face": "00000000-0000-7000-8000-000000000003",
        "unconfirmed_face": "00000000-0000-7000-8000-000000000004",
        "tagged_by_hand": "00000000-0000-7000-8000-000000000005",
    }

    def tags() -> dict[str, set[str]]:
        with engine.connect() as conn:
            rows = conn.execute(text("SELECT event_id::text, name FROM tag")).all()
        found: dict[str, set[str]] = {name: set() for name in ids}
        by_id = {v: k for k, v in ids.items()}
        for event_id, name in rows:
            found[by_id[event_id]].add(name)
        return found

    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO camera (id, source) VALUES ('cam', 'ui')"))
            _sighting(conn, ids["car"], "vehicle", "vehicle", ["police", "nopd"])
            _sighting(conn, ids["officer"], "officer", "person", ["police"])
            _sighting(conn, ids["confirmed_face"], "person", "face", ["police"])
            # A face no admin confirmed carries no police tag, and so gets no subject tag.
            _sighting(conn, ids["unconfirmed_face"], "person", "face", [])
            _sighting(conn, ids["tagged_by_hand"], "vehicle", "vehicle", ["police"])
            conn.execute(
                text("INSERT INTO tag (name, event_id, auto) VALUES ('vehicle', :id, false)"),
                {"id": ids["tagged_by_hand"]},
            )
        command.upgrade(alembic_cfg, "0028")
        assert tags() == {
            "car": {"police", "nopd", "vehicle"},
            "officer": {"police", "human"},
            "confirmed_face": {"police", "human"},
            "unconfirmed_face": set(),
            "tagged_by_hand": {"police", "vehicle"},
        }
        with engine.connect() as conn:
            hand = conn.execute(
                text("SELECT count(*) FROM tag WHERE event_id = :id AND name = 'vehicle'"),
                {"id": ids["tagged_by_hand"]},
            ).scalar_one()
        assert hand == 1
        command.downgrade(alembic_cfg, "0027")
        # The tags the migration added come off; an admin's stays.
        assert tags() == {
            "car": {"police", "nopd"},
            "officer": {"police"},
            "confirmed_face": {"police"},
            "unconfirmed_face": set(),
            "tagged_by_hand": {"police", "vehicle"},
        }
    finally:
        engine.dispose()
