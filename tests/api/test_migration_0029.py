"""Tests for migration 0029: a place, marked as the default, for every camera that had none."""

# pylint: disable=redefined-outer-name
from __future__ import annotations

from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from api.settings import Settings


@pytest.fixture
def alembic_cfg(database_url: str) -> Iterator[Config]:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.downgrade(cfg, "base")
    yield cfg
    command.downgrade(cfg, "base")


def test_cameras_without_a_place_are_put_at_the_centre_of_new_orleans(
    alembic_cfg: Config, database_url: str
) -> None:
    command.upgrade(alembic_cfg, "0028")
    engine = create_engine(database_url)
    cameras = {
        "nowhere": ("", None, None, None),
        "described": ("Royal at Dumaine", None, None, None),
        "half": ("", 29.96, None, None),
        "placed": ("Camp at Eleonore", 29.91, -90.11, None),
        "deleted": ("", None, None, "2026-12-01T00:00:00+00:00"),
    }
    with engine.begin() as conn:
        for camera, (location, lat, lon, deleted_at) in cameras.items():
            conn.execute(
                text(
                    "INSERT INTO camera (id, location, lat, lon, deleted_at)"
                    " VALUES (:id, :location, :lat, :lon, :deleted_at)"
                ),
                {
                    "id": camera,
                    "location": location,
                    "lat": lat,
                    "lon": lon,
                    "deleted_at": deleted_at,
                },
            )

    command.upgrade(alembic_cfg, "0029")
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT id, location, lat, lon, address, owner_id FROM camera"))
        after = {row.id: (row.location, row.lat, row.lon) for row in rows}
        marked = {
            row.id for row in conn.execute(text("SELECT id FROM camera WHERE place_is_default"))
        }
        assert conn.execute(text("SELECT count(*) FROM camera WHERE address <> ''")).scalar() == 0
    centre = Settings.map_center
    assert centre == (29.9511, -90.0715)  # the migration's own copy of the default
    assert after == {
        "nowhere": ("New Orleans, LA", *centre),
        "described": ("Royal at Dumaine", *centre),
        "half": ("New Orleans, LA", *centre),
        "placed": ("Camp at Eleonore", 29.91, -90.11),
        "deleted": ("", None, None),
    }
    # Each default place is marked as one, so a visitor's map leaves it off.
    assert marked == {"nowhere", "described", "half"}
    engine.dispose()
