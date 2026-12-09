"""Tests for migration 0024: EarthCam columns, and police kept on for existing UI cameras."""

# pylint: disable=redefined-outer-name
from __future__ import annotations

from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text


@pytest.fixture
def alembic_cfg(database_url: str) -> Iterator[Config]:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.downgrade(cfg, "base")
    yield cfg
    command.downgrade(cfg, "base")


def test_existing_ui_cameras_keep_police_detection(alembic_cfg: Config, database_url: str) -> None:
    command.upgrade(alembic_cfg, "0023")
    engine = create_engine(database_url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO camera (id, source, analytics_police) VALUES "
                    "('onboarded', 'ui', false), ('from-file', 'edge', false)"
                )
            )
        command.upgrade(alembic_cfg, "0024")
        with engine.connect() as conn:
            rows = dict(
                conn.execute(text("SELECT id, analytics_police FROM camera ORDER BY id")).all()
            )
            page, cam = conn.execute(
                text("SELECT page, cam FROM camera WHERE id = 'onboarded'")
            ).one()
        # The edge ran police detection on UI cameras by its own default; the row now says so.
        assert rows == {"from-file": False, "onboarded": True}
        assert (page, cam) == ("", "")
        command.downgrade(alembic_cfg, "0023")
    finally:
        engine.dispose()
