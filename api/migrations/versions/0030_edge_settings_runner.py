"""The edge workers' settings, and which worker runs a camera any worker may run.

Revision ID: 0030
Revises: 0029

An edge worker no longer reads a config file. ``edge_settings`` holds the one
settings document every worker is sent, and ``camera.runner_id`` the worker a
camera with no ``agent_id`` is given to for now (``api.queries.cameras_for``).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0030"
down_revision = "0029"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``edge_settings`` and ``camera.runner_id``."""
    op.create_table(
        "edge_settings",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("settings", sa.JSON, nullable=False, server_default="{}"),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.add_column("camera", sa.Column("runner_id", sa.String(64), nullable=True))
    op.create_foreign_key(
        "camera_runner_id_fkey", "camera", "agent", ["runner_id"], ["id"], ondelete="SET NULL"
    )


def downgrade() -> None:
    """Drop both; the settings document is lost."""
    op.drop_constraint("camera_runner_id_fkey", "camera", type_="foreignkey")
    op.drop_column("camera", "runner_id")
    op.drop_table("edge_settings")
