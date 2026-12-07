"""Camera registry: onboarding fields, enabled flag, source of truth.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-05
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the columns the onboarding page writes and the edge reads."""
    op.add_column(
        "camera", sa.Column("enabled", sa.Boolean, nullable=False, server_default=sa.true())
    )
    op.add_column(
        "camera", sa.Column("source", sa.String(8), nullable=False, server_default="edge")
    )
    op.add_column("camera", sa.Column("host", sa.String(128), nullable=False, server_default=""))
    op.add_column(
        "camera", sa.Column("rtsp_port", sa.Integer, nullable=False, server_default="554")
    )
    op.add_column("camera", sa.Column("http_port", sa.Integer, nullable=False, server_default="80"))
    op.add_column("camera", sa.Column("channel", sa.Integer, nullable=False, server_default="1"))
    op.add_column(
        "camera",
        sa.Column("credentials_env", sa.String(64), nullable=False, server_default="DAHUA"),
    )
    op.add_column(
        "camera", sa.Column("sub_url_env", sa.String(64), nullable=False, server_default="")
    )
    op.add_column(
        "camera", sa.Column("main_url_env", sa.String(64), nullable=False, server_default="")
    )
    op.add_column(
        "camera", sa.Column("main_stream", sa.String(16), nullable=False, server_default="always")
    )
    op.add_column("camera", sa.Column("settings", sa.JSON, nullable=False, server_default="{}"))


def downgrade() -> None:
    """Drop the registry columns."""
    for column in (
        "settings",
        "main_stream",
        "main_url_env",
        "sub_url_env",
        "credentials_env",
        "channel",
        "http_port",
        "rtsp_port",
        "host",
        "source",
        "enabled",
    ):
        op.drop_column("camera", column)
