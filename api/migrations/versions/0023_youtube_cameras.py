"""YouTube live cameras: the video ID and rendition limit the onboarding form stores.

A YouTube camera onboarded in the UI is known by its public video ID (the
``v=`` part of the watch URL) and the tallest rendition the edge may read.

Revision ID: 0023
Revises: 0022
Create Date: 2026-12-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0023"
down_revision = "0022"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``camera.video_id`` and ``camera.max_height``."""
    op.add_column("camera", sa.Column("video_id", sa.String(16), nullable=False, server_default=""))
    op.add_column(
        "camera", sa.Column("max_height", sa.Integer, nullable=False, server_default="1080")
    )


def downgrade() -> None:
    """Drop the columns; a YouTube camera's row stays but can no longer be run."""
    op.drop_column("camera", "max_height")
    op.drop_column("camera", "video_id")
