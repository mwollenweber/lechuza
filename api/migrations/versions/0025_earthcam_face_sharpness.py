"""Face quality filter: a sharpness limit of its own for EarthCam cameras.

Revision ID: 0025
Revises: 0024
Create Date: 2026-12-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0025"
down_revision = "0024"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the EarthCam limit, 40; the worker rescreens EarthCam faces excluded as blurred."""
    op.add_column(
        "face_filter",
        sa.Column("earthcam_min_sharpness", sa.Float(), nullable=False, server_default="40"),
    )


def downgrade() -> None:
    """Drop the EarthCam limit; EarthCam faces fall back to the general one."""
    op.drop_column("face_filter", "earthcam_min_sharpness")
