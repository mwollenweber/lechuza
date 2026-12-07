"""Google Nest cameras: the SDM device ID.

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-06
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the device ID column."""
    op.add_column(
        "camera", sa.Column("device_id", sa.String(256), nullable=False, server_default="")
    )


def downgrade() -> None:
    """Drop the device ID column."""
    op.drop_column("camera", "device_id")
