"""Face quality filter: a sharpness limit of its own for Nest cameras.

Revision ID: 0016
Revises: 0015
Create Date: 2026-11-16
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the Nest limit, 60; the worker rescreens Nest faces already excluded as blurred."""
    op.add_column(
        "face_filter",
        sa.Column("nest_min_sharpness", sa.Float(), nullable=False, server_default="60"),
    )


def downgrade() -> None:
    """Drop the Nest limit; Nest faces fall back to the general one."""
    op.drop_column("face_filter", "nest_min_sharpness")
