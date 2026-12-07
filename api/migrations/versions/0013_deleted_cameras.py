"""Deleted cameras: ids the edge may not register again.

Revision ID: 0013
Revises: 0012
Create Date: 2026-11-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the list of deleted camera ids."""
    op.create_table(
        "deleted_camera",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column(
            "deleted_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )


def downgrade() -> None:
    """Drop the list; a deleted camera's edge can register it again."""
    op.drop_table("deleted_camera")
