"""Cameras: when a camera was deleted; its row stays for its sightings.

Revision ID: 0015
Revises: 0014
Create Date: 2026-11-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the deletion time; no camera on file is deleted."""
    op.add_column("camera", sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    """Drop the deletion time; deleted cameras are listed again."""
    op.drop_column("camera", "deleted_at")
