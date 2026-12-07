"""Police vehicles: what the edge's appearance encoder said, beside lettering and lights.

Revision ID: 0018
Revises: 0017
Create Date: 2026-12-04
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``police_match.appearance``; null for verdicts made without the signal."""
    op.add_column("police_match", sa.Column("appearance", sa.JSON, nullable=True))


def downgrade() -> None:
    """Drop the appearance evidence; the verdicts stay."""
    op.drop_column("police_match", "appearance")
