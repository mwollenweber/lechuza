"""Hide faces: one sighting, or everyone matched to an identity.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-06
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the hidden flags."""
    op.add_column(
        "face_match", sa.Column("hidden", sa.Boolean, nullable=False, server_default=sa.false())
    )
    op.add_column(
        "identity", sa.Column("hidden", sa.Boolean, nullable=False, server_default=sa.false())
    )


def downgrade() -> None:
    """Drop the hidden flags."""
    op.drop_column("identity", "hidden")
    op.drop_column("face_match", "hidden")
