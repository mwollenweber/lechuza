"""Edge cameras whose name and location were edited in the UI.

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the flag that stops heartbeats overwriting the camera's details."""
    op.add_column(
        "camera",
        sa.Column("details_from_ui", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    """Drop the flag."""
    op.drop_column("camera", "details_from_ui")
