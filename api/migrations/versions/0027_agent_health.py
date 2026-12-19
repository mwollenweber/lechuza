"""Agent health: keep the health report each edge sends with its heartbeat.

Revision ID: 0027
Revises: 0026
Create Date: 2026-12-11
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0027"
down_revision = "0026"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the last health report and when it arrived; agents start with none."""
    op.add_column("agent", sa.Column("health", sa.JSON(), nullable=True))
    op.add_column("agent", sa.Column("health_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    """Drop the health report."""
    op.drop_column("agent", "health_at")
    op.drop_column("agent", "health")
