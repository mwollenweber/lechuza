"""Deleted cameras: the agent a deleted camera ran on.

Revision ID: 0014
Revises: 0013
Create Date: 2026-11-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the agent; entries made before this apply to every agent."""
    op.add_column(
        "deleted_camera",
        sa.Column(
            "agent_id", sa.String(64), sa.ForeignKey("agent.id", ondelete="SET NULL"), nullable=True
        ),
    )


def downgrade() -> None:
    """Drop the agent; every entry applies to every agent again."""
    op.drop_column("deleted_camera", "agent_id")
