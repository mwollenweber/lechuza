"""Police vehicles: the edge's verdict on a vehicle event, and the camera's analytics flag.

Revision ID: 0017
Revises: 0016
Create Date: 2026-12-04
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``camera.analytics_police`` and the ``police_match`` table."""
    op.add_column(
        "camera",
        sa.Column("analytics_police", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.create_table(
        "police_match",
        sa.Column(
            "event_id", sa.Uuid, sa.ForeignKey("event.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("score", sa.Float, nullable=False),
        sa.Column("reason", sa.String(16), nullable=False),
        sa.Column("markings", sa.JSON, nullable=False),
        sa.Column("reads", sa.JSON, nullable=False),
        sa.Column("lights", sa.JSON, nullable=False),
        sa.Column("vehicle", sa.JSON, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )


def downgrade() -> None:
    """Drop the police verdicts and the flag; the vehicle events themselves stay."""
    op.drop_table("police_match")
    op.drop_column("camera", "analytics_police")
