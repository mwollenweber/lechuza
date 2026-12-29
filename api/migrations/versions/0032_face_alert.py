"""Alerts owed for face hot list hits.

Revision ID: 0032
Revises: 0031

``face_alert`` has a row for each sighting the worker matched to a person on
a face hot list (``identity.hotlist``). The edge that runs the camera reads
the rows that are owed, sends each through its alert channels and marks it
sent (``api.facealerts``). A row goes with its sighting.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0032"
down_revision = "0031"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create ``face_alert``, empty: no alert is owed for a sighting already stored."""
    op.create_table(
        "face_alert",
        sa.Column(
            "event_id",
            sa.Uuid(),
            sa.ForeignKey("event.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    """Drop the table; alerts not yet sent are lost."""
    op.drop_table("face_alert")
