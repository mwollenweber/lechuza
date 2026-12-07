"""Index for paging the all-cameras timeline newest first.

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-10
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the (started_at, id) index the timeline's pages are cut along."""
    op.create_index("event_started", "event", [sa.text("started_at DESC"), sa.text("id DESC")])


def downgrade() -> None:
    """Drop the index."""
    op.drop_index("event_started", table_name="event")
