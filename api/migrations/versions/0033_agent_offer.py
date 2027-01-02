"""What a worker that runs from a config file offers to hand over.

Revision ID: 0033
Revises: 0032

A worker set up before workers took their settings from the API still runs
from an edge config file. It tells the API what the file holds
(``agent.offer``: its settings, its cameras and the names of the secret
values they refer to, never a value), and an admin takes it over on the edge
workers page (``agent.offer_taken_at``). The worker then runs without the file.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0033"
down_revision = "0032"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add both columns, empty: no worker has offered anything yet."""
    op.add_column("agent", sa.Column("offer", sa.JSON(), nullable=True))
    op.add_column("agent", sa.Column("offer_taken_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    """Drop both; a worker that runs from a file offers it again."""
    op.drop_column("agent", "offer_taken_at")
    op.drop_column("agent", "offer")
