"""Police vehicles: more than one picture of a pass.

The edge keeps the best view of a police vehicle's pass as the event's
crop, as before, and now up to three more views taken at other moments of
it. Their S3 keys are stored on the event by file name, so the event page
can show them and deleting the event, by hand or by retention, removes
them with the rest.

Revision ID: 0022
Revises: 0021
Create Date: 2026-12-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0022"
down_revision = "0021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``event.more_s3_keys``; empty for every event stored before it."""
    op.add_column(
        "event",
        sa.Column("more_s3_keys", sa.JSON, nullable=False, server_default="{}"),
    )


def downgrade() -> None:
    """Drop it again.

    The objects the keys named stay in the bucket and nothing deletes them
    afterwards: remove ``crops/**/vehicle-[2-4].jpg`` by hand if the earlier
    code is to stay.
    """
    op.drop_column("event", "more_s3_keys")
