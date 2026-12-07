"""Police vehicles: whether a tagged plate's verdict put the ``police`` tag on its sighting.

A plate an admin tags ``police`` makes its sightings police vehicle
sightings and tags each ``police``, unless it already carried that tag.
Taking the plate's tag off undoes both, and must leave a tag an admin had
put on the picture by hand, so the verdict records which it was.

Revision ID: 0020
Revises: 0019
Create Date: 2026-12-07
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``police_match.tag_added``; false for every verdict stored before it."""
    op.add_column(
        "police_match",
        sa.Column("tag_added", sa.Boolean, nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    """Drop it again."""
    op.drop_column("police_match", "tag_added")
