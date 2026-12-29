"""A face hot list: the list a person in the gallery is on.

Revision ID: 0031
Revises: 0030

``identity.hotlist`` names the hot list a person is on, empty for none. A
face sighting attached to such a person is a hot list hit, listed for
admins only (``api.queries.face_hits``). Nothing is stored per hit: taking
the person off the list takes their sightings off the page.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0031"
down_revision = "0030"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``identity.hotlist``, empty for everyone already in the gallery."""
    op.add_column(
        "identity", sa.Column("hotlist", sa.String(64), nullable=False, server_default="")
    )


def downgrade() -> None:
    """Drop the column; who was on which face hot list is lost."""
    op.drop_column("identity", "hotlist")
