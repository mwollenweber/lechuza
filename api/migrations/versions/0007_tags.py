"""Identity job and nicknames; tags on pictures, identities and plates.

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-06
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the profile columns and the tag table."""
    op.add_column("identity", sa.Column("job", sa.String(128), nullable=False, server_default=""))
    op.add_column(
        "identity", sa.Column("nicknames", sa.String(256), nullable=False, server_default="")
    )
    op.create_table(
        "tag",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("name", sa.String(48), nullable=False),
        sa.Column("event_id", sa.Uuid, sa.ForeignKey("event.id", ondelete="CASCADE")),
        sa.Column("identity_id", sa.Uuid, sa.ForeignKey("identity.id", ondelete="CASCADE")),
        sa.Column("plate", sa.String(16)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("num_nonnulls(event_id, identity_id, plate) = 1", name="tag_one_target"),
        sa.UniqueConstraint("name", "event_id", name="tag_event_name"),
        sa.UniqueConstraint("name", "identity_id", name="tag_identity_name"),
        sa.UniqueConstraint("name", "plate", name="tag_plate_name"),
    )
    op.create_index("tag_event", "tag", ["event_id"])
    op.create_index("tag_identity", "tag", ["identity_id"])
    op.create_index("tag_plate", "tag", ["plate"])


def downgrade() -> None:
    """Drop the tag table and the profile columns."""
    op.drop_table("tag")
    op.drop_column("identity", "nicknames")
    op.drop_column("identity", "job")
