"""Face quality filter: admin-set limits, and why a face was excluded.

Revision ID: 0012
Revises: 0011
Create Date: 2026-11-10
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the limits (one row) and the per-face reason, measurements and override.

    Faces the worker already refused are marked excluded, so they leave the
    timeline as soon as this runs.
    """
    op.create_table(
        "face_filter",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("min_side", sa.Integer(), nullable=False, server_default="64"),
        sa.Column("min_sharpness", sa.Float(), nullable=False, server_default="140"),
        sa.Column("min_embedding", sa.Float(), nullable=False, server_default="16"),
        sa.Column("exclude_no_face", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.execute("INSERT INTO face_filter (id) VALUES (1)")
    op.add_column("face_match", sa.Column("quality_reason", sa.String(16), nullable=True))
    op.add_column(
        "face_match", sa.Column("quality", sa.JSON(), nullable=False, server_default="{}")
    )
    op.add_column(
        "face_match",
        sa.Column("quality_override", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.execute(
        "UPDATE face_match SET quality_reason = 'unclear' "
        "WHERE status = 'low_quality' AND identity_id IS NULL"
    )
    op.execute(
        "UPDATE face_match SET quality_reason = 'no_face' "
        "WHERE status = 'no_face' AND identity_id IS NULL"
    )


def downgrade() -> None:
    """Drop the filter; excluded faces come back as the worker left them."""
    op.drop_column("face_match", "quality_override")
    op.drop_column("face_match", "quality")
    op.drop_column("face_match", "quality_reason")
    op.drop_table("face_filter")
