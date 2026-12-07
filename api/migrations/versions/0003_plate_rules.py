"""Plate rules: hide, hot-list, or mark a plate as an OCR error from the UI.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-05
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create the plate_rule table."""
    op.create_table(
        "plate_rule",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("kind", sa.String(8), nullable=False),
        sa.Column("normalized", sa.String(16), nullable=False),
        sa.Column("plate", sa.String(32), nullable=False, server_default=""),
        sa.Column("hotlist", sa.String(64), nullable=False, server_default=""),
        sa.Column("note", sa.String(256), nullable=False, server_default=""),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("plate_rule_normalized", "plate_rule", ["normalized"])
    op.create_unique_constraint(
        "plate_rule_unique", "plate_rule", ["kind", "normalized", "hotlist"]
    )


def downgrade() -> None:
    """Drop the plate_rule table."""
    op.drop_table("plate_rule")
