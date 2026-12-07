"""Identity: first and last name, phone, email.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-05
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Split name into first and last; add phone and email."""
    op.add_column(
        "identity", sa.Column("first_name", sa.String(64), nullable=False, server_default="")
    )
    op.add_column(
        "identity", sa.Column("last_name", sa.String(64), nullable=False, server_default="")
    )
    op.add_column("identity", sa.Column("phone", sa.String(32), nullable=False, server_default=""))
    op.add_column("identity", sa.Column("email", sa.String(128), nullable=False, server_default=""))
    op.execute(
        """
        UPDATE identity SET
            first_name = split_part(name, ' ', 1),
            last_name = CASE WHEN position(' ' IN name) > 0
                             THEN substr(name, position(' ' IN name) + 1) ELSE '' END
        WHERE name <> ''
        """
    )
    op.drop_column("identity", "name")


def downgrade() -> None:
    """Fold the names back into one column."""
    op.add_column("identity", sa.Column("name", sa.String(128), nullable=False, server_default=""))
    op.execute("UPDATE identity SET name = trim(first_name || ' ' || last_name)")
    for column in ("email", "phone", "last_name", "first_name"):
        op.drop_column("identity", column)
