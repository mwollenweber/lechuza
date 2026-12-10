"""Face filter: keep faces that look like children's off the timeline and out of identities.

Revision ID: 0026
Revises: 0025
Create Date: 2026-12-10
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0026"
down_revision = "0025"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the youngest age a face may look, 18.

    Faces already seen have no age yet; the worker estimates it from their
    crops over its next passes and takes any that look younger out of their
    identities (``FaceJobs.screen_ages``).
    """
    op.add_column(
        "face_filter", sa.Column("min_age", sa.Integer(), nullable=False, server_default="18")
    )
    op.add_column(
        "face_match",
        sa.Column("age_override", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    # Exemplars from sightings are screened through their face_match rows;
    # uploaded photos are read again by the worker (FaceJobs.screen_enrollments).
    op.add_column(
        "embedding",
        sa.Column("age_checked", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.execute("UPDATE embedding SET age_checked = true WHERE source <> 'enroll'")
    op.add_column(
        "identity", sa.Column("enroll_note", sa.String(256), nullable=False, server_default="")
    )


def downgrade() -> None:
    """Drop the age limit. Faces already excluded as children's stay excluded."""
    op.drop_column("identity", "enroll_note")
    op.drop_column("embedding", "age_checked")
    op.drop_column("face_match", "age_override")
    op.drop_column("face_filter", "min_age")
