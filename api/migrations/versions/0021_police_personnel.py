"""Police personnel: verdicts on people and faces, and tags a verdict put on.

A police verdict can now be about a person (an ``officer`` event) or a
person's face (a face sighting), so it records its subject, the looks the
edge scored on the person, and, on a face, the event with the evidence.
Tags record whether a verdict or an admin put them on, so labeling a
sighting "not police" takes off only what the verdict added.

Revision ID: 0021
Revises: 0020
Create Date: 2026-12-08
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0021"
down_revision = "0020"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the subject, looks and evidence link to verdicts, and ``tag.auto``."""
    op.add_column(
        "police_match",
        sa.Column("subject", sa.String(8), nullable=False, server_default="vehicle"),
    )
    op.add_column("police_match", sa.Column("looks", sa.JSON, nullable=True))
    op.add_column("police_match", sa.Column("person_event_id", sa.Uuid, nullable=True))
    op.add_column("tag", sa.Column("auto", sa.Boolean, nullable=False, server_default=sa.false()))


def downgrade() -> None:
    """Drop the ``officer`` events, the verdicts on faces, and the columns.

    An ``officer`` event means nothing to the earlier code, so those rows go;
    a face sighting stays and loses only its police verdict.
    """
    op.execute("DELETE FROM event WHERE kind = 'officer'")
    op.execute("DELETE FROM police_match WHERE subject <> 'vehicle'")
    op.drop_column("tag", "auto")
    op.drop_column("police_match", "person_event_id")
    op.drop_column("police_match", "looks")
    op.drop_column("police_match", "subject")
