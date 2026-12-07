"""Police verdicts: labels on police vehicle sightings move off the plate verdicts.

Between the police vehicle pages and this revision a police sighting was
labelled Correct or Not police with the plate verdicts ``correct`` and
``wrong``, so it counted as a plate read in the timeline header. Those
labels become ``police`` and ``not_police``.

Revision ID: 0019
Revises: 0018
Create Date: 2026-12-04
"""

from __future__ import annotations

from alembic import op

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Relabel the plate verdicts on police sightings that have no plate."""
    op.execute(
        "UPDATE label SET verdict = CASE verdict WHEN 'correct' THEN 'police' ELSE 'not_police' END"
        " WHERE verdict IN ('correct', 'wrong')"
        " AND event_id IN (SELECT event_id FROM police_match)"
        " AND event_id NOT IN (SELECT event_id FROM plate_read)"
    )


def downgrade() -> None:
    """Put them back on the plate verdicts the earlier code understands."""
    op.execute(
        "UPDATE label SET verdict = CASE verdict WHEN 'police' THEN 'correct' ELSE 'wrong' END"
        " WHERE verdict IN ('police', 'not_police')"
        " AND event_id IN (SELECT event_id FROM police_match)"
        " AND event_id NOT IN (SELECT event_id FROM plate_read)"
    )
