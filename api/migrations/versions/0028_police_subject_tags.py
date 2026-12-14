"""Police subject tags: ``vehicle`` or ``human`` beside ``police`` on stored sightings.

Revision ID: 0028
Revises: 0027
Create Date: 2026-12-14
"""

from __future__ import annotations

from alembic import op

revision = "0028"
down_revision = "0027"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Tag each police sighting that carries ``police`` with what was judged police.

    The tag goes where the ``police`` tag already is, so a face no admin has
    confirmed, which carries none, gets none. A sighting with a tag of that
    name keeps it as it is.
    """
    op.execute(
        """
        INSERT INTO tag (name, event_id, auto)
        SELECT CASE WHEN pm.subject = 'vehicle' THEN 'vehicle' ELSE 'human' END,
               pm.event_id, true
        FROM police_match pm
        WHERE EXISTS (
            SELECT 1 FROM tag t WHERE t.event_id = pm.event_id AND t.name = 'police'
        )
        AND NOT EXISTS (
            SELECT 1 FROM tag t
            WHERE t.event_id = pm.event_id
              AND t.name = CASE WHEN pm.subject = 'vehicle' THEN 'vehicle' ELSE 'human' END
        )
        """
    )


def downgrade() -> None:
    """Take the subject tags a verdict put on police sightings off again."""
    op.execute(
        """
        DELETE FROM tag
        WHERE auto AND name IN ('vehicle', 'human')
          AND event_id IN (SELECT event_id FROM police_match)
        """
    )
