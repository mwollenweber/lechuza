"""EarthCam cameras onboarded in the UI, and police analytics set there.

An EarthCam camera is known by the path of its page under www.earthcam.com
and its name on that page. Both are public.

UI-onboarded cameras until now sent the edge no police setting, so the edge
ran police detection on them by its own default. ``analytics_police`` is now
sent, and only an unticked box turns it off, so existing UI cameras are set
to on here to keep what they run.

Revision ID: 0024
Revises: 0023
Create Date: 2026-12-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0024"
down_revision = "0023"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``camera.page`` and ``camera.cam``; mark UI cameras as running police detection."""
    op.add_column("camera", sa.Column("page", sa.String(200), nullable=False, server_default=""))
    op.add_column("camera", sa.Column("cam", sa.String(64), nullable=False, server_default=""))
    op.execute("UPDATE camera SET analytics_police = true WHERE source = 'ui'")


def downgrade() -> None:
    """Drop the columns; an EarthCam camera's row stays but can no longer be run.

    ``analytics_police`` keeps its values: the old code never sends it for UI
    cameras, so they keep running police detection either way.
    """
    op.drop_column("camera", "cam")
    op.drop_column("camera", "page")
