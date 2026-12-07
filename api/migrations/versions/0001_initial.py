"""Initial schema: camera, agent, event, plate_read, hotlist_hit, label.

Revision ID: 0001
Revises:
Create Date: 2026-11-05
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create the tables, extensions and indexes."""
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "agent",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False, server_default=""),
        sa.Column("api_key_hash", sa.String(64), nullable=False),
        sa.Column("version", sa.String(64), nullable=False, server_default=""),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_table(
        "camera",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False, server_default=""),
        sa.Column("location", sa.String(256), nullable=False, server_default=""),
        sa.Column("lat", sa.Float, nullable=True),
        sa.Column("lon", sa.Float, nullable=True),
        sa.Column("adapter", sa.String(16), nullable=False, server_default=""),
        sa.Column(
            "agent_id", sa.String(64), sa.ForeignKey("agent.id", ondelete="SET NULL"), nullable=True
        ),
        sa.Column("analytics_alpr", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("analytics_face", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("retention_days", sa.Integer, nullable=False, server_default="30"),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_table(
        "event",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column(
            "camera_id",
            sa.String(64),
            sa.ForeignKey("camera.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("track_id", sa.Integer, nullable=False, server_default="0"),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("stream", sa.String(8), nullable=False, server_default=""),
        sa.Column("frame_seq", sa.Integer, nullable=False, server_default="0"),
        sa.Column("hits", sa.Integer, nullable=False, server_default="0"),
        sa.Column("crop_s3_key", sa.String(256), nullable=True),
        sa.Column("frame_s3_key", sa.String(256), nullable=True),
        sa.Column("annotated_s3_key", sa.String(256), nullable=True),
        sa.Column("model_versions", sa.JSON, nullable=False),
        sa.Column("thresholds", sa.JSON, nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("event_camera_started", "event", ["camera_id", sa.text("started_at DESC")])
    op.create_index("event_expires", "event", ["expires_at"])
    op.create_table(
        "plate_read",
        sa.Column(
            "event_id", sa.Uuid, sa.ForeignKey("event.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("text", sa.String(16), nullable=False),
        sa.Column("normalized", sa.String(16), nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("per_char_conf", sa.JSON, nullable=False),
        sa.Column("reads", sa.JSON, nullable=False),
        sa.Column("region_hint", sa.String(8), nullable=True),
    )
    op.create_index("plate_normalized", "plate_read", ["normalized"])
    op.execute(
        "CREATE INDEX plate_normalized_trgm ON plate_read USING gin (normalized gin_trgm_ops)"
    )
    op.create_table(
        "hotlist_hit",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column(
            "event_id", sa.Uuid, sa.ForeignKey("event.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("hotlist", sa.String(64), nullable=False),
        sa.Column("plate", sa.String(32), nullable=False),
        sa.Column("matched_normalized", sa.String(16), nullable=False),
        sa.Column("note", sa.String(256), nullable=False, server_default=""),
        sa.Column("channels", sa.JSON, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("hit_event", "hotlist_hit", ["event_id"])
    op.create_table(
        "label",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column(
            "event_id", sa.Uuid, sa.ForeignKey("event.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("verdict", sa.String(16), nullable=False),
        sa.Column("true_text", sa.String(16), nullable=False, server_default=""),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("label_event", "label", ["event_id", sa.text("id DESC")])


def downgrade() -> None:
    """Drop everything this revision created."""
    for table in ("label", "hotlist_hit", "plate_read", "event", "camera", "agent"):
        op.drop_table(table)
