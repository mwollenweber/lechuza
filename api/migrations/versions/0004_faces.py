"""Faces: identities, embeddings (pgvector), face matches, per-camera clustering switch.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-05
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create identity, embedding and face_match; add camera.face_cluster_unknowns."""
    op.create_table(
        "identity",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("name", sa.String(128), nullable=False, server_default=""),
        sa.Column("kind", sa.String(8), nullable=False, server_default="auto"),
        sa.Column("notes", sa.Text, nullable=False, server_default=""),
        sa.Column("consent_note", sa.String(256), nullable=False, server_default=""),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_table(
        "embedding",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column(
            "identity_id", sa.Uuid, sa.ForeignKey("identity.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("vector", Vector(512), nullable=False),
        sa.Column("source", sa.String(8), nullable=False),
        sa.Column("source_key", sa.String(256), nullable=False, server_default=""),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("embedding_identity", "embedding", ["identity_id"])
    op.execute(
        "CREATE INDEX embedding_vector_hnsw ON embedding USING hnsw (vector vector_cosine_ops)"
    )
    op.create_table(
        "face_match",
        sa.Column(
            "event_id", sa.Uuid, sa.ForeignKey("event.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column(
            "identity_id", sa.Uuid, sa.ForeignKey("identity.id", ondelete="SET NULL"), nullable=True
        ),
        sa.Column("similarity", sa.Float, nullable=True),
        sa.Column("threshold_used", sa.Float, nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("bbox", sa.JSON, nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("face_match_identity", "face_match", ["identity_id"])
    op.add_column(
        "camera",
        sa.Column("face_cluster_unknowns", sa.Boolean, nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    """Drop the face tables and the camera switch."""
    op.drop_column("camera", "face_cluster_unknowns")
    op.drop_table("face_match")
    op.drop_table("embedding")
    op.drop_table("identity")
