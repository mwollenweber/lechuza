"""A camera's street address and the account that owns it.

Both are asked for when a camera is onboarded in the UI. The address is the
street address the camera is at; it is shown to admins only. The owner is
the account that onboarded the camera, or one an admin names; deleting the
account leaves the camera without an owner.

Cameras that exist already keep an empty address and no owner until an admin
saves their configuration, which then asks for the address.

Revision ID: 0029
Revises: 0028
Create Date: 2026-12-22
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0029"
down_revision = "0028"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``camera.address`` and ``camera.owner_id``."""
    op.add_column("camera", sa.Column("address", sa.String(200), nullable=False, server_default=""))
    op.add_column("camera", sa.Column("owner_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        "camera_owner_id_fkey", "camera", "app_user", ["owner_id"], ["id"], ondelete="SET NULL"
    )
    op.create_index("ix_camera_owner_id", "camera", ["owner_id"])


def downgrade() -> None:
    """Drop both columns; the addresses and owners are lost."""
    op.drop_index("ix_camera_owner_id", table_name="camera")
    op.drop_constraint("camera_owner_id_fkey", "camera", type_="foreignkey")
    op.drop_column("camera", "owner_id")
    op.drop_column("camera", "address")
