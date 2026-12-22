"""A camera's street address and owner, and a place for every camera that has none.

Both are asked for when a camera is onboarded in the UI. The address is the
street address the camera is at; it is shown to admins only. The owner is
the account that onboarded the camera, or one an admin names; deleting the
account leaves the camera without an owner.

Cameras that exist already keep an empty address and no owner until an admin
saves their configuration, which then asks for the address.

A camera must now have a location. One that exists already without a latitude
and longitude is put at the centre of New Orleans, where the map opens by
default (``Settings.map_center``), and one without a description is described
as being in New Orleans, so that each is on an account's map until an admin
says where it really is. Such a camera is marked ``place_is_default``: the
point is not where it is, so a visitor's map does not draw it there, and the
mark goes when a form or a config file gives the camera a latitude and
longitude of its own. Deleted cameras are left as they are.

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
    """Add ``camera.address`` and ``camera.owner_id``; place the cameras that have no place."""
    op.add_column("camera", sa.Column("address", sa.String(200), nullable=False, server_default=""))
    op.add_column("camera", sa.Column("owner_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        "camera_owner_id_fkey", "camera", "app_user", ["owner_id"], ["id"], ondelete="SET NULL"
    )
    op.create_index("ix_camera_owner_id", "camera", ["owner_id"])
    op.add_column(
        "camera",
        sa.Column("place_is_default", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    # The centre of New Orleans: the default of ``Settings.map_center`` when this was written.
    op.execute(
        "UPDATE camera SET lat = 29.9511, lon = -90.0715, place_is_default = true"
        " WHERE (lat IS NULL OR lon IS NULL) AND deleted_at IS NULL"
    )
    op.execute(
        "UPDATE camera SET location = 'New Orleans, LA'"
        " WHERE btrim(location) = '' AND deleted_at IS NULL"
    )


def downgrade() -> None:
    """Drop the columns; the addresses, the owners and the mark on default places are lost.

    The default places stay, unmarked.
    """
    op.drop_column("camera", "place_is_default")
    op.drop_index("ix_camera_owner_id", table_name="camera")
    op.drop_constraint("camera_owner_id_fkey", "camera", type_="foreignkey")
    op.drop_column("camera", "owner_id")
    op.drop_column("camera", "address")
