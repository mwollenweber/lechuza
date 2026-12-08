"""Nightly retention: delete events past ``expires_at`` and their S3 objects.

Run as ``python -m api.retention``; on AWS this is the EventBridge-scheduled
ECS task. There is no soft delete and no archive tier.
"""

from __future__ import annotations

import logging
import sys
from datetime import UTC, datetime

from sqlalchemy import delete, select

from api import police
from api.db import make_engine, make_session_factory
from api.models import Event
from api.settings import Settings
from api.storage import Storage

log = logging.getLogger(__name__)


def purge(settings: Settings, now: datetime | None = None) -> int:
    """Delete expired events and their objects; return the number removed."""
    cutoff = now or datetime.now(tz=UTC)
    engine = make_engine(settings.database_url)
    sessions = make_session_factory(engine)
    storage = Storage(settings.s3_bucket, endpoint_url=settings.s3_endpoint_url)
    with sessions() as session:
        rows = list(session.scalars(select(Event).where(Event.expires_at <= cutoff)).unique())
        keys = [k for e in rows for k in (e.crop_s3_key, e.frame_s3_key, e.annotated_s3_key) if k]
        if keys:
            storage.delete(keys)
        ids = [e.id for e in rows]
        if ids:
            session.execute(delete(Event).where(Event.id.in_(ids)))
            # A face keeps an unconfirmed verdict only while its officer sighting is kept,
            # and a person the police tag only while a confirmed sighting of them is.
            police.drop_orphaned_faces(session)
            police.resync_identities(session)
        session.commit()
    log.info("retention purge", extra={"events": len(ids), "objects": len(keys)})
    return len(ids)


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    sys.exit(0 if purge(Settings.from_env()) >= 0 else 1)
