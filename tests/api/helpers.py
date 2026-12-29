"""Requests several API test modules make: a sighting, a new identity, a police plate."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

import httpx

from api import localtime
from api.storage import event_key
from tests.api.test_agent_api import EVENT


def seen(
    client: httpx.Client,
    headers: dict[str, str],
    days_ago: int,
    *,
    plate: str = "",
    face: bool = False,
    camera: str = "front-gate",
    motion: str = "passing",
    expires_at: datetime | None = None,
    at: datetime | None = None,
) -> str:
    """Report a sighting of a plate or a face; returns its event id.

    It is ``days_ago`` at noon unless ``at`` gives the moment. Noon is that of
    the display timezone, the zone the pages count days in: noon UTC lands on
    the wrong local day for part of every evening.
    """
    at = at or (
        datetime.now(tz=localtime.zone()).replace(hour=12, minute=0, second=0)
        - timedelta(days=days_ago)
    )
    event_id = str(uuid.uuid7())
    body: dict[str, object] = {
        **EVENT,
        "event_id": event_id,
        "camera_id": camera,
        "motion": motion,
        "started_at": at.isoformat(),
        "ended_at": (at + timedelta(seconds=3)).isoformat(),
        "hotlist_hits": [],
    }
    if expires_at is not None:
        body["expires_at"] = expires_at.isoformat()
    if face:
        body.update(
            kind="person",
            plate=None,
            reads=[],
            face={"box": {"x1": 1, "y1": 1, "x2": 90, "y2": 90}, "score": 0.9, "size": 90},
            keys={n: event_key(camera, at, event_id, n) for n in ("face.jpg", "frame.jpg")},
        )
    else:
        body.update(
            plate={**EVENT["plate"], "text": plate, "normalized": plate},  # type: ignore[dict-item]
            reads=[{**EVENT["reads"][0], "text": plate}],  # type: ignore[index]
        )
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return event_id


def new_identity(client: httpx.Client, **fields: str) -> str:
    """Enroll a person through the form; returns the identity's id."""
    made = client.post("/identities/new", data=fields, follow_redirects=False)
    assert made.status_code == 303
    return made.headers["location"].rsplit("/", 1)[1]


def police_plate(client: httpx.Client, plate: str = "995GX8") -> None:
    """Tag a plate ``police`` as an admin, so its sightings are police vehicle sightings.

    A visitor is shown the police and nothing else, so a test about what a
    visitor is sent (a picture, a card, a page) reports a police plate.
    """
    tagged = client.post(
        "/tags/add",
        data={"kind": "plate", "target": plate, "names": "police"},
        follow_redirects=False,
    )
    assert tagged.status_code == 303
