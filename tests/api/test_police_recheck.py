"""Tests for holding stored lights-only police sightings to the lights limits in force now."""

from __future__ import annotations

import uuid

import httpx
import pytest
from fastapi import FastAPI

from api import police_recheck
from api.models import Event
from api.police_recheck import Limits
from tests.api.test_police import POLICE, _police_event
from worker.face import recheck_police

OLD = {"min_text_confidence": 0.5}
NOW = {**OLD, "lights_min_bar_fraction": 0.2, "lights_min_red_fraction": 0.05}


def _lights(
    client: httpx.Client,
    headers: dict[str, str],
    app: FastAPI,
    *,
    blue: float,
    red: float = 0.0,
    thresholds: dict[str, float] | None = None,
    camera: str = "front-gate",
    **more: object,
) -> str:
    """Store a lights-only police sighting judged under ``thresholds``; returns its id."""
    lights = {
        "blue_peak": blue,
        "red_peak": red,
        "samples": 9,
        "lit": True,
        "flashing": True,
        **more,
    }
    police = {**POLICE, "reason": "lights", "markings": [], "reads": [], "lights": lights}
    event_id = _police_event(client, headers, police, camera=camera)
    with app.state.sessions() as session:
        event = session.get(Event, uuid.UUID(event_id))
        assert event is not None
        event.thresholds = thresholds if thresholds is not None else OLD
        session.commit()
    return event_id


def _recheck(app: FastAPI) -> int:
    with app.state.sessions() as session:
        removed = police_recheck.recheck(session)
        session.commit()
    return removed


def _tags(app: FastAPI, event_id: str) -> tuple[bool, set[str]]:
    with app.state.sessions() as session:
        event = session.get(Event, uuid.UUID(event_id))
        assert event is not None
        return event.police is not None, {tag.name for tag in event.tags}


def test_limits_keep_a_light_bar_and_strobing_red() -> None:
    limits = Limits(0.2, 0.05)
    assert limits.keep({"blue_peak": 0.2, "red_peak": 0.0})
    assert not limits.keep({"blue_peak": 0.19, "red_peak": 0.04})
    assert limits.keep({"blue_peak": 0.03, "red_peak": 0.06})  # no record of the strobe: kept
    assert limits.keep({"blue_peak": 0.03, "red_peak": 0.06, "red_flashing": True})
    assert not limits.keep({"blue_peak": 0.03, "red_peak": 0.06, "red_flashing": False})
    assert not limits.keep({})
    assert Limits(0.0, 0.0).looser_than(limits)
    assert Limits(0.2, 0.02).looser_than(limits)
    assert not limits.looser_than(limits)
    assert not Limits(0.3, 0.05).looser_than(limits)
    assert police_recheck.limits_of({"lights_min_bar_fraction": 0.2}) is None
    assert police_recheck.limits_of(None) is None


def test_recheck_takes_the_verdict_off_what_the_limits_now_turn_away(
    client: httpx.Client, app: FastAPI, agent_headers: dict[str, str]
) -> None:
    sign = _lights(client, agent_headers, app, blue=0.03)
    light_bar = _lights(client, agent_headers, app, blue=0.6)
    with_red = _lights(client, agent_headers, app, blue=0.04, red=0.2)
    labeled = _lights(client, agent_headers, app, blue=0.03)
    client.post("/label", data={"event_id": labeled, "verdict": "police"}, follow_redirects=False)
    lettered = _police_event(client, agent_headers)  # a word decided; its lights are small
    elsewhere = _lights(client, agent_headers, app, blue=0.03, camera="side-door")

    # No sighting records the limits yet, so there is nothing to hold the old ones to.
    assert _recheck(app) == 0
    assert _tags(app, sign) == (True, {"police", "vehicle"})

    newest = _lights(client, agent_headers, app, blue=0.5, thresholds=NOW)
    assert _recheck(app) == 1
    assert _tags(app, sign) == (False, set())
    for kept in (light_bar, with_red, labeled, newest, elsewhere):
        assert _tags(app, kept)[0], kept
    assert _tags(app, lettered) == (True, {"police", "vehicle", "nopd"})
    assert _recheck(app) == 0  # nothing left to remove

    # The sighting is still there, as a plain vehicle sighting.
    assert f'id="{sign}"' in client.get("/timeline?show=all&kind=vehicle").text
    assert f'id="{sign}"' not in client.get("/timeline?show=all&kind=police").text


def test_recheck_leaves_what_the_edge_judged_under_the_same_limits(
    client: httpx.Client, app: FastAPI, agent_headers: dict[str, str]
) -> None:
    # Small blue, little red at its peak: the edge saw the frames and passed it under these
    # limits, and the peaks kept are not grounds to overrule it.
    same = _lights(client, agent_headers, app, blue=0.03, red=0.01, thresholds=NOW)
    older = _lights(client, agent_headers, app, blue=0.03)
    client.post(
        "/tags/add",
        data={"kind": "event", "target": older, "names": "seen twice"},
        follow_redirects=False,
    )
    assert recheck_police(app.state.sessions) == 1  # as the worker runs it
    assert _tags(app, same)[0]
    assert _tags(app, older) == (False, {"seen twice"})  # an admin's tag stays


def test_the_worker_carries_on_when_the_recheck_fails(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_session: object) -> int:
        raise RuntimeError("statement timeout")

    monkeypatch.setattr(police_recheck, "recheck", broken)
    assert recheck_police(app.state.sessions) == 0


def test_score_counts_the_labeled_sightings_and_the_health_page_shows_them(
    client: httpx.Client, app: FastAPI, agent_headers: dict[str, str]
) -> None:
    assert "No lights-only police sighting is labeled yet" in client.get("/health").text
    labels = [
        (0.6, 0.0, "police"),
        (0.03, 0.0, "police"),
        (0.03, 0.0, "not_police"),
        (0.02, 0.0, "not_police"),
        (0.7, 0.0, "not_police"),
    ]
    for blue, red, verdict in labels:
        event_id = _lights(client, agent_headers, app, blue=blue, red=red, thresholds=NOW)
        client.post(
            "/label", data={"event_id": event_id, "verdict": verdict}, follow_redirects=False
        )
    _lights(client, agent_headers, app, blue=0.03)  # unlabeled: not counted
    with app.state.sessions() as session:
        result = police_recheck.score(session)
    assert (result.police_kept, result.police_dropped) == (1, 1)
    assert (result.not_police_kept, result.not_police_dropped) == (1, 2)
    assert result.labeled == 5
    assert result.limits == {"front-gate": Limits(0.2, 0.05)}
    page = client.get("/health").text
    assert "Police lights rule" in page
    assert "front-gate: blue 0.2, red 0.05" in page
    assert "over the 5 sightings" in page
