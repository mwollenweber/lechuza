"""Tests for holding stored lights-only police sightings to the lights limits in force now."""

from __future__ import annotations

import uuid

import httpx
import pytest
from fastapi import FastAPI

from api import police_recheck
from api.models import Event
from api.police_recheck import Limits
from tests.api.test_agent_api import CAMERAS
from tests.api.test_police import POLICE, _police_event
from tests.api.test_police_personnel import FACE_VERDICT, OFFICER, _face, _officer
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


ERO = {**OFFICER, "markings": ["ERO"], "reads": [{"text": "ERO", "confidence": 0.9}]}
ERO_FACE = {**FACE_VERDICT, "markings": ["ERO"]}


def _verdict(app: FastAPI, event_id: str) -> str:
    """The newest label on a sighting, or an empty string; its verdict must still be stored."""
    with app.state.sessions() as session:
        event = session.get(Event, uuid.UUID(event_id))
        assert event is not None
        assert event.police is not None  # labeling deletes nothing
        return event.label.verdict if event.label is not None else ""


def _recheck_words(app: FastAPI) -> int:
    with app.state.sessions() as session:
        labeled = police_recheck.recheck_words(session)
        session.commit()
    return labeled


def _admin_says(client: httpx.Client, event_id: str, verdict: str) -> None:
    client.post("/label", data={"event_id": event_id, "verdict": verdict}, follow_redirects=False)


def test_a_person_sighting_that_rests_on_a_retired_word_is_labeled_not_police(
    client: httpx.Client, app: FastAPI, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    stray = _officer(client, agent_headers, ERO)
    its_face = _face(client, agent_headers, {**ERO_FACE, "person_event": stray})
    lone_face = _face(client, agent_headers, ERO_FACE)  # no officer sighting was written
    vest = _officer(client, agent_headers)  # POLICE ICE
    kept = [
        vest,
        _face(client, agent_headers, {**FACE_VERDICT, "person_event": vest}),
        _officer(client, agent_headers, {**OFFICER, "markings": ["ICE", "ero"]}),
        _officer(client, agent_headers, {**OFFICER, "reason": "tactical", "markings": []}),
    ]

    assert _recheck_words(app) == 2  # the officer sighting and the face without one
    assert _verdict(app, stray) == "not_police"
    assert _verdict(app, its_face) == "not_police"  # the face follows its officer
    assert _verdict(app, lone_face) == "not_police"
    assert [_verdict(app, event_id) for event_id in kept] == ["", "", "", ""]
    police_view = client.get("/timeline?show=all&kind=police").text
    assert f'id="{vest}"' in police_view
    assert _recheck_words(app) == 0  # once


def test_an_admins_word_outranks_the_retired_words(
    client: httpx.Client, app: FastAPI, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    confirmed = _officer(client, agent_headers, ERO)
    _admin_says(client, confirmed, "police")
    agent = _officer(client, agent_headers, ERO)  # an admin confirmed a face found on them
    agent_face = _face(client, agent_headers, {**ERO_FACE, "person_event": agent})
    other_face = _face(client, agent_headers, {**ERO_FACE, "person_event": agent})
    _admin_says(client, agent_face, "police")
    stray = _officer(client, agent_headers, ERO)

    assert _recheck_words(app) == 1
    assert _verdict(app, stray) == "not_police"
    assert _verdict(app, confirmed) == "police"
    assert _verdict(app, agent_face) == "police"
    assert _verdict(app, agent) == ""  # left with its faces
    assert _verdict(app, other_face) == ""

    # An admin who looks and disagrees is not overruled an hour later.
    _admin_says(client, stray, "police")
    assert _recheck_words(app) == 0
    assert _verdict(app, stray) == "police"

    # A face stored after its officer sighting was labeled follows it; the worker runs both rules.
    _admin_says(client, stray, "not_police")
    late_face = _face(client, agent_headers, {**ERO_FACE, "person_event": stray})
    later = _officer(client, agent_headers, ERO)
    assert recheck_police(app.state.sessions) == 2
    assert _verdict(app, late_face) == "not_police"
    assert _verdict(app, later) == "not_police"


def test_only_a_marking_made_of_retired_words_counts() -> None:
    only = police_recheck._only_retired  # pylint: disable=protected-access
    assert only(["ERO"])
    assert only(["ero", " ERO "])
    assert not only(["ERO", "ICE"])
    assert not only(["HERO"])
    assert not only([])
    assert not only(None)
