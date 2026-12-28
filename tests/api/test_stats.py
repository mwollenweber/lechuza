"""Tests for the public stats page: unique faces and plates per day, and repeat sightings."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.orm import Session

from api import kept, localtime, stats
from api.storage import event_key
from tests.api.helpers import new_identity, seen
from tests.api.test_agent_api import CAMERAS

TWO_CAMERAS = [*CAMERAS, {**CAMERAS[0], "id": "side-alley", "name": "Side alley"}]


def _police(  # pylint: disable=too-many-arguments
    client: httpx.Client,
    headers: dict[str, str],
    days_ago: int,
    *,
    camera: str = "front-gate",
    reason: str = "markings",
    markings: tuple[str, ...] = ("NOPD",),
    officer: bool = False,
) -> str:
    """Report a police vehicle with no plate, or an officer, at noon; returns its event id."""
    at = datetime.now(tz=localtime.zone()).replace(hour=12, minute=0, second=0) - timedelta(
        days=days_ago
    )
    event_id = str(uuid.uuid7())
    subject = {"label": "person" if officer else "car", "confidence": 0.9, "box": {}}
    verdict: dict[str, object] = {
        "subject": "person" if officer else "vehicle",
        "score": 0.9,
        "reason": reason,
        "markings": list(markings),
        "reads": [{"text": word, "confidence": 0.9} for word in markings],
        "person" if officer else "vehicle": subject,
    }
    if not officer:
        verdict["lights"] = {"blue_peak": 0.01, "red_peak": 0.0, "samples": 6, "lit": True}
    body = {
        "event_id": event_id,
        "camera_id": camera,
        "kind": "officer" if officer else "vehicle",
        "motion": "passing",
        "track_id": 7,
        "started_at": at.isoformat(),
        "ended_at": (at + timedelta(seconds=4)).isoformat(),
        "stream": "main",
        "frame_seq": 88,
        "hits": 6,
        "plate": None,
        "reads": [],
        "police": verdict,
        "model_versions": {"text_reader": "PP-OCRv6-small"},
        "thresholds": {"min_text_confidence": 0.5},
        "hotlist_hits": [],
        "keys": {
            name: event_key(camera, at, event_id, name)
            for name in ("person.jpg" if officer else "vehicle.jpg", "frame.jpg", "annotated.jpg")
        },
    }
    response = client.post("/v1/agent/events", json=body, headers=headers)
    assert response.status_code == 201, response.text
    return event_id


def _number(page: str, key: str) -> int:
    """The hero tile's number above a caption."""
    before = page.split(f'<div class="k">{key}</div>', maxsplit=1)[0]
    return int(before.rsplit('<div class="n">', 1)[1].split("<")[0])


def test_stats_counts_unique_faces_and_plates(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # One plate on three days, one once, one hidden; one outside the 7-day range.
    for days_ago in (0, 1, 3):
        seen(client, agent_headers, days_ago, plate="ABC123")
    seen(client, agent_headers, 0, plate="ABC123")
    seen(client, agent_headers, 0, plate="XYZ789")
    seen(client, agent_headers, 0, plate="HIDE1")
    seen(client, agent_headers, 20, plate="OLD999")
    client.post("/plate/HIDE1/rule", data={"kind": "ignore"}, follow_redirects=False)
    # Two faces of one person on two days, one stranger.
    pat = new_identity(client, first_name="Pat")
    for days_ago in (0, 2):
        face = seen(client, agent_headers, days_ago, face=True)
        client.post(f"/face/{face}/assign", data={"identity_id": pat})
    seen(client, agent_headers, 0, face=True)

    # Public: a visitor who never signed in sees the same page.
    page = anon.get("/stats?days=7")
    assert page.status_code == 200
    text = page.text
    assert _number(text, "unique license plates") == 2
    assert _number(text, "unique faces") == 2
    assert _number(text, "sightings logged") == 8
    assert _number(text, "plates seen on 2+ days") == 1
    assert _number(text, "faces seen on 2+ days") == 1
    # The counts name nobody. Which plates and faces came back most is an admin's to read.
    assert "Most-tracked" not in text
    assert "ABC123" not in text
    assert f"/identity/{pat}" not in text
    tracked = client.get("/stats?days=7").text
    assert 'href="/plate/ABC123"' in tracked
    assert "HIDE1" not in tracked
    assert "OLD999" not in tracked
    assert 'href="/plate/XYZ789"' not in tracked  # seen once: counted, not listed as tracked
    assert f'href="/identity/{pat}">Pat</a>' in tracked
    # 4 sightings of ABC123, two of Pat, one each of the rest.
    assert '<tr><td>once</td><td class="num">1</td><td class="num">1</td></tr>' in text
    assert '<tr><td>2 to 4 times</td><td class="num">1</td><td class="num">1</td></tr>' in text

    wider = anon.get("/stats?days=30").text
    assert _number(wider, "unique license plates") == 3
    assert 'href="/stats"' in anon.get("/").text


def test_stats_empty_and_bad_window(anon: httpx.Client) -> None:
    page = anon.get("/stats?days=12345")
    assert page.status_code == 200
    assert "Nothing logged in this range yet." in page.text
    assert 'href="/stats?days=30" class="on"' in page.text


def test_stats_leave_out_reads_of_parked_cars_and_say_so(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    seen(client, agent_headers, 0, plate="ABC123")
    seen(client, agent_headers, 1, plate="ABC123", motion="departing")
    assert "parked cars" not in anon.get("/stats?days=7").text  # nothing left out, nothing to say
    # One parked car, misread three ways on two days, and a hidden parked plate.
    for days_ago, misread in ((0, "800JJF"), (0, "8D0JH7"), (1, "GQDJJ8")):
        seen(client, agent_headers, days_ago, plate=misread, motion="parked")
    seen(client, agent_headers, 0, plate="HIDE1", motion="parked")
    client.post("/plate/HIDE1/rule", data={"kind": "ignore"}, follow_redirects=False)

    text = anon.get("/stats?days=7").text
    assert _number(text, "unique license plates") == 1
    assert _number(text, "sightings logged") == 2
    assert _number(text, "plates seen on 2+ days") == 1
    for misread in ("800JJF", "8D0JH7", "GQDJJ8", "HIDE1"):
        assert misread not in text
    assert "3 reads of parked cars are left out of every number here." in text


def test_stats_rate_per_day_covers_the_days_with_data(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # Six sightings, the first two days ago: three days of data in a 30-day range.
    for days_ago in (2, 2, 1, 0, 0, 0):
        seen(client, agent_headers, days_ago, plate=f"ABC12{days_ago}")
    first = (datetime.now(tz=localtime.zone()) - timedelta(days=2)).date().isoformat()

    text = anon.get("/stats?days=30").text
    assert f"In the 3 days since {first}, the oldest sighting still kept, 1 camera logged" in text
    # Retention moves that date forward, so the page must not call it the start.
    assert "first sighting" not in text
    assert "older ones may have been recorded and removed" in text
    assert f'<div class="n">2.0</div><div class="k">sightings per day since {first}</div>' in text
    # Dividing by the 30-day range would have said 0.2.
    assert '<div class="n">0.2</div>' not in text

    # A range the data fills reads as before.
    seen(client, agent_headers, 6, plate="ABC126")
    week = anon.get("/stats?days=7").text
    assert "In the last 7 days, 1 camera logged" in week
    assert '<div class="n">1.0</div><div class="k">sightings per day</div>' in week


def test_stats_days_with_data_run_from_the_oldest_sighting_on_file(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # Older sightings are on file, and the 7-day range opens on two quiet days.
    # The expected date comes from the stored time, so a run across midnight agrees.
    old = datetime.now(tz=localtime.zone()).replace(hour=12, minute=0, second=0) - timedelta(20)
    seen(client, agent_headers, 20, plate="OLD999", at=old)
    for days_ago in (4, 3, 2, 1, 0, 0, 0):
        seen(client, agent_headers, days_ago, plate=f"ABC12{days_ago}")
    week = anon.get("/stats?days=7").text
    # The range is full: nothing older "may have been removed", and the rate is over 7 days.
    assert "In the last 7 days, 1 camera logged" in week
    assert "the oldest sighting still kept" not in week
    assert '<div class="n">1.0</div><div class="k">sightings per day</div>' in week
    # The longer range reaches the oldest sighting, and says which day that is.
    assert f"In the 21 days since {old.date().isoformat()}, the oldest sighting still kept" in (
        anon.get("/stats?days=30").text
    )


def test_stats_days_with_data_count_days_of_only_parked_cars(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # Recording for five days, the first three of them reading only a parked car.
    for days_ago in (4, 3, 2):
        seen(client, agent_headers, days_ago, plate="PARK123", motion="parked")
    for days_ago in (1, 1, 1, 0, 0):
        seen(client, agent_headers, days_ago, plate=f"ABC12{days_ago}")
    first = (datetime.now(tz=localtime.zone()) - timedelta(days=4)).date().isoformat()

    text = anon.get("/stats?days=30").text
    assert f"In the 5 days since {first}, the oldest sighting still kept, 1 camera logged" in text
    # Dividing by the two days with counted sightings would have said 2.5.
    assert f'<div class="n">1.0</div><div class="k">sightings per day since {first}</div>' in text


def test_stats_days_with_data_ignore_a_hidden_sighting(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # The oldest sighting on file is of a hidden plate; what a visitor can see starts later.
    seen(client, agent_headers, 20, plate="HIDE1")
    client.post("/plate/HIDE1/rule", data={"kind": "ignore"}, follow_redirects=False)
    for days_ago in (4, 3, 2, 1, 0):
        seen(client, agent_headers, days_ago, plate=f"ABC12{days_ago}")
    first = (datetime.now(tz=localtime.zone()) - timedelta(days=4)).date().isoformat()
    hidden = (datetime.now(tz=localtime.zone()) - timedelta(days=20)).date().isoformat()

    text = anon.get("/stats?days=30").text
    assert f"In the 5 days since {first}, the oldest sighting still kept, 1 camera logged" in text
    assert f'<div class="n">1.0</div><div class="k">sightings per day since {first}</div>' in text
    assert f"since {hidden}" not in text


def test_stats_count_days_in_the_display_timezone(
    app: FastAPI,
    client: httpx.Client,
    agent_headers: dict[str, str],
    display_zone: Callable[[str], None],
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # One car 20 minutes either side of midnight UTC: one New Orleans evening,
    # 17:40 and 18:20 in winter and an hour later on daylight time.
    central = ZoneInfo("America/Chicago")
    midnight = datetime.combine(datetime.now(tz=UTC).date() - timedelta(days=1), time(), UTC)
    pair = (midnight - timedelta(minutes=20), midnight + timedelta(minutes=20))
    for at in pair:
        seen(client, agent_headers, 0, plate="ABC123", at=at)

    display_zone("America/Chicago")
    # An admin's page: it lists when the plate was first and last seen, which a visitor's does not.
    text = client.get("/stats?days=7").text
    assert _number(text, "plates seen on 2+ days") == 0
    for at in pair:
        assert at.astimezone(central).strftime("%H:%M") in text
    assert f"days and times in {localtime.abbreviation()}" in text

    # The same two sightings fall on two UTC days. The zone is set when the
    # API starts, so counts kept from before the change are in the old one.
    display_zone("UTC")
    app.state.stats.clear()
    text = client.get("/stats?days=7").text
    assert _number(text, "plates seen on 2+ days") == 1
    assert "23:40" in text
    assert "days and times in UTC" in text


def test_stats_are_counted_once_for_many_visitors_and_again_when_due_or_after_a_change(
    app: FastAPI,
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    seen(client, agent_headers, 0, plate="ABC123")
    now = [0.0]
    app.state.stats = stats.StatsCache(fresh_s=60, clock=lambda: now[0])
    counted: list[int] = []
    count = stats.stats

    def counting(session: Session, days: int = 30, **options: Any) -> stats.Stats:
        counted.append(days)
        return count(session, days, **options)

    monkeypatch.setattr(stats, "stats", counting)
    # However many ask, and whoever they are, a range is counted once.
    for visitor in (anon, anon, client, anon):
        assert _number(visitor.get("/stats?days=7").text, "unique license plates") == 1
    assert counted == [7]
    # Each range of days is counted and kept on its own.
    assert _number(anon.get("/stats?days=365").text, "unique license plates") == 1
    assert _number(anon.get("/stats?days=365").text, "unique license plates") == 1
    assert counted == [7, 365]
    # A sighting from the edge shows once the kept counts are due again.
    seen(client, agent_headers, 0, plate="XYZ789")
    now[0] = 59.0
    assert _number(anon.get("/stats?days=7").text, "unique license plates") == 1
    now[0] = 61.0
    assert _number(anon.get("/stats?days=7").text, "unique license plates") == 2
    assert counted == [7, 365, 7]
    # Hiding a plate takes it off the page at once, in every range.
    client.post("/plate/XYZ789/rule", data={"kind": "ignore"}, follow_redirects=False)
    for days in (7, 365):
        page = anon.get(f"/stats?days={days}").text
        assert "XYZ789" not in page
        assert _number(page, "unique license plates") == 1
    assert counted == [7, 365, 7, 7, 365]


def test_a_failed_count_is_logged_and_the_page_says_to_try_again_until_it_is_due(
    app: FastAPI,
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    seen(client, agent_headers, 0, plate="ABC123")
    now = [0.0]
    app.state.stats = stats.StatsCache(clock=lambda: now[0])
    counted: list[int] = []
    count = stats.stats

    def timing_out(session: Session, days: int = 30, **options: Any) -> stats.Stats:
        counted.append(days)
        if len(counted) == 1:
            raise RuntimeError("canceling statement due to statement timeout")
        return count(session, days, **options)

    monkeypatch.setattr(stats, "stats", timing_out)
    # The count that fails is logged, and the visitor gets a page, not an error.
    failed = anon.get("/stats?days=7")
    assert failed.status_code == 503
    assert failed.headers["retry-after"] == "5"
    assert "being worked out" in failed.text
    assert "could not count the stats page" in caplog.text
    # Nobody counts again until the failure is RETRY_S old.
    now[0] = kept.RETRY_S - 1
    assert anon.get("/stats?days=7").status_code == 503
    assert counted == [7]
    now[0] = kept.RETRY_S + 1
    served = anon.get("/stats?days=7")
    assert served.status_code == 200
    assert _number(served.text, "unique license plates") == 1
    assert counted == [7, 7]


def test_stats_count_police_sightings_as_the_police_timeline_shows_them(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": TWO_CAMERAS}, headers=agent_headers)
    assert "No police vehicle or officer was logged" not in anon.get("/stats?days=7").text
    seen(client, agent_headers, 0, plate="ABC123")
    app.state.stats.clear()  # a sighting from the edge shows only at the next count
    assert (
        "No police vehicle or officer was logged in this range." in anon.get("/stats?days=7").text
    )
    app.state.stats.clear()

    # Two marked cars and one with only its lights on, an officer, and a car from before the range.
    _police(client, agent_headers, 0)
    wrong = _police(client, agent_headers, 0, markings=("SHERIFF",))
    _police(client, agent_headers, 1, camera="side-alley", reason="lights", markings=())
    _police(client, agent_headers, 0, officer=True, markings=("POLICE", "NOPD"))
    _police(client, agent_headers, 20)

    text = anon.get("/stats?days=7").text
    assert _number(text, "police sightings") == 4
    assert _number(text, "sightings logged") == 1  # none of them has a plate or a face
    assert "<b>4</b> police sightings on 2 cameras:" in text
    assert "<b>3</b> vehicles and <b>1</b> officer." in text
    assert '<tr><td>lettering read on it</td><td class="num">3</td></tr>' in text
    assert '<tr><td>flashing blue lights</td><td class="num">1</td></tr>' in text
    # A word counts once for each sighting it was read on.
    assert '<tr><td class="mono">NOPD</td><td class="num">2</td></tr>' in text
    assert '<tr><td class="mono">SHERIFF</td><td class="num">1</td></tr>' in text
    assert 'href="/timeline?kind=police"' in text
    assert _number(anon.get("/stats?days=30").text, "police sightings") == 5

    # Labeled "not police", a sighting leaves the police timeline and, at the next count, the page.
    client.post("/label", data={"event_id": wrong, "verdict": "not_police"}, follow_redirects=False)
    app.state.stats.clear()
    text = anon.get("/stats?days=7").text
    assert _number(text, "police sightings") == 3
    assert "SHERIFF" not in text
    assert "<b>2</b> vehicles and <b>1</b> officer." in text


def test_stats_list_each_cameras_share(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": TWO_CAMERAS}, headers=agent_headers)
    # One plate passes both cameras; the alley also sees a face and a police car.
    for camera in ("front-gate", "front-gate", "side-alley"):
        seen(client, agent_headers, 0, plate="ABC123", camera=camera)
    seen(client, agent_headers, 1, plate="XYZ789")
    seen(client, agent_headers, 0, face=True, camera="side-alley")
    _police(client, agent_headers, 0, camera="side-alley")
    noon = datetime.now(tz=localtime.zone()).strftime("%Y-%m-%d 12:00")

    text = anon.get("/stats?days=7").text
    rows = text.split("<h2>By camera</h2>")[1].split("</table>")[0]
    cells = [
        " ".join(row.split()).replace("> <", "><")
        for row in rows.split("<tr>")[2:]  # after the header row
    ]
    num = '<td class="num">{}</td>'
    gate = "".join(num.format(n) for n in (3, 0, 2, 0))
    alley = "".join(num.format(n) for n in (2, 1, 1, 1))
    # The busiest camera first; ABC123 counts once for each camera it passed.
    assert cells[0].startswith(f'<td><a href="/camera/front-gate">Front gate</a></td>{gate}')
    assert cells[1].startswith(f'<td><a href="/camera/side-alley">Side alley</a></td>{alley}')
    assert f"<td>{noon}</td>" in cells[1]
    assert _number(text, "unique license plates") == 2
    # A visitor is told a camera's name and no more: not where it is.
    assert "Eleonore at Camp" not in text
