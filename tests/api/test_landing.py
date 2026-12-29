"""Tests for the explanation page: what a visitor sees first, and at /about."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import cast

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text as sql
from sqlalchemy.orm import Session

from api import about
from api.kept import NotCountedError
from api.models import Camera, Identity
from tests.api.helpers import new_identity, seen
from tests.api.test_agent_api import CAMERAS


def _tile(page: str, caption: str) -> int:
    """The number above a caption in the row of counts."""
    before = page.split(f'<div class="k">{caption}</div>', maxsplit=1)[0]
    return int(before.rsplit('<div class="n">', 1)[1].split("<")[0])


def test_a_visitor_lands_on_the_explanation(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    # One plate on three days, one once, one hidden; a named face on two days, a stranger.
    for days_ago in (0, 1, 3):
        seen(client, agent_headers, days_ago, plate="ABC123")
    seen(client, agent_headers, 0, plate="XYZ789")
    seen(client, agent_headers, 0, plate="HIDE1")
    seen(client, agent_headers, 2, plate="HIDE1")
    client.post("/plate/HIDE1/rule", data={"kind": "ignore"}, follow_redirects=False)
    pat = new_identity(client, first_name="Pat")
    for days_ago in (0, 2):
        face = seen(client, agent_headers, days_ago, face=True)
        client.post(f"/face/{face}/assign", data={"identity_id": pat})
    seen(client, agent_headers, 0, face=True)

    page = anon.get("/")
    assert page.status_code == 200
    text = page.text
    assert "<title>About · lechuza</title>" in text
    assert "A camera in New Orleans logs where police and other law enforcement are seen." in text
    assert "The camera logs every face and license plate it can read, so that" in text
    assert "is not shown to visitors." in text
    assert "age or gender" not in text  # the page no longer speaks of age
    assert "Latest events" not in text  # the navigation page is for accounts
    # The same counts as the stats page, over the same 30 days.
    assert _tile(text, "sightings logged") == 7
    assert _tile(text, "different license plates") == 2
    assert _tile(text, "different faces") == 2
    assert _tile(text, "plates back on another day") == 1
    assert _tile(text, "faces back on another day") == 1
    assert "1 plate and 1 face came back on more than one day" in text
    # The counts name nobody: no plate and no person is an example on a page for everyone.
    assert "ABC123" not in text
    assert f"/identity/{pat}" not in text
    assert "HIDE1" not in text
    # It says what a visitor is shown, and that the rest is still collected.
    assert "Visitors are shown police and other law enforcement, and nobody else." in text
    assert "Every other plate and face is still read and stored" in text
    # What is kept: the camera's own retention, and no address.
    assert "A sighting recorded now is deleted, with its pictures, after 7 days." in text
    assert "Eleonore at Camp" not in text
    for href in ("/timeline", "/map", "/stats", "/about"):
        assert f'href="{href}"' in text, href
    # No tile leads a visitor to every plate or every face.
    for href in ("/timeline?kind=plate", "/timeline?kind=person"):
        assert f'href="{href}' not in text, href
    # Each claim about someone else's system links its source.
    assert 'href="https://www.flocksafety.com/blog/' in text
    assert 'href="https://www.axios.com/local/new-orleans/2025/05/19/' in text


def test_about_is_the_same_page_for_everyone_and_accounts_keep_navigation(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    seen(client, agent_headers, 0, plate="ABC123")
    headline = "A camera in New Orleans"
    assert headline in anon.get("/about").text
    assert headline in client.get("/about").text
    home = client.get("/").text
    assert headline not in home
    assert "Latest events" in home
    assert 'href="/about"' in home  # the header links the explanation from every page


def test_about_states_how_long_an_unnamed_face_is_kept_only_when_faces_are_grouped(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    off = anon.get("/about").text
    assert "The measurements of a face that matches no one on file are not kept." in off
    assert "is forgotten" not in off
    assert "hot list" not in off  # no unnamed face is on file to be put on one
    switched = client.post(
        "/cameras/front-gate/cluster", data={"enabled": "1"}, follow_redirects=False
    )
    assert switched.status_code == 303
    on = anon.get("/about").text
    assert "An unnamed face is forgotten 7 days after it was last seen" in on
    # The one exception to the days above: the worker does not purge a listed face.
    assert (
        "An unnamed face an administrator has put on a hot list, to be alerted when a camera"
        " sees it again, is kept for as long as it is on the list." in on
    )
    assert "later sightings of that face are filed under the same label" in on


def _switch(client: httpx.Client, action: str, on: bool) -> None:
    done = client.post(
        f"/cameras/front-gate/{action}",
        data={"enabled": "1" if on else "0"},
        follow_redirects=False,
    )
    assert done.status_code == 303


def test_about_keeps_the_claim_for_faces_labeled_before_grouping_was_switched_off(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _switch(client, "cluster", on=True)
    # The worker labeled a face while grouping was on; it matches and renews it from then on.
    with app.state.sessions() as session, session.begin():
        session.add(
            Identity(
                id=uuid.uuid7(), kind="auto", expires_at=datetime.now(tz=UTC) + timedelta(days=7)
            )
        )
    _switch(client, "cluster", on=False)
    page = anon.get("/about").text
    assert "Faces that were given a label earlier" in page
    assert "An unnamed face that was given a label earlier is forgotten 7 days after" in page
    assert "The measurements of a new face that matches no one on file are not kept." in page


def test_about_says_some_cameras_when_only_some_group_faces(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    cameras = [*CAMERAS, {**CAMERAS[0], "id": "back-gate", "name": "Back gate"}]
    client.post("/v1/agent/heartbeat", json={"cameras": cameras}, headers=agent_headers)
    _switch(client, "cluster", on=True)
    page = anon.get("/about").text
    assert "On some of the cameras, a face the system has not seen gets a label" in page
    assert "An unnamed face that was given a label is forgotten 7 days after" in page
    # A camera that is switched off no longer speaks for the site.
    _switch(client, "enabled", on=False)
    page = anon.get("/about").text
    assert "The measurements of a face that matches no one on file are not kept." in page
    assert "gets a label" not in page
    assert "This site has 1 camera running now." in page


def test_about_names_no_most_seen_plate_when_none_came_back_on_another_day(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    for _ in range(3):
        seen(client, agent_headers, 0, plate="ABC123")
    page = anon.get("/about").text
    assert "0 plates and 0 faces came back on more than one day" in page
    assert "seen on the most days" not in page
    assert "ABC123" not in page


def test_about_does_not_say_sightings_are_deleted_when_expired_ones_are_still_on_file(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    seen(client, agent_headers, 0, plate="ABC123")
    assert "after 7 days." in anon.get("/about").text
    # Nothing has purged a sighting three days past its date, so the page stops saying so.
    overdue = datetime.now(tz=UTC) - timedelta(days=3)
    seen(client, agent_headers, 10, plate="OLD111", expires_at=overdue)
    _switch(client, "enabled", on=True)  # any change through the pages has the page recount
    assert "is deleted" not in anon.get("/about").text


def test_about_counts_once_for_many_visitors_and_again_after_a_change(
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    for days_ago in (0, 1):
        event_id = seen(client, agent_headers, days_ago, plate="ABC123")
    counted = []
    count = about.figures
    monkeypatch.setattr(about, "figures", lambda session: counted.append(1) or count(session))
    repeats = "1 plate and 0 faces came back on more than one day"
    for path in ("/", "/about", "/"):
        assert repeats in anon.get(path).text
    assert len(counted) == 1
    # A verdict or a tag changes nothing the counts are made from, so they are kept.
    for path, form in (
        ("/label", {"event_id": event_id, "verdict": "correct"}),
        ("/tags/add", {"kind": "plate", "target": "ABC123", "names": "delivery"}),
    ):
        assert client.post(path, data=form, follow_redirects=False).status_code == 303
    assert repeats in anon.get("/").text
    assert len(counted) == 1
    # Hiding a plate takes it out of the counts at once, not when they are next due.
    client.post("/plate/ABC123/rule", data={"kind": "ignore"}, follow_redirects=False)
    assert "came back on more than one day" not in anon.get("/").text
    assert len(counted) == 2
    # A visitor's attempt changes nothing, so it does not cost a recount.
    refused = anon.post("/plate/XYZ789/rule", data={"kind": "ignore"}, follow_redirects=False)
    assert refused.status_code == 303
    assert refused.headers["location"].startswith("/login")
    assert anon.get("/").status_code == 200
    assert len(counted) == 2


def test_about_says_labeled_faces_are_kept_while_no_camera_is_running(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    _switch(client, "cluster", on=True)
    with app.state.sessions() as session, session.begin():
        session.add(
            Identity(
                id=uuid.uuid7(), kind="auto", expires_at=datetime.now(tz=UTC) + timedelta(days=7)
            )
        )
    # The camera is switched off; the faces it labeled stay on file until they are forgotten.
    _switch(client, "enabled", on=False)
    page = anon.get("/about").text
    assert "An unnamed face that was given a label earlier is forgotten 7 days after" in page
    assert "are not kept" not in page
    assert "listed as unknown" not in page


def test_about_is_served_without_its_counts_when_they_cannot_be_had(
    client: httpx.Client,
    anon: httpx.Client,
    agent_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=agent_headers)
    for days_ago in (0, 1):
        seen(client, agent_headers, days_ago, plate="ABC123")
    failed = []

    def fail(session: Session) -> about.Figures:
        failed.append(1)
        session.execute(sql("select no_such_column"))  # leaves the transaction unusable
        raise AssertionError

    monkeypatch.setattr(about, "figures", fail)
    for path in ("/", "/about"):  # the request that counts, then one refused while it may not
        page = anon.get(path)
        assert page.status_code == 200
        assert "lechuza is a working surveillance system" in page.text
        assert "A camera in New Orleans logs" in page.text  # read from the cameras
        # Nothing that rests on the counts, or on what they found on file.
        assert "sightings logged" not in page.text
        assert "came back on more than one day" not in page.text
        assert "ABC123" not in page.text
        assert "is deleted" not in page.text
        assert "are not kept" not in page.text
    assert len(failed) == 1  # the failed count is not run again for the next visitor


def test_about_without_cameras_or_sightings_makes_no_claims_about_them(
    anon: httpx.Client,
) -> None:
    page = anon.get("/")
    assert page.status_code == 200
    assert "lechuza is a working surveillance system" in page.text
    assert "A camera on a street can log where police and other law enforcement are seen." in (
        page.text
    )
    assert "in New Orleans log" not in page.text
    assert "it can read, so that" not in page.text
    assert "This site has" not in page.text
    assert "lechuza works with security cameras that stream video over RTSP" in page.text
    assert "and with Google Nest and Ring cameras" in page.text
    assert "such as Blink, cannot be added." in page.text
    assert "sightings logged" not in page.text
    assert "is deleted" not in page.text
    assert "came back on more than one day" not in page.text


def test_about_names_only_what_the_running_cameras_read(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    faces_only = [{**CAMERAS[0], "analytics_alpr": False}]
    client.post("/v1/agent/heartbeat", json={"cameras": faces_only}, headers=agent_headers)
    page = anon.get("/about").text
    assert "The camera logs every face it can read, so that" in page
    assert "None of the cameras here reads plates at the moment." in page
    assert "Here it records the plate" not in page
    plates_only = [{**CAMERAS[0], "analytics_face": False}]
    client.post("/v1/agent/heartbeat", json={"cameras": plates_only}, headers=agent_headers)
    page = anon.get("/about").text
    assert "The camera logs every license plate it can read, so that" in page
    assert "None of the cameras here checks faces at the moment." in page
    assert "listed as unknown" not in page
    assert "Here it checks whether each person" not in page


def test_about_counts_only_cameras_heard_from_lately(
    app: FastAPI, client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    cameras = [*CAMERAS, {**CAMERAS[0], "id": "back-gate", "name": "Back gate"}]
    client.post("/v1/agent/heartbeat", json={"cameras": cameras}, headers=agent_headers)
    assert "This site has 2 cameras running now." in anon.get("/about").text
    with app.state.sessions() as session, session.begin():
        gone = session.get(Camera, "back-gate")
        assert gone is not None
        gone.last_seen_at = datetime.now(tz=UTC) - timedelta(days=14)
    page = anon.get("/about").text
    assert "This site has 1 camera running now." in page
    assert "A camera in New Orleans logs" in page


def _figures(n: int) -> about.Figures:
    return cast("about.Figures", n)


def test_figures_counted_before_a_change_are_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = about.FiguresCache()
    counts = iter(range(10))

    def count(_session: Session) -> about.Figures:
        n = next(counts)
        if n == 0:
            cache.clear()  # an administrator hides a plate while this count runs
        return _figures(n)

    monkeypatch.setattr(about, "figures", count)
    session = cast("Session", None)
    assert cache.get(session) == _figures(0)  # the request that counted still gets its figures
    assert cache.get(session) == _figures(1)  # but they were not kept
    assert cache.get(session) == _figures(1)


def test_one_request_counts_while_the_others_serve_the_old_figures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    cache = about.FiguresCache(fresh_s=10, clock=lambda: now[0])
    session = cast("Session", None)
    counted: list[int] = []
    served_meanwhile: list[about.Figures] = []

    def count(session: Session) -> about.Figures:
        counted.append(1)
        if len(counted) == 2:
            served_meanwhile.append(cache.get(session))  # another visitor during the recount
        return _figures(len(counted))

    monkeypatch.setattr(about, "figures", count)
    assert cache.get(session) == _figures(1)
    now[0] = 11.0
    assert cache.get(session) == _figures(2)
    assert served_meanwhile == [_figures(1)]
    assert len(counted) == 2


def test_a_request_with_old_figures_to_serve_does_not_wait_for_the_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    cache = about.FiguresCache(fresh_s=10, wait_s=30, waiters=1, clock=lambda: now[0])
    session = cast("Session", None)
    counting, counted = threading.Event(), threading.Event()

    def count(_session: Session) -> about.Figures:
        if now[0]:
            counting.set()
            assert counted.wait(10)
        return _figures(int(now[0]))

    monkeypatch.setattr(about, "figures", count)
    assert cache.get(session) == _figures(0)
    now[0] = 11.0
    with ThreadPoolExecutor(1) as pool:
        recount = pool.submit(cache.get, session)
        assert counting.wait(10)
        # Neither held up for the count nor refused, however many arrive.
        assert [cache.get(session) for _ in range(3)] == [_figures(0)] * 3
        counted.set()
        assert recount.result(10) == _figures(11)
    assert cache.get(session) == _figures(11)


def test_a_failed_count_is_not_tried_again_until_the_retry_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    cache = about.FiguresCache(fresh_s=10, retry_s=30, clock=lambda: now[0])
    session = cast("Session", None)
    counted: list[int] = []

    def count(_session: Session) -> about.Figures:
        counted.append(1)
        if len(counted) in (2, 3):
            raise TimeoutError
        return _figures(len(counted))

    monkeypatch.setattr(about, "figures", count)
    assert cache.get(session) == _figures(1)
    now[0] = 11.0
    with pytest.raises(TimeoutError):
        cache.get(session)
    assert cache.get(session) == _figures(1)  # the old figures, without counting again
    assert len(counted) == 2
    cache.clear()  # a change: the old figures may name what is now hidden
    with pytest.raises(NotCountedError):
        cache.get(session)
    assert len(counted) == 2
    now[0] = 42.0
    with pytest.raises(TimeoutError):
        cache.get(session)
    now[0] = 73.0
    assert cache.get(session) == _figures(4)


def test_with_no_figures_to_serve_a_request_does_not_wait_long_for_a_slow_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = about.FiguresCache(wait_s=0.01)
    session = cast("Session", None)
    refused: list[int] = []

    def count(session: Session) -> about.Figures:
        if not refused:
            with pytest.raises(NotCountedError):
                cache.get(session)  # another visitor during the first count
            refused.append(1)
        return _figures(1)

    monkeypatch.setattr(about, "figures", count)
    assert cache.get(session) == _figures(1)
    assert refused == [1]
    assert cache.get(session) == _figures(1)
