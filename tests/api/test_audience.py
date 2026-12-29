"""Tests for who is shown what: a visitor the police at work, an account more, an admin all."""

# pylint: disable=redefined-outer-name,unused-import
from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from api import police as police_rules
from api.audience import Audience, of
from api.models import User
from tests.api.helpers import new_identity, seen
from tests.api.test_agent_api import CAMERAS, EVENT
from tests.api.test_police import _police_event, _tag_plate
from tests.api.test_police_personnel import FACE_VERDICT, _face, _label, _officer

PRESTIGE = {
    "fop": "FRATERNAL ORDER OF POLICE",
    "law_officer": "LAW ENFORCEMENT OFFICER",
    "retired_law_officer": "RETIRED LAW OFFICER",
    "fallen_officer": "GONE BUT NOT FORGOTTEN",
    "k9s4cops": "SUPPORTING LAW ENFORCEMENT K9 UNITS",
}
"""The prestige plates sold for an officer's own vehicle, by kind, with the legend on each."""


def _just_now() -> datetime:
    """A moment ago: inside a visitor's 30 days, and before the map's period ends."""
    return datetime.now(tz=UTC) - timedelta(minutes=5)


def _heartbeat(client: httpx.Client, headers: dict[str, str]) -> None:
    assert client.post("/v1/agent/heartbeat", json={"cameras": CAMERAS}, headers=headers).is_success


def _plate(
    client: httpx.Client,
    headers: dict[str, str],
    plate: str,
    *,
    kind: str = "",
    hit: bool = False,
) -> str:
    """Report a plate a moment ago; returns the sighting's id.

    ``kind`` is the government plate series the edge read on it and counts as
    police, and ``hit`` puts it on the ``stolen`` hot list.
    """
    at = _just_now()
    event_id = str(uuid.uuid7())
    body: dict[str, object] = {
        **EVENT,
        "event_id": event_id,
        "started_at": at.isoformat(),
        "ended_at": (at + timedelta(seconds=3)).isoformat(),
        "plate": {**EVENT["plate"], "text": plate, "normalized": plate},  # type: ignore[dict-item]
        "reads": [],
        "hotlist_hits": [],
    }
    if hit:
        body["hotlist_hits"] = [
            {"hotlist": "stolen", "plate": plate, "normalized": plate, "note": "", "channels": []}
        ]
    if kind:
        legend = PRESTIGE.get(kind, "STATE POLICE")
        body["plate_class"] = {
            "kind": kind,
            "legend": legend,
            "evidence": "legend",
            "confidence": 0.93,
            "serial_fits": True,
            "police": True,
            "reads": [{"text": legend, "confidence": 0.93}],
        }
    assert client.post("/v1/agent/events", json=body, headers=headers).status_code == 201
    return event_id


def _listed(http: httpx.Client, url: str, *events: str) -> set[str]:
    """Which of ``events`` have a card on a timeline or search page."""
    page = http.get(url).text
    return {event for event in events if f'id="{event}"' in page}


def _attach(client: httpx.Client, face: str, identity: str) -> None:
    attached = client.post(
        f"/face/{face}/assign", data={"identity_id": identity}, follow_redirects=False
    )
    assert attached.status_code == 303


def _tag_person(client: httpx.Client, identity: str, names: str) -> None:
    tagged = client.post(
        "/tags/add",
        data={"kind": "identity", "target": identity, "names": names},
        follow_redirects=False,
    )
    assert tagged.status_code == 303


def test_the_audience_follows_the_account() -> None:
    assert of(None) is Audience.VISITOR
    assert of(User(username="viewer", password_hash="", role="user")) is Audience.USER
    assert of(User(username="admin", password_hash="", role="admin")) is Audience.ADMIN


def test_a_visitor_is_shown_the_police_and_no_other_plate_or_face(
    client: httpx.Client, anon: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _heartbeat(client, agent_headers)
    car = _plate(client, agent_headers, "XYZ789")
    face = seen(client, agent_headers, 0, face=True, at=_just_now())
    cruiser = _police_event(client, agent_headers, at=_just_now())
    everything = (car, face, cruiser)

    for view in ("", "&kind=plate", "&kind=person", "&kind=vehicle", "&kind=police"):
        for url in (f"/timeline?show=all{view}", f"/camera/front-gate?show=all{view}"):
            assert _listed(anon, url, *everything) <= {cruiser}, url
    assert _listed(anon, "/timeline", *everything) == {cruiser}
    assert _listed(client, "/timeline", *everything) == set(everything)

    # A sighting a visitor is not shown does not open by its link, and neither do its pictures.
    for private in (car, face):
        assert anon.get(f"/event/{private}").status_code == 404
        for name in ("plate.jpg", "frame.jpg", "annotated.jpg", "thumb.jpg"):
            assert anon.get(f"/img/{private}/{name}").status_code == 404, name
        assert client.get(f"/event/{private}").status_code == 200
    assert anon.get(f"/event/{cruiser}").status_code == 200

    # A plate that is not a police plate looks like one the cameras never read.
    plate_page = anon.get("/plate/XYZ789").text
    assert "Never seen." in plate_page
    assert car not in plate_page
    assert car in client.get("/plate/XYZ789").text
    assert "XYZ789" not in anon.get("/camera/front-gate/plates").text
    assert "XYZ789" in client.get("/camera/front-gate/plates").text
    # Nor does the search find it, whole or in part.
    for query in ("XYZ789", "XYZ", "X?Z7*"):
        assert "Nothing matches" in anon.get("/search", params={"q": query}).text, query
    assert car in client.get("/search", params={"q": "XYZ789"}).text
    # The page says what it is leaving out.
    assert "Only police and other law enforcement are shown here" in anon.get("/timeline").text
    assert "Only police and other law enforcement" not in client.get("/timeline").text


def test_nobody_but_an_admin_can_look_up_a_person_who_is_not_police(
    client: httpx.Client, anon: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _heartbeat(client, agent_headers)
    pat = new_identity(client, first_name="Pat", last_name="Roe", nicknames="Patty")
    face = seen(client, agent_headers, 0, face=True, at=_just_now())
    _attach(client, face, pat)
    stranger = seen(client, agent_headers, 0, face=True, at=_just_now())

    for reader in (anon, viewer):
        for query in ("roe", "patty", "pat roe"):
            assert "Nothing matches" in reader.get("/search", params={"q": query}).text, query
        gallery = reader.get("/identities").text
        assert pat not in gallery
        assert stranger not in gallery  # a face nobody claims is an admin's too
        assert reader.get(f"/identity/{pat}").status_code == 404
        for private in (face, stranger):
            assert reader.get(f"/event/{private}").status_code == 404
            assert reader.get(f"/img/{private}/plate.jpg").status_code == 404
        assert _listed(reader, "/timeline?kind=person", face, stranger) == set()
    assert face in client.get("/search", params={"q": "roe"}).text
    gallery = client.get("/identities").text
    assert pat in gallery
    assert stranger in gallery


def test_an_account_is_shown_the_police_and_the_plate_hot_list_hits(
    client: httpx.Client, anon: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _heartbeat(client, agent_headers)
    car = _plate(client, agent_headers, "XYZ789")
    hit = _plate(client, agent_headers, "HXT777", hit=True)
    cruiser = _police_event(client, agent_headers, at=_just_now())
    everything = (car, hit, cruiser)

    assert _listed(viewer, "/timeline", *everything) == {hit, cruiser}
    assert _listed(viewer, "/timeline?kind=plate", *everything) == {hit}
    assert _listed(viewer, "/timeline?kind=police", *everything) == {cruiser}
    assert viewer.get(f"/event/{hit}").status_code == 200
    assert viewer.get(f"/event/{car}").status_code == 404
    assert viewer.get(f"/img/{car}/plate.jpg").status_code == 404
    assert hit in viewer.get("/search", params={"q": "HXT777"}).text
    assert "Nothing matches" in viewer.get("/search", params={"q": "XYZ789"}).text
    assert "Never seen." in viewer.get("/plate/XYZ789").text
    assert hit in viewer.get("/plate/HXT777").text
    home = viewer.get("/").text
    assert f"/event/{hit}" in home
    assert f"/event/{cruiser}" in home
    assert f"/event/{car}" not in home
    assert "HXT777" in viewer.get("/hits").text
    # The hot list is an account's: a visitor is shown neither the hit nor its plate.
    assert _listed(anon, "/timeline", *everything) == {cruiser}
    assert anon.get(f"/event/{hit}").status_code == 404
    assert "Never seen." in anon.get("/plate/HXT777").text
    assert "Nothing matches" in anon.get("/search", params={"q": "HXT777"}).text


def test_plate_rules_are_for_admins(
    client: httpx.Client, anon: httpx.Client, viewer: httpx.Client
) -> None:
    client.post("/plate/XYZ789/rule", data={"kind": "ignore"}, follow_redirects=False)
    assert "XYZ789" in client.get("/plates").text
    assert viewer.get("/plates").status_code == 403
    assert anon.get("/plates", follow_redirects=False).status_code == 303
    assert 'href="/plates"' in client.get("/").text
    assert 'href="/plates"' not in viewer.get("/").text


def test_the_prestige_plate_reasons_are_the_officer_plates() -> None:
    govplates = pytest.importorskip("vision.govplates")
    officers = {police_rules.GOVERNMENT_PLATES[p.kind][0] for p in govplates.OFFICER_PLATES}
    # A plate series added for officers' own vehicles must be kept off the public pages too.
    assert officers == police_rules.PERSONAL_PLATE_REASONS
    assert set(PRESTIGE) == {p.kind for p in govplates.OFFICER_PLATES}


@pytest.mark.parametrize("kind", sorted(PRESTIGE))
def test_an_officers_own_vehicle_is_never_shown_to_a_visitor(
    client: httpx.Client,
    anon: httpx.Client,
    viewer: httpx.Client,
    agent_headers: dict[str, str],
    kind: str,
) -> None:
    _heartbeat(client, agent_headers)
    own = _plate(client, agent_headers, "FP1234", kind=kind)
    trooper = _plate(client, agent_headers, "A123", kind="state_police")
    tag = police_rules.GOVERNMENT_PLATES[kind][2]

    # It is a police sighting for accounts, as a State Police plate's is.
    for account in (client, viewer):
        assert _listed(account, "/timeline?kind=police", own, trooper) == {own, trooper}
        assert _listed(account, "/timeline?kind=police&who=plates", own, trooper) == {own, trooper}
        assert account.get(f"/event/{own}").status_code == 200
        assert own in account.get("/plate/FP1234").text
        assert f"/event/{own}" in account.get(f"/tag/{tag}").text
        found = account.get("/map/sightings?subject=police").json()
        assert found["total"] == 2

    # A visitor is shown the marked unit and nothing of the private car.
    for url in ("/timeline", "/timeline?kind=police", "/timeline?kind=plate", "/camera/front-gate"):
        assert _listed(anon, url, own, trooper) == {trooper}, url
    assert anon.get(f"/event/{own}").status_code == 404
    assert anon.get(f"/img/{own}/plate.jpg").status_code == 404
    assert "Never seen." in anon.get("/plate/FP1234").text
    assert "Nothing matches" in anon.get("/search", params={"q": "FP1234"}).text
    assert "FP1234" not in anon.get("/camera/front-gate/plates").text
    for page in ("/tag/police", f"/tag/{tag}", "/tags"):
        text_ = anon.get(page).text
        assert own not in text_, page
        assert "FP1234" not in text_, page
    assert tag not in anon.get("/tags").text
    found = anon.get("/map/sightings?subject=police").json()
    assert found["total"] == 1
    assert "FP1234" not in str(found)
    # Nor is it in the public count of police sightings.
    stats = anon.get("/stats?days=7").text
    assert '<div class="n">1</div><div class="k">police sightings</div>' in stats

    # Tagging the plate police by hand does not publish it: its legend says whose car it is.
    _tag_plate(client, "FP1234", "police")
    assert _listed(anon, "/timeline?kind=police", own, trooper) == {trooper}
    again = _plate(client, agent_headers, "FP1234", kind=kind)
    assert anon.get(f"/event/{again}").status_code == 404


def test_a_person_tagged_police_is_shown_out_of_uniform_to_accounts_only(
    client: httpx.Client, anon: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _heartbeat(client, agent_headers)
    officer = _officer(client, agent_headers)
    on_duty = _face(client, agent_headers, {**FACE_VERDICT, "person_event": officer})
    pat = new_identity(client, first_name="Pat")
    _attach(client, on_duty, pat)
    assert _label(client, on_duty, "police").status_code == 303  # Pat now carries the police tag
    off_duty = seen(client, agent_headers, 0, face=True, at=_just_now())
    _attach(client, off_duty, pat)
    stranger = seen(client, agent_headers, 0, face=True, at=_just_now())
    faces = (on_duty, off_duty, stranger)

    # A visitor is shown the face seen in uniform, and the person by that sighting alone.
    for url in ("/timeline", "/timeline?kind=police", "/timeline?kind=police&who=people"):
        assert _listed(anon, url, *faces) == {on_duty}, url
    assert _listed(anon, "/timeline?kind=person", *faces) == {on_duty}
    assert anon.get(f"/event/{off_duty}").status_code == 404
    assert anon.get(f"/img/{off_duty}/plate.jpg").status_code == 404
    page = anon.get(f"/identity/{pat}").text
    assert f"/event/{on_duty}" in page
    assert f"/event/{off_duty}" not in page
    assert "· 1 sighting ·" in page
    assert off_duty not in anon.get("/identities").text
    assert off_duty not in anon.get("/search", params={"q": "pat"}).text
    found = anon.get("/map/sightings?subject=police").json()
    assert off_duty not in str(found)

    # An account is shown both as police sightings; a stranger's face stays an admin's.
    for account in (viewer, client):
        for url in ("/timeline?kind=police", "/timeline?kind=police&who=people"):
            assert _listed(account, url, *faces) == {on_duty, off_duty}, url
        assert _listed(account, "/timeline?kind=police&who=vehicles", *faces) == set()
        assert account.get(f"/event/{off_duty}").status_code == 200
        page = account.get(f"/identity/{pat}").text
        assert f"/event/{on_duty}" in page
        assert f"/event/{off_duty}" in page
        found = account.get("/map/sightings?subject=police&days=1").json()
        assert off_duty in str(found)
    assert _listed(viewer, "/timeline", *faces) == {on_duty, off_duty}
    assert viewer.get(f"/event/{stranger}").status_code == 404
    assert _listed(client, "/timeline", *faces) == set(faces)

    # Hidden, the person is gone for a visitor and still there for an account.
    client.post(f"/identity/{pat}/hidden", data={"hidden": "true"})
    assert anon.get(f"/identity/{pat}").status_code == 404
    assert pat not in anon.get("/identities").text
    assert anon.get(f"/event/{on_duty}").status_code == 404
    assert viewer.get(f"/identity/{pat}").status_code == 200


def test_a_face_hot_list_is_for_admins_only(
    client: httpx.Client, anon: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _heartbeat(client, agent_headers)
    pat = new_identity(client, first_name="Pat")
    face = seen(client, agent_headers, 0, face=True, at=_just_now())
    _attach(client, face, pat)
    other = seen(client, agent_headers, 0, face=True, at=_just_now())
    assert "Face hot list hits · 0" in client.get("/hits").text

    # Only an admin can put someone on a list.
    assert viewer.post(f"/identity/{pat}", data={"hotlist": "zeta"}).status_code == 403
    assert (
        anon.post(f"/identity/{pat}", data={"hotlist": "zeta"}, follow_redirects=False)
        .headers["location"]
        .startswith("/login")
    )
    assert "Face hot list hits · 0" in client.get("/hits").text
    saved = client.post(f"/identity/{pat}", data={"hotlist": " zeta "}, follow_redirects=False)
    assert saved.status_code == 303

    hits = client.get("/hits").text
    assert "Face hot list hits · 1" in hits
    assert f"/event/{face}" in hits
    assert f"/event/{other}" not in hits
    assert '<span class="badge hit">zeta</span>' in hits
    home = client.get("/").text
    assert "Latest face hot list hits" in home
    assert f"/identity/{pat}" in home
    assert "hot list: zeta" in client.get("/identities").text
    assert 'name="hotlist" value="zeta"' in client.get(f"/identity/{pat}").text
    # The rest of the profile is untouched by a save that names only the list.
    assert 'name="first_name" value="Pat"' in client.get(f"/identity/{pat}").text

    # Nobody else is shown the hit, the list or the person.
    account_hits = viewer.get("/hits").text
    assert "Face hot list" not in account_hits
    assert face not in account_hits
    assert "Latest face hot list hits" not in viewer.get("/").text
    for reader in (viewer, anon):
        assert reader.get(f"/event/{face}").status_code == 404
        assert reader.get(f"/identity/{pat}").status_code == 404
        assert "zeta" not in reader.get("/identities").text
        assert _listed(reader, "/timeline", face) == set()
    # Even for a person others may open, a police person, the list is not named to them.
    _tag_person(client, pat, "police")
    for reader in (viewer, anon):
        page = reader.get(f"/identity/{pat}")
        assert page.status_code == 200
        assert "zeta" not in page.text
        assert 'name="hotlist"' not in page.text
        assert "zeta" not in reader.get("/identities").text

    # Off the list, their sightings are off the page.
    client.post(f"/identity/{pat}", data={"hotlist": ""}, follow_redirects=False)
    assert "Face hot list hits · 0" in client.get("/hits").text


def test_only_an_admin_maps_a_plate_or_a_person(
    client: httpx.Client, anon: httpx.Client, viewer: httpx.Client, agent_headers: dict[str, str]
) -> None:
    _heartbeat(client, agent_headers)
    _plate(client, agent_headers, "XYZ789")
    _police_event(client, agent_headers, at=_just_now())
    for reader in (anon, viewer):
        found = reader.get("/map/sightings?subject=plate&q=XYZ789&exact=1").json()
        assert (found["subject"], found["total"]) == ("police", 1)
        assert "XYZ789" not in str(found)
        assert "Only the police are mapped here" in reader.get("/map").text
    found = client.get("/map/sightings?subject=plate&q=XYZ789&exact=1").json()
    assert (found["subject"], found["total"]) == ("plate", 1)


@pytest.fixture
def alembic_cfg(database_url: str) -> Iterator[Config]:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.downgrade(cfg, "base")
    yield cfg
    command.downgrade(cfg, "base")


def test_migration_0031_adds_an_empty_face_hot_list_and_takes_it_away(
    alembic_cfg: Config, database_url: str
) -> None:
    command.upgrade(alembic_cfg, "0030")
    engine = create_engine(database_url)
    identity = uuid.uuid7()
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO identity (id) VALUES (:id)"), {"id": identity})

    command.upgrade(alembic_cfg, "0031")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT hotlist FROM identity")).scalar() == ""

    command.downgrade(alembic_cfg, "0030")
    with engine.connect() as conn:
        columns = conn.execute(
            text("SELECT column_name FROM information_schema.columns WHERE table_name = 'identity'")
        ).scalars()
        assert "hotlist" not in set(columns)
        assert conn.execute(text("SELECT count(*) FROM identity")).scalar() == 1
    engine.dispose()
