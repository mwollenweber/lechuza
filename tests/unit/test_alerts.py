"""Tests for alert delivery: hot list hits and police vehicles over every channel."""

# pylint: disable=unused-argument

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import ClassVar

import httpx
import pytest

from edge.alerts import (
    Alert,
    AlertDispatcher,
    EmailSender,
    FaceAlert,
    FaceHitAlerts,
    Notification,
    PoliceAlert,
    SlackSender,
    WebhookSender,
    alert_fields,
)


def _alert(tmp_path: Path) -> Alert:
    return Alert(
        hotlist="stolen",
        note="reported 2026-11-01",
        plate="995GXB",
        matched_plate="995 GXB",
        camera_id="front",
        camera_name="Front gate",
        location="Eleonore St at Camp St",
        seen_at="2026-11-04T20:00:00+00:00",
        event_id="e1",
        confidence=0.91,
        plate_image=tmp_path / "plate.jpg",
    )


def _police(tmp_path: Path, **fields: object) -> PoliceAlert:
    values: dict[str, object] = {
        "camera_id": "front",
        "camera_name": "Front gate",
        "location": "Eleonore St at Camp St",
        "seen_at": "2026-12-04T15:00:00+00:00",
        "event_id": "e2",
        "score": 0.93,
        "reason": "markings",
        "markings": ("NOPD", "POLICE"),
        "label": "car",
        "url": "https://lechuza.test/event/e2",
        "vehicle_image": tmp_path / "vehicle.jpg",
    }
    values.update(fields)
    return PoliceAlert(**values)  # type: ignore[arg-type]


def test_slack_sender_posts_text_and_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content))
        return httpx.Response(200, text="ok")

    monkeypatch.setenv("SLACK_URL", "https://hooks.slack.test/abc")
    sender = SlackSender("SLACK_URL", client=httpx.Client(transport=httpx.MockTransport(handler)))
    sender.send(_alert(tmp_path))
    assert "995GXB" in str(received[0]["text"])
    assert "Front gate" in str(received[0]["text"])
    assert "stolen" in str(received[0]["text"])


def test_webhook_sender_posts_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content))
        assert request.headers["x-lechuza-event"] == "hotlist.hit"
        return httpx.Response(204)

    monkeypatch.setenv("HOOK_URL", "https://example.test/hook")
    sender = WebhookSender("HOOK_URL", client=httpx.Client(transport=httpx.MockTransport(handler)))
    sender.send(_alert(tmp_path))
    assert received[0]["plate"] == "995GXB"
    assert received[0]["camera"] == {
        "id": "front",
        "name": "Front gate",
        "location": "Eleonore St at Camp St",
    }
    assert received[0]["hotlist"] == "stolen"


def test_police_alert_names_the_camera_evidence_score_and_link(tmp_path: Path) -> None:
    alert = _police(tmp_path)
    assert alert.summary() == (
        "Police vehicle (NOPD, POLICE) seen at Front gate (Eleonore St at Camp St) "
        "on 2026-12-04T15:00:00+00:00"
    )
    assert alert.details() == [
        "Score 0.93 from markings; car",
        "https://lechuza.test/event/e2",
    ]
    assert alert.subject() == "police vehicle: NOPD, POLICE"
    assert alert.event_type == "police.vehicle"
    assert alert.image == tmp_path / "vehicle.jpg"
    assert alert_fields(alert)["markings"] == ("NOPD", "POLICE")

    lights = _police(tmp_path, markings=(), reason="lights", label="truck", url="", suppressed=3)
    assert "flashing blue lights" in lights.summary()
    assert lights.subject() == "police vehicle: flashing blue lights"
    assert lights.details() == [
        "Score 0.93 from lights; truck",
        "Event e2",
        "3 more police vehicle events since the last alert",
    ]
    assert "1 more police vehicle event since" in _police(tmp_path, suppressed=1).details()[-1]


def test_police_alert_goes_through_every_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "vehicle.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    received: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append((request.headers.get("x-lechuza-event", ""), json.loads(request.content)))
        return httpx.Response(200, text="ok")

    monkeypatch.setenv("SLACK_URL", "https://hooks.slack.test/abc")
    monkeypatch.setenv("HOOK_URL", "https://example.test/hook")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    SlackSender("SLACK_URL", client=client).send(_police(tmp_path, suppressed=2))
    WebhookSender("HOOK_URL", client=client).send(_police(tmp_path))
    slack_type, slack = received[0]
    assert slack_type == ""  # Slack gets a message, not the webhook's event header
    text = str(slack["text"])
    assert text.startswith(":rotating_light: Police vehicle (NOPD, POLICE) seen at Front gate")
    assert "Score 0.93" in text
    assert "https://lechuza.test/event/e2" in text
    assert "2 more police vehicle events" in text
    hook_type, hook = received[1]
    assert hook_type == "police.vehicle"
    assert hook == {
        "type": "police.vehicle",
        "camera": {
            "id": "front",
            "name": "Front gate",
            "location": "Eleonore St at Camp St",
        },
        "seen_at": "2026-12-04T15:00:00+00:00",
        "event_id": "e2",
        "url": "https://lechuza.test/event/e2",
        "score": 0.93,
        "reason": "markings",
        "markings": ["NOPD", "POLICE"],
        "label": "car",
        "suppressed": 0,
        "delayed": False,
    }

    FakeSMTP.sent.clear()
    EmailSender("smtp.test", 587, "lechuza@test", ["mjw@test"], smtp_factory=FakeSMTP).send(
        _police(tmp_path)
    )
    _, _, message = FakeSMTP.sent[-1]
    assert "Subject: [lechuza] police vehicle: NOPD, POLICE" in message
    assert "https://lechuza.test/event/e2" in message
    assert 'filename="vehicle.jpg"' in message


def test_missing_url_env_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOPE_URL", raising=False)
    with pytest.raises(ValueError, match="NOPE_URL"):
        WebhookSender("NOPE_URL")


def test_webhook_failure_raises_for_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOOK_URL", "https://example.test/hook")
    sender = WebhookSender(
        "HOOK_URL",
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500))),
    )
    with pytest.raises(RuntimeError, match="500"):
        sender.send(_alert(tmp_path))


class FakeSMTP:
    sent: ClassVar[list[tuple[str, list[str], str]]] = []
    logins: ClassVar[list[tuple[str, str]]] = []

    def __init__(self, host: str, port: int, timeout: float = 0) -> None:
        self.host, self.port = host, port

    def __enter__(self) -> FakeSMTP:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def starttls(self) -> None:
        return None

    def login(self, user: str, password: str) -> None:
        FakeSMTP.logins.append((user, password))

    def sendmail(self, sender: str, to: list[str], message: str) -> None:
        FakeSMTP.sent.append((sender, to, message))


def test_email_sender_builds_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "plate.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    monkeypatch.setenv("SMTP_USER", "u")
    monkeypatch.setenv("SMTP_PASS", "p")
    sender = EmailSender(
        "smtp.test",
        587,
        "lechuza@test",
        ["mjw@test"],
        username_env="SMTP_USER",
        password_env="SMTP_PASS",
        smtp_factory=FakeSMTP,
    )
    sender.send(_alert(tmp_path))
    assert FakeSMTP.logins[-1] == ("u", "p")
    sender_addr, to, message = FakeSMTP.sent[-1]
    assert sender_addr == "lechuza@test"
    assert to == ["mjw@test"]
    assert "Subject: [lechuza] hot list hit: 995GXB" in message
    assert "Note: reported 2026-11-01" in message
    assert "Matched 995 GXB with OCR confidence 0.91" in message
    assert "image/jpeg" in message
    assert 'filename="plate.jpg"' in message


def test_dispatcher_delivers_in_background_and_retries(tmp_path: Path) -> None:
    calls: list[str] = []

    class Flaky:
        name = "flaky"

        def send(self, alert: Alert) -> None:
            calls.append(alert.plate)
            if len(calls) < 2:
                msg = "boom"
                raise RuntimeError(msg)

    dispatcher = AlertDispatcher([Flaky()], retry_delay_s=0.01)
    dispatcher.start()
    dispatcher.enqueue(_alert(tmp_path))
    deadline = time.monotonic() + 5
    while dispatcher.stats().delivered < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    dispatcher.stop()
    assert calls == ["995GXB", "995GXB"]
    assert dispatcher.stats().delivered == 1
    assert dispatcher.stats().failed == 0


def test_dispatcher_gives_up_after_retries(tmp_path: Path) -> None:
    class Broken:
        name = "broken"

        def send(self, alert: Alert) -> None:
            msg = "no"
            raise RuntimeError(msg)

    dispatcher = AlertDispatcher([Broken()], retry_delay_s=0.01, attempts=2)
    dispatcher.start()
    dispatcher.enqueue(_alert(tmp_path))
    deadline = time.monotonic() + 5
    while dispatcher.stats().failed < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    dispatcher.stop()
    assert dispatcher.stats().failed == 1


def test_an_alert_after_the_dispatcher_stopped_is_logged_not_lost_silently(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    dispatcher = AlertDispatcher([])
    dispatcher.start()
    dispatcher.stop()
    with caplog.at_level(logging.WARNING):
        dispatcher.enqueue(_alert(tmp_path))
    assert dispatcher.stats().queued == 0
    assert dispatcher.stats().failed == 1
    assert any("after the dispatcher stopped" in r.getMessage() for r in caplog.records)


def test_an_officer_alert_names_the_person_and_what_gave_them_away(tmp_path: Path) -> None:
    lettered = _police(tmp_path, of="person", label="person", markings=("ICE",))
    assert lettered.event_type == "police.officer"
    assert lettered.subject() == "police officer: ICE"
    assert lettered.payload()["type"] == "police.officer"
    looks = _police(tmp_path, of="person", label="person", markings=(), reason="tactical")
    assert looks.subject() == "police officer: tactical gear, no lettering"
    assert "Score" in looks.details()[0]
    assert "tactical; person" in looks.details()[0]


HIT: dict[str, object] = {
    "event_id": "0193e7a0-0000-7000-8000-000000000001",
    "hotlist": "zeta",
    "person": "Pat Roe",
    "camera_id": "front",
    "camera_name": "Front gate",
    "location": "Eleonore St at Camp St",
    "seen_at": "2026-12-28T15:00:00+00:00",
    "similarity": 0.8123,
}
"""A face hot list hit as the API hands it back (``/v1/agent/face-hits``)."""


class Kept:
    """A channel that keeps what it is given."""

    name = "kept"

    def __init__(self) -> None:
        self.alerts: list[Notification] = []

    def send(self, alert: Notification) -> None:
        self.alerts.append(alert)


def _delivered(dispatcher: AlertDispatcher, count: int) -> None:
    deadline = time.monotonic() + 5
    while dispatcher.stats().delivered < count and time.monotonic() < deadline:
        time.sleep(0.01)


def test_a_face_hot_list_alert_names_the_list_the_person_the_camera_and_the_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alert = FaceAlert(
        hotlist="zeta",
        person="Pat Roe",
        camera_id="front",
        camera_name="Front gate",
        location="Eleonore St at Camp St",
        seen_at="2026-12-28T15:00:00+00:00",
        event_id="e3",
        similarity=0.8123,
        url="https://lechuza.test/event/e3",
    )
    assert alert.event_type == "hotlist.face"
    assert alert.image is None
    assert alert.subject() == "face hot list hit: Pat Roe"
    assert alert.summary() == (
        "Face hot list 'zeta': Pat Roe seen at Front gate (Eleonore St at Camp St) "
        "on 2026-12-28T15:00:00+00:00"
    )
    assert alert.details() == ["Face similarity 0.81", "https://lechuza.test/event/e3"]
    assert alert_fields(alert)["person"] == "Pat Roe"
    # Without a public address or a similarity it still says which sighting.
    bare = FaceAlert("zeta", "Pat Roe", "front", "", "", "2026-12-28T15:00:00+00:00", "e3")
    assert bare.details() == ["Event e3"]
    assert "seen at front on" in bare.summary()

    received: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append((request.headers.get("x-lechuza-event", ""), json.loads(request.content)))
        return httpx.Response(200, text="ok")

    monkeypatch.setenv("HOOK_URL", "https://example.test/hook")
    monkeypatch.setenv("SLACK_URL", "https://hooks.slack.test/abc")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    WebhookSender("HOOK_URL", client=http).send(alert)
    SlackSender("SLACK_URL", client=http).send(alert)
    kind, body = received[0]
    assert kind == "hotlist.face"
    assert body == {
        "type": "hotlist.face",
        "hotlist": "zeta",
        "person": "Pat Roe",
        "camera": {"id": "front", "name": "Front gate", "location": "Eleonore St at Camp St"},
        "seen_at": "2026-12-28T15:00:00+00:00",
        "event_id": "e3",
        "url": "https://lechuza.test/event/e3",
        "similarity": 0.8123,
    }
    slack = str(received[1][1]["text"])
    assert "Face hot list 'zeta': Pat Roe seen at Front gate" in slack
    assert "https://lechuza.test/event/e3" in slack


def test_face_hits_from_the_api_are_queued_once_each_and_always_reported_handled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    kept = Kept()
    dispatcher = AlertDispatcher([kept])
    dispatcher.start()
    queue = FaceHitAlerts(dispatcher, "https://lechuza.test/")
    other = {**HIT, "event_id": "0193e7a0-0000-7000-8000-000000000002", "similarity": None}
    with caplog.at_level(logging.WARNING, logger="edge.alerts"):
        assert queue([HIT, other, {"hotlist": "zeta"}]) == [HIT["event_id"], other["event_id"]]
        # Offered again because the acknowledgement was lost: handled, not sent twice.
        assert queue([HIT]) == [HIT["event_id"]]
    _delivered(dispatcher, 2)
    dispatcher.stop()
    assert len(kept.alerts) == 2
    first, second = kept.alerts[0], kept.alerts[1]
    assert isinstance(first, FaceAlert)
    assert isinstance(second, FaceAlert)
    assert (first.hotlist, first.person, first.camera_name) == ("zeta", "Pat Roe", "Front gate")
    assert first.url == f"https://lechuza.test/event/{HIT['event_id']}"
    assert first.similarity == pytest.approx(0.8123)
    assert second.similarity is None
    # The log says a hit happened and on which list, never who. Only this
    # module's lines: another thread may log a warning of its own meanwhile.
    logged = [
        r.getMessage()
        for r in caplog.records
        if r.name == "edge.alerts" and r.levelno == logging.WARNING
    ]
    assert logged == ["FACE HOT LIST HIT on zeta", "FACE HOT LIST HIT on zeta"]
    assert "Pat" not in caplog.text


def test_face_hits_remember_only_so_many_events() -> None:
    kept = Kept()
    dispatcher = AlertDispatcher([kept])
    dispatcher.start()
    queue = FaceHitAlerts(dispatcher, remember=2)
    for event in ("a", "b", "c"):
        queue([{**HIT, "event_id": event}])
    queue([{**HIT, "event_id": "c"}])  # remembered: not sent again
    queue([{**HIT, "event_id": "a"}])  # forgotten: sent again, without a link
    _delivered(dispatcher, 4)
    dispatcher.stop()
    assert [a.event_id for a in kept.alerts] == ["a", "b", "c", "a"]
    assert all(isinstance(a, FaceAlert) and a.url == "" for a in kept.alerts)
