"""Alerts over Slack, a generic webhook, or email: hot list hits, police vehicles and officers.

A plate hot list hit and a police sighting are found here, on the edge. A
face hot list hit is found later by the API's face worker, which hands it
back at a heartbeat to be sent from here (:class:`FaceAlert`), so every
alert leaves through the same channels.

Delivery runs on a background thread with retries so the recognition
thread never waits on the network. Webhook URLs and SMTP credentials are
read from environment variables named in the config, never from the
config itself. Every channel formats a :class:`Notification` the same
way, so a new kind of alert is one dataclass, not one per channel.
"""

from __future__ import annotations

import logging
import os
import queue
import smtplib
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Protocol

import httpx

log = logging.getLogger(__name__)


class Notification(Protocol):
    """What every channel needs from an alert, whatever it is about."""

    @property
    def event_type(self) -> str:
        """The ``X-Lechuza-Event`` header: ``hotlist.hit``, ``hotlist.face``, ``police.<what>``."""

    @property
    def event_id(self) -> str:
        """The event the alert is about."""

    @property
    def image(self) -> Path | None:
        """A JPEG to attach to email, if it exists."""

    def subject(self) -> str:
        """Short description for an email subject, after the ``[lechuza]`` prefix."""

    def summary(self) -> str:
        """One-line description used by every channel."""

    def details(self) -> list[str]:
        """Further lines for Slack and email, after the summary."""

    def payload(self) -> dict[str, object]:
        """JSON body for webhooks."""


def _where(camera_id: str, camera_name: str, location: str) -> str:
    where = camera_name or camera_id
    if location:
        where += f" ({location})"
    return where


@dataclass(frozen=True)
class Alert:
    """Everything a notification needs to say about a hot list hit."""

    hotlist: str
    note: str
    plate: str
    """The text as read."""
    matched_plate: str
    """The hot list entry it matched."""
    camera_id: str
    camera_name: str
    location: str
    seen_at: str
    event_id: str
    confidence: float
    plate_image: Path | None = None

    @property
    def event_type(self) -> str:
        """Webhook event name."""
        return "hotlist.hit"

    @property
    def image(self) -> Path | None:
        """The plate crop."""
        return self.plate_image

    def subject(self) -> str:
        """Email subject."""
        return f"hot list hit: {self.plate}"

    def summary(self) -> str:
        """One-line description used by every channel."""
        where = _where(self.camera_id, self.camera_name, self.location)
        return f"Hot list '{self.hotlist}': plate {self.plate} seen at {where} on {self.seen_at}"

    def details(self) -> list[str]:
        """The note and what matched."""
        lines = [f"Note: {self.note}"] if self.note else []
        lines.append(
            f"Matched {self.matched_plate} with OCR confidence {self.confidence:.2f}; "
            f"event {self.event_id}"
        )
        return lines

    def payload(self) -> dict[str, object]:
        """JSON body for webhooks."""
        return {
            "type": "hotlist.hit",
            "hotlist": self.hotlist,
            "note": self.note,
            "plate": self.plate,
            "matched_plate": self.matched_plate,
            "camera": {"id": self.camera_id, "name": self.camera_name, "location": self.location},
            "seen_at": self.seen_at,
            "event_id": self.event_id,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class FaceAlert:
    """A face the API's worker matched to a person on a face hot list.

    Built from what the API hands back at a heartbeat (``/v1/agent/face-hits``),
    a minute or so after the sighting. It names the person, whom the pages
    show to admins only, so it goes only where this edge's channels lead.
    No picture is attached: the crop was uploaded and is not kept by name here.
    """

    hotlist: str
    person: str
    """The person's name as the pages show it, or their ``Unknown XXXX`` handle."""
    camera_id: str
    camera_name: str
    location: str
    seen_at: str
    event_id: str
    similarity: float | None = None
    """How close the face was to the person's, or ``None`` when the API gave none."""
    url: str = ""
    """Link to the event page, or empty when no public address is configured."""

    @property
    def event_type(self) -> str:
        """Webhook event name."""
        return "hotlist.face"

    @property
    def image(self) -> Path | None:
        """No picture: see the class."""
        return None

    def subject(self) -> str:
        """Email subject."""
        return f"face hot list hit: {self.person}"

    def summary(self) -> str:
        """One-line description used by every channel."""
        where = _where(self.camera_id, self.camera_name, self.location)
        return f"Face hot list '{self.hotlist}': {self.person} seen at {where} on {self.seen_at}"

    def details(self) -> list[str]:
        """How close the match was, and the link."""
        lines = []
        if self.similarity is not None:
            lines.append(f"Face similarity {self.similarity:.2f}")
        lines.append(self.url or f"Event {self.event_id}")
        return lines

    def payload(self) -> dict[str, object]:
        """JSON body for webhooks."""
        return {
            "type": self.event_type,
            "hotlist": self.hotlist,
            "person": self.person,
            "camera": {"id": self.camera_id, "name": self.camera_name, "location": self.location},
            "seen_at": self.seen_at,
            "event_id": self.event_id,
            "url": self.url,
            "similarity": self.similarity,
        }


LOOK_WORDS = {"uniform": "uniform", "tactical": "tactical gear", "badge": "badge"}
"""How a look that decided a person's verdict is named in an alert."""


@dataclass(frozen=True)
class PoliceAlert:
    """A police vehicle or officer the edge judged from lettering, flashing lights or looks.

    One is sent per event the camera's ``police.alert_cooldown_s`` lets
    through; ``suppressed`` counts the other events since the previous
    alert that it held back, so a parked unit strobing for an hour reads as
    one message an interval with a count, not a page per pass. When the
    cooldown ends with events held, the newest of them is sent with
    ``delayed`` set.
    """

    camera_id: str
    camera_name: str
    location: str
    seen_at: str
    event_id: str
    score: float
    reason: str
    """``markings`` or ``lights``; for a person ``markings`` or the look that decided."""
    markings: tuple[str, ...]
    """Words read on the vehicle or person; empty when lights or a look decided."""
    label: str
    """The detector's label (car, truck, person)."""
    url: str = ""
    """Link to the event page, or empty when the edge runs disconnected."""
    suppressed: int = 0
    delayed: bool = False
    """Held by the cooldown and sent when it ended, so ``seen_at`` is minutes ago."""
    vehicle_image: Path | None = None
    """The crop of the vehicle, or of the person when ``of`` is ``person``."""
    of: str = "vehicle"
    """``vehicle`` or ``person``: what was judged police."""

    @property
    def event_type(self) -> str:
        """Webhook event name."""
        return "police.officer" if self.of == "person" else "police.vehicle"

    @property
    def image(self) -> Path | None:
        """The vehicle or person crop."""
        return self.vehicle_image

    @property
    def noun(self) -> str:
        """What the alert is about, in words."""
        return "police officer" if self.of == "person" else "police vehicle"

    @property
    def evidence(self) -> str:
        """The words read, or the lights or look that gave it away."""
        if self.markings:
            return ", ".join(self.markings)
        if self.of == "person":
            return LOOK_WORDS.get(self.reason, self.reason) + ", no lettering"
        return "flashing blue lights"

    def subject(self) -> str:
        """Email subject."""
        return f"{self.noun}: {self.evidence}"

    def summary(self) -> str:
        """One-line description used by every channel."""
        where = _where(self.camera_id, self.camera_name, self.location)
        return f"{self.noun.capitalize()} ({self.evidence}) seen at {where} on {self.seen_at}"

    def details(self) -> list[str]:
        """Score, what was seen, the link and what the cooldown held back."""
        lines = [f"Score {self.score:.2f} from {self.reason}; {self.label or self.of}"]
        lines.append(self.url or f"Event {self.event_id}")
        if self.suppressed:
            more = "event" if self.suppressed == 1 else "events"
            lines.append(f"{self.suppressed} more {self.noun} {more} since the last alert")
        if self.delayed:
            lines.append("Held by the alert cooldown and sent when it ended")
        return lines

    def payload(self) -> dict[str, object]:
        """JSON body for webhooks."""
        return {
            "type": self.event_type,
            "camera": {"id": self.camera_id, "name": self.camera_name, "location": self.location},
            "seen_at": self.seen_at,
            "event_id": self.event_id,
            "url": self.url,
            "score": self.score,
            "reason": self.reason,
            "markings": list(self.markings),
            "label": self.label,
            "suppressed": self.suppressed,
            "delayed": self.delayed,
        }


class AlertSender(Protocol):
    """One delivery channel."""

    name: str

    def send(self, alert: Notification) -> None:
        """Deliver ``alert`` or raise to have it retried."""


def _url_from_env(var: str) -> str:
    url = os.environ.get(var, "")
    if not url:
        msg = f"alert URL missing from environment: {var}"
        raise ValueError(msg)
    return url


class WebhookSender:
    """POST the alert as JSON to a URL held in an environment variable.

    Args:
        url_env: Name of the variable holding the URL.
        client: Injected HTTP client for tests.
    """

    name = "webhook"

    def __init__(self, url_env: str, client: httpx.Client | None = None) -> None:
        self._url = _url_from_env(url_env)
        self._client = client or httpx.Client(timeout=10)

    def send(self, alert: Notification) -> None:
        """POST the alert payload."""
        response = self._client.post(
            self._url, json=alert.payload(), headers={"X-Lechuza-Event": alert.event_type}
        )
        if response.status_code >= 300:
            msg = f"webhook returned HTTP {response.status_code}"
            raise RuntimeError(msg)


class SlackSender:
    """Post the alert to a Slack incoming webhook.

    Args:
        url_env: Name of the variable holding the incoming webhook URL.
        client: Injected HTTP client for tests.
    """

    name = "slack"

    def __init__(self, url_env: str, client: httpx.Client | None = None) -> None:
        self._url = _url_from_env(url_env)
        self._client = client or httpx.Client(timeout=10)

    def send(self, alert: Notification) -> None:
        """POST a Slack message."""
        text = "\n".join([f":rotating_light: {alert.summary()}", *alert.details()])
        response = self._client.post(self._url, json={"text": text})
        if response.status_code >= 300:
            msg = f"slack returned HTTP {response.status_code}"
            raise RuntimeError(msg)


class EmailSender:
    """Send the alert by email with the crop attached.

    Args:
        host: SMTP host.
        port: SMTP port; STARTTLS is used when ``starttls`` is true.
        from_addr: Sender address.
        to: Recipient addresses.
        username_env: Variable holding the SMTP username, if login is needed.
        password_env: Variable holding the SMTP password.
        starttls: Upgrade the connection with STARTTLS.
        smtp_factory: Injected SMTP class for tests.
    """

    name = "email"

    def __init__(
        self,
        host: str,
        port: int,
        from_addr: str,
        to: Sequence[str],
        *,
        username_env: str | None = None,
        password_env: str | None = None,
        starttls: bool = True,
        smtp_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._host, self._port = host, port
        self._from, self._to = from_addr, list(to)
        self._username = os.environ.get(username_env, "") if username_env else ""
        self._password = os.environ.get(password_env, "") if password_env else ""
        if (username_env or password_env) and not (self._username and self._password):
            msg = f"SMTP credentials missing from environment: {username_env}, {password_env}"
            raise ValueError(msg)
        self._starttls = starttls
        self._smtp: Callable[..., Any] = smtp_factory or smtplib.SMTP

    def send(self, alert: Notification) -> None:
        """Send the message."""
        message = EmailMessage()
        message["Subject"] = f"[lechuza] {alert.subject()}"
        message["From"] = self._from
        message["To"] = ", ".join(self._to)
        message.set_content("\n".join([alert.summary(), *alert.details()]))
        if alert.image is not None and alert.image.is_file():
            message.add_attachment(
                alert.image.read_bytes(),
                maintype="image",
                subtype="jpeg",
                filename=alert.image.name,
            )
        with self._smtp(self._host, self._port, timeout=15) as smtp:
            if self._starttls:
                smtp.starttls()
            if self._username:
                smtp.login(self._username, self._password)
            smtp.sendmail(self._from, self._to, message.as_string())


@dataclass(frozen=True)
class DispatchStats:
    """Delivery counters."""

    queued: int
    delivered: int
    failed: int


class AlertDispatcher(threading.Thread):
    """Deliver alerts to every channel on a background thread with retries.

    Args:
        senders: Channels to deliver to.
        attempts: Tries per channel before giving up.
        retry_delay_s: Base delay between tries; doubles each time.
    """

    def __init__(
        self, senders: Sequence[AlertSender], *, attempts: int = 3, retry_delay_s: float = 2.0
    ) -> None:
        super().__init__(name="alerts", daemon=True)
        self.senders = list(senders)
        self._attempts = attempts
        self._retry_delay = retry_delay_s
        self._queue: queue.Queue[Notification | None] = queue.Queue()
        self._lock = threading.Lock()
        self._queued = self._delivered = self._failed = 0
        self._stopping = False

    @property
    def channel_names(self) -> list[str]:
        """Names of the configured channels."""
        return [s.name for s in self.senders]

    def enqueue(self, alert: Notification) -> None:
        """Queue an alert for delivery; returns immediately.

        After :meth:`stop` nothing more is delivered, so a late alert is
        logged and counted as failed instead of vanishing behind the stop.
        """
        with self._lock:
            # Under the lock, so an alert is either ahead of the stop sentinel or refused.
            late = self._stopping
            if late:
                self._failed += 1
            else:
                self._queued += 1
                self._queue.put(alert)
        if late:
            log.warning(
                "alert queued after the dispatcher stopped; not sent",
                extra={"event_id": alert.event_id, "type": alert.event_type},
            )

    def stats(self) -> DispatchStats:
        """Delivery counters."""
        with self._lock:
            return DispatchStats(self._queued, self._delivered, self._failed)

    def stop(self, timeout: float | None = 30.0) -> None:
        """Deliver what is queued, then exit."""
        with self._lock:
            self._stopping = True
            self._queue.put(None)
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def run(self) -> None:
        """Drain the queue until the stop sentinel arrives."""
        while True:
            alert = self._queue.get()
            if alert is None:
                return
            for sender in self.senders:
                self._deliver(sender, alert)

    def _deliver(self, sender: AlertSender, alert: Notification) -> None:
        delay = self._retry_delay
        for attempt in range(1, self._attempts + 1):
            try:
                sender.send(alert)
            except Exception:  # pylint: disable=broad-exception-caught
                # Any channel failure is retried; the last one is logged and dropped.
                log.warning(
                    "alert delivery failed",
                    extra={"channel": sender.name, "attempt": attempt, "event_id": alert.event_id},
                    exc_info=attempt == self._attempts,
                )
                if attempt < self._attempts:
                    time.sleep(delay)
                    delay *= 2
                continue
            with self._lock:
                self._delivered += 1
            log.info(
                "alert delivered",
                extra={
                    "channel": sender.name,
                    "event_id": alert.event_id,
                    "type": alert.event_type,
                },
            )
            return
        with self._lock:
            self._failed += 1


class FaceHitAlerts:
    """Queues an alert for each face hot list hit the API hands back, once per event.

    The API offers a hit at every heartbeat until it is acknowledged, so one
    whose acknowledgement was lost comes again; the ids already queued are
    remembered for as long as the process runs, and such a hit is reported
    as queued without being sent twice.

    Args:
        dispatcher: Where alerts are queued.
        event_url: Base of the event pages linked from alerts; empty for no link.
        remember: How many event ids are remembered, newest kept.
    """

    def __init__(
        self, dispatcher: AlertDispatcher, event_url: str = "", *, remember: int = 1000
    ) -> None:
        self._dispatcher = dispatcher
        self._event_url = event_url.rstrip("/")
        self._queued: dict[str, None] = {}
        self._remember = remember

    def __call__(self, hits: Sequence[dict[str, object]]) -> list[str]:
        """Queue the alerts not yet queued; returns the event ids of every hit handled."""
        handled: list[str] = []
        for hit in hits:
            event_id = str(hit.get("event_id") or "")
            if not event_id:
                continue
            handled.append(event_id)
            if event_id in self._queued:
                continue
            self._queued[event_id] = None
            while len(self._queued) > self._remember:
                del self._queued[next(iter(self._queued))]
            similarity = hit.get("similarity")
            alert = FaceAlert(
                hotlist=str(hit.get("hotlist") or ""),
                person=str(hit.get("person") or ""),
                camera_id=str(hit.get("camera_id") or ""),
                camera_name=str(hit.get("camera_name") or ""),
                location=str(hit.get("location") or ""),
                seen_at=str(hit.get("seen_at") or ""),
                event_id=event_id,
                similarity=float(similarity) if isinstance(similarity, int | float) else None,
                url=f"{self._event_url}/event/{event_id}" if self._event_url else "",
            )
            # The person is not logged: logs go further than the alert channels do.
            log.warning(
                "FACE HOT LIST HIT on %s",
                alert.hotlist,
                extra={
                    "camera": alert.camera_id,
                    "event_id": event_id,
                    "hotlist": alert.hotlist,
                    "channels": self._dispatcher.channel_names,
                },
            )
            self._dispatcher.enqueue(alert)
        return handled


def alert_fields(alert: Alert | PoliceAlert | FaceAlert) -> dict[str, object]:
    """The alert as a plain mapping (for logs and tests)."""
    return asdict(alert)
