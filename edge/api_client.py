"""Edge to cloud: heartbeat and health report, presigned uploads, event posts, a disk spool.

Everything the edge sends is small: JSON and a few JPEGs per event. If the
API is unreachable the event stays in the spool and is retried with
backoff, so a Wi-Fi outage delays sightings rather than losing them. The
API key is read from an environment variable named in the config.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx

log = logging.getLogger(__name__)

EVENT_IMAGES = ("plate.jpg", "face.jpg", "vehicle.jpg", "person.jpg", "frame.jpg", "annotated.jpg")
MORE_IMAGES = ("vehicle-2.jpg", "vehicle-3.jpg", "vehicle-4.jpg")
"""Further pictures a police vehicle event may carry (``edge.police.MORE_PICTURES``)."""
UNPROCESSABLE = 422
SENT_MARKER = ".sent"
HEALTH_RETRY_S = 3600.0
"""How long heartbeats go without a health report after the API refused one."""


NEST_TIMEOUT_S = 90.0
"""Nest calls wait on Google and on the API's per-device command quota (up to a minute)."""
RING_TIMEOUT_S = 30.0
"""Ring calls wait on Ring, which the API asks at most twice."""


SERVER_LIVE_S: Final = 180.0
"""How long the API waits for a silent worker before giving its shared cameras to
another (``api.edgeconf.LIVE_S``)."""
SAFETY_S: Final = 30.0
"""How much sooner than that a cut-off worker stops them."""
REFUSED_KEY: Final = frozenset({401, 403})
"""How the API answers a key it does not know, such as a worker's removed on /edge."""


class ApiError(RuntimeError):
    """The API refused or failed a request."""


class ApiRejectedError(ApiError):
    """The API answered a request with an error status, so it is reachable.

    Attributes:
        status: HTTP status from the API.
    """

    def __init__(self, path: str, status: int) -> None:
        super().__init__(f"{path}: HTTP {status}")
        self.status = status


class CameraServiceError(ApiError):
    """The API refused a call it makes to a camera's maker for the edge.

    Attributes:
        status: HTTP status from the API.
        reason: ``FAILED_PRECONDITION``, ``RESOURCE_EXHAUSTED``, ``NOT_ONBOARDED`` and so on.
        message: The API's explanation.
    """

    def __init__(self, path: str, status: int, reason: str, message: str) -> None:
        super().__init__(f"{path}: HTTP {status} {reason}: {message}".strip())
        self.status = status
        self.reason = reason
        self.message = message


class NestApiError(CameraServiceError):
    """The API refused a Nest call; ``reason`` mirrors Google's error status."""


class RingApiError(CameraServiceError):
    """The API refused a Ring call; ``reason`` says why (``NOT_CONNECTED``, ``UPSTREAM``...)."""


class ApiClient:
    """Synchronous client for the agent endpoints.

    Args:
        base_url: API root, for example ``http://127.0.0.1:8000``.
        key_env: Environment variable holding the agent key.
        client: Injected HTTP client for tests.
        timeout_s: Per-request timeout.
    """

    def __init__(
        self,
        base_url: str,
        key_env: str = "LECHUZA_AGENT_KEY",
        *,
        client: httpx.Client | None = None,
        timeout_s: float = 20.0,
    ) -> None:
        key = os.environ.get(key_env, "")
        if not key:
            msg = f"agent API key missing from environment: {key_env}"
            raise ValueError(msg)
        self.base_url = base_url.rstrip("/")
        self._headers = {"X-Agent-Key": key}
        self._client = client or httpx.Client(timeout=timeout_s)
        self._uploader = client or httpx.Client(timeout=timeout_s * 3)

    def _post(self, path: str, body: dict[str, object]) -> dict[str, object]:
        try:
            response = self._client.post(f"{self.base_url}{path}", json=body, headers=self._headers)
        except httpx.HTTPError as exc:
            msg = f"{path}: {type(exc).__name__}"
            raise ApiError(msg) from exc
        if response.status_code >= 300:
            raise ApiRejectedError(path, response.status_code)
        data: dict[str, object] = response.json()
        return data

    def nest(
        self, camera_id: str, action: str, body: dict[str, object] | None = None
    ) -> dict[str, object]:
        """Call one of the Nest proxy endpoints for a camera.

        ``action`` is ``device`` (a GET) or ``webrtc/generate``, ``webrtc/extend``,
        ``webrtc/stop`` (POSTs). The API makes the call to Google; the edge never
        holds a Google token.

        Raises:
            NestApiError: If the API answers with an error.
            ApiError: If the API cannot be reached.
        """
        path = f"/v1/agent/nest/{camera_id}/{action}"
        return self._camera_call(path, body, NEST_TIMEOUT_S, NestApiError)

    def ring(
        self, camera_id: str, action: str, body: dict[str, object] | None = None
    ) -> dict[str, object]:
        """Call one of the Ring endpoints for a camera.

        ``action`` is ``device`` (a GET) or ``live`` (a POST, with an empty
        body). The API holds the Ring account; ``live`` returns what one live
        view needs and no more.

        Raises:
            RingApiError: If the API answers with an error.
            ApiError: If the API cannot be reached.
        """
        path = f"/v1/agent/ring/{camera_id}/{action}"
        return self._camera_call(path, body, RING_TIMEOUT_S, RingApiError)

    def _camera_call(
        self,
        path: str,
        body: dict[str, object] | None,
        timeout_s: float,
        error: type[CameraServiceError],
    ) -> dict[str, object]:
        """GET ``path``, or POST ``body`` to it, and return the JSON object it answers."""
        url = f"{self.base_url}{path}"
        try:
            if body is None:
                response = self._client.get(url, headers=self._headers, timeout=timeout_s)
            else:
                response = self._client.post(
                    url, json=body, headers=self._headers, timeout=timeout_s
                )
        except httpx.HTTPError as exc:
            msg = f"{path}: {type(exc).__name__}"
            raise ApiError(msg) from exc
        if response.status_code >= 300:
            reason, message = "", ""
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            if isinstance(detail, dict):
                reason, message = str(detail.get("reason", "")), str(detail.get("message", ""))
            elif detail is not None:
                message = str(detail)
            raise error(path, response.status_code, reason, message)
        if response.status_code == 204 or not response.content:
            return {}
        data = response.json()
        return data if isinstance(data, dict) else {}

    def heartbeat(
        self,
        agent: dict[str, str],
        cameras: list[dict[str, object]],
        health: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Register cameras, mark the agent seen, and report its health when given.

        Returns:
            The API's answer; ``config`` in it is the version of the settings
            a worker would be sent now.
        """
        body: dict[str, object] = {"agent": agent, "cameras": cameras}
        if health is not None:
            body["health"] = health
        answer = self._post("/v1/agent/heartbeat", body)
        return answer if isinstance(answer, dict) else {}

    def offer(self, document: dict[str, object]) -> bool:
        """Tell the API what the config file this worker runs from holds.

        Returns:
            Whether an admin has taken the file over.

        Raises:
            ApiError: If the request fails; ``ApiRejectedError`` with 404 from
                an API that predates the offer.
        """
        return bool(self._post("/v1/agent/offer", document).get("taken_over"))

    def send_values(self, values: dict[str, str]) -> list[str]:
        """Hand the API the secret values a taken-over config file named.

        Returns:
            The names the API now keeps with the value sent.
        """
        kept = self._post("/v1/agent/values", {"values": values}).get("kept")
        return [name for name in kept if isinstance(name, str)] if isinstance(kept, list) else []

    def config(self) -> dict[str, object]:
        """The settings every worker runs on, with the values the alert channels need."""
        try:
            response = self._client.get(f"{self.base_url}/v1/agent/config", headers=self._headers)
        except httpx.HTTPError as exc:
            msg = f"/v1/agent/config: {type(exc).__name__}"
            raise ApiError(msg) from exc
        if response.status_code >= 300:
            msg = f"/v1/agent/config: HTTP {response.status_code}"
            raise ApiError(msg)
        try:
            data = response.json()
        except ValueError as exc:
            msg = "/v1/agent/config: body is not JSON"
            raise ApiError(msg) from exc
        if not isinstance(data, dict):
            msg = "/v1/agent/config: not an object"
            raise ApiError(msg)
        return data

    def plates(self) -> dict[str, object]:
        """Hot lists and ignore entries decided in the UI."""
        try:
            response = self._client.get(f"{self.base_url}/v1/agent/plates", headers=self._headers)
        except httpx.HTTPError as exc:
            msg = f"/v1/agent/plates: {type(exc).__name__}"
            raise ApiError(msg) from exc
        if response.status_code >= 300:
            msg = f"/v1/agent/plates: HTTP {response.status_code}"
            raise ApiError(msg)
        data = response.json()
        return data if isinstance(data, dict) else {}

    def face_hits(self) -> list[dict[str, object]]:
        """The face hot list alerts the API owes this agent's channels, oldest first.

        Raises:
            ApiRejectedError: If the API answers with an error status; 404
                from one that predates face hot list alerts.
            ApiError: If the request fails or the body holds no ``hits`` list.
        """
        path = "/v1/agent/face-hits"
        try:
            response = self._client.get(f"{self.base_url}{path}", headers=self._headers)
        except httpx.HTTPError as exc:
            msg = f"{path}: {type(exc).__name__}"
            raise ApiError(msg) from exc
        if response.status_code >= 300:
            raise ApiRejectedError(path, response.status_code)
        try:
            data = response.json()
        except ValueError as exc:
            msg = f"{path}: body is not JSON"
            raise ApiError(msg) from exc
        hits = data.get("hits") if isinstance(data, dict) else None
        if not isinstance(hits, list):
            msg = f"{path}: no hits list in the response"
            raise ApiError(msg)
        return [hit for hit in hits if isinstance(hit, dict)]

    def ack_face_hits(self, event_ids: list[str]) -> None:
        """Tell the API these face hot list alerts are queued, so it stops offering them."""
        self._post("/v1/agent/face-hits/ack", {"event_ids": event_ids})

    def cameras(self) -> list[dict[str, object]]:
        """The registry's view of this agent's cameras: id, enabled, source, config.

        Raises:
            ApiError: If the request fails or the body holds no ``cameras`` list.
        """
        try:
            response = self._client.get(
                f"{self.base_url}/v1/agent/cameras",
                # Says this edge knows very_high and very_low; without it the API
                # sends the nearest priority an older one accepts.
                params={"priorities": "5"},
                headers=self._headers,
            )
        except httpx.HTTPError as exc:
            msg = f"/v1/agent/cameras: {type(exc).__name__}"
            raise ApiError(msg) from exc
        if response.status_code >= 300:
            raise ApiRejectedError("/v1/agent/cameras", response.status_code)
        try:
            data = response.json()
        except ValueError as exc:
            msg = "/v1/agent/cameras: body is not JSON"
            raise ApiError(msg) from exc
        rows = data.get("cameras") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            # The edge stops cameras the list leaves out, so a body of the wrong
            # shape must not read as "nothing is assigned here".
            msg = "/v1/agent/cameras: no cameras list in the response"
            raise ApiError(msg)
        return [row for row in rows if isinstance(row, dict)]

    def send_event(self, directory: Path) -> str:
        """Upload an event directory's images, then post its record.

        Args:
            directory: Holds ``event.json`` and its JPEGs.

        Returns:
            The event id.

        Raises:
            ApiError: If any step fails; the caller retries later.
        """
        record = json.loads((directory / "event.json").read_text(encoding="utf-8"))
        present = [name for name in EVENT_IMAGES if (directory / name).is_file()]
        more = [name for name in MORE_IMAGES if (directory / name).is_file()]
        request: dict[str, object] = {
            "camera_id": record["camera_id"],
            "event_id": record["event_id"],
            "started_at": record["started_at"],
            "files": present + more,
        }
        try:
            upload = self._post("/v1/agent/uploads", request)
        except ApiRejectedError as exc:
            if exc.status != UNPROCESSABLE or not more:
                raise
            # An API older than the extra pictures refuses their names. The event
            # goes with its best picture rather than waiting in the spool for good.
            log.warning(
                "the API refused the event's extra pictures; sending it without them",
                extra={"event_id": record["event_id"], "pictures": more},
            )
            upload = self._post("/v1/agent/uploads", {**request, "files": present})
            more = []
        present += more
        urls = upload["urls"]
        assert isinstance(urls, dict)  # noqa: S101 - shape is set by the API contract
        for name in present:
            try:
                put = self._uploader.put(
                    str(urls[name]),
                    content=(directory / name).read_bytes(),
                    headers={"Content-Type": "image/jpeg"},
                )
            except httpx.HTTPError as exc:
                msg = f"upload {name}: {type(exc).__name__}"
                raise ApiError(msg) from exc
            if put.status_code >= 300:
                msg = f"upload {name}: HTTP {put.status_code}"
                raise ApiError(msg)
        record["keys"] = upload["keys"]
        self._post("/v1/agent/events", record)
        return str(record["event_id"])


class EventSpool:
    """Queue of event directories waiting to be sent, kept on disk.

    An event is pending until a ``.sent`` marker exists in its directory, so
    a restart resumes where it left off and ``edge backfill`` can enqueue
    older events.

    Args:
        roots: The directories holding ``<camera>/<event>/``: ``alpr`` for
            plates, ``faces`` for faces, ``police`` for police vehicles. A
            scan covers all of them, so no kind of event is stranded by a
            restart.
    """

    def __init__(self, *roots: Path) -> None:
        self.roots = roots
        self._lock = threading.Lock()
        self._queue: list[Path] = []
        self._known: set[Path] = set()

    def enqueue(self, directory: Path) -> None:
        """Add an event directory unless it was already sent or queued."""
        if (directory / SENT_MARKER).exists():
            return
        with self._lock:
            if directory not in self._known:
                self._known.add(directory)
                self._queue.append(directory)

    def scan(self) -> int:
        """Enqueue every unsent event directory under the roots, oldest first; returns how many."""
        records = [
            record
            for root in self.roots
            if root.is_dir()
            for record in root.glob("*/*/event.json")
            if not (record.parent / SENT_MARKER).exists()
        ]
        # Event ids are UUIDv7, so their names sort by time across roots.
        for record in sorted(records, key=lambda r: r.parent.name):
            self.enqueue(record.parent)
        return len(records)

    def pending(self) -> int:
        """Events waiting to be sent."""
        with self._lock:
            return len(self._queue)

    def next(self) -> Path | None:
        """The oldest pending directory, without removing it."""
        with self._lock:
            return self._queue[0] if self._queue else None

    def done(self, directory: Path) -> None:
        """Mark a directory sent and drop it from the queue.

        The directory may be gone: the purger can delete it while it is being sent.
        """
        with contextlib.suppress(FileNotFoundError):
            (directory / SENT_MARKER).write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
        with self._lock:
            self._known.discard(directory)
            if directory in self._queue:
                self._queue.remove(directory)

    def forget(self, directory: Path) -> None:
        """Drop a directory that no longer exists (purged) without sending it."""
        with self._lock:
            self._known.discard(directory)
            if directory in self._queue:
                self._queue.remove(directory)

    def defer(self, directory: Path) -> None:
        """Move a failed directory to the back of the queue."""
        with self._lock:
            if directory in self._queue:
                self._queue.remove(directory)
                self._queue.append(directory)


@dataclass(frozen=True)
class UplinkStats:
    """Counters for the metrics endpoint."""

    pending: int
    sent: int
    failed: int
    heartbeats: int
    last_error: str


class Uplink(threading.Thread):
    """Background thread that drains the spool and sends heartbeats.

    Args:
        client: API client.
        spool: Event queue.
        agent: Agent identity for heartbeats.
        cameras: Callable returning the camera list to register.
        on_registry: Called after each heartbeat with the registry's camera
            list so the agent can start, stop or add cameras.
        on_config: Called after each heartbeat with the version of the
            settings the API would send a worker now.
        on_plates: Called after each heartbeat with the UI's hot lists and
            ignore entries.
        on_face_hits: Called after each heartbeat with the face hot list
            alerts the API owes (``ApiClient.face_hits``), when there are
            any. It returns the event ids of those it queued, which are
            then acknowledged so the API stops offering them.
        health: Returns the health report each heartbeat carries
            (``edge.health_report``), or ``None`` to send none that time.
        heartbeat_s: Seconds between heartbeats.
        backoff_max_s: Longest wait after repeated failures.
        on_registry_lost: Called once when the registry can no longer be
            trusted: with ``True`` when the API refuses this worker's key
            (it was removed), with ``False`` when no registry has been read
            for so long that another worker may be given its shared cameras.
        on_heartbeat: Called after each heartbeat the API took, before the
            registry is read.
    """

    def __init__(
        self,
        client: ApiClient,
        spool: EventSpool,
        agent: dict[str, str],
        cameras: Callable[[], list[dict[str, object]]],
        *,
        on_registry: Callable[[list[dict[str, object]]], None] | None = None,
        on_config: Callable[[str], None] | None = None,
        on_plates: Callable[[dict[str, object]], None] | None = None,
        on_face_hits: Callable[[list[dict[str, object]]], list[str]] | None = None,
        health: Callable[[], dict[str, object] | None] | None = None,
        heartbeat_s: float = 60.0,
        backoff_max_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        on_registry_lost: Callable[[bool], None] | None = None,
        on_heartbeat: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(name="uplink", daemon=True)
        self._on_heartbeat = on_heartbeat
        self.client = client
        self.spool = spool
        self._agent = agent
        self._cameras = cameras
        self._on_registry = on_registry
        self._on_config = on_config
        self._config_seen = ""
        self._on_plates = on_plates
        self._on_face_hits = on_face_hits
        self._face_hits_unknown = False
        """The API last answered 404: it predates face hot list alerts. Said once in the log;
        it is still asked at each heartbeat, so the alerts start once it is updated."""
        self._health = health
        self._health_refused_at: float | None = None
        """When an API that predates health reports last refused one."""
        self._clock = clock
        self._heartbeat_s = heartbeat_s
        self._backoff_max = backoff_max_s
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sent = self._failed = self._heartbeats = 0
        self._last_error = ""
        self._next_heartbeat = 0.0
        self._on_registry_lost = on_registry_lost
        self._registry_at = clock()
        """When a registry was last read (or the uplink started)."""
        self._registry_lost: bool | None = None
        """None while the registry holds; else whether the key was refused."""

    def stats(self) -> UplinkStats:
        """Counters."""
        with self._lock:
            return UplinkStats(
                self.spool.pending(), self._sent, self._failed, self._heartbeats, self._last_error
            )

    def stop(self, timeout: float | None = 10.0) -> None:
        """Stop after the current send."""
        self._stop.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def run(self) -> None:
        """Heartbeat on schedule and send pending events, backing off on failure."""
        delay = 1.0
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= self._next_heartbeat:
                self._next_heartbeat = now + self._heartbeat_s
                self._heartbeat()
            directory = self.spool.next()
            if directory is None:
                self._stop.wait(0.5)
                continue
            try:
                event_id = self.client.send_event(directory)
            except (ApiError, OSError, ValueError, KeyError) as exc:
                with self._lock:
                    self._failed += 1
                    self._last_error = str(exc)
                log.warning(
                    "event send failed, will retry",
                    extra={"dir": directory.name, "error": str(exc), "retry_in_s": delay},
                )
                self.spool.defer(directory)
                self._stop.wait(delay)
                delay = min(self._backoff_max, delay * 2)
                continue
            self.spool.done(directory)
            delay = 1.0
            with self._lock:
                self._sent += 1
            log.info("event sent", extra={"event_id": event_id, "pending": self.spool.pending()})

    def _health_report(self) -> dict[str, object] | None:
        """This heartbeat's health report, unless the API lately refused one."""
        if self._health is None:
            return None
        refused = self._health_refused_at
        if refused is not None and self._clock() - refused < HEALTH_RETRY_S:
            return None
        return self._health()

    def _send_heartbeat(self) -> None:
        """Send a heartbeat; if the API refuses its health report, send it again without.

        An API older than the health report refuses the field it does not
        know. The heartbeat then goes without one, and the report is tried
        again after ``HEALTH_RETRY_S``, by when the API may have been updated.
        """
        cameras = self._cameras()
        health = self._health_report()
        try:
            answer = self.client.heartbeat(self._agent, cameras, health)
        except ApiRejectedError as exc:
            if health is None or exc.status != UNPROCESSABLE:
                raise
            answer = self.client.heartbeat(self._agent, cameras)
            self._health_refused_at = self._clock()
            log.warning(
                "the API refused the health report; heartbeats go without it for a while",
                extra={"retry_in_s": HEALTH_RETRY_S},
            )
        self._config_seen = str(answer.get("config") or "")

    def _lost(self, *, revoked: bool) -> None:
        """Tell the agent, once, that its registry no longer holds."""
        # Once for each: a worker cut off, then refused, stops its own cameras too.
        if self._on_registry_lost is None or self._registry_lost in (True, revoked):
            return
        self._registry_lost = revoked
        log.warning(
            "worker key refused: stopping the cameras the API gave this worker"
            if revoked
            else "no camera registry for too long: stopping the cameras other workers may take",
            extra={"since_s": round(self._clock() - self._registry_at)},
        )
        try:
            self._on_registry_lost(revoked)
        except Exception:  # pylint: disable=broad-exception-caught
            log.exception("stopping cameras failed")

    def _registry_stale(self) -> None:
        """Stop shared cameras before the API can give them to another worker.

        The API takes over a worker's shared cameras once it has been silent
        ``SERVER_LIVE_S``; the next heartbeat after this one may come too late.
        """
        if self._clock() - self._registry_at + self._heartbeat_s >= SERVER_LIVE_S - SAFETY_S:
            self._lost(revoked=False)

    def _poll_registry(self, apply: Callable[[list[dict[str, object]]], None]) -> None:
        """Read the camera registry and hand it to the agent, or note that it was not read."""
        registry: list[dict[str, object]] | None = None
        try:
            registry = self.client.cameras()
        except ApiRejectedError as exc:
            log.warning("camera registry fetch failed", extra={"error": str(exc)})
            if exc.status in REFUSED_KEY:
                self._lost(revoked=True)
            else:
                self._registry_stale()
        except ApiError as exc:
            log.warning("camera registry fetch failed", extra={"error": str(exc)})
            self._registry_stale()
        if registry is not None:
            self._registry_at = self._clock()
            self._registry_lost = None
            try:
                apply(registry)
            except Exception:  # pylint: disable=broad-exception-caught
                # A bad registry entry must not kill the uplink thread.
                log.exception("applying camera registry failed")

    def _after_heartbeat(self) -> None:
        """Run what the agent does after a heartbeat the API took; a failure is logged."""
        if self._on_heartbeat is None:
            return
        try:
            self._on_heartbeat()
        except ApiError as exc:
            log.warning("after the heartbeat: a call failed", extra={"error": str(exc)})
        except Exception:  # pylint: disable=broad-exception-caught
            log.exception("after the heartbeat: failed")

    def _heartbeat(self) -> None:
        try:
            self._send_heartbeat()
        except ApiRejectedError as exc:
            if exc.status in REFUSED_KEY:
                self._lost(revoked=True)
                return
            # The API is up but refused the heartbeat, perhaps over one camera
            # onboarded in the UI. Still read the registry: disabling that
            # camera there is how it leaves the heartbeat.
            with self._lock:
                self._last_error = str(exc)
            log.warning("heartbeat rejected", extra={"error": str(exc)})
        except ApiError as exc:
            with self._lock:
                self._last_error = str(exc)
            log.warning("heartbeat failed", extra={"error": str(exc)})
            self._registry_stale()
            return
        else:
            with self._lock:
                self._heartbeats += 1
            log.debug("heartbeat sent")
            self._after_heartbeat()
        if self._on_config is not None and self._config_seen:
            self._on_config(self._config_seen)
        if self._on_registry is not None:
            self._poll_registry(self._on_registry)
        if self._on_plates is not None:
            try:
                self._on_plates(self.client.plates())
            except ApiError as exc:
                log.warning("plate rules fetch failed", extra={"error": str(exc)})
            except Exception:  # pylint: disable=broad-exception-caught
                log.exception("applying plate rules failed")
        if self._on_face_hits is not None:
            self._poll_face_hits(self._on_face_hits)

    def _poll_face_hits(self, queue: Callable[[list[dict[str, object]]], list[str]]) -> None:
        """Fetch the face hot list alerts owed, queue them, and acknowledge what was queued.

        An alert whose acknowledgement fails is offered again at the next
        heartbeat; ``queue`` sends each event's alert once and still returns
        its id, so it is acknowledged then.
        """
        try:
            hits = self.client.face_hits()
        except ApiRejectedError as exc:
            if exc.status == 404:
                # An API from before face hot list alerts: nothing to fetch until it is updated.
                if not self._face_hits_unknown:
                    log.info("the API has no face hot list alerts yet; asking at each heartbeat")
                self._face_hits_unknown = True
            else:
                log.warning("face hot list hits fetch failed", extra={"error": str(exc)})
            return
        except ApiError as exc:
            log.warning("face hot list hits fetch failed", extra={"error": str(exc)})
            return
        self._face_hits_unknown = False
        if not hits:
            return
        try:
            queued = queue(hits)
        except Exception:  # pylint: disable=broad-exception-caught
            # A hit of the wrong shape must not kill the uplink thread.
            log.exception("queueing face hot list alerts failed")
            return
        if not queued:
            return
        try:
            self.client.ack_face_hits(queued)
        except ApiError as exc:
            log.warning(
                "face hot list alerts not acknowledged; the API offers them again",
                extra={"error": str(exc), "alerts": len(queued)},
            )
