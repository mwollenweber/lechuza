"""A live view of a Ring camera: set up over Ring's signalling socket, video over WebRTC.

Ring's apps start a live view by opening a WebSocket to Ring's signalling
server with a ticket, sending an SDP offer in a ``live_view`` message, and
taking the SDP answer the server sends back. The socket then stays open for
as long as the live view does: Ring ends the video when it closes, and
expects a ping on it every few seconds. What is sent and received:

* out ``live_view``: the offer, for one camera (``doorbot_id``).
* in ``session_created``: the session's ID, which later messages carry.
* in ``sdp``: the answer. Then out ``activate_session``, without which Ring
  ends the session after about a minute, and ``stream_options``.
* in ``ice``: a further remote ICE candidate. out ``ice``: each of ours.
* out ``ping`` every five seconds; in ``pong``.
* in ``close``: Ring ended the live view, with a reason.

Ring publishes none of this. It is what the open-source clients
python-ring-doorbell and ring-client-api do, and Ring can change it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Any, Final, Protocol, Self

from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCRtpReceiver,
    RTCSessionDescription,
)
from aiortc.contrib.media import MediaBlackhole
from aiortc.sdp import candidate_from_sdp

from common.ring.client import USER_AGENT, LiveView, signalling_url
from edge.nest.webrtc import STUN_SERVER, log_discarded_rtp

log = logging.getLogger(__name__)

PING_SECONDS: Final = 5.0
ANSWER_TIMEOUT_SECONDS: Final = 25.0
"""Wait for Ring's answer. A camera on battery has to wake before Ring answers."""
TRACK_TIMEOUT_SECONDS: Final = 15.0
SOCKET_OPEN_SECONDS: Final = 10.0
MAX_MESSAGE_BYTES: Final = 1 << 20
AUDIO_CODECS: Final = ("audio/opus", "audio/pcmu")
# Ring cameras that send H264 are the ones aiortc can decode. rtx is kept so
# lost packets can be retransmitted.
VIDEO_CODECS: Final = ("video/h264", "video/rtx")

_CANDIDATE_LINE: Final = "a=candidate:"
_SENDRECV: Final = re.compile(r"(?m)^a=sendrecv(?=\r?$)")
_RECVONLY: Final = re.compile(r"(?m)^a=recvonly\r?$")


class RingLiveError(RuntimeError):
    """A live view could not be set up, or Ring ended it while it was."""


class Signalling(Protocol):
    """The WebSocket to Ring's signalling server; tests fake this."""

    async def send(self, message: str) -> None:
        """Send one text message."""

    async def recv(self) -> str | bytes:
        """Wait for the next message; raises once the socket has closed."""

    async def close(self) -> None:
        """Close the socket."""


Connect = Callable[[str], Awaitable[Signalling]]
"""Opens the signalling socket at a URL that holds the ticket."""


class LiveTickets(Protocol):
    """Hands out what one live view of a camera needs; the lechuza API does."""

    def live(self, camera_id: str) -> LiveView:
        """Return the camera's device and a ticket for the signalling socket."""


async def connect_signalling(url: str) -> Signalling:
    """Open Ring's signalling socket.

    Args:
        url: From :func:`common.ring.client.signalling_url`. It holds the
            ticket, so it is never logged.

    Returns:
        The open socket.

    Raises:
        RingLiveError: If the socket does not open. The message names the
            failure and never the URL.
    """
    # Imported here so the websockets package loads only on hosts with a Ring camera.
    from websockets.asyncio.client import connect  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    try:
        socket: Signalling = await connect(
            url,
            user_agent_header=USER_AGENT,
            open_timeout=SOCKET_OPEN_SECONDS,
            max_size=MAX_MESSAGE_BYTES,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # Never the exception's own text or chain: either may quote the URL.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        detail = f"HTTP {status}" if status else type(exc).__name__
        msg = f"ring's signalling socket did not open: {detail}"
        raise RingLiveError(msg) from None
    return socket


def new_peer_connection() -> RTCPeerConnection:
    """Create a receive-only peer connection for a Ring camera.

    Returns:
        A peer connection with a recvonly audio transceiver (Opus or PCMU) and
        a recvonly H264 video transceiver, in the order Ring's own clients offer.
    """
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[RTCIceServer(urls=STUN_SERVER)]))
    audio = pc.addTransceiver("audio", direction="recvonly")
    audio_caps = RTCRtpReceiver.getCapabilities("audio")
    audio_codecs = audio_caps.codecs if audio_caps else []
    audio.setCodecPreferences([c for c in audio_codecs if c.mimeType.lower() in AUDIO_CODECS])
    video = pc.addTransceiver("video", direction="recvonly")
    video_caps = RTCRtpReceiver.getCapabilities("video")
    video_codecs = video_caps.codecs if video_caps else []
    video.setCodecPreferences([c for c in video_codecs if c.mimeType.lower() in VIDEO_CODECS])
    return pc


async def build_offer(pc: RTCPeerConnection) -> str:
    """Create and apply a local offer.

    aiortc gathers ICE candidates during setLocalDescription, so the returned
    SDP already lists them. The video codec preferences are cleared once the
    offer is made: they exist to keep other codecs out of the offer, and left
    in place aiortc would also filter the answer with them.

    Args:
        pc: A peer connection from :func:`new_peer_connection`.

    Returns:
        The offer SDP.
    """
    await pc.setLocalDescription(await pc.createOffer())
    sdp: str = pc.localDescription.sdp
    for transceiver in pc.getTransceivers():
        if transceiver.kind == "video":
            transceiver.setCodecPreferences([])
    return sdp


def local_candidates(sdp: str) -> list[tuple[int, str]]:
    """The ICE candidates an SDP lists, each with the index of its media section.

    Args:
        sdp: A local description after ICE gathering.

    Returns:
        ``(m-line index, "candidate:...")`` pairs, in the SDP's order.
    """
    found: list[tuple[int, str]] = []
    index = -1
    for line in sdp.splitlines():
        if line.startswith("m="):
            index += 1
        elif index >= 0 and line.startswith(_CANDIDATE_LINE):
            found.append((index, line.removeprefix("a=")))
    return found


def answer_directions(offer_sdp: str, answer_sdp: str) -> str:
    """Make an answer's media directions ones a receive-only offer allows.

    Ring answers ``a=sendrecv`` to media offered ``a=recvonly``. The answer to
    a receive-only offer may only send (RFC 3264), so such sections are
    rewritten to ``a=sendonly``. Other sections are left as they are.

    Args:
        offer_sdp: The offer that was sent.
        answer_sdp: Ring's answer.

    Returns:
        The answer, with those directions corrected.
    """
    offers = re.split(r"(?m)^m=", offer_sdp)
    answers = re.split(r"(?m)^m=", answer_sdp)
    for index in range(1, min(len(offers), len(answers))):
        if _RECVONLY.search(offers[index]):
            answers[index] = _SENDRECV.sub("a=sendonly", answers[index])
    return "m=".join(answers)


def describe_media(sdp: str) -> str:
    """The media sections and codecs of an SDP, for a log line; nothing secret.

    Args:
        sdp: Any SDP.

    Returns:
        Its ``m=`` and ``a=rtpmap`` lines, joined.
    """
    return " | ".join(
        line.strip() for line in sdp.splitlines() if line.startswith(("m=", "a=rtpmap:"))
    )


class RingLiveStream:
    """Async context manager that holds a live view of one Ring camera open.

    On entry it gets a ticket, opens the signalling socket, negotiates the
    session and waits for the video track. While open, it pings the socket
    and takes further ICE candidates. ``ended`` is set when the live view can
    no longer continue: Ring closed it (it ends every live view after a
    while), the socket dropped, or the connection failed. On exit the socket
    and the peer connection are closed, which ends the session at Ring.

    Attributes:
        video: The remote video track, available after entry.
        ended: Set when the live view has stopped.
    """

    def __init__(
        self,
        tickets: LiveTickets,
        camera_id: str,
        *,
        connect: Connect = connect_signalling,
        answer_timeout: float = ANSWER_TIMEOUT_SECONDS,
        track_timeout: float = TRACK_TIMEOUT_SECONDS,
        ping_seconds: float = PING_SECONDS,
    ) -> None:
        """Initialize the stream.

        Args:
            tickets: Source of the camera's device and a signalling ticket.
            camera_id: The camera, as ``tickets`` knows it.
            connect: Opens the signalling socket, injectable for tests.
            answer_timeout: Seconds to wait for Ring's SDP answer.
            track_timeout: Seconds to wait for the video track after the answer.
            ping_seconds: Seconds between pings on the signalling socket.
        """
        self._tickets = tickets
        self._camera_id = camera_id
        self._connect = connect
        self._answer_timeout = answer_timeout
        self._track_timeout = track_timeout
        self._ping_seconds = ping_seconds
        self._pc: RTCPeerConnection | None = None
        self._socket: Signalling | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._blackhole = MediaBlackhole()
        self._dialog_id = str(uuid.uuid4())
        self._doorbot_id = 0
        self._session_id: str | None = None
        self._waiting: list[tuple[str, dict[str, Any]]] = []
        self._offer = ""
        self._answered = asyncio.Event()
        self._early_candidates: list[tuple[str, int]] = []
        self._closed_because = ""
        self.video: MediaStreamTrack | None = None
        self.ended = asyncio.Event()

    @property
    def session_id(self) -> str | None:
        """Ring's ID for the session, or None before Ring has made one."""
        return self._session_id

    async def __aenter__(self) -> Self:
        """Negotiate the live view and wait for video.

        Returns:
            This stream.

        Raises:
            RingLiveError: If Ring closes the live view before it starts.
            TimeoutError: If no answer or no video track arrives in time.
        """
        pc = self._pc = new_peer_connection()
        got_video = asyncio.Event()

        @pc.on("track")
        def on_track(track: MediaStreamTrack) -> None:
            log.info("received %s track", track.kind)
            if track.kind == "video":
                self.video = track
                got_video.set()
            else:
                # Audio is discarded. Unread tracks buffer frames without bound.
                self._blackhole.addTrack(track)

        @pc.on("connectionstatechange")
        async def on_state() -> None:
            log.info("connection state: %s", pc.connectionState)
            if pc.connectionState in {"failed", "closed"}:
                self.ended.set()

        try:
            self._offer = await build_offer(pc)
            live = await asyncio.to_thread(self._tickets.live, self._camera_id)
            self._doorbot_id = int(live.device_id)
            url = signalling_url(live.ticket, str(uuid.uuid4()))
            self._socket = await self._connect(url)
            await self._send(
                "live_view",
                {
                    "doorbot_id": self._doorbot_id,
                    "stream_options": {"audio_enabled": True, "video_enabled": True},
                    "sdp": self._offer,
                    "type": "offer",
                },
            )
            for index, candidate in local_candidates(self._offer):
                await self._send(
                    "ice",
                    {"doorbot_id": self._doorbot_id, "ice": candidate, "mlineindex": index},
                )
            self._tasks.append(asyncio.create_task(self._read()))
            await self._until(self._answered, self._answer_timeout, "ring sent no answer")
            await self._blackhole.start()
            await self._until(got_video, self._track_timeout, "ring sent no video track")
        except BaseException:
            # Covers a timeout, a refusal and cancellation alike: the socket and
            # the peer connection must not outlive the attempt.
            await self.__aexit__(None, None, None)
            raise
        self._tasks.append(asyncio.create_task(self._ping()))
        log.info("ring live view started")
        return self

    async def _until(self, event: asyncio.Event, timeout: float, what: str) -> None:
        """Wait for ``event``, giving up if the live view ends first or time runs out."""
        wanted = asyncio.create_task(event.wait())
        over = asyncio.create_task(self.ended.wait())
        try:
            await asyncio.wait({wanted, over}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (wanted, over):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        if event.is_set():
            return
        if self.ended.is_set():
            raise RingLiveError(self._closed_because or "ring closed the live view")
        raise TimeoutError(f"{what} in {timeout:.0f}s")

    # -- signalling -------------------------------------------------------------

    async def _send(self, method: str, body: dict[str, Any]) -> None:
        if self._socket is None:
            return
        message = {"method": method, "dialog_id": self._dialog_id, "body": body}
        await self._socket.send(json.dumps(message))

    async def _send_in_session(self, method: str, body: dict[str, Any] | None = None) -> None:
        """Send a message that names the session; held until Ring has made one."""
        if self._session_id is None:
            self._waiting.append((method, body or {}))
            return
        await self._send(
            method,
            {**(body or {}), "doorbot_id": self._doorbot_id, "session_id": self._session_id},
        )

    async def _read(self) -> None:
        """Take Ring's messages until the socket closes; that ends the live view."""
        socket = self._socket
        try:
            while socket is not None:
                raw = await socket.recv()
                try:
                    message = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(message, dict):
                    continue
                body = message.get("body")
                await self._handle(
                    str(message.get("method") or ""), body if isinstance(body, dict) else {}
                )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # A closed socket, or an answer aiortc cannot use: either way it is over.
            self._closed_because = self._closed_because or f"{type(exc).__name__}: {exc}"
            log.warning("ring signalling ended: %s", self._closed_because)
        finally:
            self.ended.set()

    async def _handle(self, method: str, body: dict[str, Any]) -> None:
        if body.get("doorbot_id") not in (None, self._doorbot_id):
            return  # about another camera of the account
        session_id = body.get("session_id")
        if method in ("session_created", "session_started") and session_id:
            if self._session_id is None:
                self._session_id = str(session_id)
                waiting, self._waiting = self._waiting, []
                for held_method, held_body in waiting:
                    await self._send_in_session(held_method, held_body)
            return
        if session_id and self._session_id and str(session_id) != self._session_id:
            return  # about another session
        if method == "sdp":
            await self._answer(str(body.get("sdp") or ""))
        elif method == "ice":
            await self._remote_candidate(str(body.get("ice") or ""), body.get("mlineindex"))
        elif method == "ping":
            await self._send_in_session("pong")
        elif method == "close":
            reason = body.get("reason")
            self._closed_because = (
                f"ring closed the live view: {reason.get('code')} {reason.get('text')}"
                if isinstance(reason, dict)
                else "ring closed the live view"
            )
            log.info("%s", self._closed_because)
            self.ended.set()
        elif method == "notification":
            log.debug("ring notification: %s", body.get("text"))

    async def _answer(self, sdp: str) -> None:
        pc = self._pc
        if pc is None or not sdp or self._answered.is_set():
            return
        answer = answer_directions(self._offer, sdp)
        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=answer, type="answer"))
        except Exception:
            # Most likely a codec aiortc does not have: say what Ring offered.
            log.warning("ring's answer could not be used: %s", describe_media(sdp))
            raise
        log_discarded_rtp(pc)
        early, self._early_candidates = self._early_candidates, []
        self._answered.set()
        for candidate, index in early:
            await self._remote_candidate(candidate, index)
        # Without activate_session Ring ends the session after about a minute.
        await self._send_in_session("activate_session")
        await self._send_in_session(
            "stream_options", {"audio_enabled": True, "video_enabled": True}
        )

    async def _remote_candidate(self, text: str, index: object) -> None:
        pc = self._pc
        if pc is None or not text or not isinstance(index, int):
            return
        if not self._answered.is_set():
            self._early_candidates.append((text, index))
            return
        try:
            candidate = candidate_from_sdp(text.split(":", 1)[1] if ":" in text else text)
            candidate.sdpMLineIndex = index
            await pc.addIceCandidate(candidate)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # One unusable candidate is not the end: the answer carries candidates too.
            log.debug("ring ice candidate skipped: %s", type(exc).__name__)

    async def _ping(self) -> None:
        while not self.ended.is_set():
            await asyncio.sleep(self._ping_seconds)
            try:
                await self._send_in_session("ping")
            except Exception as exc:  # pylint: disable=broad-exception-caught
                self._closed_because = self._closed_because or f"ping failed: {type(exc).__name__}"
                self.ended.set()
                return

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """End the live view and release resources.

        Args:
            exc_type: Exception type, if the block raised.
            exc: Exception, if the block raised.
            tb: Traceback, if the block raised.
        """
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        socket = self._socket
        if socket is not None:
            # Closing the socket ends the live view; the close message is a courtesy.
            if self._session_id is not None:
                with contextlib.suppress(Exception):
                    await self._send_in_session("close", {"reason": {"code": 0, "text": ""}})
            self._socket = None
            with contextlib.suppress(Exception):
                await socket.close()
        await self._blackhole.stop()
        if self._pc is not None:
            await self._pc.close()
            self._pc = None
        self.ended.set()
