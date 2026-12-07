"""Images for visitors: sent by the API itself, under a daily limit on bytes.

An account at home is redirected to a presigned S3 URL (``Storage.image_url``);
the bucket's policy allows reads from there, so that stays. The public is a
different matter: a presigned URL can be fetched from S3 any number of times
until it expires, by anyone it is passed to, and S3 has no rate limit.
Limits on how many URLs the API issues therefore leave downloads unbounded,
and the bucket's owner pays for every byte.

A visitor's image is therefore read by the API (through the VPC endpoint,
which costs nothing) and sent in the response. The bucket never answers the
public, a visitor never holds a URL to it, and every byte a visitor is sent
is one this process counted. ``ImageBudget`` stops at a number of bytes a
day, and at a share of that for any one address, so one reader cannot spend
everyone's; past it visitors get pages without pictures until the next UTC
day. A session counts only at home (``api.users.view_only``), so an account
away from home is a visitor here like any other.

The read does not happen inside the page request. The route looks the
event up and leaves the key on the request (``hand_over``); once the
request has given back its page-lane slot and its database connection, the
session middleware reads the bucket in a lane of its own
(``api.admission.Gate.image_lane``). A slow bucket then holds up images and
nothing else.

Timeline cards show ``thumb.jpg``, a copy of the annotated frame shrunk to
``THUMB_WIDTH`` (``shrink``): about a tenth of the full frame's bytes. A
timeline page of full 2560x1440 frames was some 20 MB, which made it slow
on any but the fastest connection. Thumbnails are made here, on the first
request for one, and kept in this process's memory (``ThumbCache``); the
bucket holds only what the edge uploaded. Accounts are sent them through
the API too (a presigned URL can only point at an object the bucket has),
uncounted, and read in a lane visitors' images do not share.

A thumbnail in memory is answered at once, without waiting in a lane
(``VisitorImages.send``). One that is not is read from the bucket by the
first request for it; others for the same frame wait for that read rather
than repeat it, and if it kept nothing, one of them at a time reads next.
A frame that cannot be decoded is kept as such, so it is read once and not
on every request.

The counts live in the API process's memory, like the rate limits in
``api.admission``: the host runs one API process, and a restart forgetting
the day's counts is acceptable.
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from PIL import Image

from api import users
from api.admission import Gate
from api.storage import Storage

log = logging.getLogger(__name__)

DAY_S = 86_400
GB = 1_000_000_000

VISITOR_CACHE_S = 900
"""How long a visitor's browser may keep an image without asking again: as
long as a presigned URL lived when visitors were sent those. A sighting's
pictures never change, but a sighting can be hidden or deleted and should
then stop showing soon. After this the browser asks again with the image's
ETag and, if the sighting is still shown, is told to keep its copy."""

ADDRESS_SHARE = 0.05
"""The most of a day's allowance one address may be sent: 1 GB of the default
20, about 2,500 full frames."""

MAX_ADDRESSES = 50_000
"""Bound on remembered addresses, so a spray of them cannot exhaust memory."""

IMAGE_PREFIX = "/img/"

_ETAG = re.compile(r'"[0-9A-Za-z-]{1,80}"')
"""An ETag as S3 writes one; anything else a browser sends is ignored."""

THUMB = "thumb.jpg"
"""The name a timeline card asks for its frame by."""

THUMB_WIDTH = 800
"""Widest a thumbnail is: a card's frame column at twice its usual width, for
sharp pictures on high-density screens. A 2560x1440 frame becomes about 60 KB
instead of about 800 KB."""

THUMB_QUALITY = 72

THUMB_CACHE_BYTES = 48_000_000
"""Memory kept for thumbnails: some 750, a few timeline pages' worth."""

UNREADABLE = b""
"""Kept in place of a thumbnail when the frame could not be decoded: a cut-off
upload, say. The frame will not change, so it is not read again."""

_THUMB_TAG = f"-t{THUMB_WIDTH}"
"""Added inside the frame's ETag to make the thumbnail's, so a change of size is a new ETag."""


def shrink(data: bytes) -> bytes:
    """A JPEG of ``data`` no wider than ``THUMB_WIDTH``.

    ``draft`` has the decoder scale the frame down while it decodes, which
    is most of the saving: a 2560x1440 frame takes about 12 ms. The box
    asked for has the frame's shape; a square one would leave a wide frame
    undecimated, since the decoder scales only while both sides still fit.
    """
    with Image.open(io.BytesIO(data)) as source:
        width, height = source.size
        source.draft("RGB", (THUMB_WIDTH, max(1, THUMB_WIDTH * height // max(1, width))))
        image = source.convert("RGB")
    image.thumbnail((THUMB_WIDTH, THUMB_WIDTH * 4))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=THUMB_QUALITY, optimize=True, progressive=True)
    return out.getvalue()


def thumb_etag(source_etag: str) -> str:
    """The thumbnail's ETag from the frame's: ``"abc"`` becomes ``"abc-t800"``."""
    return f'"{source_etag.strip(chr(34))}{_THUMB_TAG}"' if source_etag else ""


def frame_etag(etag: str) -> str | None:
    """The frame's ETag inside a thumbnail's, or ``None`` if it is not one of ours."""
    inner = etag.strip('"')
    return f'"{inner.removesuffix(_THUMB_TAG)}"' if inner.endswith(_THUMB_TAG) else None


class ThumbCache:
    """Thumbnails by the frame's key, the least recently used dropped first; thread-safe.

    A frame never changes once uploaded, so an entry is good until it is
    dropped; whether its sighting may still be shown is the route's to say,
    on every request.
    """

    def __init__(self, max_bytes: int = THUMB_CACHE_BYTES) -> None:
        self.max_bytes = max_bytes
        self._entries: OrderedDict[str, tuple[str, bytes]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> tuple[str, bytes] | None:
        """``(etag, jpeg)`` for the frame at ``key``, if it is kept."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(self, key: str, etag: str, data: bytes) -> None:
        """Keep a thumbnail, dropping the oldest until it fits."""
        if len(data) > self.max_bytes:
            return
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._bytes -= len(old[1])
            self._entries[key] = (etag, data)
            self._bytes += len(data)
            while self._bytes > self.max_bytes:
                _, (_, dropped) = self._entries.popitem(last=False)
                self._bytes -= len(dropped)

    def drop(self, keys: list[str]) -> None:
        """Forget the thumbnails of frames that are being deleted."""
        with self._lock:
            for key in keys:
                old = self._entries.pop(key, None)
                if old is not None:
                    self._bytes -= len(old[1])

    @property
    def size(self) -> int:
        """Bytes kept."""
        with self._lock:
            return self._bytes


class ImageBudget:
    """Bytes of images visitors may be sent in one UTC day; safe to share between threads.

    Args:
        bytes_per_day: The day's allowance; zero or less sends visitors no images.
        address_share: The fraction of it any one address may be sent.
        clock: Seconds since the epoch, for tests.
    """

    def __init__(
        self,
        bytes_per_day: int,
        *,
        address_share: float = ADDRESS_SHARE,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.bytes_per_day = max(0, bytes_per_day)
        self.bytes_per_address = int(self.bytes_per_day * address_share)
        self._clock = clock
        self._day = -1
        self._spent = 0
        self._by_address: dict[str, int] = {}
        self._warned = False
        self._lock = threading.Lock()

    def _roll(self, now: float) -> None:
        """Start new counts when the UTC day has changed. Call with the lock held."""
        day = int(now // DAY_S)
        if day != self._day:
            self._day, self._spent, self._warned = day, 0, False
            self._by_address.clear()

    def retry_after(self, address: str = "") -> int:
        """Seconds until ``address`` is sent images again; 0 while it may have one now.

        Args:
            address: Who is asking; empty asks only about the allowance everyone shares.
        """
        now = self._clock()
        with self._lock:
            self._roll(now)
            return self._wait(address, now)

    def _wait(self, address: str, now: float) -> int:
        """``retry_after`` with the lock held and the day rolled."""
        if self._spent >= self.bytes_per_day:
            if not self._warned:
                self._warned = True
                log.warning(
                    "visitor image budget spent; no more images for visitors today",
                    extra={"bytes_per_day": self.bytes_per_day, "spent": self._spent},
                )
        elif not address or self._by_address.get(address, 0) < self.bytes_per_address:
            return 0
        return max(1, int((self._day + 1) * DAY_S - now))

    def reserve(self, size: int, address: str = "") -> int:
        """Count ``size`` bytes for ``address`` if it may have an image now, in one step.

        Checking and counting together means images read at the same time
        cannot all pass on the same last bytes: at most the one image that
        crosses a limit runs over it.

        Returns:
            0 when the bytes were counted and may be sent; otherwise the
            seconds until ``address`` is sent images again, and nothing is counted.
        """
        now = self._clock()
        with self._lock:
            self._roll(now)
            wait = self._wait(address, now)
            if not wait:
                self._count(size, address)
            return wait

    def spend(self, size: int, address: str = "") -> None:
        """Count ``size`` bytes sent to a visitor at ``address``."""
        with self._lock:
            self._roll(self._clock())
            self._count(size, address)

    def _count(self, size: int, address: str) -> None:
        """Add to the day's counts. Call with the lock held and the day rolled."""
        self._spent += size
        if not address:
            return
        if address not in self._by_address and len(self._by_address) >= MAX_ADDRESSES:
            del self._by_address[next(iter(self._by_address))]
        self._by_address[address] = self._by_address.get(address, 0) + size

    @property
    def spent(self) -> int:
        """Bytes counted so far today."""
        with self._lock:
            self._roll(self._clock())
            return self._spent


@dataclass(frozen=True)
class Pending:
    """An image a route has agreed to send, still to be read from the bucket."""

    key: str
    thumb: bool = False
    """Send ``shrink`` of the object rather than the object."""
    counted: bool = True
    """Count it against the visitors' allowance; an account's thumbnail is not."""
    reader: str = ""
    """Whose share of the image lane it takes (``Gate.read_image``): an
    account's own, or, when empty, the address's."""


def hand_over(
    request: Request, key: str, *, thumb: bool = False, counted: bool = True, reader: str = ""
) -> Response:
    """Leave an image for the session middleware to send once the request's slot is free.

    Args:
        request: The request for the image.
        key: The object's key, taken from the event's row and never from the request.
        thumb: Send a thumbnail of the object (``shrink``).
        counted: Count the bytes against the visitors' allowance.
        reader: Whose share of the image lane the read takes; the address's when empty.

    Returns:
        A stand-in the middleware replaces with ``VisitorImages.response``.
    """
    request.state.image = Pending(key, thumb, counted, reader)
    return Response(status_code=200)


def pending(request: Request) -> Pending | None:
    """The image a route left on this request with ``hand_over``, if it left one."""
    return getattr(request.state, "image", None)


def _address(request: Request) -> str:
    return request.client.host if request.client else ""


def _held(request: Request) -> str | None:
    """The ETag of the copy the browser says it holds, if it names one as S3 would."""
    etag = request.headers.get("if-none-match", "")
    return etag if _ETAG.fullmatch(etag) else None


def _frame_was_read(request: Request) -> bool:
    """Whether making this request's thumbnail read a frame from the bucket (``_make``)."""
    return getattr(request.state, "frame_was_read", False)


def _unavailable() -> Response:
    """A 502 that says nothing about the bucket."""
    return JSONResponse(
        {"detail": "image unavailable"},
        status_code=502,
        headers={"Cache-Control": "no-store"},
    )


def _over_limit(wait: int) -> Response:
    return JSONResponse(
        {"detail": "images for visitors are over today's limit"},
        status_code=429,
        headers={"Retry-After": str(wait), "Cache-Control": "no-store"},
    )


class VisitorImages:
    """Reads an event's image from the bucket and answers a visitor with it.

    Args:
        storage: The bucket.
        budget: The day's allowance of bytes for visitors.
    """

    def __init__(
        self, storage: Storage, budget: ImageBudget, thumbs: ThumbCache | None = None
    ) -> None:
        self._storage = storage
        self.budget = budget
        self.thumbs = thumbs if thumbs is not None else ThumbCache()
        # frame key -> set once the request reading that frame has its answer.
        # Touched only on the event loop.
        self._making: dict[str, asyncio.Event] = {}

    async def send(self, request: Request, image: Pending, gate: Gate) -> Response:
        """The image a route left with ``hand_over``, read in the gate's image lane if need be.

        A thumbnail in memory is answered here and now: it needs no bucket
        read, so it should neither wait behind those nor be refused for
        them. When another request is already reading the same frame, this
        one waits for that, outside the lane, and usually finds the
        thumbnail made. If that read kept nothing (its browser's copy was
        still good, or it failed), one of those waiting reads next and the
        rest wait again, so a frame is never read twice at once; none waits
        longer than a read may wait for a slot. A visitor's read of a frame
        to make a thumbnail is charged as a full-size frame
        (``Gate.frame_read``), and only if the frame is in fact read.
        """
        if not image.thumb:
            return await gate.read_image(request, lambda: self.response(request, image))
        give_up = time.monotonic() + gate.image_wait_s
        while True:
            ready = self._from_memory(request, image)
            if ready is not None:
                return ready
            making = self._making.get(image.key)
            if making is None:
                break
            refused = await gate.wait_for_read(
                request, making, give_up - time.monotonic(), reader=image.reader
            )
            if refused is not None:
                return refused
        if image.counted:
            refused = gate.frame_read(request)
            if refused is not None:
                return refused
        mine = self._making[image.key] = asyncio.Event()
        try:
            return await gate.read_image(
                request, lambda: self.response(request, image), reader=image.reader
            )
        finally:
            if image.counted and not _frame_was_read(request):
                gate.frame_unread(request)
            del self._making[image.key]
            mine.set()

    def _from_memory(self, request: Request, image: Pending) -> Response | None:
        """The answer to a thumbnail request when the thumbnail is kept; never blocks."""
        kept = self.thumbs.get(image.key)
        return None if kept is None else self._kept(request, image, kept)

    def refusal(self, request: Request) -> Response | None:
        """A 429 for an image request that can be refused before any work is done on it.

        Away from home, or without a session cookie, the request is a
        visitor's whatever the event turns out to be, so once the allowance
        is spent it need not take a page-lane slot or look anything up to be
        told so. A cookie counts only at home: anywhere else it could be
        any string, sent to get past this. A browser asking whether its copy
        is still good is let through, since telling it so costs no allowance.
        """
        if not request.url.path.startswith(IMAGE_PREFIX) or _held(request):
            return None
        if users.COOKIE in request.cookies and not users.view_only(request):
            return None
        wait = self.budget.retry_after(_address(request))
        return _over_limit(wait) if wait else None

    def response(self, request: Request, image: Pending) -> Response:
        """The image, or why it cannot be had now. Blocks on the bucket; run it on a thread.

        Args:
            request: The request for the image: who asks, and the ETag of any copy they hold.
            image: What the route left with ``hand_over``.

        Returns:
            The image with a private cache lifetime and its ETag; 304 when
            the browser's copy is still the image, which costs none of the
            allowance and is answered even when that is spent; 429 with
            ``Retry-After`` when the allowance is spent; 404 when the object
            is gone; 502 when the bucket cannot be read.
        """
        if image.thumb:
            return self._guarded(lambda: self._thumb(request, image))
        return self._object(request, image)

    def _object(self, request: Request, image: Pending) -> Response:
        """``response`` for the object itself, as the edge uploaded it."""
        address = _address(request)
        held = _held(request)
        if held is None:
            # Nothing to compare, so the answer would be bytes: ask before reading.
            wait = self.budget.retry_after(address)
            if wait:
                return _over_limit(wait)
        try:
            found = self._storage.fetch(image.key, held)
            if found is None:
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            headers = {"Cache-Control": f"private, max-age={VISITOR_CACHE_S}"}
            if found.etag:
                headers["ETag"] = found.etag
            if found.body is None:
                return Response(status_code=304, headers=headers)
            # Counted by the size S3 reports, before the bytes are read.
            wait = self.budget.reserve(found.size, address)
            if wait:
                found.close()
                return _over_limit(wait)
            return Response(found.read(), media_type="image/jpeg", headers=headers)
        except Exception:  # pylint: disable=broad-exception-caught
            # Whatever went wrong between here and S3, the visitor learns only
            # that the picture is unavailable; the detail goes to the log.
            log.exception("could not read an image for a visitor")
            return _unavailable()

    def _guarded(self, send: Callable[[], Response]) -> Response:
        """``send``, or a 502 that says nothing about the bucket if it fails."""
        try:
            return send()
        except Exception:  # pylint: disable=broad-exception-caught
            log.exception("could not make a thumbnail")
            return _unavailable()

    def _thumb(self, request: Request, image: Pending) -> Response:
        """A thumbnail of the frame, from memory or made from the bucket's copy.

        A browser holding a thumbnail names its ETag, which carries the
        frame's, so the bucket can say the frame is unchanged without sending
        it. Only the thumbnail's bytes are counted.
        """
        kept = self.thumbs.get(image.key)
        if kept is None:
            made = self._make(request, image)
            if isinstance(made, Response):
                return made
            kept = made
        return self._kept(request, image, kept)

    def _kept(self, request: Request, image: Pending, kept: tuple[str, bytes]) -> Response:
        """The answer from a kept thumbnail: its bytes, or word the browser's copy is good."""
        etag, data = kept
        if data == UNREADABLE:
            return _unavailable()
        address = _address(request)
        held = _held(request)
        headers = {"Cache-Control": f"private, max-age={VISITOR_CACHE_S}"}
        if etag:
            headers["ETag"] = etag
        if held is not None and held == etag:
            return Response(status_code=304, headers=headers)
        if image.counted:
            wait = self.budget.reserve(len(data), address)
            if wait:
                return _over_limit(wait)
        return Response(data, media_type="image/jpeg", headers=headers)

    def _make(self, request: Request, image: Pending) -> tuple[str, bytes] | Response:
        """The thumbnail made from the bucket's frame and kept, or the answer to send instead.

        The allowance is checked before anything is read: with no held copy
        to compare, the answer would be bytes; with one the bucket may say it
        is still good, but if not, the frame is refused unread. A frame
        that cannot be decoded is kept as ``UNREADABLE``; running out of
        memory decoding one says nothing about the frame, and keeps nothing.
        Reading the frame is noted on the request, for ``send`` to charge.
        """
        held = _held(request)
        source_held = frame_etag(held) if held else None
        wait = self.budget.retry_after(_address(request)) if image.counted else 0
        if wait and source_held is None:
            return _over_limit(wait)
        found = self._storage.fetch(image.key, source_held)
        if found is None:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        etag = thumb_etag(found.etag)
        if found.body is None:
            headers = {"Cache-Control": f"private, max-age={VISITOR_CACHE_S}"}
            if etag:
                headers["ETag"] = etag
            return Response(status_code=304, headers=headers)
        if wait:
            found.close()
            return _over_limit(wait)
        request.state.frame_was_read = True
        frame = found.read()
        try:
            data = shrink(frame)
        except MemoryError:
            # Too many frames being decoded at once, not a bad frame: the next
            # request for it may well succeed, so this one fails alone.
            raise
        except Exception:  # pylint: disable=broad-exception-caught
            # Pillow raises many kinds of error for a bad file; all mean the same here.
            log.exception("could not shrink a frame", extra={"key": image.key})
            data = UNREADABLE
        self.thumbs.put(image.key, etag, data)
        return etag, data
