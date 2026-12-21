"""Which requests the API works on: a lane for edges, a lane for people, and per-address rates.

The API can work on only so many requests at once (``api.db.max_in_flight``).
When every request shared that one limit, a flood of page loads from the
public site took all of it and the edge's uploads waited behind them, so
sightings stopped being stored. Now ``/v1/agent/*`` and everything else
each have their own lane, sized by ``api.db.lane_sizes``; a full page lane
no longer costs the edge anything.

A lane also bounds how many requests may wait for it. Past that the
request is refused at once with a 503, which is cheaper for everyone than
a queue that only grows.

Per-address rates sit in front of the lanes and cost no database work:
one on page requests, and one on agent requests that were refused for a
bad key, so guessing keys cannot fill the edge's lane either. Three paths
spend from a tighter bucket as well. ``/search`` is the plate lookup, and
nobody reading the site needs more than a search every few seconds.
``/map/sightings`` is the map's lookup: it counts a period's sightings at
every camera, and anyone may ask it, so it has a bucket of its own. The
full-size frames (``frame.jpg``, ``annotated.jpg``, 2560x1440 from the
front gate) are the bytes that cost money: anyone may view the site, so
without a limit anyone could pull every frame out of S3 at the owner's
expense. Frames also have one bucket shared by every address, which caps
what many addresses together can pull.
Addresses are the ones Caddy reports; a flood from many addresses still
needs a limit in front of the app (see docs/DEPLOY.md).

Visitors' images and everyone's thumbnails are read from the bucket by the
API (``api.images``), and a read can take seconds when S3 is slow. Those
reads have lanes of their own:
the request first gives back its page-lane slot and database connection,
then waits here, so slow reads delay other images and never a page.
Accounts' thumbnails have a lane apart from visitors' images, so neither
crowd can keep the other's pictures waiting. A visitor's thumbnail that has
to be made costs a read of the full frame, and spends from the frame
buckets like one (``Gate.frame_read``); the tokens are given back when no
frame turns out to be read (``Gate.frame_unread``).

Everything here runs on the event loop, in the session middleware, so it
needs no locks. Counts live in the API process's memory: the host runs
one API process, and a restart forgetting them is acceptable.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

UI_WAITING = 60
"""Page requests that may queue for a slot: about four pages' worth of work."""

AGENT_WAITING = 40
"""Agent requests that may queue; the edge keeps unsent events and retries."""

IMAGE_SLOTS = 8
"""Bucket reads for visitors' images at once. Each holds a worker thread and
nothing else; with the other lanes that stays under ``api.db.THREADS``."""

IMAGE_WAITING = 200
"""Image reads that may queue: two of the largest timeline pages' worth of
thumbnails. Waiting costs no thread."""

ACCOUNT_IMAGE_SLOTS = 4
"""Bucket reads for accounts' thumbnails at once, in a lane visitors cannot
fill. With ``IMAGE_SLOTS`` and the other lanes, still under ``api.db.THREADS``."""

ACCOUNT_IMAGE_WAITING = 200
"""Accounts' reads that may queue: two accounts' largest timeline pages."""

IMAGES_PER_ADDRESS = 120
"""Image reads one address, or one account, may have in the lane at once,
reading or waiting: the hundred thumbnails of an account's largest timeline
page, or a visitor's fifty images, and a few more. Accounts are counted
apart, since a household shares one address. The rest of the lane stays
free for everyone else."""

IMAGE_WAIT_S = 15.0
"""Longest an image read waits for a slot before it is refused."""

UI_BURST = 300
UI_PER_SECOND = 15.0
"""Page requests per address. One timeline page is itself plus two images per
card, about fifty requests (two hundred at the largest page size a signed-in
account may choose), and it re-fetches itself every five seconds."""

SEARCH_BURST = 20
SEARCH_PER_SECOND = 1 / 3
"""Searches per address: 20 at once, then one every three seconds."""

MAP_BURST = 30
MAP_PER_SECOND = 0.5
"""Map lookups per address: 30 at once, then one every two seconds. The page
asks once when it opens and once for each change of subject or period."""

FRAME_BURST = 150
FRAME_PER_SECOND = 1.0
"""Full-size frames per address: a frame opened from a card, or read from
the bucket to make a visitor's thumbnail (``Gate.frame_read``). Three of a
visitor's timeline pages may be made at once; thumbnails already made are free."""

FRAMES_EVERYONE_BURST = 600
FRAMES_EVERYONE_PER_SECOND = 10.0
"""Full-size frames for all addresses together: at most about 4 MB/s of S3
egress, or about 7 MB/s read from the bucket for thumbnails."""

FULL_FRAMES = frozenset({"frame.jpg", "annotated.jpg"})
EVERYONE = "*"
"""The key of a bucket every address shares."""

AGENT_DENIED_BURST = 20
AGENT_DENIED_PER_SECOND = 0.1
"""Refused agent requests per address: 20 at once, then one every ten seconds."""

RETRY_AFTER_S = 2
MAX_KEYS = 50_000
"""Bound on remembered addresses, so a spray of them cannot exhaust memory."""


class BusyError(Exception):
    """The lane is full and so is its queue."""


@dataclass(frozen=True)
class LaneLoad:
    """A lane at one moment, for the admin health page (``api.health``)."""

    slots: int
    busy: int
    """Requests holding a slot."""
    waiting: int
    max_waiting: int
    refused: int
    """Requests turned away since the process started: the queue was full or the wait ran out."""


class Lane:
    """A fixed number of slots with a bounded queue behind them."""

    def __init__(self, slots: int, max_waiting: int) -> None:
        self._slots = asyncio.Semaphore(slots)
        self._size = slots
        self._max_waiting = max_waiting
        self._waiting = 0
        self._busy = 0
        self._refused = 0

    def load(self) -> LaneLoad:
        """How full the lane is now, and how many requests it has refused since the start."""
        return LaneLoad(self._size, self._busy, self._waiting, self._max_waiting, self._refused)

    @asynccontextmanager
    async def admit(self, max_wait_s: float | None = None) -> AsyncIterator[None]:
        """Hold a slot for the body, waiting for one if the queue has room.

        Args:
            max_wait_s: Give up after waiting this long for a slot; forever when ``None``.

        Raises:
            BusyError: Every slot is taken and the queue is full, or the wait ran out.
        """
        if self._slots.locked() and self._waiting >= self._max_waiting:
            self._refused += 1
            raise BusyError
        self._waiting += 1
        try:
            await asyncio.wait_for(self._slots.acquire(), max_wait_s)
        except TimeoutError:
            self._refused += 1
            raise BusyError from None
        finally:
            self._waiting -= 1
        self._busy += 1
        try:
            yield
        finally:
            self._busy -= 1
            self._slots.release()


class RateLimiter:
    """A token bucket per key: ``burst`` at once, refilled at ``per_second``."""

    def __init__(
        self,
        burst: int,
        per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._burst = float(burst)
        self._rate = per_second
        self._clock = clock
        # key -> (tokens left, when that was true); a missing key is a full bucket.
        self._buckets: dict[str, tuple[float, float]] = {}

    def _tokens(self, key: str, now: float) -> float:
        tokens, stamp = self._buckets.get(key, (self._burst, now))
        return min(self._burst, tokens + (now - stamp) * self._rate)

    def spent(self, key: str) -> bool:
        """True when the key has no token left; takes none."""
        return self._tokens(key, self._clock()) < 1.0

    def retry_after(self, key: str) -> int:
        """Whole seconds until the key has a token again; 0 when it has one now."""
        tokens = self._tokens(key, self._clock())
        if tokens >= 1.0:
            return 0
        if self._rate <= 0:
            return RETRY_AFTER_S
        return max(1, math.ceil((1.0 - tokens) / self._rate))

    def take(self, key: str) -> bool:
        """Take one token; False when the key has none left."""
        now = self._clock()
        tokens = self._tokens(key, now)
        if tokens < 1.0:
            return False
        if key not in self._buckets and len(self._buckets) >= MAX_KEYS:
            self._forget(now)
        self._buckets[key] = (tokens - 1.0, now)
        return True

    def give_back(self, key: str) -> None:
        """Return a token taken for work that was then not done."""
        now = self._clock()
        if key in self._buckets:
            self._buckets[key] = (min(self._burst, self._tokens(key, now) + 1.0), now)

    def _forget(self, now: float) -> None:
        """Drop buckets that have refilled; if none have, the longest remembered."""
        for key in [k for k in self._buckets if self._tokens(k, now) >= self._burst]:
            del self._buckets[key]
        while len(self._buckets) >= MAX_KEYS:
            del self._buckets[next(iter(self._buckets))]


def _refused(status: int, detail: str, retry_after: int = RETRY_AFTER_S) -> Response:
    return JSONResponse(
        {"detail": detail}, status_code=status, headers={"Retry-After": str(retry_after)}
    )


class Gate:
    """One app's lanes and rates; tests swap the parts for smaller ones."""

    def __init__(self, agent_slots: int, ui_slots: int) -> None:
        self.agent_lane = Lane(agent_slots, AGENT_WAITING)
        self.ui_lane = Lane(ui_slots, UI_WAITING)
        self.image_lane = Lane(IMAGE_SLOTS, IMAGE_WAITING)
        self.account_image_lane = Lane(ACCOUNT_IMAGE_SLOTS, ACCOUNT_IMAGE_WAITING)
        self.images_per_address = IMAGES_PER_ADDRESS
        self.image_wait_s = IMAGE_WAIT_S
        # address -> image reads it has in the lane now, and requests waiting
        # for another's read (``wait_for_read``); absent means none.
        self._image_reads: dict[str, int] = {}
        self.ui_rate = RateLimiter(UI_BURST, UI_PER_SECOND)
        self.search_rate = RateLimiter(SEARCH_BURST, SEARCH_PER_SECOND)
        self.map_rate = RateLimiter(MAP_BURST, MAP_PER_SECOND)
        self.frame_rate = RateLimiter(FRAME_BURST, FRAME_PER_SECOND)
        self.frames_everyone = RateLimiter(FRAMES_EVERYONE_BURST, FRAMES_EVERYONE_PER_SECOND)
        self.agent_denied = RateLimiter(AGENT_DENIED_BURST, AGENT_DENIED_PER_SECOND)

    def loads(self) -> dict[str, LaneLoad]:
        """Each lane's load now, by what it carries."""
        return {
            "edge agents": self.agent_lane.load(),
            "pages": self.ui_lane.load(),
            "visitors' images": self.image_lane.load(),
            "accounts' thumbnails": self.account_image_lane.load(),
        }

    def _path_rates(self, path: str, address: str) -> list[tuple[RateLimiter, str]]:
        """The tighter buckets a page request also spends from, with their keys."""
        if path == "/search":
            return [(self.search_rate, address)]
        if path == "/map/sightings":
            return [(self.map_rate, address)]
        if path.startswith("/img/") and path.rsplit("/", 1)[-1] in FULL_FRAMES:
            return self._frame_rates(address)
        return []

    def _frame_rates(self, address: str) -> list[tuple[RateLimiter, str]]:
        """The buckets a read of a full-size frame spends from, with their keys."""
        return [(self.frame_rate, address), (self.frames_everyone, EVERYONE)]

    def frame_read(self, request: Request) -> Response | None:
        """Spend a full-size frame's tokens for a read the path did not charge; a 429 if spent.

        A thumbnail's path is not rate-limited as a frame, since one already
        made costs nothing to send again. Making one reads the whole frame
        from the bucket, so that read is charged here, when it is about to
        happen. Nothing is taken from one bucket when the other is spent.
        If the frame is then not read, ``frame_unread`` gives the tokens back.
        """
        address = request.client.host if request.client else ""
        rates = self._frame_rates(address)
        for rate, key in rates:
            if rate.spent(key):
                return _refused(429, "too many requests", rate.retry_after(key))
        for rate, key in rates:
            rate.take(key)
        return None

    def frame_unread(self, request: Request) -> None:
        """Give back what ``frame_read`` took, for a frame that was not read after all.

        The browser's copy was still good, say, or the read was refused. A
        visitor asking whether held thumbnails are still good then spends
        nothing, however many are asked about.
        """
        address = request.client.host if request.client else ""
        for rate, key in self._frame_rates(address):
            rate.give_back(key)

    async def serve(
        self, request: Request, handle: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Run ``handle`` in the request's lane, or refuse with a 429 or a 503."""
        address = request.client.host if request.client else ""
        is_agent = request.url.path.startswith("/v1/agent/")
        if is_agent:
            if self.agent_denied.spent(address):
                return _refused(429, "too many requests with a bad agent key")
        elif not self.ui_rate.take(address):
            return _refused(429, "too many requests")
        else:
            for rate, key in self._path_rates(request.url.path, address):
                if not rate.take(key):
                    return _refused(429, "too many requests", rate.retry_after(key))
        lane = self.agent_lane if is_agent else self.ui_lane
        try:
            async with lane.admit():
                response = await handle(request)
        except BusyError:
            return _refused(503, "busy, try again shortly")
        if is_agent and response.status_code in {401, 403}:
            self.agent_denied.take(address)
        return response

    async def read_image(
        self, request: Request, read: Callable[[], Response], reader: str = ""
    ) -> Response:
        """Run ``read``, which blocks on the bucket, on a thread in the image lane, or refuse.

        Call once the request is out of ``serve``, holding no page-lane slot.
        One address may fill only part of the lane, and nothing waits in it
        for long, so one reader or a slow bucket cannot keep everyone's
        images queued. An account's read goes in the accounts' lane, which
        visitors' reads never enter.

        Args:
            request: The request for the image.
            read: Reads and answers it.
            reader: The account reading, which takes its own share of the
                accounts' lane, so people at home behind one address each
                have one. Empty for a visitor, who takes the address's
                share of the visitors' lane.
        """
        address = reader or (request.client.host if request.client else "")
        if not self._count_image(address):
            return _refused(429, "too many images at once")
        lane = self.account_image_lane if reader else self.image_lane
        try:
            async with lane.admit(self.image_wait_s):
                return await run_in_threadpool(read)
        except BusyError:
            return _refused(503, "busy, try again shortly")
        finally:
            self._uncount_image(address)

    async def wait_for_read(
        self, request: Request, done: asyncio.Event, max_wait_s: float, reader: str = ""
    ) -> Response | None:
        """Wait for another request's read of the same image to finish, or refuse.

        The wait is outside the lanes and holds no thread, but it counts
        toward the address's share like a read, so one address cannot have
        more requests open by asking for one image many times.

        Args:
            request: The request that waits.
            done: Set when the other request has its answer.
            max_wait_s: Give up after this long.
            reader: As for ``read_image``.

        Returns:
            ``None`` once ``done`` is set; a 429 when the address has too
            many images open, a 503 when the wait ran out.
        """
        address = reader or (request.client.host if request.client else "")
        if not self._count_image(address):
            return _refused(429, "too many images at once")
        try:
            await asyncio.wait_for(done.wait(), max_wait_s)
        except TimeoutError:
            return _refused(503, "busy, try again shortly")
        finally:
            self._uncount_image(address)
        return None

    def _count_image(self, address: str) -> bool:
        """Count one more image request open for ``address``; False when it has its share."""
        mine = self._image_reads.get(address, 0)
        if mine >= self.images_per_address:
            return False
        self._image_reads[address] = mine + 1
        return True

    def _uncount_image(self, address: str) -> None:
        if self._image_reads[address] > 1:
            self._image_reads[address] -= 1
        else:
            del self._image_reads[address]
