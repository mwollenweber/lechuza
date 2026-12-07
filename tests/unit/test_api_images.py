"""Tests for the day's allowance of image bytes for visitors."""

from __future__ import annotations

import asyncio
import io
import logging
import threading
from typing import cast

import pytest
from fastapi import Request
from PIL import Image
from PIL.JpegImagePlugin import JpegImageFile

from api import images
from api.admission import Gate, RateLimiter
from api.images import (
    DAY_S,
    GB,
    THUMB_WIDTH,
    ImageBudget,
    Pending,
    ThumbCache,
    VisitorImages,
    frame_etag,
    shrink,
    thumb_etag,
)
from api.storage import Fetched, Storage


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_images_stop_when_the_days_bytes_are_spent_and_resume_next_day() -> None:
    clock = Clock(10 * DAY_S + 3600)  # 01:00 UTC on some day
    budget = ImageBudget(1000, clock=clock)
    assert budget.retry_after() == 0
    budget.spend(600)
    assert budget.retry_after() == 0
    # The last image may run over: its size is known only once it is read.
    budget.spend(600)
    assert budget.spent == 1200
    assert budget.retry_after() == 23 * 3600
    clock.now += 22 * 3600
    assert budget.retry_after() == 3600
    clock.now += 3600
    assert budget.retry_after() == 0
    assert budget.spent == 0


def test_one_address_gets_a_share_and_the_rest_keep_theirs() -> None:
    clock = Clock(10 * DAY_S)
    budget = ImageBudget(1000, address_share=0.25, clock=clock)
    assert budget.bytes_per_address == 250
    budget.spend(200, "a")
    assert budget.retry_after("a") == 0
    budget.spend(200, "a")  # the last image may run over here too
    assert budget.retry_after("a") == DAY_S
    assert budget.retry_after("b") == 0
    assert budget.retry_after() == 0
    clock.now += DAY_S  # a new day forgets what each address was sent
    assert budget.retry_after("a") == 0
    # Once everyone's allowance is gone, an address that was sent nothing waits too.
    budget.spend(1000, "c")
    assert budget.retry_after("b") == DAY_S


def test_images_read_at_once_cannot_all_pass_on_the_same_last_bytes() -> None:
    budget = ImageBudget(1000, address_share=1, clock=Clock(0.0))
    budget.spend(900)
    # Eight reads each saw room; reserving lets one through and stops the rest.
    waits = [budget.reserve(400, "a") for _ in range(8)]
    assert waits[0] == 0
    assert all(wait == DAY_S for wait in waits[1:])
    assert budget.spent == 1300
    # The same for one address's share.
    shared = ImageBudget(1000, address_share=0.1, clock=Clock(0.0))
    assert [shared.reserve(100, "a") for _ in range(3)] == [0, DAY_S, DAY_S]
    assert shared.reserve(100, "b") == 0
    assert shared.spent == 200


def test_addresses_are_forgotten_rather_than_remembered_without_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(images, "MAX_ADDRESSES", 2)
    budget = ImageBudget(1000, address_share=0.1, clock=Clock(0.0))
    for address in ("a", "b", "c"):
        budget.spend(100, address)
    assert budget.retry_after("a") == 0  # the longest remembered was forgotten
    assert budget.retry_after("b") > 0
    assert budget.retry_after("c") > 0
    assert budget.spent == 300


def test_an_allowance_of_zero_sends_nothing() -> None:
    assert ImageBudget(0, clock=Clock(0.0)).retry_after() == DAY_S
    assert ImageBudget(0, clock=Clock(0.0)).retry_after("a") == DAY_S
    assert ImageBudget(-5, clock=Clock(0.0)).retry_after() == DAY_S


def test_running_out_is_logged_once_a_day(caplog: pytest.LogCaptureFixture) -> None:
    clock = Clock(0.0)
    budget = ImageBudget(10, clock=clock)
    budget.spend(10)
    with caplog.at_level(logging.WARNING, logger="api.images"):
        for _ in range(3):
            assert budget.retry_after() > 0
        assert caplog.text.count("visitor image budget spent") == 1
        clock.now += DAY_S
        budget.spend(10)
        assert budget.retry_after() > 0
        assert caplog.text.count("visitor image budget spent") == 2


def test_the_thumbnail_cache_drops_the_least_recently_used_first() -> None:
    cache = ThumbCache(max_bytes=10)
    cache.put("a", '"a"', b"aaaa")
    cache.put("b", '"b"', b"bbbb")
    assert cache.get("a") is not None  # a is now the most recent
    cache.put("c", '"c"', b"cccc")
    assert cache.get("b") is None
    assert cache.get("a") == ('"a"', b"aaaa")
    assert cache.size == 8
    cache.put("huge", '"h"', b"x" * 11)  # larger than the whole cache: not kept
    assert cache.get("huge") is None
    assert cache.size == 8


def test_a_thumbnails_etag_carries_the_frames() -> None:
    assert thumb_etag('"abc"') == f'"abc-t{THUMB_WIDTH}"'
    assert frame_etag(thumb_etag('"abc-2"')) == '"abc-2"'
    assert frame_etag('"abc"') is None
    assert thumb_etag("") == ""


def test_shrink_keeps_the_shape_and_never_enlarges() -> None:
    def jpeg(width: int, height: int) -> bytes:
        out = io.BytesIO()
        Image.new("RGB", (width, height), (40, 80, 120)).save(out, "JPEG")
        return out.getvalue()

    def size(data: bytes) -> tuple[int, int]:
        with Image.open(io.BytesIO(data)) as image:
            return image.size

    assert size(shrink(jpeg(2560, 1440))) == (THUMB_WIDTH, 450)
    assert size(shrink(jpeg(1920, 1080))) == (THUMB_WIDTH, 450)
    assert size(shrink(jpeg(640, 360))) == (640, 360)


def test_shrink_has_the_decoder_scale_a_wide_frame_down(monkeypatch: pytest.MonkeyPatch) -> None:
    decoded: list[tuple[int, int]] = []
    draft = JpegImageFile.draft

    def spy(self: JpegImageFile, *args: object) -> object:
        result = draft(self, *args)  # type: ignore[arg-type]
        decoded.append(self.size)
        return result

    monkeypatch.setattr(JpegImageFile, "draft", spy)
    out = io.BytesIO()
    Image.new("RGB", (2560, 1440)).save(out, "JPEG")
    shrink(out.getvalue())
    assert decoded == [(1280, 720)]


class SlowBucket:
    """Stands in for ``Storage``: one frame, handed over only once ``release`` is set."""

    def __init__(self) -> None:
        image = Image.new("RGB", (1600, 900), "gray")
        out = io.BytesIO()
        image.save(out, "JPEG")
        self.frame = out.getvalue()
        self.fetches = 0
        self.release = threading.Event()

    def fetch(self, _key: str, _if_none_match: str | None = None) -> Fetched:
        self.fetches += 1
        self.release.wait(5)
        return Fetched('"abc"', len(self.frame), io.BytesIO(self.frame))


def _thumb_request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/img/x/thumb.jpg",
            "query_string": b"",
            "headers": [],
            "client": ("203.0.113.9", 1234),
        }
    )


def test_requests_for_one_frames_thumbnail_at_once_read_the_bucket_once() -> None:
    async def scenario() -> None:
        bucket = SlowBucket()
        sender = VisitorImages(cast(Storage, bucket), ImageBudget(GB))
        gate = Gate(agent_slots=1, ui_slots=1)
        image = Pending("crops/x/annotated.jpg", thumb=True)
        asks = [asyncio.create_task(sender.send(_thumb_request(), image, gate)) for _ in range(5)]
        await asyncio.sleep(0.05)  # one reads; the rest wait for it, outside the lane
        bucket.release.set()
        answers = await asyncio.gather(*asks)
        assert [a.status_code for a in answers] == [200] * 5
        assert len({bytes(a.body) for a in answers}) == 1
        assert bucket.fetches == 1
        # Kept now, so it is sent even with no full-frame reads left.
        gate.frame_rate = RateLimiter(burst=0, per_second=0.0)
        assert (await sender.send(_thumb_request(), image, gate)).status_code == 200

    asyncio.run(scenario())


class FailingBucket:
    """Stands in for ``Storage``: every read fails, slowly, and counts how many run at once."""

    def __init__(self) -> None:
        self.fetches = 0
        self.at_once = 0
        self.most_at_once = 0
        self._lock = threading.Lock()

    def fetch(self, _key: str, _if_none_match: str | None = None) -> Fetched:
        with self._lock:
            self.fetches += 1
            self.at_once += 1
            self.most_at_once = max(self.most_at_once, self.at_once)
        try:
            threading.Event().wait(0.02)
            raise OSError("bucket unreachable")
        finally:
            with self._lock:
                self.at_once -= 1


def test_when_a_frames_read_fails_those_waiting_read_it_one_at_a_time() -> None:
    async def scenario() -> None:
        bucket = FailingBucket()
        sender = VisitorImages(cast(Storage, bucket), ImageBudget(GB))
        gate = Gate(agent_slots=1, ui_slots=1)
        gate.frame_rate = RateLimiter(burst=5, per_second=0.0)
        image = Pending("crops/x/annotated.jpg", thumb=True)
        asks = [asyncio.create_task(sender.send(_thumb_request(), image, gate)) for _ in range(5)]
        answers = await asyncio.gather(*asks)
        assert [a.status_code for a in answers] == [502] * 5
        assert bucket.fetches == 5
        assert bucket.most_at_once == 1
        # No frame was read, so none was charged for.
        assert not gate.frame_rate.spent("203.0.113.9")
        assert [gate.frame_rate.take("203.0.113.9") for _ in range(6)] == [True] * 5 + [False]

    asyncio.run(scenario())


def test_a_request_waiting_for_anothers_read_gives_up_and_counts_toward_its_address() -> None:
    async def scenario() -> None:
        bucket = SlowBucket()
        sender = VisitorImages(cast(Storage, bucket), ImageBudget(GB))
        gate = Gate(agent_slots=1, ui_slots=1)
        gate.images_per_address = 2
        gate.image_wait_s = 0.05
        image = Pending("crops/x/annotated.jpg", thumb=True)
        reading = asyncio.create_task(sender.send(_thumb_request(), image, gate))
        await asyncio.sleep(0.01)
        waiting = asyncio.create_task(sender.send(_thumb_request(), image, gate))
        await asyncio.sleep(0.01)
        # One reads and one waits: the address has its two, so a third is refused.
        assert (await sender.send(_thumb_request(), image, gate)).status_code == 429
        assert (await waiting).status_code == 503
        bucket.release.set()
        assert (await reading).status_code == 200
        assert bucket.fetches == 1

    asyncio.run(scenario())


def test_a_frame_that_ran_out_of_memory_is_not_kept_as_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        bucket = SlowBucket()
        bucket.release.set()
        sender = VisitorImages(cast(Storage, bucket), ImageBudget(GB))
        gate = Gate(agent_slots=1, ui_slots=1)
        image = Pending("crops/x/annotated.jpg", thumb=True)

        def no_memory(_data: bytes) -> bytes:
            raise MemoryError

        with monkeypatch.context() as patched:
            patched.setattr(images, "shrink", no_memory)
            assert (await sender.send(_thumb_request(), image, gate)).status_code == 502
        assert sender.thumbs.get(image.key) is None
        assert (await sender.send(_thumb_request(), image, gate)).status_code == 200
        assert bucket.fetches == 2

    asyncio.run(scenario())
