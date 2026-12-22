"""The API's lanes and rates: a flood of page loads must not stop the edge uploading."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import Request, Response

from api import admission
from api.admission import BusyError, Gate, Lane, RateLimiter


def _request(path: str, address: str = "203.0.113.9") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "query_string": b"",
            "headers": [],
            "client": (address, 1234),
        }
    )


def test_a_full_lane_queues_a_few_requests_and_refuses_the_rest() -> None:
    async def scenario() -> None:
        lane = Lane(slots=1, max_waiting=1)
        release = asyncio.Event()
        done: list[str] = []

        async def hold(name: str) -> None:
            async with lane.admit():
                await release.wait()
                done.append(name)

        first = asyncio.create_task(hold("first"))
        queued = asyncio.create_task(hold("queued"))
        await asyncio.sleep(0)  # both started: one holds the slot, one waits
        with pytest.raises(BusyError):
            async with lane.admit():
                pass
        release.set()
        await asyncio.gather(first, queued)
        assert done == ["first", "queued"]
        async with lane.admit():  # free again
            pass

    asyncio.run(scenario())


def test_a_wait_for_a_slot_can_run_out() -> None:
    async def scenario() -> None:
        lane = Lane(slots=1, max_waiting=5)
        release = asyncio.Event()

        async def hold() -> None:
            async with lane.admit():
                await release.wait()

        first = asyncio.create_task(hold())
        await asyncio.sleep(0)
        with pytest.raises(BusyError):
            async with lane.admit(max_wait_s=0.01):
                pass
        release.set()
        await first
        async with lane.admit(max_wait_s=0.01):  # the one that gave up left no trace
            pass

    asyncio.run(scenario())


def test_one_address_cannot_fill_the_image_lane() -> None:
    async def scenario() -> None:
        gate = Gate(agent_slots=1, ui_slots=1)
        gate.image_lane = Lane(slots=1, max_waiting=10)
        gate.images_per_address = 2
        release = asyncio.Event()
        loop = asyncio.get_running_loop()

        def read() -> Response:
            asyncio.run_coroutine_threadsafe(release.wait(), loop).result()
            return Response("image")

        mine = [asyncio.create_task(gate.read_image(_request("/img/x"), read)) for _ in range(2)]
        await asyncio.sleep(0.05)  # one reads, one waits
        third = await gate.read_image(_request("/img/x"), read)
        assert third.status_code == 429
        other = asyncio.create_task(gate.read_image(_request("/img/x", "198.51.100.7"), read))
        release.set()
        assert [r.status_code for r in await asyncio.gather(*mine, other)] == [200, 200, 200]
        # Finished reads are forgotten, so the address may read again.
        assert (await gate.read_image(_request("/img/x"), read)).status_code == 200

    asyncio.run(scenario())


def test_accounts_behind_one_address_each_have_their_own_share_of_the_image_lane() -> None:
    async def scenario() -> None:
        gate = Gate(agent_slots=1, ui_slots=1)
        gate.image_lane = Lane(slots=1, max_waiting=10)
        gate.images_per_address = 1
        release = asyncio.Event()
        loop = asyncio.get_running_loop()

        def read() -> Response:
            asyncio.run_coroutine_threadsafe(release.wait(), loop).result()
            return Response("image")

        first = asyncio.create_task(gate.read_image(_request("/img/x"), read, reader="user:1"))
        await asyncio.sleep(0.05)
        assert (await gate.read_image(_request("/img/x"), read, reader="user:1")).status_code == 429
        second = asyncio.create_task(gate.read_image(_request("/img/x"), read, reader="user:2"))
        release.set()
        assert [r.status_code for r in await asyncio.gather(first, second)] == [200, 200]

    asyncio.run(scenario())


def test_visitors_filling_their_image_lane_do_not_delay_an_accounts_thumbnails() -> None:
    async def scenario() -> None:
        gate = Gate(agent_slots=1, ui_slots=1)
        gate.image_lane = Lane(slots=1, max_waiting=0)
        release = asyncio.Event()
        loop = asyncio.get_running_loop()

        def slow() -> Response:
            asyncio.run_coroutine_threadsafe(release.wait(), loop).result()
            return Response("image")

        visitor = asyncio.create_task(gate.read_image(_request("/img/x"), slow))
        await asyncio.sleep(0.05)  # the visitors' one slot is taken
        other = await gate.read_image(_request("/img/x", "198.51.100.7"), slow)
        assert other.status_code == 503
        mine = await gate.read_image(_request("/img/x"), lambda: Response("image"), reader="user:1")
        assert mine.status_code == 200
        release.set()
        assert (await visitor).status_code == 200

    asyncio.run(scenario())


def test_a_frame_read_for_a_thumbnail_spends_the_full_frame_buckets() -> None:
    gate = Gate(agent_slots=1, ui_slots=1)
    gate.frame_rate = RateLimiter(burst=2, per_second=0.5)
    thumb = "/img/0199a1b2-0000-7000-8000-000000000001/thumb.jpg"
    assert gate.frame_read(_request(thumb)) is None
    assert gate.frame_read(_request(thumb)) is None
    refused = gate.frame_read(_request(thumb))
    assert refused is not None
    assert refused.status_code == 429
    assert refused.headers["retry-after"] == "2"
    assert gate.frame_read(_request(thumb, "198.51.100.7")) is None
    gate.frames_everyone = RateLimiter(burst=0, per_second=0.0)
    assert gate.frame_read(_request(thumb, "198.51.100.8")) is not None
    # Refused for everyone's bucket, the address kept its own token.
    assert not gate.frame_rate.spent("198.51.100.8")
    assert [gate.frame_rate.take("198.51.100.8") for _ in range(3)] == [True, True, False]


def test_a_frame_that_was_not_read_after_all_is_not_charged() -> None:
    gate = Gate(agent_slots=1, ui_slots=1)
    gate.frame_rate = RateLimiter(burst=1, per_second=0.0)
    gate.frames_everyone = RateLimiter(burst=1, per_second=0.0)
    thumb = "/img/0199a1b2-0000-7000-8000-000000000001/thumb.jpg"
    for _ in range(3):
        assert gate.frame_read(_request(thumb)) is None
        gate.frame_unread(_request(thumb))
    assert gate.frame_read(_request(thumb)) is None
    assert gate.frame_read(_request(thumb)) is not None
    # Giving back never leaves a bucket with more than its burst.
    gate.frame_unread(_request(thumb))
    gate.frame_unread(_request(thumb))
    assert gate.frame_read(_request(thumb)) is None
    assert gate.frame_read(_request(thumb)) is not None


def test_rate_limiter_allows_a_burst_then_the_steady_rate() -> None:
    now = [0.0]
    limiter = RateLimiter(burst=3, per_second=1.0, clock=lambda: now[0])
    assert [limiter.take("a") for _ in range(4)] == [True, True, True, False]
    assert limiter.spent("a")
    assert limiter.take("b")  # other addresses are unaffected
    now[0] = 2.0
    assert not limiter.spent("a")
    assert [limiter.take("a") for _ in range(3)] == [True, True, False]
    now[0] = 1000.0  # a long rest refills to the burst, not beyond
    assert [limiter.take("a") for _ in range(4)] == [True, True, True, False]


def test_rate_limiter_forgets_addresses_rather_than_growing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(admission, "MAX_KEYS", 3)
    now = [0.0]
    limiter = RateLimiter(burst=1, per_second=1.0, clock=lambda: now[0])
    for key in ("a", "b", "c"):
        assert limiter.take(key)
    assert limiter.take("d")  # nothing has refilled: the longest remembered goes
    assert len(limiter._buckets) == 3  # pylint: disable=protected-access
    assert limiter.spent("d")
    now[0] = 5.0
    assert limiter.take("e")  # everything has refilled and is forgotten
    assert len(limiter._buckets) == 1  # pylint: disable=protected-access


def test_page_loads_filling_their_lane_do_not_delay_the_edge() -> None:
    async def scenario() -> None:
        gate = Gate(agent_slots=1, ui_slots=2)
        gate.ui_lane = Lane(slots=2, max_waiting=1)
        release = asyncio.Event()

        async def slow(_request: Request) -> Response:
            await release.wait()
            return Response("page")

        async def fast(_request: Request) -> Response:
            return Response(status_code=201)

        pages = [asyncio.create_task(gate.serve(_request("/timeline"), slow)) for _ in range(3)]
        await asyncio.sleep(0)  # two pages hold the lane, the third waits
        shed = await gate.serve(_request("/timeline"), slow)
        assert shed.status_code == 503
        assert shed.headers["retry-after"] == str(admission.RETRY_AFTER_S)
        stored = await asyncio.wait_for(gate.serve(_request("/v1/agent/events"), fast), timeout=1)
        assert stored.status_code == 201
        release.set()
        assert [r.status_code for r in await asyncio.gather(*pages)] == [200, 200, 200]

    asyncio.run(scenario())


def test_one_address_is_slowed_without_touching_the_edge_or_other_addresses() -> None:
    async def scenario() -> None:
        gate = Gate(agent_slots=1, ui_slots=1)
        gate.ui_rate = RateLimiter(burst=2, per_second=0.0)

        async def page(_request: Request) -> Response:
            return Response("page")

        statuses = [(await gate.serve(_request("/search"), page)).status_code for _ in range(3)]
        assert statuses == [200, 200, 429]
        assert (await gate.serve(_request("/search", "198.51.100.7"), page)).status_code == 200
        assert (await gate.serve(_request("/v1/agent/heartbeat"), page)).status_code == 200

    asyncio.run(scenario())


def test_guessing_agent_keys_is_cut_off_before_it_takes_the_edges_lane() -> None:
    async def scenario() -> None:
        gate = Gate(agent_slots=1, ui_slots=1)
        gate.agent_denied = RateLimiter(burst=2, per_second=0.0)
        calls = 0

        async def wrong_key(_request: Request) -> Response:
            nonlocal calls
            calls += 1
            return Response(status_code=403)

        async def good_key(_request: Request) -> Response:
            return Response(status_code=201)

        guesser = _request("/v1/agent/events", "198.51.100.7")
        statuses = [(await gate.serve(guesser, wrong_key)).status_code for _ in range(4)]
        assert statuses == [403, 403, 429, 429]
        assert calls == 2  # the refused ones never reached the database
        edge = _request("/v1/agent/events", "203.0.113.9")
        for _ in range(5):  # a working edge is never counted
            assert (await gate.serve(edge, good_key)).status_code == 201

    asyncio.run(scenario())


def test_search_the_map_and_full_frames_have_tighter_buckets_than_pages() -> None:
    async def scenario() -> None:
        gate = Gate(agent_slots=1, ui_slots=1)
        gate.search_rate = RateLimiter(burst=2, per_second=0.5)
        gate.map_rate = RateLimiter(burst=2, per_second=0.0)
        gate.frame_rate = RateLimiter(burst=2, per_second=0.0)

        async def page(_request: Request) -> Response:
            return Response("ok")

        async def statuses(path: str, n: int, address: str = "203.0.113.9") -> list[int]:
            return [(await gate.serve(_request(path, address), page)).status_code for _ in range(n)]

        assert await statuses("/search", 3) == [200, 200, 429]
        refused = await gate.serve(_request("/search"), page)
        assert refused.headers["retry-after"] == "2"  # one token at half a token per second
        assert await statuses("/timeline", 2) == [200, 200]  # pages are unaffected
        # The map's lookup has a bucket of its own; opening the page spends none of it.
        assert await statuses("/map/sightings", 3) == [200, 200, 429]
        assert await statuses("/map", 3) == [200, 200, 200]
        assert await statuses("/map/sightings", 1, "198.51.100.7") == [200]
        frame = "/img/0199a1b2-0000-7000-8000-000000000001/annotated.jpg"
        assert await statuses(frame, 3) == [200, 200, 429]
        crop = "/img/0199a1b2-0000-7000-8000-000000000001/plate.jpg"
        assert await statuses(crop, 3) == [200, 200, 200]  # crops only spend the page bucket
        assert await statuses(frame, 1, "198.51.100.7") == [200]

    asyncio.run(scenario())


def test_all_addresses_share_one_bucket_for_full_frames() -> None:
    async def scenario() -> None:
        gate = Gate(agent_slots=1, ui_slots=1)
        gate.frames_everyone = RateLimiter(burst=3, per_second=0.0)

        async def page(_request: Request) -> Response:
            return Response("ok")

        frame = "/img/0199a1b2-0000-7000-8000-000000000001/frame.jpg"
        addresses = [f"198.51.100.{n}" for n in range(1, 5)]
        statuses = [(await gate.serve(_request(frame, a), page)).status_code for a in addresses]
        assert statuses == [200, 200, 200, 429]

    asyncio.run(scenario())


def test_retry_after_counts_the_wait_for_one_token() -> None:
    now = [0.0]
    limiter = RateLimiter(burst=1, per_second=0.25, clock=lambda: now[0])
    assert limiter.retry_after("a") == 0
    assert limiter.take("a")
    assert limiter.retry_after("a") == 4
    now[0] = 3.0
    assert limiter.retry_after("a") == 1
    assert RateLimiter(burst=1, per_second=0.0).retry_after("b") == 0
