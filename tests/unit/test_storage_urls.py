"""Presigned image URLs are reused for half their life so browsers can cache them."""

# pylint: disable=redefined-outer-name

from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

import pytest

from api.storage import CACHE_MARGIN_S, Storage


@pytest.fixture
def storage(monkeypatch: pytest.MonkeyPatch) -> tuple[Storage, list[float]]:
    # Signing is local; these fake credentials never reach AWS.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    now = [1000.0]
    return Storage("crops", presign_ttl_s=900, clock=lambda: now[0]), now


def test_the_same_url_is_reused_for_half_its_life(storage: tuple[Storage, list[float]]) -> None:
    store, now = storage
    first, fresh = store.image_url("crops/a/frame.jpg")
    assert fresh == 900 - CACHE_MARGIN_S
    query = parse_qs(urlsplit(first).query)
    assert query["response-cache-control"] == ["private, max-age=900"]
    now[0] += 300
    again, fresh = store.image_url("crops/a/frame.jpg")
    assert again == first
    assert fresh == 900 - 300 - CACHE_MARGIN_S
    now[0] += 200  # 500 s old: past half its life, so a new one
    renewed, fresh = store.image_url("crops/a/frame.jpg")
    assert fresh == 900 - CACHE_MARGIN_S
    assert store.image_url("crops/b/frame.jpg")[0] != renewed


def test_deleting_an_object_forgets_its_url(storage: tuple[Storage, list[float]]) -> None:
    store, now = storage
    store.image_url("crops/a/plate.jpg")
    now[0] += 300
    assert store.image_url("crops/a/plate.jpg")[1] == 900 - 300 - CACHE_MARGIN_S  # reused
    store.forget(["crops/a/plate.jpg"])
    assert store.image_url("crops/a/plate.jpg")[1] == 900 - CACHE_MARGIN_S  # signed anew
