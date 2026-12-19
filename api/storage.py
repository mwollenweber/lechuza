"""S3 access: presigned PUT for the edge, presigned GET for the browser, delete for retention.

The API itself never proxies image bytes. Keys follow the design's layout
under ``crops/``; one event has three objects (crop, frame, annotated), and a
police vehicle event up to three more pictures of the pass.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

log = logging.getLogger(__name__)

EVENT_FILES = ("plate.jpg", "frame.jpg", "annotated.jpg")
MORE_PICTURES = ("vehicle-2.jpg", "vehicle-3.jpg", "vehicle-4.jpg")
"""Further pictures a police vehicle event may carry, best first: other views of the pass."""
REUSE_FRACTION = 0.5
"""Share of a presigned GET URL's lifetime during which ``image_url`` hands it out again."""
CACHE_MARGIN_S = 60
"""Browsers stop reusing a URL this long before it expires."""
MAX_CACHED_URLS = 20_000

FETCH_CONNECT_TIMEOUT_S = 2
FETCH_READ_TIMEOUT_S = 8
FETCH_POOL = 32
"""Timeouts and connections for ``Storage.fetch``; the image lane has fewer slots than this."""


@dataclass(frozen=True)
class Fetched:
    """An object ``Storage.fetch`` found, still to be read, or word the reader's copy is good."""

    etag: str
    """S3's tag for the object's content, quoted as S3 sends it; empty if it sent none."""
    size: int
    """The object's length in bytes, known before any of it is read."""
    body: Any | None
    """S3's stream of the object; ``None`` when the copy the reader named is still the object."""

    def read(self) -> bytes:
        """The object's bytes; reads S3's stream to its end and closes it."""
        try:
            return bytes(self.body.read()) if self.body is not None else b""
        finally:
            self.close()

    def close(self) -> None:
        """Give the connection back without reading the object."""
        if self.body is not None:
            self.body.close()


def event_key(camera_id: str, started_at: datetime, event_id: str, name: str) -> str:
    """``crops/{camera}/{yyyy}/{mm}/{dd}/{event}/{name}``."""
    return f"crops/{camera_id}/{started_at:%Y/%m/%d}/{event_id}/{name}"


class Storage:
    """Thin wrapper over the S3 client.

    Args:
        bucket: Bucket for crops.
        endpoint_url: LocalStack endpoint locally; ``None`` on AWS.
        public_endpoint_url: Host the browser and the edge reach the endpoint
            by, when it differs from the API's own view (Compose networking).
        presign_ttl_s: Lifetime of presigned URLs.
    """

    def __init__(
        self,
        bucket: str,
        *,
        endpoint_url: str | None = None,
        public_endpoint_url: str | None = None,
        presign_ttl_s: int = 900,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        config = Config(signature_version="s3v4", s3={"addressing_style": "path"})
        self.bucket = bucket
        self.ttl = presign_ttl_s
        self._clock = clock
        self._urls: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._urls_lock = threading.Lock()
        self.on_forget: list[Callable[[list[str]], None]] = []
        """Called with the keys ``forget`` is given, for whatever else is kept by key."""
        self._client: Any = boto3.client("s3", endpoint_url=endpoint_url, config=config)
        # ``fetch`` holds one of the image lane's few slots while it waits, so
        # it gives up on a slow bucket quickly and does not try a second time.
        self._reader: Any = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            config=config.merge(
                Config(
                    connect_timeout=FETCH_CONNECT_TIMEOUT_S,
                    read_timeout=FETCH_READ_TIMEOUT_S,
                    retries={"total_max_attempts": 1, "mode": "standard"},
                    max_pool_connections=FETCH_POOL,
                )
            ),
        )
        # Signatures cover the host, so URLs handed to other machines must be
        # signed with the host they will use.
        self._signer: Any = (
            boto3.client("s3", endpoint_url=public_endpoint_url, config=config)
            if public_endpoint_url and public_endpoint_url != endpoint_url
            else self._client
        )

    def presign_put(self, key: str, content_type: str = "image/jpeg") -> str:
        """URL the edge can PUT one object to."""
        return str(
            self._signer.generate_presigned_url(
                "put_object",
                Params={"Bucket": self.bucket, "Key": key, "ContentType": content_type},
                ExpiresIn=self.ttl,
            )
        )

    def presign_get(self, key: str) -> str:
        """URL a browser can fetch one object from."""
        return str(
            self._signer.generate_presigned_url(
                "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=self.ttl
            )
        )

    def image_url(self, key: str) -> tuple[str, int]:
        """A presigned GET URL for a browser, and how long the browser may reuse it.

        A fresh signature each time makes every URL unique, so browsers could
        never cache an image and every page view fetched it from S3 again. The
        same URL is handed out for the first half of its life instead, and S3
        is told (``response-cache-control``) to let the browser keep the
        image privately until the URL expires.

        Returns:
            ``(url, seconds)``; ``seconds`` is how long the redirect to it may
            be cached, 0 when it should not be.
        """
        now = self._clock()
        with self._urls_lock:
            cached = self._urls.pop(key, None)
            if cached is None or now - cached[1] >= self.ttl * REUSE_FRACTION:
                url = str(
                    self._signer.generate_presigned_url(
                        "get_object",
                        Params={
                            "Bucket": self.bucket,
                            "Key": key,
                            "ResponseCacheControl": f"private, max-age={self.ttl}",
                        },
                        ExpiresIn=self.ttl,
                    )
                )
                cached = (url, now)
            self._urls[key] = cached
            while len(self._urls) > MAX_CACHED_URLS:
                self._urls.popitem(last=False)
        fresh = int(self.ttl - (now - cached[1]) - CACHE_MARGIN_S)
        return cached[0], max(fresh, 0)

    def forget(self, keys: list[str]) -> None:
        """Stop handing out URLs for objects that are being deleted."""
        with self._urls_lock:
            for key in keys:
                self._urls.pop(key, None)
        for drop in self.on_forget:
            drop(keys)

    def public_origin(self) -> str:
        """Scheme and host of the URLs ``presign_get`` hands to browsers."""
        try:
            url = urlsplit(self.presign_get("origin-probe"))
        except Exception:  # pylint: disable=broad-exception-caught
            # No credentials yet (signing needs them, the host does not).
            log.warning("could not presign; using the S3 endpoint for the image origin")
            url = urlsplit(str(self._signer.meta.endpoint_url))
        return f"{url.scheme}://{url.netloc}"

    def put(self, key: str, data: bytes, content_type: str = "image/jpeg") -> None:
        """Upload bytes (enrollment photos arrive through the API, not the edge)."""
        self._client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def fetch(self, key: str, if_none_match: str | None = None) -> Fetched | None:
        """One image for a visitor's page, read with short timeouts.

        Args:
            key: The object's key.
            if_none_match: The ETag of the copy the reader already has. S3
                then sends the object only if it has changed, so a copy that
                is still good costs no transfer.

        Returns:
            The object, not yet read, so the caller can decide by its size
            whether to; without a body when ``if_none_match`` still names
            it; or ``None`` when there is no such object. Read or close it.

        Raises:
            botocore.exceptions.BotoCoreError: The bucket could not be reached in time.
            botocore.exceptions.ClientError: S3 refused the read.
        """
        condition = {"IfNoneMatch": if_none_match} if if_none_match else {}
        try:
            found = self._reader.get_object(Bucket=self.bucket, Key=key, **condition)
        except ClientError as exc:
            if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 304:
                return Fetched(if_none_match or "", 0, None)
            if exc.response.get("Error", {}).get("Code") in {"NoSuchKey", "404"}:
                return None
            raise
        return Fetched(str(found.get("ETag", "")), int(found["ContentLength"]), found["Body"])

    def get(self, key: str) -> bytes:
        """Download one object (the worker reads crops this way)."""
        return bytes(self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read())

    def delete(self, keys: list[str]) -> int:
        """Delete objects; returns how many were requested."""
        self.forget(keys)
        for start in range(0, len(keys), 1000):
            chunk = keys[start : start + 1000]
            self._client.delete_objects(
                Bucket=self.bucket, Delete={"Objects": [{"Key": k} for k in chunk], "Quiet": True}
            )
        return len(keys)

    def ready(self) -> bool:
        """Whether the bucket answers."""
        try:
            self._client.head_bucket(Bucket=self.bucket)
        except Exception:  # pylint: disable=broad-exception-caught
            # Any client error means not ready; the detail goes to the log.
            log.exception("s3 readiness check failed")
            return False
        return True
