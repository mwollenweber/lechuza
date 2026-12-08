"""Fetch the pinned appearance encoder ahead of time: ``edge fetch-models``.

The agent never downloads a model while it runs (``vision.appearance``).
This module is the operator step that puts the encoder where the config
says, checking the download's SHA-256 against the pin, keeping only the
image branch when the source is a combined graph, and checking the hash of
what it writes. A file that already verifies is left alone.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from collections.abc import Iterable
from pathlib import Path

import httpx

from edge.config import CameraConfig
from vision.appearance import (
    MODELS,
    ModelFileError,
    ModelSpec,
    extract_image_branch,
    verify_model_file,
)

log = logging.getLogger(__name__)


def needed_models(cameras: Iterable[CameraConfig]) -> dict[Path, ModelSpec]:
    """The encoder files the cameras' configs refer to, deduplicated by path."""
    needed: dict[Path, ModelSpec] = {}
    for camera in cameras:
        appearance = camera.police.appearance
        personnel = camera.police.personnel
        looks = personnel.enabled and personnel.looks.enabled
        if camera.analytics.police and (appearance.enabled or looks):
            needed[appearance.model_path()] = MODELS[appearance.model]
    return needed


def _download(client: httpx.Client, spec: ModelSpec, target: Path) -> None:
    """Stream ``spec.url`` into ``target``, refusing anything but the pinned bytes."""
    digest = hashlib.sha256()
    size = 0
    with (
        client.stream("GET", spec.url, follow_redirects=True) as response,
        target.open("wb") as out,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes(1 << 20):
            size += len(chunk)
            if size > spec.source_size:
                msg = f"{spec.name}: download is larger than the pinned {spec.source_size} bytes"
                raise ModelFileError(msg)
            digest.update(chunk)
            out.write(chunk)
    if size != spec.source_size or digest.hexdigest() != spec.source_sha256:
        msg = (
            f"{spec.name}: download is {size} bytes hashing to {digest.hexdigest()}, "
            f"expected {spec.source_size} bytes and {spec.source_sha256}; not kept"
        )
        raise ModelFileError(msg)


def fetch_model(spec: ModelSpec, path: Path, *, client: httpx.Client | None = None) -> bool:
    """Make ``path`` the pinned encoder for ``spec``; returns whether anything was fetched.

    Raises:
        ModelFileError: The download or the written file is not the pinned one.
        httpx.HTTPError: The download failed.
    """
    try:
        verify_model_file(spec, path)
    except ModelFileError:
        pass
    else:
        log.info("appearance encoder present", extra={"model": spec.name, "path": str(path)})
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(60.0, read=600.0))
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            source = Path(scratch) / "source.onnx"
            log.info("fetching appearance encoder", extra={"model": spec.name, "url": spec.url})
            _download(http, spec, source)
            final = Path(scratch) / spec.file
            if spec.extract is None:
                source.rename(final)
            else:
                extract_image_branch(spec, source, final)
            verify_model_file(spec, final)
            final.replace(path)
    finally:
        if own_client:
            http.close()
    log.info("appearance encoder written", extra={"model": spec.name, "path": str(path)})
    return True
