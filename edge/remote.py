"""Starting a worker with no config file: everything it runs on comes from the API.

A worker is given two things, in its environment: where the API is
(``LECHUZA_API_URL``) and its key (``LECHUZA_AGENT_KEY``). It asks the API for
its settings once, when it starts (``GET /v1/agent/config``), and for its
cameras at every heartbeat. Nothing it is sent is written to disk: the secret
values (alert channels here, a camera's sign-in with its camera) are put in
the process's environment, where the adapters and alert senders already look
for them by name, and are gone when the process ends.

The settings are the ``agent``, ``hotlist``, ``alerts`` and ``api`` parts of
what the config file held. Where a worker keeps its data is its own business
(``LECHUZA_DATA_DIR``), and so is how it reaches the API.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final
from urllib.parse import quote

from pydantic import ValidationError

from edge.api_client import ApiClient, ApiError
from edge.config import EdgeConfig, reject_inline_secrets
from edge.logsetup import redact

log = logging.getLogger(__name__)

API_URL_ENV: Final = "LECHUZA_API_URL"
KEY_ENV: Final = "LECHUZA_AGENT_KEY"
DATA_DIR_ENV: Final = "LECHUZA_DATA_DIR"
NAME_ENV: Final = "LECHUZA_AGENT_NAME"
HOTLIST_ENV: Final = "LECHUZA_HOTLIST_FILE"
"""A hot list file on this worker, read beside the hot lists kept by the API."""
DEFAULT_DATA_DIR: Final = Path("var/edge")
VALUE_NAME: Final = re.compile(r"^[A-Z][A-Z0-9_]{0,127}$")
"""A secret value's name, as the API keeps them."""
RESERVED: Final = re.compile(
    r"^(PATH|HOME|USER|SHELL|TZ|LANG|TMPDIR|HOSTNAME|EDGE_IMAGE"
    r"|(HTTP|HTTPS|ALL|NO)_PROXY|REQUESTS_CA_BUNDLE|CURL_CA_BUNDLE"
    r"|PYTHON.*|(LECHUZA|LD|DYLD|SSL|AWS|LC|OPENCV|OMP|MKL|CUDA|NVIDIA|GST|UV|PIP)_.*)$"
)
"""Names that steer the process, its libraries or its connections, never a secret value."""
STARTED_WITH: Final = frozenset(os.environ)
"""What the worker's own environment set: a value the API sends never replaces one."""
TAKEN_OVER_FILE: Final = "taken-over.json"
"""Under the data dir of a worker whose config file the API took over: from then on it
runs without the file, which only says where the API is and which variable holds its key."""
_released: set[str] = set()
"""Names the worker's environment set that the API keeps now, so the API's value goes first."""
RETRY_S: Final = (5.0, 15.0, 30.0, 60.0)
"""Seconds between tries while the API does not answer at start-up; the last repeats."""


def api_url() -> str:
    """Where the API is.

    Raises:
        ValueError: If ``LECHUZA_API_URL`` is unset.
    """
    url = os.environ.get(API_URL_ENV, "").strip().rstrip("/")
    if not url:
        msg = f"{API_URL_ENV} is not set: a worker needs the API's address and {KEY_ENV}"
        raise ValueError(msg)
    return url


def build_config(settings: Mapping[str, object]) -> EdgeConfig:
    """The edge config a settings document describes, on this worker.

    Raises:
        ValueError: If a setting is wrong, a secret is written into the
            document, or ``LECHUZA_API_URL`` is unset.
    """

    def part(name: str) -> dict[str, object]:
        value = settings.get(name)
        return dict(value) if isinstance(value, dict) else {}

    agent = {**part("agent"), "data_dir": os.environ.get(DATA_DIR_ENV) or str(DEFAULT_DATA_DIR)}
    if os.environ.get(NAME_ENV):
        agent["name"] = os.environ[NAME_ENV]
    hotlist = {k: v for k, v in part("hotlist").items() if k != "file"}
    if os.environ.get(HOTLIST_ENV):
        hotlist["file"] = os.environ[HOTLIST_ENV]
    document: dict[str, object] = {
        "agent": agent,
        "hotlist": hotlist,
        "alerts": settings.get("alerts") or [],
        "api": {**part("api"), "url": api_url(), "key_env": KEY_ENV},
    }
    reject_inline_secrets(document)
    try:
        return EdgeConfig.model_validate(document)
    except ValidationError as exc:
        where = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()[:10]
        )
        msg = f"settings refused: {where}"
        raise ValueError(msg) from exc


def local_config() -> EdgeConfig:
    """The defaults, for a command that only needs to know where this worker's data is."""
    return build_config({})


def file_mark(offer: Mapping[str, object]) -> str:
    """A fingerprint of a config file, by what it offers the API (``edge.cli.file_offer``).

    The names of its values are left out: they follow from the rest, and a
    later image may list them differently.
    """
    body = json.dumps([offer.get("settings"), offer.get("cameras")], sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def taken_over(data_dir: Path, mark: str) -> list[str] | None:
    """The names the API keeps for a worker whose config file it took over; ``None`` if it did not.

    Args:
        data_dir: Where the worker keeps its data.
        mark: The file's fingerprint (``file_mark``). Another file than the
            one taken over was not: the worker runs from it and offers it.

    A note that cannot be read still says the file was taken over.
    """
    try:
        note = json.loads((data_dir / TAKEN_OVER_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except OSError, ValueError:
        return []
    if not isinstance(note, dict):
        return []
    if note.get("file", mark) != mark:
        log.warning(
            "the config file is not the one the API took over; running from it until an admin"
            " takes it over too on the API's edge workers page"
        )
        return None
    return _kept(note)


def _kept(note: object) -> list[str]:
    """The names a take-over note lists."""
    names = note.get("kept") if isinstance(note, dict) else None
    return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []


def mark_taken_over(data_dir: Path, kept: list[str], mark: str) -> None:
    """Note that the API took this worker's config file over, and which values it keeps.

    The values it kept from a file taken over before are still its to send.

    Raises:
        OSError: If the note cannot be written; the worker then stays on its file.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / TAKEN_OVER_FILE
    scratch = path.with_suffix(".tmp")
    before: list[str] = []
    with contextlib.suppress(OSError, ValueError):
        before = _kept(json.loads(path.read_text(encoding="utf-8")))
    note = {"file": mark, "kept": sorted({*before, *kept})}
    scratch.write_text(json.dumps(note), encoding="utf-8")
    scratch.replace(path)


def release(names: list[str]) -> None:
    """Let the API's value of each name replace the one this worker's environment set.

    For the values of a config file the API took over: the API keeps them
    now, so a password changed on a camera's page reaches this worker.
    """
    _released.update(names)


def keep(values: Mapping[str, object]) -> bool:
    """Hold secret values in the process's environment, and keep them out of the log.

    Returns:
        Whether any value is new or changed.
    """
    changed = False
    kept: list[str] = []
    refused: list[str] = []
    for name, value in values.items():
        if not isinstance(value, str) or not value:
            continue
        ours = name in STARTED_WITH and name not in _released
        if not VALUE_NAME.match(name) or RESERVED.match(name) or ours:
            # Only a camera's sign-in or an alert channel's: never a name that
            # would point the worker elsewhere (a proxy, the API, its libraries).
            refused.append(name[:64])
            continue
        if not name.endswith("_USER"):
            # A user name such as ``admin`` is no secret, and masking it would
            # mask the word everywhere. A password also as a URL carries it.
            kept += [value, quote(value, safe="")]
        if os.environ.get(name) != value:
            os.environ[name] = value
            changed = True
    if refused:
        log.error("values not kept: their names are not a secret's", extra={"names": refused})
    redact(kept)
    return changed


def fetch_config(
    *,
    wait: bool = True,
    client: ApiClient | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[EdgeConfig, str]:
    """Ask the API for this worker's settings.

    Settings the worker cannot use are logged as an error and the defaults
    are used, so one wrong setting does not stop every camera.

    Args:
        wait: Keep asking until the API answers. A worker has nothing to run
            before it does, and Docker would only restart it to ask again.
        client: The API client; built from the environment when omitted.
        sleep: Waits between tries; injectable for tests.

    Returns:
        The config, and the version the API gave it.

    Raises:
        ValueError: If the address or the key is not in the environment.
        ApiError: If the API does not answer and ``wait`` is false.
    """
    client = client or ApiClient(api_url(), KEY_ENV)
    tries = 0
    while True:
        try:
            answer = client.config()
            break
        except ApiError as exc:
            if not wait:
                raise
            delay = RETRY_S[min(tries, len(RETRY_S) - 1)]
            tries += 1
            log.warning(
                "settings not fetched; trying again", extra={"error": str(exc), "in_s": delay}
            )
            sleep(delay)
    values = answer.get("values")
    keep(values if isinstance(values, dict) else {})
    settings = answer.get("settings")
    try:
        config = build_config(settings if isinstance(settings, dict) else {})
    except ValueError as exc:
        log.error("%s; running on the default settings", exc)
        config = build_config({})
    return config, str(answer.get("version") or "")
