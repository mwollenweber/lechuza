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

import logging
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from edge.api_client import ApiClient, ApiError
from edge.config import EdgeConfig, reject_inline_secrets
from edge.logsetup import redact

log = logging.getLogger(__name__)

API_URL_ENV: Final = "LECHUZA_API_URL"
KEY_ENV: Final = "LECHUZA_AGENT_KEY"
DATA_DIR_ENV: Final = "LECHUZA_DATA_DIR"
NAME_ENV: Final = "LECHUZA_AGENT_NAME"
DEFAULT_DATA_DIR: Final = Path("var/edge")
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
    document: dict[str, object] = {
        "agent": agent,
        "hotlist": {k: v for k, v in part("hotlist").items() if k != "file"},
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


def keep(values: Mapping[str, object]) -> bool:
    """Hold secret values in the process's environment, and keep them out of the log.

    Returns:
        Whether any value is new or changed.
    """
    changed = False
    for name, value in values.items():
        if not isinstance(value, str) or not value:
            continue
        if os.environ.get(name) != value:
            os.environ[name] = value
            changed = True
    redact(str(v) for v in values.values())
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
