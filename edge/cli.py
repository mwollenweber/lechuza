"""Command-line entrypoint.

``edge run`` runs the agent.
``edge backfill`` sends every unsent local event to the API.
``edge purge`` deletes local event files past their retention.
``edge health`` exits 0 if the running agent's watchdog last found it healthy
(the image's HEALTHCHECK).
``edge fetch-models`` downloads the appearance encoders this worker's cameras need.
``edge export --config edge.yaml`` prints what a config file and the environment
hold, for the API's edge workers page to take over.

A worker keeps no configuration: it reads ``LECHUZA_API_URL`` and
``LECHUZA_AGENT_KEY`` from its environment and is sent the rest by the API
(:mod:`edge.remote`). ``--config`` runs a command from a config file instead,
for development and for tests against a camera without an API.

``edge run`` exits 3 when the watchdog finds the agent unhealthy, so Docker
restarts it; see :mod:`edge.watchdog`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path
from types import FrameType

import httpx
import yaml

from common.secrets import load_secrets_into_env
from edge import remote
from edge.agent import Agent, build_uplink, event_roots
from edge.api_client import ApiClient, ApiError, EventSpool
from edge.config import (
    CameraConfig,
    DahuaCameraConfig,
    EdgeConfig,
    EmailAlertConfig,
    GenericCameraConfig,
    camera_from_registry,
    load_config,
)
from edge.logsetup import configure_logging
from edge.models import fetch_model, needed_models
from edge.retention import purge_expired
from edge.watchdog import HEALTH_FILE, read_health
from vision.appearance import ModelFileError

log = logging.getLogger(__name__)

LEGACY_CONFIG = Path("/config/edge.yaml")
"""Where the image used to find its config file; still read when there is no API address."""

EXIT_UNHEALTHY = 3
"""``edge run`` exit code when the watchdog stopped the agent."""


CONFIG_HELP = "run from this edge config YAML instead of the API's settings (development)"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="edge", description="lechuza edge agent")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the agent")
    run.add_argument("--config", type=Path, default=None, help=CONFIG_HELP)
    run.add_argument(
        "--run-for",
        type=float,
        default=None,
        metavar="SECONDS",
        help="exit cleanly after this long (for test runs); default runs until SIGINT/SIGTERM",
    )
    run.add_argument("--log-level", default=None, help="override agent.log_level from the config")
    run.add_argument("--text-logs", action="store_true", help="plain text instead of JSON lines")

    backfill = sub.add_parser("backfill", help="send every unsent local event to the API")
    backfill.add_argument("--config", type=Path, default=None, help=CONFIG_HELP)

    purge = sub.add_parser("purge", help="delete local event files past their retention")
    purge.add_argument("--config", type=Path, default=None, help=CONFIG_HELP)

    health = sub.add_parser("health", help="exit 0 if the running agent last checked healthy")
    health.add_argument("--config", type=Path, default=None, help=CONFIG_HELP)

    fetch = sub.add_parser(
        "fetch-models",
        help="download and verify the appearance encoder the config needs (the agent never does)",
    )
    fetch.add_argument("--config", type=Path, default=None, help=CONFIG_HELP)

    export = sub.add_parser(
        "export",
        help="print a config file's settings, cameras and secret values as JSON, "
        "to paste into the API's edge workers page",
    )
    export.add_argument("--config", type=Path, required=True, help="the edge config YAML to export")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run a subcommand.

    Args:
        argv: Arguments without the program name; ``None`` uses ``sys.argv``.

    Returns:
        Process exit code.
    """
    args = _parse_args(argv)
    handlers = {
        "run": _run,
        "backfill": _backfill,
        "purge": _purge,
        "health": _health,
        "fetch-models": _fetch_models,
        "export": _export,
    }
    return handlers[args.command](args)


def _legacy(args: argparse.Namespace) -> bool:
    """Run from the image's old config file when no other is named and no API address is set.

    A site set up before workers took their settings from the API, updated to
    this image, keeps running on its file until the file is exported (``edge
    export``). Every command takes the fallback, the health check included:
    a site whose health check fails is rolled back by ``update.sh``.

    Returns:
        Whether ``args.config`` was set to the old file.
    """
    if args.config is None and not os.environ.get(remote.API_URL_ENV) and LEGACY_CONFIG.is_file():
        args.config = LEGACY_CONFIG
        return True
    return False


def _load(args: argparse.Namespace) -> EdgeConfig | None:
    """The config a command runs on: the file named, or this worker's own defaults.

    Without a file nothing is asked of the API: the commands that use this
    only need to know where the worker keeps its data.
    """
    _legacy(args)
    try:
        return load_config(args.config) if args.config is not None else remote.local_config()
    except (OSError, ValueError) as exc:
        print(f"edge: bad config: {exc}", file=sys.stderr)  # noqa: T201
        return None


def _without_file(config: EdgeConfig, kept: list[str]) -> None:
    """Set up a worker whose config file the API took over to run as one that has none.

    The file is still read for the two things a worker is given: where the
    API is and which variable holds its key. Where it kept its data, what it
    was called and where its own hot list file is stay as the file had them.
    The values the API keeps now are the API's to send, whatever this
    worker's environment says.
    """
    assert config.api is not None  # noqa: S101 - only a file with an API is taken over
    os.environ.setdefault(remote.API_URL_ENV, config.api.url)
    key = os.environ.get(config.api.key_env)
    if key:
        os.environ.setdefault(remote.KEY_ENV, key)
    os.environ.setdefault(remote.DATA_DIR_ENV, str(config.agent.data_dir))
    os.environ.setdefault(remote.NAME_ENV, config.agent.name)
    # The plates listed in a file on this worker go on being matched.
    os.environ.setdefault(remote.HOTLIST_ENV, str(config.hotlist.file))
    remote.release(kept)


def _settings(args: argparse.Namespace) -> tuple[EdgeConfig, str] | None:
    """What the agent runs on, and its version: the API's settings, or the file named.

    A file the API took over (``edge.remote.taken_over``) is no longer run
    from: ``args.config`` is cleared and the API's settings are asked for.
    Another file put in its place is run from until it is taken over too.
    """
    legacy = _legacy(args)
    if args.config is not None:
        config = _load(args)
        if config is None:
            return None
        kept = None
        if config.api is not None:
            mark = remote.file_mark(_read_offer(config, args.config))
            kept = remote.taken_over(config.agent.data_dir, mark)
        if kept is None:
            if legacy:
                print(  # noqa: T201
                    f"edge: {remote.API_URL_ENV} is not set; running from {LEGACY_CONFIG}. "
                    "Take it over on the API's edge workers page.",
                    file=sys.stderr,
                )
            return config, ""
        _without_file(config, kept)
        args.config = None
    # Before the settings are known: the wait for them is logged, and the key kept out.
    configure_logging(
        args.log_level or "INFO",
        json_lines=not args.text_logs,
        secrets=[os.environ.get(remote.KEY_ENV, "")],
    )
    try:
        return remote.fetch_config()
    except ValueError as exc:
        print(f"edge: {exc}", file=sys.stderr)  # noqa: T201
        return None


def _run(args: argparse.Namespace) -> int:
    try:
        # The agent key can come from Secrets Manager (LECHUZA_SECRETS_ID), as
        # can a config file's passwords; afterwards everything reads the environment.
        load_secrets_into_env()
    except RuntimeError as exc:
        print(f"edge: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    started = _settings(args)
    if started is None:
        return 2
    config, version = started
    offer = None
    if args.config is not None and config.api is not None:
        # Still run from a file: the API is told what it holds, and may take it over.
        offer = _read_offer(config, args.config)

    secrets = [os.environ.get(f"{name}_PASS", "") for name in _credential_prefixes(config)]
    if config.api is not None:
        secrets.append(os.environ.get(config.api.key_env, ""))
    configure_logging(
        args.log_level or config.agent.log_level,
        json_lines=not args.text_logs and config.agent.log_json,
        secrets=secrets,
    )

    try:
        agent = Agent(config, config_version=version, stored=args.config is not None, offer=offer)
    except Exception:  # pylint: disable=broad-exception-caught
        # Bad credentials, a missing key, or an adapter error must exit
        # non-zero, never start a partial agent.
        log.exception("agent failed to initialise")
        return 1

    def _on_signal(signum: int, _frame: FrameType | None) -> None:
        log.info("signal received, stopping", extra={"signal": signal.Signals(signum).name})
        agent.stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        agent.start()
    except OSError as exc:
        # Almost always the metrics port held by an agent that is still running.
        log.error(
            "agent failed to start: %s (is another agent already running on port %d?)",
            exc,
            config.agent.metrics_port,
        )
        agent.stop()
        return 1
    agent.wait(args.run_for)
    if agent.failure is not None:
        # A wedged thread can block a clean stop; the deadline guarantees the exit.
        _exit_after(config.agent.watchdog.exit_grace_s)
        agent.stop()
        log.critical("agent exiting for restart", extra={"reason": agent.failure})
        return EXIT_UNHEALTHY
    agent.stop()
    return 0


def _exit_after(seconds: float) -> threading.Timer:
    """Kill the process with :data:`EXIT_UNHEALTHY` if it is still running after ``seconds``."""

    def _kill() -> None:
        log.critical("clean shutdown timed out, exiting now", extra={"after_s": seconds})
        for stream in (sys.stdout, sys.stderr):
            stream.flush()
        os._exit(EXIT_UNHEALTHY)  # pylint: disable=protected-access

    timer = threading.Timer(seconds, _kill)
    timer.daemon = True
    timer.start()
    return timer


def _health(args: argparse.Namespace) -> int:
    config = _load(args)
    if config is None:
        return 2
    watchdog = config.agent.watchdog
    report = read_health(config.agent.data_dir / HEALTH_FILE)
    # Off in the file, or in the settings the API sent, which this command does not have.
    if not watchdog.enabled or (report is not None and not report.watchdog):
        print("watchdog disabled")  # noqa: T201
        return 0
    if report is None:
        print("unhealthy: no health file yet")  # noqa: T201
        return 1
    # The interval the agent checks at: a worker's own settings came from the API.
    interval_s = report.interval_s or watchdog.interval_s
    age = time.time() - report.checked_at
    if age > max(3 * interval_s, 60.0):
        print(f"unhealthy: last check {age:.0f}s ago")  # noqa: T201
        return 1
    if not report.ok:
        print("unhealthy: " + "; ".join(report.problems))  # noqa: T201
        return 1
    print("ok")  # noqa: T201
    return 0


def _backfill(args: argparse.Namespace) -> int:
    configure_logging("INFO", json_lines=False)
    config = _load(args)
    if config is None:
        return 2
    try:
        load_secrets_into_env()
    except RuntimeError as exc:
        print(f"edge: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    if config.api is None:
        print("edge: no api configured", file=sys.stderr)  # noqa: T201
        return 2
    spool = EventSpool(*event_roots(config.agent.data_dir))
    queued = spool.scan()
    try:
        uplink = build_uplink(config.api, spool, config.agent.name, config.cameras)
    except ValueError as exc:
        print(f"edge: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    if uplink is None:  # pragma: no cover - api config is present here
        return 2
    print(f"queued {queued} events", file=sys.stderr)  # noqa: T201
    uplink.start()
    try:
        while spool.pending() and uplink.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    uplink.stop()
    stats = uplink.stats()
    print(  # noqa: T201
        f"sent {stats.sent}, failed attempts {stats.failed}, pending {stats.pending}",
        file=sys.stderr,
    )
    return 0 if stats.pending == 0 else 1


def _assigned_cameras() -> list[CameraConfig]:
    """The cameras the API gives this worker now, for a command run beside the agent.

    Raises:
        ValueError: If the API's address or the key is not in the environment.
        ApiError: If the API does not answer.
    """
    cameras: list[CameraConfig] = []
    for row in ApiClient(remote.api_url(), remote.KEY_ENV).cameras():
        raw = row.get("config")
        try:
            cameras.append(camera_from_registry(dict(raw) if isinstance(raw, dict) else {}))
        except ValueError:
            continue
    return cameras


def _fetch_models(args: argparse.Namespace) -> int:
    configure_logging("INFO", json_lines=False)
    config = _load(args)
    if config is None:
        return 2
    cameras = config.cameras
    if args.config is None:
        try:
            load_secrets_into_env()
            cameras = _assigned_cameras()
        except (ApiError, ValueError, RuntimeError) as exc:
            print(f"edge: {exc}", file=sys.stderr)  # noqa: T201
            return 1
    needed = needed_models(cameras)
    if not needed:
        print(  # noqa: T201
            "no camera has police.appearance or police.personnel.looks enabled; nothing to fetch",
            file=sys.stderr,
        )
        return 0
    failures = 0
    for path, spec in sorted(needed.items()):
        try:
            fetched = fetch_model(spec, path)
        except (ModelFileError, httpx.HTTPError, OSError) as exc:
            print(f"edge: {spec.name}: {exc}", file=sys.stderr)  # noqa: T201
            failures += 1
            continue
        print(  # noqa: T201
            f"{spec.name}: {'fetched' if fetched else 'already present'} at {path}", file=sys.stderr
        )
    return 1 if failures else 0


def _purge(args: argparse.Namespace) -> int:
    configure_logging("INFO", json_lines=False)
    config = _load(args)
    if config is None:
        return 2
    removed = purge_expired(event_roots(config.agent.data_dir))
    print(f"removed {removed} expired events", file=sys.stderr)  # noqa: T201
    return 0


def _named_values(config: EdgeConfig) -> set[str]:
    """The names of the environment variables a config file's cameras and alerts refer to."""
    names: set[str] = set()
    for camera in config.cameras:
        if isinstance(camera, DahuaCameraConfig):
            names |= {f"{camera.credentials_env}_USER", f"{camera.credentials_env}_PASS"}
        elif isinstance(camera, GenericCameraConfig):
            names |= {camera.sub_url_env, camera.main_url_env or ""}
    for alert in config.alerts:
        if isinstance(alert, EmailAlertConfig):
            names |= {alert.username_env or "", alert.password_env or ""}
        else:
            names.add(alert.url_env)
    return names - {""}


def _export(args: argparse.Namespace) -> int:
    """Print a config file and the secret values it names, for the API to take over.

    The output holds passwords. It is meant to be pasted into the edge
    workers page of the API (``/edge``), not kept.
    """
    config = _load(args)
    if config is None:
        return 2
    try:
        load_secrets_into_env()
    except RuntimeError as exc:
        print(f"edge: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    offer = _read_offer(config, args.config)
    names = _named_values(config)
    values = {name: os.environ[name] for name in sorted(names) if os.environ.get(name)}
    missing = sorted(name for name in names if name and name not in values)
    if missing:
        print(f"edge: not set here, so not exported: {', '.join(missing)}", file=sys.stderr)  # noqa: T201
    document = {"settings": offer["settings"], "cameras": offer["cameras"], "values": values}
    print(json.dumps(document, indent=2))  # noqa: T201
    return 0


def _read_offer(config: EdgeConfig, path: Path) -> dict[str, object]:
    """What the config file at ``path``, loaded as ``config``, offers (``file_offer``)."""
    return file_offer(config, yaml.safe_load(path.read_text(encoding="utf-8")))


def file_offer(config: EdgeConfig, raw: object) -> dict[str, object]:
    """What a config file holds, for the API to take over: no secret value.

    Args:
        config: The file as loaded.
        raw: The file as written, so only what it sets is handed over.

    Returns:
        Its ``settings`` without what is this worker's own (where its data
        and the API are), its ``cameras`` as written, and the ``names`` of
        the secret values they and the alert channels refer to.
    """
    raw = raw if isinstance(raw, dict) else {}
    local = {"agent": ("data_dir",), "hotlist": ("file",), "api": ("url", "key_env")}
    settings: dict[str, object] = {}
    for section in ("agent", "hotlist", "api"):
        part = raw.get(section)
        if isinstance(part, dict):
            kept = {k: v for k, v in part.items() if k not in local[section]}
            if kept:
                settings[section] = kept
    if raw.get("alerts"):
        settings["alerts"] = raw["alerts"]
    return {
        "settings": settings,
        "cameras": raw.get("cameras") or [],
        "names": sorted(_named_values(config)),
    }


def _credential_prefixes(config: EdgeConfig) -> list[str]:
    return [c.credentials_env for c in config.cameras if isinstance(c, DahuaCameraConfig)]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
