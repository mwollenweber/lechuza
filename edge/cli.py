"""Command-line entrypoint.

``edge run --config edge.local.yaml`` runs the agent.
``edge backfill --config edge.local.yaml`` sends every unsent local event to the API.
``edge purge --config edge.local.yaml`` deletes local event files past their retention.
``edge health --config edge.local.yaml`` exits 0 if the running agent's watchdog
last found it healthy (the image's HEALTHCHECK).

``edge run`` exits 3 when the watchdog finds the agent unhealthy, so Docker
restarts it; see :mod:`edge.watchdog`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType

import httpx

from common.secrets import load_secrets_into_env
from edge.agent import Agent, build_uplink, event_roots
from edge.api_client import EventSpool
from edge.config import DahuaCameraConfig, EdgeConfig, load_config
from edge.logsetup import configure_logging
from edge.models import fetch_model, needed_models
from edge.watchdog import HEALTH_FILE, read_health
from vision.appearance import ModelFileError

log = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("edge.local.yaml")

EXIT_UNHEALTHY = 3
"""``edge run`` exit code when the watchdog stopped the agent."""


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="edge", description="lechuza edge agent")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the agent")
    run.add_argument("--config", type=Path, required=True, help="edge config YAML")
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
    backfill.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="edge config YAML")

    purge = sub.add_parser("purge", help="delete local event files past their retention")
    purge.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="edge config YAML")

    health = sub.add_parser("health", help="exit 0 if the running agent last checked healthy")
    health.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="edge config YAML")

    fetch = sub.add_parser(
        "fetch-models",
        help="download and verify the appearance encoder the config needs (the agent never does)",
    )
    fetch.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="edge config YAML")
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
    }
    return handlers[args.command](args)


def _load(args: argparse.Namespace) -> EdgeConfig | None:
    try:
        return load_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"edge: bad config: {exc}", file=sys.stderr)  # noqa: T201
        return None


def _run(args: argparse.Namespace) -> int:
    config = _load(args)
    if config is None:
        return 2
    try:
        # Camera passwords, the agent key and alert URLs can come from Secrets
        # Manager (LECHUZA_SECRETS_ID); afterwards everything reads the environment.
        load_secrets_into_env()
    except RuntimeError as exc:
        print(f"edge: {exc}", file=sys.stderr)  # noqa: T201
        return 1

    secrets = [os.environ.get(f"{name}_PASS", "") for name in _credential_prefixes(config)]
    if config.api is not None:
        secrets.append(os.environ.get(config.api.key_env, ""))
    configure_logging(
        args.log_level or config.agent.log_level,
        json_lines=not args.text_logs and config.agent.log_json,
        secrets=secrets,
    )

    try:
        agent = Agent(config)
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
    if not watchdog.enabled:
        print("watchdog disabled")  # noqa: T201
        return 0
    report = read_health(config.agent.data_dir / HEALTH_FILE)
    if report is None:
        print("unhealthy: no health file yet")  # noqa: T201
        return 1
    age = time.time() - report.checked_at
    if age > max(3 * watchdog.interval_s, 60.0):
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


def _fetch_models(args: argparse.Namespace) -> int:
    configure_logging("INFO", json_lines=False)
    config = _load(args)
    if config is None:
        return 2
    needed = needed_models(config.cameras)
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
    now = datetime.now(tz=UTC)
    removed = 0
    records = [
        record
        for root in event_roots(config.agent.data_dir)
        if root.is_dir()
        for record in root.glob("*/*/event.json")
    ]
    for record_path in sorted(records):
        try:
            expires = datetime.fromisoformat(str(json.loads(record_path.read_text())["expires_at"]))
        except OSError, ValueError, KeyError, TypeError:
            continue
        if expires <= now:
            shutil.rmtree(record_path.parent, ignore_errors=True)
            removed += 1
    print(f"removed {removed} expired events", file=sys.stderr)  # noqa: T201
    return 0


def _credential_prefixes(config: EdgeConfig) -> list[str]:
    return [c.credentials_env for c in config.cameras if isinstance(c, DahuaCameraConfig)]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
