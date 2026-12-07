"""LAN-only metrics endpoint in Prometheus text format.

Nothing in AWS scrapes this; it exists so an operator on the LAN can see
decode rates and reconnect counts while the agent runs unattended.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Literal

log = logging.getLogger(__name__)

MetricKind = Literal["counter", "gauge"]


@dataclass(frozen=True)
class Sample:
    """One metric value with its labels."""

    name: str
    value: float
    kind: MetricKind = "gauge"
    help: str = ""
    labels: Mapping[str, str] = field(default_factory=dict)


MetricsProvider = Callable[[], Iterable[Sample]]
"""Called on every scrape to collect the current samples."""


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render(samples: Iterable[Sample]) -> str:
    """Render samples in the Prometheus text exposition format.

    Args:
        samples: Samples to render; those sharing a name are grouped under
            one ``HELP``/``TYPE`` header.

    Returns:
        The exposition text, ending in a newline.
    """
    grouped: dict[str, list[Sample]] = {}
    for sample in samples:
        grouped.setdefault(sample.name, []).append(sample)
    lines: list[str] = []
    for name, group in grouped.items():
        first = group[0]
        if first.help:
            lines.append(f"# HELP {name} {_escape(first.help)}")
        lines.append(f"# TYPE {name} {first.kind}")
        for sample in group:
            labels = ",".join(f'{k}="{_escape(v)}"' for k, v in sample.labels.items())
            suffix = f"{{{labels}}}" if labels else ""
            lines.append(f"{name}{suffix} {sample.value!r}")
    return "\n".join(lines) + "\n"


class _Handler(BaseHTTPRequestHandler):
    provider: MetricsProvider

    def do_GET(self) -> None:  # pylint: disable=invalid-name
        if self.path == "/metrics":
            body = render(self.provider()).encode()
            content_type = "text/plain; version=0.0.4; charset=utf-8"
        elif self.path == "/healthz":
            body = b"ok\n"
            content_type = "text/plain; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - http.server API
        log.debug("metrics http: %s", format % args)


class MetricsServer:
    """Serve ``/metrics`` and ``/healthz`` on a background thread.

    Args:
        bind: Interface to listen on; ``127.0.0.1`` by default so the
            endpoint is not reachable beyond the host unless chosen.
        port: TCP port; ``0`` picks a free one (tests).
        provider: Callable returning the current samples.
    """

    def __init__(self, bind: str, port: int, provider: MetricsProvider) -> None:
        handler = type("MetricsHandler", (_Handler,), {"provider": staticmethod(provider)})
        self._server = ThreadingHTTPServer((bind, port), handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        """The bound port, useful when ``0`` was requested."""
        return int(self._server.server_address[1])

    def start(self) -> None:
        """Start serving."""
        self._thread.start()
        log.info(
            "metrics listening", extra={"bind": self._server.server_address[0], "port": self.port}
        )

    def stop(self) -> None:
        """Stop serving and close the socket."""
        self._server.shutdown()
        self._server.server_close()
