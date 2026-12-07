"""Tests for the Prometheus text renderer and the LAN metrics server."""

from __future__ import annotations

import httpx

from edge.metrics import MetricsServer, Sample, render


def test_render_groups_by_name_and_escapes_labels() -> None:
    text = render(
        [
            Sample("x_total", 1, "counter", "Things", {"camera": "a"}),
            Sample("x_total", 2, "counter", "Things", {"camera": 'b"q'}),
            Sample("y", 0.5),
        ]
    )
    assert text == (
        "# HELP x_total Things\n# TYPE x_total counter\n"
        'x_total{camera="a"} 1\nx_total{camera="b\\"q"} 2\n'
        "# TYPE y gauge\ny 0.5\n"
    )


def test_server_serves_metrics_and_healthz() -> None:
    server = MetricsServer("127.0.0.1", 0, lambda: [Sample("up", 1)])
    server.start()
    try:
        base = f"http://127.0.0.1:{server.port}"
        metrics = httpx.get(f"{base}/metrics")
        assert metrics.status_code == 200
        assert "up 1" in metrics.text
        assert httpx.get(f"{base}/healthz").text == "ok\n"
        assert httpx.get(f"{base}/nope").status_code == 404
    finally:
        server.stop()
