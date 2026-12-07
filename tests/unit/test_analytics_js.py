"""api/static/analytics.js, run under Node: what the gtag config call is given."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "api" / "static" / "analytics.js"
NODE = shutil.which("node")

# Runs the script in a context with only what it reads from a page, then
# prints every call it queued for gtag.js.
HARNESS = """
const vm = require('node:vm');
const fs = require('node:fs');
const [script, href, referrer, dataset] = process.argv.slice(1);
const context = {
  URL,
  Date,
  location: new URL(href),
  document: { currentScript: { dataset: JSON.parse(dataset) }, referrer },
};
context.window = context;
vm.createContext(context);
vm.runInContext(fs.readFileSync(script, 'utf8'), context);
process.stdout.write(JSON.stringify((context.dataLayer || []).map((a) => Array.from(a))));
"""

DATASET = {"gaId": "G-TEST12345", "gaPath": "/plate/:plate", "gaTitle": "Plate · lechuza"}

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _config(href: str, referrer: str, dataset: dict[str, str]) -> dict[str, Any] | None:
    """The options the script passes to gtag('config'), or None when it sends nothing."""
    assert NODE is not None
    out = subprocess.run(  # noqa: S603 - node, the harness and the script are local test inputs
        [NODE, "-e", HARNESS, str(SCRIPT), href, referrer, json.dumps(dataset)],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    ).stdout
    calls = [call for call in json.loads(out) if call[0] == "config"]
    if not calls:
        return None
    assert calls[0][1] == dataset["gaId"]
    options: dict[str, Any] = calls[0][2]
    return options


def test_the_page_is_reported_as_the_server_says() -> None:
    options = _config("https://cams.example/plate/ABC123", "", DATASET)
    assert options is not None
    assert options["page_location"] == "https://cams.example/plate/:plate"
    assert options["page_title"] == "Plate · lechuza"
    assert options["allow_google_signals"] is False
    assert options["allow_ad_personalization_signals"] is False
    assert "page_referrer" not in options


def test_a_referrer_from_this_site_is_sent_as_its_origin_only() -> None:
    options = _config(
        "https://cams.example/plate/ABC123", "https://cams.example/search?q=Roe", DATASET
    )
    assert options is not None
    assert options["page_referrer"] == "https://cams.example/"
    assert "Roe" not in json.dumps(options)


def test_a_referrer_from_elsewhere_is_left_to_google() -> None:
    options = _config("https://cams.example/", "https://news.example/story", DATASET)
    assert options is not None
    assert "page_referrer" not in options


def test_without_an_id_nothing_is_sent() -> None:
    assert _config("https://cams.example/", "", {}) is None
