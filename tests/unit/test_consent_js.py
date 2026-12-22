"""api/static/consent.js, run under Node: when a page stops being only the license banner."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from api import terms

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "api" / "static" / "consent.js"
NODE = shutil.which("node")
KEY = "lechuza-license"

# Runs the script against a page with a banner whose boxes are ticked as
# given, submits the banner's form (or another form), and prints what the
# page and the browser's storage hold before and after.
HARNESS = """
const vm = require('node:vm');
const fs = require('node:fs');
const [script, optionsJson] = process.argv.slice(1);
const options = JSON.parse(optionsJson);
const classes = new Set();
const store = new Map(Object.entries(options.stored || {}));
const listeners = {};
const blocked = () => { throw new Error('storage is blocked'); };
const main = { attributes: {}, focused: false };
main.setAttribute = (name, value) => { main.attributes[name] = value; };
main.focus = () => { main.focused = true; };
const context = {
  Array,
  localStorage: options.blocked
    ? { getItem: blocked, setItem: blocked }
    : {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
    },
  document: {
    documentElement: { classList: { add: (c) => classes.add(c) } },
    currentScript: { dataset: options.dataset },
    addEventListener: (type, fn) => { listeners[type] = fn; },
    querySelector: (selector) => (selector === 'main' && !options.noMain ? main : null),
  },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(script, 'utf8'), context);
const out = { before: classes.has('agreed'), prevented: false };
if (options.submit && listeners.submit) {
  const gate = options.submit !== 'other';
  listeners.submit({
    target: {
      matches: (selector) => gate && selector === '[data-license-gate]',
      querySelectorAll: () => options.ticked.map((checked) => ({ checked })),
    },
    preventDefault: () => { out.prevented = true; },
  });
}
out.after = classes.has('agreed');
out.stored = Object.fromEntries(store);
out.focused = main.focused;
out.tabindex = main.attributes.tabindex ?? null;
process.stdout.write(JSON.stringify(out));
"""

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _run(**options: Any) -> dict[str, Any]:
    """What the page shows before and after the submit, and what the browser kept."""
    assert NODE is not None
    options.setdefault("dataset", {"licenseVersion": terms.VERSION})
    out = subprocess.run(  # noqa: S603 - node, the harness and the script are local test inputs
        [NODE, "-e", HARNESS, str(SCRIPT), json.dumps(options)],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_a_new_reader_gets_only_the_banner() -> None:
    assert _run()["before"] is False


def test_a_reader_who_agreed_to_this_version_gets_the_page() -> None:
    assert _run(stored={KEY: terms.VERSION})["before"] is True


def test_a_new_license_version_asks_again() -> None:
    assert _run(stored={KEY: "0.9"})["before"] is False


def test_agreeing_with_both_boxes_ticked_shows_the_page_and_is_kept() -> None:
    result = _run(submit="gate", ticked=[True, True])
    assert result["prevented"] is True
    assert result["after"] is True
    assert result["stored"] == {KEY: terms.VERSION}


def test_agreeing_moves_focus_from_the_hidden_button_to_the_page() -> None:
    result = _run(submit="gate", ticked=[True, True])
    assert result["focused"] is True
    assert result["tabindex"] == "-1"  # main takes focus from the script, not from Tab
    # A returning reader's focus is left where the browser put it.
    assert _run(stored={KEY: terms.VERSION})["focused"] is False
    assert _run(submit="gate", ticked=[True, False])["focused"] is False
    # A page with no main still shows.
    assert _run(submit="gate", ticked=[True, True], noMain=True)["after"] is True


@pytest.mark.parametrize("ticked", [[True, False], [False, True], [False, False], []])
def test_a_box_left_unticked_keeps_the_banner(ticked: list[bool]) -> None:
    result = _run(submit="gate", ticked=ticked)
    assert result["prevented"] is True
    assert result["after"] is False
    assert result["stored"] == {}


def test_other_forms_are_left_alone() -> None:
    result = _run(submit="other", ticked=[True, True])
    assert result["prevented"] is False
    assert result["after"] is False


def test_blocked_storage_still_lets_a_reader_agree_for_the_page() -> None:
    result = _run(blocked=True, submit="gate", ticked=[True, True])
    assert result["before"] is False
    assert result["after"] is True


def test_a_page_that_names_no_version_keeps_the_banner() -> None:
    result = _run(dataset={}, stored={KEY: terms.VERSION}, submit="gate", ticked=[True, True])
    assert result["after"] is False


def test_the_banner_asks_for_the_version_the_license_file_carries() -> None:
    text = terms.text()
    assert text is not None
    assert text.splitlines()[:2] == ["Lechuza Community License", f"Version {terms.VERSION}"]


def test_the_license_bars_the_named_parties_and_their_people() -> None:
    text = terms.text()
    assert text is not None
    flat = " ".join(text.split())
    for party in ("Project NOLA", "Flock Safety", "LA-SAFE", "Homeland Security"):
        assert party in flat
    assert (
        '"Prohibited Party" means a Law Enforcement Agency, a Surveillance Company, a Named Party,'
    ) in flat
    assert (
        "Every individual who is an employee, agent or contractor of a Named Party"
        " is a Prohibited Party, whether or not acting in that capacity"
    ) in flat
    assert (
        "An organization that is a contractor of a Named Party"
        " is a Prohibited Party only while Acting For it."
    ) in flat


def test_the_license_bars_surveillance_companies_as_a_class() -> None:
    text = terms.text()
    assert text is not None
    flat = " ".join(text.split())
    assert '1.11 "Surveillance Company" means any individual or organization' in flat
    assert "designed or marketed to watch, identify, locate or track people or vehicles" in flat
    # The company, and whoever acts for it, as for a law enforcement agency.
    assert (
        "while Acting For a Law Enforcement Agency, a Surveillance Company or a Named Party"
    ) in flat
    # Not those who only watch their own door, sell what others make, or report on surveillance.
    for kept in ("solely to protect its own premises", "as a general retailer", "journalists"):
        assert kept in flat.split('1.11 "Surveillance Company"')[1].split('1.12 "Acting For"')[0]
    # Running the software on someone's general-purpose hosting is not handing it to them.
    assert "3.6 Storing or carrying the Software" in flat


def test_the_licensor_may_revoke_the_license_at_any_time() -> None:
    text = terms.text()
    assert text is not None
    flat = " ".join(text.split())
    assert "may not otherwise revoke" not in flat
    assert "non-exclusive license to Use the Software" in flat
    assert (
        "6.6 The Licensor may revoke this license at any time, for any reason or for none"
    ) in flat
