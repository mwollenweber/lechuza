"""api/static/map.js, run under Node: what it draws for what ``/map/sightings`` answers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "api" / "static" / "map.js"
NODE = shutil.which("node")

# Runs the script against the few elements of the page it reads and a
# stand-in for MapLibre that records what it is asked to draw, answers its
# one request with the given status and body, lets the basemap's style
# "load", then prints what ended up on the map and beside it.
HARNESS = """
const vm = require('node:vm');
const fs = require('node:fs');
const [script, dataset, status, body, webgl] = process.argv.slice(1);

class El {
  constructor(tag) {
    Object.assign(this, { tag, children: [], attrs: {}, style: {}, dataset: {} });
    Object.assign(this, { textContent: '', value: '', title: '', clientWidth: 800 });
  }
  setAttribute(key, value) {
    this.attrs[key] = String(value);
    if (key.startsWith('data-')) this.dataset[key.slice(5)] = String(value);
  }
  append(...nodes) {
    for (const node of nodes) {
      if (node instanceof El) node.parent = this;
      this.children.push(node);
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    this.parent.children = this.parent.children.filter((node) => node !== this);
  }
  addEventListener() {}
  matches(selector) {
    const classes = (this.attrs.class || '').split(' ');
    if (selector.startsWith('.')) return classes.includes(selector.slice(1));
    const attr = selector.match(/^\\[([\\w-]+)="(.*)"\\]$/);
    return Boolean(attr) && this.attrs[attr[1]] === attr[2];
  }
  querySelectorAll(selector) {
    const found = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (!(child instanceof El)) continue;
        if (child.matches(selector)) found.push(child);
        walk(child);
      }
    };
    walk(this);
    return found;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
  // What a reader sees: the element's own text, then its children's, in order.
  get text() {
    const inside = this.children.map((node) => (node instanceof El ? node.text : node));
    return this.textContent + inside.join('');
  }
}

const button = (key, value) => {
  const node = new El('button');
  node.dataset[key] = value;
  return node;
};
const form = new El('form');
form.elements = {};
for (const name of ['q', 'identity', 'start', 'end']) form.elements[name] = new El('input');
const ids = { 'map-form': form, map: new El('div') };
for (const id of ['map-total', 'map-note', 'map-places', 'map-zone']) ids[id] = new El('div');
const lists = {
  '#map-subjects button': ['plate', 'face', 'police'].map((subject) => button('subject', subject)),
  '#map-presets button': ['1', '7', '30'].map((days) => button('days', days)),
};

const drawn = { maps: [], markers: [] };
class FakeMap {
  constructor(options) {
    Object.assign(this, { options, handlers: {}, sources: {}, layers: [], moves: [] });
    drawn.maps.push(this);
  }
  addControl() {}
  on(type, handler) {
    (this.handlers[type] ||= []).push(handler);
  }
  getContainer() {
    return ids.map;
  }
  resize() {}
  getZoom() {
    return this.options.zoom;
  }
  easeTo(move) {
    this.moves.push({ to: move.center, zoom: move.zoom, duration: move.duration });
  }
  fitBounds(bounds, options) {
    this.moves.push({ fit: bounds.points, duration: options.duration });
  }
  getSource(id) {
    return this.sources[id];
  }
  addSource(id, source) {
    this.sources[id] = { data: source.data, setData(data) { this.data = data; } };
  }
  addLayer(layer) {
    this.layers.push(layer.id);
  }
}
class FakeMarker {
  constructor(options) {
    this.element = options.element;
    drawn.markers.push(this);
  }
  setLngLat(at) {
    this.at = at;
    return this;
  }
  setPopup(popup) {
    this.popup = popup;
    return this;
  }
  addTo() {
    this.shown = true;
    return this;
  }
  remove() {
    this.shown = false;
  }
  getPopup() {
    return this.popup;
  }
}
class FakePopup {
  setDOMContent(node) {
    this.node = node;
    return this;
  }
  isOpen() {
    return false;
  }
}
class FakeBounds {
  constructor() {
    this.points = [];
  }
  extend(point) {
    this.points.push(point);
  }
}

const asked = [];
const context = {
  URLSearchParams,
  location: { search: '', pathname: '/map' },
  history: { replaceState() {} },
  ResizeObserver: class { observe() {} },
  fetch: async (url) => {
    asked.push(url);
    return {
      ok: Number(status) === 200,
      status: Number(status),
      headers: { get: () => 'application/json' },
      json: async () => JSON.parse(body),
    };
  },
  document: {
    currentScript: { dataset: JSON.parse(dataset) },
    getElementById: (id) => ids[id],
    querySelectorAll: (selector) => lists[selector],
    // A canvas is only ever asked whether WebGL2 can be had.
    createElement: (tag) =>
      tag === 'canvas' ? { getContext: () => (webgl === '1' ? {} : null) } : new El(tag),
  },
  maplibregl: {
    Map: FakeMap,
    Marker: FakeMarker,
    Popup: FakePopup,
    NavigationControl: class {},
    LngLatBounds: FakeBounds,
  },
};
context.window = context;
vm.createContext(context);
vm.runInContext(fs.readFileSync(script, 'utf8'), context);

setTimeout(() => {
  const map = drawn.maps[0] || null;
  for (const handler of (map && map.handlers.load) || []) handler();
  const cells = map && map.sources.cells;
  process.stdout.write(JSON.stringify({
    asked,
    map: map && { center: map.options.center, zoom: map.options.zoom, style: map.options.style },
    moves: map ? map.moves : [],
    pins: drawn.markers.filter((marker) => marker.shown).map((marker) => ({
      at: marker.at,
      count: marker.element.text,
      title: marker.element.title,
      kind: marker.element.attrs.class,
      popup: marker.popup.node.text,
    })),
    squares: cells ? cells.data.features.map((cell) => cell.geometry.coordinates[0]) : null,
    layers: map ? map.layers : [],
    banners: ids.map.querySelectorAll('.map-banner').map((node) => node.text),
    notices: ids.map.querySelectorAll('.map-notice').map((node) => node.text),
    links: ids['map-note'].querySelectorAll('[href="/cameras"]').length,
    note: ids['map-note'].text,
    total: ids['map-total'].text,
    rows: ids['map-places'].children.map((row) => row.text),
  }));
}, 20);
"""

HOME = {
    "style": "https://tiles.example/style.json",
    "lat": "29.9511",
    "lon": "-90.0715",
    "days": "7",
}

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _camera(
    camera: str, name: str, at: tuple[float, float], count: int, location: str = ""
) -> dict[str, Any]:
    """A camera as ``api.mapview.sightings`` describes it, at (longitude, latitude)."""
    return {
        "type": "Feature",
        "id": camera,
        "geometry": {"type": "Point", "coordinates": list(at)},
        "properties": {
            "camera": camera,
            "name": name,
            "location": location,
            "deleted": False,
            "count": count,
            "first_seen": "2026-12-20 09:00:00 CST" if count else "",
            "last_seen": "2026-12-21 09:00:00 CST" if count else "",
            "sightings": [{"id": f"{camera}-1", "at": "2026-12-21 09:00:00 CST", "label": "ABC123"}]
            if count
            else [],
        },
    }


def _answer(
    cameras: list[dict[str, Any]],
    *,
    grid: float | None = None,
    unplaced: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """What ``/map/sightings`` answers for these cameras."""
    left_out = unplaced or []
    counts = [c["properties"]["count"] for c in cameras] + [u["count"] for u in left_out]
    return {
        "type": "FeatureCollection",
        "subject": "plate",
        "exact": False,
        "start": "2026-12-14T09:00",
        "end": "2026-12-21T09:00",
        "zone": "CST",
        "total": sum(counts),
        "listed": 12,
        "grid": grid,
        "features": cameras,
        "unplaced": left_out,
    }


def _page(
    answer: dict[str, Any], *, status: int = 200, admin: bool = False, webgl: bool = True
) -> dict[str, Any]:
    """The page after the script has run and its request has been answered."""
    assert NODE is not None
    dataset = {**HOME, "admin": "1" if admin else ""}
    out = subprocess.run(  # noqa: S603 - node, the harness and the script are local test inputs
        [
            NODE,
            "-e",
            HARNESS,
            str(SCRIPT),
            json.dumps(dataset),
            str(status),
            json.dumps(answer),
            "1" if webgl else "0",
        ],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    ).stdout
    page: dict[str, Any] = json.loads(out)
    return page


UNPLACED = [
    {"camera": "front-gate", "name": "Front gate", "count": 6},
    {"camera": "bourbon", "name": "Bourbon St", "count": 15},
]


def test_the_map_is_drawn_on_its_centre_when_no_camera_has_coordinates() -> None:
    # What production answered when the map was reported broken: sightings, and
    # nowhere to draw them.
    page = _page(_answer([], unplaced=UNPLACED))
    assert page["asked"] == ["/map/sightings?subject=plate&days=7"]
    # The map itself is there, on the place the page names, at the scale of a city.
    assert page["map"] == {
        "center": [-90.0715, 29.9511],
        "zoom": 11,
        "style": "https://tiles.example/style.json",
    }
    assert page["moves"] == []  # nothing to frame: it stays where it opened
    assert page["pins"] == []
    assert page["banners"] == ["No camera has coordinates yet, so none is on the map."]
    assert page["total"] == "21 plate sightings at 2 cameras"
    assert "none is on the map" in page["note"]
    assert "Front gate (6), Bourbon St (15)" in page["note"]
    # Only an admin can do anything about it, so only an admin is told how.
    assert page["links"] == 0
    told = _page(_answer([], unplaced=UNPLACED), admin=True)
    assert told["links"] == 1
    assert "Set a latitude and longitude" in told["note"]


def test_an_accounts_cameras_have_a_pin_each_where_they_are() -> None:
    gate = _camera("front-gate", "Front gate", (-90.06377, 29.96042), 6, "Royal at Dumaine")
    bourbon = _camera("bourbon", "Bourbon St", (-90.06522, 29.95838), 15)
    page = _page(_answer([gate, bourbon]))
    assert [(pin["at"], pin["count"]) for pin in page["pins"]] == [
        ([-90.06522, 29.95838], "15"),  # most sightings first
        ([-90.06377, 29.96042], "6"),
    ]
    assert "Royal at Dumaine" in page["pins"][1]["popup"]
    assert "approximate" not in page["pins"][1]["popup"].lower()
    # Both cameras are brought into view, at once: the map has only just opened.
    assert page["moves"] == [{"fit": [[-90.06522, 29.95838], [-90.06377, 29.96042]], "duration": 0}]
    assert page["squares"] == []
    assert page["banners"] == []
    assert page["note"] == ""
    assert page["rows"] == ["Bourbon St15", "Front gate6"]


def test_a_visitors_cameras_share_a_pin_inside_the_square_they_are_in() -> None:
    # Two cameras at one point of the visitors' grid, and a third elsewhere that saw nothing.
    corner = (-90.07, 29.96)
    cameras = [
        _camera("bourbon", "Bourbon St", corner, 15),
        _camera("balcony", "Balcony", corner, 2),
        _camera("front-gate", "Front gate", (-90.1, 29.9), 0),
    ]
    page = _page(_answer(cameras, grid=0.01))
    assert len(page["pins"]) == 2
    shared, unseen = page["pins"]
    assert shared["at"] == list(corner)
    assert shared["count"] == "17"  # the sightings of both
    assert shared["title"] == "Bourbon St: 15 plate sightings\nBalcony: 2 plate sightings"
    assert "Bourbon St" in shared["popup"]
    assert "Balcony" in shared["popup"]
    assert "these cameras are somewhere in the square around this pin" in shared["popup"]
    assert unseen["kind"] == "pin unseen"
    assert "the camera is somewhere in the square around this pin" in unseen["popup"]
    # Each camera is still listed by itself beside the map.
    assert page["rows"] == ["Bourbon St15", "Balcony2", "Front gatenot seen"]
    # One square for each point, half a step of the grid each way.
    assert page["layers"] == ["cells-fill", "cells-line"]
    assert len(page["squares"]) == 2
    lons = sorted({round(lon, 6) for lon, _ in page["squares"][0]})
    lats = sorted({round(lat, 6) for _, lat in page["squares"][0]})
    assert (lons, lats) == ([-90.075, -90.065], [29.955, 29.965])
    assert "Pins are approximate" in page["note"]
    assert "about 1 km across" in page["note"]
    # Only the place that saw the subject is framed, with room for its square.
    assert page["moves"] == [{"to": list(corner), "zoom": 14, "duration": 0}]


def test_without_webgl_the_cameras_are_listed_and_the_page_says_why() -> None:
    gate = _camera("front-gate", "Front gate", (-90.06377, 29.96042), 6)
    page = _page(_answer([gate]), webgl=False)
    assert page["map"] is None
    assert page["pins"] == []
    assert page["notices"] == [
        "This browser can't draw the map (it needs WebGL). The cameras are listed beside it."
    ]
    assert page["rows"] == ["Front gate6"]
    assert page["total"] == "6 plate sightings at 1 camera"


@pytest.mark.parametrize(
    ("status", "answer", "said"),
    [
        (429, {"detail": "too many requests"}, "Too many lookups from this address"),
        (400, {"error": "the period ends before it starts"}, "the period ends before it starts"),
        (503, {"detail": "busy"}, "Could not load the map."),
    ],
)
def test_a_refusal_is_said_beside_a_map_that_is_still_drawn(
    status: int, answer: dict[str, Any], said: str
) -> None:
    page = _page(answer, status=status)
    assert said in page["note"]
    assert page["total"] == ""
    assert page["map"] is not None
    assert page["pins"] == []
