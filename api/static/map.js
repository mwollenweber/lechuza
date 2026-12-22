// The map page (templates/map.html): where a plate, a person or the police
// were seen over a chosen period. Vanilla JS over MapLibre GL, no build step,
// as on the Retina camera map. The server decides what matched and where each
// camera may be drawn (api/mapview.py); this draws one pin for each place,
// sized by how many sightings were logged there, and lists the newest of them
// in the pin's popup. The map opens on the deployment's centre (data-lat and
// data-lon) and is drawn whether or not any camera has coordinates.
(() => {
  const tag = document.currentScript;
  const form = document.getElementById('map-form');
  const total = document.getElementById('map-total');
  const note = document.getElementById('map-note');
  const places = document.getElementById('map-places');
  const zone = document.getElementById('map-zone');
  const subjects = [...document.querySelectorAll('#map-subjects button')];
  const presets = [...document.querySelectorAll('#map-presets button')];
  const NOUNS = { plate: 'plate sighting', face: 'face sighting', police: 'police sighting' };
  // Where the map opens, as [lon, lat], and how close: a city, not a street.
  const HOME = [Number(tag.dataset.lon), Number(tag.dataset.lat)];
  const HOME_ZOOM = 11;
  const NO_PINS = 'No camera has coordinates yet, so none is on the map.';

  // What this viewer may map: everything for an account, the police for a
  // visitor. The server decides (api/routes/sightmap.py); this only keeps the
  // page from asking for what it would not be given.
  const ALLOWED = (tag.dataset.subjects || 'plate face police').split(' ');

  // What is asked for. `days` is a preset; null once From or To was typed.
  const state = { subject: ALLOWED[0], days: Number(tag.dataset.days) || 7, exact: false };
  let map = null;
  let styled = false; // the basemap's style has loaded, so layers can be added to it
  let pins = [];
  let shown = []; // where the pins being framed are, as [lon, lat]
  let framed = false; // the pins have been brought into view once
  let near = 15; // the zoom one place is shown at; a visitor's square needs more room
  let cells = { type: 'FeatureCollection', features: [] }; // the squares a visitor's cameras are in
  let asked = 0;

  function el(name, text, attrs) {
    const node = document.createElement(name);
    if (text != null) node.textContent = text;
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    return node;
  }

  function plural(count, noun) {
    return `${count.toLocaleString()} ${noun}${count === 1 ? '' : 's'}`;
  }

  // The line under the form: sentences, some with a link in them.
  function say(parts) {
    note.replaceChildren();
    parts.forEach((part, index) => {
      if (index) note.append(' ');
      note.append(part);
    });
  }

  // --- controls ------------------------------------------------------------
  function showSubject() {
    for (const button of subjects) {
      button.setAttribute('aria-pressed', String(button.dataset.subject === state.subject));
    }
    for (const field of form.querySelectorAll('[data-for]')) {
      field.hidden = field.dataset.for !== state.subject;
    }
  }

  function showPreset() {
    for (const button of presets) {
      button.setAttribute('aria-pressed', String(Number(button.dataset.days) === state.days));
    }
  }

  // A link can say what to show: /map?subject=face&identity=<id>&days=30.
  function readLink() {
    const link = new URLSearchParams(location.search);
    if (ALLOWED.includes(link.get('subject') || '')) state.subject = link.get('subject');
    // From a plate's page: that whole plate only, until the box is edited.
    state.exact = link.get('exact') === '1';
    form.elements.q.value = link.get('q') || '';
    if (link.get('identity')) form.elements.identity.value = link.get('identity');
    if (link.get('start') || link.get('end')) {
      state.days = null;
      form.elements.start.value = link.get('start') || '';
      form.elements.end.value = link.get('end') || '';
    } else if (presets.some((b) => b.dataset.days === link.get('days'))) {
      state.days = Number(link.get('days'));
    }
  }

  function request() {
    const params = new URLSearchParams({ subject: state.subject });
    const q = form.elements.q.value.trim();
    if (state.subject === 'plate' && q) {
      params.set('q', q);
      if (state.exact) params.set('exact', '1');
    }
    if (state.subject === 'face' && form.elements.identity.value) {
      params.set('identity', form.elements.identity.value);
    }
    if (state.days) {
      params.set('days', String(state.days));
    } else {
      if (form.elements.start.value) params.set('start', form.elements.start.value);
      if (form.elements.end.value) params.set('end', form.elements.end.value);
    }
    return params;
  }

  // --- map -----------------------------------------------------------------
  // MapLibre GL 5 needs WebGL2, which iOS Lockdown Mode and some in-app
  // browsers switch off; the list beside the map still works without it.
  function hasWebGL2() {
    try {
      return Boolean(document.createElement('canvas').getContext('webgl2'));
    } catch {
      return false;
    }
  }

  // In place of the map, when it cannot be drawn at all.
  function mapNotice(text) {
    document.getElementById('map').append(el('div', text, { class: 'map-notice' }));
  }

  // Across the top of the map, for what it would otherwise leave unsaid: that
  // it has no pins, or no basemap. One line for each, so neither replaces the other.
  function mapBanner(about, text) {
    const box = document.getElementById('map');
    let strip = box.querySelector('.map-banners');
    if (!strip) {
      strip = el('div', null, { class: 'map-banners' });
      box.append(strip);
    }
    for (const old of strip.querySelectorAll(`[data-about="${about}"]`)) old.remove();
    if (text) strip.append(el('div', text, { class: 'map-banner', 'data-about': about }));
  }

  // Bring every camera that saw the subject into view (every camera, when none did).
  function frame() {
    if (!map || !shown.length) return;
    // The first time at once: the map has only just opened on its centre.
    const duration = framed ? 400 : 0;
    if (map.getContainer().clientWidth > 0) framed = true;
    if (shown.length === 1) {
      map.easeTo({ center: shown[0], zoom: near, duration });
      return;
    }
    const bounds = new window.maplibregl.LngLatBounds();
    for (const point of shown) bounds.extend(point);
    map.fitBounds(bounds, { padding: 80, maxZoom: 16, duration });
  }

  // A visitor's pins are approximate (api.mapview.grid_point): the square a
  // camera is somewhere in is drawn around each, so a pin is not read as a spot.
  function square([lon, lat], grid) {
    const half = grid / 2;
    const ring = [
      [lon - half, lat - half],
      [lon + half, lat - half],
      [lon + half, lat + half],
      [lon - half, lat + half],
      [lon - half, lat - half],
    ];
    return { type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [ring] } };
  }

  function showCells() {
    if (!map || !styled) return;
    const source = map.getSource('cells');
    if (source) {
      source.setData(cells);
      return;
    }
    map.addSource('cells', { type: 'geojson', data: cells });
    map.addLayer({ id: 'cells-fill', type: 'fill', source: 'cells', paint: { 'fill-color': '#c9d1d9', 'fill-opacity': 0.1 } });
    map.addLayer({
      id: 'cells-line',
      type: 'line',
      source: 'cells',
      paint: { 'line-color': '#c9d1d9', 'line-opacity': 0.7, 'line-width': 1.5, 'line-dasharray': [3, 2] },
    });
  }

  // Started with the page, before anything is known about the cameras: a map
  // of the city with no pins says more than an empty box does.
  function startMap() {
    if (!window.maplibregl || !hasWebGL2()) {
      mapNotice("This browser can't draw the map (it needs WebGL). The cameras are listed beside it.");
      return null;
    }
    let made;
    try {
      made = new window.maplibregl.Map({
        container: 'map',
        style: tag.dataset.style,
        center: HOME,
        zoom: HOME_ZOOM,
        attributionControl: { compact: true },
      });
    } catch {
      // WebGL2 is offered but a context could not be had (a blocked or crashed GPU).
      mapNotice("This browser couldn't start the map. The cameras are listed beside it.");
      return null;
    }
    made.addControl(new window.maplibregl.NavigationControl({ visualizePitch: false }), 'top-right');
    made.on('load', () => {
      styled = true;
      showCells();
    });
    let noticed = false;
    made.on('error', (event) => {
      // One notice when the basemap cannot be fetched, not one for every tile.
      const message = (event && event.error && event.error.message) || '';
      if (noticed || !/style|tile|fetch|load/i.test(message)) return;
      noticed = true;
      mapBanner('basemap', "The basemap didn't load. The pins are still drawn in their places.");
    });
    // The page is hidden until the license banner is agreed to (consent.js),
    // so the map can start with no size: fit it again once it has one.
    const box = made.getContainer();
    let sized = box.clientWidth > 0;
    new ResizeObserver(() => {
      made.resize();
      if (!sized && box.clientWidth > 0) {
        sized = true;
        frame();
      }
    }).observe(box);
    return made;
  }

  // One camera's part of a popup.
  function seenAt(place, data) {
    const part = el('section');
    const title = el('h3');
    title.append(el('a', place.name, { href: `/camera/${encodeURIComponent(place.camera)}` }));
    part.append(title);
    if (place.location || place.deleted || place.default_place) {
      const said = [place.location, place.deleted ? 'camera deleted' : ''];
      // Migration 0029's stand-in, not where the camera is (api/mapview.py).
      if (place.default_place) said.push('default place, not where the camera is');
      part.append(el('p', said.filter(Boolean).join(' · ')));
    }
    const counts = el('p');
    counts.append(el('b', plural(place.count, NOUNS[data.subject])));
    if (place.count) {
      counts.append(place.count === 1 ? `, ${place.last_seen}` : `, ${place.first_seen} to ${place.last_seen}`);
    } else {
      counts.append(' in this period');
    }
    part.append(counts);
    if (place.sightings.length) {
      const list = el('ol');
      for (const seen of place.sightings) {
        const row = el('li');
        row.append(el('a', seen.label, { href: `/event/${encodeURIComponent(seen.id)}` }), el('span', seen.at));
        list.append(row);
      }
      part.append(list);
      if (place.count > place.sightings.length) {
        part.append(el('p', `The newest ${place.sightings.length} of ${place.count.toLocaleString()}.`));
      }
    }
    return part;
  }

  // `here` is every camera drawn at the pin's point.
  function popup(here, data) {
    const box = el('div', null, { class: here.length > 1 ? 'seen many' : 'seen' });
    for (const place of here) box.append(seenAt(place, data));
    if (data.grid) {
      const what = here.length > 1 ? 'these cameras are' : 'the camera is';
      box.append(el('p', `An approximate place: ${what} somewhere in the square around this pin.`, { class: 'approx' }));
    }
    return box;
  }

  function pin(here, subject) {
    const count = here.reduce((sum, place) => sum + place.count, 0);
    const size = count ? Math.round(24 + Math.min(32, 5 * Math.sqrt(count))) : 14;
    const node = el('div', null, { class: count ? `pin ${subject}` : 'pin unseen' });
    node.style.width = `${size}px`;
    node.style.height = `${size}px`;
    if (count) {
      node.textContent = count < 1000 ? String(count) : `${(count / 1000).toFixed(1)}k`;
    }
    node.title = here.map((place) => `${place.name}: ${plural(place.count, NOUNS[subject])}`).join('\n');
    return node;
  }

  function draw(data) {
    for (const old of pins) old.remove();
    pins = [];
    places.replaceChildren();
    const features = [...data.features].sort((a, b) => b.properties.count - a.properties.count);
    const seenBy = features.filter((f) => f.properties.count);

    // Cameras at one point share a pin, or the one drawn last would hide the
    // rest. A visitor's cameras are moved onto a grid, so theirs often do.
    const spots = new Map();
    for (const feature of features) {
      const key = feature.geometry.coordinates.join(',');
      if (!spots.has(key)) spots.set(key, { at: feature.geometry.coordinates, here: [], marker: null });
      spots.get(key).here.push(feature.properties);
    }
    for (const spot of spots.values()) {
      if (!map) break;
      spot.marker = new window.maplibregl.Marker({ element: pin(spot.here, data.subject) })
        .setLngLat(spot.at)
        .setPopup(new window.maplibregl.Popup({ maxWidth: '340px', offset: 14 }).setDOMContent(popup(spot.here, data)))
        .addTo(map);
      pins.push(spot.marker);
    }

    for (const feature of features) {
      const place = feature.properties;
      const spot = spots.get(feature.geometry.coordinates.join(','));
      const row = el('li');
      const button = el('button', null, { type: 'button' });
      button.append(el('span', place.name), el('span', place.count ? place.count.toLocaleString() : 'not seen', place.count ? {} : { class: 'none' }));
      button.addEventListener('click', () => {
        if (!map) return;
        map.easeTo({ center: spot.at, zoom: Math.max(map.getZoom(), near) });
        for (const other of pins) if (other !== spot.marker && other.getPopup().isOpen()) other.togglePopup();
        if (!spot.marker.getPopup().isOpen()) spot.marker.togglePopup();
      });
      row.append(button);
      places.append(row);
    }

    near = data.grid ? 14 : 15;
    const framing = seenBy.length ? seenBy : features;
    shown = [...new Set(framing.map((feature) => feature.geometry.coordinates.join(',')))].map((key) => spots.get(key).at);
    frame();
    cells = { type: 'FeatureCollection', features: data.grid ? [...spots.values()].map((spot) => square(spot.at, data.grid)) : [] };
    showCells();
    if (map) mapBanner('pins', features.length ? '' : NO_PINS);

    total.textContent = `${plural(data.total, NOUNS[data.subject])} at ${plural(seenBy.length + data.unplaced.length, 'camera')}`;
    const notes = [];
    if (!data.total) notes.push('Nothing matched in this period.');
    if (!features.length) {
      notes.push(NO_PINS);
      if (tag.dataset.admin) {
        const how = el('span', "Set a latitude and longitude on each camera's configuration page, from ");
        how.append(el('a', 'cameras', { href: '/cameras' }), '.');
        notes.push(how);
      }
    } else if (data.grid) {
      // A degree of latitude is about 111 km.
      notes.push(`Pins are approximate: each camera is somewhere in the dashed square around its pin, about ${Math.round(data.grid * 111)} km across.`);
    }
    if (data.unplaced.length) {
      const names = data.unplaced.map((u) => `${u.name} (${u.count.toLocaleString()})`).join(', ');
      // With no pins at all, the line above has already said why.
      notes.push(features.length ? `Not on the map, since these cameras have not been placed yet: ${names}.` : `What they logged in this period: ${names}.`);
    }
    say(notes);
    // The period as the server read it, so a preset fills in From and To.
    form.elements.start.value = data.start;
    form.elements.end.value = data.end;
    zone.textContent = `Times are ${data.zone}.`;
  }

  async function load() {
    const params = request();
    const mine = ++asked;
    history.replaceState(null, '', `${location.pathname}?${params}`);
    total.textContent = 'loading';
    let response;
    let data = null;
    try {
      response = await fetch(`/map/sightings?${params}`, { headers: { Accept: 'application/json' } });
    } catch {
      if (mine === asked) {
        total.textContent = '';
        say(['The server could not be reached; try again.']);
      }
      return;
    }
    try {
      data = await response.json();
    } catch {
      // Not JSON: an error page from the proxy in front of the site.
    }
    if (mine !== asked) return; // a newer request has been made since
    if (!response.ok || !data) {
      total.textContent = '';
      if (response.status === 429) {
        say(['Too many lookups from this address; try again in a few seconds.']);
      } else {
        say([data && data.error ? `Could not show that: ${data.error}.` : 'Could not load the map.']);
      }
      return;
    }
    draw(data);
  }

  for (const button of subjects) {
    button.addEventListener('click', () => {
      state.subject = button.dataset.subject;
      showSubject();
      load();
    });
  }
  for (const button of presets) {
    button.addEventListener('click', () => {
      state.days = Number(button.dataset.days);
      showPreset();
      load();
    });
  }
  for (const name of ['start', 'end']) {
    form.elements[name].addEventListener('input', () => {
      state.days = null;
      showPreset();
    });
  }
  form.elements.q.addEventListener('input', () => {
    state.exact = false;
  });
  form.elements.identity.addEventListener('change', load);
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    load();
  });

  readLink();
  showSubject();
  showPreset();
  map = startMap();
  load();
})();
