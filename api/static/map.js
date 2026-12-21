// The map page (templates/map.html): where a plate, a person or the police
// were seen over a chosen period. Vanilla JS over MapLibre GL, no build step,
// as on the Retina camera map. The server decides what matched
// (api/mapview.py); this draws one pin for each camera, sized by how many
// sightings it logged, and lists the newest of them in the pin's popup.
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

  // What is asked for. `days` is a preset; null once From or To was typed.
  const state = { subject: 'plate', days: Number(tag.dataset.days) || 7, exact: false };
  let map = null;
  let pins = [];
  let shown = []; // where the pins being framed are, as [lon, lat]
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
    if (Object.hasOwn(NOUNS, link.get('subject') || '')) state.subject = link.get('subject');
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

  function mapNotice(text) {
    document.getElementById('map').append(el('div', text, { class: 'map-notice' }));
  }

  // Bring every camera that saw the subject into view (every camera, when none did).
  function frame() {
    if (!map || !shown.length) return;
    if (shown.length === 1) {
      map.easeTo({ center: shown[0], zoom: 15, duration: 400 });
      return;
    }
    const bounds = new window.maplibregl.LngLatBounds();
    for (const point of shown) bounds.extend(point);
    map.fitBounds(bounds, { padding: 80, maxZoom: 16, duration: 400 });
  }

  function startMap(center) {
    if (!window.maplibregl || !hasWebGL2()) {
      mapNotice("This browser can't draw the map (it needs WebGL). The cameras are listed beside it.");
      return null;
    }
    const made = new window.maplibregl.Map({
      container: 'map',
      style: tag.dataset.style,
      center,
      zoom: 14,
      attributionControl: { compact: true },
    });
    made.addControl(new window.maplibregl.NavigationControl({ visualizePitch: false }), 'top-right');
    let noticed = false;
    made.on('error', (event) => {
      // One notice when the basemap cannot be fetched, not one for every tile.
      const message = (event && event.error && event.error.message) || '';
      if (noticed || !/style|tile|fetch|load/i.test(message)) return;
      noticed = true;
      note.textContent = "The basemap didn't load; the pins are still where the cameras are.";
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

  function popup(place, data) {
    const box = el('div', null, { class: 'seen' });
    const title = el('h3');
    title.append(el('a', place.name, { href: `/camera/${encodeURIComponent(place.camera)}` }));
    box.append(title);
    if (place.location || place.deleted) {
      box.append(el('p', [place.location, place.deleted ? 'camera deleted' : ''].filter(Boolean).join(' · ')));
    }
    const counts = el('p');
    counts.append(el('b', plural(place.count, NOUNS[data.subject])));
    if (place.count) {
      counts.append(place.count === 1 ? `, ${place.last_seen}` : `, ${place.first_seen} to ${place.last_seen}`);
    } else {
      counts.append(' in this period');
    }
    box.append(counts);
    if (place.sightings.length) {
      const list = el('ol');
      for (const seen of place.sightings) {
        const row = el('li');
        row.append(el('a', seen.label, { href: `/event/${encodeURIComponent(seen.id)}` }), el('span', seen.at));
        list.append(row);
      }
      box.append(list);
      if (place.count > place.sightings.length) {
        box.append(el('p', `The newest ${place.sightings.length} of ${place.count.toLocaleString()}.`));
      }
    }
    return box;
  }

  function pin(place, subject) {
    const size = place.count ? Math.round(24 + Math.min(32, 5 * Math.sqrt(place.count))) : 14;
    const node = el('div', null, { class: place.count ? `pin ${subject}` : 'pin unseen' });
    node.style.width = `${size}px`;
    node.style.height = `${size}px`;
    if (place.count) {
      node.textContent = place.count < 1000 ? String(place.count) : `${(place.count / 1000).toFixed(1)}k`;
    }
    node.title = `${place.name}: ${plural(place.count, NOUNS[subject])}`;
    return node;
  }

  function draw(data) {
    for (const old of pins) old.remove();
    pins = [];
    places.replaceChildren();
    const features = [...data.features].sort((a, b) => b.properties.count - a.properties.count);
    const seenAt = features.filter((f) => f.properties.count);
    const framed = seenAt.length ? seenAt : features;
    if (!map && features.length) map = startMap(framed[0].geometry.coordinates);

    for (const feature of features) {
      const place = feature.properties;
      let marker = null;
      if (map) {
        marker = new window.maplibregl.Marker({ element: pin(place, data.subject) })
          .setLngLat(feature.geometry.coordinates)
          .setPopup(new window.maplibregl.Popup({ maxWidth: '340px', offset: 14 }).setDOMContent(popup(place, data)))
          .addTo(map);
        pins.push(marker);
      }
      const row = el('li');
      const button = el('button', null, { type: 'button' });
      button.append(el('span', place.name), el('span', place.count ? place.count.toLocaleString() : 'not seen', place.count ? {} : { class: 'none' }));
      button.addEventListener('click', () => {
        if (!map) return;
        map.easeTo({ center: feature.geometry.coordinates, zoom: Math.max(map.getZoom(), 15) });
        for (const other of pins) if (other !== marker && other.getPopup().isOpen()) other.togglePopup();
        if (!marker.getPopup().isOpen()) marker.togglePopup();
      });
      row.append(button);
      places.append(row);
    }

    shown = framed.map((feature) => feature.geometry.coordinates);
    frame();

    total.textContent = `${plural(data.total, NOUNS[data.subject])} at ${plural(seenAt.length + data.unplaced.length, 'camera')}`;
    const notes = [];
    if (!data.total) notes.push('Nothing matched in this period.');
    if (!features.length) notes.push('No camera has coordinates yet; set them on a camera\'s configuration page.');
    if (data.unplaced.length) {
      const names = data.unplaced.map((u) => `${u.name} (${u.count.toLocaleString()})`).join(', ');
      notes.push(`Not on the map, since these cameras have no coordinates: ${names}.`);
    }
    note.textContent = notes.join(' ');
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
    try {
      response = await fetch(`/map/sightings?${params}`, { headers: { Accept: 'application/json' } });
    } catch {
      if (mine === asked) note.textContent = 'The server could not be reached; try again.';
      return;
    }
    if (mine !== asked) return; // a newer request has been made since
    if (response.redirected || !(response.headers.get('content-type') || '').includes('json')) {
      location.reload(); // signed out meanwhile: the page itself sends to the sign-in page
      return;
    }
    const data = await response.json();
    if (!response.ok) {
      total.textContent = '';
      note.textContent = data.error ? `Could not show that: ${data.error}.` : 'Could not load the map.';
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
  load();
})();
