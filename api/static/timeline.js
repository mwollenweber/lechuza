// Live timeline: re-fetch this page every few seconds and patch the cards in
// place, so new plates and faces appear without a reload. A card someone is
// working on (focused, typed into, a choice made, reads expanded) is left
// as it is until they finish.
//
// A card's buttons (Police, Not police, Correct, Hide, Delete, ...) are sent
// from here too, and only that card is redrawn: a form that loads the page
// again puts the reader back at the top, which makes labeling a long run of
// sightings a matter of scrolling back down after each one. Without this
// script the forms post and reload as plain forms do.
(() => {
  const main = document.querySelector('main');
  const working = (card) =>
    card.contains(document.activeElement) ||
    card.querySelector('details[open]') ||
    [...card.querySelectorAll('input[type=text], select')].some((f) => f.value !== (f.defaultValue ?? ''));
  const flash = (card) =>
    card.animate([{ boxShadow: '0 0 0 2px var(--ok)' }, { boxShadow: '0 0 0 2px transparent' }], 3000);
  // Card forms being posted, and those answered so far. A refresh that was asked
  // for before a post was answered may show the page from before it, and would
  // put back a card just labeled out of the view: it is dropped, and the next
  // one, a few seconds on, shows the page as it is.
  let posting = 0;
  let answered = 0;

  async function refresh() {
    if (document.hidden || posting) return;
    const since = answered;
    let html;
    try {
      const resp = await fetch(location.href, { headers: { Accept: 'text/html' } });
      if (!resp.ok) return;
      html = await resp.text();
    } catch {
      return;
    }
    if (posting || since !== answered) return;
    patch(html);
  }

  // Where the first card in view sits, so the page can be put back under the
  // reader after cards above it come or go. Browsers with scroll anchoring have
  // already done so and the difference is nothing; Safari has none.
  function anchor(changed) {
    // A card just acted on stays where it is; if it leaves the page (labeled in
    // the unlabeled view, deleted), the card after it moves up into its place.
    const acted = changed && document.getElementById(changed);
    if (acted) {
      return { id: changed, after: acted.nextElementSibling, top: acted.getBoundingClientRect().top };
    }
    for (const card of main.querySelectorAll(':scope > section.event')) {
      const top = card.getBoundingClientRect().top;
      if (top + card.offsetHeight > 0) return { id: card.id, after: null, top };
    }
    return null;
  }

  // Redraw the page from ``html``, this page fetched again. ``changed`` is the
  // id of a card just acted on: it is redrawn (or taken away) even though the
  // button that was pressed still has the focus.
  function patch(html, changed = '') {
    const held = anchor(changed);
    const doc = new DOMParser().parseFromString(html, 'text/html');
    const busy = (card) => card.id !== changed && working(card);

    const stats = (root) => [...root.querySelectorAll('header > .stat b, header > .acc b')];
    const fresh = stats(doc);
    stats(document).forEach((b, i) => { if (fresh[i]) b.textContent = fresh[i].textContent; });

    const cards = [...doc.querySelectorAll('main > section.event')];
    const keep = new Set(cards.map((c) => c.id));
    for (const card of main.querySelectorAll(':scope > section.event')) {
      if (!keep.has(card.id) && !busy(card)) card.remove();
    }
    let prev = null;
    for (const card of cards) {
      let cur = document.getElementById(card.id);
      if (!cur) {
        cur = document.importNode(card, true);
        if (prev) prev.after(cur);
        else {
          const first = main.querySelector(':scope > section.event');
          const pages = main.querySelector(':scope > nav.pages');
          if (first) first.before(cur); else if (pages) pages.before(cur); else main.append(cur);
        }
        flash(cur);
      } else if (cur.innerHTML !== card.innerHTML && !busy(cur)) {
        const next = document.importNode(card, true);
        cur.replaceWith(next);
        cur = next;
        if (card.id === changed) flash(cur);
      }
      prev = cur;
    }
    // The link to the older page starts after this page's last card, which moves.
    const pages = main.querySelector(':scope > nav.pages');
    const freshPages = doc.querySelector('main > nav.pages');
    if (pages) pages.remove();
    if (freshPages) main.append(document.importNode(freshPages, true));
    const empty = main.querySelector(':scope > .empty');
    if (empty && cards.length) empty.remove();
    else if (!empty && !cards.length && !main.querySelector(':scope > section.event')) {
      main.append(doc.querySelector('main > .empty') || '');
    }
    const kept = held && (document.getElementById(held.id) || held.after);
    if (kept && kept.isConnected) {
      const moved = kept.getBoundingClientRect().top - held.top;
      if (Math.abs(moved) > 1) window.scrollBy(0, moved);
    }
  }

  // True when the server answered a card's form by sending the reader to the
  // form's ``back``: the address the page gave for itself, which need not be
  // spelled as the address bar is (/timeline is /timeline?show=all).
  const cameBack = (form, resp) => {
    const back = form.elements.namedItem('back');
    return resp.redirected && back && new URL(back.value, location.href).href === resp.url;
  };

  // A card's form: post it here and redraw the card, leaving the page where it
  // is. The server answers a post by redirecting to the form's ``back``, this
  // page, so the answer is the page to redraw from.
  document.addEventListener('submit', async (event) => {
    const form = event.target;
    const card = form.closest && form.closest('main > section.event');
    // lechuza.js, loaded first, has by now asked for any confirmation.
    if (!card || event.defaultPrevented) return;
    const button = event.submitter;
    const method = ((button && button.getAttribute('formmethod')) || form.method || 'get');
    if (method.toLowerCase() !== 'post') return;
    event.preventDefault();
    if (card.getAttribute('aria-busy') === 'true') return;
    const data = new URLSearchParams(new FormData(form));
    if (button && button.name) data.append(button.name, button.value);
    const action = button && button.hasAttribute('formaction') ? button.formAction : form.action;
    // The same post by the browser, which then shows whatever comes back.
    // submit() raises no submit event, so nothing is asked or caught twice.
    const plain = () => {
      if (button && button.name) {
        const pressed = document.createElement('input');
        pressed.type = 'hidden';
        pressed.name = button.name;
        pressed.value = button.value;
        form.append(pressed);
      }
      form.action = action;
      form.submit();
    };
    card.setAttribute('aria-busy', 'true');
    card.style.opacity = '0.6';
    posting += 1;
    let resp = null;
    let html = null;
    try {
      resp = await fetch(action, { method: 'POST', body: data, headers: { Accept: 'text/html' } });
      if (resp.ok && cameBack(form, resp)) html = await resp.text();
    } catch {
      // No answer, or one cut short: the browser's own post below says which.
      // A body cut short after a good answer reloads the page it came back to.
    } finally {
      posting -= 1;
      answered += 1;
    }
    card.removeAttribute('aria-busy');
    card.style.opacity = '';
    if (!resp || !resp.ok) {
      plain();  // not done, or not known to be: let the browser post it and show why
    } else if (html === null) {
      location.assign(resp.url);  // done, and the server sent the reader elsewhere
    } else {
      patch(html, card.id);
    }
  });

  setInterval(refresh, 5000);
  document.addEventListener('visibilitychange', refresh);
})();
