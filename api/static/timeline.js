// Live timeline: re-fetch this page every few seconds and patch the cards in
// place, so new plates and faces appear without a reload. A card someone is
// working on (focused, typed into, a choice made, reads expanded) is left
// as it is until they finish.
(() => {
  const main = document.querySelector('main');
  const busy = (card) =>
    card.contains(document.activeElement) ||
    card.querySelector('details[open]') ||
    [...card.querySelectorAll('input[type=text], select')].some((f) => f.value !== (f.defaultValue ?? ''));
  const flash = (card) =>
    card.animate([{ boxShadow: '0 0 0 2px var(--ok)' }, { boxShadow: '0 0 0 2px transparent' }], 3000);

  async function refresh() {
    if (document.hidden) return;
    let html;
    try {
      const resp = await fetch(location.href, { headers: { Accept: 'text/html' } });
      if (!resp.ok) return;
      html = await resp.text();
    } catch {
      return;
    }
    const doc = new DOMParser().parseFromString(html, 'text/html');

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
  }

  setInterval(refresh, 5000);
  document.addEventListener('visibilitychange', refresh);
})();
