// The license banner (base.html). A page shows only the banner until its
// reader has ticked both boxes and agreed; the stylesheet hides everything
// else while <html> lacks the class "agreed". The agreement is kept in this
// browser's localStorage under the license's version, so it is asked once
// per browser and again when the license changes. Nothing is sent to the
// server: the proxy drops visitors' cookies and refuses their posts.
//
// Loaded in <head> without defer, so a reader who has agreed never sees the
// banner flash before the page.
(() => {
  const KEY = 'lechuza-license';
  const root = document.documentElement;
  const tag = document.currentScript;
  const version = tag && tag.dataset.licenseVersion;
  if (!version) return;

  let stored = null;
  try {
    stored = localStorage.getItem(KEY);
  } catch {
    // Storage is blocked: the banner is shown on every page.
  }
  if (stored === version) root.classList.add('agreed');

  document.addEventListener('submit', (event) => {
    const form = event.target;
    if (!form || !form.matches || !form.matches('[data-license-gate]')) return;
    event.preventDefault();
    // The boxes are also marked required, which stops the browser submitting
    // without them; this holds if that check is switched off.
    const boxes = Array.from(form.querySelectorAll('input[type=checkbox]'));
    if (!boxes.length || !boxes.every((box) => box.checked)) return;
    try {
      localStorage.setItem(KEY, version);
    } catch {
      // Not kept: the reader agrees again on the next page.
    }
    root.classList.add('agreed');
    // The button that had focus is now hidden; put focus on the page's
    // content, so a keyboard or screen reader carries on from there.
    const main = document.querySelector('main');
    if (main) {
      main.setAttribute('tabindex', '-1');
      main.focus();
    }
  });
})();
