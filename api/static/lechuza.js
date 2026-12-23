// Page behaviour that used to live in inline handlers. The Content-Security-Policy
// allows scripts from this site only, so templates mark elements with data-*
// attributes and this file, loaded on every page, wires them up.
(() => {
  // Confirm before a destructive submit. The message comes from data-confirm on
  // the button that submitted the form, else on the form itself. A form with
  // data-min-picks first checks that enough of its inputs (form="<id>") are
  // ticked; {n} in its data-confirm becomes the count.
  document.addEventListener('submit', (event) => {
    const form = event.target;
    const button = event.submitter;
    const min = Number(form.dataset.minPicks || 0);
    let n = 0;
    if (min) {
      n = document.querySelectorAll(`input[form="${form.id}"]:checked`).length;
      if (n < min) {
        alert(form.dataset.minMessage);
        event.preventDefault();
        return;
      }
    }
    const message = (button && button.dataset.confirm) || form.dataset.confirm;
    if (message && !confirm(message.replace('{n}', String(n)))) event.preventDefault();
  });

  // A form marked data-once is sent once. A browser may send a double-click twice
  // and show only the second answer; for a new worker the first holds its only key.
  document.addEventListener('submit', (event) => {
    const form = event.target;
    if (event.defaultPrevented || !('once' in form.dataset)) return;
    if (form.dataset.once === 'sent') {
      event.preventDefault();
      return;
    }
    form.dataset.once = 'sent';
  });
  // Coming back to the page with the browser's Back button may show it as it was left.
  window.addEventListener('pageshow', () => {
    for (const form of document.querySelectorAll('form[data-once]')) form.dataset.once = '';
  });

  // Enter in an input marked data-enter-clicks presses the button after it
  // instead of the form's first submit button.
  document.addEventListener('keydown', (event) => {
    const input = event.target;
    if (event.key !== 'Enter' || !input.matches || !input.matches('[data-enter-clicks]')) return;
    event.preventDefault();
    input.nextElementSibling.click();
  });

  // Event page: a small picture marked data-shows="<id>" puts itself in the large
  // one instead of opening. Without this script the link opens the picture.
  document.addEventListener('click', (event) => {
    const link = event.target.closest && event.target.closest('a[data-shows]');
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.button) return;
    const large = document.getElementById(link.dataset.shows);
    if (!large) return;
    event.preventDefault();
    large.src = link.href;
    for (const other of link.parentElement.querySelectorAll('a[data-shows]')) {
      other.classList.toggle('on', other === link);
    }
  });

  // Camera forms: show only the chosen adapter's connection fields.
  const select = document.querySelector('[data-adapter-select]');
  if (select) {
    const show = () => {
      for (const el of select.form.querySelectorAll('[data-adapters]')) {
        const on = el.dataset.adapters.split(' ').includes(select.value);
        el.hidden = !on;
        // A hidden group must not submit a second device_id or other stray values.
        for (const input of el.querySelectorAll('input, select')) input.disabled = !on;
      }
    };
    select.addEventListener('change', show);
    show();

    // A public stream watches passers-by, so face recognition starts off for
    // the adapters a checkbox names, as the edge does for a config-file camera.
    // Only an adapter change moves it, and only until the operator sets it:
    // a form shown again after an error keeps what was submitted.
    const face = select.form.querySelector('[data-face-off-for]');
    if (face) {
      const offFor = face.dataset.faceOffFor.split(' ');
      let touched = false;
      face.addEventListener('change', () => { touched = true; });
      select.addEventListener('change', () => {
        if (!touched) face.checked = !offFor.includes(select.value);
      });
    }
  }
})();
