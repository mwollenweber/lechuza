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

  // Enter in an input marked data-enter-clicks presses the button after it
  // instead of the form's first submit button.
  document.addEventListener('keydown', (event) => {
    const input = event.target;
    if (event.key !== 'Enter' || !input.matches || !input.matches('[data-enter-clicks]')) return;
    event.preventDefault();
    input.nextElementSibling.click();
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
  }
})();
