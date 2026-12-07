// Google Analytics 4, on visitors' pages when LECHUZA_GA_ID is set (base.html).
// The Content-Security-Policy allows no inline scripts, so Google's usual
// inline snippet lives here and reads its settings from the data- attributes.
(() => {
  const tag = document.currentScript;
  const id = tag && tag.dataset.gaId;
  if (!id) return;
  window.dataLayer = window.dataLayer || [];
  // gtag.js reads the arguments object itself, not an array.
  // eslint-disable-next-line prefer-rest-params
  window.gtag = function gtag() { window.dataLayer.push(arguments); };
  window.gtag('js', new Date());
  // The server decides what this page is reported as (api/analytics.py): a
  // page about one plate, person, tag or sighting goes under a fixed path
  // and title, so neither the URL nor the title Google gets names it.
  const view = {
    page_location: location.origin + (tag.dataset.gaPath || '/'),
    page_title: tag.dataset.gaTitle || 'lechuza',
    // No advertising features or ads personalization, whatever the property says.
    allow_google_signals: false,
    allow_ad_personalization_signals: false,
  };
  // Google sends document.referrer by default. Within this site that is the
  // previous page's full URL, which can name a plate, a person or a search,
  // so only the site's origin is sent for it.
  let from = null;
  try {
    from = new URL(document.referrer);
  } catch {
    // No referrer, or one that is not a URL: leave Google's default.
  }
  if (from && from.origin === location.origin) view.page_referrer = `${location.origin}/`;
  window.gtag('config', id, view);
})();
