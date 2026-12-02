/**
 * End-to-end: the page actually works in a real browser.
 *
 * What this proves that no Python test can: the 3.3k-line index.html parses, its script runs
 * without an uncaught error, it reaches the backend, and what it shows matches what the API
 * reports. It does NOT run onnxruntime-web or download the 40 MB models -- that is the page's
 * own inference path, it needs weights that are not in the repo, and it belongs to a manual
 * check rather than to CI.
 *
 * The app is expected to be already running (CI starts uvicorn on PORT; locally: `uvicorn
 * app:app --port 8765`). The page is served by the same process, so BASE covers both.
 */
const { test, expect } = require('@playwright/test');

const BASE = process.env.BASE_URL || 'http://127.0.0.1:8765';

/**
 * Uncaught page errors, collected for assertions.
 *
 * Console errors are filtered by a small allowlist: a page that cannot find its model weights is
 * the normal state of a checkout without models/ (they are git-ignored), and the page reports that
 * itself in the UI. What must never appear is a syntax error, a TypeError, an undefined function.
 */
function watchErrors(page) {
  const errors = [];
  page.on('pageerror', (e) => errors.push(`pageerror: ${e}`));
  page.on('console', (m) => {
    if (m.type() !== 'error') return;
    const t = m.text();
    if (/Failed to load resource|net::ERR|404|Failed to fetch/i.test(t)) return; // assets not in a model-less checkout
    errors.push(`console: ${t}`);
  });
  return errors;
}

/** Point the page at the process serving it, then reload so the probe runs against it. */
async function connect(page) {
  await page.goto(BASE, { waitUntil: 'load' });
  await page.evaluate((base) => localStorage.setItem('yuzc.backend', base), BASE);
  await page.reload({ waitUntil: 'load' });
}

test.describe('the page and its backend', () => {
  test('loads, runs its script, and connects to the backend', async ({ page }) => {
    const errors = watchErrors(page);
    const health = await page.request.get(`${BASE}/v1/health`);
    expect(health.ok()).toBeTruthy();

    await connect(page);

    // The probe sets the status line from the /v1/health answer. Waiting for that text is the
    // honest signal: it means fetch() ran, the response parsed, and the DOM was updated.
    await expect(page.locator('#beState')).toContainText(/bağlı|hazır/i, { timeout: 15000 });

    // the document is the product's page, not an error body
    await expect(page).toHaveTitle(/yüz|yuz|face/i);
    await expect(page.locator('body')).toContainText('uniface');

    expect(errors, `page errors: ${errors.join(' | ')}`).toEqual([]);
  });

  test('shows the camera names the API reports', async ({ page }) => {
    const errors = watchErrors(page);
    const res = await page.request.get(`${BASE}/v1/sources`);
    expect(res.ok()).toBeTruthy();
    const { sources } = await res.json();

    await connect(page);

    // The page polls /v1/sources on its own timer. With no camera configured the list is empty
    // and the page says so -- asserting a name would fail on a clean box, so assert the honest
    // pair: either the names appear, or the UI states there are none.
    await expect
      .poll(async () => {
        const body = await page.locator('body').innerText();
        if (!sources.length) return /kamera.*(yok|0)|kaynak.*yok/i.test(body) ? 'empty' : '';
        return sources.every((s) => body.includes(s.name)) ? 'listed' : '';
      }, { timeout: 15000 })
      .not.toBe('');

    expect(errors, `page errors: ${errors.join(' | ')}`).toEqual([]);
  });

  test('a dead backend is reported, not hidden', async ({ page }) => {
    const errors = watchErrors(page);

    // The page prefers its own origin when the service serves it (boot(): `served` -> BE.url =
    // location.origin), which is right: same-origin needs no configuration and cannot point at a
    // stale address. So a stale localStorage value cannot be used to simulate a dead backend
    // here -- the page ignores it by design. Instead, drive the documented "Bağlan" button,
    // which is what an operator does, and check the same code path reports the failure.
    await page.goto(BASE, { waitUntil: 'load' });
    await expect(page.locator('#beState')).toContainText(/bağlı/i, { timeout: 15000 });

    await page.fill('#beUrl', 'http://127.0.0.1:9');   // nothing listens here
    await page.click('#beProbe');

    // Silence would look like a working page with an empty camera list; the UI must say it.
    await expect(page.locator('#beState')).toContainText(/bağlı değil/i, { timeout: 15000 });
    expect(errors, `page errors: ${errors.join(' | ')}`).toEqual([]);
  });

  test('the API-only mode still serves the page', async ({ page }) => {
    // /v1 and / are the same origin on purpose (no CORS, no mixed content). If the mount ever
    // moves, this fails loudly instead of the page 404ing in production.
    const r = await page.request.get(`${BASE}/`);
    expect(r.status()).toBe(200);
    expect(r.headers()['content-type'] || '').toContain('text/html');
    const body = await r.text();
    expect(body.length).toBeGreaterThan(20000);
    expect(body).toContain('/ort/ort.min.js');
  });
});
