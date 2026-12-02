// Playwright configuration. JavaScript, not TypeScript, and no build step: the e2e layer tests
// a served page, so a transpiler would be one more thing between the test and the browser.
const { defineConfig, devices } = require('@playwright/test');

module.exports = defineConfig({
  testDir: __dirname,
  timeout: 30000,
  expect: { timeout: 10000 },
  fullyParallel: false,          // one app, one process: parallel workers would fight over it
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
  use: {
    baseURL: process.env.BASE_URL || 'http://127.0.0.1:8765',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
});
