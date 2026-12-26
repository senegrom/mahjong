import test from 'node:test';
import assert from 'node:assert/strict';
import { render } from 'svelte/server';
import { componentLoader } from './fixtures/load-component.js';

// Render the production settings and its actual offline readiness text.
// App owns the engine/browser lifecycle outside this presentation boundary.
const Status = await componentLoader()('app/OfflineStatus.svelte');
const cached = { coreReady: true, aiReady: true, hasModel: true, phase: 'ready', progress: 0 };
const show = (change = {}) => render(Status, { props: { offline: { ...cached, ...change }, downloadAi: () => {} } }).body;

test('an interrupted trained download shows a retry while the game itself stays ready', () => {
  const html = show({ aiReady: false, phase: 'incomplete', warning: 'Trained download interrupted' });
  assert.match(html, /Offline: game ready/);
  assert.doesNotMatch(html, /Offline: game \+ AI ready/);
  assert.match(html, /Trained download interrupted/);
  assert.match(html, /<button[^>]*data-download-ai[^>]*>Retry trained AI download/);
  assert.doesNotMatch(html, /<button[^>]*data-download-ai[^>]*disabled/);
});

test('a network that failed during a first install can be retried before the game is saved, and not where nothing can be', () => {
  // The install still runs: the game is not saved yet, and the start has not
  // said whether saving works (supported null).
  const first = show({ coreReady: false, aiReady: false, supported: null, installing: true, phase: 'incomplete', warning: 'AI download incomplete' });
  assert.match(first, /<button[^>]*data-download-ai[^>]*>Retry trained AI download/);
  assert.doesNotMatch(first, /<button[^>]*data-download-ai[^>]*disabled/);
  assert.match(show({ coreReady: false, aiReady: false, supported: false, phase: 'unavailable' }),
    /<button[^>]*data-download-ai[^>]*disabled/);
  // While it runs the button only says that it cannot be pressed: disabled, it dropped the keyboard's focus to the page.
  const running = show({ aiReady: false, supported: true, phase: 'ai', progress: 3 });
  assert.match(running, /<button[^>]*data-download-ai[^>]* aria-disabled="true"/);
  assert.doesNotMatch(running, /<button[^>]*data-download-ai[^>]* disabled/);
});

test('trained readiness updates during the download and after it completes', () => {
  assert.match(show({ aiReady: false, phase: 'ai', progress: 40 }), /Downloading AI… 40%/);
  assert.match(show({ aiReady: false }), /Download trained AI for offline play/);
  const html = show();
  assert.match(html, /Offline: game \+ AI ready/);
  assert.doesNotMatch(html, /data-download-ai/);
});

test('until the worker reports its build, no trained download is offered but the retry of one that failed', () => {
  const html = show({ aiReady: false, hasModel: false });
  assert.match(html, /Offline: game ready/);
  assert.doesNotMatch(html, /data-download-ai/);
  assert.match(show({ aiReady: false, hasModel: false, phase: 'incomplete', warning: 'AI download incomplete' }), /<button[^>]*data-download-ai[^>]*>Retry trained AI download/);
});

test('the section says that Safari removes what is saved after seven days without a visit, matches too', () => {
  assert.match(show(), /Safari removes everything saved here, matches too, after seven days without a visit, but not from the Home Screen app\./);
});
