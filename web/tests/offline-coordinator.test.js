import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setImmediate } from 'node:timers/promises';
import vm from 'node:vm';
import { MessageChannel } from 'node:worker_threads';
import v8 from 'node:v8';
import { parse } from 'svelte/compiler';
import { render } from 'svelte/server';
import { componentLoader } from './fixtures/load-component.js';
import { loadModule } from './fixtures/load-module.js';
import { text, unmarked } from './fixtures/markup-text.js';
import { bytesBeside, heldBytes, storageError } from '../src/lib/network-cache.js';
import { CANNOT_RUN } from '../src/lib/trained-support.js';

// The offline panel itself, and the game's bar over it, to read what a state
// says to the player.
const load = componentLoader();
const Status = await load('app/OfflineStatus.svelte'), Settings = await load('app/AppSettings.svelte');
const panel = offline => render(Status, { props: { offline, downloadAi: () => {} } }).body;
const bar = (offline, props = {}) => /<header[^]*?<\/header>/.exec(unmarked(render(Settings, { props: { offline, mode: 'play', tileFace: 'classic', difficulty: 'club',
  opponents: ['club', 'club', 'club'], ready: true, saveConflict: '', trainedAvailable: false, ...props } }).body))[0];

const NETWORK = { url: 'https://model.invalid/g1', version: '0.1.1', sha256: '1'.repeat(64), bytes: 116 };
const NEXT = { url: 'https://model.invalid/g2', version: '0.1.2', sha256: '2'.repeat(64), bytes: 117 };

/** A service worker speaking the real message contract: it saves the game and
 * the runtime, reports whether the network is stored, and never fetches it.
 * It answers about `network`, whatever version a page names; which network a
 * version names is the real worker's business (offline.test.js). Asked to
 * take over, it answers `info.takes`, and nothing where that is not given, as
 * a worker of a build from before it could be asked. */
function fakeWorker({ calls, asked, network, stored, info, faults, label = '' }) {
  return {
    scriptURL: 'https://test.invalid/mahjong/sw.js',
    postMessage({ type, version, packing }, [port]) {
      // Every page of this build says it can save a packed network, so that
      // a worker names one to it (service-worker.js status).
      assert.deepEqual([...packing], ['half']);
      calls.push(label + type);
      asked.push([label + type, version]);
      if (type === 'MAHJONG_TAKE_OVER' && info.takes === undefined) return;
      queueMicrotask(() => {
        const reply = () => ({ ...info, aiReady: info.runtime && stored.has(network.url), network });
        if (type === 'MAHJONG_TAKE_OVER') port.postMessage({ value: info.takes });
        else if (type === 'MAHJONG_PREPARE_CORE' && faults.core) port.postMessage(faults.core === true ? { error: 'Connection lost' } : faults.core);
        else if (type === 'MAHJONG_PREPARE_AI' && faults.ai) port.postMessage({ error: 'AI interrupted', storage: faults.storage });
        else {
          if (type === 'MAHJONG_PREPARE_CORE') info.coreReady = true;
          if (type === 'MAHJONG_PREPARE_AI') { info.runtime = true; info.aiRequested = true; }
          port.postMessage({ value: reply() });
        }
        port.close();
      });
    },
  };
}

// Exercise the real coordinator against the service-worker message contract.
// No browser globals or state are shared between tests. `network` is the one
// the page plays, and `pick` the version its player picked, if any.
function coordinator({ coreReady = false, aiReady = false, aiRequested = false, failCore = false, failAi = false,
  registered = true, held = true, storageFailure = false, online = true, waiting = null, installs = false,
  updating = null, controlled = true, impatient = false, network = NETWORK, pick, runs = true } = {}) {
  const calls = [], asked = [], saves = [], stored = new Set(held || aiReady ? [network.url] : []);
  const info = { coreReady, runtime: aiReady, aiRequested, hasModel: true };
  // transfer, when set, is the network's transfer itself: it may fail or be
  // held open while the test looks at what runs beside it.
  const faults = { core: failCore, ai: failAi, storage: storageFailure, registration: false, network: null, transfer: null, turn: null };
  let latest, registrations = 0;
  const active = fakeWorker({ calls, asked, network, stored, info, faults });
  // With installs, the first registration's worker is still installing: it
  // activates (or fails) only when the test finishes the install. One that
  // fails leaves no registration behind, as in a browser, and registering
  // again starts another install. With updating, the page loads under its
  // active worker while an update the browser found by itself is installing.
  const changes = new Set();
  const installer = () => ({ state: 'installing', addEventListener: (_, listener) => changes.add(listener),
    removeEventListener: (_, listener) => changes.delete(listener) });
  const nextWorker = info => Object.assign(new EventTarget(), { state: 'installed' }, fakeWorker({ calls, asked, network: info.network ?? NEXT, stored, faults: {},
    info: { coreReady: true, runtime: false, hasModel: true, ...info }, label: 'next:' }));
  // How often the site was asked for a new version, on the page's own clock.
  let looks = 0, now = 0;
  const registration = { scope: 'https://test.invalid/mahjong/', active: installs ? null : active,
    installing: installs || updating ? installer() : null,
    addEventListener() {}, async update() { looks++; if (faults.update) throw faults.update; }, waiting: waiting && nextWorker(waiting) };
  function finishInstall(state = 'activated') {
    registration.installing.state = state;
    registration.installing = null;
    if (state === 'activated') registration.active = active; else registered = false;
    for (const listener of [...changes]) listener();
  }
  /** The update has installed, and waits for this version's windows to close. */
  function finishUpdate() {
    registration.installing.state = 'installed';
    registration.installing = null;
    registration.waiting = nextWorker(updating);
    for (const listener of [...changes]) listener();
  }
  /** The waiting worker takes over, as far as `state`. */
  const takeOver = (next, state) => {
    if (state === 'activating') registration.waiting = null;
    next.state = state;
    next.dispatchEvent(new Event('statechange'));
  };
  // Without control, the page is a first visit's before its worker claims it,
  // or one a hard reload loaded past the worker.
  const serviceWorker = Object.assign(new EventTarget(), {
    controller: controlled ? active : null,
    async getRegistration() { return registered ? registration : undefined; },
    async register() {
      registrations++;
      if (faults.registration) throw faults.registration;
      registered = true;
      if (installs && !registration.active) registration.installing ??= installer();
      return registration;
    },
  });
  /** The player deletes the site's data under the open page: nothing is
   * saved, no worker is registered, and the one the page holds is redundant.
   * Registering again gives another. */
  function deleteData() {
    registration.active.state = 'redundant';
    registered = false;
    stored.clear();
    Object.assign(info, { coreReady: false, runtime: false, aiRequested: false });
    registration.active = serviceWorker.controller = fakeWorker({ calls, asked, network, stored, info, faults, label: 'again:' });
  }
  /** The worker's clients.claim(): it takes control of the page. */
  function claim() {
    serviceWorker.controller = active;
    serviceWorker.dispatchEvent(new Event('controllerchange'));
  }
  const navigator = { onLine: online, storage: {}, serviceWorker };
  // Impatient, the first of the page's two-minute waits for an install and
  // its 15-second waits, for control and for a waiting update's answer, ends
  // at once, as on a link too slow for either. Only the first: a later one
  // would end by itself wherever the machine pauses for a moment, whatever
  // the test has seen by then. The wait before a failed install is tried
  // again is never left to the clock, nor the half hour an update's offer
  // waits for its save: the test ends them (retries, offers), and reads how
  // long each would have been. `waited` holds every wait that began.
  const retries = [], offers = [], waited = [], reconnects = [];
  let waits = 0;
  const wait = (fn, ms) => {
    waited.push(ms);
    if ([120000, 15000, 180000].includes(ms)) {
      const short = impatient && ms !== 180000;
      if (short) impatient = false;
      return setTimeout(fn, short ? 20 : ms);
    }
    (ms === 1800000 ? offers : retries).push({ id: `held ${++waits}`, fn, ms });
    return `held ${waits}`;
  };
  const clear = id => {
    for (const held of [retries, offers]) {
      const at = held.findIndex(entry => entry.id === id);
      if (at >= 0) { held.splice(at, 1); return; }
    }
    clearTimeout(id);
  };
  /** The installing worker tells its pages why its install failed, before it goes. */
  function installFailed(error, storage, scriptURL = active.scriptURL) {
    serviceWorker.dispatchEvent(Object.assign(new Event('message'),
      { data: { type: 'MAHJONG_INSTALL_FAILED', error, storage }, source: { scriptURL } }));
  }
  // offline.js's imports, network-store.js and the page's choice of network
  // in trained-network.js, are stood in for here.
  const api = loadModule('offline.js', { document: { baseURI: 'https://test.invalid/mahjong/' }, navigator,
    URL, MessageChannel, setTimeout: wait, clearTimeout: clear, Date: { now: () => now }, caches: {}, isSecureContext: true,
    // Its clocks that stop while the page is away (awake.js) are the same waits here.
    deadline: (ms, fn) => wait(fn, ms), awakeFor: (ms, fn) => wait(fn, ms), clearInterval: clear,
    addEventListener: (type, listener) => { if (type === 'online') reconnects.push(listener); },
    networkUrl: entry => entry.url, playedNetwork: () => network, pickedVersion: () => pick, bytesBeside: async given => faults.beside ?? bytesBeside(given), heldBytes, storageError,
    RUNS_TRAINED: runs, CANNOT_RUN,
    // The page's own record of a saved network: a header check, never a read.
    networkIsStored: async (url = network.url) => stored.has(url),
    // The page's download: verified, then stored durably, or it throws.
    // With faults.turn, another window is at the network first: the save
    // hears that it waits, and waits until the test lets it go.
    networkBytes: async ({ url = network.url, expect, requireStored, onProgress, onWaiting, mayKeep } = {}) => {
      saves.push({ url, expect: expect && { ...expect }, requireStored });
      if (faults.turn) { onWaiting?.(); await faults.turn; }
      if (faults.network) throw faults.network;
      await faults.transfer?.(url, mayKeep);
      onProgress?.({ bytes: 1, total: 2 });
      stored.add(url);
      return new Uint8Array(1);
    } }, ['startOffline', 'refreshOffline', 'prepareOfflineAi', 'prepareNetwork', 'networkReleased', 'watchOffline', 'takeUpdate'], { 'import.meta.env.DEV': 'false' });
  api.watchOffline(value => latest = value);
  /** The connection is back, as the browser tells the page. */
  const reconnect = () => { navigator.onLine = true; for (const listener of reconnects) listener(); };
  return { api, calls, asked, info, faults, stored, saves, navigator, retries, offers, waited, reconnect, state: () => latest,
    looks: () => looks, pass: ms => { now += ms; },
    registrations: () => registrations, finishInstall, finishUpdate, installFailed, claim, deleteData, waiting: () => registration.waiting, takeOver };
}
const settle = async () => { for (let i = 0; i < 20; i++) await setImmediate(); };
/** Runs the garbage collector now (network-transfer.test.js). */
const collect = (() => { v8.setFlagsFromString('--expose-gc'); return vm.runInNewContext('gc'); })();
/** How a browser fails a registration whose sw.js it could not fetch, and
 * one the player's settings do not allow. */
const UNFETCHED = new TypeError('Failed to register a ServiceWorker: An unknown error occurred when fetching the script.');
const REFUSED = new DOMException('The user denied permission to use Service Worker.', 'SecurityError');
/** Settles until `met()` holds, for work that takes several messages. */
async function until(met, what) {
  for (let turn = 0; turn < 50 && !met(); turn++) await settle();
  assert.ok(met(), what);
}

test('startup automatically fills a missing game/graphics cache without requesting AI', async () => {
  const c = coordinator();
  await Promise.all([c.api.startOffline(), c.api.startOffline()]);
  assert.equal(c.calls.filter(type => type === 'MAHJONG_PREPARE_CORE').length, 1);
  assert.equal(c.calls.includes('MAHJONG_PREPARE_AI'), false);
  assert.equal(c.state().coreReady, true);
  assert.equal(c.state().aiReady, false);
});

test('a complete game cache needs neither a core download nor an AI click', async () => {
  const c = coordinator({ coreReady: true });
  await c.api.startOffline();
  await c.api.refreshOffline();
  assert.ok(c.calls.every(type => type === 'MAHJONG_STATUS'));
  assert.equal(c.state().coreReady, true);
});

test('foreground and reconnect repair missing base assets automatically and never opt into AI', async () => {
  const c = coordinator({ coreReady: true });
  await c.api.startOffline();
  c.info.coreReady = false;
  c.faults.core = true;
  await c.api.refreshOffline();
  assert.equal(c.state().coreReady, false);
  assert.match(c.state().coreWarning, /retry automatically/);
  c.faults.core = false;
  await Promise.all([c.api.refreshOffline(), c.api.refreshOffline()]);
  assert.equal(c.state().coreReady, true);
  assert.equal(c.state().coreWarning, '');
  assert.equal(c.calls.filter(type => type === 'MAHJONG_PREPARE_CORE').length, 2);
  assert.equal(c.calls.includes('MAHJONG_PREPARE_AI'), false);
});

test('an interrupted first registration retries on reconnect without an AI download', async () => {
  const c = coordinator({ registered: false });
  c.faults.registration = UNFETCHED;
  assert.equal(await c.api.startOffline(), null);
  assert.equal(c.state().coreReady, false);
  c.faults.registration = null;
  await c.api.refreshOffline();
  assert.equal(c.registrations(), 2);
  assert.equal(c.state().coreReady, true);
  assert.equal(c.calls.includes('MAHJONG_PREPARE_AI'), false);
});

test('data deleted while the page is open is noticed as the player comes back: nothing is said to be saved, and the game is saved again by itself', async () => {
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  await c.api.prepareOfflineAi();
  assert.match(panel(c.state()), /Offline: game \+ AI ready/);
  assert.equal(c.saves.length, 1);
  c.deleteData();
  const said = [];
  c.api.watchOffline(value => said.push(value));
  said.length = 0;
  await c.api.refreshOffline();
  assert.match(panel(said[0]), /Offline: not ready/, 'at once');
  assert.equal(c.registrations(), 1);
  assert.deepEqual(c.calls.filter(call => call.startsWith('again:') && call !== 'again:MAHJONG_STATUS'), ['again:MAHJONG_PREPARE_CORE']);
  assert.match(panel(c.state()), /Offline: game ready.*Saved on this device/s);
  await settle();
  assert.equal(c.state().network, 'none');
  assert.equal(c.saves.length, 1, 'the network waits until Trained is asked for again: its 59 MB may be what was to go');
  // Not taken for one that went for another window's by what is kept of its own download, cut off since.
  c.faults.beside = 8;
  assert.equal((await c.api.prepareOfflineAi()).aiReady, true);
  assert.equal(c.saves.length, 2);
});

test('a first visit whose connection fails is not told that storage is unavailable: it is not saved yet, and tried again as a failed install is', async () => {
  const c = coordinator({ registered: false, coreReady: true });
  c.faults.registration = UNFETCHED;
  assert.equal(await c.api.startOffline(), null);
  assert.match(panel(c.state()), /The game could not be saved yet\. It will be tried again; stay connected\./);
  assert.doesNotMatch(panel(c.state()), /unavailable here|fetching the script/);
  assert.equal(c.state().supported, true);
  assert.deepEqual(c.retries.map(retry => retry.ms), [5000]);
  c.retries.shift().fn();
  await until(() => c.retries.length === 1, 'failed again');
  assert.deepEqual(c.retries.map(retry => retry.ms), [10000]);
  c.faults.registration = null;
  c.retries.shift().fn();
  await until(() => c.state().coreReady, 'saved');
  assert.match(panel(c.state()), /Offline: game ready.*Saved on this device/s);
  // A browser told to keep nothing for the site is another matter.
  const refused = coordinator({ registered: false });
  refused.faults.registration = REFUSED;
  assert.equal(await refused.api.startOffline(), null);
  assert.match(panel(refused.state()), /Offline storage is unavailable here/);
  assert.deepEqual(refused.retries, []);
});

test('a first visit says the game is installing until its worker activates or fails', async () => {
  // The install reports no progress of its own; the panel can only say that
  // it is running.
  for (const ending of ['activated', 'redundant']) {
    const c = coordinator({ registered: false, coreReady: true, installs: true });
    const started = c.api.startOffline();
    await settle();
    assert.equal(c.state().installing, true, ending);
    assert.equal(c.state().phase, 'checking');
    c.finishInstall(ending);
    const result = await started;
    assert.equal(c.state().installing, false, ending);
    assert.equal(c.state().phase, ending === 'activated' ? 'ready' : 'checking');
    assert.equal(Boolean(result), ending === 'activated');
    // A failed install is not storage this browser lacks: it says what failed.
    if (ending === 'redundant') assert.match(panel(c.state()), /Game download incomplete/);
  }
  // A returning visit's worker is already active: nothing is installing.
  const returning = coordinator({ coreReady: true });
  const seen = [];
  returning.api.watchOffline(value => seen.push(value.installing));
  await returning.api.startOffline();
  assert.ok(seen.length > 1 && seen.every(value => value === false));
});

test('a first install that outlasts the page\'s wait is shown as running, and as ready once its worker takes control', async () => {
  // Below about 0.5 Mbit/s the first install, about 7 MB, outlasts the page's
  // two minutes.
  const c = coordinator({ registered: false, coreReady: true, installs: true, controlled: false, impatient: true });
  const seen = [];
  c.api.watchOffline(value => seen.push(value));
  assert.equal(await c.api.startOffline(), null, 'the page stopped waiting');
  assert.match(panel(c.state()), /Still saving for offline play\. Stay connected until this status says ready\./);
  // It finishes later and takes control. Nothing else looks again: no
  // reconnect, no return to the app, no Trained request.
  c.finishInstall('activated');
  c.claim();
  await settle();
  assert.equal(c.state().supported, true);
  assert.equal(c.state().phase, 'ready');
  assert.equal(c.state().coreReady, true);
  assert.equal(c.state().coreWarning, '');
  assert.match(panel(c.state()), /Offline: game ready/);
  for (const state of seen) assert.doesNotMatch(panel(state), /unavailable here/);
});

test('a first install that fails after the page stopped waiting is said, and tried again by itself', async () => {
  const c = coordinator({ registered: false, coreReady: true, installs: true, controlled: false, impatient: true });
  assert.equal(await c.api.startOffline(), null, 'the page stopped waiting');
  assert.match(panel(c.state()), /Still saving for offline play\. Stay connected until this status says ready\./);
  // A file stalled, or the browser's few minutes ran out. Nothing else looks
  // again: no reconnect, no return to the app, no Trained request.
  c.finishInstall('redundant');
  await settle();
  assert.match(panel(c.state()), /Game download incomplete\. It will be tried again; stay connected\./);
  assert.doesNotMatch(panel(c.state()), /Still saving/);
  assert.deepEqual(c.retries.map(retry => retry.ms), [5000]);
  c.retries.shift().fn();
  await until(() => c.registrations() === 2 && c.state().installing, 'the page registers again');
  assert.doesNotMatch(panel(c.state()), /Game download incomplete/, 'another attempt is under way');
  // This attempt had only the missing files to fetch, and finishes.
  c.finishInstall('activated');
  c.claim();
  await until(() => c.state().coreReady && c.state().phase === 'ready', 'the game is saved');
  assert.match(panel(c.state()), /Offline: game ready/);
  assert.deepEqual(c.retries, []);
});

test('each failed install waits twice as long as the last before the next, up to five minutes, and offline none is tried', async () => {
  const c = coordinator({ registered: false, coreReady: true, installs: true });
  const waited = [];
  void c.api.startOffline();
  for (let attempt = 1; attempt <= 8; attempt++) {
    await until(() => c.state().installing, `attempt ${attempt} is installing`);
    c.finishInstall('redundant');
    await until(() => c.retries.length === 1 && !c.state().installing, `attempt ${attempt} failed`);
    assert.match(panel(c.state()), /Game download incomplete/);
    const retry = c.retries.shift();
    waited.push(retry.ms);
    if (attempt < 8) retry.fn();
    else {
      // Offline, the wait ends without an attempt: a reconnect starts one.
      c.navigator.onLine = false;
      retry.fn();
      await settle();
      assert.equal(c.registrations(), 8);
    }
  }
  assert.deepEqual(waited, [5000, 10000, 20000, 40000, 80000, 160000, 300000, 300000]);
});

const NO_ROOM = 'The game is not saved offline: this device has too little free storage for it.';
test('a first install that storage refused says so, and is neither tried again nor told to reconnect', async () => {
  const why = NO_ROOM;
  // The worker's word and its end reach the page in either order.
  for (const order of ['said first', 'gone first']) {
    const c = coordinator({ registered: false, coreReady: true, installs: true });
    const started = c.api.startOffline();
    await until(() => c.state().installing, 'the install runs');
    if (order === 'said first') c.installFailed(why, true);
    c.finishInstall('redundant');
    assert.equal(await started, null);
    if (order === 'gone first') {
      assert.match(c.state().coreWarning, /It will be tried again/);
      assert.equal(c.retries.length, 1);
      c.installFailed(why, true);
    }
    assert.equal(c.state().coreWarning, why, order);
    assert.match(panel(c.state()), /The game is not saved offline: this device has too little free storage for it\./);
    assert.deepEqual(c.retries, [], `${order}: another attempt would be refused the same`);
  }
  // A failure that is not storage's, or word from another project's worker, changes nothing: it is tried again.
  for (const [error, storage, from] of [['Download stalled: tiles/Chun.svg', false], [why, true, 'https://test.invalid/plateloader/sw.js']]) {
    const c = coordinator({ registered: false, coreReady: true, installs: true });
    const started = c.api.startOffline();
    await until(() => c.state().installing, 'the install runs');
    c.installFailed(error, storage, from);
    c.finishInstall('redundant');
    assert.equal(await started, null);
    assert.equal(c.state().coreWarning, 'Game download incomplete. It will be tried again; stay connected.');
    assert.deepEqual(c.retries.map(retry => retry.ms), [5000]);
  }
});

test('a repair that storage refuses says what was refused, without asking for a reconnect', async () => {
  const c = coordinator({ coreReady: true });
  await c.api.startOffline();
  c.info.coreReady = false;
  c.faults.core = { error: 'The game is not saved offline: this browser would not keep it.', storage: true };
  await c.api.refreshOffline();
  assert.equal(c.state().coreWarning, 'The game is not saved offline: this browser would not keep it.');
  assert.equal(c.state().coreReady, false);
  // A lost connection is still told as one.
  c.faults.core = true;
  await c.api.refreshOffline();
  assert.match(c.state().coreWarning, /Game and tile download incomplete: Connection lost.*when you reconnect or reopen the app/);
});

test('storage that refuses the trained AI leaves online play, and nobody is told to reconnect', async () => {
  // The runtime, by the worker; the network, by the page; no room for the network at all.
  for (const [options, arrange, said] of [
    [{ failAi: true, storageFailure: true }, () => {}, /^AI interrupted Online play is still available\.$/],
    [{ held: false }, c => { c.faults.network = storageError(new DOMException('An attempt was made to break through the security policy of the user agent.', 'SecurityError')); },
      /^The network is not saved offline: this browser would not keep it\. Online play is still available\.$/],
    // Safari's own words have no full stop, and the next sentence ran into them.
    [{ held: false }, c => { c.faults.network = storageError(new DOMException('Quota exceeded', 'QuotaExceededError')); },
      /^The network is not saved offline: this device has too little free storage for it\. Online play is still available\.$/],
    [{ held: false }, c => { c.navigator.storage.estimate = async () => ({ quota: 1000, usage: 1000 }); },
      /^The network is not saved offline: this device has too little free storage for it\. Online play is still available\.$/],
  ]) {
    const c = coordinator({ coreReady: true, ...options });
    arrange(c);
    await c.api.startOffline();
    assert.equal(await c.api.prepareOfflineAi(), null);
    assert.equal(c.state().phase, 'incomplete');
    assert.match(c.state().warning, said);
  }
});

test('an update already installing when the page begins to watch is reported, and saved ahead, once it has installed', async () => {
  // The browser looks for an update as the page loads, before the page has
  // asked its worker anything: no updatefound comes after that.
  const c = coordinator({ coreReady: true, aiReady: true, aiRequested: true, updating: { aiRequested: true } });
  await c.api.startOffline();
  await settle();
  assert.equal(c.state().updateReady, false);
  assert.deepEqual(c.saves, []);
  c.finishUpdate();
  await until(() => c.state().updateReady, 'reported');
  assert.deepEqual(c.calls.filter(call => call.startsWith('next:')), ['next:MAHJONG_STATUS', 'next:MAHJONG_PREPARE_AI']);
  assert.deepEqual(c.saves, [{ url: NEXT.url, expect: NEXT, requireStored: true }]);
  assert.match(bar(c.state()), /A new version is ready\./);
});

test('a new version is offered only once its Trained AI is saved, or could not be, and after half an hour at most', async () => {
  const asked = { coreReady: true, aiReady: true, aiRequested: true, waiting: { aiRequested: true } };
  // Its network is arriving.
  const c = coordinator(asked);
  let arrive;
  c.faults.transfer = () => new Promise(done => { arrive = done; });
  await c.api.startOffline();
  await until(() => arrive, 'the update\'s network is on its way');
  assert.equal(c.state().updateReady, false);
  arrive();
  await until(() => c.state().updateReady, 'saved');
  assert.deepEqual([[...c.stored], c.offers], [[NETWORK.url, NEXT.url], []]);
  // It cannot be had: the update's own page fetches it.
  const failed = coordinator(asked);
  failed.faults.network = new Error('No connection to the network\'s server.');
  await failed.api.startOffline();
  await until(() => failed.state().updateReady, 'offered all the same');
  assert.equal(failed.saves.length, 1);
  // It never ends, as where the browser's storage does not answer.
  const hung = coordinator(asked);
  hung.faults.transfer = () => new Promise(() => {});
  await hung.api.startOffline();
  await until(() => hung.saves.length === 1, 'the save began');
  assert.deepEqual([hung.state().updateReady, hung.offers.map(offer => offer.ms)], [false, [1800000]]);
  hung.offers.shift().fn();
  await until(() => hung.state().updateReady, 'offered after half an hour');
  // A player who never asked for Trained waits for nothing.
  const club = coordinator({ coreReady: true, waiting: {} });
  await club.api.startOffline();
  await until(() => club.state().updateReady, 'offered');
  assert.deepEqual(club.saves, []);
});

test('a page that stays open looks for a new version as the player comes back to it, every ten minutes at most, and at once where it could not before', async () => {
  const MINUTE = 60000;
  const back = async c => { await c.api.refreshOffline(); await settle(); return c.looks(); };
  const c = coordinator({ coreReady: true });
  await c.api.startOffline(); await settle();
  assert.equal(c.looks(), 1, 'as it starts');
  c.pass(10 * MINUTE - 1);
  assert.equal(await back(c), 1);
  c.pass(1);
  assert.equal(await back(c), 2);
  assert.equal(await back(c), 2, 'ten minutes from that look');
  // The new version's own download is cut off, and says so: it is looked for again without a wait.
  c.installFailed('Download failed: assets/index-1.js (no connection)', false);
  assert.equal(await back(c), 3);
  assert.equal(await back(c), 3);
  // One that storage refused would be downloaded at each return only to be refused again: the next load looks for it.
  c.installFailed(NO_ROOM, true);
  for (let hours = 0; hours < 3; hours++) { c.pass(60 * MINUTE); assert.equal(await back(c), 3); }
  // Not so a first install, tried again with room made since: that page has not looked yet.
  const full = coordinator({ registered: false, coreReady: true, installs: true });
  for (const state of ['redundant', 'activated']) {
    const started = full.api.startOffline();
    await until(() => full.state().installing, 'the install runs');
    if (state === 'redundant') full.installFailed(NO_ROOM, true);
    full.finishInstall(state);
    await started; await settle();
  }
  assert.deepEqual([full.state().coreReady, full.looks()], [true, 1]);
  // Opened offline, the page has looked for nothing: the first return with a connection does.
  const tunnel = coordinator({ coreReady: true, online: false });
  await tunnel.api.startOffline();
  assert.equal(await back(tunnel), 0);
  tunnel.navigator.onLine = true;
  assert.equal(await back(tunnel), 1);
  // A look that failed is none.
  tunnel.pass(10 * MINUTE);
  tunnel.faults.update = new TypeError('Failed to fetch');
  assert.equal(await back(tunnel), 2);
  tunnel.faults.update = null;
  assert.equal(await back(tunnel), 3);
  assert.equal(await back(tunnel), 3);
});

test('Trained AI that could not be saved has the page look for a new version, whose files the site may have in place of these', async () => {
  const c = coordinator({ coreReady: true, failAi: true });
  await c.api.startOffline(); await settle();
  c.pass(10 * 60000);
  await assert.rejects(c.api.prepareOfflineAi(), /AI interrupted/);
  await settle();
  assert.equal(c.looks(), 2);
});

test('what a new version plays that was offered without it is saved once there is a connection again', async () => {
  const asked = { coreReady: true, aiReady: true, aiRequested: true, waiting: { aiRequested: true } };
  // Offline, the waiting version is asked nothing yet, and is offered.
  const offline = coordinator({ ...asked, online: false });
  await offline.api.startOffline();
  await until(() => offline.state().updateReady, 'offered');
  assert.deepEqual([offline.saves, offline.calls.filter(call => call.startsWith('next:'))], [[], []]);
  offline.reconnect();
  await until(() => offline.stored.has(NEXT.url), 'saved');
  assert.equal(offline.state().updateReady, true);
  // And so where the connection went during its save; saved, it is not fetched again.
  const cut = coordinator(asked);
  cut.faults.network = new Error('No connection to the network\'s server.');
  await cut.api.startOffline();
  await until(() => cut.state().updateReady, 'offered');
  cut.faults.network = null;
  for (let times = 0; times < 2; times++) { cut.reconnect(); await until(() => cut.stored.has(NEXT.url), 'saved'); await settle(); }
  assert.equal(cut.saves.filter(({ url }) => url === NEXT.url).length, 2, 'the one that failed and the one that did');
});

test('what storage refused for a waiting version is not downloaded again at every return of the connection', async () => {
  for (const part of ['network', 'ai']) {
    const c = coordinator({ coreReady: true, aiReady: true, aiRequested: true, waiting: { aiRequested: true } });
    // Room for this version's network and not for another beside it; or not even for the few megabytes of runtime.
    const next = c.waiting(), post = next.postMessage;
    if (part === 'network') c.faults.network = storageError(new DOMException('Quota exceeded.', 'QuotaExceededError'), new Uint8Array(117));
    else next.postMessage = (message, [port]) => {
      if (message.type !== 'MAHJONG_PREPARE_AI') return post(message, [port]);
      c.calls.push('next:refused');
      port.postMessage({ error: 'The AI runtime is not saved offline: this device has too little free storage for it.', storage: true });
    };
    await c.api.startOffline();
    await until(() => c.state().updateReady, 'offered all the same');
    for (let times = 0; times < 4; times++) { c.reconnect(); await settle(); }
    assert.equal(part === 'network' ? c.saves.length : c.calls.filter(call => call === 'next:refused').length, 1, part);
    assert.equal(c.state().phase, 'ready', 'and nothing is said of it: the version that runs has its own');
  }
});

test('a newer version that takes the place of one offered, or of one still being saved, is offered once its own Trained AI is saved', async () => {
  const LATER = { url: 'https://model.invalid/g3', version: '0.1.3', sha256: '3'.repeat(64), bytes: 118 };
  for (const first of ['offered', 'still being saved']) {
    const c = coordinator({ coreReady: true, aiReady: true, aiRequested: true, waiting: { aiRequested: true }, updating: { aiRequested: true, network: LATER } });
    const arrive = [];
    c.faults.transfer = () => new Promise(done => { arrive.push(done); });
    await c.api.startOffline();
    await until(() => arrive.length === 1, 'the first one\'s network is on its way');
    if (first === 'offered') { arrive[0](); await until(() => c.state().updateReady, first); }
    c.finishUpdate();
    arrive[0]();
    await until(() => arrive.length === 2, 'the newer one\'s network is');
    assert.equal(c.state().updateReady, false, first);
    arrive[1]();
    await until(() => c.state().updateReady, 'the newer');
  }
});

test('a new version is offered in the game\'s bar in every mode, and takes over at the player\'s word alone: the page loads again once it has', async () => {
  const c = coordinator({ coreReady: true, waiting: { takes: true } });
  assert.match(bar(c.state()), /<h1[^>]*>Riichi<\/h1>\s*<p[^>]*role="status"[^>]*><\/p>/, 'nothing waits yet, and a line waits for the words');
  await c.api.startOffline();
  await settle();
  for (const mode of ['play', 'watch', 'physical', 'guided']) {
    assert.match(bar(c.state(), { mode }), /<h1[^>]*>Riichi<\/h1>\s*<button[^>]*aria-disabled="false"[^>]*>Update<\/button>\s*<p class="visually-hidden[^>]*role="status"[^>]*>A new version is ready\.<\/p>/, mode);
  }
  assert.doesNotMatch(panel(c.state()), /new version/i, 'in the open, not in the folded section');
  // Pressed, it stays until the page loads again, though nothing waits any more.
  for (const updateReady of [true, false]) assert.match(bar({ ...c.state(), updateReady }, { updating: true }), /<button[^>]*aria-disabled="true"[^>]*>Updating…<\/button>/);
  assert.equal(c.calls.includes('next:MAHJONG_TAKE_OVER'), false, 'nobody has asked');
  const next = c.waiting();
  let loads = 0;
  const again = () => { loads++; };
  assert.equal(await c.api.takeUpdate(again), '');
  assert.equal(c.calls.at(-1), 'next:MAHJONG_TAKE_OVER');
  c.takeOver(next, 'activating');
  assert.equal(loads, 0, 'not before the new version is there to load it');
  c.takeOver(next, 'activated');
  assert.equal(loads, 1);
  // Taken over already, there is only the page left to load.
  assert.equal(await c.api.takeUpdate(again), '');
  assert.equal(loads, 2);
});

test('a new version refused for the other windows open says so, and one that does not answer says what helps; neither loads the page', async () => {
  for (const [takes, said] of [[false, 'Close the other Mahjong windows first.'], [undefined, 'Close every Mahjong window, then open it again.']]) {
    const c = coordinator({ coreReady: true, waiting: { takes }, impatient: takes === undefined });
    await c.api.startOffline();
    const next = c.waiting();
    let loads = 0;
    assert.equal(await c.api.takeUpdate(() => { loads++; }), said);
    assert.equal(loads, 0);
    assert.equal(c.waited.at(-1), 15000, 'it has fifteen seconds to answer');
    // Refused, nothing the worker does later loads the page by itself; one that
    // takes over after all, having not answered, has the page load again.
    c.takeOver(next, 'activated');
    assert.equal(loads, takes === false ? 0 : 1);
  }
});

test('Update asks first, and says of each mode what the new version keeps and what it does not', () => {
  assert.equal(updateQuestion('play'), 'Load the new version now? Your match is kept.');
  assert.equal(updateQuestion('watch'), 'Load the new version now? The watched game ends.');
  assert.equal(updateQuestion('physical'), 'Load the new version now? The table is kept, and its undo history starts afresh.');
  assert.equal(updateQuestion('guided'), 'Load the new version now? The guided game is kept.');
  // Trained AI's answers in the review of the match are the page's alone, whatever mode is on the screen.
  for (const mode of ['play', 'watch', 'physical', 'guided']) {
    assert.equal(updateQuestion(mode, { reviewed: true }), `${updateQuestion(mode)} Trained AI's review of your match starts afresh.`);
  }
  // A browser that saves no match keeps nothing of what it plays.
  assert.equal(updateQuestion('play', { unsaved: true, reviewed: true }), 'Load the new version now? This browser cannot save your game: it ends.');
  // What was left unsaved for another mode is named beside what becomes of the game on the screen, and never twice.
  const TABLE = ' Your physical table could not be saved: it ends.', GUIDED = ' Your guided game could not be saved: it ends.', left = ['physical table', 'guided game'];
  assert.equal(updateQuestion('play', { left, reviewed: true }), `Load the new version now? Your match is kept. Trained AI's review of your match starts afresh.${TABLE}${GUIDED}`);
  assert.equal(updateQuestion('guided', { left: ['physical table'] }), `Load the new version now? The guided game is kept.${TABLE}`);
  assert.equal(updateQuestion('physical', { unsaved: true, left }), `Load the new version now? This browser cannot save your game: it ends.${GUIDED}`);
  assert.equal(networkQuestion('0.1.2610', 'watch', { left: ['physical table'], online: false }),
    `Switch to Trained 0.1.2610? The page reloads to load it, and the watched game ends.${TABLE} Offline, it plays only if it was saved on this device.`);
  assert.equal(networkQuestion('0.1.2610', 'guided', { unsaved: true, left }), `Switch to Trained 0.1.2610? The page reloads to load it. This browser cannot save your game: it ends.${TABLE}`);
  // What Trained AI loses is said whatever is played.
  assert.equal(updateQuestion('guided', { downloading: true, network: { packing: undefined } }), "Load the new version now? The guided game is kept. Trained AI's download starts afresh.");
  // But for a packed network, whose bytes the next page goes on from.
  assert.equal(updateQuestion('guided', { downloading: true, network: { packing: 'half' } }), 'Load the new version now? The guided game is kept.');
  assert.equal(updateQuestion('play', { offline: true }), 'Load the new version now? Your match is kept. Offline, Trained AI plays only if the new version has saved it.');
});

test('the page asks before an update by what it holds, and says a refusal over whatever is on the screen', async () => {
  // App's own function, run as it is written, with the page's state stood in for.
  const source = readFileSync(new URL('../src/App.svelte', import.meta.url), 'utf8');
  const found = parse(source, { modern: true }).instance.content.body.find(node => node.type === 'FunctionDeclaration' && node.id.name === 'takeNewVersion');
  const asked = async (page, answer = false, refused = 'Close the other Mahjong windows first.') => {
    const said = [], taken = [];
    const state = { mode: 'play', updating: false, storageWarning: '', modeWarning: null, leftUnsaved: () => [], matchReview: null, workerNote: '', workerHolds: false, loadAgain: null,
      offline: { network: 'ready', aiReady: true }, navigator: { onLine: true }, updateQuestion, waitIsDownload, Boolean,
      confirm: question => { said.push(question.replace('Load the new version now? ', '')); return answer; }, alert: words => { said.push(words); },
      takeUpdate: async () => { taken.push(1); return refused; }, ...page };
    await vm.runInContext(`(${source.slice(found.start, found.end)})`, vm.createContext(state))();
    return { said, taken: taken.length, updating: state.updating };
  };
  const question = async page => (await asked(page)).said;
  assert.deepEqual(await question({}), ['Your match is kept.']);
  assert.deepEqual(await question({ matchReview: { decisions: [{}] } }), ["Your match is kept. Trained AI's review of your match starts afresh."]);
  assert.deepEqual(await question({ storageWarning: 'unsaved' }), ['This browser cannot save your game: it ends.']);
  // Physical and Guided play say themselves whether they can save, and only of their own.
  const warned = { modeWarning: { mode: 'physical', message: 'The table cannot be saved.' } };
  assert.deepEqual(await question({ mode: 'physical', ...warned }), ['This browser cannot save your game: it ends.']);
  assert.deepEqual(await question({ mode: 'guided', ...warned }), ['The guided game is kept.']);
  assert.deepEqual(await question({ mode: 'physical', modeWarning: { mode: 'physical', message: '' } }), ['The table is kept, and its undo history starts afresh.']);
  // One that could not be saved and was left for another mode goes with the page as well, though the match is kept.
  assert.deepEqual(await question({ leftUnsaved: () => ['physical table'] }), ['Your match is kept. Your physical table could not be saved: it ends.']);
  for (const downloading of [{ offline: { network: 'downloading' } }, { workerNote: 'downloading the trained network (59 MB) 12%' }]) {
    const whole = { updateQuestion: (mode, held) => updateQuestion(mode, { ...held, network: {} }) };
    assert.deepEqual(await question({ ...downloading, ...whole }), ["Your match is kept. Trained AI's download starts afresh."], JSON.stringify(downloading));
  }
  const away = { navigator: { onLine: false } };
  assert.deepEqual(await question(away), ['Your match is kept. Offline, Trained AI plays only if the new version has saved it.']);
  assert.deepEqual(await question({ ...away, offline: { network: 'none', aiReady: false } }), ['Your match is kept.'], 'without Trained nothing is missed');
  // Taken back, nothing is asked of the new version; refused, why is said and Update can be pressed again.
  assert.equal((await asked({})).taken, 0);
  assert.deepEqual(await asked({}, true), { said: ['Your match is kept.', 'Close the other Mahjong windows first.'], taken: 1, updating: false });
  assert.deepEqual(await asked({}, true, ''), { said: ['Your match is kept.'], taken: 1, updating: true });
  assert.deepEqual(await asked({ updating: true }, true), { said: [], taken: 0, updating: true });
});

test('the page asks before another network by what it holds, as before an update', () => {
  const source = readFileSync(new URL('../src/App.svelte', import.meta.url), 'utf8');
  const found = parse(source, { modern: true }).instance.content.body.find(node => node.type === 'FunctionDeclaration' && node.id.name === 'changeNetwork');
  const question = page => {
    const said = [], state = { mode: 'play', storageWarning: '', modeWarning: null, leftUnsaved: () => [], matchReview: null, network: { version: '0.1.3000' },
      navigator: { onLine: true }, networkQuestion, Boolean, confirm: words => { said.push(words); return false; }, ...page };
    assert.equal(vm.runInContext(`(${source.slice(found.start, found.end)})`, vm.createContext(state))('0.1.2610'), false, 'refused, the picker goes back');
    return said.join();
  };
  assert.equal(question({}), 'Switch to Trained 0.1.2610? The page reloads to load it.');
  for (const page of [{ storageWarning: 'unsaved' }, { mode: 'physical', modeWarning: { mode: 'physical', message: 'The table cannot be saved.' } }]) {
    assert.equal(question(page), 'Switch to Trained 0.1.2610? The page reloads to load it. This browser cannot save your game: it ends.');
  }
  assert.equal(question({ leftUnsaved: () => ['guided game'] }), 'Switch to Trained 0.1.2610? The page reloads to load it. Your guided game could not be saved: it ends.');
});

test('a page a hard reload loaded past its worker says to reload, not that storage is unavailable', async () => {
  const c = coordinator({ coreReady: true, controlled: false, impatient: true });
  assert.equal(await c.api.startOffline(), null);
  const html = panel(c.state());
  assert.match(html, /Reload once to enable offline play/);
  assert.doesNotMatch(html, /unavailable here/);
});

test('a first visit that lost its connection and then outlasts the wait keeps nothing of the lost attempt', async () => {
  const c = coordinator({ registered: false, coreReady: true, installs: true, controlled: false, impatient: true });
  c.faults.registration = REFUSED;
  assert.equal(await c.api.startOffline(), null);
  assert.equal(c.state().phase, 'unavailable');
  // It may now be saved, and the install that starts outlasts the wait.
  c.faults.registration = null;
  assert.equal(await c.api.startOffline(), null, 'the page stopped waiting');
  const { supported, phase, warning } = c.state();
  assert.deepEqual({ supported, phase, warning }, { supported: true, phase: 'checking', warning: '' });
  assert.match(panel(c.state()), /Still saving for offline play/);
});

test('optional AI download and retry touch only the AI group, not already complete base files', async () => {
  const c = coordinator({ coreReady: true, failAi: true });
  await c.api.startOffline();
  await assert.rejects(c.api.prepareOfflineAi(), /AI interrupted/);
  assert.equal(c.state().phase, 'incomplete');
  assert.equal(c.state().coreReady, true);
  c.faults.ai = false;
  await Promise.all([c.api.prepareOfflineAi(), c.api.prepareOfflineAi()]);
  assert.equal(c.state().aiReady, true);
  assert.equal(c.calls.filter(type => type === 'MAHJONG_PREPARE_AI').length, 2);
  assert.equal(c.calls.includes('MAHJONG_PREPARE_CORE'), false);
});

test('storage failure is a visible offline warning, not a prohibition on online inference', async () => {
  const c = coordinator({ coreReady: true, failAi: true, storageFailure: true });
  await c.api.startOffline();
  assert.equal(await c.api.prepareOfflineAi(), null);
  assert.equal(c.state().aiReady, false);
  assert.match(c.state().warning, /Online play is still available/);
  c.faults.ai = false;
  // The runtime alone was refused, beside a network that is stored: the
  // next ask tries again by itself, as it always did, and costs no network.
  await c.api.prepareOfflineAi();
  assert.equal(c.state().aiReady, true);
});

test('one save: the network by the page, the runtime by the worker, and the worker told once', async () => {
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  const progress = [];
  c.api.watchOffline(value => { if (value.phase === 'ai') progress.push(value.progress); });
  await Promise.all([c.api.prepareOfflineAi(), c.api.prepareOfflineAi()]);
  assert.deepEqual(c.calls, ['MAHJONG_STATUS', 'MAHJONG_STATUS', 'MAHJONG_PREPARE_AI', 'MAHJONG_NETWORK_SAVED']);
  assert.deepEqual(c.saves, [{ url: NETWORK.url, expect: NETWORK, requireStored: true }]);
  assert.equal(c.state().aiReady, true);
  assert.equal(c.state().phase, 'ready');
  assert.equal(c.state().progress, 100);
  assert.deepEqual([...new Set(progress)], [0, 50, 99], 'the share of the network received, short of whole until the save is');
  await c.api.prepareOfflineAi();
  assert.equal(c.saves.length, 1, 'a saved network is never fetched again');
});

test('a first visit saves its network at once, beside the install, and the runtime follows when the worker is there', async () => {
  // The install is still running: no worker is active to be asked anything.
  const c = coordinator({ registered: false, coreReady: true, installs: true, held: false });
  const phases = [];
  c.api.watchOffline(value => phases.push(value.phase));
  const job = c.api.prepareOfflineAi();
  // What the opponent's worker waits for is in hand while the game is saved.
  assert.equal(await c.api.prepareNetwork(), null);
  assert.deepEqual(c.saves, [{ url: NETWORK.url, expect: NETWORK, requireStored: true }]);
  await settle();
  assert.deepEqual(c.calls, [], 'nothing waited for the worker');
  const { phase, progress, installing, aiReady } = c.state();
  assert.deepEqual({ phase, progress, installing, aiReady }, { phase: 'ai', progress: 99, installing: true, aiReady: false },
    'the save is not whole: its runtime waits for the worker');
  assert.match(panel(c.state()), /Downloading AI… 99%/);
  c.finishInstall('activated');
  assert.equal((await job).aiReady, true);
  assert.deepEqual(c.calls, ['MAHJONG_STATUS', 'MAHJONG_STATUS', 'MAHJONG_PREPARE_AI', 'MAHJONG_NETWORK_SAVED']);
  assert.equal(c.saves.length, 1);
  assert.match(panel(c.state()), /Offline: game \+ AI ready/);
  // The start's own word, checking and then ready, never stood over the save's.
  const said = phases.slice(phases.indexOf('ai'));
  assert.deepEqual([...new Set(said)], ['ai', 'ready']);
});

test('no part of the network takes room before the game is saved, which a first visit does beside it', async () => {
  const c = coordinator({ registered: false, coreReady: true, installs: true, held: false });
  let mayKeep, release;
  c.faults.transfer = (_url, may) => { mayKeep = may; return new Promise(done => { release = done; }); };
  const job = c.api.prepareOfflineAi();
  await until(() => mayKeep, 'the download is under way');
  assert.equal(mayKeep(), false);
  c.finishInstall('activated');
  await until(() => c.state().coreReady, 'the game is saved');
  assert.equal(mayKeep(), true);
  release();
  assert.equal((await job).aiReady, true);
});

test('the two parts of a save finish in either order, and it is whole only when both are done', async () => {
  // The runtime first: the network's transfer is held until the worker has saved the runtime.
  const c = coordinator({ coreReady: true, held: false });
  let release;
  c.faults.transfer = () => new Promise(done => { release = done; });
  await c.api.startOffline();
  const progress = [];
  c.api.watchOffline(value => { if (value.phase === 'ai') progress.push(value.progress); });
  const job = c.api.prepareOfflineAi();
  await until(() => c.info.runtime, 'the runtime is saved first');
  await settle();
  assert.deepEqual([c.state().phase, c.state().progress], ['ai', 0], 'none of the network has arrived, and the save is not whole');
  assert.equal(c.calls.includes('MAHJONG_NETWORK_SAVED'), false);
  release();
  assert.equal((await job).aiReady, true);
  assert.deepEqual([...new Set(progress)], [0, 50, 99]);
  assert.deepEqual([c.state().phase, c.state().progress], ['ready', 100]);
  assert.equal(c.calls.at(-1), 'MAHJONG_NETWORK_SAVED');
});

test('the opponent\'s worker waits for the network alone, and a network that failed can be asked again at once', async () => {
  const c = coordinator({ registered: false, coreReady: true, installs: true, held: false });
  c.faults.network = new Error('The network could not be fetched: 503');
  await assert.rejects(c.api.prepareNetwork(), /could not be fetched/);
  assert.equal(c.state().phase, 'incomplete');
  assert.match(c.state().warning, /AI download incomplete/);
  // The install still runs, and the first save's runtime still waits for it:
  // the retry starts another save all the same, and its network is fetched.
  assert.match(panel(c.state()), /<button[^>]*data-download-ai(?![^>]*disabled)[^>]*>Retry trained AI download/, 'offered before the worker is there');
  c.faults.network = null;
  assert.equal(await c.api.prepareNetwork(), null);
  assert.equal(c.saves.length, 2);
  assert.equal(c.state().phase, 'ai');
  c.finishInstall('activated');
  await until(() => c.state().aiReady, 'the runtime follows');
  assert.equal(c.state().phase, 'ready');
});

test('the network is saved whatever becomes of the runtime, which is said once the network is in hand', async () => {
  // The owner's choice: the first Trained move comes before the bytes a
  // runtime that cannot be saved would have spared.
  const c = coordinator({ coreReady: true, held: false, failAi: true });
  await c.api.startOffline();
  const job = c.api.prepareOfflineAi(), failed = assert.rejects(job, /AI interrupted/);
  assert.equal(await c.api.prepareNetwork(), null, 'online play has its network');
  await failed;
  assert.equal(c.saves.length, 1);
  assert.equal(c.state().phase, 'incomplete');
  assert.match(c.state().warning, /AI download incomplete: AI interrupted/);
  assert.equal(c.calls.includes('MAHJONG_NETWORK_SAVED'), false);
  // The retry fetches no network again.
  c.faults.ai = false;
  assert.equal((await c.api.prepareOfflineAi()).aiReady, true);
  assert.equal(c.saves.length, 1);
});

test('a runtime owed to a worker that came late is saved when that worker takes control', async () => {
  // The install outlasts the save's wait for it, as on a slow first visit.
  const c = coordinator({ registered: false, coreReady: true, installs: true, controlled: false, impatient: true, held: false });
  const job = c.api.prepareOfflineAi();
  assert.equal(await c.api.prepareNetwork(), null);
  assert.equal(await job, null, 'no worker yet to save the runtime');
  assert.equal(c.saves.length, 1);
  assert.equal(c.state().phase, 'checking');
  assert.equal(c.calls.includes('MAHJONG_PREPARE_AI'), false);
  c.finishInstall('activated');
  c.claim();
  await until(() => c.state().aiReady, 'the page saves the runtime by itself');
  assert.ok(c.calls.includes('MAHJONG_PREPARE_AI'));
  assert.equal(c.saves.length, 1, 'and fetches no network again');
  assert.match(panel(c.state()), /Offline: game \+ AI ready/);
});

test('a runtime whose worker came only while the network was arriving is saved once the network is in hand', async () => {
  for (const late of ['the install outlasted the page\'s wait', 'the first install failed, and the next did not']) {
    const slow = late.startsWith('the install');
    const c = coordinator({ registered: false, coreReady: true, installs: true, controlled: !slow, impatient: slow, held: false });
    let arrive;
    c.faults.transfer = () => new Promise(done => { arrive = done; });
    const job = c.api.prepareOfflineAi();
    if (!slow) {
      await until(() => c.state().installing, 'the install runs');
      c.finishInstall('redundant');
      await until(() => c.retries.length === 1 && !c.state().installing, 'the page plans another');
      c.retries.shift().fn();
      await until(() => c.registrations() === 2 && c.state().installing, 'and starts it');
    } else assert.equal(await c.api.startOffline(), null, 'the page stopped waiting');
    c.finishInstall('activated');
    if (slow) c.claim();
    await until(() => c.state().coreReady, `${late}: the worker is there`);
    assert.deepEqual([c.state().network, c.calls.includes('MAHJONG_PREPARE_AI')], ['downloading', false]);
    arrive();
    assert.equal((await job)?.aiReady, true, late);
    assert.match(panel(c.state()), /Offline: game \+ AI ready/);
    assert.deepEqual([c.saves.length, c.calls.filter(call => call === 'MAHJONG_PREPARE_AI').length], [1, 1]);
  }
});

test('a trained save that failed says no more once the network and its runtime are found saved', async () => {
  const c = coordinator({ coreReady: true, held: false, failAi: true });
  await c.api.startOffline();
  await assert.rejects(c.api.prepareOfflineAi(), /AI interrupted/);
  assert.match(panel(c.state()), /AI download incomplete: AI interrupted/);
  // The page tries once more by itself as the player comes back, and fails.
  await c.api.refreshOffline();
  await settle();
  assert.equal(c.state().phase, 'incomplete');
  // The opponent's worker loaded the runtime meanwhile, and the service
  // worker saved what it served.
  c.info.runtime = true;
  await c.api.refreshOffline();
  assert.match(panel(c.state()), /Offline: game \+ AI ready.*Trained AI\.<\/strong>\s+Saved on this device\./s);
  assert.doesNotMatch(panel(c.state()), /incomplete|interrupted/i);
});

test('where nothing can be saved the page leaves the network to the opponent\'s worker', async () => {
  // A browser without service workers, and one where they are switched off:
  // the name is there and what it gives is not, as in a private window, and
  // as the browser checks that put a worker of their own in the page's place
  // leave it.
  for (const without of [c => { delete c.navigator.serviceWorker; }, c => { c.navigator.serviceWorker = undefined; }]) {
    const c = coordinator({ held: false });
    without(c);
    assert.equal(await c.api.prepareNetwork(), null);
    assert.equal(await c.api.prepareOfflineAi(), null);
    assert.deepEqual(c.saves, [], 'the page fetches nothing');
    assert.equal(c.state().phase, 'unavailable');
    assert.match(panel(c.state()), /Offline storage is unavailable here/);
  }
});

test('a browser that cannot run Trained AI says so and fetches nothing of it, whoever asks', async () => {
  // A newcomer, whose table is Trained; and a player an earlier version saved it for, with a new version waiting.
  for (const saved of [false, true]) {
    const c = coordinator({ coreReady: true, aiReady: saved, aiRequested: saved, held: saved, runs: false, waiting: saved && { aiRequested: true } });
    const seen = [];
    c.api.watchOffline(value => seen.push(value));
    assert.equal(await c.api.prepareOfflineAi(), null);
    await c.api.startOffline(); await settle();
    await assert.rejects(c.api.prepareNetwork(), /^Error: This browser cannot run Trained AI\.$/);
    assert.equal(await c.api.prepareOfflineAi({ byPlayer: true }), null);
    await c.api.refreshOffline(); await settle();
    c.reconnect(); await settle();
    assert.deepEqual([c.saves, c.calls.filter(call => call.endsWith('MAHJONG_PREPARE_AI'))], [[], []]);
    for (const state of seen) {
      assert.match(text(panel(state)), /Trained AI\. This browser cannot run Trained AI\./);
      assert.doesNotMatch(panel(state), /AI ready|data-download-ai/, 'nothing to press that cannot help');
    }
    assert.match(panel(c.state()), /Offline: game ready.*Saved on this device/s);
  }
});

test('a page download that fails is incomplete and a storage failure is only an offline warning', async () => {
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  c.faults.network = new Error('The network could not be fetched: 503');
  await assert.rejects(c.api.prepareOfflineAi(), /could not be fetched/);
  assert.equal(c.state().phase, 'incomplete');
  assert.match(c.state().warning, /AI download incomplete/);
  c.faults.network = Object.assign(new Error('The network is not saved offline: quota'), { name: 'NetworkStorageError' });
  assert.equal(await c.api.prepareOfflineAi(), null);
  assert.match(c.state().warning, /Online play is still available/);
  assert.equal(c.calls.includes('MAHJONG_NETWORK_SAVED'), false);
  c.faults.network = null;
  // Refused by storage, the network is not saved again by itself, though
  // storage would now take it: only at the player's word.
  assert.equal(await c.api.prepareOfflineAi(), null);
  assert.equal(c.state().aiReady, false);
  await c.api.prepareOfflineAi({ byPlayer: true });
  assert.equal(c.state().aiReady, true);
});

test('a player who asked for Trained has a new version\'s network saved once, and only online', async () => {
  const c = coordinator({ coreReady: true, aiRequested: true, held: false, online: false });
  await c.api.startOffline();
  await settle();
  assert.deepEqual(c.saves, [], 'nothing is attempted offline');
  c.navigator.onLine = true;
  c.faults.network = new Error('Connection lost');
  await c.api.refreshOffline();
  await settle();
  assert.equal(c.saves.length, 1, 'the reconnect starts it');
  assert.equal(c.state().phase, 'incomplete');
  for (let i = 0; i < 3; i++) { await c.api.refreshOffline(); await settle(); }
  assert.equal(c.saves.length, 1, 'returning to the app does not download it again');
  c.faults.network = null;
  await c.api.prepareOfflineAi();
  assert.equal(c.state().aiReady, true, 'an explicit Trained request still retries');
});

test('a player who never asked for Trained downloads nothing automatically', async () => {
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline(); await c.api.refreshOffline(); await settle();
  assert.deepEqual(c.saves, []);
  assert.equal(c.calls.includes('MAHJONG_PREPARE_AI'), false);
});

test('a waiting update\'s runtime and network are saved while this version runs', async () => {
  const c = coordinator({ coreReady: true, aiReady: true, aiRequested: true, waiting: { aiRequested: true } });
  await c.api.startOffline();
  await settle();
  assert.equal(c.state().updateReady, true);
  assert.deepEqual(c.calls.filter(call => call.startsWith('next:')), ['next:MAHJONG_STATUS', 'next:MAHJONG_PREPARE_AI']);
  assert.deepEqual(c.saves, [{ url: NEXT.url, expect: NEXT, requireStored: true }]);
  assert.equal(c.calls.includes('MAHJONG_NETWORK_SAVED'), false, 'the active version prunes nothing for it');
  await c.api.refreshOffline(); await settle();
  assert.equal(c.saves.length, 1, 'once per waiting update');
});

test('a waiting update\'s network waits for this version\'s own', async () => {
  const c = coordinator({ coreReady: true, aiRequested: true, held: false, waiting: { aiRequested: true } });
  await c.api.startOffline();
  await settle();
  assert.deepEqual(c.saves.map(save => save.url), [NETWORK.url, NEXT.url]);
  assert.equal(c.state().aiReady, true);
});

test('one network download at a time: a retry waits for a waiting update\'s download under way', async () => {
  // Each transfer holds a whole network, 59 MB, until it is stored.
  const c = coordinator({ coreReady: true, aiRequested: true, held: false, waiting: { aiRequested: true } });
  let running = 0, most = 0, ownTries = 0, release;
  c.faults.transfer = async url => {
    running++; most = Math.max(most, running);
    try {
      if (url === NETWORK.url && ++ownTries === 1) throw new Error('Connection lost');
      if (url === NEXT.url) await new Promise(done => { release = done; });
    } finally { running--; }
  };
  await c.api.startOffline();
  await settle();
  // This version's automatic save failed, so the update's started.
  assert.equal(c.state().phase, 'incomplete');
  assert.deepEqual(c.saves.map(save => save.url), [NETWORK.url, NEXT.url]);
  const retry = c.api.prepareOfflineAi();
  await settle();
  assert.deepEqual(c.saves.map(save => save.url), [NETWORK.url, NEXT.url], 'the retry waits its turn');
  release();
  assert.equal((await retry).aiReady, true);
  assert.deepEqual(c.saves.map(save => save.url), [NETWORK.url, NEXT.url, NETWORK.url]);
  assert.equal(most, 1);
});

test('a waiting update is left alone without a Trained request or a connection', async () => {
  for (const options of [{ waiting: { aiRequested: false } }, { waiting: { aiRequested: true }, online: false }]) {
    const c = coordinator({ coreReady: true, aiReady: true, ...options });
    await c.api.startOffline(); await settle();
    assert.deepEqual(c.saves, []);
    assert.equal(c.calls.includes('next:MAHJONG_PREPARE_AI'), false);
  }
});

test('a Trained request after a failed start tries the service worker again', async () => {
  const c = coordinator({ registered: false, coreReady: true });
  c.faults.registration = UNFETCHED;
  assert.equal(await c.api.startOffline(), null);
  assert.equal(await c.api.prepareOfflineAi(), null, 'still failing: online play, with its warning');
  assert.equal(c.registrations(), 2, 'a failed start is not handed back');
  c.faults.registration = null;
  const info = await c.api.prepareOfflineAi();
  assert.equal(c.registrations(), 3);
  assert.equal(info.aiReady, true);
  assert.equal(c.state().supported, true);
});

test('bytes storage refused are handed on for online play, not downloaded again', async () => {
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  const bytes = new Uint8Array(116);
  c.faults.network = Object.assign(new Error('The network is not saved offline: quota'), { name: 'NetworkStorageError', bytes });
  const prepared = await c.api.prepareOfflineAi();
  assert.equal(prepared.aiReady, false);
  assert.equal(prepared.unstoredNetwork, bytes);
  assert.match(c.state().warning, /Online play is still available/);
  assert.equal(c.saves.length, 1);
});

test('a browser told to keep nothing for the site, which refuses every question of it, still has the page fetch the network for its opponents', async () => {
  // Chrome's setting: service workers and Cache Storage are there by name, and answer with a refusal.
  const c = coordinator({ registered: false, held: false }), bytes = new Uint8Array(116);
  const denied = async () => { throw new DOMException('The user denied permission to use Service Worker.', 'NotSupportedError'); };
  Object.assign(c.navigator.serviceWorker, { getRegistration: denied, register: denied });
  c.faults.network = storageError(new DOMException('An attempt was made to break through the security policy of the user agent.', 'SecurityError'), bytes);
  assert.equal((await c.api.prepareNetwork()).unstoredNetwork, bytes);
  await settle();
  assert.deepEqual([c.saves.length, c.state().network, c.state().phase], [1, 'ready', 'incomplete']);
  assert.equal(c.state().warning, 'The network is not saved offline: this browser would not keep it. Online play is still available.');
});

test('a save storage refused is not tried again by itself, at every new game or worker, only at the player\'s word', async () => {
  const bytes = new Uint8Array(116);
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  c.faults.network = Object.assign(new Error('The network is not saved offline: quota'), { name: 'NetworkStorageError', bytes });
  // The first new game: the network is downloaded once, refused, and its
  // bytes handed to the opponent's worker, which plays from them.
  assert.equal((await c.api.prepareNetwork()).unstoredNetwork, bytes);
  await settle();
  assert.deepEqual([c.saves.length, c.state().network], [1, 'ready']);
  // The second new game, and a worker asking again: nothing downloads, and
  // the network stays ready while the worker holds the bytes.
  assert.equal(await c.api.prepareOfflineAi(), null);
  assert.equal(await c.api.prepareNetwork(), null, 'a new worker fetches for itself');
  await settle();
  assert.deepEqual([c.saves.length, c.state().network, c.state().phase], [1, 'ready', 'incomplete']);
  // Once that worker is gone, so are the bytes: the next has it all to fetch,
  // which the page still says once the player is back from another app.
  c.api.networkReleased();
  assert.equal(c.state().network, 'refused');
  await c.api.refreshOffline(); await settle();
  assert.equal(c.state().network, 'refused');
  assert.equal(await c.api.prepareOfflineAi(), null);
  assert.equal(c.saves.length, 1);
  // The player's own press tries again, and a save that then works is whole.
  c.faults.network = null;
  assert.equal((await c.api.prepareOfflineAi({ byPlayer: true })).aiReady, true);
  assert.deepEqual([c.saves.length, c.state().network], [2, 'ready']);
});

test('storage that works saves at every ask as before: a second new game after a failed download tries again by itself', async () => {
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  c.faults.network = new Error('The network could not be fetched: 503');
  await assert.rejects(c.api.prepareOfflineAi(), /could not be fetched/);
  c.faults.network = null;
  assert.equal((await c.api.prepareOfflineAi()).aiReady, true);
  assert.equal(c.state().network, 'ready');
});

test('a network storage has no room for is not downloaded only to be refused', async () => {
  const c = coordinator({ coreReady: true, held: false });
  c.navigator.storage.estimate = async () => ({ quota: 1000, usage: 1000 - NETWORK.bytes + 1 });
  await c.api.startOffline();
  assert.equal(await c.api.prepareOfflineAi(), null);
  assert.deepEqual(c.saves, [], 'no download');
  assert.ok(c.calls.includes('MAHJONG_PREPARE_AI'), 'the few megabytes of runtime are still saved');
  assert.equal(c.state().phase, 'incomplete');
  assert.match(c.state().warning, /too little free storage.*Online play is still available/);
  c.navigator.storage.estimate = async () => ({ quota: 1000, usage: 1000 - NETWORK.bytes });
  assert.equal((await c.api.prepareOfflineAi({ byPlayer: true })).aiReady, true, 'room for it exactly is room');
  assert.equal(c.saves.length, 1);
});

test('the page saves the network its player picked, and names the pick to its worker and to a waiting update', async () => {
  const OLDER = { url: 'https://model.invalid/g410', version: '0.1.410', sha256: '4'.repeat(64), bytes: 118 };
  const c = coordinator({ coreReady: true, aiRequested: true, held: false, network: OLDER, pick: '0.1.410',
    waiting: { aiRequested: true } });
  await c.api.startOffline();
  await settle();
  // Its own network first, then the one the waiting worker names for the same pick.
  assert.deepEqual(c.saves, [{ url: OLDER.url, expect: OLDER, requireStored: true },
    { url: NEXT.url, expect: NEXT, requireStored: true }]);
  assert.equal(c.state().aiReady, true);
  assert.ok(c.asked.some(([call]) => call === 'next:MAHJONG_STATUS'));
  assert.ok(c.asked.some(([call]) => call === 'MAHJONG_NETWORK_SAVED'), 'its worker then keeps the picked network');
  assert.deepEqual([...new Set(c.asked.map(([, version]) => version))], ['0.1.410'], 'every message names the pick');
  // A player who picked nothing names nothing: each worker answers for its own default.
  const d = coordinator({ coreReady: true, aiRequested: true, held: false, waiting: { aiRequested: true } });
  await d.api.startOffline();
  await settle();
  assert.ok(d.asked.length > 2);
  assert.ok(d.asked.every(([, version]) => version === undefined));
  assert.deepEqual(d.saves.map(save => save.url), [NETWORK.url, NEXT.url]);
});

test('persistent storage is asked for once a trained AI has been saved, and only read before that', async () => {
  const c = coordinator({ coreReady: true, held: false });
  let asked = 0, granted = false;
  c.navigator.storage.persisted = async () => granted;
  c.navigator.storage.persist = async () => { asked++; granted = true; return true; };
  await c.api.startOffline();
  await c.api.refreshOffline();
  await settle();
  assert.equal(asked, 0, 'the start asks nothing: Firefox would put the question to the player');
  assert.equal(c.state().persistent, false);
  assert.match(panel(c.state()), /Your browser can remove website downloads when storage is low/);
  await c.api.prepareOfflineAi();
  await until(() => c.state().persistent, 'asked once the download is saved');
  assert.equal(asked, 1);
  assert.match(panel(c.state()), /Your browser keeps these downloads when storage is low/);
  // Granted on an earlier visit, it is read at the start and never asked again.
  const later = coordinator({ coreReady: true, aiReady: true });
  later.navigator.storage.persisted = async () => true;
  later.navigator.storage.persist = async () => { throw new Error('asked again'); };
  await later.api.startOffline();
  await until(() => later.state().persistent, 'read at the start');
  await later.api.prepareOfflineAi();
  await settle();
  assert.equal(later.state().persistent, true);
});

// Where the network itself stands (OfflineState.network), which the table's
// note reads, apart from the whole save's phase.
const { networkQuestion, updateQuestion, waitIsDownload, waitingNote } = await import('../src/lib/ui.js');

test('the network is downloading while its bytes arrive and ready once stored, while the save waits for its runtime', async () => {
  // A first visit: the install still runs, so the runtime waits for it.
  const c = coordinator({ registered: false, coreReady: true, installs: true, held: false });
  let release;
  c.faults.transfer = () => new Promise(done => { release = done; });
  const seen = [];
  c.api.watchOffline(value => seen.push(value.network));
  assert.equal(c.state().network, 'none', 'nothing asked for yet');
  const job = c.api.prepareOfflineAi();
  await settle();
  assert.equal(c.state().network, 'downloading');
  assert.match(waitingNote('', c.state()), /^downloading the trained network \(\d+ MB\) 0%$/);
  release();
  assert.equal(await c.api.prepareNetwork(), null);
  await settle();
  const { phase, progress, network } = c.state();
  assert.deepEqual({ phase, progress, network }, { phase: 'ai', progress: 99, network: 'ready' },
    'the network is in hand and the opponent plays; the save waits for the runtime');
  assert.equal(waitingNote('', c.state()), '', 'so the table says nothing of a download');
  assert.equal(c.state().installing, true);
  c.finishInstall('activated');
  await job;
  assert.equal(c.state().network, 'ready');
  assert.deepEqual([...new Set(seen)], ['none', 'downloading', 'ready']);
});

test('a save behind another window\'s download says it waits, then downloads once its turn comes', async () => {
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  let turn;
  c.faults.turn = new Promise(done => { turn = done; });
  const job = c.api.prepareOfflineAi();
  await settle();
  assert.deepEqual([c.state().phase, c.state().network], ['ai', 'waiting']);
  assert.equal(waitingNote('', c.state()), 'waiting for another window to download the trained network');
  assert.match(panel(c.state()), /Waiting for another window to download the trained network/);
  assert.match(panel(c.state()), /Downloading AI… waiting/);
  assert.doesNotMatch(panel(c.state()), /0%/);
  turn();
  await job;
  assert.equal(c.state().network, 'ready');
});

test('a returning player\'s stored network is ready from the start, and one the browser evicted is noticed', async () => {
  const c = coordinator({ coreReady: true, held: true });
  await c.api.startOffline();
  await settle();
  assert.equal(c.state().network, 'ready', 'stored, though nothing was asked for on this page');
  assert.deepEqual(c.saves, [], 'and nothing downloaded');
  c.stored.clear();
  await c.api.refreshOffline();
  await settle();
  assert.equal(c.state().network, 'none');
  const none = coordinator({ coreReady: true, held: false });
  await none.api.startOffline();
  await settle();
  assert.equal(none.state().network, 'none');
});

test('a network that could not be had is none, and a runtime that failed after it leaves it ready', async () => {
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  c.faults.network = new Error('The network could not be fetched: 503');
  await assert.rejects(c.api.prepareOfflineAi(), /could not be fetched/);
  assert.deepEqual([c.state().phase, c.state().network], ['incomplete', 'none']);
  // The retry downloads it, and then the runtime fails.
  c.faults.network = null;
  c.faults.ai = true;
  await assert.rejects(c.api.prepareOfflineAi(), /AI interrupted/);
  assert.deepEqual([c.state().phase, c.state().network], ['incomplete', 'ready']);
  // Where storage has no room, the opponent's worker fetches it itself.
  const full = coordinator({ coreReady: true, held: false });
  full.navigator.storage.estimate = async () => ({ quota: 1000, usage: 1000 });
  await full.api.startOffline();
  assert.equal(await full.api.prepareNetwork(), null);
  await settle();
  assert.equal(full.state().network, 'refused');
});

test('bytes storage refused are ready only while the opponent\'s worker that took them lasts', async () => {
  const bytes = new Uint8Array(116);
  const refusal = () => Object.assign(new Error('The network is not saved offline: quota'), { name: 'NetworkStorageError', bytes });
  // Taken by the opponent's worker: ready until that worker is gone.
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  c.faults.network = refusal();
  assert.equal((await c.api.prepareNetwork()).unstoredNetwork, bytes);
  await settle();
  assert.equal(c.state().network, 'ready');
  c.api.networkReleased();
  assert.equal(c.state().network, 'refused');
  // Asked for by nobody who would play it: gone with the job.
  const d = coordinator({ coreReady: true, held: false });
  await d.api.startOffline();
  d.faults.network = refusal();
  assert.equal((await d.api.prepareOfflineAi()).unstoredNetwork, bytes);
  await settle();
  assert.equal(d.state().network, 'refused');
  // A stored network is not let go with a worker.
  const e = coordinator({ coreReady: true, held: true });
  await e.api.startOffline();
  await settle();
  e.api.networkReleased();
  assert.equal(e.state().network, 'ready');
});

test('the page keeps no byte of a network storage refused once nothing will use it', async () => {
  // Club at the table: the player pressed Download trained AI, and no opponent asks for what storage refused.
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  const held = (() => {
    const bytes = new Uint8Array(116);
    c.faults.network = storageError(new DOMException('Quota exceeded.', 'QuotaExceededError'), bytes);
    return new WeakRef(bytes);
  })();
  assert.equal((await c.api.prepareOfflineAi({ byPlayer: true })).aiReady, false);
  c.faults.network = null;
  await settle();
  collect();
  await settle();
  assert.equal(held.deref(), undefined);
  assert.equal(c.state().network, 'refused');
});

test('where nothing can be saved the network is left at none, for the opponent\'s worker to fetch', async () => {
  const c = coordinator({ held: true });
  delete c.navigator.serviceWorker;
  assert.equal(await c.api.prepareNetwork(), null);
  await settle();
  assert.equal(c.state().network, 'none');
});

test('the service worker\'s reply never stands in for where the network stands', async () => {
  // Its status names the network it is about, an identity, under the same key.
  const c = coordinator({ coreReady: true, held: false });
  await c.api.startOffline();
  await c.api.refreshOffline();
  assert.equal(typeof c.state().network, 'string');
});

test('a pick found saved already is recorded once, so that saving another later keeps it', async () => {
  // Picked before picks were remembered: saved then, and never downloaded again.
  const OLDER = { url: 'https://model.invalid/g410', version: '0.1.410', sha256: '4'.repeat(64), bytes: 118 };
  const c = coordinator({ coreReady: true, aiReady: true, aiRequested: true, network: OLDER, pick: '0.1.410' });
  await c.api.startOffline();
  await c.api.refreshOffline();
  await c.api.prepareOfflineAi();
  await settle();
  assert.deepEqual(c.asked.filter(([call]) => call === 'MAHJONG_NETWORK_SAVED'), [['MAHJONG_NETWORK_SAVED', '0.1.410']]);
  assert.deepEqual(c.saves, [], 'nothing downloaded');
  // The default has nothing to record, and a pick not saved is recorded by its save.
  const d = coordinator({ coreReady: true, aiReady: true, aiRequested: true });
  await d.api.startOffline(); await d.api.refreshOffline(); await settle();
  assert.equal(d.calls.includes('MAHJONG_NETWORK_SAVED'), false);
});
