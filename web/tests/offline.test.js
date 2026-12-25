import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { createHash, webcrypto } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setImmediate } from 'node:timers/promises';
import vm from 'node:vm';
import { buildOffline, serviceWorkerTemplate } from '../scripts/offline-build.mjs';
import { hasStoredNetwork, networkCacheName, verifiedNetworkBytes } from '../src/lib/network-transfer.js';
import { networkIsStored } from '../src/lib/network-store.js';

const template = await serviceWorkerTemplate();
const sha = body => createHash('sha256').update(body).digest('hex');
const base = 'https://test.invalid/mahjong/';
const bodies = { 'index.html': '<html>Game</html>', 'app.js': 'game', 'tiles/Haku.svg': '<svg>dragon</svg>',
  'ort/runtime.wasm': 'wasm', 'ort/runtime.mjs': 'runtime' };
/** An inventory shaped as buildOffline writes one: the AI group is the
 * runtime alone, and the networks the build lists, its default first, live
 * in their bucket, kept by the page in the installation's scoped cache. */
const manifest = (files = bodies, networks = [external('weights')]) => ({ version: sha(JSON.stringify(files)),
  hasModel: true, networkCacheVersion: 2, networks,
  entries: Object.entries(files).map(([url, body]) => ({ url, hash: sha(body), bytes: Buffer.byteLength(body),
    group: url.startsWith('ort/') ? 'ai' : url.startsWith('ort-webgpu/') ? 'webgpu' : 'core' })) });
function storage() {
  const stores = new Map();
  return { stores, async open(name) {
    if (!stores.has(name)) stores.set(name, new Map());
    const entries = stores.get(name);
    return { async match(request) { return entries.get(String(request.url ?? request))?.clone(); },
      async put(request, response) { entries.set(String(request.url ?? request), response.clone()); },
      async delete(request) { return entries.delete(String(request.url ?? request)); },
      async keys() { return [...entries.keys()].map(url => new Request(url)); } };
  } };
}
/** Time that passes only when a test moves it, for every timer the worker
 * could use: a fixed cap on a download, AbortSignal.timeout included, would
 * end a slow transfer here as surely as it does in a browser. */
function testClock() {
  let now = 0, last = 0;
  const timers = new Map();
  const setTimeout = (fn, ms = 0) => { timers.set(++last, { at: now + ms, fn }); return last; };
  const clearTimeout = id => { timers.delete(id); };
  return { setTimeout, clearTimeout, now: () => now,
    AbortSignal: { timeout(ms) {
      const controller = new AbortController();
      setTimeout(() => controller.abort(new DOMException('The operation timed out.', 'TimeoutError')), ms);
      return controller.signal;
    } },
    advance(ms) {
      const end = now + ms;
      for (;;) {
        const [id, due] = [...timers].filter(([, timer]) => timer.at <= end).sort(([, a], [, b]) => a.at - b.at)[0] ?? [];
        if (!due) break;
        timers.delete(id); now = due.at; due.fn();
      }
      now = end;
    } };
}
/** Settles work while the clock moves on a second at a time, for as long as
 * it takes, and says how it settled. */
async function overTime(clock, work, seconds = 600) {
  let outcome;
  work.then(value => { outcome = { value }; }, error => { outcome = { error }; });
  for (let second = 0; second < seconds && !outcome; second++) {
    for (let turn = 0; turn < 10 && !outcome; turn++) await setImmediate();
    if (!outcome) clock.advance(1000);
  }
  assert.ok(outcome, `still running after ${seconds} s`);
  return outcome;
}
/** A body that arrives a byte at a time, one every `every` ms of the clock,
 * and fails, as a real one does, when its request is aborted. */
function trickle(body, clock, signal, every = 10000) {
  const bytes = new TextEncoder().encode(body);
  let sent = 0;
  return new Response(new ReadableStream({
    start(controller) {
      signal.addEventListener('abort', () => { try { controller.error(signal.reason); } catch { /* Closed. */ } });
    },
    pull(controller) {
      return new Promise(resolve => clock.setTimeout(() => {
        try {
          controller.enqueue(bytes.slice(sent, ++sent));
          if (sent === bytes.length) controller.close();
        } catch { /* Aborted meanwhile. */ }
        resolve();
      }, every));
    },
  }));
}
/** The worker's SHA-256, worked out at once. WebCrypto's digest finishes on the
 * thread pool, in real time, while the test clock moves on every ten turns: on
 * a busy machine a minute of test time could pass before a download's next
 * read, and a healthy transfer was then declared stalled. Worked out here, the
 * same digest settles in a microtask, so every wait in the worker is on the
 * test's clock. */
const workerCrypto = {
  getRandomValues: array => webcrypto.getRandomValues(array),
  subtle: { async digest(algorithm, data) {
    assert.equal(algorithm?.name ?? algorithm, 'SHA-256');
    const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    const hash = createHash('sha256').update(bytes).digest();
    return hash.buffer.slice(hash.byteOffset, hash.byteOffset + hash.byteLength);
  } },
};
/** `browser` is what the browser's own cache holds, by name: a request for
 * that cache alone is answered from it, or fails as fetch does, and is none
 * the server sees (`counts`). */
function worker({ files = bodies, caches = storage(), config = manifest(files), network, remote = 'weights', clock, clients = { async claim() {} }, browser = {} } = {}) {
  const events = {}, counts = new Map();
  const self = { registration: { scope: base }, clients, addEventListener: (type, fn) => events[type] = fn };
  vm.runInNewContext(template.replace('/* OFFLINE_CONFIG */ null', JSON.stringify(config)), {
    self, URL, Request, Response, Map, Set, caches, crypto: workerCrypto, AbortController, DOMException, TypeError,
    AbortSignal: clock?.AbortSignal ?? AbortSignal,
    setTimeout: clock?.setTimeout ?? setTimeout, clearTimeout: clock?.clearTimeout ?? clearTimeout,
    fetch: async (url, init) => {
      const address = new URL(url.url ?? url);
      const name = address.origin === new URL(base).origin ? address.pathname.slice('/mahjong/'.length) : address.href;
      if (init?.cache === 'only-if-cached') {
        assert.equal(init.mode, 'same-origin', 'fetch refuses any other');
        if (!(name in browser)) throw new TypeError('Failed to fetch');
        return new Response(browser[name]);
      }
      counts.set(name, (counts.get(name) ?? 0) + 1);
      if (network) return network(name, init);
      if (config.networks.some(listed => externalUrl(listed) === name)) return new Response(remote);
      return new Response(files[name], { status: name in files ? 200 : 404 });
    },
  });
  return { caches, counts, config, events, self,
    async install() { let work; events.install({ waitUntil(p) { work = p; } }); await work; },
    async activate() { let work; events.activate({ waitUntil(p) { work = p; } }); await work; },
    // version is the one the asking page's player picked, as offline.js names it.
    // `extra` adds to the message, as a page's `packing` does.
    async message(type, version, extra = {}) {
      let work, reply;
      events.message({ origin: new URL(base).origin, data: { type, version, ...extra }, ports: [{ postMessage(data) { if (!data.progress) reply = data; } }], waitUntil(p) { work = p; } });
      await work;
      if (reply.error) throw new Error(reply.error);
      return reply.value;
    },
    async get(path, method = 'GET') {
      let response;
      events.fetch({ request: new Request(new URL(path, base), { method }), respondWith(p) { response = p; } });
      return response;
    },
    /** The page itself loading: a Request that navigates only a browser can make. */
    async navigate(path) {
      let response;
      events.fetch({ request: { method: 'GET', mode: 'navigate', url: new URL(path, base).href }, respondWith(p) { response = p; } });
      return response;
    },
  };
}
const status = (w, version) => w.message('MAHJONG_STATUS', version);
const download = (w, version) => w.message('MAHJONG_PREPARE_AI', version);
/** What offline.js does once the worker has saved the runtime: the page
 * fetches, verifies and stores the network it plays (the one picked, or the
 * default) with the real transfer code, against the same Cache Storage, then
 * tells the worker it is saved. */
async function pageSaves(w, body, respond = () => new Response(body), version) {
  const network = w.config.networks.find(listed => listed.version === version) ?? w.config.networks[0];
  const previous = { caches: globalThis.caches, fetch: globalThis.fetch };
  let fetched = 0;
  globalThis.caches = w.caches;
  globalThis.fetch = async (...args) => { fetched++; return respond(...args); };
  try {
    await verifiedNetworkBytes({ url: externalUrl(network), expect: network, requireStored: true, scope: base });
  } finally { globalThis.caches = previous.caches; globalThis.fetch = previous.fetch; }
  await w.message('MAHJONG_NETWORK_SAVED', version);
  return fetched;
}
const prepareAi = async (w, body) => { await download(w); return pageSaves(w, body); };

test('offline install saves the shell and all graphics, with AI explicitly incomplete', async () => {
  const w = worker(); await w.install();
  assert.equal((await status(w)).coreReady, true);
  assert.equal((await status(w)).aiReady, false);
  assert.deepEqual([...w.counts.keys()].sort(), ['app.js', 'index.html', 'tiles/Haku.svg'], 'no runtime, no network');
  assert.equal(await (await w.get('?opponents=neural')).text(), bodies['index.html']);
  assert.equal(await (await w.get('tiles/Haku.svg')).text(), bodies['tiles/Haku.svg']);
});
test('an install takes what the page has just loaded from the browser\'s own cache, and asks the server past it for the rest and for what is another version\'s', async () => {
  const w = worker({ browser: { 'app.js': bodies['app.js'], 'index.html': '<html>Older game</html>' },
    network(name, init) { assert.equal(init.cache, 'no-store'); return new Response(bodies[name]); } });
  await w.install();
  assert.deepEqual(Object.fromEntries(w.counts), { 'index.html': 1, 'tiles/Haku.svg': 1 });
  for (const name of ['index.html', 'app.js', 'tiles/Haku.svg']) assert.equal(await (await w.get(name)).text(), bodies[name]);
});
test('all AI bytes are durable before ready; simultaneous requests share downloads', async () => {
  const files = { ...bodies, 'ort/duplicate.wasm': bodies['ort/runtime.wasm'] };
  const w = worker({ files }); await w.install();
  await Promise.all([download(w), download(w), download(w)]);
  const sum = [...w.counts].filter(([name]) => name.startsWith('ort/')).reduce((n, [, count]) => n + count, 0);
  assert.equal(sum, 2, 'the runtime module and one copy of the WASM');
  assert.equal((await status(w)).aiReady, false, 'the runtime alone is not the trained AI');
  await pageSaves(w, 'weights');
  assert.equal((await status(w)).aiReady, true);
  await download(w); assert.equal([...w.counts.values()].reduce((a, b) => a + b), 5);
});
test('a cold worker serves navigation, tiles and the runtime without ANY network, including HEAD', async () => {
  const original = worker(); await original.install(); await prepareAi(original, 'weights');
  const cold = worker({ caches: original.caches, network() { throw new Error('plane'); } });
  assert.equal((await status(cold)).aiReady, true);
  for (const [path, body] of Object.entries(bodies)) assert.equal(await (await cold.get(path)).text(), body);
  assert.equal(await (await cold.get('ort/runtime.wasm', 'HEAD')).text(), '');
  assert.equal(await (await cold.get('?launched=home-screen')).text(), bodies['index.html']);
  assert.equal(cold.counts.size, 0);
});
test('truncated or captive-portal downloads never count as AI ready and retry reuses good files', async () => {
  for (const bad of ['', 'portal!']) {
    let corrupt = true;
    const w = worker({ network: name => new Response(corrupt && name === 'ort/runtime.wasm' ? bad : bodies[name]) });
    // The network is stored already, so only the runtime stands between.
    await w.install(); await pageSaves(w, 'weights');
    await assert.rejects(download(w), /Incomplete or outdated/);
    assert.equal((await status(w)).aiReady, false);
    assert.equal((await status(w)).coreReady, true);
    corrupt = false; await download(w);
    assert.equal((await status(w)).aiReady, true);
    assert.equal(w.counts.get('ort/runtime.wasm'), 2);
    assert.equal(w.counts.get('ort/runtime.mjs'), 1);
  }
});
test('an app-only upgrade reuses every tile, the runtime and the stored network', async () => {
  const old = worker(); await old.install(); await prepareAi(old, 'weights');
  const files = { ...bodies, 'index.html': '<html>New game UI</html>' };
  const update = worker({ files, caches: old.caches }); await update.install();
  assert.equal((await status(update)).aiReady, true);
  assert.deepEqual([...update.counts.keys()], ['index.html']);
  assert.equal(await (await old.get('index.html')).text(), bodies['index.html']);
});
test('activation removes obsolete Mahjong bodies but keeps current content and metadata', async () => {
  const old = worker(); await old.install(); await prepareAi(old, 'weights');
  const files = { ...bodies, 'index.html': 'new shell', 'tiles/Haku.svg': '<svg>new dragon</svg>', 'ort/runtime.wasm': 'new wasm' };
  const update = worker({ files, caches: old.caches }); await update.install();
  const store = update.caches.stores.get('mahjong-offline-v1:/mahjong/');
  const oldHashes = [bodies['index.html'], bodies['tiles/Haku.svg'], bodies['ort/runtime.wasm']].map(sha);
  for (const hash of oldHashes) assert.equal(store.has(base + '__offline_content__/' + hash), true);
  assert.equal(update.counts.has('ort/runtime.wasm'), false, 'installation saves the game alone');
  await update.activate();
  for (const hash of oldHashes) assert.equal(store.has(base + '__offline_content__/' + hash), false);
  const core = Object.entries(files).filter(([name]) => !name.startsWith('ort/'));
  for (const [, body] of core) assert.equal(store.has(base + '__offline_content__/' + sha(body)), true);
  assert.equal(store.has(base + '__offline_meta__/ai-requested'), true);
  // The request survives the upgrade, and the new version's AI is saved on it.
  assert.equal((await status(update)).aiRequested, true);
  assert.equal((await status(update)).aiReady, false);
  await download(update);
  assert.equal(store.has(base + '__offline_content__/' + sha('new wasm')), true);
  assert.equal((await status(update)).aiReady, true);
});
test('an AI upgrade that cannot be fetched still installs the game and leaves the working version intact', async () => {
  const old = worker(); await old.install(); await prepareAi(old, 'weights');
  const files = { ...bodies, 'index.html': 'new shell', 'ort/runtime.wasm': 'new wasm' };
  const update = worker({ files, caches: old.caches, network: name => name === 'ort/runtime.wasm'
    ? new Response('', { status: 503 }) : new Response(files[name]) });
  await update.install();
  assert.equal(update.counts.has('ort/runtime.wasm'), false);
  assert.equal((await status(old)).aiReady, true);
  assert.equal(await (await old.get('ort/runtime.wasm')).text(), bodies['ort/runtime.wasm']);
  await update.activate();
  await assert.rejects(download(update), /Download failed/);
  assert.equal((await status(update)).aiReady, false);
  assert.equal((await status(update)).coreReady, true);
  assert.equal(await (await update.get('index.html')).text(), 'new shell');
});
test('cache eviction is detected and unrelated apps and unknown assets are untouched', async () => {
  const w = worker(); await w.install(); await prepareAi(w, 'weights');
  const other = await w.caches.open('plateloader'); await other.put(base + 'sentinel', new Response('keep'));
  const store = w.caches.stores.get('mahjong-offline-v1:/mahjong/');
  assert.equal((await status(w)).aiReady, true);
  store.delete(base + '__offline_content__/' + sha(bodies['ort/runtime.wasm']));
  assert.equal((await status(w)).aiReady, false);
  assert.equal(await (await other.match(base + 'sentinel')).text(), 'keep');
  assert.equal(await w.get('../plateloader/'), undefined);
  assert.equal(await w.get('missing.wasm'), undefined);
});
test('a message from another origin is not answered and changes nothing', async () => {
  const w = worker(); await w.install();
  const answers = [];
  w.events.message({ origin: 'https://elsewhere.invalid', data: { type: 'MAHJONG_PREPARE_AI' },
    ports: [{ postMessage: data => answers.push(data) }], waitUntil: work => answers.push(work) });
  await setImmediate();
  assert.deepEqual(answers, []);
  assert.equal([...w.counts.keys()].some(name => name.startsWith('ort/')), false, 'no runtime fetched');
  assert.equal((await status(w)).aiRequested, false);
});
test('a page whose saved copy is lost is the one the server holds, a newer version\'s too; no other file is', async () => {
  const lost = (w, name) => w.caches.stores.get('mahjong-offline-v1:/mahjong/').delete(base + '__offline_content__/' + sha(bodies[name]));
  // The server names the page by its folder as well.
  let site = bodies;
  const w = worker({ network(name) { if (!site) throw new TypeError('Failed to fetch'); return new Response(site[name || 'index.html'], { status: (name || 'index.html') in site ? 200 : 404 }); } });
  await w.install();
  site = { 'index.html': '<html>Newer game</html>', 'app-2.js': 'newer', 'app.js': 'another' };
  assert.equal(await (await w.navigate('')).text(), bodies['index.html'], 'saved, it is this version\'s');
  lost(w, 'index.html'); lost(w, 'app.js');
  for (const path of ['', '?mode=watch', 'index.html']) assert.equal(await (await w.navigate(path)).text(), site['index.html'], path);
  assert.equal(await w.get('app-2.js'), undefined, 'whose own files the browser asks the server for');
  assert.equal((await w.get('app.js')).status, 503, 'a file of this version is never another\'s');
  site = null;
  const offline = await w.navigate('');
  assert.equal(offline.status, 503);
  assert.match(await offline.text(), /Not saved offline/);
});
test('a file that keeps arriving is saved however long it takes; one that stops for a minute ends', async () => {
  // At 10 s a byte the white dragon takes 170 s: longer than the fixed 90 s
  // the worker once allowed, which four 3 MB tiles on a slow link outlast.
  const clock = testClock(), slow = 'tiles/Haku.svg';
  const w = worker({ clock, network: (name, init) => name === slow ? trickle(bodies[name], clock, init.signal)
    : new Response(bodies[name]) });
  assert.equal((await overTime(clock, w.install())).error, undefined);
  assert.ok(clock.now() >= 170000);
  assert.equal((await status(w)).coreReady, true);
  assert.equal(await (await w.get(slow)).text(), bodies[slow]);
  // A body that stops arriving has stalled: the attempt ends a minute after
  // its last byte, not whenever the browser gives up on the event.
  const stalls = testClock();
  const stalled = worker({ clock: stalls, network: (name, init) => name !== slow ? new Response(bodies[name])
    : new Response(new ReadableStream({ start(controller) {
      controller.enqueue(new TextEncoder().encode('<svg>'));
      init.signal.addEventListener('abort', () => controller.error(init.signal.reason));
    } })) });
  assert.match((await overTime(stalls, stalled.install())).error?.message ?? '', /Download stalled: tiles\/Haku\.svg/);
  assert.ok(stalls.now() >= 60000 && stalls.now() <= 62000, `ended at ${stalls.now()} ms`);
  assert.equal((await status(stalled)).coreReady, false);
});
test('a file the page asks for before it is saved is served however slowly it arrives', async () => {
  // The opponent's worker can load the runtime while it is still being saved.
  const clock = testClock(), slow = 'ort/runtime.wasm';
  const w = worker({ clock, network: (name, init) => name === slow ? trickle(bodies[name], clock, init.signal, 30000)
    : new Response(bodies[name]) });
  const served = await overTime(clock, w.get(slow));
  assert.ok(clock.now() >= 120000);
  assert.equal(served.value.status, 200);
  assert.equal(await served.value.text(), bodies[slow]);
});
test('a file that fails costs the attempt no other file, and the next one fetches only what is missing', async () => {
  const clock = testClock(), failing = 'tiles/Haku.svg';
  let broken = true;
  const w = worker({ clock, network: (name, init) => name === failing && broken
    ? new Response('', { status: 503 }) : trickle(bodies[name], clock, init.signal, 1000) });
  const failed = await overTime(clock, w.install());
  assert.match(failed.error?.message ?? '', /Download failed: tiles\/Haku\.svg \(HTTP 503\)/);
  // Read as the install fails: a browser abandons a failed install's worker,
  // and with it any transfer still running.
  const store = w.caches.stores.get('mahjong-offline-v1:/mahjong/');
  const others = w.config.entries.filter(entry => entry.group === 'core' && entry.url !== failing);
  for (const entry of others) assert.ok(store.has(`${base}__offline_content__/${entry.hash}`), entry.url);
  broken = false;
  assert.equal((await overTime(clock, w.install())).error, undefined);
  assert.equal((await status(w)).coreReady, true);
  assert.deepEqual(Object.fromEntries(w.counts), { 'index.html': 1, 'app.js': 1, [failing]: 2 });
});
test('quota errors cannot be misreported as successfully saved offline', async () => {
  // Each refusal names what was refused: a full device refuses the game's
  // files before it ever comes to the network. Never in the browser's own words.
  for (const [refusal, why] of [[new DOMException('Quota exceeded.', 'QuotaExceededError'), 'this device has too little free storage for it'],
    [new DOMException('Unexpected internal error.', 'UnknownError'), 'this browser would not keep it']]) {
    const caches = { async open() { return { async match() {}, async put() { throw refusal; } }; } };
    const w = worker({ caches }); await assert.rejects(w.install(), new RegExp(`^NetworkStorageError: The game is not saved offline: ${why}\\.$`));
    assert.equal((await status(w)).coreReady, false);
    await assert.rejects(download(w), new RegExp(`^Error: Trained AI is not saved offline: ${why}\\.$`));
    // The runtime, where the request for it could still be kept.
    const marked = { async open() { return { async match() {}, async put(request) {
      if (!String(request.url ?? request).includes('__offline_meta__')) throw refusal;
    } }; } };
    await assert.rejects(download(worker({ caches: marked })), new RegExp(`^Error: The AI runtime is not saved offline: ${why}\\.$`));
  }
});
test('a worker whose install fails tells its own pages why, and whether storage refused it', async () => {
  const posts = [];
  const page = url => ({ url, postMessage: data => posts.push([url, JSON.parse(JSON.stringify(data))]) });
  const clients = { async claim() {}, async matchAll(options) {
    assert.deepEqual({ ...options }, { type: 'window', includeUncontrolled: true });
    return [page(base), page(`${base}?mode=watch`), page('https://test.invalid/plateloader/')];
  } };
  // No room: storage refuses every write.
  const full = { async open() { return { async match() {}, async put() { throw new DOMException('Quota exceeded.', 'QuotaExceededError'); } }; } };
  await assert.rejects(worker({ caches: full, clients }).install(), /The game is not saved offline: this device has too little free storage for it\./);
  assert.deepEqual(posts.map(([url]) => url), [base, `${base}?mode=watch`], 'another project on the origin is not told');
  assert.deepEqual(posts[0][1], { type: 'MAHJONG_INSTALL_FAILED', error: 'The game is not saved offline: this device has too little free storage for it.', storage: true });
  // A file the server refuses is no matter of storage.
  posts.length = 0;
  const refusing = worker({ clients, network: name => new Response(bodies[name], { status: name === 'app.js' ? 503 : 200 }) });
  await assert.rejects(refusing.install(), /Download failed: app\.js \(HTTP 503\)/);
  assert.deepEqual(posts[0][1], { type: 'MAHJONG_INSTALL_FAILED', error: 'Download failed: app.js (HTTP 503)', storage: false });
  // Nor is a connection that fails, said in no browser's own words.
  const cut = worker({ clients, network(name) { if (name === 'app.js') throw new TypeError('Failed to fetch'); return new Response(bodies[name]); } });
  await assert.rejects(cut.install(), /^Error: Download failed: app\.js \(no connection\)$/);
  // An install that succeeds says nothing.
  posts.length = 0;
  await worker({ clients }).install();
  assert.deepEqual(posts, []);
});
test('a version that waits takes over only for a page that is the site\'s one window', async () => {
  let open;
  const clients = { async claim() {}, async matchAll(options) {
    assert.deepEqual({ ...options }, { type: 'window', includeUncontrolled: true });
    return open;
  } };
  const page = (id, url = base) => ({ id, url }), mine = page('mine');
  const w = worker({ clients });
  let skipped = 0;
  w.self.skipWaiting = async () => { skipped++; };
  const ask = async () => {
    let work, reply;
    w.events.message({ origin: new URL(base).origin, source: mine, data: { type: 'MAHJONG_TAKE_OVER' },
      ports: [{ postMessage(data) { reply = data; } }], waitUntil(p) { work = p; } });
    await work;
    return { ...reply };
  };
  await w.install();
  assert.equal(skipped, 0, 'never by itself');
  for (const other of [page('second'), page('watching', `${base}?mode=watch`)]) {
    open = [mine, other];
    assert.deepEqual(await ask(), { value: false });
  }
  assert.equal(skipped, 0);
  // Another project's page on the same origin is no window of this one.
  open = [mine, page('elsewhere', 'https://test.invalid/plateloader/')];
  assert.deepEqual(await ask(), { value: true });
  assert.equal(skipped, 1);
});
test('production inventory classifies the external model/runtime package', async t => {
  const root = await mkdtemp(join(tmpdir(), 'mahjong-offline-build-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const files = { 'index.html': 'game', 'assets/worker-hash.js': 'worker', 'assets/riichi_bg-hash.wasm': 'engine',
    'tiles/Back.svg': '<svg/>', 'tiles/Haku.svg': '<svg>white</svg>', 'assets/white-dragon-hash.webp': 'dragon',
    'tiles/matisse/approved/Man7.svg': '<svg>cut-out</svg>', 'tiles/matisse/placeholders/Haku.svg': '<svg>white dragon</svg>',
    'ort/0123abcd/ort-wasm-simd-threaded.wasm': 'wasm',
    'ort/0123abcd/ort-wasm-simd-threaded.mjs': 'loader', 'ort/0123abcd/memory-budget.mjs': 'memory controls' };
  for (const [path, body] of Object.entries(files)) { await mkdir(join(root, path, '..'), { recursive: true }); await writeFile(join(root, path), body); }
  // Two listed networks, the default first, as model-manifest.js lists them.
  const options = { networks: [external('weights', 3), external('older weights', 2)], runtime: 'ort/0123abcd/' };
  await assert.rejects(buildOffline(root, { networks: options.networks }), /missing the AI runtime/);
  for (const [networks, reason] of [[[], /lists no trained network/], [[{ ...external('weights', 3), version: '' }], /without a version/],
    [[external('weights', 3), { ...external('older weights', 2), version: '0.1.3' }], /two trained networks under one version/],
    [[{ ...external('weights', 3), sha256: 'not a digest' }], /SHA-256 identity/]]) {
    await assert.rejects(buildOffline(root, { ...options, networks }), reason);
  }
  const first = await buildOffline(root, options), second = await buildOffline(root, options);
  assert.deepEqual(first.networks, options.networks);
  assert.deepEqual(first, second);
  assert.equal(first.entries.length, Object.keys(files).length);
  // The trained network itself is not here: it is fetched from its bucket and
  // kept in Cache Storage, so the AI group carries only the runtime that runs it.
  assert.equal(first.entries.filter(e => e.group === 'ai').length, 3);
  assert.equal(first.hasModel, true);
  assert.equal(first.entries.some(e => e.url.endsWith('.onnx')), false);
  // Feed the generated inventory to the worker, not a hand-written approximation.
  const generated = worker({ files, config: first });
  await generated.install();
  assert.equal(generated.counts.has('ort/0123abcd/ort-wasm-simd-threaded.wasm'), false);
  await download(generated);
  assert.equal((await status(generated)).aiReady, false, 'the runtime alone is not the trained AI');
  assert.equal(await pageSaves(generated, 'weights'), 1);
  for (const listed of first.networks) assert.equal(generated.counts.has(externalUrl(listed)), false, 'the worker never fetches a network');
  assert.equal((await status(generated)).aiReady, true);
  // The other listed network is a pick of its own, saved by a page that plays it.
  assert.equal((await status(generated, '0.1.2')).aiReady, false);
  assert.equal(await pageSaves(generated, 'older weights', undefined, '0.1.2'), 1);
  assert.equal((await status(generated, '0.1.2')).aiReady, true);
  assert.equal(first.entries.filter(e => e.url.startsWith('tiles/matisse/') && e.group === 'core').length, 2);
  assert.ok((await readFile(join(root, 'sw.js'), 'utf8')).includes(JSON.stringify(first)));
});

function external(body, generation = 1) {
  return { version: `0.1.${generation}`, origin: 'https://model.invalid', object: `models/g${generation}/${sha(body)}`,
    sha256: sha(body), bytes: Buffer.byteLength(body) };
}
const externalUrl = model => `${model.origin}/${model.object}`;
/** A build that plays the network `body`, published as this generation. */
function externalWorker(body, { files = bodies, generation = 1, ...options } = {}) {
  return worker({ files, remote: body, config: manifest(files, [external(body, generation)]), ...options });
}
// Fails rather than hangs when a lifecycle event waits on the network.
function within(promise, ms = 2000) {
  let timer;
  return Promise.race([promise, new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error('The event waited on the network')), ms);
  })]).finally(() => clearTimeout(timer));
}

test('an upgrade whose network is slow or unreachable installs and activates with the game alone', async () => {
  const old = externalWorker('old weights'); await old.install(); await prepareAi(old, 'old weights');
  const files = { ...bodies, 'index.html': 'new app, new model' };
  const model = external('new weights', 2);
  // A network that never finishes: an install or activation that waited on
  // it would be abandoned by the browser, and the update never installed.
  const update = externalWorker('new weights', { generation: 2, files, caches: old.caches,
    network: name => name === externalUrl(model) ? new Response(new ReadableStream({ pull() {} }))
      : new Response(files[name] ?? '', { status: name in files ? 200 : 404 }) });
  await within(update.install());
  assert.equal(update.counts.has(externalUrl(model)), false);
  assert.equal((await status(old)).aiReady, true, 'the running version keeps its trained AI');
  assert.equal(await (await old.get('index.html')).text(), bodies['index.html']);
  await within(update.activate());
  assert.equal(update.counts.has(externalUrl(model)), false);
  // The old network is still stored, but it is not this version's.
  const after = await status(update);
  assert.equal(after.coreReady, true);
  assert.equal(after.aiReady, false);
  assert.equal(after.aiRequested, true);
  assert.equal(await (await update.get('index.html')).text(), 'new app, new model');
});

test('the page saves a new version\'s network after activation, and it then plays on a plane', async () => {
  const old = externalWorker('old weights'); await old.install(); await prepareAi(old, 'old weights');
  const files = { ...bodies, 'index.html': 'new app, new model' };
  const update = externalWorker('new weights', { generation: 2, files, caches: old.caches });
  await update.install(); await update.activate();
  assert.equal((await status(update)).aiReady, false);
  assert.equal(await prepareAi(update, 'new weights'), 1);
  assert.equal((await status(update)).aiReady, true);
  const cold = externalWorker('new weights', { generation: 2, files, caches: old.caches,
    network: () => { throw new Error('offline'); } });
  assert.equal((await status(cold)).aiReady, true);
  assert.equal(await (await cold.get('index.html')).text(), 'new app, new model');
  assert.equal(cold.counts.size, 0);
});

test('UI-only remote-model upgrades never redownload verified weights', async () => {
  const old = externalWorker('weights'); await old.install(); await prepareAi(old, 'weights');
  const update = externalWorker('weights', { files: { ...bodies, 'app.js': 'new UI only' }, caches: old.caches });
  await update.install(); await update.activate();
  assert.equal((await status(update)).aiReady, true);
  assert.deepEqual([...update.counts.keys()], ['app.js']);
});

test('remote cache tampering is not offline readiness, and a failed save keeps the old version', async () => {
  const old = externalWorker('weights'); await old.install(); await prepareAi(old, 'weights');
  const cache = await old.caches.open(networkCacheName(base));
  await cache.put(externalUrl(external('other!!', 2)), new Response('wrong!!'));
  const update = externalWorker('other!!', { generation: 2, caches: old.caches });
  await update.install();
  assert.equal((await status(update)).aiReady, false, 'an entry without a verified record is not saved');
  await download(update);
  await assert.rejects(pageSaves(update, '', () => new Response('', { status: 503 })), /could not be fetched/);
  assert.equal((await status(update)).aiReady, false);
  assert.equal(await (await old.get('index.html')).text(), bodies['index.html']);
  assert.equal((await status(old)).aiReady, true);
});

test('the worker never fetches the trained network, even for a player who asked for it', async () => {
  const w = externalWorker('weights');
  await w.install();
  await download(w);
  assert.equal((await status(w)).aiRequested, true);
  assert.equal((await status(w)).aiReady, false);
  const again = externalWorker('weights', { files: { ...bodies, 'app.js': 'next UI' }, caches: w.caches });
  await again.install(); await again.activate(); await download(again);
  for (const each of [w, again]) assert.equal(each.counts.has(externalUrl(external('weights'))), false);
  assert.equal(await pageSaves(again, 'weights'), 1);
  assert.equal((await status(again)).aiReady, true);
});

/** A build that lists these networks, its default first, each given as the
 * body it serves and the generation it was published as. */
function listingWorker(listed, { files = bodies, ...options } = {}) {
  return worker({ files, config: manifest(files, listed.map(([body, generation]) => external(body, generation))), ...options });
}
const kept = async (w, body, generation) =>
  Boolean(await (await w.caches.open(networkCacheName(base))).match(externalUrl(external(body, generation))));

test('a build that lists several networks reports on the one the page plays, and on its default without a pick', async () => {
  const w = listingWorker([['g810', 810], ['g410', 410]]);
  await w.install(); await download(w);
  // No pick, or one this build does not list, is the default. (Copied out
  // of the worker's realm to be compared.)
  for (const version of [undefined, '0.1.36', 'strong']) {
    assert.deepEqual({ ...(await status(w, version)).network },
      { url: externalUrl(external('g810', 810)), version: '0.1.810', sha256: sha('g810'), bytes: 4 }, String(version));
  }
  assert.deepEqual({ ...(await status(w, '0.1.410')).network },
    { url: externalUrl(external('g410', 410)), version: '0.1.410', sha256: sha('g410'), bytes: 4 });
  // A page that plays 410 saves 410: ready for it, and not for the default.
  assert.equal(await pageSaves(w, 'g410', undefined, '0.1.410'), 1);
  assert.equal((await status(w, '0.1.410')).aiReady, true);
  assert.equal((await status(w)).aiReady, false);
  // The runtime is shared: the default then needs its network alone.
  assert.equal(await pageSaves(w, 'g810'), 1);
  assert.equal((await status(w)).aiReady, true);
  assert.equal((await status(w, '0.1.410')).aiReady, true);
  for (const listed of w.config.networks) assert.equal(w.counts.has(externalUrl(listed)), false, 'the worker fetched no network');
});

test('the worker never deletes a network the player picked while its build lists it, though others were saved after it', async () => {
  // Saved in turn, the first is neither the current network nor the one
  // before it by the time the third is saved, which alone would cost it its
  // bytes; a player who picked it would have to download it again. The
  // worker remembers each pick a page names when it has saved it.
  const listed = [['g900', 900], ['g810', 810], ['g410', 410]];
  const w = listingWorker(listed);
  await w.install(); await w.activate(); await download(w);
  for (const [body, generation] of [...listed].reverse()) await pageSaves(w, body, undefined, `0.1.${generation}`);
  for (const [body, generation] of listed) {
    assert.equal(await kept(w, body, generation), true, `0.1.${generation}`);
    assert.equal((await status(w, `0.1.${generation}`)).aiReady, true);
  }
  // The next build lists a newer default and one of these. Until its page
  // saves that default nothing goes; then the pick it no longer lists does,
  // and the network current before stays.
  const next = listingWorker([['g1000', 1000], ['g810', 810]], { files: { ...bodies, 'app.js': 'next UI' }, caches: w.caches });
  await next.install(); await next.activate();
  for (const [body, generation] of listed) assert.equal(await kept(w, body, generation), true, `0.1.${generation} before`);
  await download(next);
  await pageSaves(next, 'g1000');
  assert.deepEqual(await Promise.all([['g1000', 1000], ['g900', 900], ['g810', 810], ['g410', 410]]
    .map(([body, generation]) => kept(next, body, generation))), [true, true, true, false]);
});

test('a former default nobody picked goes once two newer networks are saved, though the build still lists it', async () => {
  // Three builds, each with a newer default, played by a player who picks
  // nothing. Every build goes on listing the earlier defaults for a player
  // to pick, and the worker kept each one for as long: 117 MB apiece.
  const builds = [[['g810', 810], ['g410', 410]], [['g900', 900], ['g810', 810], ['g410', 410]],
    [['g1000', 1000], ['g900', 900], ['g810', 810], ['g410', 410]]];
  let w, caches;
  for (const [index, listed] of builds.entries()) {
    w = listingWorker(listed, { files: { ...bodies, 'app.js': `UI ${index}` }, ...(caches && { caches }) });
    caches = w.caches;
    await w.install(); await w.activate(); await download(w);
    await pageSaves(w, listed[0][0]);
  }
  assert.deepEqual(await Promise.all([['g1000', 1000], ['g900', 900], ['g810', 810]].map(([body, generation]) => kept(w, body, generation))),
    [true, true, false], 'the current network and the one before it');
  // It is still there to pick, and a page that plays it saves it again.
  assert.equal((await status(w, '0.1.810')).aiReady, false);
  assert.equal(await pageSaves(w, 'g810', undefined, '0.1.810'), 1);
  // Picked, it stays whatever is saved after it; the default stays too.
  assert.equal(await pageSaves(w, 'g410', undefined, '0.1.410'), 1);
  assert.equal(await pageSaves(w, 'g900', undefined, '0.1.900'), 1);
  assert.deepEqual(await Promise.all([['g1000', 1000], ['g900', 900], ['g810', 810], ['g410', 410]]
    .map(([body, generation]) => kept(w, body, generation))), [true, true, true, true]);
});

test('a waiting update answers for the network its own list gives the player\'s pick', async () => {
  const old = listingWorker([['g810', 810], ['g410', 410]]);
  await old.install(); await download(old); await pageSaves(old, 'g410', undefined, '0.1.410');
  // The next build still lists 410, behind a newer default: it answers for
  // 410, already saved, to a player who picked 410, and one who picked nothing
  // will play the new default. A build that also forgets earlier picks plays
  // its default for the first player too, which its worker cannot tell.
  const keeps = listingWorker([['g900', 900], ['g410', 410]], { files: { ...bodies, 'app.js': 'next UI' }, caches: old.caches });
  await keeps.install();
  const picked = await status(keeps, '0.1.410');
  assert.equal(picked.network.version, '0.1.410');
  assert.equal(picked.aiReady, true);
  assert.equal((await status(keeps)).network.version, '0.1.900');
  // A build that no longer lists 410 answers with its default, the network
  // its page will play for that player, which is not saved yet.
  const drops = listingWorker([['g900', 900], ['g810', 810]], { files: { ...bodies, 'app.js': 'other UI' }, caches: old.caches });
  await drops.install();
  const instead = await status(drops, '0.1.410');
  assert.equal(instead.network.version, '0.1.900');
  assert.equal(instead.aiReady, false);
});

// A packed network (network-pack.js): its digest and storedBytes the packed
// file's, here 'packed weights', and its bytes the whole file's.
const packedNetwork = (body = 'packed weights', generation = 3) => ({ ...external(body, generation), bytes: 1000,
  storedBytes: Buffer.byteLength(body), packing: 'half' });
const understands = { packing: ['half'] };

test('a packed network is named to a page that says it understands its packing, whole, and to no other', async () => {
  const half = packedNetwork();
  const w = worker({ remote: 'packed weights', config: manifest(bodies, [half, external('weights', 2)]) });
  await w.install();
  // A page of a build from before packed networks names no packing: told no
  // network, its saveUpdate has nothing to save.
  assert.equal('network' in await status(w), false);
  assert.equal('network' in await w.message('MAHJONG_STATUS', undefined, { packing: ['quarter'] }), false);
  assert.deepEqual({ ...(await w.message('MAHJONG_STATUS', undefined, understands)).network }, { url: externalUrl(half),
    version: half.version, sha256: half.sha256, bytes: 1000, packing: 'half', storedBytes: half.storedBytes });
  assert.equal('network' in await w.message('MAHJONG_PREPARE_AI', undefined, understands), true);
  // A plain network is named as before, whatever the page says.
  const plain = { ...(await status(w, '0.1.2')).network };
  assert.deepEqual(plain, { url: externalUrl(external('weights', 2)), version: '0.1.2', sha256: sha('weights'), bytes: 7 });
  assert.deepEqual({ ...(await w.message('MAHJONG_STATUS', '0.1.2', understands)).network }, plain);
});

test('a waiting update\'s packed network, saved under the identity its worker names, is stored, and one stored already is kept', async () => {
  const half = packedNetwork();
  const w = worker({ remote: 'packed weights', config: manifest(bodies, [half]) });
  await w.install();
  const { network } = await w.message('MAHJONG_STATUS', undefined, understands);
  const previous = { caches: globalThis.caches, fetch: globalThis.fetch };
  let fetched = 0;
  globalThis.caches = w.caches;
  globalThis.fetch = async () => { fetched++; return new Response('packed weights'); };
  try {
    // As saveUpdate saves it: networkBytes with the worker's identity.
    const save = () => verifiedNetworkBytes({ url: network.url, expect: network, requireStored: true, storeOnly: true, scope: base });
    assert.deepEqual(await save(), new TextEncoder().encode('packed weights'));
    assert.equal(fetched, 1);
    assert.equal(await hasStoredNetwork(externalUrl(half), half, { scope: base }), true, 'stored as the packed file it is');
    // Saved again, it is found by its record: nothing deleted, nothing fetched.
    assert.equal(await save(), null);
    assert.deepEqual(await verifiedNetworkBytes({ url: network.url, expect: network, scope: base }), new TextEncoder().encode('packed weights'));
    assert.equal(fetched, 1);
    assert.equal(await hasStoredNetwork(externalUrl(half), half, { scope: base }), true);
  } finally { globalThis.caches = previous.caches; globalThis.fetch = previous.fetch; }
});

test('the worker\'s word that a network is stored counts only with its packing, and a whole one only without', async () => {
  const half = packedNetwork(), url = externalUrl(half);
  const said = { url, version: half.version, sha256: half.sha256, bytes: half.bytes, packing: 'half', storedBytes: half.storedBytes };
  assert.equal(await networkIsStored(url, half, said), true);
  // Without its packing, or another packed size, the page reads its own record: none here.
  for (const other of [{ ...said, packing: undefined, storedBytes: undefined }, { ...said, storedBytes: 5 }]) {
    assert.equal(await networkIsStored(url, half, other), false);
  }
  const whole = { ...external('weights'), storedBytes: 6 }, wholeUrl = externalUrl(whole);
  const wholeSaid = { url: wholeUrl, version: whole.version, sha256: whole.sha256, bytes: whole.bytes };
  assert.equal(await networkIsStored(wholeUrl, whole, wholeSaid), true, 'a whole network as before: its storedBytes is the gzip size, never said');
  assert.equal(await networkIsStored(wholeUrl, whole, { ...wholeSaid, packing: 'half', storedBytes: 6 }), false);
});

test('the WebGPU runtime is saved the first time a page fetches it, never with the AI package, and ready offline after', async () => {
  const files = { ...bodies, 'ort-webgpu/ort.min.mjs': 'gpu runtime', 'ort-webgpu/ort-wasm-simd-threaded.jsep.wasm': 'gpu wasm' };
  const config = manifest(files);
  assert.deepEqual(config.entries.filter(entry => entry.group === 'webgpu').map(entry => entry.url),
    ['ort-webgpu/ort.min.mjs', 'ort-webgpu/ort-wasm-simd-threaded.jsep.wasm']);
  const w = worker({ files, config });
  await w.install();
  await prepareAi(w, 'weights');
  // Neither the game nor the AI package waits for it, and neither fetched it.
  assert.deepEqual(await status(w).then(({ coreReady, aiReady }) => ({ coreReady, aiReady })), { coreReady: true, aiReady: true });
  assert.equal([...w.counts.keys()].some(name => name.startsWith('ort-webgpu/')), false, 'no player downloads it for offline play');
  // A page that plays on the card fetches it, and it is saved, checked.
  assert.equal(await (await w.get('ort-webgpu/ort.min.mjs')).text(), 'gpu runtime');
  const cold = worker({ files, config, caches: w.caches, network() { throw new Error('plane'); } });
  assert.equal(await (await cold.get('ort-webgpu/ort.min.mjs')).text(), 'gpu runtime');
  // One never fetched is not there offline, and the page plays on WebAssembly.
  assert.equal((await cold.get('ort-webgpu/ort-wasm-simd-threaded.jsep.wasm')).status, 503);
  assert.deepEqual(await status(cold).then(({ coreReady, aiReady }) => ({ coreReady, aiReady })), { coreReady: true, aiReady: true });
  // A build with another runtime installs without fetching it, lets the old one go when it takes over, megabytes
  // nothing would read again, and saves its own when a page first fetches it.
  const store = w.caches.stores.get('mahjong-offline-v1:/mahjong/');
  assert.equal(store.has(base + '__offline_content__/' + sha('gpu runtime')), true);
  const newer = { ...files, 'ort-webgpu/ort.min.mjs': 'gpu runtime, the next' };
  const update = worker({ files: newer, caches: w.caches });
  await update.install();
  assert.equal([...update.counts.keys()].some(name => name.startsWith('ort-webgpu/')), false);
  assert.equal(store.has(base + '__offline_content__/' + sha('gpu runtime')), true, 'the page still open may read it');
  await update.activate();
  assert.equal(store.has(base + '__offline_content__/' + sha('gpu runtime')), false);
  assert.equal(await (await update.get('ort-webgpu/ort.min.mjs')).text(), 'gpu runtime, the next');
  assert.equal(store.has(base + '__offline_content__/' + sha('gpu runtime, the next')), true);
});
