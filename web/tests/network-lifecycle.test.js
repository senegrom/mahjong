import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { createHash, webcrypto } from 'node:crypto';
import { serviceWorkerTemplate } from '../scripts/offline-build.mjs';
import { networkCacheName, verifiedNetworkBytes } from '../src/lib/network-transfer.js';
import { cacheStorage } from './fixtures/cache-storage.js';

const template = await serviceWorkerTemplate();
const scope = 'https://test.invalid/mahjong/';
const digest = body => createHash('sha256').update(body).digest('hex');
const address = request => String(request.url ?? request);
function cacheStorageFixture() {
  const stores = new Map();
  return { async open(name) {
    if (!stores.has(name)) {
      const entries = new Map();
      stores.set(name, {
        async match(key) { return entries.get(address(key))?.clone(); },
        async put(key, value) { entries.set(address(key), value.clone()); },
        async delete(key) { return entries.delete(address(key)); },
        async keys() { return [...entries.keys()].map(url => new Request(url)); },
      });
    }
    return stores.get(name);
  } };
}
function worker(caches, generation, { broken = false, more = {} } = {}) {
  const events = {}, calls = [];
  const body = `weights-${generation}`, url = `https://model.invalid/g${generation}`;
  const files = { 'index.html': `shell-${generation}`, 'ort/runtime.wasm': 'runtime', ...more };
  // Each version lists one network, the default its page plays.
  const network = { version: `0.1.${generation}`, origin: 'https://model.invalid', object: `g${generation}`, bytes: body.length, sha256: digest(body) };
  const config = { version: String(generation), hasModel: true, networkCacheVersion: 2, networks: [network],
    entries: Object.entries(files).map(([url, body]) => ({ url, bytes: body.length, hash: digest(body), group: url.startsWith('ort/') ? 'ai' : 'core' })) };
  const registration = { scope, installing: null, waiting: null };
  vm.runInNewContext(template.replace('/* OFFLINE_CONFIG */ null', JSON.stringify(config)), {
    self: { registration, clients: { async claim() {} }, addEventListener(type, body) { events[type] = body; } },
    URL, Request, Response, caches, crypto: webcrypto, AbortController, AbortSignal, DOMException, setTimeout, clearTimeout,
    fetch: async request => {
      const name = String(request); calls.push(name);
      const relative = name.slice(scope.length);
      return new Response(files[relative], { status: relative in files ? 200 : 404 });
    },
  });
  async function event(name) { let pending; events[name]({ waitUntil(value) { pending = value; } }); await pending; }
  async function message(type, more = {}) {
    let pending, reply;
    events.message({ origin: new URL(scope).origin, data: { type, ...more }, ports: [{ postMessage(value) { if (!value.progress) reply = value; } }], waitUntil(value) { pending = value; } });
    await pending;
    if (reply.error) throw new Error(reply.error);
    return reply.value;
  }
  // The page's part (offline.js): fetch, verify and store the network with the
  // real transfer code against the same Cache Storage. This runs outside the
  // worker, which is never asked to fetch it.
  async function save() {
    const previous = { caches: globalThis.caches, fetch: globalThis.fetch };
    globalThis.caches = caches;
    globalThis.fetch = async request => { calls.push(`page:${request}`); return new Response(broken ? 'wrong bytes' : body); };
    try { await verifiedNetworkBytes({ url, expect: network, requireStored: true, scope }); }
    finally { globalThis.caches = previous.caches; globalThis.fetch = previous.fetch; }
  }
  return { url, network, config, calls, registration, install: () => event('install'), activate: () => event('activate'), save,
    download: async () => { await message('MAHJONG_PREPARE_AI'); await save(); return message('MAHJONG_NETWORK_SAVED'); },
    saved: () => message('MAHJONG_NETWORK_SAVED'), status: () => message('MAHJONG_STATUS'), makeRoom: more => message('MAHJONG_MAKE_ROOM', { url, bytes: body.length, ...more }) };
}

test('the active worker keeps its network and the previous one, pruning after a save or an activation', async () => {
  const caches = cacheStorageFixture(), cache = await caches.open(networkCacheName(scope));
  const first = worker(caches, 1); await first.install(); await first.activate(); await first.download();
  const second = worker(caches, 2); await second.install(); await second.activate(); await second.download();
  const third = worker(caches, 3); await third.install();
  assert.ok(await cache.match(first.url), 'installation cannot remove the previous retained model');
  assert.ok(await cache.match(second.url), 'active model survives installation');
  await third.activate();
  assert.ok(await cache.match(first.url), 'activating before the new network is saved removes nothing');
  assert.equal((await third.status()).aiReady, false, 'the previous network is never reported as this version\'s');
  await third.download();
  assert.equal(await cache.match(first.url), undefined);
  assert.ok(await cache.match(second.url)); assert.ok(await cache.match(third.url));
  const status = await third.status();
  assert.equal(status.aiReady, true);
  assert.deepEqual(JSON.parse(JSON.stringify(status.network)),
    { url: third.url, version: third.network.version, sha256: third.network.sha256, bytes: third.network.bytes });
  for (const w of [first, second, third]) {
    assert.deepEqual(w.calls.filter(call => call.includes('model.invalid')), [`page:${w.url}`], 'only the page fetches the network');
  }
});

test('a version that takes over while a newer one is saved or waits leaves it every file', async () => {
  const caches = cacheStorageFixture();
  const first = worker(caches, 1); await first.install(); await first.activate();
  const second = worker(caches, 2); await second.install();
  const third = worker(caches, 3); await third.install();
  const ready = async w => (await w.status()).coreReady;
  for (const state of ['installing', 'waiting']) {
    Object.assign(second.registration, { installing: null, waiting: null, [state]: {} });
    await second.activate();
    assert.equal(await ready(second), true, state); assert.equal(await ready(third), true, state);
  }
  // With nothing newer on its way, only its own files stay.
  await third.activate();
  assert.deepEqual([await ready(first), await ready(second), await ready(third)], [false, false, true]);
});

test('a network saved while its version waits becomes current at activation', async () => {
  const caches = cacheStorageFixture(), cache = await caches.open(networkCacheName(scope));
  for (const n of [1, 2]) { const w = worker(caches, n); await w.install(); await w.activate(); await w.download(); }
  const third = worker(caches, 3); await third.install();
  // The running version's page saves the waiting update's runtime and network.
  third.registration.waiting = {};
  await third.download();
  assert.ok(await cache.match('https://model.invalid/g1'), 'nothing is pruned while an update waits');
  third.registration.waiting = null;
  await third.activate();
  assert.equal(await cache.match('https://model.invalid/g1'), undefined);
  assert.ok(await cache.match('https://model.invalid/g2'));
  assert.ok(await cache.match(third.url));
  assert.equal((await third.status()).aiReady, true);
});

test('failed model upgrade cannot replace retention metadata or remove working models', async () => {
  const caches = cacheStorageFixture(), cache = await caches.open(networkCacheName(scope));
  for (const n of [1, 2]) { const w = worker(caches, n); await w.install(); await w.activate(); await w.download(); }
  const key = new URL('__network_retention__', scope), before = await (await cache.match(key)).text();
  const bad = worker(caches, 3, { broken: true });
  await bad.install(); await bad.activate();
  await assert.rejects(bad.download(), /byte|built for/);
  await bad.saved();
  assert.equal(await (await cache.match(key)).text(), before);
  assert.ok(await cache.match('https://model.invalid/g1'));
  assert.ok(await cache.match('https://model.invalid/g2'));
  assert.equal(await cache.match(bad.url), undefined);
  assert.equal((await bad.status()).aiReady, false);
});

test('asked to make room, the worker lets every network but the one named go, not while a newer version installs or waits, and nothing without a name', async () => {
  const caches = cacheStorageFixture(), cache = await caches.open(networkCacheName(scope));
  for (const n of [1, 2]) { const w = worker(caches, n); await w.install(); await w.activate(); await w.download(); }
  const third = worker(caches, 3); await third.install(); await third.activate();
  const held = async () => (await cache.keys()).map(key => key.url).filter(url => url.startsWith('https://model.')), both = await held();
  assert.equal(both.length, 2);
  for (const state of ['installing', 'waiting']) {
    third.registration[state] = {};
    assert.equal(await third.makeRoom(), false, state);
    third.registration[state] = null;
  }
  for (const wrong of [{ url: undefined }, { url: '' }, { bytes: undefined }, { bytes: 0 }]) assert.equal(await third.makeRoom(wrong), false, JSON.stringify(wrong));
  assert.deepEqual(await held(), both);
  assert.equal(await third.makeRoom(), true);
  assert.deepEqual(await held(), []);
  assert.equal(await third.makeRoom(), false, 'nothing is left to go');
});

test('a new version\'s files take the room of what is kept of a cut-off download, from its last piece on and no more than they need, and never a network\'s', async () => {
  // Writes that began within a few milliseconds end at once: the files are refused together.
  let due = null;
  const writing = () => (due ??= new Promise(done => setTimeout(() => { due = null; done(); }, 5)));
  const caches = cacheStorage({ room: 1000, writing }), cache = await caches.open(networkCacheName(scope));
  const first = worker(caches, 1); await first.install(); await first.activate(); await first.download();
  const networks = () => caches.held(networkCacheName(scope)).filter(url => url.startsWith('https://model.'));
  // Written in this order, as by two downloads.
  const pieces = [0, 1, 2].map(index => `https://model.invalid/g2?piece=${index}`);
  for (const index of [1, 2, 0]) await cache.put(pieces[index], new Response(new Uint8Array(40)));
  caches.room = caches.used() + 2;
  // Its four files are all refused at once, and one piece holds them.
  const second = worker(caches, 2, { more: { 'a.js': 'a', 'b.js': 'bb', 'c.js': 'ccc' } }); await second.install();
  assert.deepEqual([(await second.status()).coreReady, networks().sort()], [true, [first.url, pieces[0], pieces[1]].sort()]);
  // A larger one takes as many as it has to.
  caches.room = caches.used() + 2;
  const third = worker(caches, 3, { more: { 'a.js': 'a'.repeat(60) } }); await third.install();
  assert.deepEqual([(await third.status()).coreReady, networks()], [true, [first.url]]);
  // With nothing of that kind left it is refused as before, and the network that plays stays.
  caches.room = caches.used() + 2;
  const fourth = worker(caches, 4);
  await assert.rejects(fourth.install(), /The game is not saved offline: this device has too little free storage for it\./);
  assert.deepEqual(networks(), [first.url]);
  // That is not its last word: the next piece's room is taken again.
  caches.room = 1000;
  await cache.put(pieces[0], new Response(new Uint8Array(40)));
  caches.room = caches.used() + 2;
  await fourth.install();
  assert.deepEqual([(await fourth.status()).coreReady, networks()], [true, [first.url]]);
  // Only for the game: beside the runtime, which without its network is of no use, they stay.
  const other = cacheStorage({ room: 1000 }), bare = worker(other, 1); await bare.install(); await bare.activate();
  await (await other.open(networkCacheName(scope))).put(pieces[0], new Response(new Uint8Array(10)));
  other.room = other.used() + 'requested'.length;
  await assert.rejects(bare.download(), /The AI runtime is not saved offline/);
  assert.ok(other.held(networkCacheName(scope)).includes(pieces[0]));
});

test('activation skips model pruning while a newer registration is waiting', async () => {
  const caches = cacheStorageFixture(), cache = await caches.open(networkCacheName(scope));
  for (const n of [1, 2]) { const w = worker(caches, n); await w.install(); await w.activate(); await w.download(); }
  const third = worker(caches, 3); await third.install(); await third.save();
  third.registration.waiting = {};
  await third.activate();
  await third.saved();
  assert.ok(await cache.match('https://model.invalid/g1'));
  assert.ok(await cache.match('https://model.invalid/g2'));
  assert.ok(await cache.match(third.url));
});
