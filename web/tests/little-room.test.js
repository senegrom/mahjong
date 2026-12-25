/** A device with little room for the trained network: the page's real
 * offline.js on the real transfer and the real service worker, over one
 * storage that refuses what does not fit, through releases and visits. What
 * is counted is what a player pays for: whole downloads. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { setImmediate } from 'node:timers/promises';
import vm from 'node:vm';
import { serviceWorkerTemplate } from '../scripts/offline-build.mjs';
import { bytesBeside, heldBytes, storageError } from '../src/lib/network-cache.js';
import { hasStoredNetwork, networkCacheName, verifiedNetworkBytes } from '../src/lib/network-transfer.js';
import { CANNOT_RUN } from '../src/lib/trained-support.js';
import { cacheStorage } from './fixtures/cache-storage.js';
import { loadModule } from './fixtures/load-module.js';

const template = await serviceWorkerTemplate(), scope = 'https://test.invalid/mahjong/', script = `${scope}sw.js`;
const sha = body => createHash('sha256').update(body).digest('hex');
/** A packed network of `size` bytes, and what the build lists of it. */
function network(generation, size = 5000) {
  const body = Buffer.alloc(size, `the weights of ${generation}, `), sha256 = sha(body), object = `models/g${generation}/${sha256}`;
  return { body, version: `0.1.${generation}`, origin: 'https://model.invalid', object, url: `https://model.invalid/${object}`, sha256, bytes: 2 * size, storedBytes: size, packing: 'half' };
}
const listed = ({ body: _body, url: _url, ...entry }) => entry;
/** SHA-256 worked out at once: WebCrypto's finishes on the thread pool, whenever that has time (offline.test.js). */
const digest = async (_algorithm, data) => { const hash = createHash('sha256').update(new Uint8Array(data.buffer ?? data)).digest(); return hash.buffer.slice(hash.byteOffset, hash.byteOffset + hash.byteLength); };

/** One device: its storage, `room` bytes of it in all, and its browser's
 * registration. The game takes some 40 bytes of the room, the runtime 7, the
 * worker's record of networks up to 500. */
function device(t, room) {
  // Whatever happens on the device counts, so that a visit can be let run until nothing does any more.
  let happened = 0;
  const caches = cacheStorage({ room, writing: () => { happened++; } }), downloads = [], kept = new Map();
  const host = { offline: false, breaksAt: Infinity };
  const settle = async () => {
    for (let quiet = 0, last = happened; quiet < 60; quiet++) { await setImmediate(); if (happened !== last) { last = happened; quiet = 0; } }
  };
  t.mock.method(crypto.subtle, 'digest', digest);
  const registration = Object.assign(new EventTarget(), { scope, active: null, waiting: null, installing: null, async update() {} });
  const container = Object.assign(new EventTarget(), { controller: null, getRegistration: async () => (registration.active ? registration : undefined),
    register: async () => { throw new Error('the first release is published by the test'); } });
  const before = { caches: globalThis.caches, fetch: globalThis.fetch };
  Object.assign(globalThis, { caches, fetch: async (address, init) => {
    const body = networks.get(String(address)), from = Number(/^bytes=(\d+)-$/.exec(init?.headers?.get('Range') ?? '')?.[1] ?? 0);
    if (host.offline || !body) throw new TypeError('Failed to fetch');
    downloads.push(String(address).split('/')[4]);
    let at = from;
    return new Response(new ReadableStream({ pull(controller) {
      happened++;
      if (at >= host.breaksAt) { controller.error(new TypeError('network error')); return; }
      if (at >= body.length) { controller.close(); return; }
      controller.enqueue(body.subarray(at, at += 500));
    } }, { highWaterMark: 0 }), from ? { status: 206, headers: { 'Content-Range': `bytes ${from}-${body.length - 1}/${body.length}` } } : {});
  } });
  Object.defineProperty(globalThis.navigator, 'locks', { configurable: true, value: undefined });
  t.after(() => { delete globalThis.navigator.locks; for (const [name, value] of Object.entries(before)) if (value === undefined) delete globalThis[name]; else globalThis[name] = value; });
  const networks = new Map();
  /** The real service worker of a release that lists these networks, its default first, as the browser starts it. */
  function serviceWorker(release, list) {
    const files = { 'index.html': `<html>release ${release}</html>`, 'app.js': 'game', 'ort/runtime.wasm': 'runtime' }, events = {};
    const config = { version: String(release), hasModel: true, networkCacheVersion: 2, networks: list.map(listed),
      entries: Object.entries(files).map(([url, body]) => ({ url, bytes: body.length, hash: sha(body), group: url.startsWith('ort/') ? 'ai' : 'core' })) };
    const worker = Object.assign(new EventTarget(), { scriptURL: script, state: 'parsed',
      postMessage(data, [port]) { happened++; events.message({ origin: new URL(scope).origin, data, source: null, ports: [port], waitUntil: work => void work.finally(() => port.close()) }); },
      event(name) { let work; events[name]({ waitUntil(value) { work = value; } }); return work; } });
    vm.runInNewContext(template.replace('/* OFFLINE_CONFIG */ null', JSON.stringify(config)), {
      self: { registration, clients: { async claim() {}, async matchAll() { return []; } }, addEventListener: (type, listener) => { events[type] = listener; } },
      URL, Request, Response, Uint8Array, caches, crypto: { subtle: { digest } }, AbortController, DOMException, TypeError, setTimeout, clearTimeout,
      fetch: async (address, init) => { if (init?.cache === 'only-if-cached') throw new TypeError('Failed to fetch'); return new Response(files[String(address).slice(scope.length)]); } });
    for (const each of list) networks.set(each.url, each.body);
    return worker;
  }
  async function activate(worker) {
    if (registration.active) registration.active.state = 'redundant';
    Object.assign(registration, { active: worker, waiting: null });
    await worker.event('activate');
    worker.state = 'activated';
    container.controller = worker;
  }
  let release = 0;
  /** Publishes a release: installed beside the one that runs, it waits, or runs where it is the first. */
  async function publish(...list) {
    const worker = serviceWorker(++release, list);
    worker.list = list;
    await worker.event('install');
    worker.state = 'installed';
    if (registration.active) registration.waiting = worker; else await activate(worker);
  }
  /** The player takes the version that waits, or has closed every window. */
  const takeOver = () => activate(registration.waiting);
  /** A visit: the running release's page, its player with that `pick`. The host's estimate is Chrome's, ten gigabytes whatever is so, or an `honest` one. */
  async function visit({ pick, honest = false } = {}) {
    const list = registration.active.list, own = list.find(each => each.version === pick) ?? list[0], from = downloads.length;
    const navigator = { onLine: true, serviceWorker: container, storage: { estimate: async () => (honest ? { quota: caches.room, usage: caches.used() } : { quota: 1e10 + caches.used(), usage: caches.used() }) } };
    const api = loadModule('offline.js', { document: { baseURI: scope }, navigator, URL, MessageChannel, setTimeout, clearTimeout, clearInterval, caches, isSecureContext: true,
      localStorage: { getItem: key => kept.get(key) ?? null, setItem: (key, value) => { kept.set(key, String(value)); }, removeItem: key => { kept.delete(key); } },
      deadline: (ms, over) => setTimeout(over, ms).unref(), awakeFor: (ms, over) => setTimeout(over, ms).unref(), bytesBeside, heldBytes, storageError, RUNS_TRAINED: true, CANNOT_RUN,
      networkUrl: each => `${each.origin}/${each.object}`, playedNetwork: () => own, pickedVersion: () => (own.version === pick ? pick : undefined),
      networkIsStored: (url = own.url, expect = own) => hasStoredNetwork(url, expect, { scope }),
      networkBytes: ({ url, expect, ...options }) => verifiedNetworkBytes({ url, expect, scope, pieceBytes: 1000, timeouts: { pauseMs: 1 }, ...options }),
    }, ['startOffline', 'refreshOffline', 'prepareOfflineAi', 'prepareNetwork', 'watchOffline'], { 'import.meta.env.DEV': 'false' });
    let state;
    api.watchOffline(value => { state = value; happened++; });
    await api.startOffline();
    await settle();
    return { api, state: () => state, downloads: () => downloads.slice(from) };
  }
  const has = async each => hasStoredNetwork(each.url, each, { scope });
  return { caches, host, kept, registration, publish, takeOver, visit, settle, has, held: () => caches.held(networkCacheName(scope)).filter(url => url.startsWith('https://model.')) };
}
const ready = visit => [visit.state().aiReady, visit.state().network];
const REFUSED = /^The network is not saved offline: this device has too little free storage for it\. Online play is still available\.$/;

test('a release with a new default network leaves Trained AI playing offline on a device that holds one network and not two', async t => {
  // The new one of the old one's size, larger by what is still free, and smaller.
  for (const size of [5000, 5600, 4000]) await t.test(`${size} bytes`, async t => {
    const old = network(1), next = network(2, size), d = device(t, 7000);
    await d.publish(old);
    const first = await d.visit();
    await first.api.prepareOfflineAi({ byPlayer: true });
    assert.deepEqual(ready(first), [true, 'ready']);
    // The release waits: its network does not take the room of the one being played.
    await d.publish(next, old);
    const meanwhile = await d.visit();
    assert.equal(meanwhile.state().updateReady, true);
    assert.deepEqual([ready(meanwhile), d.held()], [[true, 'ready'], [old.url]]);
    // Taken, it saves its own by itself, in the old one's place, and later visits download nothing.
    await d.takeOver();
    const taken = await d.visit();
    assert.deepEqual(taken.downloads(), ['g2']);
    assert.deepEqual([ready(taken), taken.state().phase, d.held()], [[true, 'ready'], 'ready', [next.url]]);
    for (let visits = 0; visits < 2; visits++) assert.deepEqual((await d.visit()).downloads(), []);
  });
});

test('room that is counted only a moment after the old network went is waited for', async t => {
  const old = network(1), next = network(2), d = device(t, 7000);
  await d.publish(old);
  await (await d.visit()).api.prepareOfflineAi({ byPlayer: true });
  // Another reader has the old one open, as Chrome's cache counts it, for a while after it has gone.
  const open = await (await d.caches.open(networkCacheName(scope))).match(old.url), refusals = d.caches.refusals;
  await d.publish(next, old);
  await d.takeOver();
  const visit = d.visit();
  for (let turn = 0; turn < 5000 && d.caches.refusals < refusals + 4; turn++) await setImmediate();
  assert.deepEqual(d.held(), [], 'the old one has gone, and the new one is refused still');
  await open.body.cancel();
  await visit;
  for (let turn = 0; turn < 200 && !d.held().length; turn++) await new Promise(done => setTimeout(done, 1));
  await d.settle();
  assert.deepEqual(d.held(), [next.url]);
});

test('a network still refused with room made for it is tried again at the next visit, which has that room', async t => {
  const old = network(1), next = network(2), d = device(t, 7000);
  await d.publish(old);
  await (await d.visit()).api.prepareOfflineAi({ byPlayer: true });
  const open = await (await d.caches.open(networkCacheName(scope))).match(old.url);
  await d.publish(next, old);
  await d.takeOver();
  const refused = await d.visit();
  for (let tries = 0; tries < 200 && refused.state().phase === 'ai'; tries++) { await new Promise(done => setTimeout(done, 5)); await d.settle(); }
  assert.deepEqual([refused.state().phase, d.held()], ['incomplete', []]);
  await open.body.cancel();
  const later = await d.visit();
  assert.deepEqual([later.downloads(), ready(later), d.held()], [['g2'], [true, 'ready'], [next.url]]);
});

test('a pick of an earlier version, which the page forgot and the worker\'s record still holds, goes for the new default too', async t => {
  const old = network(1), pick = network(2), next = network(3), d = device(t, 7000);
  await d.publish(old, pick);
  await (await d.visit({ pick: pick.version })).api.prepareOfflineAi({ byPlayer: true });
  assert.deepEqual(d.held(), [pick.url]);
  await d.publish(next, old, pick);
  await d.takeOver();
  const taken = await d.visit();
  assert.deepEqual([ready(taken), d.held()], [[true, 'ready'], [next.url]]);
  // The record itself is the worker's, and goes on as after any save.
  const record = await (await d.caches.open(networkCacheName(scope))).match(new URL('__network_retention__', scope).href);
  assert.deepEqual(await record.json(), { current: next.url, previous: pick.url, picked: [pick.url] });
});

test('two windows that play different networks do not take the room from each other by turns: the last pick keeps it, but for the player\'s press', async t => {
  const one = network(1), two = network(2), d = device(t, 7000);
  await d.publish(one, two);
  const first = await d.visit();
  await first.api.prepareOfflineAi({ byPlayer: true });
  assert.deepEqual([ready(first), d.held()], [[true, 'ready'], [one.url]]);
  // The other is picked in a second window, and saved in the first one's place.
  const second = await d.visit({ pick: two.version });
  assert.deepEqual([second.downloads(), ready(second), d.held()], [['g2'], [true, 'ready'], [two.url]]);
  // Either looked at again, or dealt a new game: nothing is downloaded any more.
  const goOn = async () => { for (const each of [first, second, first]) { await each.api.refreshOffline(); await d.settle(); await each.api.prepareOfflineAi().catch(() => {}); await d.settle(); } };
  await goOn();
  assert.deepEqual([second.downloads(), d.held(), ready(first), ready(second)], [['g2'], [two.url], [false, 'refused'], [true, 'ready']]);
  assert.match(first.state().warning, REFUSED);
  // At the player's word it is, and then the second leaves it be.
  await first.api.prepareOfflineAi({ byPlayer: true });
  await goOn();
  assert.deepEqual([second.downloads(), d.held(), ready(first), ready(second)], [['g2', 'g1'], [one.url], [true, 'ready'], [false, 'refused']]);
  // A page that loads plays what is picked then, and saves it as ever.
  const next = await d.visit({ pick: two.version });
  assert.deepEqual([next.downloads(), ready(next), d.held()], [['g2'], [true, 'ready'], [two.url]]);
});

test('a network that would not fit all the same takes no other\'s place, and neither does any on a device that is full', async t => {
  await t.test('larger than the device has', async t => {
    const old = network(1), next = network(2, 9000), d = device(t, 7000);
    await d.publish(old);
    await (await d.visit()).api.prepareOfflineAi({ byPlayer: true });
    await d.publish(next, old);
    await d.takeOver();
    const taken = await d.visit();
    assert.deepEqual([ready(taken), taken.state().phase, d.held()], [[false, 'refused'], 'incomplete', [old.url]]);
    assert.match(taken.state().warning, REFUSED);
    // The old one still plays for a player who picks it.
    assert.deepEqual(ready(await d.visit({ pick: old.version })), [true, 'ready']);
  });
  await t.test('full', async t => {
    // Something else on the phone took what was left: not a byte more is written, whatever goes.
    const old = network(1), next = network(2), d = device(t, 7000);
    await d.publish(old);
    await (await d.visit()).api.prepareOfflineAi({ byPlayer: true });
    await d.publish(next, old);
    await d.takeOver();
    d.caches.room = d.caches.used();
    assert.deepEqual([ready(await d.visit()), d.held()], [[false, 'refused'], [old.url]]);
  });
});

test('nothing goes while a newer version waits, nor before the new network has arrived', async t => {
  const old = network(1), next = network(2), d = device(t, 7000);
  await d.publish(old);
  await (await d.visit()).api.prepareOfflineAi({ byPlayer: true });
  await d.publish(next, old);
  await d.takeOver();
  // The connection breaks in the middle, for good: the old one is still there, and still plays where it is picked.
  Object.assign(d.host, { breaksAt: 2500 });
  const broken = await d.visit();
  for (let tries = 0; tries < 20 && broken.state().phase === 'ai'; tries++) { d.host.offline = true; await new Promise(done => setTimeout(done, 10)); }
  assert.equal(broken.state().phase, 'incomplete');
  assert.equal(await d.has(old), true);
  Object.assign(d.host, { breaksAt: Infinity, offline: false });
  // A newer version waits, whose page may play any of them.
  await d.publish(network(3), next, old);
  const waits = await d.visit();
  assert.equal(await d.has(old), true);
  assert.equal(waits.state().network, 'refused');
});

test('a network storage refused is downloaded for it once, not at every visit: the player\'s press asks again, and once it is stored nothing is remembered', async t => {
  // Too little room for the network, and nothing stored that could go for it. The player met the default Trained table once, and plays Club since.
  const only = network(1), d = device(t, 4000);
  await d.publish(only);
  const first = await d.visit();
  await first.api.prepareNetwork();
  await d.settle();
  assert.deepEqual([first.downloads(), ready(first)], [['g1'], [false, 'ready']], 'the opponents play from its bytes');
  for (let visits = 0; visits < 3; visits++) {
    const later = await d.visit();
    assert.deepEqual([later.downloads(), later.state().network, later.state().phase], [[], 'refused', 'incomplete']);
    assert.match(later.state().warning, REFUSED, 'and why it is not saved is said as before');
  }
  // A Trained opponent is left to its own worker, which fetches it as where nothing can be saved.
  const asked = await d.visit();
  assert.equal(await asked.api.prepareNetwork(), null);
  assert.deepEqual(asked.downloads(), []);
  // Nor for a release that plays the same network, waiting or taken.
  await d.publish(only, network(2));
  const waits = await d.visit();
  assert.deepEqual([waits.downloads(), waits.state().updateReady], [[], true]);
  // Not even where the game itself lost a file that storage will not take back.
  const files = await d.caches.open('mahjong-offline-v1:/mahjong/'), lost = (await files.keys()).find(({ url }) => url.includes('__offline_content__'));
  const file = await files.match(lost), room = d.caches.room;
  await files.delete(lost);
  d.caches.room = d.caches.used() + 10;
  const short = await d.visit();
  assert.deepEqual([short.downloads(), short.state().coreReady, short.state().updateReady], [[], false, true]);
  d.caches.room = room;
  await files.put(lost, file);
  await d.takeOver();
  assert.deepEqual((await d.visit()).downloads(), []);
  // Room has been made since: the page cannot know, and the player's press tries.
  d.caches.room = 8000;
  assert.deepEqual((await d.visit()).downloads(), []);
  const pressed = await d.visit();
  await pressed.api.prepareOfflineAi({ byPlayer: true });
  assert.deepEqual([pressed.downloads(), ready(pressed)], [['g1'], [true, 'ready']]);
  // Lost since, as where the browser evicts it, it is saved again by itself,
  // also by a page that has had it all along: no other has taken its place.
  const networks = await d.caches.open(networkCacheName(scope));
  await networks.delete(only.url);
  const open = await d.visit();
  assert.deepEqual([open.downloads(), await d.has(only)], [['g1'], true]);
  await networks.delete(only.url);
  await open.api.prepareOfflineAi();
  assert.deepEqual([open.downloads(), ready(open)], [['g1', 'g1'], [true, 'ready']]);
});

test('a refused network that the opponents\' worker could store since is found so, saved whole and no longer said to be refused', async t => {
  const only = network(1), d = device(t, 4000);
  await d.publish(only);
  await (await d.visit()).api.prepareNetwork();
  await d.settle();
  d.caches.room = 8000;
  await verifiedNetworkBytes({ url: only.url, expect: only, scope });
  const next = await d.visit();
  assert.deepEqual([next.downloads(), ready(next), next.state().phase], [[], [true, 'ready'], 'ready']);
  assert.equal(JSON.parse(d.kept.get('riichi.trained.refused.v1')).own, undefined);
});

test('a waiting version\'s network storage refused is not downloaded at every load of the page that runs, and its own page tries it afresh', async t => {
  const old = network(1), next = network(2), d = device(t, 7000);
  await d.publish(old);
  await (await d.visit()).api.prepareOfflineAi({ byPlayer: true });
  await d.publish(next, old);
  assert.deepEqual((await d.visit()).downloads(), ['g2']);
  for (let visits = 0; visits < 2; visits++) {
    const again = await d.visit();
    assert.deepEqual([again.downloads(), again.state().updateReady, ready(again)], [[], true, [true, 'ready']]);
  }
  await d.takeOver();
  const taken = await d.visit();
  assert.deepEqual([taken.downloads(), ready(taken)], [['g2'], [true, 'ready']]);
});

test('a network others could not go for while a newer version waited is tried again once none does, and not before', async t => {
  const old = network(1), next = network(2), d = device(t, 7000);
  await d.publish(old);
  await (await d.visit()).api.prepareOfflineAi({ byPlayer: true });
  await d.publish(next, old);
  await d.takeOver();
  // The next release is there before the new network has arrived.
  await d.publish(next, old, network(3));
  const first = await d.visit();
  assert.deepEqual([first.downloads(), ready(first)], [['g2'], [false, 'refused']]);
  assert.match(first.state().warning, REFUSED);
  for (let visits = 0; visits < 2; visits++) assert.deepEqual((await d.visit()).downloads(), []);
  await d.takeOver();
  const taken = await d.visit();
  assert.deepEqual([taken.downloads(), ready(taken), d.held()], [['g2'], [true, 'ready'], [next.url]]);
});

test('a browser that says how much room there is has what would go counted as room, and nothing downloaded where it cannot go', async t => {
  const old = network(1), next = network(2), d = device(t, 7000);
  await d.publish(old);
  await (await d.visit({ honest: true })).api.prepareOfflineAi({ byPlayer: true });
  await d.publish(next, old);
  assert.deepEqual((await d.visit({ honest: true })).downloads(), [], 'the version that waits finds no room beside the one that is played');
  await d.takeOver();
  await d.publish(network(3), next, old);
  assert.deepEqual((await d.visit({ honest: true })).downloads(), [], 'nor does its own page, while the next one waits');
  d.registration.waiting = null;
  const taken = await d.visit({ honest: true });
  assert.deepEqual([taken.downloads(), ready(taken), d.held()], [['g2'], [true, 'ready'], [next.url]]);
  assert.equal(d.kept.has('riichi.trained.refused.v1'), false, 'and nothing need be remembered where it says so itself');
});
