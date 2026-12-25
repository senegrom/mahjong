import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { setImmediate } from 'node:timers/promises';
import { networkCacheName, verifiedNetworkBytes } from '../src/lib/network-transfer.js';
import { RESUME } from '../src/lib/network-cache.js';
import { cacheStorage } from './fixtures/cache-storage.js';

// A packed network of fifty bytes, kept in pieces of eight as it arrives: six
// of them, and the last two bytes, with which the whole is there, in none.
const body = Uint8Array.from({ length: 50 }, (_, at) => (at * 37) % 251), PIECE = 8;
const expect = { bytes: 100, storedBytes: body.length, packing: 'half', sha256: createHash('sha256').update(body).digest('hex') };
const scope = 'https://test.invalid/mahjong/', url = `https://cdn.invalid/models/g3/${expect.sha256}`;
const piece = index => `${url}?piece=${index}`, store = networkCacheName(scope);
const turns = async () => { for (let turn = 0; turn < 60; turn++) await setImmediate(); };

/** The browser's storage and the network's host. The host sends what a range
 * asks for, five bytes at a time, each a few turns after the last, from
 * `sends`, and `asked` is where each request began. After `until` bytes of the network it is `then` that comes:
 * nothing more (the page is closed while it waits), or the connection gone. */
function setup(t, { room, writing } = {}) {
  const caches = cacheStorage({ room, writing }), host = { asked: [], sent: 0, sends: body, until: Infinity, then: 'nothing', status: 200, ranges: true, offline: false };
  const before = globalThis.caches;
  globalThis.caches = caches;
  // Of two windows neither waits here: a page that was closed holds no lock.
  Object.defineProperty(globalThis.navigator, 'locks', { configurable: true, value: undefined });
  t.after(() => { delete globalThis.navigator.locks; if (before === undefined) delete globalThis.caches; else globalThis.caches = before; });
  // No timer of a page that was closed goes off.
  t.mock.timers.enable({ apis: ['setTimeout'] });
  t.mock.method(globalThis, 'fetch', async (_url, init) => {
    const range = /^bytes=(\d+)-$/.exec(init.headers?.get('Range') ?? ''), from = range && host.ranges ? Number(range[1]) : 0;
    host.asked.push(range ? Number(range[1]) : 0);
    if (host.offline) throw new TypeError('Failed to fetch');
    if (host.status !== 200) return new Response('', { status: host.status });
    let at = from;
    return new Response(new ReadableStream({ async pull(controller) {
      for (let turn = 0; turn < 3; turn++) await setImmediate();
      if (at >= host.until) { if (host.then === 'nothing') return new Promise(() => {}); controller.error(new TypeError('network error')); return; }
      if (at >= body.length) { controller.close(); return; }
      const chunk = host.sends.slice(at, Math.min(at + 5, host.until));
      at += chunk.length; host.sent += chunk.length;
      controller.enqueue(chunk);
    } }, { highWaterMark: 0 }), range && host.ranges ? { status: 206, headers: { 'Content-Range': `bytes ${from}-49/50` } } : {});
  });
  const seen = [];
  /** One opening of the page, as offline.js saves the network. */
  const open = options => verifiedNetworkBytes({ url, expect, scope, requireStored: true, storeOnly: true, pieceBytes: PIECE, onProgress: ({ bytes }) => seen.push(bytes), ...options });
  /** An opening whose page is closed once `bytes` of the network have come. */
  const closedAt = async (bytes, options) => { host.until = bytes; host.then = 'nothing'; open(options).catch(() => {}); await turns(); host.until = Infinity; };
  return { caches, host, seen, open, closedAt, held: () => caches.held(store) };
}

test('a page closed in the middle of the network\'s download costs the next one a piece at most', async t => {
  const s = setup(t);
  await s.closedAt(20);
  assert.deepEqual(s.held(), [piece(0), piece(1)], 'sixteen of the twenty bytes');
  await s.closedAt(42);
  assert.deepEqual(s.held(), [0, 1, 2, 3, 4].map(piece));
  s.seen.length = 0;
  assert.deepEqual(await s.open(), body);
  assert.deepEqual(s.host.asked, [0, 16, 40]);
  assert.equal(s.host.sent, 20 + 26 + 10);
  assert.equal(s.seen[0], 40, 'how far it has got is said at once, not once the host answers');
  // Stored whole under its own record, and nothing beside it.
  assert.deepEqual(s.held(), [url]);
  assert.equal(await s.open(), null, 'stored');
  assert.equal(s.host.asked.length, 3);
});

test('nothing of it takes room while it may not yet, and what came meanwhile is kept once it may', async t => {
  const s = setup(t);
  await s.closedAt(20, { mayKeep: () => false });
  assert.deepEqual(s.held(), []);
  s.seen.length = 0;
  // Allowed only as the last of the bytes come: the five pieces go in one after another all the same.
  await s.closedAt(42, { mayKeep: () => s.seen.at(-1) >= 40 });
  assert.deepEqual(s.held(), [0, 1, 2, 3, 4].map(piece));
  assert.deepEqual(await s.open(), body);
  assert.deepEqual(s.host.asked, [0, 0, 40]);
});

test('a page closed after the last byte, before the network was saved, leaves a rest to ask for', async t => {
  // Five pieces of ten would be the whole: its host has nothing after them to send.
  const s = setup(t), tens = { pieceBytes: 10 };
  await s.closedAt(50, tens);
  assert.deepEqual(await s.open(tens), body);
  assert.deepEqual(s.host.asked, [0, 40]);
  assert.deepEqual(s.held(), [url]);
});

test('storage slower than the link is given one piece after another, none twice and none left out', async t => {
  let writes = 0;
  const s = setup(t, { writing: async () => { writes++; for (let turn = 0; turn < 8; turn++) await setImmediate(); } });
  await s.closedAt(42);
  await turns();
  assert.deepEqual([writes, s.held()], [5, [0, 1, 2, 3, 4].map(piece)]);
  assert.deepEqual(await s.open(), body);
  assert.deepEqual(s.host.asked, [0, 40]);
});

test('a piece still being written as the whole arrives is not left behind', async t => {
  const s = setup(t, { writing: turns });
  assert.deepEqual(await s.open(), body);
  await turns(); await turns();
  assert.deepEqual(s.held(), [url]);
});

test('a download that ran out of its hours is gone on with too', async t => {
  const s = setup(t);
  s.host.until = 30;
  const over = assert.rejects(s.open({ timeouts: { totalMs: 1000, idleMs: 5000, pauseMs: 1 } }), /timed out/);
  await turns();
  t.mock.timers.tick(1000);
  await over;
  s.host.until = Infinity;
  assert.deepEqual(await s.open(), body);
  assert.deepEqual(s.host.asked, [0, 24]);
});

test('a download that failed is tried again from what was kept of it', async t => {
  const s = setup(t);
  // The connection goes for good after thirty bytes: its pauses run out.
  Object.assign(s.host, { until: 30, then: 'gone' });
  const failed = assert.rejects(s.open(), /No connection to the network's server/);
  for (let pause = 0; pause <= RESUME.attempts; pause++) { await turns(); s.host.offline = true; t.mock.timers.tick(RESUME.pauseMs * 2 ** pause); }
  await failed;
  assert.deepEqual(s.held(), [0, 1, 2].map(piece));
  // Asked again while the connection is still gone: said at once, as ever, and nothing is lost.
  const tries = s.host.asked.length;
  await assert.rejects(s.open(), /No connection to the network's server/);
  assert.equal(s.host.asked.length, tries + 1);
  for (const status of [503, 429]) {
    Object.assign(s.host, { offline: false, status });
    await assert.rejects(s.open(), new RegExp(`could not be fetched: ${status}`));
    assert.deepEqual(s.held(), [0, 1, 2].map(piece));
  }
  Object.assign(s.host, { status: 200, until: Infinity });
  assert.deepEqual(await s.open(), body);
  assert.equal(s.host.asked.at(-1), 24);
});

test('a wrong byte among the pieces, or a host that will not go on from them, costs one download and never the next', async t => {
  await t.test('a wrong byte', async t => {
    const s = setup(t);
    s.host.sends = Uint8Array.from(body, (byte, at) => (at === 9 ? byte ^ 1 : byte));
    await s.closedAt(30);
    s.host.sends = body;
    await assert.rejects(s.open(), /not the one this page was built for/);
    assert.deepEqual(s.held(), [], 'no piece is trusted again');
    assert.deepEqual(await s.open(), body);
    assert.deepEqual(s.host.asked, [0, 24, 0]);
  });
  await t.test('a host that refuses the rest', async t => {
    const s = setup(t);
    await s.closedAt(30);
    s.host.status = 416;
    await assert.rejects(s.open(), /could not be fetched: 416/);
    assert.deepEqual(s.held(), []);
    s.host.status = 200;
    assert.deepEqual(await s.open(), body);
    assert.deepEqual(s.host.asked, [0, 24, 0]);
  });
  await t.test('a host that sends the whole again', async t => {
    const s = setup(t);
    await s.closedAt(30);
    s.host.ranges = false;
    assert.deepEqual(await s.open(), body);
    assert.deepEqual(s.held(), [url]);
    assert.deepEqual(s.host.asked, [0, 24]);
  });
  await t.test('a rest that cannot be read as one', async t => {
    const s = setup(t);
    await s.closedAt(30);
    const fetched = globalThis.fetch;
    t.mock.method(globalThis, 'fetch', async (address, init) => {
      const answer = await fetched(address, init);
      return answer.status === 206 ? new Response(answer.body, { status: 206 }) : answer;
    });
    const asked = s.open();
    await turns();
    t.mock.timers.tick(RESUME.pauseMs);
    assert.deepEqual(await asked, body);
    assert.deepEqual(s.host.asked, [0, 24, 0], 'the whole is asked for, in the same download');
  });
});

test('where storage takes the network and not its pieces beside it, the pieces go first', async t => {
  const s = setup(t, { room: body.length + 10 });
  await s.closedAt(42);
  assert.equal(s.caches.used(), 40);
  assert.deepEqual(await s.open(), body);
  assert.deepEqual(s.held(), [url]);
  assert.equal(await s.open(), null, 'and it is there at the next opening');
});

test('storage that refuses a piece is asked for no other, and the network goes to its caller as before', async t => {
  const s = setup(t, { room: 10 }), refused = await s.open().catch(error => error);
  assert.equal(refused.name, 'NetworkStorageError');
  assert.deepEqual(refused.bytes, body);
  assert.deepEqual([s.caches.refusals, s.held(), s.host.asked], [2, [], [0]], 'a piece, and the whole');
});

test('a download goes on from the pieces before one that has gone, for a new version of the game, and those behind it take no room', async t => {
  const s = setup(t, { room: 34 }), cache = await s.caches.open(store);
  for (const index of [0, 2, 3]) await cache.put(piece(index), new Response(body.slice(index * PIECE, (index + 1) * PIECE)));
  await s.closedAt(20);
  assert.deepEqual([s.host.asked, s.held()], [[8], [piece(0), piece(1)]]);
  // Nor where the first has gone, and none can be used.
  await cache.delete(piece(0));
  await s.closedAt(10);
  assert.deepEqual([s.host.asked, s.held()], [[8, 0], [piece(0)]]);
});

test('no piece is kept of a network its host cannot serve in part', async t => {
  const s = setup(t), whole = { bytes: body.length, sha256: expect.sha256 };
  s.host.until = 30;
  verifiedNetworkBytes({ url, expect: whole, scope, pieceBytes: PIECE }).catch(() => {});
  await turns();
  assert.deepEqual(s.held(), []);
});
