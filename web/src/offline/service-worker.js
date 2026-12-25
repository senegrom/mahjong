/** Build substitutes the complete, hashed inventory here. Kept self-contained
 * so starting the service worker while offline needs no imported scripts. */
const networkTransfer = /* NETWORK_TRANSFER */ null;
const CONFIG = /* OFFLINE_CONFIG */ null;
const scope = new URL(self.registration.scope);
// GitHub Pages projects share an origin. Never touch another app's caches.
const CACHE = `mahjong-offline-v1:${scope.pathname}`;
const networkScope = scope.href;
const keyFor = entry => new URL(`__offline_content__/${entry.hash}`, scope).href;
const entries = new Map(CONFIG.entries.map(entry => [new URL(entry.url, scope).pathname, entry]));
const downloads = new Map();
const groups = new Map();
const mimeTypes = { html: 'text/html', js: 'text/javascript', mjs: 'text/javascript', css: 'text/css',
  svg: 'image/svg+xml', png: 'image/png', webp: 'image/webp', ico: 'image/x-icon',
  wasm: 'application/wasm', json: 'application/json', webmanifest: 'application/manifest+json' };

async function cached(cache, entry) {
  const response = await cache.match(keyFor(entry));
  return response?.headers.get('X-Mahjong-SHA256') === entry.hash
    && Number(response.headers.get('Content-Length')) === entry.bytes ? response : null;
}
// No fixed cap on a file: four files at a time share the link, and on a
// slow one the rules engine's 1.4 MB or the runtime's 4 MB take minutes. A
// file cut off at a fixed time is lost whole, on every attempt. A file that
// keeps arriving goes on; one silent for a minute has stalled.
const IDLE_MS = 60000;
const failure = url => (kind, detail) => kind === 'status' ? `Download failed: ${url} (HTTP ${detail})`
  : kind === 'connection' ? `Download failed: ${url} (no connection)`
  : kind === 'timeout' ? `Download stalled: ${url}` : `Incomplete or outdated download: ${url}`;
// What storage refused, when it refuses one of the worker's own files: said
// by what the player loses, not by the file.
const SAVED_AS = { core: 'The game', ai: 'The AI runtime' };
const refused = (entry, cause) => networkTransfer.storageError(cause, undefined, SAVED_AS[entry.group] ?? entry.url);
/** Whether a failure is storage's own: no room, or storage that refuses. */
const storageRefused = error => error.name === 'NetworkStorageError'
  || ['QuotaExceededError', 'SecurityError', 'InvalidStateError'].includes(error.name);
/** A file of this version, verified: out of the browser's own cache, where a
 * page that has just loaded left a good part of the game, or, where it is not
 * there or is another version's, from the server past that cache. */
async function fetched(entry) {
  const from = init => networkTransfer.verifiedDownload(new URL(entry.url, scope), { bytes: entry.bytes, sha256: entry.hash },
    { init, idleMs: IDLE_MS, describe: failure(entry.url) });
  try { return await from({ cache: 'only-if-cached', mode: 'same-origin' }); }
  catch { return from({ cache: 'no-store' }); }
}
/** Stores a file of the game that storage refused in the room of what is kept
 * of a network's download cut short: as long as every visit is too brief for
 * the rest, a new version would find no room beside it. A piece at a time, and
 * a file after the other, so that no more of it goes than they need. */
let making = Promise.resolve();
function storeBeforePieces(store) {
  const mine = making.then(async () => {
    for (;;) {
      try { return await store(); } catch (error) { if (!await networkTransfer.dropPiece(networkScope)) throw error; }
    }
  });
  making = mine.catch(() => {});
  return mine;
}
async function ensure(entry, durable = true) {
  let cache, hit;
  try { cache = await caches.open(CACHE); hit = await cached(cache, entry); }
  catch (error) { if (durable) throw refused(entry, error); }
  if (hit) return hit;
  if (!downloads.has(entry.hash)) {
    const task = (async () => {
      const { response, bytes } = await fetched(entry);
      const type = mimeTypes[entry.url.split('.').pop()] ?? response.headers.get('Content-Type') ?? 'application/octet-stream';
      const saved = new Response(bytes, { headers: { 'Content-Type': type, 'Content-Length': String(entry.bytes),
        'X-Mahjong-SHA256': entry.hash, 'X-Content-Type-Options': 'nosniff' } });
      try {
        if (!cache) throw new Error('storage unavailable');
        const store = () => cache.put(keyFor(entry), saved.clone());
        await store().catch(error => { if (entry.group !== 'core') throw error; return storeBeforePieces(store); });
        return { response: saved, stored: true };
      } catch (error) { return { response: saved, stored: false, error }; }
    })().finally(() => downloads.delete(entry.hash));
    downloads.set(entry.hash, task);
  }
  const answer = await downloads.get(entry.hash);
  if (durable && !answer.stored) throw refused(entry, answer.error);
  return answer.response.clone();
}
const networkUrl = network => `${network.origin}/${network.object}`;
// The build lists several networks, its default first, and a page plays the
// one its player picked. Every message from a page names that pick, which is
// read here against this build's own list, as this build's page reads it: a
// version this build does not list, or none, is its default. So a waiting
// update answers for the network its own page will play, unless this build
// makes a new network the default: its page then forgets every earlier pick
// and plays the default, which no message says.
const networkFor = version => CONFIG.networks.find(network => network.version === version) ?? CONFIG.networks[0];
const requestedKey = () => new URL('__offline_meta__/ai-requested', scope);
// The worker never downloads the network. An install, activation or message
// event is abandoned after a few minutes (Chrome: five), and nothing of a
// half-received body is kept, so a slow link could never finish 100 MB here.
// The page saves it instead; this reads the record that save leaves, the way
// cached() reads the worker's own files, without reading or hashing a body.
const networkReady = network => networkTransfer.hasStoredNetwork(networkUrl(network), network, { scope: networkScope });

/** The network a page is told of, as its identity names it: a packed one
 * with its packing and the packed size it is stored at. */
const identity = network => ({ url: networkUrl(network), version: network.version, sha256: network.sha256, bytes: network.bytes,
  ...(network.packing ? { packing: network.packing, storedBytes: network.storedBytes } : {}) });
/** `packings` are those the asking page says it understands. A page of a
 * build from before packed networks says none, and would take a packed
 * network for a whole one of `bytes`: its saveUpdate would download 59 MB
 * only to refuse them. Such a page is told no network, which it takes as
 * nothing to save, and the update's own page saves it once it runs. */
async function status(version, packings = []) {
  const network = networkFor(version);
  const complete = { core: true, ai: true };
  let aiRequested = false;
  try {
    const cache = await caches.open(CACHE);
    // The WebGPU runtime's files ('webgpu') count in neither: they are saved
    // as a page first fetches them, and without them the page plays on the
    // processor.
    for (const entry of CONFIG.entries) {
      if (entry.group in complete && !(await cached(cache, entry))) complete[entry.group] = false;
    }
    if (complete.ai && !(await networkReady(network))) complete.ai = false;
    aiRequested = Boolean(await cache.match(requestedKey()));
  } catch { complete.core = false; complete.ai = false; }
  // The identity is the network the asking page plays, saved or not: aiReady
  // says whether it is stored, and a page saving it for this build needs to
  // know which. Every build carries the runtime: the build refuses to go
  // without it.
  return { coreReady: complete.core, aiReady: complete.ai, aiRequested, hasModel: true,
    ...(!network.packing || packings.includes(network.packing) ? { network: identity(network) } : {}) };
}
async function prepare(group, progress = () => {}, version, packings) {
  if (groups.has(group)) { await groups.get(group); return status(version, packings); }
  // Entries with equal content are fetched once. For 'ai' these are the few
  // megabytes of runtime, never the network itself.
  const list = [...new Map(CONFIG.entries.filter(entry => entry.group === group).map(entry => [entry.hash, entry])).values()];
  const total = list.reduce((sum, entry) => sum + entry.bytes, 0);
  let next = 0, bytes = 0;
  // A lane that fails stops, and the others go on: the attempt keeps every
  // file it can finish, and the next one fetches only what is missing. The
  // first failure is reported once every lane has settled.
  const task = Promise.allSettled(Array.from({ length: Math.min(4, list.length) }, async () => {
    while (next < list.length) {
      const entry = list[next++];
      await ensure(entry);
      bytes += entry.bytes;
      progress({ bytes, total, group });
    }
  })).then(lanes => {
    const failed = lanes.find(lane => lane.status === 'rejected');
    if (failed) throw failed.reason;
  }).finally(() => groups.delete(group));
  groups.set(group, task);
  await task;
  return status(version, packings);
}
/** After a page has saved its network (`saved`), the active worker keeps
 * that network, the one current before it, its build's default and every
 * network the player picked while the build lists it. A pick is a listed
 * version a page names other than the default, which a page plays without
 * naming one. At activation no page has spoken: the default becomes current
 * where it is stored, and nothing this build lists is deleted. A waiting or
 * installing update prevents any deletion. */
const canPrune = () => !self.registration.installing && !self.registration.waiting;
async function pruneNetworks(version, saved = false) {
  const network = networkFor(version);
  await networkTransfer.pruneNetworkCache({
    scope: networkScope, url: networkUrl(network), expect: network, listed: CONFIG.networks.map(networkUrl),
    saved, picked: network.version === version && network !== CONFIG.networks[0], canPrune,
  });
}
async function pruneObsoleteContent() {
  // Activation happens only after the old worker no longer owns live clients,
  // or at the word of the one that is left, which then loads again (takeOver).
  // Old version-specific bodies are then safe to remove, but while a newer
  // version arrives or waits: its files are not this one's either, and its
  // install, which has counted them as saved, never looks again. What stays
  // goes at the next takeover. Metadata is retained, so a user who requested
  // Trained once keeps that preference across upgrades.
  const cache = await caches.open(CACHE);
  const keep = new Set(CONFIG.entries.map(entry => keyFor(entry)));
  const prefix = new URL('__offline_content__/', scope).pathname;
  for (const request of await cache.keys()) {
    if (self.registration.installing || self.registration.waiting) return;
    const url = new URL(request.url);
    if (url.pathname.startsWith(prefix) && !keep.has(request.url)) await cache.delete(request);
  }
}
/** This installation's windows, controlled or not; other projects' pages on
 * the same origin are none of them. */
const windows = async () => (await self.clients.matchAll({ type: 'window', includeUncontrolled: true }))
  .filter(client => client.url.startsWith(scope.href));
/** Tells this installation's pages: a worker whose install fails is gone
 * before a page could ask it why. */
async function tellPages(message) {
  try { for (const client of await windows()) client.postMessage(message); } catch { /* Nobody to tell. */ }
}
/** The player's word that this version replace the one that runs (offline.js
 * takeUpdate). Refused while a window beside the one that asks is open: the
 * files it was built with go with the old worker. */
async function takeOver(asking) {
  if ((await windows()).some(client => client.id !== asking?.id)) return false;
  void self.skipWaiting();
  return true;
}
self.addEventListener('install', event => {
  // The game only: an install still running when the browser's event deadline
  // passes is discarded, so the trained network is never part of one. A page
  // saves it by itself, beside this install, when Trained is wanted (or the
  // previous version's page saves it while this one waits). Failed updates
  // leave the active worker and every verified asset intact. One that has
  // installed waits for the player (takeOver), or for every window to close.
  //
  // An install that fails says why before it goes (offline.js): a device
  // with no room is not helped by being told to reconnect, and is not tried
  // again every few minutes.
  event.waitUntil(prepare('core').catch(async error => {
    await tellPages({ type: 'MAHJONG_INSTALL_FAILED', error: error.message, storage: storageRefused(error) });
    throw error;
  }));
});
self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    // Nothing is downloaded here either. The default network, when the page
    // saved it while this version waited, becomes current; one not yet saved
    // leaves the retention record, and the previous version's recoverable
    // bytes, untouched. No network this build lists is deleted here: only
    // after a page has saved one and named its pick (pruneNetworks).
    await pruneNetworks();
    await pruneObsoleteContent();
    await self.clients.claim();
  })());
});
self.addEventListener('message', event => {
  if (event.origin !== scope.origin) return;
  const port = event.ports[0];
  const groupOf = { MAHJONG_PREPARE_AI: 'ai', MAHJONG_PREPARE_CORE: 'core' };
  if (!port || !['MAHJONG_STATUS', 'MAHJONG_NETWORK_SAVED', 'MAHJONG_MAKE_ROOM', 'MAHJONG_TAKE_OVER', ...Object.keys(groupOf)].includes(event.data?.type)) return;
  const progress = value => port.postMessage({ progress: value });
  // The version the asking page's player picked; a page of a build from
  // before networks were picked names none, and plays the default.
  const version = typeof event.data.version === 'string' ? event.data.version : undefined;
  // The packings the page understands (status); none from older pages.
  const packings = Array.isArray(event.data.packing) ? event.data.packing.filter(packing => typeof packing === 'string') : [];
  const work = (async () => {
    if (event.data.type === 'MAHJONG_STATUS') return status(version, packings);
    if (event.data.type === 'MAHJONG_TAKE_OVER') return takeOver(event.source);
    if (event.data.type === 'MAHJONG_NETWORK_SAVED') { await pruneNetworks(version, true); return status(version, packings); }
    // The network at `url` is the page's own, `bytes` long, in its hand and
    // refused by storage (offline.js).
    if (event.data.type === 'MAHJONG_MAKE_ROOM') {
      return networkTransfer.makeNetworkRoom({ scope: networkScope, url: event.data.url, bytes: event.data.bytes, canPrune });
    }
    if (event.data.type === 'MAHJONG_PREPARE_AI') {
      // Remembered across upgrades: later versions' pages save their own
      // network for a player who once asked for Trained offline.
      try {
        const cache = await caches.open(CACHE);
        await cache.put(requestedKey(), new Response('requested'));
      } catch (error) { throw networkTransfer.storageError(error, undefined, 'Trained AI'); }
    }
    return prepare(groupOf[event.data.type], progress, version, packings);
  })();
  event.waitUntil(work.then(value => port.postMessage({ value }))
    .catch(error => port.postMessage({ error: error.message, storage: storageRefused(error) })));
});
self.addEventListener('fetch', event => {
  const request = event.request, url = new URL(request.url);
  if (!['GET', 'HEAD'].includes(request.method) || url.origin !== scope.origin || !url.pathname.startsWith(scope.pathname)) return;
  // Query strings select game preferences, not a different application shell.
  const path = url.pathname === scope.pathname ? new URL('index.html', scope).pathname : url.pathname;
  const entry = entries.get(path);
  if (!entry) return; // Unknown resources never receive HTML disguised as JS/WASM.
  event.respondWith(ensure(entry, false).then(response => request.method === 'HEAD'
    ? new Response(null, { headers: response.headers }) : response)
    // A page whose saved copy is lost once a newer version is published is
    // that version's, whose files are all at the server.
    .catch(error => { if (request.mode !== 'navigate') throw error; return fetch(request); })
    .catch(() => new Response('Not saved offline. Reconnect and finish the download.', { status: 503 })));
});
// Content-addressing reuses unchanged bodies during installation; activation
// removes only hashes the newly active build can no longer reference.