/** Offline preparation and honest, cache-backed download status. No localStorage
 * flag is accepted as proof that a model or its runtime is actually present.
 *
 * The service worker saves the game and the few megabytes of runtime. The
 * trained network is saved here, by the page: a worker's install, activation
 * or message event is abandoned after a few minutes, and a slow link needs
 * longer than that for 100 MB. A page has no such deadline, and it waits for
 * no worker either: it begins the network the moment a Trained player is
 * chosen, beside a first visit's install, and the runtime follows once the
 * worker is there (prepareOfflineAi).
 *
 * A build lists several networks and a page plays one of them, the one its
 * player picked (trained-network.js). Every message names that pick, so the
 * worker reports on, and keeps, the network the page plays. */
import { awakeFor, deadline } from './awake.js';
import { networkBytes, networkIsStored } from './network-store.js';
import { bytesBeside, heldBytes, storageError } from './network-cache.js';
import { networkUrl, pickedVersion, playedNetwork } from './trained-network.js';
import { CANNOT_RUN, RUNS_TRAINED } from './trained-support.js';
const base = new URL('./', document.baseURI);
const script = new URL('sw.js', base).href;
let worker = null;
let boot = null;
let aiJob = null;
// The network's part of that job, which is all the opponent's worker waits
// for (prepareNetwork).
let networkJob = null;
// Whether the network is 'ready' only as bytes storage refused, held for the
// opponent's worker, and whether that worker asked for this job's network
// (prepareNetwork) and so took them.
let heldOnly = false, networkTaken = false;
// Whether storage refused the network in this page: its save is then not
// tried again by itself, at every new game or worker, only at the player's
// own word (prepareOfflineAi's `byPlayer`). Storage that refused it once
// refuses it again, and the network is 59 MB downloaded for nothing each
// time. A refusal of the runtime alone, a few megabytes beside a network that
// is stored, is tried again at the next ask as it always was.
let refusedHere = false;
/** What storage refused once it had been downloaded, for later visits to
 * know: a refusal is all that a page learns, since Chrome tells each that it
 * has ten gigabytes, whatever is so (hasRoom). `own` is the network its page
 * played, with the browser's name for it (`why`) and whether others would have
 * gone for it but for a newer version in the way (`waits`). `next` is a
 * waiting version's, which its own page, for which others may go, tries anew. */
const REFUSED_KEY = 'riichi.trained.refused.v1';
function refusals() {
  try { return JSON.parse(localStorage.getItem(REFUSED_KEY)) ?? {}; } catch { return {}; }
}
function remember(change) {
  try { localStorage.setItem(REFUSED_KEY, JSON.stringify({ ...refusals(), ...change })); } catch { /* Then it is tried at the next visit. */ }
}
// Whether storage has had the network this page plays while it was open.
let hadNetwork = false;
/** Storage has the network this page plays: no refusal of it holds. */
function networkStored() {
  refusedHere = false;
  hadNetwork = true;
  if (refusals().own) remember({ own: undefined });
}
let coreJob = null;
// A player who asked for Trained offline keeps it across upgrades: each
// version's page saves its own network, automatically once per page. So does
// one who asked on this page before its worker was there to save the runtime
// (wanted).
let filled = false;
let wanted = false;
// The save of what a waiting update plays, one for each (updateSaved).
const updatesSaved = new WeakMap();
/** The state before anything is known, which App also renders until its
 * first report. Each update replaces the state; none is changed in place. */
export const INITIAL_OFFLINE = Object.freeze({ supported: null, coreReady: false, aiReady: false, hasModel: false,
  phase: 'checking', progress: 0, warning: '', coreWarning: '', installing: false, persistent: false, updateReady: false,
  network: 'none' });
let state = RUNS_TRAINED ? INITIAL_OFFLINE : { ...INITIAL_OFFLINE, runsTrained: false, phase: 'incomplete', warning: CANNOT_RUN };
// The phase and its warning have two sources, which run side by side: the
// start says checking, ready or unavailable, and a trained save says ai while
// it runs and incomplete once it has failed. The save's word stands over the
// start's until the save is whole. Where Trained AI cannot run, that is its
// last word, and nothing of it is ever fetched.
let started = { phase: INITIAL_OFFLINE.phase, warning: INITIAL_OFFLINE.warning };
let trained = RUNS_TRAINED ? null : { phase: state.phase, warning: state.warning };
const listeners = new Set();
// Where the network stands is the page's own word, set where it learns it
// (OfflineState.network). The service worker's replies, merged in here as
// they are, name the network they are about under the same key, as an
// identity: that is dropped.
function update({ network, ...values } = {}) {
  if (typeof network === 'string') values.network = network;
  // One an earlier version saved here all the same plays no better.
  if (!RUNS_TRAINED) values.aiReady = false;
  // A trained save that failed says no more once all of it is found saved.
  if (values.aiReady && trained?.phase === 'incomplete') trained = null;
  state = { ...state, ...values, ...(trained ?? started) };
  for (const listener of listeners) listener(state);
}
function startSays(phase, warning, values) {
  started = { phase, warning };
  update(values);
}
/** A trained save's word on the phase, or none once it is whole. */
function trainedSays(phase, warning, values) {
  trained = phase ? { phase, warning } : null;
  update(values);
}
/** Whether nothing can be saved here at all: a development server, a browser
 * without service workers or Cache Storage, or a page not served securely.
 * Read by what the browser gives, not by the name alone: the trained save
 * asks this before it fetches anything, and where service workers are
 * switched off (a private window, or a check that puts its own worker in
 * the page's place) the network is left to the opponent's worker, as it
 * was when the save still waited for a worker to start. */
const unsupported = () => import.meta.env.DEV || !navigator.serviceWorker || !globalThis.caches || !isSecureContext;
export function watchOffline(listener) {
  listeners.add(listener);
  listener(state);
  return () => listeners.delete(listener);
}
function request(type, progress, target = worker, ms = 180000, more = {}) {
  return new Promise((resolve, reject) => {
    const channel = new MessageChannel();
    // The worker's longest jobs are the runtime, 4 MB, and a repair of the
    // game and tile pictures, about 7 MB at most. The deadline is the whole
    // job's: the progress it reports does not extend it, and a player back
    // from another app does (awake.js).
    const timer = deadline(ms, () => finish(new Error('Offline preparation timed out. Please reconnect and retry.')));
    const finish = (error, value) => {
      clearInterval(timer); channel.port1.close();
      if (error) reject(error); else resolve(value);
    };
    channel.port1.onmessage = ({ data }) => {
      if (data.progress) progress?.(data.progress);
      else {
        const error = data.error ? new Error(data.error) : null;
        if (error && data.storage) error.name = 'NetworkStorageError';
        finish(error, data.value);
      }
    };
    // The version the player picked, not the network this page resolved it
    // to: a waiting update reads it against its own list, as its page will,
    // and one that no longer lists it answers with its own default. An update
    // that forgets earlier picks plays its default all the same (saveUpdate).
    // `packing` says which packed networks (network-pack.js) this page can
    // save: a worker names a packed network only to a page that says so.
    try { target.postMessage({ type, version: pickedVersion(), packing: ['half'], ...more }, [channel.port2]); }
    catch (error) { finish(error); }
  });
}
/** Whether storage says it can take this many more bytes. An unknown answer
 * counts as room: the save is tried, and a refusal is reported as one. */
async function hasRoom(bytes) {
  try {
    const { quota, usage } = await navigator.storage.estimate();
    return !(quota - usage < bytes);
  } catch { return true; }
}
/** Whether a version installs or waits beside the one that runs: its page may
 * play any network stored here, so none goes meanwhile. A browser told to keep
 * nothing for the site refuses the question, and has no version at all. */
async function newerVersion() {
  try {
    const registration = await navigator.serviceWorker.getRegistration(base.href);
    return Boolean(registration?.installing || registration?.waiting);
  } catch { return false; }
}
/** Has the worker let go of every other network for the one this page plays,
 * whose verified `bytes` are in hand and which storage refused
 * (makeNetworkRoom). Answers whether there is room now. A first visit holds no
 * other, and is not kept waiting for its worker. */
async function makeRoom(url, bytes) {
  if (!await bytesBeside({ scope: base.href, url, others: true }) || !await startOffline()) return false;
  return request('MAHJONG_MAKE_ROOM', null, worker, 15000, { url, bytes }).catch(() => false);
}
/** Saves a network durably from this page. The verified bytes are dropped once
 * stored: the runtime reads, and hashes, its own copy when it starts. A
 * network storage has no room for, or refused on an earlier visit, is not
 * downloaded only to be refused.
 * Saves run one at a time, page-wide: each transfer holds a whole network
 * until it is stored, and two at once would also split the link.
 * `own` is said of the network this page plays, for which others may go;
 * a waiting version's never takes the room of the one being played.
 * `onWaiting` hears that another window or worker is at this network, and
 * the save waits its turn (network-transfer.js). */
let networkSave = Promise.resolve();
function saveNetwork(url, expect, options = {}) {
  const mine = networkSave.then(() => storeNetwork(url, expect, options));
  // The queue keeps no failure: storage's refusal carries the whole network.
  networkSave = mine.catch(() => {});
  return mine;
}
async function storeNetwork(url, expect, { own = false, onProgress, onWaiting }) {
  if (await networkIsStored(url, expect)) return;
  // Stored here until another window had it go for its own, picked since: taken
  // back by itself, the two would go for each other by turns, a download each time.
  if (own && hadNetwork && await bytesBeside({ scope: base.href, url, others: true })) throw storageError({ name: 'QuotaExceededError' });
  // Refused on an earlier visit it would be refused again, but where others
  // can go for it now that could not then.
  const before = refusals(), newer = await newerVersion();
  if (before.own?.network === expect.sha256 && (!own || !before.own.waits || newer)) throw storageError({ name: before.own.why });
  if (!own && before.next === expect.sha256) throw storageError({ name: 'QuotaExceededError' });
  // Room for what is stored, a packed network's packed bytes, counting what
  // goes as it is written.
  const bytes = heldBytes(expect), freed = await bytesBeside({ scope: base.href, url, others: own && !newer });
  if (!await hasRoom(bytes - freed)) throw storageError({ name: 'QuotaExceededError' });
  let made = false;
  try {
    // Stored by another window while this one waited its turn, it is found by
    // its record and not read again (storeOnly). On a first visit the game is
    // saved beside it: no part of it takes that room, where there is little.
    await networkBytes({ url, expect, requireStored: true, storeOnly: true, onProgress, onWaiting, mayKeep: () => state.coreReady,
      ...(own && { makeRoom: async () => { made = await makeRoom(url, bytes); return made; } }) });
  } catch (error) {
    // With room made for it the next visit may well store it.
    if (error.name === 'NetworkStorageError' && error.bytes && !made) {
      const waits = own && await bytesBeside({ scope: base.href, url, others: true }) > 0 && (!worker || await newerVersion());
      remember(own ? { own: { network: expect.sha256, why: error.cause?.name, waits } } : { next: expect.sha256 });
    }
    throw error;
  }
}
function activated(registration) {
  if (registration.active) return Promise.resolve();
  const installing = registration.installing ?? registration.waiting;
  if (!installing) return Promise.reject(new Error('Offline installation did not start.'));
  const ended = installEnd(installing);
  return new Promise((resolve, reject) => {
    // The install goes on after the page stops waiting for it, and the page
    // goes on listening (installEnd). One that fails later is said and tried
    // again, where the page used to go on asking the player to stay
    // connected; one that finishes later takes control of the page
    // (refreshWhenControlled).
    let waiting = true;
    const timer = setTimeout(() => {
      waiting = false;
      reject(new Error('Still saving for offline play. Stay connected until this status says ready.'));
    }, 120000);
    ended.then(() => { clearTimeout(timer); resolve(); }, failed => {
      clearTimeout(timer);
      if (waiting) reject(failed); else update({ coreWarning: failed.message });
    });
  });
}
// Why a first install failed, as its worker said before it went
// (MAHJONG_INSTALL_FAILED in the service worker), and whether one has failed
// with nothing said yet: the word and the worker's end reach the page in
// either order.
let installSaid = null, installUnexplained = false, hearing = false;
function hearInstalls() {
  if (hearing) return;
  hearing = true;
  navigator.serviceWorker.addEventListener('message', ({ data, source }) => {
    if (data?.type !== 'MAHJONG_INSTALL_FAILED' || source?.scriptURL !== script) return;
    installSaid = { storage: Boolean(data.storage), error: String(data.error ?? '') };
    // An update the connection failed is looked for again without a wait. One
    // storage refused is not, in this page: each look would download it again.
    lookedAt = data.storage && worker ? Infinity : -Infinity;
    if (installUnexplained) update({ coreWarning: installFailure() });
  });
}
/** How an installing worker ends: activated, or failed with what the game's
 * line then says (installFailure). One listener a worker, however many
 * starts wait on it, so that its failure is judged once. */
const installs = new WeakMap();
function installEnd(installing) {
  if (!installs.has(installing)) {
    // What a worker before this one said of its failure is over with it.
    installSaid = null;
    installUnexplained = false;
    const ended = new Promise((resolve, reject) => {
      const changed = () => {
        if (!['activated', 'redundant'].includes(installing.state)) return;
        installing.removeEventListener('statechange', changed);
        if (installing.state === 'activated') resolve(); else reject(new Error(installFailure()));
      };
      installing.addEventListener('statechange', changed); changed();
    });
    ended.catch(() => {});
    installs.set(installing, ended);
  }
  return installs.get(installing);
}
/** What the game's line says of a first install that failed, which is tried
 * again by itself (retryInstall) unless storage refused it: with no room, or
 * storage that refuses, another attempt helps as little as a reconnect, and
 * the line says what storage said instead. */
function installFailure() {
  const said = installSaid;
  installSaid = null;
  installUnexplained = !said;
  if (said?.storage) {
    clearTimeout(retryTimer);
    retryTimer = null;
    return said.error;
  }
  retryInstall();
  return 'Game download incomplete. It will be tried again; stay connected.';
}
/** A first install that failed is tried again by itself while the page stays
 * open: after five seconds, then twice as long each time, up to five minutes.
 * Each attempt keeps the files it finished, so an install a slow link cuts
 * short (Chrome abandons one after five minutes) gets further every time.
 * Offline, nothing is tried: a reconnect starts it (model-availability.js). */
const RETRY_INSTALL_MS = Object.freeze({ first: 5000, most: 300000 });
let retryDelay = RETRY_INSTALL_MS.first, retryTimer = null;
function retryInstall() {
  if (retryTimer !== null) return;
  retryTimer = setTimeout(() => {
    retryTimer = null;
    if (navigator.onLine) void startOffline();
  }, retryDelay);
  retryDelay = Math.min(retryDelay * 2, RETRY_INSTALL_MS.most);
}
/** Whether the browser keeps this site's storage when the device runs short.
 * The start only reads the answer. Asking for it (`ask`) is left until a
 * trained AI has been saved, the download a player asks for by choosing a
 * Trained player: Firefox puts the question to the player, and asked at
 * every start it came before they had done anything, and again each visit
 * until answered. The other browsers decide by themselves. */
async function persistentStorage(ask = false) {
  try {
    const storage = navigator.storage;
    const persistent = await storage?.persisted?.() || (ask && await storage?.persist?.()) || false;
    update({ persistent });
  } catch { /* Some browsers decline persistence; never claim it was granted. */ }
}
/** An update installs with the game alone and waits for the player's word
 * (takeUpdate), or for this version's windows to close. When Trained was
 * requested, save the update's runtime and network now, while this version
 * runs, so the update does not start without them on a plane: the network its
 * worker names for this player's pick, which is the one its page will play
 * unless the update makes a new network the default. Such an update's page
 * forgets every earlier pick and plays its default, which its worker cannot
 * tell, so for a player who had picked another network nothing new is saved
 * here. Should this not finish, or save nothing, the update's own page saves
 * what it plays once it runs online. Answers false where the connection
 * failed it, and another may do: not where storage refused it, which would
 * have it downloaded at every reconnect only to refuse it again. */
async function saveUpdate(next) {
  // Storage that refused this page's network would refuse the update's: it
  // is not fetched to be refused. Nothing asks again for this update after
  // that, a retry of the player's that works included; its own page saves
  // what it plays once it runs.
  if (refusedHere || !RUNS_TRAINED) return true;
  if (!navigator.onLine) return false;
  try {
    // This version's own preparation, when under way, comes first; its
    // network is then ahead of the update's in saveNetwork's queue. It may be
    // refused while this waits for it, which is the usual order: an update
    // is found while the page's own save still runs.
    await aiJob?.catch(() => {});
    if (refusedHere) return true;
    const info = await request('MAHJONG_STATUS', null, next);
    if (!info?.hasModel || !info.aiRequested || info.aiReady || !info.network) return true;
    await request('MAHJONG_PREPARE_AI', null, next);
    await saveNetwork(info.network.url, info.network);
    return true;
  } catch (error) { return error.name === 'NetworkStorageError'; }
}
// How long an update's offer waits for that save at most: its messages and
// downloads have deadlines of their own, but a download may take three hours,
// and the browser's storage may never answer.
const UPDATE_WAIT_MS = 30 * 60 * 1000;
/** Settles once an update's save has ended, well or not, or after that long
 * with the page awake. One the connection failed may be asked for again. */
function updateSaved(next) {
  if (!updatesSaved.has(next)) updatesSaved.set(next, new Promise(done => {
    const timer = awakeFor(UPDATE_WAIT_MS, done);
    void saveUpdate(next).then(saved => {
      clearInterval(timer);
      if (!saved) updatesSaved.delete(next);
      done();
    });
  }));
  return updatesSaved.get(next);
}
/** Offers an update (`updateReady`) once what it plays is saved: taken before,
 * its page would have the rest of it still to download, and all of a network
 * published whole. */
function observeUpdates(registration) {
  let offered = null;
  const check = async () => {
    const next = registration.waiting;
    if (next === offered) return;
    offered = null;
    update({ updateReady: false });
    if (!next) return;
    await updateSaved(next);
    // A newer one may have taken its place meanwhile.
    if (registration.waiting !== next) return;
    offered = next;
    update({ updateReady: true });
  };
  // An update the browser found by itself, before the page began to listen,
  // is installing already: its updatefound has been and gone, and no other
  // comes for it.
  const watch = () => registration.installing?.addEventListener('statechange', check);
  void check();
  watch();
  registration.addEventListener('updatefound', watch);
  // What an update plays that was offered without it, offline or as the
  // connection went, is saved once there is a connection again.
  globalThis.addEventListener?.('online', () => { if (registration.waiting) void updateSaved(registration.waiting); });
}
/** Asks the site for a new version: as the page starts, as the player comes
 * back to it or the connection does, and as Trained AI could not be saved,
 * which a version whose files the site no longer has never can be; every ten
 * minutes at most, and no more once storage has refused one (hearInstalls). A
 * page may stay open for days, an installed app above all, and one opened
 * offline has not asked yet. What the site has installs with
 * the game alone, never blocks this version or replaces it mid-match, and on
 * a slow link resumes over several attempts. */
const LOOK_EVERY_MS = 10 * 60 * 1000;
let lookedAt = -Infinity;
async function lookForUpdate() {
  if (!navigator.onLine || Date.now() - lookedAt < LOOK_EVERY_MS) return;
  lookedAt = Date.now();
  try { await (await navigator.serviceWorker.getRegistration(base.href))?.update(); }
  catch { lookedAt = -Infinity; }
}
/** Has the version that waits take over, at the player's word alone, and runs
 * `loadAgain` once it has. Answers what the player is told where it did not,
 * and '' where the page is about to load again. */
export async function takeUpdate(loadAgain) {
  try {
    const next = (await navigator.serviceWorker.getRegistration(base.href))?.waiting;
    if (!next) { loadAgain(); return ''; }
    const changed = () => { if (next.state === 'activated') loadAgain(); };
    next.addEventListener('statechange', changed);
    if (await request('MAHJONG_TAKE_OVER', null, next, 15000)) return '';
    next.removeEventListener('statechange', changed);
    return 'Close the other Mahjong windows first.';
  } catch {
    // No answer, as from a version that knows nothing of this. Should it
    // take over after all, the page still loads again.
    return 'Close every Mahjong window, then open it again.';
  }
}
/** The worker reports on the network it resolved the player's pick to. Match
 * that identity to the network this page plays; a reply about another
 * version's network is checked against this page's own stored record
 * instead. Neither reads the model: never hash the same model again just to
 * repeat status. */
async function withNetwork(info) {
  if (!info || !info.aiReady) return info;
  return { ...info, aiReady: await networkIsStored(undefined, undefined, info.network) };
}
/** A pick is remembered by the service worker when a page says it saved
 * that network (MAHJONG_NETWORK_SAVED), so that saving another later does
 * not delete it. A pick made before picks were remembered, of a network
 * saved then, was never said: nothing downloads it again. So a page that
 * plays a pick and finds it saved, with its runtime, says so once. A page
 * playing the default has nothing to record: the default is always kept. */
let pickRecorded = false;
function recordPick(info) {
  if (pickRecorded || pickedVersion() === undefined || !info?.aiReady || !worker) return;
  pickRecorded = true;
  void request('MAHJONG_NETWORK_SAVED').catch(() => { pickRecorded = false; });
}
/** Once per page, for a player who asked for Trained offline: a new
 * version's network (and runtime) is saved by its page after activation. So
 * is the runtime of one who asked on this page while its worker was not
 * there yet: a first install that outlasted the save's wait for it. */
function fillRequested(info) {
  if (filled || !info || !(info.aiRequested || wanted) || info.aiReady || !info.hasModel || !info.coreReady || !navigator.onLine) return;
  filled = true;
  void prepareOfflineAi().catch(() => {});
}

// The game and graphics are mandatory, not an optional offline pack. Repair
// an evicted or interrupted core cache automatically, without requesting AI.
async function prepareCore(info) {
  update(info);
  if (info.coreReady) {
    update({ coreWarning: '' });
    return info;
  }
  if (coreJob) return coreJob;
  coreJob = (async () => {
    update({ coreWarning: '' });
    try {
      const ready = await request('MAHJONG_PREPARE_CORE');
      update({ ...ready, coreWarning: '' });
      return ready;
    } catch (error) {
      // Storage that refuses says so itself, by what it refused: a reconnect
      // would not help it.
      update({ coreReady: false, coreWarning: error.name === 'NetworkStorageError' ? error.message
        : `Game and tile download incomplete: ${error.message.replace(/\.?$/, '.')} It will retry automatically when you reconnect or reopen the app.` });
      return null;
    }
  })().finally(() => { coreJob = null; });
  return coreJob;
}
/** An install that outlasts the page's wait finishes later by itself, and
 * its worker then takes control of the page. Nothing else would look again
 * until a reconnect or a return to the app, so this does, once. */
let refreshOnControl = false;
function refreshWhenControlled() {
  if (refreshOnControl) return;
  refreshOnControl = true;
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    refreshOnControl = false;
    void refreshOffline().catch(() => {});
  }, { once: true });
}
/** Where the network stands while no trained save runs: 'ready' where its
 * verified write's record is stored, and otherwise 'none', or 'refused' still
 * where storage refused it (OfflineState.network).
 * A returning player's stored network is said at the start, without
 * waiting for the worker, and a later look notices one the browser evicted.
 * A save under way, or bytes storage refused that the opponent's worker
 * holds, say for themselves. */
async function knowNetwork() {
  if (aiJob || heldOnly) return;
  let stored = false;
  try { stored = await networkIsStored(); } catch { /* Unknown is not stored. */ }
  if (aiJob || heldOnly) return;
  if (stored) networkStored();
  update({ network: stored ? 'ready' : state.network === 'refused' ? 'refused' : 'none' });
}
export function startOffline() {
  // The site's data was deleted under the open page: its worker went with it,
  // and all that was saved. The game is saved again, as on a first visit, and
  // a network only once Trained is next asked for.
  if (worker?.state === 'redundant') {
    boot = worker = null;
    wanted = hadNetwork = false;
    update({ coreReady: false, aiReady: false });
  }
  if (boot) return boot;
  const attempt = (async () => {
    if (unsupported()) {
      startSays('unavailable', 'Offline saving is unavailable here. Keep a connection for this session.', { supported: false });
      return null;
    }
    void knowNetwork();
    let registration = null;
    try {
      // Existing registration is local. Never make a successful online check
      // a prerequisite for launching an already downloaded app on a plane.
      hearInstalls();
      registration = await navigator.serviceWorker.getRegistration(base.href);
      if (registration?.scope !== base.href || registration?.active?.scriptURL !== script) registration = null;
      if (!registration) registration = await navigator.serviceWorker.register(script, { scope: base.href, updateViaCache: 'none' });
      // A first visit's worker saves the whole game and every tile graphic
      // before it activates. The install reports no progress, so say that it
      // is running; a Trained player's network is saved beside it.
      // What an attempt before this one said of its failure is over with it.
      const installing = !registration.active;
      if (installing) update({ installing: true, coreWarning: '' });
      try { await activated(registration); }
      finally { if (installing) update({ installing: false }); }
      worker = registration.active;
      // An install that has activated starts the waits before a retry over:
      // a failure after it, a registration the browser lost, say, waits five
      // seconds again, not the longest wait an earlier install came to.
      retryDelay = RETRY_INSTALL_MS.first;
      // clients.claim() takes control on the first visit.
      if (navigator.serviceWorker.controller?.scriptURL !== script) {
        await new Promise((resolve, reject) => {
          const timer = setTimeout(() => finish(new Error('Reload once to enable offline play.')), 15000);
          const finish = error => {
            clearTimeout(timer); navigator.serviceWorker.removeEventListener('controllerchange', changed);
            if (error) reject(error); else resolve();
          };
          const changed = () => { if (navigator.serviceWorker.controller?.scriptURL === script) finish(); };
          navigator.serviceWorker.addEventListener('controllerchange', changed); changed();
        });
      }
      startSays('ready', '', { supported: true });
      const info = await prepareCore(await withNetwork(await request('MAHJONG_STATUS')));
      // This version's own network first; a waiting update's queues behind it.
      fillRequested(info);
      recordPick(info);
      observeUpdates(registration);
      void persistentStorage();
      void lookForUpdate();
      return state;
    } catch (error) {
      worker = null;
      if (registration) {
        // Saving works here and has not finished: an install still running
        // or one that failed, or a page a hard reload loaded past its
        // worker. Say which, beside the game's own status, and drop what an
        // earlier attempt that never reached a worker said.
        startSays('checking', '', { supported: true, coreReady: false, aiReady: false, coreWarning: error.message });
        refreshWhenControlled();
      } else if (error.name === 'TypeError') {
        // How a browser says that it could not fetch the worker's own file:
        // the connection failed, not storage, and the next try may do.
        retryInstall();
        startSays('checking', '', { supported: true, coreReady: false, aiReady: false,
          coreWarning: 'The game could not be saved yet. It will be tried again; stay connected.' });
      } else {
        startSays('unavailable', `Offline saving is not ready: ${error.message}`, { supported: false, coreReady: false, aiReady: false });
      }
      return null;
    }
  })();
  // Only a boot that reached the service worker is kept. One that did not (a
  // first visit that lost its connection, an install still running, a hard
  // reload) is tried again by the next caller: a reconnect or return to the
  // app, a Trained opponent's retry, or a worker taking control.
  boot = attempt;
  void attempt.then(result => { if (!result && boot === attempt) boot = null; });
  return attempt;
}
export async function refreshOffline() {
  await startOffline();
  if (!worker) return null;
  void lookForUpdate();
  void knowNetwork();
  const info = await prepareCore(await withNetwork(await request('MAHJONG_STATUS')));
  // A connection that returns may still owe a requested network its save.
  fillRequested(info);
  recordPick(info);
  return info;
}
/** Saves the trained network this page plays, with its runtime. It is
 * downloaded only when a Trained player is chosen (or was, in an earlier
 * version), and one job runs at a time.
 *
 * Its two parts run side by side, and the save is whole when both are done,
 * in either order, and the worker has been told. The page begins the network
 * at once. It waits for no service worker: a first visit's worker is still
 * saving the game then, and the first Trained move waits for the network
 * alone (prepareNetwork). The runtime follows, by the worker that serves it,
 * once that worker is there. A network that cannot be had ends the job there
 * and then, so that a retry starts another; a runtime that cannot be saved
 * is said once the network has been.
 *
 * While it runs the phase is 'ai', and the progress is the percent of the
 * network received: what the table's note calls it, and nearly all of the
 * save, the runtime being four megabytes of its sixty and more. It is held
 * at 99 until the runtime is saved too and the worker told, so that it never
 * says a save is whole that is not. Where the network itself stands is said
 * apart from the whole save, in `network` (OfflineState.network): the
 * opponent plays as soon as the network is in hand, while the phase may stay
 * 'ai' for the runtime.
 *
 * Once storage has refused the network in this page, it starts again only when
 * the player asks (`byPlayer`, the offline panel's button); asked otherwise,
 * by a new game or the opponent's worker, it answers null at once and leaves
 * the network's state as it stands: 'ready' while that worker holds the
 * bytes it was handed, 'refused' once they have gone (networkReleased). One
 * refused on an earlier visit is said to be so again, and not downloaded for
 * it (storeNetwork), until the player asks or it is found stored. */
export function prepareOfflineAi({ byPlayer = false } = {}) {
  if (!RUNS_TRAINED) return Promise.resolve(null);
  if (aiJob) return aiJob;
  if (refusedHere && !byPlayer) return Promise.resolve(null);
  if (byPlayer) {
    hadNetwork = false;
    try { localStorage.removeItem(REFUSED_KEY); } catch { /* Nothing is remembered here. */ }
  }
  refusedHere = false;
  wanted = true;
  heldOnly = false;
  networkTaken = false;
  let handOver, over = false;
  const inHand = new Promise(resolve => { handOver = resolve; });
  const job = saveTrained(handOver, () => !over, () => { over = true; }).finally(() => {
    over = true; aiJob = null;
    // Bytes storage refused that no opponent's worker asked for are gone
    // with the job: a Trained opponent would download the network again.
    if (heldOnly && !networkTaken) { heldOnly = false; networkJob = null; update({ network: 'refused' }); }
  });
  // Settled as soon as the network is in hand, or with the job where it ends
  // without one: after the job has been let go, so that whoever hears that
  // the network failed can ask again at once and start another.
  networkJob = Promise.race([inHand, job.then(() => null)]);
  networkJob.catch(() => {});
  aiJob = job;
  return job;
}
/** What the opponent's worker waits for before it loads the network, and no
 * more: the network's part of prepareOfflineAi, which this starts. It
 * answers as soon as the page has the network in hand: null where it is
 * stored, or where the page leaves it to that worker to fetch (nothing can
 * be saved here, or storage has no room for it), and `{ unstoredNetwork }`,
 * verified bytes storage refused, for that worker to take over. It fails
 * where the network could not be had, and where this browser cannot run it,
 * before any worker is made. Whether the runtime is saved yet is
 * not its business: the worker loads it from the site either way. */
export function prepareNetwork() {
  if (!RUNS_TRAINED) return Promise.reject(new Error(CANNOT_RUN));
  void prepareOfflineAi().catch(() => {});
  // Not started again after storage refused (prepareOfflineAi): the worker
  // fetches the network for itself, as where nothing can be saved.
  if (!aiJob) return Promise.resolve(null);
  networkTaken = true;
  return networkJob;
}
/** Told by the opponent's side (policy.js) when the worker that took bytes
 * storage refused, or was to take them, is gone: the next one would fetch
 * the network itself, so it is no longer 'ready'. A stored network stays. */
export function networkReleased() {
  if (!heldOnly || aiJob) return;
  heldOnly = false;
  update({ network: 'refused' });
}
/** One trained save (prepareOfflineAi). `handOver(handed)` is told the moment
 * the network is in hand, `live()` says whether the job still runs, and
 * `end()` says it no longer does: its runtime part can outlast it, and then
 * says nothing more. */
async function saveTrained(handOver, live, end) {
  // Nothing can be saved here. The start says so, and the opponent's worker
  // fetches the network for itself: online-only browsers still work. The
  // network is left at 'none', since that worker has it all to fetch.
  if (unsupported()) { await startOffline(); return null; }
  const network = playedNetwork(), url = networkUrl(network);
  // How much of the network is in hand, from 0 to 1.
  let received = 0;
  const saving = () => {
    if (live()) trainedSays('ai', '', { progress: Math.min(99, Math.floor(100 * received)) });
  };
  // Where the network stands, said only while the job runs, and whether it
  // has been had: stored, or refused by storage.
  const networkIs = network => { if (live()) update({ network }); };
  let had = false;
  // The runtime, by the worker that serves it, once that worker is there:
  // on a first visit after its install, which the network does not wait for.
  // This adds only the runtime. Core preparation has its own automatic
  // startup/reconnect path and is not opt-in.
  const saveRuntime = async () => {
    if (!(await startOffline())) return null;
    const info = await withNetwork(await request('MAHJONG_STATUS'));
    if (live()) update(info);
    if (info.aiReady) return info;
    saving();
    await request('MAHJONG_PREPARE_AI');
    return info;
  };
  // Judged below, once the network is in hand.
  const runtime = saveRuntime();
  runtime.catch(() => {});
  try {
    // Storage that refuses, the network or the runtime, leaves online play
    // as it was: said as a warning at the end, never as a failed download.
    let handed = null, refused = null, networkRefused = false;
    const stored = await networkIsStored(url, network);
    if (stored) { received = 1; networkStored(); networkIs('ready'); }
    else {
      networkIs('downloading');
      saving();
      try {
        await saveNetwork(url, network, { own: true, onProgress: ({ bytes, total }) => {
          received = total ? bytes / total : 0;
          networkIs('downloading');
          saving();
        }, onWaiting: () => networkIs('waiting') });
        networkStored();
        received = 1;
        networkIs('ready');
        saving();
      } catch (error) {
        if (error.name !== 'NetworkStorageError') throw error;
        refused = error;
        networkRefused = true;
        // Bytes verified but refused by storage go to the opponent's worker,
        // which would otherwise download the same network again. Without
        // them, as where storage had no room for the download, that worker
        // fetches the network itself.
        if (error.bytes) {
          handed = { unstoredNetwork: error.bytes };
          heldOnly = true;
          networkIs('ready');
        } else networkIs('refused');
      }
    }
    had = true;
    handOver(handed);
    let info = null;
    try {
      info = await runtime;
      // An install too slow for the page's wait, or that failed once, may
      // have ended well while the network arrived: its worker is there now.
      if (!info && worker) info = await saveRuntime();
    } catch (error) {
      if (error.name !== 'NetworkStorageError') throw error;
      refused ??= error;
    }
    if (refused) {
      if (networkRefused) refusedHere = true;
      trainedSays('incomplete', `${refused.message} Online play is still available.`, { aiReady: false });
      return handed ? { aiReady: false, ...handed } : null;
    }
    // No worker here to keep a runtime: the start says why, and play goes on
    // online. Nor is there anything to tell a worker that found both saved.
    if (!info || (stored && info.aiReady)) { trainedSays(null); recordPick(info); return info; }
    // The worker now keeps this network, the one saved before it, its
    // default and those the player picked, and no other.
    pickRecorded = true;
    const verified = await withNetwork(await request('MAHJONG_NETWORK_SAVED'));
    trainedSays(null, '', { ...verified, progress: 100 });
    void persistentStorage(true);
    return verified;
  } catch (error) {
    // Over before the failure is said: a runtime part still running would
    // otherwise say 'ai' over it again, in the turns before the job settles
    // and its finally ends it.
    end();
    // A network that could not be had is none; one in hand stays as it was
    // said when the runtime, or the word to the worker, failed after it.
    trainedSays('incomplete', `AI download incomplete: ${error.message}`, { aiReady: false, ...(had ? {} : { network: 'none' }) });
    void lookForUpdate();
    throw error;
  }
}
