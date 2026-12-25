/** Worker ownership, bounded requests and explicit retry. A broken worker is
 * discarded; retry never reuses a rejected loading promise or a hung process. */
/* global __RUNTIME_DIRECTORY__ */
import { networkReleased, prepareNetwork, refreshOffline } from './offline.js';
import { networkIsStored } from './network-store.js';
import { networkUrl, playedNetwork } from './trained-network.js';
import { RUNS_TRAINED } from './trained-support.js';
import { MEMORY_LIMITS_MIB, nextMemoryLimit } from './memory-budget.js';
import { batchesOnCard, resetCard } from './gpu-batches.js';
import { networkHeld } from './network-held.js';
import { deadline } from './awake.js';

/** The trained opponent: the network itself, not a small copy taught to
 * imitate it. It reads Mortal's 1012 planes, which the engine in this page
 * builds, and answers in Mortal's forty-six moves, which the engine turns
 * back into moves it can play. A page plays one network, the one its player
 * picked, so every request names that one.
 */
// The runtime's folder is named by its contents (scripts/copy-runtime.mjs), so
// its address never serves another version's bytes, from any cache.
const runtimeBase = () => new URL(__RUNTIME_DIRECTORY__, document.baseURI).href;
// Two phases, two deadlines. Loading the network into a fresh worker can mean
// downloading 59 MB, which takes minutes on a slow link, so it is bounded by
// silence: a worker that reports nothing for this long has stalled. Only a
// worker holding the network is given a decision's deadline, and only from
// when it begins the decision. It answers its requests in turn, so a decision
// sent behind another, such as a review's batch, waits its turn untimed: that
// wait is the batch's, which the batch's own deadline bounds (backstop).
const DECISION_MS = 20000;
const LOADING_SILENCE_MS = 120000;
let worker = null;
let loaded = false;
let loading;
// Preparation belongs to the runtime lifetime, not to every decision. Even
// when durability is unavailable, a verified resident network can keep playing.
// Explicit downloads and foreground status checks still verify offline storage.
// It is the page's own save of the network and no more (prepareNetwork): the
// worker is asked once the page has the network in hand, so that it never
// fetches a second copy beside the page's, and it does not wait for the
// runtime to be saved, which it loads from the site.
let preparation = null;
// Verified network bytes that offline storage refused, for the next worker.
let unstored = null;
let generation = 0;
let memoryLimitMiB = MEMORY_LIMITS_MIB[0];
let nextId = 1;
const waiting = new Map();
let onProgress = null;
let onLoading = null;

// The network's start is when the page takes the most memory, and a phone short
// of it closes the page there. A restored match asks at once, so each later
// opening was closed too. A mark stands from a worker's start until it has
// answered once, or is let go, as when the page is left in the ordinary way: a
// page that finds it as it loads leaves its first question to the player's
// Retry, or to Club. It is down where the page may be closed for any other
// reason: between a start nobody asked for yet (warmPolicy) and the first
// question, while the player thinks, and while the page is out of sight.
const STARTING_KEY = 'riichi.trained.starting.v1';
const CLOSED_STARTING = 'This page closed while Trained AI was starting.';
let starting = false;
function markStarting(on) {
  starting = on;
  try { if (on && document.visibilityState !== 'hidden') localStorage.setItem(STARTING_KEY, '1'); else localStorage.removeItem(STARTING_KEY); } catch { /* Not remembered, then. */ }
}
document.addEventListener?.('visibilitychange', () => { if (starting) markStarting(true); });
const marked = () => { try { return localStorage.getItem(STARTING_KEY) !== null; } catch { return false; /* Nothing is remembered here. */ } };
let closedStarting = marked();
/** Whether the page before this one was closed as the network started. A mark
 * found as this one loaded, and gone since, was another window's. */
const foundClosed = () => (closedStarting &&= marked());
// Whether this worker has answered a question, and whether a start nobody had
// asked for has failed in this page.
let proven = false, warmFailed = false;

export function reportProgress(callback) { onProgress = callback; }

/** Tells `callback` what the worker last said of its network while it loads
 * it, downloading it itself where the page did not save it first, and ''
 * once it holds it or is ended: what Watch, a guided game and the reviews
 * show beside their own "thinking", as Play's table shows the notes given to
 * reportProgress. */
export function reportLoading(callback) { onLoading = callback; }

/** Whether the opponents' worker holds the network now, loaded and ready
 * for a decision: what a new game reads to know the network is at hand
 * where the page holds none of its own (opponents.js trainedAtHand). Said to
 * network-held.js as it changes, for the components that name a wait. */
export function networkInWorker() { return Boolean(worker) && loaded; }

export function resetPolicy(reason = new DOMException('Match changed', 'AbortError')) {
  generation++;
  preparation = null;
  unstored = null;
  // Bytes storage refused went with this worker, or with `unstored`: the
  // next worker fetches the network, which the page then no longer has.
  networkReleased();
  const old = worker;
  worker = null;
  loaded = false;
  networkHeld(false);
  clearInterval(loading);
  if (old) markStarting(false);
  old?.terminate();
  for (const pending of waiting.values()) pending.reject(reason);
  waiting.clear();
  onLoading?.('');
  // A review's batches waiting on the graphics card are dropped the same way;
  // the card's own worker stays (gpu-batches.js).
  resetCard(reason);
}

/** Restarts the loading phase's deadline for this worker. */
function stillLoading(current) {
  clearInterval(loading);
  loading = deadline(LOADING_SILENCE_MS, () => {
    if (worker === current) resetPolicy(new Error('The trained network stopped loading. Check the connection and retry.'));
  });
}

/** The worker holds the network and begins its next request now: once it has
 * loaded the network, and again as it answers each request. Decisions still
 * waiting are queued there from now, each timed by its backstop until the
 * worker begins it. */
function networkLoaded() {
  if (!loaded) onLoading?.('');
  loaded = true;
  networkHeld(true);
  clearInterval(loading);
  for (const request of waiting.values()) request.queued();
}

/** How long the decision `id` may wait in a worker holding the network and
 * then run, should the worker never say that it has begun it: its own
 * deadline and those of the requests ahead of it, every one still waiting
 * that was sent before it, counted from when it was sent or the network
 * loaded, and again from each answer. The worker runs those in turn, and
 * each ends the worker if it runs past its own deadline, so a worker that
 * keeps to them begins this one in time. One that falls silent, as a worker
 * that dies without an error does, is ended here, a deadline after its last
 * answer, and every request still waiting fails with it, as when a request
 * runs out of time. */
function backstop(id) {
  let total = 0;
  for (const [other, request] of waiting) {
    total += request.timeout;
    if (other === id) break;
  }
  return total;
}

function preparePolicy() {
  if (!preparation) {
    const held = prepareNetwork().then(prepared => {
      if (preparation === held) unstored = prepared?.unstoredNetwork ?? null;
    }, error => {
      if (preparation === held) preparation = null;
      throw error;
    });
    preparation = held;
  }
  return preparation;
}

function ensureWorker() {
  if (worker) return worker;
  const current = new Worker(new URL('./policy.worker.js', import.meta.url), { type: 'module' });
  worker = current;
  loaded = false;
  proven = false;
  networkHeld(false);
  markStarting(true);
  stillLoading(current);
  current.onmessage = ({ data }) => {
    if (worker !== current) return;
    const { id, action, analysis, analyses, error, progress, ready, memory, warm } = data;
    const pending = waiting.get(id);
    // Initialization and memory failures poison ORT inside this worker. All
    // modes need a fresh runtime on retry, including after a cancelled call.
    if (error) {
      const larger = pending && memory?.limitMiB === memoryLimitMiB ? nextMemoryLimit(memoryLimitMiB, memory) : null;
      if (larger) {
        // Keep unresolved decisions and their original position. Release
        // the old reservation before asking the browser for bounded headroom.
        worker = null;
        current.terminate();
        // The replacement loads the network again, and fetches it where
        // the one ended held bytes storage refused.
        networkReleased();
        memoryLimitMiB = larger;
        onProgress?.('retrying the agent with more memory');
        onLoading?.('retrying the agent with more memory');
        try { for (const request of waiting.values()) request.dispatch(); }
        catch (failure) { resetPolicy(failure); }
      } else {
        // A memory failure nothing larger can fix starts the next runtime
        // small again; any other failure keeps the ceiling that was found to
        // work, so a retry does not repeat the whole fail-and-grow cycle.
        if (memory) memoryLimitMiB = MEMORY_LIMITS_MIB[0];
        resetPolicy(new Error(error));
      }
      return;
    }
    if (progress) {
      // While the network loads, a note about any request is the worker's
      // sign of life: a cancelled request's download serves the next one.
      // The note that it is ready ends the loading words, so that the table
      // says who is thinking. The worker says it again as it begins each
      // later request, which goes no further than here; a worker replaced
      // after a memory failure starts unloaded.
      if (!loaded) {
        if (ready) networkLoaded(); else { stillLoading(current); onLoading?.(progress); }
        onProgress?.(ready ? '' : progress);
      }
      // The worker says the network is ready as it begins each request, so
      // that request's own deadline runs from now: until now it waited for
      // the requests ahead of it.
      if (ready) pending?.begun();
      return;
    }
    // An answer, from any request, means the network ran: it is loaded
    // whether or not the worker said so first. It also means the worker goes
    // on to its next request now, so the requests still waiting, none of them
    // begun yet, are timed from here. This one is settled first, so that it
    // counts in none of their backstops.
    proven ||= !warm;
    pending?.resolve(analyses ?? analysis ?? action);
    // A question that came while the network was loaded for none is the first.
    if (proven || !waiting.size) markStarting(false);
    networkLoaded();
  };
  current.onerror = (event) => {
    if (worker === current) resetPolicy(new Error(event.message || 'Trained AI failed'));
  };
  current.onmessageerror = () => {
    if (worker === current) resetPolicy(new Error("Trained AI's answer could not be read"));
  };
  return current;
}

export async function modelIsAvailable() {
  if (!RUNS_TRAINED) return false;
  // Loaded, it plays on whatever is stored or can be reached.
  if (networkInWorker()) return true;
  try {
    // Offline, the runtime must be saved too, and only the service worker's
    // aiReady covers both. The opponent's worker can store the network by
    // itself before a worker controls the page, and nothing then saves the
    // runtime: offering Trained would fail at its first move.
    if (!navigator.onLine) return Boolean((await refreshOffline())?.aiReady);
    // Online, held here already, or the bucket answers; the server has the
    // runtime.
    if (await networkIsStored()) return true;
    const response = await fetch(networkUrl(playedNetwork()), { method: 'HEAD', signal: AbortSignal.timeout(10000) });
    return response.ok;
  } catch { return false; }
}

/** The network's answer for this position: its best legal move, which is
 * never sampled, with its weights, its value and its belief. A Trained
 * opponent plays that move and the advisers show the rest. The deadline
 * bounds the decision from when the worker begins it, not the load, nor its
 * wait behind the worker's other requests. */
export function analyzePolicy(planes, mask, signal) {
  return requestPolicy(planes, mask, DECISION_MS, signal);
}

/** Has the worker load the network before anybody asks it anything, for a
 * table with a Trained seat and the network at hand, or refused by storage and
 * that worker's to download (App): the second or more that takes, far more on
 * a phone, then lies behind the player's own thinking and not behind their
 * first tile. It is a request like any other, so that it is handed bytes
 * storage refused and is given more memory where the first ceiling is too low,
 * but one that fails says nothing: the first question asks again, and says
 * why. Nothing is started where a worker is there or on its way, where the
 * page was closed as one started, nor again once this failed. */
export function warmPolicy() {
  if (worker || preparation || foundClosed() || warmFailed) return;
  requestPolicy(null, null, DECISION_MS).catch(error => { warmFailed ||= error?.name !== 'AbortError'; });
}

/** The best legal move and weights of several positions, asked in one
 * forward pass, in the order given: what a whole-game review asks of the
 * network. Each position is `{ planes, mask }`. The deadline grows with the
 * batch, since a slow phone takes a good part of a second a position. Once
 * the graphics card has shown that it answers as this worker does, faster,
 * batches of two or more go to it instead (gpu-batches.js), whose `dropped`
 * a caller that keeps its signal back hands on. */
export function analyzeBatch(positions, signal, dropped) {
  if (!positions.length) return Promise.resolve([]);
  return batchesOnCard(positions, signal, batchOnWasm, dropped);
}

function batchOnWasm(positions, signal) {
  const width = positions[0].planes.length;
  const planes = new Float32Array(positions.length * width);
  positions.forEach((position, index) => planes.set(position.planes, index * width));
  const mask = positions.flatMap(position => Array.from(position.mask));
  return requestPolicy(planes, mask, DECISION_MS * Math.ceil(positions.length / 4), signal, positions.length);
}

async function requestPolicy(planes, mask, timeout, signal, count) {
  if (foundClosed()) { closedStarting = false; throw new Error(CLOSED_STARTING); }
  // Prepare once before any deadline starts. Cache eviction or a failed
  // persistence retry must not gate a network already resident in ORT.
  if (signal?.aborted) throw new DOMException('Match changed', 'AbortError');
  // A transferred observation cannot be replayed after a memory-limit retry.
  // Retain this small snapshot until the decision settles; send a copy below.
  planes = planes?.slice();
  mask = Array.from(mask ?? []);
  const owner = generation;
  const prepared = preparePolicy();
  if (signal) {
    await new Promise((resolve, reject) => {
      const abort = () => { signal.removeEventListener('abort', abort); reject(new DOMException('Match changed', 'AbortError')); };
      signal.addEventListener('abort', abort, { once: true });
      prepared.then(value => { signal.removeEventListener('abort', abort); resolve(value); },
        error => { signal.removeEventListener('abort', abort); reject(error); });
      if (signal.aborted) abort();
    });
  } else await prepared;
  if (signal?.aborted || owner !== generation) throw new DOMException('Match changed', 'AbortError');
  return new Promise((resolve, reject) => {
    const id = nextId++;
    // A match that ends drops its own request and no more: the worker,
    // with the runtime and the model loaded, stays for the next match, unless
    // no seat of that one asks it (App, start).
    const abort = () => {
      finish(reject, new DOMException('Match changed', 'AbortError'));
      // Drop queued work for an edited physical position or a closed match.
      // Active inference can finish; its tensors are still disposed normally.
      try { worker?.postMessage({ cancel: id }); } catch { /* A failed worker is handled by its error event. */ }
    };
    let timer;
    const finish = (callback, value) => {
      clearInterval(timer);
      signal?.removeEventListener('abort', abort);
      waiting.delete(id);
      callback(value);
    };
    // Either clock, run out, ends the worker and every request waiting on it.
    // The failures name Trained AI, which may be the reviewer at a table where
    // no trained opponent sits.
    const time = ms => {
      clearInterval(timer);
      timer = deadline(ms, () => resetPolicy(new Error('Trained AI did not answer in time')));
    };
    // Queued in a worker holding the network, this decision is timed by its
    // backstop, and once the worker begins it by its own deadline. A worker
    // still loading the network queues it when it is ready; a replacement
    // worker loads it again first.
    const dispatch = () => {
      clearInterval(timer);
      const copy = planes?.slice();
      const target = ensureWorker();
      if (copy && !proven) markStarting(true);
      const message = { id, url: networkUrl(playedNetwork()), runtimeBase: runtimeBase(),
        scope: new URL('./', document.baseURI).href, memoryLimitMiB, ...(copy ? { planes: copy, mask, details: true } : { warm: true }) };
      if (count) message.count = count;
      const transfer = copy ? [copy.buffer] : [];
      // A fresh worker is handed bytes storage refused rather than fetch them.
      if (unstored && !loaded) {
        message.network = unstored;
        transfer.push(unstored.buffer);
        unstored = null;
      }
      target.postMessage(message, transfer);
      if (loaded) time(backstop(id));
    };
    waiting.set(id, { resolve: (value) => finish(resolve, value), reject: (error) => finish(reject, error),
      dispatch, timeout, queued: () => time(backstop(id)), begun: () => time(timeout) });
    signal?.addEventListener('abort', abort, { once: true });
    try {
      dispatch();
    } catch (error) {
      resetPolicy(error);
    }
  });
}
