import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { setImmediate } from 'node:timers/promises';
import { parse } from 'svelte/compiler';
import { deadline } from '../src/lib/awake.js';
import { watchModelAvailability } from '../src/lib/model-availability.js';
import * as tables from '../src/lib/physical-position.js';
import { WINDS } from '../src/lib/tiles.js';
import { repeatedClick } from '../src/lib/ui.js';
import { loadModule } from './fixtures/load-module.js';

const { countedWall, emptyPosition: newTable, parseTiles, recordDiscard, recordDraw } = tables;
const read = path => readFileSync(new URL(path, import.meta.url), 'utf8');
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
};
function client(t, prepareNetwork) {
  const workers = [];
  class Worker {
    constructor() { this.messages = []; this.terminated = false; workers.push(this); }
    postMessage(message) { this.messages.push(message); }
    terminate() { this.terminated = true; }
    answer(payload = { action: 0 }) {
      this.onmessage({ data: { id: this.messages.filter(m => m.id != null).at(-1).id, ...payload } });
    }
  }
  const api = loadModule('policy.js', {
    document: { baseURI: 'https://test.invalid/mahjong/' },
    URL, DOMException, Worker, clearInterval, deadline, prepareNetwork, networkReleased: () => {}, networkHeld: () => {}, __RUNTIME_DIRECTORY__: 'ort/0123abcd/',
    // The memory allocator and model transport have their own integration tests.
    MEMORY_LIMITS_MIB: [256, 512, 1024], nextMemoryLimit: () => null,
    networkUrl: network => network.url, playedNetwork: () => ({ url: 'https://test.invalid/network' }),
    networkIsStored: async () => false, batchesOnCard: (positions, signal, wasm) => wasm(positions, signal), resetCard: () => {},
  }, ['analyzePolicy', 'resetPolicy']);
  t.after(() => api.resetPolicy());
  return { api, workers, ask: signal => api.analyzePolicy(new Float32Array(34), [1], signal) };
}

test('warm decisions do not recheck, hash or fetch offline model bytes', async t => {
  let preparations = 0;
  const { ask, workers } = client(t, async () => {
    preparations++;
    assert.equal(preparations, 1, 'warm inference must not enter offline preparation');
    return { aiReady: true };
  });
  for (let i = 0; i < 4; i++) {
    const result = ask();
    await setImmediate();
    assert.equal(workers.length, 1);
    workers[0].answer();
    assert.equal(await result, 0);
  }
  assert.equal(preparations, 1);
});

test('cold concurrent requests share preparation and cancel independently', async t => {
  const download = deferred(); let preparations = 0;
  const { ask, workers } = client(t, () => { preparations++; return download.promise; });
  const abort = new AbortController();
  const first = ask(abort.signal), rejected = assert.rejects(first, { name: 'AbortError' });
  const second = ask();
  assert.equal(preparations, 1);
  abort.abort(); await rejected;
  download.resolve(null); await setImmediate();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].messages.length, 1);
  workers[0].answer(); await second;
});

test('failed preparation is retryable without poisoning the client', async t => {
  let preparations = 0;
  const { ask, workers } = client(t, async () => {
    if (++preparations === 1) throw new Error('interrupted download');
    return null;
  });
  await assert.rejects(ask(), /interrupted download/);
  const retry = ask(); await setImmediate(); workers[0].answer(); await retry;
  assert.equal(preparations, 2);
});

test('worker failure invalidates preparation and a late old reply cannot answer the retry', async t => {
  let preparations = 0;
  const { ask, api, workers } = client(t, async () => { preparations++; return null; });
  const first = ask(); await setImmediate(); workers[0].answer(); await first;
  const second = ask(), failed = assert.rejects(second, /broken worker/);
  await setImmediate(); workers[0].answer({ error: 'broken worker' }); await failed;
  assert.equal(workers[0].terminated, true);
  const retry = ask(); await setImmediate();
  assert.equal(preparations, 2); assert.equal(workers.length, 2);
  workers[0].answer({ error: 'late failure' });
  assert.equal(workers[1].terminated, false);
  workers[1].answer(); await retry;
  api.resetPolicy();
});

test('reset during preparation prevents stale work from entering a replacement runtime', async t => {
  const downloads = [];
  const { ask, api, workers } = client(t, () => {
    const download = deferred(); downloads.push(download); return download.promise;
  });
  const old = ask(), rejected = assert.rejects(old, { name: 'AbortError' });
  api.resetPolicy();
  const current = ask();
  downloads[0].resolve(null); await rejected;
  assert.equal(workers.length, 0);
  downloads[1].resolve(null); await setImmediate();
  assert.equal(workers.length, 1); workers[0].answer(); await current;
});

function availability(t, probe, refreshOffline = async () => {}, started = undefined) {
  const values = [], events = new EventTarget(), page = new EventTarget();
  page.visibilityState = 'visible';
  let publish, hold, watching = 0;
  const watched = callback => { watching++; return callback; };
  const stop = watchModelAvailability({ probe, refreshOffline, started, events, page,
    watchOffline(callback) { publish = watched(callback); callback({ aiReady: false }); return () => { watching--; }; },
    watchHeld(callback) { hold = watched(callback); callback(false); return () => { watching--; }; },
    onChange(value) { values.push(value); },
  });
  t.after(stop);
  return { values, events, page, stop, publish: info => publish(info), hold: held => hold(held), unsubscribed: () => watching === 0 };
}

test('Trained becomes available on reconnect after a failed startup probe', async t => {
  let online = false, checks = 0, refreshes = 0;
  const view = availability(t, async () => { checks++; return online; }, async () => { refreshes++; });
  await setImmediate(); assert.equal(view.values.at(-1), false);
  online = true; view.events.dispatchEvent(new Event('online'));
  await setImmediate();
  assert.equal(view.values.at(-1), true); assert.equal(checks, 2); assert.equal(refreshes, 1);
});

test('verified downloads enable Trained immediately and supersede a stale negative probe', async t => {
  const probe = deferred();
  const view = availability(t, () => probe.promise);
  view.publish({ aiReady: true });
  assert.deepEqual(view.values, [true]);
  probe.resolve(false); await setImmediate();
  assert.deepEqual(view.values, [true]);
});

test('the network in the opponents\' worker enables Trained, though the look at the host failed or has not ended', async t => {
  // As where nothing can be saved: the worker fetched the network itself.
  const failed = availability(t, async () => false);
  await setImmediate();
  failed.hold(true);
  assert.deepEqual(failed.values, [false, true]);
  // The worker gone, the network was had all the same, until a later look says otherwise.
  failed.hold(false);
  assert.equal(failed.values.at(-1), true);
  failed.events.dispatchEvent(new Event('online'));
  await setImmediate();
  assert.equal(failed.values.at(-1), false);
  const look = deferred(), slow = availability(t, () => look.promise);
  slow.hold(true);
  look.resolve(false); await setImmediate();
  assert.deepEqual(slow.values, [true]);
});

test('a player who comes back while the page still starts does not begin the save for offline play beside it', async t => {
  const start = deferred();
  let refreshes = 0, checks = 0;
  const view = availability(t, async () => { checks++; return false; }, async () => { refreshes++; }, start.promise);
  view.page.dispatchEvent(new Event('visibilitychange'));
  view.events.dispatchEvent(new Event('online'));
  await setImmediate();
  assert.deepEqual([checks, refreshes], [3, 0], 'the host is looked at all the same');
  start.resolve(); await setImmediate();
  assert.equal(refreshes, 2);
  view.events.dispatchEvent(new Event('online')); await setImmediate();
  assert.equal(refreshes, 3, 'and at once from there on');
});

test('foreground checks retry independently of a failed offline refresh', async t => {
  let checks = 0;
  const view = availability(t, async () => ++checks > 1, async () => { throw new Error('storage unavailable'); });
  await setImmediate();
  view.page.visibilityState = 'hidden'; view.page.dispatchEvent(new Event('visibilitychange'));
  await setImmediate(); assert.equal(checks, 1);
  view.page.visibilityState = 'visible'; view.page.dispatchEvent(new Event('visibilitychange'));
  await setImmediate(); assert.equal(view.values.at(-1), true);
});

test('newer availability results win and unmount removes listeners and ignores late results', async t => {
  const checks = [];
  const view = availability(t, () => { const p = deferred(); checks.push(p); return p.promise; });
  view.events.dispatchEvent(new Event('online'));
  checks[1].resolve(true); await setImmediate();
  checks[0].resolve(false); await setImmediate();
  assert.deepEqual(view.values, [true]);
  view.events.dispatchEvent(new Event('online'));
  view.stop(); checks[2].resolve(false); view.publish({ aiReady: true }); view.hold(true);
  view.events.dispatchEvent(new Event('online')); view.page.dispatchEvent(new Event('visibilitychange'));
  await setImmediate();
  assert.equal(checks.length, 3); assert.equal(view.unsubscribed(), true);
  assert.deepEqual(view.values, [true]);
});

const physicalSource = read('../src/lib/PhysicalPlay.svelte');
const physicalScript = parse(physicalSource, { modern: true }).instance.content;
function editor(table = null, landed = [], held = []) {
  // Execute the real component functions, with runes/lifecycle and the rules
  // engine replaced only at the boundary. This is not a browser-render test.
  const emptyPosition = table ?? (() => ({ wall: 69, kyoku: 1, counters: 0, riichi_sticks: 0, round: 0,
    seat: 0, turn: 0, phase: 'act', first_turns: true, after_quad: false, indicators: [],
    players: Array.from({ length: 4 }, () => ({ score: 31000, hand: [], melds: [], discards: [], riichi: 'none', ippatsu: false, furiten: false })) }));
  const context = vm.createContext({
    structuredClone, ...tables, emptyPosition, $state: Object.assign(value => value, { raw: value => value }), $effect() {}, $props: () => ({}),
    // What the component derives is read once here: the note of a download, of which there is none.
    $derived: value => value, isTrained: agent => agent === 'full', waitingNote: () => '', partedNote: () => ({ words: '', figure: '' }), repeatedClick,
    analysisOf: () => ({ agent_choices: () => [], free() {} }), PhysicalAnalysis: null,
    onMount() {}, onDestroy() {}, TableAdviser: class { cancel() {} }, WINDS, tick: async () => {}, land: (...where) => landed.push(where),
    holdStill: node => { if (node) held.push([node, api.state().players[0].score]); },
  });
  const script = physicalSource.slice(physicalScript.start, physicalScript.end).replace(/^\s*import .*;$/gm, '');
  vm.runInContext(script + `\nloaded = true;
    globalThis.api = { edit, editNumber, endNumberEdit, undo, setDecision, appendPastDiscard, addSet, changeKind, recordEvent, move: kind => { eventKind = kind; },
      state: () => snapshot(), depth: () => history.length,
      block: kind => { saveConflict = kind === 'conflict' ? 'newer table' : ''; unreadable = kind === 'unreadable'; closed = kind === 'closed'; },
      setAgent: value => { agent = value; }, agent: () => agent,
      advised: choices => { analysis = { choices }; analyzedKey = JSON.stringify(position) + agent; }, record, folded: () => { eventOpen = false; },
      said: () => recorded?.key === JSON.stringify(position) ? recorded.message : null, open: () => eventOpen, failure: () => failure, notePresses, pressedOnce,
    };`, context);
  const api = context.api;
  return { ...api, state: () => JSON.parse(JSON.stringify(api.state())) };
}
const score = (p, value) => { p.players[0].score = value; };
const wall = (p, value) => { p.wall = value; };

test('the physical table counts its live wall from what is entered, in whatever order, until a count is typed', () => {
  // West's player, who types the first hand in with its drawn tile, as the
  // page asks, and an opponent's pon only after that seat's discard.
  const e = editor(newTable), left = () => e.state().wall, does = change => { assert.equal(e.edit(change), true); return left(); };
  assert.equal(does(p => { p.seat = p.turn = 2; }), 69);
  assert.equal(does(p => recordDiscard(p, 0, '9p')), 69, 'the dealer had drawn');
  assert.equal(does(p => recordDiscard(p, 1, '9p')), 68);
  does(p => { p.players[2].hand = parseTiles('123m456p789s11223z'); });
  e.setDecision({ currentTarget: { value: 'act' } });
  assert.equal(does(p => { p.drawn = '3z'; }), 67, 'the draw typed in with the hand');
  assert.equal(does(p => recordDiscard(p, 2, '3z')), 67);
  assert.equal(does(p => recordDiscard(p, 0, '1s')), 66, 'East\'s, before anything says it called');
  assert.equal(does(p => { p.players[0].melds.push({ kind: 'pon', tile: '3z', from: 2 }); p.players[2].discards.at(-1).claimed = true; }), 67, 'East\'s pon took the turn');
  assert.equal(does(p => { p.players[1].melds.push({ kind: 'concealed-kan', tile: '9m', from: 0 }); }), 66, 'a kan takes a tile more');
  e.undo(); assert.equal(left(), 67);
  // Discards typed seat by seat count as well, and say the table was joined
  // in mid-hand; the box may be ticked again.
  assert.equal(e.edit(p => { p.first_turns = true; }), true);
  e.appendPastDiscard(3, '9s');
  assert.deepEqual([left(), e.state().first_turns], [66, false]);
  // The player's own count stands, and goes down with the moves recorded.
  for (const value of [undefined, 4, 40]) e.editNumber(value, 'wall', (p, n) => { p.wall = n; p.wall_counted = false; });
  assert.equal(left(), 40);
  e.appendPastDiscard(3, '8s'); assert.equal(left(), 40);
  assert.equal(does(p => recordDiscard(p, 1, '7s')), 39);
  assert.equal(does(p => recordDraw(p, 2, '1m')), 38);
  // A table saved before the page counted keeps the count it was saved with.
  const saved = editor(() => { const p = newTable(); delete p.wall_counted; return { ...p, wall: 50, phase: 'call' }; });
  assert.equal(saved.edit(p => { p.players[0].score = 25000; }), true);
  assert.equal(saved.state().wall, 50); assert.notEqual(countedWall(saved.state()), 50);
});

test('an edit holds what was pressed for it, before anything has moved: a palette, or else its panel', () => {
  const held = [], e = editor(null, [], held), heard = {};
  e.notePresses({ addEventListener(type, note, onItsWayDown) { assert.equal(onItsWayDown, true); heard[type] = note; } });
  // Each press by the places it lies in, from the innermost.
  const inside = (...places) => ({ closest: selector => places.find(place => selector.split(', ').includes(place)) ?? null });
  const edit = score => assert.equal(e.edit(p => { p.players[0].score = score; }), true);
  heard.click({ target: inside('.tile-entry > details', '.physical-seat') }); edit(31100);
  heard.click({ target: inside('.physical-seat') }); edit(31200);
  heard.change({ target: inside('.table-fields') }); edit(31300);
  heard.input({ target: inside('.physical-seat') }); edit(31400);
  assert.deepEqual(held, [['.tile-entry > details', 31000], ['.physical-seat', 31100], ['.table-fields', 31200], ['.physical-seat', 31300]]);
  // A press on the advice, the toolbar or the heading holds nothing.
  heard.click({ target: inside() }); edit(31500);
  assert.equal(held.length, 4);
});

test('a double click on the palette of the next move records one move', () => {
  const e = editor(newTable), river = () => e.state().players[0].discards.map(entry => entry.tile);
  e.move('discard');
  e.recordEvent('9p', { detail: 1, timeStamp: 9000 }); e.recordEvent('9p', { detail: 2, timeStamp: 9160 });
  assert.deepEqual(river(), ['9p']);
  // Safari counts each tap of a finger as a first press.
  e.recordEvent('9p', { detail: 1, timeStamp: 9160 });
  assert.deepEqual(river(), ['9p'], 'the second of a double tap');
  e.recordEvent('9p', { detail: 0, timeStamp: 9200 });
  assert.deepEqual(river(), ['9p', '9p'], 'a key pressed again is meant');
  e.recordEvent('9p', { detail: 1, timeStamp: 9900 }); e.recordEvent('8p', { detail: 1, timeStamp: 9950 });
  assert.deepEqual(river(), ['9p', '9p', '9p', '8p'], 'so are a later press, and another tile');
});

test('the second press of a double click or a double tap on a choice does nothing to what the page brings under it', async () => {
  const e = editor(newTable), heard = {}, west = { kind: 'discard', tile: '3z', label: 'discards the west wind' };
  e.pressedOnce({ addEventListener(type, act, onItsWayDown = false) { heard[type] = [act, onItsWayDown]; } });
  assert.equal(heard.click[1], true, 'before anything under it hears it');
  // What of a press is kept back: its default, a box ticked, and its listeners.
  const kept = (timeStamp, detail = 1) => { const back = []; heard.click[0]({ timeStamp, detail, preventDefault: () => back.push('default'), stopPropagation: () => back.push('listeners') }); return back; };
  e.edit(p => { p.players[0].hand = parseTiles('123m456p789s11234z'); p.drawn = '4z'; });
  assert.deepEqual(kept(100), []);
  // One that could not be recorded has moved nothing.
  e.advised([]); await e.record(west, { detail: 1, timeStamp: 9000 });
  assert.deepEqual(kept(9130), []);
  e.advised([west]); await e.record(west, { detail: 1, timeStamp: 9000 });
  assert.equal(e.state().players[0].discards.length, 1);
  // Safari counts each tap of a finger as a first press, others count on.
  for (const detail of [1, 2]) assert.deepEqual(kept(9130, detail), ['default', 'listeners']);
  assert.deepEqual([kept(9130, 0), kept(9600)], [[], []], 'a key acts, and a later press');
});

test('answering a discard lets go of the replacement\'s tick, and answering a kan keeps it', () => {
  for (const [decision, kept] of [['discard', false], ['concealed-kan', true], ['extended-kan', true], ['act', true]]) {
    const e = editor(newTable); e.edit(p => { p.after_quad = true; });
    e.setDecision({ currentTarget: { value: decision } });
    assert.equal(e.state().after_quad, kept, decision);
  }
});

test('a set entered in a panel ends every ippatsu, and an added kan only once its player throws', () => {
  // West has declared riichi; South's sets are entered in its panel.
  const e = editor(newTable), ticked = () => e.state().players.map(player => player.ippatsu);
  const declare = seat => assert.equal(e.edit(p => { p.players[seat].riichi = 'riichi'; p.players[seat].ippatsu = true; }), true);
  const throws = (seat, tile) => assert.equal(e.edit(p => recordDiscard(p, seat, tile)), true);
  throws(0, '1z'); throws(1, '2z'); throws(2, '6z'); declare(2);
  e.addSet(1);
  assert.deepEqual(ticked(), [false, false, false, false]);
  // The pon is the older set it was: the box is ticked again, and stays while
  // the kan made of it can be robbed (EMA 4.2.1).
  declare(2); throws(3, '7z'); throws(0, '9p');
  e.changeKind(1, 0, 'extended-kan');
  assert.deepEqual(ticked(), [false, false, true, false]);
  throws(1, '4s');
  assert.deepEqual(ticked(), [false, false, false, false]);
  // That turn is over: a riichi after it keeps its ippatsu over South's next
  // discard, and so it does where the kan was taken back in time.
  declare(3); throws(2, '1p'); throws(1, '3s');
  assert.deepEqual(ticked(), [false, false, false, true]);
  e.changeKind(1, 0, 'extended-kan'); e.changeKind(1, 0, 'pon'); throws(1, '2s');
  assert.deepEqual(ticked(), [false, false, false, true]);
  assert.ok(tables.parsePhysical(JSON.stringify({ version: 1, position: e.state() })), 'and the draft is one an older page reads');
});

test('a numeric edit alone enables Undo and restores the pre-edit value', () => {
  const e = editor(); e.editNumber(32000, 'score-0', score);
  assert.equal(e.depth(), 1); assert.equal(e.state().players[0].score, 32000);
  e.undo(); assert.equal(e.depth(), 0); assert.equal(e.state().players[0].score, 31000);
});

test('interleaved tile, number and checkbox edits undo one logical change at a time', () => {
  const e = editor(), initial = e.state();
  e.edit(p => { p.players[0].hand.push('1m'); });
  for (const value of [undefined, 3, 32, 32000]) e.editNumber(value, 'score-0', score);
  e.endNumberEdit(); e.editNumber(60, 'wall', wall); e.endNumberEdit();
  e.edit(p => { p.players[0].furiten = true; });
  assert.equal(e.depth(), 4);
  e.undo(); assert.equal(e.state().players[0].furiten, false); assert.equal(e.state().wall, 60);
  e.undo(); assert.equal(e.state().wall, 69); assert.equal(e.state().players[0].score, 32000);
  e.undo(); assert.equal(e.state().players[0].score, 31000); assert.deepEqual(e.state().players[0].hand, ['1m']);
  e.undo(); assert.deepEqual(e.state(), initial);
});

test('refocusing the same numeric field starts a new step and empty input remains a saved null', () => {
  const e = editor();
  e.editNumber(32000, 'score-0', score); e.endNumberEdit();
  e.editNumber(undefined, 'score-0', score);
  assert.equal(e.state().players[0].score, null); assert.equal(e.depth(), 2);
  e.undo(); assert.equal(e.state().players[0].score, 32000);
  e.editNumber(-100, 'score-0', score);
  assert.equal(e.depth(), 2); e.undo(); assert.equal(e.state().players[0].score, 32000);
});

test('Undo takes back a recorded pass that changed nothing on the table, and only then the discard it answered', async () => {
  const e = editor(), before = e.state();
  e.edit(p => { p.first_turns = false; p.players[0].hand = ['1m', '1m', '4m', '5m', '6m', '1p', '2p', '3p', '7s', '8s', '9s', '1z', '1z']; });
  const mine = e.state(); e.move('discard');
  e.edit(p => { p.phase = 'call'; p.turn = 1; p.pending = '1m'; p.players[1].discards.push({ tile: '1m', order: 0, riichi: false, drawn: false, claimed: false }); });
  const offered = e.state(), depth = e.depth(), pass = { kind: 'pass', tile: null, label: 'passes' };
  e.advised([{ kind: 'pon', tile: null, label: 'calls a triplet' }, pass]);
  await e.record(pass, { detail: 1, timeStamp: 0 });
  assert.match(e.said(), /^East: passes\. /); assert.deepEqual([e.state(), e.depth()], [offered, depth], 'the table is as it was');
  e.undo(); assert.equal(e.said(), null); assert.deepEqual([e.state(), e.depth()], [offered, depth], 'the pass alone is taken back');
  e.undo(); assert.deepEqual(e.state(), mine); e.undo(); assert.deepEqual(e.state(), before);
  // Said of a table changed since, the line is gone already, and Undo takes the change.
  e.edit(p => { Object.assign(p, offered); }); e.advised([pass]); await e.record(pass, { detail: 1, timeStamp: 0 });
  e.edit(p => score(p, 25000)); e.undo(); assert.deepEqual(e.state(), offered);
});

test('failed/no-op edits do not damage history and blocked editors cannot edit or undo', () => {
  const e = editor(); e.editNumber(32000, 'score-0', score); e.endNumberEdit();
  const before = e.state();
  e.edit(p => { p.wall = 1; throw new Error('invalid move'); });
  e.edit(() => {});
  assert.deepEqual(e.state(), before); assert.equal(e.depth(), 1);
  for (const kind of ['conflict', 'unreadable', 'closed']) {
    e.block(kind); assert.equal(e.editNumber(0, 'wall', wall), false); e.undo();
    assert.deepEqual(e.state(), before); assert.equal(e.depth(), 1);
  }
});

test('a recorded choice is said at the panel for the next move, which opens and takes the page and focus; a win ends the hand', async () => {
  const landed = [], e = editor(newTable, landed), choice = (kind, tile, label) => ({ kind, tile, label });
  e.edit(p => { p.players[0].hand = parseTiles('123m456p789s11234z'); p.drawn = '4z'; });
  const west = choice('discard', '3z', 'discards the west wind'), won = choice('tsumo', null, 'wins by self-draw');
  e.advised([west, won]); e.folded();
  await e.record(west);
  assert.equal(e.said(), 'East: discards the west wind. Enter the next physical move or choose another seat to analyse.');
  assert.deepEqual([e.open(), landed.length, landed[0][1]], [true, 1, true]);
  e.undo(); assert.equal(e.said(), null, 'it goes with the table it was said of');
  e.advised([west, won]); await e.record(won);
  assert.equal(e.said(), 'East: wins by self-draw. Hand finished.');
  // One that was not recorded says nothing and moves nobody.
  e.undo(); e.advised([west]); await e.record(won);
  assert.deepEqual([e.said(), landed.length], [null, 2]);
  assert.match(e.failure(), /Analyse this position again/);
});

test('the physical table and its Undo are kept raw, and no edit changes a table that is kept', () => {
  assert.match(physicalSource, /let position = \$state\.raw\(emptyPosition\(\)\);/);
  assert.match(physicalSource, /let history = \$state\.raw\(\[\]\);/);
  const e = editor(newTable), kept = [];
  for (const tile of ['1m', '2m', '3m']) { e.edit(p => { p.players[0].hand.push(tile); p.indicators = [tile]; }); kept.push(e.state()); }
  e.undo(); assert.deepEqual(e.state(), kept[1]);
  e.undo(); assert.deepEqual(e.state(), kept[0]);
});

test('history is bounded and adviser preferences are outside position Undo', () => {
  const e = editor();
  for (let i = 0; i < 40; i++) { e.editNumber(i, 'wall', wall); e.endNumberEdit(); }
  assert.equal(e.depth(), 30);
  e.setAgent('full'); e.undo(); assert.equal(e.agent(), 'full'); assert.equal(e.depth(), 29);
});

test('the UI wires live availability and every persisted field through the tested paths', () => {
  const app = read('../src/App.svelte');
  assert.match(app, /watchModelAvailability\(\{/);
  assert.match(app, /probe: modelIsAvailable, watchOffline, refreshOffline, watchHeld: watchNetworkHeld, started/);
  assert.match(app, /unwatchModel\(\)/);
  assert.doesNotMatch(physicalSource, /bind:(?:value|checked)=\{(?:position|player|meld|discard)\./);
  assert.equal((physicalSource.match(/type="number"/g) ?? []).length, 6);
  assert.equal((physicalSource.match(/onblur=\{endNumberEdit\}/g) ?? []).length, 6);
  assert.equal((physicalSource.match(/value => editNumber\(/g) ?? []).length, 6);
  assert.match(physicalSource, /onclick=\{undo\}/);
});
