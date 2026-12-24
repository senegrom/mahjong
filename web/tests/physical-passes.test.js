import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import init, { PhysicalAnalysis } from '../src/wasm/riichi.js';
import { emptyGuided } from '../src/lib/guided-game.js';
import { addPastDiscard, analysisInput, analysisOf, countedWall, emptyPosition, letGo, missingNumber, nextOrder, parsePhysical, parseTiles, recordChoice, recordDiscard, recordDraw, withCount } from '../src/lib/physical-position.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

function choicesOf(p) {
  const engine = analysisOf(PhysicalAnalysis, p);
  try { return engine.agent_choices(); } finally { engine.free(); }
}
/** What Club says to South at the table, as Show agent weights asks it. */
function club(p, seat = 1) {
  const engine = analysisOf(PhysicalAnalysis, { ...p, seat });
  try { return engine.agent_pick('club').kind; } finally { engine.free(); }
}
// The two moves as the page records them (PhysicalPlay's recordEvent).
const throws = (p, seat, tile, riichi = false) => withCount(recordDiscard(letGo(p, choicesOf, { seat, tile }), seat, tile, riichi));
const draws = (p, seat, tile) => withCount(recordDraw(letGo(p, choicesOf), seat, tile));
/** A table joined in the middle of a hand, with South's tiles entered. */
function table(hand, change = () => {}) {
  const p = emptyPosition();
  Object.assign(p, { seat: 1, turn: 3, phase: 'call', first_turns: false, indicators: ['1z'] });
  ['9s', '1z', '9p', '1p'].forEach((tile, seat) => p.players[seat].discards.push({ tile, order: seat, drawn: false, riichi: false, claimed: false }));
  p.players[1].hand = parseTiles(hand);
  change(p);
  return withCount(p);
}
// Waits on the 2 circles, three colours, and on the 5 circles without a yaku.
const TWO_WAITS = '234m678m234s34p55z';

test('a tile that completed the hand and went by leaves its player furiten, whether or not they asked', () => {
  let p = throws(table(TWO_WAITS), 2, '5p');
  assert.equal(p.players[1].furiten, false, 'still on offer');
  p = throws(p, 3, '2p');
  assert.equal(p.players[1].furiten, true);
  assert.equal(club(p), 'pass');
  // Furiten ends with the player's own next draw (EMA 3.3.9).
  p = draws(p, 1, '9s');
  assert.equal(p.players[1].furiten, false);
  p = throws(throws(p, 1, '9s'), 2, '2p');
  assert.equal(club(p), 'ron');
});

test('a tile that does not complete the hand marks nothing, nor does the hand of who threw it', () => {
  const p = throws(throws(table(TWO_WAITS), 2, '9m'), 3, '2p');
  assert.equal(p.players[1].furiten, false);
  assert.equal(club(p), 'ron');
  assert.equal(throws(throws(table(TWO_WAITS, p => { p.players[1].hand = parseTiles('234m678m234s345p55z').slice(0, 14); p.phase = 'act'; p.turn = 1; p.drawn = '5p'; }), 1, '5p'), 2, '1z').players[1].furiten, false);
});

test('a win let go is seen though another player calls the tile, or no indicator is entered yet', () => {
  let p = throws(table(TWO_WAITS), 2, '5p');
  // North's pon as the panel enters it, with the discard marked Claimed.
  p.players[3].melds.push({ kind: 'pon', tile: '5p', from: 3 }); p.players[2].discards.at(-1).claimed = true;
  assert.equal(throws(p, 3, '1s').players[1].furiten, true);
  p = throws(table(TWO_WAITS, p => { p.indicators = []; }), 2, '5p');
  assert.equal(throws(p, 3, '1s').players[1].furiten, true);
});

test('in riichi it lasts to the end of the hand, also where the draw was typed into the hand', () => {
  const riichi = p => { p.players[1].riichi = 'riichi'; p.players[1].discards[0].riichi = true; p.players[1].score = 29000; p.riichi_sticks = 1; };
  let p = draws(throws(table(TWO_WAITS, riichi), 0, '5p'), 1, '9s');
  assert.equal(p.players[1].furiten, true);
  p = throws(table(TWO_WAITS, riichi), 0, '5p');
  p.players[1].hand.push('9s');
  p = throws(p, 1, '9s');
  assert.equal(p.players[1].furiten, true);
  assert.equal(club(throws(p, 2, '2p')), 'pass');
});

test('a draw typed into the hand ends a passed win\'s furiten as a recorded one does', () => {
  const offered = throws(table('234s567m345p66s88s'), 0, '6s'), choices = choicesOf(offered);
  const passed = recordChoice(offered, choices.find(choice => choice.kind === 'pass'), choices);
  assert.equal(passed.players[1].furiten, true);
  const typed = structuredClone(passed);
  Object.assign(typed, { phase: 'act', turn: 1, seat: 1, pending: null, drawn: '1z' }); typed.players[1].hand.push('1z');
  for (const [how, before] of [['typed', withCount(typed)], ['recorded', draws(passed, 1, '1z')]]) {
    let p = throws(before, 1, '1z', true);
    assert.equal(p.players[1].furiten, false, how);
    for (const [seat, tile] of [[2, '1p'], [3, '2z'], [0, '3z']]) p = throws(p, seat, tile);
    p = throws(throws(draws(p, 1, '9p'), 1, '9p'), 2, '8s');
    assert.equal(club(p), 'ron', how);
  }
});

test('a hand the engine does not take does not stop the move being recorded', () => {
  const p = throws(table('11111m678m234s34p'), 2, '5p');
  assert.doesNotThrow(() => throws(p, 3, '2p'));
  assert.equal(throws(p, 3, '2p').players[1].furiten, false);
});

test('a new table takes nobody\'s discard for the first of the hand until the player says so', () => {
  // No yaku in the hand; East's discard is the first thing recorded.
  const fresh = first => { const p = emptyPosition(); p.seat = 1; p.indicators = ['1z']; p.players[1].hand = parseTiles('123s789m456m33p79p'); if (first) p.first_turns = true; return throws(p, 0, '8p'); };
  assert.equal(club(fresh(false)), 'pass');
  assert.equal(club(fresh(true)), 'ron', 'Blessing of Man, at the player\'s word');
  assert.equal(throws(emptyPosition(), 0, '8p', true).players[0].riichi, 'riichi');
  assert.equal(emptyGuided().state.position.first_turns, true, 'a guided game starts at the deal');
});

test('what a seat throws after its riichi is told as thrown from the draw', () => {
  let p = throws(table(TWO_WAITS), 0, '2m', true);
  for (const [seat, tile] of [[1, '9s'], [2, '9p'], [3, '1p'], [0, '6s'], [1, '1p'], [0, '6m']]) { if (seat === 1) p = draws(p, 1, tile); p = throws(p, seat, tile); }
  assert.deepEqual(p.players[0].discards.map(d => d.drawn), [false, false, true, true]);
  // A river typed in, or saved before, has no marks; the riichi tile itself keeps its own.
  p.players[0].discards.forEach(d => { d.drawn = false; });
  assert.deepEqual(analysisInput(p).players[0].discards.map(d => d.drawn), [false, false, true, true]);
  assert.deepEqual(analysisInput(p).players[2].discards.map(d => d.drawn), [false, false]);
});

test('a table with a called set and no discards is taken, its wall counted without the dealer\'s draw', () => {
  const p = emptyPosition();
  Object.assign(p, { seat: 1, turn: 1, phase: 'act', just_claimed: '5z', indicators: ['1z'] });
  p.players[1].hand = parseTiles('345m678p22s46s1z'); p.players[1].melds = [{ kind: 'pon', tile: '5z', from: 3, claimed_tile: '5z' }];
  p.players[0].discards = [{ tile: '5z', order: 0, drawn: false, riichi: false, claimed: true }];
  assert.equal(countedWall(p), 69);
  assert.doesNotThrow(() => choicesOf(withCount(p)));
});

test('an earlier discard goes in before the tile on offer, at the lowest number free', () => {
  const rivers = p => p.players.map(player => player.discards.map(d => `${d.order}${d.tile}`).join(' '));
  const p = throws(table(TWO_WAITS), 2, '5p'), seen = nextOrder(p);
  addPastDiscard(p, 3, '7z');
  assert.deepEqual(rivers(p), ['09s', '11z', '29p 55p', '31p 47z']);
  assert.equal(p.pending, '5p'); assert.doesNotThrow(() => choicesOf(withCount(p)));
  assert.equal(nextOrder(p), seen + 1);
  // One entered by mistake, removed, and entered right takes its number.
  p.players[0].discards.splice(0, 1); addPastDiscard(p, 0, '8s');
  assert.deepEqual(rivers(p)[0], '08s');
  // The tile on offer, typed into its own river, stays the latest though a number is free.
  const q = table(TWO_WAITS); Object.assign(q, { turn: 2, pending: '5p' }); q.players[0].discards = [];
  addPastDiscard(q, 2, '5p');
  assert.deepEqual(rivers(q), ['', '11z', '29p 45p', '31p']);
});

test('a new called set asks where it came from', () => {
  const p = table(TWO_WAITS); p.players[2].melds = [{ kind: 'pon', tile: '1m', from: null }];
  assert.equal(missingNumber(p), "Choose who supplied each of West's called sets");
  assert.ok(parsePhysical(JSON.stringify({ version: 1, position: p })), 'the draft is kept');
});

test('a pass recorded by its player is the same furiten', () => {
  const p = throws(table(TWO_WAITS), 2, '5p'), choices = choicesOf(p);
  const passed = recordChoice(p, choices.find(choice => choice.kind === 'pass'), choices);
  assert.equal(passed.players[1].furiten, true);
  assert.deepEqual(letGo(passed, choicesOf), passed);
});
