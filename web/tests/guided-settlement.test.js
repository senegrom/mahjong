import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import init, { Game, physical_standings, settle_physical } from '../src/wasm/riichi.js';
import { emptyPosition, parseTiles } from '../src/lib/physical-position.js';
import { TILE_TYPES } from '../src/lib/tiles.js';
import { editGuided, emptyGuided, guidedEvent, parseGuided, GUIDED_FORMAT, undoGuided } from '../src/lib/guided-game.js';
import { render } from 'svelte/server';
import { componentLoader } from './fixtures/load-component.js';
import { text } from './fixtures/markup-text.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });
const thrown = (tile, order = 0, extra = {}) => ({ tile, order, drawn: false, riichi: false, claimed: false, ...extra });
function ron() {
  const p = emptyPosition();
  Object.assign(p, { seat: 3, turn: 0, phase: 'call', wall: 50, first_turns: false, indicators: ['7z'], pending: '2z' });
  p.players[3].hand = parseTiles('123m456p789s1112z');
  p.players[0].discards = [thrown('2z')];
  return { kind: 'ron', winners: [3], position: p, nextSeat: 0, needsDraw: false };
}
const score = (ending, input = {}) => settle_physical(ending, { winners: ending.winners, ...input });
const names = r => r.winners[0].yaku.map(y => y.name);
const hands = (seat, tiles) => Array.from({ length: 4 }, (_, i) => i === seat ? parseTiles(tiles) : []);
function tsumo(seat = 3) {
  const e = ron(), p = e.position;
  p.players[seat].hand = parseTiles('123m456p789s11122z');
  if (seat !== 3) p.players[3].hand = [];
  Object.assign(p, { seat, turn: seat, phase: 'act', drawn: '2z', pending: null });
  e.kind = 'tsumo'; e.winners = [seat]; e.nextSeat = seat;
  return e;
}
function riichi(e, seat = 3) {
  const p = e.position;
  p.players[seat].riichi = 'riichi'; p.players[seat].score -= 1000; p.riichi_sticks++;
  p.players[seat].discards = [thrown('9p', 0, { riichi: true })];
  p.players[0].discards[0].order = 1;
  return e;
}

test('real scorer: 1 han 40 fu North ron pays 1300 and records the yaku', () => {
  const r = score(ron());
  assert.deepEqual(r.deltas, [-1300,0,0,1300]);
  assert.deepEqual([r.winners[0].han, r.winners[0].fu], [1,40]);
  assert.deepEqual(names(r), ['Round Wind Triplet']);
  assert.equal(r.repeat, false);
});

test('real scorer: honba and carried riichi pot are paid, and the pot clears', () => {
  const e = ron(); e.position.counters = 2; e.position.riichi_sticks = 3;
  const r = score(e);
  assert.deepEqual(r.deltas, [-1900,0,0,4900]);
  assert.equal(r.sticks_after, 0);
  assert.equal(r.next_counters, 0);
});

test('real scorer: nondealer and dealer tsumo use the right individual payments', () => {
  assert.deepEqual(score(tsumo()).deltas, [-1300,-700,-700,2700]);
  const e = tsumo(0); e.position.round = 1;
  const r = score(e);
  assert.deepEqual(r.deltas, [3900,-1300,-1300,-1300]);
  assert.equal(r.repeat, true); assert.equal(r.next_counters, 1);
});

test('real scorer: seven pairs stays 25 fu and pinfu tsumo stays 20 fu', () => {
  const e = ron(), p = e.position;
  p.players[3].hand = parseTiles('1122m3344p5566s1z'); p.pending = '1z'; p.players[0].discards[0].tile = '1z';
  let r = score(e);
  assert.deepEqual([r.winners[0].han, r.winners[0].fu, r.deltas[3]], [2,25,1600]);
  const t = tsumo();
  // 123m 456m 234p 567s + pair 22p, with 5s completing a two-sided wait.
  t.position.players[3].hand = parseTiles('123456m23422p567s'); t.position.drawn = '5s';
  r = score(t);
  assert.deepEqual([r.winners[0].han, r.winners[0].fu], [2,20]);
  assert.deepEqual(r.deltas, [-700,-400,-400,1500]);
});

test('real scorer: a ron winning tile counts toward dora exactly once', () => {
  const e = ron(); e.position.indicators = ['1z'];
  const r = score(e);
  assert.equal(r.winners[0].dora, 2);
  assert.equal(r.winners[0].han, 3);
  assert.deepEqual(r.deltas, [-5200,0,0,5200]);
});

test('real scorer: riichi requires actual ura, including zero-bonus indicators', () => {
  const e = riichi(ron());
  assert.throws(() => score(e), /ura/);
  const zero = score(e, { ura: ['6z'] });
  assert.equal(zero.winners[0].ura_dora, 0);
  assert.deepEqual(zero.winners[0].ura_indicators, ['6z']);
  assert.equal(zero.after[3], 32600);
  const bonus = score(e, { ura: ['9m'] });
  assert.equal(bonus.winners[0].ura_dora, 1);
  assert.equal(bonus.winners[0].han, 3);
  assert.equal(bonus.after[3], 35200);
  assert.throws(() => score(ron(), { ura: ['6z'] }), /only revealed/);
});

test('real scorer: riichi declaration-discard ron refunds the rejected bet', () => {
  const e = ron(), p = e.position;
  p.players[0].riichi = 'riichi'; p.players[0].score = 29000;
  p.players[0].discards[0].riichi = true; p.riichi_sticks = 1;
  const r = score(e);
  assert.deepEqual(r.after, [28700,30000,30000,31300]);
  assert.deepEqual(r.deltas, [-300,0,0,1300]);
  assert.equal(r.refunded_riichi, 0); assert.equal(r.sticks_after, 0);
});

test('real scorer: multi-ron orders winners and returns each winner’s own riichi bet', () => {
  const e = riichi(ron()), p = e.position;
  p.indicators = ['6z']; p.players[3].discards[0].order = 0;
  p.players[1].riichi = 'riichi'; p.players[1].score = 29000;
  p.players[1].discards = [thrown('8p', 1, { riichi: true })];
  p.players[0].discards[0].order = 2; p.riichi_sticks = 4;
  const r = score(e, { winners: [3,1], hands: hands(1, '234m567p234s5552z'), ura: ['8m'], confirmed_no_furiten: true });
  assert.deepEqual(r.winners.map(w => w.seat), [1,3]);
  assert.deepEqual(r.after, [24200,35200,30000,32600]);
  assert.equal(r.sticks_after, 0);
  assert.throws(() => score(e, { winners: [3,3], ura: ['8m'] }), /once/);
});

test('real scorer: opponents reveal their hand; unseen tiles are never invented', () => {
  const e = ron(); e.winners = [2];
  e.position.players[3].hand = parseTiles('456m123p456s2346z');
  assert.throws(() => score(e), /Reveal/);
  assert.throws(() => score(e, { hands: hands(2, '123m456p789s1112z') }), /furiten/);
  const r = score(e, { hands: hands(2, '123m456p789s1112z'), confirmed_no_furiten: true });
  assert.deepEqual(r.deltas, [-1300,0,1300,0]);
  assert.equal(e.position.players[2].hand.length, 0, 'scoring is read-only');
});

test('real scorer: an opponent’s last live tsumo is counted once and gets Haitei', () => {
  const e = ron(), p = e.position; e.kind = 'tsumo'; e.winners = [1]; e.nextSeat = 1; e.needsDraw = true;
  Object.assign(p, { phase: 'draw', turn: 1, pending: null, wall: 1 });
  p.players[3].hand = parseTiles('456m123p456s2346z');
  const r = score(e, { hands: hands(1, '123m456p789s1112z'), winning_tile: '2z' });
  assert.ok(names(r).includes('Under the Sea'));
  assert.deepEqual(r.deltas, [-2600,5200,-1300,-1300]);
  assert.equal(p.wall, 1, 'the input wall is not mutated');
});

test('real scorer: no-yaku, furiten, and impossible fifth copies are refused', () => {
  const e = ron(), p = e.position;
  p.players[3].hand = parseTiles('123m456p789s45s11z'); p.pending = '6s';
  p.players[0].discards[0].tile = '6s'; p.indicators = ['5s'];
  assert.throws(() => score(e), /legal ron/);
  const f = ron(); f.position.players[3].discards = [thrown('2z', 0)]; f.position.players[0].discards[0].order = 1;
  assert.throws(() => score(f), /furiten/);
  const t = tsumo(); t.position.players[3].furiten = true;
  assert.ok(score(t).deltas[3] > 0, 'furiten does not bar tsumo');
  const bad = riichi(ron()); bad.position.indicators = ['1z'];
  assert.throws(() => score(bad, { ura: ['1z'] }), /four copies/);
});

test('real scorer: first-turn blessings are retained and yakuman ignores dora', () => {
  const e = ron(); Object.assign(e.position, { first_turns: true, wall: 69 });
  const r = score(e);
  assert.ok(names(r).includes('Blessing of Man')); assert.equal(r.deltas[3], 8000);
  const t = tsumo(0); Object.assign(t.position, { first_turns: true, wall: 69 }); t.position.players[0].discards = [];
  const heaven = score(t);
  assert.ok(names(heaven).includes('Blessing of Heaven'));
  assert.equal(heaven.winners[0].limit, 'yakuman'); assert.equal(heaven.winners[0].dora, 0);
  assert.deepEqual(heaven.deltas, [48000,-16000,-16000,-16000]);
  // Under 65 tiles no first turn is left: a flag still set from a new table
  // makes no blessing of a hand entered later, and no yaku of none.
  for (const wall of [64, 30]) assert.equal(names(score({ ...e, position: { ...e.position, wall } })).includes('Blessing of Man'), false);
  const bare = structuredClone(e); bare.position.players[3].hand = parseTiles('123789m345s22z68s'); bare.position.pending = '7s';
  bare.position.players[0].discards[0].tile = '7s';
  assert.deepEqual(names(score(bare)), ['Blessing of Man']);
  bare.position.wall = 30;
  assert.throws(() => score(bare), /not a legal ron/);
});

test('real scorer: robbing an added kan keeps ippatsu and does not reveal an extra indicator', () => {
  const e = ron(), p = e.position;
  p.players[3].hand = parseTiles('123m456p789s11z34m');
  p.players[3].riichi = 'riichi'; p.players[3].ippatsu = true; p.players[3].score = 29000;
  p.players[3].discards = [thrown('2z', 1, { riichi: true })]; p.riichi_sticks = 1;
  p.players[0].discards = []; p.players[0].melds = [{ kind: 'extended-kan', tile: '5m', from: 1 }];
  p.players[1].discards = [thrown('5m', 0, { claimed: true })];
  p.pending = '5m'; p.pending_kind = 'extended-kan'; p.after_quad = true; p.indicators = ['6z'];
  const r = score(e, { ura: ['6z'] });
  assert.ok(names(r).includes('Robbing a Quad')); assert.ok(names(r).includes('Ippatsu'));
  assert.equal(r.winners[0].han, 3); assert.equal(r.winners[0].indicators.length, 1);
});

test('real scorer: replacement draw gets Rinshan, not Haitei, and all kan indicators count', () => {
  const e = tsumo(), p = e.position;
  p.players[3].melds = [{ kind: 'concealed-kan', tile: '1m', from: 0 }];
  p.players[3].hand = parseTiles('456p789s55522z');
  p.after_quad = true; p.wall = 0; p.indicators = ['6z', '8m'];
  const r = score(e);
  assert.ok(names(r).includes('After a Quad'));
  assert.ok(!names(r).includes('Under the Sea'));
  assert.equal(r.winners[0].indicators.length, 2);
});

for (const kind of ['tsumo', 'ron']) test(`real scorer: responsibility payments on ${kind} use the actual feeder`, () => {
  const e = kind === 'tsumo' ? tsumo() : ron(), p = e.position;
  p.counters = 2; p.indicators = ['8m'];
  p.players[3].melds = ['5z','6z','7z'].map((tile, i) => ({ kind: 'pon', tile, from: i + 1 }));
  p.players[3].hand = parseTiles(kind === 'tsumo' ? '123m22p' : '123m2p');
  p.players[0].discards = [thrown('5z', 0, { claimed: true })];
  p.players[1].discards = [thrown('6z', 1, { claimed: true })];
  p.players[2].discards = [thrown('7z', 2, { claimed: true })];
  if (kind === 'tsumo') p.drawn = '2p';
  else { p.pending = '2p'; p.players[0].discards.push(thrown('2p', 3)); }
  const r = score(e);
  assert.ok(names(r).includes('Big Three Dragons'));
  assert.deepEqual(r.deltas, kind === 'tsumo' ? [0,0,-32600,32600] : [-16600,0,-16000,32600]);
});

for (let n = 0; n <= 4; n++) test(`real scorer: exhaustive draw with ${n} tenpai declarations`, () => {
  const e = ron(), p = e.position; e.kind = 'draw'; e.winners = [];
  p.wall = 0; p.pending = '6z'; p.players[0].discards[0].tile = '6z'; p.riichi_sticks = 2; p.counters = 1;
  const tiles = ['123456789m123p1z', '123456789p123s2z', '123456789s456m3z', '789m789p789s234m4z'];
  p.players[3].hand = parseTiles(tiles[3]);
  const r = score(e, { tenpai: [0,1,2,3].map(i => i < n), hands: tiles.map((t, i) => i < n && i !== 3 ? parseTiles(t) : []) });
  const expected = n === 0 || n === 4 ? [0,0,0,0] : [0,1,2,3].map(i => i < n ? 3000 / n : -3000 / (4 - n));
  assert.deepEqual(r.deltas, expected); assert.equal(r.sticks_after, 2);
  assert.equal(r.repeat, n > 0); assert.equal(r.next_counters, 2);
});

test('real scorer: guided application, save verification, undo and next hand reconcile', () => {
  const e = riichi(ron());
  let g = emptyGuided(); g.state.position = e.position; g.state.stage = 'decision'; g.state.opening = [30000,30000,30000,30000];
  g = guidedEvent(g, { type: 'choice', choice: { kind: 'ron' }, choices: [{ kind: 'ron' }] });
  const before = structuredClone(g);
  g = guidedEvent(g, { type: 'settle', input: { winners: [3], ura: ['6z'] } }, undefined, settle_physical);
  assert.deepEqual(g.state.settlement.hand_deltas, [-2600,0,0,2600]);
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(g), settle_physical), g);
  assert.deepEqual(undoGuided(g), before);
  const next = guidedEvent(g, { type: 'next-hand', repeat: false });
  assert.equal(next.state.position.riichi_sticks, 0); assert.equal(next.state.position.players[2].score, 32600);
});

/** A guided hand of `round` and `kyoku` with two honba and a bet left on the
 * table, won by East's draw or by North on East's discard, and settled. */
function settledAt(round, kyoku, { dealer = false } = {}) {
  let g = emptyGuided('club');
  const { position } = dealer ? tsumo(0) : ron();
  Object.assign(position, { round, kyoku, counters: 2, riichi_sticks: 1 });
  position.players.forEach((player, seat) => { player.score = [20000, 31000, 28000, 40000][seat]; });
  position.players[dealer ? 0 : 3].hand = parseTiles(dealer ? '123m456p789s55522z' : '123m456p789s5552z');
  Object.assign(g.state, { position, stage: 'decision', opening: position.players.map(player => player.score) });
  const kind = dealer ? 'tsumo' : 'ron';
  g = guidedEvent(g, { type: 'choice', choice: { kind }, choices: [{ kind }] });
  return guidedEvent(g, { type: 'settle', input: { winners: [dealer ? 0 : 3] } }, undefined, settle_physical);
}

test('EMA 3.5: the game ends as the deal passes on from South 4, and Undo goes back from there', () => {
  const deal = (g, repeat = g.state.settlement.repeat) => guidedEvent(g, { type: 'next-hand', repeat });
  const place = g => [g.state.stage, g.state.position.round, g.state.position.kyoku, g.state.position.counters];
  const paid = settledAt(1, 4), over = deal(paid);
  assert.equal(over.state.stage, 'finished');
  assert.equal(over.log.at(-1), 'The game is over');
  assert.deepEqual(over.state.position, paid.state.position, 'the table stays as its last hand left it');
  for (const key of ['ending', 'settlement', 'opening', 'draft']) assert.equal(Object.hasOwn(over.state, key), false, key);
  assert.deepEqual(undoGuided(over), paid);
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(over), settle_physical), over);
  for (const event of [{ type: 'next-hand', repeat: false }, { type: 'next-hand', repeat: true }, { type: 'setup' }, { type: 'settle', input: {} },
    { type: 'discard', tile: '1m' }, { type: 'finish', kind: 'manual', result: 'Other hand end' }, { type: 'correct', indicator: 0, from: '7z', tile: '6z' }]) {
    assert.throws(() => guidedEvent(over, event, undefined, settle_physical), /no longer the next step/, event.type);
  }
  assert.equal(editGuided(over, state => { state.agent = 'beginner'; }).state.agent, 'beginner');
  // A dealer who won deals again, and every other hand has one after it.
  assert.deepEqual(place(deal(settledAt(1, 4, { dealer: true }))), ['setup', 1, 4, 3]);
  assert.deepEqual(place(deal(settledAt(0, 4))), ['setup', 1, 1, 0]);
  assert.deepEqual(place(deal(settledAt(1, 3))), ['setup', 1, 4, 0]);
  // A game set up in the west or north round goes on as it did.
  assert.deepEqual(place(deal(settledAt(2, 4))), ['setup', 3, 1, 0]);
  assert.throws(() => deal(settledAt(3, 4)), /North 4 has finished/);
  // Ended by hand, the table says whether the dealer repeats.
  const manual = editGuided(guidedEvent(undoGuided(undoGuided(paid)), { type: 'finish', kind: 'manual', result: 'Other hand end' }),
    state => { state.position.players[1].score = 32000; state.position.riichi_sticks = 0; });
  assert.deepEqual(place(deal(manual, false)), ['finished', 1, 4, 2]);
  assert.equal(deal(manual, false).state.position.players[1].score, 32000);
  assert.deepEqual(place(deal(manual, true)), ['setup', 1, 4, 2]);
});

test('EMA 3.7: a game that ends by the clock is ended after any settled hand, with its places and bonus, and Undo goes back', () => {
  const end = (g, repeat = g.state.settlement?.repeat ?? false) => guidedEvent(g, { type: 'next-hand', repeat, end: true });
  for (const paid of [settledAt(1, 2), settledAt(1, 2, { dealer: true })]) {
    const over = end(paid);
    assert.deepEqual([over.state.stage, over.log.at(-1)], ['finished', 'The game is over']);
    assert.deepEqual(over.state.position, paid.state.position);
    assert.deepEqual(undoGuided(over), paid);
    assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(over), settle_physical), over);
  }
  // North's 40,000 and what it won are first; the bets were the winner's.
  const { position } = end(settledAt(1, 2)).state, rows = physical_standings(Int32Array.from(position.players, player => player.score), position.riichi_sticks, position.seat);
  assert.deepEqual(rows.map(row => [row.seat, row.place, row.uma, row.you]), [['north', 1, 15000, true], ['south', 2, 5000, false], ['west', 3, -5000, false], ['east', 4, -15000, false]]);
  // Not before the points are applied, nor with another dealer than the result's.
  const paid = settledAt(1, 2);
  assert.throws(() => end(undoGuided(paid)), /Calculate and apply the hand settlement first/);
  assert.throws(() => end(paid, !paid.state.settlement.repeat), /Dealer continuation/);
  // A hand ended by hand ends the game too, once its points are there, and so does one after North 4, which has no next hand.
  const manual = guidedEvent(undoGuided(undoGuided(paid)), { type: 'finish', kind: 'manual', result: 'Other hand end' });
  assert.throws(() => end(editGuided(manual, state => { state.position.players[2].score = null; })), /Enter West's points/);
  assert.equal(end(manual).state.stage, 'finished');
  assert.equal(end(settledAt(3, 4)).state.stage, 'finished');
});

test('a settled result says that the game ends after its last hand, and what the next hand has before', async () => {
  const GuidedResult = await componentLoader()('GuidedResult.svelte');
  const shown = g => text(render(GuidedResult, { props: { state: g.state, onsettle() {}, onnext() {} } }).body);
  const last = shown(settledAt(1, 4));
  assert.match(last, /Riichi bets: 1 → 0\. The game ends\./);
  assert.match(last, /Final standings$/); assert.doesNotMatch(last, /next hand/i);
  for (const [g, says] of [[settledAt(1, 4, { dealer: true }), 'Dealer repeats; next hand has 3 honba.'], [settledAt(1, 3), 'Dealer moves; next hand has 0 honba.']]) {
    const before = shown(g);
    assert.ok(before.includes(says), before); assert.match(before, /Next hand · dealer (?:repeats|moves)$/);
  }
  // In the guide each may end the game instead, but for the last, whose own button does.
  const ending = g => text(render(GuidedResult, { props: { state: g.state, onsettle() {}, onnext() {}, onend() {} } }).body);
  assert.match(ending(settledAt(1, 3)), /Next hand · dealer moves End the game here$/);
  assert.match(ending(settledAt(1, 4)), /Final standings$/);
  assert.doesNotMatch(ending(undoGuided(settledAt(1, 3))), /End the game here/);
});

test('the result\'s form speaks of a winning tile and of the pot only where somebody won, and of one tile as one', async () => {
  const GuidedResult = await componentLoader()('GuidedResult.svelte');
  const shown = state => text(render(GuidedResult, { props: { state, onsettle() {}, onnext() {} } }).body);
  // South, in riichi, shows its hand at the draw; two older bets lie on the table.
  const drawn = ron(), p = drawn.position; Object.assign(drawn, { kind: 'draw', winners: [] });
  Object.assign(p, { wall: 0, pending: '6z', riichi_sticks: 3 }); p.players[0].discards = [thrown('6z', 1)];
  Object.assign(p.players[1], { riichi: 'riichi', score: 29000, discards: [thrown('9p', 0, { riichi: true })] });
  p.players[3].hand = parseTiles('456m123p456s2346z');
  assert.match(shown({ ending: drawn }), /Enter 13 tiles, excluding all called sets\./);
  const settlement = score(drawn, { tenpai: [false, true, false, false], hands: hands(1, '123m456p789s11z45m') });
  const paid = shown({ ending: drawn, settlement, opening: [30000, 30000, 30000, 30000] });
  assert.doesNotMatch(paid, /includes honba|winning tile/);
  assert.match(paid, /Seat Change Whole hand Points .*Riichi bets were paid as they were declared; the whole hand counts them\. Riichi bets: 3 → 3\./);
  // The pot and the honba are spoken of where there were any, and the whole hand has a column of its own where a bet was paid in it.
  const plain = ron(), pot = ron(); Object.assign(plain.position, { counters: 0, riichi_sticks: 0 }); Object.assign(pot.position, { counters: 1, riichi_sticks: 2 });
  const won = ending => shown({ ending, settlement: score(ending), opening: ending.position.players.map(player => player.score) });
  assert.match(won(plain), /Seat Change Points .*Dealer (?:repeats|moves); next hand has/);
  assert.doesNotMatch(won(plain), /includes honba|Riichi bets|Whole hand/);
  assert.match(won(pot), /Seat Change Points .*The change includes honba and riichi bets\. Riichi bets: 2 → 0\./);
  // Nothing is asked for where nothing is to be entered, and the heading over the form names the winner.
  const own = ron(); Object.assign(own, { kind: 'tsumo', winners: [3] }); Object.assign(own.position, { phase: 'act', turn: 3, pending: null, drawn: '2z' }); own.position.players[3].hand = parseTiles('123m456p789s1122z');
  assert.match(shown({ ending: own }), /^Confirm the winning hand Winning tile [^.]*Calculate hand settlement$/);
  // West wins with four called sets, or in riichi with one indicator or two.
  const open = ron(); open.winners = [2];
  open.position.players[2].melds = ['5z', '6z', '1p', '3p'].map(tile => ({ kind: 'pon', tile, from: 1 }));
  assert.match(shown({ ending: open }), /Enter 1 tile, excluding the winning tile and all called sets\./);
  assert.match(shown({ ending: riichi(ron()) }), /Enter the ura indicator, even when it adds no han\./);
  const two = riichi(ron()); two.position.indicators = ['7z', '6z'];
  assert.match(shown({ ending: two }), /Enter all 2 ura indicators, even when they add no han\./);
});

test('a settled yakuman is no number of han in its total either', async () => {
  const GuidedResult = await componentLoader()('GuidedResult.svelte');
  const paid = structuredClone(settledAt(0, 3)), [winner] = paid.state.settlement.winners;
  const shown = () => text(render(GuidedResult, { props: { state: paid.state, onsettle() {}, onnext() {} } }).body);
  assert.match(shown(), /Dora: \d+ han · Ura-dora: \d+ han · Total: \d+ han/);
  Object.assign(winner, { han: 13, fu: 0, limit: 'yakuman', fu_detail: [], yaku: [{ name: 'Big Three Dragons', han: 13, yakuman: true }] });
  assert.match(shown(), /Total: yakuman\. Dora add nothing to it\./);
  assert.doesNotMatch(shown(), /Dora: \d/, 'nor a count of dora');
});

test('the minipoints\' calculation names each set by its tile\'s words, and the saved hand keeps the scorer\'s own', async () => {
  const GuidedResult = await componentLoader()('GuidedResult.svelte');
  const paid = settledAt(0, 3), { fu, fu_detail } = paid.state.settlement.winners[0];
  assert.deepEqual([fu, fu_detail], [40, [['Base', 20], ['Concealed ron', 10], ['Set of 5z', 8], ['Wait', 2]]]);
  const shown = text(render(GuidedResult, { props: { state: paid.state, onsettle() {}, onnext() {} } }).body);
  assert.ok(shown.includes('Minipoints · 40 Base: 20 Concealed ron: 10 Set of white dragon: 8 Wait: 2'), shown);
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(paid), settle_physical), paid);
});

test("a real table's final standings are the played game's: places, ties, bonuses and the bets left to the leader", () => {
  const placed = (scores, sticks, you = 0) => physical_standings(Int32Array.from(scores), sticks, you);
  const shown = rows => rows.map(({ seat, place, tied, score, uma, total, you }) => ({ seat, place, tied, score, uma, total, you }))
    .sort((a, b) => a.seat.localeCompare(b.seat));
  assert.deepEqual(placed([20000, 31000, 28000, 40000], 1, 3).map(row => [row.seat, row.place, row.score, row.uma, row.total, row.you]), [
    ['north', 1, 40000, 16000, 26000, true], ['south', 2, 31000, 5000, 6000, false], ['west', 3, 28000, -5000, -7000, false], ['east', 4, 20000, -15000, -25000, false]]);
  // A bet left between two leaders: 500 to each, beside half of the 20,000.
  assert.deepEqual(placed([-5000, 47000, 47000, 30000], 1).map(row => [row.seat, row.place, row.tied, row.uma, row.total]), [
    ['south', 1, true, 10500, 27500], ['west', 1, true, 10500, 27500], ['north', 3, false, -5000, -5000], ['east', 4, false, -15000, -50000]]);
  // Whole games played here, two ended with bets on the table and one by joint
  // winners. The player takes every win and riichi and otherwise throws what it
  // drew, against the yardstick, so that the games stay the same.
  let leftover = 0, joint = 0;
  for (const seed of [1, 7, 12, 686]) {
    const game = new Game(seed, 'club'); game.play_former_club();
    try {
      while (!game.game_is_over()) {
        game.advance();
        if (game.hand_is_over()) { game.next_hand(); continue; }
        const choices = game.choices(), first = (...kinds) => choices.find(choice => kinds.includes(choice.kind)), { drawn } = game.view().seats[0];
        const { kind, tile } = first('ron', 'tsumo', 'riichi') ?? first('pass') ?? choices.find(choice => choice.kind === 'discard' && choice.tile === drawn) ?? first('discard');
        game.choose(kind, tile ?? null);
      }
      const view = game.view(), winds = ['east', 'south', 'west', 'north'];
      const scores = winds.map(wind => view.seats.find(seat => seat.seat === wind).score);
      leftover += view.riichi_sticks > 0; joint += game.standings()[0].tied;
      assert.deepEqual(shown(placed(scores, view.riichi_sticks, winds.indexOf(view.seats[0].seat))), shown(game.standings()), `seed ${seed}`);
    } finally { game.free(); }
  }
  assert.ok(leftover > 0 && joint > 0, `${leftover} games with bets left, ${joint} with joint winners`);
});

test('real scorer migrates old saved winning tiles and attribution without paying twice', () => {
  let game = emptyGuided(); game.state.position = ron().position; game.state.stage = 'decision';
  game = guidedEvent(game, { type: 'choice', choice: { kind: 'ron' }, choices: [{ kind: 'ron' }] });
  const paid = guidedEvent(game, { type: 'settle', input: { winners: [3] } }, undefined, settle_physical);
  const old = structuredClone(paid);
  for (const winner of old.state.settlement.winners) {
    winner.hand.push(winner.winning_tile);
    winner.hand.sort((a, b) => TILE_TYPES.indexOf(a) - TILE_TYPES.indexOf(b));
    delete winner.scoring;
    for (const yaku of winner.yaku) { delete yaku.id; delete yaku.tile; }
  }
  const read = parseGuided(GUIDED_FORMAT.encode(old), settle_physical);
  assert.deepEqual(read, paid);
  assert.throws(() => guidedEvent(read, { type: 'settle', input: { winners: [3] } }, undefined, settle_physical), /already been settled/);
  old.state.settlement.winners[0].yaku[0].han++;
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(old), settle_physical), game, 'a changed yaku is not taken: the result is unsettled again');
});
