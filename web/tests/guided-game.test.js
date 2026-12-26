import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import init, { PhysicalAnalysis, settle_physical } from '../src/wasm/riichi.js';
import { parsePhysical, parseTiles, PHYSICAL_KEY } from '../src/lib/physical-position.js';
import { borrowedRiichi, emptyGuided, editGuided, guidedEvent, ownFuriten, undoGuided, parseGuided, GUIDED_FORMAT, GUIDED_KEY, doraTiles } from '../src/lib/guided-game.js';
import { PhysicalStore } from '../src/lib/physical-store.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });
const inspect = (game, read = e => e.agent_choices()) => {
  const engine = new PhysicalAnalysis(game.state.position);
  try { return read(engine); } finally { engine.free(); }
};
const validate = position => { const engine = new PhysicalAnalysis(position); engine.free(); };
const choicesOf = position => inspect({ state: { position } });
const act = (g, e) => guidedEvent(g, e, validate, settle_physical, choicesOf);
function start(seat = 3, tiles = '123m456p789s1123z', indicator = '7z', scores = [30000, 30000, 30000, 30000]) {
  let g = emptyGuided();
  g = editGuided(g, s => { s.position.seat = seat; s.position.players.forEach((player, i) => { player.score = scores[i]; }); });
  g = act(g, { type: 'setup' });
  g = editGuided(g, s => { s.position.players[seat].hand = parseTiles(tiles); });
  g = act(g, { type: 'hand' });
  return act(g, { type: 'indicator', tile: indicator });
}
function choose(g, kind, tile) {
  const choices = inspect(g), choice = choices.find(c => c.kind === kind && (!tile || c.tile === tile));
  assert.ok(choice, `Expected legal ${kind} ${tile ?? ''}`);
  return act(g, { type: 'choice', choices, choice });
}
// The pass where the guide asks for a move: where there is no other it has recorded it.
const pass = g => (g.state.stage === 'decision' ? choose(g, 'pass') : g);
const next = g => act(g, { type: 'continue' });
const discard = (g, tile, options = {}) => act(g, { type: 'discard', tile, ...options });

test('a pon or kan that needs more copies than can be out says so, and what to look at', () => {
  // The player holds one 1z and two 2z; East throws the tile, West calls it.
  const offered = (tile, hand = '123m456p789s1123z') => next(pass(discard(start(3, hand), tile)));
  const call = (g, kind) => () => act(g, { type: 'call', seat: 2, kind });
  const g = pass(discard(start(3, '123m456p789s1123z'), '1z'));
  assert.throws(call(g, 'pon'), /^Error: Only 1 more east wind can be out, too few for this pon\. Check the call, or correct a tile entered by mistake\.$/);
  assert.doesNotThrow(call(pass(discard(start(3), '9m')), 'pon'));
  assert.throws(() => act(offered('9m'), { type: 'kan', kind: 'concealed-kan', tile: '9m' }), /Only 3 more 9 characters can be out, too few for this concealed kan/);
});

test('a call that cannot be made is refused with its reason: a riichi, four sets, or the last discard (EMA 3.4.1)', () => {
  const refused = (change, event = { kind: 'pon' }) => {
    const g = structuredClone(pass(discard(start(3, '123m456p789s1123z'), '9m')));
    change(g.state.position);
    try { act(g, { type: 'call', seat: 1, ...event }); } catch (error) { return error.message; }
  };
  assert.equal(refused(p => { p.players[1].riichi = 'riichi'; }), 'South is in riichi and can only win on it');
  const sets = ['1p', '2s', '3s', '4z'].map(tile => ({ kind: 'pon', tile, from: 1 }));
  assert.equal(refused(p => { p.players[1].melds = sets; }), 'South already has four sets');
  for (const event of [{ kind: 'pon' }, { kind: 'kan' }, { kind: 'chii', tile: '7m' }]) {
    assert.equal(refused(p => { p.wall = 0; }, event), 'The last discard can only be won on', event.kind);
  }
  assert.equal(refused(() => {}), undefined);
});

test('another seat\'s riichi ticked by mistake, or left out, is put right long after, with its bet', () => {
  // North waits for its first draw; East throws, South with or without a riichi, then West.
  const played = riichi => {
    let g = start(3, '123m456p789s1123z');
    for (const [tile, options] of [['9p', {}], ['8p', { riichi }], ['7p', {}]]) { g = discard(g, tile, options); g = next(pass(g)); }
    return g;
  };
  const table = g => { const { players, riichi_sticks } = g.state.position; return { sticks: riichi_sticks, score: players[1].score, riichi: players[1].riichi, ippatsu: players[1].ippatsu, marks: players[1].discards.map(d => d.riichi) }; };
  const mistaken = played(true), left = played(false), fix = riichi => ({ type: 'correct', seat: 1, index: 0, riichi });
  assert.deepEqual(table(act(mistaken, fix(false))), table(left));
  assert.deepEqual(table(act(left, fix(true))), table(mistaken));
  assert.equal(table(mistaken).riichi, 'double');
  assert.match(act(left, fix(true)).log.at(-1), /South’s discard of the 8 circles: riichi/);
  // What South throws after it is marked as from the draw with the riichi, and as it was entered without.
  const on = g => { g = next(choose(act(g, { type: 'draw', tile: '4z' }), 'discard', '4z')); for (const tile of ['9m', '9s']) g = next(pass(discard(g, tile))); return g; };
  const drawn = g => g.state.position.players[1].discards.map(d => d.drawn);
  assert.deepEqual([on(mistaken), act(on(mistaken), fix(false)), act(on(left), fix(true))].map(drawn), [[false, true], [false, false], [false, true]]);
  assert.ok(parseGuided(GUIDED_FORMAT.encode(act(left, fix(true))), settle_physical), 'the saved game reads again');
  assert.throws(() => act(left, fix(false)), /No riichi was declared/);
  assert.throws(() => act(mistaken, fix(true)), /in riichi already/);
  assert.throws(() => act(left, { ...fix(true), seat: 3 }), /no longer there/, 'the player\'s own is Undo\'s');
  const offered = discard(start(3, '123m456p789s1123z'), '9p');
  assert.throws(() => act(offered, { type: 'correct', seat: 0, index: 0, riichi: true }), /on offer/);
});

test('North guide asks East, South, West, then the real draw and remembers the chosen discard', () => {
  let g = start();
  assert.equal(g.state.position.wall, 70);
  for (const [seat, tile] of ['9m', '8m', '7m'].entries()) {
    assert.equal(g.state.stage, 'turn'); assert.equal(g.state.nextSeat, seat);
    g = discard(g, tile);
    assert.equal(g.state.stage, 'responses');
    assert.equal(g.state.position.wall, 69 - seat);
    assert.equal(g.state.position.players[seat].hand.length, 0);
    g = next(g);
  }
  assert.equal(g.state.nextSeat, 3);
  const before = structuredClone(g);
  g = act(g, { type: 'draw', tile: '4z' });
  assert.equal(g.state.position.wall, 66);
  assert.equal(g.state.position.players[3].hand.length, 14);
  assert.deepEqual(undoGuided(g), before);
  g = choose(g, 'discard', '4z');
  assert.equal(g.state.position.players[3].hand.length, 13);
  assert.equal(g.state.position.players[3].discards[0].order, 3);
  assert.equal(g.state.position.players[3].discards[0].drawn, true);
  assert.equal(next(g).state.nextSeat, 0);
  const text = GUIDED_FORMAT.encode(g);
  assert.deepEqual(parseGuided(text), g);
  assert.deepEqual(undoGuided(parseGuided(text)), undoGuided(g));
});

/** North's guide as East is to discard for the second time: no win is a blessing any more. */
function secondTurn(hand) {
  let g = start(3, hand, '4s');
  for (const tile of ['1z', '1z', '1z']) g = next(discard(g, tile));
  return next(choose(act(g, { type: 'draw', tile: '5z' }), 'discard', '5z'));
}

test("another seat's tile that leaves the player only the pass is passed in the same step, and one Undo takes both back", () => {
  const furiten = g => g.state.position.players[3].furiten;
  const before = start(), passedOn = discard(before, '9m');
  assert.equal(passedOn.state.stage, 'responses');
  assert.equal(passedOn.log.at(-1), 'East: discard 9 characters');
  assert.deepEqual(undoGuided(passedOn), before);
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(passedOn), settle_physical), passedOn);
  // What the player can take is asked about: a pon, and a win on a robbed kan.
  assert.equal(discard(before, '1z').state.stage, 'decision');
  const kan = hand => act(start(3, hand, '5p'), { type: 'kan', kind: 'concealed-kan', tile: '7z' });
  assert.equal(kan('123m456p789s1123z').state.stage, 'kan-response');
  assert.equal(kan('19m19p19s1123456z').state.stage, 'decision');
  // The tile completes the hand, which has no yaku: a win let go all the same, and furiten.
  const complete = secondTurn('123456m789s13p99p'), let_go = discard(complete, '2p');
  assert.equal(let_go.state.stage, 'responses');
  assert.equal(furiten(let_go), true);
  assert.equal(furiten(discard(complete, '9s')), false);
  assert.equal(furiten(undoGuided(let_go)), false);
  // Another seat's fifth copy is refused in the guide's own words.
  const held = start(3, '123m456p789s1777z', '4s');
  assert.throws(() => discard(next(pass(discard(held, '7z'))), '7z'), /^Error: All four copies of red dragon are already accounted for\. Correct the one entered by mistake/);
});

test('a pass nobody was asked about is asked again once the hand is corrected while the tile is on offer', () => {
  const furiten = g => g.state.position.players[3].furiten;
  const hand = (g, from, tile) => act(g, { type: 'correct', from, tile });
  // The player's 3 is a south wind: with it the hand waits on East's south wind, and with a pair of them it may call it.
  const offered = discard(start(3, '123m456p789s1113z'), '2z');
  assert.equal(offered.state.stage, 'responses');
  const wins = hand(offered, '3z', '2z');
  assert.deepEqual([wins.state.stage, furiten(wins)], ['decision', false]);
  assert.ok(inspect(wins).some(c => c.kind === 'ron'));
  assert.equal(furiten(pass(wins)), true, 'let go by the player, it is furiten');
  assert.deepEqual(undoGuided(wins), offered);
  // No yaku with the corrected hand: passed again, and furiten now.
  const complete = hand(discard(secondTurn('123456m789s14p99p'), '2p'), '4p', '3p');
  assert.deepEqual([complete.state.stage, furiten(complete)], ['responses', true]);
  assert.equal(furiten(hand(complete, '3p', '4p')), false, 'and free again once put back');
  // A discard of the player's own entered wrongly made the hand furiten, so the tile it waits on was passed: it is asked about too.
  let river = next(pass(discard(start(1, '345678m45p456s99s', '1z'), '1z')));
  river = discard(next(choose(act(river, { type: 'draw', tile: '3p' }), 'discard', '3p')), '6p');
  assert.deepEqual([river.state.stage, river.state.position.players[1].furiten], ['responses', true]);
  river = act(river, { type: 'correct', seat: 1, index: 0, from: '3p', tile: '9p' });
  assert.deepEqual([river.state.stage, inspect(river).map(c => c.kind)], ['decision', ['ron', 'pass']]);
  // One that can still do nothing stays where it was, and so does a pass the player made.
  assert.equal(hand(offered, '3z', '4z').state.stage, 'responses');
  const made = pass(discard(start(3, '123m456p789s1123z'), '1z'));
  assert.equal(hand(made, '3z', '4z').state.stage, 'responses');
  // The next step lets it go, and one an older version played on with, which leaves it there, is no question any more.
  assert.equal(Object.hasOwn(next(offered).state, 'unasked'), false);
  const stale = next(offered); stale.state.unasked = false;
  assert.equal(hand(stale, '3z', '4z').state.stage, 'turn');
});

test('dealer starts with 13 tiles and explicitly enters the extra tile before any decision', () => {
  let g = start(0);
  assert.equal(g.state.nextSeat, 0);
  assert.equal(g.state.position.players[0].hand.length, 13);
  assert.throws(() => discard(g, '9m'), /legal moves/);
  g = act(g, { type: 'draw', tile: '4z' });
  assert.equal(g.state.position.wall, 69);
  assert.ok(inspect(g).some(c => c.kind === 'discard'));
});

test('my confirmed pon consumes held tiles and allows discards without a draw', () => {
  let g = start(3, '123m456p789s1155z');
  g = discard(g, '5z');
  const before = g;
  g = choose(g, 'pon');
  assert.equal(g.state.stage, 'claim-response');
  // The history reads as the other moves do, not "You call calls a triplet".
  assert.equal(g.log.at(-1), 'You: calls a triplet · awaiting other responses');
  assert.equal(g.state.position.players[3].hand.length, 13);
  g = next(g);
  assert.equal(g.state.stage, 'decision');
  assert.equal(g.state.position.players[3].hand.length, 11);
  assert.equal(g.state.position.players[0].discards[0].claimed, true);
  assert.equal(g.state.position.players[3].melds[0].from, 1);
  assert.equal(g.state.position.wall, 69);
  g = choose(g, 'discard', '1z');
  assert.equal(g.state.position.wall, 69);
  assert.equal(next(g).state.nextSeat, 0);
  assert.deepEqual(undoGuided(undoGuided(undoGuided(g))), before);
});

test('opponent pon skips seats and their next discard does not consume another wall tile', () => {
  let g = pass(discard(start(), '5z'));
  g = next(act(g, { type: 'call', seat: 2, kind: 'pon' }));
  assert.equal(g.state.nextSeat, 2); assert.equal(g.state.needsDraw, false);
  assert.equal(g.state.position.players[0].discards[0].claimed, true);
  assert.equal(g.state.position.players[2].melds[0].from, 2);
  assert.throws(() => act(g, { type: 'kan', kind: 'concealed-kan', tile: '1p' }), /after a draw/);
  assert.throws(() => discard(g, '6z', { riichi: true }), /closed hand/);
  g = discard(g, '6z');
  assert.equal(g.state.position.wall, 69);
  assert.equal(next(pass(g)).state.nextSeat, 3);
});

test('the remembered discards say which came from the draw and which were claimed, as the table showed it', () => {
  // The discard rows mark both, so the guide must record them faithfully: an
  // opponent's tile is from the draw when ticked or once they are in riichi,
  // never straight after a call, and a called tile is claimed.
  let g = next(pass(discard(start(), '9m', { drawn: true })));
  g = next(pass(discard(g, '8m')));
  g = next(pass(discard(g, '2p', { riichi: true })));
  g = next(choose(act(g, { type: 'draw', tile: '4z' }), 'discard', '4z'));
  g = next(pass(discard(g, '7m')));
  g = next(act(pass(discard(g, '5s', { drawn: true })), { type: 'call', seat: 0, kind: 'pon' }));
  g = next(pass(discard(g, '6p', { drawn: true })));
  g = next(pass(discard(g, '9s')));
  g = next(pass(discard(g, '1s')));
  const rows = g.state.position.players.map(player => player.discards.map(({ tile, drawn, claimed, riichi }) =>
    [tile, drawn && 'from the draw', claimed && 'claimed', riichi && 'riichi'].filter(Boolean).join(' ')));
  assert.deepEqual(rows, [
    ['9m from the draw', '7m', '6p'],
    ['8m', '5s from the draw claimed', '9s'],
    ['2p riichi', '1s from the draw'],
    ['4z from the draw'],
  ]);
});

test('opponent chii enforces the left-hand source, sequence and available copies', () => {
  const g = pass(discard(start(), '3m'));
  assert.throws(() => act(g, { type: 'call', seat: 2, kind: 'chii', tile: '1m' }), /from the left/);
  assert.throws(() => act(g, { type: 'call', seat: 1, kind: 'chii', tile: '4m' }), /sequence/);
  const called = next(act(g, { type: 'call', seat: 1, kind: 'chii', tile: '1m' }));
  assert.equal(called.state.nextSeat, 1);
  assert.equal(discard(called, '8p').state.position.wall, 69);
  assert.equal(g.state.position.players[1].melds.length, 0, 'failed entries do not mutate their source');
});

test('opponent open kan prompts for dora and counts the replacement once', () => {
  let g = pass(discard(start(), '5z'));
  g = next(act(g, { type: 'call', seat: 2, kind: 'kan' }));
  assert.equal(g.state.stage, 'indicator'); assert.equal(g.state.position.wall, 69);
  g = act(g, { type: 'indicator', tile: '6z' });
  assert.equal(g.state.nextSeat, 2); assert.equal(g.state.position.after_quad, true);
  g = discard(g, '8p');
  assert.equal(g.state.position.wall, 68);
  assert.equal(g.state.position.indicators.length, 2);
  assert.ok(inspect(g).some(c => c.kind === 'pass'));
});

test('opponent concealed and added kans have a robbery decision before the indicator', () => {
  let g = start();
  g = act(g, { type: 'kan', kind: 'concealed-kan', tile: '1p' });
  assert.equal(g.state.stage, 'kan-response'); assert.equal(g.state.position.wall, 69);
  assert.equal(g.state.position.pending_kind, 'concealed-kan');
  assert.equal(g.log.at(-1), 'East: Concealed kan of 1 circles');
  g = next(g);
  assert.equal(g.state.stage, 'indicator');
  g = act(g, { type: 'indicator', tile: '6z' });
  g = discard(g, '8p');
  assert.equal(g.state.position.wall, 68);
  let added = pass(discard(start(), '5z'));
  added = next(act(added, { type: 'call', seat: 2, kind: 'pon' }));
  added = next(pass(discard(added, '6z')));
  added = choose(act(added, { type: 'draw', tile: '4z' }), 'discard', '4z');
  added = next(added);
  for (const tile of ['9m', '8m']) added = next(pass(discard(added, tile)));
  added = act(added, { type: 'kan', kind: 'extended-kan', tile: '5z' });
  assert.equal(added.log.at(-1), 'West: Added kan of white dragon');
  assert.equal(added.state.position.pending_kind, 'extended-kan');
  assert.equal(added.state.position.players[2].melds.length, 1);
  assert.equal(added.state.position.players[2].melds[0].kind, 'extended-kan');
  assert.equal(next(pass(added)).state.stage, 'indicator');
});

test('EMA 4.2.1: a win on a robbed kan keeps ippatsu after "No ron" too, and loses it only once the indicator says that the kan stands', () => {
  // I am North. East adds the 5 circles to its pon; West, in riichi since its
  // last discard, waits on them.
  const table = riichi => {
    let g = pass(discard(next(pass(discard(start(3, '1199m1199s11223z'), '9p'))), '5p')); // South's, East's pon
    g = next(act(g, { type: 'call', seat: 0, kind: 'pon' }));
    for (const [tile, options] of [['8s', {}], ['4z', {}], ['4z', { riichi }]]) g = next(pass(discard(g, tile, options)));
    g = next(choose(act(g, { type: 'draw', tile: '9p' }), 'discard', '9p'));
    return pass(act(g, { type: 'kan', kind: 'extended-kan', tile: '5p' }));
  };
  const won = g => {
    g = act(act(g, { type: 'finish', kind: 'ron', winner: 2, result: 'West: Ron' }), { type: 'settle', input: {
      winners: [2], hands: [[], [], parseTiles('34p456m456s789s22s'), []], ura: ['1z'], confirmed_no_furiten: true } });
    return [g.state.settlement.winners[0].yaku.map(yaku => yaku.name).sort(), g.state.settlement.deltas];
  };
  const asked = table(true), yaku = [['Ippatsu', 'Pinfu', 'Riichi', 'Robbing a Quad'], [-8000, 0, 9000, 0]];
  assert.equal(asked.state.stage, 'kan-response');
  assert.deepEqual(won(asked), yaku);
  assert.deepEqual(won(next(asked)), yaku, 'after "No ron"');
  // The riichi left out, and put right while the kan can still be robbed.
  const late = g => act(g, { type: 'correct', seat: 2, index: 0, riichi: true });
  assert.deepEqual([won(late(table(false))), won(late(next(table(false))))], [yaku, yaku]);
  // The kan stands: nobody has ippatsu, whichever way the riichi was entered.
  const stands = act(next(asked), { type: 'indicator', tile: '6z' });
  for (const g of [stands, late(act(next(table(false)), { type: 'indicator', tile: '6z' }))]) {
    assert.deepEqual(g.state.position.players.map(player => player.ippatsu), [false, false, false, false]);
    assert.equal(g.state.position.players[2].riichi, 'riichi');
  }
});

test('ron cancels a pending own or opponent pon, including after save and reload', () => {
  for (const own of [true, false]) {
    const before = discard(start(3, '123m456p789s1155z'), '5z');
    // An unknown opponent cannot also pon the two copies in our hand.
    const offered = own ? before : discard(start(), '5z');
    let g = own ? choose(offered, 'pon') : act(pass(offered), { type: 'call', seat: 2, kind: 'pon' });
    assert.equal(g.state.stage, 'claim-response');
    assert.equal(g.state.position.players[0].discards[0].claimed, false);
    assert.ok(g.state.position.players.every(p => p.melds.length === 0));
    const resumed = parseGuided(GUIDED_FORMAT.encode(g), settle_physical);
    assert.deepEqual(resumed, g);
    assert.deepEqual(undoGuided(resumed), own ? offered : pass(offered));
    g = act(resumed, { type: 'finish', kind: 'ron', winner: 1, result: 'South: Ron' });
    assert.equal(g.state.claim, undefined);
    g = act(g, { type: 'settle', input: {
      winners: [1], hands: [[], parseTiles('234m567p234s6665z'), [], []], confirmed_no_furiten: true,
    } });
    assert.deepEqual(g.state.settlement.deltas, [-8000,8000,0,0]);
  }
});

test('ron cancels a pending open kan before any tiles or indicators are consumed', () => {
  let g = choose(discard(start(3, '123m456p789s1555z'), '5z'), 'kan');
  assert.equal(g.state.stage, 'claim-response');
  assert.equal(g.state.position.indicators.length, 1);
  assert.throws(() => act(g, { type: 'indicator', tile: '6z' }), /next step/);
  g = act(g, { type: 'finish', kind: 'ron', winner: 1, result: 'South: Ron' });
  g = act(g, { type: 'settle', input: {
    winners: [1], hands: [[], parseTiles('19m19p19s1123467z'), [], []], confirmed_no_furiten: true,
  } });
  assert.deepEqual(g.state.settlement.deltas, [-32000,32000,0,0]);
  assert.equal(g.state.position.players[3].hand.length, 13);
  assert.equal(g.state.position.players[3].melds.length, 0);
});

test('a simultaneous opponent pon supersedes my chii without consuming my tiles', () => {
  let g = start(3, '12m456p789s22556z');
  for (const tile of ['9m', '8m']) g = next(pass(discard(g, tile)));
  const offered = discard(g, '3m');
  g = choose(offered, 'chii', '1m');
  assert.equal(g.state.stage, 'claim-response');
  assert.throws(() => act(g, { type: 'call', seat: 1, kind: 'chii', tile: '1m' }), /precedence/);
  g = act(g, { type: 'call', seat: 1, kind: 'pon' });
  assert.equal(g.state.claim.seat, 1);
  assert.throws(() => act(g, { type: 'call', seat: 0, kind: 'pon' }), /precedence/);
  g = next(g);
  assert.equal(g.state.nextSeat, 1);
  assert.equal(g.state.position.players[1].melds[0].tile, '3m');
  assert.deepEqual(g.state.position.players[3].hand, offered.state.position.players[3].hand);
  assert.equal(g.state.position.players[3].melds.length, 0);
});

test('opponent swap-calling is refused for pon, chii and either end of a sequence', () => {
  for (const [offered, kind, tile, forbidden] of [
    ['5z', 'pon', null, '5z'], ['3m', 'chii', '2m', '3m'],
    ['3m', 'chii', '3m', '6m'], ['4m', 'chii', '2m', '1m'],
  ]) {
    let g = act(pass(discard(start(), offered)), { type: 'call', seat: 1, kind, tile });
    g = next(g);
    const resumed = parseGuided(GUIDED_FORMAT.encode(g));
    assert.deepEqual(resumed, g);
    assert.throws(() => discard(resumed, forbidden), /Swap-calling/);
    const accepted = discard(resumed, '8p');
    assert.equal(accepted.state.position.wall, 69);
    assert.equal(accepted.state.position.just_claimed, null);
  }
});

test('saved pending claims must match an available discard and a valid caller', () => {
  const g = choose(discard(start(3, '123m456p789s1155z'), '5z'), 'pon');
  for (const edit of [s => { delete s.claim; }, s => { s.claim.seat = 0; },
    s => { s.claim.kind = 'ron'; }, s => { s.position.players[0].discards[0].claimed = true; }]) {
    const bad = structuredClone(g); edit(bad.state);
    assert.equal(parseGuided(GUIDED_FORMAT.encode(bad)), null);
  }
});

test('my concealed kan records the new indicator and real replacement before the next advice', () => {
  let g = start(0, '111m456p789s1123z');
  g = act(g, { type: 'draw', tile: '1m' });
  g = choose(g, 'concealed-kan', '1m');
  assert.equal(g.state.stage, 'kan-response');
  g = next(g); g = act(g, { type: 'indicator', tile: '6z' });
  g = act(g, { type: 'draw', tile: '4z' });
  assert.equal(g.state.position.wall, 68);
  assert.equal(g.state.position.after_quad, true);
  assert.equal(g.state.position.players[0].hand.length, 11);
  assert.ok(inspect(g).some(c => c.kind === 'discard'));
});

test('passing ron keeps furiten until my real draw and riichi pays exactly one stick', () => {
  let g = discard(start(3, '123m456p789s1112z'), '2z', { riichi: true });
  assert.equal(g.state.position.players[0].score, 29000);
  assert.equal(g.state.position.players[0].riichi, 'double');
  assert.equal(g.state.position.riichi_sticks, 1);
  assert.ok(inspect(g).some(c => c.kind === 'ron'));
  g = next(pass(g));
  assert.equal(g.state.position.players[3].furiten, true);
  for (const tile of ['9m', '8m']) g = next(pass(discard(g, tile)));
  g = act(g, { type: 'draw', tile: '2z' });
  assert.equal(g.state.position.players[3].furiten, false);
  g = choose(g, 'tsumo');
  assert.deepEqual([g.state.stage, g.state.result], ['over', 'You: Tsumo']);
});

test('EMA 4.1.4: a riichi under 1,000 points is recorded on a borrowed bet, and its hand settles with the stick and the ura', () => {
  const trained = g => inspect(g, engine => engine.agent_observation_mortal());
  // East, on 900, declares on its first turn, and wins on South's discard.
  let g = discard(start(1, '123m456p789s1123z', '9m', [900, 35000, 35000, 49100]), '9p', { riichi: true });
  assert.equal(g.state.position.players[0].score, -100);
  assert.equal(g.state.position.riichi_sticks, 1);
  assert.ok(trained(g).length > 0, 'Trained is asked of such a table');
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(g), settle_physical), g);
  g = choose(act(next(pass(g)), { type: 'draw', tile: '4s' }), 'discard', '4s');
  g = act(g, { type: 'finish', kind: 'ron', result: 'East: Ron', winner: 0 });
  const revealed = { winners: [0], hands: [parseTiles('23s456m234p55678p'), [], [], []], confirmed_no_furiten: true };
  assert.throws(() => act(g, { type: 'settle', input: revealed }), /Enter every revealed ura/);
  g = act(g, { type: 'settle', input: { ...revealed, ura: ['5z'] } });
  const { winners: [east], after, sticks_after } = g.state.settlement;
  assert.deepEqual(east.yaku.map(yaku => yaku.name).sort(), ['All Simples', 'Double Riichi', 'Ippatsu', 'Pinfu']);
  assert.deepEqual(east.ura_indicators, ['5z']);
  // The dealer's mangan is 12,000, and its own bet comes back.
  assert.deepEqual([after, sticks_after], [[12900, 23000, 35000, 49100], 0]);

  // The player, on 900: no agent offers it a riichi, and it may declare one.
  g = act(next(pass(discard(start(1, '123m456p789s1122z', '9m', [35000, 900, 35000, 49100]), '9p'))), { type: 'draw', tile: '9s' });
  const offered = choicesOf(g.state.position);
  assert.equal(offered.some(choice => choice.kind === 'riichi'), false);
  const borrowed = borrowedRiichi(g.state.position, choicesOf);
  assert.deepEqual(borrowed.map(choice => choice.tile), ['9s']);
  g = next(act(g, { type: 'choice', choice: borrowed[0], choices: [...offered, ...borrowed] }));
  assert.deepEqual([g.state.position.players[1].score, g.state.position.riichi_sticks, g.state.position.players[1].riichi], [-100, 1, 'double']);
  g = discard(g, '2z');
  assert.ok(trained(g).length > 0);
  g = choose(g, 'ron');
  assert.throws(() => act(g, { type: 'settle', input: { winners: [1] } }), /Enter every revealed ura/);
  g = act(g, { type: 'settle', input: { winners: [1], ura: ['1z'] } });
  assert.equal(g.state.settlement.winners[0].ura_dora, 3, 'the south winds');
  assert.equal(g.state.settlement.after[1], -100 + g.state.settlement.winners[0].hand_payment + 1000);
  assert.equal(g.state.settlement.sticks_after, 0);
  // With the points in hand the engine offers it itself, and at a discard there is none.
  assert.deepEqual(borrowedRiichi(act(next(pass(discard(start(1, '123m456p789s1122z', '9m'), '9p'))), { type: 'draw', tile: '9s' }).state.position, choicesOf), []);
  assert.deepEqual(borrowedRiichi(discard(start(1, '123m456p789s1122z', '9m', [35000, 900, 35000, 49100]), '9p').state.position, choicesOf), []);
});

test('EMA 2025: guided riichi and the real engine agree at one remaining live tile', () => {
  for (const remaining of [0, 1, 2, 3]) {
    let own = start(0, '123m456p789s1112z');
    own.state.position.wall = remaining + 1;
    own.state.position.first_turns = false;
    own = act(own, { type: 'draw', tile: '9m' });
    const riichi = inspect(own).find(c => c.kind === 'riichi' && c.tile === '9m');
    assert.equal(Boolean(riichi), remaining > 0);
    let other = start();
    other.state.position.wall = remaining + 1;
    other.state.position.first_turns = false;
    if (remaining === 0) assert.throws(() => discard(other, '9m', { riichi: true }), /one live tile/);
    else {
      own = choose(own, 'riichi', '9m');
      other = discard(other, '9m', { riichi: true });
      assert.equal(other.state.position.wall, own.state.position.wall);
      assert.equal(other.state.position.riichi_sticks, own.state.position.riichi_sticks);
      assert.equal(other.state.position.players[0].score, own.state.position.players[0].score);
    }
  }
});

test('rejects fifth copies, incomplete setup, stale events and rolls back invalid decisions', () => {
  let g = start(0, '1111m456p789s123z');
  // The tile drawn is the one at the table, so one entered before it was not.
  assert.throws(() => act(g, { type: 'draw', tile: '1m' }),
    /^Error: All four copies of 1 characters are already accounted for\. Correct the one entered by mistake, or undo back to it\.$/);
  assert.equal(g.state.position.wall, 70);
  // A fifth copy typed into the starting hand was never entered: nothing is
  // to be undone, and the hand is left as it was.
  const dealing = act(emptyGuided(), { type: 'setup' });
  const four = editGuided(dealing, s => { s.position.players[0].hand = parseTiles('1111m'); });
  assert.throws(() => editGuided(four, s => { s.position.players[0].hand = parseTiles('11111m'); }),
    /^Error: All four copies of 1 characters are already accounted for\.$/);
  assert.deepEqual(four.state.position.players[0].hand, parseTiles('1111m'));
  // An opponent's call that would show a fifth copy is refused the same way.
  const called = pass(discard(start(3, '555m456p789s1123z'), '5m'));
  assert.throws(() => act(called, { type: 'call', seat: 2, kind: 'pon' }), /four copies of 5 characters.*Correct the one entered by mistake, or undo back to it\.$/);
  assert.throws(() => act(g, { type: 'continue' }), /no longer/);
  g = emptyGuided(); g.state.position.players[0].score = null;
  assert.throws(() => act(g, { type: 'setup' }), /points/);
  g.state.position.players[0].score = 30000;
  g.state.position.seat = 4;
  assert.throws(() => act(g, { type: 'setup' }), /^Error: Choose your seat$/);
  g.state.position.seat = 0;
  g = act(g, { type: 'setup' });
  assert.throws(() => act(g, { type: 'hand' }), /exactly 13/);
  assert.throws(() => act(start(), { type: 'discard', tile: '9z' }), /Choose a tile/);
});

test('one remembered tile is corrected in place: a discard, or a tile of the hand, as a step that Undo takes back', () => {
  // North holds a 3 characters. East's discard is entered as another by
  // mistake (it was the 3 circles), South and West throw the real ones, and
  // the fourth real one, North's draw, is then refused as a fifth.
  let g = start();
  for (const tile of ['3m', '3m', '3m']) g = next(pass(discard(g, tile)));
  assert.throws(() => act(g, { type: 'draw', tile: '3m' }),
    /^Error: All four copies of 3 characters are already accounted for\. Correct the one entered by mistake, or undo back to it\.$/);
  const fixed = act(g, { type: 'correct', seat: 0, index: 0, from: '3m', tile: '3p' });
  assert.equal(fixed.state.position.players[0].discards[0].tile, '3p');
  assert.deepEqual({ ...fixed.state.position.players[0].discards[0], tile: '3m' }, g.state.position.players[0].discards[0], 'nothing else of it changes');
  assert.equal(fixed.state.stage, 'turn');
  assert.equal(fixed.log.at(-1), 'Corrected East’s discard: 3 characters → 3 circles');
  assert.deepEqual(undoGuided(fixed), g, 'a correction is a step');
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(fixed)), fixed);
  // The draw that was refused is now taken, and advised on by the engine.
  const drawn = act(fixed, { type: 'draw', tile: '3m' });
  assert.equal(drawn.state.stage, 'decision');
  // A tile of the hand, at a decision: the engine reads the corrected table.
  const held = act(drawn, { type: 'correct', from: '1z', tile: '4z' });
  assert.deepEqual(held.state.position.players[3].hand.filter(tile => tile[1] === 'z').sort(), ['1z', '2z', '3z', '4z']);
  assert.equal(held.log.at(-1), 'Corrected your hand: east wind → north wind');
  assert.ok(inspect(held).some(c => c.kind === 'discard' && c.tile === '4z'));
  // The tile just drawn is a choice of its own: corrected, the draw moves
  // with it, though the hand holds another copy of what it was entered as;
  // the other copy, corrected, leaves the draw alone.
  const redrawn = act(drawn, { type: 'correct', from: '3m', tile: '9p', drawn: true });
  assert.equal(redrawn.state.position.drawn, '9p');
  assert.deepEqual(redrawn.state.position.players[3].hand.filter(tile => tile === '3m' || tile === '9p').sort(), ['3m', '9p']);
  assert.equal(redrawn.log.at(-1), 'Corrected your draw: 3 characters → 9 circles');
  assert.ok(inspect(redrawn).some(c => c.kind === 'discard' && c.tile === '9p'));
  const kept = act(drawn, { type: 'correct', from: '3m', tile: '9p' });
  assert.equal(kept.state.position.drawn, '3m', 'the other copy is not the draw');
  assert.deepEqual(kept.state.position.players[3].hand.filter(tile => tile === '3m' || tile === '9p').sort(), ['3m', '9p']);
  const lone = act(fixed, { type: 'draw', tile: '5z' });
  assert.equal(act(lone, { type: 'correct', from: '5z', tile: '6z', drawn: true }).state.position.drawn, '6z');
  assert.throws(() => act(lone, { type: 'correct', from: '5z', tile: '6z' }), /your draw: choose the drawn tile/);
  assert.throws(() => act(lone, { type: 'correct', from: '1z', tile: '6z', drawn: true }), /not your draw/);
  // What cannot be put right in place says what to do instead, and changes nothing.
  assert.throws(() => act(g, { type: 'correct', seat: 0, index: 0, from: '9m', tile: '3p' }), /no longer/);
  assert.throws(() => act(g, { type: 'correct', seat: 0, index: 5, from: '3m', tile: '3p' }), /no longer/);
  assert.throws(() => act(g, { type: 'correct', from: '9p', tile: '3p' }), /not in your hand/);
  assert.throws(() => act(g, { type: 'correct', seat: 1, index: 0, from: '3m', tile: '3m' }), /already/);
  assert.throws(() => act(g, { type: 'correct', seat: 1, index: 0, from: '3m', tile: '9z' }), /Choose a tile/);
  // A fifth copy by correction is refused with nothing to undo.
  assert.throws(() => act(drawn, { type: 'correct', seat: 0, index: 0, from: '3p', tile: '3m' }),
    /^Error: All four copies of 3 characters are already accounted for\.$/);
  // The discard on offer is entered again by Undo, since the answer to it would change.
  const offered = discard(next(choose(drawn, 'discard', '3m')), '8p');
  assert.throws(() => act(offered, { type: 'correct', seat: 3, index: 0, from: '8p', tile: '8s' }), /no longer/);
  assert.throws(() => act(offered, { type: 'correct', seat: 0, index: 1, from: '8p', tile: '8s' }), /Undo/);
  assert.throws(() => act(pass(offered), { type: 'correct', seat: 0, index: 1, from: '8p', tile: '8s' }), /Undo/);
  // A place that is not a whole number names no discard, the one on offer least of all.
  for (const place of [{ seat: 0, index: '1' }, { seat: '0', index: 1 }, { seat: 0, index: 1.5 }]) {
    assert.throws(() => act(pass(offered), { type: 'correct', ...place, from: '8p', tile: '8s' }), /no longer there/);
  }
  assert.equal(act(next(pass(offered)), { type: 'correct', seat: 0, index: 1, from: '8p', tile: '8s' }).state.position.players[0].discards[1].tile, '8s');
  // A called discard is part of its set, and a riichi hand is fixed.
  const called = next(act(pass(discard(start(), '5z')), { type: 'call', seat: 2, kind: 'pon' }));
  assert.throws(() => act(called, { type: 'correct', seat: 0, index: 0, from: '5z', tile: '6z' }), /called set/);
  const riichi = structuredClone(g); riichi.state.position.players[3].riichi = 'riichi';
  assert.throws(() => act(riichi, { type: 'correct', from: '1z', tile: '4z' }), /riichi/);
  // Nor is a finished hand's table corrected: its result is undone first.
  const over = act(g, { type: 'finish', result: 'Other hand end', kind: 'manual' });
  assert.throws(() => act(over, { type: 'correct', seat: 0, index: 0, from: '3m', tile: '3p' }), /no longer the next step/);
});

test('a discard of the player\'s own changes places with the tile left in the hand where all four copies of both are in sight', () => {
  // I am West with a 3 and a 4 bamboo; the other three of each are thrown. I
  // threw the 4 and pressed the 3, and South's 4 comes after it.
  let g = start(2, '34s1199m1199p112z');
  const thrown = tiles => { for (const tile of tiles) g = next(pass(discard(g, tile))); };
  const mine = (draw, tile) => { g = next(choose(act(g, { type: 'draw', tile: draw }), 'discard', tile)); };
  thrown(['3s', '4s']); mine('5z', '5z'); thrown(['3s', '4s', '3s']); mine('6z', '3s'); thrown(['4s']);
  const west = game => [game.state.position.players[2].discards.map(d => d.tile).join(' '), [...game.state.position.players[2].hand].sort().join(' ')];
  const fix = (event, game = g) => act(game, { type: 'correct', ...event });
  assert.deepEqual(west(g), ['5z 3s', '1m 1m 1p 1p 1z 1z 2z 4s 6z 9m 9m 9p 9p']);
  const fixed = fix({ seat: 2, index: 1, from: '3s', tile: '4s' });
  assert.deepEqual(west(fixed), ['5z 4s', '1m 1m 1p 1p 1z 1z 2z 3s 6z 9m 9m 9p 9p']);
  assert.equal(fixed.log.at(-1), 'Corrected West’s discard: 3 bamboo → 4 bamboo, and your hand: 4 bamboo → 3 bamboo');
  assert.deepEqual(undoGuided(fixed), g);
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(fixed), settle_physical), fixed);
  // Where a copy is still out the discard alone is put right, and the hand is left.
  const plain = fix({ seat: 2, index: 0, from: '5z', tile: '2z' });
  assert.deepEqual(west(plain), ['2z 3s', west(g)[1]]);
  assert.equal(plain.log.at(-1), 'Corrected West’s discard: white dragon → south wind');
  // Another seat's discard, a hand in riichi and the tile just drawn change places with nothing.
  assert.throws(() => fix({ seat: 0, index: 0, from: '3s', tile: '4s' }), /^Error: All four copies of 4 bamboo are already accounted for\.$/);
  const riichi = structuredClone(g); riichi.state.position.players[2].riichi = 'riichi';
  assert.throws(() => fix({ seat: 2, index: 1, from: '3s', tile: '4s' }, riichi), /four copies of 4 bamboo/);
  const drawn = structuredClone(g); Object.assign(drawn.state.position, { drawn: '4s' });
  assert.throws(() => fix({ seat: 2, index: 1, from: '3s', tile: '4s' }, drawn), /four copies of 4 bamboo/);
  // The hand waits on other tiles then, so the wins let pass since are judged
  // again: with the 3 bamboo it waits on the 9 circles that East threw.
  g = start(2, '1234s456m4567p99m');
  thrown(['3s', '4s']); mine('5z', '5z'); thrown(['3s', '4s', '3s']); mine('8p', '3s'); thrown(['4s', '9p']);
  assert.equal(g.state.position.players[2].furiten, false);
  assert.equal(fix({ seat: 2, index: 1, from: '3s', tile: '4s' }).state.position.players[2].furiten, true);
});

test('a dora indicator and a chii\'s lowest tile are corrected in place, however long ago they were entered', () => {
  const state = g => { const { position, ...rest } = structuredClone(g.state); position.players.forEach(player => player.hand.sort()); return { ...rest, position }; };
  const same = (corrected, entered, what) => assert.deepEqual(state(corrected), state(entered), what);
  const correct = (g, event) => act(g, { type: 'correct', ...event });
  // South calls East's 4 bamboo, four rounds are played on, and South has
  // thrown a white dragon, let pass: the table with this indicator and chii.
  const played = (indicator, low) => {
    let g = next(act(pass(discard(start(3, '123m456p789s1123z', indicator), '4s')), { type: 'call', seat: 1, kind: 'chii', tile: low }));
    for (const tile of ['6z', '9p', '9p', '9p', '9p', '8p', '8p', '8p', '1p', '1p', '1p', '2p', '2p', '2p', '2p', '3p']) {
      g = g.state.nextSeat === 3 ? next(choose(act(g, { type: 'draw', tile }), 'discard', tile)) : next(pass(discard(g, tile)));
    }
    return pass(discard(g, '5z'));
  };
  const g = played('1m', '3s');
  assert.equal(g.past.length, 30);
  assert.equal(g.past[0].state.position.players[1].melds.length, 1, 'Undo reaches neither');
  const fixed = correct(g, { indicator: 0, from: '1m', tile: '1s' });
  same(fixed, played('1s', '3s'));
  assert.equal(fixed.log.at(-1), 'Corrected a dora indicator: 1 characters → 1 bamboo');
  assert.deepEqual(undoGuided(fixed).state, g.state);
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(fixed), settle_physical), fixed);
  for (const indicator of [1, '0']) assert.throws(() => correct(g, { indicator, from: '1m', tile: '1s' }), /indicator is no longer there/);
  assert.throws(() => correct(g, { indicator: 0, from: '1m', tile: '9p' }), /^Error: All four copies of 9 circles are already accounted for\.$/);
  // The chii was entered from the 3 bamboo, and was from the 2 or the 4.
  for (const low of ['2s', '4s']) same(correct(g, { seat: 1, set: 0, from: '3s', tile: low }), played('1m', low), low);
  assert.equal(correct(g, { seat: 1, set: 0, from: '3s', tile: '2s' }).log.at(-1), 'Corrected South’s chii: 3–4–5 bamboo → 2–3–4 bamboo');
  // The tile it called stays in it, whatever its lowest is.
  for (const low of ['1s', '5s', '8s', '4m', '4z']) {
    assert.throws(() => correct(g, { seat: 1, set: 0, from: '3s', tile: low }), /^Error: The chii must still hold the 4 bamboo it called$/, low);
  }
  for (const place of [{ seat: 1, set: 1 }, { seat: 2, set: 0 }, { seat: 4, set: 0 }]) {
    assert.throws(() => correct(g, { ...place, from: '3s', tile: '4s' }), /chii is no longer there/);
  }
  const old = structuredClone(g); delete old.state.position.players[1].melds[0].claimed_tile;
  assert.throws(() => correct(old, { seat: 1, set: 0, from: '3s', tile: '4s' }), /Undo back to the call/);
  const pon = next(act(pass(discard(start(), '5z')), { type: 'call', seat: 2, kind: 'pon' }));
  assert.throws(() => correct(pon, { seat: 2, set: 0, from: '5z', tile: '6z' }), /chii is no longer there/);
  // The player's own takes the real tiles from the hand and gives back those
  // entered: with 1-2-3 the hand waits on the 6 bamboo it lets pass, with
  // 2-3-4 it does not wait.
  const mine = low => {
    const called = next(choose(discard(start(1, '12456m11p45s111z9p'), '3m'), 'chii', low));
    return next(pass(discard(next(choose(called, 'discard', '9p')), '6s')));
  };
  assert.equal(mine('1m').state.position.players[1].furiten, true);
  same(correct(mine('1m'), { seat: 1, set: 0, from: '1m', tile: '2m' }), mine('2m'));
  same(correct(mine('2m'), { seat: 1, set: 0, from: '2m', tile: '1m' }), mine('1m'));
  assert.equal(correct(mine('1m'), { seat: 1, set: 0, from: '1m', tile: '2m' }).log.at(-1), 'Corrected your chii: 1–2–3 characters → 2–3–4 characters');
  const without = structuredClone(mine('1m')); without.state.position.players[1].hand = parseTiles('466m11p45s111z');
  assert.throws(() => correct(without, { seat: 1, set: 0, from: '1m', tile: '3m' }), /does not hold the 5 characters/);
});

test('a corrected tile leaves the furiten from a passed win as it would have been recorded, in and out of riichi', () => {
  const furiten = g => g.state.position.players[3].furiten;
  const ronOffered = g => inspect(g).some(c => c.kind === 'ron');
  const fix = (g, from, tile, seat, index) => act(g, seat == null ? { type: 'correct', from, tile } : { type: 'correct', seat, index, from, tile });
  // North waits on the south wind alone (East triplet, round wind).
  const waiting = '123m456p789s1112z';
  // (A) East's south wind was entered as the west wind and let pass: put
  // right, it was a win passed, and South's south wind is offered no ron.
  let g = next(pass(discard(start(3, waiting), '3z')));
  assert.equal(furiten(g), false);
  let fixed = fix(g, '3z', '2z', 0, 0);
  assert.equal(furiten(fixed), true);
  assert.equal(ronOffered(discard(fixed, '2z')), false);
  assert.deepEqual(undoGuided(fixed), g);
  // (B) The reverse: a south wind passed that was the west wind.
  const offered = discard(start(3, waiting), '2z');
  assert.ok(ronOffered(offered));
  g = next(pass(offered));
  assert.equal(furiten(g), true);
  fixed = fix(g, '2z', '3z', 0, 0);
  assert.equal(furiten(fixed), false);
  assert.ok(ronOffered(discard(fixed, '2z')));
  // A discard before the player's own last one bears on no pass since.
  let later = next(choose(act(next(pass(discard(next(pass(discard(g, '9m'))), '8m'))), { type: 'draw', tile: '5z' }), 'discard', '5z'));
  later = next(pass(discard(later, '2z')));
  assert.equal(furiten(later), true);
  assert.equal(furiten(fix(later, '9m', '9p', 1, 0)), true);
  // (C) A tile of the hand: the wait moves, and the passes since the last
  // discard are judged against the new one, either way.
  g = next(pass(discard(start(3, '123m456p789s1113z'), '2z')));
  assert.equal(furiten(g), false);
  assert.equal(furiten(fix(g, '3z', '2z')), true);
  g = next(pass(discard(start(3, waiting), '2z')));
  assert.equal(furiten(fix(g, '2z', '3z')), false);
  // The discard on offer is not yet passed: corrected to its wait, the hand may ron it.
  const asked = discard(start(3, '123m456p789s1113z'), '2z');
  const rewaited = fix(asked, '3z', '2z');
  assert.equal(furiten(rewaited), false);
  assert.ok(ronOffered(rewaited));
  // Once the player has drawn, no pass before stands: the flag stays clear.
  let drew = act(next(pass(discard(next(pass(discard(g, '9m'))), '8m'))), { type: 'draw', tile: '5z' });
  assert.equal(furiten(drew), false);
  assert.equal(furiten(fix(drew, '2z', '3z')), false);
  // In riichi the flag lasts the hand, and every discard since the
  // declaration is judged again; the hand itself is not corrected.
  let riichi = start(3, waiting);
  for (const tile of ['9m', '8m', '7m']) riichi = next(pass(discard(riichi, tile)));
  riichi = next(choose(act(riichi, { type: 'draw', tile: '5z' }), 'riichi', '5z'));
  assert.notEqual(riichi.state.position.players[3].riichi, 'none');
  g = next(pass(discard(riichi, '3z')));
  fixed = fix(g, '3z', '2z', 0, 1);
  assert.equal(furiten(fixed), true);
  assert.equal(ronOffered(discard(fixed, '2z')), false);
  // (B in riichi) a south wind passed, corrected to what it was, gives the ron back.
  g = next(pass(discard(riichi, '2z')));
  assert.equal(furiten(g), true);
  assert.equal(furiten(fix(g, '9m', '9p', 0, 0)), true, 'a discard before the declaration bears on none');
  fixed = fix(g, '2z', '3z', 0, 1);
  assert.equal(furiten(fixed), false);
  assert.ok(ronOffered(discard(fixed, '2z')));
  // A draw does not clear a riichi furiten, and a correction after it still judges it.
  drew = act(next(pass(discard(next(pass(discard(next(pass(discard(riichi, '3z'))), '6m'))), '6m'))), { type: 'draw', tile: '7p' });
  assert.equal(furiten(drew), false);
  assert.equal(furiten(fix(drew, '3z', '2z', 0, 1)), true);
  assert.throws(() => fix(drew, '1z', '4z'), /riichi/);
  // A concealed kan let pass counts too, robbed only by thirteen orphans.
  const kan = hand => act(start(3, hand, '5p'), { type: 'kan', kind: 'concealed-kan', tile: '7z' });
  const robbed = kan('11m9m19p19s123456z');
  assert.ok(ronOffered(robbed));
  assert.equal(furiten(pass(robbed)), true);
  assert.equal(furiten(fix(pass(robbed), '1m', '2m')), false);
  const unready = kan('12m9m19p19s123456z');
  assert.equal(furiten(unready), false);
  assert.equal(furiten(pass(fix(unready, '2m', '1m'))), true);
  assert.equal(furiten(fix(next(unready), '2m', '1m')), true, 'let pass by then');
});

test('EMA 3.3.9: a wait among the player\'s own discards makes the hand furiten, and the engine is asked only of a hand that waits', () => {
  const own = g => ownFuriten(g.state.position, choicesOf);
  // South throws an east wind of three, then the west wind, and waits on the east and south winds.
  let g = next(pass(discard(start(1, '123m456p789s1123z'), '9p')));
  g = next(choose(act(g, { type: 'draw', tile: '1z' }), 'discard', '1z'));
  assert.equal(own(g), false, 'it does not wait yet');
  for (const tile of ['9p', '9p', '9p']) g = next(pass(discard(g, tile)));
  g = act(g, { type: 'draw', tile: '2z' });
  assert.equal(own(g), false, 'nor with the west wind still held');
  g = next(choose(g, 'discard', '3z'));
  assert.equal(own(g), true);
  assert.equal(g.state.position.players[1].furiten, false, 'and no win was let pass');
  const called = structuredClone(g); called.state.position.players[1].discards[0].claimed = true;
  assert.equal(own(called), true, 'an east wind another player called counts as well');
  const offered = discard(g, '2z');
  assert.equal(inspect(offered).some(c => c.kind === 'ron'), false, 'so no ron on the south wind');
  // The tile just drawn is held apart: the wait is the hand's before it.
  g = next(pass(offered)); for (const tile of ['8p', '8p']) g = next(pass(discard(g, tile)));
  assert.equal(own(act(g, { type: 'draw', tile: '4z' })), true);
  // After a pon the hand waits on nothing until the discard, and the engine is not asked.
  const pon = next(choose(discard(start(1, '123m456p789s1155z'), '5z'), 'pon'));
  assert.equal(ownFuriten(pon.state.position, () => { throw new Error('asked'); }), false);
});

test('exhaustion waits for last-discard calls, then next hand rotates scores and the followed seat', () => {
  let g = start(3, '123m456p789s1112z');
  g.state.position.wall = 1; g.state.position.first_turns = false;
  g = discard(g, '2z');
  assert.equal(g.state.position.wall, 0); assert.ok(inspect(g).some(c => c.kind === 'ron'));
  g = next(pass(g)); assert.equal(g.state.stage, 'over');
  g = act(g, { type: 'settle', input: { tenpai: [false, false, false, true] } });
  const finished = structuredClone(g);
  g = act(g, { type: 'next-hand', repeat: false });
  assert.equal(g.state.position.seat, 2);
  assert.deepEqual(g.state.position.players.map(p => p.score), [29000,29000,33000,29000]);
  assert.equal(g.state.position.kyoku, 2); assert.equal(g.state.position.counters, 1);
  assert.equal(g.state.position.wall, 70);
  assert.ok(g.state.position.players.every(p => !p.hand.length && !p.melds.length && !p.discards.length));
  assert.deepEqual(undoGuided(g), finished);
});

test('saved guide is separate from the position editor and conflicting tabs preserve the latest game', async () => {
  const values = new Map([[PHYSICAL_KEY, 'physical editor untouched']]);
  const storage = { getItem: key => values.get(key) ?? null, setItem: (key, value) => values.set(key, value) };
  const locks = { request: async (name, options, action) => { assert.equal(name, GUIDED_FORMAT.lock); return action(); } };
  const conflicts = [];
  const a = new PhysicalStore(storage, locks, { format: GUIDED_FORMAT });
  const b = new PhysicalStore(storage, locks, { format: GUIDED_FORMAT, onConflict: m => conflicts.push(m) });
  await a.read(); await b.read();
  const g = discard(start(), '9m');
  assert.equal(await a.save(g), true);
  assert.equal(await b.save(start(0)), false);
  assert.equal(conflicts.length, 1);
  assert.deepEqual(await b.read(), g);
  assert.deepEqual(undoGuided(parseGuided(values.get(GUIDED_KEY))), undoGuided(g));
  assert.equal(values.get(PHYSICAL_KEY), 'physical editor untouched');
  a.close(); b.close();
});

test('a new guided game is advised by the trained network unless it keeps an adviser', () => {
  assert.equal(emptyGuided().state.agent, 'full');
  // What the store starts from when nothing is saved.
  assert.equal(GUIDED_FORMAT.empty().state.agent, 'full');
  for (const agent of ['beginner', 'club', 'full']) assert.equal(emptyGuided(agent).state.agent, agent);
  for (const agent of ['strong', 'nonsense', null]) assert.equal(emptyGuided(agent).state.agent, 'full');
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(emptyGuided())), emptyGuided());
  // A saved guide keeps its adviser, whichever it is.
  const club = editGuided(emptyGuided(), state => { state.agent = 'club'; });
  assert.equal(parseGuided(GUIDED_FORMAT.encode(club)).state.agent, 'club');
});

test('Undo keeps the adviser chosen since, however far back it goes', () => {
  // Trained does not load at East's discard, and the player takes Club.
  let g = next(pass(editGuided(discard(start(1), '9p'), state => { state.agent = 'club'; })));
  while (g.past.length) {
    g = undoGuided(parseGuided(GUIDED_FORMAT.encode(g)));
    assert.equal(g.state.agent, 'club', g.state.stage);
  }
  assert.equal(g.state.stage, 'setup');
});

test('a guide saved with an adviser this site no longer has is not opened', () => {
  const base = emptyGuided();
  const saved = (agent, earlier = agent) => GUIDED_FORMAT.encode({ state: { ...base.state, agent },
    past: [{ state: { ...base.state, agent: earlier }, logLength: 0 }], log: [] });
  assert.equal(parseGuided(saved('club')).state.agent, 'club');
  // The two trained advisers of 9 and 10 September 2026, now or in an undo
  // step, read like any other adviser the site does not have.
  for (const retired of ['quick', 'strong', 'nonsense']) {
    assert.equal(parseGuided(saved(retired)), null, retired);
    assert.equal(parseGuided(saved('full', retired)), null, `${retired} in an undo step`);
  }
});

test('unreadable guides are rejected and dora cycles use winds and dragons separately', () => {
  for (const text of ['{broken', '{}', JSON.stringify({ version: 9, game: emptyGuided() }),
    GUIDED_FORMAT.encode({ ...emptyGuided(), state: { ...emptyGuided().state, stage: 'unknown' } })]) assert.equal(parseGuided(text), null);
  assert.deepEqual(doraTiles({ indicators: ['9m', '4z', '7z', '5z'] }), ['1m', '1z', '5z', '6z']);
});

// Whole real games told to the guided game's own modules of three published
// releases, 23 to 25 December 2026, and saved as the page saves them: from
// each one at a choice, one at a call, one at a quad, one settled and one
// finished.
test('a guided game the published site saved still opens, with every step to undo, and its table opens at the physical table', () => {
  const told = Object.entries(JSON.parse(gunzipSync(readFileSync(new URL('./fixtures/published-guided.json.gz', import.meta.url)))));
  const stages = new Set();
  assert.equal(told.length, 15);
  for (const [name, text] of told) {
    const was = JSON.parse(text).game, game = parseGuided(text, settle_physical);
    assert.ok(game, `${name}: a player would lose the game they are in`);
    assert.deepEqual([game.state.stage, game.state.position, game.log, game.past.length], [was.state.stage, was.state.position, was.log, was.past.length], name);
    assert.equal(undoGuided(game).past.length, was.past.length - 1, name);
    assert.ok(parseGuided(GUIDED_FORMAT.encode(game), settle_physical), `${name}: saved again, it opens again`);
    assert.ok(parsePhysical(JSON.stringify({ version: 1, position: was.state.position })), `${name}: its table`);
    stages.add(was.state.stage);
  }
  assert.deepEqual([...stages].sort(), ['claim-response', 'decision', 'finished', 'kan-response', 'over']);
});
