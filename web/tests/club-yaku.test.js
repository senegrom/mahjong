import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import init, { Game, PhysicalAnalysis } from '../src/wasm/riichi.js';
import { analysisOf, emptyPosition, parseTiles, recordDiscard, withCount } from '../src/lib/physical-position.js';
import { MatchReview } from '../src/lib/game-review.js';
import { MatchSession } from '../src/lib/session.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

const ask = (p, read) => { const engine = analysisOf(PhysicalAnalysis, withCount(p)); try { return read(engine); } finally { engine.free(); } };
const club = p => { const { kind, tile } = ask(p, engine => engine.agent_pick('club')); return tile ? `${kind} ${tile}` : kind; };
const wins = p => ask(p, engine => engine.agent_choices().some(choice => ['ron', 'tsumo'].includes(choice.kind)));
const throws = (p, seat, tile) => withCount(recordDiscard(p, seat, tile));
/** South, in the south round, in the middle of a hand, with one set called
 * from West where `set` is given, its tile marked Claimed there. */
function south(hand, { set = null, drawn = null, rivers = ['9s', '1z', '9p', '1p'] } = {}) {
  const p = emptyPosition();
  Object.assign(p, { seat: 1, round: 1, turn: 3, phase: 'call', indicators: ['1z'] });
  rivers.forEach((tiles, seat) => parseTiles(tiles).forEach((tile, at) => p.players[seat].discards.push({ tile, order: 4 * at + seat, drawn: false, riichi: false, claimed: false })));
  p.players[1].hand = parseTiles(hand);
  if (set) {
    p.players[2].discards.push({ tile: set, order: 30, drawn: false, riichi: false, claimed: true });
    p.players[1].discards.push({ tile: '9s', order: 31, drawn: false, riichi: false, claimed: false });
    p.players[1].melds = [{ kind: 'pon', tile: set, from: 1, claimed_tile: set }];
  }
  if (drawn) { Object.assign(p, { phase: 'act', turn: 1, drawn }); p.players[1].hand.push(drawn); }
  return withCount(p);
}

/** A seat in the middle of a hand, its sets called from the player before it
 * ('chii 2m', 'pon 5s'), on its turn with `drawn`, or asked about `thrown`,
 * the tile that player has just thrown. */
function table(hand, { seat = 1, round = 0, sets = [], drawn = null, thrown = null, wall = 40, indicator = '3z' } = {}) {
  const p = emptyPosition(), before = (seat + 3) % 4, me = p.players[seat];
  Object.assign(p, { seat, round, turn: seat, indicators: [indicator], drawn, wall, wall_counted: false });
  me.hand = parseTiles(`${hand}${drawn ?? ''}`);
  sets.map(set => set.split(' ')).forEach(([kind, tile], order) => {
    p.players[before].discards.push({ tile, order, drawn: false, riichi: false, claimed: true });
    me.melds.push({ kind, tile, from: 3, claimed_tile: tile });
  });
  return thrown ? recordDiscard(p, before, thrown) : p;
}
/** All that Club answers to a table over a dozen draws of its lots, which go
 * by the number of discards made. */
const answers = p => [...new Set(Array.from({ length: 12 }, (_, more) => {
  const other = structuredClone(p); other.players.forEach(player => player.discards.forEach(entry => { entry.order += more; }));
  return club(other);
}))].sort();

test('an opened hand is kept for a wait it can win on', () => {
  // Without the 2 circles it waits on the 3 circles, wider and no yaku;
  // without the 1 on the 2 circles and the 8 bamboo, All Simples.
  const p = south('122p678m234s8s', { set: '5s', drawn: '8s', rivers: ['9s', '1z', '9p8s', '1p'] });
  assert.equal(club(p), 'discard 1p');
  assert.equal(wins(throws(throws(throws(p, 1, '1p'), 2, '4z'), 3, '2p')), true);
  assert.equal(wins(throws(throws(throws(p, 1, '2p'), 2, '4z'), 3, '3p')), false);
  // Where the wait wins by another yaku, a hand of one suit, it stands.
  assert.equal(club(south('1123456789s', { set: '4z', drawn: '9m' })), 'discard 9m');
});

test('a hand not yet ready goes the way of All Simples, by the tiles that lead there', () => {
  // The 4 characters are as near by the count, but need a 1 characters.
  assert.deepEqual(answers(table('123m12255p24s', { sets: ['chii 5s'], drawn: '4m' })), ['discard 1m']);
  // After the 3 or 6 circles a 3 characters would help, in a set with a 1.
  assert.deepEqual(answers(table('12678m3456p7s', { seat: 0, sets: ['chii 2m'], drawn: '8s' })), ['discard 1m']);
});

test('the triplet of dragons or winds that is its yaku stays in the hand', () => {
  // Two circles and two dragons left would wait on more tiles, and win on none.
  assert.deepEqual(answers(table('555z456678s3p', { sets: ['chii 2m'], drawn: '4p' })), ['discard 3p', 'discard 4p']);
  assert.deepEqual(answers(table('222z78p56777s', { round: 1, sets: ['chii 6m'], drawn: '7s' })), ['discard 7s']);
  // Not yet ready, All Simples ruled out by a called set, and a dora to throw.
  assert.deepEqual(answers(table('56m23p555z', { seat: 0, sets: ['chii 2s', 'chii 1m'], drawn: '8s', indicator: '7s' })), ['discard 8s']);
});

test('a wait that cannot win is left for a hand that may, but not late in the hand', () => {
  // Ready for the 8 characters, no yaku; without the 9 it is on to All Simples.
  const west = wall => table('37m234p456p88s', { seat: 2, sets: ['chii 5m'], drawn: '9m', wall });
  assert.deepEqual(answers(west(24)), ['discard 9m']);
  assert.deepEqual(answers(west(23)), ['discard 3m'], 'a waiting hand is paid at a draw');
});

test('the last tile it can win on is kept, not a dora that completes nothing', () => {
  // Three left of the 3 bamboo, or a wait on a fifth 7 bamboo.
  assert.deepEqual(answers(table('789m3s', { sets: ['pon 5z', 'pon 4s', 'pon 7s'], drawn: '7s', indicator: '6s' })), ['discard 7s']);
});

test('with its yaku on the table, or held as a triplet, a hand calls what brings it closer', () => {
  const chii = p => club(throws(p, 0, '4p'));
  assert.equal(chii(south('23p66m345s79s4z', { set: '7z' })), 'chii 2p');
  assert.equal(chii(south('23p66m34519s4777z')), 'chii 2p');
  assert.equal(chii(south('23p66m345s79s4z', { set: '9m' })), 'pass', 'no yaku in sight');
});

test('no set with a 1 or a 9 is called on the way to All Simples', () => {
  assert.equal(club(throws(south('23p456m34s66s567p8m'), 0, '1p')), 'pass');
  assert.equal(club(throws(south('23p456m34s66s567p8m'), 0, '4p')), 'chii 2p');
});

test('a call that leaves a wait it wins on is taken, whatever the yaku', () => {
  // A 9 bars All Simples, but all in circles the hand wins on the 2 and the 5.
  assert.equal(club(table('22p34p678p78p3s', { sets: ['chii 4p'], thrown: '9p' })), 'chii 7p');
  // The same shape in two suits has no yaku.
  assert.equal(club(table('22p34p678s78p3s', { sets: ['chii 4p'], thrown: '9p' })), 'pass');
});

test('the tile a ready hand is complete on but cannot win with is not called', () => {
  // The 4 bamboo wins, All Simples; the 1 bamboo only completes the hand.
  assert.equal(club(table('22567p23678s', { seat: 3, sets: ['pon 4m'], thrown: '1s' })), 'pass');
});

/** A match against three Club players, the player throwing what it drew, or
 * its first legal tile, and passing every call. */
function played(options, seed, turns, preset = 'club') {
  const match = new MatchSession(Game, seed, preset, options);
  match.advance(false);
  for (let n = 0; n < turns && !match.over; n++) {
    const { choices } = match, view = match.view;
    const choice = choices.find(c => c.kind === 'pass') ?? choices.find(c => c.kind === 'discard' && c.tile === view.seats[0].drawn) ?? choices.find(c => c.kind === 'discard') ?? choices[0];
    match.apply(choice ? { type: 'choose', kind: choice.kind, tile: choice.tile ?? null } : { type: 'next' });
    match.advance(false);
  }
  return match;
}

const fixture = name => readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), 'utf8');

test('a match dealt with the former Club ends with it, and a new one is saved as today\'s', () => {
  const saved = fixture('former-club-save');
  assert.equal(JSON.parse(saved).format, 7);
  const match = MatchSession.restore(Game, saved, {});
  try {
    assert.equal(match.formerClub, true);
    assert.equal(match.snapshot().format, 7, 'it goes on as it was dealt');
    assert.deepEqual(JSON.parse(match.snapshot().state), JSON.parse(JSON.parse(saved).state));
  } finally { match.dispose(); }
  // Read as a match of today's Club its players would have played otherwise.
  assert.throws(() => MatchSession.restore(Game, JSON.stringify({ ...JSON.parse(saved), format: 8 }), {}), Error);
  const today = played({}, 11, 40);
  try {
    const kept = today.snapshot(); assert.equal(kept.format, 8);
    const again = MatchSession.restore(Game, JSON.stringify(kept), {});
    try { assert.equal(again.formerClub, false); assert.equal(again.stateKey(), today.stateKey()); } finally { again.dispose(); }
  } finally { today.dispose(); }
});

test('Trained seats of an older match, given to Club, get the Club of its time', () => {
  // Saved by the page of that time, three Trained opponents and then Club.
  const saved = fixture('former-handover-save'), match = MatchSession.restore(Game, saved, {});
  try { assert.equal(match.snapshot().format, 7); } finally { match.dispose(); }
  assert.throws(() => MatchSession.restore(Game, JSON.stringify({ ...JSON.parse(saved), format: 8 }), {}), Error);
});

test('an older match is reviewed as it was played, with the Club of its time', async () => {
  const match = played({ formerClub: true }, 11, 2000), snapshot = match.snapshot(); match.dispose();
  assert.throws(() => MatchSession.restore(Game, JSON.stringify({ ...snapshot, format: 8 }), {}), Error, 'today\'s Club plays it otherwise');
  const analyzeBatch = async positions => positions.map(({ mask }) => { const action = Array.from(mask).findIndex(Boolean); return { action, weights: Array.from(mask, (_, at) => Number(at === action)) }; });
  const review = new MatchReview(Game, snapshot, { analyzeBatch });
  try {
    review.review();
    while (review.busy) await new Promise(resolve => setImmediate(resolve));
    assert.equal(review.failure, '');
    assert.ok(review.over && review.complete && review.decisions.length > 100);
  } finally { review.dispose(); }
});
