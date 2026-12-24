import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import init, { Game, PhysicalAnalysis } from '../src/wasm/riichi.js';
import { analysisOf, emptyPosition, parseTiles, recordDiscard, withCount } from '../src/lib/physical-position.js';
import { MatchSession } from '../src/lib/session.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

const ask = (p, read) => { const engine = analysisOf(PhysicalAnalysis, withCount({ ...p, seat: 1 })); try { return read(engine); } finally { engine.free(); } };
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

test('a match dealt with the former Club ends with it, and a new one is saved as today\'s', () => {
  const saved = readFileSync(new URL('./fixtures/former-club-save.json', import.meta.url), 'utf8');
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
