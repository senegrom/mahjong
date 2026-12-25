import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import init, { Game } from '../src/wasm/riichi.js';
import { countedWall, emptyPosition, parseTiles, recordChoice, recordDiscard, recordDraw, withCount } from '../src/lib/physical-position.js';
import { quadOnOffer } from '../src/lib/ui.js';
import { TILE_TYPES } from '../src/lib/tiles.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

function callPosition(kind, wall = 10) {
  const p = emptyPosition();
  Object.assign(p, { seat: 1, turn: 0, phase: 'call', pending: '3m', wall, first_turns: false });
  p.players[0].discards = [{ tile: '3m', order: 0, drawn: false, riichi: false, claimed: false }];
  p.players[1].hand = parseTiles(kind === 'pon' ? '333m456p789s1122z' : '123m456p789s1122z');
  const choice = { kind, tile: kind === 'pon' ? '3m' : '1m' };
  return recordChoice(p, choice, [choice]);
}

for (const kind of ['pon', 'chii']) {
  for (const known of [false, true]) {
    test(`${known ? 'known' : 'unknown'} hand's post-${kind} discard does not consume a draw`, () => {
      const p = callPosition(kind);
      if (!known) p.players[1].hand = [];
      const before = structuredClone(p);
      const after = recordDiscard(p, 1, '4p');
      assert.equal(after.wall, 10);
      assert.equal(after.phase, 'call');
      assert.equal(after.pending, '4p');
      assert.equal(after.just_claimed, null);
      assert.equal(after.players[1].discards.at(-1).drawn, false);
      assert.deepEqual(p, before, 'recording does not mutate the saved draft');
      // The following unknown seat still needs its ordinary draw.
      assert.equal(recordDiscard(after, 2, '2p').wall, 9);
    });
  }
}

test('ordinary unknown opponents include exactly one draw per discard', () => {
  const p = emptyPosition();
  Object.assign(p, { wall: 10, turn: 0, phase: 'call', pending: '1m' });
  const first = recordDiscard(p, 1, '2p');
  const second = recordDiscard(first, 2, '3p');
  assert.equal(first.wall, 9);
  assert.equal(second.wall, 8);
  assert.deepEqual(second.players.map(player => player.discards.length), [0, 1, 1, 0]);
});

test('the initial dealer act decision does not count its already included draw twice', () => {
  const p = emptyPosition();
  assert.equal(recordDiscard(p, 0, '2p').wall, 69);
});

test('a recorded draw is not counted again when the hand is hidden before discarding', () => {
  const p = emptyPosition();
  p.wall = 10;
  p.players[0].hand = parseTiles('123m456p789s1122z');
  const drawn = recordDraw(p, 0, '3z');
  assert.equal(drawn.wall, 9);
  drawn.players[0].hand = [];
  const discarded = recordDiscard(drawn, 0, '3z');
  assert.equal(discarded.wall, 9);
  assert.equal(discarded.players[0].discards.at(-1).drawn, true);
});

for (const kind of ['kan', 'extended-kan', 'concealed-kan']) {
  test(`${kind}: implicit and explicit replacement draws each consume one wall tile`, () => {
    const p = emptyPosition();
    Object.assign(p, { seat: 1, turn: 1, wall: 10, after_quad: true,
      phase: kind === 'kan' ? 'draw' : 'call', pending_kind: kind });
    p.players[1].melds = [{ kind, tile: '5m', from: kind === 'concealed-kan' ? 0 : 3 }];
    const implicit = recordDiscard(p, 1, '2z');
    assert.equal(implicit.wall, 9);
    assert.equal(implicit.after_quad, false);
    p.players[1].hand = parseTiles('123m456p789s1z');
    const drawn = recordDraw(p, 1, '2z');
    assert.equal(drawn.wall, 9);
    assert.equal(drawn.after_quad, true);
    assert.equal(recordDiscard(drawn, 1, '2z').wall, 9);
  });
}

/** The table after one of the page's edits, and after its Analyse seat. */
const edited = (p, change) => { const next = structuredClone(p); change(next); return next; };
const analysed = (p, seat) => edited(p, q => { q.seat = seat; if (q.phase === 'act') Object.assign(q, { turn: seat, drawn: null, just_claimed: null }); });
/** An opponent's set as its panel adds it, the discard it took marked or not. */
const called = (p, seat, set, claimed = true) => edited(p, q => {
  q.first_turns = false; q.players[seat].melds.push(set);
  q.players[(seat + set.from) % 4].discards.at(-1).claimed = claimed;
});

test('a new table has the dealer\'s first draw in its count, whichever seat is analysed and however that draw is entered', () => {
  for (const seat of [1, 2, 3]) {
    const east = recordDiscard(analysed(emptyPosition(), seat), 0, '9p');
    assert.equal(east.wall, 69, `analysing seat ${seat}`);
    assert.equal(recordDiscard(east, 1, '9p').wall, 68);
  }
  // East's own thirteen tiles, and its first draw recorded as a move.
  const dealt = edited(emptyPosition(), q => { q.players[0].hand = parseTiles('111m456p789s1123z'); });
  const drawn = recordDraw(dealt, 0, '1m');
  assert.equal(drawn.wall, 69);
  // A kan on that turn has a replacement to count, the hand known or not.
  const choice = { kind: 'concealed-kan', tile: '1m' };
  assert.equal(recordDraw(recordChoice(drawn, choice, [choice]), 0, '4z').wall, 68);
  const unknown = edited(emptyPosition(), q => { q.players[0].melds.push({ kind: 'concealed-kan', tile: '1m', from: 0 }); });
  assert.equal(recordDiscard(unknown, 0, '4z').wall, 68);
  // A table entered in mid-hand with no discards typed in is past that draw.
  assert.equal(recordDiscard(edited(emptyPosition(), q => { q.wall = 40; }), 0, '9p').wall, 39);
});

test('an opponent discards after its pon or chii without a draw, and after an open kan with its replacement', () => {
  const offered = recordDiscard({ ...emptyPosition(), wall: 60 }, 0, '5m');
  assert.equal(offered.wall, 59);
  for (const claimed of [true, false]) {
    const after = (seat, set) => recordDiscard(called(offered, seat, set, claimed), seat, '9p').wall;
    assert.equal(after(2, { kind: 'pon', tile: '5m', from: 2 }), 59, `pon, claimed ${claimed}`);
    assert.equal(after(1, { kind: 'chii', tile: '3m', from: 3 }), 59, `chii, claimed ${claimed}`);
    assert.equal(after(2, { kind: 'kan', tile: '5m', from: 2 }), 58, `kan, claimed ${claimed}`);
    // The set took another tile, or another seat's.
    assert.equal(after(2, { kind: 'pon', tile: '6m', from: 2 }), 58);
  }
  // A set called earlier does not explain a later turn: West draws again,
  // though the tile South has just thrown would have fitted it.
  let p = recordDiscard(called(recordDiscard(offered, 1, '5s'), 2, { kind: 'chii', tile: '4s', from: 3 }), 2, '9p');
  for (const [seat, tile] of [[3, '9p'], [0, '9m'], [1, '6s'], [2, '1z']]) p = recordDiscard(p, seat, tile);
  assert.equal(p.wall, 58 - 4);
});

const HONOURS = { E: '1z', S: '2z', W: '3z', N: '4z', P: '5z', F: '6z', C: '7z' };
const named = tile => HONOURS[tile] ?? tile;

/** The table `p` of the player in seat `S` after one of the hand's mjai
 * events, entered as the page's controls enter it: the player's own moves and
 * everybody's discards as moves, another seat's set as its panel adds it.
 * With `late` the claim of such a set is marked only after its discard. */
function entered({ p, S, start, late, turn }, event) {
  const seatOf = player => (player - start.oya + 4) % 4, seat = event.actor == null ? null : seatOf(event.actor), own = seat === S;
  switch (event.type) {
    case 'tsumo': return own ? recordDraw(p, S, named(event.pai)) : p;
    case 'dora': return edited(p, q => { q.indicators.push(named(event.dora_marker)); });
    case 'reach': turn.riichi = true; return p;
    case 'dahai': {
      const next = recordDiscard(p, seat, named(event.pai), Boolean(turn.riichi));
      if (turn.taken) next.players[turn.taken.from].discards[turn.taken.at].claimed = true;
      turn.riichi = turn.taken = null;
      return next;
    }
    case 'pon': case 'chi': case 'daiminkan': {
      const kind = { pon: 'pon', chi: 'chii', daiminkan: 'kan' }[event.type], from = seatOf(event.target);
      const tile = TILE_TYPES.find(tile => [event.pai, ...event.consumed].map(named).includes(tile));
      if (own) { const choice = kind === 'chii' ? { kind, tile } : { kind }; return recordChoice(p, choice, [choice]); }
      if (late) turn.taken = { from, at: p.players[from].discards.length - 1 };
      return called(p, seat, { kind, tile, from: (from - seat + 4) % 4 }, !late);
    }
    case 'ankan': case 'kakan': {
      const kind = event.type === 'ankan' ? 'concealed-kan' : 'extended-kan', tile = named(event.pai ?? event.consumed[0]);
      if (own) return recordChoice(p, { kind, tile }, [{ kind, tile }]);
      return edited(p, q => {
        if (kind === 'concealed-kan') q.players[seat].melds.push({ kind, tile, from: 0 });
        else q.players[seat].melds.find(set => set.kind === 'pon' && set.tile === tile).kind = kind;
        // Its turn takes two draws and its discard counts one: the player
        // corrects the count, but where the first was the dealer's first.
        if (seat !== 0 || q.players.some(player => player.discards.length)) q.wall--;
      });
    }
    default: return p;
  }
}

// Whole games, in every other one of which the player takes each call and kan.
for (const late of [false, true]) test(`whole hands entered at the table count the live wall as the engine does, the seat chosen and the claims marked ${late ? 'afterwards' : 'at once'}`, () => {
  const seen = new Set();
  let decisions = 0;
  for (let seed = 1; seed <= 6; seed++) {
    const game = new Game(seed, 'club');
    try {
      for (let table = null; !game.game_is_over();) {
        game.advance();
        if (game.hand_is_over()) { game.next_hand(); table = null; continue; }
        const view = game.view(), log = game.log().split('\n');
        table ??= { p: emptyPosition(), S: ['east', 'south', 'west', 'north'].indexOf(view.seats[0].seat), start: JSON.parse(log[0]), late, turn: {}, at: 1 };
        const { S, start } = table;
        // The player's seat and hand, before East's first discard or after it.
        const seat = () => { table.p = edited(analysed(table.p, S), q => { q.players[S].hand = start.tehais[(S + start.oya) % 4].map(named); }); };
        if (table.at === 1 && !(late && S !== 0)) seat();
        for (; table.at < log.length; table.at++) {
          const event = JSON.parse(log[table.at]);
          seen.add(`${event.type}${(event.actor - start.oya + 4) % 4 === S ? ', mine' : ''}`);
          table.p = entered(table, event);
          if (!table.p.players[S].hand.length && table.p.players[0].discards.length) seat();
        }
        assert.equal(table.p.wall, view.wall, `seed ${seed}, ${view.round} ${view.kyoku}, after ${log.length} events`);
        decisions++;
        const choices = game.choices(), club = game.agent_pick('club'), first = kinds => choices.find(choice => kinds.includes(choice.kind));
        const pick = (seed % 2 && first(['concealed-kan', 'extended-kan', 'kan', 'pon', 'chii'])) || first(['pass']) || (club.kind === 'discard' ? club : first(['discard']));
        game.choose(pick.kind, pick.tile ?? null);
      }
    } finally { game.free(); }
  }
  assert.ok(decisions > 1000, `${decisions} decisions compared`);
  for (const kind of ['pon', 'chi', 'ankan', 'pon, mine', 'chi, mine', 'reach']) assert.ok(seen.has(kind), `no ${kind} among ${[...seen]}`);
});

/** The physical table as the engine's view shows it, sets and rivers alone. */
function shown(view) {
  const kinds = { chii: 'chii', pon: 'pon', 'claimed-kan': 'kan', 'extended-kan': 'extended-kan', 'concealed-kan': 'concealed-kan' }, winds = ['east', 'south', 'west', 'north'];
  const p = emptyPosition(), quad = quadOnOffer(view);
  for (const seat of view.seats) {
    const player = p.players[winds.indexOf(seat.seat)];
    player.melds = seat.melds.map(set => ({ kind: kinds[set.kind], tile: TILE_TYPES.find(tile => set.tiles.includes(tile)), from: set.kind === 'concealed-kan' ? 0 : 3 }));
    player.discards = seat.discards.map(({ tile, claimed }) => ({ tile, order: 0, drawn: false, riichi: false, claimed }));
  }
  return Object.assign(p, { phase: view.phase, pending: view.pending_discard, pending_kind: quad ?? 'discard',
    turn: winds.indexOf(view.phase === 'call' ? view.pending_from : view.seats.find(seat => seat.turn).seat) });
}

test('the count stays where it is from a call to the caller\'s discard, and never says more than a wall holds', () => {
  // As the page counts after each edit: East throws, West pons, West throws,
  // North throws, East's tile is taken by South's open kan, which draws.
  const counts = [], next = (p, change) => { const q = withCount(change(p)); counts.push(q.wall); return q; };
  let p = next(emptyPosition(), q => recordDiscard(q, 0, '5z'));
  p = next(p, q => called(q, 2, { kind: 'pon', tile: '5z', from: 2 }));
  p = next(p, q => recordDiscard(q, 2, '9p'));
  p = next(p, q => recordDiscard(q, 3, '1m'));
  p = next(p, q => recordDiscard(q, 0, '9s'));
  p = next(p, q => called(q, 1, { kind: 'kan', tile: '9s', from: 3 }));
  p = next(p, q => recordDiscard(q, 1, '4p'));
  p = next(p, q => called(q, 2, { kind: 'chii', tile: '4p', from: 3 }));
  next(p, q => recordDiscard(q, 2, '8p'));
  assert.deepEqual(counts, [69, 69, 69, 68, 67, 66, 66, 66, 66]);
});

test('the live wall counted from the sets and rivers is the engine\'s at every decision of whole games', () => {
  const seen = new Set();
  let decisions = 0;
  for (let seed = 1; seed <= 24; seed++) {
    const game = new Game(seed, 'club');
    try {
      while (!game.game_is_over()) {
        game.advance();
        if (game.hand_is_over()) { game.next_hand(); continue; }
        const view = game.view(), p = shown(view);
        assert.equal(countedWall(p), view.wall, `seed ${seed}, ${view.round} ${view.kyoku}: ${view.phase} with ${view.wall} left`);
        decisions++;
        seen.add(`${view.phase} ${p.pending_kind}`);
        for (const player of p.players) for (const set of player.melds) seen.add(set.kind);
        const choices = game.choices(), club = game.agent_pick('club'), first = (...kinds) => kinds.map(kind => choices.find(choice => choice.kind === kind)).find(Boolean);
        const pick = (seed % 2 && first('concealed-kan', 'extended-kan', 'kan', 'pon', 'chii')) || first('pass') || (club.kind === 'discard' ? club : first('discard'));
        game.choose(pick.kind, pick.tile ?? null);
      }
    } finally { game.free(); }
  }
  assert.ok(decisions > 4000, `${decisions} decisions compared`);
  for (const kind of ['act discard', 'call discard', 'chii', 'pon', 'kan', 'extended-kan', 'concealed-kan']) assert.ok(seen.has(kind), `no ${kind} among ${[...seen]}`);
});

test('a kan counts its replacement once it is drawn, robbed or not, and a half-entered table stays within a wall', () => {
  const at = (change, base = {}) => { const p = { ...emptyPosition(), ...base }; change?.(p); return countedWall(p); };
  const river = (p, ...counts) => counts.forEach((count, seat) => { p.players[seat].discards = Array.from({ length: count }, (_, order) => ({ tile: '9p', order })); });
  assert.equal(at(), 69, 'East has drawn');
  // West declares a kan on its first turn, after two discards: 67 with its draw.
  const kan = kind => p => { river(p, 1, 1); p.players[2].melds = [{ kind, tile: '1m', from: kind === 'kan' ? 3 : 0 }]; };
  assert.equal(at(kan('concealed-kan'), { phase: 'call', turn: 2, pending: '1m', pending_kind: 'concealed-kan' }), 67, 'it may be robbed');
  assert.equal(at(kan('concealed-kan'), { phase: 'act', turn: 2, after_quad: true }), 66, 'its replacement is drawn');
  // An open kan takes the turn without a draw.
  assert.equal(at(kan('kan'), { phase: 'draw', turn: 2, after_quad: true }), 68);
  assert.equal(at(kan('kan'), { phase: 'act', turn: 2, after_quad: true }), 67);
  // The pon a robbed kan adds to may not be changed yet.
  assert.equal(at(p => { river(p, 1, 2, 1, 1); p.players[1].melds = [{ kind: 'pon', tile: '9p', from: 3 }]; }, { phase: 'call', turn: 1, pending: '9p', pending_kind: 'extended-kan' }), 65);
  assert.equal(at(p => { river(p, 1, 2, 1, 1); p.players[1].melds = [{ kind: 'extended-kan', tile: '9p', from: 3 }]; }, { phase: 'call', turn: 1, pending: '9p', pending_kind: 'extended-kan' }), 65);
  assert.equal(at(p => river(p, 30, 30, 30, 30)), 0);
  assert.equal(at(p => { p.players[0].melds = Array(4).fill({ kind: 'pon', tile: '1m', from: 3 }); }), 69);
  // Only a table whose count was not typed is counted, and none that is over.
  assert.equal(withCount({ ...emptyPosition(), phase: 'call' }).wall, 69);
  for (const kept of [{ wall_counted: false }, { wall_counted: undefined }, { phase: 'over' }]) assert.equal(withCount({ ...emptyPosition(), phase: 'call', wall: 12, ...kept }).wall, 12);
});

/** A table South joins in mid-hand, its hand and a wall count typed. */
const joined = wall => edited(emptyPosition(), q => {
  Object.assign(q, { seat: 1, turn: 1, wall, wall_counted: false }); q.players[1].hand = parseTiles('123m345456p79s99m');
});

test('a count typed while somebody holds the tile they drew is the table\'s to the last discard', () => {
  // North holds its tile, and 9 are left; from then on everything is recorded.
  let p = joined(9), left = 9;
  const river = [[3, '1p'], [0, '2z'], [1, '3z'], [2, '4z'], [3, '5z'], [0, '6z'], [1, '2s'], [2, '3s'], [3, '8s'], [0, '1z']];
  for (const [at, [seat, tile]] of river.entries()) {
    if (at) left--;
    if (seat === 1) p = recordDraw(p, 1, tile);
    p = recordDiscard(p, seat, tile);
    assert.equal(p.wall, left, `after discard ${at + 1}`);
  }
  assert.equal(left, 0);
  assert.throws(() => recordDiscard(p, 2, '9p'), /The live wall is empty/, 'one more would need a draw');
  // The very last discard, the wall typed as it lies.
  const last = recordDiscard(joined(0), 3, '8s');
  assert.deepEqual([last.wall, last.pending], [0, '8s']);
  assert.throws(() => recordDiscard(last, 0, '9p'), /The live wall is empty/);
});

test('a count typed again after an opponent\'s kan is the table\'s once that player has thrown, and one too low before', () => {
  // North draws, declares a concealed kan and holds its replacement: of 24
  // tiles 22 are left. Its discard still takes one off.
  const kan = edited(recordDiscard(joined(24), 2, '1p'), q => { q.players[3].melds.push({ kind: 'concealed-kan', tile: '9s', from: 0 }); });
  const typed = p => edited(p, q => { Object.assign(q, { wall: 22, wall_counted: false }); });
  assert.equal(recordDiscard(typed(kan), 3, '1z').wall, 21);
  let p = typed(recordDiscard(kan, 3, '1z'));
  const counts = [p = recordDiscard(p, 0, '1z'), p = recordDraw(p, 1, '2z'), p = recordDiscard(p, 1, '2z'), recordDiscard(p, 2, '1z')].map(({ wall }) => wall);
  assert.deepEqual(counts, [21, 20, 20, 19], 'East draws, South, and West');
});

test('a count typed with a tile on offer, or in the player\'s own turn, still loses the next draw', () => {
  const offered = edited(recordDiscard(joined(30), 3, '1p'), q => { q.wall = 20; q.wall_counted = false; });
  assert.equal(recordDiscard(offered, 0, '9p').wall, 19, 'East has not drawn yet');
  const own = edited(recordDraw(joined(30), 1, '1p'), q => { q.wall = 20; q.wall_counted = false; });
  const thrown = recordDiscard(own, 1, '1p');
  assert.deepEqual([thrown.wall, recordDiscard(thrown, 2, '9p').wall], [20, 19]);
  // Only the first move after it: the Decision set back by hand says nothing
  // of a count that moves were recorded after.
  const later = edited(recordDiscard(offered, 0, '9p'), q => { Object.assign(q, { phase: 'act', turn: 1, pending: null }); });
  assert.equal(recordDiscard(later, 2, '9p').wall, 18);
  assert.ok(!('wall_counted' in recordDraw(joined(9), 1, '1p')));
});

test('empty or incomplete walls reject implicit draws without changing the draft', () => {
  for (const wall of [0, null, undefined]) {
    const p = emptyPosition();
    Object.assign(p, { turn: 0, phase: 'call', pending: '1m', wall });
    const before = structuredClone(p);
    assert.throws(() => recordDiscard(p, 1, '2p', true), /wall/i);
    assert.deepEqual(p, before, 'failed riichi must not charge points or add a discard');
  }
  // An emptied field is no count read off the table.
  assert.throws(() => recordDiscard(joined(null), 3, '8s'), /Enter the live wall count/);
});

test('a riichi waits for the points of a seat whose field is empty', () => {
  const p = emptyPosition(); p.players[1].score = null;
  assert.throws(() => recordDiscard(recordDiscard(p, 0, '9p'), 1, '2p', true), /South’s points/);
  assert.equal(recordDiscard(recordDiscard(p, 0, '9p'), 1, '2p').players[1].score, null, 'a discard alone needs none');
});

test('a final recorded draw may be discarded when no live tiles remain', () => {
  const p = emptyPosition();
  p.wall = 1;
  p.players[0].hand = parseTiles('123m456p789s1122z');
  const drawn = recordDraw(p, 0, '3z');
  assert.equal(drawn.wall, 0);
  assert.equal(recordDiscard(drawn, 0, '3z').wall, 0);
});
