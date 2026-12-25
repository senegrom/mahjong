import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import init, { Game, PhysicalAnalysis } from '../src/wasm/riichi.js';
import { policyWeights } from '../src/lib/policy-weights.js';
import { WatchSession } from '../src/lib/watch-session.js';
import { MOVES, swapMoves } from '../src/lib/suits.js';
import { renamingFault } from './fixtures/renamed-planes.js';
import { addPastDiscard, emptyPosition, MAX_ORDER, missingNumber, nextOrder, parseTiles, quadTurn, recordChoice, recordDraw, recordDiscard, parsePhysical } from '../src/lib/physical-position.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

const basic = () => {
  const p = emptyPosition();
  p.players[0].hand = parseTiles('123m456p789s11234z');
  p.drawn = '4z'; p.indicators = ['5z'];
  return p;
};
const callPosition = (hand = '123m456p789s1155z', pending = '5z') => {
  const p = basic(); p.players[0].hand = parseTiles(hand);
  p.phase = 'call'; p.turn = 3; p.pending = pending; p.drawn = null; p.indicators = ['7z']; p.first_turns = false;
  p.players[3].discards = [{ tile: pending, order: 0, drawn: true, riichi: false, claimed: false }];
  return p;
};
function inspect(p, fn) { const a = new PhysicalAnalysis(p); try { return fn(a); } finally { a.free(); } }
const pick = mask => mask[69] ? 69 : mask[68] ? 68 : mask[70] ? 70 : mask.findIndex(Boolean);
const builtin = async (engine, agent) => ({ choice: engine.agent_pick(agent), choices: engine.agent_choices() });

test('policy percentages are finite, normalized and masked, even for very large logits', () => {
  const result = policyWeights([10000, 10000 + Math.log(3), 1e30], [1, 1, 0]);
  assert.equal(result.action, 1);
  assert.ok(Math.abs(result.weights[0] - .25) < 1e-12);
  assert.ok(Math.abs(result.weights[1] - .75) < 1e-12);
  assert.equal(result.weights[2], 0);
  assert.throws(() => policyWeights([NaN], [1]), /invalid weights/);
  assert.throws(() => policyWeights([Infinity], [1]), /invalid weights/);
  assert.throws(() => policyWeights([1], [0]), /no legal choices/);
  assert.throws(() => policyWeights([1, 2], [1]), /wrong number/);
});

test('physical positions reject impossible tiles, incomplete hands, calls and history without trapping WASM', () => {
  const invalid = [
    p => { p.players[0].hand.pop(); },
    p => { p.players[1].hand = Array(13).fill('1m'); },
    p => { p.drawn = '9z'; },
    p => { p.drawn = '9m'; },
    p => { p.indicators = []; },
    p => { p.wall = 71; },
    p => { p.seat = 9; },
    p => { p.players[0].riichi = 'riichi'; },
    p => { p.players[0].ippatsu = true; },
    p => { p.players[1].melds = [{ kind: 'chii', tile: '9m', from: 3 }]; },
    p => { p.players[1].melds = [{ kind: 'chii', tile: '1z', from: 3 }]; },
    p => { p.players[1].melds = [{ kind: 'pon', tile: '1m', from: 0 }]; },
    p => { p.players[1].discards = Array.from({ length: 100 }, (_, order) => ({ tile: '1m', order, drawn: false, claimed: false, riichi: false })); },
  ];
  for (const mutate of invalid) { const p = basic(); mutate(p); assert.throws(() => new PhysicalAnalysis(p)); }
  inspect(basic(), a => assert.ok(a.agent_choices().some(c => c.kind === 'discard')));
});

test('manually entered starting positions have exactly the same trained observation and legal mask as live play', () => {
  for (const seed of [1, 2, 3, 7, 19, 31, 81, 287]) {
    const g = new Game(seed, 'club');
    try {
      g.advance();
      for (let turn = 0; turn < 12 && !g.hand_is_over(); turn++) {
        const view = g.view();
        if (view.phase === 'act') {
          const p = emptyPosition(), winds = ['east','south','west','north'];
          p.seat = winds.indexOf(view.seats[0].seat); p.turn = p.seat;
          p.round = winds.indexOf(view.round); p.kyoku = view.kyoku; p.wall = view.wall;
          p.counters = view.counters; p.riichi_sticks = view.riichi_sticks; p.indicators = view.dora_indicators;
          // Ticked, as the hand is entered from its deal: the engine lets it
          // go with the first turns, by the discards and sets themselves.
          p.drawn = view.seats[0].drawn; p.first_turns = true;
          const events = g.log().split('\n').map(line => JSON.parse(line));
          const discards = events.filter(e => e.type === 'dahai');
          for (const seat of view.seats) {
            const index = winds.indexOf(seat.seat), player = p.players[index];
            player.hand = [...seat.hand, ...(seat.drawn ? [seat.drawn] : [])]; player.score = seat.score;
            player.melds = seat.melds.map(m => ({ kind: m.kind === 'claimed-kan' ? 'kan' : m.kind, tile: m.tiles[0], from: ['self','right','across','left'].indexOf(m.from) }));
            player.riichi = seat.riichi ? 'riichi' : 'none';
            let used = 0;
            player.discards = discards.map((e, order) => ({ e, order })).filter(({ e }) => e.actor === seat.player)
              .map(({ order }) => ({ ...seat.discards[used++], order }));
          }
          // No calls made by the followed bot in this test: every turn has a draw.
          assert.ok(p.drawn);
          // Mortal's planes, which the trained network reads: the typed-in
          // position is replayed into events, the live game was told them
          // as they happened, and the two must read the same.
          inspect(p, a => {
            assert.deepEqual(a.agent_observation_mortal(), g.agent_observation_mortal(), `observation, seed ${seed}, turn ${turn}`);
            assert.deepEqual(a.agent_mask_mortal(), g.agent_mask_mortal(), `mask, seed ${seed}, turn ${turn}`);
          });
        }
        const choices = g.choices();
        const choice = choices.find(c => c.kind === 'pass') ?? choices.find(c => c.kind === 'discard') ?? choices[0];
        g.choose(choice.kind, choice.tile ?? undefined); g.advance();
      }
    } finally { g.free(); }
  }
});

test('a physical pon consumes only held tiles, preserves the claimed discard and offers legal follow-up discards', () => {
  const p = callPosition();
  p.players[0].furiten = true;
  const choices = inspect(p, a => a.agent_choices());
  const pon = choices.find(c => c.kind === 'pon'); assert.ok(pon);
  const next = recordChoice(p, pon, choices);
  assert.equal(next.players[0].hand.length, 11);
  assert.equal(next.players[3].discards[0].claimed, true);
  assert.equal(next.players[0].melds[0].from, 3);
  assert.equal(next.just_claimed, '5z'); assert.equal(next.drawn, null);
  assert.equal(next.players[0].furiten, false, 'taking a call clears temporary furiten');
  inspect(next, a => { assert.ok(a.agent_choices().some(c => c.kind === 'discard')); assert.equal(a.agent_choices().some(c => c.kind === 'riichi'), false); });
  assert.equal(p.players[0].hand.length, 13, 'recording does not mutate the previous position');
});

test('a set just claimed but not entered last is refused in words that say what to do', () => {
  const p = basic(), pon = { kind: 'pon', tile: '5z', from: 3 }, chii = { kind: 'chii', tile: '1s', from: 3 };
  Object.assign(p, { drawn: null, just_claimed: '5z', first_turns: false, wall: 40, indicators: ['9m'] });
  p.players[0].hand = parseTiles('23m456p99s1z');
  p.players[0].melds = [pon, chii];
  assert.throws(() => new PhysicalAnalysis(p), /^Enter the set just claimed last$/);
  p.players[0].melds = [chii, pon];
  inspect(p, a => assert.ok(a.agent_choices().every(c => c.kind === 'discard')));
  p.just_claimed = '7z';
  assert.throws(() => new PhysicalAnalysis(p), /must belong to a chii or pon/);
});

test('ron, pass, furiten, tsumo and riichi use the engine legality for a physical table', () => {
  const p = callPosition('123m456p789s1112z', '2z');
  p.players[0].hand = parseTiles('123m456p789s1112z');
  const choices = inspect(p, a => a.agent_choices());
  assert.ok(choices.some(c => c.kind === 'ron'));
  const next = recordChoice(p, choices.find(c => c.kind === 'pass'), choices);
  assert.equal(next.pending, '2z', 'other players can still respond to this discard');
  assert.equal(next.players[0].furiten, true);
  inspect(next, a => assert.equal(a.agent_choices().some(c => c.kind === 'ron'), false));
  const drawn = recordDraw(next, 0, '2z');
  inspect(drawn, a => assert.ok(a.agent_choices().some(c => c.kind === 'tsumo')));
  const ready = basic(); ready.players[0].hand = parseTiles('123m456p789s11123z'); ready.drawn = '3z'; ready.first_turns = true;
  const options = inspect(ready, a => a.agent_choices());
  const riichi = options.find(c => c.kind === 'riichi'); assert.ok(riichi);
  const declared = recordChoice(ready, riichi, options);
  assert.equal(declared.riichi_sticks, 1); assert.equal(declared.players[0].score, 29000);
  assert.equal(declared.players[0].riichi, 'double', 'an unbroken first-turn declaration is double riichi');
  assert.ok(declared.players[0].discards.at(-1).riichi);
  // Entered in mid-hand with the flag of a new table, it is an ordinary one:
  // North's first draw leaves 66 tiles, 65 by a count one short, and no first
  // turn is left under that.
  const north = structuredClone(ready);
  for (const seat of [0, 1, 2]) north.players[seat].discards = [{ tile: '9p', order: seat, drawn: false, riichi: false, claimed: false }];
  Object.assign(north, { turn: 2, phase: 'call', pending: '9p', drawn: null });
  for (const [wall, kind] of [[66, 'double'], [65, 'double'], [64, 'riichi'], [30, 'riichi']]) {
    assert.equal(recordChoice({ ...ready, wall }, riichi, options).players[0].riichi, kind, `${wall} tiles left`);
    // An unknown hand's draw is taken first.
    assert.equal(recordDiscard({ ...north, wall: wall + 1 }, 3, '9p', true).players[3].riichi, kind);
  }
  // Nor is it one where the seats before have not all thrown.
  assert.equal(recordDiscard({ ...ready, wall: 67 }, 3, '9p', true).players[3].riichi, 'riichi');
  // Recorded as it was declared: under 1,000 points the bet is borrowed (EMA 4.1.4).
  const poor = structuredClone(ready); poor.players[0].score = 900;
  assert.equal(inspect(poor, a => a.agent_choices()).some(c => c.kind === 'riichi'), false, 'no agent offers it');
  const borrowed = recordDiscard(poor, 0, '3z', true);
  assert.deepEqual([borrowed.players[0].score, borrowed.players[0].riichi, borrowed.riichi_sticks], [-100, 'double', 1]);
  borrowed.seat = 1; borrowed.players[1].hand = parseTiles('123p456s789m4455z');
  inspect(borrowed, a => assert.ok(a.agent_choices().length > 0));
});

test('passing a complete shape without yaku still marks temporary furiten', () => {
  const p = callPosition('2245m456p789s', '6m');
  p.players[0].melds = [{ kind: 'chii', tile: '1m', from: 3 }];
  const choices = inspect(p, a => a.agent_choices());
  assert.equal(choices.some(c => c.kind === 'ron'), false, 'the complete open hand has no yaku');
  const pass = choices.find(c => c.kind === 'pass');
  assert.equal(pass.causes_furiten, true);
  const next = recordChoice(p, pass, choices);
  assert.equal(next.players[0].furiten, true);
  assert.equal(recordDraw(next, 0, '8p').players[0].furiten, false);
});

test('recording a call follows edited discard chronology rather than array order', () => {
  const p = callPosition();
  p.players[3].discards[0].order = 2;
  p.players[3].discards.push({ tile: '9m', order: 0, drawn: true, riichi: false, claimed: false });
  p.players[1].discards.push({ tile: '8m', order: 1, drawn: true, riichi: false, claimed: false });
  const choices = inspect(p, a => a.agent_choices());
  const next = recordChoice(p, choices.find(c => c.kind === 'pon'), choices);
  assert.equal(next.players[3].discards[0].claimed, true);
  assert.equal(next.players[3].discards[1].claimed, false);
  inspect(next, a => assert.ok(a.agent_choices().some(c => c.kind === 'discard')));
});

test('kan robbery preserves ippatsu until the replacement and requires the correct kan kind', () => {
  const p = basic(); p.players[0].hand = parseTiles('1111m456p789s1123z'); p.drawn = '1m';
  p.players[1].riichi = 'riichi'; p.players[1].ippatsu = true;
  p.players[1].discards.push({ tile: '8p', order: 0, drawn: false, riichi: true, claimed: false });
  const choices = inspect(p, a => a.agent_choices());
  const announced = recordChoice(p, choices.find(c => c.kind === 'concealed-kan'), choices);
  assert.equal(announced.players[1].ippatsu, true);
  const respondent = structuredClone(announced);
  respondent.seat = 2; respondent.players[2].hand = parseTiles('234567m123p3456s');
  inspect(respondent, a => assert.deepEqual(a.agent_choices().map(c => c.kind), ['pass']));
  respondent.pending_kind = 'extended-kan';
  assert.throws(() => new PhysicalAnalysis(respondent), /tile and kind/);
  const fifth = callPosition('123456p789s1122z', '5m');
  fifth.pending_kind = 'concealed-kan';
  fifth.players[1].melds = ['1m', '2m', '3m', '4m'].map(tile => ({ kind: 'concealed-kan', tile, from: 0 }));
  fifth.players[3].melds = [{ kind: 'concealed-kan', tile: '5m', from: 0 }];
  fifth.players[3].discards = [];
  fifth.indicators = ['5z', '6z', '7z', '8p', '9p'];
  assert.throws(() => new PhysicalAnalysis(fifth), /At most four kans/);
  const next = recordDraw(announced, 0, '4z');
  assert.equal(next.players[1].ippatsu, false);
  assert.equal(next.after_quad, true);
  assert.equal(next.wall, p.wall - 1);
  next.indicators.push('6z');
  inspect(next, a => assert.ok(a.agent_choices().some(c => c.kind === 'discard')));
});

test('physical chii direction, completed kan indicators, and robbery windows are enforced', () => {
  const p = callPosition('12m456p789s11223z', '3m');
  assert.ok(inspect(p, a => a.agent_choices()).some(c => c.kind === 'chii'));
  p.players[2].discards = p.players[3].discards; p.players[3].discards = []; p.turn = 2;
  assert.equal(inspect(p, a => a.agent_choices()).some(c => c.kind === 'chii'), false);
  const kan = basic(); kan.players[0].hand = parseTiles('1111m456p789s1123z'); kan.drawn = '1m';
  const choices = inspect(kan, a => a.agent_choices());
  const choice = choices.find(c => c.kind === 'concealed-kan'); assert.ok(choice);
  const announced = recordChoice(kan, choice, choices);
  assert.equal(announced.pending_kind, 'concealed-kan'); assert.equal(announced.phase, 'call');
  const replacement = recordDraw(announced, 0, '4z');
  assert.throws(() => new PhysicalAnalysis(replacement), /indicator/);
  replacement.indicators.push('6z');
  inspect(replacement, a => assert.ok(a.agent_choices().some(c => c.kind === 'discard')));
});

test('manual entry preserves unknown hands and refuses duplicate riichi and stale actions', () => {
  const p = basic();
  const next = recordDiscard(p, 1, '9m');
  assert.equal(next.players[1].hand.length, 0); assert.equal(next.wall, p.wall - 1);
  assert.throws(() => recordChoice(p, { kind: 'discard', tile: '9m' }, []), /Analyse/);
  assert.throws(() => recordDiscard({ ...p, players: p.players.map(player => ({ ...player, riichi: 'riichi' })) }, 0, '1m', true), /already declared/);
  assert.deepEqual(parseTiles('123m 456p,77z'), ['1m','2m','3m','4p','5p','6p','7z','7z']);
  assert.throws(() => parseTiles('89z'));
  assert.throws(() => parseTiles('1m garbage 2p'));
  assert.equal(parsePhysical('{broken'), null, 'unreadable drafts are reported to PhysicalStore, not replaced');
  // A tile a known hand does not hold is named as the page names tiles.
  assert.throws(() => recordDiscard(recordDraw({ ...p, wall: 60, players: p.players.map((player, seat) =>
    seat === 2 ? { ...player, hand: parseTiles('123m456p789s1123z') } : player) }, 2, '4z'), 2, '9p'), /^Error: This hand does not hold the 9 circles$/);
});

test('a draw or a discard that cannot be recorded says what is wrong with the hand or the wall', () => {
  const p = basic(); p.drawn = null; // East's fourteen tiles, its draw among them.
  const refused = (move, seat, tile, table = p) => { try { move(table, seat, tile); return null; } catch (error) { return error.message; } };
  const holding = (hand, melds = []) => ({ ...p, players: p.players.map((player, seat) => (seat === 0 ? { ...player, hand: parseTiles(hand), melds } : player)) });
  const pon = { kind: 'pon', tile: '7z', from: 1 };
  assert.equal(refused(recordDraw, 2, '5z'), 'This hand is unknown: record its discard, which counts its draw');
  assert.equal(refused(recordDraw, 0, '4z'), 'The drawn tile is already in this hand: choose it as Drawn tile');
  assert.equal(refused(recordDraw, 0, '4z', holding('123m456p')), 'East needs 13 concealed tiles before its draw, and has 6');
  // Move left at Draw as the tile is thrown, after a draw or a call the table
  // knows of: chosen as Drawn tile, a claim went, and with it the swap call's rule.
  const own = recordDraw(holding('123m456p789s1123z'), 0, '4z'), pons = [{ kind: 'pon' }];
  assert.equal(refused(recordDraw, 0, '3z', own), 'East has drawn already: choose Discard as Move');
  assert.equal(refused(recordDraw, 0, '1m', recordChoice(callPosition(), pons[0], pons)), 'East has called already: choose Discard as Move');
  assert.equal(refused(recordDraw, 0, '3z', { ...own, turn: 1 }), 'The drawn tile is already in this hand: choose it as Drawn tile', 'another seat\'s turn');
  // A set entered with its own tiles left in the hand, beside a draw and a
  // discard; a hand that only lacks its draw is told so.
  assert.equal(refused(recordDraw, 0, '4z', holding('123m456p789s11z', [pon])), 'The drawn tile is already in this hand: choose it as Drawn tile');
  assert.equal(refused(recordDraw, 0, '4z', holding('123m456p789s1177z', [pon])), 'East needs 10 concealed tiles before its draw, and has 13');
  assert.equal(refused(recordDiscard, 0, '1m', holding('123m456p789s1277z', [pon])), 'East needs 11 concealed tiles before this discard, and has 13');
  assert.equal(refused(recordDiscard, 0, '1m', holding('11m', Array(4).fill(pon))), null);
  assert.equal(refused(recordDraw, 0, '1m', holding('111m', Array(4).fill(pon))), 'East needs 1 concealed tile before its draw, and has 3');
  assert.equal(refused(recordDiscard, 0, '1m', holding('123m456p789s1123z')), 'Record this player’s draw or call before discarding');
  // The field is empty, not the wall.
  const called = { ...p, phase: 'call', turn: 0, pending: '1m' };
  for (const [wall, words] of [[null, 'Enter the live wall count first'], [0, 'The live wall is empty']]) {
    assert.equal(refused(recordDraw, 0, '4z', { ...holding('123m456p789s1123z'), wall }), words);
    assert.equal(refused(recordDiscard, 1, '9p', { ...called, wall }), words);
  }
});

test('the next discard is numbered one past the last, for a recorded move, an earlier discard and a kan alike', () => {
  const p = emptyPosition();
  assert.equal(nextOrder(p), 0);
  p.players[1].discards = [{ tile: '1m', order: 5, drawn: false, riichi: false, claimed: false }];
  p.players[3].discards = [{ tile: '2m', order: 2, drawn: false, riichi: false, claimed: false }];
  assert.deepEqual([nextOrder(p), quadTurn(p)], [6, 6]);
  assert.equal(recordDiscard(p, 2, '9m').players[2].discards[0].order, 6);
  // Past what a draft holds, a kan records no turn rather than one the engine refuses.
  p.players[1].discards[0].order = MAX_ORDER - 1;
  assert.deepEqual([nextOrder(p), quadTurn(p)], [MAX_ORDER, undefined]);
});

test('a draft is asked for each number it lacks or holds out of range, in a sentence, before the engine is asked', () => {
  assert.equal(missingNumber(basic()), null);
  const said = change => { const p = basic(); change(p); return missingNumber(p); };
  // A field the player emptied is null, and so is one holding what the browser
  // cannot read, 25,000 or E1; it takes whatever number is typed.
  assert.equal(said(p => { p.counters = null; }), 'Enter the honba count in digits, 0 to 100');
  assert.equal(said(p => { p.counters = 1.5; }), 'Enter the honba count in digits, 0 to 100');
  assert.equal(said(p => { p.kyoku = null; }), 'Enter the hand number in digits, 1 to 4');
  assert.equal(said(p => { p.counters = -1; }), 'The honba count must be 0 to 100');
  assert.equal(said(p => { p.riichi_sticks = 101; }), 'The riichi bets must be 0 to 100');
  assert.equal(said(p => { p.kyoku = 0; }), 'The hand number must be 1 to 4');
  // The dealer has drawn by any decision; a guided hand starts before that.
  for (const wall of [-1, 70]) assert.equal(said(p => { p.wall = wall; }), 'The live wall count must be 0 to 69');
  assert.equal(said(p => { p.wall = null; }), 'Enter the live wall count in digits, 0 to 69');
  assert.equal(missingNumber({ ...basic(), wall: 70 }, 70), null);
  assert.equal(said(p => { p.round = 4; }), 'Choose the round wind');
  assert.equal(said(p => { p.players[1].score = null; }), "Enter South's points as digits alone, such as 25000");
  assert.equal(said(p => { p.players[1].score = 200100; }), "South's points must be -100,000 to 200,000");
  assert.equal(said(p => { p.players[1].score = -500; }), null, 'a score below nought is a score');
  // 25.000 and 25.300 as a number field reads them, and 30 for 30,000.
  for (const typed of [25, 25.3, 30, -12]) assert.equal(said(p => { p.players[1].score = typed; }), "South's points must be whole hundreds, typed as 25000");
  assert.equal(said(p => { p.players[2].discards = [{ tile: '1m', order: -1, drawn: false, riichi: false, claimed: false }]; }),
    "Give each of West's discards an order number from 0 to 399");
  assert.equal(said(p => { p.players[2].discards = [{ tile: '1m', order: null, drawn: false, riichi: false, claimed: false }]; }),
    "Give each of West's discards an order number from 0 to 399");
  assert.equal(said(p => { p.players[2].melds = [{ kind: 'pon', tile: '1m', from: 4 }]; }), "Choose who supplied each of West's called sets");
  // The engine's own answer to a count below nought is the deserialiser's.
  const negative = basic(); negative.counters = -1;
  assert.throws(() => new PhysicalAnalysis(negative), refusal => !/must be/.test(String(refusal)));
});

test('a second legal kan stays recordable without inventing another trained-policy weight', () => {
  const p = basic(); p.players[0].hand = parseTiles('1111m2222p3459s11z'); p.drawn = '9s';
  const choices = inspect(p, a => a.agent_choices());
  const kans = choices.filter(c => c.kind === 'concealed-kan');
  assert.equal(kans.length, 2);
  assert.equal(kans[0].index, 76);
  assert.equal(kans[1].index ?? null, null);
  const next = recordChoice(p, kans[1], choices);
  assert.equal(next.players[0].melds[0].tile, '2p');
});

test('a manually entered kan leads to a replacement win and ends ippatsu', () => {
  const p = basic();
  p.players[0].hand = parseTiles('345p456789s1z');
  p.players[0].melds = [{ kind: 'extended-kan', tile: '2m', from: 3 }];
  p.players[1].hand = parseTiles('456m123p123789s1z');
  p.players[1].riichi = 'riichi'; p.players[1].ippatsu = true;
  p.players[1].discards = [{ tile: '6z', order: 0, drawn: false, riichi: true, claimed: false }];
  p.indicators = ['7z']; p.drawn = null; p.first_turns = false;
  p.seat = 1; p.turn = 0; p.phase = 'call'; p.pending_kind = 'extended-kan'; p.pending = '2m';
  inspect(p, a => assert.ok(a.agent_choices().some(choice => choice.kind === 'pass')));
  const next = recordDraw(p, 0, '1z'); next.indicators.push('6z');
  assert.equal(next.after_quad, true);
  assert.equal(next.players[1].ippatsu, false);
  inspect(next, a => assert.ok(a.agent_choices().some(choice => choice.kind === 'tsumo')));
  next.after_quad = false;
  inspect(next, a => assert.equal(a.agent_choices().some(choice => choice.kind === 'tsumo'), false,
    'the open hand needs the replacement-draw yaku to win'));
});

test('the draw after an open kan entered in its own panel is known as the replacement, and the next one is not', () => {
  // South calls East's 9 characters without asking first, and enters the kan
  // in its panel; its win on the replacement has no other yaku.
  let p = emptyPosition();
  p.seat = 1; p.indicators = ['9p', '8p']; p.players[1].hand = parseTiles('456789p77s23s');
  p.players[2].riichi = 'riichi'; p.players[2].ippatsu = true;
  p = recordDiscard(p, 0, '9m');
  p.players[0].discards[0].claimed = true;
  p.players[1].melds = [{ kind: 'kan', tile: '9m', from: 3 }];
  p.players[2].riichi = 'none';
  const drawn = recordDraw(p, 1, '4s');
  assert.deepEqual([drawn.after_quad, drawn.players[2].ippatsu], [true, false]);
  inspect(drawn, a => assert.ok(a.agent_choices().some(choice => choice.kind === 'tsumo')));
  let next = recordDiscard(drawn, 1, '4s');
  for (const seat of [2, 3, 0]) next = recordDiscard(next, seat, '1z');
  assert.equal(recordDraw(next, 1, '4s').after_quad, false);
  // Nor is a draw of the seat that threw the tile, nor one after a pon.
  assert.equal(recordDraw({ ...p, players: p.players.map((player, seat) => (seat === 0 ? { ...player, hand: parseTiles('123m456p789s1123z') } : player)) }, 0, '4z').after_quad, false);
  p.players[1].melds[0].kind = 'pon';
  assert.equal(recordDraw(p, 1, '4s').after_quad, false);
});

test('at a table joined in mid-hand an ordinary draw is not taken for the replacement of a kan called long ago', () => {
  // South's kan and the 9 characters it took are typed in, as Trained AI asks
  // for them; what South has thrown since is left out. The hand has no yaku.
  const p = emptyPosition();
  Object.assign(p, { seat: 1, turn: 1, wall: 31, wall_counted: false, indicators: ['9p', '8p'] });
  p.players[1].hand = parseTiles('456789p77s23s'); p.players[1].melds = [{ kind: 'kan', tile: '9m', from: 3 }];
  addPastDiscard(p, 0, '9m'); p.players[0].discards[0].claimed = true;
  const drawn = recordDraw(p, 1, '4s');
  assert.equal(drawn.after_quad, false);
  inspect(drawn, a => assert.ok(!a.agent_choices().some(choice => choice.kind === 'tsumo')));
  // Nor while a tile is on offer that is not in its river yet.
  assert.equal(recordDraw({ ...p, phase: 'call', turn: 3, pending: '1z' }, 1, '4s').after_quad, false);
});

test('watch uses the retained choice, asks the network for its trained seats, and finishes hands', async () => {
  // The trained seats hesitate wherever they have a choice, so each such
  // question is asked again: of the renamed game, the engine's own, with
  // Mortal's moves renamed, answered here as the plain answer renamed, which
  // leaves the mean the plain answer.
  let asked = 0, again = 0, hesitant = null;
  const w = new WatchSession(Game, 287, ['beginner', 'full', 'full', 'club'], {
    ai: async (...args) => {
      assert.equal(args.length, 3, 'one network: no model is named');
      const pending = w.match.pendingOpponent;
      assert.notEqual(pending?.position, 'Left', 'the Club seat plays without the network');
      asked++;
      const [planes, mask] = args;
      if (hesitant) {
        const plain = hesitant;
        hesitant = null; again++;
        assert.deepEqual(Array.from(mask, Number), swapMoves(plain.mask), 'the renamed game\'s moves are the game\'s renamed');
        assert.equal(renamingFault(plain.planes, planes), null, 'the renamed game\'s planes');
        return { action: MOVES[plain.answer.action], weights: swapMoves(plain.answer.weights) };
      }
      const action = pick(mask), open = Array.from(mask).filter(Boolean).length;
      const answer = { action, weights: Array.from(mask, (allowed, move) => (!allowed ? 0 : move === action ? (open > 1 ? 0.6 : 1) : 0.4 / (open - 1))) };
      if (open > 1) hesitant = { planes: Float32Array.from(planes), mask: Array.from(mask, Number), answer };
      return answer;
    }, evaluate: builtin,
  });
  try {
    await w.prepare();
    let decisions = 0, calls = 0;
    while (w.match.view.hands_played < 2 && !w.match.over && decisions++ < 500) {
      if (w.match.view.phase === 'over') { assert.equal(await w.step(), true); continue; }
      const choice = { ...w.analysis.choice }, before = w.match.commands.length;
      if (w.match.view.phase === 'call') calls++;
      assert.equal(await w.step(), true, w.failure);
      assert.deepEqual(w.match.commands[before], { type: 'choose', kind: choice.kind, tile: choice.tile ?? null });
    }
    assert.ok(decisions < 500 && decisions > 1); assert.ok(calls > 0);
    assert.ok(asked > 0, 'the trained seats asked the network');
    assert.ok(again > 0 && hesitant === null, `every hesitant question was asked again: ${again} of ${asked}`);
  } finally { w.dispose(); }
});

test('watch plays an explicitly chosen legal alternative and rejects stale or illegal choices', async () => {
  const w = new WatchSession(Game, 31, ['club', 'club', 'club', 'club'], { evaluate: builtin });
  try {
    await w.prepare();
    const analysis = w.analysis, before = w.match.commands.length;
    const alternative = analysis.choices.find(c => c.kind === 'discard' && c.tile !== analysis.choice.tile);
    assert.ok(alternative);
    assert.equal(await w.choose(null, analysis), false);
    assert.equal(await w.choose({ kind: 'tsumo' }, analysis), false);
    assert.equal(await w.choose(alternative, { ...analysis }), false);
    assert.equal(w.match.commands.length, before);
    assert.equal(await w.choose(alternative, analysis), true, w.failure);
    assert.deepEqual(w.match.commands[before], { type: 'choose', kind: alternative.kind, tile: alternative.tile });
    const after = w.match.commands.length;
    assert.equal(await w.choose(alternative, analysis), false, 'old confirmations cannot play the next turn');
    assert.equal(w.match.commands.length, after);
  } finally { w.dispose(); }
});

test('a disposed watcher cannot apply a late recommendation or run its autoplay timer', async () => {
  let resolve;
  const w = new WatchSession(Game, 1, ['club', 'club', 'club', 'club'], { evaluate: () => new Promise(done => { resolve = done; }) });
  const pending = w.prepare();
  await new Promise(done => setImmediate(done));
  const commands = w.match.commands.length;
  w.setAutoplay(true); w.dispose(); resolve({ choice: { kind: 'discard', tile: '1m' } });
  assert.equal(await pending, false);
  assert.equal(w.match.commands.length, commands);
  assert.equal(w.analysis, null);
  assert.equal(await w.step(), false);
});

test('physical chii matching accepts every equivalent meld order without changing history', () => {
  const orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  for (const order of orders) {
    const p = emptyPosition();
    Object.assign(p, { seat: 1, turn: 1, wall: 50, indicators: ['7z'], drawn: '5z', first_turns: false });
    p.players[1].hand = parseTiles('111s55z');
    p.players[1].melds = order.map(i => ({ kind: 'chii', tile: ['1p', '1m', '3m'][i], from: 3 }));
    p.players[0].discards = ['1p', '3m', '5m'].map((tile, i) => ({
      tile, order: 4 * i, drawn: true, riichi: false, claimed: true,
    }));
    const original = structuredClone(p);
    inspect(p, a => assert.ok(a.agent_choices().some(choice => choice.kind === 'discard')));
    assert.deepEqual(p, original);
    const duplicate = structuredClone(p);
    duplicate.players[0].discards.push({ ...duplicate.players[0].discards[0], order: 12 });
    assert.throws(() => new PhysicalAnalysis(duplicate), /needs a called set/);
    const wrongSource = structuredClone(p);
    wrongSource.players[2].discards = wrongSource.players[0].discards;
    wrongSource.players[0].discards = [];
    assert.throws(() => new PhysicalAnalysis(wrongSource), /needs a called set/);
  }
});

test('autoplay waits at the end of a hand until the watcher deals the next one', async () => {
  const w = new WatchSession(Game, 287, ['club', 'club', 'club', 'club'], { evaluate: builtin, delay: 0 });
  try {
    await w.prepare();
    w.setAutoplay(true);
    // Run the hand out under autoplay, which must stop when it ends.
    for (let turn = 0; turn < 400 && w.match.view.phase !== 'over' && !w.match.over; turn++) {
      await w.step();
    }
    assert.equal(w.match.view.phase, 'over', 'the hand ended');
    assert.equal(w.waitingOnHandEnd, true, 'autoplay is holding at the result');
    assert.equal(w.timer, null, 'and has scheduled nothing');
    w.schedule();
    assert.equal(w.timer, null, 'scheduling again keeps the hold');
    // The watcher deals it themselves; autoplay resumes for the next hand.
    await w.step();
    assert.equal(w.waitingOnHandEnd, false);
    // Turned off, autoplay carries straight on through a finished hand.
    w.setPauseAtHandEnd(false);
    for (let turn = 0; turn < 400 && w.match.view.phase !== 'over' && !w.match.over; turn++) {
      await w.step();
    }
    if (!w.match.over) {
      assert.equal(w.waitingOnHandEnd, false, 'nothing holds it now');
      assert.notEqual(w.timer, null, 'the next hand is already scheduled');
    }
  } finally {
    w.dispose();
  }
});
