import test from 'node:test';
import assert from 'node:assert/strict';
import { emptyGuided, guidedEvent, editGuided, undoGuided, parseGuided, GUIDED_FORMAT } from '../src/lib/guided-game.js';
import { parseTiles } from '../src/lib/physical-position.js';

// These tests exercise the ledger boundary, not scoring. Actual Rust/WASM
// scoring fixtures live in guided-settlement.test.js.
function beforeRon() {
  const g = emptyGuided(), p = g.state.position;
  p.seat = 3; p.turn = 0; p.phase = 'call'; p.wall = 50; p.first_turns = false;
  p.indicators = ['7z']; p.pending = '2z';
  p.players[3].hand = parseTiles('123m456p789s1112z');
  p.players[0].discards = [{ tile: '2z', order: 0, riichi: false, claimed: false, drawn: false }];
  g.state.stage = 'decision'; g.state.opening = [30000, 30000, 30000, 30000];
  return g;
}
const ron = g => guidedEvent(g, { type: 'choice', choice: { kind: 'ron' }, choices: [{ kind: 'ron' }] });
function result() {
  return { kind: 'ron', before: [30000,30000,30000,30000], after: [28700,30000,30000,31300],
    deltas: [-1300,0,0,1300], sticks_before: 0, sticks_after: 0, repeat: false, next_counters: 0,
    refunded_riichi: null, tenpai: [], winners: [{ seat: 3, winning_tile: '2z', hand: parseTiles('123m456p789s11122z'),
      han: 1, fu: 40, yaku: [{ name: 'Round Wind Triplet', han: 1, yakuman: false }],
      dora: 0, ura_dora: 0, indicators: ['7z'], ura_indicators: [], limit: null, hand_payment: 1300,
      fu_detail: [['Base', 20], ['Concealed ron', 10], ['Set of 1z', 8], ['Wait', 2]] }] };
}
const settle = (g, score = result) => guidedEvent(g, { type: 'settle', input: { winners: [3] } }, undefined, score);

test('ron retains the actionable scoring position and waits for settlement', () => {
  const g = beforeRon(), ended = ron(g);
  assert.equal(ended.state.stage, 'over');
  assert.equal(ended.state.position.phase, 'over');
  assert.equal(ended.state.ending.position.phase, 'call');
  assert.equal(ended.state.ending.position.pending, '2z');
  assert.deepEqual(ended.state.position.players.map(p => p.score), [30000,30000,30000,30000]);
  assert.deepEqual(undoGuided(ended), g);
  assert.throws(() => guidedEvent(ended, { type: 'next-hand', repeat: false }), /settlement first/);
});

test('settlement applies the engine ledger once and saves the whole-hand changes', () => {
  const ended = ron(beforeRon()), paid = settle(ended);
  assert.deepEqual(paid.state.position.players.map(p => p.score), result().after);
  assert.deepEqual(paid.state.settlement.hand_deltas, result().deltas);
  assert.equal(paid.state.position.riichi_sticks, 0);
  assert.throws(() => settle(paid), /already been settled/);
  assert.deepEqual(undoGuided(paid), ended);
  assert.deepEqual(undoGuided(settle(undoGuided(paid))), ended);
});

test('a failed or missing scorer changes neither the ledger nor history', () => {
  const ended = ron(beforeRon()), copy = structuredClone(ended);
  assert.throws(() => settle(ended, () => { throw new Error('No yaku'); }), /No yaku/);
  assert.throws(() => guidedEvent(ended, { type: 'settle' }), /not ready/);
  assert.deepEqual(ended, copy);
});

test('unbalanced, stale, or malformed results fail closed', () => {
  const ended = ron(beforeRon());
  for (const change of [r => { r.after[0]++; }, r => { r.deltas[3]++; },
    r => { r.before[0]++; }, r => { r.sticks_after = 1; }, r => { r.next_counters = 1; },
    r => { r.winners = []; }, r => { r.winners[0].yaku = []; }]) {
    const r = result(); change(r);
    assert.throws(() => settle(ended, () => r), /invalid/);
  }
  assert.deepEqual(ended.state.position.players.map(p => p.score), result().before);
});

test('next hand rotates settled balances and cannot override dealer continuation', () => {
  const paid = settle(ron(beforeRon()));
  assert.throws(() => guidedEvent(paid, { type: 'next-hand', repeat: true }), /continuation/);
  const next = guidedEvent(paid, { type: 'next-hand', repeat: false });
  assert.deepEqual(next.state.position.players.map(p => p.score), [30000,30000,31300,28700]);
  assert.equal(next.state.position.seat, 2);
  assert.equal(next.state.position.riichi_sticks, 0);
  assert.equal(next.state.ending, undefined);
  assert.deepEqual(undoGuided(next), paid);
});

test("what a result's form holds is kept with the game until the hand is settled, and nothing else of a scored table may change", () => {
  const ended = ron(beforeRon());
  const draft = { selected: [false, false, false, true], tenpai: [false, false, false, false], hands: [[], parseTiles('123m'), [], []],
    winning: [], ura: ['6z'], confirmed: true };
  const typed = editGuided(ended, s => { s.draft = draft; });
  assert.deepEqual(typed.state.draft, draft);
  assert.equal(typed.past.length, ended.past.length, 'typing is no step to undo');
  // It comes back from a save as it was typed, a reload's read.
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(typed), result), typed);
  // The adviser may still change beside it; the scored table may not.
  assert.deepEqual(editGuided(typed, s => { s.agent = 'club'; }).state.draft, draft);
  assert.throws(() => editGuided(typed, s => { s.position.players[0].score = 1; }), /Undo the hand result/);
  // A draft of another shape is not kept; read back, the game loads without it.
  for (const bad of [{ ...draft, hands: [[], ['9z'], [], []] }, { ...draft, selected: [true] }, { ...draft, confirmed: 'yes' },
    { ...draft, ura: Array(6).fill('1m') }, { ...draft, winning: ['1m', '2m'] }]) {
    assert.throws(() => editGuided(ended, s => { s.draft = bad; }), /no result form/);
    assert.deepEqual(parseGuided(GUIDED_FORMAT.encode({ ...typed, state: { ...typed.state, draft: bad } })), ended);
  }
  // Settled, the hand keeps the input it was settled from and lets the draft
  // go; Undo brings the form back as it was typed.
  const paid = settle(typed);
  assert.equal(paid.state.draft, undefined);
  assert.deepEqual(undoGuided(paid), typed);
  assert.equal(guidedEvent(paid, { type: 'next-hand', repeat: false }).state.draft, undefined);
  // Only a scored result not yet settled has a form to keep.
  assert.throws(() => editGuided(paid, s => { s.draft = draft; }), /no result form/);
  assert.throws(() => editGuided(beforeRon(), s => { s.draft = draft; }), /no result form/);
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode({ ...paid, state: { ...paid.state, draft } }), result), paid);
  const manual = guidedEvent(beforeRon(), { type: 'finish', result: 'Other hand end', kind: 'manual' });
  assert.throws(() => editGuided(manual, s => { s.draft = draft; }), /no result form/);
  // The same result again, after Undo, gets its form back, from a save too;
  // another winner's starts a new one, as does a win after a move played on.
  const undone = undoGuided(typed);
  assert.deepEqual(ron(undone).state.draft, draft);
  assert.deepEqual(ron(parseGuided(GUIDED_FORMAT.encode(undone), result)).state.draft, draft);
  assert.equal(ron(undone).state.kept, undefined);
  assert.equal(guidedEvent(undone, { type: 'finish', kind: 'ron', result: 'Ron', winner: 2 }).state.draft, undefined);
  const further = undoGuided(undone);
  assert.deepEqual(further.state.kept?.draft, draft, 'a second Undo keeps it');
  assert.equal(parseGuided(GUIDED_FORMAT.encode({ ...undone, state: { ...undone.state, kept: { hand: 'x' } } }), result).state.kept, undefined, 'a kept form that does not fit is dropped');
});

test('a starting hand typed before the seat was put right is there again', () => {
  let g = editGuided(emptyGuided(), s => { s.position.seat = 1; });
  g = guidedEvent(g, { type: 'setup' });
  const hand = ['1m', '2m', '3m'];
  g = undoGuided(editGuided(g, s => { s.position.players[1].hand = hand; }));
  g = guidedEvent(editGuided(g, s => { s.position.seat = 2; }), { type: 'setup' });
  assert.deepEqual(g.state.position.players.map(player => player.hand), [[], [], hand, []]);
});

test('a draft an older build leaves behind costs the draft, never the game, in the state and in each past one', () => {
  const draft = { selected: [false, false, false, true], tenpai: [false, false, false, false], hands: [[], [], [], []],
    winning: [], ura: [], confirmed: false };
  const ended = ron(beforeRon()), typed = editGuided(ended, s => { s.draft = draft; });
  // An older build settles and moves on without deleting the draft.
  const paid = settle(typed), next = guidedEvent(paid, { type: 'next-hand', repeat: false });
  const stray = {
    'beside a settlement': { ...paid, state: { ...paid.state, draft } },
    'after the next hand': { ...next, state: { ...next.state, draft } },
    'malformed': { ...typed, state: { ...typed.state, draft: { ...draft, hands: 'none' } } },
    'beside a manual result': (g => ({ ...g, state: { ...g.state, draft } }))(guidedEvent(beforeRon(), { type: 'finish', result: 'Other hand end', kind: 'manual' })),
  };
  const clean = { 'beside a settlement': paid, 'after the next hand': next, 'malformed': ended };
  for (const [name, game] of Object.entries(stray)) {
    const read = parseGuided(GUIDED_FORMAT.encode(game), result);
    assert.ok(read, `${name}: the game loads`);
    assert.equal(Object.hasOwn(read.state, 'draft'), false, `${name}: without the draft`);
    if (clean[name]) assert.deepEqual(read.state, clean[name].state, name);
  }
  // The same drafts in a past state, the thirty kept for Undo.
  for (const name of ['beside a settlement', 'after the next hand', 'malformed']) {
    const game = structuredClone(next);
    game.past = [...game.past, { state: structuredClone(stray[name].state), logLength: 0 }];
    const read = parseGuided(GUIDED_FORMAT.encode(game), result);
    assert.ok(read, `past ${name}: the game loads`);
    assert.equal(Object.hasOwn(read.past.at(-1).state, 'draft'), false, `past ${name}: without the draft`);
    // The typed form's own snapshot, earlier in the same list, keeps its draft.
    assert.deepEqual(read.past.find(e => e.state.draft)?.state.draft, draft);
    assert.deepEqual(read.state, next.state);
  }
  // A draft that fits is still read back, in the state and in a past one.
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(typed), result).state.draft, draft);
  assert.deepEqual(undoGuided(parseGuided(GUIDED_FORMAT.encode(paid), result)).state.draft, draft);
});

test('settled results survive reload without paying again, including undo snapshots', () => {
  const paid = settle(ron(beforeRon()));
  const restored = parseGuided(GUIDED_FORMAT.encode(paid), result);
  assert.deepEqual(restored, paid);
  assert.throws(() => settle(restored), /already been settled/);
  const next = guidedEvent(paid, { type: 'next-hand', repeat: false });
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(next), result), next);
});

test('altered saved yaku and balanced but incorrect payments are taken back to the unsettled result on engine verification', () => {
  for (const mutate of [r => { r.winners[0].yaku[0].name = 'Invented'; }, r => {
    r.after[0] -= 100; r.after[3] += 100; r.deltas[0] -= 100; r.deltas[3] += 100;
  }]) {
    const paid = settle(ron(beforeRon()));
    mutate(paid.state.settlement);
    paid.state.settlement.hand_deltas = paid.state.settlement.deltas;
    paid.state.position.players.forEach((p, i) => { p.score = paid.state.settlement.after[i]; });
    assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(paid), result), ron(beforeRon()));
    // Without the step it was settled from there is nothing to go back to.
    assert.equal(parseGuided(GUIDED_FORMAT.encode({ ...paid, past: [] }), result), null);
  }
});

test('a hand settled by a version that scored or named anything otherwise costs its undo steps, never the running game', () => {
  const ended = ron(beforeRon()), paid = settle(ended);
  const next = guidedEvent(paid, { type: 'next-hand', repeat: false }), running = guidedEvent(next, { type: 'setup' });
  const last = beforeRon(); Object.assign(last.state.position, { round: 1, kyoku: 4 });
  const over = guidedEvent(settle(ron(last)), { type: 'next-hand', repeat: false });
  const renamed = () => { const r = result(); r.winners[0].yaku[0].name = 'Prevailing Wind Triplet'; return r; };
  const mended = () => { const r = result(); r.after[0] -= 300; r.after[3] += 300; r.deltas[0] -= 300; r.deltas[3] += 300; r.winners[0].hand_payment += 300; return r; };
  for (const [name, scorer] of [['a yaku renamed', renamed], ['a payment mended', mended], ['a refusal', () => { throw new Error('Not a legal ron'); }]]) {
    const read = game => parseGuided(GUIDED_FORMAT.encode(game), scorer);
    // The steps of the new hand are still there to undo, and none before it.
    assert.deepEqual(read(running), { ...running, past: running.past.slice(-1) }, name);
    assert.deepEqual(undoGuided(read(running)).state, next.state, name);
    assert.deepEqual(read(next), { ...next, past: [] }, name);
    // Nor the final standings.
    assert.deepEqual(read(over), { ...over, past: [] }, name);
    assert.equal(read(over).state.stage, 'finished', name);
    // The settled result itself is its form again, with the points from before.
    assert.deepEqual(read(paid), ended, name);
  }
  assert.deepEqual(settle(parseGuided(GUIDED_FORMAT.encode(paid), mended), mended).state.position.players.map(p => p.score), mended().after);
  // Every other step is kept, a settlement this version does bear out among them.
  assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(running), result), running);
});

test('scored and pending tables cannot be manually edited; adviser selection remains available', () => {
  for (const g of [ron(beforeRon()), settle(ron(beforeRon()))]) {
    assert.throws(() => editGuided(g, s => { s.position.players[0].score = 1; }), /Undo/);
    assert.throws(() => editGuided(g, s => { s.ending.position.counters++; }), /Undo/);
    assert.equal(editGuided(g, s => { s.agent = 'beginner'; }).state.agent, 'beginner');
  }
});

test('automatic exhaustion retains the final discard before clearing the display position', () => {
  let g = beforeRon(); g.state.position.wall = 0; g.state.stage = 'responses';
  g = guidedEvent(g, { type: 'continue' });
  assert.equal(g.state.ending.kind, 'draw');
  assert.equal(g.state.ending.position.pending, '2z');
  assert.equal(g.state.ending.position.turn, 0);
  assert.equal(g.state.ending.position.wall, 0);
  assert.equal(g.state.stage, 'over');
  assert.throws(() => guidedEvent(g, { type: 'next-hand', repeat: false }), /settlement first/);
});

test('legacy manually settled saves stay manual and are never paid again', () => {
  const g = beforeRon(); g.state.stage = 'over'; g.state.position.phase = 'over'; g.state.result = 'Old hand';
  g.state.position.players[3].score = 31300;
  const read = parseGuided(GUIDED_FORMAT.encode(g), () => { throw new Error('Must not rescore a legacy hand'); });
  assert.deepEqual(read, g);
  assert.equal(guidedEvent(read, { type: 'next-hand', repeat: false }).state.position.players[2].score, 31300);
});

test('manual adjudication remains explicitly separate from automatic scoring', () => {
  let g = guidedEvent(beforeRon(), { type: 'finish', kind: 'manual', result: 'Other hand end' });
  g = editGuided(g, s => { s.position.players[0].score = 25000; });
  assert.throws(() => settle(g), /manual table settlement/);
  assert.equal(guidedEvent(g, { type: 'next-hand', repeat: true }).state.position.players[0].score, 25000);
});

test('after a hand ended by hand the next one has the honba entered, whoever deals it', () => {
  const table = beforeRon(); table.state.position.counters = 2;
  const ended = guidedEvent(table, { type: 'finish', kind: 'manual', result: 'Other hand end' });
  const dealt = (g, repeat) => guidedEvent(g, { type: 'next-hand', repeat }).state.position;
  for (const repeat of [true, false]) {
    // Left as it is, as after a chombo (EMA 3.4.6), the count stays.
    assert.deepEqual([dealt(ended, repeat).counters, dealt(ended, repeat).kyoku], [2, repeat ? 1 : 2]);
    // A draw entered by hand adds one, another player's win clears them.
    for (const entered of [3, 0]) assert.equal(dealt(editGuided(ended, s => { s.position.counters = entered; }), repeat).counters, entered);
  }
  assert.throws(() => dealt(editGuided(ended, s => { s.position.counters = null; }), false), /Enter the honba count/);
  assert.throws(() => dealt(editGuided(ended, s => { s.position.counters = -1; }), false), /honba count must be 0 to 100/);
  // A scored hand's own count stands, and is not the player's to enter.
  const paid = settle(ron(table), () => ({ ...result(), after: [28100, 30000, 30000, 31900], deltas: [-1900, 0, 0, 1900] }));
  assert.equal(dealt(paid, false).counters, 0);
  assert.throws(() => editGuided(paid, s => { s.position.counters = 5; }), /Undo the hand result/);
});

test('invalid winner timing and premature exhaustive draws are refused', () => {
  const g = beforeRon();
  assert.throws(() => guidedEvent(g, { type: 'finish', kind: 'ron', result: 'Ron', winner: 0 }), /another player/);
  assert.throws(() => guidedEvent(g, { type: 'finish', kind: 'tsumo', result: 'Tsumo', winner: 3 }), /actual draw/);
  assert.throws(() => guidedEvent(g, { type: 'finish', kind: 'draw', result: 'Exhaustive draw' }), /final discard/);
  // Each in the way of the prompt it is said at.
  const said = (change, event) => { try { guidedEvent(editGuided(g, change), { type: 'finish', result: 'Tsumo', kind: 'tsumo', ...event }); } catch (error) { return error.message; } };
  assert.equal(said(() => {}, { winner: 3 }), 'Answer East’s discard first: the actual draw comes after it');
  assert.equal(said(s => { s.stage = 'indicator'; }, { winner: 3 }), 'Enter the new dora indicator first');
  const drawing = s => { s.stage = 'turn'; s.nextSeat = 1; s.needsDraw = true; s.position.phase = 'draw'; s.position.pending = null; };
  assert.equal(said(drawing, { winner: 3 }), 'It is South’s turn: choose the winner again');
  assert.equal(said(s => { drawing(s); s.needsDraw = false; }, { winner: 1 }), 'There is no draw after a called set');
  assert.equal(said(drawing, { kind: 'ron', winner: 3 }), 'Enter the tile it was called on first, or undo back to it');
});

test('a result not yet settled can be ended by hand, on the table before it', () => {
  const table = beforeRon(), ended = ron(table), manual = guidedEvent(ended, { type: 'finish', kind: 'manual', result: 'Other hand end' });
  assert.equal(manual.state.ending.kind, 'manual');
  assert.deepEqual(manual.state.ending.position, table.state.position);
  assert.ok(parseGuided(GUIDED_FORMAT.encode(manual), result));
  assert.equal(guidedEvent(editGuided(manual, s => { s.position.players[0].score = 22000; }), { type: 'next-hand', repeat: true }).state.position.players[0].score, 22000);
  assert.throws(() => guidedEvent(settle(ended), { type: 'finish', kind: 'manual', result: 'Other hand end' }), /./, 'a settled one stands');
  assert.throws(() => guidedEvent(ended, { type: 'finish', kind: 'draw', result: 'Exhaustive draw' }), /./);
});

function attributedResult() {
  const r = result(), w = r.winners[0];
  w.hand.splice(w.hand.lastIndexOf(w.winning_tile), 1);
  w.scoring = { sets: [], pair: null };
  w.yaku[0] = { ...w.yaku[0], id: 'YakuhaiRoundWind', tile: '1z' };
  return r;
}
test('old settled presentation migrates only after exact ledger verification, including undo', () => {
  const old = settle(ron(beforeRon()));
  const original = GUIDED_FORMAT.encode(old);
  const read = parseGuided(original, attributedResult);
  assert.ok(read);
  assert.deepEqual(read.state.settlement.winners, attributedResult().winners);
  assert.deepEqual(read.state.position, old.state.position);
  assert.deepEqual(read.log, old.log);
  assert.throws(() => settle(read), /already been settled/);
  const next = guidedEvent(old, { type: 'next-hand', repeat: false });
  const resumed = parseGuided(GUIDED_FORMAT.encode(next), attributedResult);
  assert.deepEqual(undoGuided(resumed).state.settlement.winners, attributedResult().winners);
  assert.equal(GUIDED_FORMAT.encode(old), original, 'reading does not mutate the caller or stored bytes');
});
test('presentation migration rejects changed tiles, yaku, payments and partially modern metadata', () => {
  for (const mutate of [w => { w.hand[0] = '9m'; }, w => { w.yaku[0].han++; },
    w => { w.hand_payment++; }, w => { w.scoring = null; }, w => { w.yaku[0].id = 'Invented'; }]) {
    const paid = settle(ron(beforeRon()));
    mutate(paid.state.settlement.winners[0]);
    assert.deepEqual(parseGuided(GUIDED_FORMAT.encode(paid), attributedResult), ron(beforeRon()));
  }
});
