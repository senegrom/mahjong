import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import init, { Game, review_facts } from '../src/wasm/riichi.js';
import { render } from 'svelte/server';
import { MatchSession } from '../src/lib/session.js';
import { analyzeDiscards, handDistance, isFuriten } from '../src/lib/ui.js';
import { componentLoader } from './fixtures/load-component.js';
import { text } from './fixtures/markup-text.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });
const opening = [['discard','6p'], ['discard','9s'], ['discard','8s'], ['discard','7p'],
  ['chii','4m'], ['discard','4z'], ['chii','2m'], ['discard','6z']];
function make(seed, commands = []) {
  const m = new MatchSession(Game, seed, 'club');
  m.advance(false);
  for (const [kind, tile] of commands) {
    m.apply({ type: 'choose', kind, tile });
    m.advance(false);
  }
  return m;
}

test('readiness and selected waits are computed once per distinct legal discard', () => {
  const calls = [];
  const expected = { shanten: 0, waits: ['6z'], waits_left: [3] };
  const engine = { discard_hint(tile) { calls.push(tile); return expected; } };
  const hints = analyzeDiscards(engine, [
    { kind: 'discard', tile: '2z' }, { kind: 'discard', tile: '2z' },
    { kind: 'riichi', tile: '2z' }, { kind: 'ron' }, { kind: 'pass' },
  ]);
  assert.deepEqual(calls, ['2z']);
  assert.equal(hints.get('2z'), expected);
  assert.equal(hints.get('2z'), expected); // Selection reads the cache, not the engine.
  assert.deepEqual(calls, ['2z']);
  assert.equal(analyzeDiscards(null).size, 0);
  assert.equal(analyzeDiscards(engine, []).size, 0);
});

test('different selections in the same seven-pairs hand produce different exact waits', () => {
  const m = make(81, [['discard','9s'], ['discard','5z']]);
  try {
    const saved = JSON.stringify(m.snapshot());
    const hints = analyzeDiscards(m.engine, m.choices);
    assert.deepEqual(hints.get('2z'), { shanten: 0, waits: ['6z'], waits_left: [3] });
    assert.deepEqual(hints.get('6z'), { shanten: 0, waits: ['2z'], waits_left: [3] });
    assert.equal(hints.get('7m').shanten, 1);
    assert.deepEqual(hints.get('7m').waits, []);
    assert.equal(JSON.stringify(m.snapshot()), saved);
  } finally { m.dispose(); }
});

test('each border describes the actual hand after discarding, not the current 14-tile shanten', () => {
  for (const [seed, commands] of [[11, []], [81, [['discard','9s'], ['discard','5z']]], [1, opening]]) {
    const m = make(seed, commands);
    try {
      const saved = JSON.stringify(m.snapshot());
      for (const [tile, hint] of analyzeDiscards(m.engine, m.choices)) {
        const copy = MatchSession.restore(Game, saved);
        try {
          copy.engine.choose('discard', tile); // Do not draw or play opponents yet.
          assert.equal(hint.shanten, copy.view.shanten);
          assert.deepEqual(hint.waits, copy.view.waits);
          assert.deepEqual(hint.waits_left, copy.view.waits_left);
        } finally { copy.dispose(); }
      }
      assert.equal(JSON.stringify(m.snapshot()), saved);
    } finally { m.dispose(); }
  }
});

test('open hands can be gold-ready without any riichi action', () => {
  const m = make(1, opening);
  try {
    assert.equal(m.view.seats[0].melds.length, 2);
    assert.ok(!m.choices.some(c => c.kind === 'riichi'));
    const hints = analyzeDiscards(m.engine, m.choices);
    // Two 2m are in sight: one in the player's own 2-3-4m chii (from the hand;
    // the claimed tile was the 3m) and one in the right-hand player's pond.
    assert.deepEqual(hints.get('7z'), { shanten: 0, waits: ['2m'], waits_left: [2] });
    assert.equal(hints.get('1m').shanten, 1);
  } finally { m.dispose(); }
});

test('post-call restrictions and riichi do not produce hints for forbidden discards', () => {
  const afterCall = make(1, opening.slice(0, 7));
  try {
    assert.ok(afterCall.view.seats[0].hand.includes('3m'));
    const hints = analyzeDiscards(afterCall.engine, afterCall.choices);
    assert.ok(!hints.has('3m')); // Swap-calling is forbidden.
    assert.equal(hints.get('6z').shanten, 1);
    assert.equal(hints.get('1p').shanten, 2);
  } finally { afterCall.dispose(); }
  const riichi = make(31, [['riichi','8m']]);
  try {
    const hints = analyzeDiscards(riichi.engine, riichi.choices);
    assert.deepEqual([...hints.keys()], ['2z']);
    assert.equal(hints.get('2z').shanten, 0);
  } finally { riichi.dispose(); }
});

/** A recorded game: the discards by their tile, and the other choices as they were made. */
function recorded(seed, choices) {
  const m = new MatchSession(Game, seed, 'club', { formerClub: true });
  m.advance(false);
  for (const choice of choices.split(' ')) {
    const [kind, tile = null] = choice.includes(':') ? choice.split(':') : ['pon', 'pass', 'next'].includes(choice) ? [choice] : ['discard', choice];
    m.apply(kind === 'next' ? { type: 'next' } : { type: 'choose', kind, tile });
    m.advance(false);
  }
  return m;
}
/** The line under the hand and the gold rings in it, drawn as Play draws them. */
async function shown(m, props = {}) {
  const discardChoices = m.choices.filter(c => c.kind === 'discard');
  const { body } = render(await componentLoader()('app/PlayerHand.svelte'), { props: { view: m.view, engine: m.engine, closed: false, hints: true, busy: false, blocked: false,
    discardChoices, confirmDiscards: false, picked: null, selected: null, canDiscard: tile => discardChoices.some(c => c.tile === tile), selectTile() {}, syncHandFocus() {}, ...props } });
  return { line: text(/<span class="hint[^"]*">([^]*?)<\/span>/.exec(body)[1]), gold: [...body.matchAll(/data-tile="(\w+)"[^>]*data-readiness="ready"/g)].map(([, tile]) => tile) };
}

test('a hand that only a fifth copy of a tile would complete is one tile from a wait, not a ready hand', async () => {
  // Three pons and 5 circles, 7 bamboo and three green dragons: thrown, the 7 bamboo leaves only a fifth 5 circles to wait for.
  const m = recorded(940005, '4m 9p 6s 8m 7p pon 2p 8s 2m 5s pon 1s 6z 7z pon');
  try {
    assert.deepEqual(m.engine.discard_hint('7s'), { shanten: 0, waits: [], waits_left: [] }, 'the shape of a ready hand');
    const hints = analyzeDiscards(m.engine, m.choices);
    assert.deepEqual(hints.get('7s'), { shanten: 1, waits: [], waits_left: [] });
    assert.equal(m.view.shanten, 0);
    assert.equal(handDistance(m.view, hints), 1, 'no discard leaves a wait');
    assert.deepEqual(await shown(m), { line: '1 tile from a wait', gold: [] });
    // A turn drawn without hints, as a review draws it, cannot tell.
    assert.equal(handDistance(m.view, new Map()), 0);
  } finally { m.dispose(); }
  // Four west winds, one just drawn, and 2-2-2-3 bamboo: the west wind leaves a wait, the 3 bamboo none.
  const quad = recorded(940002, '9p 7z 8m chii:3m 4z chii:5p 8p 6p 2z 4z 7p 5s 6p 4p 5s');
  try {
    const hints = analyzeDiscards(quad.engine, quad.choices), three = quad.view.seats[0].hand.indexOf('3s');
    assert.deepEqual([hints.get('3z').shanten, hints.get('3s').shanten], [0, 1]);
    assert.equal(handDistance(quad.view, hints), 0);
    assert.equal(handDistance(quad.view, hints, hints.get('3s')), 1);
    const marked = await shown(quad, { picked: three });
    assert.deepEqual([marked.line, [...new Set(marked.gold)]], ['After discarding 3 bamboo: 1 tile from a wait', ['3z']]);
    // Thrown, and then every tile drawn, to a draw at which the hand pays for not waiting: with each tile drawn a west wind
    // could go and leave a wait on it, and between the turns there is none.
    for (let tile = '3s'; tile; tile = quad.view.seats[0].drawn) {
      quad.apply({ type: 'choose', kind: 'discard', tile }); quad.advance(false);
      const view = quad.view, me = view.seats[0];
      assert.deepEqual([view.shanten, view.waits], [0, []]);
      assert.equal((await shown(quad)).line, view.phase === 'over' ? '1 tile from a wait' : 'Ready hand');
      assert.equal(handDistance({ ...view, seats: [{ ...me, drawn: null }] }, new Map()), 1);
    }
    assert.deepEqual([quad.view.outcome.tenpai, quad.view.outcome.changes[0]], [['east'], -1000]);
    // The notes of those turns say it, and how much would have brought a wait; so do the facts the game's review reads.
    const notes = quad.engine.review(), dead = notes.length - 5;
    for (const [at, note] of notes.entries()) {
      if (at < dead) continue;
      assert.deepEqual([note.shanten_played, note.shanten_advised], [1, 0], note.played);
      assert.ok(note.acceptance_played > 40, `${note.played}: ${note.acceptance_played}`);
      const facts = review_facts(quad.engine.review_position(at)).discards.find(entry => entry.tile === note.played_tile);
      assert.deepEqual([facts.shanten, facts.forms.regular, facts.acceptance], [1, 1, note.acceptance_played]);
    }
  } finally { quad.dispose(); }
});

test('a hand whose only discard to a wait is barred by swap-calling is not said to be ready', async () => {
  const m = recorded(920001, '7z 4s 8p 6m 3m 7m chii:2p 8s 9m 2z 6z 5p 7p 7p 8s 3z 1z 6p next 2z 4p chii:4s 6z 3s 5m chii:2m 1s 6p 5z 5z pass 1m chii:6s');
  try {
    assert.equal(m.view.shanten, 0);
    assert.deepEqual(await shown(m), { line: '1 tile from a wait', gold: [] });
  } finally { m.dispose(); }
});

test('the furiten mark is of the hand on the screen, after a quad that changed its waits too', async () => {
  // An added quad of 2 characters ends the wait on the 1 characters thrown before, and one of 1 circles brings one on the 4 circles thrown.
  for (const [seed, choices, waits, after] of [[800018, '6s 7m 8p pass 2p 8s 1m 7s 7m pon 2z pass 3z extended-kan:2m', ['4m'], false],
    [800024, 'pon 2p 8p 9s 2m 7z 1s 6z 2z 8p 5p pon 7z 4m 3s 1p 8s 7p 3s 7m 5m 4z next 3m 1s pass 3z 9p 4s pass 4z 3s 2z pon 4p extended-kan:1p', ['4p'], true]]) {
    const m = recorded(seed, choices);
    try {
      const mark = async () => /class="furiten/.test(render(await componentLoader()('app/PlayerHand.svelte'), { props: { view: m.view, engine: null, closed: false, hints: true,
        busy: false, blocked: false, discardChoices: [], confirmDiscards: false, picked: null, selected: null, canDiscard: () => true, selectTile() {}, syncHandFocus() {} } }).body);
      assert.deepEqual([m.view.waits, m.view.furiten], [waits, !after], 'the engine still has the hand before the quad');
      assert.deepEqual([isFuriten(m.view), await mark()], [after, after]);
      m.apply({ type: 'choose', kind: 'discard', tile: m.view.seats[0].drawn }); m.advance(false);
      assert.deepEqual([m.view.furiten, isFuriten(m.view)], [after, after], 'and is right again once the tile is thrown');
    } finally { m.dispose(); }
  }
  // Everywhere else the mark is the engine's own, but with a tile to throw after a call: the flag is of the hand before it.
  const met = { turns: 0, furiten: 0, claimed: 0 };
  for (let seed = 1; seed <= 12; seed++) {
    const m = make(seed);
    try {
      for (let step = 0; step < 400 && !m.over; step++) {
        const view = m.view, choices = m.choices, me = view.seats[0];
        if (view.phase === 'over') { m.apply({ type: 'next' }); m.advance(false); continue; }
        const claimed = view.phase === 'act' && !me.drawn;
        assert.equal(isFuriten(view), view.furiten && !claimed, `seed ${seed}, step ${step}`);
        met.turns++; met.furiten += Number(view.furiten); met.claimed += Number(claimed && view.furiten);
        const choice = choices.find(c => ['pon', 'chii', 'riichi'].includes(c.kind)) ?? choices.find(c => c.kind === 'pass')
          ?? choices.filter(c => c.kind === 'discard').map(c => [m.engine.discard_hint(c.tile).shanten, c]).sort((a, b) => a[0] - b[0])[0][1];
        m.apply({ type: 'choose', kind: choice.kind, tile: choice.tile ?? null }); m.advance(false);
      }
    } finally { m.dispose(); }
  }
  assert.ok(met.turns > 800 && met.furiten > 20 && met.claimed > 3, JSON.stringify(met));
});

test('call windows have no discard hints and repeated analysis cannot change saves or events', () => {
  const m = make(1, opening.slice(0, 4));
  try {
    assert.equal(m.view.phase, 'call');
    const before = { save: JSON.stringify(m.snapshot()), log: m.engine.log(), events: [...m.events] };
    for (let i = 0; i < 20; i++) assert.equal(analyzeDiscards(m.engine, m.choices).size, 0);
    assert.equal(JSON.stringify(m.snapshot()), before.save);
    assert.equal(m.engine.log(), before.log);
    assert.deepEqual(m.events, before.events);
  } finally { m.dispose(); }
});
