import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { render } from 'svelte/server';
import init, { PhysicalAnalysis, settle_physical } from '../src/wasm/riichi.js';
import { analysisOf, parseTiles } from '../src/lib/physical-position.js';
import { editGuided, emptyGuided, guidedEvent } from '../src/lib/guided-game.js';
import { componentLoader, moduleUrl } from './fixtures/load-component.js';
import { text } from './fixtures/markup-text.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

// The page's own GuidedPlay, drawn over a table told through its real events:
// the record it starts from is stood in for, and so are the agents, whose
// names would start the browser's worker, and the adviser, which a server's
// render never asks.
const GuidedPlay = await componentLoader({
  'guided-game.js': moduleUrl(`export * from ${JSON.stringify(new URL('../src/lib/guided-game.js', import.meta.url).href)};
export const emptyGuided = () => globalThis.toldGuide;`),
  'agents.js': moduleUrl(`export const AGENTS = { beginner: 'Beginner', club: 'Club', full: 'Trained' };
export const isTrained = agent => agent === 'full'; export const agentName = agent => AGENTS[agent];`),
  'table-adviser.js': moduleUrl('export class TableAdviser { cancel() {} ask() {} }'),
})('GuidedPlay.svelte');
function drawn(game, props = {}) {
  globalThis.toldGuide = game;
  return render(GuidedPlay, { props: { trainedAvailable: false, storage: null, ...props } }).body;
}

const choicesOf = position => { const engine = analysisOf(PhysicalAnalysis, position); try { return engine.agent_choices(); } finally { engine.free(); } };
const act = (game, event) => guidedEvent(game, event, position => { choicesOf(position); }, settle_physical, choicesOf);
const choose = (game, kind, tile) => { const choices = choicesOf(game.state.position); return act(game, { type: 'choice', choices, choice: choices.find(c => c.kind === kind && (!tile || c.tile === tile)) }); };
/** The guide of `seat` after its hand and the indicator are entered. */
function start(seat, hand, indicator = '7z', points = 30000) {
  let game = act(editGuided(emptyGuided('club'), s => { s.position.seat = seat; s.position.players[seat].score = points; }), { type: 'setup' });
  game = act(editGuided(game, s => { s.position.players[seat].hand = parseTiles(hand); }), { type: 'hand' });
  return act(game, { type: 'indicator', tile: indicator });
}
/** Each tile thrown in turn and called by nobody; the player throws what is drawn. */
const thrown = (game, tiles) => tiles.reduce((g, tile) => {
  if (g.state.nextSeat === g.state.position.seat) g = choose(act(g, { type: 'draw', tile }), 'discard', tile);
  else { g = act(g, { type: 'discard', tile }); if (g.state.stage === 'decision') g = choose(g, 'pass'); }
  return act(g, { type: 'continue' });
}, game);
const source = readFileSync(new URL('../src/lib/GuidedPlay.svelte', import.meta.url), 'utf8');
/** The first node of GuidedPlay's markup that `wanted` answers to. */
function find(wanted) {
  const nodes = [parse(source, { modern: true }).fragment];
  for (const node of nodes) {
    if (wanted(node)) return node;
    nodes.push(...Object.values(node).filter(value => value && typeof value === 'object'));
  }
  return null;
}
/** A piece of the markup, from where it says `from` to where it next says `to`. */
const piece = (markup, from, to) => { const at = markup.indexOf(from); assert.ok(at >= 0, from); return markup.slice(at, markup.indexOf(to, at)); };
/** What the first button of the guide's prompt says. */
const firstButton = markup => text(piece(markup.slice(markup.indexOf('guide-prompt')), '<button', '</button>'), { joined: true });

test('the only legal move can be recorded before the adviser has answered', () => {
  // East declares riichi at its first turn: from the second on it throws what it draws, and nothing else.
  const riichi = thrown(act(choose(act(start(0, '123m456p789s1122z'), { type: 'draw', tile: '9m' }), 'riichi', '9m'), { type: 'continue' }), ['8p', '8p', '8p']);
  const forced = drawn(act(riichi, { type: 'draw', tile: '9p' }));
  assert.equal(firstButton(forced), 'Record: discards the 9 circles');
  assert.ok(forced.includes('record-best'));
  // With another move beside it the adviser's word is waited for, a win among them.
  assert.equal(drawn(act(riichi, { type: 'draw', tile: '1z' })).includes('record-best'), false);
  assert.equal(drawn(act(start(0, '123m456p789s1123z'), { type: 'draw', tile: '4z' })).includes('record-best'), false);
  // Nor is there one to record where nothing is asked.
  assert.equal(drawn(act(start(3, '123m456p789s1123z'), { type: 'discard', tile: '9m' })).includes('record-best'), false);
});

/** The tiles of the player's hand as they are drawn, by their names; the count under each has a name of its own. */
const held = markup => piece(markup, 'held-tiles', 'guide-prompt').split(' aria-label="').slice(1).map(part => part.slice(0, part.indexOf('"'))).filter(name => !name.includes('unseen'));

test('the tile just drawn is the last of the hand, and apart from it', () => {
  const drew = tile => held(drawn(act(start(0, '123m456p789s1122z'), { type: 'draw', tile })));
  const rest = ['1 characters', '2 characters', '3 characters', '4 circles', '5 circles', '6 circles', '7 bamboo', '8 bamboo', '9 bamboo',
    'east wind', 'east wind', 'south wind', 'south wind'];
  assert.deepEqual(drew('9m'), [...rest, '9 characters, just drawn']);
  assert.deepEqual(drew('1z'), [...rest, 'east wind, just drawn'], 'one copy of three');
  // Without a draw the hand is in order.
  assert.deepEqual(held(drawn(start(0, '1122z789s456p123m'))), rest);
});

test('a furiten hand is marked for either reason, and only while the hand is played', () => {
  const caption = game => text(piece(drawn(game), '<div class="hand-caption', '</div>'));
  // South waits on the east and south winds, and has thrown an east wind.
  const ownWait = act(choose(act(thrown(start(1, '123m456p789s1123z'), ['9p', '1z', '9p', '9p', '9p']), { type: 'draw', tile: '2z' }), 'discard', '3z'), { type: 'continue' });
  assert.equal(caption(ownWait), 'Your hand Furiten · no ron · 64 live tiles left');
  // North lets East's south wind pass, and is free again once it has drawn.
  const passed = thrown(start(3, '123m456p789s1112z'), ['2z']);
  assert.equal(caption(passed), 'Your hand Furiten · no ron · 69 live tiles left');
  assert.equal(caption(thrown(passed, ['9m', '8m', '5z'])), 'Your hand 66 live tiles left');
  assert.equal(caption(start(3, '123m456p789s1112z')), 'Your hand 70 live tiles left');
  assert.equal(caption(act(passed, { type: 'finish', kind: 'manual', result: 'Other hand end' })), 'Your hand 69 live tiles left');
});

test('a hand ended by hand can end the game too, but for South 4, whose own button does', () => {
  const offers = kyoku => {
    const game = structuredClone(act(start(3, '123m456p789s1123z'), { type: 'finish', kind: 'manual', result: 'Other hand end' }));
    Object.assign(game.state.position, { round: 1, kyoku });
    const markup = drawn(game);
    return text(piece(markup.slice(markup.indexOf('Honba next hand')), '<div class="buttons', '</div>'));
  };
  assert.equal(offers(2), 'Next hand · dealer moves Next hand · dealer repeats End the game here');
  assert.equal(offers(4), 'Final standings · dealer moves Next hand · dealer repeats');
});

test('one tile, one bet and one step are counted as one', () => {
  const table = (wall, riichi_sticks) => { const game = structuredClone(start(3, '123m456p789s1123z')); Object.assign(game.state.position, { wall, riichi_sticks }); return text(drawn(game)); };
  assert.match(table(1, 1), /Your hand 1 live tile left .*Remembered table · 0 honba · 1 riichi bet Dora indicators/);
  assert.match(table(2, 0), /Your hand 2 live tiles left .*Remembered table · 0 honba · 0 riichi bets Dora indicators/);
  const setup = act(emptyGuided('club'), { type: 'setup' });
  assert.match(text(drawn(setup)), /Game history · 1 step East 1/);
  assert.match(text(drawn(start(3, '123m456p789s1123z'))), /Game history · 3 steps East 1/);
});

test("one tile is ringed where the adviser's is held more than once: the drawn copy, or else the first", () => {
  const { expression } = find(node => node.name === 'HandTile').attributes.find(a => a.name === 'selected').value;
  /** The places in the row that are ringed for a choice. */
  const ringed = (hand, position, choice) => hand.flatMap((tile, i) => (vm.runInContext(source.slice(expression.start, expression.end),
    vm.createContext({ hand, position, tile, i, analysis: { choice } })) ? [i] : []));
  const hand = ['1m', '1m', '9p', '9p', '1m'];
  assert.deepEqual(ringed(hand, { drawn: '1m' }, { kind: 'discard', tile: '1m' }), [4]);
  assert.deepEqual(ringed(hand, { drawn: null }, { kind: 'riichi', tile: '1m' }), [0]);
  assert.deepEqual(ringed(hand, { drawn: '1m' }, { kind: 'discard', tile: '9p' }), [2]);
  assert.deepEqual(ringed(hand, { drawn: '1m' }, { kind: 'concealed-kan', tile: '1m' }), []);
});

test('what records the suggested move comes before the advice, which is longer than a phone\'s screen', () => {
  const button = source.indexOf('>Record suggested move</button>');
  assert.ok(button > 0 && button < source.indexOf('<AgentWeights '));
});
