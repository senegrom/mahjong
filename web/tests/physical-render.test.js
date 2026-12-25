import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { render } from 'svelte/server';
import init from '../src/wasm/riichi.js';
import { recordDiscard, emptyPosition } from '../src/lib/physical-position.js';
import { WINDS } from '../src/lib/tiles.js';
import { partedNote } from '../src/lib/ui.js';
import { componentLoader, moduleUrl } from './fixtures/load-component.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

// The page's own PhysicalPlay, drawn over a table told here: the one it starts
// from is stood in for, and so are the agents, whose names would start the
// browser's worker, and the adviser, which a server's render never asks.
const PhysicalPlay = await componentLoader({
  'physical-position.js': moduleUrl(`export * from ${JSON.stringify(new URL('../src/lib/physical-position.js', import.meta.url).href)};
export const emptyPosition = () => globalThis.toldTable;`),
  'agents.js': moduleUrl(`export const AGENTS = { beginner: 'Beginner', club: 'Club', full: 'Trained' };
export const isTrained = agent => agent === 'full'; export const agentName = agent => AGENTS[agent];`),
  'table-adviser.js': moduleUrl('export class TableAdviser { cancel() {} ask() {} }'),
})('PhysicalPlay.svelte');
function drawn(position) {
  globalThis.toldTable = position;
  return render(PhysicalPlay, { props: { trainedAvailable: false, storage: null } }).body;
}
/** Where each of `names` begins a named group, in the order drawn. */
const groups = markup => markup.split('role="group" aria-label="').slice(1).map(rest => rest.slice(0, rest.indexOf('"')));

/** What the line `said` of a component says with `state` for the page's, by its
 * own expression; `drawn` is what the component's markup does with it. */
function line(name) {
  const source = readFileSync(new URL(`../src/lib/${name}.svelte`, import.meta.url), 'utf8');
  const find = node => {
    if (!node || typeof node !== 'object') return null;
    if (node.type === 'VariableDeclarator' && node.id?.name === 'said') return node;
    for (const value of Object.values(node)) { const found = find(value); if (found) return found; }
    return null;
  };
  const { arguments: [words] } = find(parse(source, { modern: true }).instance).init;
  return { source, say: state => vm.runInContext(source.slice(words.start, words.end), vm.createContext({ partedNote, WINDS, isTrained: agent => agent === 'full', ...state })) };
}

test('the adviser\'s wait and its move, an Undo\'s question and a settlement are said in lines that are there before their words', () => {
  const analysis = { choice: { label: 'discards the 8 circles' } }, game = {};
  const physical = line('PhysicalPlay'), guided = line('GuidedPlay'), result = line('GuidedResult');
  const waits = { agent: 'full', busy: true, analysis: null, waiting: partedNote('downloading the trained network (59 MB) 37%'), download: 'downloading the trained network (59 MB) 37%' };
  // The words of a download, and no percents, which would be read out one by one.
  assert.equal(physical.say(waits), 'The agent is thinking… downloading the trained network (59 MB)');
  assert.equal(guided.say({ ...waits, undone: null, game }), 'Your adviser is thinking… downloading the trained network (59 MB)');
  assert.equal(physical.say({ ...waits, busy: false, waiting: partedNote('') }), '');
  for (const agent of ['full', 'club']) assert.equal(physical.say({ agent, busy: false, analysis, waiting: partedNote('') }), 'Next choice: discards the 8 circles.');
  const advised = { busy: false, analysis, download: '', game };
  assert.equal(guided.say({ ...advised, undone: null }), 'Next choice: discards the 8 circles.');
  assert.equal(guided.say({ ...advised, undone: { game, question: 'What should you play?' } }), 'What should you play? Next choice: discards the 8 circles.');
  assert.equal(guided.say({ ...advised, analysis: null, undone: { game: {}, question: 'East discard?' } }), '', 'another step has gone by');
  // Whose hand it is and for how much, or who was ready at a draw.
  const winners = [{ seat: 2, limit: 'mangan', han: 5, fu: 30 }, { seat: 1, limit: null, han: 3, fu: 40 }];
  assert.equal(result.say({ preview: { winners }, draw: false }), 'Settlement preview: West, mangan; South, 3 han, 40 minipoints.');
  assert.equal(result.say({ preview: { winners: [], tenpai: [0, 3] }, draw: true }), 'Settlement preview: tenpai East, North.');
  assert.equal(result.say({ preview: { winners: [], tenpai: [] }, draw: true }), 'Settlement preview: tenpai none.');
  assert.equal(result.say({ preview: null, draw: true }), '');
  // Each stands in the page, empty, before anything is said.
  for (const { source } of [guided, result]) assert.match(source, /<p class="visually-hidden" role="status">\{said\}<\/p>/);
  assert.match(drawn(emptyPosition()), /<p class="[^"]*visually-hidden[^"]*"><span role="status"><\/span>/);
});

test('a screen reader is told whose field it is on at the physical table, and which discard', () => {
  let position = emptyPosition();
  for (const [seat, tile] of [[0, '9p'], [1, '5m'], [2, '1z'], [3, '7z'], [0, '3s']]) position = recordDiscard(position, seat, tile);
  const markup = drawn(position);
  // Each seat's fields lie in a group of its wind, and each discard's in one
  // of its own; a palette's tiles in the entry's.
  const named = groups(markup).filter(name => /^(East|South|West|North)( discard .*)?$/.test(name));
  assert.deepEqual(named, ['East', 'East discard 1, 9 circles', 'East discard 2, 3 bamboo', 'South', 'South discard 1, 5 characters',
    'West', 'West discard 1, east wind', 'North', 'North discard 1, red dragon']);
  // The group begins before the seat's first field and holds its last list.
  const south = markup.slice(markup.indexOf('aria-label="South"'), markup.indexOf('<strong>West</strong>'));
  for (const words of ['Points', 'Declaration', 'Ippatsu active', 'Passed ron · furiten', 'Add called set', 'From draw', 'South · add an earlier discard']) assert.ok(south.includes(words), words);
});
