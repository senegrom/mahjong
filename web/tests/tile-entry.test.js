import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { render } from 'svelte/server';
import { componentLoader } from './fixtures/load-component.js';
import { text } from './fixtures/markup-text.js';
import { parseTiles } from '../src/lib/physical-position.js';
import { TILE_TYPES, tileWords } from '../src/lib/tiles.js';

// The palette's own script, run as it is written: runes and what it does to
// the page are stood in for, and `props` are the caller's.
const source = readFileSync(new URL('../src/lib/TileEntry.svelte', import.meta.url), 'utf8');
const script = parse(source, { modern: true }).instance.content;
const drawn = async props => render(await componentLoader()('TileEntry.svelte'), { props: { label: 'East', ...props } }).body;
function entry(props, held = []) {
  const context = vm.createContext({ parseTiles, TILE_TYPES, tileWords, untrack: task => task(), tick: async () => {}, holdStill: async node => { held.push(node); }, document: page,
    $state: value => value, $derived: value => value, $effect: Object.assign(() => {}, { pre() {} }), $props: () => ({ label: 'East', ...props }) });
  vm.runInContext(source.slice(script.start, script.end).replace(/^\s*import .*;$/gm, '')
    + '\nglobalThis.api = { add, enter, typing, takeOut, holds: value => { tiles = value; }, on: (row, summary) => { entered = row; heading = summary; }, type: value => { text = value; }, typed: () => text, said: () => error };', context);
  return context.api;
}
const press = { detail: 1 };
/** The page's focus, and what can take it. */
const page = { body: { name: 'the page' }, activeElement: null };
const focusable = name => ({ name, focus() { page.activeElement = this; } });

test('typed tiles wait in their field beside a tile tapped in the palette, until they are added', () => {
  let hand = [];
  const e = entry({ get tiles() { return hand; }, onchange(tiles) { hand = [...tiles]; } });
  e.type('123m456p789s');
  e.add(['7z'], press);
  assert.deepEqual([hand, e.typed()], [['7z'], '123m456p789s']);
  e.enter();
  assert.equal(e.typed(), '', 'Enter and Add empty the field');
  // A refused entry stays to be corrected, whichever way it was refused.
  e.type('123m456p789s11'); e.enter();
  assert.equal(e.typed(), '123m456p789s11');
  assert.match(e.said(), /tile notation/);
});

test('a palette is held as a tile goes into the list above it, and where its caller asks for it', () => {
  for (const [props, times] of [[{ onchange() {} }, 1], [{ onadd() {} }, 0], [{ onadd() {}, still: true }, 1]]) {
    const held = [];
    entry(props, held).add(['5z'], press);
    assert.equal(held.length, times, JSON.stringify(Object.keys(props)));
  }
});

test('a refusal stands over a press that is let go, and goes with one that is taken', () => {
  let answer = () => { throw new Error('This hand is unknown'); };
  const e = entry({ onadd: (...pressed) => answer(...pressed) });
  e.add(['5z'], press); assert.equal(e.said(), 'This hand is unknown');
  // The second press of a double click, which the caller lets go.
  answer = () => false; e.add(['5z'], { detail: 2 }); assert.equal(e.said(), 'This hand is unknown');
  answer = () => {}; e.add(['5z'], press); assert.equal(e.said(), '');
});

test('a refusal goes with what it was about: another move or seat, another list, or a table changed since', () => {
  // Each is read by the effect that lets it go, which runs again as one changes.
  const [effect, ...others] = source.slice(script.start, script.end).split('\n').filter(line => line.includes('$effect(') && line.includes("error = ''"));
  assert.deepEqual([[...effect.matchAll(/void (\w+);/g)].map(([, read]) => read), others], [['label', 'tiles', 'table'], []]);
  // The next move's palette, whose refusals are of the hands and the wall.
  assert.match(readFileSync(new URL('../src/lib/PhysicalPlay.svelte', import.meta.url), 'utf8'), /table=\{position\} onadd=\{recordEvent\}/);
});

test('a full list keeps its tiles in reach of the keyboard, grey, and says why nothing is entered', async () => {
  const thirteen = parseTiles('123m456p789s1123z');
  for (const [tiles, full] of [[thirteen, true], [thirteen.slice(1), false]]) {
    const markup = await drawn({ tiles, limit: 13, onchange() {}, expanded: true });
    assert.equal(/<div class="palette[^>]*aria-disabled="true"/.test(markup), full, `${tiles.length} of 13`);
    assert.doesNotMatch(markup, /<button[^>]* disabled/, 'a tile turned off drops the focus it was pressed with');
  }
  assert.doesNotMatch(await drawn({ onadd() {}, limit: 0, expanded: true }), /aria-disabled/, 'a palette of single tiles is never full');
  let changed = 0;
  const e = entry({ tiles: thirteen, limit: 13, onchange() { changed++; } });
  e.add(['9p'], press);
  assert.deepEqual([changed, e.said()], [0, 'At most 13 tiles here']);
});

test('a palette\'s heading and its Add say whose tiles they are, after the words that are seen', async () => {
  const list = await drawn({ tiles: ['1m'], onchange() {} }), single = await drawn({ label: 'East · draw', onadd() {} });
  const heading = markup => text(markup.slice(markup.indexOf('<summary'), markup.indexOf('</summary>')), { joined: true });
  assert.equal(heading(list), 'Add tiles · 1/14 · East');
  assert.equal(heading(single), 'Choose a tile · East · draw');
  assert.match(list, /<button[^>]*aria-label="Add to East"[^>]*>Add<\/button>/);
  assert.match(list, /aria-label="Add 9 circles to East"/);
  assert.match(single, /aria-label="9 circles"/);
});

test('focus goes on to the tile before, or to the palette\'s heading, as the last tile entered is taken out', async () => {
  const heading = focusable('heading');
  // Each tile's button goes with it where it is the last of the row.
  const row = names => ({ children: names.map(focusable), contains(node) { return this.children.includes(node); } });
  for (const [names, index, after] of [[['1m', '2m', '3m'], 2, '2m'], [['1m'], 0, 'heading'], [['1m', '2m', '3m'], 0, '1m']]) {
    const shown = row(names), e = entry({ tiles: names, onchange(left) {
      e.holds(left);
      if (shown.children.splice(left.length).includes(page.activeElement)) page.activeElement = page.body;
    } });
    e.on(shown, heading); page.activeElement = shown.children[index];
    await e.takeOut(index);
    assert.equal(page.activeElement.name, after, `${names} without the one at ${index}`);
  }
  // A finger, which a Safari gives no focus, moves none.
  const e = entry({ tiles: ['1m'], onchange() {} });
  e.on(row(['1m']), heading); page.activeElement = page.body;
  await e.takeOut(0);
  assert.equal(page.activeElement, page.body);
});

test('notation is read in capitals and as a Japanese keyboard writes it, whose own Enter enters nothing', () => {
  const tiles = parseTiles('123m456p789s11z');
  for (const typed of ['123M456P789S11Z', '１２３ｍ４５６ｐ７８９ｓ１１ｚ', '１２３Ｍ　４５６Ｐ，７８９Ｓ １１Ｚ']) assert.deepEqual(parseTiles(typed), tiles, typed);
  // What names no tile is refused as before, a red five's 0 among it.
  for (const typed of ['89Z', '0m', '３４０ｍ', '123m456p789s11', 'ｍ', '白']) assert.throws(() => parseTiles(typed), undefined, typed);
  let hand = null;
  const e = entry({ onchange(tiles) { hand = [...tiles]; } });
  const enters = event => { let stopped = false; e.typing({ key: 'Enter', isComposing: false, keyCode: 13, preventDefault() { stopped = true; }, ...event }); return stopped; };
  e.type('１２３ｍ');
  assert.equal(enters({ isComposing: true, keyCode: 229 }), false);
  assert.equal(enters({ keyCode: 229 }), false, 'as Safari sends it');
  assert.equal(enters({ key: 'm' }), false);
  assert.deepEqual([hand, e.typed()], [null, '１２３ｍ']);
  assert.equal(enters({}), true);
  assert.deepEqual([hand, e.typed()], [['1m', '2m', '3m'], '']);
});
