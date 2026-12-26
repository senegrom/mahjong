import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFile } from 'node:fs/promises';
import { parse } from 'svelte/compiler';
import { focusReload, followsPress, handKeyActs, heldPress, land, onePress, pressedByKeyboard, repeatedClick, showMarked } from '../src/lib/ui.js';

test('only the second and later presses of a multiple click are let go, never a single press or a key\'s', () => {
  // A click's detail is its count: one for a single press, two for a double
  // click's second, and none for the click a browser makes for Enter or Space.
  for (const [detail, again] of [[0, false], [1, false], [2, true], [3, true]]) assert.equal(repeatedClick({ detail }), again, `detail ${detail}`);
  // No event, or one without a count, is a press like any other.
  for (const event of [undefined, null, {}]) assert.equal(repeatedClick(event), false);
  // A key's press is never taken for a second click.
  assert.equal(pressedByKeyboard({ detail: 0 }) && repeatedClick({ detail: 0 }), false);
});

test('the modes, the result with its chip, and the standings let go of the second press of a double tap, which was meant for what stood there before', async () => {
  // The first tap on Show result brings the result's own buttons under the
  // finger, and one on Back to the result the modes.
  const pressed = [], press = onePress(event => pressed.push(event.detail));
  for (const detail of [1, 2, 0, 3, 1]) press({ detail });
  assert.deepEqual(pressed, [1, 0, 1], 'the first press of each, and a key\'s');
  for (const [path, inside] of [['ScoreScreen.svelte', /./], ['Standings.svelte', /./], ['app/AppSettings.svelte', /aria-pressed=\{mode/]]) {
    const source = await readFile(new URL(`../src/lib/${path}`, import.meta.url), 'utf8'), loose = [];
    let buttons = 0;
    const visit = node => {
      if (!node || typeof node !== 'object') return;
      const written = node.name === 'button' && source.slice(node.start, node.end), act = written && node.attributes.find(attribute => attribute.name === 'onclick');
      // A yaku's name only says what it means, however often it is pressed.
      if (act && inside.test(written) && !/^<button[^>]*class="yaku-name"/.test(written)) {
        buttons += 1;
        const { start, end } = act.value.expression;
        if (!source.slice(start, end).startsWith('onePress(')) loose.push(source.slice(start, end));
      }
      for (const [key, value] of Object.entries(node)) if (key !== 'parent') visit(value);
    };
    visit(parse(source, { modern: true }).fragment);
    assert.ok(buttons > 0, path);
    assert.deepEqual(loose, [], path);
  }
});

test('the second press of a double click on a settings section\'s name is let go, whatever stands there by then, and no other', async () => {
  const source = await readFile(new URL('../src/lib/app/AppSettings.svelte', import.meta.url), 'utf8');
  const [written] = /function foldsOnce\([^)]*\) \{[^]*?\n {2}\}/.exec(source);
  assert.match(source, /<div id="game-preferences"[^>]* use:foldsOnce/);
  class Element { constructor(isName) { this.isName = isName; } closest(selector) { return selector === 'summary' && this.isName ? this : null; } }
  const listeners = [], foldsOnce = vm.runInNewContext(`(${written.replace(/: (?:HTMLElement|MouseEvent)/g, '')})`, { repeatedClick, Element });
  foldsOnce({ addEventListener: (type, listener, capture) => listeners.push([type, listener, capture]) });
  const [[type, pressed, capture]] = listeners;
  assert.deepEqual([type, capture], ['click', true]);
  const name = new Element(true), box = new Element(false);
  const goes = (target, detail) => { let through = true; pressed({ target, detail, preventDefault() { through = false; }, stopPropagation() {} }); return through; };
  // The name; the tick box that a second press finds; a double click of its own on that box; by keyboard; and the name twice more.
  assert.deepEqual([goes(name, 1), goes(box, 2), goes(box, 1), goes(box, 2), goes(name, 0), goes(box, 0), goes(name, 1), goes(name, 2), goes(name, 1)],
    [true, false, true, true, true, true, true, false, true]);
});

test('as another window plays on, the alert\'s Reload takes focus from what is disabled or gone with the rest, and from nothing else', async () => {
  const before = globalThis.document, body = {}, at = [];
  const reload = { focus: () => at.push('focus'), scrollIntoView: ({ block }) => at.push(block) };
  const control = (disabled, isConnected = true) => ({ isConnected, matches: selector => selector === ':disabled' && disabled });
  try {
    for (const [name, held, takes] of [['a tile', control(true), true], ['a call that has gone', control(false, false), true], ['a menu that still works', control(false), false], ['nothing', body, false], ['no page', null, false]]) {
      let drawn = false; at.length = 0;
      globalThis.document = { activeElement: held, body };
      await focusReload(async () => { drawn = true; }, () => { assert.ok(drawn, 'asked for once the page is drawn'); return reload; });
      assert.deepEqual(at, takes ? ['focus', 'center'] : [], name);
    }
  } finally { globalThis.document = before; }
});

test('two quick taps that a phone counts as one each are told by their time and place', async () => {
  const tap = (timeStamp, clientX = 100, clientY = 500, detail = 1) => ({ timeStamp, clientX, clientY, detail });
  for (const [second, follows] of [[tap(1180), true], [tap(1350, 110, 510), true], [tap(1351), false], [tap(1180, 125), false], [tap(1180, 100, 500, 0), false]]) {
    assert.equal(followsPress(tap(1000), second), follows, JSON.stringify(second));
  }
  assert.equal(followsPress(null, tap(1000)), false);
  // The page's own copy, listening on a window: each tap is known before the button it lands on is told of it.
  const heard = [];
  globalThis.window = { addEventListener: (type, listen, capture) => heard.push([type, listen, capture]) };
  try {
    const source = (await readFile(new URL('../src/lib/ui.js', import.meta.url), 'utf8')).replace(/from '\.\/([^']+)'/g, (_, name) => `from ${JSON.stringify(new URL(`../src/lib/${name}`, import.meta.url).href)}`);
    const page = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
    const [[type, listen, capture]] = heard;
    assert.deepEqual([heard.length, type, capture], [1, 'click', true]);
    const lands = event => { listen(event); return page.repeatedClick(event); };
    // Pass, and at once whatever took its place; a third tap; Enter between two taps; and a press of its own.
    const key = { detail: 0, timeStamp: 1500, clientX: 0, clientY: 0 };
    assert.deepEqual([tap(1000), tap(1180), tap(1400), key, tap(1700), tap(2100)].map(lands), [false, true, true, false, true, false]);
  } finally { delete globalThis.window; }
});

const enter = (target, values = {}) => ({ key: 'Enter', repeat: true, target, ...values });

/** An element that is `kind`, as `closest` finds it from inside: a selector
 * list names it when one of its parts is that kind. */
const element = kind => ({ closest: selector => (selector.split(',').map(part => part.trim()).includes(kind) ? {} : null) });

test('Enter held down presses nothing twice: a tile, a call, any button, a summary, a link or a role="button", and leaves text fields and selects alone', () => {
  // A tile of the hand, a call, any other button (New game, the result's),
  // a summary, a link, and anything with role="button".
  for (const kind of ['button', 'summary', 'a[href]', '[role="button"]']) assert.equal(heldPress(enter(element(kind))), true, kind);
  // Whatever is held with it.
  assert.equal(heldPress(enter(element('button'), { shiftKey: true })), true);
  // Not on what Enter does not press: the hand itself, a text field, a select.
  for (const kind of ['div', 'input', 'textarea', 'select']) assert.equal(heldPress(enter(element(kind))), false, kind);
  // The first press goes through, and so does every other key held down:
  // Space presses as it is let go, once.
  assert.equal(heldPress(enter(element('button'), { repeat: false })), false);
  for (const key of [' ', 'ArrowDown', 'Tab', '1']) assert.equal(heldPress(enter(element('button'), { key })), false, key);
  for (const target of [null, undefined, {}]) assert.equal(heldPress(enter(target)), false);
  assert.equal(heldPress(null), false);
});

test('landing on a heading always moves focus, and moves the page only when asked: by as little as shows it, or to the top of the screen', () => {
  const done = [];
  const heading = { focus: options => done.push(['focus', options]), scrollIntoView: options => done.push(['scroll', options]) };
  const focused = ['focus', { preventScroll: true }];
  // A pointer's press where nothing was covered: focus alone.
  land(heading, false);
  assert.deepEqual(done.splice(0), [focused]);
  // A keyboard's press: the heading and its ring, by the least movement.
  land(heading, true);
  assert.deepEqual(done.splice(0), [focused, ['scroll', { block: 'nearest' }]]);
  // The final standings on a phone, as the result's sheet steps aside for a
  // tap: the heading at the top, what it opens on the screen under it.
  land(heading, true, 'start');
  assert.deepEqual(done.splice(0), [focused, ['scroll', { block: 'start' }]]);
  // A heading not drawn yet is no error.
  assert.doesNotThrow(() => land(null, true, 'start'));
});

test('the tile of the hand that has focus is brought into view by as little as will, and nothing else is', () => {
  const moved = [], tile = { scrollIntoView: options => moved.push(options) };
  const hand = (active, held = [tile]) => ({ ownerDocument: { activeElement: active }, contains: element => held.includes(element) });
  const inside = { closest: () => tile };
  showMarked(hand(inside));
  assert.deepEqual(moved.splice(0), [{ block: 'nearest' }]);
  // The hand itself, a control elsewhere, a tile of another hand, no hand.
  for (const none of [hand({ closest: () => null }), hand(null), hand(inside, []), null]) showMarked(none);
  assert.deepEqual(moved, []);
});

test('a held key is cancelled in the hand only where the hand\'s keys act on it', () => {
  for (const key of ['Enter', ' ', '0', '1', '9', 'r', 'R', 't', 'T']) assert.equal(handKeyActs({ key }), true, key);
  // The browser keeps the rest: scrolling, moving focus, its own shortcuts.
  for (const key of ['ArrowDown', 'ArrowUp', 'PageDown', 'PageUp', 'Home', 'End', 'Tab', 'a', 's', 'F5', 'Escape', '', undefined]) {
    assert.equal(handKeyActs({ key }), false, String(key));
  }
});
