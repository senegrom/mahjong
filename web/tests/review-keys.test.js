import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { REVIEW_WIDE, acceptsHandKey, digitOf, handKeyActs, heldEnter, letterOf, networkQuestion, repeatedClick, reviewKey, updateQuestion } from '../src/lib/ui.js';

/** An element of the page, inside a field where `field` says so, as
 * `closest` finds one around it. */
const element = ({ field = false } = {}) => ({ closest: selector => (field && selector.includes('input') ? {} : null) });
/** A keydown as the review's window hears it, on an element outside any
 * field unless `target` says otherwise. */
const key = (name, values = {}) => ({ key: name, shiftKey: false, ctrlKey: false, altKey: false, metaKey: false, isComposing: false,
  defaultPrevented: false, target: element(), ...values });

test('in a review the arrows step and change hand, or move along a live hand, s shows the answer, Esc goes back, and the digits pick only from a live hand', () => {
  for (const [name, action] of [['ArrowLeft', 'previous'], ['ArrowRight', 'next'], ['Escape', 'back'], ['s', 'reveal'], ['S', 'reveal']]) {
    assert.equal(reviewKey(key(name)), action, name);
  }
  assert.equal(reviewKey(key('ArrowLeft', { shiftKey: true })), 'previous-hand');
  assert.equal(reviewKey(key('ArrowRight', { shiftKey: true })), 'next-hand');
  for (const name of ['1', '9', '0', 'a', 'Enter', ' ']) assert.equal(reviewKey(key(name)), null, `${name} with no hand to pick from`);
  // A live hand: the digits pick its tiles, 0 the tile just drawn, as in play.
  const tile = element(), hand = { contains: node => node === tile };
  assert.equal(reviewKey(key('1'), { hand }), 'pick-1');
  assert.equal(reviewKey(key('9'), { hand }), 'pick-9');
  assert.equal(reviewKey(key('0'), { hand }), 'pick-drawn');
  assert.equal(reviewKey(key('!', { shiftKey: true, code: 'Digit1' }), { hand }), null, 'the sign over a digit, as play leaves it');
  // In the hand the arrows move along it, as in play, and Shift still changes
  // hand; outside it they step.
  assert.equal(reviewKey(key('ArrowRight', { target: tile }), { hand }), 'next-tile');
  assert.equal(reviewKey(key('ArrowLeft', { target: tile }), { hand }), 'previous-tile');
  assert.equal(reviewKey(key('ArrowRight', { target: tile, shiftKey: true }), { hand }), 'next-hand');
  assert.equal(reviewKey(key('ArrowRight'), { hand }), 'next');
  assert.equal(reviewKey(key('s', { target: tile }), { hand }), 'reveal');
});

test('a tile is thrown by its number and a letter does its work on every keyboard', () => {
  const tile = { closest: selector => (selector === 'button' ? { classList: { contains: () => true } } : null) }, hand = { contains: node => node === tile };
  const acts = (name, values) => { const event = key(name, { target: tile, ...values }); return acceptsHandKey(event, hand) && handKeyActs(event) ? digitOf(event) ?? letterOf(event) : null; };
  for (const [name, values, does] of [
    ['3', { code: 'Digit3' }, '3'], ['3', { code: 'Numpad3' }, '3'], ['#', { code: 'Digit3', shiftKey: true }, null],
    // French, Belgian, Czech and Slovak: the digits are over the signs.
    ['"', { code: 'Digit3' }, '3'], ['3', { code: 'Digit3', shiftKey: true }, '3'], ['à', { code: 'Digit0' }, '0'], ['+', { code: 'Digit1' }, '1'],
    // The number pad without Num Lock moves the page.
    ['PageDown', { code: 'Numpad3' }, null], ['Home', { code: 'Numpad7' }, null],
    // A letter by its place where the keyboard types another script.
    ['r', { code: 'KeyR' }, 'r'], ['T', { code: 'KeyT', shiftKey: true }, null], ['к', { code: 'KeyR' }, 'r'], ['τ', { code: 'KeyT' }, 't'], ['p', { code: 'KeyR' }, null],
  ]) assert.equal(acts(name, values), does, `${name} ${JSON.stringify(values)}`);
  assert.equal(reviewKey(key('é', { code: 'Digit2' }), { hand }), 'pick-2');
  assert.equal(reviewKey(key('ы', { code: 'KeyS' })), 'reveal');
});

test('another network asks what Update asks: the game a browser cannot save, and the review', () => {
  assert.equal(networkQuestion('0.1.2610', 'play'), 'Switch to Trained 0.1.2610? The page reloads to load it.');
  assert.equal(networkQuestion('0.1.2610', 'watch'), 'Switch to Trained 0.1.2610? The page reloads to load it, and the watched game ends.');
  assert.equal(networkQuestion('0.1.2610', 'play', { unsaved: true, reviewed: true }), 'Switch to Trained 0.1.2610? The page reloads to load it. This browser cannot save your game: it ends.');
  assert.equal(networkQuestion('0.1.2610', 'play', { reviewed: true, online: false }),
    "Switch to Trained 0.1.2610? The page reloads to load it. Trained AI's review of your match starts afresh. Offline, it plays only if it was saved on this device.");
  assert.match(updateQuestion('play', { unsaved: true }), /This browser cannot save your game: it ends\.$/);
});

test("a review's keys are left alone with Ctrl, Alt or Meta held, while text is composed, once handled, in a field and under a dialog", () => {
  for (const values of [{ ctrlKey: true }, { altKey: true }, { metaKey: true }, { isComposing: true }, { defaultPrevented: true },
    { target: element({ field: true }) }]) {
    for (const name of ['ArrowRight', 'ArrowLeft', 'Escape', 's', '1']) {
      assert.equal(reviewKey(key(name, values), { hand: { contains: () => true } }), null, `${name} with ${JSON.stringify(Object.keys(values))}`);
    }
  }
  for (const name of ['ArrowRight', 'Escape', 's']) assert.equal(reviewKey(key(name), { dialogOpen: true }), null, `${name} under a dialog`);
  // Chrome sends a keydown with no key as it fills a field in for the player.
  assert.equal(reviewKey(key(undefined)), null);
  assert.equal(REVIEW_WIDE, '(min-width: 1100px) and (min-height: 600px)');
});

test("a held Enter presses a button of the review's step bar, of Trained AI's reasoning, of the review's controls or of its list once, and is left alone anywhere else", () => {
  // A button inside the element `around` names, as `closest` finds it,
  // matching the selector as the page's own does, any of its parts.
  const inside = around => ({ closest: selector => (selector.split(', ').includes(around) ? {} : null) });
  const bar = inside('[data-steps]'), reasoning = inside('[data-insight]');
  assert.equal(heldEnter(key('Enter', { repeat: true, target: bar })), true, 'held on the bar');
  // "What would change its mind?" and Cancel hand focus to each other, so a
  // held Enter would start and stop the search by turns.
  assert.equal(heldEnter(key('Enter', { repeat: true, target: reasoning })), true, "held on the reasoning's buttons");
  // Stop and Continue take each other's place, so a held Enter would stop and
  // start the review by turns.
  assert.equal(heldEnter(key('Enter', { repeat: true, target: inside('[data-review-controls]') })), true, "held on the review's controls");
  // A hand's Review hands focus to the hand's name, which a held Enter would
  // press: it goes to that hand.
  assert.equal(heldEnter(key('Enter', { repeat: true, target: inside('[data-review-index]') })), true, "held on the list's buttons");
  assert.equal(heldEnter(key('Enter', { repeat: false, target: bar })), false, 'pressed once, it presses');
  assert.equal(heldEnter(key('Enter', { repeat: false, target: reasoning })), false, 'pressed once, it presses there too');
  assert.equal(heldEnter(key('ArrowRight', { repeat: true, target: bar })), false, 'held arrows step on');
  assert.equal(heldEnter(key(' ', { repeat: true, target: reasoning })), false, 'Space presses as it is let go');
  assert.equal(heldEnter(key('Enter', { repeat: true })), false, 'held anywhere else');
  assert.equal(heldEnter(key('Enter', { repeat: true, target: null })), false, 'with nothing focused');
});

test("the list's buttons let go of the second press of a double click or tap, which lands on what moved up as a hand's Review went", () => {
  // The list's own handlers, from its source, pressed on stand-ins.
  const source = readFileSync(new URL('../src/lib/ReviewIndex.svelte', import.meta.url), 'utf8'), ast = parse(source, { modern: true });
  const handlers = [];
  const visit = node => {
    if (!node || typeof node !== 'object') return;
    if (node.type === 'RegularElement' && node.name === 'button') handlers.push(node.attributes.find(attribute => attribute.name === 'onclick').value.expression);
    for (const [name, value] of Object.entries(node)) if (name !== 'parent') visit(value);
  };
  visit(ast.fragment);
  assert.equal(handlers.length, 3, "a hand's name, its Review and a decision's line");
  const once = ast.instance.content.body.flatMap(statement => (statement.type === 'VariableDeclaration' ? statement.declarations : [])).find(declared => declared.id.name === 'once');
  assert.ok(once, 'the handlers let go of a repeated click');
  const written = node => `(${source.slice(node.start, node.end)})`;
  for (const handler of handlers) {
    const pressed = [], act = (...given) => { pressed.push(given); };
    const context = vm.createContext({ repeatedClick, onplace: act, onreview: act, handEntry: () => ({}), hands: [], filter: 'every', hand: { index: 2 }, step: 1 });
    context.once = vm.runInContext(written(once.init), context);
    const press = vm.runInContext(written(handler), context);
    for (const detail of [1, 2, 3, 0]) press({ detail });
    assert.equal(pressed.length, 2, `${written(handler)}: a click and a key's press, and not a double click's others`);
  }
});

test("an arrow in the review's live hand brings the tile it marks into view", () => {
  const source = readFileSync(new URL('../src/lib/GameReview.svelte', import.meta.url), 'utf8');
  const written = parse(source, { modern: true }).instance.content.body.find(node => node.type === 'FunctionDeclaration' && node.id.name === 'press');
  const hand = {}, done = [];
  const press = vm.runInContext(`(${source.slice(written.start, written.end)})`, vm.createContext({ heldEnter: () => false, shortcuts: true, touch: false, liveHand: () => hand,
    document: { querySelector: () => null }, reviewKey: event => event.does, moveHandFocus: (at, by) => done.push([at === hand, by]), showMarked: at => done.push([at === hand, 'shown']) }));
  for (const does of ['previous-tile', 'next-tile']) press({ does, preventDefault() {} });
  assert.deepEqual(done, [[true, -1], [true, 'shown'], [true, 1], [true, 'shown']]);
});

test("the review's controls, which take each other's place, let go of the second press of a double click or tap", () => {
  // The page's own handlers, from its source, pressed on a stand-in review.
  const source = readFileSync(new URL('../src/lib/GameReview.svelte', import.meta.url), 'utf8');
  const ast = parse(source, { modern: true });
  const all = (node, predicate, found = []) => {
    if (!node || typeof node !== 'object') return found;
    if (predicate(node)) found.push(node);
    for (const [name, value] of Object.entries(node)) if (name !== 'parent') all(value, predicate, found);
    return found;
  };
  const [controls] = all(ast.fragment, node => node.type === 'RegularElement' && node.attributes.some(a => a.name === 'data-review-controls'));
  assert.ok(controls, 'the controls are marked for heldEnter');
  const buttons = all(controls, node => node.type === 'RegularElement' && node.name === 'button');
  assert.deepEqual(buttons.map(button => button.attributes.find(a => a.name.startsWith('data-'))?.name),
    ['data-stop-review', 'data-next-hand', 'data-rest', 'data-continue']);
  // What the handlers ask of a click, from the page's own source too, with
  // ui.js's tests in reach; whatever it is, the presses below must be let go
  // or taken as play's are.
  const again = ast.instance.content.body.flatMap(statement => statement.type === 'VariableDeclaration' ? statement.declarations : [])
    .find(declared => declared.id.name === 'again' && declared.init);
  assert.ok(again, 'the handlers ask `again` of a click');
  for (const button of buttons) {
    const pressed = [];
    const review = new Proxy({}, { get: (_, name) => () => pressed.push(name) });
    const context = vm.createContext({ review, repeatedClick });
    context.again = vm.runInContext(source.slice(again.init.start, again.init.end), context);
    const handler = button.attributes.find(a => a.name === 'onclick').value.expression;
    const click = vm.runInContext(`(${source.slice(handler.start, handler.end)})`, context);
    click({ detail: 2 });
    assert.deepEqual(pressed, [], 'the second press of a double click');
    click({ detail: 1 });
    click({ detail: 0 });
    assert.equal(pressed.length, 2, 'a click, and Enter or Space');
  }
});
