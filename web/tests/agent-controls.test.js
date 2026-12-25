import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { emptyPosition, firstTurnsLeft, withCount, withoutStaleDraw } from '../src/lib/physical-position.js';
import { pressedMove } from '../src/lib/action-weights.js';
import { heldPress, repeatedClick } from '../src/lib/ui.js';

function component(path) {
  const source = readFileSync(new URL(path, import.meta.url), 'utf8');
  return { source, ast: parse(source, { modern: true }) };
}
function find(node, predicate) {
  if (!node || typeof node !== 'object') return null;
  if (predicate(node)) return node;
  for (const value of Object.values(node)) {
    const result = find(value, predicate);
    if (result) return result;
  }
  return null;
}
const physical = component('../src/lib/PhysicalPlay.svelte');
const watch = component('../src/lib/AgentWatch.svelte');
const app = component('../src/App.svelte');

// Execute the actual inline event handlers with the OLD component state and
// the NEW selected value. Svelte dispatches onchange before updating bindings.
function change({ source, ast }, label, state, value) {
  const select = find(ast.fragment, node => node.name === 'select'
    && node.attributes?.some(a => a.name === 'aria-label' && a.value?.[0]?.data === label));
  assert.ok(select, `Missing select: ${label}`);
  const expression = select.attributes.find(a => a.name === 'onchange')?.value?.expression;
  assert.ok(expression, `Missing change handler: ${label}`);
  const context = vm.createContext(state);
  const handler = vm.runInContext(`(${source.slice(expression.start, expression.end)})`, context);
  handler({ currentTarget: { value } });
}
function editor() {
  const state = { position: emptyPosition(), index: 0, slot: 0 };
  state.edit = fn => {
    const next = structuredClone(state.position);
    state.position = fn(next) ?? next;
  };
  return state;
}

test('changing the analysed seat uses the new wind and clears the previous turn tile', () => {
  const state = editor(); state.position.drawn = '1m';
  change(physical, 'Analyse seat', state, '2');
  assert.equal(state.position.seat, 2);
  assert.equal(state.position.turn, 2);
  assert.equal(state.position.drawn, null);
  state.position.phase = 'call'; state.position.turn = 3; state.position.pending = '5z';
  change(physical, 'Analyse seat', state, '1');
  assert.equal(state.position.seat, 1);
  assert.equal(state.position.turn, 3, 'changing the respondent preserves the discard source');
  assert.equal(state.position.pending, '5z');
});

test('First turns unbroken shows unticked and cannot be ticked once no first turn is left', () => {
  const label = find(physical.ast.fragment, node => node.type === 'RegularElement' && node.name === 'label'
    && node.fragment.nodes.some(child => child.data?.trim() === 'First turns unbroken'));
  const box = find(label, node => node.name === 'input');
  const shown = (name, position) => {
    const { expression } = box.attributes.find(a => a.name === name).value;
    return vm.runInContext(physical.source.slice(expression.start, expression.end), vm.createContext({ position, firstTurnsLeft }));
  };
  const state = (wall, table = {}) => ['checked', 'disabled'].map(name => shown(name, { ...emptyPosition(), first_turns: true, wall, ...table }));
  for (const wall of [69, 65]) assert.deepEqual(state(wall), [true, false], `${wall} tiles left`);
  for (const wall of [64, 30, 0]) assert.deepEqual(state(wall), [false, true], `${wall} tiles left`);
  // By its rivers, too: one discard from each seat up to the turn's, and no set.
  const rivers = (...counts) => emptyPosition().players.map((player, seat) => ({ ...player, discards: Array(counts[seat] ?? 0).fill({ tile: '9p', order: 0 }) }));
  for (const [turn, phase, ...counts] of [[0, 'call', 1], [2, 'act', 1, 1], [3, 'call', 1, 1, 1, 1]]) assert.deepEqual(state(66, { turn, phase, players: rivers(...counts) }), [true, false], `${phase} at seat ${turn}`);
  for (const [turn, phase, ...counts] of [[2, 'call', 0, 0, 1], [0, 'act', 1, 1, 1, 1], [0, 'call', 2], [2, 'act', 1, 0]]) assert.deepEqual(state(69, { turn, phase, players: rivers(...counts) }), [false, true], `${phase} at seat ${turn} after ${counts}`);
  const called = rivers(1); called[1].melds = [{ kind: 'pon', tile: '9p', from: 3 }];
  assert.deepEqual(state(69, { turn: 1, players: called }), [false, true], 'after a pon');
  // A count being typed is no count yet, and a table broken early stays unticked.
  assert.deepEqual(state(null), [true, false]);
  assert.deepEqual(['checked', 'disabled'].map(name => shown(name, emptyPosition())), [false, false], 'a new table, where the hand may have begun long ago');
});

test('selecting a draw replaces the old call context and clearing it stores null', () => {
  const state = editor(); state.position.just_claimed = '5z';
  change(physical, 'Drawn tile', state, '9m');
  assert.equal(state.position.drawn, '9m');
  assert.equal(state.position.just_claimed, null);
  change(physical, 'Drawn tile', state, '');
  assert.equal(state.position.drawn, null);
});

test('changing the meld kind immediately applies the correct call direction', () => {
  const state = editor();
  state.position.players[0].melds.push({ kind: 'pon', tile: '1m', from: 1 });
  change(physical, 'Set kind', state, 'concealed-kan');
  assert.equal(state.position.players[0].melds[0].from, 0);
  // Nobody's guess: the page asks who supplied it (missingNumber).
  change(physical, 'Set kind', state, 'pon');
  assert.equal(state.position.players[0].melds[0].from, null);
  state.position.players[0].melds[0].from = 1;
  change(physical, 'Set kind', state, 'chii');
  assert.equal(state.position.players[0].melds[0].from, 3);
});

test('the agent select keeps a Trained agent in it, disabled, while the network is unavailable', () => {
  // Physical play's agent, the guided adviser and Watch's seats are all the
  // one AgentSelect, given their labels and their pick.
  const shared = component('../src/lib/AgentSelect.svelte');
  const select = find(shared.ast.fragment, node => node.name === 'select');
  const shown = find(select, node => node.type === 'IfBlock');
  const option = find(shown.consequent, node => node.name === 'option');
  const disabled = option.attributes.find(a => a.name === 'disabled')?.value?.expression;
  const run = (expression, state) => vm.runInContext(shared.source.slice(expression.start, expression.end),
    vm.createContext({ isTrained: key => key === 'full', ...state }));
  for (const [value, listed] of [['full', true], ['club', false]]) {
    const state = { key: 'full', value, trainedAvailable: false };
    assert.equal(run(shown.test, state), listed, `the Trained option is listed only while it is the pick (${value})`);
    assert.ok(disabled && run(disabled, state), 'and cannot be picked again while unavailable');
  }
  assert.equal(run(shown.test, { key: 'full', value: 'club', trainedAvailable: true }), true);
  assert.equal(run(disabled, { key: 'full', value: 'club', trainedAvailable: true }), false);
  // Each caller gives it its label, whether Trained can be had, and its pick
  // bound: Physical's and Watch's to their own state, Guided's through edit,
  // so that the select reads the saved game's adviser.
  const guided = component('../src/lib/GuidedPlay.svelte');
  for (const [{ source, ast }, name, label, bound] of [[physical, 'Physical play', 'Physical play agent', 'agent'],
    [guided, 'Guided play', 'Guided game adviser', '() => state.agent, value => { edit(s => { s.agent = value; }); }'],
    [watch, 'Watch', '{position}', 'lineup[index]']]) {
    const used = find(ast.fragment, node => node.type === 'Component' && node.name === 'AgentSelect');
    assert.ok(used, `${name} uses the shared select`);
    const attribute = attributeName => used.attributes.find(a => a.name === attributeName);
    const given = attribute('label');
    assert.equal(given?.type, 'Attribute', `${name} gives it a label`);
    assert.equal(Array.isArray(given.value) ? given.value[0].data : source.slice(given.value.start, given.value.end), label, `${name}'s label`);
    assert.equal(attribute('trainedAvailable')?.type, 'Attribute', `${name} says whether Trained can be had`);
    const binding = attribute('value');
    assert.equal(binding?.type, 'BindDirective', `${name} binds its pick`);
    assert.equal(source.slice(binding.expression.start, binding.expression.end), bound, `${name}'s pick`);
  }
});

test('watch pace reschedules with the newly selected delay', () => {
  const delays = [];
  const state = { speed: 1400, watch: { delay: 1400, schedule() { delays.push(this.delay); } } };
  change(watch, 'Watch pace', state, '3000');
  change(watch, 'Watch pace', state, '700');
  assert.deepEqual(delays, [3000, 700]);
  assert.equal(state.speed, 700);
});

test('watch alternative confirmation pauses autoplay, cancels safely, and applies the requested choice once', () => {
  const declaration = find(watch.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === 'chooseAlternative');
  for (const accepted of [false, true]) {
    const calls = [], choice = { kind: 'discard', tile: '1m', label: 'discards the 1 characters' }, analysis = {};
    const owner = { analysis, autoplay: true, closed: false,
      setAutoplay(value) { this.autoplay = value; calls.push(value); },
      choose(actual, expected) { assert.equal(actual, choice); assert.equal(expected, analysis); calls.push('choose'); },
    };
    const state = { watch: owner, analysis, busy: false, confirm(message) {
      assert.equal(owner.autoplay, false, 'pause before opening the dialog');
      assert.match(message, /Play "discards the 1 characters"/); return accepted;
    } };
    const handler = vm.runInContext(`(${watch.source.slice(declaration.start, declaration.end)})`, vm.createContext(state));
    handler(choice);
    assert.deepEqual(calls, accepted ? [false, 'choose', true] : [false, true]);
    state.confirm = () => { state.analysis = owner.analysis = {}; return true; };
    calls.length = 0; handler(choice);
    assert.deepEqual(calls, [false], 'a changed position invalidates the confirmation');
  }
});

test('a press on the tile the agent would throw makes the agent\'s own move, a riichi too, in Watch and in a guided game', () => {
  const move = (kind, tile) => ({ kind, tile, label: `${kind} ${tile}` });
  const choices = [move('discard', '1m'), move('discard', '9p'), move('riichi', '1m'), move('riichi', '9p')];
  const guided = component('../src/lib/GuidedPlay.svelte');
  const tileOf = ast => find(ast.fragment, node => node.type === 'Component' && node.name === 'HandTile');
  /** The move each mode's own press on `tile` puts to the player. */
  const presses = {
    Watch(analysis, tile) {
      const pressed = [], given = tileOf(watch.ast).attributes.find(a => a.name === 'onclick').value.expression;
      vm.runInContext(watch.source.slice(given.start, given.end), vm.createContext({ analysis, tile, pressedMove,
        discardChoices: new Map(choices.slice(0, 2).map(choice => [choice.tile, choice])), chooseAlternative: choice => pressed.push(choice) }))();
      return pressed[0];
    },
    'Guided play'(analysis, tile) {
      const held = find(guided.ast.fragment, node => node.type === 'ConstTag' && node.declaration.declarations[0].id.name === 'choice').declaration.declarations[0].init;
      return vm.runInContext(guided.source.slice(held.start, held.end), vm.createContext({ analysis, tile, pressedMove }));
    },
  };
  for (const [mode, press] of Object.entries(presses)) {
    const riichi = { choice: choices[3], choices }, plain = { choice: choices[1], choices };
    assert.deepEqual(press(riichi, '9p'), choices[3], `${mode}: the ringed tile declares the riichi advised on it`);
    assert.deepEqual(press(riichi, '1m'), choices[0], `${mode}: another tile is thrown as it is`);
    assert.deepEqual(press(plain, '9p'), choices[1], `${mode}: and so is the ringed one where no riichi is advised`);
    assert.deepEqual(press({ choice: { kind: 'tsumo' }, choices }, '9p'), choices[1], mode);
  }
});

test('watch setup defaults every seat to Trained, and to Club only while the network is absent', () => {
  const effect = find(watch.ast.instance, node => node.type === 'CallExpression' && node.callee?.name === '$effect');
  const callback = effect.arguments[0];
  for (const [trainedAvailable, expected] of [[false, 'club'], [true, 'full']]) {
    // Play's table is not the watch's: a Club or mixed Play table changes nothing here.
    const state = { ready: true, configured: false, trainedAvailable,
      opponents: ['club', 'beginner', 'club'], lineup: [] };
    vm.runInContext(`(${watch.source.slice(callback.start, callback.end)})()`, vm.createContext(state));
    assert.deepEqual(Array.from(state.lineup), [expected, expected, expected, expected]);
    assert.equal(state.configured, trainedAvailable, 'only a Trained lineup is final; a Club one waits for the network');
  }
  // An edited or started draft is never replaced.
  const state = { configured: true, trainedAvailable: true, lineup: ['beginner', 'club', 'club', 'club'] };
  vm.runInContext(`(${watch.source.slice(callback.start, callback.end)})()`, vm.createContext(state));
  assert.deepEqual(state.lineup, ['beginner', 'club', 'club', 'club']);
});

test('a watch whose network cannot load deals the same table again with Club in the Trained seats', () => {
  const declaration = find(watch.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === 'watchWithClub');
  assert.ok(declaration);
  const started = [];
  const state = { lineup: ['full', 'full', 'full', 'full'], watch: { lineup: ['full', 'beginner', 'full', 'club'] },
    isTrained: agent => agent === 'full', start() { started.push([...state.lineup]); } };
  vm.runInContext(`(${watch.source.slice(declaration.start, declaration.end)})()`, vm.createContext(state));
  assert.deepEqual(started, [['club', 'beginner', 'club', 'club']], 'the failed game\'s own seats, Trained ones as Club');
  // Offered beside Retry agent, and only when a seat is Trained.
  assert.match(watch.source, /\{#if watch\?\.lineup\.some\(isTrained\)\}<button data-watch-club[^>]*onclick=\{watchWithClub\}>Watch with Club instead<\/button>/);
});

test('changing your seat at a guided setup takes the points you typed to the new wind', () => {
  const guided = component('../src/lib/GuidedPlay.svelte');
  const game = { position: emptyPosition() };
  const state = { edit: fn => fn(game) };
  game.position.players[0].score = 25000;
  game.position.players[2].score = 28000;
  change(guided, 'Your seat', state, '1');
  assert.equal(game.position.seat, 1);
  assert.deepEqual(game.position.players.map(player => player.score), [30000, 25000, 28000, 30000]);
  change(guided, 'Your seat', state, '1');
  assert.deepEqual(game.position.players.map(player => player.score), [30000, 25000, 28000, 30000], 'the same seat moves nothing');
});

test('the typed-in modes ask the engine only as it takes what a draft keeps of a riichi and a kan', () => {
  // A draft keeps two facts the engine is told only where it and its replay
  // take them (analysisOf): a table handed to the engine any other way would
  // be told none, or be refused for one an edit made unfit.
  // Both ask the agent through table-adviser.js, and Guided play checks its
  // table's moves with the engine too.
  for (const path of ['../src/lib/PhysicalPlay.svelte', '../src/lib/GuidedPlay.svelte', '../src/lib/table-adviser.js']) {
    const source = readFileSync(new URL(path, import.meta.url), 'utf8');
    assert.doesNotMatch(source, /new PhysicalAnalysis\(/, `${path} builds no engine of its own`);
    if (!path.endsWith('PhysicalPlay.svelte')) assert.match(source, /analysisOf\(PhysicalAnalysis, /, path);
    if (path.endsWith('.svelte')) assert.match(source, /adviser\.ask\(/, `${path} asks through TableAdviser`);
  }
});

test('physical play\'s editor leaves a riichi it moved no draw of the turn it left, and any other change its draw', () => {
  // Every change to the table goes through the component's own edit, run
  // here as it is written.
  const declaration = find(physical.ast.instance.content, node => node.type === 'FunctionDeclaration' && node.id?.name === 'edit');
  assert.ok(declaration, 'the table is changed through edit');
  const state = { closed: false, loaded: true, saveConflict: false, unreadable: false, history: [], numericEdit: null, failure: '',
    position: emptyPosition(), withCount, withoutStaleDraw, structuredClone, JSON };
  state.snapshot = () => JSON.parse(JSON.stringify(state.position));
  const edit = vm.runInContext(`(${physical.source.slice(declaration.start, declaration.end)})`, vm.createContext(state));
  Object.assign(state.position.players[0], { riichi: 'riichi', drew_at_riichi: '1m', discards: [
    { tile: '9p', order: 0, drawn: false, riichi: true, claimed: false }, { tile: '4z', order: 4, drawn: true, riichi: false, claimed: false }] });
  assert.equal(edit(p => { p.players[0].hand = ['1m']; }), true);
  assert.equal(state.position.players[0].drew_at_riichi, '1m');
  assert.equal(edit(p => { p.players[0].discards[0].riichi = false; p.players[0].discards[1].riichi = true; }), true);
  assert.equal(state.position.players[0].drew_at_riichi, undefined);
  assert.equal(state.history.at(-1).players[0].drew_at_riichi, '1m', 'Undo brings the table back with it');
});

test("Watch, a guided game, physical play and both reviews show the worker's own download as Play's table does", async () => {
  const { waitingNote } = await import('../src/lib/ui.js');
  const app = component('../src/App.svelte');
  const note = 'downloading the network 37%';
  for (const [name, tag] of [['AgentWatch', 'AgentWatch'], ['GuidedPlay', 'GuidedPlay'], ['PhysicalPlay', 'PhysicalPlay'], ['Review', 'Review'],
    ['GameReview', 'GameReview']]) {
    const { source, ast } = component(`../src/lib/${name}.svelte`);
    const download = find(ast.instance, node => node.type === 'VariableDeclarator' && node.id.name === 'download');
    const shown = download.init.arguments[0];
    const state = { waitingNote, held: false, workerNote: note, offline: null, isTrained: agent => agent === 'full',
      state: { agent: 'full' }, agent: 'full', watch: { lineup: ['full', 'club', 'club', 'club'] } };
    assert.equal(vm.runInContext(source.slice(shown.start, shown.end), vm.createContext(state)), note, name);
    // The page hands each the note.
    const used = find(app.ast.fragment, node => node.type === 'Component' && node.name === tag);
    assert.ok(used?.attributes.some(attribute => attribute.name === 'workerNote'), `App gives ${tag} the worker's note`);
    // And whether the worker holds the network, as state of its own: read
    // from a module as the note is computed, it would not be seen to change.
    assert.ok(used?.attributes.some(attribute => attribute.name === 'held'), `App tells ${tag} whether the worker holds the network`);
    assert.doesNotMatch(source, /network-held/, `${name} reads it from the page, not from the module`);
  }
  assert.match(app.source, /reportLoading\(\(note\) => \{ if \(mounted\) workerNote = note; \}\);/);
});

test('a new guided game keeps the adviser the last one used', async () => {
  const guided = component('../src/lib/GuidedPlay.svelte');
  const declaration = find(guided.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === 'restart');
  const { emptyGuided } = await import('../src/lib/guided-game.js');
  for (const agent of ['club', 'beginner', 'full']) {
    const state = { loaded: true, conflict: '', unreadable: false, failure: 'old', game: null, emptyGuided,
      state: { agent }, window: { confirm: () => true } };
    await vm.runInContext(`(${guided.source.slice(declaration.start, declaration.end)})()`, vm.createContext(state));
    assert.equal(state.game.state.agent, agent);
    assert.equal(state.game.state.stage, 'setup');
    assert.equal(state.failure, '');
  }
});

test('a guided game keeps its record raw, and nothing on the page writes into it in place', () => {
  // The record holds the thirty tables Undo keeps. Tracked in depth, taking a
  // step cost more with each one; kept raw, a write into it would go unseen.
  const { source, ast } = component('../src/lib/GuidedPlay.svelte');
  const kept = find(ast.instance, node => node.type === 'VariableDeclarator' && node.id.name === 'game');
  assert.equal(source.slice(kept.init.callee.start, kept.init.callee.end), '$state.raw');
  const inRecord = node => {
    if (node?.type !== 'MemberExpression') return false;
    while (node.type === 'MemberExpression') node = node.object;
    return ['game', 'state', 'position', 'mine', 'hand'].includes(node.name);
  };
  const written = find(ast, node => (node.type === 'AssignmentExpression' && inRecord(node.left))
    || (node.type === 'UpdateExpression' && inRecord(node.argument)) || (node.type === 'BindDirective' && inRecord(node.expression)));
  assert.equal(written && source.slice(written.start, written.end), null);
  // A settled result compares the yaku asked about with the record's own: in
  // tracked state it would be a wrapped copy, and its words would never open.
  const result = component('../src/lib/GuidedResult.svelte'), asked = find(result.ast.instance, node => node.type === 'VariableDeclarator' && node.id.name === 'asking');
  assert.match(result.source, /asking\?\.yaku === yaku/);
  assert.equal(result.source.slice(asked.init.callee.start, asked.init.callee.end), '$state.raw');
});

test("a guided step hands focus on to the next prompt's heading, and a refused one leaves it where it was pressed", async () => {
  // Each step draws the next prompt in place of the one pressed, so the
  // pressed control is gone: the component's own step and arrive are run
  // here as they are written, the table event, the page's tick and land
  // stood in for.
  const guided = component('../src/lib/GuidedPlay.svelte');
  const written = name => {
    const declaration = find(guided.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === name);
    return guided.source.slice(declaration.start, declaration.end);
  };
  const landed = [], heading = { name: 'the prompt heading' };
  const state = { closed: false, promptHeading: null, taken: true, act: () => state.taken,
    // The next prompt, and its heading, are drawn by the time the tick is over.
    tick: async () => { state.promptHeading = heading; }, land: (...where) => landed.push(where), repeatedClick };
  const step = vm.runInContext(`${written('arrive')}\n${written('step')}\nstep`, vm.createContext(state));
  const settled = () => new Promise(resolve => setImmediate(resolve));
  // A tap moves the page to show the heading as a keyboard's press does:
  // Safari leaves the page where it was, and the question above the screen.
  assert.equal(step({ type: 'setup' }, { detail: 0 }), true); await settled();
  assert.equal(step({ type: 'hand' }, { detail: 1 }), true); await settled();
  assert.deepEqual(landed, [[heading, true], [heading, true]]);
  // A refused step draws no new prompt: focus stays beside the line that says why.
  state.taken = false;
  assert.equal(step({ type: 'hand' }, { detail: 0 }), false); await settled();
  // Nor is focus moved from another mode's page, once this one has been left.
  state.taken = true; state.closed = true;
  step({ type: 'hand' }, { detail: 0 }); await settled();
  assert.equal(landed.length, 2);
  // A double click's second press would answer the prompt its first has
  // brought, and is let go, but for one a dialog was just answered for.
  const events = []; state.closed = false; state.act = event => { events.push(event.type); return true; };
  assert.deepEqual([step({ type: 'indicator' }, { detail: 1 }), step({ type: 'draw' }, { detail: 2 }), step({ type: 'finish' }, { detail: 2 }, true)], [true, false, true]);
  assert.deepEqual(events, ['indicator', 'finish']); await settled();
  // Every press that takes a step goes through it, with its click.
  const markup = guided.source.slice(guided.ast.instance.end);
  assert.doesNotMatch(markup, /\bact\(/);
  assert.equal((markup.match(/\bstep\(/g) ?? []).length, (markup.match(/\}, press(?:, true)?\)/g) ?? []).length);
  assert.equal((guided.source.match(/<h3 tabindex="-1" bind:this=\{promptHeading\}>/g) ?? []).length,
    (guided.source.match(/<h3[ >]/g) ?? []).length, 'every prompt heading can take focus');
});

test("the guide brings a refusal, and a settlement's answer, into view: each comes below what was pressed", async () => {
  const run = (path, names, state) => {
    const { source, ast } = component(path), context = vm.createContext(state);
    return vm.runInContext(`${names.map(name => {
      const written = find(ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === name);
      return source.slice(written.start, written.end);
    }).join('\n')}\n({ ${names.join(', ')} })`, context);
  };
  const line = shown => ({ scrollIntoView(how) { shown.push(how.block); } });
  // A refused table event, and a refused entry in the starting hand, which is no event.
  const shown = [], state = { blocked: false, failure: '', failureLine: null, game: null, snapshot: () => ({}), validate: null, settle_physical: null, choicesOf: null,
    refusal: 'All four copies', guidedEvent() { if (state.refusal) throw new Error(state.refusal); return 'taken'; },
    editGuided() { throw new Error('A fifth copy'); }, tick: async () => { if (state.failure) state.failureLine = line(shown); } };
  const { act, edit } = run('../src/lib/GuidedPlay.svelte', ['refuse', 'act', 'edit'], state), settled = () => new Promise(resolve => setImmediate(resolve));
  assert.equal(act({}), false); await settled();
  assert.deepEqual([state.failure, shown], ['All four copies', ['nearest']]);
  assert.equal(edit(() => {}), false); await settled();
  assert.deepEqual([state.failure, shown], ['A fifth copy', ['nearest', 'nearest']]);
  state.refusal = ''; assert.equal(act({}), true); await settled();
  assert.deepEqual([state.game, state.failure, shown.length], ['taken', '', 2], 'a step that is taken moves to its own prompt');
  // Calculate hand settlement: the preview's heading, or why there is none.
  const answers = [], result = { ending: {}, inputKey: '{}', preview: null, failure: '', answer: null, JSON, unfinished: -1,
    settle_physical() { if (!result.legal) throw new Error('This is not a legal ron'); return 'the settlement'; },
    tick: async () => { result.answer = line(answers); } };
  const { calculate } = run('../src/lib/GuidedResult.svelte', ['calculate'], result);
  await calculate();
  assert.deepEqual([result.failure, result.preview, answers], ['This is not a legal ron', null, ['nearest']]);
  result.legal = true; await calculate();
  assert.deepEqual([result.failure, result.preview, answers], ['', 'the settlement', ['nearest', 'nearest']]);
  // A revealed hand short of a tile is asked for by its field's number: the
  // scorer, never asked, counts the winning tile too, and said 14.
  const form = component('../src/lib/GuidedResult.svelte'), given = name => {
    const { init } = find(form.ast.instance, node => node.type === 'VariableDeclarator' && node.id.name === name), code = init.arguments?.[0] ?? init;
    return vm.runInContext(form.source.slice(code.start, code.end), result.context);
  };
  Object.assign(result, { WINDS: ['East', 'South', 'West', 'North'], draw: false, selected: [true, true, false, false], tenpai: [false, false, true, false],
    p: { players: [{ hand: ['1m'], melds: [] }, { hand: [], melds: [{}] }, { hand: [], melds: [] }, { hand: [], melds: [{}, {}, {}, {}] }] }, hands: [[], Array(9).fill('2m'), [], []] });
  result.context = vm.createContext(result); for (const name of ['standing', 'wanted', 'unfinished']) result[name] = given(name);
  await calculate();
  assert.deepEqual([result.failure, result.preview], ['South needs 10 tiles here, and has 9', null]);
  result.hands[1].push('2m'); assert.equal(given('unfinished'), -1, 'a whole hand, and one the guide has recorded');
  // One tile, beside four called sets, is asked for as one.
  result.selected[3] = true; result.unfinished = given('unfinished'); await calculate();
  assert.equal(result.failure, 'North needs 1 tile here, and has 0');
  result.draw = true; assert.equal(given('unfinished'), 2, 'at a draw the hands declared ready');
  for (const [path, held, count] of [['../src/lib/GuidedPlay.svelte', 'failureLine', 1], ['../src/lib/GuidedResult.svelte', 'answer', 2]]) {
    assert.equal(component(path).source.split(`bind:this={${held}}`).length - 1, count, path);
  }
});

test('a refused correction is said by the guide, and goes with a step, an Undo or another choice', async () => {
  const { source, ast } = component('../src/lib/GuidedPlay.svelte'), at = node => source.slice(node.start, node.end);
  const written = name => at(find(ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === name));
  const shown = [], landed = [], state = { blocked: false, fixPlace: 1, fixWhich: '', fixChii: null, fixRefusal: null, fixLine: { scrollIntoView(how) { shown.push(how.block); } },
    position: { indicators: [], players: [{}, { discards: [{ tile: '9m' }] }] }, game: { log: ['one', 'two'] }, snapshot: () => state.game, validate: null, settle_physical: null,
    choicesOf: null, tick: async () => {}, repeatedClick, guidedEvent() { throw new Error('Undo to enter the discard on offer again'); } };
  Object.assign(state, { state: { stage: 'responses' }, closed: false, promptHeading: 'the heading', land: (...where) => landed.push(where) });
  const context = vm.createContext(state), correct = vm.runInContext(`${written('refuseFix')}\n${written('arrive')}\n${written('correct')}\ncorrect`, context);
  const settled = () => new Promise(resolve => setImmediate(resolve)), said = () => state.fixRefusal && [state.fixRefusal.at, state.fixRefusal.words];
  // The palette is told nothing: its own line stayed until it was pressed again.
  assert.equal(correct('9p'), undefined); await settled();
  assert.deepEqual(said(), ['tile', 'Choose the tile to correct first']);
  state.fixWhich = '0'; correct('9p'); await settled();
  assert.deepEqual([said(), shown], [['tile', 'Undo to enter the discard on offer again'], ['nearest', 'nearest']]);
  // The second press of a double click asks for nothing under a correction just taken.
  Object.assign(state, { fixRefusal: null, fixWhich: '' }); correct('9p', { detail: 2 }); await settled();
  assert.equal(said(), null); state.fixWhich = '0'; correct('9p', { detail: 1 }); await settled();
  // Nor do the repeats of an Enter held down: the browser would press the tile again at each.
  assert.match(source, /<details class="correct" use:pressedOnce>/);
  const keys = [], tile = { closest: selector => (selector.startsWith('button') ? tile : null) }, stopped = [];
  vm.runInContext(`(${written('pressedOnce')})`, vm.createContext({ heldPress }))({ addEventListener: (type, listener) => keys.push([type, listener]) });
  for (const repeat of [false, true, true]) keys[0][1]({ key: 'Enter', repeat, target: tile, preventDefault: () => stopped.push(repeat) });
  assert.deepEqual([keys.map(([type]) => type), stopped], [['keydown'], [true, true]]);
  // What it hangs on: the steps taken, Where and Which.
  const key = find(ast.instance, node => node.type === 'VariableDeclarator' && node.id.name === 'fixKey').init.arguments[0];
  const now = () => vm.runInContext(at(key), context), first = now();
  state.game = { log: ['one'] }; const undone = now(); state.fixPlace = 'hand'; const place = now(); state.fixWhich = '1m';
  assert.equal(new Set([first, undone, place, now()]).size, 4);
  const clears = find(ast.instance, node => node.type === 'CallExpression' && node.callee?.name === '$effect' && at(node).includes('fixKey')).arguments[0];
  vm.runInContext(`let fixKey = ''; (${at(clears)})()`, context);
  assert.equal(state.fixRefusal, null);
  // One that is taken leaves focus on its palette, unless the question changes with it: then the page goes on to the new one.
  state.guidedEvent = () => { state.state = { stage: state.next }; return state.game; };
  for (const [next, went] of [['responses', []], ['decision', [['the heading', true]]]]) {
    Object.assign(state, { next, fixPlace: 1, fixWhich: '0', state: { stage: 'responses' } }); landed.length = 0;
    correct('9p', { detail: 1 }); await settled();
    assert.deepEqual([landed, state.fixWhich, said()], [went, '', null], next);
  }
});

/** The page's own effect that restores the saved match as Play is first
 * entered, from its source, run on a stand-in for the page's state: what it
 * calls goes to `calls`, and `values` replaces or adds to the state. */
async function restoring(calls, saved, values = {}) {
  const { standInFor } = await import('../src/lib/opponents.js');
  const effect = find(app.ast.instance, node => node.type === 'CallExpression' && node.callee?.name === '$effect'
    && app.source.slice(node.start, node.end).includes('playStarted'));
  assert.ok(effect);
  const callback = effect.arguments[0];
  const state = { ready: true, mode: 'physical', playStarted: false,
    matchStore: { read() { calls.push('read'); return saved; } },
    start() { calls.push('start'); }, update() {}, Game: {}, callbacks: {},
    restored: { opponents: ['neural', 'neural', 'neural'], over: false },
    MatchSession: { restore(_Game, text) {
      assert.equal(text, 'saved-match'); calls.push('restore');
      return { ...state.restored, run() { calls.push('run'); } };
    } },
    downloadAi() { calls.push('download'); }, session: null, notice: '', failure: '',
    // What a restored match is read against, and where a finished one lands
    // on a phone: no table of the player's own in the record, and no phone.
    standInFor, storedTable: null, returnTable: undefined, matchMedia: () => ({ matches: false }), RESULT_SHEET: '(max-width: 760px)',
    tick: () => Promise.resolve(), land(...args) { calls.push(['land', ...args]); }, standingsHeading: 'the heading',
    // Svelte's untrack, which the effect uses to keep its dependencies to readiness and the mode.
    untrack: task => task(), ...values,
  };
  const context = vm.createContext(state);
  return { state, run: vm.runInContext(`(${app.source.slice(callback.start, callback.end)})`, context) };
}

test('direct agent-mode entry leaves regular saves untouched until Play is opened', async () => {
  for (const saved of [null, 'saved-match']) {
    const calls = [], { state, run } = await restoring(calls, saved);
    run(); state.mode = 'watch'; run();
    assert.deepEqual(calls, []);
    state.mode = 'play'; run();
    const expected = saved ? ['read', 'restore', 'download', 'run'] : ['read', 'start'];
    assert.deepEqual(calls, expected);
    assert.equal(state.failure, '');
    state.mode = 'physical'; run(); state.mode = 'play'; run();
    assert.deepEqual(calls, expected, 'switching back keeps the same regular session');
  }
});

test('a restored match is a stand-in only against a table the record itself holds, and leaves where focus lands to its result', async () => {
  const trained = ['neural', 'neural', 'neural'], club = ['club', 'club', 'club'];
  // Club where the player's stored table says Trained: the table stays their
  // choice, and the network they wait for goes on being fetched.
  let calls = [], { state, run } = await restoring(calls, 'saved-match', { mode: 'play', storedTable: trained, restored: { opponents: club, over: false } });
  run();
  assert.deepEqual(state.returnTable, trained);
  assert.deepEqual(calls, ['read', 'restore', 'download', 'run']);
  // No table in the record, as after a reset or under an address that asks
  // for one: the match's own table stands, and Club asks for no network.
  calls = [];
  ({ state, run } = await restoring(calls, 'saved-match', { mode: 'play', restored: { opponents: club, over: false } }));
  run();
  assert.equal(state.returnTable, null);
  assert.deepEqual(calls, ['read', 'restore', 'run']);
  // The same table is no stand-in.
  ({ state, run } = await restoring([], 'saved-match', { mode: 'play', storedTable: trained }));
  run();
  assert.equal(state.returnTable, null);
  // A finished match where the result is a sheet over the standings opens
  // on them, but the restore does not move focus: the result, drawn with its
  // sheet stepped aside, hands it to the standings itself (ScoreScreen's
  // onstandings), as it does whenever Play is drawn again over a finished
  // match, which full-review-check drives in the browser.
  for (const [sheet, over] of [[true, true], [true, false], [false, true]]) {
    calls = [];
    ({ state, run } = await restoring(calls, 'saved-match', { mode: 'play', restored: { opponents: club, over },
      matchMedia: query => ({ matches: sheet && query === '(max-width: 760px)' }) }));
    run();
    await Promise.resolve();
    assert.deepEqual(calls.filter(Array.isArray), [], `sheet ${sheet}, over ${over}`);
    assert.equal(state.failure, '');
  }
});
