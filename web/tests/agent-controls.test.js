import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { emptyPosition, firstTurnsLeft, nextOrder, withCount, withoutStaleDraw } from '../src/lib/physical-position.js';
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
  const state = editor(), handler = find(physical.ast.instance.content, node => node.type === 'FunctionDeclaration' && node.id?.name === 'changeKind');
  state.changeKind = vm.runInContext(`(${physical.source.slice(handler.start, handler.end)})`, vm.createContext({ edit: change => state.edit(change), nextOrder }));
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
    const press = { detail: 0 }, state = { watch: owner, analysis, busy: false, repeatedClick: event => event?.detail > 1, confirm(message) {
      assert.equal(owner.autoplay, false, 'pause before opening the dialog');
      assert.match(message, /Play "discards the 1 characters"/); return accepted;
    }, toNextButton(event) { assert.equal(event, press); calls.push('focus goes on'); } };
    const handler = vm.runInContext(`(${watch.source.slice(declaration.start, declaration.end)})`, vm.createContext(state));
    handler(choice, { detail: 2 });
    assert.deepEqual(calls, [], 'the second press of a double click, which was meant for Next hand, asks nothing');
    handler(choice, press);
    // Its row or tile is disabled as the agents think, so focus goes on; a
    // refused one keeps it.
    assert.deepEqual(calls, accepted ? [false, 'choose', 'focus goes on', true] : [false, true]);
    state.confirm = () => { state.analysis = owner.analysis = {}; return true; };
    calls.length = 0; handler(choice);
    assert.deepEqual(calls, [false], 'a changed position invalidates the confirmation');
  }
});

test("in Watch a keyboard's focus stays on the button that plays the next choice, or goes on to it, and Enter held down plays one move", async () => {
  const written = name => { const node = find(watch.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === name); return watch.source.slice(node.start, node.end); };
  const button = find(watch.ast.fragment, node => node.name === 'button' && node.attributes.some(a => a.type === 'BindDirective' && a.expression.name === 'nextButton'));
  const shown = (name, state) => { const { expression } = button.attributes.find(a => a.name === name).value; return vm.runInContext(watch.source.slice(expression.start, expression.end), vm.createContext(state)); };
  // While the agents think it can still hold focus, and its press does nothing.
  assert.deepEqual([shown('disabled', { busy: true, standings: null }), shown('aria-disabled', { busy: true, standings: null })], [false, true]);
  assert.deepEqual([shown('disabled', { busy: false, standings: [] }), shown('aria-disabled', { busy: false, standings: [] })], [true, false]);
  const focused = [], shownOnScreen = [], steps = [], { land } = await import('../src/lib/ui.js');
  const state = { tick: async () => {}, pressedByKeyboard: event => event?.detail === 0, repeatedClick: () => false, land,
    nextButton: { focus: options => focused.push(options), scrollIntoView: ({ block }) => shownOnScreen.push(block) },
    onResult: false, watch: { busy: true, async step() { steps.push(state.onResult); return true; } } };
  const context = vm.createContext(state);
  const play = vm.runInContext(`${written('toNextButton')}\n${written('play')}\nplay`, context), at = place => ({ detail: 0, target: { closest: () => place } });
  await play(at(null));
  assert.deepEqual([steps, focused.length], [[], 0], 'let go while they think');
  state.watch.busy = false;
  await play(at({})); await play({ ...at(null), detail: 1 });
  assert.deepEqual(steps, [true, false], "the result's Next hand, then the controls' own");
  assert.equal(focused.length, 1, 'only a keyboard\'s press moves focus');
  // Pressed again where it stands, or with the result, which brings the page
  // to what comes next itself, it leaves the page where it is. From anywhere
  // else, the list of weights below the table, the page goes to it.
  assert.deepEqual(shownOnScreen, []);
  const owner = { analysis: {}, setAutoplay() {}, choose() {} };
  Object.assign(state, { watch: owner, analysis: owner.analysis, busy: false, confirm: () => true });
  const choose = vm.runInContext(`${written('chooseAlternative')}\nchooseAlternative`, context);
  choose({ label: 'passes' }, { detail: 0 }); choose({ label: 'passes' }, { detail: 1 }); await new Promise(done => setImmediate(done));
  assert.deepEqual([focused.length, shownOnScreen], [2, ['nearest']]);
  // Start watching folds its panel, Play again goes with the standings, and
  // Retry agent with the alert.
  assert.match(written('start'), /toNextButton\(event\)/);
  assert.match(written('retry'), /toNextButton\(event\)/);
  // App lets a held Enter go in play and in Watch, and nowhere else.
  const declaration = find(app.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === 'onKey');
  for (const [mode, let_go] of [['play', true], ['watch', true], ['physical', false], ['guided', false]]) {
    let prevented = false;
    const onKey = vm.runInContext(`(${app.source.slice(declaration.start, declaration.end)})`, vm.createContext({ mode, heldPress: () => true, shortcuts: false }));
    await onKey({ key: 'Enter', repeat: true, preventDefault() { prevented = true; } });
    assert.equal(prevented, let_go, mode);
  }
});

test('a watched game that has begun is asked about before a new one or Club in its place ends it, and a refusal changes nothing', () => {
  const written = name => { const node = find(watch.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === name); return watch.source.slice(node.start, node.end); };
  for (const [progressed, agreed, starts] of [[true, false, false], [true, true, true], [false, false, true]]) {
    const asked = [], made = [], old = { lineup: ['full', 'full', 'club', 'club'], match: { progressed }, dispose() { made.push('ended'); } };
    class WatchSession { constructor(_Game, _seed, lineup) { made.push([...lineup]); } async prepare() {} }
    const state = { watch: old, lineup: ['full', 'full', 'club', 'club'], isTrained: agent => agent === 'full', confirm: words => { asked.push(words); return agreed; },
      WatchSession, Game: null, evaluateAgent: null, update: null, analyzePolicy: null, speed: 1400, auto: false, holdAtHandEnd: true, toNextButton() {} };
    const context = vm.createContext(state);
    vm.runInContext(`${written('mayEnd')}\n${written('start')}\n${written('watchWithClub')}\nwatchWithClub()`, context);
    assert.deepEqual(asked, progressed ? ['End this watched game?'] : []);
    assert.deepEqual(made, starts ? ['ended', ['club', 'club', 'club', 'club']] : []);
    assert.deepEqual(Array.from(state.lineup), starts ? ['club', 'club', 'club', 'club'] : ['full', 'full', 'club', 'club']);
  }
});

test('Watch says under its controls what it is doing, whatever the weights do, with a download\'s figure outside the line that is read out', async () => {
  const { partedNote } = await import('../src/lib/ui.js');
  const value = (name, state) => { const { init } = find(watch.ast.instance, node => node.type === 'VariableDeclarator' && node.id.name === name);
    return vm.runInContext(watch.source.slice(init.arguments[0].start, init.arguments[0].end), vm.createContext({ partedNote, ...state })); };
  const said = state => { const all = { busy: false, download: '', waiting: false, analysis: null, auto: false, ...state }; return value('said', { ...all, waitingFor: value('waitingFor', all) }); };
  for (const showWeights of [true, false]) {
    assert.equal(said({ analysis: {}, showWeights }), 'Paused before the followed agent’s next choice.');
    assert.equal(said({ analysis: {}, auto: true, showWeights }), '', 'the ticked box says that Auto play runs');
  }
  // At the game's last hand too, where the next press deals none.
  assert.equal(said({ waiting: true, auto: true }), 'The hand is over. Auto play is waiting.');
  const loading = { busy: true, download: 'downloading the trained network (59 MB) 37%' };
  assert.equal(said(loading), 'The agents are thinking… downloading the trained network (59 MB)');
  assert.equal(value('waitingFor', loading).figure, '37%');
  assert.match(watch.source, /<span role="status">\{said\}<\/span>\{#if waitingFor\.figure\}/);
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
    isTrained: agent => agent === 'full', start(_event, agents) { started.push([...agents]); } };
  vm.runInContext(`(${watch.source.slice(declaration.start, declaration.end)})()`, vm.createContext(state));
  assert.deepEqual(started, [['club', 'beginner', 'club', 'club']], 'the failed game\'s own seats, Trained ones as Club');
  // Offered beside Retry agent, and only when a seat is Trained.
  assert.match(watch.source, /\{#if watch\?\.lineup\.some\(isTrained\)\}<button data-watch-club[^>]*onclick=\{press => goOn\(press, watchWithClub\)\}>Watch with Club instead<\/button>/);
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
    position: emptyPosition(), withCount, withoutStaleDraw, structuredClone, JSON, holdStill() {}, pressed: null };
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
    const state = { loaded: true, conflict: '', unreadable: false, failure: 'old', game: null, emptyGuided, repeatedClick: () => false,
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

test('the guide asks nothing of the second press of a double tap, whichever question it lands on', () => {
  const { source, ast } = component('../src/lib/GuidedPlay.svelte'), functions = [];
  const visit = node => {
    if (!node || typeof node !== 'object') return;
    if (['FunctionDeclaration', 'ArrowFunctionExpression', 'FunctionExpression'].includes(node.type)) functions.push(node);
    for (const [key, value] of Object.entries(node)) if (key !== 'parent') visit(value);
  };
  visit(ast.instance); visit(ast.fragment);
  const asked = [...source.matchAll(/window\.confirm\(/g)].map(({ index }) => index);
  assert.equal(asked.length, 4);
  for (const at of asked) {
    // The innermost function around the question, up to it.
    const around = functions.filter(node => node.start < at && at < node.end).sort((a, b) => (a.end - a.start) - (b.end - b.start))[0];
    assert.match(source.slice(around.start, at), /repeatedClick\(press\)/, source.slice(at, at + 60));
  }
  assert.match(source, /<button onclick=\{restart\} disabled/, 'which gets the press itself');
});

test('as Trained AI answers a correction anew the panel it was made in is held, and for Club, whose answer is back at once, nothing is', async () => {
  const guided = component('../src/lib/GuidedPlay.svelte');
  const written = name => {
    const declaration = find(guided.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === name);
    return guided.source.slice(declaration.start, declaration.end);
  };
  const answered = async (agent, last, focused = 'the palette') => {
    const held = [], state = { blocked: false, closed: false, busy: false, failure: '', analysis: null, position: {}, state: { stage: 'decision', agent }, game: { log: ['East discarded', last] },
      isTrained: agent => agent === 'full', promptHeading: 'the question', document: { querySelector: selector => selector, activeElement: focused }, holdStill: node => held.push([node, state.analysis]),
      adviser: { ask: async (_table, _agent, { onanswer, ondone }) => { onanswer('the advice'); ondone(); } } };
    await vm.runInContext(`${written('holdCorrected')}\n${written('analyze')}\nanalyze`, vm.createContext(state))('this table');
    assert.deepEqual([state.analysis, state.busy], ['the advice', false]);
    return held;
  };
  // Before the answer is drawn, and only for a correction that left the
  // question as it was: focus goes on to a new one.
  const corrected = 'Corrected your hand: 1 characters → 4 characters';
  assert.deepEqual(await answered('full', corrected), [['.guided-play .correct', null]]);
  assert.deepEqual(await answered('full', corrected, 'the question'), []);
  assert.deepEqual(await answered('full', 'You drew the 4 characters'), []);
  for (const agent of ['club', 'beginner']) assert.deepEqual(await answered(agent, corrected), []);
  // So begins the line of every correction in the guide's history.
  const lines = readFileSync(new URL('../src/lib/guided-game.js', import.meta.url), 'utf8').match(/(?:label = |return )`Corrected /g);
  assert.equal(lines.length, 5);
  // The palette itself is held for the same agent as the advice goes.
  assert.match(guided.source, /still=\{isTrained\(state\.agent\)\} onadd=\{correct\}/);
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
  result.context = vm.createContext(result); for (const name of ['standing', 'wanted', 'asked', 'unfinished']) result[name] = given(name);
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

test('the second press of a double tap brings no question up over the advice that the first one brought', () => {
  const { source, ast } = component('../src/lib/GuidedPlay.svelte'), node = find(ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === 'choose');
  const asked = [], taken = [], state = { analysis: { choices: [] }, analyzedKey: 'now', decisionKey: () => 'now', blocked: false, closed: false, borrowed: [], JSON, repeatedClick,
    window: { confirm(words) { asked.push(words); return true; } }, step: (event, press, answered) => taken.push([event.choice.label, answered]) };
  const choose = vm.runInContext(`(${source.slice(node.start, node.end)})`, vm.createContext(state));
  choose({ label: 'calls a triplet' }, { detail: 2 });
  assert.deepEqual([asked, taken], [[], []]);
  choose({ label: 'calls a triplet' }, { detail: 1 });
  assert.deepEqual([asked, taken], [['Record this physical move: calls a triplet?'], [['calls a triplet', true]]]);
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

test('a review of the game that is open stays when another window takes the match on, and once closed goes, with focus on the line that says so', async () => {
  const written = name => { const node = find(app.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === name); return app.source.slice(node.start, node.end); };
  for (const reviewingGame of [true, false]) {
    const asked = [], state = { saveConflict: '', session: { dispose() {} }, reviewingGame, standings: [{}], customDialog: null, view: { phase: 'over' }, focusReload() { asked.push('Reload'); },
      dropGameReview() { asked.push('dropped'); }, leaveReviewEntry() {}, tick: async () => {}, RESULT_SHEET: '', matchMedia: () => ({ matches: false }),
      document: { querySelector: selector => { asked.push(selector); return { focus() {}, scrollIntoView() {} }; } } };
    const context = vm.createContext(state), [stop, close] = ['stopForConflict', 'closeGameReview'].map(name => vm.runInContext(`(${written(name)})`, context));
    stop('Another window has saved a newer match.');
    assert.deepEqual(asked.splice(0), reviewingGame ? [] : ['dropped']);
    if (!reviewingGame) continue;
    await close();
    assert.deepEqual(asked.splice(0), ['dropped', '.standings [data-standings-failure]'], 'nothing could open it again');
    // At a hand's result, the line beside the result's buttons.
    Object.assign(state, { reviewingGame: true, standings: null });
    await close();
    assert.equal(asked.at(-1), '.screen [data-result-failure]');
    // With the match still this window's, the button that opened it, the review kept.
    Object.assign(state, { reviewingGame: true, session: {}, saveConflict: '', standings: [{}] }); asked.length = 0;
    await close();
    assert.deepEqual(asked, ['.standings [data-review-game]']);
    // While a hand is played no such line stands there: the alert's Reload takes a focus that is lost.
    // The custom table's dialog is closed before that, as it hands focus back to its menu.
    for (const phase of ['act', 'call']) { Object.assign(state, { session: null, reviewingGame: true, view: { phase }, customDialog: { close() { asked.push('dialog closed'); } } }); asked.length = 0; stop('Another window has saved a newer match.'); assert.deepEqual(asked, ['dialog closed', 'Reload'], phase); }
  }
});

/** The result's own listener for a screen that turns (ScoreScreen), run on
 * stand-ins: `focus` is where focus is, by the selectors `closest` finds it
 * under, and `meanwhile` happens while the page is still easing. Answers what
 * it did to the page, and `minimized`, whether the sheet has stepped aside. */
async function turning({ focus = [], meanwhile = () => {}, sheet = false, folded = false, ...values }) {
  const result = component('../src/lib/ScoreScreen.svelte'), done = [], heard = [];
  const mounted = find(result.ast.instance, node => node.type === 'CallExpression' && node.callee?.name === 'onMount').arguments[0];
  const at = under => ({ closest: selector => (selector.split(', ').some(part => under.includes(part))
    ? { querySelector: () => ({ scrollIntoView: options => done.push(`the places, ${options.block}, with focus left`) }) } : null) });
  let easing = 3;
  const state = { finalHand: true, reviewed: false, choosing: false, gameReviewOpen: false, minimized: false, RESULT_SHEET: 'sheet', CSSTransition: class {},
    sheet: { scrollIntoView() { done.push('the result'); } }, onstandings() { done.push('the places, with focus'); },
    matchMedia: query => ({ matches: query === 'sheet' ? sheet : !sheet, addEventListener: (_, act) => heard.push(act), removeEventListener() {} }),
    document: { activeElement: at(focus), getAnimations: () => { assert.ok(easing > -50, 'it waits for ever'); return [...(easing-- > 0 ? [new state.CSSTransition()] : []), ...(folded ? [Object.assign(new state.CSSTransition(), { playState: 'finished' })] : [])]; } },
    requestAnimationFrame: act => setImmediate(act), ...values };
  vm.runInContext(`(${result.source.slice(mounted.start, mounted.end)})()`, vm.createContext(state));
  const turned = heard[0]();
  meanwhile(state, at);
  await turned;
  return { done, minimized: state.minimized };
}

test("as the screen turns the page goes back to where the game ended, but not from under its review, the last hand's notes or the next watched game's agents, nor with focus taken from a button of the standings", async () => {
  for (const focus of [[], ['.screen'], ['.result-chip']]) assert.deepEqual(await turning({ focus }), { done: ['the places, with focus'], minimized: true });
  // A transition that a folded panel keeps on the list, finished, is not waited for.
  assert.deepEqual((await turning({ folded: true })).done, ['the places, with focus']);
  // On their heading or on one of their buttons, focus is where it should be.
  assert.deepEqual((await turning({ focus: ['.standings'] })).done, ['the places, start, with focus left']);
  // Notes that were open as the game ended keep nobody from the places, only
  // somebody who is reading them, with focus there or, after a tap in Safari,
  // nowhere. In Watch the same with the next game's agents.
  for (const [open, place] of [['reviewed', '.review'], ['choosing', '.watch-setup']]) {
    for (const [focus, done] of [[[place], []], [[], []], [['.standings'], ['the places, start, with focus left']], [['.screen'], ['the places, with focus']], [['.result-chip'], ['the places, with focus']]]) {
      assert.deepEqual(await turning({ [open]: true, focus }), { done, minimized: done.length > 0 }, `${open}, focus in ${focus[0] ?? 'nothing'}`);
    }
  }
  const { expression } = find(watch.ast.fragment, node => node.type === 'Component' && node.name === 'ScoreScreen').attributes.find(a => a.name === 'choosing').value;
  assert.equal(watch.source.slice(expression.start, expression.end), 'setupOpen');
  // The review of the game covers the page, and closing it brings the page to
  // the button that opened it, whether that comes before the page has settled
  // or, in another order of the same moment, before it hears of the turn.
  const closed = (state, at) => Object.assign(state, { gameReviewOpen: false, document: { ...state.document, activeElement: at(['.standings']) } });
  assert.deepEqual((await turning({ gameReviewOpen: true })).done, []);
  assert.deepEqual((await turning({ gameReviewOpen: true, meanwhile: closed })).done, []);
  assert.deepEqual((await turning({ meanwhile: closed })).done, ['the places, start, with focus left']);
  // The review of the game so far, over a hand's result, the same.
  const hand = { finalHand: false };
  assert.deepEqual(await turning(hand), { done: ['the result'], minimized: false });
  assert.deepEqual((await turning({ ...hand, gameReviewOpen: true, meanwhile: closed })).done, []);
  for (const values of [{ sheet: true }, { minimized: true }]) assert.deepEqual((await turning({ ...hand, ...values })).done, [], 'a sheet, up or put aside, stays as it is');
});

test("the alert that another window has Play's match is Play's alone: its button would end a watched game", () => {
  const alert = find(app.ast.fragment, node => node.type === 'IfBlock' && /^\{#if saveConflict/.test(app.source.slice(node.start, node.start + 20)));
  assert.match(app.source.slice(alert.start, alert.end), /Reload latest match/);
  const shown = state => Boolean(vm.runInContext(app.source.slice(alert.test.start, alert.test.end), vm.createContext(state)));
  for (const [mode, says] of [['play', true], ['watch', false], ['physical', false], ['guided', false]]) assert.equal(shown({ saveConflict: 'newer', mode }), says, mode);
  assert.equal(shown({ saveConflict: '', mode: 'play' }), false);
});

test('Watch marks the followed hand furiten by the waits on the screen, not by a flag that a quad of its own has left behind', async () => {
  const { isFuriten } = await import('../src/lib/ui.js');
  const mark = find(watch.ast.fragment, node => node.type === 'IfBlock' && node.consequent.nodes[0]?.fragment?.nodes[0]?.data?.startsWith('Furiten'));
  for (const [waits, flag, marked] of [[['4p'], false, true], [['1m'], true, false]]) {
    const view = { phase: 'act', furiten: flag, waits, seats: [{ drawn: '9p', riichi: false, discards: [{ tile: '4p' }] }] };
    assert.equal(vm.runInContext(watch.source.slice(mark.test.start, mark.test.end), vm.createContext({ isFuriten, view })), marked, `waiting on ${waits}, the flag ${flag}`);
  }
});

test('Enter held down presses nothing twice in Play and in Watch, and the hand\'s keys are Play\'s alone', async () => {
  const declaration = find(app.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === 'onKey');
  const { heldPress } = await import('../src/lib/ui.js'), button = { closest: selector => (/\bbutton\b/.test(selector) ? button : null) };
  for (const [mode, letGo, asked] of [['play', true, 1], ['watch', true, 0], ['physical', false, 0], ['guided', false, 0]]) {
    let prevented = 0, hand = 0;
    const onKey = vm.runInContext(`(${app.source.slice(declaration.start, declaration.end)})`, vm.createContext({ mode, heldPress, shortcuts: true, myTurn: true, busy: false, failure: '',
      handElement: {}, acceptsHandKey: () => { hand++; return false; } }));
    const press = values => onKey({ key: 'Enter', repeat: false, target: button, preventDefault() { prevented++; }, ...values });
    await press({ repeat: true });
    assert.equal(Boolean(prevented), letGo, `${mode}, a repeat`);
    prevented = 0; await press();
    assert.deepEqual([prevented, hand], [0, asked], `${mode}, a press of its own`);
  }
});

test('the ways on beside a failure in Watch give a keyboard\'s focus to the next button at once, and to the new failure where an agent fails again, and take it from nowhere else', async () => {
  const written = name => { const node = find(watch.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === name); return watch.source.slice(node.start, node.end); };
  const { land, pressedByKeyboard } = await import('../src/lib/ui.js');
  // By keyboard or not, whether an agent fails again, and whether the watcher goes elsewhere meanwhile.
  for (const way of ['retry', 'watchWithClub']) for (const [detail, fails, leaves, meanwhile, after] of [[0, false, false, 'next', 'next'], [0, true, false, 'next', 'retry'], [0, true, true, 'next', 'settings'], [1, true, false, 'page', 'page']]) {
    const page = {}, document = { body: page, activeElement: page }, at = () => (document.activeElement === page ? 'page' : document.activeElement.name);
    const place = name => ({ name, focus() { document.activeElement = this; }, scrollIntoView() {}, querySelector: () => place('retry') });
    let answer; const prepare = () => new Promise(resolve => { answer = resolve; });
    class WatchSession { prepare() { return prepare(); } }
    const state = { document, tick: async () => {}, land, pressedByKeyboard, nextButton: place('next'), failureRow: null, watch: { lineup: ['full', 'club'], prepare, dispose() {}, match: { progressed: false } }, isTrained: agent => agent === 'full',
      WatchSession, lineup: [], Game: null, evaluateAgent: null, update: null, analyzePolicy: null, speed: 1400, auto: false, holdAtHandEnd: true };
    const done = vm.runInContext(`${['mayEnd', 'toNextButton', 'start', 'watchWithClub', 'retry', 'goOn'].map(written).join('\n')}\n(press => goOn(press, ${way}))`, vm.createContext(state))({ detail });
    await new Promise(setImmediate);
    assert.equal(at(), meanwhile, `${way}: while they think, or the network is fetched`);
    if (leaves) place('settings').focus();
    if (fails) state.failureRow = place('failure');
    answer(); await done;
    assert.equal(at(), after, `${way}: ${fails ? 'as one fails again' : 'as they have answered'}`);
  }
  assert.match(watch.source, /onclick=\{press => goOn\(press, retry\)\}>Retry agent</);
});

test('where an opponent fails after a move by keyboard in Play, or another window has the match, focus goes to the first way on, and is taken from nobody', async () => {
  const node = find(app.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === 'choose'), body = {}, tile = {}, elsewhere = {};
  // How the move was made, what stops it, and where focus is as it does: the pressed tile's goes to the page with the tile.
  for (const [byKeyboard, stops, after, focused] of [[true, 'failure', body, 'the first way on'], [false, 'failure', body, body], [true, 'failure', elsewhere, elsewhere], [true, '', body, 'the hand'],
    [true, 'window', body, 'Reload'], [false, 'window', body, body], [true, 'window', elsewhere, elsewhere]]) {
    const document = { body, activeElement: tile, querySelector: selector => (stops === 'failure' && selector === '.recovery-actions button' ? { focus() { document.activeElement = 'the first way on'; } } : null) };
    const state = { document, busy: false, view: { phase: 'act' }, $state: { snapshot: view => view }, callElement: null, picked: 0, selected: 0, beaten: '', tick: async () => {}, failure: '', recovery: false, saveConflict: '', reloadButton: null,
      overtaken: () => '', shortcuts: true, touch: false, handElement: { contains: element => element === tile, focus() { document.activeElement = 'the hand'; } } };
    state.session = { closed: false, async choose() { document.activeElement = after; if (stops === 'failure') Object.assign(state, { failure: 'The network could not be read', recovery: true });
      // The page lets go of the match as another window has it (stopForConflict).
      if (stops === 'window') Object.assign(state, { saveConflict: 'Another window is playing', session: null, reloadButton: { focus() { document.activeElement = 'Reload'; } } }); } };
    await vm.runInContext(`(${app.source.slice(node.start, node.end)})`, vm.createContext(state))({ kind: 'discard', tile: '1m' }, byKeyboard);
    assert.equal(document.activeElement, focused, `${byKeyboard ? 'by keyboard' : 'by finger'}, ${stops || 'answered'}`);
  }
});

test('Reload saved table hands focus on to the heading of the screen, which the page shows for a keyboard alone', async () => {
  const declaration = find(physical.ast.instance, node => node.type === 'FunctionDeclaration' && node.id?.name === 'reload');
  const done = [], state = { closed: false, heading: 'the heading', load: async () => done.push('loaded'), tick: async () => {}, pressedByKeyboard: press => press.detail === 0, land: (...where) => done.push(where) };
  const reload = vm.runInContext(`(${physical.source.slice(declaration.start, declaration.end)})`, vm.createContext(state));
  await reload({ detail: 0 }); await reload({ detail: 1 });
  assert.deepEqual(done, ['loaded', ['the heading', true], 'loaded', ['the heading', false]]);
  assert.match(physical.source, /<h2 tabindex="-1" bind:this=\{heading\}>/);
  assert.match(physical.source, /<button bind:this=\{reloadButton\} onclick=\{reload\}>Reload saved table<\/button>/);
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
    // `record` is the table the record holds as Play is opened, the one it
    // held as the page was loaded (`storedTable`) unless a test says so.
    standInFor, storedTable: null, returnTable: undefined, matchMedia: () => ({ matches: false }), RESULT_SHEET: '(max-width: 760px)',
    storage: null, touch: false, record: values.storedTable, readSettings: () => ({ opponents: state.record }),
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
  // The table another window has stored since the page was loaded counts, and
  // the page's own where the record is gone.
  for (const [loaded, record, standsInFor] of [[trained, club, null], [club, trained, trained], [trained, undefined, trained]]) {
    ({ state, run } = await restoring([], 'saved-match', { mode: 'play', storedTable: loaded, record, restored: { opponents: club, over: false } }));
    run();
    assert.deepEqual(state.returnTable, standsInFor, `${loaded[0]} as the page was loaded, ${record?.[0]} now`);
  }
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
