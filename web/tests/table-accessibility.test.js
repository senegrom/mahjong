import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { render } from 'svelte/server';
import { HELD_ELSEWHERE, RELOAD_TO_CONTINUE, RESULT_SHEET, meldWords, openHands } from '../src/lib/ui.js';
import { TILE_TYPES, tileWords } from '../src/lib/tiles.js';
import { TILE_FACE_OPTIONS, tileImage } from '../src/lib/tile-faces.js';
import { componentLoader, moduleUrl } from './fixtures/load-component.js';
import { text } from './fixtures/markup-text.js';

// Server-render the production components and the components they nest.
const component = componentLoader();
const html = async (path, props) => render(await component(path), { props }).body;
const seat = (wind, player, extra = {}) => ({ seat: wind, player, hand_size: 13, melds: [], discards: [], score: 25000,
  riichi: false, turn: false, controller: player ? 'club' : undefined, ...extra });

test('only a real toggle announces a pressed state', async () => {
  assert.doesNotMatch(await html('Tile.svelte', { tile: '1m', onclick() {} }), /aria-pressed/);
  assert.doesNotMatch(await html('Tile.svelte', { tile: '1m', onclick() {}, selected: true }), /aria-pressed/,
    'a suggested tile that plays a move is not a pressed toggle');
  assert.match(await html('HandTile.svelte', { tile: '1m', onclick() {}, toggle: true, selected: true }), /aria-pressed="true"/);
  assert.match(await html('HandTile.svelte', { tile: '1m', onclick() {}, toggle: true }), /aria-pressed="false"/);
});

test('a hand tile is a toggle only when a press selects it for confirmation', async () => {
  const view = { phase: 'act', round: 'east', kyoku: 1, wall: 60, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [],
    dora: [], safe: [], shanten: 1, waits: [], waits_left: [], furiten: false, pending_discard: null, pending_from: null, outcome: null,
    seats: [seat('east', 0, { hand: ['1m', '2m'], drawn: '3m', turn: true }), seat('south', 1), seat('west', 2), seat('north', 3)] };
  const hand = props => html('app/PlayerHand.svelte', { view, engine: null, closed: false, hints: false, busy: false, blocked: false,
    discardChoices: ['1m', '2m', '3m'].map(tile => ({ kind: 'discard', tile })), picked: null, selected: null,
    canDiscard: () => true, selectTile() {}, syncHandFocus() {}, ...props });
  const pressed = markup => [...markup.matchAll(/<button class="tile [^>]*>/g)].map(([button]) => button.match(/aria-pressed="(\w+)"/)?.[1] ?? null);
  // Without confirmation a press discards: a plain button, even under the
  // arrow keys' marker.
  assert.deepEqual(pressed(await hand({ confirmDiscards: false, picked: 0 })), [null, null, null]);
  // With it, a press selects the tile, and the selection is its pressed state.
  assert.deepEqual(pressed(await hand({ confirmDiscards: true, selected: 1 })), ['false', 'true', 'false']);
  // The arrow keys' marker is drawn as a selection is, and named so, but no
  // press selected its tile: only the selected tile is announced as pressed.
  const marked = await hand({ confirmDiscards: true, picked: 0 });
  assert.deepEqual(pressed(marked), ['false', 'false', 'false']);
  assert.match(marked, /<button class="tile [^"]*\bselected\b[^"]*"[^>]*data-hand-index="0"/);
  assert.deepEqual(pressed(await hand({ confirmDiscards: true, picked: 0, selected: 1 })), ['false', 'true', 'false']);
});

test('tile entry names tiles in words and its buttons are plain buttons', async () => {
  const body = await html('TileEntry.svelte', { label: 'Your starting hand', tiles: ['1m'], onchange() {}, expanded: true });
  assert.match(body, /aria-label="Remove 1 characters"/);
  assert.match(body, /aria-label="Add 9 bamboo to Your starting hand"/);
  assert.match(body, /aria-label="Add red dragon to Your starting hand"/);
  assert.doesNotMatch(body, /Remove 1m|Add 9s /);
  assert.doesNotMatch(body, /aria-pressed/);
  assert.match(body, /class="palette[^"]*" role="group" aria-label="Your starting hand"/);
});

test('one thing has one name in every mode: minipoints, riichi bets, and each mode what its button says', async () => {
  const root = new URL('../src/lib/', import.meta.url), words = {};
  // What a component's markup and its strings say, without comments, styles
  // or the names its code gives things, its classes among them. A single word
  // counts as well: "40 fu" is written as a number and one.
  for (const name of ['ScoreScreen', 'AgentWatch', 'GuidedPlay', 'GuidedResult', 'PhysicalPlay', 'app/MatchTable', 'app/AppSettings']) {
    const source = await readFile(new URL(`${name}.svelte`, root), 'utf8'), said = [];
    const visit = node => {
      if (!node || typeof node !== 'object' || (node.type === 'Attribute' && node.name === 'class')) return;
      if (node.type === 'Text') said.push(node.data);
      else if (node.type === 'Literal' && typeof node.value === 'string') said.push(node.value);
      else if (node.type === 'TemplateElement') said.push(node.value.cooked);
      else if (node.type !== 'Comment' && node.type !== 'StyleSheet') for (const [key, value] of Object.entries(node)) if (!['parent', 'leadingComments', 'trailingComments', 'css'].includes(key)) visit(value);
    };
    visit(parse(source, { modern: true }));
    words[name] = said.join('\n');
  }
  for (const [name, said] of Object.entries(words)) {
    assert.doesNotMatch(said, /\bfu\b/i, `${name} says minipoints`);
    assert.doesNotMatch(said, /\b(?:sticks?|riichi pot)\b/i, `${name} says riichi bets`);
  }
  const settings = words['app/AppSettings'];
  for (const [mode, heading] of [['AgentWatch', 'Agent watch'], ['GuidedPlay', 'Guided physical game'], ['PhysicalPlay', 'Physical agent play']]) {
    assert.match(await readFile(new URL(`${mode}.svelte`, root), 'utf8'), new RegExp(`<h2[^>]*>${heading}</h2>`));
    assert.ok(settings.includes(heading), `and the menu of modes says ${heading}`);
  }
});

test('labelled containers carry a role, so screen readers read their names', async () => {
  assert.match(await html('Discards.svelte', { discards: [{ tile: '3p', riichi: false, claimed: false, drawn: false }] }),
    /role="group" aria-label="discards"/);
  const melds = await html('Melds.svelte', { melds: [
    { kind: 'pon', tiles: ['5s', '5s', '5s'], from: 'left', claimed_tile: '5s' },
    { kind: 'chii', tiles: ['4m', '5m', '6m'], from: 'left', claimed_tile: '5m' },
  ] });
  assert.match(melds, /role="group" aria-label="Pon of 5 bamboo"/);
  assert.match(melds, /role="group" aria-label="Chii of 4–5–6 characters"/);
  const dealer = await html('Seat.svelte', { seat: seat('south', 1), dealer: true });
  assert.match(dealer, /<div class="held[^"]*" role="img" aria-label="13 tiles in hand"/);
  // The badge's own text is read; a label on a plain span would be ignored.
  assert.match(dealer, /<span class="dealer-badge[^"]*">Dealer<\/span>/);
  assert.match(dealer, /role="img" aria-label="Club opponent"/);
  assert.match(await html('HandTile.svelte', { tile: '1m', remaining: 2, showRemaining: true }),
    /<span class="copy-count[^"]*" role="img" aria-label="2 unseen 1 characters remain"><span title="2 unseen 1 characters remain"[^>]*>2<\/span><\/span>/);
  assert.equal(meldWords({ kind: 'concealed-kan', tiles: ['7z', '7z', '7z', '7z'] }), 'Concealed kan of red dragon');
});

test('an open kan is named as one, whichever table it is on', async () => {
  // The game's view calls it 'claimed-kan'; the physical and guided tables call it 'kan'.
  const melds = await html('Melds.svelte', { melds: [{ kind: 'claimed-kan', tiles: ['5s', '5s', '5s', '5s'], from: 'across', claimed_tile: '5s' }] });
  assert.match(melds, /role="group" aria-label="Open kan of 5 bamboo"/);
  assert.equal(meldWords({ kind: 'kan', tiles: ['5s', '5s', '5s', '5s'] }), 'Open kan of 5 bamboo');
  assert.equal(meldWords({ kind: 'extended-kan', tiles: ['5s', '5s', '5s', '5s'] }), 'Added kan of 5 bamboo');
  // To the eye the two are told apart by the tiles lying sideways: the claimed one, and beside it the one added.
  const lying = async kind => [...(await html('Melds.svelte', { melds: [{ kind, tiles: ['5s', '5s', '5s', '5s'], from: 'right', claimed_tile: '5s' }] }))
    .matchAll(/<span class="tile ([^"]*)"/g)].map(([, classes]) => classes.split(/\s+/).includes('rotated'));
  assert.deepEqual(await lying('claimed-kan'), [false, false, false, true]);
  assert.deepEqual(await lying('extended-kan'), [false, false, true, true]);
  assert.deepEqual(await lying('concealed-kan'), [false, false, false, false]);
});

test('riichi, calls, an offered discard and a selection are said by regions already in the page', async () => {
  // A screen reader listens to a live region only once it exists, and JAWS
  // and NVDA often miss one inserted along with its words. So each region is
  // rendered, empty, before there is anything to say.
  const said = markup => [...markup.matchAll(/<(?:span|p) class="visually-hidden[^"]*" role="status">([^<]*)<\/(?:span|p)>/g)]
    .map(match => match[1]);
  // A seat has one for riichi, which lasts, and one for calls, which go again.
  assert.deepEqual(said(await html('Seat.svelte', { seat: seat('south', 1) })), ['', '']);
  const riichi = await html('Seat.svelte', { seat: seat('south', 1, { riichi: true }) });
  // In a review the step bar says what a step has changed: the seat's own words are there to be read, and not said as well.
  const reviewed = await html('Seat.svelte', { seat: seat('south', 1, { riichi: true }), review: true });
  assert.match(reviewed, />South declared riichi</);
  assert.doesNotMatch(reviewed, /role="status"/);
  assert.deepEqual(said(riichi), ['South declared riichi', '']);
  // The badge is for the eye; the region says the same and names the seat.
  assert.match(riichi, /<span class="called[^"]*" aria-hidden="true">Riichi<\/span>/);

  const view = extra => ({ phase: 'act', round: 'east', kyoku: 1, wall: 60, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'],
    dora_types: [], dora: [], safe: [], shanten: 1, waits: [], waits_left: [], furiten: false, pending_discard: null, pending_from: null,
    outcome: null, seats: [seat('east', 0, { hand: ['5s'], drawn: null }), seat('south', 1), seat('west', 2), seat('north', 3)], ...extra });
  const choices = props => html('app/TurnChoices.svelte', { view: view(), shownDora: [], busy: false, thinking: false, failure: '',
    saveConflict: '', loadNote: '', pendingOpponent: null, myTurn: true, confirmDiscards: true, shortcuts: false, touch: false,
    selectedTile: null, callChoices: [], choose() {}, discard() {}, oncancel() {}, ...props });
  assert.deepEqual(said(await choices({})), ['']);
  const call = await choices({ view: view({ phase: 'call', pending_discard: '5s', pending_from: 'south' }), myTurn: false,
    callChoices: [{ kind: 'pon', tile: null }, { kind: 'pass', tile: null }] });
  assert.deepEqual(said(call), ['South discarded the 5 bamboo']);
  const selection = await choices({ selectedTile: '5s' });
  assert.deepEqual(said(selection), ['Selected: 5 bamboo']);
  // To the eye the tile's own lift and Discard's name say it.
  assert.equal(selection.split('Selected: ').length, 2);
  // The panels still come and go for the eye, but not as regions of their own.
  assert.match(call, /class="call-stage/);
  assert.match(selection, /class="confirm-discard/);
  for (const markup of [call, selection]) assert.doesNotMatch(markup, /aria-live/);
});

test('a furiten hand is marked beside the player for as long as it is one, and said once to a screen reader', async () => {
  const view = extra => ({ phase: 'act', round: 'east', kyoku: 1, wall: 40, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [],
    dora: [], safe: [], shanten: 0, waits: ['2p'], waits_left: [2], furiten: true, pending_discard: null, pending_from: null, outcome: null,
    seats: [seat('east', 0, { hand: ['1m'], drawn: '3m', turn: true, riichi: true }), seat('south', 1), seat('west', 2), seat('north', 3)], ...extra });
  const hand = (extra = {}, props = {}) => html('app/PlayerHand.svelte', { view: view(extra), engine: null, closed: false, hints: true, busy: false, blocked: false,
    discardChoices: [], confirmDiscards: false, picked: null, selected: null, canDiscard: () => true, selectTile() {}, syncHandFocus() {}, ...props });
  const marked = markup => /<span class="furiten[^"]*" title="[^"]+">([^<]*)<\/span>/.exec(markup)?.[1] ?? null;
  const said = markup => /<span class="visually-hidden[^"]*" role="status">([^<]*)<\/span>/.exec(markup)?.[1] ?? null;
  const furiten = await hand();
  assert.deepEqual([marked(furiten), said(furiten)], ['Furiten · no ron', 'You are furiten: no win on a discard.']);
  assert.ok(furiten.indexOf('class="furiten') < furiten.indexOf('class="hand '), 'in the header, beside Riichi');
  // Not furiten, or over: no mark, and the line for a screen reader waits empty.
  for (const extra of [{ furiten: false }, { phase: 'over' }]) {
    const quiet = await hand(extra);
    assert.deepEqual([marked(quiet), said(quiet)], [null, '']);
  }
  assert.equal(marked(await hand({}, { hints: false })), null, 'with the hints off nothing marks it');
  // A review steps through many hands: it marks them and announces none.
  const reviewed = await hand({}, { listed: true });
  assert.deepEqual([marked(reviewed), said(reviewed)], ['Furiten · no ron', null]);
});

test('a hand some discard leaves waiting says how to see the waits only where that throws no tile', async () => {
  const view = { phase: 'act', round: 'east', kyoku: 1, wall: 40, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [],
    dora: [], safe: [], shanten: 0, waits: [], waits_left: [], furiten: false, pending_discard: null, pending_from: null, outcome: null,
    seats: [seat('east', 0, { hand: ['1m'], drawn: '3m', turn: true }), seat('south', 1), seat('west', 2), seat('north', 3)] };
  const hint = async props => text(/<span class="hint[^"]*">([^]*?)<\/span>/.exec(await html('app/PlayerHand.svelte', { view, engine: null, closed: false,
    hints: true, busy: false, blocked: false, discardChoices: [], confirmDiscards: false, picked: null, selected: null, canDiscard: () => true,
    selectTile() {}, syncHandFocus() {}, ...props }))[1]);
  assert.equal(await hint({ confirmDiscards: true }), 'Select a discard to see its waits');
  assert.equal(await hint({ confirmDiscards: true, keys: true }), 'Select a discard to see its waits');
  assert.equal(await hint({ keys: true }), "Ready hand: the arrow keys show each discard's waits");
  assert.equal(await hint({}), 'Ready hand', 'a press throws the tile, and no key previews it');
});

test("the turn's prompt says its sentence alone, in a live region, and the hand's description, which is none, names the keys", async () => {
  // The hand takes focus as the turn comes (App) and the tile guide gives the
  // keys, so the prompt shows its sentence alone. A screen reader hears the
  // sentence from the prompt, a live region, and the keys from the hand's
  // description as the hand takes focus: the description is no live region
  // and repeats nothing of the prompt, so a turn is not heard twice.
  const view = { phase: 'act', round: 'east', kyoku: 1, wall: 60, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [],
    dora: [], safe: [], shanten: 1, waits: [], waits_left: [], furiten: false, pending_discard: null, pending_from: null, outcome: null,
    seats: [seat('east', 0, { hand: ['1m', '2m'], drawn: '3m', turn: true }), seat('south', 1), seat('west', 2), seat('north', 3)] };
  const choices = props => html('app/TurnChoices.svelte', { view, shownDora: [],
    busy: false, thinking: false, failure: '', saveConflict: '', loadNote: '', pendingOpponent: null, myTurn: true, confirmDiscards: false,
    shortcuts: true, touch: false, selectedTile: null, callChoices: [], choose() {}, discard() {}, oncancel() {}, ...props });
  // The prompt: what its live region says, and what stands beside that.
  const prompt = markup => {
    const [, said, beside] = /<p class="prompt[^"]*"><span role="status"[^>]*>([^<]*)<\/span>([^]*?)<\/p>/.exec(markup);
    return [text(said), text(beside)];
  };
  // The hand's description: its attributes, and its words.
  const help = markup => /<p id="hand-help"([^>]*)>([^<]*)<\/p>/.exec(markup).slice(1);
  const turn = await choices({});
  assert.deepEqual(prompt(turn), ['Your turn. Choose a tile to discard.', '']);
  assert.deepEqual(prompt(await choices({ confirmDiscards: true })), ['Your turn. Select a tile, then confirm the discard.', '']);
  const [attributes, keys] = help(turn);
  assert.equal(keys, 'Focus your hand to use arrows and Enter.');
  // A call that another player's beat is said before what comes next.
  assert.deepEqual(prompt(await choices({ overtaken: "West's pon took the tile." })), ["West's pon took the tile. Your turn. Choose a tile to discard.", '']);
  assert.deepEqual(prompt(await choices({ overtaken: "West's pon took the tile.", busy: true, thinking: true })), ['Trained opponents are thinking…', '']);
  // Another window has the match: the prompt says what the page tells it to.
  assert.deepEqual(prompt(await choices({ saveConflict: HELD_ELSEWHERE })), ['Another window is playing this match.', '']);
  assert.match(attributes, /class="visually-hidden[^"]*"/);
  assert.doesNotMatch(attributes, /role=|aria-live/, 'the description is no live region');
  const hand = await html('app/PlayerHand.svelte', { view, engine: null, closed: false, hints: false, busy: false, blocked: false,
    discardChoices: [], confirmDiscards: false, picked: null, selected: null, canDiscard: () => true, selectTile() {}, syncHandFocus() {} });
  assert.match(hand, /<div class="hand\b[^"]*"[^>]*aria-describedby="hand-help"/);
  // On a touch screen, with the shortcuts off, or off the player's turn,
  // there are no keys to name.
  for (const props of [{ touch: true }, { shortcuts: false }, { myTurn: false }, { busy: true }]) {
    assert.equal(help(await choices(props))[1], '', JSON.stringify(props));
  }
  // While a Trained opponent waits for a download, the prompt says what it
  // waits for and shows how far it has got beside that, outside the live
  // region: said with it, every percent would be read out.
  const waiting = { busy: true, thinking: true, myTurn: false, pendingOpponent: { player: 1, position: 'Right' } };
  const download = await choices({ ...waiting, loadNote: 'downloading the trained network (59 MB) 37%' });
  assert.deepEqual(prompt(download), ['downloading the trained network (59 MB)', '37%']);
  assert.match(download, /<\/span>(?:<!--[^>]*-->)* <span data-figure[^>]*>37%<\/span>/, 'a space parts the words and the figure');
  assert.deepEqual(prompt(await choices({ ...waiting, loadNote: 'saving the game, then downloading the trained network (59 MB)' })),
    ['saving the game, then downloading the trained network (59 MB)', '']);
  // Without a note the opponent just thinks, and nothing else shows a figure.
  assert.deepEqual(prompt(await choices(waiting)), ['Right Trained opponent is thinking…', '']);
  assert.deepEqual(prompt(await choices({ busy: true, myTurn: false, loadNote: 'left over 50%' })), ['Playing the turn…', '']);
  assert.deepEqual(prompt(await choices({ ...waiting, failure: 'offline', loadNote: 'downloading the network 50%' })),
    ['Choose a recovery option above to continue.', '']);
  // Club meanwhile is offered only where App gives it, which is while the
  // wait is a download; what it does is in its title, not on the table.
  assert.doesNotMatch(download, /data-club-meanwhile/);
  const offered = await choices({ ...waiting, loadNote: 'downloading the trained network (59 MB) 37%', onclub() {} });
  assert.match(offered, /<button class="app-control[^"]*" data-club-meanwhile[^>]*title="Club plays the Trained opponents' seats for this match\. [^"]*"[^>]*>Play Club meanwhile<\/button>/);
  assert.ok(offered.indexOf('id="hand-help"') < offered.indexOf('data-club-meanwhile'), 'after the prompt');
  // In one line with it, where there is room, and that line is the same without the offer: its live words are not built anew.
  assert.deepEqual([...new Set([offered, download].map(markup => /<div class="(said[^"]*)">/.exec(markup)[1]))].length, 1);
});

test("the custom table says in one line that opponents keep their type, and what each type plays in its option's title", async () => {
  const dialog = props => html('app/OpponentDialog.svelte', { customDialog: null, draftOpponents: ['club', 'beginner', 'club'],
    opponents: ['club', 'club', 'club'], trainedAvailable: true, ready: true, saveConflict: '', startCustomTable() {}, ...props });
  const lines = markup => [...markup.matchAll(/<p\b[^>]*>([^]*?)<\/p>/g)].map(([, said]) => text(said));
  const line = 'Opponents keep their type as the seat winds change.';
  const offered = await dialog({});
  assert.deepEqual(lines(offered), [line]);
  const plays = [['beginner', 'Plays simply'], ['club', 'Uses tile efficiency and defence'],
    ['neural', 'Plays the network picked under Trained network in the settings; all Trained players share one loaded model']];
  assert.deepEqual([...offered.matchAll(/<option value="(\w+)"[^>]*\btitle="([^"]*)"/g)].map(([, type, title]) => [type, title]),
    [...plays, ...plays, ...plays], 'in each of the three selects');
  // While the network cannot be had and no Trained player sits at the table,
  // Trained cannot be picked, and a short line says why.
  const unavailable = await dialog({ trainedAvailable: false });
  assert.deepEqual(lines(unavailable), [line, 'The trained network is not available right now.']);
  assert.equal((unavailable.match(/<option value="neural"[^>]*\bdisabled/g) ?? []).length, 3);
  // A Trained player already at the table keeps Trained on offer, unremarked.
  assert.deepEqual(lines(await dialog({ trainedAvailable: false, opponents: ['neural', 'club', 'club'] })), [line]);
});

test('the table inspection names each opponent once: position, wind, score', async () => {
  const view = { round: 'east', kyoku: 1, wall: 70, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [], outcome: null,
    seats: [seat('east', 0), seat('south', 1), seat('west', 2), seat('north', 3)] };
  const body = await html('app/MatchTable.svelte', { view, hints: true, thinking: false, pendingOpponent: null });
  const headings = [...body.matchAll(/<h3[^>]*>([^<]*)<\/h3>/g)].map(match => match[1]);
  assert.deepEqual(headings, ['You · East · 25,000', 'Right · South · 25,000', 'Opposite · West · 25,000', 'Left · North · 25,000']);
  assert.match(body, /class="centre[^"]*" role="group" aria-label="the table"/);
  assert.match(body, /class="indicators[^"]*" role="group" aria-label="dora indicators"/);
});

test('one of something is written as one, and the honba\'s points as points are everywhere', async () => {
  const view = extra => ({ round: 'east', kyoku: 1, wall: 70, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [], outcome: null,
    seats: [seat('east', 0), seat('south', 1, extra?.south), seat('west', 2), seat('north', 3)], ...extra });
  const centre = async extra => {
    const body = await html('app/MatchTable.svelte', { view: view(extra), hints: true, thinking: false, pendingOpponent: null });
    return [text(/<div class="wall[^"]*">([^]*?)<\/div>/.exec(body)[1]), text(/<div class="table-extras[^"]*">([^]*?)<\/div>/.exec(body)?.[1] ?? '')];
  };
  assert.deepEqual(await centre({}), ['70 tiles left', '']);
  assert.deepEqual(await centre({ wall: 1, riichi_sticks: 1, counters: 4 }), ['1 tile left', '4 honba (+1,200) 1 riichi bet']);
  assert.deepEqual(await centre({ wall: 0, riichi_sticks: 2, counters: 1 }), ['0 tiles left', '1 honba (+300) 2 riichi bets']);
  // Four sets called, one tile held.
  assert.match(await html('Seat.svelte', { seat: seat('south', 1, { hand_size: 1 }) }), /aria-label="1 tile in hand"/);
  // Watch counts the same things, a playing game its own.
  const watch = await readFile(new URL('../src/lib/AgentWatch.svelte', import.meta.url), 'utf8');
  for (const word of ['tile', 'riichi bet', 'event']) assert.match(watch, new RegExp(`\\{(view\\.wall|view\\.riichi_sticks|log\\.length)\\} ${word}\\{\\1 === 1 \\? '' : 's'\\}`), word);
  assert.match(watch, /table\{#if watch\}\{' '\}· following/, 'a space before the dot');
});

// Every displayed tile in some markup: its classes, its accessible name and its hover text, which is on the face inside it:
// on the tile itself it was its description too, and a screen reader said each twice.
const shownTiles = markup => [...markup.matchAll(/<span class="(tile [^"]*)"([^>]*)aria-label="([^"]*)"([^>]*)>(?:<!--[^>]*-->)*<span class="face[^"]*" title="([^"]*)"/g)]
  .map(([, classes, before, label, after, title]) => { assert.doesNotMatch(before + after, /title=/); return { classes: classes.split(/\s+/), label, title }; });
const marks = tile => ['from-draw', 'claimed'].filter(name => tile.classes.includes(name));

test('discard rows mark tiles thrown from the draw and claimed tiles, to the eye and by name', async () => {
  const row = await html('Discards.svelte', { dora: ['5p'], discards: [
    { tile: '3p', drawn: true, riichi: false, claimed: false },
    { tile: '4p', drawn: false, riichi: false, claimed: false },
    { tile: '5p', drawn: true, riichi: true, claimed: true },
    { tile: '6p', riichi: false, claimed: false },
    { tile: '7p', drawn: false, riichi: false, claimed: true },
  ] });
  const tiles = shownTiles(row);
  assert.deepEqual(tiles.map(tile => tile.label), ['3 circles, discarded from the draw', '4 circles',
    '5 circles, claimed, riichi declaration, discarded from the draw, dora', '6 circles', '7 circles, claimed']);
  // The pointer's hover text and the screen reader's name are the same words.
  for (const tile of tiles) assert.equal(tile.title, tile.label);
  assert.deepEqual(tiles.map(marks), [['from-draw'], [], ['from-draw', 'claimed'], [], ['claimed']]);
  for (const name of ['rotated', 'ringed']) assert.ok(tiles[2].classes.includes(name), name);
});

test('the table, the inspection of all discards and your own row all carry both marks', async () => {
  const thrown = { tile: '2s', drawn: true, riichi: false, claimed: false };
  const taken = { tile: '8m', drawn: false, riichi: false, claimed: true };
  const kept = { tile: '9p', drawn: false, riichi: false, claimed: false };
  const own = { tile: '4z', drawn: true, riichi: false, claimed: true };
  const view = { phase: 'call', round: 'east', kyoku: 1, wall: 60, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [],
    dora: [], safe: [], shanten: 1, waits: [], waits_left: [], furiten: false, pending_discard: null, pending_from: null, outcome: null,
    seats: [seat('east', 0, { hand: ['1m'], drawn: null, discards: [own] }), seat('south', 1, { discards: [thrown, taken, kept] }),
      seat('west', 2), seat('north', 3)] };
  // The opponent's row at the table, then the inspection's rows for you and for them.
  const table = shownTiles(await html('app/MatchTable.svelte', { view, hints: true, thinking: false, pendingOpponent: null }))
    .filter(tile => !tile.label.startsWith('east wind'));
  assert.deepEqual(table.map(tile => [tile.label, marks(tile)]), [
    ['2 bamboo, discarded from the draw', ['from-draw']], ['8 characters, claimed', ['claimed']], ['9 circles', []],
    ['north wind, claimed, discarded from the draw', ['from-draw', 'claimed']],
    ['2 bamboo, discarded from the draw', ['from-draw']], ['8 characters, claimed', ['claimed']], ['9 circles', []],
  ]);
  const hand = await html('app/PlayerHand.svelte', { view, engine: null, closed: false, hints: true, busy: false, blocked: false,
    discardChoices: [], picked: null, selected: null, canDiscard: () => false, selectTile() {}, syncHandFocus() {} });
  const discards = shownTiles(hand.slice(hand.indexOf('class="own-discards')));
  assert.deepEqual(discards.map(tile => [tile.label, marks(tile)]), [['north wind, claimed, discarded from the draw', ['from-draw', 'claimed']]]);
});

test("a review's answer to a discard outlines the tile on offer in the discarder's row, and names it so", async () => {
  const thrown = (tile, extra = {}) => ({ tile, drawn: false, riichi: false, claimed: false, ...extra });
  // The tiles a row outlines, by name, past the markers a server render
  // leaves around a snippet and a tile.
  const outlined = markup => [...markup.matchAll(/<span class="offered[^"]*">(?:<!--[^>]*-->)*<span class="tile [^"]*"[^>]*aria-label="([^"]*)"/g)]
    .map(match => match[1]);
  // The row outlines the tile it is given, and its name and hover text say why.
  const row = await html('Discards.svelte', { marked: 1, dora: ['7p'], discards: [thrown('3p'), thrown('7p', { drawn: true })] });
  assert.deepEqual(outlined(row), ['7 circles, discarded from the draw, dora, the tile on offer']);
  assert.deepEqual(shownTiles(row).map(tile => tile.title), ['3 circles', '7 circles, discarded from the draw, dora, the tile on offer']);
  assert.deepEqual(outlined(await html('Discards.svelte', { discards: [thrown('3p'), thrown('7p')] })), []);

  // South let the 7 circles go and the player answers it. West threw one
  // earlier, which is not on offer.
  const view = seats => ({ phase: 'call', round: 'east', kyoku: 1, wall: 50, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'],
    dora_types: [], dora: [], safe: [], shanten: 1, waits: [], waits_left: [], furiten: false, pending_discard: '7p', pending_from: 'south',
    outcome: null, seats });
  const offered = view([seat('east', 0, { hand: ['1m'], drawn: null }), seat('south', 1, { discards: [thrown('3p'), thrown('7p')] }),
    seat('west', 2, { discards: [thrown('7p')] }), seat('north', 3)]);
  const table = props => html('app/MatchTable.svelte', { hints: true, thinking: false, pendingOpponent: null, ...props });
  // A review's table outlines it in South's row alone, not in the inspection
  // of all discards, which lists every row as it lies.
  assert.deepEqual(outlined(await table({ view: offered, review: true })), ['7 circles, the tile on offer']);
  // Play's table names the tile on offer in the call itself, and outlines nothing.
  assert.deepEqual(outlined(await table({ view: offered })), []);
  // A quad offered to be robbed holds every copy of its tile, so no row ends
  // with it, and nothing is outlined.
  const quad = { kind: 'extended-kan', tiles: ['7p', '7p', '7p', '7p'], from: 'left', claimed_tile: '7p' };
  const robbing = view([seat('east', 0, { hand: ['5p', '6p'], drawn: null }), seat('south', 1, { melds: [quad], discards: [thrown('3p')] }),
    seat('west', 2), seat('north', 3)]);
  assert.deepEqual(outlined(await table({ view: robbing, review: true })), []);
});

test("a review's opponents' tiles turned over keep their rack, their number and the drawn tile's place, and say nothing of what they are", async () => {
  const held = { seat: 'south', player: 1, hand: ['1m', '5p', '5z'], drawn: '7z' };
  const rack = props => html('Seat.svelte', { seat: seat('south', 1, { hand_size: 4 }), position: 'Right', hand: held, dora: ['5p'], ...props });
  const list = markup => /<ul class="revealed[^"]*" role="list" aria-label="([^"]*)" data-seat-hand="south">([^]*?)<\/ul>/.exec(markup);
  const open = list(await rack({})), turned = list(await rack({ concealed: true }));
  assert.equal(open[1], "South's tiles, Right (Club)");
  assert.equal(turned[1], "South's tiles, Right (Club), face down");
  // As many tiles in the same rack, the tile just drawn in its place apart.
  const slots = inner => [...inner.matchAll(/<li\b([^>]*)>/g)].map(match => /class="[^"]*\bdrawn\b/.test(match[1]));
  assert.deepEqual(slots(turned[2]), slots(open[2]));
  assert.deepEqual(slots(turned[2]), [false, false, false, true]);
  assert.deepEqual(shownTiles(turned[2]).map(tile => [tile.label, tile.title]), Array(4).fill(['face-down tile', 'face-down tile']));
  // No name, attribute or ring gives a tile away, dora included.
  assert.doesNotMatch(turned[2], /data-tile|characters|circles|dragon|dora|ringed/);
  assert.match(open[2], /data-tile="5p"[^>]*aria-label="5 circles, dora"/);

  // A review's table turns the three opponents' tiles over together.
  const view = { phase: 'act', round: 'east', kyoku: 1, wall: 60, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [],
    outcome: null, seats: [seat('east', 0), seat('south', 1), seat('west', 2), seat('north', 3)] };
  const hands = view.seats.map(({ seat: wind, player }) => ({ seat: wind, player, hand: ['2s', '3s'], drawn: null }));
  const names = markup => [...markup.matchAll(/<ul class="revealed[^"]*" role="list" aria-label="([^"]*)"/g)].map(match => match[1]);
  const table = props => html('app/MatchTable.svelte', { view, hints: true, thinking: false, pendingOpponent: null, hands, review: true, ...props });
  assert.deepEqual(names(await table({ concealed: true })), ["West's tiles, Opposite (Club), face down", "North's tiles, Left (Club), face down",
    "South's tiles, Right (Club), face down"]);
  assert.deepEqual(names(await table({})), ["West's tiles, Opposite (Club)", "North's tiles, Left (Club)", "South's tiles, Right (Club)"]);
});

test("a review's words over a tile are said after its name, and a line is kept for them on every tile of the hand, but not in play", async () => {
  const tag = markup => /<span class="tag[^"]*" aria-hidden="true">([^]*?)<\/span>/.exec(markup);
  const both = await html('HandTile.svelte', { tile: '8s', onclick() {}, disabled: true, selected: true, tag: ['You', 'AI'] });
  assert.equal(text(tag(both)[1]), 'You · AI');
  // Trained AI's word is in its colour; the player's in the tiles'.
  assert.match(tag(both)[1], /<b class="[^"]*\bai\b[^"]*">AI<\/b>/);
  assert.doesNotMatch(tag(both)[1], /<b class="[^"]*\bai\b[^"]*">You<\/b>/);
  assert.match(both, /<button [^>]*aria-label="8 bamboo, selected, your move, Trained AI's choice"[^>]*>(?:<!--[^>]*-->)*<span class="face[^"]*" title="8 bamboo, selected, your move, Trained AI's choice"/);
  assert.match(await html('HandTile.svelte', { tile: '3p', tag: ['Now'] }), /aria-label="3 circles, your pick"/);
  // An untagged tile of the hand keeps the line, empty; play's tiles have none.
  assert.equal(text(tag(await html('HandTile.svelte', { tile: '3p', tag: [] }))?.[1] ?? 'none'), '');
  const play = await html('HandTile.svelte', { tile: '3p' });
  assert.equal(tag(play), null);
  assert.match(play, /aria-label="3 circles"/);
  // A note follows a title the caller gives the tile, too.
  assert.match(await html('Tile.svelte', { tile: '1m', title: 'One', note: 'your pick' }), /title="One, your pick"/);
});

// The tile guide in the settings, as the page draws it.
async function tileGuide() {
  const settings = await html('app/AppSettings.svelte', { tileFace: 'classic', difficulty: 'club', opponents: ['club', 'club', 'club'],
    ready: true, saveConflict: '', trainedAvailable: false,
    offline: { coreReady: true, aiReady: false, hasModel: false, phase: 'ready', progress: 0 },
    changeOpponents() {}, startFresh: () => true, configureTable() {}, downloadAi() {}, onfacechange() {},
    onconfirmationchange() {}, onshortcutschange() {} });
  return settings.slice(settings.indexOf('class="guide'));
}

test('a browser that translates the page leaves the game its words, which change, and may translate the guide, whose words never do', async () => {
  // A translator takes the words' own nodes out of the page, and what Svelte writes into them later is never seen.
  const elements = async name => {
    const found = [], visit = node => {
      if (!node || typeof node !== 'object') return;
      if (Array.isArray(node.attributes)) found.push({ node, given: Object.fromEntries(node.attributes.filter(({ type }) => type === 'Attribute').map(({ name, value }) => [name, value[0]?.data])) });
      for (const [key, value] of Object.entries(node)) if (key !== 'parent') visit(value);
    };
    visit(parse(await readFile(new URL(`../src/${name}`, import.meta.url), 'utf8'), { modern: true }).fragment);
    return found;
  };
  const main = (await elements('App.svelte')).find(({ node }) => node.name === 'main');
  assert.deepEqual([main.given.translate, main.given.lang], ['no', 'en']);
  const files = (await readdir(new URL('../src/', import.meta.url), { recursive: true })).filter(name => name.endsWith('.svelte')).map(name => name.replaceAll('\\', '/'));
  const open = (await Promise.all(files.map(async name => (await elements(name)).filter(({ given }) => given.translate === 'yes').map(({ node, given }) => ({ name, node, given }))))).flat();
  assert.deepEqual(open.map(({ name, given }) => [name, given.class]), [['lib/app/AppSettings.svelte', 'guide']]);
  assert.doesNotMatch(JSON.stringify(open[0].node.fragment, (key, value) => (key === 'parent' ? undefined : value)), /"type":"(?:ExpressionTag|IfBlock|EachBlock|RenderTag|HtmlTag|Component)"/);
});

test("the tile guide says what Trained AI's percentages are: how strongly it prefers a move, not a chance of winning, and that riichi and its discard are weighed separately", async () => {
  // The preference line's title says both as well, but a title shows only
  // under a mouse: the guide is where a keyboard or a finger finds them.
  assert.match(await tileGuide(), /<dt[^>]*>Trained AI's percentages<\/dt>\s*<dd[^>]*>How strongly it prefers each move, not a chance of winning\. Declaring riichi and the discard given riichi are weighed separately\.<\/dd>/);
});

test('the tile guide says, after the percentages, what "by rule" stands for: the last hand\'s three rules, in South 4', async () => {
  // "by rule" stands where a ruled move's weight would be, its line a title
  // that shows only under a mouse: the guide is where a finger finds it.
  assert.match(await tileGuide(), /<dd[^>]*>How strongly it prefers each move[^<]*<\/dd>\s*<dt[^>]*>by rule<\/dt>\s*<dd[^>]*>In South 4, the last hand, Trained AI skips riichi where every win leaves it first or none could lift it off last, and declines a win that would leave it last\.<\/dd>/);
});

test("the tile guide says the blue ring is Trained AI's choice in a review, as it is the agent's in Agent watch and the guided game, and gives the review's keys and where each kind works", async () => {
  const guide = await tileGuide();
  /** What the guide says of a term, its swatch passed over. */
  const entry = term => text(new RegExp(`<dt[^>]*>(?:<span class="swatch[^"]*"[^>]*></span>)?\\s*${term}</dt>\\s*<dd[^>]*>([^]*?)</dd>`).exec(guide)?.[1] ?? '');
  assert.equal(entry('a blue ring'), "The tile under the keyboard marker. In Agent watch and the Guided physical game, the agent's choice; in a review, Trained AI's.");
  // Play's keys work in the hand alone, and the review's from any control
  // but a field (reviewKey), so each says where it works; the setting turns
  // both off.
  assert.match(entry('Keys'), /^Focus your hand first\. .+ and t to win on your own draw\. These never run while you are using another control\. In a review, ← and → step, Shift\+← and Shift\+→ change hand, s shows the answer, 1 to 9 and 0 pick a tile while it is hidden, and Esc goes back, from any control but a form field\. Shortcuts can be turned off in Options\.$/);
});

test("the settings offer the review's two hiding settings after the other checkboxes, so that those keep their places", async () => {
  const settings = await html('app/AppSettings.svelte', { tileFace: 'classic', difficulty: 'club', opponents: ['club', 'club', 'club'],
    ready: true, saveConflict: '', trainedAvailable: false, reviewHideMove: true,
    offline: { coreReady: true, aiReady: false, hasModel: false, phase: 'ready', progress: 0 },
    changeOpponents() {}, startFresh: () => true, configureTable() {}, downloadAi() {}, onfacechange() {},
    onconfirmationchange() {}, onshortcutschange() {} });
  const options = settings.slice(settings.indexOf('class="options'), settings.indexOf('class="network-choice'));
  const boxes = [...options.matchAll(/<label[^>]*>(<input type="checkbox"[^>]*>)([^]*?)<\/label>/g)]
    .map(([, input, said]) => [text(said), /\bchecked\b/.test(input)]);
  assert.deepEqual(boxes, [['Hints and markings', true], ['Select before discarding', false], ['Keyboard shortcuts in your hand', true],
    ["Hide Trained AI's move in reviews", true], ["Hide other players' tiles in reviews", false]]);
});

test("the mode buttons and the phone's mode select are held only until the page is ready, never by a match that is busy", async () => {
  const settings = props => html('app/AppSettings.svelte', { tileFace: 'classic', difficulty: 'neural', opponents: ['neural', 'neural', 'neural'],
    ready: true, saveConflict: '', trainedAvailable: true,
    offline: { coreReady: false, aiReady: false, hasModel: true, phase: 'ai', progress: 12 },
    changeOpponents() {}, startFresh: () => true, configureTable() {}, downloadAi() {}, onfacechange() {},
    onconfirmationchange() {}, onshortcutschange() {}, ...props });
  // Whether each of the nav's four buttons is disabled, and the select
  // that takes their place on the smallest phones.
  const held = markup => {
    const nav = /<nav class="game-modes[^"]*"[^>]*>([^]*?)<\/nav>/.exec(markup)[1];
    const off = attributes => /\sdisabled\b/.test(attributes);
    return { nav: [...nav.matchAll(/<button\b([^>]*)>/g)].map(([, attributes]) => off(attributes)),
      select: off(/<select\b([^>]*\baria-label="Game mode"[^>]*)>/.exec(markup)[1]) };
  };
  const free = { nav: [false, false, false, false], select: false };
  // A Trained opponent that waits, for the network's download on a first
  // visit, keeps the match busy for minutes: the other modes stay open, and
  // the match plays on behind them. AppSettings is not told whether the
  // match is busy at all.
  for (const mode of ['play', 'watch', 'physical', 'guided']) assert.deepEqual(held(await settings({ mode })), free, mode);
  // Until the engine and the tile graphics are in, which the page's own line says.
  assert.deepEqual(held(await settings({ ready: false })), { nav: [true, true, true, true], select: true });
});

test('a tile face that could not load is said while the settings are an open dialog, in a line that waits there empty, and in a word for the eye', async () => {
  const settings = props => html('app/AppSettings.svelte', { tileFace: 'classic', difficulty: 'club', opponents: ['club', 'club', 'club'],
    ready: true, saveConflict: '', trainedAvailable: false,
    offline: { coreReady: true, aiReady: false, hasModel: false, phase: 'ready', progress: 0 },
    changeOpponents() {}, startFresh: () => true, configureTable() {}, downloadAi() {}, onfacechange() {},
    onconfirmationchange() {}, onshortcutschange() {}, ...props });
  // The status line after the select: whether it is out of sight, where it
  // takes no room from the boxes, and what it says.
  const said = markup => {
    const [, attributes, words] = /<p\b([^>]*\bdata-face-failure\b[^>]*)>([^<]*)<\/p>/.exec(markup);
    assert.match(attributes, /\brole="status"/);
    return [/\bvisually-hidden\b/.test(attributes), text(words)];
  };
  const faceWarning = 'The selected tile graphics could not load.';
  assert.deepEqual(said(await settings({})), [true, '']);
  // The page says it itself (App) while no dialog covers its alert.
  assert.deepEqual(said(await settings({ faceWarning })), [true, '']);
  assert.deepEqual(said(await settings({ faceWarning, settingsOpen: true })), [true, faceWarning]);
  const options = await settings({ faceWarning, settingsOpen: true });
  assert.ok(options.indexOf('aria-label="Tile face"') < options.indexOf('data-face-failure')
    && options.indexOf('data-face-failure') < options.indexOf('Hints and markings'), 'right after the select');
  // The word stands in the place kept beside the select for Loading…, and a screen reader, which hears the line, passes it over.
  // Without Svelte's own marks, comments all of them.
  const bare = markup => markup.split('<!--').map((part, index) => (index ? part.slice(part.indexOf('-->') + 3) : part)).join('');
  const beside = markup => bare(/aria-label="Tile face"[^]*?<\/select>\s*<span\b[^>]*\brole="status"[^>]*>([^]*?)<\/span>\s*<\/label>/.exec(markup)[1]);
  assert.match(beside(options), /^<span\b[^>]*\baria-hidden="true"[^>]*>Failed<\/span>$/);
  assert.equal(beside(await settings({ settingsOpen: true })), '');
  assert.equal(beside(await settings({ faceWarning })), '');
  assert.equal(beside(await settings({ pendingTileFace: 'matisse', settingsOpen: true })), 'Loading…');
});

test('the tile guide explains both discard marks, each with its swatch', async () => {
  const guide = await tileGuide();
  for (const [swatch, words] of [['from-draw', /darker face[\s\S]*thrown straight from the draw \(tsumogiri\)/],
    ['claimed', /dark green border[\s\S]*claimed the tile for a call/]]) {
    assert.match(guide, new RegExp(`<dt[^>]*><span class="swatch ${swatch}[ "][^>]*></span>`), swatch);
    assert.match(guide, words);
  }
  // A claimed tile is bordered now, no longer faded.
  assert.doesNotMatch(guide, /see-through/);
  // Every face has a picture of every tile, so the guide says nothing of one
  // written out by its name (Tile). A face that comes without some needs it.
  assert.doesNotMatch(guide, /picture/);
  for (const { value } of TILE_FACE_OPTIONS) assert.deepEqual(TILE_TYPES.filter(tile => !tileImage(tile, value)), [], value);
});

test('no generic element carries a name a screen reader would ignore', async () => {
  // ARIA gives a span, div or paragraph no name: its aria-label is dropped
  // unless the element also has a role. Check every component's markup.
  const generic = new Set(['div', 'span', 'p', 'b', 'strong', 'em', 'i', 'small', 'code']);
  const root = new URL('../src/', import.meta.url);
  const files = (await readdir(root, { recursive: true })).filter(name => name.endsWith('.svelte'));
  assert.ok(files.length > 20);
  const unnamed = [];
  const visit = (node, file) => {
    if (!node || typeof node !== 'object') return;
    if (node.type === 'RegularElement' && generic.has(node.name)) {
      const names = node.attributes.filter(attribute => attribute.type === 'Attribute').map(attribute => attribute.name);
      if (names.includes('aria-label') && !names.includes('role')) unnamed.push(`${file}: <${node.name}> at ${node.start}`);
    }
    for (const [key, value] of Object.entries(node)) if (key !== 'parent') visit(value, file);
  };
  // A file URL reads either separator, so readdir's own paths resolve as they are.
  for (const file of files) visit(parse(await readFile(new URL(file, root), 'utf8'), { modern: true }).fragment, file);
  assert.deepEqual(unnamed, []);
});

// A win as the engine describes it: its words, and the same as numbers.
const won = (seat, by, payments, extra = {}) => ({ seat, by, from: by === 'discard' ? 'west' : null, hand: [], melds: [],
  winning_tile: '5p', yaku: [], han: 5, dora: 0, dora_types: [], dora_indicators: [], ura_indicators: [], ura_dora: 0, fu: 30,
  limit: 'mangan', bets: 0, payments: { from_dealer: 0, from_each_other: 0, ...payments }, ...extra });
const ended = (wins, line) => ({ kind: wins.length ? 'win' : 'draw', line, wins, tenpai: [], changes: [0, 0, 0, 0] });
const sheet = (outcome, props = {}) => html('ScoreScreen.svelte', { outcome, onnext() {},
  seats: ['east', 'south', 'west', 'north'].map((wind, player) => seat(wind, player)), ...props });
const hero = markup => ({ label: markup.match(/class="hero-score[^"]*" role="img" aria-label="([^"]*)"/)?.[1],
  value: markup.match(/class="hero-score[\s\S]*?<b[^>]*>([^<]*)<\/b>/)?.[1] });

test('the result headline says what the hand is worth, to the eye and by name', async () => {
  for (const [win, value] of [
    // A self-draw is paid by all three, so its first payment is only part of it.
    [won('south', 'self-draw', { total: 8000, from_dealer: 4000, from_each_other: 2000 },
      { payment: '4000 from the dealer and 2000 from the others' }), '2,000 / 4,000'],
    [won('east', 'self-draw', { total: 12000, from_each_other: 4000 }, { payment: '4000 from each' }), '4,000 all'],
    [won('south', 'discard', { total: 8000 }, { payment: '8000 from the discarder' }), '8,000'],
  ]) {
    const shown = hero(await sheet(ended([win], 'A win')));
    assert.equal(shown.value, value, win.payment);
    // The tile won on, which a frame and a gap mark to the eye, is named so.
    assert.deepEqual([...(await sheet(ended([{ ...win, hand: ['5p', '6p'] }], 'A win'))).matchAll(/aria-label="([56] circles[^"]*)"/g)].map(([, name]) => name),
      ['5 circles', '6 circles', '5 circles, the winning tile']);
    assert.equal(shown.label, `${win.seat === 'east' ? 'East' : 'South'} ${win.by === 'self-draw' ? 'Tsumo' : 'Ron'}, mangan, ${value}`);
  }
});

test('a yakuman is called one, and no number of han, and a limit stands a space from the minipoints', async () => {
  const total = markup => text(/<p class="total[^"]*">([^]*?)<\/p>/.exec(markup)[1], { joined: true });
  // The scorer gives a yakuman, and each of several, 13 for want of a number.
  const yaku = ['Big Three Dragons', 'All Honours'].map(name => ({ name, han: 13 }));
  const yakuman = await sheet(ended([won('south', 'discard', { total: 32000 }, { han: 13, fu: 0, limit: 'yakuman', yaku })], 'South wins'));
  assert.equal(hero(yakuman).label, 'South Ron, yakuman, 32,000');
  assert.equal(total(yakuman), 'yakuman');
  assert.deepEqual([...yakuman.matchAll(/<button[^>]*class="yaku-name[^"]*"[^>]*>([^]*?)<\/button>/g)].map(([, inner]) => text(inner)), ['Big Three Dragons yakuman', 'All Honours yakuman']);
  assert.doesNotMatch(text(yakuman), /\b13\b/);
  // Won in riichi it lays its ura indicators open, and still has no row for dora, which would read 0.
  const inRiichi = await sheet(ended([won('south', 'discard', { total: 32000 }, { han: 13, fu: 0, limit: 'yakuman', yaku, ura_indicators: ['3p'], dora: 0, ura_dora: 0 })], 'South wins'));
  assert.doesNotMatch(inRiichi, /class="(?:dora|ura)-count/);
  // Thirteen han that are no yakuman are a sanbaiman, and counted.
  const counted = { han: 13, fu: 30, limit: 'sanbaiman', yaku: [{ name: 'Full Flush', han: 6 }] };
  const flush = await sheet(ended([won('south', 'discard', { total: 24000 }, counted)], 'South wins'));
  assert.equal(total(flush), '13 han, 30 minipoints sanbaiman');
  assert.match(text(flush), /Full Flush 6/);
  assert.equal(total(await sheet(ended([won('south', 'discard', { total: 1000 }, { han: 1, limit: null })], 'South wins'))), '1 han, 30 minipoints');
});

test("two wins on one discard are headlined by the first seat's own, or by the first of them where it has none", async () => {
  // West is asked before North, whoever they are. The first seat is the
  // player, and in Watch the followed agent.
  const wins = [won('west', 'discard', { total: 2600 }, { han: 2, limit: null }), won('north', 'discard', { total: 5200 }, { han: 3, limit: null })];
  const from = first => ['east', 'south', 'west', 'north'].map((_, step, winds) => seat(winds[(winds.indexOf(first) + step) % 4], step));
  for (const [first, headline] of [['north', ['North Ron, 3 han, 5,200', '5,200']], ['west', ['West Ron, 2 han, 2,600', '2,600']], ['east', ['West Ron, 2 han, 2,600', '2,600']]]) {
    const { label, value } = hero(await sheet(ended(wins, 'West and North win on South\'s discard'), { seats: from(first) }));
    assert.deepEqual([label, value], headline, first);
  }
  // Who paid it is read of the same win: a liable player pays a self-draw whole.
  const drawn = won('north', 'self-draw', { total: 32000, from_dealer: 16000, from_each_other: 8000 }), other = won('west', 'self-draw', { total: 8000, from_each_other: 2000, from_dealer: 4000 });
  const paid = [{ payers: [{ seat: 'east', points: 4000 }], liable: null }, { payers: [{ seat: 'south', points: 32000 }], liable: 'south' }];
  assert.equal(hero(await sheet(ended([other, drawn], 'Two wins'), { seats: from('north'), winPayers: paid })).value, '32,000');
});

test('Watch calls its first seat the followed agent, and its draw keeps the riichi bets note', async () => {
  // AgentWatch hands both result screens these: the first seat is the agent
  // being followed, and the bets are the table's.
  const draw = await sheet(ended([], 'Exhaustive draw'), { playerLabel: 'Followed agent', bets: 2 });
  assert.match(draw, /<th scope="row"[^>]*>Followed agent<\/th>/);
  assert.match(draw, /2 riichi bets stay on the table for the next winner/);
  const standings = await html('Standings.svelte', { playerLabel: 'Followed agent', onagain() {}, standings: [
    { player: 1, tied: false, place: 1, seat: 'south', score: 40000, uma: 15000, total: 25000, you: false },
    { player: 0, tied: false, place: 2, seat: 'east', score: 30000, uma: 5000, total: 5000, you: true }] });
  assert.match(standings, /Followed agent finished 2nd/);
  assert.match(standings, /<td[^>]*>Followed agent<\/td>/);
  for (const markup of [draw, standings]) assert.doesNotMatch(markup, /\bYou\b/);
  // Play keeps calling it you.
  assert.match(await sheet(ended([], 'Exhaustive draw')), /<th scope="row"[^>]*>You<\/th>/);
});

// What two players show at an exhaustive draw: the dealer, whose hand is all
// concealed, and West, who has called a set.
const shown = [
  { seat: 'east', hand: ['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', '2z', '2z', '3p', '4p'], melds: [], waits: ['2p', '5p'] },
  { seat: 'west', hand: ['1s', '1s', '1s', '5m', '6m', '7m', '9m', '9m', '7p', '8p'], waits: ['6p', '9p'],
    melds: [{ kind: 'pon', tiles: ['5z', '5z', '5z'], from: 'left', claimed_tile: '5z' }] },
];

test('on a phone the result is drawn already aside where the standings or the hand\'s notes are open beneath it, as Play is come back to', async () => {
  const aside = async (phone, props) => {
    globalThis.matchMedia = query => ({ matches: phone && query === RESULT_SHEET });
    try {
      const markup = await sheet(ended([], 'Exhaustive draw'), props);
      assert.equal(/class="screen[^"]* minimized"/.test(markup), markup.includes('Show result · Exhaustive draw'), 'its chip in its place');
      return markup.includes('Show result');
    } finally { delete globalThis.matchMedia; }
  };
  assert.deepEqual([await aside(true, {}), await aside(true, { finalHand: true }), await aside(true, { reviewed: true }), await aside(false, { reviewed: true })],
    [false, true, true, false]);
});

test("the review of the game so far finds the result up as it comes back to it, though the hand's notes had it aside, and the whole game's finds the standings", async () => {
  // The result's own effects that put the sheet aside or bring it back, from
  // its source: a server render never runs them.
  const source = await readFile(new URL('../src/lib/ScoreScreen.svelte', import.meta.url), 'utf8');
  const effects = parse(source, { modern: true }).instance.content.body.map(({ start, end }) => source.slice(start, end))
    .filter(statement => /^\$effect\([^]*\bminimized = /.test(statement));
  assert.ok(effects.some(effect => effect.includes('gameReviewOpen')), 'the sheet follows the review');
  const aside = (minimized, props) => {
    const context = vm.createContext({ minimized, gameReviewOpen: false, finalHand: false, standingsFocused: false, standingsFailures: 0, ...props, $effect: run => run() });
    for (const effect of effects) vm.runInContext(effect, context);
    return context.minimized;
  };
  for (const was of [true, false]) {
    assert.equal(aside(was, { gameReviewOpen: true }), false, 'up for the review of the game so far');
    assert.equal(aside(was, { gameReviewOpen: true, finalHand: true }), true, "aside for the standings, which the whole game's review comes back to");
    assert.equal(aside(was, { finalHand: true, standingsFocused: true }), true, 'aside for the standings as the game ends');
    assert.equal(aside(was, {}), was, 'and else as the player left it');
  }
});

test('the result says who paid, where the bets of a last draw go, and on a phone always has a way to the table', async () => {
  const line = (markup, name) => text(new RegExp(`<p class="${name}[^"]*">([^]*?)</p>`).exec(markup)?.[1] ?? 'no line');
  const win = won('south', 'discard', { total: 8000 }, { payment: '8000 from the discarder', bets: 1000 }), paid = [{ payers: [{ seat: 'east', points: 8000 }], liable: null }];
  const result = await sheet(ended([win], 'South wins'), { winPayers: paid });
  assert.equal(line(result, 'payment'), '8,000 from you, and 1,000 in bets from the table');
  assert.equal(line(await sheet(ended([win], 'South wins'), { winPayers: paid, playerLabel: 'Followed agent' }), 'payment'), '8,000 from East, and 1,000 in bets from the table');
  // One win is headlined, and gives its minipoints once, under the yaku. Two
  // are told apart over their tiles.
  assert.doesNotMatch(result, /<h3/); assert.equal(text(result).split('30 minipoints').length, 2);
  const two = await sheet(ended([win, won('west', 'discard', { total: 32000 }, { han: 13, fu: 0, limit: 'yakuman' })], 'South and West win'));
  assert.deepEqual([...two.matchAll(/<div class="win-heading[^"]*">([^]*?)<\/div>/g)].map(([, inner]) => text(inner)), ['South — Ron 5 han · 30 minipoints', 'West — Ron yakuman']);
  const draw = ended([], 'Exhaustive draw');
  assert.equal(line(await sheet(draw, { bets: 2 }), 'bets'), '2 riichi bets stay on the table for the next winner.');
  for (const props of [{ lastHand: true }, { finalHand: true }]) {
    assert.equal(line(await sheet(draw, { bets: 2, ...props }), 'bets'), '2 riichi bets go to the winner of the game.');
    assert.equal(line(await sheet(draw, { bets: 1, ...props }), 'bets'), '1 riichi bet goes to the winner of the game.');
  }
  // The button that opens the hand's review puts the sheet aside with it.
  // Once it has gone, and in Watch, which has none, another only does that.
  const aside = markup => (markup.match(/<button class="quiet aside[^"]*">View table<\/button>/g) ?? []).length;
  assert.equal(aside(await sheet(draw, { onreview() {} })), 0);
  assert.equal(aside(await sheet(draw, { onreview() {}, reviewed: true })), 1);
  assert.equal(aside(await sheet(draw)), 1);
});

test('at an exhaustive draw the result lays every waiting hand open, by whose it is and what it was waiting on', async () => {
  const hands = markup => [...markup.matchAll(/<article class="open-hand[^"]*" data-open-hand="(\w+)">([^]*?)<\/article>/g)].map(([, seat, inner]) => {
    const [, heading, waits] = /<h3[^>]*>([^<]*)<\/h3>\s*<span class="waits[^"]*">([^]*?)<\/span>\s*<\/div>/.exec(inner);
    const tiles = /<div class="tiles[^"]*" role="group" aria-label="([^"]*)">([^]*)<\/div>\s*$/.exec(inner);
    return { seat, heading, waits: shownTiles(waits).map(tile => tile.label), named: tiles[1], tiles: shownTiles(tiles[2]).map(tile => tile.label) };
  });
  const outcome = { ...ended([], 'Exhaustive draw'), tenpai: ['east', 'west'] };
  const drawn = hands(await sheet(outcome, { tenpaiHands: shown, dora: ['5p'] }));
  assert.deepEqual(drawn.map(hand => [hand.seat, hand.heading, hand.named]),
    [['east', 'You', 'You: the hand laid open'], ['west', 'West', 'West: the hand laid open']]);
  assert.deepEqual(drawn[0].tiles, shown[0].hand.map(tile => `${tileWords(tile)}${tile === '5p' ? ', dora' : ''}`));
  assert.deepEqual(drawn[1].tiles, [...shown[1].hand, '5z', '5z', '5z'].map(tileWords), 'the called set beside the concealed tiles');
  assert.deepEqual(drawn.map(hand => hand.waits), [['2 circles', '5 circles, dora'], ['6 circles', '9 circles']]);
  // Watch names its followed seat by its own word.
  assert.equal(hands(await sheet(outcome, { tenpaiHands: shown, playerLabel: 'Followed agent' }))[0].heading, 'Followed agent');
});

test("play's table turns up the hands laid open at a draw and keeps the others face down", async () => {
  const view = { phase: 'over', round: 'east', kyoku: 1, wall: 0, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [],
    outcome: { kind: 'draw' }, seats: [seat('east', 0), seat('south', 1), seat('west', 2, { hand_size: 10 }), seat('north', 3)] };
  const table = hands => html('app/MatchTable.svelte', { view, hints: true, thinking: false, pendingOpponent: null, hands });
  const racks = markup => [...markup.matchAll(/<ul class="revealed[^"]*" role="list" aria-label="([^"]*)" data-seat-hand="(\w+)">([^]*?)<\/ul>/g)]
    .map(([, name, wind, inner]) => [name, wind, shownTiles(inner).map(tile => tile.label)]);
  const down = markup => [...markup.matchAll(/role="img" aria-label="(\d+) tiles in hand"/g)].map(match => Number(match[1]));
  const open = await table(openHands(view, shown));
  assert.deepEqual(racks(open), [["West's tiles (Club)", 'west', shown[1].hand.map(tileWords)]]);
  assert.deepEqual(down(open), [13, 13], 'South and North show nothing');
  const played = await table(openHands(view, []));
  assert.deepEqual(racks(played), []);
  assert.deepEqual(down(played), [10, 13, 13]);
});

test('the numbers under the hand and beside its waits count the hands laid open at a draw', async () => {
  const view = { phase: 'over', round: 'east', kyoku: 1, wall: 0, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [], dora: [], safe: [],
    shanten: 0, waits: ['2p', '5p'], waits_left: [4, 3], furiten: false, pending_discard: null, pending_from: null, outcome: { kind: 'draw', wins: [], tenpai: ['east', 'west'] },
    seats: [seat('east', 0, { hand: ['1s', '9m', '5p'], drawn: null }), seat('south', 1), seat('west', 2), seat('north', 3)] };
  const numbers = async tenpaiHands => [...(await html('app/PlayerHand.svelte', { view, engine: null, closed: false, hints: true, busy: false, blocked: false,
    discardChoices: [], confirmDiscards: false, picked: null, selected: null, canDiscard: () => false, selectTile() {}, syncHandFocus() {}, tenpaiHands }))
    .matchAll(/aria-label="(\d) unseen/g)].map(match => Number(match[1]));
  // The waits first, then the hand. West lays three 1 bamboo and two 9 characters open; the first of the hands is the player's own.
  assert.deepEqual(await numbers([]), [4, 3, 3, 3, 3]);
  assert.deepEqual(await numbers([shown[0], { ...shown[1], hand: [...shown[1].hand, '5p'] }]), [4, 2, 0, 1, 2]);
});

test("once another window has taken the match on, the result's and the standings' buttons cannot be pressed, and each set's own line says to reload", async () => {
  // Whether each button of some markup is disabled, in the order drawn.
  const disabled = markup => [...markup.matchAll(/<button\b([^>]*)>/g)].map(([, attributes]) => /\sdisabled\b/.test(attributes));
  const line = (markup, name) => text(new RegExp(`<p class="[^"]*"[^>]*\\b${name}\\b[^>]*role="status"[^>]*>([^<]*)</p>`).exec(markup)?.[1] ?? 'no line');
  const offered = { onreview() {}, onlog() {}, ongame() {}, ongamereview: () => true, failure: '' };
  const draw = ended([], 'Exhaustive draw');
  // As play draws them: every button live, and the line waiting, empty.
  const result = await sheet(draw, offered);
  assert.deepEqual(disabled(result), [false, false, false, false, false], 'Next hand, the two reviews and the two files');
  assert.equal(line(result, 'data-result-failure'), '');
  // Taken on elsewhere, App hands both the same words. On a phone the page's
  // alert, whose button reloads, lies under the result: it can still be put
  // aside, at the end of the game too.
  const left = await sheet(draw, { ...offered, blocked: true, failure: RELOAD_TO_CONTINUE });
  assert.deepEqual(disabled(left), [true, false, true, true, true]);
  assert.match(left, /<button class="quiet aside[^"]*">View table<\/button>/, 'and the one that can be pressed only puts it aside');
  assert.equal(line(left, 'data-result-failure'), 'Reload the latest match to continue here.');
  const ending = await sheet(draw, { ...offered, finalHand: true, blocked: true, failure: RELOAD_TO_CONTINUE });
  assert.match(ending, /<button class="quiet aside[^"]*">View table<\/button>/);
  const table = props => html('Standings.svelte', { onagain() {}, onsave() {}, onreview() {}, failure: '', standings: [
    { player: 0, tied: false, place: 1, seat: 'east', score: 40000, uma: 15000, total: 25000, you: true }], ...props });
  assert.deepEqual(disabled(await table({})), [false, false, false]);
  const over = await table({ blocked: true, failure: RELOAD_TO_CONTINUE });
  assert.deepEqual(disabled(over), [true, true, true], 'Play again, the review and the file');
  assert.equal(line(over, 'data-standings-failure'), 'Reload the latest match to continue here.');
});

test("every result offers Trained AI's review of the game: of the game so far before the last hand, at every size, and of the whole game at the final hand, where the standings it covers on a phone offer it too", async () => {
  const draw = ended([], 'Exhaustive draw');
  const final = await sheet(draw, { finalHand: true, onreview() {}, onlog() {}, ongame() {}, ongamereview: () => true });
  // Shown on a phone only, beside the game's file, and "Review game" where
  // the labels are short.
  assert.match(final, /<button class="quiet whole-game[^"]*" data-review-game[^>]*>Review <span class="whole[^"]*">whole<\/span> game<\/button>/);
  // The hand's review stays first, "Review hand" where the labels are short.
  assert.match(final, /<button class="quiet[^"]*">(<!--[^>]*-->)?Review <span class="qualifier[^"]*">final<\/span> hand(<!--[^>]*-->)?<\/button>/);
  assert.ok(final.indexOf('>Review <span class="qualifier') < final.indexOf('data-review-game'), "the hand's review stays first");

  // Before the last hand nothing else offers the review of the game so far,
  // so the result offers it at every size, a plain button and not one of the
  // final hand's, which only a phone shows; "Review game" where the labels
  // are short. It follows the hand's own buttons, the hand's review still
  // first, which reads "View table" where the labels are short.
  const earlier = await sheet(draw, { onreview() {}, onlog() {}, ongame() {}, ongamereview: () => true });
  const reviews = [...earlier.matchAll(/<button[^>]*\bdata-review-game\b[^>]*>[^]*?<\/button>/g)].map(([button]) => button);
  assert.equal(reviews.length, 1);
  assert.match(reviews[0], /^<button class="quiet[^"]*"[^>]*\btitle="[^"]+"[^>]*>(<!--[^>]*-->)?Review game <span class="so-far[^"]*">so far<\/span>(<!--[^>]*-->)?<\/button>$/);
  assert.doesNotMatch(reviews[0], /whole-game/);
  assert.match(earlier, /<button class="quiet[^"]*">(<!--[^>]*-->)?View table <span class="qualifier[^"]*">\/ my hand<\/span>(<!--[^>]*-->)?<\/button>/);
  const at = marker => earlier.indexOf(marker);
  assert.ok(at('>View table') >= 0 && at('>View table') < at('data-review-game') && at('data-review-game') < at('data-save-game'),
    "the hand's review, then the game's, then the game's file");

  // Not in Watch, which reviews no game, at any hand.
  assert.doesNotMatch(await sheet(draw, { finalHand: true, onreview() {}, ongame() {} }), /data-review-game/);
  assert.doesNotMatch(await sheet(draw, { onreview() {}, ongame() {} }), /data-review-game/);
});

test('a quad offered to be robbed is announced as a kan, not as a discard', async () => {
  const quad = { kind: 'extended-kan', tiles: ['1p', '1p', '1p', '1p'], from: 'left', claimed_tile: '1p' };
  const view = { phase: 'call', round: 'east', kyoku: 1, wall: 40, counters: 0, riichi_sticks: 0, dora_indicators: ['1z'], dora_types: [],
    dora: [], safe: [], shanten: 0, waits: ['1p'], waits_left: [0], furiten: false, pending_discard: '1p', pending_from: 'south', outcome: null,
    seats: [seat('east', 0, { hand: ['2p', '3p'], drawn: null }), seat('south', 1, { melds: [quad] }), seat('west', 2), seat('north', 3)] };
  const choices = (offered, props = {}) => html('app/TurnChoices.svelte', { view: offered, shownDora: [], busy: false, thinking: false,
    failure: '', saveConflict: '', loadNote: '', pendingOpponent: null, myTurn: false, confirmDiscards: false, shortcuts: true,
    touch: false, selectedTile: null, callChoices: [{ kind: 'ron', tile: null }, { kind: 'pass', tile: null }],
    choose() {}, discard() {}, oncancel() {}, ...props });
  const robbing = await choices(view);
  assert.match(robbing, /<span class="call-kicker[^"]*">Kan<\/span>/);
  assert.match(robbing, /<strong[^>]*>South<\/strong><span[^>]*>declared a kan of the 1 circles<\/span>/);
  assert.match(robbing, /aria-label="Ron — rob the quad"/);
  assert.doesNotMatch(robbing, /discarded|on discard/);
  // An ordinary discard of the same tile, by a seat with no quad of it.
  const discarded = await choices({ ...view, seats: [view.seats[0], seat('south', 1), view.seats[2], view.seats[3]] });
  assert.match(discarded, /<span class="call-kicker[^"]*">Discard<\/span>/);
  assert.match(discarded, /<strong[^>]*>South<\/strong><span[^>]*>discarded the 1 circles<\/span>/);
  assert.match(discarded, /aria-label="Ron — win on discard"/);
});

test('the agent select offers every agent in order, and Trained while it can be had or is already the pick, disabled then', async () => {
  const { trainedName } = await import('../src/lib/trained-network.js');
  // agents.js loads the network's runtime, which needs a page; the select is
  // given its names as agents.js writes them, its own lines with the import
  // they use.
  const agents = await readFile(new URL('../src/lib/agents.js', import.meta.url), 'utf8');
  const names = agents.split(/\r?\n/).filter(line => /^export const (AGENTS|isTrained|agentName) =/.test(line));
  assert.equal(names.length, 3);
  const standIn = componentLoader({ 'agents.js': moduleUrl(
    `import { trainedName } from ${JSON.stringify(new URL('../src/lib/trained-network.js', import.meta.url).href)};\n${names.join('\n')}`) });
  const AgentSelect = await standIn('AgentSelect.svelte');
  const select = async props => {
    const markup = render(AgentSelect, { props: { label: 'Physical play agent', ...props } }).body;
    assert.equal((markup.match(/<select[^>]*>/g) ?? []).length, 1);
    assert.match(markup, /<select[^>]*aria-label="Physical play agent"/);
    return [...markup.matchAll(/<option([^>]*)>([^<]*)<\/option>/g)].map(([, attributes, words]) => ({
      value: /value="([^"]*)"/.exec(attributes)?.[1], words: words.trim(),
      disabled: /\sdisabled(?:[\s=]|$)/.test(attributes), selected: /\sselected(?:[\s=]|$)/.test(attributes) }));
  };
  const option = (value, words, disabled = false, selected = false) => ({ value, words, disabled, selected });
  // A saved Trained pick while the network cannot be had: still shown, as the pick, and disabled.
  assert.deepEqual(await select({ value: 'full', trainedAvailable: false }),
    [option('beginner', 'Beginner'), option('club', 'Club'), option('full', trainedName(), true, true)]);
  assert.deepEqual(await select({ value: 'full', trainedAvailable: true }),
    [option('beginner', 'Beginner'), option('club', 'Club'), option('full', trainedName(), false, true)]);
  // Neither the pick nor to be had: not offered.
  assert.deepEqual(await select({ value: 'club', trainedAvailable: false }),
    [option('beginner', 'Beginner'), option('club', 'Club', false, true)]);
});
