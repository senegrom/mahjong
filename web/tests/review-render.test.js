import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { render } from 'svelte/server';
import init, { Game } from '../src/wasm/riichi.js';
import { readBeliefs } from '../src/lib/beliefs.js';
import { Asking } from '../src/lib/game-review.js';
import { anyGate, countedBatches } from '../src/lib/review-insight-policy.js';
import { reviewWithStrong } from '../src/lib/review-policy.js';
import { MatchSession } from '../src/lib/session.js';
import { reviewFallbackNote } from '../src/lib/ui.js';
import { componentLoader } from './fixtures/load-component.js';
import { text } from './fixtures/markup-text.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

// Render the production components, substituting only the browser-only
// policy worker (SSR never executes the analysis effect).
const Review = await componentLoader({
  'policy.js': 'data:text/javascript,export const analyzePolicy = () => { throw new Error("unexpected SSR inference"); };',
})('Review.svelte');
const review = notes => render(Review, { props: { notes } }).body;

test('a missed ron shows the offered tile and responder advice without invented discard metrics', () => {
  const html = review([{
    turn: 12, played: 'passes', played_kind: 'pass', played_tile: null,
    call_tile: '3m', call_from: 'East', advised: 'wins on the discard', advised_tile: null,
    agreed: false, reason: 'the adviser would take the available win',
    shanten_played: null, shanten_advised: null, acceptance_played: null, acceptance_advised: null,
  }]);
  assert.match(html, /Response to/);
  assert.match(html, /aria-label="3 characters"/);
  assert.match(html, /from East/);
  assert.match(html, /passes/);
  assert.match(html, /wins on the discard/);
  assert.match(html, /the adviser would take the available win/);
  assert.doesNotMatch(html, /<table|Hand left|Tiles that improve it/);
});

test('a self-draw win passed up is explained as a missed ron is, and a riichi left undeclared on the same tile as that, with no table beside either', () => {
  // The engine's own notes of a hand whose player follows Club, but throws
  // on past a self-draw win, and throws a riichi's tile undeclared.
  const match = new MatchSession(Game, 1, 'club');
  let notes;
  try {
    match.advance(false);
    while (!match.engine.hand_is_over()) {
      const advised = match.engine.agent_pick('club');
      const thrown = { tsumo: match.view.seats[0].drawn, riichi: advised.tile }[advised.kind];
      match.apply({ type: 'choose', kind: thrown ? 'discard' : advised.kind, tile: thrown ?? advised.tile ?? null });
      match.advance(false);
    }
    notes = match.engine.review();
  } finally { match.dispose(); }
  const differing = notes.filter(note => !note.agreed);
  const won = differing.filter(note => note.advised === 'wins by self-draw');
  const silent = differing.filter(note => note.advised === `declares riichi on ${note.played.replace('discards ', '')}`);
  assert.ok(won.length && silent.length, JSON.stringify(differing.map(note => [note.played, note.advised])));
  for (const [kind, reason] of [[won, 'the adviser would take the available win'], [silent, 'the adviser would declare riichi']]) {
    for (const note of kind) {
      const html = review([note]);
      assert.match(html, new RegExp(`<p class="why[^"]*">${reason}</p>`), note.advised);
      assert.doesNotMatch(html, /<table|Hand left/, note.advised);
    }
  }
  // Nothing else differs, though Club, asked again, drew another of two tiles
  // that nothing it counts tells apart: that one is as good, and matched.
  assert.equal(differing.length, won.length + silent.length);
  const even = notes.filter(note => note.agreed && note.played !== note.advised);
  assert.ok(even.length, 'two tiles as good');
  for (const note of even) {
    assert.equal(note.reason, "as good as the adviser's move");
    // The hand is matched, and no more is said of it than that: Club named
    // another tile.
    assert.match(review([note]).replace(/\s+/g, ' '), /1 of 1 decision matched Club\..*>Every move was as good as the adviser's\.</);
  }
});

test('turn action reviews retain their readiness and improvement comparisons', () => {
  const html = review([{
    turn: 4, played: 'discards the 3 characters', played_kind: 'discard', played_tile: '3m',
    advised: 'discards the 9 circles', advised_tile: '9p', agreed: false,
    shanten_played: 1, shanten_advised: 0, acceptance_played: 8, acceptance_advised: 4,
    danger_played: 'quiet', danger_advised: 'quiet', reason: 'keeps a ready hand',
  }]);
  assert.doesNotMatch(html, /Response to/);
  assert.match(html, /<table/);
  assert.match(html, /Hand left/);
  assert.match(html, /1 from waiting/);
  assert.match(html, /Tiles that improve it/);
  // The table's corner heads nothing, so it is a cell: a header without a
  // name is announced as a column that has none.
  assert.match(html, /<thead[^>]*><tr[^>]*><td[^>]*><\/td>/);
  assert.doesNotMatch(html, /<th\b[^>]*><\/th>/);
});

test("Club's numbers stand under their headings, in a table no wider than the review of the game draws the same numbers", () => {
  // The styles a browser would lay the table out by, from the two
  // components' own rules: a value set at the right of a column hundreds of
  // pixels wide, under a heading at its left, read as the next column's.
  const rule = (source, selector) => {
    const style = source.slice(source.indexOf('<style>'));
    const found = new RegExp(`(?:^|[}\\n])\\s*${selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*\\{([^}]*)\\}`).exec(style);
    assert.ok(found, `a rule for ${selector}`);
    return Object.fromEntries(found[1].split(';').map(part => part.split(':').map(text => text.trim())).filter(([name, value]) => name && value));
  };
  const handSource = readFileSync(new URL('../src/lib/Review.svelte', import.meta.url), 'utf8');
  const replaySource = readFileSync(new URL('../src/lib/DecisionReplay.svelte', import.meta.url), 'utf8');
  const [table, heading, value] = ['.numbers', '.numbers th', '.numbers td'].map(selector => rule(handSource, selector));
  assert.equal(heading['text-align'], 'left');
  assert.equal(value['text-align'] ?? 'left', heading['text-align'], 'a value is aligned as its heading is');
  assert.equal(rule(replaySource, '.numbers td')['text-align'] ?? 'left', rule(replaySource, '.numbers th')['text-align']);
  assert.equal(table['max-width'], rule(replaySource, '.numbers table')['max-width']);
  assert.equal(table['max-width'], '560px');
});

const differing = [{
  turn: 4, played: 'discards the 3 characters', played_kind: 'discard', played_tile: '3m',
  advised: 'discards the 9 circles', advised_tile: '9p', agreed: false,
  shanten_played: 1, shanten_advised: 0, acceptance_played: 8, acceptance_advised: 4,
  danger_played: 'quiet', danger_advised: 'quiet', reason: 'keeps a ready hand',
}];

// The note that says why Club reviews is a status line, which comes into the
// page with the review and waits there, empty, until the review has been
// drawn, so that a screen reader hears its words. A server render is the
// review as it is first drawn, so it shows the line without them; the words
// are the note's own (reviewFallbackNote), and a browser check sees them
// arrive in the page.
const silentNote = /<p [^>]*data-review-fallback[^>]*><\/p>/;

test('Trained AI is the default adviser, and Club reviews in its place while the network cannot be had', () => {
  // No adviser chosen, no network: Trained stays selected, Club's review is shown, and the page says why.
  // The engine is only handed on, never run, in a server render.
  const html = render(Review, { props: { notes: differing, engine: {} } }).body;
  assert.match(html, /<option value="strong"[^>]*selected/);
  assert.match(html, silentNote);
  assert.match(reviewFallbackNote({}), /not available right now, so Club reviews this hand/);
  assert.match(html, /keeps a ready hand/);
  assert.match(html, /<table/);
  assert.match(html, /matched Club/);
  assert.doesNotMatch(html, /Trained AI is reviewing|policy-preference/);
  // No hand left to ask about (another window took the match over): Club
  // reviews it, never an error, and the note does not blame the network.
  for (const trainedAvailable of [true, false]) {
    const noEngine = render(Review, { props: { notes: differing, trainedAvailable } }).body;
    assert.match(noEngine, silentNote);
    assert.doesNotMatch(noEngine, /role="alert"/);
  }
  assert.match(reviewFallbackNote(null), /can no longer be put to Trained AI, so Club reviews it/);
  assert.doesNotMatch(reviewFallbackNote(null), /not available right now/);
});

test("Trained AI's notes open with nothing in the flow about what its percentages are", () => {
  // The network on offer and a hand to ask it about: Trained AI reviews, and
  // a server render draws the notes as they open. What the percentages are is
  // the title of each line that gives them (ReviewPreference), where it is
  // asked for, not a paragraph above every hand's notes.
  const html = render(Review, { props: { notes: differing, trainedAvailable: true, engine: {} } }).body;
  assert.match(html, /<option value="strong"[^>]*selected/);
  assert.doesNotMatch(text(html), /probabilit|chance of winning|preferences|separate decisions|declaration weight/);
});

test('a chosen Club review says nothing about the network', () => {
  const html = render(Review, { props: { notes: differing, adviser: 'club' } }).body;
  assert.match(html, /<option value="club"[^>]*selected/);
  assert.match(html, silentNote);
  assert.match(html, /keeps a ready hand/);
});

test("with Trained AI's move hidden, the hand's notes keep the adviser's answers behind Show answers", () => {
  // Club's notes, which a server render shows as they are first drawn: the
  // move made at each decision, and nothing of what Club would have done
  // instead, its reason or its numbers, until the button is pressed.
  const hidden = render(Review, { props: { notes: differing, adviser: 'club', hideAnswers: true } }).body;
  assert.match(hidden, /<button class="answers[^"]*" data-show-answers[^>]*>Show answers<\/button>/);
  assert.match(hidden, /discards the 3 characters/);
  assert.match(hidden, /aria-label="3 characters"/);
  assert.doesNotMatch(hidden, /instead of|discards the 9 circles|9 circles|keeps a ready hand|<table|Hand left/);
  // How many decisions matched, and the filter with its counts, say how far
  // the player went wrong, not what was better: they stay.
  assert.match(hidden, /matched Club/);
  assert.match(hidden, /Where it differs \(1\)/);
  // Without the setting the notes are as they were, with no such button.
  const shown = render(Review, { props: { notes: differing, adviser: 'club' } }).body;
  assert.match(shown, /instead of/);
  assert.match(shown, /keeps a ready hand/);
  assert.match(shown, /<table/);
  assert.doesNotMatch(shown, /data-show-answers|Show answers/);
});

test('the belief panel names honours as the page names tiles, and marks their dora', async () => {
  const agents = 'data:text/javascript,export const AGENTS = { full: "Trained" }; export const agentName = agent => AGENTS[agent];';
  const AgentWeights = await componentLoader({ 'agents.js': agents })('AgentWeights.svelte');
  // The belief head in Mortal's order: index 31 is its P, the white dragon.
  const hands = new Float32Array(3 * 34).fill(-5);
  hands[31] = 5; hands[27] = 4;
  const choice = { kind: 'discard', tile: '1m', label: 'Discard 1 characters', weight: 1 };
  const html = render(AgentWeights, { props: { dora: ['5z'], analysis: {
    agent: 'full', kind: 'policy', value: 0.1, choice, choices: [choice],
    beliefs: readBeliefs(hands, [13, 13, 13]),
  } } }).body;
  assert.match(html, /aria-label="white dragon, dora"/);
  assert.match(html, /aria-label="east wind"/);
  assert.doesNotMatch(html, /NaN|Front\.svg/, 'no kind is shown as an unknown blank tile');
});

// A server render never runs the review's effects, and no unit test has a
// browser to mount the review in. So the effect that asks Trained AI is run
// here from the component's own source, as Svelte runs it: once as the review
// opens or is asked again, and its cleanup as the review is closed or asked
// again. The component's state, the questions and `untrack` are stand-ins.
const reviewSource = readFileSync(new URL('../src/lib/Review.svelte', import.meta.url), 'utf8');
function find(node, predicate) {
  if (!node || typeof node !== 'object') return null;
  if (predicate(node)) return node;
  for (const value of Object.values(node)) {
    const found = find(value, predicate);
    if (found) return found;
  }
  return null;
}
const askingEffect = (() => {
  const call = find(parse(reviewSource, { modern: true }).instance.content, node => node.type === 'CallExpression'
    && node.callee?.name === '$effect' && reviewSource.slice(node.start, node.end).includes('reviewWithStrong'));
  assert.ok(call, 'the review asks Trained AI from an effect');
  return reviewSource.slice(call.arguments[0].start, call.arguments[0].end);
})();
const turn = () => new Promise(resolve => setImmediate(resolve));

/** The review's effect on its state, Trained AI chosen and two decisions to
 * ask about unless `state` says otherwise, telling `onask` by beginning a
 * spell of the page's `asking`. Each request is held until the test answers
 * or fails it, and notes whether the gate was already shut as it was sent;
 * `told` notes, each time the review said it was asking, whether it said so
 * untracked. `run()` runs the effect and answers its cleanup. */
function askingNotes(asking, state = {}) {
  const requests = [];
  const context = vm.createContext({
    notes: [{ turn: 1 }, { turn: 2 }], engine: {}, retry: 0, reviewer: 'strong', cached: null,
    trainedNotes: null, completed: 0, reviewing: false, failure: '', AbortController, told: [], untracking: false,
    untrack: read => {
      context.untracking = true;
      try { return read(); } finally { context.untracking = false; }
    },
    onask: () => {
      context.told.push(context.untracking);
      return asking.begin();
    },
    analyzePolicy: () => { throw new Error('The stand-in for the questions asks nothing itself'); },
    reviewWithStrong: (_engine, _notes, _analyze, { signal }) => new Promise((answer, fail) => {
      requests.push({ signal, shut: asking.gate() !== null, answer, fail });
    }),
    ...state,
  });
  const effect = vm.runInContext(`(${askingEffect})`, context);
  return { context, requests, run: () => effect() };
}

test("the hand's notes shut the review's gate before their first question, and open it once, however they stop", async () => {
  // Answered: shut, untracked, before the first question is sent, and open
  // again as the answers come.
  let asking = new Asking(), notes = askingNotes(asking);
  const close = notes.run();
  assert.deepEqual(notes.context.told, [true], 'told once, untracked');
  assert.equal(notes.requests.length, 1);
  assert.equal(notes.requests[0].shut, true, 'shut before the first question is sent');
  const rows = [{ agreed: true }];
  notes.requests[0].answer(rows);
  await turn();
  assert.equal(asking.gate(), null, 'open as the answers come');
  assert.equal(notes.context.trainedNotes, rows);
  assert.equal(notes.context.reviewing, false);
  // Closed later, they say nothing more, which would open the gate on
  // another spell under way meanwhile.
  const other = asking.begin();
  close();
  assert.notEqual(asking.gate(), null, 'the notes said once that they stopped');
  other();

  // A failure, or no answer in time, which fails every request the worker
  // holds: open as it comes, and said.
  for (const error of [new Error('The opponent worker failed'), new Error('The trained opponent did not answer in time')]) {
    asking = new Asking();
    notes = askingNotes(asking);
    notes.run();
    notes.requests[0].fail(error);
    await turn();
    assert.equal(asking.gate(), null, error.message);
    assert.equal(notes.context.failure, error.message);
  }

  // Closed before the answers come, as when the next hand is dealt, Play is
  // left or Club is chosen: open at once, the question dropped, and nothing
  // more said as its refusal comes.
  asking = new Asking();
  notes = askingNotes(asking);
  notes.run()();
  assert.equal(asking.gate(), null, 'open as the notes are closed');
  assert.equal(notes.requests[0].signal.aborted, true, 'the question is dropped');
  const later = asking.begin();
  notes.requests[0].fail(new DOMException('Match changed', 'AbortError'));
  await turn();
  assert.notEqual(asking.gate(), null, 'nothing more is said');
  assert.equal(notes.context.failure, '');
  later();

  // Asked again, as Svelte does when what they review changes: the cleanup,
  // then the next run, which shuts the gate afresh, the first run's late
  // refusal leaving it shut.
  asking = new Asking();
  notes = askingNotes(asking);
  notes.run()();
  notes.run();
  assert.deepEqual(notes.context.told, [true, true]);
  assert.equal(notes.requests[1].shut, true);
  notes.requests[0].fail(new DOMException('Match changed', 'AbortError'));
  await turn();
  assert.notEqual(asking.gate(), null, "the first run's end leaves the next run's gate shut");
  notes.requests[1].answer([]);
  await turn();
  assert.equal(asking.gate(), null);

  // Nothing asked, so nothing said: Club chosen, no decision to ask about,
  // or answers already had for the same decisions.
  const decisions = [{ turn: 1 }], engine = {};
  for (const state of [{ reviewer: 'club' }, { notes: [] }, { notes: decisions, engine, cached: { source: decisions, engine, rows: [] } }]) {
    asking = new Asking();
    notes = askingNotes(asking, state);
    notes.run();
    assert.deepEqual({ told: notes.context.told, requests: notes.requests.length, gate: asking.gate() }, { told: [], requests: 0, gate: null },
      JSON.stringify(Object.keys(state)));
  }
});

test("the hand's notes ask Trained AI nothing about a move that was the only one, and still say it was", async () => {
  // A hand whose player declares riichi, after which each draw has to go.
  const match = new MatchSession(Game, 1, 'club'), opened = mask => Array.from(mask).filter(Boolean).length;
  try {
    match.advance(false);
    while (!match.engine.hand_is_over()) {
      const advised = match.engine.agent_pick('club');
      match.apply({ type: 'choose', kind: advised.kind, tile: advised.tile ?? null });
      match.advance(false);
    }
    const { engine } = match, notes = engine.review(), only = notes.map((_, index) => opened(engine.review_mask_mortal(index)) === 1);
    assert.ok(only.filter(Boolean).length >= 3, `${only.filter(Boolean).length} only moves`);
    const asked = [], asking = askingNotes(new Asking(), { notes, engine, reviewWithStrong, analyzePolicy: async (_planes, mask) => {
      asked.push(opened(mask));
      const best = mask.lastIndexOf(1);
      return { action: best, weights: Array.from(mask, (open, move) => Number(move === best)) };
    } });
    asking.run();
    while (asking.context.reviewing) await turn();
    assert.equal(asking.context.failure, '');
    assert.deepEqual(asking.context.trainedNotes.map(note => note.forced), only);
    assert.equal(asking.context.completed, notes.length, 'counted through to the last decision all the same');
    assert.ok(asked.length && asked.every(count => count > 1), `moves open at each question: ${asked.join(' ')}`);
  } finally { match.dispose(); }
});

test("the page gives the review of the game so far the gate that the hand's notes, the review's reasoning and a batch with the worker shut, and counts its batches with the reasoning's passes", async () => {
  // The page's own wiring, from its source: what it tells the notes to call
  // as they begin to ask, the gate it gives the review and what the review's
  // batches go through, each run on the spells the page counts; and the
  // spells it gives the reasoning, the same ones.
  const appSource = readFileSync(new URL('../src/App.svelte', import.meta.url), 'utf8');
  const app = parse(appSource, { modern: true }), script = app.instance.content;
  const declared = name => find(script, node => node.type === 'VariableDeclarator' && node.id.name === name)?.init;
  for (const name of ['notesAsking', 'insightAsking', 'workerBatches']) assert.equal(declared(name)?.callee.name, 'Asking', `the page counts ${name}`);
  const onask = find(app.fragment, node => node.type === 'Component' && node.name === 'Review')
    ?.attributes.find(attribute => attribute.name === 'onask')?.value?.expression;
  const options = find(script, node => node.type === 'NewExpression' && node.callee.name === 'MatchReview')?.arguments[2]?.properties;
  const option = name => options?.find(property => property.key?.name === name)?.value;
  const [gate, batch] = [option('gate'), option('analyzeBatch')];
  assert.ok(onask && gate && batch, 'the notes are told what to call as they ask, and the review is given a gate and a way to ask');
  const given = find(script, node => node.type === 'CallExpression' && node.callee.name === 'reviewInsight')?.arguments[0]?.properties;
  assert.deepEqual(['asking', 'notes', 'batches'].map(name => given?.find(property => property.key?.name === name)?.value?.name),
    ['insightAsking', 'notesAsking', 'workerBatches'], "the reasoning asks in spells of its own, waiting for the notes and for the worker's batches");
  const notesAsking = new Asking(), insightAsking = new Asking(), workerBatches = new Asking();
  let answer = null;
  const analyzeBatch = () => new Promise(resolve => { answer = resolve; });
  const context = vm.createContext({ notesAsking, insightAsking, workerBatches, anyGate, countedBatches, analyzeBatch });
  const run = node => vm.runInContext(`(${appSource.slice(node.start, node.end)})`, context);
  const [ask, shut] = [onask, gate].map(run);
  assert.equal(shut(), null, 'open while nothing asks');
  const stop = ask();
  assert.ok(shut() instanceof Promise, 'shut while the notes ask');
  stop();
  assert.equal(shut(), null, 'open once they stop');
  const end = insightAsking.begin();
  assert.ok(shut() instanceof Promise, 'shut while the reasoning asks');
  end();
  assert.equal(shut(), null, 'open once it stops');
  // The review's batches go through the page's counted way of asking, so
  // that the reasoning's passes wait while one is with the worker.
  const reviewBatch = run(batch.type === 'Identifier' ? declared(batch.name) : batch);
  const asked = reviewBatch([]);
  assert.ok(workerBatches.gate() instanceof Promise, "the review's batch is counted while it is with the worker");
  // The review's own gate waits for it too: a batch let go at Stop runs on in
  // the worker, and Continue sends the next only once it is answered.
  assert.ok(shut() instanceof Promise, 'shut while a batch is with the worker');
  answer([]);
  assert.deepEqual(await asked, []);
  assert.equal(workerBatches.gate(), null, 'and no longer once answered');
  assert.equal(shut(), null, 'open again then');
});

test("the page has the review tell its screen when its batches move to the graphics card or back", () => {
  // The review's time a position is none once its batches run elsewhere than
  // where it was measured, and its screen keeps what it last read: a search
  // would be timed by a card since declined. From the page's own source,
  // what it does when it hears the runtime change.
  const appSource = readFileSync(new URL('../src/App.svelte', import.meta.url), 'utf8');
  const script = parse(appSource, { modern: true }).instance.content;
  const heard = find(script, node => node.type === 'CallExpression' && node.callee?.name === 'reportRuntime')?.arguments[0];
  assert.ok(heard, 'the page hears each change of runtime');
  const told = [];
  const context = vm.createContext({ mounted: true, trainedRuntime: 'webgpu', matchReview: null });
  const hear = vm.runInContext(`(${appSource.slice(heard.start, heard.end)})`, context);
  // The review reads where its batches run as it is told, so the page knows it by then.
  context.matchReview = { notify: () => told.push(context.trainedRuntime) };
  hear('wasm');
  assert.equal(context.trainedRuntime, 'wasm');
  assert.deepEqual(told, ['wasm'], 'the review tells its screen, once the page has the runtime');
  // No review yet: only the runtime is kept. A page that has gone hears nothing.
  context.matchReview = null;
  hear('webgpu');
  assert.equal(context.trainedRuntime, 'webgpu');
  Object.assign(context, { mounted: false, matchReview: { notify: () => told.push('gone') } });
  hear('wasm');
  assert.equal(context.trainedRuntime, 'webgpu');
  assert.deepEqual(told, ['wasm']);
});

test("with Trained AI's move hidden, the hand's notes edge every decision alike, agreed or not, until the answers are shown", () => {
  // The notes keep the answers back: their rows take the edge that neither
  // agrees nor differs, and without the setting they do not.
  const hidden = render(Review, { props: { notes: differing, adviser: 'club', hideAnswers: true } }).body;
  assert.match(hidden, /<section class="review\b[^"]*\bhiding\b/);
  const shown = render(Review, { props: { notes: differing, adviser: 'club' } }).body;
  assert.doesNotMatch(shown, /<section class="review\b[^"]*\bhiding\b/);
  // A server render lists only the decisions where the adviser differs, so
  // the green edge of one where it agreed, listed under Every decision, is
  // read from the component's own rule for it, as Svelte runs it.
  const rule = find(parse(reviewSource, { modern: true }).fragment, node => node.type === 'ClassDirective' && node.name === 'agreed');
  assert.ok(rule, 'a decision the adviser agreed with has an edge of its own');
  const agreedEdge = (note, hiding) => vm.runInNewContext(`(${reviewSource.slice(rule.expression.start, rule.expression.end)})`, { note, hiding });
  assert.equal(agreedEdge({ agreed: true }, true), false, 'not while the answers are kept back');
  assert.equal(agreedEdge({ agreed: true }, false), true, 'once they are shown');
  assert.equal(agreedEdge({ agreed: false }, false), false);
});

/** What the review derives under `name`, as it is written in its source. */
function derivedSource(name) {
  const init = find(parse(reviewSource, { modern: true }).instance.content, node => node.type === 'VariableDeclarator' && node.id.name === name)?.init;
  assert.equal(init?.callee?.name, '$derived', `the review derives ${name}`);
  return reviewSource.slice(init.arguments[0].start, init.arguments[0].end);
}

test("the line that says Trained AI is reviewing never changes as the review goes on: how far it has got is beside it, and its region is not marked busy", () => {
  // A status line is read out whenever its words change, so the count, which
  // changes at every decision, and the download's note, at every percent,
  // are no part of it. The two are derived apart, read here from the
  // component's own source, as Svelte runs them.
  const said = state => {
    const context = vm.createContext({ notes: Array.from({ length: 14 }, () => ({})), completed: 0, download: '', ...state });
    context.progress = vm.runInContext(`(${derivedSource('progress')})`, context);
    return [context.progress, vm.runInContext(`(${derivedSource('count')})`, context)];
  };
  const words = 'Trained AI is reviewing your decisions…';
  assert.deepEqual(said({ linesKnown: true, reviewing: true }), [words, '0 of 14']);
  assert.deepEqual(said({ linesKnown: true, reviewing: true, completed: 9 }), [words, '9 of 14'], 'the same words at every count');
  assert.deepEqual(said({ linesKnown: true, reviewing: true, download: 'downloading the trained network 37%' }),
    [words, '0 of 14 · downloading the trained network 37%'], 'and at every percent of a download');
  // Neither before the line is known to a screen reader, nor once the review is over.
  assert.deepEqual(said({ linesKnown: false, reviewing: true, completed: 3 }), ['', '']);
  assert.deepEqual(said({ linesKnown: true, reviewing: false, completed: 14 }), ['', '']);
  // As first drawn: the status line waits empty and out of sight, alone in
  // its line; the count is no part of it; and nothing marks the region busy,
  // which could keep a screen reader from saying the line at all.
  const html = render(Review, { props: { notes: differing, trainedAvailable: true, engine: {} } }).body;
  assert.match(html, /<div class="[^"]*\bvisually-hidden\b[^"]*"><p data-review-progress="" role="status"[^>]*><\/p>/);
  assert.doesNotMatch(html, /data-review-count|aria-busy/);
  const line = find(parse(reviewSource, { modern: true }).fragment, node => node.type === 'RegularElement'
    && node.attributes.some(attribute => attribute.name === 'data-review-progress'));
  assert.equal(reviewSource.slice(line.fragment.nodes[0].start, line.fragment.nodes.at(-1).end), '{progress}', 'the status line holds the words alone');
});

test("each decision is numbered by its place among the hand's, as the review of the game numbers it, and not by the table's discards or by its place in the list", () => {
  // Of a hand's five decisions the second and the fourth differ, and are the
  // only two listed. The table's discards had come to 6 and 60 by then.
  const [differs] = differing, agrees = { ...differs, agreed: true };
  const html = review([agrees, { ...differs, turn: 6 }, agrees, { ...differs, turn: 60 }, agrees]);
  assert.deepEqual([...html.matchAll(/<span class="number[^"]*">([^<]*)<\/span>/g)].map(([, number]) => number), ['2', '4']);
});

test("an only move is left out of the count of decisions matched, as the review of the game leaves it out, and its line says so in place of an answer", () => {
  const same = (turn, tile, words) => ({ turn, played: `discards the ${words}`, played_kind: 'discard', played_tile: tile,
    advised: `discards the ${words}`, advised_tile: tile, agreed: true, reason: 'the move the adviser would have made' });
  const notes = [...differing, same(5, '2s', '2 bamboo'), same(6, '7p', '7 circles'), same(7, '1z', 'east wind')];
  // Club's notes do not say which moves were the only ones, so the engine is
  // asked how many moves were open at each: here one at each of the last two,
  // the discards after a riichi. They are no choice, so they are counted
  // neither as matched nor among the decisions, and the count says so.
  const engine = { review_choices: index => Array.from({ length: index >= 2 ? 1 : 3 }, () => ({ kind: 'discard' })) };
  const counted = text(render(Review, { props: { notes, engine, adviser: 'club' } }).body);
  assert.match(counted, /1 of 2 decisions with a choice matched Club\./);
  assert.match(counted, /Every decision \(4\)/, 'every decision is still listed');
  // A hand without an only move is counted as before, in the words as before;
  // so is one whose engine is gone, which cannot be asked.
  const open = { review_choices: () => [{ kind: 'discard' }, { kind: 'discard' }] };
  assert.match(text(render(Review, { props: { notes, engine: open, adviser: 'club' } }).body), /3 of 4 decisions matched Club\./);
  assert.match(text(render(Review, { props: { notes, adviser: 'club' } }).body), /3 of 4 decisions matched Club\./);
  assert.match(text(render(Review, { props: { notes: notes.slice(0, 3), engine, adviser: 'club' } }).body), /1 of 2 decisions with a choice matched Club\./);
  const second = { review_choices: index => Array.from({ length: index === 1 ? 1 : 3 }, () => ({ kind: 'discard' })) };
  assert.match(text(render(Review, { props: { notes: notes.slice(1, 3), engine: second, adviser: 'club' } }).body), /1 of 1 decision with a choice matched Club\./);
  // The line of an only move says that it was one before anything else is
  // asked of it, so whether the answers are kept back or shown, and whichever
  // adviser reviews. A server render lists only the decisions where the
  // adviser differs, so that is read from the component's own markup; the
  // browser check sees the lines themselves.
  const source = node => reviewSource.slice(node.start, node.end);
  const line = find(parse(reviewSource, { modern: true }).fragment, node => node.type === 'IfBlock' && source(node.test) === 'note.forced');
  assert.ok(line, "a line gives what it gives by whether its move was the only one");
  assert.match(source(line.consequent.nodes[0]), /^<p class="only">Only move<\/p>/);
  const then = find(line.alternate, node => node.type === 'IfBlock');
  assert.equal(source(then.test), 'hiding', 'asked before whether the answers are kept back');
});

test("the hand's review is headed at the page's second level, and its list of decisions takes focus and says that it is a list", () => {
  // The result's heading, the standings' and the review of the game's are
  // second-level too: on a phone the result steps aside as this review opens,
  // and a third-level heading then followed the page's first.
  const html = render(Review, { props: { notes: differing, adviser: 'club' } }).body;
  assert.match(html, /<h2 tabindex="-1"[^>]*>Your hand, looked at again<\/h2>/);
  assert.doesNotMatch(html, /<h[1-6]\b(?<!<h2)/, 'no other heading');
  // The list scrolls in a box of its own with nothing in it to tab to, so the
  // box takes focus, for the keys that scroll; and it is a list in so many
  // words, which Safari does not say of one drawn without markers.
  assert.match(html, /<ol role="list" aria-label="decisions" tabindex="0"[^>]*>/);
});
