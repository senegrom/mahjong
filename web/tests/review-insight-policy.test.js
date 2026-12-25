import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import init, { Game, PhysicalAnalysis, review_facts } from '../src/wasm/riichi.js';
import { MORTAL_REACH, sameMove, weightsByChoice } from '../src/lib/action-weights.js';
import { Asking, GPU_BATCH, batchFor, scanMatch } from '../src/lib/game-review.js';
import { PASS, applyEdits, movesOf, singleEdits, tablesAtMost, tablesFirstAsked } from '../src/lib/review-insight.js';
import { FORWARDS_A_TABLE, MatchInsight, RULE_DECIDES, anyGate, countedBatches, keptTime, questionOf, reasonedAbout, reviewInsight,
  searchTime, trainedAsk } from '../src/lib/review-insight-policy.js';
import { policyWeights } from '../src/lib/policy-weights.js';
import { reviewWithStrong } from '../src/lib/review-policy.js';
import { MatchSession } from '../src/lib/session.js';
import { MOVES, average, swapMoves } from '../src/lib/suits.js';
import { DAMA_RULE, MORTAL_AGARI, SILENT_RULE } from '../src/lib/trained-move.js';
import { saidLines } from './fixtures/insight-panel.js';
import { COULD_LIFT, STAYS_LAST, northOn, probe, tsumo } from './fixtures/last-hand-tables.js';
import { recordedAsk, recordedQuestions } from './fixtures/recorded-insight.js';
import { clubAdvisedGame, eachDecision, handTables, reviewCheckGame } from './fixtures/review-check-game.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

const questions = recordedQuestions(Game, PhysicalAnalysis), entry = questions.find(question => question.id === 'e3-5');
/** East 3 #5's search: the unedited table and its 35 changes, in passes of
 * the review's batch. */
const SEARCH = [PASS, PASS, PASS, PASS, 4];
/** East 3 #5's Why line, and what its search finds, as the panel reads them
 * (saidLines), on the recorded run's answers. */
const WHY_SAID = 'Partly: You had already thrown a 7 characters, so a wait on it would be furiten. Trained AI puts 93.0% on tiles you had already thrown.';
const SEARCH_SAID = [
  'One change and it throws your west wind:',
  '- A faster hand (7 of 7 tried): if your white dragon had been a 2 circles (your hand a step closer to waiting and one safe tile fewer): your west wind 99.6%, the 7 characters 0.2%.',
  '- What the hand is worth (4 of 14 tried): if the dora indicator had been the 8 bamboo, not the 9 bamboo, making the 9 bamboo dora (2 more dora in your hand): your west wind 94.3%, the 7 characters 2.0%.',
  '- What is safe (2 of 8 tried): if South had declared riichi with their last discard, the west wind (a second riichi and the 7 characters no longer safe): your west wind 70.8%, the 7 characters <0.1%.',
  'Not moved by the score (±8,000, ±16,000) or the round.',
];
const turn = () => new Promise(resolve => setImmediate(resolve));
async function until(ready, what) {
  for (let count = 0; count < 1000 && !ready(); count++) await turn();
  assert.ok(ready(), what);
}

/** Trained AI's weights over Mortal's forty-six moves for a table, from a
 * recorded answer: each of the engine's moves given its recorded weight, and
 * a move the record does not keep none. */
function mortalWeights(table, moves) {
  const analysis = new PhysicalAnalysis(table);
  try {
    const choices = analysis.agent_choices();
    const planes = analysis.agent_observation_mortal(), mask = analysis.agent_mask_mortal();
    const weights = Array.from(mask, (open, action) => {
      if (!open) return 0;
      const choice = action === MORTAL_REACH ? { kind: 'riichi', tile: null }
        : choices.find(listed => listed.index === analysis.agent_action_from_mortal(action, false));
      return moves.find(move => choice && sameMove(move, choice))?.weight ?? 0;
    });
    return { planes, mask, weights };
  } finally { analysis.free(); }
}
/** The moves that carry weight, in tile order. */
const weighed = moves => moves.filter(move => move.weight > 0).sort((a, b) => (a.tile ?? '').localeCompare(b.tile ?? ''));
const planesKey = (planes, mask) => `${Array.from(mask).join('')}:${Array.from(planes).flatMap((value, at) => (value ? [`${at}=${value}`] : [])).join(',')}`;

/** The policy worker as the recorded run answered East 3 #5, or the questions
 * named (`asked`), keyed by the planes the engine writes for each table the
 * record answers, so that every table goes through the page's own encoding
 * and back. `sizes` notes each batch; `onBatch(sent)` hears each before it is
 * answered, with how many came before it. A pass is never cancelled: the
 * worker runs one it has begun to its end. */
function recordedNetwork({ onBatch = () => {}, asked = [entry] } = {}) {
  const byPlanes = new Map();
  for (const question of asked) {
    for (const [key, answer] of recordedAsk(question).answers) {
      const { planes, mask, weights } = mortalWeights(JSON.parse(key), answer.moves);
      byPlanes.set(planesKey(planes, mask), weights);
    }
  }
  const sizes = [];
  const analyzeBatch = async positions => {
    onBatch(sizes.length);
    sizes.push(positions.length);
    await turn();
    return positions.map(({ planes, mask }) => {
      const weights = byPlanes.get(planesKey(planes, mask));
      if (!weights) throw new Error('A table the recorded run never asked');
      return { action: weights.indexOf(Math.max(...weights)), weights };
    });
  };
  return { analyzeBatch, sizes };
}

/** East 3 #5, or another recorded question, as the review keeps it: the
 * player's discard and Trained AI's, and every move's weight read into the
 * listed choices, as the review reads the network's answer (weightsByChoice). */
function reviewedDecision(question = entry) {
  const analysis = new PhysicalAnalysis(question.position);
  try {
    const { weights } = mortalWeights(question.position, question.weights);
    return { played_kind: 'discard', played_tile: question.played.tile, advised_kind: 'discard', advised_tile: question.preferred.tile,
      weighted: weightsByChoice(analysis, analysis.agent_choices(), weights, action => analysis.agent_action_from_mortal(action, false)) };
  } finally { analysis.free(); }
}

/** How the recorded run is replayed: each pass asked once. The run was the
 * plain player's, and its answers keep only the moves a panel reads, so the
 * mean of one and a renamed game's would give those moves the weight the
 * record does not keep (trainedAsk's `askBoth`). */
const askOnce = (ask, tables) => ask(tables);
/** The reasoning asked of `network`, with the spells of asking, of the notes
 * and of the worker's batches it keeps to, replaying the recorded run. */
const insightOf = (network, asking = new Asking(), notes = new Asking(), batches = new Asking()) => ({ asking, notes, batches,
  insight: reviewInsight({ PhysicalAnalysis, review_facts, analyzeBatch: network.analyzeBatch, asking, notes, batches, askBoth: askOnce }) });

test('a hand\'s tables, as these tests write them, are the positions the engine writes at the hand\'s end', () => {
  const snapshot = reviewCheckGame(Game), hands = scanMatch(Game, snapshot), written = [];
  eachDecision(Game, snapshot, ({ hand, position }) => { written[hand.index] = [...(written[hand.index] ?? []), position]; });
  for (const hand of hands) assert.deepEqual(handTables(Game, snapshot, hand), written[hand.index], hand.name);
  assert.equal(written.flat().length, 139);
});

test('Trained AI is asked through analyzeBatch in passes of the review\'s batch, and its answers read back into the engine\'s moves', async () => {
  const network = recordedNetwork(), { insight } = insightOf(network);
  const question = questionOf(reviewedDecision(), entry.position);
  // The review's weights come back as moves, the same as the recorded run's.
  assert.deepEqual(weighed(question.weights), weighed(entry.weights));
  const why = await insight.why(question);
  assert.deepEqual(network.sizes, [2], 'the unedited table and the furiten taken away');
  const search = await insight.search(question);
  assert.deepEqual(network.sizes, [2, ...SEARCH]);
  assert.deepEqual([...saidLines(why), ...saidLines(search.said)], [WHY_SAID, ...SEARCH_SAID]);
});

test('a search shuts the review\'s gate while it asks, and opens it however it ends', async () => {
  let shutWhileAsking = null;
  const network = recordedNetwork({ onBatch: () => { shutWhileAsking ??= review(); } });
  const { insight, asking, notes } = insightOf(network);
  // The review of the game waits at the gate of the notes and of the search.
  const review = anyGate(notes, asking);
  assert.equal(review(), null);
  const progress = [];
  await insight.search(questionOf(reviewedDecision(), entry.position), { onProgress: step => progress.push(step) });
  assert.ok(shutWhileAsking instanceof Promise, 'shut while the search asked');
  assert.equal(review(), null, 'open once it has ended');
  assert.deepEqual(progress.at(-1), { asked: 36, planned: 36 });
  // A search that fails ends its spell too.
  const failing = insightOf({ analyzeBatch: async () => { throw new Error('Trained AI did not answer in time'); } });
  await assert.rejects(failing.insight.search(questionOf(reviewedDecision(), entry.position)), /did not answer in time/);
  assert.equal(anyGate(failing.notes, failing.asking)(), null);
});

test('a search waits while the hand\'s notes ask, and goes on where it was', async () => {
  let stopNotes = null;
  const network = recordedNetwork({ onBatch: sent => { if (sent === 0) stopNotes = notes.begin(); } });
  const { insight, notes } = insightOf(network);
  // The notes begin to ask while the first pass is under way: the second
  // waits until they stop, then goes on.
  const search = insight.search(questionOf(reviewedDecision(), entry.position));
  await until(() => stopNotes, 'the first pass is sent');
  for (let count = 0; count < 20; count++) await turn();
  assert.deepEqual(network.sizes, [PASS], 'no pass while the notes ask');
  stopNotes();
  const found = await search;
  assert.deepEqual(network.sizes, SEARCH);
  assert.equal(found.status, 'searched');
});

test('a search stopped while it waits for the notes stops at once, and ends its spell', async () => {
  const network = recordedNetwork(), { insight, notes, asking } = insightOf(network), stop = new AbortController();
  const stopNotes = notes.begin();
  const search = insight.search(questionOf(reviewedDecision(), entry.position), { signal: stop.signal });
  await until(() => asking.gate(), 'the search holds its spell');
  stop.abort();
  await assert.rejects(search, { name: 'AbortError' });
  assert.deepEqual([network.sizes, asking.gate()], [[], null]);
  stopNotes();
});

test('a table the rules refuse is answered as refused, and never sent', async () => {
  // East 3 #5 with a fifth white dragon in West's river.
  const fifth = structuredClone(entry.position);
  fifth.players[2].discards.push(...['5z', '5z', '5z', '5z'].map((tile, at) => ({ tile, order: 100 + at, drawn: false, riichi: false, claimed: false })));
  const network = recordedNetwork();
  const answers = await trainedAsk({ PhysicalAnalysis, analyzeBatch: network.analyzeBatch, askBoth: askOnce })([fifth, entry.position]);
  assert.deepEqual(network.sizes, [1]);
  assert.match(answers[0].refused, /More than four copies/);
  assert.deepEqual(weighed(answers[1].moves), weighed(entry.weights));
});

test('a search needs spells of asking apart from the notes\' and from the worker\'s batches', () => {
  const shared = new Asking(), own = new Asking(), ask = { PhysicalAnalysis, review_facts, analyzeBatch: async () => [] };
  assert.throws(() => reviewInsight({ ...ask, asking: shared, notes: shared, batches: own }), /apart from the notes/);
  for (const batches of [undefined, shared]) {
    assert.throws(() => reviewInsight({ ...ask, asking: shared, notes: own, batches }), /batches need spells of their own/);
  }
});

/** The policy worker as it runs requests, as policy.worker.js runs them: one
 * at a time, in turn, each to its end once begun, whatever is cancelled, and
 * one still queued dropped when its signal stops it; a request stopped by its
 * signal fails at once either way, as policy.js fails it. `answer()` lets the
 * request under way finish, answered as the recorded run answered the
 * questions named (`asked`), and `fail(error)` fails it, as a worker reset
 * fails every request. `sent` counts the requests it was given, `deepest`
 * the most it held at once, and `dropped` says whether anybody still waits
 * for the one under way, as the page is told it (gpu-batches.js). */
function workerOfPasses({ asked } = {}) {
  const recorded = recordedNetwork({ asked }), waiting = [];
  let deepest = 0;
  return {
    get sent() { return recorded.sizes.length + waiting.length; },
    get deepest() { return deepest; },
    get dropped() { return waiting[0].dropped(); },
    analyzeBatch: (positions, signal, dropped) => new Promise((resolve, reject) => {
      const request = { positions, resolve, reject, dropped };
      waiting.push(request);
      deepest = Math.max(deepest, waiting.length);
      signal?.addEventListener('abort', () => {
        if (waiting.indexOf(request) > 0) waiting.splice(waiting.indexOf(request), 1);
        reject(new DOMException('Match changed', 'AbortError'));
      }, { once: true });
    }),
    answer: () => { const pass = waiting.shift(); recorded.analyzeBatch(pass.positions).then(pass.resolve, pass.reject); },
    fail: error => waiting.shift().reject(error),
  };
}

test('the reasoning\'s passes wait their turn in the page, one with the worker at a time, and a question stopped while it waits sends nothing', async () => {
  // The three recorded decisions whose Why lines ask Trained AI, opened one
  // after another, each Why line stopped as the next decision opens, on a
  // device slow enough that the first pass is still with the worker. Passes
  // sent as each Why line asked would wait in the worker's queue, and run
  // however stopped, being sent without a signal: the stopped ones then kept
  // the last one waiting.
  const probing = ['e3-5', 's3-4', 'e2b-14'].map(id => questions.find(question => question.id === id));
  const worker = workerOfPasses({ asked: probing }), { insight } = insightOf(worker), stops = [], lines = [];
  for (const question of probing) {
    stops.at(-1)?.abort();
    stops.push(new AbortController());
    lines.push(insight.why(questionOf(reviewedDecision(question), question.position), { signal: stops.at(-1).signal })
      .then(why => saidLines(why), error => error.name));
    for (let count = 0; count < 20; count++) await turn();
  }
  assert.equal(worker.sent, 1, 'the first Why line\'s pass, and no other');
  worker.answer();
  await until(() => worker.sent === 2, 'the last Why line sends its pass once the first is answered');
  worker.answer();
  assert.deepEqual(await Promise.all(lines), ['AbortError', 'AbortError', [
    'Why: You had already thrown an 8 bamboo, so a wait on it would be furiten. Trained AI puts 99.2% on tiles you had already thrown. If your second and ninth discards had each been a 1 characters, not the 8 bamboo: the 2 bamboo 66.4%, your 6 bamboo <0.1%, the 8 bamboo <0.1%.',
  ]]);
  assert.deepEqual([worker.sent, worker.deepest], [2, 1]);
});

test('a pass waits for the review\'s batch already with the worker, so that what is sent next waits behind one request at most', async () => {
  // The review's batch is with the worker when the search is pressed. The
  // search's first pass, sent behind the batch, would keep whatever came
  // next behind both: the notes' first question behind sixteen positions.
  const worker = workerOfPasses(), batches = new Asking(), { insight, notes, asking } = insightOf(worker, new Asking(), new Asking(), batches);
  const reviewBatch = countedBatches(worker.analyzeBatch, batches), review = anyGate(notes, asking);
  const analysis = new PhysicalAnalysis(entry.position);
  const table = { planes: analysis.agent_observation_mortal(), mask: analysis.agent_mask_mortal() };
  analysis.free();
  const reviewed = reviewBatch([table]);
  const search = insight.search(questionOf(reviewedDecision(), entry.position));
  for (let count = 0; count < 20; count++) await turn();
  assert.deepEqual([worker.sent, review() instanceof Promise], [1, true], 'the search waits for the batch, and the review for the search');
  worker.answer();
  assert.equal((await reviewed).length, 1);
  for (let pass = 0; pass < SEARCH.length; pass++) {
    await until(() => worker.sent === pass + 2, 'the next pass is with the worker');
    worker.answer();
  }
  assert.equal((await search).status, 'searched');
  assert.deepEqual([worker.sent, worker.deepest, review(), batches.gate()], [SEARCH.length + 1, 1, null, null]);
});

test('a review batch stopped by its signal holds the passes back until the worker has answered it, and one stopped before it is sent is not sent', async () => {
  // The player stops the review with its Stop button while its batch runs,
  // and opens a decision whose Why line asks. The worker runs the batch to
  // its end, so the Why line's pass, sent at once, would wait behind it.
  const worker = workerOfPasses(), batches = new Asking(), { insight } = insightOf(worker, new Asking(), new Asking(), batches);
  const reviewBatch = countedBatches(worker.analyzeBatch, batches), stop = new AbortController();
  const analysis = new PhysicalAnalysis(entry.position);
  const table = { planes: analysis.agent_observation_mortal(), mask: analysis.agent_mask_mortal() };
  analysis.free();
  const reviewed = reviewBatch([table], stop.signal);
  assert.equal(worker.dropped, false);
  stop.abort();
  await assert.rejects(reviewed, { name: 'AbortError' });
  assert.equal(worker.dropped, true);
  const why = insight.why(questionOf(reviewedDecision(), entry.position));
  for (let count = 0; count < 20; count++) await turn();
  assert.deepEqual([worker.sent, batches.gate() instanceof Promise], [1, true], 'the stopped batch runs on, and the Why line waits');
  worker.answer();
  await until(() => worker.sent === 2, 'the Why line sends its pass once the batch is answered');
  worker.answer();
  assert.equal((await why).label, 'Partly');
  assert.deepEqual([worker.deepest, batches.gate()], [1, null]);
  await assert.rejects(reviewBatch([table], stop.signal), { name: 'AbortError' });
  assert.equal(worker.sent, 2, 'nothing sent for a batch stopped before it went');
});

test('a search stopped while its pass is with the worker holds the review back until the worker has answered that pass', async () => {
  // The worker runs the pass to its end whatever is cancelled, and a batch
  // the review sent meanwhile would wait behind it, and the notes' next
  // question behind both.
  const worker = workerOfPasses(), { insight, notes, asking } = insightOf(worker), review = anyGate(notes, asking), stop = new AbortController();
  const search = insight.search(questionOf(reviewedDecision(), entry.position), { signal: stop.signal });
  await until(() => worker.sent === 1, 'the first pass is with the worker');
  assert.equal(worker.dropped, false);
  stop.abort();
  await assert.rejects(search, { name: 'AbortError' });
  assert.equal(worker.dropped, true, 'nobody waits for it, and the pass says so, though it is sent without the signal');
  assert.ok(review() instanceof Promise, 'the review waits while the pass runs');
  worker.answer();
  await until(() => review() === null, 'the review goes on once the pass is answered');
  assert.equal(worker.sent, 1, 'nothing more was asked');
  // A pass that fails, as every request fails when the worker is reset, lets
  // the review go on too, and nobody is left to hear the failure.
  const failing = workerOfPasses(), second = insightOf(failing), stopped = new AbortController();
  const searching = second.insight.search(questionOf(reviewedDecision(), entry.position), { signal: stopped.signal });
  await until(() => failing.sent === 1, 'the first pass is with the worker');
  stopped.abort();
  await assert.rejects(searching, { name: 'AbortError' });
  assert.ok(anyGate(second.notes, second.asking)() instanceof Promise);
  failing.fail(new Error('Trained AI did not answer in time'));
  await until(() => anyGate(second.notes, second.asking)() === null, 'the review goes on once the pass has failed');
});

test('a pass takes about as long as the review\'s batch at the device\'s speed, a table counted as the positions it takes, so that what is sent behind one waits no longer than behind the review', async () => {
  // Before anything is measured the review's batch, the most a pass asks;
  // at 2.5 seconds a position, a table taking 1.43 positions on average
  // (FORWARDS_A_TABLE), as many as take about ten seconds (batchFor): the
  // search's 36 tables in eighteen passes of two.
  assert.equal(batchFor(null), PASS);
  assert.equal(batchFor(2500 * FORWARDS_A_TABLE), 2);
  const network = recordedNetwork(), asking = new Asking(), notes = new Asking(), batches = new Asking();
  const insight = reviewInsight({ PhysicalAnalysis, review_facts, analyzeBatch: network.analyzeBatch, asking, notes, batches, positionMs: () => 2500,
    askBoth: askOnce });
  const found = await insight.search(questionOf(reviewedDecision(), entry.position));
  assert.deepEqual([found.status, network.sizes], ['searched', Array(18).fill(2)]);
});

test('on the graphics card a pass may ask up to GPU_BATCH tables, and the search finds what it found in passes of PASS', async () => {
  const search = async batchMost => {
    const network = recordedNetwork(), asking = new Asking(), notes = new Asking(), batches = new Asking();
    const insight = reviewInsight({ PhysicalAnalysis, review_facts, analyzeBatch: network.analyzeBatch, asking, notes, batches, positionMs: () => 1,
      askBoth: askOnce, ...(batchMost ? { batchMost } : {}) });
    return { found: await insight.search(questionOf(reviewedDecision(), entry.position)), sizes: network.sizes };
  };
  const card = await search(() => GPU_BATCH), plain = await search();
  assert.equal(card.found.status, 'searched');
  assert.equal(JSON.stringify(card.found), JSON.stringify(plain.found));
  assert.ok(Math.max(...plain.sizes) <= PASS);
  assert.ok(Math.max(...card.sizes) > PASS && Math.max(...card.sizes) <= GPU_BATCH, JSON.stringify(card.sizes));
});

test('a table where the seat may both add to its pon and declare a quad is read back as the review reads it', async () => {
  // Mortal has one kan, which the engine gives to the first kan open, so the
  // review leaves the added kan out, which nothing weighed. So does the answer
  // read back, or the unedited table would never match the review's.
  const { position, weights } = JSON.parse(readFileSync(new URL('./fixtures/review-insight-dual-kan.json', import.meta.url), 'utf8'));
  const analysis = new PhysicalAnalysis(position);
  let review;
  try {
    review = movesOf(weightsByChoice(analysis, analysis.agent_choices(), weights, action => analysis.agent_action_from_mortal(action, false)));
  } finally { analysis.free(); }
  const [answer] = await trainedAsk({ PhysicalAnalysis, analyzeBatch: async positions => positions.map(() => ({ weights })) })([position]);
  assert.deepEqual(answer.moves, review);
  assert.deepEqual(review.filter(move => /kan$/.test(move.kind)).map(move => [move.kind, move.tile, move.weight > 0.99]),
    [['concealed-kan', '1s', true]]);
});

/** The review check's game as its review holds it once Trained AI has
 * answered the recorded decisions named (reviewedDecision), every other
 * decision of the game not reviewed yet, each hand with a decision answered
 * holding its tables, as a review writes them with its decisions. `read`
 * counts how often its saved commands are read: the reasoning replays
 * nothing, so never. */
function reviewOf(asked = [entry]) {
  const snapshot = reviewCheckGame(Game), hands = scanMatch(Game, snapshot).map(hand => ({ ...hand, decisions: hand.frames.map(() => null) }));
  for (const question of asked) {
    const hand = hands[question.record.hand];
    hand.decisions[question.record.decision] = reviewedDecision(question);
    hand.tables ??= handTables(Game, snapshot, hand);
  }
  let read = 0;
  return { review: { hands, snapshot: { ...snapshot, get commands() { read++; return snapshot.commands; } } }, get read() { return read; } };
}
/** A recorded decision's key in the review, "hand:step". */
const keyOf = question => `${question.record.hand}:${question.record.decision}`;

test('the reasoning speaks only of a discard where Trained AI threw another tile', () => {
  const own = reviewedDecision();
  assert.equal(reasonedAbout(own), true);
  for (const [what, decision] of [['not reviewed yet', null], ['agreed', { ...own, advised_tile: own.played_tile }], ['an only move', { ...own, forced: true }],
    ['a call', { ...own, played_kind: 'pon', played_tile: null }], ['a riichi declared', { ...own, played_kind: 'riichi' }],
    ['a riichi advised', { ...own, advised_kind: 'riichi', advised_tile: null }],
    ['a tile a last-hand rule threw', { ...own, ruled: { rules: [DAMA_RULE] } }],
    ['a tile silent-last threw', { ...own, ruled: { rules: [SILENT_RULE] } }]]) assert.equal(reasonedAbout(decision), false, what);
});

test('a table where a last-hand rule would overrule the answer\'s best move is answered as refused, marked, without asking more', async () => {
  // Every table answered sure of its riichi, or of its win.
  const answer = async (position, best) => {
    const [answered] = await trainedAsk({ PhysicalAnalysis, analyzeBatch: async positions => positions.map(({ mask }) =>
      policyWeights(Array.from({ length: 46 }, (_, move) => (move === best ? 8 : 0)), mask)) })([position]);
    return answered;
  };
  const ruled = { refused: RULE_DECIDES, ruled: true };
  // A riichi whose tile keeps the player first, which the rule throws
  // undeclared; at a gap of 1,500 the tile is short, and the riichi stands.
  assert.deepEqual(await answer(probe(0), MORTAL_REACH), ruled);
  const declared = await answer(probe(1500), MORTAL_REACH);
  assert.equal(declared.moves.find(move => move.weight > 0.99)?.kind, 'riichi');
  // A riichi none of whose wins could lift the player off last, which
  // silent-last throws undeclared; where a ron could lift them it stands.
  assert.deepEqual(await answer(northOn(STAYS_LAST), MORTAL_REACH), ruled);
  const lifting = await answer(northOn(COULD_LIFT), MORTAL_REACH);
  assert.equal(lifting.moves.find(move => move.weight > 0.99)?.kind, 'riichi');
  // A self-draw that would leave the player alone in last, which the rule
  // declines; with West on 11,900 it would leave them level, and stands.
  assert.deepEqual(await answer(tsumo(12000), MORTAL_AGARI), ruled);
  const won = await answer(tsumo(11900), MORTAL_AGARI);
  assert.equal(won.moves.find(move => move.weight > 0.99)?.kind, 'tsumo');
  // Any other best move is read as before, whatever a rule would say of a
  // riichi or a win there.
  assert.ok((await answer(probe(0), 17)).moves.length);
});

test("a match's reasoning reads a hand's tables from its review, says nothing of a decision it does not reason about, and keeps a Why line once had", async () => {
  const network = recordedNetwork(), { insight: reasoning } = insightOf(network), held = reviewOf(), heard = [];
  const insight = new MatchInsight(held.review, reasoning, { onChange: () => heard.push(insight.at(keyOf(entry))?.why?.state ?? null) });
  // The decision before it in its hand, agreed with, and the one after it,
  // not reviewed: nothing to say.
  const hand = held.review.hands[entry.record.hand], step = entry.record.decision;
  hand.decisions[step - 1] = { ...hand.decisions[step], advised_tile: hand.decisions[step].played_tile };
  assert.deepEqual([insight.at(`${hand.index}:${step - 1}`), insight.at(`${hand.index}:${step + 1}`), held.read], [null, null, 0]);
  // The search asks first the tables the estimate counts, on the table the
  // engine writes for the decision, and at most those and its pairs; nothing
  // is had yet.
  const question = questionOf(hand.decisions[step], entry.position);
  assert.deepEqual(insight.at(keyOf(entry)), { why: null, search: null, tables: tablesFirstAsked(question), most: tablesAtMost(question), offered: true });
  assert.ok(insight.at(keyOf(entry)).tables >= 36, 'at least the unedited table and the 35 changes the search asks');
  // Shown, its Why line is worked out, asking Trained AI once, and kept: shown
  // again and stepped away from, it asks nothing more.
  insight.explain(keyOf(entry));
  assert.equal(insight.at(keyOf(entry)).why.state, 'asking');
  await until(() => insight.at(keyOf(entry)).why.state === 'done', 'the Why line is had');
  insight.explain(keyOf(entry));
  insight.leave(keyOf(entry));
  assert.deepEqual(saidLines(insight.at(keyOf(entry)).why.result), [WHY_SAID]);
  assert.deepEqual(network.sizes, [2], 'the unedited table and the furiten taken away, asked once');
  assert.equal(held.read, 0, "the hand's tables are the review's: no match is replayed to write them");
  assert.deepEqual(heard, ['asking', 'done'], 'every change is heard');
});

test('a search shows how far it has got, a step away or Cancel stops it and forgets it, the review waiting only for the pass the worker has, and one had is kept', async () => {
  const worker = workerOfPasses(), { insight: reasoning, notes, asking } = insightOf(worker), review = anyGate(notes, asking);
  const insight = new MatchInsight(reviewOf().review, reasoning), key = keyOf(entry);
  const searching = () => insight.at(key).search;
  // Pressed, it is under way at once, the unedited table, its 35 changes and
  // room for 28 pairs planned, and its first pass with the worker.
  insight.search(key);
  assert.deepEqual(searching(), { state: 'searching', asked: 0, planned: 64, status: undefined, said: undefined, failure: undefined });
  await until(() => worker.sent === 1, 'the first pass is with the worker');
  assert.equal(searching().planned, 64);
  worker.answer();
  await until(() => searching().asked === PASS, 'the first pass is answered');
  await until(() => worker.sent === 2, 'the second pass is with the worker');
  // A step away forgets it at once. The review waits for the pass the worker
  // runs to its end anyway, and then goes on; nothing more is asked.
  insight.leave(key);
  assert.equal(searching(), null);
  assert.ok(review() instanceof Promise, 'the review waits for the pass with the worker');
  worker.answer();
  await until(() => review() === null, 'the review goes on once that pass is answered');
  for (let count = 0; count < 20; count++) await turn();
  assert.equal(worker.sent, 2, 'nothing more is asked');
  // Cancel does as much.
  insight.search(key);
  await until(() => worker.sent === 3, 'the first pass of the search asked again is with the worker');
  insight.cancel(key);
  assert.equal(searching(), null);
  worker.answer();
  await until(() => review() === null, 'the review goes on');
  // Asked again and answered to its end, what it found is kept, through a
  // step away, and Cancel has nothing to stop.
  insight.search(key);
  for (const [pass] of SEARCH.entries()) {
    await until(() => worker.sent === 4 + pass, `pass ${pass + 1} is with the worker`);
    worker.answer();
  }
  await until(() => searching().state === 'done', 'the search is had');
  insight.leave(key);
  insight.cancel(key);
  assert.equal(searching().status, 'searched');
  assert.deepEqual(saidLines(searching().said), SEARCH_SAID);
  assert.deepEqual([worker.sent, review()], [3 + SEARCH.length, null]);
});

test('stopping the reasoning stops every Why line and search under way, and one that failed is said so and asked again', async () => {
  const later = questions.find(question => question.id === 's3-4');
  const worker = workerOfPasses({ asked: [entry, later] }), { insight: reasoning, notes, asking } = insightOf(worker);
  const insight = new MatchInsight(reviewOf([entry, later]).review, reasoning), review = anyGate(notes, asking);
  insight.explain(keyOf(entry));
  insight.search(keyOf(later));
  await until(() => worker.sent === 1, "the Why line's pass is with the worker");
  insight.stop();
  assert.deepEqual([insight.at(keyOf(entry)).why, insight.at(keyOf(later)).search], [null, null], 'both forgotten');
  worker.answer();
  await until(() => review() === null, 'the review goes on once the pass is answered');
  assert.equal(worker.sent, 1, 'the search never asked');

  // A worker that fails every request, as one reset fails them. The Why
  // line had its fact before its check asked, and says it, not checked.
  const failing = insightOf({ analyzeBatch: async () => { throw new Error('Trained AI did not answer in time'); } });
  const broken = new MatchInsight(reviewOf().review, failing.insight), key = keyOf(entry);
  broken.explain(key);
  broken.search(key);
  await until(() => broken.at(key).why.state === 'failed' && broken.at(key).search?.state === 'failed', 'both fail');
  const { why, ...rest } = broken.at(key);
  assert.deepEqual(rest, { tables: rest.tables, most: rest.most, offered: true,
    search: { state: 'failed', asked: undefined, planned: undefined, status: undefined, said: undefined, failure: 'Trained AI did not answer in time' } });
  assert.deepEqual([why.state, why.failure, why.result.verdict, why.result.check],
    ['failed', 'Trained AI did not answer in time', 'not checked', 'The check was not run: Trained AI did not answer in time.']);
  assert.deepEqual(saidLines(why.result), [WHY_SAID.replace(/^Partly/, 'Not checked')]);
  broken.explain(key);
  assert.equal(broken.at(key).why.state, 'asking', 'a failed Why line is asked again as it is shown again');
  await until(() => broken.at(key).why.state === 'failed', 'and fails again');
  // A Why line that fails before it has its fact says only that it failed.
  const thrown = new MatchInsight(reviewOf().review, { why: async () => { throw new Error('The engine refused this table'); } });
  thrown.explain(key);
  await until(() => thrown.at(key).why.state === 'failed', 'it fails');
  assert.deepEqual(thrown.at(key).why, { state: 'failed', result: null, failure: 'The engine refused this table' });
});

test('a search pressed is under way at once, planned as the most it can ask, and asks nothing until the page has drawn it; stopped meanwhile, it never asks', async () => {
  const worker = workerOfPasses(), { insight: reasoning } = insightOf(worker), key = keyOf(entry);
  const insight = new MatchInsight(reviewOf().review, reasoning);
  insight.search(key);
  const { search, most } = insight.at(key);
  assert.deepEqual([search.state, search.planned, most, worker.sent], ['searching', 64, 64, 0]);
  insight.cancel(key);
  for (let count = 0; count < 20; count++) await turn();
  assert.deepEqual([insight.at(key).search, worker.sent], [null, 0]);
  // Pressed again, it plans the tables it asks first and room for the pairs,
  // which its first progress says, and asks.
  insight.search(key);
  await until(() => worker.sent === 1, 'the first pass is with the worker');
  assert.deepEqual([insight.at(key).search.asked, insight.at(key).search.planned], [0, 36 + 28]);
  insight.leave(key);
  worker.answer();
});

test("a search that finds Trained AI answering the decision's table otherwise than the review leaves its Why line not checked", async () => {
  // South 1 #9's Why line is explained without asking; the review recorded
  // the player's weight a hundredth off what Trained AI answers.
  const plain = questions.find(question => question.id === 's1-9');
  const network = recordedNetwork({ asked: [plain] }), { insight: reasoning } = insightOf(network), held = reviewOf([plain]);
  const decision = held.review.hands[plain.record.hand].decisions[plain.record.decision];
  decision.weighted = decision.weighted.map(choice => (choice.kind === 'discard' && choice.tile === plain.played.tile
    ? { ...choice, weight: choice.weight + 0.01 } : choice));
  const insight = new MatchInsight(held.review, reasoning), key = keyOf(plain);
  insight.explain(key);
  await until(() => insight.at(key).why.state === 'done', 'the Why line is had');
  assert.deepEqual([insight.at(key).why.result.label, network.sizes], ['Why', []], 'explained, asking nothing');
  insight.search(key);
  await until(() => insight.at(key).search?.state === 'done', 'the search stops at the unedited table');
  const { why, search } = insight.at(key);
  assert.deepEqual(saidLines(search.said), ['Asked again, Trained AI answered this table differently, so no change was tried.']);
  assert.deepEqual(saidLines(why.result), ["Not checked: Your 6 circles leaves the hand 5 from waiting; Trained AI's 3 bamboo leaves it 4 from waiting. Trained AI puts 98.3% on tiles that keep the hand 4 from waiting."]);
  assert.deepEqual([why.result.verdict, why.result.check, insight.at(key).offered],
    ['unlike the review', 'Asked again, Trained AI answered this table differently, so the check was not run.', false]);
});

test('the button says about how long a search takes, from the tables it asks first to the most it asks, in seconds or in minutes, in words for a screen reader', () => {
  // A table takes 1.43 positions on average, those Trained AI hesitates over
  // asked again (FORWARDS_A_TABLE): 36 tables at desktop Chromium's 157 ms a
  // position take 8 seconds, and 64 take 14.
  const counts = { tables: 36, most: 64 };
  assert.equal(FORWARDS_A_TABLE, 1.43);
  assert.deepEqual(searchTime(counts, 157), { short: '8–14 s', said: '8 to 14 seconds' });
  assert.deepEqual(searchTime(counts, 500), { short: '26–46 s', said: '26 to 46 seconds' });
  // One figure where both round alike, a second said as one.
  assert.deepEqual(searchTime(counts, 15), { short: '1 s', said: '1 second' });
  // Minutes once the longer rounds to a minute, 60.06 seconds among them.
  assert.deepEqual(searchTime({ tables: 70, most: 84 }, 500), { short: '1 min', said: '1 minute' });
  assert.deepEqual(searchTime({ tables: 70, most: 83 }, 500), { short: '50–59 s', said: '50 to 59 seconds' });
  assert.deepEqual(searchTime({ tables: 300, most: 428 }, 500), { short: '4–5 min', said: '4 to 5 minutes' });
  // Nothing timed yet, or nothing searched.
  assert.deepEqual([searchTime(counts, null), searchTime(counts, 0), searchTime({ tables: 0, most: 0 }, 157)], [null, null, null]);
});

test("the button's time is the review's speed as it stood when the decision came on show, kept while it stays on show and the review has one", () => {
  let kept = keptTime(null, '3:4', 157);
  assert.deepEqual(kept, { at: '3:4', ms: 157 });
  kept = keptTime(kept, '3:4', 170);
  assert.deepEqual(kept, { at: '3:4', ms: 157 }, 'the review timing its later batches changes nothing');
  assert.deepEqual(keptTime(kept, '3:5', 170), { at: '3:5', ms: 170 }, 'another decision takes the speed as it stands');
  // Nothing timed as the decision came on show: the first time measured.
  kept = keptTime(null, '3:4', null);
  assert.deepEqual(kept, { at: '3:4', ms: null });
  assert.deepEqual(keptTime(kept, '3:4', 160), { at: '3:4', ms: 160 });
  // The review has no time any more: its batches run elsewhere than where the
  // kept one was measured, on WebAssembly since the graphics card was
  // declined. The kept time is let go, for the decision on show too, and the
  // first measured there is taken.
  kept = keptTime({ at: '3:4', ms: 6 }, '3:4', null);
  assert.deepEqual(kept, { at: '3:4', ms: null }, 'a time measured on a card since declined times no search');
  assert.deepEqual(keptTime(kept, '3:4', 124), { at: '3:4', ms: 124 });
});

test("the search is not offered below the margin floor, nor where the Why line finds that Trained AI does not answer the decision's table as the review recorded", async () => {
  // East 2 · 2 honba #14 is chosen by a margin of -9.2.
  const sure = questions.find(question => question.id === 'e2b-14');
  const network = recordedNetwork({ asked: [entry, sure] }), { insight: reasoning } = insightOf(network), held = reviewOf([entry, sure]);
  const insight = new MatchInsight(held.review, reasoning);
  assert.deepEqual([insight.at(keyOf(sure)).tables, insight.at(keyOf(sure)).offered], [0, false]);
  insight.explain(keyOf(sure));
  await until(() => insight.at(keyOf(sure)).why.state === 'done', 'its Why line is had all the same');
  assert.equal(insight.at(keyOf(sure)).why.result.label, 'Why');
  // East 3 #5 with a weight the review recorded off by a hundredth: the Why
  // line's probe asks the unedited table first, and Trained AI answers it
  // otherwise, so no change could be compared.
  const decision = held.review.hands[entry.record.hand].decisions[entry.record.decision];
  decision.weighted = decision.weighted.map(choice => (choice.kind === 'discard' && choice.tile === entry.played.tile
    ? { ...choice, weight: choice.weight + 0.01 } : choice));
  assert.equal(insight.at(keyOf(entry)).offered, true);
  insight.explain(keyOf(entry));
  await until(() => insight.at(keyOf(entry)).why.state === 'done', 'the Why line is had');
  assert.equal(insight.at(keyOf(entry)).why.result.verdict, 'unlike the review');
  assert.equal(insight.at(keyOf(entry)).offered, false);
});

test('a hand whose tables the review could not write says nothing of its decisions, and asks nothing', () => {
  const held = reviewOf(), sizes = [];
  // The hand reviewed, its decisions answered, and no table to ask about.
  held.review.hands[entry.record.hand].tables = null;
  const insight = new MatchInsight(held.review, insightOf({ analyzeBatch: async positions => { sizes.push(positions.length); return []; } }).insight);
  assert.equal(insight.at(keyOf(entry)), null);
  insight.explain(keyOf(entry));
  insight.search(keyOf(entry));
  assert.deepEqual([insight.at(keyOf(entry)), sizes], [null, []]);
});

/** The moves a mask opens. */
const openMoves = mask => Array.from(mask).flatMap((allowed, move) => (allowed ? [move] : []));
/** Weights over a mask's moves: `top` on `best`, the rest shared evenly. */
const spread = (mask, best, top) => Array.from(mask, (allowed, move) => (!allowed ? 0 : move === best ? top : (1 - top) / (openMoves(mask).length - 1)));
/** A table as the engine writes it, plain and renamed. */
function tableOf(position) {
  const analysis = new PhysicalAnalysis(position);
  try {
    return { planes: analysis.agent_observation_mortal(), renamed: analysis.agent_observation_mortal_renamed(), mask: Array.from(analysis.agent_mask_mortal(), Number) };
  } finally { analysis.free(); }
}
/** Weights over Mortal's moves for a table read into the engine's moves, as
 * the review reads them. */
function readOn(position, weights) {
  const analysis = new PhysicalAnalysis(position);
  try {
    return movesOf(weightsByChoice(analysis, analysis.agent_choices(), weights, action => analysis.agent_action_from_mortal(action, false)));
  } finally { analysis.free(); }
}

test('a table Trained AI hesitates over is asked again of the renamed game, in a pass of its own after the first, and read by the mean', async () => {
  // East 3 #5 unsure, at 0.6 on its first move, and South 3 #4 sure, at
  // 0.95. The renamed game of East 3 #5 puts 0.7 on its second move.
  const unsure = entry.position, sure = questions.find(question => question.id === 's3-4').position;
  const [first, second] = [unsure, sure].map(tableOf), renamedMask = swapMoves(first.mask);
  const answers = new Map([[planesKey(first.planes, first.mask), spread(first.mask, openMoves(first.mask)[0], 0.6)],
    [planesKey(second.planes, second.mask), spread(second.mask, openMoves(second.mask)[0], 0.95)],
    [planesKey(first.renamed, renamedMask), spread(renamedMask, MOVES[openMoves(first.mask)[1]], 0.7)]]);
  const sent = [];
  const analyzeBatch = async positions => {
    sent.push(positions.map(({ planes, mask }) => planesKey(planes, mask)));
    return positions.map(({ planes, mask }) => ({ weights: answers.get(planesKey(planes, mask)) }));
  };
  const [unsureAnswer, sureAnswer] = await trainedAsk({ PhysicalAnalysis, analyzeBatch })([unsure, sure]);
  assert.deepEqual(sent, [[planesKey(first.planes, first.mask), planesKey(second.planes, second.mask)], [planesKey(first.renamed, renamedMask)]]);
  const mean = average(answers.get(planesKey(first.planes, first.mask)), answers.get(planesKey(first.renamed, renamedMask)), first.mask);
  assert.equal(mean.action, openMoves(first.mask)[1], 'the mean throws the renamed game\'s tile');
  assert.deepEqual(unsureAnswer.moves, readOn(unsure, mean.weights));
  assert.deepEqual(sureAnswer.moves, readOn(sure, answers.get(planesKey(second.planes, second.mask))));
});

test('a renamed pass waits at the gate as the first did, and a question stopped before it goes sends nothing more and lets its tables go', async () => {
  const live = new Set();
  // The engine's tables, each noted until it is freed.
  function Tracked(position) {
    const analysis = new PhysicalAnalysis(position), free = analysis.free.bind(analysis);
    live.add(analysis);
    analysis.free = () => { live.delete(analysis); free(); };
    return analysis;
  }
  const table = tableOf(entry.position), renamedMask = swapMoves(table.mask);
  const answers = new Map([[planesKey(table.planes, table.mask), spread(table.mask, openMoves(table.mask)[0], 0.6)],
    [planesKey(table.renamed, renamedMask), spread(renamedMask, MOVES[openMoves(table.mask)[0]], 0.6)]]);
  const notes = new Asking(), sent = [];
  let stopNotes = null;
  // The notes begin to ask while the first pass is with the worker.
  const analyzeBatch = async positions => {
    sent.push(positions.length);
    if (sent.length === 1) stopNotes = notes.begin();
    await turn();
    return positions.map(({ planes, mask }) => ({ weights: answers.get(planesKey(planes, mask)) }));
  };
  const ask = trainedAsk({ PhysicalAnalysis: Tracked, analyzeBatch, gate: () => notes.gate() });
  const asking = ask([entry.position]);
  await until(() => stopNotes, 'the first pass is sent');
  for (let count = 0; count < 20; count++) await turn();
  assert.deepEqual([sent, live.size], [[1], 1], 'the renamed pass waits while the notes ask, the table kept for it');
  stopNotes();
  const [answer] = await asking;
  assert.deepEqual([sent, live.size], [[1, 1], 0], 'then it goes, and the table is let go');
  assert.deepEqual(answer.moves, readOn(entry.position, average(answers.get(planesKey(table.planes, table.mask)),
    answers.get(planesKey(table.renamed, renamedMask)), table.mask).weights), 'read by the mean');
  // Stopped while its renamed pass waits, a question sends nothing more.
  const stop = new AbortController();
  sent.length = 0;
  stopNotes = null;
  const stopped = ask([entry.position], stop.signal);
  await until(() => stopNotes, 'the first pass is sent');
  for (let count = 0; count < 20; count++) await turn();
  stop.abort();
  await assert.rejects(stopped, { name: 'AbortError' });
  stopNotes();
  for (let count = 0; count < 20; count++) await turn();
  assert.deepEqual([sent, live.size], [[1], 0]);
});

test("a table where Trained AI declares riichi with the player's tile counts as throwing it: with the one tile that can declare it, or with the one Trained AI picks when asked which, as in play", async () => {
  // Club seed 5's East 3 #16, the player's 3 bamboo against the 4 characters.
  // Trained AI, stood in for, declares riichi wherever it may. With the red
  // dragon a 6 bamboo only the 3 bamboo can declare it, and with it an 8
  // circles the 3 or the 6 bamboo; with a 6 bamboo an 8 circles instead, the
  // red dragon alone. The riichi's weight was counted as another move's: the
  // panel had no faster hand at all.
  let position = null;
  eachDecision(Game, clubAdvisedGame(Game, 5), decision => { if (decision.hand.name === 'East 3' && decision.index === 15) ({ position } = decision); });
  const played = { kind: 'discard', tile: '3s' }, preferred = { kind: 'discard', tile: '4m' }, CHARACTERS4 = 3, BAMBOO3 = 20, BAMBOO6 = 23;
  const swap = words => applyEdits(position, singleEdits(position, { played, preferred }).find(edit => edit.words === words));
  const [alone, either, other] = ['your red dragon had been a 6 bamboo', 'your red dragon had been an 8 circles', 'your 6 bamboo had been an 8 circles'].map(swap);
  const planesAfter = new PhysicalAnalysis(either), after = [planesAfter.agent_observation_after_reach(), planesAfter.agent_observation_after_reach_renamed()];
  planesAfter.free();
  // Which tile, asked once and once more of the renamed game, which leaves
  // bamboo as it is: 70% on the 6 bamboo, then 80% on `mean`, the pick.
  const standIn = mean => {
    const requests = [];
    return { requests, analyzeBatch: async positions => {
      requests.push(positions.length);
      return positions.map(({ planes, mask }) => {
        const moves = openMoves(mask), again = [0, 1].find(at => planesKey(planes, mask) === planesKey(after[at], mask));
        if (moves.length > 2) return { weights: spread(mask, mask[MORTAL_REACH] ? MORTAL_REACH : CHARACTERS4, 0.97) };
        assert.deepEqual([moves, again !== undefined], [[BAMBOO3, BAMBOO6], true], 'the riichi asked about as in play');
        return { weights: again ? spread(mask, mean, 0.8) : spread(mask, BAMBOO6, 0.7) };
      });
    } };
  };
  const network = standIn(BAMBOO3), answers = await trainedAsk({ PhysicalAnalysis, analyzeBatch: network.analyzeBatch })([alone, either, other]);
  assert.deepEqual(answers.map(({ moves }) => moves.find(move => move.kind === 'riichi').throws), ['3s', '3s', '7z']);
  assert.deepEqual(network.requests, [3, 1, 1], 'the three tables, then the riichi two tiles could declare, and its renamed game');
  // The search: both swaps make it throw the 3 bamboo, or only the first
  // where the riichi of the second is declared with the 6 bamboo.
  const [{ moves: weights }] = await trainedAsk({ PhysicalAnalysis, analyzeBatch: network.analyzeBatch })([position]);
  for (const [pick, line] of [[BAMBOO3, /^A faster hand \(2 of 2 tried\): if your red dragon had been an? (6 bamboo|8 circles) .*: your 3 bamboo 97\.\d%, the 4 characters 0\.\d%\.$/],
    [BAMBOO6, /^A faster hand \(1 of 2 tried\): if your red dragon had been a 6 bamboo .*: your 3 bamboo 97\.\d%, the 4 characters 0\.\d%\.$/]]) {
    const insight = reviewInsight({ PhysicalAnalysis, review_facts, analyzeBatch: standIn(pick).analyzeBatch, asking: new Asking(), notes: new Asking(), batches: new Asking() });
    const { said } = await insight.search({ position, played, preferred, weights });
    assert.match(said.items.find(item => item.startsWith('A faster hand')) ?? said.lead, line);
  }
});

/** A network whose answers follow from the planes and the moves alone, and
 * that hesitates over every table with a choice: logits drawn from a hash of
 * the planes, all within 1.5 of one another. */
function unsureOf(planes, mask) {
  let seed = 2166136261;
  for (const word of new Uint32Array(Float32Array.from(planes).buffer)) seed = Math.imul(seed ^ word, 16777619) >>> 0;
  const logits = Array.from(mask, (_, move) => (Math.imul(seed ^ Math.imul(move + 1, 2654435761), 1597334677) >>> 0) / 2 ** 32 * 1.5);
  return policyWeights(logits, mask);
}

test('the reasoning asks the decision\'s table as the review asked it, of the renamed game too, so that Trained AI answers it as the review recorded', async () => {
  // East 3 #5 reviewed by a network unsure of every table: the review asks
  // the renamed game of each decision with a choice and keeps the mean. The
  // search asks the same table, written by the engine as Mortal reads it,
  // the same way, and finds the review's weights. Asked once, it finds the
  // plain answer, which is not what the review recorded.
  const snapshot = reviewCheckGame(Game), hand = scanMatch(Game, snapshot)[entry.record.hand], step = entry.record.decision;
  const replay = MatchSession.dealt(Game, snapshot);
  let row;
  try {
    replay.advance(false);
    for (const command of snapshot.commands.slice(0, hand.end)) { replay.apply(command); replay.advance(false); }
    row = (await reviewWithStrong(replay.engine, replay.engine.review(), async (planes, mask) => unsureOf(planes, mask)))[step];
  } finally { replay.dispose(); }
  const preferred = row.weighted.find(choice => choice.kind === 'discard' && choice.tile !== row.played_tile && choice.weight > 0);
  const question = questionOf({ ...row, advised_kind: 'discard', advised_tile: preferred.tile }, handTables(Game, snapshot, hand)[step]);
  const searched = async askBoth => {
    const insight = reviewInsight({ PhysicalAnalysis, review_facts, analyzeBatch: async positions => positions.map(({ planes, mask }) => unsureOf(planes, mask)),
      asking: new Asking(), notes: new Asking(), batches: new Asking(), askBoth });
    return (await insight.search(question)).status;
  };
  assert.equal(await searched(undefined), 'searched');
  assert.equal(await searched(askOnce), 'unlike the review');
});
