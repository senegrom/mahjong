/** The game review's reasoning about a discard (review-insight.js), asked of
 * Trained AI through the page's one policy worker.
 *
 * Every table is written by the engine as Mortal reads it (PhysicalAnalysis):
 * a table the rules refuse is answered as refused and never sent. The rest go
 * to the worker through analyzeBatch, and each answer is read back into the
 * engine's moves as the review reads its own (weightsByChoice), so that the
 * unedited table's answer can be set beside the review's weights move for
 * move. The reasoning explains the network's own weights, which are Trained
 * AI's move only where none of the last hand's rules decides the table: an
 * answer whose best move is a riichi or a win a rule would overrule there
 * (ruleDecides) is answered as refused, and marked `ruled`.
 *
 * The worker answers its requests one at a time, in turn, and runs one it has
 * begun to its end, whatever is cancelled; a request's deadline runs from when
 * the worker begins it (policy.js): 20 seconds for a question of the hand's
 * notes or a Trained opponent's move, more for a batch. One sent while
 * another runs waits for it, and the player waits with it. The review of the
 * game so far and the hand's notes ask it too, and the next deal's opponents
 * once the player goes on, so the reasoning keeps its passes out of the
 * worker's queue:
 *  - A pass waits its turn in the page. It is sent only while no batch is
 *    with the worker, the review's or another pass, whichever question sent
 *    it (`batches`, countedBatches), and while the notes do not ask
 *    (`notes`); a question stopped while it waits sends nothing more.
 *  - So a pass goes to a worker with nothing to do, which begins it at once
 *    and would run it to its end whatever is cancelled: it is sent without
 *    the question's signal. It holds as many tables as take about as long as
 *    the review's own batch at this device's speed (batchFor), a table
 *    counted as the positions it takes on average (FORWARDS_A_TABLE): those
 *    Trained AI hesitates over are asked again, renamed, in a pass of their
 *    own, sent at the gate as the first was (suits.js), and those where it
 *    declares a riichi that several tiles could are asked which it throws,
 *    the same way (trainedAsk). Each of them takes
 *    about seven seconds at most once the review has measured a device that
 *    takes up to seven seconds a position, and whatever is sent while one
 *    runs, the notes' first question or the next deal's first move, waits
 *    behind that one pass at most.
 *  - It holds a spell of asking of its own (`asking`), and the review of the
 *    rest of the game, given the gate of both spells (`anyGate`), waits at it
 *    as it waits for the notes. A question stopped while one of its passes is
 *    still with the worker keeps the spell until the worker has answered that
 *    pass, so the review never sends a batch to wait behind a pass nobody
 *    wants.
 * The page sends the review's batches through countedBatches too, whose
 * spell a stopped batch keeps until the worker has answered it, and stops the
 * questions (their `signal`) wherever it stops the review for the next deal:
 * at the next hand, whose Trained opponents ask the same worker, and on
 * leaving Play. What the review shows of a match's decisions is kept by
 * MatchInsight, which asks for the decision on show alone.
 */
import { MORTAL_REACH, weightsByChoice } from './action-weights.js';
import { BATCH, batchFor } from './game-review.js';
import { PASS, explainWhy, movesOf, notChecked, tablesAtMost, tablesFirstAsked, whatWouldChangeItsMind } from './review-insight.js';
import { averagedAnswers } from './suits.js';
import { bestOpen, ruleDecides } from './trained-move.js';

const stopped = () => new DOMException('Asking stopped', 'AbortError');

/** How many positions the reasoning asks a table, on average: one, and a
 * second, of the renamed game, for a table Trained AI hesitates over
 * (suits.js), as it did at 102 of the 237 tables of the recorded searches
 * (network 1110, tests/fixtures/review-insight-answers.json). The few asked
 * besides which tile a riichi throws are not counted. Its passes
 * are sized by it, and a search's time said (searchTime). */
export const FORWARDS_A_TABLE = 1.43;

/** Why a table is not judged where one of the last hand's rules decides it. */
export const RULE_DECIDES = 'A last-hand rule decides this table';

/** A table as the worker is asked it: Mortal's planes and mask, the renamed
 * game's planes, read only once they are wanted (suits.js), and how to read
 * an answer, `read(weights)`: into the engine's moves, as the review reads
 * its own (weightsByChoice), `{ moves }`, or, where one of the last hand's
 * rules would overrule the answer's best move, refused and marked `ruled`.
 * Mortal has one kan, which the engine gives to the first kan open, so a
 * second kan open at once is not weighed on either side. `afterReach()` is
 * the table a riichi would leave, as trained-move.js asks which tile it
 * throws, with `tile(weights)`, the tile an answer to that picks. The
 * engine's table is kept for these, the renamed planes and the rules' codes
 * until `free()`. Or why the rules of the game refused the table. */
function written(PhysicalAnalysis, position) {
  let analysis;
  try {
    analysis = new PhysicalAnalysis(position);
    const planes = analysis.agent_observation_mortal(), mask = analysis.agent_mask_mortal(), choices = analysis.agent_choices();
    // What the reading needs of the engine's moves, copied; the rules' codes
    // it asks of the analysis itself, which is held until free().
    const actions = new Map(choices.map(choice => [choice.index, analysis.mortal_action_of(choice.index)]));
    const owners = Array.from(mask, (open, action) => (open && action !== MORTAL_REACH ? analysis.agent_action_from_mortal(action, false) : -1));
    const engine = { mortal_action_of: index => actions.get(index) ?? -1 };
    let held = analysis;
    analysis = null;
    const read = weights => (ruleDecides(bestOpen(weights, mask), held) ? { refused: RULE_DECIDES, ruled: true }
      : { moves: movesOf(weightsByChoice(engine, choices, weights, action => owners[action])) });
    const afterReach = () => {
      const planes = held.agent_observation_after_reach(), open = held.agent_mask_after_reach();
      return { planes, mask: open, renamed: () => held.agent_observation_after_reach_renamed(), tile: weights => {
        const index = held.agent_action_from_mortal(bestOpen(weights, open), true);
        return choices.find(choice => choice.index === index)?.tile ?? null;
      } };
    };
    return { planes, mask, read, afterReach, renamed: () => held.agent_observation_mortal_renamed(), free: () => { held?.free(); held = null; } };
  } catch (error) {
    return { refused: String(error?.message ?? error) };
  } finally { analysis?.free(); }
}

/** Waits for `promise`, given up at once when `signal` stops the asking. */
function unlessStopped(promise, signal) {
  return new Promise((resolve, reject) => {
    const stop = () => reject(stopped());
    signal?.addEventListener('abort', stop, { once: true });
    promise.then(resolve, reject).finally(() => signal?.removeEventListener('abort', stop));
    if (signal?.aborted) stop();
  });
}

/** `analyzeBatch` with each batch it sends counted as a spell of `batches`
 * (Asking) until the worker has answered it or it has failed: what the page
 * sends the review's batches through, and the reasoning its passes, so that a
 * pass is sent only while no batch is with the worker. A batch is sent
 * without its signal: the worker runs one it has begun to its end whatever is
 * cancelled, and only its answer says that it is free, so a batch stopped by
 * its signal is let go at once and its spell kept until then. A review
 * stopped with its Stop button, the questions going on, then holds them back
 * as a running review would. One stopped before it is sent is not sent. The
 * batches it carries go to a worker with nothing to do, as the review's and
 * the passes wait at their gates, so none waits in its queue for a cancel to
 * drop. Only one the graphics card gives back is asked again, in passes, and
 * no further pass is begun once nobody waits (`dropped`, gpu-batches.js). */
export function countedBatches(analyzeBatch, batches) {
  return (positions, signal, dropped = () => Boolean(signal?.aborted)) => {
    if (signal?.aborted) return Promise.reject(stopped());
    const end = batches.begin();
    let answer;
    try { answer = Promise.resolve(analyzeBatch(positions, undefined, dropped)); } catch (error) { answer = Promise.reject(error); }
    answer.then(end, end);
    return signal ? unlessStopped(answer, signal) : answer;
  };
}

/** The riichi an answer declares without saying which tile it throws, where
 * more than one could (movesOf); null for any other answer. */
const unnamedRiichi = ({ moves }) => moves?.find(move => move.kind === 'riichi' && !move.throws && moves.every(other => other.weight <= move.weight)) ?? null;

/** Trained AI's answers to typed-in tables, `ask(positions, signal)` as
 * review-insight.js asks: the tables in passes of at most `size`, each sent
 * once `gate()` is open, the tables of a pass Trained AI hesitates over then
 * asked again, renamed, in a pass of their own, sent the same way
 * (`askBoth`, averagedAnswers), and every answer read into moves. Where that
 * is a riichi more than one tile could declare, Trained AI is asked which it
 * throws, as in play, in a pass more, or two where it hesitates. The gate is
 * asked again each time it opens, and a pass is sent in the same turn as the
 * gate is found open, before anything else can look, so that of two
 * questions waiting at one gate only one goes. A pass is sent without the
 * signal, the worker running it to its end anyway, and `sent(pass)` hears
 * each one as it goes; the asker is let go at once when the signal stops it.
 * Each table's engine is kept until its pass is answered, renamed or not.
 * The tests replay the prototype's plain run asking once (`askBoth`): its
 * answers keep only the moves its panels read, and their mean would give
 * those moves the weight the record does not keep. */
export function trainedAsk({ PhysicalAnalysis, analyzeBatch, gate = () => null, size = PASS, sent = () => {}, askBoth = averagedAnswers }) {
  return async (positions, signal) => {
    const request = async tables => {
      for (let shut = gate(); shut; shut = gate()) await unlessStopped(shut, signal);
      if (signal?.aborted) throw stopped();
      const pass = Promise.resolve(analyzeBatch(tables.map(({ planes, mask }) => ({ planes, mask })), undefined, () => Boolean(signal?.aborted)));
      sent(pass);
      const replies = await unlessStopped(pass, signal);
      if (signal?.aborted) throw stopped();
      if (!Array.isArray(replies) || replies.length !== tables.length) throw new Error('The trained network returned the wrong number of answers');
      return replies;
    };
    const answers = [];
    for (let start = 0; start < positions.length; start += size) {
      const tables = positions.slice(start, start + size).map(position => written(PhysicalAnalysis, position));
      try {
        const asked = tables.filter(table => !table.refused);
        const replies = asked.length ? await askBoth(request, asked, signal) : [];
        const read = asked.map((table, row) => table.read(replies[row].weights));
        const which = read.flatMap((answer, row) => (unnamedRiichi(answer) ? [{ riichi: unnamedRiichi(answer), after: asked[row].afterReach() }] : []));
        const tiles = which.length ? await askBoth(request, which.map(({ after }) => after), signal) : [];
        which.forEach(({ riichi, after }, row) => { riichi.throws = after.tile(tiles[row].weights); });
        for (const table of tables) answers.push(table.refused ? { refused: table.refused } : read.shift());
      } finally {
        for (const table of tables) table.free?.();
      }
    }
    return answers;
  };
}

/** The gate of several spells of asking: shut while any of them is under
 * way, the first one's answered first. */
export const anyGate = (...askings) => () => askings.map(asking => asking.gate()).find(Boolean) ?? null;

/** What a reviewed decision asks: its table, as the review wrote it with the
 * hand's decisions (MatchReview, `hand.tables`), the player's move and
 * Trained AI's choice, and the review's own weights. */
export function questionOf(decision, position) {
  return { position, played: { kind: decision.played_kind, tile: decision.played_tile ?? null },
    preferred: { kind: decision.advised_kind, tile: decision.advised_tile ?? null }, weights: movesOf(decision.weighted) };
}

/** The review's reasoning about a decision's question (`questionOf`), asked
 * of the page's worker: `why(question)` for the Why line and
 * `search(question)` for what would change Trained AI's mind, each stopped by
 * its `signal`. Whatever they ask, they ask inside a spell of `asking`, begun
 * at their first question and ended once they are over and the worker has
 * answered every pass they sent; and each pass waits until neither `notes`
 * nor `batches`, the spells of every batch with the worker (countedBatches),
 * is under way. The three must be spells apart: a search waiting for its own
 * spell to end would never ask. `positionMs()` is the review's time a
 * position, read as each begins, which sizes its passes as the review's
 * batches (batchFor), a table counted as FORWARDS_A_TABLE positions, and
 * `batchMost()` the most positions a pass may ask, as the review's are
 * (batchMostFor): more once batches run on the graphics card.
 * `askBoth` is trainedAsk's. */
export function reviewInsight({ PhysicalAnalysis, review_facts, analyzeBatch, asking, notes, batches, positionMs = () => null, askBoth,
  batchMost = () => BATCH }) {
  if (asking === notes) throw new Error('A search needs a spell of asking apart from the notes\'');
  if (!batches || batches === asking || batches === notes) throw new Error('The worker\'s batches need spells of their own (countedBatches)');
  const send = countedBatches(analyzeBatch, batches), gate = anyGate(notes, batches);
  const spelled = async work => {
    let end = null, out = 0, over = false;
    const close = () => { if (over && !out) end?.(); };
    const settled = () => { out--; close(); };
    const size = batchFor(positionMs() * FORWARDS_A_TABLE, { most: batchMost() });
    const ask = trainedAsk({ PhysicalAnalysis, analyzeBatch: send, gate, size, sent: pass => { out++; pass.then(settled, settled); }, askBoth });
    try {
      return await work((positions, signal) => { end ??= asking.begin(); return ask(positions, signal); }, size);
    } finally {
      over = true;
      close();
    }
  };
  return {
    why: (question, { signal } = {}) => spelled(spellAsk => explainWhy({ ...question, facts: review_facts, ask: spellAsk, signal })),
    search: (question, { signal, onProgress } = {}) => spelled((spellAsk, size) => whatWouldChangeItsMind({ ...question, facts: review_facts,
      ask: spellAsk, signal, onProgress, size })),
  };
}

/** About how long a search takes on this device, as the button says it: the
 * tables it asks first and at most (`tables` and `most`, MatchInsight.at),
 * each FORWARDS_A_TABLE positions at the review's own time a position, in a
 * few characters ("9–14 s") and in words for a screen reader ("9 to 14
 * seconds"). In seconds, or in minutes once the longer rounds to a minute;
 * one figure where the two round alike. None where the review has timed
 * nothing yet, or nothing is searched. */
export function searchTime({ tables, most }, positionMs) {
  if (!(positionMs > 0) || !tables) return null;
  const tableMs = positionMs * FORWARDS_A_TABLE;
  const minutes = Math.round(most * tableMs / 1000) >= 60, unit = minutes ? 60000 : 1000;
  const low = Math.max(1, Math.round(tables * tableMs / unit)), high = Math.max(low, Math.round(most * tableMs / unit));
  const [short, word] = minutes ? ['min', 'minute'] : ['s', 'second'];
  if (low === high) return { short: `${low} ${short}`, said: `${low} ${word}${low === 1 ? '' : 's'}` };
  return { short: `${low}–${high} ${short}`, said: `${low} to ${high} ${word}s` };
}

/** The review's time a position that the button times the search of the
 * decision on show by (`at`, its key), `{ at, ms }`: as it stood when the
 * decision came on show, or as first measured after, and kept while the
 * decision stays on show, whatever the review measures meanwhile. Otherwise
 * the button's words, and the name a screen reader says again as it changes,
 * would follow every batch the review times. It is let go once the review
 * has none: its batches then run elsewhere than where the time was measured
 * (MatchReview.positionMs), a graphics card declined or come up meanwhile,
 * and a search timed by it would be promised a hundred times too fast or too
 * slow. `kept` is what was kept before. */
export function keptTime(kept, at, positionMs) {
  return kept?.at === at && kept.ms != null && positionMs != null ? kept : { at, ms: positionMs > 0 ? positionMs : null };
}

/** Waits until the page has drawn what was changed before it: a frame, then a
 * turn of the event loop, which comes once the frame is drawn. A search
 * pressed shows its progress and Cancel so, before the engine plans it, work
 * that holds the page for a moment, longer on a phone. Where nothing is drawn,
 * a page in the background or the tests, a turn alone. */
function afterDrawing() {
  return new Promise(resolve => {
    if (typeof requestAnimationFrame !== 'function' || globalThis.document?.hidden) setTimeout(resolve, 0);
    else requestAnimationFrame(() => setTimeout(resolve, 0));
  });
}

/** Whether version 1 of the reasoning speaks of a reviewed decision: one
 * where the player threw a tile and Trained AI chose to throw another. A
 * call, a riichi declared or not, a win, an only move and a decision Trained
 * AI agreed with have no Why line and no search; nor has a decision not yet
 * reviewed (null), nor one where a last-hand rule made Trained AI's move,
 * whose weights did not choose it (`ruled`). */
export function reasonedAbout(decision) {
  return Boolean(decision) && !decision.forced && !decision.ruled && decision.played_kind === 'discard' && decision.advised_kind === 'discard'
    && (decision.played_tile ?? null) !== (decision.advised_tile ?? null);
}

const failureOf = error => error?.message ?? String(error);

/** The reasoning about one match's reviewed decisions, `reasoning` being
 * reviewInsight's, kept for the match as its review (MatchReview) is, and
 * asked a decision at a time, by its key ("hand:step"), as the review shows
 * it. The page keeps one for the match beside the review (App).
 *
 * A hand's tables are the review's, written as the hand was reviewed, where
 * its replay stood at the hand's end (`hand.tables`): nothing is replayed
 * here. A decision's Why line is
 * worked out as the decision is shown (`explain`), and what would change
 * Trained AI's mind only on the player's word (`search`); each is kept once
 * it is had, so a decision shown again asks nothing again. Only the decision
 * on show asks: a step away stops whatever was under way there (`leave`),
 * Cancel stops a search (`cancel`), and `stop()` stops everything, at the
 * next deal, whose Trained opponents ask the same worker, and on leaving
 * Play. Whatever is stopped is forgotten, to be asked afresh if the decision
 * is shown again, so a result is only ever one asked for its own decision. A
 * question that failed is said as failed, a Why line with its fact where it
 * has one, and asked again on the next explain or search. `onChange` hears
 * every change. */
export class MatchInsight {
  constructor(review, reasoning, { onChange = () => {} } = {}) {
    this.review = review;
    this.reasoning = reasoning;
    this.onChange = onChange;
    // How many tables each decision's search asks first and at most; and
    // each decision's Why line and search, under way or had, by its key.
    this.counts = new Map();
    this.whys = new Map();
    this.searches = new Map();
  }

  notify() { this.onChange(this); }

  /** A reviewed decision's question (questionOf), or null where version 1
   * says nothing of it (reasonedAbout) or the review could not write its
   * hand's tables, which then says nothing of any of its decisions. */
  question(key) {
    const [index, step] = key.split(':').map(Number), hand = this.review.hands[index], decision = hand?.decisions?.[step];
    if (!reasonedAbout(decision)) return null;
    const position = hand.tables?.[step];
    return position ? questionOf(decision, position) : null;
  }

  /** How many tables a decision's search asks first and at most,
   * `{ tables, most }` (tablesFirstAsked, tablesAtMost), counted once. The
   * page reads this as it draws the review, which a throw would take down
   * with it: a table whose changes cannot be counted is one the search is
   * not offered at. */
  counted(key, question) {
    if (!this.counts.has(key)) {
      let count = { tables: 0, most: 0 };
      try { count = { tables: tablesFirstAsked(question), most: tablesAtMost(question) }; } catch { /* Not offered. */ }
      this.counts.set(key, count);
    }
    return this.counts.get(key);
  }

  /** What there is to show at a decision, or null where nothing is said of
   * it (question): its Why line, `{ state, result, failure }`, under way
   * ('asking'), had ('done', with explainWhy's answer) or failed, with its
   * `failure` and, where its fact was had before Trained AI could not be
   * asked, explainWhy's answer too; its search, under way ('searching', with
   * how many tables are asked of how many planned), had ('done', with
   * whatWouldChangeItsMind's `status` and `said`) or failed (with its
   * `failure`); how many tables the search asks first and at most (`tables`
   * and `most`, counted), none below the margin floor; and whether the search
   * is `offered`, as it is wherever it asks something, unless the Why line
   * has found that Trained AI does not answer the decision's table as the
   * review recorded, where no change could be compared. */
  at(key) {
    const question = this.question(key);
    if (!question) return null;
    const why = this.whys.get(key) ?? null, search = this.searches.get(key) ?? null, { tables, most } = this.counted(key, question);
    return {
      why: why && { state: why.state, result: why.result ?? null, failure: why.failure ?? null },
      search: search && { state: search.state, asked: search.asked, planned: search.planned, status: search.status, said: search.said, failure: search.failure },
      tables, most, offered: tables > 0 && why?.result?.verdict !== 'unlike the review',
    };
  }

  /** Works out a decision's Why line, unless it is had or under way. A line
   * whose check could not ask Trained AI is had with its fact, and failed,
   * so that it asks again when the decision is next shown. */
  explain(key) {
    if (['asking', 'done'].includes(this.whys.get(key)?.state)) return;
    const question = this.question(key);
    if (!question) return;
    const entry = { state: 'asking', stop: new AbortController() };
    this.whys.set(key, entry);
    this.reasoning.why(question, { signal: entry.stop.signal }).then(result => {
      if (this.whys.get(key) !== entry) return;
      this.whys.set(key, result?.failure ? { state: 'failed', result, failure: result.failure } : { state: 'done', result });
      this.notify();
    }, error => {
      if (this.whys.get(key) !== entry) return;
      if (error?.name === 'AbortError') this.whys.delete(key);
      else this.whys.set(key, { state: 'failed', failure: failureOf(error) });
      this.notify();
    });
    this.notify();
  }

  /** Searches for what would change Trained AI's mind at a decision, unless
   * a search is under way there. One had already is asked afresh only by a
   * page that asks again; the panel offers it no button. It is under way at
   * once, planned as the most it can ask, and begins once the page has drawn
   * it (afterDrawing): planning it holds the page for a moment, which would
   * otherwise come before anything showed that the button was pressed. Where
   * it finds that Trained AI does not answer the decision's table as the
   * review recorded, the decision's Why line, which may have asked nothing,
   * is not checked either (notChecked). */
  search(key) {
    if (this.searches.get(key)?.state === 'searching') return;
    const question = this.question(key);
    if (!question) return;
    const entry = { state: 'searching', asked: 0, planned: this.counted(key, question).most, stop: new AbortController() };
    this.searches.set(key, entry);
    const onProgress = ({ asked, planned }) => {
      if (this.searches.get(key) !== entry) return;
      Object.assign(entry, { asked, planned });
      this.notify();
    };
    // A search stopped before the page drew it never begins.
    const begin = () => (entry.stop.signal.aborted ? null : this.reasoning.search(question, { signal: entry.stop.signal, onProgress }));
    afterDrawing().then(begin).then(found => {
      if (this.searches.get(key) !== entry) return;
      this.searches.set(key, { state: 'done', status: found.status, said: found.said });
      const why = this.whys.get(key);
      if (found.status === 'unlike the review' && why?.result) this.whys.set(key, { state: 'done', result: notChecked(why.result) });
      this.notify();
    }, error => {
      if (this.searches.get(key) !== entry) return;
      if (error?.name === 'AbortError') this.searches.delete(key);
      else this.searches.set(key, { state: 'failed', failure: failureOf(error) });
      this.notify();
    });
    this.notify();
  }

  /** Stops the search under way at a decision, as Cancel does: it is
   * forgotten, and the review goes on once the worker has answered any pass
   * it sent (reviewInsight). */
  cancel(key) {
    const entry = this.searches.get(key);
    if (entry?.state !== 'searching') return;
    this.searches.delete(key);
    entry.stop.abort();
    this.notify();
  }

  /** Stops whatever is under way at a decision no longer on show: its search
   * and its Why line, both forgotten. What was had there is kept. */
  leave(key) {
    const why = this.whys.get(key);
    if (why?.state === 'asking') {
      this.whys.delete(key);
      why.stop.abort();
      this.notify();
    }
    this.cancel(key);
  }

  /** Stops whatever is under way at every decision. */
  stop() {
    for (const key of new Set([...this.whys.keys(), ...this.searches.keys()])) this.leave(key);
  }
}
