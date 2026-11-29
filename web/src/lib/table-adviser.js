import { PhysicalAnalysis } from '../wasm/riichi.js';
import { evaluateAgent } from './agents.js';
import { analysisOf } from './physical-position.js';

/**
 * Asks an agent about a table typed in by hand, as Guided play and Physical
 * play both do, one request at a time. A new question takes over from the one
 * under way, which is aborted and whose answer and failure are then dropped,
 * as are a cancelled question's. An answer is dropped too when it comes back
 * after the caller has moved on (`current`: another table, another agent, the
 * component gone); a failure is not judged by `current`, since both callers
 * cancel the question as they move on. Nothing is said after a newer request
 * began. The engine built for a question is freed however it ends,
 * and only the request still under way reports that it is done: one taken
 * over says nothing, so it never clears the busy state of the one after it.
 *
 * The caller keeps its own state and its own reasons not to ask: it marks
 * itself busy before asking, takes the answer in `onanswer(result)`, the
 * failure's words in `onfailure(message)`, and clears its busy state in
 * `ondone()`. A failure building the engine is a failure like any other, and
 * may be reported before ask returns.
 */
export class TableAdviser {
  #request = null;

  /** Drops the question under way, if any: its answer and failure are not
   * reported, and nor is its end. */
  cancel() {
    this.#request?.abort();
    this.#request = null;
  }

  /** Asks `agent` about `position`, a table as physical-position.js keeps it,
   * which the caller must not change meanwhile: pass a copy. */
  async ask(position, agent, { current = () => true, onanswer, onfailure, ondone }) {
    this.#request?.abort();
    const owner = new AbortController();
    this.#request = owner;
    const live = () => this.#request === owner && !owner.signal.aborted;
    let engine;
    try {
      engine = analysisOf(PhysicalAnalysis, position);
      const result = await evaluateAgent(engine, agent, owner.signal);
      if (live() && current()) onanswer(result);
    } catch (error) {
      if (live()) onfailure(error.message ?? String(error));
    } finally {
      engine?.free();
      if (this.#request === owner) {
        this.#request = null;
        ondone();
      }
    }
  }
}
