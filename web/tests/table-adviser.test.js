import test from 'node:test';
import assert from 'node:assert/strict';
import { loadModule } from './fixtures/load-module.js';

/** TableAdviser as written, with the engine and the agent stood in for: each
 * question's engine is recorded with whether it was freed, and each answer
 * waits until the test settles it. */
function adviser() {
  const engines = [], asked = [];
  const { TableAdviser } = loadModule('table-adviser.js', {
    AbortController,
    PhysicalAnalysis: 'the engine class',
    analysisOf(Analysis, position) {
      assert.equal(Analysis, 'the engine class');
      if (position.broken) throw new Error('The table is not legal');
      const engine = { position, freed: 0, free() { this.freed += 1; } };
      engines.push(engine);
      return engine;
    },
    evaluateAgent(engine, agent, signal) {
      return new Promise((resolve, reject) => {
        asked.push({ engine, agent, signal, resolve, reject });
        // The real agent gives up on an abort, as a fetch does.
        signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
      });
    },
  }, ['TableAdviser']);
  return { advice: new TableAdviser(), engines, asked };
}

/** What a caller is told, in order. */
function caller(current = () => true) {
  const said = [];
  return { said, current, onanswer: result => said.push(['answer', result]),
    onfailure: message => said.push(['failure', message]), ondone: () => said.push(['done']) };
}

test('an answer is reported once, then the request is done and its engine freed', async () => {
  const { advice, engines, asked } = adviser(), you = caller();
  const asking = advice.ask({ seat: 0 }, 'club', you);
  assert.equal(asked[0].agent, 'club');
  assert.deepEqual(you.said, [], 'nothing is said before the answer');
  asked[0].resolve('discard 1m');
  await asking;
  assert.deepEqual(you.said, [['answer', 'discard 1m'], ['done']]);
  assert.equal(engines[0].freed, 1);
});

test('a question taken over by a newer one says nothing, not even that it is done, and the newer one is answered', async () => {
  const { advice, engines, asked } = adviser(), first = caller(), second = caller();
  const one = advice.ask({ seat: 0 }, 'club', first);
  const two = advice.ask({ seat: 1 }, 'full', second);
  assert.equal(asked[0].signal.aborted, true, 'the older question is aborted');
  await one;
  assert.deepEqual(first.said, [], 'its abort is silent, and it never clears the newer one\'s busy state');
  assert.equal(engines[0].freed, 1);
  asked[1].resolve('riichi');
  await two;
  assert.deepEqual(second.said, [['answer', 'riichi'], ['done']]);
  assert.equal(engines[1].freed, 1);
});

test('an older answer that comes back after a newer question began is dropped', async () => {
  // The older agent does not heed its abort and answers all the same.
  const { advice, engines, asked } = adviser(), first = caller(), second = caller();
  const one = advice.ask({ seat: 0 }, 'club', first);
  const two = advice.ask({ seat: 0 }, 'club', second);
  asked[0].resolve('stale');
  await one;
  assert.deepEqual(first.said, []);
  asked[1].reject(new Error('This seat has no decision to make yet'));
  await two;
  assert.deepEqual(second.said, [['failure', 'This seat has no decision to make yet'], ['done']]);
  assert.deepEqual(engines.map(engine => engine.freed), [1, 1]);
});

test('an answer for a table or an agent the caller has moved on from is dropped, and the request still ends', async () => {
  const { advice, engines, asked } = adviser();
  let same = true;
  const you = caller(() => same);
  const asking = advice.ask({ seat: 0 }, 'club', you);
  same = false;
  asked[0].resolve('discard 9p');
  await asking;
  assert.deepEqual(you.said, [['done']]);
  assert.equal(engines[0].freed, 1);
});

test('a cancelled question says nothing, whether its agent gives up or fails', async () => {
  for (const ending of ['abort', 'error']) {
    const { advice, engines, asked } = adviser(), you = caller();
    const asking = advice.ask({ seat: 0 }, 'full', you);
    if (ending === 'error') asked[0].reject(new Error('The network could not be loaded'));
    advice.cancel();
    await asking;
    assert.deepEqual(you.said, [], ending);
    assert.equal(asked[0].signal.aborted, true);
    assert.equal(engines[0].freed, 1, ending);
  }
});

test('an error is reported once, with its message, and the request then ends', async () => {
  const { advice, engines, asked } = adviser(), you = caller();
  const asking = advice.ask({ seat: 0 }, 'beginner', you);
  asked[0].reject(new Error('The agent did not return a legal choice'));
  await asking;
  assert.deepEqual(you.said, [['failure', 'The agent did not return a legal choice'], ['done']]);
  assert.equal(engines[0].freed, 1);
  // A thrown value that is not an Error is said as it is.
  const other = caller(), again = advice.ask({ seat: 0 }, 'club', other);
  asked[1].reject('refused');
  await again;
  assert.deepEqual(other.said, [['failure', 'refused'], ['done']]);
});

test('a table the engine refuses is a failure like any other, said before ask returns, with no engine to free', async () => {
  const { advice, engines, asked } = adviser(), you = caller();
  const asking = advice.ask({ broken: true }, 'club', you);
  assert.deepEqual(you.said, [['failure', 'The table is not legal'], ['done']]);
  await asking;
  assert.equal(engines.length, 0);
  assert.equal(asked.length, 0, 'the agent is not asked');
});
