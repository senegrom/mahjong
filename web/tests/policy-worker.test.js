import test from 'node:test';
import assert from 'node:assert/strict';
import { setImmediate } from 'node:timers/promises';
import { policyWeights } from '../src/lib/policy-weights.js';
import { MemoryBudget, MEMORY_LIMITS_MIB, isMemoryError } from '../src/lib/memory-budget.js';
import { loadModule } from './fixtures/load-module.js';

const MODEL = 'model-full.onnx';
// A listed network that is packed: its worker widens it before the runtime.
const PACKED = 'packed-network';
const deferred = () => {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
};

function harness({ takesMask = false, loadGate, runGate, invalidOutput = false, runError = false, memoryFailure = null, policy = null, waits = false,
  controlsError = null, createError = null, networkError = null } = {}) {
  const loads = [], releases = [], runs = [], tensors = [], messages = [], scopes = [], widened = [];
  let live = 0, active = 0;
  const memoryBudget = new MemoryBudget();
  class Tensor {
    constructor(_type, data, dims) { this.data = data; this.dims = dims; this.disposed = false; tensors.push(this); }
    dispose() { assert.equal(this.disposed, false); this.disposed = true; }
  }
  const ort = {
    env: { wasm: {} }, Tensor,
    InferenceSession: { create: async url => {
      if (createError) throw createError;
      loads.push(url);
      const inputNames = takesMask ? ['planes', 'legal'] : ['planes'];
      assert.ok(live++ < 1, 'only the one network the page carries may be resident');
      await loadGate?.promise;
      return {
        inputNames,
        run: async given => {
          assert.equal(active++, 0, 'inferences must not overlap');
          assert.deepEqual(Object.keys(given), inputNames, 'the graph is given what it asks for');
          runs.push(url);
          await runGate?.promise;
          active--;
          if (runError) { memoryBudget.failure = memoryFailure; throw new RangeError('Out of memory'); }
          return {
            policy: new Tensor('float32', policy ? policy(given) : invalidOutput ? [NaN, 2] : [1, 3]),
            value: new Tensor('float32', [0.25]),
            hands: new Tensor('float32', new Float32Array(102)),
          };
        },
        release: async () => { assert.equal(active, 0); releases.push(url); live--; },
      };
    } },
  };
  const self = { postMessage: message => messages.push(message) };
  loadModule('policy.worker.js', { ort, policyWeights, self, URL, MEMORY_LIMITS_MIB, isMemoryError,
    // The network arrives as bytes from its bucket; the address stands in for
    // them here, so what loaded is still recognisable. With `waits`, another
    // window is at the same network first, and the transfer says that it waits.
    networkBytes: async ({ url, scope, onWaiting }) => { scopes.push(scope); if (waits) onWaiting(); if (networkError) throw networkError; return url; },
    networkAt: url => (url === PACKED ? { packing: 'half', bytes: 117 } : null),
    unpackNetwork: (bytes, whole) => { widened.push([bytes, whole]); return `${bytes} widened`; },
    loadMemoryControls: async url => {
      assert.equal(url, 'https://test.invalid/ort/0123abcd/memory-budget.mjs');
      if (controlsError) throw controlsError;
      return { memoryBudget };
    },
  }, [], { 'import(/* @vite-ignore */ controls)': 'loadMemoryControls(controls)' });
  const send = (id, url = MODEL, extra = {}, event = {}) => self.onmessage({ ...event, data: {
    id, url, runtimeBase: 'https://test.invalid/ort/0123abcd/', scope: 'https://test.invalid/',
    planes: new Float32Array(34), mask: [1, 1], details: true, ...extra,
  } });
  return { send, cancel: id => self.onmessage({ data: { cancel: id } }), loads, releases, runs, tensors, messages, scopes, widened };
}

test('queued decisions load the network once, run one at a time and answer in order', async () => {
  const loadGate = deferred(), runGate = deferred();
  const h = harness({ loadGate, runGate });
  const completed = h.send(1);
  h.send(2); h.send(3); h.send(4);
  await setImmediate();
  assert.deepEqual(h.loads, [MODEL]);
  assert.deepEqual(h.scopes, ['https://test.invalid/'], "the network is read from the page's cache, not the runtime folder's");
  loadGate.resolve();
  await setImmediate();
  assert.deepEqual(h.runs, [MODEL]);
  runGate.resolve();
  await completed;
  // The network stays loaded, so the later turns are not another load.
  assert.deepEqual(h.loads, [MODEL]);
  assert.deepEqual(h.releases, []);
  assert.deepEqual(h.runs, [MODEL, MODEL, MODEL, MODEL]);
  assert.deepEqual(h.messages.filter(message => message.analysis).map(({ id, action }) => [id, action]), [[1, 1], [2, 1], [3, 1], [4, 1]]);
  assert.ok(h.tensors.every(tensor => tensor.disposed), 'all input and output tensors must be disposed');
});

test('asked only to load the network, before anybody has a question, the worker runs nothing and is ready for the first', async () => {
  const h = harness();
  await h.send(1, MODEL, { warm: true, planes: undefined, mask: undefined });
  assert.deepEqual([h.loads, h.runs, h.tensors], [[MODEL], [], []]);
  assert.deepEqual(h.messages.map(message => ({ ...message })), [{ id: 1, progress: 'loading the network' }, { id: 1, progress: 'starting the network' },
    { id: 1, progress: 'network ready', ready: true }, { id: 1, warm: true }]);
  await h.send(2);
  assert.deepEqual([h.loads, h.runs], [[MODEL], [MODEL]], 'loaded once');
  assert.equal(h.messages.at(-1).action, 1);
});

test('a packed network is widened in the worker, whether fetched or handed by the page, and a plain one is not', async () => {
  const h = harness();
  await h.send(1);
  await h.send(2, PACKED);
  assert.deepEqual(h.widened, [[PACKED, 117]], 'the packed bytes, widened to the whole file the identity names');
  assert.deepEqual(h.loads, [MODEL, `${PACKED} widened`], 'the runtime is given the whole file');
  // Bytes the page verified but could not store are widened the same way.
  const handed = harness();
  await handed.send(1, PACKED, { network: 'handed bytes' });
  assert.deepEqual(handed.widened, [['handed bytes', 117]]);
  assert.deepEqual(handed.loads, ['handed bytes widened']);
});

test('an opponent move carries its action alone; advice also carries the value and beliefs', async () => {
  const h = harness();
  await h.send(1, MODEL, { details: false });
  await h.send(2);
  const [move, advice] = h.messages.filter(message => message.action !== undefined);
  assert.deepEqual({ ...move }, { id: 1, action: 1 });
  assert.deepEqual(Object.keys(advice).sort(), ['action', 'analysis', 'id']);
  assert.equal(advice.action, 1);
  assert.equal(advice.analysis.action, 1);
  assert.equal(advice.analysis.value, 0.25);
  assert.equal(advice.analysis.hands.length, 102);
  assert.ok(h.tensors.every(tensor => tensor.disposed));
});

test('a request naming another network releases the one held before loading it', async () => {
  // The worker parity check runs two exported networks through one worker.
  const h = harness();
  await h.send(1);
  await h.send(2, 'fusion.onnx');
  await h.send(3, 'fusion.onnx');
  assert.deepEqual(h.loads, [MODEL, 'fusion.onnx']);
  assert.deepEqual(h.releases, [MODEL]);
  assert.deepEqual(h.runs, [MODEL, 'fusion.onnx', 'fusion.onnx']);
  assert.equal(h.messages.some(message => message.error), false);
});

test('only the page that started the worker is answered: a message naming its sender is ignored', async () => {
  const h = harness();
  // The page's messages come through the worker's own port, which names no sender.
  await h.send(1, MODEL, {}, { source: {} });
  assert.deepEqual([h.loads, h.messages], [[], []]);
  await h.send(2);
  assert.equal(h.messages.find(message => message.analysis)?.id, 2);
});

test('a cancelled queued decision is dropped before it reaches the network', async () => {
  const loadGate = deferred();
  const h = harness({ loadGate });
  const completed = h.send(1);
  h.send(2);
  h.cancel(2);
  h.send(3);
  loadGate.resolve();
  await completed;
  assert.deepEqual(h.loads, [MODEL]);
  assert.deepEqual(h.runs, [MODEL, MODEL]);
  assert.deepEqual(h.messages.filter(message => message.analysis).map(message => message.id), [1, 3]);
});

test('inference and invalid-output failures dispose tensors and stop work on the broken runtime', async () => {
  for (const options of [{ runError: true }, { invalidOutput: true }]) {
    const loadGate = deferred();
    const h = harness({ ...options, loadGate });
    const completed = h.send(1);
    h.send(2);
    loadGate.resolve();
    await completed;
    assert.deepEqual(h.loads, [MODEL]);
    assert.deepEqual(h.runs, [MODEL]);
    assert.equal(h.messages.filter(message => message.error).length, 1);
    assert.equal(h.messages.filter(message => message.analysis).length, 0);
    assert.ok(h.tensors.every(tensor => tensor.disposed));
  }
});

test('runtime failures identify application limits separately from browser allocation refusal', async () => {
  for (const kind of ['limit', 'browser']) {
    const failure = { kind, requestedBytes: 200 * 1048576 };
    const h = harness({ runError: true, memoryFailure: failure });
    await h.send(1);
    const error = h.messages.find(message => message.error);
    assert.deepEqual({ ...error.memory }, { ...failure, limitMiB: MEMORY_LIMITS_MIB[0] });
    assert.ok(h.tensors.every(tensor => tensor.disposed));
  }
  const h = harness({ runError: true });
  await h.send(1);
  assert.equal(h.messages.find(message => message.error).memory, undefined,
    'an unclassified error must not trigger larger memory reservations');
});

test('a runtime that cannot be fetched is told in the page\'s words, whichever of its files it is and whatever the browser says', async () => {
  // As Chrome and WebKit say it of each file dropped or refused, and Firefox of a module.
  const backend = words => ({ createError: new Error(`no available backend found. ERR: [wasm] ${words}`) });
  const aborted = words => backend(`RuntimeError: Aborted(${words}). Build with -sASSERTIONS for more info.`);
  for (const failure of [
    { controlsError: new TypeError('Failed to fetch dynamically imported module: https://test.invalid/ort/0123abcd/memory-budget.mjs') },
    { controlsError: new TypeError('error loading dynamically imported module: https://test.invalid/ort/0123abcd/memory-budget.mjs') },
    { controlsError: new TypeError('Importing a module script failed.') },
    backend('TypeError: Failed to fetch dynamically imported module: https://test.invalid/ort/0123abcd/ort-wasm-simd-threaded.mjs'),
    aborted("NetworkError: Failed to execute 'send' on 'XMLHttpRequest': Failed to load 'https://test.invalid/ort/0123abcd/ort-wasm-simd-threaded.wasm'."),
    aborted('NetworkError:  A network error occurred.'),
    aborted('CompileError: WebAssembly.instantiate(): expected magic word 00 61 73 6d, found 4e 6f 74 20 @+0'),
    aborted("CompileError: WebAssembly.Module doesn't parse at byte 0: module doesn't start with '\\0asm'"),
  ]) {
    const h = harness(failure);
    await h.send(1);
    assert.deepEqual(h.messages.filter(message => message.error).map(message => ({ ...message })),
      [{ id: 1, error: 'Trained AI\'s runtime could not be fetched from the site.' }]);
  }
  // Any other failure keeps its own words, without the name every error has.
  for (const [failure, said] of [[{ networkError: new Error('No connection to the network\'s server.') }, 'No connection to the network\'s server.'],
    [{ runError: true }, 'This device has too little free memory for Trained AI.']]) {
    const h = harness(failure);
    await h.send(1);
    assert.equal(h.messages.find(message => message.error).error, said);
  }
});

test('bytes the page could not store load the network without downloading it again', async () => {
  const h = harness();
  const handed = 'verified bytes storage refused';
  await h.send(1, MODEL, { network: handed });
  assert.deepEqual(h.loads, [handed], 'the runtime starts from the handed bytes');
  assert.deepEqual(h.scopes, [], 'nothing is fetched');
  assert.equal(h.messages.find(message => message.analysis)?.id, 1);
  assert.equal(h.messages.some(message => message.error), false);
});

test('a review batch is one forward pass, each position answered with its own best legal move', async () => {
  // Three positions of two moves each, laid end to end.
  const logits = [0, 2, 5, 9, 3, 1];
  const h = harness({ takesMask: true, policy: given => {
    // The module runs in its own context: its arrays are copied out to compare.
    assert.deepEqual([...given.planes.dims], [3, 2, 34]);
    assert.deepEqual([...given.legal.dims], [3, 2]);
    assert.deepEqual(Array.from(given.legal.data), [1, 1, 1, 0, 1, 1]);
    return Float32Array.from(logits);
  } });
  await h.send(1, MODEL, { planes: new Float32Array(3 * 2 * 34), mask: [1, 1, 1, 0, 1, 1], count: 3 });
  assert.deepEqual(h.runs, [MODEL], 'one pass for the batch');
  const answer = h.messages.find(message => message.analyses);
  assert.equal(answer.id, 1);
  assert.equal('action' in answer, false);
  const analyses = [...answer.analyses].map(({ action, weights }) => ({ action, weights: [...weights] }));
  assert.deepEqual(analyses.map(analysis => analysis.action), [1, 0, 0]);
  // The second position's better logit is a move its mask does not allow.
  assert.deepEqual(analyses[1].weights, [1, 0]);
  assert.deepEqual(analyses, [policyWeights(logits.slice(0, 2), [1, 1]), policyWeights(logits.slice(2, 4), [1, 0]),
    policyWeights(logits.slice(4), [1, 1])]);
  assert.ok(h.tensors.every(tensor => tensor.disposed), 'all input and output tensors must be disposed');
});

test('a worker that waits for another window\'s download says so, which is its sign of life meanwhile', async () => {
  const h = harness({ waits: true });
  await h.send(1);
  const notes = h.messages.filter(message => message.progress).map(message => message.progress);
  assert.deepEqual(notes, ['loading the network', 'waiting for another window to download the network', 'starting the network', 'network ready']);
  assert.equal(h.messages.find(message => message.analysis)?.id, 1);
});
