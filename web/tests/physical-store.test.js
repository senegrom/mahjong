import test from 'node:test';
import assert from 'node:assert/strict';
import { setImmediate } from 'node:timers/promises';
import { PhysicalStore } from '../src/lib/physical-store.js';
import { emptyPosition, parsePhysical, PHYSICAL_KEY } from '../src/lib/physical-position.js';

const encoded = position => JSON.stringify({ version: 1, position });
function environment(initial = null) {
  const values = new Map(initial === null ? [] : [[PHYSICAL_KEY, initial]]);
  let writing = false, writes = 0;
  return { values, writes: () => writes,
    storage: { getItem: key => values.get(key) ?? null, setItem(key, value) {
      assert.equal(writing, true, 'every draft write must hold the browser lock');
      values.set(key, value); writes++;
    } },
    locks: { async request(name, options, callback) {
      assert.equal(name, 'riichi.physical-table.writer');
      assert.equal(options.mode, 'exclusive');
      writing = true;
      try { return await callback({ name }); } finally { writing = false; }
    } },
  };
}
const make = (env, options) => new PhysicalStore(env.storage, env.locks, options);

test('opening drafts never rewrites them and unreadable records require an explicit clear', async () => {
  for (const original of [null, '{broken', JSON.stringify({ version: 2, position: emptyPosition() }),
    encoded({ ...emptyPosition(), indicators: [{}] }),
    encoded({ ...emptyPosition(), players: emptyPosition().players.map(p => ({ ...p, score: { toLocaleString: 1 } })) }),
    encoded(emptyPosition())]) {
    const env = environment(original), store = make(env);
    const position = await store.read();
    await store.save(position);
    assert.equal(env.storage.getItem(PHYSICAL_KEY), original);
    if (store.unreadable) {
      assert.equal(await store.save({ ...position, wall: 66 }), false);
      assert.equal(env.storage.getItem(PHYSICAL_KEY), original);
      assert.equal(await store.save(emptyPosition(), { clearUnreadable: true }), true);
      assert.equal(store.unreadable, false);
      assert.deepEqual(JSON.parse(env.storage.getItem(PHYSICAL_KEY)).position, emptyPosition());
    }
    store.close();
  }
});

test('the agent picked is kept beside the table, a pick alone too, where an older version reads the same table', async () => {
  const env = environment(encoded(emptyPosition())), store = make(env), record = () => JSON.parse(env.storage.getItem(PHYSICAL_KEY));
  const position = await store.read();
  assert.equal(store.agent, null, 'a table saved before says nothing of one');
  assert.equal(await store.save(position, { agent: 'club' }), true);
  assert.deepEqual(record(), { version: 1, position, agent: 'club' });
  assert.deepEqual(parsePhysical(env.storage.getItem(PHYSICAL_KEY)), position);
  // The same table and pick are not written again; another table keeps the pick.
  assert.equal(await store.save(position, { agent: 'club' }), true);
  assert.equal(env.writes(), 1);
  await store.save({ ...position, wall: 40 }, { agent: 'club' });
  store.close();
  const again = make(env);
  assert.equal((await again.read()).wall, 40);
  assert.equal(again.agent, 'club');
  assert.equal(await again.save({ ...position, wall: 40 }), true, 'a pick let go is written as well');
  assert.ok(!('agent' in record()));
  again.close();
  // One this version does not have is no pick, and an unreadable table has none.
  for (const kept of [{ version: 1, position, agent: 'quick' }, { version: 1, position, agent: ['club'] }, { version: 2, position, agent: 'club' }]) {
    const odd = make(environment(JSON.stringify(kept)));
    await odd.read(); assert.equal(odd.agent, null); odd.close();
  }
});

test('an agent picked in another window stops nobody here, and a table changed there still does', async () => {
  // Told of it as storage changes, or finding it as an edit is saved; on a
  // table saved before, or the first one of a browser.
  for (const record of [encoded(emptyPosition()), null]) for (const told of [true, false]) {
    const env = environment(record), conflicts = [], here = make(env, { onConflict: message => conflicts.push(message) }), there = make(env);
    const position = await here.read(), change = { key: PHYSICAL_KEY, storageArea: env.storage };
    await there.read();
    assert.equal(await there.save(position, { agent: 'club' }), true);
    if (told) here.changed(change);
    assert.equal(await here.save({ ...position, wall: 40 }, { agent: 'beginner' }), true);
    assert.deepEqual(JSON.parse(env.storage.getItem(PHYSICAL_KEY)), { version: 1, position: { ...position, wall: 40 }, agent: 'beginner' });
    // The window that picked is behind now, and says so.
    there.changed(change);
    assert.equal(there.conflicted, true);
    // A record gone, or one nobody can read, is no pick.
    for (const other of [null, '{broken', JSON.stringify({ version: 2, position: { ...position, wall: 40 } })]) {
      if (other === null) env.values.delete(PHYSICAL_KEY); else env.values.set(PHYSICAL_KEY, other);
      here.conflicted = false; here.changed(change);
      assert.equal(here.conflicted, true, String(other));
    }
    assert.equal(conflicts.length, 3);
    here.close(); there.close();
  }
  // Two records this version cannot read are not the same table either.
  const newer = wall => JSON.stringify({ version: 2, position: { wall } }), env = environment(newer(60)), store = make(env);
  await store.read();
  env.values.set(PHYSICAL_KEY, newer(59)); store.changed({ key: PHYSICAL_KEY, storageArea: env.storage });
  assert.equal(store.conflicted, true);
  store.close();
});

test('a stale physical editor cannot overwrite another window, and reloading resumes editing', async () => {
  const env = environment(encoded(emptyPosition())), conflicts = [];
  const a = make(env), b = make(env, { onConflict: message => conflicts.push(message) });
  const pa = await a.read(), pb = await b.read();
  pa.wall = 68; pb.wall = 67;
  assert.equal(await a.save(pa), true);
  assert.equal(await b.save(pb), false);
  assert.equal(conflicts.length, 1);
  assert.equal(JSON.parse(env.storage.getItem(PHYSICAL_KEY)).position.wall, 68);
  assert.equal((await b.read()).wall, 68);
  assert.equal(await b.save(pb), true);
  assert.equal(JSON.parse(env.storage.getItem(PHYSICAL_KEY)).position.wall, 67);
  a.close(); b.close();
});

test('queued edits and undo finish when leaving the mode, before the next editor reads', async () => {
  const env = environment(encoded(emptyPosition())), store = make(env);
  const original = await store.read(), edited = { ...original, wall: 68 };
  const first = store.save(edited), undo = store.save(original);
  edited.wall = 3; // Changing the object cannot rewrite an already queued snapshot.
  store.close();
  assert.equal(await store.save({ ...original, wall: 1 }), false);
  const reopened = make(env);
  assert.deepEqual(await reopened.read(), original);
  assert.deepEqual(await Promise.all([first, undo]), [true, true]);
  assert.equal(JSON.parse(env.storage.getItem(PHYSICAL_KEY)).position.wall, 69);
  reopened.close();
});

test('draft comparison happens after obtaining the lock, including another window clearing storage', async () => {
  const env = environment(encoded(emptyPosition()));
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  const request = env.locks.request;
  env.locks.request = async (...args) => { await gate; return request(...args); };
  const conflicts = [], store = make(env, { onConflict: message => conflicts.push(message) });
  const position = await store.read(); position.wall = 68;
  const save = store.save(position);
  await setImmediate();
  env.values.delete(PHYSICAL_KEY);
  release();
  assert.equal(await save, false);
  assert.equal(env.storage.getItem(PHYSICAL_KEY), null);
  assert.equal(conflicts.length, 1);
  store.close();
});

test('storage notifications block stale edits but ignore unrelated records', async () => {
  const env = environment(encoded(emptyPosition())), store = make(env);
  await store.read();
  env.values.set(PHYSICAL_KEY, encoded({ ...emptyPosition(), wall: 66 }));
  store.changed({ key: 'riichi.settings.v1', storageArea: env.storage });
  assert.equal(store.conflicted, false);
  store.changed({ key: PHYSICAL_KEY, storageArea: env.storage });
  assert.equal(store.conflicted, true);
  store.close();
});

test('denied storage or locks never report a saved draft or replace its last copy', async () => {
  for (const fault of ['missing', 'denied', 'quota']) {
    const original = encoded(emptyPosition()), env = environment(original), warnings = [];
    if (fault === 'missing') env.locks = null;
    if (fault === 'denied') env.locks.request = async () => { throw new Error('Denied'); };
    if (fault === 'quota') env.storage.setItem = () => { throw new Error('Full'); };
    const store = make(env, { onWarning: message => warnings.push(message) });
    const position = await store.read(); position.wall = 68;
    assert.equal(await store.save(position), false);
    assert.equal(await store.save(position), false, 'repeating a failed save cannot report success');
    assert.equal(env.storage.getItem(PHYSICAL_KEY), original);
    assert.ok(warnings.some(message => message.includes('could not save')));
    store.close();
  }
});

test('a save stuck behind a lock does not keep the next editor from opening', async () => {
  const env = environment(encoded(emptyPosition()));
  const blocked = make(env);
  await blocked.read();
  // The lock is not granted while this test runs: another window holds it
  // and ignores the timeout. It is released at the end, because this
  // window's writes share one queue and later tests must be able to save.
  let release;
  env.locks.request = () => new Promise(resolve => { release = resolve; });
  const edited = emptyPosition(); edited.wall = 42;
  void blocked.save(edited);
  const warnings = [];
  const next = make(env, { patience: 50, onWarning: warning => warnings.push(warning) });
  const position = await next.read();
  assert.equal(position.wall, 69, 'the draft on record, not the one still saving');
  assert.match(warnings.at(-1), /still waiting for the browser lock/);
  assert.equal(next.disabled, false, 'a stall is not a browser that cannot save');
  blocked.close(); next.close();
  release(false);
});

/** Another window holds the lock while `held()` is true: the request waits
 * until its timeout signal gives up, as the Web Locks API does. Node does not
 * let `AbortSignal.timeout` keep the process alive, so the wait holds a timer
 * of its own, as an open page would; without it the test runner can find the
 * event loop empty and fail the test mid-wait. */
function contested(env, held) {
  const request = env.locks.request;
  env.locks.request = async (name, options, callback) => {
    if (held()) {
      const alive = setInterval(() => {}, 10);
      try {
        await new Promise((_, reject) => options.signal.addEventListener('abort', () => reject(options.signal.reason), { once: true }));
      } finally {
        clearInterval(alive);
      }
    }
    return request(name, options, callback);
  };
}
const stored = env => JSON.parse(env.storage.getItem(PHYSICAL_KEY)).position;
async function until(condition, ms = 2000) {
  const deadline = Date.now() + ms;
  while (!condition()) {
    assert.ok(Date.now() < deadline, 'timed out waiting for the retried save');
    await new Promise(resolve => setTimeout(resolve, 5));
  }
}

test('a stalled save of the final edit is retried, and saving the same draft again waits for it', async () => {
  const env = environment(encoded(emptyPosition())), warnings = [];
  let held = true;
  contested(env, () => held);
  const store = make(env, { patience: 30, onWarning: message => warnings.push(message) });
  const position = await store.read();
  position.wall = 42; // The user's last edit: nothing will change after it.
  assert.equal(await store.save(structuredClone(position)), false, 'the first attempt stalls');
  assert.match(warnings.at(-1), /still waiting for the browser lock/);
  held = false; // The other window lets go.
  // The editor's effect saves the same draft again when it reruns.
  assert.equal(await store.save(structuredClone(position)), true, 'not the old failure');
  assert.equal(stored(env).wall, 42);
  assert.equal(warnings.at(-1), '', 'the warning clears once it is written');
  store.close();
});

test('a stalled final edit is written once the lock comes free, without another save', async () => {
  const env = environment(encoded(emptyPosition()));
  let attempts = 0;
  contested(env, () => ++attempts <= 2);
  const store = make(env, { patience: 20 });
  const position = await store.read();
  position.wall = 42;
  assert.equal(await store.save(structuredClone(position)), false);
  await until(() => stored(env).wall === 42);
  assert.equal(attempts, 3, 'retried until the lock was granted, then no more');
  store.close();
});

test('a stall retry yields to a newer draft and stops when the editor closes', async () => {
  const env = environment(encoded(emptyPosition()));
  let held = true;
  contested(env, () => held);
  const store = make(env, { patience: 20 });
  const position = await store.read();
  assert.equal(await store.save({ ...position, wall: 42 }), false);
  const newer = store.save({ ...position, wall: 41 });
  held = false;
  assert.equal(await newer, true);
  await new Promise(resolve => setTimeout(resolve, 80));
  assert.equal(stored(env).wall, 41, 'the older draft is never written after the newer one');
  held = true;
  assert.equal(await store.save({ ...position, wall: 40 }), false);
  store.close();
  held = false;
  await new Promise(resolve => setTimeout(resolve, 80));
  assert.equal(stored(env).wall, 41, 'a closed editor stops retrying');
});

test('a failed write turns saving off until the record is read again, and a later save of the same draft is refused afresh', async () => {
  const env = environment(encoded(emptyPosition())), warnings = [], store = make(env, { onWarning: message => warnings.push(message) });
  const position = await store.read();
  position.wall = 42;
  const setItem = env.storage.setItem;
  let full = true;
  env.storage.setItem = (key, value) => { if (full) throw new Error('Full'); setItem(key, value); };
  assert.equal(await store.save(structuredClone(position)), false);
  // Refused with its own warning, not with the first attempt's answer.
  full = false; warnings.length = 0;
  assert.equal(await store.save(structuredClone(position)), false);
  assert.match(warnings.at(-1), /could not save the physical table/);
  assert.equal(store.queuedKey, null, 'the unsaved draft is not remembered as queued');
  await store.read();
  assert.equal(await store.save(structuredClone(position)), true);
  assert.equal(stored(env).wall, 42);
  store.close();
});

test("the store's sentences name what it keeps: the physical table, or what its format calls itself", async () => {
  const game = { key: PHYSICAL_KEY, lock: 'riichi.physical-table.writer', noun: 'guided game', empty: emptyPosition,
    parse: text => JSON.parse(text).position, encode: encoded };
  for (const [noun, options] of [['physical table', {}], ['guided game', { format: game }]]) {
    // A window without locks cannot save, and says so of its own thing.
    const lockless = environment(encoded(emptyPosition())), warnings = [];
    lockless.locks = null;
    const cannot = make(lockless, { ...options, onWarning: message => warnings.push(message) });
    await cannot.read(); cannot.close();
    assert.equal(warnings.at(-1), `This browser could not save the ${noun}. Keep this window open to retain your edits.`);
    // Another window's write is told the same way: a game is not asked to
    // reload "its saved table", as it was while it rewrote the table's words.
    const env = environment(encoded(emptyPosition())), conflicts = [];
    const store = make(env, { ...options, onConflict: message => conflicts.push(message) });
    const position = await store.read();
    env.values.set(PHYSICAL_KEY, encoded({ ...emptyPosition(), wall: 60 }));
    position.wall = 68;
    assert.equal(await store.save(position), false);
    assert.deepEqual(conflicts, [`Another window changed the ${noun}. Reload it before continuing.`]);
    store.close();
  }
});
