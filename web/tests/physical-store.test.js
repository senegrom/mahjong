import test from 'node:test';
import assert from 'node:assert/strict';
import { setImmediate } from 'node:timers/promises';
import { GUIDED_FORMAT } from '../src/lib/guided-game.js';
import { updateQuestion } from '../src/lib/ui.js';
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

test('a draft that could not be saved is there for the next editor in this window, and is saved once there is room', async () => {
  const table = wall => ({ ...emptyPosition(), wall });
  // As the page has it: an editor saves again as it opens, and after each edit.
  const visit = async (env, ...walls) => {
    const warnings = [], store = make(env, { patience: 20, onWarning: message => warnings.push(message) });
    const found = await store.read();
    await store.save(structuredClone(found));
    for (const wall of walls) await store.save(table(wall));
    store.close();
    return { wall: found.wall, warned: warnings.at(-1) };
  };
  const cannot = /could not save the physical table/;
  // No storage, one that cannot even be read, no locks, and locks this page is refused: from the first word on.
  const denied = () => { throw new Error('Denied'); };
  for (const env of [{ storage: null, locks: environment().locks }, { storage: { getItem: denied, setItem: denied }, locks: environment().locks },
    { ...environment(), locks: null }, { ...environment(), locks: { request: async () => denied() } }]) {
    assert.match((await visit(env, 60, 59)).warned, cannot);
    const back = await visit(env, 58);
    assert.equal(back.wall, 59, 'the newest draft');
    assert.match(back.warned, cannot, 'and still not saved');
    assert.equal((await visit(env)).wall, 58);
  }
  // Storage that fills up after a save, and has room again later.
  const env = environment(), { setItem } = env.storage;
  let full = false;
  env.storage.setItem = (key, value) => { if (full) throw new Error('Full'); setItem(key, value); };
  assert.equal((await visit(env, 60)).warned, '');
  full = true;
  assert.match((await visit(env, 59)).warned, cannot);
  assert.equal(stored(env).wall, 60);
  full = false;
  assert.deepEqual(await visit(env), { wall: 59, warned: '' });
  assert.equal(stored(env).wall, 59, 'saved as the editor opened');
  // Saved, it is kept no longer: the table it was made from, put back by the player, stays.
  await visit(env, 60);
  assert.equal((await visit(env)).wall, 60);
});

test('a draft that could not be saved never takes the place of what another window has saved, or of a record read again', async () => {
  const table = wall => ({ ...emptyPosition(), wall }), env = environment(encoded(table(60))), { setItem } = env.storage;
  let full = true;
  env.storage.setItem = (key, value) => { if (full) throw new Error('Full'); setItem(key, value); };
  const first = make(env);
  await first.read();
  assert.equal(await first.save(table(59)), false);
  first.close();
  env.values.set(PHYSICAL_KEY, encoded(table(30)));
  const second = make(env);
  assert.equal((await second.read()).wall, 30);
  // A conflict, and Reload saved table: also where the record is by then the one the draft started from.
  env.values.set(PHYSICAL_KEY, encoded(table(60)));
  second.changed({ key: PHYSICAL_KEY, storageArea: env.storage });
  assert.equal(second.conflicted, true);
  full = false;
  assert.equal((await second.read()).wall, 60);
  // A draft that does not read back leaves the record as it is, and readable.
  full = true;
  assert.equal(await second.save({ ...table(59), players: [] }), false);
  second.close();
  const after = make(env);
  assert.equal((await after.read()).wall, 60);
  assert.equal(after.unreadable, false);
  after.close();
  // Nor does one format's draft come back as another's.
  full = true;
  const third = make(env);
  await third.read(); await third.save(table(59)); third.close();
  const game = make({ ...env, storage: { ...env.storage, getItem: () => null } }, { format: { key: 'riichi.other', lock: 'riichi.physical-table.writer', noun: 'guided game', empty: emptyPosition, parse: () => null, encode: encoded } });
  assert.equal((await game.read()).wall, 69);
  game.close();
});

test('what is typed in on top of another window\'s save, and cannot be saved, comes back as well', async () => {
  const table = wall => ({ ...emptyPosition(), wall }), env = environment(encoded(table(60)));
  env.storage.setItem = () => { throw new Error('Full'); };
  const visit = async wall => { const store = make(env), found = await store.read(); await store.save(table(wall)); store.close(); return found.wall; };
  await visit(59);
  env.values.set(PHYSICAL_KEY, encoded(table(30)));
  assert.equal(await visit(29), 30);
  assert.equal(await visit(28), 29);
});

test('the newest draft comes back while others of this window still wait for the lock, and is saved after them without a word of another window', async () => {
  // A module of its own, as each page has: its saves wait in one queue.
  const { PhysicalStore, leftUnsaved } = await import('../src/lib/physical-store.js?queue');
  const table = wall => ({ ...emptyPosition(), wall }), env = environment(encoded(table(69))), waiting = [], { request } = env.locks;
  // Other windows hold the lock: each request waits until it runs out of time, or its turn comes.
  let held = true;
  env.locks.request = (...args) => (held ? new Promise((resolve, reject) => {
    waiting.push({ expire: () => reject(new DOMException('Timed out', 'TimeoutError')), pass: () => resolve(request(...args)) });
  }) : request(...args));
  const next = async how => { await until(() => waiting.length); waiting.shift()[how](); };
  const said = [], open = () => new PhysicalStore(env.storage, env.locks, { patience: 30, onConflict: message => said.push(message) });
  const edit = (store, ...walls) => { for (const wall of walls) void store.save(table(wall)); };
  const first = open();
  await first.read();
  edit(first, 68, 67, 66); first.close();
  const second = open(), back = second.read();
  await next('expire');
  assert.equal((await back).wall, 66, 'not the one whose save has failed');
  // Typed on, away again and back, and an older one is saved after all.
  edit(second, 66, 65); second.close();
  const third = open(), again = third.read();
  await next('pass');
  assert.equal((await again).wall, 65);
  assert.equal(stored(env).wall, 67);
  edit(third, 65);
  // One more is saved under the open editor and one more runs out of time before the lock comes free. The rest is saved in its order, and the editor goes on.
  await next('pass'); await next('expire');
  await until(() => waiting.length);
  assert.equal(stored(env).wall, 66);
  held = false;
  waiting.shift().pass();
  assert.equal(await third.save(table(64)), true);
  assert.equal(stored(env).wall, 64);
  assert.deepEqual([said, leftUnsaved()], [[], []]);
  // A save of another window's is said all the same.
  env.values.set(PHYSICAL_KEY, encoded(table(30)));
  assert.equal(await third.save(table(63)), false);
  assert.deepEqual([said.length, stored(env).wall], [1, 30]);
  third.close();
});

test('an editor that opened on the record saves nothing over what this window saves late', async () => {
  const { PhysicalStore } = await import('../src/lib/physical-store.js?late');
  const table = wall => ({ ...emptyPosition(), wall }), env = environment(encoded(table(69))), waiting = [], { request } = env.locks, said = [];
  env.locks.request = (...args) => new Promise((resolve, reject) => {
    waiting.push({ expire: () => reject(new DOMException('Timed out', 'TimeoutError')), pass: () => resolve(request(...args)) });
  });
  const next = async how => { await until(() => waiting.length); waiting.shift()[how](); };
  const first = new PhysicalStore(env.storage, env.locks, { patience: 30 });
  await first.read();
  void first.save(table(68)); void first.save(table(67)); first.close();
  // Nothing has failed yet: it opens on the record, and what is typed in there is not made on top of 67.
  const second = new PhysicalStore(env.storage, env.locks, { patience: 30, onConflict: message => said.push(message) });
  assert.equal((await second.read()).wall, 69);
  const saved = second.save(table(50));
  await next('expire'); await next('pass'); await next('pass');
  assert.equal(await saved, false);
  assert.deepEqual([said.length, stored(env).wall], [1, 67]);
  second.close();
});

test('the store knows of a draft that goes with the page, for as long as only this window has it', async () => {
  // A module of its own, as each page has: the other cases leave drafts behind.
  const { PhysicalStore, leftUnsaved } = await import('../src/lib/physical-store.js?alone');
  const table = wall => ({ ...emptyPosition(), wall }), env = environment(encoded(table(60))), { setItem, getItem } = env.storage;
  let full = true;
  env.storage.setItem = (key, value) => { if (full) throw new Error('Full'); setItem(key, value); };
  const visit = async (from, ...walls) => {
    const store = new PhysicalStore(from.storage, from.locks, from.format && { format: from.format });
    await store.read();
    for (const wall of walls) await store.save(table(wall));
    store.close();
  };
  await visit(env);
  assert.deepEqual(leftUnsaved(), [], 'nothing was typed in');
  await visit(env, 59);
  assert.deepEqual(leftUnsaved(), ['physical table']);
  // An edit undone again leaves what the record holds, and nothing to save as the table is opened again.
  await visit(env, 58, 60);
  assert.deepEqual(leftUnsaved(), []);
  const undone = new PhysicalStore(env.storage, env.locks), found = await undone.read();
  assert.deepEqual([found.wall, await undone.save(found)], [60, true]);
  undone.close();
  await visit(env, 59);
  assert.deepEqual(leftUnsaved(), ['physical table']);
  // What another window has saved since is what comes back here, so nothing of this one's is left to lose.
  env.values.set(PHYSICAL_KEY, encoded(table(30)));
  assert.deepEqual(leftUnsaved(), []);
  env.values.set(PHYSICAL_KEY, encoded(table(60)));
  assert.deepEqual(leftUnsaved(), ['physical table']);
  // Storage that can no longer be read has not saved it either.
  env.storage.getItem = () => { throw new Error('Denied'); };
  assert.deepEqual(leftUnsaved(), ['physical table']);
  env.storage.getItem = getItem;
  full = false;
  await visit(env, 58);
  assert.deepEqual(leftUnsaved(), [], 'saved');
  // Without any storage it is this window's from the first edit. Each kind has the name by which the page's questions know its mode (TYPED_IN, ui.js).
  await visit({ storage: null, locks: env.locks }, 57);
  await visit({ storage: null, locks: env.locks, format: GUIDED_FORMAT }, 57);
  assert.deepEqual(leftUnsaved(), ['physical table', 'guided game']);
  for (const [mode, other] of [['physical', 'guided game'], ['guided', 'physical table']]) {
    assert.equal(updateQuestion(mode, { unsaved: true, left: leftUnsaved() }), `Load the new version now? This browser cannot save your game: it ends. Your ${other} could not be saved: it ends.`);
  }
});

test('a table this window could not save is still its own once another window has picked an agent beside it', async () => {
  // Saved before or never: the pick writes a record of the very table this window's draft follows.
  for (const saved of [null, { ...emptyPosition(), wall: 60 }]) {
    const { PhysicalStore, leftUnsaved } = await import(`../src/lib/physical-store.js?picked-${Boolean(saved)}`);
    const env = environment(saved && encoded(saved)), refuse = env.storage.setItem; let room = false;
    env.storage.setItem = (key, value) => { if (!room) throw new DOMException('full', 'QuotaExceededError'); refuse(key, value); };
    const conflicts = [], first = new PhysicalStore(env.storage, env.locks, { onConflict: words => conflicts.push(words) });
    const typed = { ...await first.read(), wall: 44 };
    assert.equal(await first.save(typed), false);
    assert.deepEqual(leftUnsaved(), ['physical table']);
    env.values.set(PHYSICAL_KEY, JSON.stringify({ version: 1, position: saved ?? emptyPosition(), agent: 'club' }));
    first.changed({ key: PHYSICAL_KEY, storageArea: env.storage });
    assert.deepEqual([conflicts, leftUnsaved()], [[], ['physical table']], 'a page that loads again would lose it');
    first.close();
    const again = new PhysicalStore(env.storage, env.locks, {});
    assert.equal((await again.read()).wall, 44, 'it comes back after a look at another mode');
    room = true;
    assert.equal(await again.save(typed), true);
    assert.deepEqual([parsePhysical(env.storage.getItem(PHYSICAL_KEY)).wall, leftUnsaved()], [44, []]);
    // A table that was changed there is that window's, and not taken back.
    room = false; assert.equal(await again.save({ ...typed, wall: 43 }), false);
    env.values.set(PHYSICAL_KEY, encoded({ ...typed, wall: 50 }));
    assert.deepEqual(leftUnsaved(), []);
    again.close();
    assert.equal((await new PhysicalStore(env.storage, env.locks, {}).read()).wall, 50);
  }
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
