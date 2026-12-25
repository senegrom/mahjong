import { PHYSICAL_KEY, emptyPosition, parsePhysical, pickedAgent } from './physical-position.js';

// Finish this window's pending saves before reopening the editor. Each write
// also holds a cross-window lock and compares the exact record it started from.
let pending = Promise.resolve();
// The newest draft of each kind handed in here, by its format's key, and once
// a save has failed, `{ storage, from, format }`: `from` is the record that the
// draft follows. The save that failed can be an older draft's, or an editor's
// before this one, with others still waiting behind it. An editor and its
// store go as the player looks at another mode, and then only these have what
// the player was told an open window keeps.
const newest = new Map(), unsaved = new Map();
/** Whether two records hold the same table, whatever agent is kept beside it:
 * a pick in another window is no change of the table. No record is an empty one. */
const sameTable = ({ parse, empty }, one, other) => {
  if (one === other) return true;
  const [a, b] = [one, other].map(record => (record === null ? empty() : parse(record)));
  return Boolean(a && b) && JSON.stringify(a) === JSON.stringify(b);
};
/** What this window alone has typed in, by its format's `noun`: a page that
 * loads again has lost it. Nothing is lost where the record holds the same, as
 * after an edit undone again, or where another window has written it since:
 * read() does not hand that draft back. */
export const leftUnsaved = () => [...unsaved].filter(([key, { storage, from, format }]) => {
  try { return newest.get(key) !== from && sameTable(format, storage?.getItem(key) ?? null, from); } catch { return true; }
}).map(([, { format }]) => format.noun ?? NOUN);
const LOCK = 'riichi.physical-table.writer';
// What the store's messages call what it keeps: its format's `noun`. The
// guided game shares the store, and used to rewrite these sentences as it
// showed them, which left it "Reload its saved table".
const NOUN = 'physical table';
const warning = noun => `This browser could not save the ${noun}. Keep this window open to retain your edits.`;
const conflict = noun => `Another window changed the ${noun}. Reload it before continuing.`;
const STALLED = 'A previous save is still waiting for the browser lock. Edits may conflict until it finishes.';
// A save normally finishes in milliseconds. One stuck behind a lock another
// window never gives back must not leave the editor loading for ever.
const PATIENCE = 5000;
// The agent picked for the physical table is kept beside its position, under a
// key that an older version passes over (`agent`; the guided game's is its own).
const FORMAT = {
  key: PHYSICAL_KEY, lock: LOCK, noun: NOUN, empty: emptyPosition, parse: parsePhysical, agent: pickedAgent,
  encode: (position, agent) => JSON.stringify({ version: 1, position, agent: agent ?? undefined }),
};

export class PhysicalStore {
  constructor(storage, locks, { onConflict = () => {}, onWarning = () => {}, patience = PATIENCE, format = FORMAT } = {}) {
    this.format = format;
    this.warning = warning(format.noun ?? NOUN);
    this.conflict = conflict(format.noun ?? NOUN);
    this.storage = storage;
    this.locks = locks;
    this.patience = patience;
    this.onConflict = onConflict;
    this.onWarning = onWarning;
    this.expected = null;
    /** The agent the record read last holds, or null. */
    this.agent = null;
    this.queuedKey = null;
    this.lastSave = Promise.resolve(true);
    this.opened = false;
    this.closing = false;
    this.conflicted = false;
    /** Whether the editor went on from a draft this window could not save. */
    this.continued = false;
    this.unreadable = false;
    this.disabled = !storage || !locks?.request;
  }

  async read() {
    const stalled = await this.settled();
    if (this.closing) return this.format.empty();
    // Read again after a conflict, the record is what was asked for.
    if (this.conflicted) unsaved.delete(this.format.key);
    this.conflicted = false;
    this.disabled = !this.storage || !this.locks?.request;
    try {
      this.expected = this.storage?.getItem(this.format.key) ?? null;
      const draft = this.draft(), text = draft ?? this.expected, position = this.format.parse(text);
      // It was saved after all, or another window has saved since.
      if (!draft) unsaved.delete(this.format.key);
      this.continued = Boolean(draft);
      this.unreadable = this.expected !== null && !position;
      this.agent = (position && this.format.agent?.(text)) ?? null;
      // A draft is not in the record yet: the editor's next save tries again.
      this.queuedKey = draft ? null : this.format.encode(position ?? this.format.empty(), this.agent);
      this.lastSave = Promise.resolve(true);
      this.opened = true;
      this.onWarning(this.disabled ? this.warning : stalled ? STALLED : '');
      return position ?? this.format.empty();
    } catch {
      this.disabled = true;
      this.opened = true;
      this.onWarning(this.warning);
      return this.format.parse(this.draft()) ?? this.format.empty();
    }
  }

  /** The draft this window could not save, as it would be stored, or null:
   * only where the record is the one it started from still, never over what
   * another window has saved, and not where the record holds the same. */
  draft() {
    const kept = unsaved.get(this.format.key), text = newest.get(this.format.key);
    return kept?.storage === this.storage && sameTable(this.format, kept.from, this.expected) && text !== kept.from && this.format.parse(text) ? text : null;
  }

  /** Waits for this window's queued saves, for as long as is reasonable.
   * True when one is still stuck when the wait runs out. */
  settled() {
    let timer;
    const done = pending.then(() => false, () => false);
    const late = new Promise(resolve => { timer = setTimeout(() => resolve(true), this.patience); });
    return Promise.race([done, late]).finally(() => clearTimeout(timer));
  }

  assertCurrent() {
    const record = this.storage.getItem(this.format.key);
    // Older drafts of this window that are saved late are no other window's
    // change: the draft this editor went on from holds them.
    if (record === this.expected || this.pickedElsewhere(record) || (this.continued && record === unsaved.get(this.format.key)?.from)) return true;
    this.conflicted = true;
    if (!this.closing) this.onConflict(this.conflict);
    return false;
  }

  /** Whether another window's `record` holds the very table this window's
   * does: only an agent was picked there, beside it. */
  pickedElsewhere(record) {
    return record !== null && sameTable(this.format, record, this.expected);
  }

  save(position, { clearUnreadable = false, agent = null } = {}) {
    if (!this.opened || this.closing || this.conflicted || (this.unreadable && !clearUnreadable)) return Promise.resolve(false);
    const text = this.format.encode(position, agent);
    if (!clearUnreadable && text === this.queuedKey) return this.lastSave;
    this.queuedKey = text;
    return this.submit(text);
  }

  /** Queues one write of a snapshot. A write that does not land never answers
   * a later save of the same draft. A stalled write of the newest snapshot is
   * retried while the editor is open: the editor saves only when something
   * changes, so without this a final edit that stalled was never written. Any
   * other failure turns saving off until the record is read again, and a later
   * save is refused afresh, with its warning. */
  submit(text, retry = false) {
    let stalled = false;
    newest.set(this.format.key, text);
    const keep = () => {
      if (unsaved.get(this.format.key)?.storage !== this.storage) unsaved.set(this.format.key, { storage: this.storage, from: this.expected, format: this.format });
    };
    const write = async () => {
      if (retry) {
        // A moment for the window holding the lock; a newer draft replaces this one.
        await new Promise(resolve => setTimeout(resolve, Math.min(this.patience, 1000)));
        if (this.queuedKey !== text || this.closing) return false;
      }
      if (this.conflicted) return false;
      if (this.disabled) { keep(); if (!this.closing) this.onWarning(this.warning); return false; }
      // The wait for the lock is bounded too: a window that never gives it
      // back should cost a warning here, not a save that never returns.
      const options = { mode: 'exclusive' };
      const signal = typeof AbortSignal?.timeout === 'function' ? AbortSignal.timeout(this.patience) : null;
      if (signal) options.signal = signal;
      try {
        return await this.locks.request(this.format.lock, options, () => {
          if (this.conflicted || !this.assertCurrent()) return false;
          this.storage.setItem(this.format.key, text);
          this.expected = text;
          // Whichever draft it was, it is what the newest follows now.
          const kept = unsaved.get(this.format.key);
          if (kept) kept.from = text;
          this.unreadable = false;
          if (!this.closing) this.onWarning('');
          return true;
        });
      } catch (error) {
        keep();
        // A lock that did not come free in time is a stall, not a browser
        // that cannot save: this snapshot is tried again.
        if (error?.name === 'AbortError' || error?.name === 'TimeoutError') {
          stalled = true;
          if (!this.closing) this.onWarning(STALLED);
          return false;
        }
        this.disabled = true;
        if (!this.closing) this.onWarning(this.warning);
        return false;
      }
    };
    // Capture each submitted snapshot; later edits cannot mutate its queued
    // contents. Already submitted saves finish after the mode is closed.
    const attempt = pending.then(write, write);
    pending = attempt;
    this.lastSave = attempt;
    void attempt.then(saved => {
      // A newer draft, or a reread record, owns the queue from here on.
      if (saved || this.queuedKey !== text || this.lastSave !== attempt) return;
      if (stalled && !this.closing && !this.conflicted && !this.disabled) this.submit(text, true);
      else this.queuedKey = null;
    });
    return attempt;
  }

  changed(event) {
    if (!this.opened || this.closing || this.disabled || this.conflicted
      || (event.storageArea && event.storageArea !== this.storage)
      || (event.key !== null && event.key !== this.format.key)) return;
    try { this.assertCurrent(); }
    catch { this.disabled = true; this.onWarning(this.warning); }
  }

  close() { this.closing = true; }
}
