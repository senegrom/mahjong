import { PHYSICAL_KEY, emptyPosition, parsePhysical } from './physical-position.js';

// Finish this window's pending saves before reopening the editor. Each write
// also holds a cross-window lock and compares the exact record it started from.
let pending = Promise.resolve();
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
const FORMAT = {
  key: PHYSICAL_KEY, lock: LOCK, noun: NOUN, empty: emptyPosition, parse: parsePhysical,
  encode: position => JSON.stringify({ version: 1, position }),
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
    this.queuedKey = null;
    this.lastSave = Promise.resolve(true);
    this.opened = false;
    this.closing = false;
    this.conflicted = false;
    this.unreadable = false;
    this.disabled = !storage || !locks?.request;
  }

  async read() {
    const stalled = await this.settled();
    if (this.closing) return this.format.empty();
    this.conflicted = false;
    this.disabled = !this.storage || !this.locks?.request;
    try {
      this.expected = this.storage?.getItem(this.format.key) ?? null;
      const position = this.format.parse(this.expected);
      this.unreadable = this.expected !== null && !position;
      this.queuedKey = JSON.stringify(position ?? this.format.empty());
      this.lastSave = Promise.resolve(true);
      this.opened = true;
      this.onWarning(this.disabled ? this.warning : stalled ? STALLED : '');
      return position ?? this.format.empty();
    } catch {
      this.disabled = true;
      this.opened = true;
      this.onWarning(this.warning);
      return this.format.empty();
    }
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
    if (this.storage.getItem(this.format.key) === this.expected) return true;
    this.conflicted = true;
    if (!this.closing) this.onConflict(this.conflict);
    return false;
  }

  save(position, { clearUnreadable = false } = {}) {
    if (!this.opened || this.closing || this.conflicted || (this.unreadable && !clearUnreadable)) return Promise.resolve(false);
    const positionKey = JSON.stringify(position);
    if (!clearUnreadable && positionKey === this.queuedKey) return this.lastSave;
    this.queuedKey = positionKey;
    return this.submit(positionKey, this.format.encode(position));
  }

  /** Queues one write of a snapshot. A write that does not land never answers
   * a later save of the same draft. A stalled write of the newest snapshot is
   * retried while the editor is open: the editor saves only when something
   * changes, so without this a final edit that stalled was never written. Any
   * other failure turns saving off until the record is read again, and a later
   * save is refused afresh, with its warning. */
  submit(key, text, retry = false) {
    let stalled = false;
    const write = async () => {
      if (retry) {
        // A moment for the window holding the lock; a newer draft replaces this one.
        await new Promise(resolve => setTimeout(resolve, Math.min(this.patience, 1000)));
        if (this.queuedKey !== key || this.closing) return false;
      }
      if (this.conflicted) return false;
      if (this.disabled) { if (!this.closing) this.onWarning(this.warning); return false; }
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
          this.unreadable = false;
          if (!this.closing) this.onWarning('');
          return true;
        });
      } catch (error) {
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
      if (saved || this.queuedKey !== key || this.lastSave !== attempt) return;
      if (stalled && !this.closing && !this.conflicted && !this.disabled) this.submit(key, text, true);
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
