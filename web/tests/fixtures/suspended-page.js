/** A page's clock where a phone may suspend it, its player in another app
 * (`away`): the clock goes on meanwhile, and as the page is back each timer
 * overdue goes off once, the beats it missed let go, as browsers have it.
 * `pass` is time awake, and each timer then goes off `late` ms after it was
 * due. `skip` moves the clock alone and `ring` lets the overdue timers go
 * off, for a test that has something else come first, and `running` says how
 * many timers are set. With them the page's own awake.js, on that clock. */
import { loadModule } from './load-module.js';

export function suspendable({ late = 0 } = {}) {
  let now = 0, last = 0;
  const timers = new Map();
  const clear = id => { timers.delete(id); };
  const clock = { Date: { now: () => now }, setInterval: (fn, every) => { timers.set(++last, { at: now + every, every, fn }); return last; },
    setTimeout: (fn, ms = 0) => { timers.set(++last, { at: now + ms, fn }); return last; }, clearInterval: clear, clearTimeout: clear };
  const skip = ms => { now += ms; };
  const ring = () => {
    for (const [id, timer] of [...timers]) if (timer.at + late <= now && timers.has(id)) {
      if (timer.every) timer.at = now + timer.every; else timers.delete(id);
      timer.fn();
    }
  };
  const { awakeFor, deadline, watchAway } = loadModule('awake.js', { ...clock }, ['awakeFor', 'deadline', 'watchAway']);
  return { ...clock, awakeFor, deadline, watchAway, now: () => now, skip, ring, running: () => timers.size,
    pass(ms) { for (const end = now + ms; now < end;) { skip(Math.min(40, end - now)); ring(); } },
    away(ms) { skip(ms); ring(); } };
}
