/** Time counted only while the page is awake. A phone suspends the page, its
 * workers with it, while the player is in another app, and a timer overdue by
 * then goes off as they come back: it says nothing of a worker or a file. So
 * the clock is looked at every second, and a second that ends this late was
 * spent away. Timers always come a little late, and in a busy page more. */
const AWAY_MS = 5000;
const away = due => Date.now() - due > AWAY_MS;

/** Runs `over` once `ms`, whole seconds, have passed with the page awake. They
 * are counted one by one, so that a page away in the middle is seen as well:
 * the whole time then starts again. clearInterval stops it. */
export function deadline(ms, over) {
  let left = ms, due = Date.now() + 1000;
  const timer = setInterval(() => {
    left = away(due) ? ms : left - 1000;
    due = Date.now() + 1000;
    if (left > 0) return;
    clearInterval(timer);
    over();
  }, 1000);
  return timer;
}

/** Runs `over` once `ms`, whole seconds, have passed with the page awake: time
 * away counts for nothing, an overdue second as one, and what was counted
 * before it stands. clearInterval stops it. */
export function awakeFor(ms, over) {
  let left = ms;
  const timer = setInterval(() => {
    left -= 1000;
    if (left > 0) return;
    clearInterval(timer);
    over();
  }, 1000);
  return timer;
}

/** Watches for the page being away, from now until the function it answers is
 * called, which says whether it was. That looks at the clock too: what the
 * caller waited for can reach the page before its overdue timer goes off. */
export function watchAway() {
  let due = Date.now() + 1000, was = false;
  const look = () => { was ||= away(due); due = Date.now() + 1000; };
  const timer = setInterval(look, 1000);
  return () => { clearInterval(timer); look(); return was; };
}
