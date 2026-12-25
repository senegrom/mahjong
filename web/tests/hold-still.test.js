import test from 'node:test';
import assert from 'node:assert/strict';
import { holdStill } from '../src/lib/hold-still.js';

/** A page `tall` pixels high on a screen of 600, scrolled to `at`, and a node
 * `down` it: what the browser does of itself is that no page is scrolled past
 * its end. */
function page({ tall = 4000, at = 1500, down = 1700 } = {}) {
  const now = { tall, at, down, gone: false, scrolls: 0 }, clamped = y => Math.max(0, Math.min(y, now.tall - 600));
  globalThis.window = { innerHeight: 600, get scrollY() { return clamped(now.at); }, scrollTo({ top }) { now.at = clamped(top); now.scrolls++; } };
  const node = offset => ({ get isConnected() { return !now.gone; }, getBoundingClientRect: () => ({ top: now.down + offset - window.scrollY }) });
  return { now, node: node(0), other: node(300), onScreen: () => now.down - window.scrollY };
}

test('a node stays where it is on the screen as what stands above it comes or goes', async () => {
  const p = page();
  let held = holdStill(p.node); p.now.down += 67; p.now.tall += 67; await held;
  assert.equal(p.onScreen(), 200, 'a row drawn above it');
  held = holdStill(p.node); p.now.down -= 840; p.now.tall -= 840; await held;
  assert.equal(p.onScreen(), 200, 'the advice gone from above it');
  assert.equal(p.now.scrolls, 2);
});

test('so it does where the page gets too short for where it was scrolled, or another that moves alike is held for the same change', async () => {
  // At 2,371 of 3,861 pixels, 840 go: the browser scrolls back by itself, some of the way.
  const p = page({ tall: 3000, at: 2371, down: 2500 });
  const held = [holdStill(p.node), holdStill(p.other)];
  p.now.down -= 840; p.now.tall -= 840;
  await Promise.all(held);
  assert.equal(p.onScreen(), 129);
});

test('nothing is moved for a node that goes with the change, for none, for one below the screen, or for a change below it', async () => {
  const p = page();
  let held = holdStill(p.node); p.now.gone = true; p.now.down += 67; await held;
  await holdStill(null);
  p.now.gone = false;
  // What is read stands above it: the review's progress goes from in between.
  p.now.at = 1000; held = holdStill(p.node); p.now.down -= 67; await held;
  p.now.at = 1500;
  // A line under the palette, which the page is then moved to on purpose.
  held = holdStill(p.node); p.now.tall += 45; p.now.at += 30; await held;
  assert.deepEqual([p.now.scrolls, window.scrollY], [0, 1530]);
});
