import test from 'node:test';
import assert from 'node:assert/strict';
import { suspendable } from './fixtures/suspended-page.js';

// The clocks that count only the time the page is awake (awake.js), on a page
// whose time the test moves: `pass` awake, `away` suspended.

test('a page is said to have been away only where it was, however long it was watched, and also where that is asked before its overdue timer', () => {
  for (const late of [0, 900]) {
    const page = suspendable({ late }), absent = page.watchAway();
    page.pass(120000);
    assert.equal(absent(), false, `two minutes awake, timers ${late} ms late`);
  }
  const page = suspendable(), absent = page.watchAway();
  page.pass(3000); page.away(30000); page.pass(60000);
  assert.equal(absent(), true, 'a minute back');
  const early = suspendable(), asked = early.watchAway();
  early.pass(3000); early.skip(30000);
  assert.equal(asked(), true, 'an answer came before the timer went off');
});

test('a deadline starts again after an absence, and a wait goes on from where it was', () => {
  const page = suspendable(), over = [];
  page.deadline(20000, () => over.push('deadline')); page.awakeFor(20000, () => over.push('wait'));
  page.pass(15000); page.away(3600000);
  assert.deepEqual(over, []);
  page.pass(3000); assert.deepEqual(over, [], 'the absence counts as the second it began in');
  page.pass(2000); assert.deepEqual(over, ['wait']);
  page.pass(16000); assert.deepEqual(over, ['wait', 'deadline']);
  page.pass(60000); assert.deepEqual(over, ['wait', 'deadline'], 'each once');
});
