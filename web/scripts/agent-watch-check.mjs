/** Watch the actual production UI against decisions and hints from real WASM,
 * and with Trained AI in every seat, the network this page plays asked each
 * question it hesitates over again of the renamed game (renamed-requests.mjs). */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { atRest, browserChecks, launchChrome, openPanel, ownPress, underRing } from './browser-harness.mjs';
import init, { Game } from '../src/wasm/riichi.js';
import { WatchSession } from '../src/lib/watch-session.js';
import { SETTINGS_KEY } from '../src/lib/session.js';
import { analyzeDiscards, unseenTileCounts, waitsLeft } from '../src/lib/ui.js';
import { tileWords } from '../src/lib/tiles.js';
import { playerNames } from '../src/lib/game-log.js';
import { createFixtureHandler } from './static-fixture-server.mjs';
import { renamedRequests, watchRenamedRequests } from './renamed-requests.mjs';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });
const web = fileURLToPath(new URL('../', import.meta.url)), output = resolve(web, 'test-results');
const server = createServer(createFixtureHandler({ root: resolve(web, 'dist'), publicRoot: resolve(web, 'public') }));
const { check, openContext, report } = browserChecks();
let browser;
const builtin = async (engine, agent) => ({ choice: engine.agent_pick(agent), choices: engine.agent_choices() });
// The controls' button, which plays the next choice or deals the next hand,
// while it takes a press: it keeps focus as the agents think, so it is not
// disabled then, only said to be.
const NEXT = '.watch-controls > button', ready = `${NEXT}:not(:disabled, [aria-disabled="true"])`;

/** Agent watch, its first game started with Club in every seat from this
 * seed. A page is touchable below 600 pixels unless `touch` says otherwise. */
async function open(seed, width = 1100, { height = 900, touch = width < 600 } = {}) {
  const page = await (await openContext(browser)).newPage(); page.problems = [];
  page.on('pageerror', error => page.problems.push(error.message));
  await page.setViewport({ width, height, deviceScaleFactor: 1, hasTouch: touch });
  await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
  // A saved file is kept in the page, name and text, rather than downloaded.
  await page.evaluateOnNewDocument(() => {
    const blobs = new Map(), create = URL.createObjectURL.bind(URL);
    URL.createObjectURL = object => { const url = create(object); blobs.set(url, object); return url; };
    window.savedFiles = [];
    HTMLAnchorElement.prototype.click = function () {
      const file = { name: this.download, text: null }; window.savedFiles.push(file);
      void blobs.get(this.href)?.text().then(text => { file.text = text; });
    };
  });
  await page.evaluateOnNewDocument(key => localStorage.setItem(key, JSON.stringify({ version: 2, difficulty: 'club', hints: true })), SETTINGS_KEY);
  await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/?mode=watch`, { waitUntil: 'networkidle0' });
  await page.waitForSelector('.watch-setup .primary:not(:disabled)');
  for (const label of ['Followed agent', 'Right', 'Opposite', 'Left']) await page.select(`select[aria-label="${label}"]`, 'club');
  await page.evaluate(value => { Date.now = () => value; }, seed);
  await page.click('.watch-setup .primary');
  await page.waitForSelector('.weight-row.best .choice-action:not(:disabled)');
  return page;
}

/** Agent watch, its first game started from this seed with Trained AI in
 * every seat: the followed agent's adviser and the three it plays against,
 * all asking the network this page plays, each question watched as it is
 * asked (renamed-requests.mjs). Waits for the network and the adviser's
 * first answer. */
async function openTrained(seed) {
  const page = await (await openContext(browser)).newPage(); page.problems = [];
  page.on('pageerror', error => page.problems.push(error.message));
  await page.setViewport({ width: 1100, height: 900, deviceScaleFactor: 1 });
  await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
  await watchRenamedRequests(page);
  await page.evaluateOnNewDocument(key => {
    localStorage.setItem(key, JSON.stringify({ version: 2, difficulty: 'club', hints: true }));
    const NativeWorker = window.Worker;
    window.Worker = class extends NativeWorker {
      constructor(...args) {
        super(...args);
        this.addEventListener('message', ({ data }) => window.renamedRequests.answered(data));
      }
      postMessage(data, ...rest) {
        window.renamedRequests.posted(data);
        super.postMessage(data, ...rest);
      }
    };
  }, SETTINGS_KEY);
  await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/?mode=watch`, { waitUntil: 'networkidle0' });
  await page.waitForSelector('select[aria-label="Followed agent"] option[value="full"]:not(:disabled)', { timeout: 60000 });
  for (const label of ['Followed agent', 'Right', 'Opposite', 'Left']) await page.select(`select[aria-label="${label}"]`, 'full');
  await page.evaluate(value => { Date.now = () => value; }, seed);
  await page.click('.watch-setup .primary');
  await page.waitForSelector('.weight-row.best .choice-action:not(:disabled)', { timeout: 180000 });
  return page;
}

async function assertHints(page, watch) {
  const view = watch.match.view, counts = unseenTileCounts(view);
  const hints = new Map(watch.analysis.choices.filter(c => c.kind === 'discard').map(c => [c.tile, watch.match.engine.discard_hint(c.tile)]));
  const actual = await page.$$eval('.followed .hand-tile', elements => elements.map(element => {
    const tile = element.querySelector('button');
    return { tile: tile.dataset.tile, readiness: tile.dataset.readiness ?? null,
      dora: tile.classList.contains('dora'), count: Number(element.querySelector('.copy-count')?.textContent ?? -1),
      ring: getComputedStyle(tile).getPropertyValue('--ring').trim() };
  }));
  assert.equal(actual.length, view.seats[0].hand.length + Number(Boolean(view.seats[0].drawn)));
  for (const item of actual) {
    const shanten = hints.get(item.tile)?.shanten;
    assert.equal(item.readiness, shanten === 0 ? 'ready' : shanten === 1 ? 'one-away' : null, item.tile);
    assert.equal(item.count, counts.get(item.tile), `unseen copies of ${item.tile}`);
    assert.equal(item.dora, view.dora_types.includes(item.tile));
    if (item.dora) assert.match(item.ring, /#e2453d/);
  }
  assert.deepEqual(page.problems, []);
}

// Every seat's discard row carries the engine's record of each discard:
// thrown straight from the draw (a darker face) and claimed (a dark green border),
// to the eye and in the tile's name. Returns those records, row by row.
async function assertMarks(page, watch) {
  const expected = watch.match.view.seats.map(seat => seat.discards.map(discard => [Boolean(discard.drawn), discard.claimed]));
  const shown = await page.$$eval('.watch-table .pool', pools => pools.map(pool => [...pool.querySelectorAll('.tile')].map(tile => {
    const label = tile.getAttribute('aria-label');
    return { marks: [tile.classList.contains('from-draw'), tile.classList.contains('claimed')],
      words: [label.includes('discarded from the draw'), label.includes(', claimed')] };
  })));
  assert.deepEqual(shown.map(row => row.map(tile => tile.marks)), expected);
  for (const tile of shown.flat()) assert.deepEqual(tile.words, tile.marks);
  return expected;
}

/** Plays the watched game on, as fast as the page answers, to its first
 * hand's result, which takes focus a frame after it is drawn. */
async function toFirstResult(page) {
  await page.evaluate(async ready => {
    for (const started = performance.now(); !document.querySelector('.agent-watch .screen');) {
      if (performance.now() - started > 60000) throw new Error('the first hand does not end');
      document.querySelector(ready)?.click();
      await new Promise(done => setTimeout(done, 1));
    }
  }, ready);
  await page.waitForFunction(() => document.activeElement?.matches('.agent-watch .screen'));
}

/** Presses the controls' button so often, each time once the page has answered
 * the press before, as fast as it does. */
const pressNext = (page, count) => page.evaluate(async (count, ready) => {
  const button = () => document.querySelector(ready);
  const shown = () => [document.querySelector('.watch-round')?.textContent, document.querySelectorAll('.watch-table .pool .tile').length,
    document.querySelector('.agent-watch > details:last-of-type > summary')?.textContent, Boolean(document.querySelector('.agent-watch .screen'))].join('|');
  const until = test => new Promise((done, fail) => {
    const started = performance.now();
    const look = () => { if (test()) done(); else if (performance.now() - started > 10000) fail(new Error(`the watch stopped at ${shown()}`)); else setTimeout(look, 1); };
    look();
  });
  for (let n = 0; n < count; n++) {
    await until(button);
    const before = shown();
    button().click();
    await until(() => shown() !== before && button());
  }
}, count, ready);

// The page has caught up with this copy once it shows the same wall and the
// same discards, and is waiting on the next choice or showing the hand's
// result. A pass can add no line to the history.
function caughtUp(page, watch) {
  const view = watch.match.view;
  return page.waitForFunction(({ wall, discards, over }) =>
    document.querySelector('.watch-round span')?.textContent.startsWith(`${wall} tile${wall === 1 ? '' : 's'} left`)
      && document.querySelectorAll('.watch-table .pool .tile').length === discards
      && Boolean(document.querySelector(over ? '.agent-watch .screen' : '.weight-row.best .choice-action:not(:disabled)')),
  {}, { wall: view.wall, discards: view.seats.reduce((sum, seat) => sum + seat.discards.length, 0), over: view.phase === 'over' });
}

try {
  await mkdir(output, { recursive: true });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  browser = await launchChrome();

  await check('watch combines blue recommendations with gold/silver hints and confirms alternative moves', async () => {
    const watch = new WatchSession(Game, 31, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    try {
      await watch.prepare();
      const page = await open(31);
      await assertHints(page, watch);
      // Each opponent stands on the side it is called by, as at Play's table.
      const seats = await page.$$eval('.watch-table section', els => els.map(el => ({ name: el.querySelector('header strong').textContent.split(' ·')[0],
        left: el.getBoundingClientRect().left, top: el.getBoundingClientRect().top })));
      assert.deepEqual(seats.slice(1).sort((a, b) => a.left - b.left).map(seat => seat.name), ['Left', 'Opposite', 'Right']);
      assert.equal(new Set(seats.slice(1).map(seat => seat.top)).size, 1, 'in one row under the followed agent');
      assert.ok(await page.$('.followed [data-readiness="ready"]'));
      assert.ok(await page.$('.followed [data-readiness="one-away"]'));
      assert.equal(await page.$eval('.weight-row.best', el => getComputedStyle(el).borderColor), 'rgb(78, 163, 255)');
      const selected = await page.$$eval('.followed .hand button.selected', els => els.map(el => ({
        tile: el.dataset.tile, ring: getComputedStyle(el).getPropertyValue('--ring'), readiness: el.dataset.readiness,
      })));
      assert.equal(selected.length, 1);
      assert.equal(selected[0].tile, watch.analysis.choice.tile);
      assert.equal(selected[0].readiness, 'ready');
      assert.match(selected[0].ring, /#4ea3ff/);
      const alternative = watch.analysis.choices.find(c => c.kind === 'discard' && c.tile !== watch.analysis.choice.tile);
      const selector = `.weight-row[data-choice=${JSON.stringify(alternative.label)}] .choice-action`;
      // A row's button is called by what the row shows. A built-in agent has
      // no weights, so that is the move, and for its own that it chose it.
      assert.equal(await page.$eval(selector, button => button.getAttribute('aria-label')), `Play: ${alternative.label}`);
      assert.equal(await page.$eval('.weight-row.best .choice-action', button => button.getAttribute('aria-label')),
        `Play: ${watch.analysis.choice.label}, agent choice`);
      const before = await page.$eval('.followed', el => el.textContent);
      // A double click asks once: on the result's Next hand its second press
      // lands on the next hand's choices.
      const questions = [], refuse = dialog => { questions.push(dialog.message()); void dialog.dismiss(); };
      page.on('dialog', refuse);
      await page.click(selector, { count: 2 });
      assert.deepEqual(questions, [`Play "${alternative.label}" for the followed agent?`]);
      assert.equal(await page.$eval('.followed', el => el.textContent), before);
      page.off('dialog', refuse);
      await ownPress();
      page.once('dialog', dialog => dialog.accept());
      await page.click(selector);
      await watch.choose(alternative, watch.analysis);
      await page.waitForFunction(() => document.querySelectorAll('.followed .pool .tile').length > 0
        && document.querySelector('.weight-row.best .choice-action:not(:disabled)'));
      assert.equal((await page.$eval('.followed .pool .tile', el => el.getAttribute('aria-label'))).split(',')[0], tileWords(alternative.tile));
      await assertHints(page, watch);
      await assertMarks(page, watch);
      await page.screenshot({ path: resolve(output, 'agent-watch-desktop.png'), fullPage: true });
    } finally { watch.dispose(); }
  });

  await check('a press on the ringed tile declares the riichi the followed agent chose on it', async () => {
    const watch = new WatchSession(Game, 31, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    try {
      await watch.prepare();
      const { choice } = watch.analysis;
      assert.equal(choice.kind, 'riichi', 'the fixture\'s first choice is a riichi');
      const page = await open(31), questions = [], ringed = '.followed .hand button.selected';
      page.on('dialog', dialog => { questions.push(dialog.message()); void (questions.length === 1 ? dialog.dismiss() : dialog.accept()); });
      assert.equal(await page.$eval(ringed, el => el.dataset.tile), choice.tile);
      const before = await page.$eval('.followed', el => el.textContent);
      await page.click(ringed);
      assert.equal(await page.$eval('.followed', el => el.textContent), before, 'refused, nothing is played');
      await ownPress();
      await page.click(ringed);
      await watch.choose(choice, watch.analysis);
      await caughtUp(page, watch);
      assert.deepEqual(questions, Array(2).fill(`Play "${choice.label}" for the followed agent?`));
      assert.equal(await page.$eval('.followed .pool .tile', el => el.classList.contains('rotated')), true, 'the declaration lies sideways');
      assert.match(await page.$eval('.followed header', el => el.textContent), /· Riichi\s*$/);
      assert.deepEqual(page.problems, []);
    } finally { watch.dispose(); }
  });

  await check('watch asks Trained AI, for its seats and its adviser, each question it hesitates over again of the renamed game, which is the renamed game', async () => {
    // Played on by the controls' button, the followed agent's choice each
    // time, through the first deal or so: every question a trained seat or
    // the adviser asks is watched, and one Trained AI hesitates over must be
    // followed at once by its renamed game, its moves renamed.
    const page = await openTrained(31);
    // The table as it stands: the wall, the discards and whether a hand's
    // result is up, one of which every press changes.
    const table = await page.evaluateHandle(() => () => [document.querySelector('.watch-round span')?.textContent,
      document.querySelectorAll('.watch-table .pool .tile').length, Boolean(document.querySelector('.agent-watch .screen'))].join('|'));
    let seen = await renamedRequests(page);
    for (let step = 0; step < 40 && seen.checked < 3; step++) {
      const before = await table.evaluate(table => table());
      await page.click('.watch-controls > button');
      // Until the table has moved and the followed agent is advised again,
      // or the hand's result is up; or a failure is said.
      await page.waitForFunction((table, before, ready) =>
        Boolean(document.querySelector('[role="alert"]')) || (table() !== before && Boolean(document.querySelector(ready))
          && Boolean(document.querySelector('.weight-row.best .choice-action:not(:disabled)') || document.querySelector('.agent-watch .screen'))),
      { timeout: 60000 }, table, before, ready);
      assert.equal(await page.$eval('[role="alert"]', el => el.textContent).catch(() => null), null, 'the watch goes on');
      seen = await renamedRequests(page);
    }
    assert.deepEqual(seen.faults, [], 'every question asked again is the renamed game of its own');
    assert.equal(seen.awaited, false, 'no question that hesitated waits for its renamed game');
    assert.ok(seen.checked >= 3, `questions asked again of the renamed game: ${seen.checked}`);
    assert.deepEqual(page.problems, []);
  });

  await check('mobile watch shows dora and copy counts, respects the hint setting, and separates opponent melds', async () => {
    const watch = new WatchSession(Game, 15, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    try {
      await watch.prepare();
      const page = await open(15, 360);
      await assertHints(page, watch);
      assert.ok(await page.$('.followed .hand .dora'));
      // The setup folded as the game started. Opened again, to choose the
      // next game's agents, it stays open while this game plays on: it used
      // to shut at every move.
      assert.equal(await page.$eval('.watch-setup', setup => setup.open), false);
      await page.click('.watch-setup > summary');
      for (let turn = 0; turn < 5; turn++) {
        const history = await page.$eval('.agent-watch > details:last-child > summary', el => el.textContent);
        await page.click('.watch-controls > button');
        await watch.step();
        await page.waitForFunction(previous => document.querySelector('.agent-watch > details:last-child > summary').textContent !== previous
          && document.querySelector('.weight-row.best .choice-action:not(:disabled)'), {}, history);
      }
      assert.equal(await page.$eval('.watch-setup', setup => setup.open), true, 'the setup stays open through the moves');
      await page.click('.watch-setup > summary');
      await assertHints(page, watch);
      const marks = (await assertMarks(page, watch)).flat();
      assert.ok(marks.some(([drawn]) => drawn) && marks.some(([, claimed]) => claimed),
        `the fixture must hold a discard from the draw and a claimed one: ${JSON.stringify(marks)}`);
      const gaps = await page.$$eval('.watch-table section:not(.followed) .melds', elements => elements.map(el =>
        el.getBoundingClientRect().top - el.previousElementSibling.getBoundingClientRect().bottom));
      assert.ok(gaps.length > 0, 'fixture must contain an opponent call');
      assert.ok(gaps.every(gap => gap >= 8));
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'no horizontal overflow');
      const tops = await page.$$eval('.watch-table section', els => els.map(el => el.getBoundingClientRect().top));
      assert.deepEqual(tops, [...tops].sort((a, b) => a - b), 'the seats stand one under the other, in the order of play');
      assert.equal(new Set(tops).size, 4);
      await page.screenshot({ path: resolve(output, 'agent-watch-mobile.png'), fullPage: true });
      // Dispatch the actual control even when the mobile settings drawer is closed.
      await page.evaluate(() => [...document.querySelectorAll('.option-fields label')]
        .find(el => el.textContent.includes('Hints and markings')).querySelector('input').click());
      await page.waitForFunction(() => !document.querySelector('.followed .copy-count'));
      assert.equal(await page.$('.followed [data-readiness]'), null);
      assert.equal(await page.$('.followed .hand .dora'), null);
      assert.equal(await page.$eval('.weight-row.best', el => getComputedStyle(el).borderColor), 'rgb(78, 163, 255)');
      assert.deepEqual(page.problems, []);
    } finally { watch.dispose(); }
  });

  await check('on a phone the advised tile of the second row covers no number of the first', async () => {
    const page = await open(11, 390);
    assert.deepEqual(await underRing(page, '.followed .hand'), { row: 1, numbers: 0 });
    assert.deepEqual(page.problems, []);
  });

  await check('watch saves its game from East 1 once a hand is over, and never the hand being played', async () => {
    const watch = new WatchSession(Game, 23, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    try {
      await watch.prepare();
      const page = await open(23);
      const button = () => page.$eval('.watch-controls [data-save-game]', el => ({ disabled: el.disabled, text: el.textContent.trim() }));
      // The page and this copy play the same hand move for move.
      for (let turn = 0; watch.match.view.phase !== 'over'; turn++) {
        assert.ok(turn < 150, 'the first hand ends');
        assert.deepEqual(await button(), { disabled: true, text: 'Save game so far' });
        await page.click('.watch-controls > button');
        await watch.step();
        await caughtUp(page, watch);
      }
      await page.waitForSelector('.agent-watch .screen [data-save-game]');
      assert.deepEqual(await button(), { disabled: false, text: 'Save game so far (1 finished hand)' });
      const labels = ['Followed agent', 'Right', 'Opposite', 'Left'].map(position => `${position} (Club)`);
      const expected = watch.match.engine.game_log(playerNames(watch.match.view, labels)) + '\n';
      const saveFrom = async selector => {
        const count = await page.evaluate(() => window.savedFiles.length);
        await page.click(selector);
        await page.waitForFunction(n => window.savedFiles.length > n && window.savedFiles.at(-1).text !== null, {}, count);
        const file = await page.evaluate(() => window.savedFiles.at(-1));
        assert.match(file.name, /^riichi-game-\d{4}-\d{2}-\d{2}-\d{6}\.mjai\.jsonl$/);
        return file.text;
      };
      assert.equal(await saveFrom('.watch-controls [data-save-game]'), expected);
      assert.equal(await saveFrom('.agent-watch .screen [data-save-game]'), expected);
      const events = expected.trimEnd().split('\n').map(line => JSON.parse(line));
      assert.deepEqual(events.map(event => event.type).filter(type => ['start_game', 'start_kyoku', 'end_kyoku', 'end_game'].includes(type)),
        ['start_game', 'start_kyoku', 'end_kyoku']);
      assert.equal(events[0].names[watch.match.view.seats[0].player], 'Followed agent (Club)');
      const deal = events[1];
      assert.deepEqual([deal.bakaze, deal.kyoku, deal.honba, deal.oya], ['E', 1, 0, 0]);
      // Dealing on puts the next hand on the table and keeps it out.
      await page.click('.watch-controls > button');
      await watch.step();
      await caughtUp(page, watch);
      assert.deepEqual(await button(), { disabled: false, text: 'Save game so far (1 finished hand)' });
      assert.equal(await saveFrom('.watch-controls [data-save-game]'), expected);
      await page.screenshot({ path: resolve(output, 'agent-watch-export.png'), fullPage: true });
      assert.deepEqual(page.problems, []);
    } finally { watch.dispose(); }
  });

  // A first hand with all of it: calls, a riichi, a followed agent that is
  // furiten as it plays and still as the hand ends, and a wait of which no
  // tile is left.
  await check('watch says what it waits for, the round, the tile a call answers, furiten and a wait with none left, as Play says them', async () => {
    const watch = new WatchSession(Game, 189, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    const names = { east: 'East', south: 'South', west: 'West', north: 'North' }, met = { offered: 0, furiten: 0, none: 0, bet: 0, complete: 0 };
    try {
      await watch.prepare();
      const page = await open(189);
      const text = await page.evaluateHandle(() => selector => [...document.querySelectorAll(selector)].map(el => el.textContent.replace(/\s+/g, ' ').trim()));
      const words = selector => text.evaluate((text, selector) => text(selector), selector);
      for (let turn = 0; ; turn++) {
        assert.ok(turn < 60, 'the first hand ends');
        const view = watch.match.view, over = view.phase === 'over', where = `at press ${turn}`;
        // Nothing moves until its button is pressed, and it says so.
        assert.deepEqual(await words('.watch-said'), [over ? '' : 'Paused before the followed agent’s next choice.'], where);
        const bets = view.riichi_sticks;
        assert.deepEqual(await words('.watch-round > *'), [`${names[view.round]} ${view.kyoku}`,
          `${view.wall} tile${view.wall === 1 ? '' : 's'} left · ${view.counters} honba · ${bets} riichi bet${bets === 1 ? '' : 's'}`, 'Dora indicators'], where);
        assert.equal(await page.$eval('.watch-round', el => getComputedStyle(el).textTransform), 'none');
        const offered = !over && view.phase === 'call';
        assert.deepEqual(await words('.agent-watch .offered'), offered ? [`${names[view.pending_from]} discarded the ${tileWords(view.pending_discard)}`] : [], where);
        const furiten = !over && view.furiten;
        assert.equal((await words('.hand-hints')).join().includes('Furiten · no ron'), furiten, where);
        assert.doesNotMatch((await words('.hand-hints')).join(), /self-draw wins only/);
        const advised = view.phase === 'act' ? analyzeDiscards(watch.match.engine, watch.analysis.choices).get(watch.analysis.choice.tile) : null;
        // A hand that has won, or can, waits for nothing.
        const complete = !advised && view.shanten < 0, left = complete ? [] : advised?.waits_left ?? waitsLeft(view, unseenTileCounts(view));
        const shown = await page.$$eval('.hand-hints .wait [role="img"]:last-child', els => els.map(el => [Number(el.textContent), el.classList.contains('none')]));
        assert.deepEqual(shown, left.map(count => [count, count === 0]), where);
        for (const [kind, seen] of Object.entries({ offered, furiten, none: left.includes(0), bet: bets === 1, complete })) met[kind] += seen;
        if (over) break;
        await page.click(NEXT);
        await watch.step();
        await caughtUp(page, watch);
      }
      assert.ok(watch.match.view.furiten && Object.values(met).every(Boolean), `the fixture holds each: ${JSON.stringify(met)}`);
      assert.deepEqual(page.problems, []);
    } finally { watch.dispose(); }
  });

  await check('watch calls the followed agent by that name on the result, and a draw keeps the riichi bets note', async () => {
    // This game's first hand ends in an exhaustive draw with riichi bets
    // left on the table for the next winner.
    const watch = new WatchSession(Game, 7, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    try {
      await watch.prepare();
      const page = await open(7);
      for (let turn = 0; watch.match.view.phase !== 'over'; turn++) {
        assert.ok(turn < 150, 'the first hand ends');
        await page.click('.watch-controls > button');
        await watch.step();
        await caughtUp(page, watch);
      }
      const { outcome, riichi_sticks: bets, seats } = watch.match.view, hands = watch.match.tenpaiHands;
      assert.equal(outcome.kind, 'draw', 'the fixture must end in a draw');
      assert.ok(bets > 0, 'the fixture must leave riichi bets on the table');
      assert.ok(hands.length > 1 && hands.some(hand => hand.seat === seats[0].seat), 'the followed agent and another must be waiting');
      // Every waiting hand is laid open, the followed agent's by its name.
      const names = { east: 'East', south: 'South', west: 'West', north: 'North' };
      assert.deepEqual(await page.$$eval('.agent-watch [data-open-hand]', els => els.map(el => ({ name: el.querySelector('h3').textContent,
        hand: [...el.querySelector('.tiles').children].filter(child => child.matches('.tile')).map(tile => tile.dataset.tile) }))),
      hands.map(({ seat, hand }) => ({ name: seat === seats[0].seat ? 'Followed agent' : names[seat], hand })));
      // And the numbers under the followed hand count them as seen.
      const seen = unseenTileCounts(watch.match.view, hands), unopened = unseenTileCounts(watch.match.view);
      const numbers = await page.$$eval('.followed .hand-tile', els => els.map(el => [el.querySelector('.tile').dataset.tile, Number(el.querySelector('.copy-count').textContent)]));
      assert.deepEqual(numbers, numbers.map(([tile]) => [tile, seen.get(tile)]));
      assert.ok(numbers.some(([tile]) => seen.get(tile) !== unopened.get(tile)), 'the fixture must hold a tile that lies in another open hand');
      const shown = await page.$eval('.agent-watch .screen', el => ({ text: el.textContent,
        first: el.querySelector('.changes tbody th').textContent.trim() }));
      assert.equal(shown.first, 'Followed agent');
      assert.doesNotMatch(shown.text, /\bYou\b/);
      assert.ok(shown.text.includes(`${bets} riichi bet${bets > 1 ? 's stay' : ' stays'} on the table for the next winner.`), shown.text);
      await page.screenshot({ path: resolve(output, 'agent-watch-draw.png'), fullPage: true });
      assert.deepEqual(page.problems, []);
    } finally { watch.dispose(); }
  });

  await check('a hand after the first is played on the screen, controls, round and followed hand', async () => {
    // Where the result is no sheet, the page has gone down to it by then.
    for (const [width, height] of [[1366, 650], [1080, 740], [844, 390]]) {
      const page = await open(23, width, { height, touch: width < 1300 });
      await toFirstResult(page);
      await page.$eval('.agent-watch .screen .buttons .primary', button => button.click());
      const where = () => page.evaluate(ready => {
        const box = query => document.querySelector(query)?.getBoundingClientRect(), bar = document.querySelector('.bar');
        const roof = getComputedStyle(bar).position === 'sticky' ? bar.getBoundingClientRect().bottom : 0;
        return { result: Boolean(document.querySelector('.agent-watch .screen')), waiting: !document.querySelector(ready),
          top: Math.round(box('.watch-controls').top - roof), round: Math.round(box('.watch-round').top - roof), foot: Math.round(innerHeight - box('.agent-watch .hand').bottom) };
      }, ready);
      let now;
      for (const started = Date.now(); Date.now() - started < 15000; await new Promise(done => setTimeout(done, 50))) {
        now = await where();
        if (!now.result && !now.waiting && now.top >= 0 && now.foot >= 0) break;
      }
      assert.ok(!now.result && now.top >= 0 && now.round >= 0 && now.foot >= 0, `${width}x${height}: ${JSON.stringify(now)}`);
      assert.deepEqual(page.problems, []);
    }
  });

  // By keyboard alone: the button that plays the next choice keeps focus
  // through every press of it, and each other press that goes or is disabled
  // as it acts hands focus on to it. Enter held down plays one move.
  await check('in watch a keyboard\'s focus stays with the button that plays the next choice, and Enter held down plays one move', async () => {
    const page = await open(23);
    const focused = async where => assert.equal(await page.waitForFunction(ready => document.activeElement?.matches(ready), { timeout: 5000 }, ready).then(() => 'the button',
      () => page.evaluate(() => (document.activeElement === document.body ? 'the page' : document.activeElement?.outerHTML.slice(0, 80)))), 'the button', where);
    page.on('dialog', dialog => dialog.accept());
    await page.click('.watch-setup > summary');
    await page.focus('.watch-setup .primary'); await page.keyboard.press('Enter'); await focused('Start a new watched game');
    for (let move = 0; move < 3; move++) { await page.keyboard.press('Enter'); await focused(`Play this choice, press ${move + 1}`); }
    // The key goes down once and repeats: one move.
    const watch = new WatchSession(Game, 23, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    let hand = 0;
    try {
      await watch.prepare();
      for (; hand < 4; hand++) await watch.step();
      for (let press = 0; press < 12; press++) await page.keyboard.down('Enter');
      await page.keyboard.up('Enter');
      await caughtUp(page, watch);
      // How many presses the first hand takes, for the look at Auto play.
      for (; watch.match.view.phase !== 'over'; hand++) await watch.step();
    } finally { watch.dispose(); }
    // The list of moves lies below the table, and in a window zoomed to a
    // phone's width the button far above it, also while the list is gone as
    // the agents think: the page goes back to it, ring and all, clear of the
    // game's bar.
    await page.setViewport({ width: 320, height: 568, deviceScaleFactor: 1 });
    await page.waitForFunction(() => innerWidth === 320); await atRest(page);
    await (await page.$$('.weight-row .choice-action')).at(-1).focus();
    assert.ok(await page.$eval(NEXT, el => el.getBoundingClientRect().bottom) <= 0, 'the button is above the screen');
    await page.keyboard.press('Enter'); await focused('a move chosen from the list'); await atRest(page);
    assert.deepEqual(await page.$eval(NEXT, el => {
      const style = getComputedStyle(el), reach = parseFloat(style.outlineOffset) + parseFloat(style.outlineWidth), box = el.getBoundingClientRect();
      return [el.matches(':focus-visible'), box.top - reach >= document.querySelector('.bar').getBoundingClientRect().bottom, box.bottom + reach <= innerHeight];
    }), [true, true, true], 'its ring is on the screen once it has focus');
    await page.setViewport({ width: 1100, height: 900, deviceScaleFactor: 1 });
    await toFirstResult(page);
    await page.focus('.agent-watch .screen .buttons .primary'); await page.keyboard.press('Enter'); await focused('the result\'s Next hand');
    assert.deepEqual(page.problems, []);
    // Auto play that deals over a hand's result by itself leaves focus where
    // the watcher has it, on the box that stops it.
    const auto = await open(23), box = '.watch-controls input[type=checkbox]';
    await pressNext(auto, hand - 1);
    await auto.evaluate(box => {
      const pace = document.querySelector('.watch-controls select');
      pace.value = '700'; pace.dispatchEvent(new Event('change', { bubbles: true })); document.querySelectorAll(box)[1].click();
    }, box);
    await auto.focus(box); await auto.keyboard.press('Space');
    const onBox = () => auto.evaluate(box => document.activeElement === document.querySelector(box), box);
    await auto.waitForSelector('.agent-watch .screen', { timeout: 10000 });
    await auto.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(done)))));
    assert.equal(await onBox(), true, 'as the result comes');
    await auto.waitForFunction(() => !document.querySelector('.agent-watch .screen'), { timeout: 10000 });
    assert.equal(await onBox(), true, 'and as the next hand is dealt over it');
    assert.deepEqual(auto.problems, []);
  });

  // Nothing keeps a watched game, so what would end one asks first: a mode's
  // button, on the smallest phones the settings' menu of modes, and a new one.
  await check('a watched game that has begun ends for another mode or a new game only once the watcher agrees', async () => {
    for (const [width, height] of [[1100, 900], [320, 568]]) {
      const page = await open(23, width, { height }), asked = [], where = `at ${width}x${height}`, menu = '.compact-mode-selector select';
      let agree = false;
      page.on('dialog', dialog => { asked.push(dialog.message()); void (agree ? dialog.accept() : dialog.dismiss()); });
      const leave = async () => {
        if (width > 400) return page.click('.game-modes button[aria-label="Physical agent play"]');
        await page.click('.settings-trigger'); await page.waitForSelector('.settings-dialog[open]');
        await page.select(menu, 'physical');
      };
      const table = () => page.$eval('.watch-round', el => el.textContent);
      await pressNext(page, 3);
      const before = await table();
      await leave();
      assert.deepEqual([asked.splice(0), await table()], [['End this watched game?'], before], `the mode stays ${where}`);
      if (width < 400) { assert.equal(await page.$eval(menu, el => el.value), 'watch', 'and the menu says so'); await page.click('[data-close-settings]'); }
      await page.click('.watch-setup > summary'); await page.click('.watch-setup .primary');
      assert.deepEqual([asked.splice(0), await table()], [['End this watched game?'], before], `no new game is dealt ${where}`);
      agree = true;
      await leave(); await page.waitForSelector('.physical-play');
      assert.equal(asked.length, 1);
      assert.deepEqual(page.problems, []);
    }
  });

  await check('on a phone a tap on the page above a watched hand\'s result puts the result aside, and the watched game goes on', async () => {
    const page = await open(23, 390, { height: 844 });
    await toFirstResult(page);
    // Where the modes' buttons lie, which would leave Watch and end its game.
    await page.evaluate(() => scrollTo(0, 0));
    const [x, y] = await page.$eval('.game-modes button', el => { const box = el.getBoundingClientRect(); return [box.left + box.width / 2, box.top + 3]; });
    assert.equal(await page.evaluate((x, y) => document.elementFromPoint(x, y).className.split(' ')[0], x, y), 'shade');
    await page.touchscreen.tap(x, y);
    await page.waitForFunction(() => document.activeElement?.matches('.result-chip'), { timeout: 5000 });
    assert.deepEqual(await page.evaluate(() => [Boolean(document.querySelector('.watch-table')), document.querySelector('.watch-controls > button').textContent.trim()]), [true, 'Next hand']);
    assert.deepEqual(page.problems, []);
  });

  // Next hand on a watched game's last hand brings the standings in place of
  // another deal: the result's own button goes for the Final hand caption,
  // and the controls' button is no longer to be pressed. So focus goes on to
  // the standings' heading, which says where the followed agent finished,
  // rather than to the page, as in Play, and the page goes with it, however
  // the game ended: the heading in view, clear of the game's bar and, on a
  // phone, of the result's chip, and with it every place and Play again. On a
  // phone the result, a sheet over the standings, steps aside, and its chip,
  // after the standings' buttons, brings it back with focus.
  {
    // How many presses of the controls' button bring the game to its last
    // hand's result, counted on a copy that plays the same game.
    const copy = new WatchSession(Game, 23, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    let steps = 0;
    try {
      await copy.prepare();
      while (!copy.match.over) { assert.ok(await copy.step()); steps++; }
    } finally { copy.dispose(); }
    // The controls' button plays the followed agent's choices and deals the
    // hands, pressed here as fast as the page answers, up to the last hand's
    // result.
    const toLastHand = async page => {
      await pressNext(page, steps - 1);
      await page.waitForSelector('.agent-watch .screen .buttons .primary');
      // The result scrolls itself into view and takes focus a frame after it
      // mounts (ScoreScreen's reveal); nothing is measured before it has, or
      // that scroll could move the button between the check and the press.
      await page.waitForFunction(() => document.activeElement?.matches('.agent-watch .screen'));
    };
    const focusOn = page => page.evaluate(() => {
      const active = document.activeElement;
      return active?.matches('.standings h2') ? 'the standings' : active?.matches('.agent-watch .screen') ? 'the result'
        : active?.matches('.result-chip') ? 'the chip' : !active || active === document.body ? 'the page' : active.outerHTML.slice(0, 80);
    });
    const settle = page => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    // In view, and not under the result's chip, the result or the game's bar.
    const uncovered = handle => handle.evaluate(el => {
      const box = el.getBoundingClientRect(), hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
      return box.top >= 0 && box.bottom <= innerHeight && Boolean(hit) && (hit === el || el.contains(hit));
    });
    const ringInView = handle => handle.evaluate(el => {
      const style = getComputedStyle(el), reach = parseFloat(style.outlineOffset) + parseFloat(style.outlineWidth), box = el.getBoundingClientRect();
      return el.matches(':focus-visible') && style.outlineStyle !== 'none' && box.top - reach >= 0 && box.bottom + reach <= innerHeight;
    });
    const sheetShown = page => page.$eval('.agent-watch .screen', el => getComputedStyle(el).display !== 'none');
    const placesInView = async (page, where) => {
      for (const row of await page.$$('.standings tbody tr td:last-child')) assert.ok(await uncovered(row), `every place is in view ${where}`);
      assert.ok(await uncovered(await page.$('.standings .buttons .primary')), `and Play again ${where}`);
    };
    await check('Next hand on a watched game\'s last hand hands focus to the standings and brings them into view, whoever pressed it', async () => {
      // On a phone the controls' button lies under the result's sheet, where
      // only a keyboard reaches it.
      for (const [pressed, width, height, how] of [['result', 1100, 900, 'keyboard'], ['result', 1100, 900, 'mouse'], ['result', 1100, 900, 'touch'],
        ['controls', 1100, 900, 'keyboard'], ['controls', 1100, 900, 'mouse'], ['controls', 1100, 900, 'touch'],
        ['result', 844, 390, 'keyboard'], ['result', 844, 390, 'mouse'], ['result', 844, 390, 'touch'], ['controls', 844, 390, 'keyboard'], ['controls', 844, 390, 'touch'],
        ['result', 390, 844, 'keyboard'], ['result', 390, 844, 'touch'], ['result', 390, 844, 'mouse'], ['controls', 390, 844, 'keyboard'],
        ['result', 320, 568, 'keyboard'], ['result', 320, 568, 'touch'], ['result', 320, 568, 'mouse'], ['controls', 320, 568, 'keyboard']]) {
        const touch = how === 'touch', where = `pressing the ${pressed === 'result' ? 'result\'s' : 'controls\''} Next hand at ${width}x${height} by ${how}`;
        const page = await open(23, width, { height, touch });
        await toLastHand(page);
        assert.equal(await page.$('.standings'), null, `the game has not ended before the press ${where}`);
        const sheet = await page.$eval('.agent-watch .screen', el => getComputedStyle(el).position === 'fixed');
        assert.equal(sheet, width <= 760, `the result is a sheet up to 760 pixels wide, and only there, ${where}`);
        const button = await page.$(pressed === 'result' ? '.agent-watch .screen .buttons .primary' : '.watch-controls > button');
        assert.equal(await button.evaluate(el => el.textContent.trim()), 'Next hand');
        if (how === 'keyboard') await button.focus();
        else {
          if (!await uncovered(button)) await button.evaluate(el => el.scrollIntoView({ block: 'center' }));
          assert.ok(await uncovered(button), `the button is in view to be pressed ${where}`);
        }
        await settle(page);
        const before = await page.evaluate(() => scrollY);
        if (how === 'keyboard') await page.keyboard.press('Enter');
        else {
          const box = await button.boundingBox(), x = box.x + box.width / 2, y = box.y + box.height / 2;
          if (touch) await page.touchscreen.tap(x, y); else await page.mouse.click(x, y);
        }
        await page.waitForSelector('.standings');
        await page.waitForFunction(() => document.activeElement?.matches('.standings h2'), { timeout: 5000 }).catch(() => {});
        assert.equal(await focusOn(page), 'the standings', `focus goes on to the standings ${where}`);
        const heading = await page.$('.standings h2'), node = await page.accessibility.snapshot({ root: heading, interestingOnly: false });
        assert.deepEqual([node?.role, node?.level], ['heading', 2]); assert.match(node?.name ?? '', /^Followed agent finished /);
        assert.equal(await heading.evaluate(el => el.closest('section').getAttribute('aria-label')), 'final standings');
        await settle(page);
        console.log(`  ${where}: the page moved ${await page.evaluate(before => scrollY - before, before)} pixels`);
        if (sheet) assert.equal(await sheetShown(page), false, `the sheet steps aside for the standings ${where}`);
        assert.ok(await uncovered(heading), `the standings' heading is in view and uncovered ${where}`);
        await placesInView(page, where);
        if (how !== 'keyboard') assert.equal(await heading.evaluate(el => el.matches(':focus-visible')), false, `no focus ring is drawn for a pointer ${where}`);
        else {
          assert.ok(await ringInView(heading), `the heading's focus ring is drawn, and in view ${where}`);
          if (sheet) {
            const onChip = () => page.evaluate(() => document.activeElement?.matches('.result-chip'));
            for (let presses = 0; presses < 6 && !await onChip(); presses++) await page.keyboard.press('Tab');
            assert.ok(await onChip(), `Tab reaches the result's chip after the standings' buttons ${where}`);
            await page.keyboard.press('Enter');
            await page.waitForFunction(() => document.activeElement?.matches('.agent-watch .screen'), { timeout: 5000 }).catch(() => {});
            assert.equal(await focusOn(page), 'the result', `the chip hands focus back to the result ${where}`);
          }
        }
        await page.screenshot({ path: resolve(output, `agent-watch-standings-${pressed}-${width}x${height}-${how}.png`) });
        assert.deepEqual(page.problems, []);
      }
    });
    // Auto play that does not wait at a hand's end finishes the game by
    // itself: nobody presses anything, and the standings are shown the same.
    await check('a watched game that Auto play ends is shown by its standings, in view with focus on their heading', async () => {
      for (const [width, height] of [[390, 844], [320, 568], [844, 390], [1366, 650]]) {
        const page = await open(23, width, { height, touch: width < 900 }), where = `by itself at ${width}x${height}`;
        await toLastHand(page);
        await page.evaluate(() => {
          const [auto, wait] = document.querySelectorAll('.watch-controls input[type=checkbox]');
          const pace = document.querySelector('.watch-controls select');
          pace.value = '700'; pace.dispatchEvent(new Event('change', { bubbles: true }));
          wait.click(); auto.click();
        });
        await page.waitForSelector('.standings', { timeout: 10000 });
        await page.waitForFunction(() => document.activeElement?.matches('.standings h2'), { timeout: 5000 }).catch(() => {});
        assert.equal(await focusOn(page), 'the standings', `focus goes to the standings ${where}`);
        await settle(page);
        if (width <= 760) assert.equal(await sheetShown(page), false, `the sheet steps aside ${where}`);
        assert.ok(await uncovered(await page.$('.standings h2')), `the standings' heading is in view and uncovered ${where}`);
        await placesInView(page, where);
        await page.screenshot({ path: resolve(output, `agent-watch-standings-auto-${width}x${height}.png`) });
        // And as the phone is turned on its side, where the result is a part
        // of the page and no sheet.
        if (width === 390) {
          await page.setViewport({ width: 844, height: 390, deviceScaleFactor: 1, hasTouch: true });
          await page.waitForFunction(() => innerWidth === 844); await atRest(page);
          await placesInView(page, 'after a turn to 844x390');
          // Not from the agents of the next game, which the watcher has gone
          // on to choose.
          await openPanel(page, '.watch-setup > summary'); await page.focus('.agent-fields select');
          const onMenu = () => page.evaluate(() => (document.activeElement?.closest('.agent-fields') ? 'a menu of the setup' : document.activeElement?.outerHTML.slice(0, 80)));
          assert.equal(await onMenu(), 'a menu of the setup');
          await page.setViewport({ width, height, deviceScaleFactor: 1, hasTouch: true });
          await page.waitForFunction(() => innerWidth === 390); await atRest(page);
          assert.equal(await onMenu(), 'a menu of the setup', 'which keeps focus as the phone turns back');
        }
        assert.deepEqual(page.problems, []);
      }
    });
  }
} finally {
  await browser?.close();
  await new Promise(done => server.close(done));
  await report('agent-watch checks', resolve(output, 'agent-watch.json'));
}
