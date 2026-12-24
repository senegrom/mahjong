/** Watch the actual production UI against decisions and hints from real WASM,
 * and with Trained AI in every seat, the network this page plays asked each
 * question it hesitates over again of the renamed game (renamed-requests.mjs). */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { browserChecks, launchChrome } from './browser-harness.mjs';
import init, { Game } from '../src/wasm/riichi.js';
import { WatchSession } from '../src/lib/watch-session.js';
import { SETTINGS_KEY } from '../src/lib/session.js';
import { unseenTileCounts } from '../src/lib/ui.js';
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

/** Agent watch, its first game started with Club in every seat from this
 * seed. A page is touchable below 600 pixels unless `touch` says otherwise;
 * `scrolls` notes every scroll the page asks for once the check asks
 * (scrollsAsked): to an element, by the window or an element, and by a focus
 * that is let scroll. */
async function open(seed, width = 1100, { height = 900, touch = width < 600, scrolls = false } = {}) {
  const page = await (await openContext(browser)).newPage(); page.problems = [];
  page.on('pageerror', error => page.problems.push(error.message));
  await page.setViewport({ width, height, deviceScaleFactor: 1, hasTouch: touch });
  await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
  if (scrolls) await page.evaluateOnNewDocument(() => {
    const asked = window.scrollsAsked = []; let noting = false;
    window.noteScrolls = () => { noting = true; asked.length = 0; };
    const spy = (owner, name, scrolling = () => true) => {
      const real = owner[name];
      owner[name] = function (...args) {
        if (noting && scrolling(args)) asked.push(`${name} on ${this === window ? 'the window' : this.outerHTML?.slice(0, 60)}`);
        return real.apply(this, args);
      };
    };
    for (const name of ['scrollIntoView', 'scrollTo', 'scrollBy', 'scroll']) spy(Element.prototype, name);
    for (const name of ['scrollTo', 'scrollBy', 'scroll']) spy(window, name);
    spy(HTMLElement.prototype, 'focus', ([options]) => !options?.preventScroll);
  });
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

// The page has caught up with this copy once it shows the same wall and the
// same discards, and is waiting on the next choice or showing the hand's
// result. A pass can add no line to the history.
function caughtUp(page, watch) {
  const view = watch.match.view;
  return page.waitForFunction(({ wall, discards, over }) =>
    document.querySelector('.watch-round span')?.textContent.startsWith(`${wall} tiles left`)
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
      // no weights, so that is the move, and for its own the word its row
      // writes, Selected, and that it chose it.
      assert.equal(await page.$eval(selector, button => button.getAttribute('aria-label')), `Play: ${alternative.label}`);
      assert.equal(await page.$eval('.weight-row.best .choice-action', button => button.getAttribute('aria-label')),
        `Play: ${watch.analysis.choice.label}, Selected, agent choice`);
      const before = await page.$eval('.followed', el => el.textContent);
      let question;
      page.once('dialog', async dialog => { question = dialog.message(); await dialog.dismiss(); });
      await page.click(selector);
      assert.match(question, /Play/);
      assert.ok(question.includes(alternative.label));
      assert.equal(await page.$eval('.followed', el => el.textContent), before);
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
      await page.waitForFunction((table, before) =>
        Boolean(document.querySelector('[role="alert"]')) || (table() !== before && !document.querySelector('.watch-controls > button').disabled
          && Boolean(document.querySelector('.weight-row.best .choice-action:not(:disabled)') || document.querySelector('.agent-watch .screen'))),
      { timeout: 60000 }, table, before);
      assert.equal(await page.$eval('[role="alert"]', el => el.textContent).catch(() => null), null, 'the watch goes on');
      seen = await renamedRequests(page);
    }
    assert.deepEqual(seen.faults, [], 'every question asked again is the renamed game of its own');
    assert.equal(seen.awaited, false, 'no question that hesitated waits for its renamed game');
    assert.ok(seen.checked >= 3, `questions asked again of the renamed game: ${seen.checked}`);
    assert.deepEqual(page.problems, []);
  });

  await check('mobile watch shows dora and copy counts, respects the hint setting, and separates opponent melds', async () => {
    const watch = new WatchSession(Game, 11, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    try {
      await watch.prepare();
      const page = await open(11, 360);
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

  await check('watch saves its game from East 1 once a hand is over, and never the hand being played', async () => {
    const watch = new WatchSession(Game, 23, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    try {
      await watch.prepare();
      const page = await open(23);
      const button = () => page.$eval('.watch-controls [data-save-game]', el => ({ disabled: el.disabled, text: el.textContent.trim() }));
      // The page and this copy play the same hand move for move.
      for (let turn = 0; watch.match.view.phase !== 'over'; turn++) {
        assert.ok(turn < 150, 'the first hand ends');
        assert.deepEqual(await button(), { disabled: true, text: 'No hand has finished yet' });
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
      const shown = await page.$eval('.agent-watch .screen', el => ({ text: el.textContent,
        first: el.querySelector('.changes tbody th').textContent.trim() }));
      assert.equal(shown.first, 'Followed agent');
      assert.doesNotMatch(shown.text, /\bYou\b/);
      assert.ok(shown.text.includes(`${bets} riichi bet${bets > 1 ? 's stay' : ' stays'} on the table for the next winner.`), shown.text);
      await page.screenshot({ path: resolve(output, 'agent-watch-draw.png'), fullPage: true });
      assert.deepEqual(page.problems, []);
    } finally { watch.dispose(); }
  });

  // Next hand on a watched game's last hand brings the standings in place of
  // another deal: the result's own button goes for the Final hand caption,
  // and the controls' button is no longer to be pressed. So focus goes on to
  // the standings' heading, which says where the followed agent finished,
  // rather than to the page, as in Play. Pressed by keyboard, the heading is
  // brought into view with its ring, clear of the game's bar and, on a phone,
  // of the result's chip: the result, a sheet over the standings there,
  // steps aside, and its chip, after the standings' buttons, brings it back
  // with focus. Pressed by a mouse or a finger, the page asks for no scroll,
  // and on a phone the result stays up and the page where it was.
  await check('a hand after the first is played on the screen, controls, round and followed hand', async () => {
    // Where the result is no sheet, the page has gone down to it by then.
    for (const [width, height] of [[1366, 650], [1080, 740], [844, 390]]) {
      const page = await open(23, width, { height, touch: width < 1300 });
      await page.evaluate(async () => {
        const button = () => document.querySelector('.watch-controls > button'), over = () => Boolean(document.querySelector('.agent-watch .screen'));
        for (const started = performance.now(); !over();) {
          if (performance.now() - started > 60000) throw new Error('the first hand does not end');
          if (!button().disabled) button().click();
          await new Promise(done => setTimeout(done, 1));
        }
      });
      await page.waitForFunction(() => document.activeElement?.matches('.agent-watch .screen'));
      await page.$eval('.agent-watch .screen .buttons .primary', button => button.click());
      const where = () => page.evaluate(() => {
        const box = query => document.querySelector(query)?.getBoundingClientRect(), bar = document.querySelector('.bar');
        const roof = getComputedStyle(bar).position === 'sticky' ? bar.getBoundingClientRect().bottom : 0;
        return { result: Boolean(document.querySelector('.agent-watch .screen')), waiting: document.querySelector('.watch-controls > button').disabled,
          top: Math.round(box('.watch-controls').top - roof), round: Math.round(box('.watch-round').top - roof), foot: Math.round(innerHeight - box('.agent-watch .hand').bottom) };
      });
      let now;
      for (const started = Date.now(); Date.now() - started < 15000; await new Promise(done => setTimeout(done, 50))) {
        now = await where();
        if (!now.result && !now.waiting && now.top >= 0 && now.foot >= 0) break;
      }
      assert.ok(!now.result && now.top >= 0 && now.round >= 0 && now.foot >= 0, `${width}x${height}: ${JSON.stringify(now)}`);
      assert.deepEqual(page.problems, []);
    }
  });

  await check('Next hand on a watched game\'s last hand hands focus to the standings, and moves the page only for a keyboard', async () => {
    // How many presses of the controls' button bring the game to its last
    // hand's result, counted on a copy that plays the same game.
    const copy = new WatchSession(Game, 23, ['club', 'club', 'club', 'club'], { evaluate: builtin });
    let steps = 0;
    try {
      await copy.prepare();
      while (!copy.match.over) { assert.ok(await copy.step()); steps++; }
    } finally { copy.dispose(); }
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
    const scrolled = [];
    // On a phone the controls' button lies under the result's sheet, where
    // only a keyboard reaches it.
    for (const [pressed, width, height, how] of [['result', 1100, 900, 'keyboard'], ['result', 1100, 900, 'mouse'], ['result', 1100, 900, 'touch'],
      ['controls', 1100, 900, 'keyboard'], ['controls', 1100, 900, 'mouse'], ['controls', 1100, 900, 'touch'],
      ['result', 844, 390, 'keyboard'], ['result', 844, 390, 'mouse'], ['result', 844, 390, 'touch'], ['controls', 844, 390, 'keyboard'], ['controls', 844, 390, 'touch'],
      ['result', 390, 844, 'keyboard'], ['result', 390, 844, 'touch'], ['result', 390, 844, 'mouse'], ['controls', 390, 844, 'keyboard'],
      ['result', 320, 568, 'keyboard'], ['result', 320, 568, 'touch'], ['result', 320, 568, 'mouse'], ['controls', 320, 568, 'keyboard']]) {
      const touch = how === 'touch', where = `pressing the ${pressed === 'result' ? 'result\'s' : 'controls\''} Next hand at ${width}x${height} by ${how}`;
      const page = await open(23, width, { height, touch, scrolls: true });
      // The controls' button plays the followed agent's choices and deals the
      // hands, pressed here as fast as the page answers, up to the last
      // hand's result.
      await page.evaluate(async count => {
        const button = () => document.querySelector('.watch-controls > button');
        const shown = () => [document.querySelector('.watch-round')?.textContent, document.querySelectorAll('.watch-table .pool .tile').length,
          document.querySelector('.agent-watch > details:last-of-type > summary')?.textContent, Boolean(document.querySelector('.agent-watch .screen'))].join('|');
        const until = test => new Promise((done, fail) => {
          const started = performance.now();
          const look = () => { if (test()) done(); else if (performance.now() - started > 10000) fail(new Error(`the watch stopped at ${shown()}`)); else setTimeout(look, 1); };
          look();
        });
        for (let n = 0; n < count; n++) {
          await until(() => !button().disabled);
          const before = shown();
          button().click();
          await until(() => shown() !== before && !button().disabled);
        }
      }, steps - 1);
      await page.waitForSelector('.agent-watch .screen .buttons .primary');
      // The result scrolls itself into view and takes focus a frame after it
      // mounts (ScoreScreen's reveal); nothing is measured before it has, or
      // that scroll could move the button between the check and the press.
      await page.waitForFunction(() => document.activeElement?.matches('.agent-watch .screen'));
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
      const before = await page.evaluate(() => { window.noteScrolls(); return scrollY; });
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
      const moved = await page.evaluate(before => scrollY - before, before), asked = await page.evaluate(() => [...window.scrollsAsked]);
      if (how === 'keyboard') {
        if (sheet) assert.equal(await sheetShown(page), false, `the sheet steps aside for the standings ${where}`);
        assert.ok(await uncovered(heading), `the standings' heading is in view and uncovered ${where}`);
        assert.ok(await ringInView(heading), `the heading's focus ring is drawn, and in view ${where}`);
        console.log(`  ${where}: the page moved ${moved} pixels`);
        if (sheet) {
          const onChip = () => page.evaluate(() => document.activeElement?.matches('.result-chip'));
          for (let presses = 0; presses < 6 && !await onChip(); presses++) await page.keyboard.press('Tab');
          assert.ok(await onChip(), `Tab reaches the result's chip after the standings' buttons ${where}`);
          await page.keyboard.press('Enter');
          await page.waitForFunction(() => document.activeElement?.matches('.agent-watch .screen'), { timeout: 5000 }).catch(() => {});
          assert.equal(await focusOn(page), 'the result', `the chip hands focus back to the result ${where}`);
        }
      } else {
        assert.equal(await heading.evaluate(el => el.matches(':focus-visible')), false, `no focus ring is drawn for a pointer ${where}`);
        if (asked.length) scrolled.push(`${where}, the page scrolled from ${before} to ${before + moved}: ${asked.join('; ')}`);
        if (sheet) {
          assert.equal(moved, 0, `the page stays where it was ${where}`);
          assert.equal(await sheetShown(page), true, `the result stays over the standings ${where}`);
        }
      }
      await page.screenshot({ path: resolve(output, `agent-watch-standings-${pressed}-${width}x${height}-${how}.png`) });
      assert.deepEqual(page.problems, []);
    }
    assert.deepEqual(scrolled, [], 'the page asks for no scroll after a press by mouse or touch');
  });
} finally {
  await browser?.close();
  await new Promise(done => server.close(done));
  await report('agent-watch checks', resolve(output, 'agent-watch.json'));
}
