/** Production browser checks for layout, app component boundaries and claimed-tile display. */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { browserChecks, launchChrome, openPanel, ownPress } from './browser-harness.mjs';
import { createFixtureHandler } from './static-fixture-server.mjs';
import { emptyPosition, parseTiles, recordChoice } from '../src/lib/physical-position.js';
import { emptyGuided, editGuided, guidedEvent, GUIDED_FORMAT } from '../src/lib/guided-game.js';
import { SETTINGS_KEY, SAVE_KEY } from '../src/lib/session.js';
import { LEGACY_SAVE_KEY } from '../src/lib/save-store.js';
import { tileWords } from '../src/lib/tiles.js';

const root = fileURLToPath(new URL('../', import.meta.url));
let denyUnusedArt = false, holdVanGogh = false, denyVanGogh = false;
const heldArt = [];
const releaseArt = () => { holdVanGogh = false; for (const answer of heldArt.splice(0)) answer(); };
const serve = createFixtureHandler({ root: resolve(root, 'dist'), publicRoot: resolve(root, 'dist') });
const server = createServer((request, response) => {
  if (denyUnusedArt && request.url.includes('/tiles/matisse/')) {
    response.writeHead(503, { 'Content-Type': 'text/plain', 'Cache-Control': 'no-store' });
    response.end('Artwork temporarily unavailable');
  } else if (request.url.includes('/tiles/van-gogh/')) {
    const answer = () => { if (denyVanGogh) { response.writeHead(503, { 'Cache-Control': 'no-store' }); response.end(); } else serve(request, response); };
    if (holdVanGogh) heldArt.push(answer); else answer();
  } else serve(request, response);
});
const cases = browserChecks();
let browser;
const check = (name, body) => cases.check(name, async () => body(await cases.openContext(browser)));
async function pageAt(context, mode = 'play', game = null) {
  const page = await context.newPage();
  await page.setViewport({ width: 1100, height: 1000 });
  const problems = [];
  page.on('pageerror', error => problems.push(error.message));
  const seed = await page.evaluateOnNewDocument(({ settings, guided, text }) => {
    localStorage.setItem(settings, JSON.stringify({ version: 2, difficulty: 'club', hints: true, confirmDiscards: false }));
    if (text && !localStorage.getItem(guided)) localStorage.setItem(guided, text);
  }, { settings: SETTINGS_KEY, guided: GUIDED_FORMAT.key, text: game && GUIDED_FORMAT.encode(game) });
  await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/?mode=${mode}`, { waitUntil: 'domcontentloaded' });
  await page.removeScriptToEvaluateOnNewDocument(seed.identifier);
  if (mode === 'play') {
    for (let step = 0; step < 10; step++) {
      await page.waitForSelector('.hand button:not(:disabled), .call-options button:not(:disabled)');
      if (await page.$('.hand button:not(:disabled)')) break;
      await ownPress();
      await page.click('.call-options button[data-choice="pass"]:not(:disabled)');
    }
    await page.waitForSelector('.hand button:not(:disabled)');
  }
  return { page, problems };
}
async function savedMatch(page) {
  await page.waitForFunction(key => Boolean(localStorage.getItem(key))
    && !document.querySelector('.failure')
    && Boolean(document.querySelector('.hand button[data-hand-index]:not(:disabled), .call-options button:not(:disabled), .play-area.ended')), {}, SAVE_KEY);
  return page.evaluate(key => localStorage.getItem(key), SAVE_KEY);
}
function calledGame(offered) {
  const p = emptyPosition();
  Object.assign(p, { turn: 3, phase: 'call', pending: offered, drawn: null, wall: 60, first_turns: false, indicators: ['7z'] });
  p.players[0].hand = [...['1m', '2m', '3m'].filter(tile => tile !== offered), ...parseTiles('456p789s11223z')];
  p.players[3].discards = [{ tile: offered, order: 0, drawn: false, riichi: false, claimed: false }];
  const choice = { kind: 'chii', tile: '1m' };
  // Club advises the decision this leaves, so no check here waits on the network.
  const game = emptyGuided('club');
  Object.assign(game.state, { position: recordChoice(p, choice, [choice]), stage: 'decision', nextSeat: 0, needsDraw: false });
  game.past = [{ state: { ...structuredClone(game.state), position: p }, logLength: 0 }];
  game.log = ['Recorded chii'];
  return game;
}
/** A guide told through its own events, so its rows hold every mark a
 * discard can carry: East throws from the draw, then throws the dora five
 * from the draw and South claims it; West declares riichi from the hand and
 * must then throw each draw; our own tile comes straight from the draw.
 * Recording a pass needs no engine. */
function markedGuide() {
  const act = (game, event) => guidedEvent(game, event);
  const choose = (game, choice) => act(game, { type: 'choice', choice, choices: [choice] });
  const turn = (game, tile, flags = {}) => act(choose(act(game, { type: 'discard', tile, ...flags }), { kind: 'pass' }), { type: 'continue' });
  let game = editGuided(emptyGuided(), state => { state.position.seat = 3; });
  game = act(game, { type: 'setup' });
  game = editGuided(game, state => { state.position.players[3].hand = parseTiles('123m456p789s1123z'); });
  game = act(act(game, { type: 'hand' }), { type: 'indicator', tile: '4s' });
  game = turn(turn(turn(game, '9m', { drawn: true }), '8m'), '2p', { riichi: true });
  game = act(choose(act(game, { type: 'draw', tile: '4z' }), { kind: 'discard', tile: '4z' }), { type: 'continue' });
  game = act(choose(act(game, { type: 'discard', tile: '5s', drawn: true }), { kind: 'pass' }), { type: 'call', seat: 1, kind: 'pon' });
  return turn(turn(act(game, { type: 'continue' }), '6p'), '1s');
}
try {
  await mkdir(resolve(root, 'test-results'), { recursive: true });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  browser = await launchChrome();
  await check('tablet breakpoint never overflows at phone, tablet, or desktop boundaries', async context => {
    const { page, problems } = await pageAt(context);
    await page.waitForSelector('.hand');
    for (const width of [320, 390, 760, 761, 768, 820, 900, 967, 968, 1024, 1280]) {
      await page.setViewport({ width, height: 1000 });
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const size = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, width: innerWidth,
        seats: [...document.querySelectorAll('main > .match-view > .board > .place')].map(el => ({ left: el.getBoundingClientRect().left, right: el.getBoundingClientRect().right })) }));
      assert.ok(size.scroll <= size.width, `${width}px viewport overflows to ${size.scroll}px`);
      assert.equal(size.seats.length, 3);
      assert.ok(size.seats.every(seat => seat.left >= -1 && seat.right <= width + 1), JSON.stringify(size));
      if ([390, 820, 1024].includes(width)) await page.screenshot({ path: resolve(root, 'test-results', `app-layout-${width}.png`), fullPage: true });
    }
    assert.deepEqual(problems, []);
  });
  await check('settings bindings update the hand and preferences without changing the saved match', async context => {
    const { page, problems } = await pageAt(context);
    const saved = await savedMatch(page);
    await openPanel(page, '.options > summary');
    await page.click('.options input[type=checkbox]');
    await page.waitForFunction(() => !document.querySelector('.mine .hint'));
    await page.select('select[aria-label="Tile face"]', 'matisse');
    await page.waitForFunction(() => document.querySelectorAll('.hand .tile').length > 0
      && [...document.querySelectorAll('.hand .tile')].every(tile => tile.classList.contains('matisse')));
    await page.waitForFunction(key => {
      const settings = JSON.parse(localStorage.getItem(key));
      return settings.hints === false && settings.tileFace === 'matisse';
    }, {}, SETTINGS_KEY);
    assert.equal(await savedMatch(page), saved);
    const confirmation = '.options label:has(input[type=checkbox]):nth-of-type(3) input';
    await page.click(confirmation);
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).confirmDiscards === true, {}, SETTINGS_KEY);
    await page.reload({ waitUntil: 'networkidle0' });
    assert.equal(await savedMatch(page), saved);
    await page.click('.options > summary');
    assert.deepEqual(await page.evaluate(key => {
      const { hints, tileFace, confirmDiscards } = JSON.parse(localStorage.getItem(key));
      return { hints, tileFace, confirmDiscards };
    }, SETTINGS_KEY), { hints: false, tileFace: 'matisse', confirmDiscards: true });
    assert.equal(await page.$eval(confirmation, input => input.checked), true);
    assert.equal(await page.$eval('select[aria-label="Tile face"]', select => select.value), 'matisse');
    assert.deepEqual(problems, []);
  });
  await check('discard cancellation and preference changes clear the shared selection without playing a move', async context => {
    const { page, problems } = await pageAt(context);
    const saved = await savedMatch(page);
    await openPanel(page, '.options > summary');
    const confirmation = '.options label:has(input[type=checkbox]):nth-of-type(3) input';
    await page.click(confirmation);
    await page.click('.hand button[data-hand-index]:not(:disabled)');
    await page.waitForSelector('.confirm-discard');
    await page.click('.confirm-discard button:last-child');
    await page.waitForFunction(() => !document.querySelector('.confirm-discard'));
    await page.click('.hand button[data-hand-index]:not(:disabled)');
    await page.waitForSelector('.confirm-discard');
    await page.click(confirmation);
    await page.waitForFunction(() => !document.querySelector('.confirm-discard'));
    assert.equal(await savedMatch(page), saved);
    assert.deepEqual(problems, []);
  });
  await check('mode round trips preserve the same match and restore the bound hand element', async context => {
    const { page, problems } = await pageAt(context);
    const saved = await savedMatch(page);
    for (const index of [3, 4]) {
      await page.click(`.game-modes button:nth-child(${index})`);
      await page.waitForFunction(() => !document.querySelector('main > .match-view > .board'));
      await page.click('.game-modes button:first-child');
      assert.equal(await savedMatch(page), saved);
      await page.focus('.hand');
      await page.keyboard.press('ArrowRight');
      // Without confirmation a hand tile is a plain button, so the marker is
      // its class rather than a pressed state.
      await page.waitForSelector('.hand button.tile.selected');
      await page.keyboard.press('Escape');
      await page.waitForFunction(() => !document.querySelector('.hand button.tile.selected'));
    }
    assert.deepEqual(problems, []);
  });
  await check('inspection and custom-opponent dialogs keep active and draft state separate', async context => {
    const { page, problems } = await pageAt(context);
    const saved = await savedMatch(page);
    await page.click('.inspect');
    await page.waitForSelector('.table-dialog[open]');
    assert.equal(await page.$$eval('.inspection-grid > section', seats => seats.length), 4);
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !document.querySelector('.table-dialog[open]'));
    await page.select('select[aria-label="Opponents"]', 'custom');
    await page.waitForSelector('.custom-dialog[open]');
    await page.select('.opponent-fields label:first-child select', 'beginner');
    // The note that Trained is unavailable leaves this dialog when the model
    // probe answers, which can be mid-click, and moves the buttons up: a
    // pointer click then lands where Cancel was. A DOM click cannot miss.
    await page.$eval('.custom-actions button:first-child', button => button.click());
    await page.waitForFunction(() => !document.querySelector('.custom-dialog[open]'));
    assert.equal(await page.$eval('select[aria-label="Opponents"]', select => select.value), 'club');
    assert.equal(await savedMatch(page), saved);
    await page.select('select[aria-label="Opponents"]', 'custom');
    await page.waitForSelector('.custom-dialog[open]');
    assert.deepEqual(await page.$$eval('.opponent-fields select', selects => selects.map(select => select.value)), ['club', 'club', 'club']);
    await page.select('.opponent-fields label:first-child select', 'beginner');
    await page.select('.opponent-fields label:last-child select', 'beginner');
    page.on('dialog', dialog => void dialog.accept());
    await page.$eval('.custom-actions button:last-child', button => button.click());
    await page.waitForFunction(() => !document.querySelector('.custom-dialog[open]')
      && document.querySelector('select[aria-label="Opponents"]').value === 'custom');
    await page.waitForFunction(key => {
      const settings = JSON.parse(localStorage.getItem(key));
      return JSON.stringify(settings.opponents) === JSON.stringify(['beginner', 'club', 'beginner']);
    }, {}, SETTINGS_KEY);
    await page.waitForFunction((key, previous) => localStorage.getItem(key) !== previous, {}, SAVE_KEY, saved);
    assert.notEqual(await savedMatch(page), saved);
    assert.deepEqual(problems, []);
  });
  await check('unused artwork cannot block play or falsely report offline readiness; failed switches preserve the match', async context => {
    denyUnusedArt = true;
    try {
      const { page, problems } = await pageAt(context);
      const saved = await savedMatch(page);
      assert.equal(await page.$eval('[data-core-ready]', el => el.dataset.coreReady), 'false');
      await page.click('.options > summary');
      await page.select('select[aria-label="Tile face"]', 'matisse');
      await page.waitForSelector('[data-face-error]');
      assert.equal(await page.$eval('[data-face-error]', el => el.getAttribute('role')), 'alert', 'said on the page, where it was chosen');
      assert.equal(await page.$eval('select[aria-label="Tile face"]', el => el.value), 'classic');
      assert.equal(await page.evaluate(key => JSON.parse(localStorage.getItem(key)).tileFace, SETTINGS_KEY), 'classic');
      assert.equal(await page.$('.hand .tile.matisse'), null);
      assert.equal(await savedMatch(page), saved);
      // On a phone the select is in the settings' dialog, and the page's
      // alert lies behind it while it is open: the dialog says the failure
      // instead, and the page again once it is closed.
      await page.setViewport({ width: 390, height: 844 });
      await page.waitForSelector('.settings-trigger', { visible: true });
      await page.click('.settings-trigger');
      await page.waitForSelector('.settings-dialog[open] select[aria-label="Tile face"]');
      const said = await page.$eval('.settings-dialog [data-face-failure]', el => [el.getAttribute('role'), el.textContent.trim()]);
      assert.equal(said[0], 'status');
      assert.match(said[1], /could not load/, 'what was said on the page is said in the dialog while it is open');
      assert.equal(await page.$('[data-face-error]'), null, 'and not behind it');
      // Tried again from the dialog, it fails again, and says so there.
      await page.select('select[aria-label="Tile face"]', 'matisse');
      await page.waitForFunction(() => !document.querySelector('[data-face-progress]')
        && /could not load/.test(document.querySelector('.settings-dialog [data-face-failure]')?.textContent ?? ''));
      assert.equal(await page.$eval('select[aria-label="Tile face"]', el => el.value), 'classic');
      assert.equal(await page.$('[data-face-error]'), null);
      await page.click('[data-close-settings]');
      await page.waitForSelector('[data-face-error]');
      // Said in the dialog, it is shown on the page as the dialog closes,
      // and not said there a second time.
      assert.equal(await page.$eval('[data-face-error]', el => el.getAttribute('role')), null, 'shown, not said again, once the dialog said it');
      assert.match(await page.$eval('[data-face-error]', el => el.textContent.trim()), /could not load/);
      await page.setViewport({ width: 1100, height: 1000 });
      await page.waitForSelector('.settings-trigger', { hidden: true });
      // The settings move out of the dialog as the page learns the new width,
      // a moment after the bar's own styles change: the pick waits for the
      // one Tile face select there is then, on the page, so that it is the
      // one that stays.
      await page.waitForFunction(() => {
        const selects = document.querySelectorAll('select[aria-label="Tile face"]');
        return selects.length === 1 && !selects[0].closest('dialog');
      }, { timeout: 15000 });
      denyUnusedArt = false;
      await page.select('select[aria-label="Tile face"]', 'matisse');
      // What the page shows, should the pick not take.
      const shows = () => page.evaluate(() => ({
        selects: [...document.querySelectorAll('select[aria-label="Tile face"]')].map(el => [el.value, Boolean(el.closest('dialog')), el.getAttribute('aria-busy')]),
        progress: document.querySelector('[data-face-progress]')?.textContent.trim() ?? null,
        failure: document.querySelector('[data-face-error]')?.textContent.trim() ?? null,
        dialogLine: document.querySelector('[data-face-failure]')?.textContent.trim() ?? null,
        tiles: [...new Set([...document.querySelectorAll('.hand .tile')].map(el => [...el.classList].filter(name => ['classic', 'matisse', 'van-gogh'].includes(name)).join(' ')))],
      }));
      await page.waitForSelector('.hand .tile.matisse', { timeout: 60000 })
        .catch(async error => { throw new Error(`the Matisse face did not take: ${JSON.stringify(await shows())}`, { cause: error }); });
      await page.waitForFunction(() => !document.querySelector('[data-face-progress]'));
      assert.equal(await page.$('[data-face-error]'), null);
      assert.equal(await savedMatch(page), saved);
      assert.deepEqual(problems, []);
    } finally { denyUnusedArt = false; }
  });
  // At 430 pixels the first box has just room beside the menu, and at 280 the menu fills its row, in wide letters above all.
  for (const width of [1100, 768, 430, 280]) await check(`no box of Options moves while a tile face loads beside them at ${width}px`, async context => {
    holdVanGogh = true; // Before the service worker saves it, too.
    try {
      const { page, problems } = await pageAt(context);
      await page.setViewport({ width, height: 900 });
      if (width === 280) await page.evaluate(() => { document.body.style.fontFamily = 'Verdana, sans-serif'; });
      if (width < 761) {
        await page.waitForFunction(() => document.querySelector('.options')?.closest('dialog'));
        await page.click('.settings-trigger');
        await page.waitForSelector('.settings-dialog[open]');
      }
      await openPanel(page, '.options > summary');
      // How high Options is, and where each box stands in it: above it, on a wide page, Offline's name changes as the game is saved, and can take the row of names to two.
      const boxes = () => page.evaluate(async () => {
        while (document.getAnimations().some(animation => animation instanceof CSSTransition)) await new Promise(done => requestAnimationFrame(done));
        const options = document.querySelector('.options').getBoundingClientRect();
        return [[options.height], ...[...document.querySelectorAll('.options input[type=checkbox]')].map(box => { const { left, top } = box.getBoundingClientRect(); return [left, top - options.top]; })].map(place => place.map(Math.round));
      });
      const beyond = () => page.$eval('.options .option-fields', panel => [...panel.children].map(row => Math.round(row.getBoundingClientRect().right - panel.getBoundingClientRect().right)).filter(past => past > 0));
      const rest = await boxes();
      assert.deepEqual(await beyond(), [], 'every row ends in its panel');
      await page.select('select[aria-label="Tile face"]', 'van-gogh');
      await page.waitForSelector('[data-face-progress]');
      assert.deepEqual(await boxes(), rest, 'as it loads');
      assert.deepEqual(await beyond(), [], 'as it loads, too');
      assert.equal(await page.$eval('[data-face-progress]', word => word.textContent), 'Loading…');
      // First it fails to load, where the settings are a dialog, which says so.
      if (width < 761) {
        denyVanGogh = true;
        releaseArt();
        await page.waitForFunction(() => /could not load/.test(document.querySelector('.settings-dialog [data-face-failure]').textContent), { timeout: 60000 });
        assert.deepEqual(await boxes(), rest, 'as it fails');
        assert.equal(await page.$eval('select[aria-label="Tile face"] + span', word => word.textContent), 'Failed');
        denyVanGogh = false;
        await page.select('select[aria-label="Tile face"]', 'van-gogh');
      } else releaseArt();
      await page.waitForFunction(() => !document.querySelector('[data-face-progress]') && document.querySelector('.hand .tile.van-gogh'), { timeout: 60000 });
      assert.deepEqual(await boxes(), rest, 'and once it is there');
      assert.deepEqual(problems, []);
    } finally { denyVanGogh = false; releaseArt(); }
  });
  await check('a match saved between 5 and 10 September 2026 says why it cannot be resumed, and stays saved until New game', async context => {
    // As those builds wrote them: one without a format under the first key,
    // and one of format 4 under the current key. Neither is replayed, so
    // their moves and state play no part.
    const record = format => JSON.stringify({ version: 1, ...(format ? { format } : {}), seed: 11, difficulty: 'club', commands: [], state: '[]' });
    for (const [key, text] of [[LEGACY_SAVE_KEY, record()], [SAVE_KEY, record(4)]]) {
      const page = await context.newPage();
      await page.setViewport({ width: 1100, height: 1000 });
      const problems = [];
      page.on('pageerror', error => problems.push(error.message));
      const seed = await page.evaluateOnNewDocument(({ settings, key, text }) => {
        localStorage.clear();
        localStorage.setItem(settings, JSON.stringify({ version: 2, difficulty: 'club', hints: true, confirmDiscards: false }));
        localStorage.setItem(key, text);
      }, { settings: SETTINGS_KEY, key, text });
      await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/?mode=play`, { waitUntil: 'domcontentloaded' });
      await page.removeScriptToEvaluateOnNewDocument(seed.identifier);
      await page.waitForSelector('.failure [role="alert"]');
      assert.equal(await page.$eval('.failure [role="alert"]', alert => alert.textContent), 'The saved match could not be restored: '
        + 'It was saved between 5 and 10 September 2026 by an earlier version of this site, and this version cannot resume a match that old. '
        + 'Choose New game to start again.', key);
      assert.equal(await page.evaluate(key => localStorage.getItem(key), key), text, `${key} is kept`);
      await page.click('.restart');
      await page.waitForFunction(key => JSON.parse(localStorage.getItem(key) ?? 'null')?.format === 8
        && !document.querySelector('.failure'), {}, SAVE_KEY);
      if (key === LEGACY_SAVE_KEY) assert.equal(await page.evaluate(key => localStorage.getItem(key), key), text, 'the first key is never written or deleted');
      assert.deepEqual(problems, []);
      await page.close();
    }
  });
  await check('the guided game\'s remembered table marks discards thrown from the draw and claimed ones', async context => {
    const game = markedGuide();
    const { page, problems } = await pageAt(context, 'guided', game);
    await page.waitForSelector('.guided-controls:not(:disabled) .guided-seats');
    // Both marks lie on one layer over the face: its shade and its border.
    const rows = await page.$$eval('.guided-seats section .pool', pools => pools.map(pool => [...pool.querySelectorAll('.tile')].map(tile => {
      const layer = getComputedStyle(tile.querySelector('.face'), '::after'), marked = layer.content !== 'none';
      return { label: tile.getAttribute('aria-label'), rotated: tile.classList.contains('rotated'),
        marks: [tile.classList.contains('from-draw'), tile.classList.contains('claimed')],
        looks: [marked ? layer.backgroundColor : 'none', marked && layer.borderTopStyle !== 'none' ? layer.borderTopColor : 'none'] };
    })));
    // The tokens as the browser computes them.
    const tokens = await page.evaluate(() => {
      const probe = document.body.appendChild(document.createElement('div'));
      Object.assign(probe.style, { backgroundColor: 'var(--from-draw-shade)', color: 'var(--claimed-border)' });
      const { backgroundColor, color } = getComputedStyle(probe);
      probe.remove();
      const root = getComputedStyle(document.documentElement);
      return [backgroundColor, color, root.getPropertyValue('--from-draw-shade').trim(), root.getPropertyValue('--claimed-border').trim()];
    });
    assert.ok(tokens[2] && tokens[3], `the theme defines both marks: ${tokens}`);
    const recorded = game.state.position.players.map(player => player.discards);
    assert.deepEqual(rows.map(row => row.map(tile => tile.marks)), recorded.map(row => row.map(discard => [discard.drawn, discard.claimed])));
    // The look the tokens give: the darker face, and the dark green border.
    assert.deepEqual(rows.flat().map(tile => tile.looks), rows.flat().map(({ marks: [drawn, claimed] }) =>
      [drawn ? tokens[0] : claimed ? 'rgba(0, 0, 0, 0)' : 'none', claimed ? tokens[1] : 'none']));
    for (const [seat, row] of rows.entries()) for (const [slot, tile] of row.entries()) {
      const discard = recorded[seat][slot];
      assert.equal(tile.label.includes(', claimed'), discard.claimed, tile.label);
      assert.equal(tile.label.includes('discarded from the draw'), discard.drawn, tile.label);
      assert.equal(tile.rotated, discard.riichi, tile.label);
    }
    // Every kind is there: from the hand, from the draw, claimed, both, riichi.
    assert.deepEqual(rows.map(row => row.map(tile => tile.label)), [
      ['9 characters, discarded from the draw', '5 bamboo, claimed, discarded from the draw, dora'],
      ['8 characters', '6 circles'],
      ['2 circles, riichi declaration', '1 bamboo, discarded from the draw'],
      ['north wind, discarded from the draw'],
    ]);
    assert.deepEqual(problems, []);
  });
  for (const offered of ['1m', '2m', '3m']) {
    await check(`guided chii rotates ${offered} after reload and Undo removes the set`, async context => {
      const { page, problems } = await pageAt(context, 'guided', calledGame(offered));
      // Display-only tiles expose their identity through the accessible label,
      // not the data-tile attribute used by interactive hand buttons.
      const actual = () => page.$eval('.your-hand .meld .tile.rotated', el => el.getAttribute('aria-label'));
      await page.waitForSelector('.guided-controls:not(:disabled)');
      assert.equal(await actual(), tileWords(offered));
      await page.reload({ waitUntil: 'networkidle0' });
      await page.waitForSelector('.guided-controls:not(:disabled)');
      assert.equal(await actual(), tileWords(offered));
      await page.click('.guided-heading .buttons button');
      await page.waitForFunction(() => !document.querySelector('.your-hand .meld'));
      assert.deepEqual(problems, []);
    });
  }
} finally {
  await browser?.close();
  if (server.listening) await new Promise(done => server.close(done));
  await cases.report('cleanup checks', resolve(root, 'test-results/cleanup.json'));
}
