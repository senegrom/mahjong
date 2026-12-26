/** Mount real components under a reactive parent; never execute sliced markup. */
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { browserChecks, launchChrome, openPanel } from './browser-harness.mjs';
import { VAN_GOGH_APPROVED } from '../src/lib/van-gogh-faces.js';
import { tileFile, tileWords } from '../src/lib/tiles.js';
import { MANIFEST, NETWORKS } from '../src/lib/model-manifest.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const { check: run, openContext, report, results } = browserChecks();
let server, browser;
const state = page => page.$eval('[data-parent-state]', el => JSON.parse(el.textContent));
const openSettings = async page => {
  await page.click('.settings-trigger');
  await page.waitForSelector('.settings-dialog[open]');
  assert.equal(await page.$eval('.settings-dialog', el => el.matches(':modal')), true);
};
async function check(name, viewport, body) {
  const problems = [];
  const passed = await run(name, async () => {
    const page = await (await openContext(browser)).newPage();
    page.on('pageerror', error => problems.push(error.message));
    page.on('console', message => { if (['warn', 'error'].includes(message.type())) problems.push(message.text()); });
    try {
      await page.setViewport(viewport);
      await page.goto(`${server.resolvedUrls.local[0]}tests/fixtures/app-components.html`, { waitUntil: 'networkidle0' });
      await page.waitForSelector('[data-parent-state]');
      await body(page);
      assert.deepEqual(problems, [], 'Mounted components must not emit ownership or runtime warnings');
    } catch (error) {
      await page.screenshot({ path: resolve(root, 'test-results', `components-${results.length}.png`), fullPage: true }).catch(() => {});
      await writeFile(resolve(root, 'test-results', `components-${results.length}.html`), await page.content()).catch(() => {});
      throw error;
    }
  });
  if (!passed) results.at(-1).problems = problems;
}
const desktop = { width: 1100, height: 1000 }, phone = { width: 390, height: 844 };
try {
  await mkdir(resolve(root, 'test-results'), { recursive: true });
  server = await createServer({ root, configFile: false, plugins: [svelte()], logLevel: 'warn', server: { host: '127.0.0.1', port: 0 } });
  await server.listen();
  browser = await launchChrome();
  await check('mounted bindings, context and action callbacks reach the parent', desktop, async page => {
    assert.equal((await state(page)).handBound, true);
    await page.click('.confirm-discard button:last-child');
    await page.waitForFunction(() => !document.querySelector('.confirm-discard'));
    assert.equal((await state(page)).selected, null);
    await page.click('.hand button[data-hand-index="1"]');
    await page.waitForSelector('.confirm-discard');
    assert.equal((await state(page)).selected, 1);
    await openPanel(page, '.options > summary');
    const boxes = await page.$$('.options input[type=checkbox]');
    await boxes[1].click();
    assert.equal((await state(page)).confirmDiscards, false);
    assert.equal((await state(page)).selected, null);
    await boxes[0].click();
    await page.waitForFunction(() => !document.querySelector('.mine .hint'));
    assert.equal((await state(page)).hints, false);
    assert.deepEqual(await page.$$eval('select[aria-label="Tile face"] option', options => options.map(option => option.value)), ['classic', 'matisse', 'van-gogh']);
    await page.select('select[aria-label="Tile face"]', 'matisse');
    await page.waitForSelector('.hand .tile.matisse');
    assert.equal((await state(page)).tileFace, 'matisse');
    // A set still being painted shows each tile it has a picture for, and
    // writes out in the tile's own words each one it has not.
    for (const [face, approved] of [['van-gogh', VAN_GOGH_APPROVED]]) {
      await page.select('select[aria-label="Tile face"]', face);
      await page.waitForSelector(`.hand .tile.${face}`);
      const tiles = await page.$$eval('.hand .tile', all => all.map(tile => ({
        tile: tile.dataset.tile, image: tile.querySelector('.face img')?.getAttribute('src') ?? null,
        words: [...(tile.querySelector('.face.unpainted .name')?.children ?? [])]
          .filter(line => getComputedStyle(line).display !== 'none').map(line => line.textContent).join(' '),
      })));
      assert.equal(tiles.length, 3);
      for (const { tile, image, words } of tiles) assert.deepEqual({ image, words }, approved.includes(tile)
        ? { image: `tiles/${face}/approved/${tileFile(tile)}.svg`, words: '' } : { image: null, words: tileWords(tile) }, `${face} ${tile}`);
    }
    await page.click('.call-options button[data-choice="riichi"]');
    assert.ok((await state(page)).callbacks.includes('riichi'));
    await page.click('.game-modes button:nth-child(3)');
    assert.equal((await state(page)).mode, 'physical');
  });
  await check('a selection is said by a region that was already in the page, out of sight', desktop, async page => {
    // A screen reader listens to a live region only once it exists, so the
    // words must change inside one node rather than arrive with a new one.
    // The selection's region is the one just before the turn's prompt; the
    // settings' Export game has an empty one of its own, earlier in the page.
    const region = await page.$('.visually-hidden[role="status"]:has(+ .prompt)');
    const read = () => region.evaluate(el => (el.isConnected ? el.textContent : null));
    assert.equal(await read(), 'Selected: 1 characters');
    await page.click('.confirm-discard button:last-child');
    await page.waitForFunction(() => !document.querySelector('.confirm-discard'));
    assert.equal(await read(), '');
    await page.click('.hand button[data-hand-index="1"]');
    await page.waitForSelector('.confirm-discard');
    assert.equal(await read(), 'Selected: 2 characters');
    assert.deepEqual(await region.evaluate(el => {
      const box = el.getBoundingClientRect(), style = getComputedStyle(el);
      return { width: box.width, height: box.height, position: style.position, display: style.display, clip: style.clipPath };
    }), { width: 1, height: 1, position: 'absolute', display: 'block', clip: 'inset(50%)' });
  });
  await check("the turn's prompt says its sentence alone, and the hand's description, no live region, names the keys", desktop, async page => {
    // The prompt's sentence is a live region, which a screen reader hears as
    // the turn comes. The keys are out of sight, as the page's other unseen
    // words are, in what the hand names as its description, which is no live
    // region and repeats nothing of the prompt: read as the hand takes focus,
    // it does not say the turn a second time.
    assert.deepEqual(await page.$eval('.prompt', el => [el.textContent.trim(), el.querySelector('[role="status"]')?.textContent.trim(), el.getAttribute('role')]),
      ['Your turn. Select a tile, then confirm the discard.', 'Your turn. Select a tile, then confirm the discard.', null]);
    assert.deepEqual(await page.$eval('#hand-help', el => {
      const box = el.getBoundingClientRect();
      return { text: el.textContent, width: box.width, height: box.height, clip: getComputedStyle(el).clipPath,
        live: el.getAttribute('role') ?? el.getAttribute('aria-live') ?? el.closest('[role="status"], [aria-live]')?.tagName ?? null };
    }), { text: 'Focus your hand to use arrows and Enter.', width: 1, height: 1, clip: 'inset(50%)', live: null });
    const hand = await page.accessibility.snapshot({ root: await page.$('.hand'), interestingOnly: false });
    assert.equal(hand?.name, 'your tiles');
    assert.equal(hand?.description, 'Focus your hand to use arrows and Enter.');
  });
  await check('real offline status reacts to a parent update and invokes download once', desktop, async page => {
    await openPanel(page, '.offline-settings > summary');
    assert.match(await page.$eval('[data-ai-status]', el => el.textContent), /Interrupted fixture download/);
    await page.focus('[data-download-ai]');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('[data-offline-status]').textContent.includes('game + AI ready'));
    assert.equal(await page.$('[data-download-ai]'), null);
    // The button is gone, and focus with it, to the name of its section.
    await page.waitForFunction(() => document.activeElement?.matches('[data-offline-status]'), { timeout: 5000 });
    assert.deepEqual((await state(page)).callbacks, ['download']);
  });
  await check('the export section offers finished hands only, says so and saves through the parent', desktop, async page => {
    await page.click('.game-export > summary');
    const button = () => page.$eval('.game-export [data-save-game]', el => ({ disabled: el.disabled, text: el.textContent.trim() }));
    assert.match(await page.$eval('.game-export', el => el.textContent), /from East 1 on.*hand being played is left out until it ends/s);
    assert.deepEqual(await button(), { disabled: true, text: 'No hand has finished yet' });
    await page.click('[data-fixture-finish-hand]');
    await page.waitForFunction(() => !document.querySelector('.game-export [data-save-game]').disabled);
    assert.deepEqual(await button(), { disabled: false, text: 'Save 1 finished hand' });
    await page.click('[data-fixture-finish-hand]');
    await page.waitForFunction(() => document.querySelector('.game-export [data-save-game]').textContent.includes('2 finished hands'));
    await page.click('.game-export [data-save-game]');
    assert.deepEqual((await state(page)).callbacks, ['save-game:2']);
    // On a phone the same section sits in the settings dialog, still open.
    await page.setViewport(phone);
    await page.waitForFunction(() => document.querySelector('.game-export')?.closest('.settings-dialog'));
    await openSettings(page);
    assert.equal(await page.$eval('.settings-dialog .game-export', el => el.open), true);
    await page.click('.settings-dialog .game-export [data-save-game]');
    assert.deepEqual((await state(page)).callbacks, ['save-game:2', 'save-game:2']);
  });
  await check('a button beside a paragraph in the settings is as high as a button, not as the paragraph', desktop, async page => {
    await openPanel(page, '.offline-settings > summary');
    await openPanel(page, '.game-export > summary');
    for (const button of ['[data-download-ai]', '.game-export [data-save-game]']) {
      const seen = await page.$eval(button, el => {
        // Whichever paragraph the letters put it beside is one of many lines.
        const others = [...el.parentElement.children].filter(other => other.matches('p:not(.visually-hidden)'));
        for (const other of others) other.style.minHeight = '120px';
        const box = el.getBoundingClientRect(), beside = others.map(other => other.getBoundingClientRect()).filter(its => its.top < box.bottom && its.bottom > box.top);
        return { height: box.height, beside: beside.length };
      });
      assert.ok(seen.beside > 0, `${button} stands beside a paragraph`);
      assert.ok(Math.abs(seen.height - 44) <= 1, `${button} is ${seen.height} pixels high`);
    }
  });
  await check('the trained network picker shows the network that plays and asks the parent for another', desktop, async page => {
    // The fixture plays the default, and declines every pick.
    assert.equal(await page.$eval('[data-trained-network]', el => el.textContent.trim()), `Trained network ${MANIFEST.version}`);
    await page.click('.network-choice > summary');
    const picker = 'select[aria-label="Version of the trained network"]';
    assert.deepEqual(await page.$$eval(`${picker} option`, options => options.map(option => [option.value, option.textContent.trim()])),
      NETWORKS.map(network => [network.version, network === MANIFEST ? `${network.version} (default)` : network.version]));
    assert.match(await page.$eval('.network-choice', el => el.textContent), /Changing it reloads the page/);
    await page.select(picker, NETWORKS[1].version);
    assert.deepEqual((await state(page)).callbacks, [`network:${NETWORKS[1].version}`]);
    assert.equal(await page.$eval(picker, el => el.value), MANIFEST.version, 'a pick the parent declines leaves the playing network on show');
    // The offline panel names the network a page saves.
    await page.click('.offline-settings > summary');
    assert.match(await page.$eval('[data-ai-status]', el => el.textContent), new RegExp(`Trained AI ${MANIFEST.version.replaceAll('.', '\\.')} — optional`));
  });
  await check('native compact modal traps focus, blocks the hand and restores its opener', phone, async page => {
    await openSettings(page);
    assert.equal(await page.evaluate(() => document.activeElement.hasAttribute('data-close-settings')), true);
    await page.evaluate(() => document.querySelector('.hand button').focus());
    assert.equal(await page.evaluate(() => document.querySelector('.settings-dialog').contains(document.activeElement)), true);
    for (const expanded of [false, true]) {
      if (expanded) {
        await openPanel(page, '.options > summary');
        await openPanel(page, '.offline-settings > summary');
      }
      for (const reverse of [false, true]) {
        if (reverse) await page.keyboard.down('Shift');
        try {
          for (let i = 0; i < 18; i++) {
            await page.keyboard.press('Tab');
            assert.equal(await page.evaluate(() => document.querySelector('.settings-dialog').contains(document.activeElement)), true,
              `${reverse ? 'Shift+Tab' : 'Tab'} escaped the modal (expanded=${expanded})`);
          }
        } finally { if (reverse) await page.keyboard.up('Shift'); }
      }
    }
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !document.querySelector('.settings-dialog[open]'));
    assert.equal(await page.evaluate(() => document.activeElement.matches('.settings-trigger')), true);
    assert.equal((await state(page)).settingsOpen, false);
  });
  await check('responsive changes preserve preferences, release modality and remove listeners on unmount', phone, async page => {
    await openSettings(page);
    await openPanel(page, '.options > summary');
    await page.click('.options input[type=checkbox]');
    await page.setViewport(desktop);
    await page.waitForFunction(() => !document.querySelector(':modal') && document.activeElement.matches('.options > summary'));
    assert.equal((await state(page)).hints, false);
    assert.equal((await state(page)).settingsOpen, false);
    await page.setViewport(phone);
    await page.waitForFunction(() => document.activeElement.matches('.settings-trigger'));
    await openSettings(page);
    assert.equal(await page.$eval('.options input[type=checkbox]', el => el.checked), false);
    await page.evaluate(() => window.unmountFixture());
    assert.equal(await page.$('dialog'), null);
    await page.setViewport(desktop);
  });
  await check('settings-to-opponent dialog handoff keeps a single modal and independent draft', phone, async page => {
    await openSettings(page);
    await page.click('.edit-table');
    await page.waitForSelector('.custom-dialog[open]');
    assert.equal(await page.$$eval(':modal', els => els.length), 1);
    assert.equal(await page.$eval('.settings-dialog', el => el.open), false);
    await page.select('.opponent-fields select', 'beginner');
    await page.click('.custom-actions button:first-child');
    assert.deepEqual((await state(page)).opponents, ['club', 'club', 'club']);
    await page.waitForFunction(() => document.activeElement.matches('.settings-trigger'));
    await openSettings(page);
    await page.click('.edit-table');
    assert.deepEqual(await page.$$eval('.opponent-fields select', els => els.map(el => el.value)), ['club', 'club', 'club']);
    await page.keyboard.press('Escape');
  });
  await check('a seat in play says a call, and a seat in a review says none, at the call or a step back from it', desktop, async page => {
    const words = () => page.evaluate(() => Object.fromEntries([...document.querySelectorAll('[data-fixture-seat]')]
      .map(el => [el.dataset.fixtureSeat, el.querySelector('.called')?.textContent ?? null])));
    assert.deepEqual(await words(), { play: null, review: null });
    await page.click('[data-fixture-call]');
    await page.waitForSelector('[data-fixture-seat="play"] .called');
    assert.deepEqual(await words(), { play: 'Chii', review: null });
    assert.deepEqual(await page.$$eval('[data-fixture-seat="review"] [role="status"]', lines => lines.map(el => el.textContent)), ['', '']);
    // Back before the call within the time a call is said for: the seat in
    // the review must not go on claiming it.
    await page.click('[data-fixture-uncall]');
    assert.equal((await words()).review, null);
  });
  await check('a quad after riichi is said, riichi once, and the first call of a new hand even where the last one ended with the same set', desktop, async page => {
    // Everything the seat's lines come to say, as they say it.
    await page.evaluate(() => {
      const seat = document.querySelector('[data-fixture-seat="play"]'), lines = [...seat.querySelectorAll('[role="status"]')], known = lines.map(() => '');
      window.said = [];
      new MutationObserver(() => lines.forEach((line, at) => { if (line.textContent !== known[at]) { known[at] = line.textContent; if (known[at]) window.said.push(known[at]); } }))
        .observe(seat, { subtree: true, childList: true, characterData: true });
    });
    const press = async name => { await page.click(`[data-fixture-${name}]`); await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))); };
    const quiet = () => page.waitForFunction(() => document.querySelectorAll('[data-fixture-seat="play"] [role="status"]')[1].textContent === '', { timeout: 8000 });
    await press('riichi');
    await press('quad');
    assert.deepEqual(await page.$$eval('[data-fixture-seat="play"] .called', els => els.map(el => el.textContent)), ['Riichi', 'Kan'], 'riichi in the header, the call over the tiles');
    await quiet();
    assert.deepEqual(await page.evaluate(() => window.said.splice(0)), ['South declared riichi', 'South called kan']);
    await press('deal');
    await quiet();
    await press('deal');
    assert.equal(await page.$eval('[data-fixture-seat="play"] .called', el => el.textContent), 'Chii');
    assert.deepEqual(await page.evaluate(() => window.said.splice(0)), ['South called chii', 'South called chii'], 'a chii in each of two hands');
    // Close upon each other, or both at once: every call is said, the same one again as the second.
    await press('pon');
    await press('pon');
    await quiet();
    await press('uncall');
    await press('both');
    assert.equal(await page.$eval('[data-fixture-seat="play"] .called', el => el.textContent), 'Pon', 'the badge has the last');
    assert.deepEqual(await page.evaluate(() => window.said), ['South called pon', 'South called pon twice', 'South called chii and pon']);
  });
  await check("the review's filter says what it keeps as it is pressed, goes quiet once a review going on has changed what it said, and says there is none only once every hand is reviewed", desktop, async page => {
    const option = name => `[data-fixture-filter] [data-filter-option="${name}"]`;
    const said = () => page.$eval('[data-fixture-filter] [data-filter-said]', el => el.textContent);
    const focused = name => page.$eval(option(name), el => el === document.activeElement);
    assert.equal(await said(), '', 'the line waits in the page, empty');
    await page.click(option('flagged'));
    assert.equal(await said(), '2 flagged decisions.');
    // A hand reviewed meanwhile flags another decision. The press is a
    // script's, which moves no focus, so the line cannot have gone quiet for
    // focus leaving the buttons: it goes quiet for the count it has outgrown.
    await page.$eval('[data-fixture-flag]', el => el.click());
    await page.waitForFunction(selector => document.querySelector(selector).textContent.trim() === 'Flagged (3)', { timeout: 5000 }, option('flagged'));
    assert.equal(await focused('flagged'), true, 'focus is still on the button pressed');
    await page.waitForFunction(() => document.querySelector('[data-fixture-filter] [data-filter-said]').textContent === '', { timeout: 5000 });
    // Pressed again, it gives the counts as they now stand, the other filter's too.
    await page.click(option('differed'));
    assert.equal(await said(), '6 decisions where Trained AI differed, 3 of them flagged.');
    assert.equal(await page.$eval(option('differed'), el => el.getAttribute('aria-pressed')), 'true');
    // And focus leaving the buttons quiets it, as before.
    await page.focus('[data-fixture-flag]');
    await page.waitForFunction(() => document.querySelector('[data-fixture-filter] [data-filter-said]').textContent === '', { timeout: 5000 });
    // A filter that holds no decision says so of the review as it stands:
    // that there is none yet while a hand is still to review, which may hold
    // one, and that there is none only once every hand is reviewed.
    await page.$eval('[data-fixture-unflag]', el => el.click());
    await page.waitForFunction(selector => document.querySelector(selector).textContent.trim() === 'Flagged (0)', { timeout: 5000 }, option('flagged'));
    await page.click(option('flagged'));
    assert.equal(await said(), 'None flagged yet.');
    // The last hand reviewed, the counts as they were: "yet" is true no
    // longer, so the line goes quiet, and pressed again says there is none.
    await page.$eval('[data-fixture-complete]', el => el.click());
    await page.waitForFunction(() => document.querySelector('[data-fixture-filter] [data-filter-said]').textContent === '', { timeout: 5000 });
    assert.equal(await focused('flagged'), true);
    await page.click(option('flagged'));
    assert.equal(await said(), 'None flagged.');
  });
  await check('scoped wait counts and drawn gaps retain their effective styles without control leakage', desktop, async page => {
    for (const [width, gap] of [[1100, 18], [820, 18], [390, 14]]) {
      await page.setViewport({ width, height: 1000 });
      const style = await page.evaluate(() => {
        const count = document.querySelector('.wait .remaining'), tile = document.querySelector('.wait .tile');
        const drawn = document.querySelector('.hand-tile[data-hand-drawn=true]'), button = drawn.querySelector('button');
        return { position: getComputedStyle(count).position, below: count.getBoundingClientRect().top >= tile.getBoundingClientRect().bottom - 1,
          gap: parseFloat(getComputedStyle(drawn).marginInlineStart), padding: getComputedStyle(button).padding,
          margin: parseFloat(getComputedStyle(button).marginInlineStart), control: button.classList.contains('app-control') };
      });
      assert.deepEqual(style, { position: 'static', below: true, gap, padding: '0px', margin: 0, control: false });
      await page.screenshot({ path: resolve(root, 'test-results', `components-style-${width}.png`), fullPage: true });
    }
  });
} finally {
  await browser?.close();
  await server?.close();
  await report('component checks', resolve(root, 'test-results/components.json'));
}
