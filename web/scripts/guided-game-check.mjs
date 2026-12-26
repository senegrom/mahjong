/** Guided physical games in the production UI, using the real engine and policy. */
import assert from 'node:assert/strict';
import { MANIFEST } from '../src/lib/model-manifest.js';
import { createServer } from 'node:http';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { browserChecks, launchChrome, ownPress, underRing, wordsContrast } from './browser-harness.mjs';
import { observeNetworkRequests } from './network-requests.mjs';
import { createFixtureHandler } from './static-fixture-server.mjs';
import { emptyPosition, parseTiles, PHYSICAL_KEY } from '../src/lib/physical-position.js';
import { GUIDED_KEY, GUIDED_FORMAT, emptyGuided, guidedEvent } from '../src/lib/guided-game.js';
import { SETTINGS_KEY, SAVE_KEY } from '../src/lib/session.js';

const root = resolve(import.meta.dirname, '..'), output = resolve(root, 'test-results');
const server = createServer(createFixtureHandler({ root: resolve(root, 'dist'), publicRoot: resolve(root, 'public') }));
let browser;
const cases = browserChecks();
const saved = page => page.evaluate(key => JSON.parse(localStorage.getItem(key)).game, GUIDED_KEY);
async function stage(page, value) {
  await page.waitForSelector(`.guide-prompt[data-stage="${value}"]`);
  await page.waitForFunction(({ key, value }) => JSON.parse(localStorage.getItem(key))?.game.state.stage === value, {}, { key: GUIDED_KEY, value });
}
async function tile(page, value) { await page.click(`.guide-prompt .palette button[data-tile="${value}"]`); }
async function tileIn(page, palette, value) { await page.click(`.guide-prompt [aria-label="${palette}"] button[data-tile="${value}"]`); }
async function choice(page) { await page.waitForSelector('.record-best'); await stage(page, 'decision'); }
async function button(page, text) {
  // A preceding action may still be rendering its next enabled control.
  await page.waitForFunction(text => [...document.querySelectorAll('.guided-play button')]
    .some(button => button.textContent.trim() === text && !button.matches(':disabled')), {}, text);
  await page.evaluate(text => {
    const button = [...document.querySelectorAll('.guided-play button')].find(b => b.textContent.trim() === text);
    if (!button || button.matches(':disabled')) throw new Error(`Missing enabled button: ${text}`);
    button.click();
  }, text);
}
const check = (name, run) => cases.check(name, async () => run(await cases.openContext(browser)));
async function open(context, width = 1100, { probe } = {}) {
  const page = await context.newPage(); page.problems = [];
  page.on('pageerror', error => page.problems.push(error.message));
  await page.setViewport({ width, height: 900, deviceScaleFactor: 1, hasTouch: width < 600 });
  if (probe !== undefined) await page.evaluateOnNewDocument(({ url, available }) => {
    const realFetch = window.fetch;
    window.fetch = (input, options) => {
      const target = input instanceof Request ? input.url : String(input);
      const method = options?.method ?? (input instanceof Request ? input.method : 'GET');
      if (target === url && method.toUpperCase() === 'HEAD') {
        return Promise.resolve(new Response(null, { status: available ? 200 : 404 }));
      }
      return realFetch(input, options);
    };
  }, { url: `${MANIFEST.origin}/${MANIFEST.object}`, available: probe });
  await page.evaluateOnNewDocument(({ settings, physical, match }) => {
    if (!localStorage.getItem(settings)) localStorage.setItem(settings, JSON.stringify({ version: 2, difficulty: 'club', hints: true }));
    if (!localStorage.getItem(physical)) localStorage.setItem(physical, 'existing position editor draft');
    if (!localStorage.getItem(match)) localStorage.setItem(match, 'existing regular match');
  }, { settings: SETTINGS_KEY, physical: PHYSICAL_KEY, match: SAVE_KEY });
  await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/?mode=guided`, { waitUntil: 'networkidle0' });
  await page.waitForSelector('.guided-controls:not(:disabled)');
  return page;
}
const adviser = '[aria-label="Guided game adviser"]';
/** A new guided game is advised by the trained network. Checks of the guide
 * itself choose Club, so they never wait on the network's download. */
async function club(page) {
  assert.equal(await page.$eval(adviser, el => el.value), 'full', 'a new guided game starts on the trained adviser');
  await page.select(adviser, 'club');
  await page.waitForFunction(key => JSON.parse(localStorage.getItem(key))?.game.state.agent === 'club', {}, GUIDED_KEY);
}
/** Whether focus is on the prompt's heading, where each step hands it: the
 * control that was pressed has gone with the prompt it was in. */
const onHeading = page => page.evaluate(() => document.activeElement === document.querySelector('.guide-prompt h3'));
async function setup(page, seat = '3') {
  await page.select('[aria-label="Your seat"]', seat);
  await page.click('.guide-prompt > .primary'); await stage(page, 'hand');
  assert.equal(await onHeading(page), true, 'focus goes on to the starting hand\'s prompt');
  for (const t of parseTiles('123m456p789s1123z')) await tile(page, t);
  assert.equal(await page.$$eval('.guide-prompt .entered .tile', e => e.length), 13);
  await page.click('.guide-prompt > .primary'); await stage(page, 'dora');
  await tile(page, '7z'); await stage(page, 'turn');
  assert.equal(await onHeading(page), true, 'and on to the first turn\'s');
}
// The next prompt may have its button where the last press was, and the guide
// lets go of one that comes within a double tap's time there (ownPress).
async function nobodyCalled(page) { await ownPress(); await page.click('.no-calls'); await stage(page, 'turn'); }
async function recordBest(page) { await ownPress(); await page.click('.record-best'); }
/** A discard the hand can do nothing with is passed as it is entered: the guide asks at once who else called it. */
async function playOn(page, value) {
  await ownPress(); await tile(page, value); await stage(page, 'responses');
  assert.equal(await onHeading(page), true, 'a discard entered, focus is on the responses\' prompt');
  await nobodyCalled(page);
}
/** Fails unless each of these is wholly on the screen, clear of the game's bar
 * where that stays at the top, within three seconds. */
async function inSight(page, ...selectors) {
  for (const selector of selectors) {
    const where = () => page.evaluate(selector => {
      const box = document.querySelector(selector)?.getBoundingClientRect(), bar = document.querySelector('.bar');
      if (!box) return 'is not there';
      const roof = getComputedStyle(bar).position === 'sticky' ? bar.getBoundingClientRect().bottom : 0;
      return box.height > 0 && box.top >= roof - 1 && box.bottom <= innerHeight + 1 ? '' : `is at ${Math.round(box.top)} to ${Math.round(box.bottom)}, the screen from ${Math.round(roof)} to ${innerHeight}`;
    }, selector);
    let out = await where();
    for (const until = Date.now() + 3000; out && Date.now() < until; out = await where()) await new Promise(done => setTimeout(done, 100));
    assert.equal(out, '', `${selector} ${out}`);
  }
}
/** Opens a guided game told through its own events, as if saved here before. */
async function openSaved(page, game) {
  await page.evaluate(({ key, text }) => localStorage.setItem(key, text), { key: GUIDED_KEY, text: GUIDED_FORMAT.encode(game) });
  await page.reload({ waitUntil: 'networkidle0' });
  await page.waitForSelector('.guided-controls:not(:disabled)'); await stage(page, game.state.stage);
}
/** East's guide, advised by Club, with the 9 characters drawn first: the hand is ready once they go. */
function readyEast(points = 30000) {
  let game = emptyGuided('club');
  game.state.position.players[0].score = points;
  game = guidedEvent(game, { type: 'setup' });
  game.state.position.players[0].hand = parseTiles('123m456p789s1122z');
  for (const event of [{ type: 'hand' }, { type: 'indicator', tile: '7z' }, { type: 'draw', tile: '9m' }]) game = guidedEvent(game, event);
  return game;
}
/** North's guide at the end of South 4: the wall is gone, East's last discard
 * was let pass, and two bets are left on the table. */
function lastHand() {
  const game = emptyGuided('club'), p = game.state.position, scores = [20000, 30000, 28000, 40000];
  Object.assign(p, { seat: 3, turn: 0, phase: 'call', round: 1, kyoku: 4, counters: 1, riichi_sticks: 2, wall: 0, first_turns: false, indicators: ['7z'], pending: '6z' });
  p.players.forEach((player, seat) => { player.score = scores[seat]; });
  p.players[3].hand = parseTiles('123m456p789s1123z');
  p.players[0].discards = [{ tile: '6z', order: 0, riichi: false, drawn: false, claimed: false }];
  Object.assign(game.state, { stage: 'responses', opening: scores });
  return guidedEvent(game, { type: 'continue' });
}
async function loadScoringFixture(page, riichi = false) {
  let game = emptyGuided();
  const p = game.state.position;
  Object.assign(p, { seat: 3, turn: 0, phase: 'call', wall: 50, first_turns: false, indicators: ['7z'], pending: '2z' });
  p.players[3].hand = parseTiles('123m456p789s1112z');
  p.players[0].discards = [{ tile: '2z', order: riichi ? 1 : 0, riichi: false, drawn: false, claimed: false }];
  if (riichi) {
    p.players[3].score = 29000; p.players[3].riichi = 'riichi'; p.riichi_sticks = 1;
    p.players[3].discards = [{ tile: '9p', order: 0, riichi: true, drawn: false, claimed: false }];
  }
  game.state.stage = 'decision'; game.state.opening = [30000,30000,30000,30000];
  game = guidedEvent(game, { type: 'choice', choice: { kind: 'ron' }, choices: [{ kind: 'ron' }] });
  await page.evaluate(({ key, text, settings }) => {
    localStorage.setItem(key, text);
    localStorage.setItem(settings, JSON.stringify({ version: 2, difficulty: 'club', hints: false }));
  }, { key: GUIDED_KEY, text: GUIDED_FORMAT.encode(game), settings: SETTINGS_KEY });
  await page.reload({ waitUntil: 'networkidle0' });
  await page.waitForSelector('.guided-controls:not(:disabled)'); await stage(page, 'over');
}
try {
  await mkdir(output, { recursive: true });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  browser = await launchChrome();
  await check('North walkthrough, automatic suggestions, cancellation, saved undo, opponent call and next hand', async context => {
    const page = await open(context);
    await club(page);
    await setup(page);
    // The prompt's eyebrow was in the borders' gold, 4.2 to 1 on the light
    // theme's prompt in a window 2000 pixels high, whose felt is lightest so
    // far down, under the 4.5 that words this small need.
    await page.setViewport({ width: 1100, height: 2000, deviceScaleFactor: 1 });
    for (const theme of ['light', 'dark']) {
      await page.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: theme }]);
      const seen = await wordsContrast(page, '.guide-prompt .eyebrow');
      assert.ok(seen.ratio >= 4.5, `the prompt's eyebrow in the ${theme} theme: ${seen.colour} at ${seen.opacity} on ${seen.ground}, ${seen.ratio.toFixed(2)}`);
    }
    await page.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: 'light' }]);
    await page.setViewport({ width: 1100, height: 900, deviceScaleFactor: 1 });
    // The question is asked once: the palette's own line does not say it a
    // second time, though the group of its tiles is still called by it.
    const asked = await page.evaluate(() => {
      const entry = document.querySelector('.guide-prompt > .tile-entry');
      return [document.querySelector('.guide-prompt h3').textContent, entry.querySelector('.palette').getAttribute('aria-label'),
        entry.querySelector('.entry-label').getClientRects().length];
    });
    assert.deepEqual(asked, ['East discard?', 'East discard?', 0]);
    for (const [seat, t] of ['9m', '8m', '7m'].entries()) {
      assert.equal((await saved(page)).state.nextSeat, seat);
      await playOn(page, t);
    }
    // East's first discard, entered as the 9 characters, was the 9 circles:
    // it is put right in place, a step of its own that Undo takes back.
    const first = () => page.evaluate(key => JSON.parse(localStorage.getItem(key)).game.state.position.players[0].discards[0].tile, GUIDED_KEY);
    await page.click('.remembered .correct > summary');
    await page.select('[aria-label="Where the tile to correct is"]', '0');
    await page.select('[aria-label="Which tile to correct"]', '0');
    await page.click('.correct .tile-entry summary');
    // A correction that is refused is said under the palette it was pressed in.
    await page.click('.correct .palette button[data-tile="9m"]');
    await page.waitForFunction(() => document.querySelector('.correct [role="alert"]')?.textContent === 'It is already that tile');
    assert.equal(await page.$('.guide-prompt .failure'), null);
    await page.click('.correct .palette button[data-tile="9p"]');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.log.at(-1) === 'Corrected East’s discard: 9 characters → 9 circles', {}, GUIDED_KEY);
    assert.equal(await first(), '9p');
    assert.equal(await page.$('.correct [role="alert"]'), null);
    assert.equal(await page.$eval('.guided-seats section:first-child .pool .tile', el => el.dataset.tile), '9p', 'the remembered table shows it');
    await button(page, 'Undo last step');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.state.position.players[0].discards[0].tile === '9m', {}, GUIDED_KEY);
    assert.match(await page.$eval('.guide-prompt h3', el => el.textContent), /draw/);
    await tile(page, '4z'); await choice(page);
    let game = await saved(page);
    assert.equal(game.state.position.wall, 66);
    assert.equal(game.state.position.players[3].hand.length, 14);
    assert.ok(await page.$('.held-tiles .tile.selected'));
    assert.equal(await page.$eval('.weight-row.best', el => getComputedStyle(el).borderColor), 'rgb(78, 163, 255)');
    const selector = '.weight-row:not(.best) .choice-action';
    page.once('dialog', dialog => dialog.dismiss()); await page.click(selector);
    assert.deepEqual((await saved(page)).state, game.state);
    await ownPress();
    page.once('dialog', dialog => dialog.accept()); await page.click(selector);
    await stage(page, 'responses');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.state.stage === 'responses', {}, GUIDED_KEY);
    const recorded = await saved(page);
    assert.equal(recorded.state.position.players[3].hand.length, 13);
    await page.reload({ waitUntil: 'networkidle0' }); await stage(page, 'responses');
    assert.deepEqual((await saved(page)).state, recorded.state);
    await button(page, 'Undo last step'); await choice(page);
    assert.deepEqual((await saved(page)).state, game.state);
    await page.screenshot({ path: resolve(output, 'guided-game-desktop.png'), fullPage: true });
    // A specific legal alternative lets East call a pon from our discard.
    const tileChoice = '.held-tiles button[data-tile="4z"]';
    page.once('dialog', dialog => dialog.accept()); await page.click(tileChoice);
    await stage(page, 'responses');
    await page.click('.guide-prompt details summary');
    await page.select('[aria-label="Who called?"]', '0');
    await page.select('[aria-label="Opponent call"]', 'pon');
    await button(page, 'Record opponent call'); await stage(page, 'claim-response');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.state.stage === 'claim-response', {}, GUIDED_KEY);
    await page.reload({ waitUntil: 'networkidle0' }); await stage(page, 'claim-response');
    await nobodyCalled(page);
    assert.equal((await saved(page)).state.nextSeat, 0);
    await tile(page, '6z'); await stage(page, 'responses');
    assert.equal((await saved(page)).state.position.wall, 66, 'pon discard has no draw');
    await page.click('.end-hand summary');
    await page.select('.end-hand select', 'Other hand end'); // Explicit manual adjudication, not a fabricated tsumo.
    page.once('dialog', dialog => dialog.accept()); await button(page, 'Record hand result');
    await stage(page, 'over'); await button(page, 'Next hand · dealer moves'); await stage(page, 'setup');
    game = await saved(page);
    assert.equal(game.state.position.seat, 2); assert.equal(game.state.position.kyoku, 2);
    assert.ok(game.log.length > 10);
    assert.deepEqual(await page.evaluate(({ physical, match }) => [localStorage.getItem(physical), localStorage.getItem(match)], { physical: PHYSICAL_KEY, match: SAVE_KEY }), ['existing position editor draft', 'existing regular match']);
    assert.deepEqual(page.problems, []);
  });
  await check('a negative score keeps its minus sign while it is typed', async context => {
    const page = await open(context);
    const field = '[aria-label="Your points"]';
    // Replace the whole value the usual way: select it, then type. Before
    // the fix the lone minus emptied the field and this saved 500.
    await page.focus(field);
    await page.keyboard.down('Control'); await page.keyboard.press('KeyA'); await page.keyboard.up('Control');
    await page.keyboard.type('-500');
    await page.waitForFunction(key => {
      const position = JSON.parse(localStorage.getItem(key))?.game.state.position;
      return position?.players[position.seat].score === -500;
    }, {}, GUIDED_KEY);
    assert.equal(await page.$eval(field, el => el.value), '-500');
    assert.deepEqual(page.problems, []);
  });
  await check('a fifth copy typed into the starting hand is refused, and what was typed stays to be corrected', async context => {
    const page = await open(context);
    // Pressed by keyboard, the step hands focus to the next prompt's heading
    // and shows its ring there.
    await page.focus('.guide-prompt > .primary'); await page.keyboard.press('Enter'); await stage(page, 'hand');
    assert.deepEqual(await page.evaluate(() => {
      const heading = document.querySelector('.guide-prompt h3');
      return [document.activeElement === heading, heading.matches(':focus-visible'), heading.textContent];
    }), [true, true, 'Choose your first 13 tiles']);
    const field = '[aria-label="Your starting hand in tile notation"]';
    const entered = () => page.$$eval('.guide-prompt .entered .tile', tiles => tiles.length);
    // Its example is in the field's own colour: the browser's grey was 3.1 to 1 there.
    assert.deepEqual(await page.$eval(field, el => {
      const own = getComputedStyle(el), example = getComputedStyle(el, '::placeholder');
      return [example.color === own.color, Number(example.opacity) >= .7];
    }), [true, true], 'the example can be read');
    await page.type(field, '11111m'); await page.keyboard.press('Enter');
    // Nothing was entered, so the refusal names no entry to undo.
    await page.waitForFunction(() => document.querySelector('.guide-prompt .failure')?.textContent
      === 'All four copies of 1 characters are already accounted for.');
    assert.equal(await page.$eval(field, el => el.value), '11111m', 'what was typed is kept');
    assert.equal(await entered(), 0);
    // One character taken out, it is entered, and the field is emptied.
    await page.focus(field); await page.keyboard.press('End'); await page.keyboard.press('ArrowLeft'); await page.keyboard.press('Backspace');
    assert.equal(await page.$eval(field, el => el.value), '1111m');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelectorAll('.guide-prompt .entered .tile').length === 4);
    assert.equal(await page.$eval(field, el => el.value), '');
    assert.equal(await page.$('.guide-prompt .failure'), null);
    assert.deepEqual(page.problems, []);
  });
  await check('a refused correction is said under its palette and leaves the prompt\'s own refusal on screen', async context => {
    const page = await open(context);
    // North holds all four 1 characters; East has thrown the 9 characters and
    // South is to discard.
    let game = emptyGuided('club');
    game.state.position.seat = 3;
    game = guidedEvent(game, { type: 'setup' });
    game.state.position.players[3].hand = parseTiles('1111m456p789s123z');
    for (const event of [{ type: 'hand' }, { type: 'indicator', tile: '7z' }, { type: 'discard', tile: '9m' }]) game = guidedEvent(game, event);
    game = guidedEvent(game, { type: 'choice', choice: { kind: 'pass' }, choices: [{ kind: 'pass' }] });
    game = guidedEvent(game, { type: 'continue' });
    await page.evaluate(({ key, text }) => localStorage.setItem(key, text), { key: GUIDED_KEY, text: GUIDED_FORMAT.encode(game) });
    await page.reload({ waitUntil: 'networkidle0' });
    await page.waitForSelector('.guided-controls:not(:disabled)'); await stage(page, 'turn');
    // South's 1 characters would be a fifth copy: the prompt says so.
    await tile(page, '1m');
    const refusal = 'All four copies of 1 characters are already accounted for. Correct the one entered by mistake, or undo back to it.';
    await page.waitForFunction(text => document.querySelector('.guide-prompt .failure')?.textContent === text, {}, refusal);
    // A correction refused below is said under its palette, and the prompt's line stays.
    await page.click('.remembered .correct > summary');
    await page.select('[aria-label="Where the tile to correct is"]', 'hand');
    await page.select('[aria-label="Which tile to correct"]', '1m');
    await page.click('.correct .tile-entry summary');
    await page.click('.correct .palette button[data-tile="1m"]');
    await page.waitForFunction(() => document.querySelector('.correct [role="alert"]')?.textContent === 'It is already that tile');
    assert.equal(await page.$eval('.guide-prompt .failure', el => el.textContent), refusal);
    // Undone back past East's only discard, Where is the hand again, not a
    // blank seat that has no discards left, and Which is chosen afresh. The
    // refusal goes with another choice, and so does the next with an Undo.
    const where = '[aria-label="Where the tile to correct is"]', which = '[aria-label="Which tile to correct"]';
    await page.select(where, '0'); await page.select(which, '0');
    await page.waitForFunction(() => !document.querySelector('.correct [role="alert"]'));
    await page.click('.correct .palette button[data-tile="9m"]');
    await page.waitForSelector('.correct [role="alert"]');
    await button(page, 'Undo last step');
    await page.waitForFunction(() => !document.querySelector('.correct [role="alert"]'));
    for (let i = 0; i < 2; i++) await button(page, 'Undo last step');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.state.position.players[0].discards.length === 0, {}, GUIDED_KEY);
    await page.waitForFunction(where => document.querySelector(where).value === 'hand', {}, where);
    assert.deepEqual(await page.$eval(where, el => [el.selectedIndex, el.selectedOptions[0]?.textContent]), [0, 'Your hand']);
    assert.equal(await page.$eval(which, el => el.value), '');
    assert.deepEqual(page.problems, []);
  });
  await check('a dora indicator and a chii are put right from Correct a tile\'s list', async context => {
    const page = await open(context);
    // South called East's 4 characters: entered from the 4, it was from the 3.
    let game = emptyGuided('club');
    game.state.position.seat = 3;
    game = guidedEvent(game, { type: 'setup' });
    game.state.position.players[3].hand = parseTiles('123m456p789s1123z');
    for (const event of [{ type: 'hand' }, { type: 'indicator', tile: '7z' }, { type: 'discard', tile: '4m' },
      { type: 'choice', choice: { kind: 'pass' }, choices: [{ kind: 'pass' }] }, { type: 'call', seat: 1, kind: 'chii', tile: '4m' }, { type: 'continue' }]) game = guidedEvent(game, event);
    await openSaved(page, game);
    const where = '[aria-label="Where the tile to correct is"]', which = '[aria-label="Which tile to correct"]';
    const options = selector => page.$$eval(`${selector} option`, options => options.map(option => option.textContent.trim()));
    const press = tile => page.click(`.correct .palette button[data-tile="${tile}"]`);
    const corrected = line => page.waitForFunction((key, line) => JSON.parse(localStorage.getItem(key)).game.log.at(-1) === line, {}, GUIDED_KEY, line);
    await page.click('.remembered .correct > summary'); await page.click('.correct .tile-entry summary');
    assert.deepEqual(await options(where), ['Your hand', 'Dora indicators', 'East discards', 'South chii']);
    await page.select(where, 'dora');
    assert.deepEqual(await options(which), ['Choose tile', '1 · red dragon']);
    // By keyboard, with Enter held down too long: one correction, and no word about another.
    await page.select(which, '0'); await page.focus('.correct .palette button[data-tile="6z"]');
    for (let down = 0; down < 4; down++) await page.keyboard.down('Enter');
    await page.keyboard.up('Enter');
    await corrected('Corrected a dora indicator: red dragon → green dragon');
    assert.equal(await page.$('.correct [role="alert"]'), null);
    assert.equal(await page.$eval('.indicators .tile', el => el.getAttribute('aria-label')), 'green dragon');
    await page.select(where, 'chii-1');
    assert.deepEqual(await options(which), ['Choose tile', '4–5–6 characters']);
    assert.equal(await page.$eval('.correct .entry-label', el => el.textContent), 'Its lowest tile');
    await page.select(which, '0'); await press('5m');
    await page.waitForFunction(() => document.querySelector('.correct [role="alert"]')?.textContent === 'The chii must still hold the 4 characters it called');
    await press('3m');
    await corrected('Corrected South’s chii: 4–5–6 characters → 3–4–5 characters');
    assert.deepEqual((await saved(page)).state.position.players[1].melds.map(set => [set.kind, set.tile, set.claimed_tile]), [['chii', '3m', '4m']]);
    // The call undone with them, South has no chii, and Where is the hand again.
    for (let i = 0; i < 4; i++) await button(page, 'Undo last step');
    await stage(page, 'responses');
    assert.deepEqual(await options(where), ['Your hand', 'Dora indicators', 'East discards']);
    assert.equal(await page.$eval(where, el => el.value), 'hand');
    assert.deepEqual(page.problems, []);
  });
  await check('a press on the ringed tile records the riichi advised on it, and below 1,000 points a riichi is recorded on a borrowed bet', async context => {
    const page = await open(context), questions = [];
    page.on('dialog', dialog => { questions.push(dialog.message()); void dialog.accept(); });
    const east = async () => (await saved(page)).state.position.players[0], question = 'Record this physical move: declares riichi on the 9 characters?';
    await openSaved(page, readyEast()); await choice(page);
    assert.equal(await page.$eval('.weight-row.best', el => el.dataset.choice), 'declares riichi on the 9 characters', 'Club advises riichi');
    assert.equal(await page.$('.borrowed'), null);
    await page.click('.held-tiles button.selected[data-tile="9m"]'); await stage(page, 'responses');
    assert.deepEqual([(await east()).riichi, (await east()).score], ['double', 29000]);
    // On 900 no agent offers it: the player's own is recorded beside the advice.
    await openSaved(page, readyEast(900)); await choice(page);
    assert.deepEqual(await page.$$eval('.weight-row', rows => rows.filter(row => /riichi/.test(row.dataset.choice)).length), 0);
    await page.click('.borrowed summary');
    await button(page, 'declares riichi on the 9 characters'); await stage(page, 'responses');
    assert.deepEqual([(await east()).riichi, (await east()).score, (await saved(page)).state.position.riichi_sticks], ['double', -100, 1]);
    assert.deepEqual(questions, [question, question]);
    assert.deepEqual(page.problems, []);
  });
  for (const height of [664, 844]) await check(`on a phone 390x${height} what answers a press is on the screen, where the browser does not follow by itself too`, async context => {
    const page = await open(context, 390);
    page.on('dialog', dialog => void dialog.accept());
    await page.setViewport({ width: 390, height, deviceScaleFactor: 1, hasTouch: true });
    // North holds three 1 characters, and the fourth is the indicator; East has thrown the 9 characters.
    let game = emptyGuided('club');
    game.state.position.seat = 3;
    game = guidedEvent(game, { type: 'setup' });
    game.state.position.players[3].hand = parseTiles('111m456p789s1234z');
    for (const event of [{ type: 'hand' }, { type: 'indicator', tile: '1m' }, { type: 'discard', tile: '9m' },
      { type: 'choice', choice: { kind: 'pass' }, choices: [{ kind: 'pass' }] }, { type: 'continue' }]) game = guidedEvent(game, event);
    await openSaved(page, game);
    // Safari before 27 does not move the page as what is above changes its height.
    await page.addStyleTag({ content: '* { overflow-anchor: none !important; }' });
    const question = '.guide-prompt h3', failure = '.guide-prompt .failure';
    // A refused tile says why, and another is taken: each press is made with
    // its tile in the middle of the screen, the last rows' far under the question.
    await tile(page, '1m'); await page.waitForSelector(failure); await inSight(page, failure);
    await tile(page, '6z'); await stage(page, 'responses'); await inSight(page, question, '.no-calls');
    await nobodyCalled(page); await inSight(page, question);
    await playOn(page, '7z'); await inSight(page, question);
    // At the player's own turn the button and what it records come before the advice.
    await tile(page, '4z'); await choice(page); await inSight(page, question, '.record-best', '.recommendation');
    await recordBest(page); await stage(page, 'responses'); await inSight(page, question, '.no-calls');
    // West wins by its own draw, recorded under East's and South's palettes: the form from its beginning.
    await nobodyCalled(page); await playOn(page, '6z'); await playOn(page, '6z');
    await page.click('.end-hand summary'); await page.select('.end-hand select', 'Tsumo');
    await page.select('.end-hand label:nth-child(2) select', '2');
    await page.click('.end-hand button'); await stage(page, 'over');
    await inSight(page, question, '.guided-result h4', '.guided-result .entry-label');
    // Calculate hand settlement as the last thing on the screen: the refusal, then the preview.
    const field = '[aria-label="West revealed concealed hand in tile notation"]', enter = async tiles => { await page.type(field, tiles); await page.keyboard.press('Enter'); };
    const calculate = async () => {
      await page.$eval('.guided-result > .primary', button => { button.scrollIntoView({ block: 'end' }); button.click(); });
      await page.waitForSelector('.guided-result .answer'); await inSight(page, '.guided-result .answer');
    };
    await tileIn(page, 'Winning drawn tile', '9s'); await enter('234m456p234s88p9s'); await calculate();
    assert.equal(await page.$eval('.guided-result [role="alert"]', el => el.textContent), 'West needs 13 tiles here, and has 12');
    await enter('9s'); await page.waitForFunction(() => !document.querySelector('.guided-result .answer')); await calculate();
    assert.equal(await page.$eval('.guided-result h4.answer', el => el.textContent), 'Settlement preview');
    assert.deepEqual(page.problems, []);
  });
  await check('on a phone a correction that lets the hand take the tile on offer goes to the question it opens', async context => {
    const page = await open(context, 390);
    await page.setViewport({ width: 390, height: 664, deviceScaleFactor: 1, hasTouch: true });
    // North's south wind was entered as a west wind, so the guide passed on East's, which completes the hand.
    let game = emptyGuided('club');
    game.state.position.seat = 3;
    game = guidedEvent(game, { type: 'setup' });
    game.state.position.players[3].hand = parseTiles('123m456p789s1113z');
    for (const event of [{ type: 'hand' }, { type: 'indicator', tile: '7z' }]) game = guidedEvent(game, event);
    await openSaved(page, game);
    await page.addStyleTag({ content: '* { overflow-anchor: none !important; }' });
    await tile(page, '2z'); await stage(page, 'responses');
    await page.click('.remembered .correct > summary'); await page.click('.correct .tile-entry summary');
    await page.select('[aria-label="Which tile to correct"]', '3z');
    await page.click('.correct .palette button[data-tile="2z"]');
    await choice(page); await inSight(page, '.guide-prompt h3', '.record-best', '.recommendation');
    assert.equal(await onHeading(page), true, 'focus goes on to the question too');
    assert.match(await page.$eval('.recommendation', el => el.textContent), /wins on the discard/);
    assert.deepEqual(page.problems, []);
  });
  await check('a double click on a palette records one entry', async context => {
    const page = await open(context);
    let game = guidedEvent(emptyGuided('club'), { type: 'setup' });
    game.state.position.players[0].hand = parseTiles('123m456p789s1123z');
    game = guidedEvent(game, { type: 'hand' });
    await openSaved(page, game);
    // East's own draw is asked next, over a palette like the indicator's.
    await page.click('.guide-prompt .palette button[data-tile="3s"]', { count: 2 });
    await stage(page, 'turn');
    await page.evaluate(() => new Promise(done => setTimeout(done, 400)));
    assert.deepEqual([(await saved(page)).state.stage, (await saved(page)).log.at(-1)], ['turn', 'Dora indicator: 3 bamboo']);
    assert.deepEqual(page.problems, []);
  });
  await check('mobile guided play offers every adviser and honours a saved trained preference', async context => {
    const page = await open(context, 360), modelRequests = [];
    // The network is not a file of this site any more: it comes from the
    // bucket named in the manifest, 59 MB of it, so this is the one check
    // that waits for a real download.
    const network = `${MANIFEST.origin}/${MANIFEST.object}`;
    const stopObserving = await observeNetworkRequests(context, request => {
      if (request.url === network && request.method === 'GET') modelRequests.push(request.url);
    });
    // Club first, then a saved trained preference: see club().
    await club(page);
    await setup(page, '0');
    await tile(page, '4z'); await choice(page);
    const selector = adviser;
    // A typed-in position is replayed into the events the network's encoder
    // needs, so the trained adviser is offered here as it is in a live game.
    assert.deepEqual(await page.$$eval(`${selector} option:not(:disabled)`, options => options.map(o => o.value)), ['beginner', 'club', 'full']);
    assert.equal(await page.$('.weight-row meter'), null, 'Club selection is not a trained percentage');
    assert.equal(await page.$$eval('.held-tiles .copy-count', nodes => nodes.length), 14);
    assert.deepEqual(await underRing(page, '.held-tiles'), { row: 1, numbers: 0 }, 'the advised tile, in the second row, covers no number of the first');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'no horizontal overflow');
    const before = await saved(page);
    // A saved trained preference is kept as the adviser, and the decision it
    // was saved on is advised by the real network, not rewritten.
    before.state.agent = 'full';
    await page.evaluate(({ key, text }) => localStorage.setItem(key, text), { key: GUIDED_KEY, text: GUIDED_FORMAT.encode(before) });
    await page.reload({ waitUntil: 'networkidle0', timeout: 180000 }); await stage(page, 'decision');
    await page.waitForSelector('.guided-controls:not(:disabled)');
    assert.equal(await page.$eval(selector, el => el.value), 'full');
    assert.equal(await page.$eval(`${selector} option[value="full"]`, el => el.disabled), false);
    await page.waitForSelector('.record-best', { timeout: 90000 });
    await stopObserving();
    assert.equal(modelRequests.length, 1, 'trained advice saves exactly one verified network');
    assert.notEqual(await page.$('.weight-row meter'), null, 'a trained suggestion carries its weight');
    assert.equal(await page.$('.failure'), null);
    assert.deepEqual(await saved(page), before, 'loading must preserve the entire saved game');
    await page.select(selector, 'club'); await choice(page);
    const resumed = await saved(page);
    assert.deepEqual(resumed.state.position, before.state.position);
    assert.deepEqual(resumed.log, before.log); assert.deepEqual(resumed.past, before.past);
    assert.equal(resumed.state.agent, 'club');
    await page.screenshot({ path: resolve(output, 'guided-game-mobile.png'), fullPage: true });
    await page.reload({ waitUntil: 'networkidle0' }); await choice(page);
    assert.equal(await page.$eval(selector, el => el.value), 'club');
    assert.equal((await saved(page)).state.position.players[0].hand.length, 14);
    // The trained adviser answers more than the player's own draws: an
    // opponent's discard is asked about where the hand can take it. South's
    // 9m is passed without a word, and West's 1z may be ponned.
    await page.select(selector, 'full');
    await page.waitForSelector('.weight-row meter', { timeout: 90000 });
    await recordBest(page); await stage(page, 'responses');
    await nobodyCalled(page);
    await playOn(page, '9m');
    await tile(page, '1z'); await stage(page, 'decision');
    await page.waitForSelector('.weight-row meter', { timeout: 90000 });
    assert.equal(await page.$('.failure'), null, 'a call is advised, not refused');
    const weights = await page.$$eval('.weight-row meter', meters => meters.map(meter => meter.value));
    assert.equal(weights.length, 2, 'the pon and the pass');
    assert.ok(Math.abs(weights[0] + weights[1] - 1) < 1e-6, String(weights));
    // The hands nobody typed in are hidden, not empty: thirteen tiles each.
    assert.deepEqual(await page.$$eval('.belief .who em', held => held.map(entry => entry.textContent)),
      ['13 tiles', '13 tiles', '13 tiles']);
    // Whichever the network plays, the others' answers are asked for next.
    await recordBest(page); await page.waitForSelector('.guide-prompt:is([data-stage="responses"], [data-stage="claim-response"])');
    assert.deepEqual(page.problems, []);
  });
  await check('physical editor starts on Trained when the network is there and Club preserves the table', async context => {
    const page = await open(context, 360, { probe: true }), position = emptyPosition();
    position.players[0].hand = parseTiles('123m456p789s11234z');
    position.drawn = '4z'; position.indicators = ['5z'];
    await page.evaluate(({ key, position }) => localStorage.setItem(key, JSON.stringify({ version: 1, position })), { key: PHYSICAL_KEY, position });
    await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/?mode=physical`, { waitUntil: 'networkidle0' });
    await page.waitForSelector('.physical-editor:not(:disabled)');
    const selector = '[aria-label="Physical play agent"]';
    // Draft readiness and model availability are independent. Control HEAD
    // here and wait for the actual default; the separate guided case above
    // still downloads and runs the real model.
    await page.waitForFunction(selector => document.querySelector(selector)?.value === 'full', {}, selector);
    assert.equal(await page.$eval(selector, el => el.value), 'full');
    assert.deepEqual(await page.$$eval(`${selector} option:not(:disabled)`, options => options.map(o => o.value)), ['beginner', 'club', 'full']);
    await page.select(selector, 'club');
    await page.click('.physical-toolbar .primary');
    await page.waitForSelector('.recommendation');
    assert.equal(await page.$eval('.recommendation strong', el => el.textContent), 'Club');
    assert.equal(await page.$('.weight-row meter'), null);
    assert.equal(await page.$('.physical-play .failure'), null);
    const restored = await page.evaluate(key => JSON.parse(localStorage.getItem(key)).position, PHYSICAL_KEY);
    assert.deepEqual(restored, position);
    assert.deepEqual(page.problems, []);
  });
  await check('on a phone a menu with long words has the row to itself, and the short fields stay two to a row', async context => {
    const page = await open(context, 390);
    // Every panel open: whether each menu's field is as wide as its row, by the menu's name.
    const wide = () => page.evaluate(() => {
      document.querySelectorAll('.guided-play details, .physical-play details').forEach(panel => { panel.open = true; });
      return Object.fromEntries([...document.querySelectorAll('.fields > label')].map(label => [label.firstChild.textContent.trim(),
        Math.abs(label.getBoundingClientRect().width - label.parentElement.clientWidth) <= 1]));
    });
    let game = readyEast();
    game = guidedEvent(game, { type: 'choice', choice: { kind: 'discard', tile: '9m' }, choices: [{ kind: 'discard', tile: '9m' }] });
    await openSaved(page, game);
    assert.deepEqual(await wide(), { 'Who called?': true, Call: false, Result: true, Winner: false, Where: true, Which: true });
    // Without touch the page is loaded anew, and its panels are there once the saved game is.
    await page.setViewport({ width: 1100, height: 900 });
    await page.waitForSelector('.guided-controls:not(:disabled) .correct');
    const desktop = await wide();
    assert.ok(Object.keys(desktop).length > 4, JSON.stringify(desktop));
    assert.equal(Object.values(desktop).includes(true), false, 'and nowhere else');
    await page.setViewport({ width: 390, height: 900, hasTouch: true });
    await page.evaluate((key, position) => localStorage.setItem(key, JSON.stringify({ version: 1, position })), PHYSICAL_KEY, emptyPosition());
    await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/?mode=physical`, { waitUntil: 'networkidle0' });
    await page.waitForSelector('.physical-editor:not(:disabled)');
    const fields = await wide();
    for (const name of ['Decision', 'Drawn tile · already in hand', 'Move']) assert.equal(fields[name], true, name);
    for (const name of ['Round wind', 'Hand', 'Honba', 'Riichi bets', 'Tile just claimed', 'Seat', 'Points', 'Declaration']) assert.equal(fields[name], false, name);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'no horizontal overflow');
    assert.deepEqual(page.problems, []);
  });
  await check('two windows stop conflicting edits and reload the newer guided prompt', async context => {
    const a = await open(context); await club(a); await setup(a);
    const b = await open(context); await stage(b, 'turn');
    // Chrome may suspend animation-frame work in the background tab. Clicks
    // and waitForFunction must run in the tab a real user has activated.
    await b.focus('.guide-prompt button:not(:disabled)');
    await a.bringToFront();
    await tile(a, '9m'); await stage(a, 'responses');
    await b.bringToFront();
    await b.waitForFunction(() => document.querySelector('.guided-play [role="alert"]')?.textContent.includes('Another window'));
    assert.equal(await b.$eval('.guided-controls', el => el.disabled), true);
    await b.waitForFunction(() => document.activeElement?.textContent === 'Reload saved game', { timeout: 5000 });
    await button(b, 'Reload saved game'); await stage(b, 'responses');
    assert.equal((await saved(b)).state.position.players[0].discards[0].tile, '9m');
    assert.deepEqual(b.problems, []);
  });
  await check('two windows on one result: Reload saved game brings back the form the other window saved', async context => {
    const a = await open(context), entered = page => page.$$eval('.guided-result .entered .tile', tiles => tiles.map(tile => tile.dataset.tile));
    await loadScoringFixture(a, true);
    const b = await open(context); await stage(b, 'over');
    const ura = '[aria-label="Revealed ura-dora indicators"] button';
    await a.bringToFront();
    await a.click(`${ura}[data-tile="6z"]`);
    await a.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.state.draft?.ura.join() === '6z', {}, GUIDED_KEY);
    await b.bringToFront();
    await b.waitForFunction(() => document.querySelector('.guided-play [role="alert"]')?.textContent.includes('Another window'));
    assert.deepEqual(await entered(b), []);
    await button(b, 'Reload saved game');
    await b.waitForSelector('.guided-controls:not(:disabled)');
    assert.deepEqual(await entered(b), ['6z'], 'the form is the saved one');
    await b.waitForFunction(() => document.activeElement?.matches('.guided-play h3'), { timeout: 5000 });
    // Typed on here, the draft keeps what the other window entered.
    await b.click('.guided-result .entered .tile');
    await b.click(`${ura}[data-tile="5z"]`);
    await b.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.state.draft?.ura.join() === '5z', {}, GUIDED_KEY);
    assert.deepEqual([...a.problems, ...b.problems], []);
  });
  await check('Undo back to a result shows what was typed for it', async context => {
    const page = await open(context), entered = () => page.$$eval('.guided-result .entered .tile', tiles => tiles.map(tile => tile.dataset.tile));
    const settled = wanted => page.waitForFunction((key, wanted) => { const { state } = JSON.parse(localStorage.getItem(key)).game; return state.stage === 'over' && Boolean(state.settlement) === wanted; }, {}, GUIDED_KEY, wanted);
    await loadScoringFixture(page, true);
    await page.click('[aria-label="Revealed ura-dora indicators"] button[data-tile="6z"]');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.state.draft?.ura.join() === '6z', {}, GUIDED_KEY);
    await button(page, 'Calculate hand settlement'); await button(page, 'Apply settlement'); await settled(true);
    await button(page, 'Next hand · dealer moves'); await stage(page, 'setup');
    await button(page, 'Undo last step'); await settled(true);
    await button(page, 'Undo last step'); await settled(false);
    assert.deepEqual(await entered(), ['6z']);
    assert.equal((await saved(page)).state.draft.ura.join(), '6z');
    assert.deepEqual(page.problems, []);
  });
  await check('under Correct a tile the palette stays where it was pressed as another seat\u2019s discard is corrected, whoever advises', async context => {
    const page = await open(context); await club(page); await setup(page);
    await tile(page, '9m'); await stage(page, 'responses'); await nobodyCalled(page);
    await page.waitForFunction(() => document.querySelector('.guided-play .correct'));
    await page.evaluate(() => { for (const el of document.querySelectorAll('.remembered, .correct, .correct .tile-entry details')) el.open = true; });
    await page.select('[aria-label="Where the tile to correct is"]', '0');
    const top = () => page.$eval('.correct .palette', el => el.getBoundingClientRect().top + scrollY), riichi = () => page.$eval('.correct > button', el => [el.textContent, el.disabled]);
    const before = await top();
    await page.$eval('.guide-prompt .tile-entry', el => { el.dataset.kept = 'yes'; });
    assert.deepEqual(await riichi(), ['Riichi was declared with it', true]);
    await page.select('[aria-label="Which tile to correct"]', '0');
    assert.deepEqual(await riichi(), ['Riichi was declared with it', false]);
    assert.equal(await top(), before, 'as the discard is chosen');
    await page.click('.correct .palette button[data-tile="8m"]');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.state.position.players[0].discards[0].tile === '8m', {}, GUIDED_KEY);
    assert.equal(await top(), before, 'and as it is corrected');
    assert.equal(await page.$eval('.guide-prompt .tile-entry', el => el.dataset.kept), 'yes', 'the question is the same, and so is its palette');
    await playOn(page, '9m');
    assert.equal(await page.$eval('.guide-prompt .tile-entry', el => el.dataset.kept ?? null), null, 'the next step has its own');
    assert.deepEqual(page.problems, []);
  });
  await check('on a small phone the settled points are whole, with the bets of a riichi in a column of their own, and the form\u2019s tick boxes keep their size', async context => {
    for (const riichi of [false, true]) {
      const page = await open(context, 320);
      await loadScoringFixture(page, riichi);
      assert.deepEqual([...new Set(await page.$$eval('.guided-result input[type=checkbox]', all => all.map(el => el.getBoundingClientRect().width)))], [20]);
      if (riichi) await page.click('[aria-label="Revealed ura-dora indicators"] button[data-tile="6z"]');
      await button(page, 'Calculate hand settlement');
      await page.waitForSelector('.ledger table');
      assert.deepEqual(await page.$$eval('.ledger thead th', all => all.map(el => el.textContent)), ['Seat', 'Change', ...(riichi ? ['Whole hand'] : []), 'Points']);
      const [held, wide] = await page.$eval('.ledger', el => [el.clientWidth, el.scrollWidth]);
      assert.ok(wide <= held, `${riichi ? 'with' : 'without'} a riichi the table is ${wide} wide in ${held}`);
      assert.deepEqual(page.problems, []);
      await page.close();
    }
  });
  await check('scored ron preview, apply, reload, undo and next hand preserve exact balances', async context => {
    const page = await open(context);
    await loadScoringFixture(page);
    const unpaid = (await saved(page)).state;
    // The winning tile stands in the middle of its line, not on the words' own.
    const middle = () => page.$$eval('.guided-result p > .tile', tiles => tiles.map(tile => {
      const words = document.createRange(), box = tile.getBoundingClientRect(); words.selectNodeContents(tile.parentElement.firstChild);
      const line = words.getBoundingClientRect(); return Math.abs(box.top + box.bottom - line.top - line.bottom) / 2;
    }));
    assert.ok((await middle()).every(off => off < 5), `in the form ${await middle()}`);
    await button(page, 'Calculate hand settlement');
    await page.waitForSelector('[aria-label="North scored hand"]');
    assert.ok((await middle()).length === 2 && (await middle()).every(off => off < 5), `and under the scored hand ${await middle()}`);
    assert.match(await page.$eval('[aria-label="North scored hand"]', el => el.textContent), /1 han · 40 minipoints/);
    assert.match(await page.$eval('[aria-label="North scored hand"]', el => el.textContent), /Round Wind Triplet/);
    assert.deepEqual((await saved(page)).state.position.players.map(p => p.score), [30000,30000,30000,30000], 'preview does not pay');
    await button(page, 'Apply settlement');
    await page.waitForFunction(key => Boolean(JSON.parse(localStorage.getItem(key)).game.state.settlement), {}, GUIDED_KEY);
    const paid = (await saved(page)).state;
    assert.deepEqual(paid.settlement.deltas, [-1300,0,0,1300]);
    assert.deepEqual(paid.position.players.map(p => p.score), [28700,30000,30000,31300]);
    // Pointing at a yaku moves nothing: its words lie over what is below it.
    const place = () => page.$eval('.guided-result .primary', el => el.getBoundingClientRect().top + scrollY), rest = await place();
    for (const name of await page.$$('.guided-result .yaku-name')) {
      await name.hover(); await page.waitForSelector('.guided-result .yaku-note');
      assert.equal(await place(), rest, 'Next hand stays where it was');
    }
    // Under a finger a yaku's name is as high as on Play's result.
    await page.setViewport({ width: 390, height: 900, deviceScaleFactor: 1, hasTouch: true });
    await page.reload({ waitUntil: 'networkidle0' }); await stage(page, 'over');
    await page.waitForSelector('.guided-controls:not(:disabled)');
    const names = await page.$$eval('.guided-result .yaku-name', all => all.map(el => el.getBoundingClientRect().height));
    assert.ok(names.length > 0 && names.every(height => height >= 32), `under a finger ${names}`);
    assert.deepEqual((await saved(page)).state, paid, 'reload verifies without paying twice');
    assert.equal(await page.$$eval('.guided-result button', buttons => buttons.some(b => b.textContent === 'Apply settlement')), false);
    await button(page, 'Undo last step');
    // Undo stays on the over stage. Wait for its asynchronous, locked save,
    // not just the click or the already-present stage, before reading balances.
    await page.waitForFunction(key => {
      const state = JSON.parse(localStorage.getItem(key))?.game.state;
      return state?.stage === 'over' && state.ending && !state.settlement;
    }, {}, GUIDED_KEY);
    assert.deepEqual((await saved(page)).state.position.players.map(p => p.score), [30000,30000,30000,30000]);
    assert.deepEqual((await saved(page)).state, unpaid, 'undo restores the entire unpaid state, including the pot');
    await button(page, 'Calculate hand settlement'); await button(page, 'Apply settlement');
    await page.waitForFunction(key => Boolean(JSON.parse(localStorage.getItem(key)).game.state.settlement), {}, GUIDED_KEY);
    assert.deepEqual((await saved(page)).state, paid, 'reapplying after undo produces the same settlement exactly once');
    await page.screenshot({ path: resolve(output, 'guided-scoring-desktop.png'), fullPage: true });
    await button(page, 'Next hand · dealer moves'); await stage(page, 'setup');
    assert.deepEqual((await saved(page)).state.position.players.map(p => p.score), [30000,30000,31300,28700]);
    assert.deepEqual(page.problems, []);
  });
  await check('a game that ends by the clock is ended after any settled hand, and Undo goes back to it', async context => {
    const page = await open(context);
    page.on('dialog', dialog => void dialog.accept());
    await loadScoringFixture(page);
    // The buttons beside the main one can be read: they were pale words on white.
    const plain = async () => { const seen = await wordsContrast(page, '.guided-result > button:not(.primary)'); assert.ok(seen.ratio >= 4.5, `${seen.text}: ${seen.colour} on ${seen.ground}, ${seen.ratio.toFixed(2)}`); };
    await plain();
    await button(page, 'Calculate hand settlement'); await button(page, 'Apply settlement');
    await page.waitForFunction(key => Boolean(JSON.parse(localStorage.getItem(key)).game.state.settlement), {}, GUIDED_KEY);
    await plain();
    const settled = (await saved(page)).state;
    await button(page, 'End the game here'); await stage(page, 'finished');
    assert.equal(await page.$eval('.standings h2', el => el.textContent.trim()), 'You finished 1st');
    assert.deepEqual(await page.$$eval('.standings tbody tr', rows => rows.map(row => [row.cells[1].textContent.trim(), row.cells[4].textContent.trim()])),
      [['You', '+16,300'], ['South', '0'], ['West', '0'], ['East', '−16,300']]);
    assert.equal(await page.evaluate(() => document.activeElement?.matches('.standings h2')), true);
    await button(page, 'Undo last step'); await stage(page, 'over');
    assert.deepEqual((await saved(page)).state, settled);
    // And after a hand ended by hand.
    const ending = kind => page.waitForFunction((key, kind) => { const { state } = JSON.parse(localStorage.getItem(key)).game; return state.ending?.kind === kind && !state.settlement; }, {}, GUIDED_KEY, kind);
    await button(page, 'Undo last step'); await ending('ron');
    await button(page, 'End it by hand instead'); await ending('manual');
    await button(page, 'End the game here'); await stage(page, 'finished');
    assert.equal(await page.$$eval('.standings tbody tr', rows => rows.length), 4);
    assert.deepEqual(page.problems, []);
  });
  for (const width of [1100, 360]) await check(`the game ends after South 4 with the final standings, and Undo goes back from them, at ${width}px`, async context => {
    const page = await open(context, width), rows = () => page.$$eval('.standings tbody tr', rows => rows.map(row => [...row.cells].map(cell => cell.textContent.trim())));
    await openSaved(page, lastHand());
    await button(page, 'Calculate hand settlement'); await button(page, 'Apply settlement');
    await page.waitForFunction(key => Boolean(JSON.parse(localStorage.getItem(key)).game.state.settlement), {}, GUIDED_KEY);
    const settled = (await saved(page)).state;
    assert.match(await page.$eval('.guided-result', el => el.textContent), /Riichi bets: 2 → 2\. The game ends\./);
    await button(page, 'Final standings'); await stage(page, 'finished');
    const final = [['1st', 'You', '40,000', '+17,000', '+27,000'], ['2nd', 'South', '30,000', '+5,000', '+5,000'],
      ['3rd', 'West', '28,000', '−5,000', '−7,000'], ['4th', 'East', '20,000', '−15,000', '−25,000']];
    assert.equal(await page.$eval('.standings h2', el => el.textContent.trim()), 'You finished 1st');
    assert.deepEqual(await rows(), final, 'the bets left are in the winner\'s bonus');
    assert.equal(await page.evaluate(() => document.activeElement?.matches('.standings h2')), true, 'focus goes on to the standings');
    assert.deepEqual([await page.$('.end-hand'), await page.$('.correct')], [null, null], 'nothing is left to record');
    assert.deepEqual(await page.$$eval('.guided-seats .seat-name', names => [...new Set(names.map(name => name.tagName))]), ['H3'], 'the seats are headed under the standings');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'no horizontal overflow');
    await page.screenshot({ path: resolve(output, `guided-standings-${width}.png`), fullPage: true });
    await page.reload({ waitUntil: 'networkidle0' }); await page.waitForSelector('.guided-controls:not(:disabled)'); await stage(page, 'finished');
    assert.deepEqual(await rows(), final, 'a reload shows them again');
    await button(page, 'Undo last step'); await stage(page, 'over');
    assert.deepEqual((await saved(page)).state, settled);
    await button(page, 'Final standings'); await stage(page, 'finished');
    // Their own button starts a new guided game, once that is confirmed.
    page.once('dialog', dialog => dialog.dismiss()); await page.click('.standings .primary');
    assert.equal((await saved(page)).state.stage, 'finished');
    assert.equal(await page.$eval('.standings .primary', el => el.textContent), 'New guided game');
    await ownPress();
    page.once('dialog', dialog => dialog.accept()); await page.click('.standings .primary'); await stage(page, 'setup');
    assert.equal(await onHeading(page), true);
    const next = await saved(page);
    assert.deepEqual([next.log, next.past, next.state.agent, next.state.position.round], [[], [], 'club', 0]);
    assert.deepEqual(page.problems, []);
  });
  await check('mobile riichi settlement requires ura and displays it with hints off', async context => {
    const page = await open(context, 360);
    await loadScoringFixture(page, true);
    await button(page, 'Calculate hand settlement');
    await page.waitForFunction(() => document.querySelector('.guided-result [role="alert"]')?.textContent.includes('ura'));
    assert.equal((await saved(page)).state.settlement, undefined);
    await page.click('[aria-label="Revealed ura-dora indicators"] button[data-tile="6z"]');
    // What the form holds is saved with the game as it is typed, so a reload
    // brings the ura back: it used to empty the form.
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).game.state.draft?.ura.join() === '6z', {}, GUIDED_KEY);
    await page.reload({ waitUntil: 'networkidle0' }); await stage(page, 'over');
    await page.waitForSelector('.guided-controls:not(:disabled)');
    assert.deepEqual(await page.$$eval('.guided-result .entered .tile', tiles => tiles.map(tile => tile.dataset.tile)), ['6z']);
    await button(page, 'Calculate hand settlement');
    await page.waitForSelector('[aria-label="North ura-dora indicators"]');
    assert.equal(await page.$$eval('[aria-label="North ura-dora indicators"] .tile', nodes => nodes.length), 1);
    assert.match(await page.$eval('[aria-label="North scored hand"]', el => el.textContent), /Ura-dora: 0 han/);
    await button(page, 'Apply settlement');
    await page.waitForFunction(key => Boolean(JSON.parse(localStorage.getItem(key)).game.state.settlement), {}, GUIDED_KEY);
    const paid = (await saved(page)).state;
    assert.deepEqual(paid.settlement.hand_deltas, [-2600,0,0,2600]);
    assert.equal(paid.draft, undefined, 'the settlement keeps its own input, and the draft goes');
    assert.equal(paid.position.players[3].score, 32600);
    assert.equal(paid.position.riichi_sticks, 0);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'no horizontal overflow');
    await page.screenshot({ path: resolve(output, 'guided-scoring-mobile.png'), fullPage: true });
    await page.reload({ waitUntil: 'networkidle0' }); await stage(page, 'over');
    await page.waitForSelector('[aria-label="North ura-dora indicators"]');
    assert.deepEqual((await saved(page)).state, paid);
    assert.deepEqual(page.problems, []);
  });
} finally {
  await browser?.close(); await new Promise(done => server.close(done));
  await cases.report('guided-game checks', resolve(output, 'guided-game.json'));
}
