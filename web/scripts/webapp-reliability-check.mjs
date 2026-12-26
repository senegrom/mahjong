/** Production-UI regressions for reconnect availability and physical Undo.
 * The HEAD probe is controlled; no trained inference or model download is needed.
 */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { browserChecks, launchChrome, ownPress, wordsContrast } from './browser-harness.mjs';
import { MANIFEST } from '../src/lib/model-manifest.js';
import { emptyPosition, parseTiles, PHYSICAL_KEY, recordDraw, withCount } from '../src/lib/physical-position.js';
import { SAVE_KEY, SETTINGS_KEY } from '../src/lib/session.js';
import { createFixtureHandler } from './static-fixture-server.mjs';

const root = resolve(import.meta.dirname, '..');
const output = resolve(root, 'test-results');
const networkUrl = `${MANIFEST.origin}/${MANIFEST.object}`;
const server = createServer(createFixtureHandler({ root: resolve(root, 'dist'), publicRoot: resolve(root, 'public') }));
const cases = browserChecks();
let browser;
const check = (name, run) => cases.check(name, async () => run(await cases.openContext(browser)));
// Trained AI's worker, stood in for by one sure of the last legal move, with a
// value for the adviser to show: nothing is downloaded.
const STAND_IN = `self.onmessage=({data:d})=>{if(d.cancel!=null)return;self.postMessage({id:d.id,progress:'network ready',ready:true});
let a=-1;for(let i=0;i<d.mask.length;i++)if(d.mask[i])a=i;const w=Array.from(d.mask,(v,i)=>Number(i===a));
self.postMessage({id:d.id,action:a,analysis:{action:a,weights:w,value:.12,hands:null}});};`;
/** `standIn` answers Trained AI's questions with STAND_IN, and leaves the
 * network to the worker, as a browser that cannot save it does. */
async function open(context, { mode = 'play', width = 1100, view = { width, height: 900, hasTouch: width < 600 }, fixture, available = () => false, countSettings = false, standIn = false } = {}) {
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  if (standIn) await page.evaluateOnNewDocument(() => Object.defineProperty(navigator, 'serviceWorker', { value: undefined }));
  // Count the page's own writes of the preferences; `otherTab` writes as another tab would.
  if (countSettings) await page.evaluateOnNewDocument(key => {
    const setItem = Storage.prototype.setItem;
    window.settingsWrites = 0;
    window.otherTab = value => setItem.call(localStorage, key, value);
    Storage.prototype.setItem = function (name, value) {
      if (name === key) window.settingsWrites++;
      return setItem.call(this, name, value);
    };
  }, SETTINGS_KEY);
  await page.setViewport(view);
  await page.setRequestInterception(true);
  page.on('request', request => {
    const answer = request.url() === networkUrl && request.method() === 'HEAD'
      ? request.respond({ status: available() ? 200 : 404, headers: { 'Access-Control-Allow-Origin': '*' }, body: '' })
      : standIn && request.url().includes('/assets/policy.worker-')
        ? request.respond({ status: 200, contentType: 'text/javascript', body: STAND_IN })
        : standIn && request.url() === networkUrl ? request.abort() : request.continue();
    void answer.catch(() => {}); // A context can close while a request is pending.
  });
  if (fixture) await page.evaluateOnNewDocument(({ key, value, match }) => {
    if (localStorage.getItem(key) === null) localStorage.setItem(key, JSON.stringify({ version: 1, position: value }));
    if (localStorage.getItem(match) === null) localStorage.setItem(match, 'preserved regular match');
  }, { key: PHYSICAL_KEY, value: fixture, match: SAVE_KEY });
  await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/?mode=${mode}&opponents=club`, { waitUntil: 'networkidle0' });
  await page.waitForSelector(mode === 'physical' ? '.physical-editor:not(:disabled)' : mode === 'guided' ? '.guided-controls:not(:disabled)' : '.hand');
  return { page, errors };
}
async function mode(page, name) {
  await page.evaluate(name => {
    const button = [...document.querySelectorAll('.game-modes button')].find(button => button.textContent.trim() === name);
    if (!button || button.disabled) throw new Error(`Unavailable mode: ${name}`);
    button.click();
  }, name);
}
const saved = page => page.evaluate(key => JSON.parse(localStorage.getItem(key)).position, PHYSICAL_KEY);
async function expectPosition(page, expected) {
  await page.waitForFunction(({ key, expected }) => JSON.stringify(JSON.parse(localStorage.getItem(key))?.position) === JSON.stringify(expected), {}, { key: PHYSICAL_KEY, expected });
  assert.deepEqual(await saved(page), expected);
}
async function number(page, selector, value) {
  await page.focus(selector);
  await page.keyboard.down('Control'); await page.keyboard.press('KeyA'); await page.keyboard.up('Control');
  await page.keyboard.press('Backspace');
  if (value !== '') await page.keyboard.type(value);
  await page.keyboard.press('Tab');
}
async function undo(page) {
  await page.click('.physical-heading button:first-of-type');
}
/** For half a second after a recorded choice the physical table lets presses
 * go, the second of a double tap among them. */
const choiceStands = () => new Promise(done => setTimeout(done, 600));
try {
  await mkdir(output, { recursive: true });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  browser = await launchChrome();
  await check('reconnect enables every Trained selector without reloading or replacing the regular match', async context => {
    let reachable = false;
    const { page, errors } = await open(context, { available: () => reachable });
    assert.equal(await page.$('.opponents option[value="neural"]'), null);
    const before = await page.evaluate(key => localStorage.getItem(key), SAVE_KEY);
    reachable = true;
    await page.evaluate(() => window.dispatchEvent(new Event('online')));
    await page.waitForSelector('.opponents option[value="neural"]');
    assert.equal(await page.$eval('.opponents select', select => select.value), 'club');
    assert.equal(await page.evaluate(key => localStorage.getItem(key), SAVE_KEY), before);
    await mode(page, 'Agent watch'); await page.waitForSelector('[aria-label="Followed agent"] option[value="full"]');
    await mode(page, 'Physical agent play'); await page.waitForSelector('[aria-label="Physical play agent"] option[value="full"]');
    await mode(page, 'Guided physical game'); await page.waitForSelector('[aria-label="Guided game adviser"] option[value="full"]');
    assert.equal(await page.evaluate(key => localStorage.getItem(key), SAVE_KEY), before);
    assert.deepEqual(errors, []);
  });
  await check('a table the browser has no room to save is there again after a look at another mode, and is saved once there is room', async context => {
    const { page, errors } = await open(context, { mode: 'physical' });
    // The site shares its storage with the other pages of its address: one of them takes all that is left.
    await page.evaluate(() => {
      for (let size = 2 ** 22, held = ''; size >= 1;) {
        try { localStorage.setItem('of another page', held + 'x'.repeat(size)); held += 'x'.repeat(size); } catch { size = Math.floor(size / 2); }
      }
    });
    const east = '.physical-seat:first-child', hand = () => page.$eval(`${east} > summary`, el => el.textContent.replace(/\s+/g, ' ').trim());
    // A save waits for its lock, so its warning comes and goes a moment after what is seen of the edit.
    const warned = there => page.waitForFunction(there => [...document.querySelectorAll('.physical-play > [role="status"]')]
      .some(line => /could not save the physical table\. Keep this window open/.test(line.textContent)) === there, { timeout: 5000 }, there).then(() => true, () => false);
    const lookAway = async () => { await mode(page, 'Agent watch'); await page.waitForSelector('.agent-watch'); await mode(page, 'Physical agent play'); await page.waitForSelector('.physical-editor:not(:disabled)'); };
    await page.$eval(`${east} .tile-entry details`, details => { details.open = true; });
    await page.type(`${east} .notation input`, '123m456p');
    await page.click(`${east} .notation button`);
    await page.waitForFunction(selector => /6 concealed tiles/.test(document.querySelector(selector).textContent), {}, `${east} > summary`);
    const typed = await hand();
    assert.ok(await warned(true), 'the page says to keep the window open');
    // From any mode the page asks before it loads again, which would lose the table. The pick is refused each time.
    const asked = async () => {
      const said = new Promise(done => page.once('dialog', async dialog => { const words = dialog.message(); await dialog.dismiss(); done(words); }));
      await page.evaluate(() => {
        const picker = document.querySelector('select[aria-label="Version of the trained network"]');
        picker.value = [...picker.options].find(option => !option.selected).value;
        setTimeout(() => picker.dispatchEvent(new Event('change', { bubbles: true })));
      });
      return said;
    };
    await lookAway();
    assert.equal(await hand(), typed);
    assert.ok(await warned(true), 'and goes on saying so');
    await mode(page, 'Agent watch');
    await page.waitForSelector('.agent-watch');
    assert.match(await asked(), /and the watched game ends\. Your physical table could not be saved: it ends\.$/);
    await page.evaluate(() => localStorage.removeItem('of another page'));
    await lookAway();
    assert.equal(await hand(), typed);
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key))?.position.players[0].hand.length === 6, {}, PHYSICAL_KEY);
    assert.ok(await warned(false), 'the warning goes with the save');
    await mode(page, 'Agent watch');
    await page.waitForSelector('.agent-watch');
    assert.match(await asked(), /and the watched game ends\.$/, 'saved, it is kept');
    assert.deepEqual(errors, []);
  });
  await check('moves leave unchanged preferences alone, including another tab\'s change', async context => {
    const { page, errors } = await open(context, { countSettings: true });
    const before = await page.evaluate(() => window.settingsWrites);
    const otherTab = JSON.stringify({ ...JSON.parse(await page.evaluate(key => localStorage.getItem(key), SETTINGS_KEY)), hints: false });
    await page.evaluate(value => window.otherTab(value), otherTab);
    for (let move = 0; move < 4; move++) {
      await page.waitForFunction(() => document.querySelector('.failure, .screen, .hand button:not(:disabled), .call-options button:not(:disabled)'), { timeout: 45000 });
      if (await page.$('.screen, .failure')) break;
      const commands = await page.evaluate(key => JSON.parse(localStorage.getItem(key)).commands.length, SAVE_KEY);
      const call = await page.$('.call-options [data-choice=pass], .call-options [data-choice=ron], .call-options [data-choice=tsumo]');
      await ownPress();
      await (call ?? await page.$('.hand button:not(:disabled)')).click();
      if (await page.$('.confirm-discard .primary')) await page.click('.confirm-discard .primary');
      await page.waitForFunction((key, count) => JSON.parse(localStorage.getItem(key)).commands.length > count, { timeout: 45000 }, SAVE_KEY, commands);
    }
    assert.ok(await page.evaluate(key => JSON.parse(localStorage.getItem(key)).commands.length, SAVE_KEY) >= 2, 'moves were played');
    assert.equal(await page.evaluate(() => window.settingsWrites), before, 'no move rewrites the preferences');
    assert.equal(await page.evaluate(key => localStorage.getItem(key), SETTINGS_KEY), otherTab);
    assert.deepEqual(errors, []);
  });
  await check('no press by keyboard drops focus to the page, at the physical table and at a guided game\'s starting hand', async context => {
    const initial = emptyPosition(); initial.indicators = ['7z']; initial.players[0].hand = parseTiles('123m456p789s1123z');
    const { page, errors } = await open(context, { mode: 'physical', fixture: initial, available: () => true, standIn: true });
    const focused = () => page.evaluate(() => document.activeElement === document.body ? 'the page' : document.activeElement.getAttribute('aria-label') ?? document.activeElement.textContent.trim());
    const enter = async selector => { await page.focus(selector); await page.keyboard.press('Enter'); };
    const east = '.physical-seat:first-child', hand = `${east} .seat-content > .tile-entry`;
    await page.waitForSelector('[aria-label="Physical play agent"] option[value="full"]:not(:disabled)');
    // The fourteenth tile fills the hand; one more is refused where it is.
    await enter(`${hand} summary`);
    await enter(`${hand} .palette button[data-tile="4z"]`);
    await page.waitForFunction(entry => document.querySelectorAll(`${entry} .entered .tile`).length === 14, {}, hand);
    assert.match(await focused(), /north wind/);
    await page.keyboard.press('Enter');
    await page.waitForSelector(`${hand} [role="alert"]`);
    assert.match(await focused(), /north wind/);
    await page.select('[aria-label="Drawn tile"]', '4z');
    await page.select('[aria-label="Physical play agent"]', 'full');
    // Asked, and answered, with the button in focus all along.
    await enter('.physical-toolbar .primary');
    assert.match(await focused(), /Show agent weights|Analysing…/);
    await page.waitForSelector('.physical-play .weights');
    assert.equal(await focused(), 'Show agent weights');
    // The only set, then the last of two discards, taken out again.
    await enter(`${east} .meld-editor > button`);
    await enter(`${east} .meld-fields > button`);
    assert.equal(await focused(), 'Add called set');
    await enter(`${east} .discard-editor summary`);
    for (const tile of ['1p', '2p']) await enter(`${east} .discard-editor .palette button[data-tile="${tile}"]`);
    // Enter is held down there, and takes out the one it was pressed on.
    await page.focus(`${east} .discard-fields:nth-of-type(2) > button`);
    await page.keyboard.down('Enter');
    for (let i = 0; i < 3; i++) await page.keyboard.down('Enter');
    await page.keyboard.up('Enter');
    assert.equal(await focused(), 'Remove East discard 1');
    // Undo, held to its first table and past it.
    await page.focus('.physical-heading button:first-of-type');
    for (let i = 0; i < 12; i++) await page.keyboard.press('Enter');
    assert.equal(await focused(), 'Undo edit / move');
    await expectPosition(page, initial);
    assert.deepEqual(errors, []);
    // The thirteenth tile of a guided game's hand, and its Undo.
    const guide = await open(context, { mode: 'guided' }), at = () => guide.page.evaluate(() => document.activeElement.getAttribute('aria-label') ?? document.activeElement.textContent.trim());
    await guide.page.bringToFront();
    await guide.page.click('.guide-prompt > .primary');
    await guide.page.waitForSelector('.guide-prompt .notation input');
    await guide.page.type('.guide-prompt .notation input', '123m456p789s112z');
    await guide.page.keyboard.press('Enter');
    await guide.page.focus('.guide-prompt .palette button[data-tile="3z"]');
    await guide.page.keyboard.press('Enter');
    await guide.page.waitForSelector('.guide-prompt > .primary:not(:disabled)');
    assert.match(await at(), /west wind/);
    await guide.page.focus('.guided-heading button');
    for (let i = 0; i < 3; i++) await guide.page.keyboard.press('Enter');
    assert.equal(await at(), 'Undo last step');
    assert.deepEqual(guide.errors, []);
  });
  // A stop of Tab for each tile put a discard up to 37 presses away.
  for (const [width, keys] of [[1100, ['ArrowDown', 'ArrowDown', 'ArrowDown', 'End']], [390, ['End', 'ArrowUp', 'ArrowDown']]]) await check(`a palette is one stop of Tab, and the arrow keys go over its tiles as they lie, at ${width}px`, async context => {
    const { page, errors } = await open(context, { mode: 'physical', view: { width, height: 900 }, fixture: emptyPosition() });
    const entry = '.record-event .tile-entry', on = () => page.evaluate(() => document.activeElement.dataset.tile ?? document.activeElement.textContent.trim());
    await page.select('.record-event .fields label:nth-child(2) select', 'discard');
    await page.focus(`${entry} summary`);
    await page.keyboard.press('Enter');
    await page.keyboard.press('Tab');
    assert.equal(await on(), '1m');
    // A tile is named by its words alone, not by the question over it.
    assert.equal(await page.$eval(`${entry} .palette button`, button => button.getAttribute('aria-label')), '1 characters');
    await page.keyboard.press('Tab');
    assert.match(await on(), /East/, 'the next stop is East\'s panel');
    await page.keyboard.down('Shift'); await page.keyboard.press('Tab'); await page.keyboard.up('Shift');
    assert.equal(await on(), '1m');
    const seen = [];
    for (const key of keys) { await page.keyboard.press(key); seen.push(await on()); }
    assert.deepEqual(seen, width === 390 ? ['7z', '3z', '7z'] : ['1p', '1s', '1z', '7z']);
    await page.keyboard.press('Enter');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).position.players[0].discards[0]?.tile === '7z', {}, PHYSICAL_KEY);
    assert.equal(await on(), '7z', 'the next tile is walked to from here');
    assert.deepEqual(errors, []);
  });
  await check('a table another window has changed looks as blocked as it is', async context => {
    // The window behind changes it, and the one in front is looked at.
    const other = await open(context, { mode: 'physical', fixture: emptyPosition() }), mine = await open(context, { mode: 'physical', fixture: emptyPosition() });
    await mine.page.$eval('.physical-seat:first-child .seat-content > .tile-entry details', details => { details.open = true; });
    await mine.page.focus('.physical-editor input[type=number]');
    await other.page.select('[aria-label="Analyse seat"]', '1');
    await mine.page.waitForSelector('.physical-editor:disabled');
    await mine.page.waitForFunction(() => document.activeElement?.textContent === 'Reload saved table', { timeout: 5000 });
    // Fields, menus and buttons alike, a palette's own among them; the tick
    // boxes are paled by the browser itself, and once is enough.
    const drawn = await mine.page.evaluate(() => {
      const look = selector => [...new Set([...document.querySelectorAll(`.physical-editor ${selector}`)].filter(node => node.getClientRects().length).map(node => getComputedStyle(node).opacity))];
      return { number: look('input[type=number]'), menu: look('select'), typed: look('.notation input'), button: look('button:not(.tile)'), box: look('input[type=checkbox]'),
        tile: [...new Set([...document.querySelectorAll('.palette .tile .face')].filter(node => node.getClientRects().length).map(node => getComputedStyle(node).filter))] };
    });
    assert.deepEqual({ ...drawn, tile: drawn.tile.map(filter => filter !== 'none') }, { number: ['0.5'], menu: ['0.5'], typed: ['0.5'], button: ['0.5'], box: ['1'], tile: [true] });
    assert.deepEqual([...mine.errors, ...other.errors], []);
  });
  await check('the agent picked at the physical table is there again after a reload and a look at another mode', async context => {
    const { page, errors } = await open(context, { mode: 'physical', fixture: emptyPosition(), available: () => true, standIn: true });
    const agent = '[aria-label="Physical play agent"]', shown = () => page.$eval(agent, select => select.value);
    // Unpicked, Trained takes over as its network is found.
    await page.waitForFunction(agent => document.querySelector(agent).value === 'full', {}, agent);
    await page.select(agent, 'club');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).agent === 'club', {}, PHYSICAL_KEY);
    await mode(page, 'Agent watch'); await page.waitForSelector('.agent-watch');
    await mode(page, 'Physical agent play'); await page.waitForSelector('.physical-editor:not(:disabled)');
    await page.waitForSelector(`${agent} option[value="full"]:not(:disabled)`);
    assert.equal(await shown(), 'club');
    await page.reload({ waitUntil: 'networkidle0' });
    await page.waitForSelector('.physical-editor:not(:disabled)');
    await page.waitForSelector(`${agent} option[value="full"]:not(:disabled)`);
    assert.equal(await shown(), 'club');
    assert.deepEqual(errors, []);
  });
  await check('the physical editor shows each discard\'s marks on its tile as they are ticked', async context => {
    const initial = emptyPosition(); initial.first_turns = false;
    initial.players[0].discards = [
      { tile: '3p', order: 0, drawn: true, riichi: false, claimed: false },
      { tile: '6z', order: 1, drawn: false, riichi: false, claimed: true },
      { tile: '9m', order: 2, drawn: false, riichi: false, claimed: false },
    ];
    const { page, errors } = await open(context, { mode: 'physical', fixture: initial });
    // Each tile: its name, and the border's colour and the shade on the
    // layer over its face.
    const tiles = () => page.$$eval('.physical-seat:first-child .discard-fields', rows => rows.map(row => {
      const tile = row.querySelector('.tile'), layer = getComputedStyle(tile.querySelector('.face'), '::after'), marked = layer.content !== 'none';
      return [tile.getAttribute('aria-label'), marked && layer.borderTopStyle !== 'none' ? layer.borderTopColor : 'none', marked ? layer.backgroundColor : 'none'];
    }));
    assert.deepEqual(await tiles(), [['3 circles, discarded from the draw', 'none', 'rgba(0, 0, 0, 0.28)'],
      ['green dragon, claimed', 'rgb(14, 110, 51)', 'rgba(0, 0, 0, 0)'], ['9 characters', 'none', 'none']]);
    // Ticking the boxes marks the tile beside them, as the discard row will.
    for (const name of ['From draw', 'Claimed']) await page.evaluate(name => [...document.querySelectorAll('.physical-seat:first-child .discard-fields')][2]
      .querySelectorAll('label').forEach(label => { if (label.textContent.trim() === name) label.querySelector('input').click(); }), name);
    const marked = structuredClone(initial); Object.assign(marked.players[0].discards[2], { drawn: true, claimed: true });
    await expectPosition(page, withCount(marked));
    assert.deepEqual((await tiles())[2], ['9 characters, claimed, discarded from the draw', 'rgb(14, 110, 51)', 'rgba(0, 0, 0, 0.28)']);
    assert.deepEqual(errors, []);
  });
  for (const width of [1100, 390]) await check(`physical edits undo independently and numeric typing stays usable at ${width}px`, async context => {
    const initial = emptyPosition(); initial.players[0].score = 31000;
    const { page, errors } = await open(context, { mode: 'physical', width, fixture: initial });
    const points = '.physical-seat:first-child .fields input[type="number"]';
    const wall = '.table-fields input[max="69"]';
    // A numeric change on its own creates one step, including all keystrokes.
    await number(page, points, '32000');
    const onlyPoints = structuredClone(initial); onlyPoints.players[0].score = 32000;
    await expectPosition(page, onlyPoints); await undo(page); await expectPosition(page, initial);
    // Nothing is left to undo, and Undo says so without dropping its focus.
    assert.deepEqual(await page.$eval('.physical-heading button:first-of-type', button => [button.disabled, button.getAttribute('aria-disabled')]), [false, 'true']);
    await page.click('.physical-seat:first-child .tile-entry summary');
    await page.click('.physical-seat:first-child .palette button[data-tile="1m"]');
    const tileOnly = structuredClone(initial); tileOnly.players[0].hand.push('1m');
    await expectPosition(page, tileOnly);
    await number(page, points, '32000');
    const scored = structuredClone(tileOnly); scored.players[0].score = 32000;
    await expectPosition(page, scored);
    await number(page, wall, '60');
    // The player's own count stands from then on.
    const counted = structuredClone(scored); Object.assign(counted, { wall: 60, wall_counted: false });
    await expectPosition(page, counted);
    await page.click('.physical-seat:first-child .flags label:last-child input');
    const flagged = structuredClone(counted); flagged.players[0].furiten = true;
    await expectPosition(page, flagged);
    for (const expected of [counted, scored, tileOnly, initial]) { await undo(page); await expectPosition(page, expected); }
    // Native number bindings must still allow blanks and a typed minus sign.
    for (const value of ['-100', '']) {
      await number(page, points, value);
      const expected = structuredClone(initial); expected.players[0].score = value === '' ? null : -100;
      await expectPosition(page, expected); await undo(page); await expectPosition(page, initial);
    }
    await page.reload({ waitUntil: 'networkidle0' });
    await page.waitForSelector('.physical-editor:not(:disabled)');
    await expectPosition(page, initial);
    assert.equal(await page.evaluate(key => localStorage.getItem(key), SAVE_KEY), 'preserved regular match');
    assert.deepEqual(errors, []);
  });
  for (const width of [1100, 390]) await check(`the physical editor's panels and palettes stay as the player leaves them at ${width}px`, async context => {
    const initial = emptyPosition();
    const { page, errors } = await open(context, { mode: 'physical', width, fixture: initial });
    const seat = place => `.physical-seat:nth-child(${place})`;
    const isOpen = selector => page.$eval(selector, details => details.open);
    // East is the analysed seat, so its panel is open. Its palette is opened
    // once and takes two tiles running: it used to shut after the first.
    const hand = `${seat(1)} .seat-content > .tile-entry`;
    await page.click(`${hand} summary`);
    for (const tile of ['1m', '2m']) await page.click(`${hand} .palette button[data-tile="${tile}"]`);
    const entered = structuredClone(initial); entered.players[0].hand = ['1m', '2m'];
    await expectPosition(page, entered);
    assert.equal(await isOpen(`${hand} details`), true, 'the palette stays open');
    // Every palette tile is a target of 44 px or more: nine to a row where
    // the entry has room for that, and five on a phone, where nine left 32
    // by 42, each suit as 1 to 5 over 6 to 9, then the winds and the dragons.
    // A row is read from the layout (offsetTop): the tile under the pointer,
    // the one just pressed, is drawn lifted.
    const cells = await page.$$eval(`${hand} .palette button`, buttons => buttons.map(button => {
      const box = button.getBoundingClientRect();
      return { tile: button.dataset.tile, top: button.offsetTop, width: box.width, height: box.height };
    }));
    assert.deepEqual(cells.filter(cell => cell.width < 44 || cell.height < 44), [], 'no palette tile under 44 px');
    const row = tile => cells.filter(cell => cell.top === cells.find(other => other.tile === tile).top).map(cell => cell.tile).join(' ');
    if (width < 600) {
      assert.deepEqual([row('1m'), row('6m'), row('1p'), row('1z'), row('5z')], ['1m 2m 3m 4m 5m', '6m 7m 8m 9m', '1p 2p 3p 4p 5p', '1z 2z 3z 4z', '5z 6z 7z']);
      // The tiles entered, pressed to take one out, are as wide.
      assert.deepEqual(await page.$$eval(`${hand} .entered button`, buttons => buttons.map(button => button.getBoundingClientRect().width < 44)), [false, false]);
    } else assert.deepEqual([row('1m'), row('1z')], ['1m 2m 3m 4m 5m 6m 7m 8m 9m', '1z 2z 3z 4z 5z 6z 7z']);
    // South is not analysed. Its panel is opened by its summary and a whole
    // score typed into it: it used to shut at the first key, and the rest of
    // the number was typed at the page.
    await page.click(`${seat(2)} > summary`);
    await number(page, `${seat(2)} .fields input[type="number"]`, '25000');
    const scored = structuredClone(entered); scored.players[1].score = 25000;
    await expectPosition(page, scored);
    assert.deepEqual([await isOpen(seat(1)), await isOpen(seat(2))], [true, true], 'both panels as the player left them');
    // A panel the player folds stays folded through an edit elsewhere, and
    // analysing another seat opens that seat's panel and folds none.
    await page.click(`${seat(1)} > summary`);
    await number(page, `${seat(2)} .fields input[type="number"]`, '26000');
    const again = structuredClone(scored); again.players[1].score = 26000;
    await expectPosition(page, again);
    assert.deepEqual([await isOpen(seat(1)), await isOpen(seat(2))], [false, true], 'the analysed seat stays folded');
    await page.select('[aria-label="Analyse seat"]', '2');
    const west = structuredClone(again); west.seat = 2; west.turn = 2;
    await expectPosition(page, west);
    assert.deepEqual([await isOpen(seat(1)), await isOpen(seat(2)), await isOpen(seat(3))], [false, true, true]);
    assert.deepEqual(errors, []);
  });
  // A tile entered is drawn above its palette. The palette went down by the
  // new row, more than one of its own, and a second quick tap on the same
  // spot entered another tile or folded it: 7 of 9 such pairs on a phone.
  const PHONE = { width: 390, height: 664, isMobile: true, hasTouch: true }, TABLET = { width: 820, height: 1180, isMobile: true, hasTouch: true };
  const spot = (page, entry, tile) => page.$eval(`${entry} .palette button[data-tile="${tile}"]`, button => {
    button.scrollIntoView({ block: 'nearest' });
    const { left, top, width, height } = button.getBoundingClientRect();
    return [left + width / 2, top + height / 2];
  });
  const entered = (page, selector) => page.$$eval(selector, tiles => tiles.map(tile => tile.dataset.tile).join(' '));
  for (const [name, view] of [['a phone', PHONE], ['a tablet', TABLET]]) await check(`two quick taps on one tile of a palette enter it twice on ${name}`, async context => {
    const guide = await open(context, { mode: 'guided', view });
    await guide.page.tap('.guide-prompt > .primary');
    await guide.page.waitForSelector('.guide-prompt .palette');
    const table = await open(context, { mode: 'physical', view, fixture: emptyPosition() });
    for (const [{ page }, entry] of [[guide, '.guide-prompt .tile-entry'], [table, '.physical-seat:first-child .tile-entry']]) {
      await page.bringToFront();
      if (!await page.$eval(`${entry} details`, details => details.open)) {
        // The heading that opens it stays where it was pressed, too.
        const top = () => page.$eval(`${entry} summary`, summary => summary.getBoundingClientRect().top);
        await page.$eval(`${entry} summary`, summary => summary.scrollIntoView({ block: 'center' }));
        const was = await top();
        await page.tap(`${entry} summary`);
        await page.waitForSelector(`${entry} .entered`);
        assert.ok(Math.abs(await top() - was) < 2, `the palette's heading moved from ${was} to ${await top()} as it was opened`);
      }
      let hand = '';
      for (const tile of ['6m', '7p', '9s', '3z', '4p', '1m']) {
        const at = await spot(page, entry, tile);
        await page.touchscreen.tap(...at);
        await page.touchscreen.tap(...at);
        hand = `${hand} ${tile} ${tile}`.trim();
        assert.equal(await entered(page, `${entry} .entered .tile`), hand);
      }
      // The tiles entered are as wide as a finger needs, on a tablet too.
      assert.deepEqual(await page.$$eval(`${entry} .entered .tile`, tiles => tiles.map(tile => tile.getBoundingClientRect().width < 44).filter(Boolean)), []);
    }
    // An earlier discard at the physical table draws a row for every tile.
    const { page } = table, earlier = '.physical-seat:first-child .discard-editor .tile-entry', thrown = ['8p', '8p', '3s', '9m', '1z'];
    await page.$eval(`${earlier} summary`, summary => { summary.scrollIntoView({ block: 'center' }); summary.click(); });
    await spot(page, earlier, '1z');
    const spots = {};
    for (const tile of new Set(thrown)) spots[tile] = await spot(page, earlier, tile);
    for (const tile of thrown) await page.touchscreen.tap(...spots[tile]);
    assert.equal(await entered(page, '.physical-seat:first-child .discard-fields .tile'), thrown.join(' '));
    assert.deepEqual([...guide.errors, ...table.errors], []);
  });
  // Each menu's choice is measured in a copy that may be as wide as it likes.
  for (const [width, height] of [[1366, 768], [1024, 768], [768, 1024], [844, 390], [683, 384], [390, 664], [320, 568]]) await check(`no menu of the physical table is cut, and each palette stands with its own name, at ${width}x${height}`, async context => {
    const { page, errors } = await open(context, { mode: 'physical', view: { width, height, isMobile: width < 1100 && width !== 683, hasTouch: width < 1100 && width !== 683 }, fixture: emptyPosition() });
    const cut = () => page.$$eval('.table-fields select, .record-event select', menus => menus.flatMap(menu => {
      const copy = menu.cloneNode(true);
      copy.replaceChildren(menu.selectedOptions[0].cloneNode(true));
      Object.assign(copy.style, { position: 'absolute', visibility: 'hidden', width: 'max-content', maxWidth: 'none' });
      menu.parentElement.append(copy);
      const wanted = copy.getBoundingClientRect().width, has = menu.getBoundingClientRect().width;
      copy.remove();
      return wanted > has + 1 ? [`${menu.selectedOptions[0].textContent}: ${Math.round(has)} of ${Math.round(wanted)}`] : [];
    }));
    assert.deepEqual(await cut(), []);
    await page.select('.table-fields .wide select', 'extended-kan');
    assert.deepEqual(await cut(), []);
    // The palette's name stood right under the menu above it, 21 pixels over
    // its own tiles.
    const gaps = await page.$$eval('.table-fields > .tile-entry, .record-event > .tile-entry', entries => entries.map(entry =>
      Math.round(entry.getBoundingClientRect().top - entry.previousElementSibling.getBoundingClientRect().bottom)));
    assert.deepEqual(gaps, [12, 12]);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'nothing sticks out of the page');
    assert.deepEqual(errors, []);
  });
  await check('a refused physical move is said under the palette it was pressed in, and a number out of range by name', async context => {
    const initial = emptyPosition(); initial.players[0].hand = parseTiles('123m456p789s1123z');
    const { page, errors } = await open(context, { mode: 'physical', view: PHONE, fixture: initial });
    const entry = '.record-event .tile-entry', move = '.record-event .fields label:nth-child(2) select';
    // East holds thirteen tiles, so a discard before its draw is refused. The
    // palette's first row at the foot of the screen, its line is brought on.
    await page.select(move, 'discard');
    await page.click(`${entry} summary`);
    await page.$eval(`${entry} .palette button[data-tile="1m"]`, button => button.scrollIntoView({ block: 'end' }));
    await page.click(`${entry} .palette button[data-tile="1m"]`);
    await page.waitForSelector(`${entry} [role="alert"]`);
    const { top, bottom, screen } = await page.$eval(`${entry} [role="alert"]`, line => ({ ...line.getBoundingClientRect().toJSON(), screen: innerHeight }));
    assert.ok(top >= 0 && bottom <= screen, `the refusal is on the screen: ${top} to ${bottom} of ${screen}`);
    assert.equal(await page.$eval(`${entry} [role="alert"]`, el => el.textContent), 'Record this player’s draw or call before discarding');
    assert.equal(await page.$('.physical-play .failure'), null, 'not in the line under the toolbar, a screen above');
    assert.deepEqual(await saved(page), initial, 'a refused move changes nothing');
    // With another move the refusal goes: it is about nothing now. The draw is
    // taken from the same palette.
    await page.select(move, 'draw');
    await page.waitForSelector(`${entry} [role="alert"]`, { hidden: true, timeout: 5000 });
    await page.click(`${entry} .palette button[data-tile="4z"]`);
    const drawn = recordDraw(initial, 0, '4z');
    await expectPosition(page, drawn);
    assert.equal(await page.$(`${entry} [role="alert"]`), null);
    // Nor does one stay once what it asks for is done, here the wall's count.
    const wall = '.table-fields input[max="69"]';
    await number(page, wall, '');
    await page.select('.record-event .fields select', '1');
    await page.select(move, 'discard');
    await page.click(`${entry} .palette button[data-tile="9p"]`);
    await page.waitForFunction(entry => document.querySelector(`${entry} [role="alert"]`)?.textContent === 'Enter the live wall count first', {}, entry);
    await number(page, wall, '69');
    await page.waitForSelector(`${entry} [role="alert"]`, { hidden: true, timeout: 5000 });
    await undo(page); await undo(page);
    await expectPosition(page, drawn);
    // A count below nought is asked for by name, not answered by the engine.
    await number(page, '.table-fields input[max="100"]', '-1');
    await expectPosition(page, { ...drawn, counters: -1 });
    await page.click('.physical-toolbar .primary');
    await page.waitForSelector('.physical-play .failure');
    assert.equal(await page.$eval('.physical-play .failure', el => el.textContent), 'The honba count must be 0 to 100');
    // Said in a red that reads on its panel in either theme: the accent was
    // 4.3 to 1 on the light theme's pale panel.
    for (const theme of ['light', 'dark']) {
      await page.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: theme }]);
      const seen = await wordsContrast(page, '.physical-play .failure');
      assert.ok(seen.ratio >= 4.5, `the refusal in the ${theme} theme: ${seen.colour} at ${seen.opacity} on ${seen.ground}, ${seen.ratio.toFixed(2)}`);
    }
    assert.deepEqual(errors, []);
  });
  for (const [name, view] of [['a phone', PHONE], ['a laptop', { width: 1366, height: 650 }]]) await check(`a recorded choice is said where the next move is entered on ${name}`, async context => {
    // Fourteen moves of Trained AI's stand over the buttons: the line under
    // the toolbar was a screen away as they went.
    const initial = emptyPosition(); initial.indicators = ['7z']; initial.players[0].hand = parseTiles('123m456p789s1123z');
    const { page, errors } = await open(context, { mode: 'physical', view, fixture: recordDraw(initial, 0, '4z'), available: () => true, standIn: true });
    await page.waitForSelector('[aria-label="Physical play agent"] option[value="full"]:not(:disabled)');
    await page.select('[aria-label="Physical play agent"]', 'full');
    // Folded by the player, the panel opens for the line.
    await page.$eval('.record-event', details => { details.open = false; });
    await page.click('.physical-toolbar .primary');
    await page.waitForSelector('.record-choices button');
    await page.click('.record-choices button:nth-of-type(2)');
    await page.waitForSelector('.record-event .recorded');
    const words = await page.$eval('.recorded', line => line.textContent);
    assert.match(words, /^East: discards the .*\. Enter the next physical move or choose another seat to analyse\.$/);
    assert.equal(await page.evaluate(() => document.activeElement === document.querySelector('.recorded')), true, 'focus goes on to it');
    const seen = await page.evaluate(() => ['.recorded', '.record-event .fields', '.record-event .tile-entry summary'].map(selector => {
      const { left, top, right, bottom } = document.querySelector(selector).getBoundingClientRect(), roof = document.querySelector('.bar').getBoundingClientRect();
      const covered = getComputedStyle(document.querySelector('.bar')).position === 'sticky' ? roof.bottom : 0;
      return left >= 0 && right <= innerWidth && top >= covered && bottom <= innerHeight;
    }));
    assert.deepEqual(seen, [true, true, true], 'the line, the move and its palette are on the screen');
    assert.deepEqual(errors, []);
  });
  await check('a double tap on a choice records that move alone, each tap counted as a first one as Safari does', async context => {
    const initial = emptyPosition(); initial.indicators = ['7z']; initial.players[0].hand = parseTiles('123m456p789s1123z');
    const { page, errors } = await open(context, { mode: 'physical', view: PHONE, fixture: recordDraw(initial, 0, '4z') });
    await page.evaluate(() => {
      const { get } = Object.getOwnPropertyDescriptor(UIEvent.prototype, 'detail');
      Object.defineProperty(UIEvent.prototype, 'detail', { get() { return Math.min(1, get.call(this)); } });
    });
    await page.$eval('.record-event .tile-entry details', details => { details.open = true; });
    // The panel comes up under the finger, at each height with another control.
    const under = [];
    for (const height of [250, 370, 500, 600]) {
      await page.evaluate(() => scrollTo(0, 0));
      await page.click('.physical-toolbar .primary');
      await page.waitForSelector('.record-choices button');
      const at = await page.$eval('.record-choices button:nth-of-type(3)', (button, height) => {
        const middle = () => { const { left, top, width, height } = button.getBoundingClientRect(); return [left + width / 2, top + height / 2]; };
        scrollBy(0, middle()[1] - height);
        return middle();
      }, height);
      const table = await saved(page);
      await page.touchscreen.tap(...at);
      await page.touchscreen.tap(...at);
      under.push(await page.evaluate(([x, y]) => document.elementFromPoint(x, y).closest('select, summary, .palette button')?.localName, at));
      const now = await saved(page);
      assert.deepEqual([now.players[0].hand.length, now.players[0].discards.length, now.wall], [13, 1, table.wall], `one move at ${height}`);
      assert.equal(await page.$eval('.record-event .tile-entry details', details => details.open), true, 'nor is the palette folded');
      await choiceStands();
      await undo(page);
      await expectPosition(page, table);
    }
    assert.ok(under.includes('button'), `the second tap fell on the palette's tiles: ${under}`);
    assert.deepEqual(errors, []);
  });
  // Safari before 27 has no scroll anchoring: with it off in Chrome too, a
  // tile, a box and a field pressed under the open advice went up by all of
  // it, 300 to 988 pixels, and the next tap fell into another panel. The line
  // that says what was recorded goes with the next edit too, by 53.
  await check('what is pressed under the open advice stays under the finger as the advice goes', async context => {
    const initial = emptyPosition(); initial.indicators = ['7z']; initial.players[0].hand = parseTiles('123m456p789s1123z');
    const { page, errors } = await open(context, { mode: 'physical', view: PHONE, fixture: recordDraw(initial, 0, '4z'), available: () => true, standIn: true });
    await page.addStyleTag({ content: 'html, body { overflow-anchor: none !important; }' });
    await page.waitForSelector('[aria-label="Physical play agent"] option[value="full"]:not(:disabled)');
    await page.select('[aria-label="Physical play agent"]', 'full');
    await page.select('.record-event .fields label:nth-child(2) select', 'discard');
    await page.$eval('.record-event .tile-entry details', details => { details.open = true; });
    await page.$eval('.physical-seat:nth-child(2)', seat => { seat.open = true; });
    const tap = at => page.touchscreen.tap(...at), type = async at => { await tap(at); await page.keyboard.type('1'); };
    for (const [what, selector, act, recorded] of [
      ['the tile thrown', '.record-event .palette button[data-tile="4z"]', tap],
      ['a box of East\'s panel', '.physical-seat:first-child .flags label:last-child', tap],
      ['a number field', '.table-fields .fields label:nth-child(4) input', type],
      ['a box of South\'s panel under the recorded line', '.physical-seat:nth-child(2) .flags label:last-child', tap, true],
      ['a number field of South\'s under the recorded line', '.physical-seat:nth-child(2) .fields input', type, true],
    ]) {
      await page.evaluate(() => scrollTo(0, 0));
      await page.click('.physical-toolbar .primary');
      await page.waitForSelector('.physical-play .weights');
      if (recorded) {
        await page.click('.record-choices button');
        await page.waitForSelector('.record-event .recorded');
        await choiceStands();
      }
      const where = () => page.$eval(selector, node => { const { left, top, width, height } = node.getBoundingClientRect(); return [left + width / 2, top + height / 2]; });
      await page.$eval(selector, node => node.scrollIntoView({ block: 'center' }));
      const was = await where();
      await act(was);
      await page.waitForFunction(() => !document.querySelector('.physical-play :is(.weights, .recorded)'));
      const now = await where();
      assert.ok(Math.abs(now[1] - was[1]) <= 8, `${what} moved from ${was[1]} to ${now[1]}`);
      await undo(page);
      if (recorded) await undo(page);
    }
    assert.deepEqual(errors, []);
  });
  // A tile taken is drawn above its palette, and the advice or a refusal goes
  // from above both: the second of two quick taps fell 64 to 123 pixels above
  // the tile of the first.
  await check('two quick taps enter one tile twice under the open advice and under a refusal', async context => {
    const initial = emptyPosition(); initial.indicators = ['7z']; initial.players[0].hand = parseTiles('123m456p789s1123z');
    const { page, errors } = await open(context, { mode: 'physical', view: PHONE, fixture: recordDraw(initial, 0, '4z') });
    const thrown = '.physical-seat:first-child .discard-editor', south = '.physical-seat:nth-child(2) .seat-content > .tile-entry';
    await page.$$eval(`.physical-seat:nth-child(2), ${thrown} details, ${south} details`, all => { for (const details of all) details.open = true; });
    for (const [above, entry, row, before] of [['.weights', `${thrown} .tile-entry`, `${thrown} .discard-fields .tile`, ''], ['.failure', south, `${south} .entered .tile`, '1s 2s 3s 4s 5s 6s 7s']]) {
      // South's hand half typed in, an agent is asked too early.
      if (before) { await page.type(`${south} .notation input`, '1234567s'); await page.keyboard.press('Enter'); }
      await page.evaluate(() => scrollTo(0, 0));
      await page.click('.physical-toolbar .primary');
      await page.waitForSelector(`.physical-play > .physical-editor > ${above}`);
      const at = await spot(page, entry, '6p');
      await page.touchscreen.tap(...at);
      await page.touchscreen.tap(...at);
      assert.equal(await entered(page, row), `${before} 6p 6p`.trim());
    }
    assert.deepEqual(errors, []);
  });
  // The advice far above goes with a correction and is back with the answer,
  // Club's before the page is drawn and Trained AI's a moment later: held as
  // the one went and not as the other came, the palette was thrown 561 and
  // 1,157 pixels down, off the screen.
  for (const [name, agent] of [['Club', 'club'], ['Trained AI', 'full']]) await check(`a tile put right in a guided game leaves its palette under the finger, advised by ${name}`, async context => {
    const { page, errors } = await open(context, { mode: 'guided', view: PHONE, available: () => true, standIn: true });
    await page.addStyleTag({ content: 'html, body { overflow-anchor: none !important; }' });
    await page.waitForSelector('[aria-label="Guided game adviser"] option[value="full"]:not(:disabled)');
    await page.select('[aria-label="Guided game adviser"]', agent);
    await page.click('.guide-prompt > .primary');
    await page.waitForSelector('.guide-prompt .notation input');
    await page.type('.guide-prompt .notation input', '123m456p789s1122z');
    await page.keyboard.press('Enter');
    await page.waitForSelector('.guide-prompt > .primary:not(:disabled)');
    await page.click('.guide-prompt > .primary');
    for (const [stage, tile] of [['dora', '7z'], ['turn', '3z']]) {
      await page.waitForSelector(`.guide-prompt[data-stage=${stage}] .palette`);
      await page.click(`.guide-prompt .palette button[data-tile="${tile}"]`);
    }
    await page.waitForSelector('.guide-prompt .weights');
    await page.$$eval('.correct, .correct .tile-entry details', all => { for (const details of all) details.open = true; });
    for (const [from, to] of [['1m', '4m'], ['4m', '1m']]) {
      await page.select('.correct .fields label:last-child select', from);
      const selector = `.correct .palette button[data-tile="${to}"]`, where = () => page.$eval(selector, node => { const { left, top, width, height } = node.getBoundingClientRect(); return [left + width / 2, top + height / 2]; });
      await page.$eval(selector, node => node.scrollIntoView({ block: 'center' }));
      const was = await where();
      await page.touchscreen.tap(...was);
      await page.waitForFunction(tile => document.querySelector('.guide-prompt .weights') && document.querySelector(`.held-tiles [data-tile="${tile}"]`), {}, to);
      const now = await where();
      assert.ok(Math.abs(now[1] - was[1]) <= 8, `the palette moved from ${was[1]} to ${now[1]}`);
    }
    assert.deepEqual(errors, []);
  });
  await check('an analysed table’s words in gold can be read in both themes', async context => {
    // In the borders' gold the agent's choice and its estimate were 3.6 to
    // 4.0 to 1 on the light theme's panel, and a palette's summary 4.4.
    const initial = emptyPosition(); initial.indicators = ['7z']; initial.players[0].hand = parseTiles('123m456p789s1123z');
    const { page, errors } = await open(context, { mode: 'physical', fixture: recordDraw(initial, 0, '4z'), available: () => true, standIn: true });
    await page.waitForSelector('[aria-label="Physical play agent"] option[value="full"]:not(:disabled)');
    await page.select('[aria-label="Physical play agent"]', 'full');
    await page.click('.physical-toolbar .primary');
    await page.waitForSelector('.weights .worth');
    for (const theme of ['light', 'dark']) {
      await page.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: theme }]);
      for (const [selector, words] of [['.recommendation > span:not(.worth)', 'the next choice'], ['.recommendation > .worth', 'the estimate'],
        ['.weight-row.best .choice-label', 'the chosen row'], ['.weight-row.best .selected-label', 'its label'], ['.tile-entry summary', 'a palette’s summary']]) {
        const seen = await wordsContrast(page, selector);
        assert.ok(seen.ratio >= 4.5, `${words} in the ${theme} theme: "${seen.text}" ${seen.colour} at ${seen.opacity} on ${seen.ground}, ${seen.ratio.toFixed(2)}`);
      }
    }
    assert.deepEqual(errors, []);
  });
} finally {
  await browser?.close();
  await new Promise(done => server.close(done));
  await cases.report('webapp reliability checks', resolve(output, 'webapp-reliability.json'));
}
