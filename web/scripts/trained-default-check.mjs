/** Trained is the default opponent, watch agent, review adviser and guided
 * adviser, in the production build with its real service worker. The
 * network's host is made unreachable for the whole browser and the page's
 * availability probe is answered here, so no check downloads the 59 MB
 * network: each one either never needs it or meets a download that fails,
 * which is exactly when the Club fallbacks must work. */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { mkdir, readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { browserChecks, launchChrome, openPanel, ownPress } from './browser-harness.mjs';
import { createFixtureHandler } from './static-fixture-server.mjs';
import init, { Game } from '../src/wasm/riichi.js';
import { MatchSession, SAVE_KEY, SETTINGS_KEY } from '../src/lib/session.js';
import { GUIDED_KEY } from '../src/lib/guided-game.js';
import { parseTiles } from '../src/lib/physical-position.js';
import { MANIFEST } from '../src/lib/model-manifest.js';
import { MEANWHILE_AFTER_MS } from '../src/lib/ui.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });
const web = fileURLToPath(new URL('../', import.meta.url)), dist = resolve(web, 'dist'), output = resolve(web, 'test-results');
const manifest = JSON.parse(await readFile(resolve(dist, 'offline-manifest.json'), 'utf8'));
const networkUrl = `${MANIFEST.origin}/${MANIFEST.object}`;
const ai = new Set(manifest.entries.filter(entry => entry.group === 'ai').map(entry => entry.url));

// The trained AI's own files can be counted. The tile faces a first visit
// does not show can be held back: the service worker's install saves them
// all before it activates, so this keeps it installing. The network's own
// download is held open by the page that asks for it (open's `hold`), so
// that it can be watched while it is still under way.
const requested = new Map(), installing = new Set();
let holdingFaces = false;
const unusedFace = name => ['tiles/matisse/', 'tiles/van-gogh/'].some(folder => name.startsWith(folder));
const server = createServer(createFixtureHandler({ root: dist, publicRoot: dist, intercept: async name => {
  requested.set(name, (requested.get(name) ?? 0) + 1);
  if (holdingFaces && unusedFace(name)) await new Promise(done => installing.add(done));
} }));
function release() {
  holdingFaces = false;
  for (const done of installing) done();
  installing.clear();
}

// A finished first hand against Club, for the review.
const finished = (() => {
  const match = new MatchSession(Game, 1, 'club', { formerClub: true });
  try {
    match.advance(false);
    for (let n = 0; n < 250 && match.view.phase !== 'over'; n++) {
      const choice = match.choices.find(c => ['ron', 'tsumo'].includes(c.kind))
        ?? match.choices.find(c => c.kind === 'pass') ?? match.choices.find(c => c.kind === 'discard') ?? match.choices[0];
      match.apply({ type: 'choose', kind: choice.kind, tile: choice.tile ?? null }); match.advance(false);
    }
    assert.equal(match.view.phase, 'over');
    assert.ok(match.engine.review().length > 1);
    return match.snapshot();
  } finally { match.dispose(); }
})();
// What a build from when Club was the default wrote on a first visit.
const previousDefaults = { version: 1, difficulty: 'club', opponents: ['club', 'club', 'club'], hints: true,
  confirmDiscards: false, shortcuts: true, tileFace: 'classic', reviewAdviser: 'club' };
// The same choice made in this build, which stands, and writes the review's
// settings with it as a first visit has them: both hiding settings off, and
// the filter on the flagged decisions.
const chosenClub = { ...previousDefaults, version: 6, reviewHideMove: false, reviewHideTiles: false, reviewFilter: 'flagged' };

const cases = browserChecks();
let browser;
// While set, a page is opened as in a browser whose WebAssembly lacks what
// Trained AI's runtime needs.
let withoutSimd = false;
// Trained AI's worker, stood in for by one that says it downloads the
// network and holds every question until the page releases it ({ release }),
// then answers each, as ever after, with the last legal move.
const STAND_IN = `let released=false;const held=[];
const answer=d=>{self.postMessage({id:d.id,progress:'network ready',ready:true});
let a=-1;for(let i=0;i<d.mask.length;i++)if(d.mask[i])a=i;const w=Array.from(d.mask,(v,i)=>Number(i===a));
self.postMessage({id:d.id,action:a,analysis:{action:a,weights:w,value:.12,hands:null}});};
self.onmessage=({data:d})=>{if(d.release){released=true;held.splice(0).forEach(answer);return;}
if(d.cancel!=null){const i=held.findIndex(q=>q.id===d.cancel);if(i>=0)held.splice(i,1);return;}
if(released)answer(d);else{held.push(d);self.postMessage({id:d.id,progress:'downloading the network 40%'});}};`;
/** A fresh browser profile. `reachable` answers the availability probe; a
 * download of the network always fails, as it does offline: at once, or with
 * `hold` when the check says so (failNetwork), having been under way until
 * then.
 *
 * `record` keeps, in `window.offerRecord`, when the turn's prompt began and
 * stopped naming a download and when Play Club meanwhile came and went, by a
 * MutationObserver there before the page's first line runs. `standIn` gives
 * the page no service worker, so that the opponents' worker fetches the
 * network itself, and puts STAND_IN in that worker's place, released by the
 * page `standIn` milliseconds after the prompt first names its download.
 * `beside` is a page whose browser this one is another window of, and `link`
 * an address of the site's own, such as '?opponents=beginner'. */
async function open({ mode = 'play', link = mode === 'play' ? '' : `?mode=${mode}`, reachable = true, saved = {}, hold = false, record = false, standIn = 0, beside = null, size = { width: 1100, height: 900 } } = {}) {
  const page = await (beside?.browserContext() ?? await cases.openContext(browser)).newPage();
  page.problems = [];
  page.on('pageerror', error => page.problems.push(error.message));
  await page.setViewport(size);
  await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
  if (record || standIn) await page.evaluateOnNewDocument(({ prompt, standIn, code }) => {
    const events = window.offerRecord = [];
    const shown = { note: false, button: false };
    let released = false;
    const say = (what, on) => {
      if (shown[what] === on) return;
      shown[what] = on;
      events.push({ what, on, at: performance.now() });
      if (what === 'note' && on && standIn && !released) {
        released = true;
        setTimeout(() => { for (const worker of window.standIns) worker.postMessage({ release: true }); }, standIn);
      }
    };
    const look = () => {
      say('note', /\b(downloading|waiting for another window)\b/.test(document.querySelector(prompt)?.textContent ?? ''));
      say('button', Boolean(document.querySelector('[data-club-meanwhile]')));
    };
    new MutationObserver(look).observe(document, { childList: true, subtree: true, characterData: true });
    if (!standIn) return;
    Object.defineProperty(navigator, 'serviceWorker', { value: undefined });
    window.standIns = [];
    const RealWorker = window.Worker;
    window.Worker = function Worker(url, options) {
      if (!String(url).includes('policy.worker')) return new RealWorker(url, options);
      const worker = new RealWorker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })));
      window.standIns.push(worker);
      return worker;
    };
  }, { prompt: PROMPT, standIn, code: STAND_IN });
  if (withoutSimd) await page.evaluateOnNewDocument(() => { WebAssembly.validate = () => false; });
  await page.evaluateOnNewDocument(({ url, reachable, saved, hold }) => {
    for (const [key, value] of Object.entries(saved)) if (localStorage.getItem(key) === null) localStorage.setItem(key, value);
    const realFetch = window.fetch;
    window.networkDownloads = 0;
    window.heldDownloads = [];
    window.fetch = (input, options) => {
      const target = input instanceof Request ? input.url : String(input);
      if (target !== url) return realFetch(input, options);
      const method = String(options?.method ?? (input instanceof Request ? input.method : 'GET')).toUpperCase();
      if (method === 'HEAD') return Promise.resolve(new Response(null, { status: reachable ? 200 : 404 }));
      window.networkDownloads++;
      const failed = new TypeError('Failed to fetch');
      return hold ? new Promise((_, reject) => window.heldDownloads.push(() => reject(failed))) : Promise.reject(failed);
    };
  }, { url: networkUrl, reachable, saved, hold });
  await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/${link}`, { waitUntil: 'domcontentloaded' });
  return page;
}
const settings = page => page.evaluate(key => JSON.parse(localStorage.getItem(key)), SETTINGS_KEY);
const match = page => page.evaluate(key => JSON.parse(localStorage.getItem(key)), SAVE_KEY);
// The turn's prompt: what it says, with how far a download has got beside it.
const PROMPT = '.controls .prompt';
const prompt = page => page.$eval(PROMPT, el => el.textContent.trim());
// The download as every wait names it: the network's size as it is fetched.
const DOWNLOAD = `the trained network (${Math.round((MANIFEST.storedBytes ?? MANIFEST.bytes) / 1e6)} MB)`;
async function clickButton(page, scope, text) {
  await page.waitForFunction((scope, text) => [...document.querySelectorAll(`${scope} button`)]
    .some(button => button.textContent.trim() === text && !button.disabled), {}, scope, text);
  await page.evaluate((scope, text) => [...document.querySelectorAll(`${scope} button`)]
    .find(button => button.textContent.trim() === text && !button.disabled).click(), scope, text);
}
/** Waits until a Trained wait inside `scope` names the network's download,
 * which the page holds open (open's `hold`) so that it is under way. */
async function downloading(page, scope) {
  await page.waitForFunction((scope, download) => new RegExp(`downloading ${download.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')} \\d+%`).test(document.querySelector(scope)?.textContent ?? ''),
    { timeout: 60000 }, scope, DOWNLOAD);
  // The note is said as the save begins, a moment before the page asks for
  // the network: its turn at the network and what is stored are looked at
  // first. On a slow machine that moment is long enough to be seen, so the
  // request is waited for, not expected at once.
  await page.waitForFunction(() => window.heldDownloads.length > 0, { timeout: 30000 })
    .catch(() => assert.fail('the trained network never started downloading'));
}
/** Ends the download the page holds open: the network cannot be had. */
const failNetwork = page => page.evaluate(() => { for (const fail of window.heldDownloads.splice(0)) fail(); });
const check = (name, body) => cases.check(name, async () => {
  requested.clear();
  try { await body(); } finally { release(); }
});

try {
  await mkdir(output, { recursive: true });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  // Nothing in this browser can reach the network's host.
  browser = await launchChrome({ args: [`--host-resolver-rules=MAP ${new URL(networkUrl).hostname} ~NOTFOUND`] });

  await check('a first visit plays Trained opponents, shows their download on the table beside the install and continues with Club when it fails', async () => {
    holdingFaces = true;
    const page = await open({ hold: true });
    await page.waitForSelector('.board');
    assert.equal(await page.$eval('select[aria-label="Opponents"]', el => el.value), 'neural');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key))?.opponents?.length === 3, {}, SAVE_KEY);
    assert.deepEqual((await match(page)).opponents, ['neural', 'neural', 'neural']);
    assert.deepEqual(await settings(page), { version: 6, difficulty: 'neural', opponents: ['neural', 'neural', 'neural'],
      hints: true, confirmDiscards: false, shortcuts: true, tileFace: 'classic', reviewAdviser: 'strong', reviewHideMove: false, reviewHideTiles: false,
      reviewFilter: 'flagged' });
    // East discards first; then, or at once, a Trained opponent waits. The
    // network's download does not wait for the service worker, which on a
    // first visit is still saving the game and every tile graphic: it begins
    // at once, and the table shows it rather than only "thinking".
    const download = `downloading ${DOWNLOAD}`;
    await page.waitForFunction((prompt, text) => document.querySelector(prompt)?.textContent.includes(text)
      || document.querySelector('.hand button[data-hand-index]:not(:disabled)'), { timeout: 60000 }, PROMPT, download);
    if (!(await prompt(page)).includes(download)) await page.click('.hand button[data-hand-index]:not(:disabled)');
    await downloading(page, PROMPT);
    // Only the prompt's words are a live region: how far the download has
    // got is shown beside them, outside it, so that a screen reader hears
    // the download once and not at every percent.
    assert.deepEqual(await page.$eval(PROMPT, el => [el.querySelector('[role="status"]').textContent.trim(), /^\d+%$/.test(el.querySelector('[data-figure]').textContent),
      Boolean(el.querySelector('[data-figure]').closest('[role="status"], [aria-live]'))]), [download, true, false]);
    assert.equal(await page.$eval(PROMPT, el => getComputedStyle(el, '::first-letter').textTransform), 'uppercase', 'it reads as every other sentence of the prompt');
    for (const deadline = Date.now() + 30000; !installing.size;) {
      assert.ok(Date.now() < deadline, 'the service worker never reached the unused faces');
      await new Promise(done => setTimeout(done, 50));
    }
    assert.equal(await page.evaluate(async () => Boolean((await navigator.serviceWorker.getRegistration())?.active)), false,
      'the install is still running, and the network did not wait for it');
    assert.match(await page.$eval('[data-offline-status]', el => el.textContent), /Downloading AI… \d+%/);
    // The runtime is the worker's to save, once it is there.
    for (const url of ai) assert.equal(requested.get(url) ?? 0, 0, `fetched before the worker was there: ${url}`);
    await page.screenshot({ path: resolve(output, 'trained-default-download.png'), fullPage: true });
    // The network itself cannot be had: the table offers its fallbacks.
    await failNetwork(page);
    await page.waitForSelector('.failure .recovery-actions', { timeout: 120000 });
    assert.equal(await page.$eval('.failure [role="alert"]', el => el.textContent), "No connection to the network's server.", 'in the page\'s words, not the browser\'s');
    assert.ok(await page.evaluate(() => window.networkDownloads) > 0, 'the network download was attempted');
    const offered = await page.$$eval('.failure .recovery-actions button', buttons => buttons.map(button => button.textContent.trim()));
    assert.ok(offered.includes('Retry trained opponent'), offered.join(', '));
    assert.ok(offered.includes('Continue with Club opponents'), offered.join(', '));
    await clickButton(page, '.failure .recovery-actions', 'Continue with Club opponents');
    await page.waitForFunction(() => !document.querySelector('.failure') && document.querySelector('.hand button[data-hand-index]:not(:disabled), .call-options button:not(:disabled)'), { timeout: 45000 });
    assert.ok((await match(page)).commands.some(command => command.type === 'club'));
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).difficulty === 'club', {}, SETTINGS_KEY);
    assert.deepEqual((await settings(page)).opponents, ['club', 'club', 'club'], 'the player\'s fallback is the table they now have');
    assert.equal(await page.$eval('select[aria-label="Opponents"]', el => el.value), 'club');
    assert.deepEqual(page.problems, []);
  });

  await check('a browser that cannot run Trained AI says so at its first move, fetches nothing of it, and offers Club without a Retry', async () => {
    withoutSimd = true;
    const page = await open().finally(() => { withoutSimd = false; });
    await page.waitForSelector('.board');
    await page.waitForFunction(() => document.querySelector('.failure, .hand button[data-hand-index]:not(:disabled)'), { timeout: 60000 });
    if (!await page.$('.failure')) await page.click('.hand button[data-hand-index]:not(:disabled)');
    await page.waitForSelector('.failure .recovery-actions', { timeout: 60000 });
    assert.equal(await page.$eval('.failure [role="alert"]', el => el.textContent), 'This browser cannot run Trained AI.');
    assert.deepEqual((await page.$$eval('.failure .recovery-actions button', buttons => buttons.map(button => button.textContent.trim()))).map(words => words.replace(/left|opposite|right/, '…')),
      ['Use Club for … opponent only', 'Continue with Club opponents', 'New game']);
    // Once the game is saved, neither the network nor the runtime has been asked for, and the section offers no download.
    await page.waitForFunction(() => document.querySelector('[data-offline-status]')?.textContent === 'Offline: game ready', { timeout: 120000 });
    assert.match(await page.$eval('[data-ai-status]', el => el.textContent), /This browser cannot run Trained AI\.$/);
    assert.equal(await page.$('[data-download-ai]'), null);
    assert.equal(await page.evaluate(() => window.networkDownloads), 0);
    for (const url of ai) assert.equal(requested.get(url) ?? 0, 0, `fetched for nothing: ${url}`);
    await page.screenshot({ path: resolve(output, 'trained-default-cannot-run.png'), fullPage: true });
    await clickButton(page, '.failure .recovery-actions', 'Continue with Club opponents');
    await page.waitForFunction(() => !document.querySelector('.failure') && document.querySelector('.hand button[data-hand-index]:not(:disabled), .call-options button:not(:disabled)'), { timeout: 45000 });
    assert.deepEqual((await settings(page)).opponents, ['club', 'club', 'club']);
    assert.deepEqual(page.problems, []);
  });

  await check('Play Club meanwhile gives a table waiting for the download to Club for the match, and Trained stays the stored choice through a reload and a new game', async () => {
    // The network's download is held open, so it is under way for as long as
    // this check runs, after the reload too.
    const page = await open({ hold: true });
    await page.waitForSelector('.board');
    // East discards first; then, or at once, a Trained opponent waits, and
    // once what it waits for has been the download for two seconds the table
    // offers Club meanwhile: each wait for it below waits for the button.
    const playable = '.hand button[data-hand-index]:not(:disabled), .call-options button:not(:disabled)';
    await page.waitForFunction(() => document.querySelector('[data-club-meanwhile], .hand button[data-hand-index]:not(:disabled)'), { timeout: 60000 });
    if (!await page.$('[data-club-meanwhile]')) await page.click('.hand button[data-hand-index]:not(:disabled)');
    await page.waitForSelector('[data-club-meanwhile]', { timeout: 60000 });
    assert.ok((await prompt(page)).includes(`downloading ${DOWNLOAD}`), 'the wait is the download');
    const chosen = await settings(page);
    assert.deepEqual([chosen.difficulty, chosen.opponents], ['neural', ['neural', 'neural', 'neural']]);
    await page.screenshot({ path: resolve(output, 'trained-default-meanwhile.png'), fullPage: true });
    // The wait holds nobody in Play either: the other modes open while the
    // download goes on, and on coming back the match is there as it was,
    // still waiting, with the offer.
    const waitingMatch = JSON.stringify(await match(page));
    assert.deepEqual(await page.$$eval('.game-modes button', buttons => buttons.map(button => button.disabled)), [false, false, false, false],
      'no mode is held by the waiting match');
    await page.click('.game-modes button:nth-child(2)');
    await page.waitForSelector('.agent-watch');
    assert.equal(await page.$('[data-club-meanwhile]'), null);
    assert.equal(await page.$eval('.game-modes button:nth-child(2)', button => button.getAttribute('aria-pressed')), 'true');
    await page.click('.game-modes button:first-child');
    await page.waitForSelector('[data-club-meanwhile]', { timeout: 60000 });
    assert.equal(JSON.stringify(await match(page)), waitingMatch, 'the match is as it was');
    assert.ok((await prompt(page)).includes(`downloading ${DOWNLOAD}`), 'and still waits for the download');
    await page.click('[data-club-meanwhile]');
    await page.waitForFunction(playable => !document.querySelector('[data-club-meanwhile]') && document.querySelector(playable), { timeout: 45000 }, playable);
    assert.equal(await page.$('.failure'), null, 'nothing failed, and nothing asks to be recovered');
    // The match is Club's from here, and shows it; its Trained seats were
    // given up by one recorded command, as after a failure.
    assert.equal((await match(page)).commands.filter(command => command.type === 'club').length, 1);
    // The select says Club stands in, in an entry of its own, rather than
    // showing Club as if it were the player's choice.
    assert.deepEqual(await page.$eval('select[aria-label="Opponents"]', el => [el.value, el.selectedOptions[0].textContent.trim()]), ['meanwhile', 'Club meanwhile']);
    assert.deepEqual(await page.$$eval('.place .opponent-type', badges => badges.map(badge => badge.dataset.controller)), ['club', 'club', 'club']);
    // The button went as it was pressed: the hand has focus, not the page.
    assert.ok(await page.evaluate(() => document.querySelector('.hand').contains(document.activeElement)), 'focus goes on to the hand');
    // The table the player chose is still what is stored.
    assert.deepEqual(await settings(page), chosen);
    const before = (await match(page)).commands.length;
    await (await page.$('.call-options [data-choice=pass]') ?? await page.$('.hand button[data-hand-index]:not(:disabled)')).click();
    await page.waitForFunction((key, count) => JSON.parse(localStorage.getItem(key)).commands.length > count, { timeout: 45000 }, SAVE_KEY, before);
    assert.ok(!(await match(page)).commands.some(command => command.type === 'opponent'), 'no Trained move is played or waited for');
    assert.deepEqual(await settings(page), chosen, 'nor does a move store the stand-in');
    // Loaded again, nothing saved marks the stand-in: the match says Club and
    // the stored choice Trained, and the page keeps both as they are.
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector(`${playable}, .screen`, { timeout: 60000 });
    assert.equal(await page.$eval('select[aria-label="Opponents"]', el => el.value), 'meanwhile');
    assert.deepEqual(await settings(page), chosen);
    // A new game while the network is still not saved keeps the stand-in.
    page.on('dialog', dialog => void dialog.accept());
    const seed = (await match(page)).seed;
    await page.click('.restart');
    await page.waitForFunction((key, seed) => JSON.parse(localStorage.getItem(key)).seed !== seed, {}, SAVE_KEY, seed);
    assert.deepEqual((await match(page)).opponents, ['club', 'club', 'club']);
    assert.deepEqual(await settings(page), chosen);
    assert.equal(await page.$('.failure'), null);
    assert.equal(await page.$eval('select[aria-label="Opponents"]', el => el.value), 'meanwhile');
    // The player's own pick of Club, the table the match already plays,
    // makes Club their choice as the match stands: it is stored, the stand-in
    // ends, nothing is dealt for it, and it sticks through a new game.
    const picked = await match(page);
    await page.select('select[aria-label="Opponents"]', 'club');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).difficulty === 'club', {}, SETTINGS_KEY);
    assert.deepEqual((await settings(page)).opponents, ['club', 'club', 'club']);
    await page.waitForFunction(() => document.querySelector('select[aria-label="Opponents"]').value === 'club');
    assert.equal(await page.$('select[aria-label="Opponents"] option[value="meanwhile"]'), null, 'no stand-in is said any more');
    assert.equal((await match(page)).commands.length, picked.commands.length, 'nothing was played or dealt by the pick');
    // The next move is this same match's: had the pick dealt a game, what
    // is saved by now would be that game, of another seed.
    await page.waitForSelector(playable, { timeout: 45000 });
    await (await page.$('.call-options [data-choice=pass]') ?? await page.$('.hand button[data-hand-index]:not(:disabled)')).click();
    await page.waitForFunction((key, count) => JSON.parse(localStorage.getItem(key)).commands.length > count, { timeout: 45000 }, SAVE_KEY, picked.commands.length);
    const kept = await match(page);
    assert.equal(kept.seed, picked.seed, 'the match goes on: no game is dealt for a pick of the table it plays');
    const clubSeed = kept.seed;
    await page.click('.restart');
    await page.waitForFunction((key, seed) => JSON.parse(localStorage.getItem(key)).seed !== seed, {}, SAVE_KEY, clubSeed);
    assert.deepEqual((await match(page)).opponents, ['club', 'club', 'club']);
    assert.deepEqual((await settings(page)).opponents, ['club', 'club', 'club']);
    assert.equal(await page.$eval('select[aria-label="Opponents"]', el => el.value), 'club');
    assert.deepEqual(page.problems, []);
  });

  // How long after the latest start of a wait for the download each offer of
  // Play Club meanwhile came, in milliseconds, from open's `record`. Measured
  // in the page, as the document changed, so a slow machine only lengthens it.
  const offerRecord = page => page.evaluate(() => window.offerRecord);
  const offerDelays = events => events.filter(event => event.what === 'button' && event.on).map(offer => {
    const start = events.filter(event => event.what === 'note' && event.on && event.at <= offer.at).at(-1);
    assert.ok(start, 'offered with no wait for the download said');
    return offer.at - start.at;
  });
  // Lower bounds only: a timer may fire late, never early, but the prompt's
  // change is seen a moment after the timer starts, so a little is allowed.
  const SOONEST_OFFER_MS = MEANWHILE_AFTER_MS - 100;

  await check('in a low window the offer of Club comes into view beside its words, and a player who reads the tile guide is left there', async () => {
    const size = { width: 1280, height: 600 }, button = '[data-club-meanwhile]', first = '.hand button[data-hand-index="0"]:not(:disabled)';
    // East throws first, by a press that moves nothing on the page.
    const offered = async page => {
      await page.waitForFunction((...any) => any.some(selector => document.querySelector(selector)), { timeout: 60000 }, button, first);
      await page.evaluate((button, first) => {
        if (!document.querySelector(button)) document.querySelector(first)?.dispatchEvent(new MouseEvent('click', { bubbles: true, detail: 1 }));
      }, button, first);
      await page.waitForSelector(button, { timeout: 60000 });
      return page.evaluate(async (button, prompt) => {
        for (let frame = 0; frame < 30; frame++) await new Promise(requestAnimationFrame);
        const [offer, words] = [button, prompt].map(selector => document.querySelector(selector).getBoundingClientRect());
        return { bottom: offer.bottom, beside: offer.top < words.bottom && offer.bottom > words.top, high: innerHeight, scrolled: scrollY };
      }, button, PROMPT);
    };
    const page = await open({ hold: true, size });
    await page.waitForSelector('.board');
    const seen = await offered(page);
    assert.ok(seen.beside && seen.scrolled > 0 && seen.bottom <= seen.high, JSON.stringify(seen));
    assert.deepEqual(page.problems, []);
    const reader = await open({ hold: true, size });
    await reader.waitForSelector('.board');
    await openPanel(reader, '.guide > summary');
    const left = await offered(reader);
    assert.ok(left.scrolled === 0 && left.bottom > left.high, JSON.stringify(left));
    assert.deepEqual(reader.problems, []);
  });

  await check('Play Club meanwhile is offered once the wait for the download has lasted two seconds, goes with the wait, and a new wait counts them anew', async () => {
    const page = await open({ hold: true, record: true });
    await page.waitForSelector('.board');
    const download = `downloading ${DOWNLOAD}`;
    await page.waitForFunction((prompt, text) => document.querySelector(prompt)?.textContent.includes(text)
      || document.querySelector('.hand button[data-hand-index]:not(:disabled)'), { timeout: 60000 }, PROMPT, download);
    if (!(await prompt(page)).includes(download)) await page.click('.hand button[data-hand-index]:not(:disabled)');
    await downloading(page, PROMPT);
    // The note is said at once, the button not yet: absent as the note shows,
    // unless this machine was slow enough for two seconds to pass since.
    const early = await page.evaluate(() => {
      const start = window.offerRecord.find(event => event.what === 'note' && event.on);
      return { since: performance.now() - start.at, offered: Boolean(document.querySelector('[data-club-meanwhile]')) };
    });
    assert.ok(!early.offered || early.since >= SOONEST_OFFER_MS, `offered ${Math.round(early.since)} ms into the wait`);
    await page.waitForSelector('[data-club-meanwhile]', { timeout: 60000 });
    let delays = offerDelays(await offerRecord(page));
    assert.equal(delays.length, 1);
    assert.ok(delays[0] >= SOONEST_OFFER_MS, `offered ${Math.round(delays[0])} ms into the wait`);
    assert.ok((await prompt(page)).includes(download), 'the wait is still the download');
    // The download fails: the wait ends, and the button goes with it.
    await failNetwork(page);
    await page.waitForSelector('.failure .recovery-actions', { timeout: 120000 });
    await page.waitForFunction(() => !document.querySelector('[data-club-meanwhile]'));
    // Retried, the download is held again: a new wait, whose two seconds
    // are counted from its own start.
    await clickButton(page, '.failure .recovery-actions', 'Retry trained opponent');
    await downloading(page, PROMPT);
    await page.waitForSelector('[data-club-meanwhile]', { timeout: 60000 });
    const events = await offerRecord(page);
    assert.ok(events.filter(event => event.what === 'note' && event.on).length >= 2, 'the retry\'s wait is a wait of its own');
    delays = offerDelays(events);
    assert.equal(delays.length, 2);
    assert.ok(delays[1] >= SOONEST_OFFER_MS, `offered again ${Math.round(delays[1])} ms into the new wait`);
    assert.deepEqual(page.problems, []);
  });

  await check('a download over within two seconds never shows Play Club meanwhile, and the Trained opponent plays', async () => {
    const playable = '.hand button[data-hand-index]:not(:disabled), .call-options button:not(:disabled)';
    const played = (key, playable) => JSON.parse(localStorage.getItem(key) ?? 'null')?.commands?.some(command => command.type === 'opponent')
      || Boolean(document.querySelector(playable));
    // The page releases the download 300 ms into the wait. Whether the wait
    // then ends inside two seconds is up to the machine: one too slow for it
    // tries again, and a wait that lasted longer proves nothing either way.
    for (let attempt = 1; ; attempt++) {
      const page = await open({ record: true, standIn: 300 });
      await page.waitForSelector('.board');
      for (let move = 0; !(await match(page))?.commands?.some(command => command.type === 'opponent'); move++) {
        assert.ok(move < 30, 'no Trained opponent played');
        await page.waitForFunction(played, { timeout: 60000 }, SAVE_KEY, playable);
        if ((await match(page))?.commands?.some(command => command.type === 'opponent')) break;
        const before = (await match(page)).commands.length;
        await ownPress();
        await (await page.$('.call-options [data-choice=pass]') ?? await page.$('.hand button[data-hand-index]:not(:disabled)')).click();
        await page.waitForFunction((key, count) => JSON.parse(localStorage.getItem(key)).commands.length > count, { timeout: 45000 }, SAVE_KEY, before);
      }
      const start = (await offerRecord(page)).find(event => event.what === 'note' && event.on);
      assert.ok(start, 'the Trained opponent waited for its download');
      // Read once a timer left over from the wait would have fired, so that
      // a button offered after a short wait had ended is seen too.
      await page.waitForFunction(at => performance.now() > at, { timeout: 30000 }, start.at + MEANWHILE_AFTER_MS + 500);
      const events = await offerRecord(page);
      const end = events.find(event => event.what === 'note' && !event.on && event.at > start.at);
      assert.ok(end, 'and the wait ended');
      assert.deepEqual(offerDelays(events).filter(delay => delay < SOONEST_OFFER_MS), [], 'never offered early');
      assert.deepEqual(page.problems, []);
      if (end.at - start.at < SOONEST_OFFER_MS) {
        assert.deepEqual(events.filter(event => event.what === 'button'), [], 'a wait under two seconds offers nothing');
        break;
      }
      assert.ok(attempt < 3, `every wait lasted two seconds or more (the last ${Math.round(end.at - start.at)} ms)`);
      await page.close();
    }
  });

  // Trained at every seat, chosen in this build.
  const chosenTrained = { ...chosenClub, difficulty: 'neural', opponents: ['neural', 'neural', 'neural'] };
  const menu = page => page.$eval('select[aria-label="Opponents"]', el => el.value);

  await check('a table chosen in another window counts where Play is opened later than the page', async () => {
    const page = await open({ mode: 'watch', hold: true, saved: { [SETTINGS_KEY]: JSON.stringify(chosenTrained) } });
    await page.waitForSelector('.agent-watch');
    const other = await open({ beside: page, hold: true });
    other.on('dialog', dialog => void dialog.accept());
    await other.waitForSelector('.board');
    await other.select('select[aria-label="Opponents"]', 'club');
    await other.waitForFunction(key => JSON.parse(localStorage.getItem(key))?.opponents[0] === 'club', { timeout: 45000 }, SAVE_KEY);
    await page.bringToFront();
    await page.click('.game-modes button:first-child');
    await page.waitForSelector('.board');
    assert.equal(await menu(page), 'club', 'Club is the player\'s table, and stands in for none');
    assert.equal(await page.evaluate(() => window.networkDownloads), 0, 'so no network is asked for');
    const { seed } = await match(page);
    page.on('dialog', dialog => void dialog.accept());
    await page.click('.restart');
    await page.waitForFunction((key, seed) => JSON.parse(localStorage.getItem(key)).seed !== seed, { timeout: 45000 }, SAVE_KEY, seed);
    assert.deepEqual([(await match(page)).opponents, (await settings(page)).opponents], [['club', 'club', 'club'], ['club', 'club', 'club']]);
    assert.deepEqual([...page.problems, ...other.problems], []);
  });

  await check('a link that names a table is played as it says, and leaves the player\'s own table stored until they pick one there', async () => {
    const usual = page => page.goto(`http://127.0.0.1:${server.address().port}/mahjong/`, { waitUntil: 'domcontentloaded' });
    const trained = ['neural', 'neural', 'neural'], own = { [SETTINGS_KEY]: JSON.stringify(chosenTrained) };
    // A Watch link met on a first visit: the first game after it is Trained's.
    const page = await open({ link: '?mode=watch&opponents=beginner', hold: true });
    await page.waitForSelector('.agent-watch');
    assert.deepEqual((await settings(page)).opponents, trained);
    await usual(page); await page.waitForSelector('.board');
    assert.deepEqual([await menu(page), (await match(page)).opponents], ['neural', trained]);
    // Club stands in for Trained in the match that is saved: a link to Play
    // shows the match, and the usual address says so again afterwards.
    const standIn = await open({ link: '?opponents=beginner', hold: true, saved: { ...own, [SAVE_KEY]: JSON.stringify(finished) } });
    await standIn.waitForSelector('.board');
    assert.deepEqual((await settings(standIn)).opponents, trained);
    await usual(standIn); await standIn.waitForSelector('.board');
    assert.equal(await menu(standIn), 'meanwhile');
    // With no match saved the link deals its own table, and stores nothing;
    // what the player picks there is stored as any pick is.
    const dealt = await open({ link: '?opponents=beginner', hold: true, saved: own });
    dealt.on('dialog', dialog => void dialog.accept());
    await dealt.waitForSelector('.board');
    assert.deepEqual([await menu(dealt), (await match(dealt)).opponents, (await settings(dealt)).opponents], ['beginner', ['beginner', 'beginner', 'beginner'], trained]);
    await dealt.select('select[aria-label="Opponents"]', 'club');
    await dealt.waitForFunction(key => JSON.parse(localStorage.getItem(key)).difficulty === 'club', { timeout: 45000 }, SETTINGS_KEY);
    assert.deepEqual((await settings(dealt)).opponents, ['club', 'club', 'club']);
    assert.deepEqual([...page.problems, ...standIn.problems, ...dealt.problems], []);
  });

  await check('settings saved before generation 810 meet Trained once and keep everything else', async () => {
    const page = await open({ saved: { [SETTINGS_KEY]: JSON.stringify({ ...previousDefaults, hints: false, tileFace: 'van-gogh' }) } });
    await page.waitForSelector('.board');
    assert.equal(await page.$eval('select[aria-label="Opponents"]', el => el.value), 'neural');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key))?.version === 6, {}, SETTINGS_KEY);
    assert.deepEqual(await settings(page), { version: 6, difficulty: 'neural', opponents: ['neural', 'neural', 'neural'],
      hints: false, confirmDiscards: false, shortcuts: true, tileFace: 'van-gogh', reviewAdviser: 'strong', reviewHideMove: false, reviewHideTiles: false,
      reviewFilter: 'flagged' });
    assert.deepEqual(page.problems, []);
  });

  await check('Club chosen in this build is kept, and nothing downloads the network', async () => {
    const page = await open({ saved: { [SETTINGS_KEY]: JSON.stringify(chosenClub) } });
    await page.waitForSelector('.hand');
    assert.equal(await page.$eval('select[aria-label="Opponents"]', el => el.value), 'club');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key))?.opponents?.length === 3, {}, SAVE_KEY);
    assert.deepEqual((await match(page)).opponents, ['club', 'club', 'club']);
    for (let move = 0; move < 3; move++) {
      await page.waitForFunction(() => document.querySelector('.screen, .hand button[data-hand-index]:not(:disabled), .call-options button:not(:disabled)'), { timeout: 45000 });
      if (await page.$('.screen')) break;
      const before = (await match(page)).commands.length;
      await ownPress();
      await (await page.$('.call-options [data-choice=pass]') ?? await page.$('.hand button[data-hand-index]:not(:disabled)')).click();
      await page.waitForFunction((key, count) => JSON.parse(localStorage.getItem(key)).commands.length > count, { timeout: 45000 }, SAVE_KEY, before);
    }
    assert.deepEqual(await settings(page), chosenClub);
    assert.equal(await page.evaluate(() => window.networkDownloads), 0);
    for (const url of ai) assert.equal(requested.get(url) ?? 0, 0, `Club play fetched ${url}`);
    assert.deepEqual(page.problems, []);
  });

  await check('a first review is Trained AI, and Club reviews in its place while the network is out of reach', async () => {
    const page = await open({ reachable: false, saved: { [SAVE_KEY]: JSON.stringify(finished) } });
    await page.waitForSelector('.screen .quiet'); await page.click('.screen .quiet');
    await page.waitForSelector('select[aria-label="Review adviser"]');
    assert.equal(await page.$eval('select[aria-label="Review adviser"]', el => el.value), 'strong');
    assert.equal(await page.$eval('select[aria-label="Review adviser"] option[value="strong"]', el => el.disabled), true);
    // The note's words arrive once the review has been drawn, for a screen
    // reader to hear them.
    await page.waitForFunction(() => /Club reviews this hand/.test(document.querySelector('[data-review-fallback]')?.textContent ?? ''));
    assert.match(await page.$eval('.review .summary', el => el.textContent), /matched Club/);
    assert.equal(await page.$('.review [role="alert"]'), null);
    // The default is kept for when the network can be had, not replaced by the fallback.
    assert.equal((await settings(page)).reviewAdviser, 'strong');
    assert.equal(await page.evaluate(() => window.networkDownloads), 0);
    await page.screenshot({ path: resolve(output, 'trained-default-review-fallback.png'), fullPage: true });
    assert.deepEqual(page.problems, []);
  });

  await check('a Trained review shows the download it waits for and, when that fails, offers Club, which is then remembered', async () => {
    const page = await open({ hold: true, saved: { [SAVE_KEY]: JSON.stringify(finished) } });
    // Opened before or after the probe answers: a review shown by Club in the
    // meantime turns to Trained AI the moment the network is reported.
    await page.waitForSelector('.screen .quiet'); await page.click('.screen .quiet');
    await page.waitForSelector('select[aria-label="Review adviser"]');
    await downloading(page, '.review');
    // The status line says only that Trained AI is reviewing; the count and
    // the download's note, which change too often to be read out, are beside it.
    assert.match(await page.$eval('.review', el => el.textContent), /Trained AI is reviewing your decisions…\s*0 of \d+ · downloading the trained network/);
    assert.equal(await page.$eval('.review [data-review-progress]', el => el.textContent.trim()), 'Trained AI is reviewing your decisions…');
    assert.match(await page.$eval('.review [data-review-count]', el => el.textContent.trim()), /^0 of \d+ · downloading the trained network/);
    await failNetwork(page);
    await page.waitForSelector('.review [role="alert"] [data-review-club]', { timeout: 120000 });
    assert.ok(await page.evaluate(() => window.networkDownloads) > 0, 'the trained review asked for the network');
    assert.deepEqual(await page.$$eval('.review [role="alert"] button', buttons => buttons.map(button => button.textContent.trim())),
      ['Retry Trained review', 'Review with Club']);
    // Either button goes from the page with the failure it answers, so focus
    // goes on to the review's heading rather than dropping to the page.
    // Retry, pressed by keyboard: the retry fails as the first try did, and
    // says so in an alert of its own.
    const onHeading = () => page.evaluate(() => document.activeElement?.matches('.review h2') ?? false);
    await page.$eval('.review [role="alert"]', el => { el.dataset.first = ''; });
    await page.focus('.review [data-review-retry]');
    await page.keyboard.press('Enter');
    assert.equal(await onHeading(), true, 'Retry Trained review hands focus on to the heading');
    await page.waitForSelector('.review [role="alert"]:not([data-first]) [data-review-club]', { timeout: 120000 });
    assert.equal(await onHeading(), true, 'focus stays there as the retry fails');
    // Review with Club, pressed by pointer.
    await page.click('[data-review-club]');
    await page.waitForFunction(() => document.querySelector('.review .summary')?.textContent.includes('matched Club'));
    assert.equal(await onHeading(), true, 'Review with Club hands focus on to the heading');
    assert.equal(await page.$eval('select[aria-label="Review adviser"]', el => el.value), 'club');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).reviewAdviser === 'club', {}, SETTINGS_KEY);
    assert.deepEqual(page.problems, []);
  });

  await check('Agent watch puts Trained in every seat, shows its download and can watch the same table with Club when the network fails', async () => {
    const page = await open({ hold: true, mode: 'watch' });
    const lineup = () => page.$$eval('.agent-fields select', selects => selects.map(select => select.value));
    await page.waitForFunction(() => {
      const seats = [...document.querySelectorAll('.agent-fields select')];
      return seats.length === 4 && seats.every(select => select.value === 'full');
    });
    assert.deepEqual(await lineup(), ['full', 'full', 'full', 'full']);
    await page.click('.watch-setup .primary');
    await downloading(page, '.agent-watch');
    assert.match(await page.$eval('.agent-watch', el => el.textContent), /The agents are thinking… downloading the trained network/);
    await failNetwork(page);
    await page.waitForSelector('.agent-watch [role="alert"] [data-watch-club]', { timeout: 120000 });
    assert.ok(await page.evaluate(() => window.networkDownloads) > 0);
    // Retry agent goes with the failure too: focus waits on the button that plays the next choice while the network is fetched again, and has the new failure's first button.
    const has = (what, matching) => page.waitForFunction(matching, { timeout: 20000 }).catch(async () => assert.fail(`${what}: focus is on ${await page.evaluate(() => document.activeElement?.outerHTML.slice(0, 100))}`));
    await page.$eval('.agent-watch [role="alert"] button', button => { button.dataset.first = ''; button.focus(); });
    await page.keyboard.press('Enter');
    await downloading(page, '.agent-watch');
    await has('while the network is fetched', () => document.activeElement?.matches('.watch-controls > button[aria-disabled="true"]'));
    await failNetwork(page);
    await has('as it fails again', () => document.activeElement?.matches('.agent-watch [role="alert"] button:not([data-first], [data-watch-club])'));
    // Enter held down: its first press alone counts.
    const held = async () => { for (let repeat = 0; repeat < 4; repeat++) await page.keyboard.down('Enter'); };
    const table = () => page.$eval('.agent-watch', el => [el.querySelector('.watch-round').textContent, el.querySelectorAll('.pool .tile').length, el.querySelector(':scope > details:last-child > summary').textContent]);
    await page.focus('[data-watch-club]');
    await held();
    await page.waitForSelector('.weight-row.best .choice-action:not(:disabled)', { timeout: 45000 });
    // The button went with the failure: focus goes on to what plays the table on, which the key still held does not press.
    await has('once the agents have answered', () => document.activeElement?.textContent.trim() === 'Play this choice');
    const before = await table();
    await held();
    await page.keyboard.up('Enter');
    assert.deepEqual(await table(), before, 'nothing has been played');
    assert.equal(await page.$('.agent-watch [role="alert"]'), null);
    assert.deepEqual(await lineup(), ['club', 'club', 'club', 'club']);
    assert.doesNotMatch(await page.$eval('.watch-table', el => el.textContent), /Trained/);
    assert.deepEqual(page.problems, []);
  });

  await check('a new guided game is advised by Trained, shows its download and offers Club when that advice cannot load', async () => {
    const page = await open({ hold: true, mode: 'guided' });
    const adviser = '[aria-label="Guided game adviser"]';
    const stage = value => page.waitForSelector(`.guide-prompt[data-stage="${value}"]`);
    const tile = value => page.click(`.guide-prompt .palette button[data-tile="${value}"]`);
    await page.waitForSelector('.guided-controls:not(:disabled)');
    assert.equal(await page.$eval(adviser, el => el.value), 'full');
    await page.select('[aria-label="Your seat"]', '0');
    await page.click('.guide-prompt > .primary'); await stage('hand');
    for (const t of parseTiles('123m456p789s1123z')) await tile(t);
    await page.click('.guide-prompt > .primary'); await stage('dora');
    await tile('7z'); await stage('turn');
    await tile('4z'); await stage('decision');
    await downloading(page, '.guide-prompt');
    assert.match(await page.$eval('.guide-prompt', el => el.textContent), /Your adviser is thinking… downloading the trained network/);
    await failNetwork(page);
    await page.waitForSelector('[data-guided-club]', { timeout: 120000 });
    assert.ok(await page.evaluate(() => window.networkDownloads) > 0);
    assert.ok(await page.$('.guide-prompt .failure'));
    await page.click('[data-guided-club]');
    await page.waitForSelector('.record-best', { timeout: 45000 });
    assert.equal(await page.$('.guide-prompt .failure'), null);
    assert.equal(await page.$eval(adviser, el => el.value), 'club');
    await page.waitForFunction(key => JSON.parse(localStorage.getItem(key))?.game.state.agent === 'club', {}, GUIDED_KEY);
    assert.deepEqual(page.problems, []);
  });
} finally {
  release();
  await browser?.close();
  if (server.listening) await new Promise(done => server.close(done));
  await cases.report('trained-default checks', resolve(output, 'trained-default.json'));
}
