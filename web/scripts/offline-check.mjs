/** Real production service worker, real model, real CacheStorage. Close/reopen
 * the browser with HTTP cache cleared and the server refusing every asset. */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile, mkdir, mkdtemp, rm } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { browserChecks, launchChrome, openPanel, ownPress } from './browser-harness.mjs';
import { createFixtureHandler } from './static-fixture-server.mjs';
import init, { Game } from '../src/wasm/riichi.js';
import { MatchSession, SAVE_KEY, SETTINGS_KEY } from '../src/lib/session.js';
import { MANIFEST } from '../src/lib/model-manifest.js';
import { serviceWorkerTemplate } from './offline-build.mjs';
import { observeNetworkRequests } from './network-requests.mjs';
import { TILE_IMAGE_URLS, tileImage } from '../src/lib/tile-faces.js';
import { TILE_TYPES } from '../src/lib/tiles.js';

await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });
const web = fileURLToPath(new URL('../', import.meta.url)), dist = resolve(web, 'dist'), output = resolve(web, 'test-results');
const manifest = JSON.parse(await readFile(resolve(dist, 'offline-manifest.json'), 'utf8'));
const source = await serviceWorkerTemplate();
const dragonPath = manifest.entries.find(entry => /^assets\/white-dragon-[^/]+\.webp$/.test(entry.url))?.url;
assert.ok(dragonPath, 'The selected Classic face needs its white-dragon foil artwork');
const selectedImages = [...new Set(['tiles/Back.svg', 'tiles/Front.svg',
  ...TILE_TYPES.map(tile => tileImage(tile, 'classic')), dragonPath])];
const modelPath = MANIFEST.object, networkUrl = `${MANIFEST.origin}/${MANIFEST.object}`, runtimePath = manifest.entries.find(e => e.url.startsWith('ort/') && e.url.endsWith('.wasm')).url;
const count = new Map(), refused = [], overrides = new Map();
let unavailable = false, failPath = null, dropPath = null, holdPath = null;
const heldResponses = new Set();
// Nothing is kept in the browser's own cache but where a case says so.
const headers = { 'Cache-Control': 'no-store' };
// Counts every request, and can refuse, drop, hold or replace any of them.
const server = createServer(createFixtureHandler({ root: dist, headers, intercept: async (name, request) => {
  count.set(name, (count.get(name) ?? 0) + 1);
  if (name === dropPath) request.socket.destroy();
  if (unavailable || name === failPath) { refused.push(name); return { status: 503 }; }
  // Page decoding and offline installation may request the same file.
  // Release every waiter, not just whichever request arrived last.
  if (name === holdPath) await new Promise(done => { heldResponses.add(done); });
  if (overrides.has(name)) return { body: overrides.get(name) };
} }));
const fixture = (() => {
  const session = new MatchSession(Game, 81, ['neural', 'club', 'neural'], { formerClub: true });
  try { session.advance(false); return session.snapshot(); } finally { session.dispose(); }
})();
const cases = browserChecks(), browsers = new Set(), dirs = [];
async function launch(profile) {
  const browser = await launchChrome({ userDataDir: profile });
  // The page saves the model; its workers and the service worker must not
  // fetch it again. Observe every one of them so first-download/reuse
  // assertions remain real. A closing browser may already have disposed some.
  await observeNetworkRequests(browser.defaultBrowserContext(), request => {
    if (request.url === networkUrl && request.method === 'GET') count.set(modelPath, (count.get(modelPath) ?? 0) + 1);
  });
  browsers.add(browser); return browser;
}
async function close(browser) { await browser.close(); browsers.delete(browser); }
async function page(browser, { seed = true, offline = false, strength = 'neural', browserCache = false } = {}) {
  let initial = fixture;
  if (strength !== 'neural') {
    const session = new MatchSession(Game, 81, strength, { formerClub: true });
    try { session.advance(false); initial = session.snapshot(); } finally { session.dispose(); }
  }
  const p = await browser.newPage(); p.errors = [];
  p.on('pageerror', error => p.errors.push(error.message));
  await p.setViewport({ width: 390, height: 844, hasTouch: true, isMobile: true });
  await p.setCacheEnabled(browserCache);
  if (offline) await p.setOfflineMode(true);
  if (seed) await p.evaluateOnNewDocument((key, settings, snapshot) => {
    if (!localStorage.getItem(key)) localStorage.setItem(key, JSON.stringify(snapshot));
    if (!localStorage.getItem(settings)) localStorage.setItem(settings, JSON.stringify({version:1,difficulty:snapshot.difficulty,opponents:snapshot.opponents,hints:true,confirmDiscards:true,shortcuts:true}));
    // Instrument Image only in this test. The application has no test hooks.
    const ImageClass = window.Image;
    window.preloadedImages = [];
    const decoded = new WeakSet();
    window.decodedImages = decoded;
    window.Image = class extends ImageClass {
      constructor(...args) { super(...args); window.preloadedImages.push(this); }
      async decode() { await super.decode(); decoded.add(this); }
    };
  }, SAVE_KEY, SETTINGS_KEY, initial);
  await p.goto(`http://127.0.0.1:${server.address().port}/mahjong/?opponents=${strength}&source=home-screen`, { waitUntil:'domcontentloaded' });
  return p;
}
const hand = p => p.waitForSelector('.hand', { timeout: 120000 });
const ready = p => p.waitForFunction(() => /game \+ AI ready/.test(document.querySelector('[data-offline-status]')?.textContent), { timeout: 120000 });
const saved = p => p.evaluate(key => JSON.parse(localStorage.getItem(key)), SAVE_KEY);
async function play(p, turns = 5) {
  for (let n = 0; n < turns; n++) {
    await p.waitForFunction(() => document.querySelector('.failure') || document.querySelector('.screen')
      || document.querySelector('.hand button:not(:disabled)') || document.querySelector('.call-options button:not(:disabled)'), { timeout: 45000 });
    assert.equal(await p.$('.failure'), null);
    if (await p.$('.screen')) break;
    const before = await saved(p);
    const call = await p.$('.call-options [data-choice=ron],.call-options [data-choice=tsumo],.call-options [data-choice=pass]');
    await ownPress();
    if (call) await call.click();
    else { await p.click('.hand button:not(:disabled)'); await p.click('.confirm-discard .primary'); }
    await p.waitForFunction((key,n) => JSON.parse(localStorage.getItem(key)).commands.length > n, {}, SAVE_KEY, before.commands.length);
  }
  // What the prompt says is no sign that the opponents have all moved: wait
  // for a real player decision instead.
  await p.waitForFunction(() => document.querySelector('.failure, .screen, .standings, .hand button:not(:disabled), .call-options button:not(:disabled)'), { timeout: 45000 });
  assert.equal(await p.$('.failure'), null);
  assert.deepEqual(p.errors, []);
}
async function assertSelectedDecoded(p) {
  const images = await p.evaluate(() => window.preloadedImages.map(image => ({
    url: new URL(image.src).pathname.slice('/mahjong/'.length),
    decoded: window.decodedImages.has(image) && image.complete && image.naturalWidth > 0,
  })));
  assert.deepEqual(images.map(image => image.url).sort(), [...selectedImages].sort(),
    'Decode the complete selected face exactly once, including backs and foil, but not unused sets');
  assert.ok(images.every(image => image.decoded), 'Every selected image must finish decoding before play');
}
async function assertCoreCached(p) {
  assert.ok(await p.evaluate(async entries => {
    const cache = await caches.open('mahjong-offline-v1:/mahjong/');
    return (await Promise.all(entries.filter(e => e.group === 'core').map(e =>
      cache.match(new URL(`__offline_content__/${e.hash}`, location.href).href)))).every(Boolean);
  }, manifest.entries), 'Every core resource, including unused artwork, must be saved without interacting');
}
async function waitForHeldRequest(name) {
  const deadline = Date.now() + 15000;
  while (!count.has(name)) {
    assert.ok(Date.now() < deadline, `The browser never requested the held asset: ${name}`);
    await new Promise(done => setTimeout(done, 25));
  }
}
/** Publishes the next version of the site: this build with its page changed,
 * and the worker's inventory of it. */
async function publishNext(change) {
  const config = structuredClone(manifest), html = Buffer.from(change(await readFile(resolve(dist, 'index.html'), 'utf8')));
  const entry = config.entries.find(e => e.url === 'index.html');
  entry.hash = createHash('sha256').update(html).digest('hex'); entry.bytes = html.length; config.version += '-test';
  overrides.set('index.html', html);
  overrides.set('sw.js', Buffer.from(source.replace('/* OFFLINE_CONFIG */ null', JSON.stringify(config))));
}
function releaseHeldResponses() {
  holdPath = null;
  for (const done of heldResponses) done();
  heldResponses.clear();
}
async function check(name, fn) {
  unavailable = false; failPath = null; dropPath = null; holdPath = null; overrides.clear(); count.clear(); refused.length = 0;
  headers['Cache-Control'] = 'no-store'; delete headers.Vary;
  await cases.check(name, async () => {
    try { await fn(); }
    finally { releaseHeldResponses(); for (const b of [...browsers]) await close(b); }
  });
}
async function profile() { const dir = await mkdtemp(join(tmpdir(), 'mahjong-offline-browser-')); dirs.push(dir); return dir; }
try {
  await mkdir(output, { recursive:true });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  // Beginner and Club are both built into the game and neither touches the
  // network, so the cycle runs once, with Club.
  await check('Club opponents: complete game and graphics save automatically and restart offline with NO AI download or button', async () => {
    const dir = await profile(); let b = await launch(dir); const p = await page(b, { strength: 'club' });
    await hand(p);
    await p.waitForSelector('[data-core-ready=true]');
    await assertSelectedDecoded(p);
    await assertCoreCached(p);
    assert.equal(count.get(modelPath) ?? 0, 0, 'Built-in opponents must not download the model');
    for (const entry of manifest.entries.filter(e => e.group === 'ai')) assert.equal(count.get(entry.url) ?? 0, 0, entry.url);
    const beforeFaceChange = await saved(p);
    await p.click('.settings-trigger'); await p.click('.options summary');
    for (const face of ['matisse', 'classic', 'matisse']) {
      await p.select('select[aria-label="Tile face"]', face);
      await p.waitForFunction((key, face) => JSON.parse(localStorage.getItem(key)).tileFace === face
        && [...document.querySelectorAll('.hand img')].every(img => img.src.includes('/matisse/') === (face === 'matisse')), {}, SETTINGS_KEY, face);
      assert.deepEqual(await saved(p), beforeFaceChange, 'Changing artwork must preserve the current match');
    }
    const cdp = await p.createCDPSession(); await cdp.send('Network.clearBrowserCache');
    await close(b); unavailable = true; count.clear(); refused.length = 0;
    b = await launch(dir); const cold = await page(b, { seed: false, offline: true, strength: 'club' });
    await hand(cold); await cold.waitForSelector('[data-core-ready=true]');
    assert.equal(await cold.$eval('select[aria-label="Tile face"]', select => select.value), 'matisse');
    assert.ok(await cold.$$eval('.hand img', images => images.length > 0 && images.every(image => image.src.includes('/matisse/') && image.complete && image.naturalWidth > 0)));
    await play(cold, 4);
    const before = await saved(cold);
    assert.ok(!before.commands.some(command => command.type === 'opponent'), 'Built-in game must not request the network');
    cold.on('dialog', dialog => void dialog.accept());
    await cold.click('.settings-trigger'); await cold.click('.mobile-new-game'); await hand(cold); await play(cold, 3);
    assert.notEqual((await saved(cold)).seed, before.seed);
    const art = manifest.entries.filter(e => e.url.endsWith('.svg') || e.url.includes('white-dragon')).map(e => e.url);
    assert.ok(await cold.evaluate(async urls => (await Promise.all(urls.map(async url => {
      const image = new Image(); image.src = url; await image.decode(); return image.naturalWidth > 0;
    }))).every(Boolean), art));
    assert.deepEqual(refused.filter(name => name !== 'sw.js'), []);
    await cold.screenshot({ path: resolve(output, 'automatic-game-tiles-offline.png'), fullPage: true });
    assert.deepEqual(cold.errors, []);
  });
  await check('the optional button adds ONLY trained AI bytes and does not change the match', async () => {
    const b = await launch(await profile()), p = await page(b, { strength: 'club' });
    await hand(p); await p.waitForSelector('[data-core-ready=true]');
    const before = await saved(p), previous = new Map(count);
    assert.equal(count.get(modelPath) ?? 0, 0);
    await p.click('.settings-trigger'); await p.click('.offline-settings summary');
    assert.match(await p.$eval('[data-core-status]', el => el.textContent), /Saved on this device\. Beginner and Club work offline\./);
    assert.match(await p.$eval('[data-ai-status]', el => el.textContent), /Not saved yet\./);
    assert.match(await p.$eval('[data-download-ai]', el => el.textContent), /Download trained AI/);
    await p.click('[data-download-ai]'); await ready(p);
    assert.deepEqual(await saved(p), before);
    for (const entry of manifest.entries.filter(e => e.group === 'core')) {
      assert.equal(count.get(entry.url) ?? 0, previous.get(entry.url) ?? 0, `AI button redownloaded core asset: ${entry.url}`);
    }
    assert.equal(count.get(modelPath), 1);
    await p.screenshot({ path: resolve(output, 'automatic-game-optional-ai.png'), fullPage: true });
    assert.deepEqual(p.errors, []);
  });
  await check('missing tile and icon cache entries repair automatically on reconnect without downloading AI', async () => {
    const b = await launch(await profile()), p = await page(b, { strength: 'club' });
    await hand(p); await p.waitForSelector('[data-core-ready=true]');
    const missing = manifest.entries.filter(e => e.url === 'tiles/Chun.svg' || e.url === 'favicon.ico');
    assert.equal(missing.length, 2);
    const previous = new Map(count);
    await p.evaluate(async entries => {
      const cache = await caches.open('mahjong-offline-v1:/mahjong/');
      for (const entry of entries) await cache.delete(new URL(`__offline_content__/${entry.hash}`, location.href).href);
      window.dispatchEvent(new Event('online'));
    }, missing);
    await p.waitForFunction(async entries => {
      const cache = await caches.open('mahjong-offline-v1:/mahjong/');
      return (await Promise.all(entries.map(entry => cache.match(new URL(`__offline_content__/${entry.hash}`, location.href).href)))).every(Boolean);
    }, {}, missing);
    for (const entry of missing) assert.equal(count.get(entry.url), (previous.get(entry.url) ?? 0) + 1);
    for (const entry of manifest.entries.filter(e => e.group === 'ai')) assert.equal(count.get(entry.url) ?? 0, 0);
    assert.deepEqual(p.errors, []);
  });
  // A first visit with Trained opponents also saves the network, which each
  // run downloads whole from its bucket, so only one of the two cases has
  // them; the other plays Club, which needs no network at all.
  for (const [asset, strength] of [['tiles/Chun.svg', 'neural'], [dragonPath, 'club']]) await check(`first play waits for selected artwork: ${asset}`, async () => {
    holdPath = asset;
    const b = await launch(await profile()), p = await page(b, { strength });
    await waitForHeldRequest(asset);
    assert.equal(await p.$('.hand'), null, 'No partially decoded selected face or missing foil artwork');
    // Every other picture of the face is in: the copy for offline play does
    // not share the line with them, and begins only once the page is ready,
    // also where the player leaves meanwhile and comes back, or reconnects.
    await p.waitForFunction(count => document.querySelector('.loading')?.textContent.includes(`${count - 1}/${count}`), { timeout: 60000 }, selectedImages.length);
    assert.equal(await p.$eval('.loading [role=status]', el => el.textContent), 'Loading selected tile graphics…', 'the count is shown, not read out at every picture');
    await p.evaluate(() => { document.dispatchEvent(new Event('visibilitychange')); window.dispatchEvent(new Event('online')); });
    await new Promise(done => setTimeout(done, 1000));
    assert.equal(count.get('sw.js') ?? 0, 0, 'the service worker is not there yet');
    releaseHeldResponses();
    await hand(p);
    if (strength === 'neural') await ready(p);
    else await p.waitForSelector('[data-core-ready=true]', { timeout: 120000 });
    await assertSelectedDecoded(p);
    await assertCoreCached(p);
    const faces = manifest.entries.filter(e => e.url.startsWith('tiles/') && e.url.endsWith('.svg'));
    assert.deepEqual(faces.map(face => face.url).sort(), [...TILE_IMAGE_URLS].sort());
    for (const face of faces) assert.ok(count.has(face.url), face.url);
    assert.equal(count.get(modelPath) ?? 0, strength === 'neural' ? 1 : 0);
    await p.screenshot({path:resolve(output, asset === dragonPath ? 'offline-first-foil.png' : 'offline-first-download.png'),fullPage:true});
    assert.deepEqual(p.errors, []);
  });
  await check('the first install takes from the browser\'s own cache what the page has just loaded', async () => {
    Object.assign(headers, { 'Cache-Control': 'max-age=600', Vary: 'Accept-Encoding' }); // As GitHub Pages sends them.
    const b = await launch(await profile()), p = await page(b, { strength: 'club', browserCache: true });
    await hand(p); await p.waitForSelector('[data-core-ready=true]', { timeout: 120000 });
    await assertCoreCached(p);
    // The page itself is loaded by its folder's address, not by its name.
    const twice = manifest.entries.filter(e => e.group === 'core' && e.url !== 'index.html' && count.get(e.url) !== 1);
    assert.deepEqual(twice.map(e => [e.url, count.get(e.url) ?? 0]), [], 'each file asked of the server once');
    assert.deepEqual(p.errors, []);
  });
  await check('a first visit whose connection fails for the service worker is told the game is not saved yet, and it is saved by itself', async () => {
    dropPath = 'sw.js';
    const b = await launch(await profile()), p = await page(b, { strength: 'club' });
    await hand(p);
    await p.waitForFunction(() => /could not be saved yet/.test(document.querySelector('[data-core-status]').textContent), { timeout: 60000 });
    assert.doesNotMatch(await p.$eval('.offline-settings', el => el.textContent), /unavailable/);
    dropPath = null;
    await p.waitForSelector('[data-core-ready=true]', { timeout: 120000 });
    await assertCoreCached(p);
    assert.deepEqual(p.errors, []);
  });
  await check('unused artwork does not block play; full offline readiness waits for its actual cached bytes', async () => {
    const asset = TILE_IMAGE_URLS.find(url => !selectedImages.includes(url));
    assert.ok(asset, 'The fixture must include artwork outside the selected face');
    holdPath = asset;
    const b = await launch(await profile()), p = await page(b, { strength: 'club' });
    await waitForHeldRequest(asset);
    await hand(p);
    await assertSelectedDecoded(p);
    assert.equal(await p.$('.failure'), null);
    assert.equal(await p.$eval('[data-core-ready]', el => el.getAttribute('data-core-ready')), 'false');
    const missing = manifest.entries.find(entry => entry.url === asset);
    assert.ok(missing);
    assert.equal(await p.evaluate(async entry => {
      const cache = await caches.open('mahjong-offline-v1:/mahjong/');
      return Boolean(await cache.match(new URL(`__offline_content__/${entry.hash}`, location.href).href));
    }, missing), false, 'A withheld unused image must not be counted as saved');
    await play(p, 1);
    const before = await saved(p);
    releaseHeldResponses();
    await p.waitForSelector('[data-core-ready=true]', { timeout: 120000 });
    await assertCoreCached(p);
    await assertSelectedDecoded(p);
    assert.deepEqual(await saved(p), before, 'Completing offline caching must not change the match');
    assert.equal(count.get(modelPath) ?? 0, 0);
    for (const entry of manifest.entries.filter(e => e.group === 'ai')) assert.equal(count.get(entry.url) ?? 0, 0, entry.url);
    assert.deepEqual(p.errors, []);
  });
  await check('cold browser restart with HTTP cache cleared plays real trained opponents on a plane', async () => {
    const dir = await profile(); let b = await launch(dir); const p = await page(b);
    await hand(p); await ready(p); await play(p, 3);
    const snapshot = await saved(p);
    const cdp = await p.createCDPSession(); await cdp.send('Network.clearBrowserCache');
    await close(b); unavailable = true; refused.length = 0; count.clear();
    b = await launch(dir); const cold = await page(b, { seed:false, offline:true });
    await hand(cold); await ready(cold);
    assert.deepEqual((await saved(cold)).commands, snapshot.commands);
    await play(cold, 7);
    assert.ok((await saved(cold)).commands.filter(c=>c.type==='opponent').length > snapshot.commands.filter(c=>c.type==='opponent').length);
    // Decode all art again after the process restart, not just currently held tiles.
    const art = manifest.entries.filter(e=>e.url.endsWith('.svg') || e.url.includes('white-dragon')).map(e=>e.url);
    assert.ok(await cold.evaluate(async urls => (await Promise.all(urls.map(async url=>{
      const image=new Image(); image.src=url; await image.decode(); return image.complete&&image.naturalWidth>0;
    }))).every(Boolean), art));
    // Native SW update probes may occur; the game itself must not hit network.
    assert.deepEqual(refused.filter(name=>name!=='sw.js'), []);
    // The opponents are the real network, so a hand can end inside those
    // moves; its result covers the settings panel until it is dismissed.
    if (await cold.$('.screen')) {
      await cold.click('.screen .buttons .primary');
      await cold.waitForFunction(() => !document.querySelector('.screen'), { timeout: 45000 });
      await hand(cold);
    }
    const beforeRestart = await saved(cold); cold.on('dialog', d=>void d.accept());
    await cold.click('.settings-trigger'); await cold.click('.mobile-new-game');
    await hand(cold); await play(cold, 3);
    assert.notEqual((await saved(cold)).seed, beforeRestart.seed);
    assert.deepEqual(refused.filter(name=>name!=='sw.js'), []);
    await cold.screenshot({path:resolve(output,'offline-plane-real-ai.png'),fullPage:true});
  });
  await check('interrupted runtime download stays incomplete and resumes without re-downloading good weights', async () => {
    failPath = runtimePath;
    const b=await launch(await profile()), p=await page(b); await hand(p);
    await p.waitForFunction(()=>document.body.textContent.includes('AI download incomplete'),{timeout:120000});
    assert.doesNotMatch(await p.$eval('[data-offline-status]',el=>el.textContent),/AI ready/);
    await p.waitForFunction(async()=>{
      const reg=await navigator.serviceWorker.getRegistration();
      return Boolean(reg?.active);
    });
    // The network is saved at once, whatever becomes of the runtime, which is
    // said incomplete once the network is in hand: its 59 MB are fetched
    // once, and the retry fetches the runtime alone.
    assert.equal(count.get(modelPath),1);
    failPath=null;
    await p.click('.settings-trigger'); await openPanel(p, '.offline-settings summary'); await p.click('.offline-settings button'); await ready(p); await p.click('.mobile-preferences-head button');
    assert.equal(count.get(modelPath),1); assert.ok(count.get(runtimePath)>=1);
    await play(p,4); assert.deepEqual(p.errors,[]);
  });
  await check('cached Trained remains selectable offline without an online availability check', async () => {
    const b=await launch(await profile()),p=await page(b);await hand(p);await ready(p);
    unavailable=true; refused.length=0;await p.setOfflineMode(true);await p.reload({waitUntil:'domcontentloaded'});
    await hand(p);await ready(p);await p.select('select[aria-label="Opponents"]','custom');
    await p.waitForSelector('.custom-dialog[open]');
    for(const position of ['Left','Opposite','Right'])assert.equal(await p.$eval(`select[aria-label="${position} opponent"] option[value=neural]`,el=>el.disabled),false);
    assert.deepEqual(refused.filter(name=>name!=='sw.js'),[]);
    assert.deepEqual(p.errors,[]);
  });
  await check('UI-only upgrades reuse the entire AI download and do not interrupt a running match',async()=>{
    const b=await launch(await profile()),p=await page(b);await hand(p);await ready(p);await play(p,2);
    const previous=await saved(p), modelLoads=count.get(modelPath), runtimeLoads=count.get(runtimePath);
    await publishNext(html=>`${html}\n<!-- offline update test -->`);
    await p.evaluate(async()=>{const r=await navigator.serviceWorker.getRegistration();await r.update();});
    await p.waitForFunction(async()=>Boolean((await navigator.serviceWorker.getRegistration())?.waiting),{timeout:120000});
    assert.equal(count.get(modelPath),modelLoads);assert.equal(count.get(runtimePath),runtimeLoads);
    assert.deepEqual((await saved(p)).commands,previous.commands);await play(p,3);
    assert.deepEqual(p.errors,[]);
  });
  await check('a new version is offered in the game\'s bar in every mode with nothing moved under it, asks first, waits for the other windows to close, and is loaded with the match kept', async () => {
    const b = await launch(await profile()), p = await page(b, { strength: 'club' }), questions = [];
    let word = 'accept';
    p.on('dialog', dialog => { questions.push(dialog.message()); void dialog[word](); });
    await hand(p); await p.waitForSelector('[data-core-ready=true]'); await play(p, 2);
    // The bar at each size and in each mode: where all under it stands, what
    // sticks out, and the height of its lowest control under a finger.
    const bars = async () => {
      const seen = {};
      for (const [width, height] of [[1100, 844], [844, 390], [390, 844], [360, 844], [320, 844], [280, 844]]) {
        await p.setViewport({ width, height, hasTouch: true, isMobile: true });
        for (const mode of [2, 3, 4, 1]) {
          await p.click(`.game-modes button:nth-child(${mode})`);
          seen[`${width} in mode ${mode}`] = await p.evaluate(async () => {
            scrollTo(0, 0);
            await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
            const bar = document.querySelector('.bar'), box = el => el.getBoundingClientRect();
            const controls = [...bar.querySelectorAll('button, select')].filter(el => el.offsetWidth).map(box);
            return { under: [...bar.parentElement.children].slice(1).map(el => Math.round(box(el).top)), wide: document.documentElement.scrollWidth - innerWidth,
              out: controls.filter((at, n) => at.left < box(bar).left || at.right > box(bar).right || (n && at.left < controls[n - 1].right)).length, low: Math.min(44, ...controls.map(at => Math.round(at.height))) };
          });
        }
      }
      return seen;
    };
    const said = () => p.$eval('[data-update-said]', el => el.textContent), before = await bars();
    for (const [where, { wide, out }] of Object.entries(before)) assert.deepEqual([wide <= 1, out], [true, 0], where);
    assert.deepEqual([await said(), await p.$('[data-update]')], ['', null]);
    const old = await p.title(), match = await saved(p);
    await publishNext(html => html.replace('</title>', ', the next version</title>'));
    await p.evaluate(async () => { await (await navigator.serviceWorker.getRegistration()).update(); });
    await p.waitForSelector('[data-update]', { timeout: 60000 });
    assert.equal(await said(), 'A new version is ready.');
    assert.deepEqual(await bars(), Object.fromEntries(Object.entries(before).map(([where, seen]) => [where, { ...seen, low: 44 }])));
    await p.setViewport({ width: 390, height: 844, hasTouch: true, isMobile: true });
    await p.screenshot({ path: resolve(output, 'offline-update.png') });
    // A reload brings nothing new, nor does a press the player takes back.
    await p.reload({ waitUntil: 'domcontentloaded' }); await hand(p);
    await p.waitForSelector('[data-update]', { timeout: 60000 });
    word = 'dismiss'; await p.click('[data-update]');
    assert.deepEqual([questions, await p.$eval('[data-update]', el => el.textContent), await p.title()], [['Load the new version now? Your match is kept.'], 'Update', old]);
    // Another window would be left without its version's files: said as the
    // question was, over whatever is on the screen.
    word = 'accept';
    const other = await b.newPage();
    await other.goto(`http://127.0.0.1:${server.address().port}/mahjong/?mode=physical`, { waitUntil: 'domcontentloaded' });
    await other.waitForSelector('.physical-play');
    await p.bringToFront(); await p.click('[data-update]');
    const asked = 'Load the new version now? Your match is kept.', refusal = 'Close the other Mahjong windows first.';
    const refused = async times => {
      for (let turn = 0; turn < 600 && questions.filter(words => words === refusal).length < times; turn++) await new Promise(done => setTimeout(done, 100));
      await p.waitForFunction(() => document.querySelector('[data-update]').textContent === 'Update', { timeout: 60000 });
    };
    await refused(1);
    assert.equal(await p.evaluate(() => document.activeElement === document.querySelector('[data-update]')), true, 'the button keeps focus');
    // A second press while the first is under way asks nothing.
    await p.evaluate(() => { const button = document.querySelector('[data-update]'); button.click(); button.click(); });
    await refused(2);
    assert.deepEqual(questions, [asked, asked, refusal, asked, refusal]);
    assert.deepEqual([await p.title(), await other.title()], [old, old]);
    await other.close();
    await Promise.all([p.waitForNavigation({ waitUntil: 'domcontentloaded', timeout: 60000 }), p.click('[data-update]')]);
    await hand(p);
    assert.equal(await p.title(), `${old}, the next version`);
    const kept = await saved(p);
    assert.deepEqual([kept.seed, kept.commands], [match.seed, match.commands]);
    await p.waitForSelector('[data-core-ready=true]');
    assert.deepEqual([await said(), await p.$('[data-update]')], ['', null]);
    await play(p, 1);
    assert.deepEqual(p.errors, []);
  });
} finally {
  for(const b of [...browsers])await close(b);
  if(server.listening)await new Promise(done=>server.close(done));
  for(const dir of dirs)await rm(dir,{recursive:true,force:true});
  await cases.report('offline browser checks',resolve(output,'offline-report.json'));
}