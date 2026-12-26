/** Full-app regressions on the production build. No test hooks are shipped.
 * The fixtures are legal commands replayed by the actual rebuilt WASM engine.
 */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdir } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { atRest, browserChecks, launchChrome, openPanel, ownPress } from './browser-harness.mjs';
import { createFixtureHandler } from './static-fixture-server.mjs';
import init, { Game } from '../src/wasm/riichi.js';
import { MatchSession, SAVE_KEY, SETTINGS_KEY } from '../src/lib/session.js';
import { matchLabels, playerNames } from '../src/lib/game-log.js';
import { MANIFEST, NETWORKS } from '../src/lib/model-manifest.js';
await init({module_or_path:readFileSync(new URL('../src/wasm/riichi_bg.wasm',import.meta.url))});
const web=fileURLToPath(new URL('../',import.meta.url)), dist=resolve(web,'dist'), output=resolve(web,'test-results');
await mkdir(output,{recursive:true});
// The trained runtime can be held back, so that a review by Trained AI, the
// default adviser, stays under way while a check looks at it. No check
// downloads the network: its host is out of the browser's reach.
const networkUrl=`${MANIFEST.origin}/${MANIFEST.object}`;
const runtime=new Set(JSON.parse(readFileSync(resolve(dist,'offline-manifest.json'),'utf8')).entries
 .filter(entry=>entry.group==='ai'&&entry.url.endsWith('.wasm')).map(entry=>entry.url));
let holding=false;const held=new Set();
const server=createServer(createFixtureHandler({root:dist,headers:{'Cache-Control':'no-store'},intercept:async name=>{
 if(holding&&runtime.has(name))await new Promise(done=>held.add(done));
}}));
function release(){holding=false;for(const done of held)done();held.clear();}
let browser;
const {check,openContext,report}=browserChecks();
const make=(seed,mode='club')=>{const m=new MatchSession(Game, seed, mode, { formerClub: true });m.advance(false);return m;};
const step=(m,kind,tile)=>{m.apply({type:'choose',kind,tile:tile??null});m.advance(false);};
function finishHand(m,riichi=true){
  for(let n=0;n<200&&m.view.phase!=='over';n++){
    const c=m.choices;
    const q=c.find(c=>['ron','tsumo'].includes(c.kind))??(riichi?c.find(c=>c.kind==='riichi'):null)??c.find(c=>c.kind==='pass')
      ??(riichi?c.find(c=>c.kind==='discard'&&c.tile===m.view.seats[0].drawn):null)??c.find(c=>c.kind==='discard')??c[0];
    assert.ok(q);step(m,q.kind,q.tile);
  }
  assert.equal(m.view.phase,'over');
}
function fixture(seed,commands=[]){const m=make(seed);try{for(const [kind,tile] of commands)step(m,kind,tile);return m.snapshot();}finally{m.dispose();}}
function won(seed){const m=make(seed);try{finishHand(m);return m.snapshot();}finally{m.dispose();}}
const initial=fixture(11),riichi=fixture(31,[['riichi','8m']]);
const beforeRiichi=fixture(81,[['discard','9s'],['discard','5z']]);
const waiting=fixture(81,[['discard','9s'],['discard','5z'],['riichi','2z']]);
// Another hand, in riichi to its end: every discard after the declaration was
// the only move, nine of its twenty decisions, and Club differs with two of
// the rest, the first of them one step further from waiting.
const riichiKept=(()=>{
 const m=make(31);
 try{step(m,'discard','9s');finishHand(m);return m.snapshot();}
 finally{m.dispose();}
})();
const wins=[3,16,248].map(won);
const final=(()=>{
 const m=make(14,'beginner');let before,events,log,review;
 try{for(let n=0;n<40&&!m.over;n++){finishHand(m,false);before=m.snapshot();events=[...m.events];log=m.engine.log();review=m.engine.review();m.apply({type:'next'});m.advance(false);}assert.ok(m.over);return {before,after:m.snapshot(),events,log,review};}
 finally{m.dispose();}
})();
// The same game three moves into its third hand.
const midway=(()=>{
 const m=make(14,'beginner');
 try{
  for(let n=0;n<2;n++){finishHand(m,false);m.apply({type:'next'});m.advance(false);}
  for(let n=0;n<3;n++){const c=m.choices,q=c.find(c=>c.kind==='pass')??c.find(c=>c.kind==='discard');step(m,q.kind,q.tile);}
  assert.notEqual(m.view.phase,'over');return m.snapshot();
 }finally{m.dispose();}
})();
// What the page exports from a save: the same engine, replaying the same
// commands, asked with the names the page gives the players.
function exported(snapshot){
 const m=MatchSession.restore(Game,JSON.stringify(snapshot));
 try{return {text:m.engine.game_log(playerNames(m.view,matchLabels(m.initialOpponents,m.opponents))),deal:m.engine.log().split('\n')[0],hands:m.engine.game_log_hands()};}
 finally{m.dispose();}
}
const saved=page=>page.evaluate(key=>JSON.parse(localStorage.getItem(key)),SAVE_KEY);
/** A page restored from the snapshot. `touch` makes it a touchscreen phone's;
 * `reduced` asks for reduced motion, so nothing moves while a check measures
 * where the page is; `adviser` null leaves the review's adviser at its
 * default, Trained AI, which `trained` puts on offer; `failReview` has the
 * engine fail to build the hand's review, `failReplay` fail to replay the
 * match for the whole game's review once the page sets window.failReplay,
 * numbering each failure in its error, and `failSave` the browser fail to
 * make any file until the page sets window.failSave false; `statusLines` records
 * when each status line comes into the page and when its words arrive
 * (waited); `locks` false takes away the Web Locks API, as some private windows do, so
 * the page cannot safely keep the match; `hideMove` stores the setting that
 * has reviews keep Trained AI's move back (reviewHideMove). */
async function open(snapshot,{width=1100,height=900,confirm=false,hints=true,files=false,touch=false,reduced=false,adviser='club',trained=false,failReview=false,
 failReplay=false,failSave=false,statusLines=false,locks=true,hideMove=false}={}){
 const page=await (await openContext(browser)).newPage();page.reviewErrors=[];
 page.on('pageerror',error=>page.reviewErrors.push(error.message));await page.setViewport({width,height,isMobile:touch,hasTouch:touch});
 if(reduced)await page.emulateMediaFeatures([{name:'prefers-reduced-motion',value:'reduce'}]);
 // The frames the page has drawn are counted from its start, each once it
 // is drawn: a timer set as a frame begins runs after that frame is drawn.
 // Every status line is noted with the count when it came into the page and
 // when its words first arrived.
 if(statusLines)await page.evaluateOnNewDocument(()=>{
  let drawn=0;const count=()=>{setTimeout(()=>{drawn++;});requestAnimationFrame(count);};requestAnimationFrame(count);
  const lines=window.statusLines=new Map();
  new MutationObserver(()=>{
   for(const el of document.querySelectorAll('[role="status"]')){
    if(!lines.has(el))lines.set(el,{added:drawn,spoke:null});
    const line=lines.get(el);if(line.spoke===null&&el.textContent.trim())line.spoke=drawn;
   }
  }).observe(document,{childList:true,subtree:true,characterData:true});
 });
 if(!locks)await page.evaluateOnNewDocument(()=>Object.defineProperty(navigator,'locks',{value:undefined,configurable:true}));
 // The network answers the page's availability probe, so Trained AI is on
 // offer, but its download never ends.
 if(trained)await page.evaluateOnNewDocument(url=>{
  const realFetch=window.fetch;
  window.fetch=(input,options)=>{
   const target=input instanceof Request?input.url:String(input);
   if(target!==url)return realFetch(input,options);
   const method=String(options?.method??(input instanceof Request?input.method:'GET')).toUpperCase();
   return method==='HEAD'?Promise.resolve(new Response(null,{status:200})):new Promise(()=>{});
  };
 },networkUrl);
 // The engine fails to build the hand's review, as a broken one would: its
 // export behind Game.review throws, replaced as the page instantiates it.
 if(failReview)await page.evaluateOnNewDocument(()=>{
  const plant=result=>{
   if(!result?.instance?.exports?.game_review)return result;
   const exports={...result.instance.exports,game_review(){throw new Error('A planted review failure');}};
   return {module:result.module,instance:{exports}};
  };
  for(const name of ['instantiateStreaming','instantiate']){
   const original=WebAssembly[name].bind(WebAssembly);
   WebAssembly[name]=async(...args)=>plant(await original(...args));
  }
 });
 // The finished match cannot be replayed for the whole game's review, as
 // when its replay goes another way: once the check sets window.failReplay,
 // the engine's export behind new Game throws, so the match already on the
 // table plays on and only the replay's new game fails.
 if(failReplay)await page.evaluateOnNewDocument(()=>{
  const plant=result=>{
   const real=result?.instance?.exports?.game_new;
   if(!real)return result;
   const exports={...result.instance.exports,game_new(...args){if(window.failReplay)throw new Error(`A planted replay failure #${window.replayFailures=(window.replayFailures??0)+1}`);return real(...args);}};
   return {module:result.module,instance:{exports}};
  };
  for(const name of ['instantiateStreaming','instantiate']){
   const original=WebAssembly[name].bind(WebAssembly);
   WebAssembly[name]=async(...args)=>plant(await original(...args));
  }
 });
 // No file can be made, as when the browser refuses one: the object URL a
 // file is saved through cannot be had, until a check sets failSave false.
 if(failSave)await page.evaluateOnNewDocument(()=>{
  const real=URL.createObjectURL.bind(URL);window.failSave=true;
  URL.createObjectURL=(...args)=>{if(window.failSave)throw new Error('A planted save failure');return real(...args);};
 });
 // A saved file is kept in the page, name and text, rather than downloaded.
 if(files)await page.evaluateOnNewDocument(()=>{
  const blobs=new Map(),create=URL.createObjectURL.bind(URL);
  URL.createObjectURL=object=>{const url=create(object);blobs.set(url,object);return url;};
  window.savedFiles=[];
  HTMLAnchorElement.prototype.click=function(){
   const file={name:this.download,text:null};window.savedFiles.push(file);
   void blobs.get(this.href)?.text().then(text=>{file.text=text;});
  };
 });
 await page.evaluateOnNewDocument((key,settings,snapshot,confirm,hints,adviser,hideMove)=>{
  if(!localStorage.getItem(key))localStorage.setItem(key,JSON.stringify(snapshot));
  // Club reviews unless a check asks for the default: these checks open a
  // review without waiting on the network.
  const preferences={version:2,difficulty:snapshot.difficulty,hints,confirmDiscards:confirm,shortcuts:true};
  if(adviser)preferences.reviewAdviser=adviser;
  if(hideMove)preferences.reviewHideMove=true;
  localStorage.setItem(settings,JSON.stringify(preferences));
 },SAVE_KEY,SETTINGS_KEY,snapshot,confirm,hints,adviser,hideMove);
 await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/`,{waitUntil:'networkidle0'});
 await page.waitForSelector('.hand');return page;
}
const noErrors=page=>assert.deepEqual(page.reviewErrors,[]);
/** How many times the page was drawn with the status line now saying `words`
 * in it, empty, before its words arrived, in a page opened with
 * `statusLines`: none when it came into the page with them, or got them
 * before the page was next drawn. */
const waited=(page,words)=>page.evaluate(source=>{
 const pattern=new RegExp(source);
 for(const [el,line] of window.statusLines)if(el.isConnected&&pattern.test(el.textContent.trim()))return line.spoke-line.added;
 return null;
},words.source);
const shot=(page,name)=>page.screenshot({path:resolve(output,name+'.png'),fullPage:true});
async function saveFrom(page,selector){
 const before=await page.evaluate(()=>window.savedFiles.length);
 await page.click(selector);
 await page.waitForFunction(n=>window.savedFiles.length>n&&window.savedFiles.at(-1).text!==null,{},before);
 return page.evaluate(()=>window.savedFiles.at(-1));
}
const lines=text=>text.trimEnd().split('\n').map(line=>JSON.parse(line));
try{
 await new Promise(done=>server.listen(0,'127.0.0.1',done));
 browser=await launchChrome({args:[`--host-resolver-rules=MAP ${new URL(networkUrl).hostname} ~NOTFOUND`]});
 await check('two consecutive keyboard turns retain usable hand focus',async()=>{
  const p=await open(initial);await p.focus('.hand');
  for(let n=1;n<=2;n++){
   await p.keyboard.press('ArrowLeft');const tile=await p.$eval('.hand .selected',el=>el.dataset.tile);
   assert.equal(await p.evaluate(()=>document.activeElement.dataset.tile),tile);await p.keyboard.press('Enter');
   await p.waitForFunction((key,n)=>JSON.parse(localStorage.getItem(key)).commands.length===n,{},SAVE_KEY,n);
   await p.waitForFunction(()=>document.activeElement===document.querySelector('.hand')&&document.querySelector('.hand button:not(:disabled)'));
   assert.equal((await saved(p)).commands.at(-1).tile,tile);
  }noErrors(p);
 });
 await check('riichi arrows never mark disabled concealed tiles',async()=>{
  const p=await open(riichi);assert.equal(await p.$$eval('.hand button:not(:disabled)',els=>els.length),1);
  await p.focus('.hand');for(const key of ['ArrowLeft','ArrowLeft','ArrowRight','ArrowLeft']){
   await p.keyboard.press(key);assert.equal(await p.$eval('.hand .selected',el=>el.dataset.tile),'2z');
   assert.equal(await p.evaluate(()=>document.activeElement.dataset.tile),'2z');
  }
  await p.keyboard.press('Enter');await p.waitForFunction(key=>JSON.parse(localStorage.getItem(key)).commands.length===2,{},SAVE_KEY);
  assert.equal((await saved(p)).commands.at(-1).tile,'2z');noErrors(p);
 });
 await check('returning hand focus respects a deliberately focused option control',async()=>{
  const p=await open(initial);await p.click('.options summary');await p.focus('.hand');await p.keyboard.press('ArrowLeft');
  await p.evaluate(()=>{
   document.activeElement.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true,cancelable:true}));
   document.querySelector('.option-fields input').focus();
  });
  await p.waitForFunction(key=>JSON.parse(localStorage.getItem(key)).commands.length===1,{},SAVE_KEY);
  await p.waitForFunction(()=>Boolean(document.querySelector('.hand button:not(:disabled)')));
  assert.ok(await p.evaluate(()=>document.activeElement===document.querySelector('.option-fields input')));
  await p.keyboard.press('Space');assert.equal((await saved(p)).commands.length,1);noErrors(p);
 });
 await check('riichi wait panel excludes the unrelated drawn North',async()=>{
  const p=await open(waiting,{width:390,height:844});
  assert.deepEqual(await p.$$eval('.hint .wait .tile',els=>els.map(el=>el.getAttribute('aria-label'))),['green dragon']);
  await shot(p,'riichi-correct-wait');noErrors(p);
 });
 await check('selecting a discard previews that hand without applying the move',async()=>{
  const p=await open(beforeRiichi,{confirm:true});await p.click('.hand button[data-tile="2z"]');
  assert.match(await p.$eval('.hint',el=>el.textContent),/(Tap|Press) again to discard south wind and wait on/);
  assert.deepEqual(await p.$$eval('.hint .wait .tile',els=>els.map(el=>el.getAttribute('aria-label'))),['green dragon']);
  assert.equal((await saved(p)).commands.length,2);noErrors(p);
 });
 await check('ura indicators are not exposed during an unfinished riichi hand',async()=>{
  const p=await open(waiting);assert.equal(await p.$('.ura-indicators'),null);assert.equal(await p.$('.indicator-row.ura'),null);noErrors(p);
 });
 for(let index=0;index<wins.length;index++)await check(`winning result shows correct per-player ura indicators (seed ${[3,16,248][index]})`,async()=>{
  const snapshot=wins[index],view=JSON.parse(snapshot.state)[0];const p=await open(snapshot,{hints:false,width:390,height:844});
  assert.equal(await p.$$('.win').then(els=>els.length),view.outcome.wins.length);
  for(let i=0;i<view.outcome.wins.length;i++){
   const win=view.outcome.wins[i];const actual=await p.$$eval('.win',(els,i)=>({
    ura:[...els[i].querySelectorAll('.indicator-row.ura img')].map(img=>img.getAttribute('src')),
    count:els[i].querySelector('.ura-count b')?.textContent??null,
    ordinary:els[i].querySelector('.dora-count b')?.textContent??null,
   }),i);
   assert.equal(actual.ura.length,win.ura_indicators.length);
   if(win.ura_indicators.length){assert.equal(actual.count,String(win.ura_dora));assert.equal(actual.ordinary,String(win.dora-win.ura_dora));}
   else assert.equal(actual.count,null);
  }
  const shown=view.outcome.wins.find(win=>win.ura_indicators.length)?.ura_indicators??[];
  assert.equal(await p.$$eval('.ura-indicators .tile',els=>els.length),shown.length);
  assert.ok(await p.evaluate(()=>[...document.querySelectorAll('.indicator-row img,.ura-indicators img')].every(img=>img.complete&&img.naturalWidth>0)));
  await shot(p,`ura-dora-result-${[3,16,248][index]}`);noErrors(p);
 });
 await check('a yaku explains itself and lifts the tiles that make it',async()=>{
  // Prefer a hand whose yaku has a shape, so the lifting is exercised and
  // not only the sentence.
  const SHAPED=['All Simples','Pinfu','Pure Double Sequence','Half Flush','Full Flush','All Triplets',
   'Mixed Triple Sequence','Pure Straight','Dragon Triplet','Seven Pairs','Half Outside Hand',
   'Seat Wind Triplet','Round Wind Triplet','Full Outside Hand','Triple Triplet'];
  const shapedFirst=[...wins].sort((a,b)=>{
   const has=snapshot=>JSON.parse(snapshot.state)[0].outcome.wins
    .some(win=>win.yaku.some(yaku=>SHAPED.includes(yaku.name)))?0:1;
   return has(a)-has(b);
  });
  const snapshot=shapedFirst[0],view=JSON.parse(snapshot.state)[0];
  const p=await open(snapshot,{hints:false,width:1100,height:900});
  const names=await p.$$eval('.win .yaku-name span:first-child',els=>els.map(el=>el.textContent.trim()));
  assert.deepEqual(names,view.outcome.wins[0].yaku.map(yaku=>yaku.name),'every yaku is a control');
  // One of 24 pixels at the least, as a control under a mouse must be: a line of its text alone is 23.
  const heights=await p.$$eval('.win .yaku-name',els=>els.map(el=>el.getBoundingClientRect().height));
  assert.ok(heights.length>0&&heights.every(height=>height>=24),`a yaku's name is 24 pixels high or more: ${heights.join(' ')}`);
  assert.equal(await p.$('.yaku-note'),null,'nothing is explained until it is asked about');
  // Dora's counts stand level with the yaku beside them, which are higher as controls.
  const uneven=await p.$$eval('.win .yaku li',els=>{
   const rows=new Map();
   for(const el of els){const row=Math.round(el.getBoundingClientRect().top);rows.set(row,[...rows.get(row)??[],el.querySelector('span').getBoundingClientRect().top]);}
   return [...rows.values()].map(tops=>Math.max(...tops)-Math.min(...tops));
  });
  assert.ok(uneven.every(off=>off<1),`every row of yaku is level: ${uneven}`);
  // Hovering the name explains it; a yaku with a shape lifts its own tiles.
  const shaped=await p.evaluate(list=>{
   const rows=[...document.querySelectorAll('.win .yaku-name')];
   return rows.findIndex(row=>list.includes(row.querySelector('span').textContent.trim()));
  },SHAPED);
  const index=shaped>=0?shaped:0;
  await p.$$eval('.win .yaku-name',(els,i)=>els[i].dispatchEvent(new MouseEvent('mouseenter')),index);
  await p.waitForSelector('.yaku-note');
  const note=await p.$eval('.yaku-note',el=>el.textContent.trim());
  assert.ok(note.length>20,'the explanation is a sentence');
  const lit=await p.$$eval('.win .tile.in-shape',els=>els.length);
  if(shaped>=0){
   assert.ok(lit>0,`${names[index]} lights the tiles that make it`);
   // And names them, out of sight, for a player who does not see them lit.
   const [said,tiles,all]=await p.evaluate(()=>[document.querySelector('.yaku-note .lit .visually-hidden').textContent,
    [...document.querySelectorAll('.win .tile.in-shape')].map(el=>el.getAttribute('aria-label').split(',')[0]),document.querySelectorAll('.win .tiles .tile').length]);
   if(tiles.length===all)assert.equal(said,': the whole hand');else for(const tile of tiles.filter(tile=>tile!=='face-down tile'))assert.ok(said.includes(tile),`${tile} is named: ${said}`);
  }
  await shot(p,'yaku-explained');
  // Leaving puts the hand back as it was.
  await p.$$eval('.win .yaku-name',(els,i)=>els[i].dispatchEvent(new MouseEvent('mouseleave')),index);
  await p.waitForFunction(()=>!document.querySelector('.yaku-note'));
  assert.equal(await p.$$eval('.win .tile.in-shape',els=>els.length),0);
  // The winning tile's own ring stays where the tile was: lifted among a yaku's tiles, it has theirs instead.
  const rings=lit=>p.waitForFunction(lit=>{
   const ring=document.querySelector('.win .winning');
   return Boolean(ring.querySelector('.in-shape'))===lit&&(getComputedStyle(ring).boxShadow==='none')===lit;
  },{timeout:5000},lit);
  await rings(false);
  let lifted=0;
  for(let at=0;at<names.length;at++){
   await p.$$eval('.win .yaku-name',(els,i)=>els[i].dispatchEvent(new MouseEvent('mouseenter')),at);await p.waitForSelector('.yaku-note');
   const own=await p.$eval('.win .winning',el=>Boolean(el.querySelector('.in-shape')));
   await rings(own).catch(()=>assert.fail(`${names[at]}: the winning tile ${own?'left':'lost'} its ring`));lifted+=own;
   await p.$$eval('.win .yaku-name',(els,i)=>els[i].dispatchEvent(new MouseEvent('mouseleave')),at);await p.waitForFunction(()=>!document.querySelector('.yaku-note'));
  }
  assert.ok(lifted>0,`a yaku of these holds the winning tile: ${names}`);
  await rings(false);
  noErrors(p);
 });
 await check('final standings retain event history, an open review and export controls',async()=>{
  const p=await open(final.before);await p.click('.screen .quiet');await p.waitForSelector('.review');
  await p.click('.screen .primary');await p.waitForSelector('.standings');
  assert.ok(await p.$('.review'));assert.equal(await p.$$eval('.log p',els=>els.length),final.events.length);
  assert.ok(await p.$$eval('.screen button',els=>els.some(el=>el.textContent.trim()==='Save final hand')));
  await p.reload({waitUntil:'networkidle0'});await p.waitForSelector('.standings');
  const review=await p.$('.screen .quiet');assert.equal(await review.evaluate(el=>el.textContent),'Review final hand');
  await review.click();await p.waitForSelector('.review');assert.equal(await p.$$eval('.log p',els=>els.length),final.events.length);
  await shot(p,'final-standings-with-review');noErrors(p);
 });
 // The result's buttons, and the headings they hand focus to as they go. A
 // press by keyboard and one by a mouse or a finger both move focus. To the
 // hand's review, the keyboard's moves the page to show where focus went; a
 // mouse's or a finger's does so only where the result is not a sheet, since
 // on a phone the sheet steps aside to show what the press asked for. To the
 // standings, every press does.
 const SIZES=[[1100,900],[390,844],[320,568],[844,390],[568,320]];
 const resultButton=(p,text)=>p.evaluateHandle(text=>[...document.querySelectorAll('.screen .buttons button')].find(el=>el.textContent.trim()===text),text);
 const focusOn=p=>p.evaluate(()=>{const a=document.activeElement;return a?.matches('.review h2')?'the review':a?.matches('.standings h2')?'the standings'
  :a?.matches('.screen')?'the result':a?.matches('.result-chip')?'the chip':!a||a===document.body?'the page':a.outerHTML.slice(0,80);});
 const ringed=p=>p.evaluate(()=>document.activeElement?.matches(':focus-visible')??false);
 const sheetShown=p=>p.$eval('.screen',el=>getComputedStyle(el).display!=='none');
 const settle=p=>p.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
 // The result with focus, as it has it when it appears. A finished match
 // opens on its standings instead, at every size: the places and Play again
 // on the screen, focus on their heading, and on a phone the result's sheet
 // stepped aside for them. There the sheet's chip brings the result up, with
 // focus, for a check that presses the result's own buttons or goes beneath
 // the sheet. Answers whether the page opened on the standings.
 async function resultUp(p,where=''){
  await p.waitForFunction(()=>document.activeElement?.matches('.screen, .standings h2'));
  if(!await p.evaluate(()=>document.activeElement.matches('.standings h2')))return false;
  await settle(p);
  await placesInView(p,`a finished match opens on its standings ${where}`);
  if(await p.$eval('.screen',el=>getComputedStyle(el).position!=='fixed'))return true;
  assert.equal(await sheetShown(p),false,`and with the sheet stepped aside ${where}`);
  await p.click('.result-chip');
  await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
  return true;
 }
 // The final standings on the screen, uncovered: where the player finished,
 // every place, and Play again.
 async function placesInView(p,where){
  for(const part of ['h2','tbody tr:first-child td:last-child','tbody tr:last-child td:last-child','.buttons .primary'])
   assert.ok(await uncovered(await p.$(`.standings ${part}`)),`${where}: ${part} is in view`);
 }
 // In view, and not under the result's chip or the game's bar.
 const uncovered=handle=>handle.evaluate(el=>{const box=el.getBoundingClientRect(),hit=document.elementFromPoint(box.left+box.width/2,box.top+box.height/2);
  return box.top>=0&&box.bottom<=innerHeight&&Boolean(hit)&&(hit===el||el.contains(hit));});
 // The ring that a keyboard's focus shows, drawn just outside the element,
 // and in view with it.
 const ringInView=handle=>handle.evaluate(el=>{const style=getComputedStyle(el),reach=parseFloat(style.outlineOffset)+parseFloat(style.outlineWidth),box=el.getBoundingClientRect();
  return el.matches(':focus-visible')&&style.outlineStyle!=='none'&&box.top-reach>=0&&box.bottom+reach<=innerHeight;});
 // The button where the player sees it, scrolled to first if need be.
 async function inReach(button){
  if(!await uncovered(button))await button.evaluate(el=>el.scrollIntoView({block:'center'}));
  assert.ok(await uncovered(button),'the button is in view to be pressed');
  return button;
 }
 // The result's own status line, after its buttons, which says why a press
 // on one could not be done.
 const resultLine=p=>p.$('.screen .buttons [role="status"]');
 // A mouse's click or a finger's tap on the button's middle, which scrolls
 // nothing first.
 async function pointerPress(p,button,touch){
  const box=await button.boundingBox(),x=box.x+box.width/2,y=box.y+box.height/2;
  if(touch)await p.touchscreen.tap(x,y);else await p.mouse.click(x,y);
 }
 // The result's review button goes as it opens the hand's review, and on a
 // phone, where the result is a sheet, the sheet steps aside with it. Pressed
 // by keyboard, focus must go on to the review's heading, which a screen
 // reader names, and the heading must be brought into view with its focus
 // ring, clear of the result's chip and the game's bar, with no chip's height
 // kept free below it where no chip sits. Focus must not drop to the page,
 // and the control before the review must lead back to the result: the
 // sheet's chip, which hands focus back to the result, or else the result's
 // own buttons.
 for(const [label,snapshot,pressed,sizes] of [['a hand',wins[0],'View table / my hand',SIZES],
  ['the last hand',final.before,'View table / my hand',[[1100,900],[390,844]]],['the final hand',final.after,'Review final hand',SIZES]])
  await check(`${pressed}, pressed by keyboard on ${label}'s result, hands focus to the review and back, at desktop and phone sizes`,async()=>{
  for(const [width,height] of sizes){
   const p=await open(snapshot,{width,height,reduced:true}),where=`at ${width}x${height}`;
   // The result takes focus as it appears, so the button is pressed after.
   // The finished match's sheet is brought up first, by its chip.
   const opened=await resultUp(p,where);
   const sheet=await p.$eval('.screen',el=>getComputedStyle(el).position==='fixed');
   assert.equal(opened,snapshot===final.after,`only a finished match opens on its standings ${where}`);
   assert.equal(sheet,width<=760,`the result is a sheet up to 760 pixels wide, and only there, ${where}`);
   const button=await resultButton(p,pressed);
   assert.ok(await button.evaluate(el=>el instanceof HTMLButtonElement),`the result offers ${pressed} ${where}`);
   const from=await p.evaluate(()=>scrollY);
   await button.focus();await p.keyboard.press('Enter');await p.waitForSelector('.review');
   if(sheet)assert.equal(await sheetShown(p),false,`the sheet steps aside ${where}`);
   await p.waitForFunction(()=>document.activeElement?.matches('.review h2'),{timeout:5000}).catch(()=>{});
   assert.equal(await focusOn(p),'the review',`focus goes on to the review ${where}`);
   // What a screen reader says of it: the hand's review, by its heading.
   const heading=await p.$('.review h2'),node=await p.accessibility.snapshot({root:heading,interestingOnly:false});
   assert.deepEqual([node?.role,node?.name,node?.level],['heading','Your hand, looked at again',2]);
   assert.equal(await heading.evaluate(el=>el.closest('section').getAttribute('aria-label')),'your decisions this hand');
   await settle(p);
   // What docs/UI.md gives for each button and size.
   console.log(`  ${pressed} on ${label}'s result at ${width}x${height} by keyboard: the page moved ${await p.evaluate(from=>scrollY-from,from)} pixels`);
   assert.ok(await uncovered(heading),`the review's heading is in view and uncovered ${where}`);
   assert.ok(await ringInView(heading),`the heading's focus ring is drawn, and in view ${where}`);
   // It lands clear of the chip where one sits; where none does, no chip's
   // height is kept free below it, only its ring's width and a little.
   const landed=await heading.evaluate(el=>{const chip=document.querySelector('.result-chip');
    return {innerHeight,bottom:el.getBoundingClientRect().bottom,margin:parseFloat(getComputedStyle(el).scrollMarginBottom),
     chip:chip&&getComputedStyle(chip).display!=='none'?chip.getBoundingClientRect().top:null};});
   if(landed.chip!==null)assert.ok(landed.bottom<=landed.chip,`the heading lands above the chip ${where}: ${JSON.stringify(landed)}`);
   else assert.ok(landed.margin<=12,`no chip's height is kept below the heading where no chip sits, ${where}: ${JSON.stringify(landed)}`);
   await shot(p,`result-review-focus-${label.replaceAll(' ','-')}-${width}x${height}`);
   // The way back to the result is the control before the review.
   await p.keyboard.down('Shift');await p.keyboard.press('Tab');await p.keyboard.up('Shift');
   if(!sheet)assert.ok(await p.evaluate(()=>document.activeElement?.matches('.screen button')),`Shift+Tab goes back to the result's buttons ${where}`);
   else{
    assert.equal(await focusOn(p),'the chip',`Shift+Tab reaches the result's chip ${where}`);
    await p.keyboard.press('Enter');
    await p.waitForFunction(()=>getComputedStyle(document.querySelector('.screen')).display!=='none',{timeout:5000});
    await p.waitForFunction(()=>document.activeElement?.matches('.screen'),{timeout:5000}).catch(()=>{});
    assert.equal(await focusOn(p),'the result',`the chip hands focus back to the result ${where}`);
   }
   noErrors(p);
  }
 });
 // Pressed by a mouse or a finger, the review's heading takes focus as well,
 // with no ring drawn. Where the result is a sheet, on a phone, the page
 // stays where it was: the player asked to see the table and their hand,
 // which the sheet uncovered as it stepped aside. Where it is not, at desktop
 // and held sideways on a wide phone, nothing was covered, and the review
 // opens below the result, often below the screen, so its heading is brought
 // into view, clear of the game's bar where that stays at the top of the
 // screen. (At 844x390 the browser's own scroll anchoring moves the page as
 // the review opens, and leaves the heading under the bar.)
 for(const [label,snapshot,pressed,sizes] of [
  ['a hand',wins[0],'View table / my hand',[[1100,900,false],[1280,600,false],[844,390,true],[390,844,true],[375,667,true],[360,640,true],[320,568,true],[568,320,true]]],
  ['the final hand',final.after,'Review final hand',[[1100,900,false],[1366,768,false],[844,390,true],[390,844,true],[320,568,true]]]])
  await check(`${pressed}, pressed by mouse or touch on ${label}'s result, hands focus to the review, brought into view only where the result is not a sheet`,async()=>{
  for(const [width,height,touch] of sizes){
   const p=await open(snapshot,{width,height,touch,reduced:true}),where=`at ${width}x${height} by ${touch?'touch':'mouse'}`;
   await resultUp(p,where);
   const sheet=await p.$eval('.screen',el=>getComputedStyle(el).position==='fixed');
   const button=await inReach(await resultButton(p,pressed)),before=await p.evaluate(()=>scrollY);
   await pointerPress(p,button,touch);await p.waitForSelector('.review');
   await p.waitForFunction(()=>document.activeElement?.matches('.review h2'),{timeout:5000}).catch(()=>{});
   assert.equal(await focusOn(p),'the review',`focus goes on to the review ${where}`);
   assert.equal(await ringed(p),false,`no focus ring is drawn for a pointer ${where}`);
   await settle(p);
   if(sheet){
    assert.equal(await p.evaluate(()=>scrollY),before,`the page stays where it was ${where}`);
    assert.equal(await sheetShown(p),false,`the sheet steps aside ${where}`);
   }else assert.ok(await uncovered(await p.$('.review h2')),`the review's heading is brought into view, uncovered, ${where}`);
   noErrors(p);
  }
 });
 // Most players review with the default adviser, Trained AI, whose review is
 // still under way as the review opens: the heading must take focus and be
 // named all the same, and the line that says Trained AI is reviewing says
 // only that, in a region not marked busy, which a screen reader may keep
 // quiet until it is done; how far the review has got is beside the line.
 await check('View table / my hand, pressed by keyboard while Trained AI reviews, hands focus to the review under way',async()=>{
  for(const [width,height] of [[1100,900],[390,844],[320,568]]){
   const p=await open(wins[0],{width,height,reduced:true,adviser:null,trained:true}),where=`at ${width}x${height}`;
   try{
    // Trained AI is on offer before the review opens, as on a real visit.
    await p.waitForSelector('.opponents option[value="neural"]');
    await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
    holding=true;
    const button=await resultButton(p,'View table / my hand');await button.focus();await p.keyboard.press('Enter');
    await p.waitForSelector('.review[data-reviewing]');
    assert.equal(await p.$eval('.review select',el=>el.value),'strong',`Trained AI reviews ${where}`);
    await p.waitForFunction(()=>document.activeElement?.matches('.review h2'),{timeout:5000}).catch(()=>{});
    assert.equal(await focusOn(p),'the review',`focus goes on to the review under way ${where}`);
    const heading=await p.$('.review h2'),node=await p.accessibility.snapshot({root:heading,interestingOnly:false});
    assert.deepEqual([node?.role,node?.name,node?.level,node?.focused],['heading','Your hand, looked at again',2,true]);
    await p.waitForFunction(()=>[...document.querySelectorAll('.review [role="status"]')].some(el=>/^Trained AI is reviewing your decisions/.test(el.textContent.trim())),
     {timeout:5000});
    await settle(p);
    assert.ok(await uncovered(heading),`the review's heading is in view and uncovered ${where}`);
    assert.ok(await ringInView(heading),`the heading's focus ring is drawn, and in view ${where}`);
    assert.deepEqual(await p.$eval('.review',el=>[el.hasAttribute('data-reviewing'),el.getAttribute('aria-busy')]),[true,null],
     `the review is still under way, and not marked busy ${where}`);
    assert.deepEqual(await p.$eval('.review',el=>[el.querySelector('[data-review-progress]').textContent.trim(),
     /^0 of \d+/.test(el.querySelector('[data-review-count]')?.textContent.trim()??''),Boolean(el.querySelector('[role="status"] [data-review-count]'))]),
     ['Trained AI is reviewing your decisions…',true,false],`the status line says only that Trained AI is reviewing, the count beside it ${where}`);
    noErrors(p);
   }finally{release();}
  }
 });
 // Next hand on the last hand brings the standings in place of another
 // deal, and its button goes for the Final hand caption. Pressed by
 // keyboard, focus must go on to the standings' heading, which says where
 // the player finished, brought into view and uncovered: on a phone the
 // result, a sheet over the standings, steps aside for them, and its chip,
 // after the standings' buttons, brings it back with focus.
 await check('Next hand on the last hand, pressed by keyboard, hands focus to the standings, at desktop and phone sizes',async()=>{
  for(const [width,height] of SIZES){
   const p=await open(final.before,{width,height,reduced:true}),where=`at ${width}x${height}`,sheet=width<=760;
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   const button=await resultButton(p,'Next hand');await button.focus();await p.keyboard.press('Enter');
   await p.waitForSelector('.standings');
   await p.waitForFunction(()=>document.activeElement?.matches('.standings h2'),{timeout:5000}).catch(()=>{});
   assert.equal(await focusOn(p),'the standings',`focus goes on to the standings ${where}`);
   const heading=await p.$('.standings h2'),node=await p.accessibility.snapshot({root:heading,interestingOnly:false});
   assert.deepEqual([node?.role,node?.level],['heading',2]);assert.match(node?.name??'',/^You finished /);
   assert.equal(await heading.evaluate(el=>el.closest('section').getAttribute('aria-label')),'final standings');
   if(sheet)assert.equal(await sheetShown(p),false,`the sheet steps aside for the standings ${where}`);
   await settle(p);await placesInView(p,where);
   assert.ok(await ringInView(heading),`the heading's focus ring is drawn, and in view ${where}`);
   await shot(p,`standings-focus-${width}x${height}`);
   if(sheet){
    for(let presses=0;presses<6&&await focusOn(p)!=='the chip';presses++)await p.keyboard.press('Tab');
    assert.equal(await focusOn(p),'the chip',`Tab reaches the result's chip after the standings' buttons ${where}`);
    await p.keyboard.press('Enter');
    await p.waitForFunction(()=>document.activeElement?.matches('.screen'),{timeout:5000}).catch(()=>{});
    assert.equal(await focusOn(p),'the result',`the chip hands focus back to the result ${where}`);
   }
   noErrors(p);
  }
 });
 // Pressed by a mouse or a finger, the standings' heading takes focus as
 // well, with no ring drawn, and the page goes to it. Where the result is not
 // a sheet the standings come in just above it, and above the screen for a
 // player who had scrolled down to its buttons: left there, nothing on the
 // screen said that the game was over. On a phone the result is a sheet over
 // them, which steps aside as for a keyboard's press, leaving its chip, and
 // the heading goes below the game's bar, as near the top of the screen as
 // the page scrolls. Either way the places and Play again are on the screen
 // under it.
 await check('Next hand on the last hand, pressed by mouse or touch, hands focus to the standings and brings the places and Play again into view',async()=>{
  for(const [width,height,touch,foot] of [[1100,900,false,false],[1100,900,false,true],[1280,600,false,true],[1366,768,false,true],
   [844,390,true,false],[844,390,true,true],[844,390,false,true],[390,844,true,false],[667,375,true,false],[320,568,true,false],[568,320,true,false]]){
   const p=await open(final.before,{width,height,touch,reduced:true}),where=`at ${width}x${height} by ${touch?'touch':'mouse'}${foot?' from the foot of the page':''}`;
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   const sheet=await p.$eval('.screen',el=>getComputedStyle(el).position==='fixed');
   if(foot){await p.evaluate(()=>scrollTo(0,document.documentElement.scrollHeight));await settle(p);}
   const button=await inReach(await resultButton(p,'Next hand')),before=await p.evaluate(()=>scrollY);
   await pointerPress(p,button,touch);await p.waitForSelector('.standings');
   await p.waitForFunction(()=>document.activeElement?.matches('.standings h2'),{timeout:5000}).catch(()=>{});
   assert.equal(await focusOn(p),'the standings',`focus goes on to the standings ${where}`);
   assert.equal(await ringed(p),false,`no focus ring is drawn for a pointer ${where}`);
   await settle(p);
   console.log(`  Next hand ${where}: the page moved ${await p.evaluate(before=>scrollY-before,before)} pixels`);
   await placesInView(p,where);
   if(sheet){
    assert.equal(await sheetShown(p),false,`the sheet steps aside for the standings ${where}`);
    assert.match(await p.$eval('.result-chip',el=>el.textContent),/^Show result/,`the chip is left to bring the result back ${where}`);
   }
   await shot(p,`standings-press-${width}x${height}${foot?'-foot':''}`);
   noErrors(p);
  }
 });
 // The last hand's result is drawn as a sheet or in the page by the screen's
 // width, and a phone or a small tablet changes that as it turns, a finished
 // match loaded or the game just ended: either way round the places and Play
 // again come back onto the screen, and not under the sheet or far from it,
 // and a button of theirs that has focus keeps it. Not from the last hand's
 // notes while the player reads them; open since before the game ended, they
 // are not what the screen showed. A small phone's is a sheet both ways, and
 // the page under it is laid out anew. A hand's result that was up as a sheet
 // is brought onto the screen too, where it is a part of the page below the
 // table.
 await check('a screen that turns keeps showing where the game ended, or the hand',async()=>{
  const turned=async(p,[width,height])=>{
   await p.setViewport({width,height,isMobile:true,hasTouch:true,isLandscape:width>height});
   await p.waitForFunction(width=>innerWidth===width,{},width);await atRest(p);
  };
  for(const [upright,sideways] of [[[390,844],[844,390]],[[744,1059],[1133,670]],[[375,667],[667,375]]])for(const [from,to] of [[upright,sideways],[sideways,upright]]){
   const where=`from ${from.join('x')} to ${to.join('x')}`;
   for(const snapshot of [final.before,final.after]){
    const p=await open(snapshot,{width:from[0],height:from[1],touch:true,reduced:true});
    await p.waitForFunction(()=>document.activeElement?.matches('.screen, .standings h2'));
    if(snapshot===final.before){await pointerPress(p,await inReach(await resultButton(p,'Next hand')),true);await p.waitForFunction(()=>document.activeElement?.matches('.standings h2'));}
    await turned(p,to);await placesInView(p,`the game ${snapshot===final.before?'just ended':'loaded'}, turned ${where}`);
    if(snapshot===final.after){
     await p.focus('.standings [data-save-game]');await turned(p,from);await placesInView(p,`with focus on their button, turned back ${where}`);
     assert.equal(await p.evaluate(()=>document.activeElement.matches('.standings [data-save-game]')),true,`which keeps it, turned back ${where}`);
    }
    noErrors(p);
   }
   if(from===upright){
    const p=await open(final.before,{width:from[0],height:from[1],touch:true,reduced:true});await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
    await pointerPress(p,await inReach(await resultButton(p,'View table / my hand')),true);await p.waitForSelector('.review');
    await p.tap('.result-chip');await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
    await pointerPress(p,await inReach(await resultButton(p,'Next hand')),true);await p.waitForFunction(()=>document.activeElement?.matches('.standings h2'));
    await turned(p,to);await placesInView(p,`the hand's notes open since before the end, turned ${where}`);noErrors(p);
   }
   const notes=await open(final.after,{width:from[0],height:from[1],touch:true,reduced:true});await resultUp(notes,where);
   await pointerPress(notes,await inReach(await resultButton(notes,'Review final hand')),true);await notes.waitForSelector('.review');
   await turned(notes,to);assert.equal(await focusOn(notes),'the review',`the notes keep focus, turned ${where}`);
   // A tap in them leaves focus nowhere in Safari: the reader is still there.
   await notes.evaluate(()=>document.activeElement.blur());await turned(notes,from);
   assert.equal(await focusOn(notes),'the page',`and are not left for the places without it, turned back ${where}`);noErrors(notes);
  }
  const hand=await open(wins[0],{width:390,height:844,touch:true,reduced:true});await hand.waitForFunction(()=>document.activeElement?.matches('.screen'));
  await turned(hand,[844,390]);
  assert.ok(await uncovered(await hand.$('.screen h2')),'the result is on the screen of a phone turned on its side');noErrors(hand);
  // Put aside, it stays aside, and the table where the player had it.
  const aside=await open(wins[0],{width:390,height:844,touch:true,reduced:true});await aside.waitForFunction(()=>document.activeElement?.matches('.screen'));
  await pointerPress(aside,await inReach(await resultButton(aside,'View table / my hand')),true);await aside.waitForSelector('.review');
  await aside.evaluate(()=>scrollTo(0,0));await turned(aside,[844,390]);
  assert.equal(await aside.evaluate(()=>scrollY),0,'a result put aside does not call the page to it');noErrors(aside);
 });
 // Held sideways from 640 pixels wide, the result and the notes are a column
 // beside the table. Stuck to the screen, that column lay over the hand's
 // history at the foot of the page, and moved as the page went to a heading
 // in it, which then stopped short: the notes' under the result's chip, and
 // the standings' too low for all their buttons.
 await check('on a phone held sideways a finished hand\'s result and notes leave its history free, and the page lands on their headings',async()=>{
  for(const [width,height] of [[844,390],[667,375]]){
   const p=await open(wins[0],{width,height,touch:true,reduced:true}),where=`at ${width}x${height}`;
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   // At its foot only once the room kept for the chip is there, a frame or
   // two after the chip.
   await pointerPress(p,await inReach(await resultButton(p,'View table / my hand')),true);await p.waitForSelector('.review');await atRest(p);
   await p.evaluate(()=>scrollTo(0,document.documentElement.scrollHeight));await settle(p);
   const [under,x,y]=await p.evaluate(()=>{const area=document.querySelector('.play-area').getBoundingClientRect(),line=document.querySelector('.history summary').getBoundingClientRect();
    return [area.bottom-line.top,line.left+line.width*.7,line.top+line.height/2];});
   assert.ok(under<=0,`the history lies below the notes ${where}: ${under}`);
   await p.touchscreen.tap(x,y);
   assert.ok(await p.waitForSelector('.history[open]',{timeout:3000}).then(()=>true,()=>false),`a tap on the right of its line opens it ${where}`);
   noErrors(p);
  }
  const notes=await open(wins[0],{width:683,height:325,reduced:true});await notes.waitForFunction(()=>document.activeElement?.matches('.screen'));
  await (await resultButton(notes,'View table / my hand')).focus();await notes.keyboard.press('Enter');await notes.waitForFunction(()=>document.activeElement?.matches('.review h2'));await atRest(notes);
  const [heading,chip]=await notes.evaluate(()=>[document.querySelector('.review h2').getBoundingClientRect().bottom,document.querySelector('.result-chip').getBoundingClientRect().top]);
  assert.ok(heading<=chip,`the notes' heading ends ${heading-chip} pixels under the chip`);noErrors(notes);
  const ended=await open(final.before,{width:667,height:375,touch:true,reduced:true});await ended.waitForFunction(()=>document.activeElement?.matches('.screen'));
  await pointerPress(ended,await inReach(await resultButton(ended,'Next hand')),true);await ended.waitForFunction(()=>document.activeElement?.matches('.standings h2'));await atRest(ended);
  const top=await ended.$eval('.standings h2',el=>Math.round(el.getBoundingClientRect().top));
  assert.ok(top>56&&top<=80,`the standings' heading lands right under the bar: ${top}`);noErrors(ended);
 });
 // A finished match, and Play left for Agent watch and come back to: Play is
 // drawn anew over it, with no restore. Focus must go to the standings'
 // heading, in view with the places and Play again, and not to the last
 // hand's result, nor on a phone drop to the page from the hidden sheet.
 await check('a finished match that Play comes back to from Agent watch hands focus to its standings, in view',async()=>{
  for(const [width,height] of [[390,844],[568,320],[1366,650]]){
   const touch=width<900,p=await open(final.before,{width,height,touch,reduced:true}),where=`at ${width}x${height}`;
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   await pointerPress(p,await inReach(await resultButton(p,'Next hand')),touch);
   await p.waitForFunction(()=>document.activeElement?.matches('.standings h2'));
   // The mode's button, brought into view as little as will show it, below
   // the game's bar that stays at the top of the screen, and tapped there.
   const mode=async name=>{
    const button=await p.$(`.game-modes button[aria-label="${name}"]`);
    await button.evaluate(el=>el.scrollIntoView({block:'nearest'}));await settle(p);
    assert.ok(await uncovered(button),`the ${name} button is in view below the bar ${where}`);
    await pointerPress(p,button,touch);
   };
   await mode('Agent watch');await p.waitForSelector('.agent-watch');
   assert.equal(await p.$('.standings'),null,`Play's standings go with Play ${where}`);
   await mode('Play');await p.waitForSelector('.standings h2');
   await p.waitForFunction(()=>document.activeElement?.matches('.standings h2'),{timeout:5000}).catch(()=>{});
   assert.equal(await focusOn(p),'the standings',`focus goes to the standings, not the page, ${where}`);
   await settle(p);await placesInView(p,where);
   if(touch){
    assert.equal(await sheetShown(p),false,`the sheet is stepped aside ${where}`);
    assert.match(await p.$eval('.result-chip',el=>el.textContent),/^Show result/,`the chip is left to bring the result back ${where}`);
   }
   await shot(p,`standings-back-from-watch-${width}x${height}`);noErrors(p);
  }
 });
 // Two taps on one spot, a tenth of a second apart. The second falls on what
 // the first brought there, the result's Save game under its chip and the
 // result's shade under Back to the result, and is let go.
 await check('on a phone the second tap of a double tap presses nothing that the first one brought: no file is saved, and the result stays',async()=>{
  const twice=async(p,selector)=>{
   const box=await (await p.$(selector)).boundingBox(),x=box.x+box.width/2,y=box.y+box.height/2;
   await p.evaluate(()=>{window.pressed=[];addEventListener('click',event=>window.pressed.push(event.target.closest('button')?.textContent.trim()??event.target.className),true);});
   await p.touchscreen.tap(x,y);await new Promise(done=>setTimeout(done,100));await p.touchscreen.tap(x,y);await new Promise(done=>setTimeout(done,400));
   return p.evaluate(()=>window.pressed);
  };
  const ended=await open(final.after,{width:390,height:844,touch:true,reduced:true,files:true});
  await ended.waitForFunction(()=>document.activeElement?.matches('.standings h2'));await settle(ended);
  const chip=await twice(ended,'.result-chip');
  assert.equal(chip.length,2);assert.match(chip[1],/^(Save|Review)/,'the second tap falls on a button of the result');
  assert.equal(await sheetShown(ended),true);
  assert.deepEqual([await ended.evaluate(()=>window.savedFiles.length),await ended.$('[data-game-review]')],[0,null]);noErrors(ended);
  const back=await open(wins[0],{width:390,height:844,touch:true,reduced:true});
  await back.waitForFunction(()=>document.activeElement?.matches('.screen'));await settle(back);
  await back.tap('.screen [data-review-game]');await back.waitForSelector('[data-close-review]');await settle(back);
  await back.$eval('[data-close-review]',el=>el.scrollIntoView({block:'start'}));await settle(back);
  const shaded=await twice(back,'[data-close-review]');
  assert.equal(shaded.length,2);assert.match(shaded[1],/^shade/,'the second tap falls on the shade');
  assert.equal(await back.$eval('.game-modes [aria-pressed="true"]',el=>el.textContent.trim()),'Play');
  assert.equal(await sheetShown(back),true);noErrors(back);
 });
 // On a phone all that is not the result's sheet is shaded, the game's bar
 // too, and nothing under the shade can be pressed: a tap there puts the
 // sheet aside, with focus on its chip, and does no more, a double tap no
 // more than one. The next tap reaches what lay under the shade.
 await check('on a phone nothing that a result shades can be pressed, and a tap or a double tap there puts the result aside and no more',async()=>{
  for(const [width,height] of [[390,844],[390,664],[320,568],[667,375],[683,325]]){
   const where=`at ${width}x${height}`,p=await open(wins[0],{width,height,touch:true,reduced:true});
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));await settle(p);
   const under=await p.evaluate(()=>{
    const sheet=document.querySelector('.screen').getBoundingClientRect(),hit=[];
    for(let y=1;y<sheet.top-1;y+=4)for(let x=1;x<innerWidth;x+=6)if(!document.elementFromPoint(x,y)?.matches('.shade'))hit.push([x,y,document.elementFromPoint(x,y)?.outerHTML.slice(0,50)]);
    return {strip:Math.round(sheet.top),hit:hit.slice(0,4)};
   });
   assert.ok(under.strip>10,`the sheet leaves a strip of the page ${where}`);
   assert.deepEqual(under.hit,[],`all of it lies under the shade ${where}`);
   // Close to the sheet too, where a browser takes a finger to mean what
   // answers a press near it.
   await p.touchscreen.tap(width/2,under.strip-3);await settle(p);
   assert.equal(await focusOn(p),'the chip',`a tap just above the sheet puts it aside ${where}`);
   if(height<600){noErrors(p);continue;}
   await p.tap('.result-chip');await p.waitForFunction(()=>document.activeElement?.matches('.screen'));await settle(p);
   // A mode's button lies where the finger goes down.
   const [x,y]=await p.$eval('.game-modes button:last-child',el=>{const box=el.getBoundingClientRect();return [box.left+box.width/2,box.top+3];});
   assert.ok(y<under.strip,`Guided lies under the shade ${where}`);
   const mode=()=>p.$eval('.game-modes [aria-pressed="true"]',el=>el.textContent.trim()),before=await saved(p);
   await p.touchscreen.tap(x,y);await settle(p);
   assert.equal(await sheetShown(p),false,`the sheet has gone aside ${where}`);
   assert.equal(await focusOn(p),'the chip',`its chip has focus ${where}`);
   await p.tap('.result-chip');await p.waitForFunction(()=>document.activeElement?.matches('.screen'));await settle(p);
   await p.touchscreen.tap(x,y);await new Promise(done=>setTimeout(done,100));await p.touchscreen.tap(x,y);await settle(p);
   assert.equal(await sheetShown(p),false,`a double tap puts it aside too ${where}`);
   assert.equal(await mode(),'Play',`its second tap changes no mode ${where}`);
   assert.deepEqual(await saved(p),before);
   await new Promise(done=>setTimeout(done,600));await p.touchscreen.tap(x,y);await p.waitForSelector('.guided-play');noErrors(p);
  }
 });
 // A hand's review that the engine could not build opens nothing: the
 // result stays as it was, on a phone too, and the pressed button stays,
 // with focus. The result says why beside its buttons, where the player
 // pressed one and can see it, rather than in the notice line at the top of
 // the page, which at desktop lies above the screen. It says so from a status
 // line of its own, and a screen reader hears a status line only once it
 // knows it, so the line waits there, empty and taking no room, before its
 // words arrive.
 await check('a review the engine could not build is said beside the result\'s buttons, and its button keeps focus',async()=>{
  for(const [width,height,how] of [[1100,900,'keyboard'],[1100,900,'mouse'],[844,390,'touch'],[390,844,'keyboard'],[390,844,'touch'],[320,568,'keyboard'],
   [568,320,'touch']]){
   const touch=how==='touch',p=await open(wins[0],{width,height,touch,reduced:true,failReview:true}),where=`at ${width}x${height} by ${how}`;
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   const sheet=await p.$eval('.screen',el=>getComputedStyle(el).position==='fixed');
   const line=await resultLine(p);
   assert.ok(line,`the result has a line for it before the press ${where}`);
   assert.deepEqual(await line.evaluate(el=>[el.getAttribute('role'),el.textContent.trim(),el.getBoundingClientRect().height<=1]),['status','',true],
    `the line waits empty, taking no room, ${where}`);
   assert.equal((await p.accessibility.snapshot({root:line,interestingOnly:false}))?.role,'status',`a screen reader knows the line ${where}`);
   const button=await inReach(await resultButton(p,'View table / my hand')),before=await p.evaluate(()=>scrollY);
   if(how==='keyboard'){await button.focus();await p.keyboard.press('Enter');}else await pointerPress(p,button,touch);
   await p.waitForFunction(el=>el.textContent.trim(),{timeout:5000},line).catch(()=>{});
   await settle(p);
   assert.deepEqual(await line.evaluate(el=>[el.isConnected,el.textContent.trim()]),[true,'The review could not be built. Your match is unchanged.'],
    `the same line says why ${where}`);
   assert.ok(await uncovered(line),`the words are in view, uncovered, ${where}`);
   assert.ok(await button.evaluate(el=>el.isConnected&&el===document.activeElement),`the button stays, with focus, ${where}`);
   assert.equal(await p.$('.review'),null,`no review opens ${where}`);
   if(sheet){
    assert.equal(await sheetShown(p),true,`the result stays up ${where}`);
    assert.equal(await p.evaluate(()=>scrollY),before,`the page stays where it was ${where}`);
   }
   await shot(p,`review-failure-${width}x${height}-${how}`);noErrors(p);
  }
 });
 // A hand or a game that could not be saved to a file from the result is
 // said the same way, beside the result's buttons, from the same line, and
 // not on the notice line at the top of the page: at desktop that line lies
 // above the screen while the result's buttons are pressed, and on a phone
 // under the sheet. The pressed button keeps focus, and on a phone the sheet
 // stays up and the page where it was.
 await check('a hand or a game the result could not save is said beside its buttons, and its button keeps focus',async()=>{
  for(const [pressed,words,name] of [['Save this hand','The hand could not be saved to a file. Your current match is unchanged.','hand'],
   ['Save game so far','The game could not be saved to a file. Your current match is unchanged.','game']])
   for(const [width,height,how] of [[1100,900,'mouse'],[1100,900,'touch'],[1100,900,'keyboard'],[390,844,'touch'],[390,844,'mouse'],[390,844,'keyboard'],
    [320,568,'touch']]){
    const touch=how==='touch',p=await open(wins[0],{width,height,touch,reduced:true,failSave:true}),where=`for ${pressed} at ${width}x${height} by ${how}`;
    await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
    const sheet=await p.$eval('.screen',el=>getComputedStyle(el).position==='fixed');
    const line=await resultLine(p);
    assert.ok(line,`the result has a line for it before the press ${where}`);
    assert.equal(await line.evaluate(el=>el.textContent.trim()),'',`the line waits empty ${where}`);
    const button=await inReach(await resultButton(p,pressed)),before=await p.evaluate(()=>scrollY);
    if(how==='keyboard'){await button.focus();await p.keyboard.press('Enter');}else await pointerPress(p,button,touch);
    await p.waitForFunction(words=>[...document.querySelectorAll('[role="status"]')].some(el=>el.textContent.trim()===words),{timeout:5000},words).catch(()=>{});
    await settle(p);
    assert.equal(await line.evaluate(el=>el.isConnected&&el.textContent.trim()),words,`the result's line says why ${where}`);
    assert.equal(await p.evaluate(words=>[...document.querySelectorAll('[role="status"]')].filter(el=>el.textContent.trim()===words&&!el.closest('.screen')).length,words),0,
     `nothing says it elsewhere, on the notice line at the top of the page ${where}`);
    assert.ok(await uncovered(line),`the words are in view, uncovered, ${where}`);
    assert.ok(await button.evaluate(el=>el.isConnected&&el===document.activeElement),`the button stays, with focus, ${where}`);
    if(sheet){
     assert.equal(await sheetShown(p),true,`the result stays up ${where}`);
     assert.equal(await p.evaluate(()=>scrollY),before,`the page stays where it was ${where}`);
    }
    await shot(p,`save-failure-${name}-${width}x${height}-${how}`);noErrors(p);
   }
 });
 // Tab, or back with Shift+Tab as a keyboard reaches a control before the
 // one with focus, until the element has focus.
 async function tabTo(p,selector,back){
  for(let presses=0;presses<8&&!await p.evaluate(selector=>document.activeElement?.matches(selector),selector);presses++){
   if(back)await p.keyboard.down('Shift');
   await p.keyboard.press('Tab');
   if(back)await p.keyboard.up('Shift');
  }
  assert.ok(await p.evaluate(selector=>document.activeElement?.matches(selector),selector),`${back?'Shift+Tab':'Tab'} reaches ${selector}`);
 }
 // The standings' own Save whole game and Review whole game say a failure
 // the same way, beside their buttons, from a line of their own that waits
 // there, empty, from the moment the standings appear, rather than on the
 // notice line at the top of the page, which lies above the screen wherever
 // they are pressed at desktop width. On a phone the result is a sheet over
 // the standings. A finger or a mouse reaches their buttons once the sheet
 // has stepped aside for the final hand's review; a keyboard reaches them
 // beneath it, so the sheet steps aside when a press there fails, for the
 // words and the button with focus to be seen. Every way, the words and the
 // pressed button, which keeps focus, end in view and uncovered.
 const STANDINGS_FAILURES=[['Save whole game','.standings [data-save-game]',/^The game could not be saved to a file\. Your current match is unchanged\.$/,{failSave:true}],
  ['Review whole game','.standings [data-review-game]',/^The game could not be replayed for review: .+\. Your saved match is unchanged\.$/,{failReplay:true}]];
 await check('a whole game the standings could not save or replay for review is said beside their buttons, and the pressed button keeps focus',async()=>{
  for(const [pressed,selector,words,plant] of STANDINGS_FAILURES)
   for(const [width,height,how] of [[1100,900,'mouse'],[1100,900,'touch'],[1100,900,'keyboard'],[1366,768,'mouse'],[1366,768,'keyboard'],[844,390,'touch'],
    [844,390,'mouse'],[844,390,'keyboard'],[390,844,'touch'],[390,844,'mouse'],[390,844,'keyboard'],[320,568,'touch'],[320,568,'mouse'],[320,568,'keyboard']]){
    const touch=how==='touch',p=await open(final.after,{width,height,touch,reduced:true,...plant}),where=`for ${pressed} at ${width}x${height} by ${how}`;
    await p.waitForSelector('.standings');
    // On a phone the finished match opens on its standings, the sheet
    // stepped aside, so a finger or a mouse reaches their buttons at once.
    // The keyboard goes beneath the sheet, brought back over them by its
    // chip first; where there is no sheet, on from their heading.
    if(how==='keyboard')await resultUp(p,where);else await p.waitForFunction(()=>document.activeElement?.matches('.screen, .standings h2'));
    const sheet=await p.$eval('.screen',el=>getComputedStyle(el).position==='fixed');
    const line=await p.$('.standings [role="status"]');
    assert.ok(line,`the standings have a line for it before the press ${where}`);
    assert.deepEqual(await line.evaluate(el=>[el.textContent.trim(),el.getBoundingClientRect().height<=1]),['',true],`the line waits empty, taking no room, ${where}`);
    assert.equal((await p.accessibility.snapshot({root:line,interestingOnly:false}))?.role,'status',`a screen reader knows the line ${where}`);
    if(sheet)assert.equal(await sheetShown(p),how==='keyboard',`the sheet is over the standings only for the keyboard, which brought it back, ${where}`);
    const button=await p.$(selector);
    if(how==='keyboard')await tabTo(p,selector,sheet);else await inReach(button);
    await settle(p);
    const before=await p.evaluate(()=>{window.failReplay=true;return scrollY;});
    if(how==='keyboard')await p.keyboard.press('Enter');else await pointerPress(p,button,touch);
    await p.waitForFunction(el=>el.textContent.trim(),{timeout:5000},line).catch(()=>{});
    await settle(p);
    assert.match(await line.evaluate(el=>el.isConnected?el.textContent.trim():''),words,`the standings' line says why ${where}`);
    assert.equal(await p.evaluate(source=>[...document.querySelectorAll('[role="status"],[role="alert"]')]
     .filter(el=>new RegExp(source).test(el.textContent.trim())&&!el.closest('.standings')).length,words.source),0,`nothing says it elsewhere, on the notice line at the top of the page ${where}`);
    assert.ok(await button.evaluate(el=>el.isConnected&&el===document.activeElement),`the button stays, with focus, ${where}`);
    assert.equal(await p.$('[data-game-review]'),null,`no review opens ${where}`);
    if(sheet)assert.equal(await sheetShown(p),false,`the sheet is not over the standings ${where}`);
    assert.ok(await uncovered(line),`the words are in view, uncovered, ${where}`);
    assert.ok(await uncovered(button),`the pressed button is in view, uncovered, ${where}`);
    if(how==='keyboard')assert.ok(await ringInView(button),`the button's focus ring is drawn, and in view ${where}`);
    console.log(`  ${pressed} at ${width}x${height} by ${how}: the page moved ${await p.evaluate(()=>scrollY)-before} pixels`);
    await shot(p,`standings-failure-${pressed.split(' ')[0].toLowerCase()}-${width}x${height}-${how}`);noErrors(p);
   }
 });
 // A failure's words hold only until the same thing is done, from whichever
 // button: once Export game has saved the game, the standings' line no
 // longer says it could not be saved.
 await check('a game saved from another button takes back the standings\' words that it could not be saved',async()=>{
  const p=await open(final.after,{reduced:true,failSave:true,files:true});
  await p.waitForSelector('.standings');
  const line=await p.$('.standings [data-standings-failure]');
  await p.click('.standings [data-save-game]');
  await p.waitForFunction(el=>el.textContent.trim(),{timeout:5000},line);
  assert.match(await line.evaluate(el=>el.textContent.trim()),/^The game could not be saved to a file\./,'the standings say the game could not be saved');
  await p.evaluate(()=>{window.failSave=false;});
  await openPanel(p,'.game-export > summary');
  await saveFrom(p,'.game-export [data-save-game]');
  assert.equal(await line.evaluate(el=>el.textContent.trim()),'','the standings\' line takes its words back');
  assert.equal(await p.$eval('[data-export-failure]',el=>el.textContent.trim()),'','Export game says nothing failed');
  noErrors(p);
 });
 // The sheet steps aside for every press beneath it that fails, also once
 // its chip has brought it back: after the keyboard's Next hand on the last
 // hand sent focus to the standings, and for the same failure twice.
 await check('on a phone, each failed press on the standings beneath the result has the result step aside, also after its chip brought it back',async()=>{
  for(const [width,height] of [[390,844],[320,568]]){
   const p=await open(final.before,{width,height,reduced:true,failSave:true}),where=`at ${width}x${height}`;
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   const next=await resultButton(p,'Next hand');await next.focus();await p.keyboard.press('Enter');
   await p.waitForFunction(()=>document.activeElement?.matches('.standings h2'),{timeout:5000});
   const line=await p.$('.standings [role="status"]'),button=await p.$('.standings [data-save-game]');
   for(const round of ['first','second']){
    // The chip, after the standings' buttons, brings the result back over
    // them, with focus.
    for(let presses=0;presses<6&&!await p.evaluate(()=>document.activeElement?.matches('.result-chip'));presses++)await p.keyboard.press('Tab');
    await p.keyboard.press('Enter');
    await p.waitForFunction(()=>document.activeElement?.matches('.screen'),{timeout:5000});
    assert.equal(await sheetShown(p),true,`the chip brings the result back before the ${round} press ${where}`);
    await tabTo(p,'.standings [data-save-game]',true);
    await p.keyboard.press('Enter');
    await p.waitForFunction(()=>getComputedStyle(document.querySelector('.screen')).display==='none',{timeout:5000}).catch(()=>{});
    await settle(p);
    assert.equal(await sheetShown(p),false,`the sheet steps aside for the ${round} failed press ${where}`);
    assert.equal(await line.evaluate(el=>el.textContent.trim()),'The game could not be saved to a file. Your current match is unchanged.',`the standings' line says why ${where}`);
    assert.ok(await uncovered(line),`the words are in view, uncovered, after the ${round} press ${where}`);
    assert.ok(await button.evaluate(el=>el===document.activeElement),`the button keeps focus after the ${round} press ${where}`);
   }
   noErrors(p);
  }
 });
 // On a phone the result offers the whole game's review too, and says on
 // its own line that the game could not be replayed for it, as for its
 // other buttons: the sheet stays up, its button keeps focus, and the page
 // stays where it was.
 await check('on a phone, a whole game the result could not replay for review is said beside its buttons, and its button keeps focus',async()=>{
  for(const [width,height,how] of [[390,844,'touch'],[390,844,'mouse'],[390,844,'keyboard'],[320,568,'touch'],[320,568,'mouse'],[320,568,'keyboard']]){
   const touch=how==='touch',p=await open(final.after,{width,height,touch,reduced:true,failReplay:true}),where=`at ${width}x${height} by ${how}`;
   await p.waitForSelector('.standings');
   // The sheet starts stepped aside for the standings: its chip brings it up.
   assert.equal(await resultUp(p,where),true);
   const line=await resultLine(p);
   assert.ok(line,`the result has a line for it before the press ${where}`);
   assert.equal(await line.evaluate(el=>el.textContent.trim()),'',`the line waits empty ${where}`);
   const button=await inReach(await p.$('.screen [data-review-game]')),before=await p.evaluate(()=>{window.failReplay=true;return scrollY;});
   if(how==='keyboard'){await button.focus();await p.keyboard.press('Enter');}else await pointerPress(p,button,touch);
   await p.waitForFunction(el=>el.textContent.trim(),{timeout:5000},line).catch(()=>{});
   await settle(p);
   const words=/^The game could not be replayed for review: .+\. Your saved match is unchanged\.$/;
   assert.match(await line.evaluate(el=>el.isConnected?el.textContent.trim():''),words,`the result's line says why ${where}`);
   assert.equal(await p.evaluate(source=>[...document.querySelectorAll('[role="status"],[role="alert"]')]
    .filter(el=>new RegExp(source).test(el.textContent.trim())&&!el.closest('.screen')).length,words.source),0,`nothing says it elsewhere ${where}`);
   assert.ok(await uncovered(line),`the words are in view, uncovered, ${where}`);
   assert.ok(await button.evaluate(el=>el.isConnected&&el===document.activeElement),`the button stays, with focus, ${where}`);
   assert.equal(await p.$('[data-game-review]'),null,`no review opens ${where}`);
   assert.equal(await sheetShown(p),true,`the result stays up ${where}`);
   assert.equal(await p.evaluate(()=>scrollY),before,`the page stays where it was ${where}`);
   await shot(p,`result-replay-failure-${width}x${height}-${how}`);noErrors(p);
  }
 });
 // Every hand's result offers the review of the game so far, at every size,
 // and says on its own line that the game could not be replayed for it, as
 // for its other buttons: the pressed button keeps focus, no review opens,
 // and on a phone the sheet stays up and the page where it was.
 await check('a game the result could not replay for its review so far is said beside its buttons, and its button keeps focus',async()=>{
  const words=/^The game could not be replayed for review: .+\. Your saved match is unchanged\.$/;
  for(const [width,height,how] of [[1100,900,'mouse'],[1100,900,'keyboard'],[390,844,'touch'],[390,844,'keyboard'],[320,568,'touch'],[844,390,'touch']]){
   const touch=how==='touch',p=await open(wins[0],{width,height,touch,reduced:true,failReplay:true}),where=`at ${width}x${height} by ${how}`;
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   const sheet=await p.$eval('.screen',el=>getComputedStyle(el).position==='fixed');
   const line=await resultLine(p);
   assert.ok(line,`the result has a line for it before the press ${where}`);
   assert.equal(await line.evaluate(el=>el.textContent.trim()),'',`the line waits empty ${where}`);
   const button=await inReach(await p.$('.screen [data-review-game]')),before=await p.evaluate(()=>{window.failReplay=true;return scrollY;});
   assert.equal(await button.evaluate(el=>el.textContent.trim()),'Review game so far',`the result offers the review of the game so far ${where}`);
   if(how==='keyboard'){await button.focus();await p.keyboard.press('Enter');}else await pointerPress(p,button,touch);
   await p.waitForFunction(el=>el.textContent.trim(),{timeout:5000},line).catch(()=>{});
   await settle(p);
   assert.match(await line.evaluate(el=>el.isConnected?el.textContent.trim():''),words,`the result's line says why ${where}`);
   assert.equal(await p.evaluate(source=>[...document.querySelectorAll('[role="status"],[role="alert"]')]
    .filter(el=>new RegExp(source).test(el.textContent.trim())&&!el.closest('.screen')).length,words.source),0,`nothing says it elsewhere ${where}`);
   assert.ok(await uncovered(line),`the words are in view, uncovered, ${where}`);
   assert.ok(await button.evaluate(el=>el.isConnected&&el===document.activeElement),`the button stays, with focus, ${where}`);
   assert.equal(await p.$('[data-game-review]'),null,`no review opens ${where}`);
   if(sheet){
    assert.equal(await sheetShown(p),true,`the result stays up ${where}`);
    assert.equal(await p.evaluate(()=>scrollY),before,`the page stays where it was ${where}`);
   }
   await shot(p,`result-replay-so-far-failure-${width}x${height}-${how}`);noErrors(p);
  }
 });
 // A replay can fail for another reason at each press, so what was said of
 // it is taken back by what it says, not by its latest reason: the
 // standings' line said the first reason, the result's the second, and the
 // review then opened from the result.
 await check('on a phone, a review opened from the result takes back the standings\' words that the game could not be replayed, whatever the reason',async()=>{
  const p=await open(final.after,{width:390,height:844,reduced:true,failReplay:true});
  await p.waitForSelector('.standings');
  assert.equal(await resultUp(p,'at 390x844'),true);
  const standings=()=>p.$eval('.standings [data-standings-failure]',el=>el.textContent.trim());
  await p.evaluate(()=>{window.failReplay=true;});
  await tabTo(p,'.standings [data-review-game]',true);await p.keyboard.press('Enter');
  await p.waitForFunction(()=>document.querySelector('.standings [data-standings-failure]')?.textContent.trim(),{timeout:5000});
  assert.match(await standings(),/planted replay failure #1\./,'the standings say the first reason');
  await p.focus('.result-chip');await p.keyboard.press('Enter');
  await p.waitForFunction(()=>document.activeElement?.matches('.screen'),{timeout:5000});
  const button=await inReach(await p.$('.screen [data-review-game]')),line=await resultLine(p);
  await button.focus();await p.keyboard.press('Enter');
  await p.waitForFunction(el=>el.textContent.trim(),{timeout:5000},line);
  assert.match(await line.evaluate(el=>el.textContent.trim()),/planted replay failure #2\./,'the result says the second reason');
  await p.evaluate(()=>{window.failReplay=false;});
  await p.keyboard.press('Enter');
  await p.waitForSelector('[data-game-review]',{timeout:5000});
  await p.click('[data-close-review]');
  await p.waitForSelector('.standings',{timeout:5000});
  assert.equal(await standings(),'','the standings\' line takes back its reason');
  noErrors(p);
 });
 // By keyboard at a phone's width, as a laptop's window has at 200 per cent
 // zoom: each control in the result above its buttons is brought clear of
 // their row as focus comes to it, and each of the hand's notes clear of the
 // result's chip.
 await check('at a phone\'s width a control that takes focus is not left under the result\'s buttons, nor under its chip',async()=>{
  for(const [width,height] of [[683,325],[640,512],[390,844]]){
   const p=await open(wins[1],{width,height,reduced:true}),where=`at ${width}x${height}`;
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   const stop=async over=>{
    await p.keyboard.press('Tab');await settle(p);
    return p.evaluate(over=>{const a=document.activeElement,style=getComputedStyle(a),ring=parseFloat(style.outlineWidth)+parseFloat(style.outlineOffset);
     return {on:a.textContent.replace(/\s+/g,' ').trim().slice(0,30)||a.getAttribute('aria-label'),inside:Boolean(a.closest('.win, .review')),covered:Math.round(a.getBoundingClientRect().bottom+ring-document.querySelector(over).getBoundingClientRect().top)};},over);
   };
   const seen=[];
   for(let at=await stop('.screen .buttons');at.inside;at=await stop('.screen .buttons')){seen.push(at.on);assert.ok(at.covered<=0,`${at.on} ${where}: ${at.covered} pixels under the buttons`);}
   assert.ok(seen.length>=3,`the result has yaku to go through ${where}: ${seen.join(', ')}`);
   await (await resultButton(p,'View table / my hand')).focus();await p.keyboard.press('Enter');await p.waitForFunction(()=>document.activeElement?.matches('.review h2'));
   const controls=[];
   for(let at=await stop('.result-chip');at.inside;at=await stop('.result-chip')){controls.push(at.on);assert.ok(at.covered<=0,`${at.on} ${where}: ${at.covered} pixels under the chip`);}
   assert.ok(controls.length>=3,`the notes have controls to go through ${where}: ${controls.join(', ')}`);
   noErrors(p);
  }
 });
 // On a phone the result is a sheet whose buttons stay at its foot over what
 // scrolls beneath them, so their row spans the sheet from edge to edge and
 // nothing shows beside it: not as the result appears, and not with the
 // line that says why a press failed making the row taller.
 await check('on a phone the result\'s buttons span the sheet, so nothing scrolls into view beside them',async()=>{
  for(const [width,height] of [[320,568],[390,844]]){
   const p=await open(wins[0],{width,height,reduced:true,failReview:true});
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   for(const state of ['as the result appears','with the line that says why a press failed']){
    const where=`at ${width}x${height} ${state}`;
    if(state!=='as the result appears'){
     const button=await resultButton(p,'View table / my hand');await button.focus();await p.keyboard.press('Enter');
     await p.waitForFunction(()=>document.querySelector('.screen .buttons [role="status"]')?.textContent.trim(),{timeout:5000});await settle(p);
    }
    // Points down both edges of the sheet's inside, over the row's height on
    // the screen, each of which must fall on the row.
    const strip=await p.evaluate(()=>{
     const sheet=document.querySelector('.screen'),row=sheet.querySelector('.buttons'),box=sheet.getBoundingClientRect(),own=row.getBoundingClientRect();
     const left=box.left+sheet.clientLeft,right=left+sheet.clientWidth,beside=[];
     for(let y=Math.ceil(Math.max(own.top,0))+1;y<Math.min(own.bottom,innerHeight)-1;y+=3)for(const x of [left+1,right-1]){
      const hit=document.elementFromPoint(x,y);
      if(!row.contains(hit))beside.push({x:Math.round(x),y,hit:hit?.outerHTML.slice(0,60)??null});
     }
     return {sheet:[left,right],row:[own.left,own.right],beside:beside.slice(0,6)};
    });
    assert.ok(strip.row[0]<=strip.sheet[0]&&strip.row[1]>=strip.sheet[1],`the buttons' row spans the sheet ${where}: ${JSON.stringify(strip)}`);
    assert.deepEqual(strip.beside,[],`nothing shows beside the buttons' row ${where}`);
   }
   await shot(p,`result-buttons-span-${width}x${height}`);noErrors(p);
  }
 });
 // A status line is heard only once a screen reader knows it, so each waits
 // in the page, empty, before its words arrive. The review's own lines come
 // into the page with it: they wait there until the review has been drawn
 // before saying that Trained AI is reviewing, or that Club reviews in its
 // place. Where none applies, they wait empty and take no room.
 await check('the review\'s status lines wait in it, empty, before their words arrive',async()=>{
  for(const [width,height] of [[1100,900],[390,844]]){
   const p=await open(wins[0],{width,height,reduced:true,adviser:null,trained:true,statusLines:true}),where=`at ${width}x${height}`;
   try{
    await p.waitForSelector('.opponents option[value="neural"]');
    await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
    holding=true;
    const button=await resultButton(p,'View table / my hand');await button.focus();await p.keyboard.press('Enter');
    const words=/^Trained AI is reviewing your decisions/;
    await p.waitForFunction(source=>[...document.querySelectorAll('.review [role="status"]')].some(el=>new RegExp(source).test(el.textContent.trim())),
     {timeout:5000},words.source);
    const frames=await waited(p,words);
    assert.ok(frames>=1,`the line that Trained AI is reviewing is drawn empty in the page before its words arrive: drawn ${frames} times ${where}`);
    noErrors(p);
   }finally{release();}
  }
  // Club in Trained AI's place, the network out of reach.
  let p=await open(wins[0],{reduced:true,adviser:null,statusLines:true});
  await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
  let button=await resultButton(p,'View table / my hand');await button.focus();await p.keyboard.press('Enter');
  const words=/Club reviews this hand/;
  await p.waitForFunction(source=>[...document.querySelectorAll('.review [role="status"]')].some(el=>new RegExp(source).test(el.textContent.trim())),
   {timeout:5000},words.source);
  const frames=await waited(p,words);
  assert.ok(frames>=1,`the line that Club reviews in Trained AI's place is drawn empty in the page before its words arrive: drawn ${frames} times`);
  noErrors(p);
  // Club chosen: nothing to say, and both lines wait, empty, taking no room,
  // long after they could have spoken.
  p=await open(wins[0],{reduced:true});
  await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
  button=await resultButton(p,'View table / my hand');await button.focus();await p.keyboard.press('Enter');
  await p.waitForSelector('.review .summary');await settle(p);await new Promise(done=>setTimeout(done,500));
  assert.deepEqual(await p.$$eval('.review [role="status"]',els=>els.map(el=>[el.textContent.trim(),el.getBoundingClientRect().height<=1])),[['',true],['',true]],
   'the review keeps its two status lines, empty and taking no room');
  noErrors(p);
 });
 // With the setting that reviews keep Trained AI's move back, the hand's
 // notes are a quiz too: each decision shows the move made, and the adviser's
 // answers, what it would have done instead with its reason and numbers, wait
 // behind one Show answers. Pressed by keyboard, it shows the notes exactly as
 // they are without the setting, reads Hide answers and keeps focus, and
 // pressed again it hides them again. Under Every decision, the decisions the
 // adviser agreed with are edged as the others are until the answers are
 // shown: their green edge would give the answer away.
 await check('with Trained AI\'s move hidden, the hand\'s notes show the adviser\'s answers only once asked, every decision edged alike until then, and the button keeps focus',async()=>{
  const rows=p=>p.$$eval('.review li',els=>els.map(el=>el.textContent.replace(/\s+/g,' ').trim()));
  const notesOpened=async p=>{
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   const button=await resultButton(p,'View table / my hand');await button.focus();await p.keyboard.press('Enter');
   await p.waitForSelector('.review .summary');
  };
  // Every decision of the hand, pressed by pointer, and each row as it is
  // edged: whether it is marked agreed, and the colour of its edge. The edges
  // are read two frames after the rows change. Under reduced motion every
  // change of colour is a transition of a hundredth of a millisecond
  // (app.css), and a style read in the frame of the change still has the
  // colour from before it: the edge a row the list kept had for the decision
  // it held before, or the edge the answers kept back.
  const edgesOf=async p=>{
   await settle(p);
   return p.$$eval('.review li',els=>els.map(el=>({agreed:el.classList.contains('agreed'),edge:getComputedStyle(el).borderLeftColor})));
  };
  const every=async(p,count)=>{
   await p.$$eval('.review .tabs button',buttons=>buttons.find(button=>button.textContent.includes('Every decision')).click());
   await p.waitForFunction(count=>document.querySelectorAll('.review li').length===count,{},count);
   return edgesOf(p);
  };
  // The same hand's notes without the setting: what Show answers must bring.
  let p=await open(wins[0],{reduced:true});await notesOpened(p);
  const answered=await rows(p);
  assert.ok(answered.some(text=>text.includes('instead of')),`the hand has a decision where Club differs: ${answered.join(' | ')}`);
  assert.equal(await p.$('.review [data-show-answers]'),null,'without the setting the notes offer no Show answers');
  // How many decisions the hand has, from the filter that lists them all:
  // the count of decisions matched leaves out any that was the only move.
  const decisions=Number((await p.$$eval('.review .tabs button',buttons=>buttons.find(button=>button.textContent.includes('Every decision')).textContent))
   .match(/\((\d+)\)/)[1]);
  const edges=await every(p,decisions);
  assert.ok(edges.some(row=>row.agreed)&&edges.some(row=>!row.agreed),`the hand has decisions where Club agrees and differs: ${JSON.stringify(edges)}`);
  assert.equal(new Set(edges.map(row=>row.edge)).size,2,'an agreed decision is edged apart from one that differs');
  noErrors(p);
  p=await open(wins[0],{reduced:true,hideMove:true});await notesOpened(p);
  const show=await p.$('.review [data-show-answers]');
  assert.ok(show,'the notes offer Show answers');
  assert.equal(await show.evaluate(el=>el.textContent.trim()),'Show answers');
  const asked=await rows(p);
  assert.equal(asked.length,answered.length,'every decision is still listed');
  assert.ok(asked.every(text=>!text.includes('instead of')),`no advised move is shown: ${asked.join(' | ')}`);
  assert.equal(await p.$$eval('.review li :is(.advised, .why, .numbers, .policy-preference)',els=>els.length),0,'nor the adviser\'s reason, numbers or preference');
  assert.match(await p.$eval('.review .summary',el=>el.textContent),/matched Club/,'how many decisions matched stays');
  await shot(p,'notes-answers-hidden');
  // Shown by keyboard: the notes as they are without the setting.
  await show.focus();await p.keyboard.press('Enter');
  await p.waitForFunction(()=>document.querySelector('.review [data-show-answers]')?.textContent.trim()==='Hide answers');
  assert.ok(await p.evaluate(()=>document.activeElement?.matches('.review [data-show-answers]')),'the button keeps focus as it shows the answers');
  assert.deepEqual(await rows(p),answered,'the answers are those the notes give without the setting');
  await shot(p,'notes-answers-shown');
  // Hidden again, and focus stays.
  await p.keyboard.press('Enter');
  await p.waitForFunction(()=>document.querySelector('.review [data-show-answers]')?.textContent.trim()==='Show answers');
  assert.ok(await p.evaluate(()=>document.activeElement?.matches('.review [data-show-answers]')),'the button keeps focus as it hides them');
  assert.deepEqual(await rows(p),asked);
  // Every decision, the answers kept back: one edge for all, neither the
  // agreed one nor the other, and no advised move; shown, the edges again.
  const kept=await every(p,decisions);
  assert.ok(kept.every(row=>!row.agreed),'no decision marked agreed while the answers are kept back');
  assert.equal(new Set(kept.map(row=>row.edge)).size,1,`every decision edged alike: ${JSON.stringify(kept)}`);
  assert.ok(!edges.some(row=>row.edge===kept[0].edge),'an edge that neither agrees nor differs');
  assert.ok((await rows(p)).every(text=>!text.includes('instead of')),'no advised move under Every decision');
  await p.$eval('.review [data-show-answers]',button=>button.click());
  await p.waitForFunction(()=>document.querySelector('.review [data-show-answers]')?.textContent.trim()==='Hide answers');
  assert.deepEqual(await edgesOf(p),edges,'shown, each decision is edged as without the setting');
  noErrors(p);
 });
 // A decision with one legal move, as every discard after a riichi is, was
 // no choice. The hand's notes leave it out of the decisions matched, as the
 // review of the game does, so that the two give a hand one figure, and its
 // line says so in place of an adviser's answer, kept back or not. Club's
 // notes do not say which moves those were: the page asks the engine.
 await check('the hand\'s notes leave an only move out of the decisions matched and say so on its line, and a keyboard scrolls their list',async()=>{
  const m=MatchSession.restore(Game,JSON.stringify(riichiKept));let expected;
  try{expected=m.engine.review().map((note,index)=>({only:m.engine.review_choices(index).length===1,agreed:note.agreed}));}finally{m.dispose();}
  const only=expected.filter(row=>row.only).length,counted=expected.length-only,matched=expected.filter(row=>!row.only&&row.agreed).length;
  assert.ok(only>0&&counted>1&&matched>0&&matched<counted,`a hand with only moves, and decisions Club agrees and differs with: ${JSON.stringify(expected)}`);
  for(const hideMove of [false,true]){
   const p=await open(riichiKept,{reduced:true,hideMove}),where=hideMove?'with the answers kept back':'with the answers shown';
   await p.waitForFunction(()=>document.activeElement?.matches('.screen'));
   const button=await resultButton(p,'View table / my hand');await button.focus();await p.keyboard.press('Enter');
   await p.waitForSelector('.review .summary');
   assert.equal((await p.$eval('.review .summary',el=>el.textContent)).replace(/\s+/g,' ').trim(),`${matched} of ${counted} decisions with a choice matched Club.`,where);
   // Each is numbered by its place in the hand, whatever the filter leaves out.
   const numbers=()=>p.$$eval('.review li .number',els=>els.map(el=>Number(el.textContent)));
   assert.deepEqual(await numbers(),expected.flatMap((row,index)=>row.agreed?[]:[index+1]),`the numbers of those that differ ${where}`);
   await p.$$eval('.review .tabs button',buttons=>buttons.find(button=>button.textContent.includes('Every decision')).click());
   await p.waitForFunction(count=>document.querySelectorAll('.review li').length===count,{},expected.length);
   assert.deepEqual(await numbers(),expected.map((_,index)=>index+1),`one to the hand's last ${where}`);
   assert.equal(await p.$$eval('.review .tabs button',buttons=>buttons.find(button=>button.textContent.includes('Every decision')).textContent.trim()),
    `Every decision (${expected.length})`,`every decision is still listed ${where}`);
   assert.deepEqual(await p.$$eval('.review li',els=>els.map(el=>el.querySelector('.only')?.textContent.trim()??null)),
    expected.map(row=>row.only?'Only move':null),`each only move says so, and no other decision does, ${where}`);
   assert.equal(await p.$$eval('.review li:has(.only) :is(.advised, .why, .numbers, .policy-preference)',els=>els.length),0,
    `an only move's line gives no adviser's answer ${where}`);
   // The list scrolls in a box of its own, and nothing in it takes focus: the
   // box does, named and said to be a list, so that a keyboard scrolls it.
   const list=await p.$('.review ol');
   await list.focus();
   const listed=await p.accessibility.snapshot({root:list,interestingOnly:false});
   assert.deepEqual([listed?.role,listed?.name,await list.evaluate(el=>el===document.activeElement)],['list','decisions',true],`the list takes focus ${where}`);
   assert.ok(await list.evaluate(el=>el.scrollHeight>el.clientHeight&&el.scrollTop===0),`the hand's decisions overflow their box ${where}`);
   await p.keyboard.press('End');
   await p.waitForFunction(()=>document.querySelector('.review ol').scrollTop>0,{timeout:5000});
   noErrors(p);
  }
 });
 // The warning that this browser cannot safely keep the match arrives as the
 // match is first read, and is spoken from a status line already in the page.
 await check('the warning that the match cannot be kept safely is spoken from a status line already in the page',async()=>{
  const p=await open(initial,{reduced:true,statusLines:true,locks:false});
  const words=/^This browser cannot save your match/;
  await p.waitForFunction(source=>[...document.querySelectorAll('[role="status"]')].some(el=>new RegExp(source).test(el.textContent.trim())),
   {timeout:10000},words.source);
  const frames=await waited(p,words);
  assert.ok(frames>=1,`the line is drawn empty in the page before its words arrive: drawn ${frames} times`);
  const line=await p.evaluateHandle(source=>[...document.querySelectorAll('[role="status"]')].find(el=>new RegExp(source).test(el.textContent.trim())),words.source);
  assert.ok(await line.evaluate(el=>el.getBoundingClientRect().height>1),'the warning is seen');
  assert.equal((await p.accessibility.snapshot({root:line,interestingOnly:false}))?.role,'status','a screen reader knows the line');
  noErrors(p);
 });
 // What Chromium's accessibility tree makes of an element: its role, or that
 // it is ignored, and why. While a modal dialog is open, everything outside
 // it is ignored, as activeModalDialog, and a screen reader hears none of it.
 // The element is found again by a mark of its own, since a new protocol
 // session cannot resolve the page's handles.
 async function accessibilityOf(p,handle){
  const mark=String(Math.random()).slice(2);
  await handle.evaluate((el,mark)=>el.setAttribute('data-accessibility-check',mark),mark);
  const client=await p.createCDPSession();
  try{
   const {root}=await client.send('DOM.getDocument',{depth:0});
   const {nodeId}=await client.send('DOM.querySelector',{nodeId:root.nodeId,selector:`[data-accessibility-check="${mark}"]`});
   const {node}=await client.send('DOM.describeNode',{nodeId});
   const {nodes}=await client.send('Accessibility.getPartialAXTree',{nodeId,fetchRelatives:false});
   const own=nodes.find(entry=>entry.backendDOMNodeId===node.backendNodeId);
   return own?.ignored?`ignored: ${(own.ignoredReasons??[]).map(reason=>reason.name).join(', ')}`:own?.role?.value??'none';
  }finally{
   await client.detach();
   await handle.evaluate(el=>el.removeAttribute('data-accessibility-check'));
  }
 }
 // The settings' Export game says a game it could not save beside its own
 // button, from a line of its own that waits in its panel, empty, before its
 // words arrive. On a phone, upright or held sideways, the settings are a
 // modal dialog. While it is open, Chromium's accessibility tree ignores all
 // that lies outside it, the notice line at the top of the page too, so a
 // screen reader would hear nothing until the dialog closed, and the dialog
 // and its backdrop keep that line from sight. The words are said in the
 // dialog, in view there, and the pressed button keeps focus.
 await check('a game Export game could not save is said beside its button, inside the settings\' dialog on a phone',async()=>{
  const words=/^The game could not be saved to a file\. Your current match is unchanged\.$/;
  for(const [width,height,how] of [[1100,900,'mouse'],[1100,900,'touch'],[1100,900,'keyboard'],[390,844,'touch'],[390,844,'mouse'],[390,844,'keyboard'],
   [320,568,'touch'],[320,568,'mouse'],[320,568,'keyboard'],[844,390,'touch'],[844,390,'mouse'],[844,390,'keyboard']]){
   const touch=how==='touch',p=await open(midway,{width,height,touch,reduced:true,statusLines:true,failSave:true}),where=`at ${width}x${height} by ${how}`;
   const dialog=width<=760||height<=500;
   if(dialog){
    // The settings open from their button in the game's bar, pressed the
    // same way.
    const trigger=await p.$('.settings-trigger');
    if(how==='keyboard'){await trigger.focus();await p.keyboard.press('Enter');}else await pointerPress(p,trigger,touch);
    await p.waitForSelector('.settings-dialog[open]');
   }
   const scope=dialog?'.settings-dialog ':'';
   await openPanel(p,`${scope}.game-export > summary`);
   const line=await p.$(`${scope}.game-export [role="status"]`);
   assert.ok(line,`Export game has a line for it ${where}`);
   assert.deepEqual(await line.evaluate(el=>[el.textContent.trim(),el.getBoundingClientRect().height<=1]),['',true],`the line waits empty, taking no room, ${where}`);
   assert.equal(await accessibilityOf(p,line),'status',`a screen reader knows the line ${where}`);
   // Pressed by keyboard from the panel's summary, which opening it focused.
   const button=await p.$(`${scope}.game-export [data-save-game]`);
   if(how==='keyboard'){
    for(let presses=0;presses<3&&!await button.evaluate(el=>el===document.activeElement);presses++)await p.keyboard.press('Tab');
    assert.ok(await button.evaluate(el=>el===document.activeElement),`Tab reaches the button ${where}`);
    await p.keyboard.press('Enter');
   }else await pointerPress(p,await inReach(button),touch);
   await p.waitForFunction(el=>el.textContent.trim(),{timeout:5000},line).catch(()=>{});
   await settle(p);
   assert.match(await line.evaluate(el=>el.isConnected?el.textContent.trim():''),words,`Export game's line says why ${where}`);
   const frames=await waited(p,words);
   assert.ok(frames>=1,`the line is drawn empty in the page before its words arrive: drawn ${frames} times ${where}`);
   assert.equal(await accessibilityOf(p,line),'status',`a screen reader still knows the line as its words arrive ${where}`);
   assert.equal(await p.evaluate(source=>[...document.querySelectorAll('[role="status"],[role="alert"]')]
    .filter(el=>new RegExp(source).test(el.textContent.trim())&&!el.closest('.game-export')).length,words.source),0,`nothing says it elsewhere, on the notice line behind the settings ${where}`);
   assert.ok(await uncovered(line),`the words are in view, uncovered, ${where}`);
   assert.ok(await button.evaluate(el=>el.isConnected&&el===document.activeElement),`the button stays, with focus, ${where}`);
   if(dialog)assert.ok(await p.$eval('.settings-dialog',el=>el.open),`the settings stay open ${where}`);
   await shot(p,`export-failure-${width}x${height}-${how}`);noErrors(p);
  }
 });
 // The page's notice line, at the top of the page, says what the trained
 // network picker could not do: load another network in a browser that
 // keeps no settings. At desktop width the settings sit just above it. It
 // too waits in the page, empty, before its words arrive.
 await check('a notice from the network picker is spoken from a status line already in the page',async()=>{
  const p=await open(midway,{reduced:true,statusLines:true});
  // From now on this browser keeps no settings: every write of them is lost.
  await p.evaluate(key=>{
   const real=Storage.prototype.setItem;
   Storage.prototype.setItem=function(name,value){if(name!==key)real.call(this,name,value);};
  },SETTINGS_KEY);
  p.on('dialog',dialog=>dialog.accept());
  await openPanel(p,'.network-choice > summary');
  await p.select('select[aria-label="Version of the trained network"]',NETWORKS.find(network=>network!==MANIFEST).version);
  const words=/^This browser is not keeping your settings, so another trained network cannot be loaded here\.$/;
  await p.waitForFunction(source=>[...document.querySelectorAll('[role="status"]')].some(el=>new RegExp(source).test(el.textContent.trim())),
   {timeout:5000},words.source);
  const frames=await waited(p,words);
  assert.ok(frames>=1,`the line is drawn empty in the page before its words arrive: drawn ${frames} times`);
  const line=await p.evaluateHandle(source=>[...document.querySelectorAll('[role="status"]')].find(el=>new RegExp(source).test(el.textContent.trim())),words.source);
  assert.ok(await line.evaluate(el=>el.matches('[data-notice]')),'the notice line says it');
  assert.equal(await accessibilityOf(p,line),'status','a screen reader knows the line');
  assert.ok(await uncovered(line),'the notice is in view, uncovered, below the settings');
  noErrors(p);
 });
 await check('the game exports from East 1 from the settings, the score screen and the standings, never with the hand in play',async()=>{
  const fileName=/^riichi-game-\d{4}-\d{2}-\d{2}-\d{6}\.mjai\.jsonl$/;
  const opensAtEastOne=events=>{
   assert.equal(events[0].type,'start_game');assert.equal(events[0].names.filter(name=>name==='You').length,1);
   const deal=events.find(event=>event.type==='start_kyoku');
   assert.deepEqual([deal.bakaze,deal.kyoku,deal.honba,deal.oya],['E',1,0,0]);
  };
  // Three moves into the third hand: the two finished hands, from the
  // settings, and nothing of the hand on the table.
  const mid=exported(midway);assert.equal(mid.hands,2);
  let p=await open(midway,{files:true});
  await openPanel(p,'.game-export > summary');
  assert.match(await p.$eval('.game-export',el=>el.textContent),/hand being played is left out until it ends/);
  assert.equal(await p.$eval('.game-export [data-save-game]',el=>el.textContent.trim()),'Save 2 finished hands');
  let file=await saveFrom(p,'.game-export [data-save-game]');
  assert.match(file.name,fileName);assert.equal(file.text,mid.text+'\n');
  assert.ok(!file.text.includes(mid.deal),'the deal of the hand in play is not in the file');
  let events=lines(file.text);opensAtEastOne(events);
  assert.equal(events.filter(event=>event.type==='start_kyoku').length,2);
  assert.equal(events.at(-1).type,'end_kyoku');
  assert.equal(events.filter(event=>event.type==='start_game').length,1);
  await shot(p,'export-settings');noErrors(p);
  // At the score screen of the last hand: every hand, that one included,
  // and no close, since the game is not over until the hand is put away.
  const last=exported(final.before);
  p=await open(final.before,{files:true});
  assert.equal(await p.$eval('.screen [data-save-game]',el=>el.innerText.trim()),'Save game so far');
  file=await saveFrom(p,'.screen [data-save-game]');
  assert.match(file.name,fileName);assert.equal(file.text,last.text+'\n');
  events=lines(file.text);opensAtEastOne(events);
  assert.ok(file.text.includes(last.deal),'the finished hand is in the file');
  assert.equal(events.filter(event=>event.type==='start_kyoku').length,last.hands);
  assert.notEqual(events.at(-1).type,'end_game');noErrors(p);
  // At the standings: the whole game, close and all.
  const whole=exported(final.after),view=JSON.parse(final.after.state)[0];
  p=await open(final.after,{files:true});await p.waitForSelector('.standings');
  // Beside the standings the final result does not offer the file again.
  assert.equal(await p.$eval('.screen [data-save-game]',el=>el.getClientRects().length),0,'the standings offer the whole game');
  file=await saveFrom(p,'.standings [data-save-game]');
  assert.match(file.name,fileName);assert.equal(file.text,whole.text+'\n');
  events=lines(file.text);opensAtEastOne(events);
  assert.equal(events.filter(event=>event.type==='start_kyoku').length,view.hands_played);
  assert.equal(events.at(-1).type,'end_game');
  await shot(p,'export-standings');noErrors(p);
 });
 await check('on a phone the final result, brought back over the standings by its chip, saves the whole game itself',async()=>{
  const whole=exported(final.after);
  for(const [width,height,label] of [[390,844,'Save game'],[320,568,'Save game']]){
   const p=await open(final.after,{width,height,files:true});await p.waitForSelector('.standings');
   assert.equal(await resultUp(p,`at ${width}x${height}`),true);
   assert.equal(await p.$eval('.screen [data-save-game]',el=>el.innerText.trim()),label);
   // The button comes up where the chip was: a press of its own, not a double tap's second.
   await ownPress();
   const file=await saveFrom(p,'.screen [data-save-game]');
   assert.match(file.name,/^riichi-game-\d{4}-\d{2}-\d{2}-\d{6}\.mjai\.jsonl$/);
   assert.equal(file.text,whole.text+'\n');assert.equal(lines(file.text).at(-1).type,'end_game');
   await shot(p,`export-final-${width}x${height}`);noErrors(p);
  }
 });
 for(const [width,height] of [[320,568],[390,844],[844,390]])await check(`ura and final-hand results fit ${width}x${height}`,async()=>{
  for(const [label,snapshot] of [['ura',wins[1]],['final',final.after]]){
   const p=await open(snapshot,{width,height});
   // The final hand's sheet starts stepped aside on a phone, and is measured up.
   if(snapshot===final.after)await resultUp(p,`at ${width}x${height}`);
   const overflow=await p.evaluate(()=>({viewport:innerWidth,document:document.documentElement.scrollWidth,wide:[...document.querySelectorAll('*')].map(el=>{const r=el.getBoundingClientRect();return{tag:el.tagName,cls:el.className?.toString?.()??'',left:r.left,right:r.right,width:r.width,scroll:el.scrollWidth,client:el.clientWidth};}).filter(x=>x.right>innerWidth+1||x.left<-1||x.scroll>x.client+1).sort((a,b)=>Math.max(b.right-innerWidth,b.scroll-b.client)-Math.max(a.right-innerWidth,a.scroll-a.client)).slice(0,12)}));
   assert.ok(overflow.document<=overflow.viewport+1,JSON.stringify(overflow));
   assert.ok(await p.$$eval('.screen,.standings,.bonus-indicators',els=>els.every(el=>el.scrollWidth<=el.clientWidth+1)));
   // Saving the game as well as the hand takes no extra row over the result.
   const rows=await p.$$eval('.screen .buttons button',els=>new Set(els.filter(el=>el.getClientRects().length).map(el=>Math.round(el.getBoundingClientRect().top))).size);
   assert.ok(rows<=3,`${rows} rows of buttons`);
   await shot(p,`${label}-${width}x${height}`);noErrors(p);
  }
 });
}finally{
 release();await browser?.close();if(server.listening)await new Promise(done=>server.close(done));
 await report('full-review browser checks',resolve(output,'full-review-report.json'));
}
