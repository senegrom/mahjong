/** Deterministic interaction regressions on the production build and real WASM.
 * CI serves it at /mahjong/, just like Pages; screenshots are evidence, not
 * substitutes for behavioural assertions. No test hooks ship in the app.
 */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdir } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { browserChecks, launchChrome } from './browser-harness.mjs';
import { createFixtureHandler } from './static-fixture-server.mjs';
import init, { Game } from '../src/wasm/riichi.js';
import { MatchSession, SAVE_KEY, SETTINGS_KEY } from '../src/lib/session.js';
import { heldSafeCount, callLabel } from '../src/lib/ui.js';
import { SEAT_NAMES, tileWords } from '../src/lib/tiles.js';
await init({module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url))});
const web = fileURLToPath(new URL('../', import.meta.url));
const output = resolve(web, 'test-results');
await mkdir(output, {recursive:true});
const server = createServer(createFixtureHandler({ root: resolve(web, 'dist'), headers: { 'Cache-Control': 'no-store' } }));
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const url = `http://127.0.0.1:${server.address().port}/mahjong/`;
const browser = await launchChrome({ protocolTimeout: 30000 });
const { check, contexts, report } = browserChecks();
const problems = new WeakMap();

function make(seed=369,difficulty='club') { const match=new MatchSession(Game, seed, difficulty, { formerClub: true }); match.advance(false); return match; }
function step(match,choice) { match.apply({type:'choose',kind:choice.kind,tile:choice.tile}); match.advance(false); }
function chooseSimple(match) {
  const choices=match.choices;
  return choices.find(c=>c.kind==='ron'||c.kind==='tsumo') ?? choices.find(c=>c.kind==='pass')
    ?? choices.find(c=>c.kind==='discard' && c.tile===match.view.seats[0].drawn) ?? choices.find(c=>c.kind==='discard') ?? choices[0];
}
function findFixture(predicate, policy=chooseSimple) {
  for(let seed=1;seed<=70;seed++) {
    const match=make(seed);
    for(let n=0;n<80;n++) {
      if(predicate(match)) { const snapshot=match.snapshot(); match.dispose(); return snapshot; }
      if(match.view.phase==='over') break;
      step(match,policy(match));
    }
    match.dispose();
  }
  throw new Error('Could not find bounded deterministic fixture');
}
const duplicate=make();
const original=JSON.parse(readFileSync(new URL('../tests/fixtures/duplicate-indicators.json',import.meta.url)));
for(const action of original.actions) step(duplicate,action);
const duplicateSave=duplicate.snapshot(); duplicate.dispose();
const initialMatch=make(11); const initial=initialMatch.snapshot(); initialMatch.dispose();
const callSave=findFixture(m=>m.view.phase==='call'&&m.choices.some(c=>c.kind==='pon'||c.kind==='chii'));
const safeSave=findFixture(m=>heldSafeCount(m.view)>0 && m.view.safe.length!==heldSafeCount(m.view));
const endSave=findFixture(m=>m.view.phase==='over');
const wonSave=findFixture(m=>m.view.phase==='over'&&m.view.outcome.kind!=='draw');
// An exhaustive draw where two opponents or more were waiting, and the last
// turn before it.
const atDraw=m=>m.view.phase==='over'&&m.view.outcome.kind==='draw'&&m.view.outcome.tenpai.filter(seat=>seat!==m.view.seats[0].seat).length>=2;
const drawSave=findFixture(atDraw);
const beforeDrawSave=findFixture(m=>{
  if(m.view.phase==='over') return false;
  const next=MatchSession.restore(Game,JSON.stringify(m.snapshot()));
  try { step(next,chooseSimple(next)); return atDraw(next); } finally { next.dispose(); }
});
const dormant=make(1,'neural'); const neuralSave=dormant.snapshot(); dormant.dispose();

function chooseOpen(match) {
  const c=match.choices;
  return c.find(c=>c.kind==='ron'||c.kind==='tsumo') ?? c.find(c=>['chii','pon','kan'].includes(c.kind))
    ?? c.find(c=>c.kind==='pass') ?? c.find(c=>c.kind==='discard') ?? c[0];
}
const lateSave=findFixture(m=>m.view.wall<=15,chooseOpen);
// Discards of every kind: from the draw, from the hand, and claimed.
const markedSave=findFixture(m=>{const all=m.view.seats.flatMap(s=>s.discards);return all.some(d=>d.claimed)&&all.some(d=>d.drawn&&!d.claimed)&&all.some(d=>!d.drawn&&!d.claimed);},chooseOpen);
const meldSave=findFixture(m=>m.view.seats.reduce((n,s)=>n+s.melds.length,0)>=3,chooseOpen);
const manyCallsSave=findFixture(m=>m.choices.filter(c=>c.kind!=='discard').length>=4,chooseOpen);
// A chii of two shapes, and Pass.
const twoChiiSave=findFixture(m=>m.view.phase==='call'&&m.choices.length===3&&m.choices.filter(c=>c.kind==='chii').length===2,chooseOpen);
// The player's own turn with nothing to call: late in a hand, and beside a called set.
const ownTurn=m=>m.view.phase==='act'&&m.view.seats[0].turn&&m.choices.every(c=>c.kind==='discard');
const lateTurnSave=findFixture(m=>ownTurn(m)&&m.view.seats[0].discards.length>=12);
const meldTurnSave=findFixture(m=>ownTurn(m)&&m.view.seats[0].melds.length>0&&m.view.seats[0].discards.length>=8,chooseOpen);
function completeSave(seed) {
  const m=make(seed,'beginner');
  for(let n=0;n<3500&&!m.over;n++) {
    if(m.engine.hand_is_over()) {m.apply({type:'next'});m.advance(false);}
    else { const c=m.choices;step(m,c.find(c=>c.kind==='ron'||c.kind==='tsumo')??c.find(c=>c.kind==='pass')??c.find(c=>c.kind==='discard')??c[0]); }
  }
  assert.ok(m.over);const snapshot=m.snapshot();m.dispose();return snapshot;
}
const tiedSave=completeSave(2);
const finalSave=completeSave(14);
const chii=make(1);for(const tile of ['9s','3m','8s','7p'])step(chii,{kind:'discard',tile});
const chiiSave=chii.snapshot();chii.dispose();
// The turn before that call: discarding the 7 circles there brings it.
const beforeCall=make(1);for(const tile of ['9s','3m','8s'])step(beforeCall,{kind:'discard',tile});
const beforeCallSave=beforeCall.snapshot();beforeCall.dispose();
const sharedCall=make(287,'neural');sharedCall.apply({type:'opponent',action:1});sharedCall.advance(false);
const sharedCallSave=sharedCall.snapshot();sharedCall.dispose();
// The player's own turn against Club, where throwing the tile in the hand's
// first place brings the turn straight back, with a tile in that place to
// throw: what the second press of a double click on it meets.
const firstThrown=m=>ownTurn(m)&&m.choices.some(c=>c.tile===m.view.seats[0].hand[0]);
const turnAgainSave=findFixture(m=>{
  if(!firstThrown(m)) return false;
  const next=MatchSession.restore(Game,JSON.stringify(m.snapshot()));
  try { step(next,{kind:'discard',tile:next.view.seats[0].hand[0]}); return firstThrown(next); } finally { next.dispose(); }
});
// A hand's end after which an opponent calls a pon before the player's first
// choice, as the one who had called a pon in the hand just ended.
const freshCallSave=(()=>{
  const m=make(474);
  try { for(let n=0;n<40&&m.view.phase!=='over';n++) step(m,chooseSimple(m)); assert.equal(m.view.phase,'over'); return m.snapshot(); } finally { m.dispose(); }
})();
// A finished hand at a Trained table, its opponents' moves each the first
// their mask opens, whose next deal asks a Trained opponent before the player.
const neuralEndSave=(()=>{
  for(let seed=1;seed<=40;seed++) {
    const m=make(seed,'neural');
    try {
      for(let n=0;n<600&&m.view.phase!=='over';n++) {
        if(m.engine.needs_opponent_move()) { m.apply({type:'opponent',action:Array.from(m.engine.opponent_mask_mortal()).findIndex(Boolean)}); m.advance(false); }
        else step(m,chooseSimple(m));
      }
      if(m.view.phase!=='over'||m.over) continue;
      const dealt=MatchSession.restore(Game,JSON.stringify(m.snapshot()));
      try { dealt.apply({type:'next'}); dealt.advance(false); if(dealt.over||!dealt.engine.needs_opponent_move()) continue; } finally { dealt.dispose(); }
      return m.snapshot();
    } finally { m.dispose(); }
  }
  throw new Error('Could not find a Trained table whose next deal asks an opponent first');
})();

async function open(saved=initial, {width=1100,height=850,dark=false,confirm=false,shortcuts=true,mock=null,sharedContext=null}={}) {
  const context=sharedContext ?? await browser.createBrowserContext(); if(!sharedContext) contexts.push(context);
  const page=await context.newPage(); const errors=[]; problems.set(page, errors);
  page.on('pageerror',error=>errors.push(error.message));
  await page.setViewport({width,height,isMobile:width<500 || height<500,hasTouch:width<500 || height<500,deviceScaleFactor:1});
  await page.emulateMediaFeatures([{name:'prefers-color-scheme',value:dark?'dark':'light'},{name:'prefers-reduced-motion',value:'reduce'}]);
  await page.evaluateOnNewDocument((saveKey,settingsKey,saved,confirm,shortcuts)=>{
    if(!localStorage.getItem(settingsKey)) localStorage.setItem(settingsKey,JSON.stringify({version:1,difficulty:'club',hints:true,confirmDiscards:confirm,shortcuts}));
    if(!localStorage.getItem(saveKey)) localStorage.setItem(saveKey,JSON.stringify(saved));
  }, SAVE_KEY, SETTINGS_KEY, saved, confirm, shortcuts);
  if(mock) {
    // Fault-injection tests replace the worker's bytes; integrity-checked
    // offline assets are exercised separately by offline-check.mjs.
    await page.evaluateOnNewDocument(() => Object.defineProperty(navigator, 'serviceWorker', { value: undefined }));
    await page.setCacheEnabled(false);
    await page.setRequestInterception(true);
    page.on('request',request=>{
      if(request.url().includes('/assets/policy.worker-')) {
        // A move answered as the worker answers one it is sure of, all its
        // weight on it, so that nothing is asked again of the renamed game.
        const sure=pick=>`const a=${pick};self.postMessage({id:d.id,action:a,analysis:{action:a,weights:Array.from(d.mask,(_,i)=>Number(i===a))}});`;
        const text=mock.sharedCall ? `self.onmessage=({data:d})=>{${sure('d.mask[38]?38:d.mask.findIndex(Boolean)')}};`
          : mock.delay ? `self.onmessage=({data:d})=>setTimeout(()=>{${sure('d.mask.findIndex(Boolean)')}},${mock.delay});`
          : mock.fail ? 'self.onmessage=({data:d})=>self.postMessage({id:d.id,error:"Simulated network failure"});'
          : `self.onmessage=({data:d})=>{${sure('d.mask.findIndex(Boolean)')}};`;
        void request.respond({status:200,contentType:'text/javascript',body:text});
      } else void request.continue();
    });
  }
  await page.goto(url,{waitUntil:'networkidle0'});
  await page.waitForSelector('.hand');
  return page;
}
const saved=page=>page.evaluate(key=>JSON.parse(localStorage.getItem(key)),SAVE_KEY);
const ui=page=>page.evaluate(()=>({failure:document.querySelector('.failure')?.textContent ?? '',selected:document.querySelectorAll('.hand .selected').length,opponents:document.querySelector('select').value}));
// The whole page, or with fullPage false the screen as the player sees it.
async function shot(page,name,fullPage=true) { await page.screenshot({path:resolve(output,`${name}.png`),fullPage}); }
function noErrors(page) { assert.deepEqual(problems.get(page),[]); }
function contrast(a,b) {
  const luminance=s=>s.match(/[\d.]+/g).slice(0,3).map(Number).map(x=>x/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4).reduce((sum,x,i)=>sum+x*[.2126,.7152,.0722][i],0);
  const x=luminance(a),y=luminance(b);return(Math.max(x,y)+.05)/(Math.min(x,y)+.05);
}

try {
  await check('duplicate dora indicators render without duplicate keys',async()=>{
    const page=await open(duplicateSave);
    assert.equal(await page.$$eval('.indicators .tile',nodes=>nodes.length),2);
    assert.deepEqual(JSON.parse((await saved(page)).state)[0].dora_indicators,['7z','7z']);
    await shot(page,'duplicate-indicators'); noErrors(page);
  });
  await check('cancelled opponent change leaves game and selector unchanged',async()=>{
    const page=await open(duplicateSave); const before=await saved(page);
    page.once('dialog',dialog=>dialog.dismiss()); await page.select('select','beginner');
    assert.equal((await ui(page)).opponents,'club'); assert.deepEqual(await saved(page),before); noErrors(page);
  });
  await check('focused checkbox, browser modifiers and held keys cannot discard',async()=>{
    const page=await open(duplicateSave); await page.focus('.hand'); await page.keyboard.press('ArrowLeft');
    assert.equal((await ui(page)).selected,1);
    await page.click('.options summary'); const checkbox='.option-fields input[type=checkbox]';
    const before=await saved(page); await page.focus(checkbox); const checked=await page.$eval(checkbox,n=>n.checked);
    await page.keyboard.press('Space'); assert.equal(await page.$eval(checkbox,n=>n.checked),!checked);
    assert.deepEqual(await saved(page),before);
    await page.focus('.hand');
    await page.evaluate(()=>{
      const hand=document.querySelector('.hand');
      for(const modifiers of [{ctrlKey:true},{altKey:true},{metaKey:true},{repeat:true}]) hand.dispatchEvent(new KeyboardEvent('keydown',{key:'1',bubbles:true,cancelable:true,...modifiers}));
    });
    // A held key is taken from the browser only where the hand's keys act on
    // it: held to scroll the page or to move focus on, it still does.
    const cancelled=await page.evaluate(()=>['1','0','Enter',' ','r','t','ArrowDown','PageDown','Tab','a'].map(key=>{
      const event=new KeyboardEvent('keydown',{key,repeat:true,bubbles:true,cancelable:true});
      document.querySelector('.hand').dispatchEvent(event); return [key,event.defaultPrevented];
    }));
    assert.deepEqual(cancelled,[['1',true],['0',true],['Enter',true],[' ',true],['r',true],['t',true],['ArrowDown',false],['PageDown',false],['Tab',false],['a',false]]);
    assert.deepEqual(await saved(page),before); noErrors(page);
  });
  await check('keyboard marker clears after a synchronous Club turn',async()=>{
    const page=await open(duplicateSave); const count=(await saved(page)).commands.length;
    await page.focus('.hand'); await page.keyboard.press('ArrowLeft'); await page.keyboard.press('Enter');
    await page.waitForFunction((key,count)=>JSON.parse(localStorage.getItem(key)).commands.length>count,{},SAVE_KEY,count);
    assert.equal((await ui(page)).selected,0); noErrors(page);
  });
  // A double click as a mouse makes it: a press, about 150 ms, and a second
  // press at the same point, which the browser counts as the second of two.
  const middle=async(page,selector)=>{const box=await (await page.$(selector)).boundingBox();return [box.x+box.width/2,box.y+box.height/2];};
  const press=async(page,[x,y],clickCount=1)=>{await page.mouse.move(x,y);await page.mouse.down({clickCount});await page.mouse.up({clickCount});};
  const pause=ms=>new Promise(done=>setTimeout(done,ms));
  // What the player has chosen since the match held `from` commands: a tile, or a call's kind.
  const chosen=async(page,from)=>(await saved(page)).commands.slice(from).filter(c=>c.type==='choose').map(c=>c.tile??c.kind);
  const more=(page,count)=>page.waitForFunction((key,count)=>JSON.parse(localStorage.getItem(key)).commands.length>count,{},SAVE_KEY,count);
  // Enter pressed down on what has focus, and then again without being let
  // go: the browser's own repeat, a trusted keydown with repeat set, which
  // presses a focused button as the first did unless the page cancels it.
  // `ready` is awaited between the two, for the next decision to be there.
  // It cannot hang: a dialog the presses open (New game's confirmation) is
  // noted and dismissed, and the keys are let go whatever happens. It answers
  // every dialog's message, and a failure says where focus was.
  const focusedAt=page=>page.evaluate(()=>{const a=document.activeElement;return a?`${a.tagName.toLowerCase()}.${[...a.classList].join('.')} "${a.textContent.trim().slice(0,40)}"`:'nothing';});
  const holdEnter=async(page,ready,with_=[])=>{
    const dialogs=[],dismiss=dialog=>{dialogs.push(dialog.message());void dialog.dismiss();};
    page.on('dialog',dismiss);
    try{
      for(const key of with_)await page.keyboard.down(key);
      await page.keyboard.down('Enter');await ready();
      // The next keydown is listened for before it is sent, and read back
      // after: a listener still being set up as the key goes down, on a slow
      // machine, would wait for ever.
      await page.evaluate(()=>{window.nextKeyRepeat=new Promise(done=>addEventListener('keydown',event=>done(event.repeat),{once:true,capture:true}));});
      await page.keyboard.down('Enter');
      assert.equal(await page.evaluate(()=>Promise.race([window.nextKeyRepeat,new Promise(done=>setTimeout(()=>done('no keydown'),5000))])),true,'the second keydown is a repeat');
      await pause(300);
    }catch(error){
      error.message+=` (focus on ${await focusedAt(page).catch(()=>'?')}; dialogs ${JSON.stringify(dialogs)})`;
      throw error;
    }finally{
      await page.keyboard.up('Enter').catch(()=>{});for(const key of [...with_].reverse())await page.keyboard.up(key).catch(()=>{});
      page.off('dialog',dismiss);
    }
    return dialogs;
  };
  await check('Enter held down on a tile presses it once, whatever is held with it, with the keys on or off',async()=>{
    // With Select before discarding on, the first press selects the tile and
    // leaves it focused, and a second press on it throws it: the repeat lands
    // on the tile it pressed, and must throw nothing.
    for(const shortcuts of [true,false]) {
      const page=await open(turnAgainSave,{confirm:true,shortcuts}), before=(await saved(page)).commands.length, first='.hand button[data-hand-index="0"]', where=`with the keys ${shortcuts?'on':'off'}`;
      const tile=await page.$eval(first,n=>n.dataset.tile);
      await page.focus(first);
      const dialogs=await holdEnter(page,async()=>{await page.waitForSelector('.confirm-discard');await pause(150);},['Shift']);
      assert.equal((await saved(page)).commands.length,before,`the repeat throws nothing ${where}, focus on ${await focusedAt(page)}`);
      assert.deepEqual(dialogs,[],`and opens nothing ${where}`);
      assert.ok(await page.$('.confirm-discard'),`the tile stays selected ${where}`);
      // Pressed again, a press of its own, it is thrown.
      await page.focus(first); await page.keyboard.press('Enter'); await more(page,before);
      assert.deepEqual(await chosen(page,before),[tile],where); noErrors(page);
    }
  });
  await check('with the hand\'s keys off, a tile thrown by keyboard hands focus back to the hand as the turn comes back, and a click does not',async()=>{
    const page=await open(turnAgainSave,{shortcuts:false}), before=(await saved(page)).commands.length, first='.hand button[data-hand-index="0"]';
    const inHand=()=>page.evaluate(()=>document.querySelector('.hand').contains(document.activeElement));
    await page.focus(first); await page.keyboard.press('Enter');
    await more(page,before); await page.waitForSelector(`${first}:not(:disabled)`);
    await page.waitForFunction(()=>document.querySelector('.hand').contains(document.activeElement),{timeout:5000}).catch(()=>{});
    assert.equal(await inHand(),true,'focus is in the hand, not on the page');
    // Tab goes on to a tile from there, as the keyboard player expects.
    await page.keyboard.press('Tab');
    assert.ok(await page.evaluate(()=>document.activeElement?.matches('.hand button.tile')),'Tab reaches a tile');
    // A mouse's click leaves focus as the browser leaves it, as before.
    const next=(await saved(page)).commands.length;
    await page.click(first); await more(page,next); await page.waitForSelector(`${first}:not(:disabled)`); await pause(150);
    assert.equal(await inHand(),false,'a click is not followed into the hand');
    noErrors(page);
  });
  await check('a double click on a tile throws that tile, not the next turn\'s too',async()=>{
    const page=await open(turnAgainSave), before=(await saved(page)).commands.length, first='.hand button[data-hand-index="0"]';
    const at=await middle(page,first), thrown=await page.$eval(first,n=>n.dataset.tile);
    await press(page,at);
    // Club answers at once: the turn is back, with a tile to throw where the
    // pressed one was, before the second press lands.
    await more(page,before); await page.waitForSelector(`${first}:not(:disabled)`); await pause(150);
    const inPlace=await page.evaluate(([x,y])=>document.elementFromPoint(x,y)?.closest('.hand button.tile:not(:disabled)')?.dataset.tile,at);
    assert.ok(inPlace,'the second press lands on a tile that could be thrown');
    await press(page,at,2); await pause(300);
    assert.deepEqual(await chosen(page,before),[thrown],'the second press of the double click throws nothing');
    // A press of its own, on a tile of another kind, throws as any press does.
    const other=await page.$$eval('.hand button.tile:not(:disabled)',(tiles,taken)=>tiles.findLast(tile=>tile.dataset.tile!==taken).dataset.handIndex,inPlace);
    const next=`.hand button[data-hand-index="${other}"]`, second=await page.$eval(next,n=>n.dataset.tile);
    await press(page,await middle(page,next)); await more(page,before+1);
    assert.deepEqual(await chosen(page,before),[thrown,second]); noErrors(page);
  });
  await check('with Select before discarding on, a double click on a tile selects it and throws it, that one tile',async()=>{
    const page=await open(turnAgainSave,{confirm:true}), before=(await saved(page)).commands.length, first='.hand button[data-hand-index="0"]';
    const at=await middle(page,first), tile=await page.$eval(first,n=>n.dataset.tile);
    await press(page,at); await page.waitForSelector('.confirm-discard');
    assert.equal((await saved(page)).commands.length,before,'the first press only selects');
    await pause(150); await press(page,at,2);
    await more(page,before); await page.waitForSelector(`${first}:not(:disabled)`); await pause(300);
    assert.deepEqual(await chosen(page,before),[tile]); assert.equal(await page.$('.confirm-discard'),null); noErrors(page);
  });
  // The line over the hand takes a second row while a tile is selected, and the page moves with it, and back. A row further
  // down at every turn, the page took the hand under the bar of a phone held sideways, and that line before it.
  await check('a tile selected and thrown, or let go of, leaves the hand in its place on a phone\'s screen, and a hand under the bar is out from under it as the turn comes',async()=>{
    const first='.hand button[data-hand-index="0"]';let grew=0;
    const look=page=>page.evaluate(async()=>{
      await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
      const box=query=>document.querySelector(query).getBoundingClientRect();
      return {hand:box('.hand').top,line:box('.mine header').height,scrolled:scrollY,bar:box('.bar').bottom};
    });
    const select=async page=>{await page.touchscreen.tap(...await middle(page,first));await page.waitForSelector('.confirm-discard');};
    const throwIt=async page=>{
      const before=(await saved(page)).commands.length;
      await pause(400);await page.touchscreen.tap(...await middle(page,first));await more(page,before);await page.waitForSelector(`${first}:not(:disabled)`);
    };
    // The last is a tall phone, on whose screen the page ends: it has no room of its own to move.
    for(const [width,height] of [[667,375],[740,360],[390,664],[320,568],[430,1100]]) {
      const page=await open(turnAgainSave,{width,height,confirm:true}),began=await look(page),where=`at ${width}x${height}`;
      const foot=()=>page.evaluate(()=>[document.querySelector('main').getBoundingClientRect().bottom<innerHeight,document.documentElement.scrollHeight-innerHeight]);
      if(height===1100)assert.deepEqual(await foot(),[true,0],`the page ends on the screen ${where}`);
      const stays=async(what,scrolled=null)=>{
        const now=await look(page);
        assert.ok(Math.abs(now.hand-began.hand)<=1&&(scrolled===null||Math.abs(now.scrolled-scrolled)<=1),`${what} ${where}: ${JSON.stringify(now)}, at first ${JSON.stringify(began)}`);return now;
      };
      await select(page);grew+=Number((await stays('selected')).line>began.line+10);
      const row=await page.$$eval('.confirm-discard > *',all=>all.map(el=>[el.localName,el.getBoundingClientRect().top]));
      assert.ok(row.length===2&&row.every(([name,top])=>name==='button'&&top===row[0][1]),`Discard and Cancel alone, in one row ${where}: ${JSON.stringify(row)}`);
      // Held sideways they take the prompt's line, which has said to select a tile.
      assert.equal(await page.$eval('.controls .prompt',el=>el.getBoundingClientRect().height>1),width<600,`the prompt is drawn ${where}`);
      await page.$eval('.confirm-discard button:last-child',button=>button.click());await page.waitForFunction(()=>!document.querySelector('.confirm-discard'));
      await stays('let go of',began.scrolled);
      await select(page);await throwIt(page);await stays('thrown',began.scrolled);noErrors(page);
      if(height===1100)assert.deepEqual(await foot(),[true,0],`and does again ${where}`);
      if(width<640) continue;
      // However the page got there, as by a call's buttons or by a finger. This early in a hand it is too short for that.
      const under=await open(turnAgainSave,{width,height,confirm:true});await under.addStyleTag({content:'main{padding-bottom:400px!important}'});
      await under.waitForFunction(()=>getComputedStyle(document.querySelector('main')).paddingBottom==='400px');
      await under.evaluate(()=>scrollBy(0,document.querySelector('.hand').getBoundingClientRect().top-document.querySelector('.bar').getBoundingClientRect().bottom+20));
      const covered=await look(under);assert.ok(covered.hand<covered.bar-10,`the hand is under the bar ${where}: ${JSON.stringify(covered)}`);
      await select(under);await throwIt(under);
      const now=await look(under);assert.ok(now.hand>=now.bar,`as the turn comes ${where}: ${JSON.stringify(now)}`);noErrors(under);
    }
    assert.ok(grew>=2,`the line over the hand took a second row at ${grew} sizes`);
  });
  await check('the confirmation\'s buttons hand focus on to the hand as they go, with the keys on or off',async()=>{
    for(const shortcuts of [true,false]) {
      const page=await open(turnAgainSave,{confirm:true,shortcuts}), first='.hand button[data-hand-index="0"]', where=`with the keys ${shortcuts?'on':'off'}`;
      const focused=()=>page.evaluate(()=>{const a=document.activeElement;return a===document.querySelector('.hand')?'the hand':!a||a===document.body?'the page':a.outerHTML.slice(0,60);});
      // Cancel, pressed by keyboard, goes with the panel.
      await page.click(first); await page.waitForSelector('.confirm-discard');
      await page.focus('.confirm-discard button:last-child'); await page.keyboard.press('Enter');
      await page.waitForFunction(()=>!document.querySelector('.confirm-discard'));
      assert.equal(await focused(),'the hand',`after Cancel ${where}`);
      // So does Discard, pressed by a mouse, which leaves focus on it.
      const before=(await saved(page)).commands.length;
      await page.click(first); await page.waitForSelector('.confirm-discard');
      await page.click('.confirm-discard .primary'); await more(page,before);
      await page.waitForSelector(`${first}:not(:disabled)`);
      assert.equal(await focused(),'the hand',`after Discard ${where}`);
      // A tile selected is the one announced as pressed, the arrows' marker never.
      await page.click(first);
      assert.deepEqual(await page.$$eval('.hand button.tile',tiles=>tiles.filter(tile=>tile.getAttribute('aria-pressed')==='true').map(tile=>tile.dataset.handIndex)),['0']);
      if(shortcuts) {
        await page.keyboard.press('Escape'); await page.focus('.hand'); await page.keyboard.press('ArrowLeft');
        assert.equal((await ui(page)).selected,1,'the marker is drawn');
        assert.equal(await page.$$eval('.hand button.tile',tiles=>tiles.filter(tile=>tile.getAttribute('aria-pressed')==='true').length),0,'and is not announced as pressed');
      }
      noErrors(page);
    }
  });
  await check('as a choice comes a screen reader is told once what the others threw and what was drawn, and a result is named by how the hand ended',async()=>{
    for(const [saved,call] of [[turnAgainSave,false],[beforeCallSave,true]]) {
      const page=await open(saved,{confirm:true}),match=MatchSession.restore(Game,JSON.stringify(saved));
      try {
        // Every text the line gets, as it gets it.
        await page.evaluate(()=>{const line=document.querySelector('.controls [role=status]');window.heard=[];
          new MutationObserver(()=>{const text=line.textContent.trim();if(text) window.heard.push(text);}).observe(line,{childList:true,characterData:true,subtree:true});});
        const heard=()=>page.evaluate(()=>window.heard.splice(0));
        const {hand:held,drawn}=match.view.seats[0],hand=[...held,drawn],index=call?hand.indexOf('7p'):0,before=match.events.length;
        step(match,{kind:'discard',tile:hand[index]});
        const now=match.view,me=SEAT_NAMES[now.seats[0].seat],last=call?-1:undefined;
        const thrown=match.events.slice(before).filter(line=>!line.startsWith(`${me} `)&&/ (discards|declares riichi on) the /.test(line));
        const news=thrown.slice(0,last).map(line=>`${line.split(' ')[0]}: ${/ the (.*)$/.exec(line)[1]}.`);
        assert.ok(thrown.length>(call?0:1),`${thrown.length} tiles were thrown meanwhile`);
        news.push(call?thrown.at(-1).replace(' discards ',' discarded '):`You drew the ${tileWords(now.seats[0].drawn)}.`);
        await page.focus(`.hand button[data-hand-index="${index}"]`);await page.keyboard.press('Enter');await page.keyboard.press('Enter');
        await page.waitForFunction(text=>window.heard.at(-1)===text,{timeout:5000},news.join(' ')).catch(()=>{});
        assert.deepEqual(await heard(),[`Selected: ${tileWords(hand[index])}`,news.join(' ')]);
        if(!call) {
          // A tile selected and let go again brings nothing back.
          await page.focus('.hand button[data-hand-index="1"]');await page.keyboard.press('Enter');await page.waitForSelector('.confirm-discard');
          await page.keyboard.press('Escape');await page.waitForFunction(()=>!document.querySelector('.confirm-discard'));
          assert.deepEqual(await heard(),[`Selected: ${tileWords(now.seats[0].hand[1])}`]);
        }
        noErrors(page);
      } finally { match.dispose(); }
    }
    const page=await open(endSave),ended=MatchSession.restore(Game,JSON.stringify(endSave));
    try {
      await page.waitForFunction(()=>document.activeElement?.matches('.screen'));
      assert.equal(await page.evaluate(()=>document.getElementById(document.activeElement.getAttribute('aria-labelledby'))?.textContent),ended.view.outcome.line);
      noErrors(page);
    } finally { ended.dispose(); }
  });
  for(const size of [{},{width:390,height:664}]) await check(`the first call of a new hand is shown and said, by a seat that ended the last one with the same set, and its word moves nothing${size.width?', on a phone':''}`,async()=>{
    const page=await open(freshCallSave,size),next=MatchSession.restore(Game,JSON.stringify(freshCallSave));
    try {
      const sets=()=>next.view.seats.map(seat=>seat.melds.map(set=>set.kind).join()),before=sets(),players=next.view.seats.map(seat=>seat.player);
      next.apply({type:'next'});next.advance(false);
      const at=sets().findIndex((kinds,index)=>index&&kinds);assert.ok(at>0,'an opponent calls before the player\'s first choice');
      assert.deepEqual([sets()[at],before[at],next.view.seats[at].player],['pon','pon',players[at]]);
      await page.evaluate(()=>{const lines=[...document.querySelectorAll('.board .seat [role=status]')],known=lines.map(line=>line.textContent);window.said=[];
        new MutationObserver(()=>lines.forEach((line,index)=>{if(line.textContent===known[index]) return;known[index]=line.textContent;if(known[index]) window.said.push(known[index]);}))
          .observe(document.querySelector('.board'),{childList:true,characterData:true,subtree:true});});
      await page.click('.screen .buttons .primary');
      await page.waitForFunction(()=>document.querySelector('.board .seat .called')?.textContent==='Pon',{timeout:2000}).catch(()=>assert.fail('no seat shows the call'));
      assert.deepEqual(await page.evaluate(()=>window.said),[`${SEAT_NAMES[next.view.seats[at].seat]} called pon`]);
      const seats=()=>page.$$eval('.board .seat',seats=>seats.map(seat=>seat.offsetHeight)),said=await seats();
      await page.waitForFunction(()=>!document.querySelector('.board .seat .called'),{timeout:8000});
      assert.deepEqual(await seats(),said,'as the word goes');noErrors(page);
    } finally { next.dispose(); }
  });
  await check('the second press of a double click answers no call, and a press of its own does',async()=>{
    const page=await open(callSave), before=(await saved(page)).commands.length, pass='.call-options [data-choice=pass]';
    const at=await middle(page,pass);
    await press(page,at,2); await pause(500);
    assert.equal((await saved(page)).commands.length,before,'the second press of a double click is let go');
    await press(page,at); await more(page,before);
    assert.deepEqual(await chosen(page,before),['pass']); noErrors(page);
  });
  await check('two quick taps that each count as one, as on an iPhone, make one move',async()=>{
    const page=await open(turnAgainSave), before=(await saved(page)).commands.length;
    // From within the page: the second lands as soon as the turn is back, and says it came 180 ms after the first, however slow the machine.
    const taps=await page.evaluate(async (first,key,before)=>{
      const box=document.querySelector(first).getBoundingClientRect(),x=box.left+box.width/2,y=box.top+box.height/2,taps=[];
      const tap=when=>{const at=document.elementFromPoint(x,y).closest('button.tile'),click=new MouseEvent('click',{bubbles:true,cancelable:true,view:window,detail:1,clientX:x,clientY:y});
        taps.push(at.dataset.tile);Object.defineProperty(click,'timeStamp',{value:when});at.dispatchEvent(click);};
      const began=performance.now();tap(began);
      while(!(JSON.parse(localStorage.getItem(key)).commands.length>before&&document.querySelector(`${first}:not(:disabled)`))) await new Promise(done=>setTimeout(done,2));
      tap(began+180);return taps;
    },'.hand button[data-hand-index="0"]',SAVE_KEY,before);
    await pause(500);
    assert.equal(taps.length,2);assert.deepEqual(await chosen(page,before),taps.slice(0,1),'the second tap throws nothing');noErrors(page);
  });
  await check('Enter held down on a call answers it once',async()=>{
    const page=await open(callSave), before=(await saved(page)).commands.length, pass='.call-options [data-choice=pass]';
    await page.focus(pass);
    const dialogs=await holdEnter(page,async()=>{await more(page,before);await pause(150);});
    assert.deepEqual(await chosen(page,before),['pass'],`the repeat answers nothing more, focus on ${await focusedAt(page)}`);
    assert.deepEqual(dialogs,[],'and opens nothing, wherever focus went'); noErrors(page);
  });
  await check('Enter held down on any button presses it once: New game asks once',async()=>{
    const page=await open(turnAgainSave), seed=(await saved(page)).seed;
    // A match under way, so that New game asks before it deals.
    const before=(await saved(page)).commands.length;
    await page.click('.hand button[data-hand-index="0"]'); await more(page,before);
    await page.waitForSelector('.hand button[data-hand-index="0"]:not(:disabled)');
    await page.focus('.restart');
    const dialogs=await holdEnter(page,()=>pause(150));
    assert.equal(dialogs.length,1,`one confirmation, not one at every repeat: ${JSON.stringify(dialogs)}`);
    assert.equal((await saved(page)).seed,seed,'dismissed, it dealt nothing'); noErrors(page);
  });
  await check('a deal whose first Trained move fails lets go of the hand\'s review, and the next result offers its own',async()=>{
    const page=await open(neuralEndSave,{mock:{fail:true}});
    await page.waitForSelector('.screen .quiet'); await page.click('.screen .quiet'); await page.waitForSelector('.review');
    await page.click('.screen .primary'); await page.waitForSelector('.recovery-actions');
    assert.equal((await saved(page)).commands.at(-1).type,'next','the next hand was dealt before its first opponent failed');
    await page.$$eval('.recovery-actions button',n=>n.find(button=>button.textContent==='Continue with Club opponents').click());
    // Played on against Club to that hand's result.
    for(let move=0;move<90&&!await page.$('.screen');move++) {
      await page.waitForFunction(()=>document.querySelector('.screen, .hand button:not(:disabled), .call-options button:not(:disabled)'),{timeout:30000});
      if(await page.$('.screen')) break;
      const count=(await saved(page)).commands.length;
      await page.evaluate(()=>(document.querySelector('.call-options [data-choice=ron]:not(:disabled), .call-options [data-choice=tsumo]:not(:disabled), .call-options [data-choice=pass]:not(:disabled)')
        ??document.querySelector('.hand button:not(:disabled)')).click());
      await more(page,count);
    }
    await page.waitForSelector('.screen');
    assert.equal(await page.$('.review'),null,'the review of the hand before is gone');
    assert.match(await page.$eval('.screen .quiet',n=>n.textContent),/^View table/); noErrors(page);
  });
  await check('match state and preferences survive a real page reload',async()=>{
    const page=await open(initial,{confirm:true}); await page.click('.options summary');
    await page.$eval('.option-fields input',n=>n.click());
    const tile=await page.$('.hand button:not(:disabled)'); await tile.click();
    assert.equal((await saved(page)).commands.length,0,'First tap only selects');
    await page.click('.confirm-discard .primary');
    await page.waitForFunction(key=>JSON.parse(localStorage.getItem(key)).commands.length===1,{},SAVE_KEY);
    const before=await saved(page); assert.equal(before.commands.length,1);
    await page.reload({waitUntil:'networkidle0'}); await page.waitForSelector('.hand');
    assert.deepEqual(await saved(page),before);
    assert.equal(await page.$eval('.option-fields input',n=>n.checked),false);
    assert.equal(await page.$$eval('.option-fields input',n=>n[1].checked),true);
    noErrors(page);
  });
  await check('unfinished match requires confirmation between hands',async()=>{
    const page=await open(endSave); const before=await saved(page); let prompted=false;
    page.once('dialog',dialog=>{prompted=true;return dialog.dismiss();}); await page.click('.restart');
    assert.equal(prompted,true); assert.deepEqual(await saved(page),before);
    await page.click('.screen .primary'); await page.waitForFunction(key=>JSON.parse(localStorage.getItem(key)).commands.at(-1).type==='next',{},SAVE_KEY);
    const next=await saved(page); await page.reload({waitUntil:'networkidle0'}); await page.waitForSelector('.hand');
    assert.deepEqual(await saved(page),next); noErrors(page);
  });
  await check('trained errors allow a fresh retry without relabelling the match',async()=>{
    const mock={fail:true}; const page=await open(neuralSave,{mock});
    await page.waitForSelector('.recovery-actions'); assert.equal((await ui(page)).opponents,'neural');
    mock.fail=false; await page.click('.recovery-actions button');
    await page.waitForFunction(()=>!document.querySelector('.failure') && [...document.querySelectorAll('.hand button, .call-options button')].some(n=>!n.disabled));
    assert.ok((await saved(page)).commands.length>neuralSave.commands.length);
    assert.equal((await ui(page)).opponents,'neural'); noErrors(page);
  });
  await check('the ways on beside a failure hand focus on as they go, with the hand\'s keys off: a Retry that fails again to the new Retry, Club to the hand',async()=>{
    const page=await open(neuralSave,{mock:{fail:true},shortcuts:false});await page.waitForSelector('.recovery-actions');
    const press=async words=>{
      await page.evaluate(words=>{const button=[...document.querySelectorAll('.recovery-actions button')].find(n=>n.textContent.trim()===words);button.dataset.pressed='';button.focus();},words);
      await page.keyboard.press('Enter');
    };
    const lands=ready=>page.waitForFunction(ready,{timeout:10000}).catch(async()=>assert.fail(`focus is on ${await focusedAt(page)}`));
    await press('Retry trained opponent');
    await lands(()=>{const at=document.activeElement;return at?.textContent.trim()==='Retry trained opponent'&&!('pressed' in at.dataset);});
    await press('Continue with Club opponents');
    await lands(()=>!document.querySelector('.failure')&&document.querySelector('.hand').contains(document.activeElement));noErrors(page);
  });
  await check('restarting during a pending trained answer cannot mutate the replacement match',async()=>{
    const page=await open(neuralSave,{mock:{delay:1800}});
    page.on('dialog',dialog=>dialog.accept());
    await page.select('select','club');
    await page.waitForFunction(()=>document.querySelector('select').value==='club' && !document.querySelector('.failure'));
    const before=await saved(page); assert.notEqual(before.seed,neuralSave.seed);
    await new Promise(resolve=>setTimeout(resolve,2200));
    assert.deepEqual(await saved(page),before); assert.equal((await ui(page)).failure,''); noErrors(page);
  });
  await check('Club recovery continues and reloads the same neural-origin match',async()=>{
    const page=await open(neuralSave,{mock:{fail:true}}); await page.waitForSelector('.recovery-actions');
    await page.$$eval('.recovery-actions button',n=>n.find(button=>button.textContent==='Continue with Club opponents').click());
    await page.waitForFunction(()=>document.querySelector('select').value==='club'&&!document.querySelector('.failure'));
    const state=await saved(page); assert.equal(state.seed,neuralSave.seed); assert.equal(state.commands.at(-1).type,'club');
    await page.reload({waitUntil:'networkidle0'}); assert.deepEqual(await saved(page),state); noErrors(page);
  });
  await check('global dora stays marked after discarding the last held copy',async()=>{
    const page=await open(initial); await page.click('.hand button[data-tile="6z"]');
    await page.waitForFunction(key=>JSON.parse(localStorage.getItem(key)).commands.length===1,{},SAVE_KEY);
    assert.ok(await page.$('.own-discards [aria-label="green dragon, dora"]'));
    noErrors(page);
  });
  for(const dark of [false,true]) await check(`every discard row shows the engine's draw and claim marks (${dark?'dark':'light'})`,async()=>{
    const page=await open(markedSave,{dark}); const view=JSON.parse(markedSave.state)[0];
    // Both marks lie on one layer over the face: its shade, and its border
    // with a hairline of the theme's ivory inside it.
    const rows=selectors=>page.evaluate(selectors=>selectors.map(selector=>[...document.querySelector(selector).querySelectorAll('.tile')].map(tile=>{
      const layer=getComputedStyle(tile.querySelector('.face'),'::after'), marked=layer.content!=='none';
      return {claimed:tile.classList.contains('claimed'),drawn:tile.classList.contains('from-draw'),label:tile.getAttribute('aria-label'),
        opacity:getComputedStyle(tile).opacity,filter:getComputedStyle(tile.querySelector('.face')).filter,
        shade:marked?layer.backgroundColor:'none',border:marked&&layer.borderTopStyle!=='none'?`${layer.borderTopStyle} ${layer.borderTopColor}`:'none',
        line:marked?layer.boxShadow:'none'};
    })),selectors);
    const hairline=`${dark?'rgb(236, 229, 212)':'rgb(247, 242, 228)'} 0px 0px 0px 1px inset`;
    const expect=(shown,where)=>shown.forEach((row,seat)=>{
      assert.equal(row.length,view.seats[seat].discards.length,`${where} ${seat}`);
      row.forEach((tile,index)=>{
        const discard=view.seats[seat].discards[index];
        assert.deepEqual([tile.claimed,tile.drawn],[discard.claimed,discard.drawn],`${where} ${seat}: ${tile.label}`);
        assert.equal(tile.label.includes(', claimed'),discard.claimed); assert.equal(tile.label.includes('discarded from the draw'),discard.drawn);
        // The face stays solid; it is darker only when drawn and bordered only when claimed.
        assert.equal(tile.opacity,'1',tile.label); assert.equal(tile.filter,'none',tile.label);
        assert.equal(tile.shade,discard.drawn?'rgba(0, 0, 0, 0.28)':discard.claimed?'rgba(0, 0, 0, 0)':'none',tile.label);
        assert.equal(tile.border,discard.claimed?'solid rgb(14, 110, 51)':'none',tile.label);
        assert.equal(tile.line,discard.claimed?hairline:'none',tile.label);
      });
    });
    // The seats in the view's order: you, then right, opposite and left.
    expect(await rows(['.own-discards .pool','.place.right .pool','.place.across .pool','.place.left .pool']),'table');
    // The border stands out from the felt it lies on: the pixel just inside
    // each claimed tile's edge against the felt just left of its row.
    const spots=await page.evaluate(()=>[...document.querySelectorAll('.place .tile.claimed, .own-discards .tile.claimed')].map(tile=>{
      const box=tile.getBoundingClientRect(), row=tile.closest('.pool').getBoundingClientRect(), y=box.top+scrollY+box.height/2;
      return [[box.left+1,y],[row.left-3,y]];
    }));
    assert.ok(spots.length,'the saved game has a claimed discard at the table');
    const colours=await page.evaluate(async(data,spots)=>{
      const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0)); const image=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
      const canvas=document.createElement('canvas'); canvas.width=image.width; canvas.height=image.height;
      const context=canvas.getContext('2d'); context.drawImage(image,0,0);
      return spots.map(pair=>pair.map(([x,y])=>`rgb(${[...context.getImageData(Math.floor(x),Math.floor(y),1,1).data.slice(0,3)]})`));
    },await page.screenshot({encoding:'base64',fullPage:true}),spots);
    // About 1.5 on the lightest felt, behind the seat opposite in the light
    // theme, and more in the dark one; a border in the felt's own green
    // would read close to 1.
    for(const [border,felt] of colours) assert.ok(contrast(border,felt)>=1.4,`the claimed border stands out from the felt: ${border} on ${felt}, ${contrast(border,felt).toFixed(2)}`);
    await page.click('.inspect');
    expect(await rows([1,2,3,4].map(n=>`.inspection-grid section:nth-child(${n}) .pool`)),'inspection');
    await shot(page,`discard-marks-${dark?'dark':'light'}`); noErrors(page);
  });
  await check('safe count and accessible tile text retain the riichi qualification',async()=>{
    const page=await open(safeSave); const view=JSON.parse(safeSave.state)[0];
    const text=await page.$eval('.safe-note',n=>n.textContent);
    assert.match(text,new RegExp(`^${heldSafeCount(view)} held`)); assert.match(text,/declared riichi/);
    const labels=await page.$$eval('.hand .safe',nodes=>nodes.map(n=>n.getAttribute('aria-label')));
    assert.equal(labels.length,heldSafeCount(view)); assert.ok(labels.every(text=>text.includes('not guaranteed against undeclared'))); noErrors(page);
  });
  await check('call decisions show the offered tile, discarder and meld previews',async()=>{
    const page=await open(callSave,{width:390,height:844}); const view=JSON.parse(callSave.state)[0];
    const text=await page.$eval('.call-stage',n=>n.textContent);
    assert.ok(text.toLowerCase().includes(view.pending_from));
    assert.ok(await page.$('.call-preview .tile'));
    const choice=JSON.parse(callSave.state)[1].find(c=>c.kind==='pon'||c.kind==='chii');
    assert.ok(await page.$(`button[aria-label="${callLabel(choice)}"]`));
    await shot(page,'phone-call'); noErrors(page);
  });
  for(const [width,height] of [[320,568],[375,667],[390,844],[568,320],[844,390],[1440,1000]]) {
    await check(`usable layout and no horizontal overflow at ${width}x${height}`,async()=>{
      const page=await open(initial,{width,height,confirm:width<500 || height<500});
      await page.evaluate(()=>window.scrollTo(0,0));
      const compact=width<=760||(width>=640&&height<=500);
      const layout=await page.evaluate(compact=>{
        const rect=selector=>document.querySelector(selector).getBoundingClientRect().toJSON();
        return {width:innerWidth,overflow:document.documentElement.scrollWidth,hand:rect('.hand'),controls:rect('.controls'),action:rect(compact?'.settings-trigger':'.restart')};
      },compact);
      await shot(page,`layout-${width}x${height}`);
      assert.ok(layout.overflow<=width+1,JSON.stringify(layout));
      if(width<500) assert.ok(layout.hand.bottom<=height && layout.controls.bottom<=height,`Hand below fold: ${JSON.stringify(layout)}`);
      if(width===844) assert.ok(layout.hand.top<height && layout.controls.top<height,JSON.stringify(layout));
      assert.ok(layout.action.height>=44);
      if(compact) await page.click('.settings-trigger');
      await page.click('.guide summary');
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Expanded help overflows');
      await page.click('.guide summary');
      if(compact) await page.click('.mobile-preferences-head button');
      await page.click('.inspect');
      assert.equal(await page.$eval('.table-dialog',n=>n.open),true); assert.equal(await page.$$eval('.inspection-grid section',n=>n.length),4);
      await page.keyboard.press('Escape'); assert.equal(await page.$eval('.table-dialog',n=>n.open),false); noErrors(page);
    });
  }
  // Held sideways, a phone's screen is short, and the game's bar stays at its
  // top over the page. When a call is offered, the player must see their whole
  // hand and every call button at once, below the bar, without scrolling:
  // where the page is as the call comes, after its own scroll to the call,
  // whether it was opened at the call, or scrolled to its top or its foot
  // before the discard that brought it, and with two or three chii shapes on
  // offer. On the player's own turn the whole hand is there at the top of the
  // page, where a game opens, late in a hand and beside a called set: the
  // discards and called sets lie under the hand and grow away from it. Under
  // 640 pixels wide the table comes first, and the hand further down.
  const seen=page=>page.evaluate(()=>{
    const box=n=>n.getBoundingClientRect().toJSON();
    return {bar:box(document.querySelector('.bar')),scrolled:scrollY,height:innerHeight,width:innerWidth,
      tiles:[...document.querySelectorAll('.hand .hand-tile')].map(box),buttons:[...document.querySelectorAll('.call-options button')].map(box)};
  });
  // What of the hand and the buttons lies off the screen or under the bar, in words.
  const hidden=(shown,where)=>[['hand tile',shown.tiles],['call button',shown.buttons]].flatMap(([what,boxes])=>boxes.flatMap((b,n)=>
    b.top<shown.bar.bottom-.5||b.bottom>shown.height+.5||b.left<-.5||b.right>shown.width+.5
      ?[`${where}, scrolled ${Math.round(shown.scrolled)}: ${what} ${n+1} spans ${Math.round(b.top)} to ${Math.round(b.bottom)}, the bar ends at ${Math.round(shown.bar.bottom)}`]:[]));
  // Once every transition and every animation that ends has ended, the
  // call's own scroll with them, and two frames have been drawn since.
  const still=page=>page.evaluate(async()=>{
    await Promise.allSettled(document.getAnimations().filter(a=>a.effect?.getComputedTiming().endTime!==Infinity).map(a=>a.finished));
    await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
  });
  const held=save=>{const me=JSON.parse(save.state)[0].seats[0];return me.hand.length+(me.drawn?1:0);};
  for(const [width,height] of [[844,390],[932,430],[568,320],[667,375],[740,360]]) {
    await check(`a call held sideways at ${width}x${height} shows the whole hand and every call button below the bar`,async()=>{
      const wrong=[];
      for(const [from,save] of [['opened',callSave],['top',beforeCallSave],['foot',beforeCallSave],['two chii shapes',twoChiiSave],['three chii shapes',manyCallsSave]]) {
        const page=await open(save,{width,height}), discarding=from==='top'||from==='foot';
        if(discarding) {
          await page.evaluate(top=>scrollTo(0,top?0:document.documentElement.scrollHeight),from==='top');
          // Pressed in the page, so that nothing scrolls it to the tile first.
          await page.$eval('.hand button[data-tile="7p"]',n=>n.click());
        }
        await page.waitForFunction(()=>document.querySelector('.call-stage')&&document.querySelector('.call-options button:not(:disabled)'));
        await still(page);
        const call=await seen(page);
        if(from==='opened') await shot(page,`call-${width}x${height}`,false);
        if(from==='three chii shapes') await shot(page,`call-many-${width}x${height}`,false);
        assert.equal(call.tiles.length,held(save)-(discarding?1:0),from);
        assert.equal(call.buttons.length,discarding?2:JSON.parse(save.state)[1].length,from);
        wrong.push(...hidden(call,from));
        noErrors(page);
      }
      assert.deepEqual(wrong,[]);
    });
    if(width>=640) await check(`the player's own turn held sideways at ${width}x${height} shows the whole hand at the top of the page`,async()=>{
      const wrong=[];
      for(const [when,save] of [['late in a hand',lateTurnSave],['beside a called set',meldTurnSave]]) {
        const page=await open(save,{width,height});
        await page.waitForSelector('.hand button:not(:disabled)');
        await page.evaluate(()=>scrollTo(0,0)); await still(page);
        const turn=await seen(page);
        if(save===lateTurnSave) await shot(page,`turn-${width}x${height}`,false);
        assert.equal(turn.tiles.length,held(save),when); assert.equal(turn.scrolled,0,when);
        wrong.push(...hidden(turn,when));
        noErrors(page);
      }
      assert.deepEqual(wrong,[]);
    });
  }
  await check('dark-mode result button contrast exceeds 4.5:1',async()=>{
    const page=await open(endSave,{width:390,height:844,dark:true});
    const colors=await page.$eval('.screen .primary',node=>{const style=getComputedStyle(node);return [style.color,style.backgroundColor];});
    const ratio=contrast(...colors); assert.ok(ratio>=4.5,`${ratio} ${colors}`);
    await shot(page,'phone-dark-result'); noErrors(page);
  });
  for(const [width,height] of [[390,844],[320,568],[1366,650]]) await check(`an exhaustive draw at ${width}x${height} lays every waiting hand open, in the result and at the table, and none before it`,async()=>{
    // What the page shows: the hands in the result, and each opponent's rack.
    const laidOpen=page=>page.evaluate(()=>{
      const tiles=el=>[...el.querySelectorAll('.tile')].map(tile=>tile.dataset.tile);
      return {
        result:[...document.querySelectorAll('.screen [data-open-hand]')].map(hand=>({seat:hand.dataset.openHand,waits:tiles(hand.querySelector('.waits')),
          hand:[...hand.querySelector('.tiles').children].filter(el=>el.matches('.tile')).map(tile=>tile.dataset.tile),
          rows:new Set([...hand.querySelector('.tiles').children].filter(el=>el.matches('.tile')).map(tile=>Math.round(tile.getBoundingClientRect().bottom))).size,
          sets:[...hand.querySelectorAll('.meld')].map(tiles)})),
        racks:Object.fromEntries([...document.querySelectorAll('.match-view .board [data-seat-hand]')].map(rack=>[rack.dataset.seatHand,tiles(rack)])),
        faceDown:document.querySelectorAll('.match-view .board .held').length,
        wide:document.documentElement.scrollWidth-innerWidth};
    });
    const match=MatchSession.restore(Game,JSON.stringify(drawSave));
    try {
      const hands=match.tenpaiHands,others=hands.filter(hand=>hand.seat!==match.view.seats[0].seat);
      const page=await open(drawSave,{width,height});await page.waitForSelector('.screen');
      const shown=await laidOpen(page);
      assert.deepEqual(shown.result.map(({seat,hand,waits})=>({seat,hand,waits})),hands.map(({seat,hand,waits})=>({seat,hand,waits})));
      assert.deepEqual(shown.result.map(hand=>hand.sets.map(set=>[...set].sort())),hands.map(hand=>hand.melds.map(meld=>[...meld.tiles].sort())));
      assert.ok(shown.result.every(hand=>hand.rows===1),`each hand's concealed tiles take one row: ${JSON.stringify(shown.result.map(hand=>hand.rows))}`);
      assert.deepEqual(shown.racks,Object.fromEntries(others.map(({seat,hand})=>[seat,hand])));
      assert.equal(shown.faceDown,3-others.length);assert.ok(shown.wide<=1,`${shown.wide} pixels too wide`);
      // The number under each tile of the hand counts what lies face up on the page, those hands too.
      const counted=await page.evaluate(()=>{
        const up=[...document.querySelectorAll('.match-view :is(.board, .mine) .tile[data-tile]:not(.claimed)')].filter(tile=>!tile.closest('.hint'));
        return [...document.querySelectorAll('.mine .hand .hand-tile')].map(held=>{const tile=held.querySelector('.tile').dataset.tile;
          return [tile,held.querySelector('.copy-count').textContent.trim(),String(4-up.filter(other=>other.dataset.tile===tile).length)];});
      });
      for(const [tile,said,left] of counted) assert.equal(said,left,`${tile} under the hand`);
      await shot(page,`exhaustive-draw-${width}x${height}`,false);noErrors(page);
      // On a phone the result steps aside for the table, the hands still up.
      if(width<761) { await page.click('.screen .quiet');await page.waitForSelector('.result-chip');assert.deepEqual((await laidOpen(page)).racks,shown.racks);
        await shot(page,`exhaustive-draw-table-${width}x${height}`,false); }
    } finally { match.dispose(); }
    const playing=await open(beforeDrawSave,{width,height});
    const before=await laidOpen(playing);
    assert.deepEqual([before.result,before.racks,before.faceDown],[[],{},3],'nobody\'s tiles are shown while the hand is played');noErrors(playing);
  });
  await check('history is expandable and keeps chronological event order',async()=>{
    const page=await open(duplicateSave); await page.click('.history summary');
    const actual=await page.$$eval('.log p',nodes=>nodes.map(n=>n.textContent));
    const match=MatchSession.restore(Game,JSON.stringify(duplicateSave)); assert.deepEqual(actual,match.events);match.dispose(); noErrors(page);
  });
  await check('mixed arrows and Shift+Tab discard the focused tile',async()=>{
    const page=await open(initial);await page.focus('.hand');await page.keyboard.press('ArrowLeft');
    await page.keyboard.down('Shift');await page.keyboard.press('Tab');await page.keyboard.up('Shift');
    const tile=await page.evaluate(()=>document.activeElement.dataset.tile);
    assert.ok(tile);assert.equal(await page.$eval('.hand .selected',n=>n.dataset.tile),tile);
    await page.keyboard.press('Enter');
    await page.waitForFunction(key=>JSON.parse(localStorage.getItem(key)).commands.length>0,{},SAVE_KEY);
    assert.equal((await saved(page)).commands.find(c=>c.type==='choose').tile,tile);noErrors(page);
  });
  await check('mouse selection after a keyboard marker follows the new focus',async()=>{
    const page=await open(initial,{confirm:true});await page.focus('.hand');await page.keyboard.press('ArrowLeft');
    const tile=await page.$eval('.hand button',n=>n.dataset.tile);await page.click('.hand button');
    assert.equal((await saved(page)).commands.length,0);await page.keyboard.press('Enter');
    await page.waitForFunction(key=>JSON.parse(localStorage.getItem(key)).commands.length>0,{},SAVE_KEY);
    assert.equal((await saved(page)).commands.find(c=>c.type==='choose').tile,tile);noErrors(page);
  });
  await check('Tab navigation clears a confirmation for a different tile',async()=>{
    const page=await open(initial,{confirm:true});await page.click('.hand button');
    await page.keyboard.press('Tab');const tile=await page.evaluate(()=>document.activeElement.dataset.tile);
    assert.ok(tile);assert.equal(await page.$('.confirm-discard'),null);
    // Select before discarding holds for the keys too: the first press selects.
    await page.keyboard.press('Enter');await page.waitForSelector('.confirm-discard');
    assert.equal(await page.$eval('.hand [aria-pressed=true]',n=>n.dataset.tile),tile);
    assert.equal((await saved(page)).commands.length,0,'nothing is thrown yet');
    await page.keyboard.press('Enter');
    await page.waitForFunction(key=>JSON.parse(localStorage.getItem(key)).commands.length>0,{},SAVE_KEY);
    assert.equal((await saved(page)).commands.find(c=>c.type==='choose').tile,tile);noErrors(page);
  });
  await check('human Pass in the browser still lets the trained opponent claim Chii',async()=>{
    const page=await open(sharedCallSave,{mock:{sharedCall:true}});await page.click('[data-choice=pass]');
    await page.waitForFunction(key=>JSON.parse(localStorage.getItem(key)).commands.some(c=>c.type==='opponent'&&c.action===38),{},SAVE_KEY);
    const snapshot=await saved(page);assert.ok(snapshot.commands.some(c=>c.type==='choose'&&c.kind==='pass'));
    const south=JSON.parse(snapshot.state)[0].seats.find(s=>s.seat==='south');
    assert.ok(south.melds.some(m=>m.kind==='chii'&&m.claimed_tile==='2m'));noErrors(page);
  });
  await check('with Select before discarding on, a digit selects its tile and a second press throws it',async()=>{
    const page=await open(turnAgainSave,{confirm:true}),before=(await saved(page)).commands.length;
    await page.focus('.hand');const tile=await page.$eval('.hand [data-hand-index="2"]',n=>n.dataset.tile);
    await page.keyboard.press('3');await page.waitForSelector('.confirm-discard');
    assert.deepEqual([await page.$eval('.hand [aria-pressed=true]',n=>n.dataset.handIndex),(await saved(page)).commands.length],['2',before]);
    await page.keyboard.press('3');await more(page,before);
    assert.deepEqual(await chosen(page,before),[tile]);noErrors(page);
  });
  await check('with the hand\'s keys off, Pass and Next hand pressed by keyboard hand focus to the hand, not the page',async()=>{
    const inHand=page=>page.waitForFunction(()=>document.querySelector('.hand')?.contains(document.activeElement),{timeout:5000}).then(()=>true,()=>false);
    const call=await open(callSave,{shortcuts:false});
    await call.focus('[data-choice=pass]');await call.keyboard.press('Enter');
    await call.waitForFunction(()=>!document.querySelector('[data-choice=pass]')||document.activeElement!==document.querySelector('[data-choice=pass]'));
    if(!await call.$('.screen')) assert.ok(await inHand(call),`Pass leaves focus on ${await focusedAt(call)}`);
    noErrors(call);
    const over=await open(endSave,{shortcuts:false});
    await over.focus('.screen .primary');await over.keyboard.press('Enter');
    await over.waitForFunction(()=>!document.querySelector('.screen'));
    assert.ok(await inHand(over),`Next hand leaves focus on ${await focusedAt(over)}`);noErrors(over);
    const ended=await open(finalSave,{shortcuts:false});
    await ended.focus('.standings .primary');await ended.keyboard.press('Enter');
    await ended.waitForFunction(()=>!document.querySelector('.standings'));
    assert.ok(await inHand(ended),`Play again leaves focus on ${await focusedAt(ended)}`);noErrors(ended);
  });
  await check('on a phone the result can be put aside for the table again after the hand\'s review has been opened',async()=>{
    const page=await open(endSave,{width:390,height:844}),aside=()=>page.$eval('.screen',n=>n.classList.contains('minimized'));
    await page.click('.screen .quiet');await page.waitForSelector('.result-chip');
    for(const time of ['first','second']) {
      await page.click('.result-chip');await page.waitForFunction(()=>!document.querySelector('.screen').classList.contains('minimized'));
      await page.$eval('.screen .aside',n=>n.scrollIntoView());await page.click('.screen .aside');await page.waitForSelector('.result-chip');
      assert.equal(await aside(),true,`the ${time} time`);
      assert.equal(await page.evaluate(()=>document.activeElement?.className.includes('result-chip')),true,'the chip that brings it back has focus');
    }
    noErrors(page);
  });
  await check('a save that cannot be opened offers New game beside the reason, and Play forgets the mode a link opened',async()=>{
    const page=await open({...initial,state:'no such position'},{width:390,height:844}).catch(()=>null);
    assert.equal(page,null,'no hand is drawn for it');
    const lost=contexts.at(-1),shown=(await lost.pages()).at(-1);
    await shown.waitForSelector('.failure .recovery-actions button');
    assert.match(await shown.$eval('.failure p',n=>n.textContent),/could not be restored.*New game/);
    await shown.focus('.failure .recovery-actions button');await shown.keyboard.press('Enter');await shown.waitForSelector('.hand');
    assert.equal(await shown.$('.failure'),null);
    await shown.waitForFunction(()=>document.querySelector('.hand')?.contains(document.activeElement),{timeout:5000})
      .catch(async()=>assert.fail(`New game leaves focus on ${await focusedAt(shown)}`));
    await shown.goto(`${url}?mode=watch`,{waitUntil:'domcontentloaded'});await shown.waitForSelector('.agent-watch');
    await shown.click('.game-modes button');await shown.waitForSelector('.hand');
    assert.equal(await shown.evaluate(()=>location.search),'','a reload would open Play');
  });
  await check('a result left behind by another window\'s move cannot be pressed, and says to reload beside its buttons',async()=>{
    const a=await open(endSave);const b=await open(endSave,{sharedContext:a.browserContext()});
    assert.deepEqual(await b.$$eval('.screen .buttons button',ns=>ns.map(n=>n.disabled)),[false,false,false,false,false]);
    const exported=()=>b.$eval('.game-export [data-save-game]',n=>[n.textContent.trim(),n.disabled]);
    assert.deepEqual(await exported(),['Save 1 finished hand',false]);
    // A button of the result has focus as the other window moves.
    await b.$eval('.screen .buttons .quiet',n=>n.focus());
    await a.bringToFront();await a.click('.screen .primary');
    await b.bringToFront();await b.waitForSelector('.save-conflict');
    assert.equal(await b.$eval('[data-result-failure]',n=>n.textContent.trim()),'Reload the latest match to continue here.');
    // All but View table, which on a phone puts the sheet aside.
    assert.deepEqual(await b.$$eval('.screen .buttons button',ns=>ns.map(n=>n.disabled)),[true,false,true,true,true]);
    // Disabled under it, the button hands focus on to the line that says to
    // reload, rather than letting it fall to the page.
    await b.waitForFunction(()=>document.activeElement?.matches('[data-result-failure]'),{timeout:5000}).catch(()=>{});
    assert.equal(await b.evaluate(()=>document.activeElement?.matches('[data-result-failure]')?'the line':document.activeElement===document.body?'the page':document.activeElement?.outerHTML.slice(0,80)),'the line');
    assert.deepEqual(await exported(),['Save 1 finished hand',true],'the hand is a finished one all the same');
    noErrors(a);noErrors(b);
  });
  // On a phone the alert that reloads lies under the result's sheet, a win's
  // at least: put aside, the sheet goes on to it.
  await check('on a phone a result left behind by another window\'s move can be put aside for the button that reloads the match',async()=>{
    const a=await open(wonSave,{width:390,height:664});const b=await open(wonSave,{width:390,height:664,sharedContext:a.browserContext()});
    const reload=()=>b.$eval('.save-conflict button',n=>{const r=n.getBoundingClientRect(),hit=document.elementFromPoint(r.left+r.width/2,r.top+r.height/2);
      return {inSight:hit===n,focused:document.activeElement===n};});
    await a.bringToFront();await a.$eval('.screen .primary',n=>n.click());
    await b.bringToFront();await b.waitForSelector('.save-conflict');
    assert.equal((await reload()).inSight,false,'the sheet lies over the alert');
    await b.tap('.screen .aside');await b.waitForSelector('.result-chip');
    await b.waitForFunction(()=>document.activeElement?.matches('.save-conflict button'),{timeout:5000}).catch(()=>{});
    assert.deepEqual(await reload(),{inSight:true,focused:true});
    await Promise.all([b.waitForNavigation({waitUntil:'networkidle0'}),b.tap('.save-conflict button')]);
    assert.deepEqual([await b.$('.save-conflict'),await b.$('.screen')],[null,null],'the next hand is on the table');
    noErrors(a);noErrors(b);
  });
  await check('final standings left behind by another window\'s new game hand focus from their pressed button to the line that says to reload',async()=>{
    const a=await open(finalSave);const b=await open(finalSave,{sharedContext:a.browserContext()});
    await b.waitForSelector('.standings [data-save-game]');
    await b.$eval('.standings [data-save-game]',n=>n.focus());
    await a.bringToFront();await a.click('.standings .primary');
    await b.bringToFront();await b.waitForSelector('.save-conflict');
    assert.equal(await b.$eval('[data-standings-failure]',n=>n.textContent.trim()),'Reload the latest match to continue here.');
    assert.ok(await b.$$eval('.standings .buttons button',ns=>ns.every(n=>n.disabled)),'the standings\' buttons cannot be pressed');
    await b.waitForFunction(()=>document.activeElement?.matches('[data-standings-failure]'),{timeout:5000}).catch(()=>{});
    assert.equal(await b.evaluate(()=>document.activeElement?.matches('[data-standings-failure]')?'the line':document.activeElement===document.body?'the page':document.activeElement?.outerHTML.slice(0,80)),'the line');
    noErrors(a);noErrors(b);
  });
  // The next game takes the finished one's place in storage, so its review,
  // open here, could not be had again.
  await check('a whole game\'s review stays open when another window deals the next game, and steps on until it is closed',async()=>{
    const a=await open(finalSave);const b=await open(finalSave,{sharedContext:a.browserContext()});
    await b.click('.standings [data-review-game]');await b.waitForSelector('[data-game-review]');
    await a.bringToFront();await a.click('.standings .primary');
    await b.bringToFront();await b.waitForSelector('.save-conflict');
    const step=()=>b.$eval('[data-steps]',n=>n.textContent.replace(/\s+/g,' ').trim()),before=await step();
    await b.click('[data-steps] [data-next]');await b.waitForFunction(before=>document.querySelector('[data-steps]').textContent.replace(/\s+/g,' ').trim()!==before,{timeout:5000},before);
    await b.click('[data-close-review]');await b.waitForFunction(()=>!document.querySelector('[data-game-review]'));
    await b.waitForFunction(()=>document.activeElement?.matches('[data-standings-failure]'),{timeout:5000}).catch(async()=>assert.fail(`closing it leaves focus on ${await focusedAt(b)}`));
    assert.equal(await b.$eval('.standings [data-review-game]',n=>n.disabled),true);
    noErrors(a);noErrors(b);
  });
  await check('two real tabs cannot roll back progress on pagehide; reload resumes latest',async()=>{
    const a=await open(initial);const b=await open(initial,{sharedContext:a.browserContext()});
    await b.focus('.hand button:not(:disabled)');
    await a.bringToFront();await a.click('.hand button:not(:disabled)');
    await b.bringToFront();await b.waitForSelector('.save-conflict');
    // The tile that had focus is disabled with the rest: the way on takes it.
    await b.waitForFunction(()=>document.activeElement?.matches('.save-conflict button'),{timeout:5000}).catch(async()=>assert.fail(`focus is on ${await focusedAt(b)}`));
    const current=await saved(a);assert.equal(current.commands.length,1);
    assert.equal(await b.$$eval('.hand button:not(:disabled)',n=>n.length),0);
    await b.evaluate(()=>window.dispatchEvent(new PageTransitionEvent('pagehide')));
    assert.deepEqual(await saved(b),current,'A stale pagehide must never rewrite the newer record');
    await Promise.all([b.waitForNavigation({waitUntil:'networkidle0'}),b.click('.save-conflict button')]);
    assert.deepEqual(await saved(b),current);assert.equal(await b.$('.save-conflict'),null);
    await b.click('.hand button:not(:disabled)');await a.bringToFront();await a.waitForSelector('.save-conflict');
    assert.equal((await saved(b)).commands.length,2);noErrors(a);noErrors(b);
  });
  await check('simultaneous tab moves have one writer, not two accepted saves',async()=>{
    const a=await open(initial);const b=await open(initial,{sharedContext:a.browserContext()});
    await Promise.all([a.evaluate(()=>document.querySelector('.hand button:not(:disabled)').click()),b.evaluate(()=>document.querySelector('.hand button:not(:disabled)')?.click())]);
    // A loaded machine can take far longer than a moment to grant the save
    // lock, so each tab has until a deadline to settle: stopped by the
    // conflict, or offering its next move once its own has been saved. The
    // wait watches the page for changes, which a tab behind the other still
    // makes, rather than animation frames, which it may not get.
    const settled=page=>page.waitForFunction(()=>document.querySelector('.save-conflict, .screen, .hand button:not(:disabled), .call-options button:not(:disabled)'),{polling:'mutation',timeout:30000});
    await Promise.all([settled(a),settled(b)]);
    assert.equal((await saved(a)).commands.length,1);
    assert.equal((await a.$('.save-conflict')?1:0)+(await b.$('.save-conflict')?1:0),1);
    noErrors(a);noErrors(b);
  });
  await check('the panel of an opponent that failed goes as another window takes the match on',async()=>{
    const b=await open(neuralSave,{mock:{fail:true}});await b.waitForSelector('.recovery-actions');
    const a=await open(neuralSave,{mock:{},sharedContext:b.browserContext()});
    await b.bringToFront();await b.waitForSelector('.save-conflict');
    assert.equal(await b.$('.failure'),null,'no button of it could be pressed');
    assert.match(await b.$eval('.prompt',n=>n.textContent),/Reload the latest match|Another window is playing/);
    noErrors(a);noErrors(b);
  });
  // The page as it starts where its rules engine, the only .wasm file it asks
  // for by itself, is answered by `engine` in the server's place.
  const starting=async(engine,before=()=>{})=>{
    const context=await browser.createBrowserContext();contexts.push(context);
    const page=await context.newPage(),errors=[];problems.set(page,errors);page.on('pageerror',error=>errors.push(error.message));
    await page.setViewport({width:390,height:844,isMobile:true,hasTouch:true});
    await page.evaluateOnNewDocument(settings=>{Object.defineProperty(navigator,'serviceWorker',{value:undefined});localStorage.setItem(settings,JSON.stringify({version:2,difficulty:'club'}));},SETTINGS_KEY);
    await page.evaluateOnNewDocument(before);
    await page.setRequestInterception(true);
    page.on('request',request=>{if(/riichi_bg[^/]*\.wasm$/.test(new URL(request.url()).pathname)) engine(request); else void request.continue();});
    await page.goto(url,{waitUntil:'domcontentloaded'});
    return page;
  };
  const notStarted=async page=>{await page.waitForSelector('.failure p',{timeout:30000});return page.$eval('.failure',n=>[n.querySelector('p').textContent,n.querySelector('button')?.textContent.trim()]);};
  await check('a rules engine that cannot be had, or that the browser cannot run, is said in words that help',async()=>{
    const gone=await starting(request=>void request.respond({status:200,contentType:'text/html',body:'<h1>Sign in</h1>'}));
    assert.deepEqual(await notStarted(gone),['The game could not finish loading: its rules engine could not be fetched from the site. Reconnect and reload to retry.','Reload to retry']);
    const locked=await starting(request=>void request.continue(),()=>{delete window.WebAssembly;});
    assert.deepEqual(await notStarted(locked),['This browser has WebAssembly switched off, and the game needs it. Lockdown Mode does that.','Reload to retry']);
    noErrors(gone);noErrors(locked);
  });
  await check('a rules engine still on its way a minute after the graphics is said to be, with Reload to retry, until it comes',async()=>{
    const held=[];
    // The page counts the minute by the second: here each takes twenty milliseconds.
    const page=await starting(request=>held.push(request),()=>{const real=window.setInterval;window.setInterval=(act,ms,...rest)=>real(act,ms===1000?20:ms,...rest);});
    assert.deepEqual(await notStarted(page),['The game could not finish loading: its rules engine has not arrived yet. Reconnect and reload to retry.','Reload to retry']);
    assert.equal(await page.$('.loading'),null);
    assert.ok(held.length>=1);
    for(const request of held)void request.continue();
    await page.waitForSelector('.hand',{timeout:30000});
    assert.equal(await page.$('.failure'),null,'the table came by itself, and the words went');
    noErrors(page);
  });
  await check('call decisions keep disabled hand artwork fully legible',async()=>{
    const page=await open(callSave,{width:390,height:844});
    const tiles=await page.$$eval('.hand button',ns=>ns.map(n=>({disabled:n.disabled,filter:getComputedStyle(n.querySelector('img')).filter})));
    assert.ok(tiles.length>0&&tiles.every(t=>t.disabled&&t.filter==='none'));await shot(page,'review2-call-readable');noErrors(page);
  });
  await check('Chii rotates the middle tile that was actually claimed',async()=>{
    const page=await open(chiiSave);await page.click('[data-choice=chii]');
    await page.waitForSelector('.my-melds .rotated');
    assert.match(await page.$eval('.my-melds .rotated',n=>n.getAttribute('aria-label')),/5 characters/);noErrors(page);
  });
  await check('completed match keeps the human panel and joint finishing labels',async()=>{
    const page=await open(finalSave,{width:390,height:844});
    assert.equal(await page.$eval('.mine .score',n=>n.textContent),'27,400');
    assert.equal(await page.$eval('.standings tr.you td:nth-child(3)',n=>n.textContent),'27,400');noErrors(page);
    const tied=await open(tiedSave,{width:390,height:844});
    assert.equal(await tied.$$eval('.standings tbody tr',ns=>ns.filter(n=>n.querySelector('td').textContent==='Joint 3rd').length),2);
    await shot(tied,'review2-joint-standings');noErrors(tied);
  });
  for(const [name,fixture] of [['late-hand',lateSave],['multiple-melds',meldSave],['many-calls',manyCallsSave],['standings',tiedSave]]) {
    for(const [width,height] of [[320,568],[390,844],[568,320],[844,390]]) {
      await check(`${name}: no horizontal overflow at ${width}x${height}`,async()=>{
        const page=await open(fixture,{width,height,confirm:width<500});
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
        if(name==='standings') {
          const box=await page.$eval('.standings',n=>({scroll:n.scrollWidth,width:n.clientWidth}));
          assert.ok(box.scroll<=box.width+1,`Standings clip their result column: ${JSON.stringify(box)}`);
        }
        const buttons=await page.$$eval('.controls button',ns=>ns.map(n=>{const r=n.getBoundingClientRect();return {width:r.width,left:r.left,right:r.right};}));
        assert.ok(buttons.every(r=>r.left>=0&&r.right<=width+1),JSON.stringify(buttons));
        await shot(page,`review2-${name}-${width}x${height}`);noErrors(page);
        // With larger text a digit cut off would be another amount. A change of
        // style eases for a frame or two (app.css), so each size is measured
        // once nothing eases any more.
        if(name==='standings'&&width<=390) for(const text of ['150%','200%']) {
          await page.evaluate(text=>{document.documentElement.style.fontSize=text;},text);
          await page.waitForFunction(()=>!document.getAnimations().some(animation=>animation instanceof CSSTransition));
          assert.deepEqual(await page.$$eval('.standings td.number',ns=>ns.filter(n=>{
            const words=document.createRange();words.selectNodeContents(n);
            const said=words.getBoundingClientRect(),cell=n.getBoundingClientRect();
            return said.left<cell.left-1||said.right>cell.right+1||said.right>n.closest('.standings').getBoundingClientRect().right;
          }).map(n=>n.textContent)),[],`digits cut with the text at ${text}`);
        }
      });
    }
  }
} finally {
  await browser.close(); await new Promise(resolve=>server.close(resolve));
  await report('browser regressions', resolve(output,'ui-report.json'));
}
