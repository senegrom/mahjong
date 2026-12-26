import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { browserChecks, launchChrome, openPanel, ownPress, wordsContrast } from './browser-harness.mjs';
import { createFixtureHandler } from './static-fixture-server.mjs';
import init, { Game } from '../src/wasm/riichi.js';
import { MatchSession, SAVE_KEY, SETTINGS_KEY } from '../src/lib/session.js';
import { unseenTileCounts } from '../src/lib/ui.js';
import { MANIFEST } from '../src/lib/model-manifest.js';

await init({module_or_path:readFileSync(new URL('../src/wasm/riichi_bg.wasm',import.meta.url))});
const web=fileURLToPath(new URL('../',import.meta.url)),output=resolve(web,'test-results');
const server=createServer(createFixtureHandler({root:resolve(web,'dist')}));let browser;const {check,openContext,report}=browserChecks();
function opening(){const m=new MatchSession(Game, 81, 'club', { formerClub: true });try{m.advance(false);return {snapshot:m.snapshot(),view:m.view};}finally{m.dispose();}}
function calling(){const m=new MatchSession(Game, 1, 'club', { formerClub: true });try{m.advance(false);for(const [kind,tile] of [['discard','9s'],['discard','3m'],['discard','8s'],['discard','7p']]){m.apply({type:'choose',kind,tile});m.advance(false);}return m.snapshot();}finally{m.dispose();}}
function won(){const m=new MatchSession(Game, 16, 'club', { formerClub: true });try{m.advance(false);for(let n=0;n<240&&m.view.phase!=='over';n++){const c=m.choices;const q=c.find(x=>['ron','tsumo'].includes(x.kind))??c.find(x=>x.kind==='riichi')??c.find(x=>x.kind==='pass')??c.find(x=>x.kind==='discard'&&x.tile===m.view.seats[0].drawn)??c.find(x=>x.kind==='discard')??c[0];assert.ok(q);m.apply({type:'choose',kind:q.kind,tile:q.tile??null});m.advance(false);}assert.equal(m.view.phase,'over');return m.snapshot();}finally{m.dispose();}}
// The player's turn late in a hand, an opponent in riichi: its declared tile lies
// sideways in its row, a third wider than the others, and the centre says the bet.
function riichiTable(){
  for(let seed=1;seed<=200;seed++){
    const m=new MatchSession(Game, seed, 'club', { formerClub: true });
    try{
      m.advance(false);
      for(let n=0;n<90&&m.view.phase!=='over';n++){
        const mine=m.view.seats[0];
        if(m.view.phase==='act'&&mine.turn&&m.view.seats.slice(1).some(seat=>seat.discards.length>=7&&seat.discards.some(discard=>discard.riichi)))return m.snapshot();
        const c=m.choices;
        const q=c.find(x=>['ron','tsumo'].includes(x.kind))??c.find(x=>x.kind==='pass')??c.find(x=>x.kind==='discard'&&x.tile===mine.drawn)??c.find(x=>x.kind==='discard')??c[0];
        m.apply({type:'choose',kind:q.kind,tile:q.tile??null});m.advance(false);
      }
    }finally{m.dispose();}
  }
  throw new Error('No table with an opponent in riichi was found');
}
// A match whose first move is a Trained opponent's.
function trainedTable(){const m=new MatchSession(Game, 1, 'neural', { formerClub: true });try{m.advance(false);return m.snapshot();}finally{m.dispose();}}
const start=opening(),call=calling(),result=won(),riichi=riichiTable(),trained=trainedTable();
// The opponents' worker answers every question with a failure, so the page shows its recovery panel.
const failingWorker=theme=>async p=>{
  await p.emulateMediaFeatures([{name:'prefers-color-scheme',value:theme},{name:'prefers-reduced-motion',value:'reduce'}]);
  await p.setRequestInterception(true);
  p.on('request',request=>{
    if(request.url().includes('/assets/policy.worker-'))void request.respond({status:200,contentType:'text/javascript',body:'self.onmessage=({data:d})=>self.postMessage({id:d.id,error:"Simulated network failure"});'});
    else void request.continue();
  });
};
// Trained AI on offer, its worker a stand-in sure of the last legal move, so
// that the player's own moves differ and are flagged. Nothing is downloaded.
const STAND_IN=`self.onmessage=({data:d})=>{if(d.cancel!=null)return;self.postMessage({id:d.id,progress:'network ready',ready:true});
const one=m=>{let a=-1;for(let i=0;i<m.length;i++)if(m[i])a=i;return{action:a,weights:Array.from(m,(v,i)=>Number(i===a))};};
if(d.count!=null){const w=d.mask.length/d.count,o=[];for(let k=0;k<d.count;k++)o.push(one(d.mask.slice(k*w,(k+1)*w)));self.postMessage({id:d.id,analyses:o});}
else{const r=one(d.mask);self.postMessage({id:d.id,action:r.action,analysis:{...r,value:.12,hands:null}});}};`;
const networkUrl=`${MANIFEST.origin}/${MANIFEST.object}`;
async function trainedReviews(p){
  await p.setRequestInterception(true);
  p.on('request',request=>{
    const url=request.url();
    const answer=url.includes('/assets/policy.worker-')?request.respond({status:200,contentType:'text/javascript',body:STAND_IN})
      :url===networkUrl&&request.method()==='HEAD'?request.respond({status:200,headers:{'Access-Control-Allow-Origin':'*'},body:''})
      :url===networkUrl?request.abort():request.continue();
    void answer.catch(()=>{});
  });
}
function contrast(a,b){
  const luminance=s=>s.match(/[\d.]+/g).slice(0,3).map(Number).map(x=>x/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4).reduce((sum,x,i)=>sum+x*[.2126,.7152,.0722][i],0);
  const x=luminance(a),y=luminance(b);return(Math.max(x,y)+.05)/(Math.min(x,y)+.05);
}
// A save the page wrote in format 6 at the result of North's mangan by self-draw, paid 4,000 by the dealer and 2,000 by each other player.
const selfDraw=JSON.parse(readFileSync(new URL('../tests/fixtures/format6-saves.json',import.meta.url))).selfDraw;
async function open(snapshot=start.snapshot,width=390,height=844,prepare=null){const p=await (await openContext(browser)).newPage();p.errors=[];p.on('pageerror',e=>p.errors.push(e.message));await p.setViewport({width,height,isMobile:width<600,hasTouch:width<600});await p.emulateMediaFeatures([{name:'prefers-reduced-motion',value:'reduce'}]);await p.evaluateOnNewDocument((key,settings,s)=>{Object.defineProperty(navigator,'serviceWorker',{value:undefined});localStorage.setItem(key,JSON.stringify(s));localStorage.setItem(settings,JSON.stringify({version:1,difficulty:'club',opponents:['club','club','club'],hints:true,confirmDiscards:true,shortcuts:true,tileFace:'classic',reviewAdviser:'club'}));},SAVE_KEY,SETTINGS_KEY,snapshot);if(prepare)await prepare(p);await p.goto(`http://127.0.0.1:${server.address().port}/mahjong/`,{waitUntil:'networkidle0'});await p.waitForSelector('.hand');return p;}
const shot=(p,name)=>p.screenshot({path:resolve(output,name+'.png'),fullPage:true});
try{await mkdir(output,{recursive:true});await new Promise(done=>server.listen(0,'127.0.0.1',done));browser=await launchChrome();
 await check('phone header keeps one round display and accessible game controls',async()=>{
  const p=await open();
  assert.equal(await p.$eval('.bar h1',el=>el.textContent),'Riichi');
  // Safari on an iPhone held sideways enlarges a wide block's words unless it is told not to.
  assert.deepEqual(await p.$$eval('html, .controls',els=>els.map(el=>getComputedStyle(el).textSizeAdjust)),['100%','100%']);
  assert.match(await p.$eval('.round-details',el=>el.textContent),/East 1[\s\S]*tiles left/);
  assert.equal(await p.$('.notice'),null,'restoring a match should not cover the table with a toast');
  assert.equal(await p.$eval('.opponents select',el=>el.disabled),false);
  // The native closed dialog hides its children without changing their own display property.
  assert.equal(await p.$eval('.settings-dialog',el=>el.open),false);
  assert.equal(await p.$eval('.preferences',el=>el.getClientRects().length),0);
  assert.notEqual(await p.$eval('.settings-trigger',el=>getComputedStyle(el).display),'none');
  assert.equal(await p.$eval('.restart',el=>getComputedStyle(el).display),'none');
  await shot(p,'polish-phone-header');
  await p.click('.inspect');
  await p.waitForSelector('.table-dialog[open]');
  await p.keyboard.press('Escape');
  await p.click('.settings-trigger');
  await p.waitForSelector('.settings-dialog[open]');
  assert.equal(await p.$eval('.settings-dialog',el=>el.matches(':modal')),true);
  assert.ok(await p.$eval('.preferences',el=>el.getClientRects().length>0));
  assert.ok(await p.$('.mobile-new-game'));
  await shot(p,'polish-phone-settings');
  assert.deepEqual(p.errors,[]);
 });
 await check('hint counts sit below every hand tile and exactly match public unseen copies',async()=>{const p=await open(),expected=unseenTileCounts(start.view);const rows=await p.$$eval('.hand .hand-tile',els=>els.map(el=>{const button=el.querySelector('button.tile'),tile=button.dataset.tile,count=el.querySelector('.copy-count'),a=button.getBoundingClientRect(),b=count.getBoundingClientRect();return{tile,count:Number(count.textContent.trim()),below:b.top>=a.bottom-0.5};}));assert.equal(rows.length,14);for(const row of rows){assert.equal(row.count,expected.get(row.tile));assert.equal(row.below,true,row.tile);}await p.click('.settings-trigger');await openPanel(p,'.options summary');await p.click('.option-fields input[type=checkbox]');await p.waitForFunction(()=>!document.querySelector('.copy-count'));assert.equal(await p.$('.copy-count'),null);await shot(p,'polish-phone-game');assert.deepEqual(p.errors,[]);});
 await check('nothing at the table is given a screen reader twice, as a name and as its description',async()=>{
  const p=await open(riichi,1366,650),client=await p.createCDPSession();
  const {nodes}=await client.send('Accessibility.getFullAXTree'),named=nodes.filter(node=>!node.ignored&&node.name?.value);
  assert.ok(named.filter(node=>node.role?.value==='button'&&/characters|circles|bamboo|wind|dragon/.test(node.name.value)).length>=13,'the hand is among them');
  assert.deepEqual(named.filter(node=>node.description?.value===node.name.value).map(node=>`${node.role.value} ${node.name.value}`),[]);
  assert.deepEqual(p.errors,[]);
 });
 await check('desktop table uses the expanded table surface and larger opponent zones',async()=>{const p=await open(start.snapshot,1440,1000);const box=await p.$eval('.board',el=>{const r=el.getBoundingClientRect(),s=getComputedStyle(el);return{w:r.width,h:r.height,bg:s.backgroundImage,radius:s.borderRadius};});assert.ok(box.w>1000);assert.ok(box.h>=380);assert.notEqual(box.bg,'none');assert.ok(parseFloat(box.radius)>=20);await shot(p,'polish-desktop-table');assert.deepEqual(p.errors,[]);});
 await check('call window presents the discard as a staged event before choices',async()=>{const p=await open(call);await p.waitForSelector('.call-stage');assert.match(await p.$eval('.call-stage',el=>el.textContent),/discarded/i);const tile=await p.$eval('.call-stage .tile',el=>el.getBoundingClientRect().width);assert.ok(tile>=40);assert.ok(await p.$('.call-options'));await shot(p,'polish-phone-call');assert.deepEqual(p.errors,[]);});
 await check('phone result is a fixed bottom sheet with hero value and can reveal the table',async()=>{const p=await open(result);await p.waitForSelector('.screen');const state=await p.$eval('.screen',el=>({position:getComputedStyle(el).position,maxHeight:getComputedStyle(el).maxHeight,bottom:el.getBoundingClientRect().bottom,hero:el.querySelector('.hero-score')?.textContent,buttons:getComputedStyle(el.querySelector('.buttons')).position}));assert.equal(state.position,'fixed');assert.ok(state.bottom<=845&&state.bottom>=842);assert.match(state.hero,/Ron|Tsumo/);assert.equal(state.buttons,'sticky');assert.deepEqual(await p.$eval('.screen .buttons',el=>{const style=getComputedStyle(el);return[style.paddingTop,/ 10px\)$/.test(style.backgroundImage)];}),['10px',true],'the row is solid from the buttons down');const review=await p.$('.screen .quiet');if(review){await review.click();await p.waitForSelector('.result-chip');assert.equal(await p.$eval('.screen',el=>getComputedStyle(el).display),'none');await p.click('.result-chip');assert.notEqual(await p.$eval('.screen',el=>getComputedStyle(el).display),'none');}await shot(p,'polish-phone-result');assert.deepEqual(p.errors,[]);});
 await check('a self-drawn win is headlined by what the hand is worth, not by its first payment',async()=>{
  const p=await open(selfDraw);await p.waitForSelector('.screen .hero-score');
  const hero=await p.$eval('.screen .hero-score',el=>({value:el.querySelector('b').textContent.trim(),label:el.getAttribute('aria-label')}));
  // The headline once read 4,000, the dealer's share alone.
  assert.deepEqual(hero,{value:'2,000 / 4,000',label:'North Tsumo, mangan, 2,000 / 4,000'});
  await shot(p,'polish-phone-tsumo');assert.deepEqual(p.errors,[]);
 });
 await check('a wide window too short for the table around its centre has the dense table, and the whole hand on its first screen',async()=>{
  // A 1366 by 768 laptop's browser is some 650 pixels high and a 1280 by 720
  // one's 600. With the opponents around the centre the hand lay under the
  // screen there as the turn began.
  for(const [width,height] of [[1366,650],[1280,600],[1536,730]]){
    for(const [name,snapshot] of [['an early turn',start.snapshot],['a late turn against a riichi',riichi]]){
      const p=await open(snapshot,width,height);
      const seen=await p.evaluate(()=>{
        const box=selector=>document.querySelector(selector).getBoundingClientRect();
        const discard=document.querySelector('.place .pool .tile:not(.rotated)');
        return{scrolled:scrollY,handTop:box('.hand').top,handBottom:box('.hand').bottom,screen:innerHeight,centre:box('.centre').width,board:box('.board').width,
          discard:discard?discard.getBoundingClientRect().width:null,overflow:document.documentElement.scrollWidth-document.documentElement.clientWidth};
      });
      const where=`${name} at ${width}x${height}`;
      assert.equal(seen.scrolled,0,where);
      assert.ok(seen.handTop>=0&&seen.handBottom<=seen.screen,`the whole hand is on the screen for ${where}: ${seen.handTop} to ${seen.handBottom} of ${seen.screen}`);
      assert.ok(seen.centre>seen.board*.9,`the centre is a bar across the table for ${where}`);
      if(seen.discard!==null)assert.ok(seen.discard>=21.5,`the discards are a readable size for ${where}: ${seen.discard}`);
      assert.equal(seen.overflow,0,where);
      assert.deepEqual(p.errors,[]);
    }
  }
  // A taller window keeps the opponents around the centre, and the hand in view.
  const p=await open(riichi,1920,940);
  const tall=await p.evaluate(()=>({centre:document.querySelector('.centre').getBoundingClientRect().width,board:document.querySelector('.board').getBoundingClientRect().width,
    bottom:document.querySelector('.hand').getBoundingClientRect().bottom,screen:innerHeight}));
  assert.ok(tall.centre<tall.board/2,'from 900 pixels high the table has its room around the centre');
  assert.ok(tall.bottom<=tall.screen,`and the hand is on the screen: ${tall.bottom} of ${tall.screen}`);
 });
 await check('as the turn comes the whole hand is on a low screen of middling width, and nothing moves where it is there already',async()=>{
  for(const [width,height,low] of [[841,590,true],[768,560,true],[1366,650],[390,844],[390,664],[320,568],[844,390]]){
   const p=await open(riichi,width,height),at=()=>p.evaluate(()=>{const hand=document.querySelector('.hand').getBoundingClientRect();return{top:hand.top,bottom:hand.bottom,scrolled:scrollY};});
   await p.waitForSelector('.hand button.tile:not(:disabled)');
   const seen=await at();
   assert.ok(seen.top>=0&&seen.bottom<=height+1,`at ${width}x${height}: ${JSON.stringify(seen)}`);
   // Moved only where the hand ended below the screen: in GitHub's wider letters that is the smallest phone's too.
   const under=seen.bottom+seen.scrolled>height+1;if(low)assert.ok(under,`at ${width}x${height} the hand ends below the screen`);
   assert.equal(seen.scrolled>0,under,`at ${width}x${height} the page has moved ${seen.scrolled}`);
   assert.deepEqual(p.errors,[]);
  }
 });
 await check('from 761 pixels wide the hand is one row, the tile just drawn in it',async()=>{
  // Fourteen tiles of 52 pixels need a window 889 wide. Under that the drawn
  // tile wrapped onto a row of its own, on an upright tablet as in a narrow
  // window, and the seat changed height at every turn. The seat is measured
  // as a container: 70 pixels of the window lie outside it, and its tiles
  // are 52 pixels wide from 822 inside, 48 from 766, 44 from 710, else 40.
  for(const [width,tile] of [[761,40],[768,40],[779,40],[780,44],[820,44],[835,44],[836,48],[891,48],[892,52],[1100,52]]){
    const p=await open(start.snapshot,width,1000);
    const hand=await p.$$eval('.hand [data-hand-index]',tiles=>tiles.map(tile=>{const box=tile.getBoundingClientRect();return{top:Math.round(box.top),width:box.width,right:box.right};}));
    const edge=await p.$eval('.hand',el=>el.getBoundingClientRect().right);
    assert.equal(hand.length,14,'the saved turn has a drawn tile');
    assert.equal(new Set(hand.map(tile=>tile.top)).size,1,`one row at ${width}: ${hand.map(tile=>tile.top).join(' ')}`);
    assert.ok(hand.every(shown=>shown.width===tile),`${tile} pixels a tile at ${width}: ${hand[0].width}`);
    assert.ok(hand.at(-1).right<=edge,`the drawn tile is inside the hand at ${width}`);
    assert.deepEqual(p.errors,[]);
  }
  // The same with a scrollbar's 17 pixels gone from the window, as a
  // desktop's has: each step then begins 17 pixels later, and these are each
  // step's first width and the pixel before it.
  for(const [width,tile] of [[761,40],[796,40],[797,44],[852,44],[853,48],[908,48],[909,52]]){
    const p=await open(start.snapshot,width,1000,async page=>{await page.evaluateOnNewDocument(()=>document.addEventListener('DOMContentLoaded',()=>{document.documentElement.style.paddingRight='17px';}));});
    const hand=await p.$$eval('.hand [data-hand-index]',tiles=>tiles.map(shown=>({top:Math.round(shown.getBoundingClientRect().top),width:shown.getBoundingClientRect().width})));
    assert.equal(new Set(hand.map(shown=>shown.top)).size,1,`one row at ${width} with a scrollbar: ${hand.map(shown=>shown.top).join(' ')}`);
    assert.ok(hand.every(shown=>shown.width===tile),`${tile} pixels a tile at ${width} with a scrollbar: ${hand[0].width}`);
  }
 });
 // Every row of discards but the last holds six tiles, each beside the next by the same gap: a riichi's tile, a third
 // wider, widens its own row alone.
 async function sixToARow(p,at){
  const pools=await p.$$eval('.place .pool, .own-discards .pool',pools=>pools.map(pool=>{
    const rows=new Map();
    for(const tile of pool.querySelectorAll('.tile')){const box=tile.getBoundingClientRect(),foot=Math.round(box.bottom);rows.set(foot,[...rows.get(foot)??[],box]);}
    return{gap:parseFloat(getComputedStyle(pool).columnGap),turned:Boolean(pool.querySelector('.rotated')),rows:[...rows.values()].map(row=>({tiles:row.length,gaps:row.slice(1).map((box,index)=>box.left-row[index].right)}))};
  }));
  assert.ok(pools.some(pool=>pool.turned&&pool.rows.length>1),`${at} a row holds a riichi\u2019s tile, and another does not`);
  for(const pool of pools){
    assert.deepEqual(pool.rows.slice(0,-1).map(row=>row.tiles),pool.rows.slice(0,-1).map(()=>6),`${at}: ${JSON.stringify(pool.rows)}`);
    assert.ok(pool.rows.every(row=>row.tiles<=6&&row.gaps.every(gap=>Math.abs(gap-pool.gap)<.6)),`${at}: ${JSON.stringify(pool.rows)}`);
  }
 }
 await check('rows of discards hold six tiles with no hole beside a riichi\u2019s, and an opponent\u2019s face-down hand is one row, at every width',async()=>{
  const p=await open(riichi,1366,650);
  for(const [width,height] of [[1366,650],[1920,940],[1024,768],[768,1024],[932,430],[844,390],[761,390],[740,360],[568,320],[320,568]]){
    await p.setViewport({width,height});await p.waitForFunction(width=>innerWidth===width,{},width);
    // Whole tiles: nothing is left easing, which takes a frame under reduced motion.
    await p.waitForFunction(()=>!document.getAnimations().some(motion=>motion instanceof CSSTransition));
    await sixToARow(p,`at ${width}`);
    const backs=await p.$$eval('.place .held',hands=>hands.map(hand=>({rows:new Set([...hand.children].map(back=>Math.round(back.getBoundingClientRect().top))).size,
      over:hand.lastElementChild.getBoundingClientRect().right-hand.closest('.seat').getBoundingClientRect().right})));
    assert.equal(backs.length,3);for(const hand of backs)assert.ok(hand.rows===1&&hand.over<0,`at ${width}: ${JSON.stringify(hand)}`);
  }
  assert.deepEqual(p.errors,[]);
 });
 await check('with the text at 200 per cent a phone\'s modes keep their words apart, and a guided game\'s starting hand stays on the screen',async()=>{
  const p=await open(start.snapshot,390,664);
  await p.evaluate(()=>{document.documentElement.style.fontSize='200%';});
  await p.waitForFunction(()=>!document.getAnimations().some(motion=>motion instanceof CSSTransition&&motion.playState!=='finished'));
  assert.deepEqual(await p.$$eval('.game-modes button',buttons=>buttons.filter(button=>button.scrollWidth>button.clientWidth).map(button=>button.textContent.trim())),[],'a word wider than its button');
  await p.$eval('.game-modes button:nth-child(4)',el=>el.click());await p.waitForSelector('.guide-prompt > .primary');
  await p.$eval('.guide-prompt > .primary',el=>el.click());await p.waitForSelector('.guide-prompt .notation input');
  await p.type('.guide-prompt .notation input','123m456p789s1123z');await p.keyboard.press('Enter');
  await p.waitForFunction(()=>document.querySelectorAll('.guide-prompt .entered .tile').length===13);
  assert.deepEqual(await p.evaluate(()=>[[...document.querySelectorAll('.guide-prompt .tile-entry :is(button,input)')].filter(el=>el.getBoundingClientRect().right>innerWidth).length,
   document.documentElement.scrollWidth-innerWidth]),[0,0],'controls off the screen, and how far the page scrolls sideways');
  assert.deepEqual(p.errors,[]);
 });
 await check('a phone draws the opponents\u2019 discards as large as six to a row fit, and the modes in one row',async()=>{
  // They were 14 pixels wide on every phone, and 11.5 under 360. The first
  // two screens are narrower than any step but the least, and the last is a
  // phone held sideways, whose seats are 88 pixels wide: a full row with a
  // riichi's tile was 8.5 pixels wider than its seat there.
  for(const [width,height,least] of [[280,653,10.5],[300,653,11.5],[320,568,12.5],[360,740,15],[375,667,15.5],[390,844,16.5],[412,915,17.5],[430,932,18.5],[667,375,11.5]]){
    const p=await open(riichi,width,height);
    const seats=await p.$$eval('.place',places=>places.map(place=>{
      const seat=place.querySelector('.seat'),style=getComputedStyle(seat),inner=seat.getBoundingClientRect().right-parseFloat(style.paddingRight)-parseFloat(style.borderRightWidth);
      const tiles=[...place.querySelectorAll('.pool .tile')].map(tile=>({width:tile.getBoundingClientRect().width,right:tile.getBoundingClientRect().right,turned:tile.classList.contains('rotated')}));
      return{inner,tiles,row:Math.max(0,...tiles.map(tile=>tile.right))};
    }));
    assert.equal(seats.length,3);
    assert.ok(seats.some(seat=>seat.tiles.some(tile=>tile.turned)),'a riichi\u2019s tile lies sideways in one row');
    for(const seat of seats){
      const upright=seat.tiles.filter(tile=>!tile.turned);
      assert.ok(upright.length>=6,'each opponent has a full row');
      assert.ok(upright.every(tile=>tile.width>=least),`at ${width} a discard is at least ${least} pixels wide: ${upright[0].width}`);
      assert.ok(seat.row<=seat.inner+.5,`at ${width} no row is wider than its seat: ${seat.row} of ${seat.inner}`);
    }
    await sixToARow(p,`at ${width}`);
    assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth),0);
    // A ring around a discard is no wider than the room between two of them.
    const rows=await p.$$eval('.place .pool',pools=>pools.map(pool=>({gap:parseFloat(getComputedStyle(pool).columnGap),
      rings:[...pool.querySelectorAll('.tile')].map(tile=>parseFloat(getComputedStyle(tile).getPropertyValue('--ring-width')))})));
    for(const row of rows)assert.ok(row.gap>=1&&row.rings.length>=6&&row.rings.every(ring=>ring<=row.gap),`at ${width} a ring fits between two discards: ${row.rings[0]} in ${row.gap}`);
    const modes=await p.$eval('.game-modes',el=>({shown:getComputedStyle(el).display!=='none',height:el.getBoundingClientRect().height,
      names:[...el.querySelectorAll('button')].map(button=>[button.getAttribute('aria-label'),button.textContent,button.innerText.trim()])}));
    if(modes.shown&&width<620){
      // One word each, and their whole names still said and still their text.
      assert.ok(modes.height<=52,`the modes take one row at ${width}: ${modes.height}`);
      assert.deepEqual(modes.names,[['Play','Play','Play'],['Agent watch','Agent watch','Watch'],['Physical agent play','Physical agent play','Physical'],['Guided physical game','Guided physical game','Guided']]);
    }
    assert.deepEqual(p.errors,[]);
  }
  await shot(await open(riichi,390,844),'polish-phone-riichi-table');
 });
 await check('what went wrong with a Trained opponent, and the ways on, can be read in both themes',async()=>{
  // In the light theme the panel's buttons were its red on a grey wash of it,
  // 2.3 to 1, and 1.3 under the pointer.
  for(const theme of ['light','dark']){
    const p=await open(trained,1100,850,failingWorker(theme));
    await p.waitForSelector('.failure .recovery-actions button');
    const read=()=>p.$eval('.failure',panel=>{
      const pair=el=>[getComputedStyle(el).color,getComputedStyle(el).opacity];
      return{panel:getComputedStyle(panel).backgroundColor,words:[...panel.querySelectorAll('p')].map(pair),
        buttons:[...panel.querySelectorAll('button')].map(button=>[getComputedStyle(button).color,getComputedStyle(button).backgroundColor,button.getBoundingClientRect().height])};
    });
    const seen=await read();
    assert.ok(seen.words.length>=2&&seen.buttons.length>=3,theme);
    for(const [colour,opacity] of seen.words){
      assert.equal(opacity,'1',theme);
      assert.ok(contrast(colour,seen.panel)>=4.5,`the panel's words in the ${theme} theme: ${colour} on ${seen.panel}, ${contrast(colour,seen.panel).toFixed(2)}`);
    }
    for(const [colour,ground,height] of seen.buttons){
      assert.ok(contrast(colour,ground)>=4.5,`a button in the ${theme} theme: ${colour} on ${ground}, ${contrast(colour,ground).toFixed(2)}`);
      assert.ok(height>=44);
    }
    await p.hover('.failure .recovery-actions button');
    // Read once the pointer's colours are drawn, not the resting ones.
    await p.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
    assert.equal(await p.$eval('.failure .recovery-actions button',button=>button.matches(':hover')),true);
    const [colour,ground]=(await read()).buttons[0];
    assert.ok(contrast(colour,ground)>=4.5,`a button under the pointer in the ${theme} theme: ${colour} on ${ground}, ${contrast(colour,ground).toFixed(2)}`);
    if(theme==='light')await shot(p,'polish-recovery-light');
  }
 });
 await check('the reviews\u2019 words in gold can be read in both themes',async()=>{
  // In the borders' gold, Flagged on a line under the gold wash of the
  // decision on show was 3.6 to 1 in the light theme, and the player's own
  // weight, at 0.75, 4.4: under the 4.5 that words this small need.
  const p=await open(result,1200,900,trainedReviews);
  const theme=value=>p.emulateMediaFeatures([{name:'prefers-color-scheme',value},{name:'prefers-reduced-motion',value:'reduce'}]);
  const readable=async(selector,where)=>{
   for(const value of ['light','dark']){
    await theme(value);
    const seen=await wordsContrast(p,selector);
    assert.ok(seen.ratio>=4.5,`${where} in the ${value} theme: "${seen.text}" ${seen.colour} at ${seen.opacity} on ${seen.ground}, ${seen.ratio.toFixed(2)}`);
   }
   await theme('light');
  };
  await p.waitForSelector('.screen [data-review-game]');
  await p.click('.screen .buttons .quiet');
  await p.waitForSelector('.review select[aria-label="Review adviser"]');
  await p.select('.review select[aria-label="Review adviser"]','strong');
  await p.waitForSelector('.review .policy-preference .played strong');
  await readable('.review .policy-preference strong','Trained AI\u2019s preference and the player\u2019s');
  await p.click('.screen [data-review-game]');
  await p.waitForSelector('[data-game-review] [data-decision]');
  await p.click('.rail [data-filter-option="every"]');
  await p.waitForSelector('.rail .flag-mark');
  await readable('.rail .flag-mark','a flagged decision\u2019s line');
  assert.deepEqual(p.errors,[]);
 });
 await check('a window between two whole pixels is laid out as the whole pixel under it',async()=>{
  // At a browser zoom of 125 per cent a window 951 device pixels wide is 760.8
  // CSS pixels, and matched neither (max-width: 760px) nor (min-width: 761px):
  // the table, the seats and the hand fell back to styles meant for no size.
  // A frame zoomed by 1.25 is as wide as such a window. The built page's media
  // rules that match in it are those that match at the whole pixel under its
  // size, across and down.
  const p=await (await openContext(browser)).newPage();p.errors=[];p.on('pageerror',e=>p.errors.push(e.message));
  await p.setViewport({width:1400,height:1400});
  await p.evaluateOnNewDocument((key,settings,s)=>{
   if(location.protocol!=='http:')return;
   Object.defineProperty(navigator,'serviceWorker',{value:undefined});
   localStorage.setItem(key,JSON.stringify(s));
   localStorage.setItem(settings,JSON.stringify({version:1,difficulty:'club',opponents:['club','club','club'],hints:true,confirmDiscards:true,shortcuts:true,tileFace:'classic',reviewAdviser:'club'}));
  },SAVE_KEY,SETTINGS_KEY,start.snapshot);
  // The frame's host is a page of the site's own origin, so that the frame
  // keeps the storage it would have as a window of its own.
  const site=`http://127.0.0.1:${server.address().port}/mahjong/`;
  await p.goto(`${site}frame-host`);
  const matched=async(width,height)=>{
   await p.evaluate(html=>{document.body.innerHTML=html;},`<iframe style="border:0;zoom:1.25;width:${width}px;height:${height}px" src="${site}"></iframe>`);
   const frame=await (await p.waitForSelector('iframe')).contentFrame();
   await frame.waitForSelector('.hand');
   return frame.evaluate(()=>{
    const queries=new Set();
    const walk=rules=>{for(const rule of rules){if(rule.media)queries.add(rule.media.mediaText);if(rule.cssRules)walk(rule.cssRules);}};
    for(const sheet of document.styleSheets)walk(sheet.cssRules);
    return [...queries].filter(query=>matchMedia(query).matches).sort();
   });
  };
  for(const [whole,between] of [[[760,900],[760.8,900]],[[1000,500],[1000,500.8]]]){
   const there=await matched(...whole),near=await matched(...between);
   assert.ok(there.length>0);
   assert.deepEqual(near,there,`${between.join(' by ')} is laid out as ${whole.join(' by ')}`);
  }
  assert.deepEqual(p.errors,[]);
 });
 await check('an upright tablet has the settings\u2019 names in a phone\u2019s size, so that its row holds them all',async()=>{
  for(const [width,size] of [[768,'12.8px'],[800,'13.6px']]){
   const p=await open(undefined,width,1024);
   assert.deepEqual(await p.$$eval('.preferences > details',all=>[...new Set(all.map(el=>getComputedStyle(el).fontSize))]),[size],`${width} wide`);
   assert.deepEqual(p.errors,[]);
  }
 });
 await check('on a wide screen an opened settings section keeps its name in the row, where the next press folds it, and what it holds stands under the row',async()=>{
  const p=await open(undefined,1366,650);
  const look=()=>p.$$eval('.preferences > details',all=>all.map(el=>{
   const name=el.querySelector('summary').getBoundingClientRect(),held=el.querySelector('summary + *').getBoundingClientRect();
   return {at:[Math.round(name.left),Math.round(name.top)],open:el.open,foot:name.bottom,top:held.top};
  }));
  // Chrome parts a section's name from what it holds; a browser that cannot moves the whole section.
  assert.equal(await p.evaluate(()=>CSS.supports('selector(::details-content)')),true);
  const folded=await look(),names=await p.$$('.preferences > details > summary');
  assert.ok(names.length>=4);
  for(const [index,name] of names.entries()){
   await openPanel(p,`.preferences > details:nth-of-type(${index+1}) > summary`);
   const opened=await look();
   assert.deepEqual(opened.map(({at})=>at),folded.map(({at})=>at),`every name in its place with section ${index+1} open`);
   assert.ok(opened[index].open&&opened[index].top>=opened[index].foot-1,`what section ${index+1} holds is under the row: ${JSON.stringify(opened[index])}`);
   await ownPress();await name.click();
   await p.waitForFunction(index=>!document.querySelectorAll('.preferences > details')[index].open,{timeout:5000},index);
   await ownPress();
  }
  assert.deepEqual(p.errors,[]);
 });
 await check('a phone\u2019s settings keep an opened section where it was pressed, and its play area scrolls with the page',async()=>{
  const p=await open();
  await p.click('.settings-trigger');
  await p.waitForSelector('.settings-dialog[open]');
  const tops=()=>p.$$eval('.settings-dialog details',sections=>sections.map(section=>Math.round(section.getBoundingClientRect().top)));
  const before=await tops();
  assert.ok(before.length>=4);
  await openPanel(p,'.settings-dialog details:first-of-type > summary');
  const after=await tops();
  // The sections stand one under the other in the order they have in the
  // page, the opened one still first: it used to go to the foot of the list.
  assert.equal(await p.$eval('.settings-dialog details:first-of-type',section=>section.open),true);
  assert.deepEqual(after,after.toSorted((a,b)=>a-b),`${before} then ${after}`);
  assert.equal(after[0],before[0],'the name stays under the finger that opened it');
  assert.equal(new Set(after).size,after.length);
  await p.$eval('[data-close-settings]',button=>button.click());
  // The play area stayed six pixels from the top of the screen as the page
  // moved, under the game's bar, which stays there too.
  assert.equal(await p.$eval('.play-area',el=>getComputedStyle(el).position),'static');
  assert.deepEqual(p.errors,[]);
  // The result's chip lies over the foot of the screen: the page's last line can be scrolled clear of it.
  const over=await open(result);
  await over.waitForSelector('.screen');
  const review=await over.$('.screen .quiet');
  assert.ok(review);
  await review.click();
  await over.waitForSelector('.result-chip');
  // The page's foot makes room as the chip comes, and under reduced motion,
  // which these checks ask for, every change of style eases over a hundredth
  // of a millisecond (app.css): it is in effect at the next frame, not at
  // once. Measured before that frame, as a slow machine does, the foot was
  // still its 24 pixels and the history lay 30 under the chip (in CI, in
  // three runs). So the room is waited for, and its lack said as such.
  await over.waitForFunction(()=>parseFloat(getComputedStyle(document.querySelector('main')).paddingBottom)>=56,{timeout:10000})
    .catch(()=>assert.fail('the page\u2019s foot never made room for the chip'));
  // Scrolled to its end and measured in one step: the page grows a moment
  // after the chip shows, as the hand's review arrives, and measured a step
  // after the scroll it was no longer at its end (once, in CI).
  const foot=await over.evaluate(()=>{
    const root=document.documentElement;
    window.scrollTo(0,root.scrollHeight);
    return{chip:document.querySelector('.result-chip').getBoundingClientRect().top,chipHeight:document.querySelector('.result-chip').getBoundingClientRect().height,
      history:document.querySelector('.history summary').getBoundingClientRect().bottom,fromEnd:root.scrollHeight-root.scrollTop-innerHeight,
      room:getComputedStyle(document.querySelector('main')).paddingBottom,told:document.querySelector('main').classList.contains('chip'),inside:Boolean(document.querySelector('main .result-chip'))};
  });
  assert.ok(Math.abs(foot.fromEnd)<1,`the page is at its end: ${foot.fromEnd}`);
  assert.ok(foot.history<=foot.chip,`the hand's history ends above the chip: ${foot.history} against ${foot.chip}; the page's foot is ${foot.room}, told of the chip ${foot.told}, the chip inside it ${foot.inside}`);
  assert.ok(foot.chipHeight>=44);
  assert.deepEqual(over.errors,[]);
 });
 await check('on a phone Done stays in reach to the end of the settings, and Close to the end of all discards',async()=>{
  // The last is the smallest phone held sideways, under Safari's bars.
  for(const [width,height] of [[390,664],[320,568],[667,375],[568,232]]){
   const p=await open(riichi,width,height);
   // Whether a dialog's own button can be pressed with its list at the end.
   const atEnd=(dialog,words)=>p.$eval(dialog,async(el,words)=>{
    el.scrollTop=el.scrollHeight;await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
    const button=[...el.querySelectorAll('button')].find(one=>one.textContent.trim()===words),box=button.getBoundingClientRect(),at=[box.left+box.width/2,box.top+box.height/2];
    return {at,scrolled:el.scrollTop,inReach:document.elementFromPoint(...at)===button,sideways:el.scrollWidth-el.clientWidth};
   },words);
   await p.click('.settings-trigger');await p.waitForSelector('.settings-dialog[open]');
   await openPanel(p,'.settings-dialog .guide > summary');
   const done=await atEnd('.settings-dialog','Done');
   assert.ok(done.scrolled>300&&done.inReach&&done.sideways===0,`the settings at ${width}x${height}: ${JSON.stringify(done)}`);
   // Going back up by the keyboard, nothing stops behind the heading.
   await p.focus('.settings-dialog [data-offline-status]');
   const behind=[];
   for(let n=0;n<12;n++){
    await p.keyboard.down('Shift');await p.keyboard.press('Tab');await p.keyboard.up('Shift');
    const hid=await p.evaluate(()=>{const el=document.activeElement,head=document.querySelector('.mobile-preferences-head');return !head.contains(el)&&el.getBoundingClientRect().top<head.getBoundingClientRect().bottom-1?(el.getAttribute('aria-label')||el.textContent).trim().slice(0,30):null;});
    if(hid)behind.push(hid);
   }
   assert.deepEqual(behind,[],`${width}x${height}`);
   const again=await atEnd('.settings-dialog','Done');
   await p.mouse.click(...again.at);await p.waitForFunction(()=>!document.querySelector('.settings-dialog[open]'));
   await p.click('.inspect');await p.waitForSelector('.table-dialog[open]');
   const close=await atEnd('.table-dialog','Close');
   assert.ok(close.scrolled>60&&close.inReach&&close.sideways===0,`all discards at ${width}x${height}: ${JSON.stringify(close)}`);
   await p.mouse.click(...close.at);await p.waitForFunction(()=>!document.querySelector('.table-dialog[open]'));
   assert.deepEqual(p.errors,[]);
  }
 });
 await check('at a laptop\'s 400 per cent zoom the headings of the settings and of all discards go with their lists',async()=>{
  for(const [width,height] of [[341,162],[320,180],[480,235]]){
   const p=await open(riichi,width,height);
   // How much of a dialog its heading covers once the list is scrolled.
   const covered=(dialog,heading)=>p.$eval(dialog,async(el,heading)=>{
    el.scrollTop=100;await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
    return {scrolled:el.scrollTop,covered:Math.max(0,Math.round(el.querySelector(heading).getBoundingClientRect().bottom-el.getBoundingClientRect().top))};
   },heading);
   await p.click('.settings-trigger');await p.waitForSelector('.settings-dialog[open]');
   await openPanel(p,'.settings-dialog .guide > summary');
   assert.deepEqual(await covered('.settings-dialog','.mobile-preferences-head'),{scrolled:100,covered:0},`the settings at ${width}x${height}`);
   await p.keyboard.press('Escape');await p.waitForFunction(()=>!document.querySelector('.settings-dialog[open]'));
   await p.$eval('.inspect',button=>button.click());await p.waitForSelector('.table-dialog[open]');
   assert.deepEqual(await covered('.table-dialog','header'),{scrolled:100,covered:0},`all discards at ${width}x${height}`);
   assert.deepEqual(p.errors,[]);
  }
 });
 const site=()=>`http://127.0.0.1:${server.address().port}/mahjong/`;
 const MODES={play:'.hand',watch:'.agent-watch',physical:'.physical-play',guided:'.guided-play'};
 // A screen of one of the modes, its folded parts open.
 async function modeAt(mode,width,height,prepare=null){
  const p=await open(start.snapshot,width,height,prepare);
  if(mode!=='play'){await p.goto(`${site()}?mode=${mode}&opponents=club`,{waitUntil:'networkidle0'});await p.waitForSelector(MODES[mode]);}
  await p.evaluate(()=>document.querySelectorAll('main details').forEach(details=>{details.open=true;}));
  return p;
 }
 await check('on a phone every field has words of 16 pixels or more, and every menu is drawn by the page, in every mode',async()=>{
  for(const mode of Object.keys(MODES)){
   const p=await modeAt(mode,390,844);
   const fields=await p.$$eval('main select, main textarea, main input:not([type=checkbox]):not([type=radio])',els=>els.map(el=>{const style=getComputedStyle(el);
    return {name:el.getAttribute('aria-label')||el.labels?.[0]?.textContent.trim().slice(0,30),px:parseFloat(style.fontSize),menu:el.tagName==='SELECT'?`${style.appearance} ${style.backgroundImage.startsWith('url(')} ${parseFloat(style.paddingRight)>=30}`:null};}));
   assert.ok(fields.length>0,`${mode} has fields`);
   assert.deepEqual(fields.filter(field=>field.px<16),[],mode);
   assert.deepEqual(fields.filter(field=>field.menu!==null&&field.menu!=='none true true'),[],mode);
   assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),`${mode} fits the screen's width`);
   assert.deepEqual(p.errors,[]);
  }
 });
 await check('tabbing back up a narrow or zoomed page leaves no focused control behind the bar',async()=>{
  for(const [mode,width,height] of [['play',683,384],['physical',390,844]]){
   const p=await modeAt(mode,width,height);
   await p.evaluate(()=>{window.scrollTo(0,document.documentElement.scrollHeight);window.passed=new Set();[...document.querySelectorAll('main summary, main button')].filter(el=>el.getBoundingClientRect().width&&!el.disabled).at(-1).focus();});
   let stops=0;const behind=[];
   for(;stops<160;stops++){
    await p.keyboard.down('Shift');await p.keyboard.press('Tab');await p.keyboard.up('Shift');
    const at=await p.evaluate(()=>{
     const el=document.activeElement;if(!el||el===document.body||window.passed.has(el))return null;window.passed.add(el);
     const bar=document.querySelector('.bar'),box=el.getBoundingClientRect(),roof=getComputedStyle(bar).position==='sticky'?bar.getBoundingClientRect().bottom:0;
     return {name:(el.getAttribute('aria-label')||el.textContent||'').trim().slice(0,30),behind:!bar.contains(el)&&box.top<roof-1,roof};
    });
    if(!at)break;
    assert.ok(at.roof>0,'the bar stays at the top of this screen');
    if(at.behind)behind.push(at.name);
   }
   assert.ok(stops>15,`${mode}: ${stops} controls`);assert.deepEqual(behind,[],mode);assert.deepEqual(p.errors,[]);
  }
 });
 await check('the hand\'s keys keep the marked tile on the screen of a zoomed page, and move nothing where the hand is in sight',async()=>{
  for(const [width,height] of [[320,256],[341,162],[1366,650]]){
   // Opened as a laptop's page and then zoomed: one opened as narrow is a phone's, which has no keys.
   const p=await open(start.snapshot,1366,650);await p.setViewport({width,height});
   // Laid out for it, the settings gone from the page to their sheet too, which a script does a frame after the styles: on a slow machine the first key came between.
   await p.waitForFunction((width,narrow)=>innerWidth===width&&(getComputedStyle(document.querySelector('.bar')).position==='sticky')===narrow&&Boolean(document.querySelector('dialog #game-preferences'))===narrow
    &&!document.getAnimations().some(motion=>motion instanceof CSSTransition),{timeout:5000},width,width<600);
   await p.evaluate(()=>{window.scrollTo(0,0);document.querySelector('.hand').focus({preventScroll:true});});
   const off=[];
   for(const key of [...Array(14).fill('ArrowLeft'),...Array(13).fill('ArrowRight'),'2','9']){
    await p.keyboard.press(key);
    const at=await p.evaluate(async()=>{
     // Until the tile has risen: under reduced motion too that takes a frame.
     do await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))); while(document.querySelector('.hand').getAnimations({subtree:true}).some(motion=>motion instanceof CSSTransition));
     const el=document.activeElement,box=el.getBoundingClientRect(),bar=document.querySelector('.bar'),roof=getComputedStyle(bar).position==='sticky'?bar.getBoundingClientRect().bottom:0;
     return {tile:el.dataset.tile,top:box.top,bottom:box.bottom,roof,scrolled:scrollY};
    });
    // A tile rises six pixels as it is marked, and may rise off the foot of the screen it was brought to.
    if(!at.tile||at.top<at.roof-7||at.bottom>height+1)off.push(`${key}: ${JSON.stringify(at)}`);
    if(width>600)assert.equal(at.scrolled,0,'the page stays where it is');
   }
   assert.deepEqual(off,[],`${width}x${height}`);assert.deepEqual(p.errors,[]);
  }
 });
 await check('a call\'s last button stops clear of the foot of a phone\'s screen',async()=>{
  const p=await open(call,320,568);await p.waitForSelector('.call-options button');
  await p.waitForFunction(()=>{const boxes=[...document.querySelectorAll('.call-options button')].map(el=>el.getBoundingClientRect());return boxes.every(box=>box.bottom<=innerHeight-9.5);},{timeout:5000})
   .catch(async()=>assert.fail(`the buttons end at ${await p.$$eval('.call-options button',els=>els.map(el=>el.getBoundingClientRect().bottom).join(' '))} of 568`));
  assert.deepEqual(p.errors,[]);
 });
 await check('pointing at a yaku moves nothing, and at 400 per cent zoom the result\'s buttons scroll with it',async()=>{
  const p=await open(result,1366,650);await p.waitForSelector('.yaku-name');
  const at=()=>p.$eval('.screen .primary',el=>el.getBoundingClientRect().top+scrollY),rest=await at();
  for(const name of await p.$$('.yaku-name')){await name.hover();await p.waitForSelector('.yaku-note');assert.equal(await at(),rest,'Next hand stays where it was');}
  const low=await open(result,320,256);await low.waitForSelector('.screen');
  assert.equal(await low.$eval('.screen .buttons',el=>getComputedStyle(el).position),'static');
  assert.deepEqual([...p.errors,...low.errors],[]);
  // On a phone, held sideways too, Next hand is in view as the result opens.
  for(const [width,height] of [[390,844],[667,375],[568,320]]){
   const phone=await open(result,width,height);await phone.waitForFunction(()=>document.activeElement?.matches('.screen'));
   assert.ok(await phone.$eval('.screen .primary',el=>{const box=el.getBoundingClientRect();return box.top>=0&&box.bottom<=innerHeight;}),`Next hand is in view at ${width}x${height}`);
   assert.deepEqual(phone.errors,[]);
  }
 });
 await check('Back in another mode, with the game\'s review left open in Play, leaves the address naming the mode on the screen, so that a page loaded again comes back to it',async()=>{
  const p=await open(result,390,844,trainedReviews),named=()=>new URL(p.url()).searchParams.get('mode');
  await p.waitForSelector('.screen [data-review-game]');await p.$eval('.screen [data-review-game]',el=>el.click());await p.waitForSelector('[data-game-review]');
  await p.$eval('.game-modes button:nth-child(3)',el=>el.click());await p.waitForSelector('.physical-play');await p.waitForFunction(()=>location.search.includes('mode=physical'));
  await p.evaluate(()=>new Promise(done=>{addEventListener('popstate',()=>setTimeout(done,100),{once:true});history.back();}));
  assert.equal(await p.$eval('.game-modes [aria-pressed=true]',el=>el.textContent.trim().replace(/\s+/g,' ')).then(words=>/^Physical/.test(words)),true);
  assert.equal(named(),'physical','the address after Back');
  await p.$eval('.game-modes button:nth-child(1)',el=>el.click());await p.waitForFunction(()=>!location.search.includes('mode='));
  assert.deepEqual(p.errors,[]);
 });
 await check('the browser\'s Back closes the game\'s review, and does not leave the site',async()=>{
  const p=await open(result,390,844,trainedReviews),shown=()=>p.$('.game-review').then(Boolean);
  for(const way of ['the browser','the button','the browser']){
   await p.$eval('.screen [data-review-game]',el=>el.click());await p.waitForSelector('.game-review');
   if(way==='the browser')await p.evaluate(()=>history.back());
   else await p.$$eval('.game-review header button',els=>els.find(el=>/^Back to the/.test(el.textContent.trim())).click());
   await p.waitForFunction(()=>!document.querySelector('.game-review'));
   await p.waitForFunction(()=>!history.state?.review);
   assert.equal(await shown(),false);assert.ok(p.url().startsWith(site()),`${way}: ${p.url()}`);
   assert.equal(await p.evaluate(()=>document.activeElement?.matches('[data-review-game]')),true,`${way} gives focus back to the button that opened it`);
  }
  assert.deepEqual(p.errors,[]);
 });
 await check('a look at another mode leaves the hand\'s notes as they were: nothing asked again, the filter and the shown answers kept, and on a phone the result still aside',async()=>{
  for(const [width,height] of [[1200,900],[390,844]]){
   const at=`at ${width}x${height}`,p=await open(result,width,height,async p=>{
    await p.evaluateOnNewDocument(key=>{
     localStorage.setItem(key,JSON.stringify({version:6,difficulty:'club',opponents:['club','club','club'],reviewAdviser:'strong',reviewHideMove:true}));
     window.asked=0;const post=Worker.prototype.postMessage;Worker.prototype.postMessage=function(data,...rest){if(data?.details)window.asked++;return post.call(this,data,...rest);};
    },SETTINGS_KEY);
    await trainedReviews(p);
   });
   await p.waitForFunction(()=>!document.querySelector('.review')&&document.querySelector('.screen .buttons .quiet'));await p.$eval('.screen .buttons .quiet',el=>el.click());
   await p.waitForSelector('.review:not([data-reviewing]) .tabs');
   await p.$$eval('.review .tabs button',els=>els[1].click());await p.$eval('.review [data-show-answers]',el=>el.click());
   const now=()=>p.evaluate(()=>({asked:window.asked,filter:document.querySelector('.review .tabs [aria-pressed=true]')?.textContent.trim().replace(/\s+/g,' '),answers:document.querySelector('.review [data-show-answers]')?.textContent,
    weighed:document.querySelectorAll('.review .policy-preference').length,aside:Boolean(document.querySelector('.result-chip')&&document.querySelector('.screen').getClientRects().length===0)}));
   const before=await now();
   assert.ok(before.asked>1&&before.weighed>1&&/^Every decision/.test(before.filter)&&before.answers==='Hide answers',`${at}: ${JSON.stringify(before)}`);
   assert.equal(before.aside,width<600,at);
   const mode=place=>p.$eval(`.game-modes button:nth-child(${place})`,button=>{button.focus();button.click();});
   await mode(2);await p.waitForSelector('.agent-watch');await mode(1);await p.waitForSelector('.review .tabs');
   await p.evaluate(()=>new Promise(done=>setTimeout(done,300)));
   assert.deepEqual(await now(),before,`the notes as they were left ${at}`);
   if(width<600)assert.equal(await p.evaluate(()=>document.activeElement?.closest('.game-modes')!=null),true,'focus stays on the mode pressed');
   assert.deepEqual(p.errors,[]);
  }
 });
 await check('on a phone the way back from the review of the game so far finds the result up, with focus on its button, where the hand\'s notes had it aside: after a look at another mode, and with the phone turned upright meanwhile',async()=>{
  for(const [at,width,height] of [['after a look at another mode',390,844],['turned upright',844,390]]){
   const p=await open(result,width,height,trainedReviews),press=selector=>p.$eval(selector,el=>el.click());
   await p.waitForSelector('.screen .buttons .quiet');await press('.screen .buttons .quiet');await p.waitForSelector('.review');
   if(width<600)await press('.result-chip');
   await press('.screen [data-review-game]');await p.waitForSelector('[data-game-review]');
   if(width<600){await press('.game-modes button:nth-child(2)');await p.waitForSelector('.agent-watch');await press('.game-modes button:nth-child(1)');await p.waitForSelector('[data-game-review]');}
   else await p.setViewport({width:height,height:width,isMobile:false,hasTouch:false});
   await press('[data-close-review]');
   assert.ok(await p.waitForFunction(()=>!document.querySelector('[data-game-review]')&&document.activeElement?.matches('.screen [data-review-game]'),{timeout:5000}).then(()=>true,()=>false),`focus is on the result's button ${at}`);
   assert.deepEqual(await p.evaluate(()=>[getComputedStyle(document.querySelector('.screen')).position,document.querySelector('.result-chip')]),['fixed',null],`the result is a sheet, and up, ${at}`);
   assert.deepEqual(p.errors,[]);
  }
 });
 await check('in high contrast the result\'s buttons still cover what scrolls beneath them',async()=>{
  for(const [width,height] of [[390,844],[683,384]]){
   const p=await open(result,width,height);await p.waitForSelector('.screen .buttons');
   const client=await p.createCDPSession();await client.send('Emulation.setEmulatedMedia',{features:[{name:'forced-colors',value:'active'},{name:'prefers-reduced-motion',value:'reduce'}]});
   await p.waitForFunction(()=>matchMedia('(forced-colors: active)').matches&&!document.getAnimations().some(motion=>motion instanceof CSSTransition));
   const row=await p.$eval('.screen .buttons',el=>[getComputedStyle(el).position,getComputedStyle(el).backgroundColor]);
   assert.equal(row[0],'sticky');assert.doesNotMatch(row[1],/transparent|, 0\)$/,`the row has a ground at ${width}x${height}`);
   assert.deepEqual(p.errors,[]);
  }
 });
 await check('in high contrast a tile keeps its own colours, and the mode in use is outlined, and in the game\'s review the decision on show',async()=>{
  const forced=async p=>{const client=await p.createCDPSession();await client.send('Emulation.setEmulatedMedia',{features:[{name:'forced-colors',value:'active'},{name:'prefers-reduced-motion',value:'reduce'}]});
   await p.waitForFunction(()=>matchMedia('(forced-colors: active)').matches);};
  const p=await open(riichi,390,844);await forced(p);
  assert.equal(await p.$eval('.hand .tile',el=>getComputedStyle(el).forcedColorAdjust),'none');
  // Waited for: under reduced motion a change of style is in effect a frame late.
  const marked=on=>p.waitForFunction(on=>(getComputedStyle(document.querySelector('.game-modes [aria-pressed=true]')).outlineOffset==='-3px')===on,{timeout:5000},on).then(()=>true,()=>false);
  assert.ok(await marked(true),'the mode in use is outlined');
  // The browser's own arrow takes its room itself, or the menu cuts the network's version short.
  assert.deepEqual(await p.$eval('.opponents select',el=>[getComputedStyle(el).appearance,getComputedStyle(el).paddingRight]),['auto','6px']);
  assert.deepEqual(await p.$$eval('.game-modes button',els=>els.map(el=>`${el.getAttribute('aria-pressed')} ${getComputedStyle(el).outlineStyle}`)),['true solid','false none','false none','false none']);
  // The keyboard's own ring takes the mark's place where focus is.
  await p.keyboard.press('Tab');await p.focus('.game-modes button');
  assert.ok(await marked(false),'focus shows on the mode in use');
  assert.deepEqual(p.errors,[]);
  // The review's list of every decision, one of them on show.
  const r=await open(result,1200,900,trainedReviews);await forced(r);
  await r.$eval('.screen [data-review-game]',el=>el.click());await r.waitForSelector('[data-filter-option=every]');await r.$eval('[data-filter-option=every]',el=>el.click());
  const outlined=keys=>r.waitForFunction(keys=>JSON.stringify([...document.querySelectorAll('[data-step-to]')].filter(el=>getComputedStyle(el).outlineOffset==='-3px').map(el=>el.dataset.stepTo))===keys,{timeout:5000},JSON.stringify(keys)).then(()=>true,()=>false);
  const lines=await r.$$eval('[data-step-to]',els=>els.map(el=>[el.dataset.stepTo,el.getAttribute('aria-current')])),shown=lines.find(([,current])=>current==='step')[0];
  assert.ok(lines.length>2,`${lines.length} decisions listed`);
  assert.ok(await outlined([shown]),'the line of the decision on show is outlined, and no other');
  await r.focus(`[data-step-to="${shown}"]`);await r.keyboard.press('Shift');
  assert.ok(await outlined([]),'focus shows on the line of the decision on show');
  assert.deepEqual(r.errors,[]);
 });
}finally{await browser?.close();if(server.listening)await new Promise(done=>server.close(done));await report('UI-polish browser checks',resolve(output,'ui-polish-report.json'));}
