/** Render the real Tile component with its production CSS. The temporary
 * fixture never ships. Test mask motion (not just opacity), asset loading,
 * rotated geometry, prop changes, hidden tiles, reduced motion and the hold
 * while the graphics card works. */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createFixtureHandler } from './static-fixture-server.mjs';
import { browserChecks, launchChrome } from './browser-harness.mjs';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build, normalizePath } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { VAN_GOGH_APPROVED } from '../src/lib/van-gogh-faces.js';
import { TILE_TYPES, tileShorthand, tileWords } from '../src/lib/tiles.js';

const web = fileURLToPath(new URL('../', import.meta.url));
const temporary = await mkdtemp(resolve(web, '.tile-effects-'));
const out = resolve(temporary, 'dist');
const evidence = resolve(web, 'test-results');
const { check, report } = browserChecks();
// Every tile an artist's set writes out, and every size the app draws a
// row, an indicator or a hand at, as a tile width and a size.
// Supply missing-art cases only in this fixture, now that shipped sets are complete.
const FIXTURE_APPROVED = VAN_GOGH_APPROVED.filter(tile => !['2m', '2z', '5z'].includes(tile));
const writtenTiles = TILE_TYPES.filter(tile => !FIXTURE_APPROVED.includes(tile));
// Vite names a module by its path with forward slashes, on Windows too, so a
// path from resolve() alone never matched there and the fixture painted every tile.
const vanGoghFaces = normalizePath(resolve(web, 'src/lib/van-gogh-faces.js'));
let fixtureApplied = false;
const unpaintedFixture = {
  name: 'unpainted-tile-fixture',
  enforce: 'pre',
  transform(code, id) {
    if (id === vanGoghFaces) {
      assert.match(code, /export const VAN_GOGH_APPROVED/);
      fixtureApplied = true;
      return { code: 'export const VAN_GOGH_APPROVED = Object.freeze(' + JSON.stringify(FIXTURE_APPROVED) + ');', map: null };
    }
  },
};
const writtenSizes = [23, 28, 36, 42, 46, 52, 54, 60].flatMap(width => [[width, 'tiny'], [width, 'small']]).concat([42, 46, 52, 54, 60].map(width => [width, 'normal']));
let browser, server;
try {
  await mkdir(evidence, {recursive:true});
  await writeFile(resolve(temporary, 'index.html'), '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Tile effects regression</title></head><body><div id="app"></div><script type="module" src="./main.js"></script></body></html>');
  await writeFile(resolve(temporary, 'main.js'), 'import { mount } from "svelte"; import Fixture from "./Fixture.svelte"; import { restShines } from "../src/lib/shine.js"; window.restShines = restShines; mount(Fixture, {target:document.getElementById("app")});');
  // A painted set for the tiles inside it, Matisse unless it names another,
  // whichever set the rest of the page shows.
  await writeFile(resolve(temporary, 'Painted.svelte'), '<script>import { setContext } from "svelte"; import { TILE_FACE_CONTEXT } from "../src/lib/tile-faces.js"; let { children, face = "matisse" } = $props(); setContext(TILE_FACE_CONTEXT, () => face);</script>{@render children()}');
  await writeFile(resolve(temporary, 'Fixture.svelte'), `<script>
import Painted from './Painted.svelte';
import Tile from '../src/lib/Tile.svelte';
import { setContext } from 'svelte';
import { TILE_FACE_CONTEXT } from '../src/lib/tile-faces.js';
import { MATISSE_APPROVED } from '../src/lib/matisse-faces.js';
import { VAN_GOGH_APPROVED } from '../src/lib/van-gogh-faces.js';
import { TILE_TYPES } from '../src/lib/tiles.js';
let face = $state('classic');
setContext(TILE_FACE_CONTEXT, () => face);
// Artificially unpainted faces in this temporary fixture, shown at the
// sizes that show both words, a number over its suit's letter, and an
// honour's letters, upright and turned; an honour at the inspection's 37px
// too, which once showed only its first word, small.
const unpainted = TILE_TYPES.filter(tile => !VAN_GOGH_APPROVED.includes(tile));
const suited = unpainted.find(tile => tile[1] !== 'z'), honour = unpainted.find(tile => tile[1] === 'z');
const named = [
  ['named', {tile:suited}], ['named-turned', {tile:honour,rotated:true,dora:true,size:'small'}],
  ['named-row', {tile:honour,size:'tiny',fromDraw:true,claimed:true}], ['named-small', {tile:suited,size:'small',claimed:true}],
  ['named-suited-turned', {tile:suited,rotated:true,claimed:true,size:'tiny'}],
  ['named-honour-small', {tile:honour,size:'small'}], ['named-honour-turned', {tile:honour,rotated:true}],
].filter(([, props]) => props.tile);
const phones = [['named-phone', honour], ['named-suited-phone', suited]].filter(([, tile]) => tile);
let tile = $state('1m'); let marked = $state(true); let clicks = $state(0);
const cases = [
  ['blank', {tile:'5z'}], ['dora', {tile:'5z',dora:true}],
  ['small', {tile:'5z',dora:true,size:'small'}], ['tiny', {tile:'5z',dora:true,size:'tiny'}],
  ['rotated', {tile:'5z',dora:true,rotated:true}], ['hidden', {tile:'5z',dora:true,facedown:true}],
  ['other', {tile:'7z',dora:true}], ['muted', {tile:'5z',dora:true,disabled:true,onclick:()=>{}}],
  ['kept', {tile:'5z',size:'small'}], ['thrown', {tile:'5z',size:'small',fromDraw:true}],
  ['taken', {tile:'5z',size:'small',claimed:true}], ['both', {tile:'5z',size:'small',claimed:true,fromDraw:true}],
  ['taken-dora', {tile:'5z',size:'small',claimed:true,fromDraw:true,dora:true,rotated:true}],
  ['tiny-taken', {tile:'5z',size:'tiny',claimed:true}]
];
// Claimed tiles at every size the app draws a row at, upright and turned for
// riichi, each nudged by a fraction of a pixel as a row's layout may place it.
const nudged = [[54,'tiny'],[46,'small'],[52,'small'],[60,'small'],[46,'tiny'],[28,'tiny'],[23,'tiny']]
  .flatMap(([width,size]) => [0,0.3,0.55,0.8].flatMap(shift => [false,true].map(rotated => ({width,size,shift,rotated}))));
// The same, turned and unclaimed, in a set painted to every edge.
const turned = nudged.filter(({rotated}) => rotated);
// The greenest paintings of each artist's set, whose own edges are nearly the
// border's green, claimed at the sizes of the table's rows and a phone's,
// upright and turned for riichi.
const approved = {matisse:MATISSE_APPROVED, 'van-gogh':VAN_GOGH_APPROVED};
const greens = [['matisse',['4s','6s','8s']],['van-gogh',['2s','3s','4s','5s','6s']]]
  .flatMap(([set,tiles]) => tiles.filter(tile => approved[set].includes(tile)).map(tile => ({set,tile})));
const greenSizes = [[54,'tiny'],[46,'small'],[28,'tiny'],[23,'tiny']];
// Shown only for their own check, so their pictures add nothing to the
// others' screenshots or the time a change of pixel density takes to draw.
let greensShown = $state(false);
// Every tile an artist's set writes out, claimed and not, upright and turned,
// at every size the app draws a row, an indicator or a hand at.
const written = ['van-gogh'].flatMap(set => TILE_TYPES.filter(tile => !approved[set].includes(tile)).map(tile => ({set,tile})));
const writtenSizes = ${JSON.stringify(writtenSizes)};
let writtenShown = $state(false);
</script>
<h1>White dragon · dora foil</h1>
<div class="samples">{#each cases as [id, props]}<section id={id}><p>{id}</p><Tile {...props}/></section>{/each}<section id="phone" style="--tile-width:23px"><p>phone</p><Tile tile="5z" size="tiny" claimed/></section></div>
<div class="samples" id="nudged">{#each nudged as {width,size,shift,rotated}}<span style="--tile-width:{width}px;margin:{shift}px 0 0 {shift}px"><Tile tile="5z" {size} {rotated} claimed/></span>{/each}</div>
<Painted><div class="samples" id="painted">{#each turned as {width,size,shift}}<span style="--tile-width:{width}px;margin:{shift}px 0 0 {shift}px"><Tile tile="1p" {size} rotated/></span>{/each}</div></Painted>
<section id="dynamic"><Tile {tile} dora={marked} onclick={()=>clicks++}/></section>
<button id="identity" onclick={()=>tile=tile==='5z'?'1m':'5z'}>Change tile</button>
<button id="mark" onclick={()=>marked=!marked}>Toggle dora / hints</button><output>{clicks}</output>
<button id="faces" onclick={()=>face=face==='classic'?'matisse':'classic'}>Change tile face</button>
<button id="unpainted" onclick={()=>face='van-gogh'}>Show a set still being painted</button>
<div class="samples">{#each named as [id, props]}<section id={id}><p>{id}</p><Tile {...props}/></section>{/each}{#each phones as [id, tile]}<section id={id} style="--tile-width:28px"><p>{id}</p><Tile {tile} size="tiny" claimed/></section>{/each}</div>
<div class="samples" id="lit">{#each [['lit-turned','matisse','2p',true],['turned-unlit','matisse','2p',false],['lit-turned-named','van-gogh',suited,true],['turned-unlit-named','van-gogh',suited,false]].filter(([, , tile]) => tile) as [id,set,tile,inShape]}<section id={id}><p>{id}</p><Painted face={set}><Tile {tile} rotated {inShape}/></Painted></section>{/each}</div>
<button id="greens-shown" onclick={()=>greensShown=!greensShown}>Show the green paintings, claimed</button>
{#if greensShown}<div class="samples" id="greens">{#each greens as {set,tile}}<Painted face={set}>{#each greenSizes as [width,size]}{#each [false,true] as rotated}<span data-face="{set} {tile}" style="--tile-width:{width}px"><Tile {tile} {size} {rotated} claimed/></span>{/each}{/each}</Painted>{/each}</div>{/if}
<button id="written-shown" onclick={()=>writtenShown=!writtenShown}>Show every written tile, claimed and not</button>
{#if writtenShown}<div class="samples" id="written">{#each written as {set,tile}}<Painted face={set}>{#each writtenSizes as [width,size]}{#each [false,true] as rotated}{#each [true,false] as claimed}<span data-face="{set} {tile}" style="--tile-width:{width}px"><Tile {tile} {size} {rotated} {claimed}/></span>{/each}{/each}{/each}</Painted>{/each}</div>{/if}
<style>:global(body){margin:30px;background:#173e35;color:#fff;font:16px system-ui;--tile-width:60px;--ivory:#fffaf0;} .samples{display:flex;gap:26px;align-items:start;flex-wrap:wrap;margin-bottom:40px} #written{gap:4px} section{min-width:70px} #dynamic{margin:25px 0} button{margin:10px;padding:10px}</style>`);
  await build({configFile:false,root:temporary,base:'/mahjong/',publicDir:false,plugins:[unpaintedFixture,svelte()],logLevel:'warn',build:{outDir:out,target:'es2022'}});
  assert.ok(fixtureApplied, 'the fixture build replaced src/lib/van-gogh-faces.js');
  server = createServer(createFixtureHandler({root:out,publicRoot:resolve(web,'public')}));
  await new Promise(done=>server.listen(0,'127.0.0.1',done));
  browser = await launchChrome();
  const page = await browser.newPage(); const errors = [];
  page.on('pageerror', error=>errors.push(error.message));
  await page.setViewport({width:1100,height:700,deviceScaleFactor:2});
  await page.emulateMediaFeatures([{name:'prefers-reduced-motion',value:'no-preference'}]);
  await page.goto(`http://127.0.0.1:${server.address().port}/mahjong/`,{waitUntil:'networkidle0',timeout:15000});
  // On a page of its own, whose shines no other case has frozen.
  await check('where nothing happens every shine ends its pass, off the face, and rests, and a sign of life or a change of the page sets it going',async()=>{
    const still=await browser.newPage();
    try {
      await still.emulateMediaFeatures([{name:'prefers-reduced-motion',value:'no-preference'}]);
      await still.goto(page.url(),{waitUntil:'networkidle0',timeout:15000});
      const moving=()=>still.evaluate(()=>document.getAnimations().length);
      const all=await still.$$eval('.foil,.haku-dragon-reveal',shines=>shines.length);
      assert.equal(await moving(),all);
      await still.evaluate(()=>{window.stopResting=window.restShines({after:300});});
      const rested=()=>still.waitForFunction(()=>!document.getAnimations().length,{timeout:15000,polling:100});
      // A pass takes five seconds, and none is cut off.
      const about=Date.now();await rested();
      const at=await still.$eval('#dora .face',el=>[getComputedStyle(el.querySelector('.foil')).backgroundPosition,getComputedStyle(el.querySelector('.haku-dragon-reveal')).maskPosition]);
      assert.deepEqual(at.map(text=>Math.abs(parseFloat(text)-50)>=70),[true,true],`off the face: ${at}, after ${Date.now()-about} ms`);
      const wakes=async(what,sign)=>{
        await sign();
        await still.waitForFunction(all=>document.getAnimations().filter(shine=>shine.playState==='running').length===all,{timeout:2000},all).catch(()=>assert.fail(`${what} set nothing going`));
        await rested();assert.equal(await moving(),0);
      };
      await wakes('a movement of the pointer',()=>still.mouse.move(40,40));
      await wakes('a change of the page',()=>still.evaluate(()=>{document.querySelector('h1').append('.');}));
      // Each begins a pass anew, off the face, and still holds still while the card works.
      const woken=await still.evaluate(async()=>{
        const shines=document.getAnimations().length;dispatchEvent(new Event('scroll'));
        const from=document.getAnimations().map(({currentTime})=>currentTime),frames=()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
        await frames();document.documentElement.setAttribute('data-card-at-work','');await frames();
        const held=document.getAnimations().map(({playState})=>playState);document.documentElement.removeAttribute('data-card-at-work');await frames();
        return {shines,from,held:[...new Set(held)],on:[...new Set(document.getAnimations().map(({playState})=>playState))]};
      });
      assert.equal(woken.from.length,all);assert.ok(woken.from.every(at=>at<200),`each from the start of a pass: ${woken.from}`);
      assert.deepEqual([woken.shines,woken.held,woken.on],[0,['paused'],['running']]);
      await still.evaluate(()=>window.stopResting());
    } finally { await still.close(); }
  });
  const freeze = time=>page.evaluate(t=>{for(const animation of document.getAnimations()){animation.pause();animation.currentTime=t;}},time);
  await check('approved artwork loads from the project-scoped hashed URL',async()=>{
    const asset = await page.$eval('#dora .haku-dragon-reveal',async el=>{
      const url=getComputedStyle(el).backgroundImage.slice(5,-2); const image=new Image();image.src=url;await image.decode();
      return {path:new URL(url).pathname,width:image.naturalWidth,height:image.naturalHeight};
    });
    assert.match(asset.path,/^\/mahjong\/assets\/white-dragon-.*\.webp$/);
    assert.deepEqual([asset.width,asset.height],[192,256]);
  });
  await check('only face-up white-dragon dora tiles receive the dragon',async()=>{
    for(const id of ['blank','other','hidden']) assert.equal(await page.$(`#${id} .haku-dragon-reveal`),null);
    assert.equal(await page.$('#hidden .foil'),null);
    for(const id of ['dora','small','tiny','rotated','muted']) assert.ok(await page.$(`#${id} .haku-dragon-reveal`));
    assert.match(await page.$eval('#dora .tile',el=>el.getAttribute('aria-label')),/^white dragon, dora$/);
    assert.equal(await page.$eval('#dora .haku-dragon-reveal',el=>el.getAttribute('aria-hidden')),'true');
  });
  // Before this script freezes any animation itself: each is as its style alone drives it.
  await check('the sheen and the reveal hold still while the graphics card works, and go on from where they held',async()=>{
    const read=()=>page.$eval('#dora .face',el=>[...el.querySelectorAll('.haku-dragon-reveal,.foil')].map(e=>{
      const style=getComputedStyle(e),[animation]=e.getAnimations();
      return {style:style.animationPlayState,state:animation.playState,time:animation.currentTime,now:performance.now(),at:e.classList.contains('foil')?style.backgroundPosition:style.maskPosition};
    }));
    const wait=ms=>new Promise(done=>setTimeout(done,ms));
    const running=await read();
    assert.deepEqual(running.map(one=>[one.style,one.state]),[['running','running'],['running','running']]);
    // The attribute the page's root carries while the card runs a batch (CARD_AT_WORK in gpu-batches.js).
    // A pause is taken up with the next frame, and until then the time still reads on: two frames pass first.
    await page.evaluate(()=>{document.documentElement.setAttribute('data-card-at-work','');return new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));});
    const held=await read();
    assert.deepEqual(held.map(one=>[one.style,one.state]),[['paused','paused'],['paused','paused']]);
    assert.ok(held.every((one,index)=>one.time>=running[index].time));
    await wait(300);
    const still=await read();
    assert.deepEqual(still.map(one=>[one.time,one.at]),held.map(one=>[one.time,one.at]),'neither moves while the card works');
    const released=await page.evaluate(()=>{document.documentElement.removeAttribute('data-card-at-work');return performance.now();});
    await page.waitForFunction(times=>[...document.querySelectorAll('#dora .face .haku-dragon-reveal,#dora .face .foil')].every((e,index)=>e.getAnimations()[0].currentTime>times[index]),{timeout:10000},held.map(one=>one.time));
    const on=await read();
    assert.deepEqual(on.map(one=>[one.style,one.state]),[['running','running'],['running','running']]);
    // Both go on, and from where they held: by no more than the time since, the hold's own not made up.
    for(const [index,one] of on.entries()){
      assert.ok(one.time>held[index].time,'goes on');
      assert.ok(one.time-held[index].time<=one.now-released+50,`went on ${one.time-held[index].time} ms in ${one.now-released} ms`);
    }
  });
  // Painted with the page, a frame of either had the browser paint the page around it again (Tile.svelte).
  await check('the sheen and the reveal are each a layer of their own while they move, and laid over the face as before',async()=>{
    const layers=await page.$$eval('.haku-dragon-reveal,.foil',all=>all.map(e=>{const s=getComputedStyle(e);return {reveal:e.classList.contains('haku-dragon-reveal'),matisse:e.classList.contains('matisse'),will:s.willChange,moves:s.animationName!=='none',blend:s.mixBlendMode};}));
    assert.ok(layers.some(one=>one.reveal)&&layers.some(one=>!one.reveal));
    for(const one of layers){
      assert.equal(one.will,'transform');assert.ok(one.moves);
      assert.equal(one.blend,one.reveal?(one.matisse?'normal':'multiply'):'screen');
    }
  });
  await check('mask travels with the shine while the dragon artwork stays still',async()=>{
    const positions=[];
    for(const time of [0,1250,2500,3750,4999]) {
      await freeze(time);
      const style=await page.$eval('#dora .face',el=>{
        const dragon=getComputedStyle(el.querySelector('.haku-dragon-reveal')),foil=getComputedStyle(el.querySelector('.foil'));
        return {mask:dragon.maskPosition,shine:foil.backgroundPosition,art:dragon.backgroundPosition};
      });
      assert.equal(style.mask,style.shine);assert.equal(style.art,'50% 50%');positions.push(style.mask);
    }
    assert.equal(new Set(positions).size,5);
  });
  await check('tile becomes blank at both endpoints and reveals actual dragon pixels mid-pass',async()=>{
    const foil=await page.addStyleTag({content:'.foil { visibility: hidden !important; }'});
    const tile=await page.$('#dora .face');const frames=[];
    for(const time of [0,2500,4999]) {await freeze(time);frames.push(Buffer.from(await tile.screenshot()).toString('base64'));}
    const difference=await page.evaluate(async frames=>{
      const pixels=await Promise.all(frames.map(async data=>{
        const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));const image=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
        const canvas=document.createElement('canvas');canvas.width=image.width;canvas.height=image.height;
        const context=canvas.getContext('2d');context.drawImage(image,0,0);return context.getImageData(0,0,image.width,image.height).data;
      }));
      return pixels.slice(1).map(p=>{let n=0;for(let i=0;i<p.length;i+=4)if(Math.abs(p[i]-pixels[0][i])+Math.abs(p[i+1]-pixels[0][i+1])+Math.abs(p[i+2]-pixels[0][i+2])>3)n++;return n;});
    },frames);
    await foil.dispose();await page.evaluate(()=>{for(const style of document.querySelectorAll('style'))if(style.textContent.includes('visibility: hidden !important'))style.remove();});
    assert.ok(difference[0]>100,`Mid-pass changed ${difference[0]} pixels`);
    assert.ok(difference[1]<10,`Off-face endpoint changed ${difference[1]} pixels`);
  });
  await check('artwork and shine rotate with the face and do not enlarge tile layout',async()=>{
    for(const id of ['dora','small','tiny','rotated','taken','taken-dora','phone']) {
      const [tile,face,...painted]=await page.$eval(`#${id} .tile`,el=>[el,el.querySelector('.face'),...el.querySelectorAll('.face > img,.haku-dragon-reveal,.foil')].map(e=>{const r=e.getBoundingClientRect();return [r.x,r.y,r.width,r.height];}));
      for(let n=0;n<4;n++)assert.ok(Math.abs(face[n]-tile[n])<0.1,`${id}: the face fills the tile's box`);
      // A picture turned with its tile spares a pixel past each edge of
      // the face, which clips it; an upright one fits the face exactly.
      const spare=id.includes('rotated')||id==='taken-dora'?1:0;
      for(const [x,y,width,height] of painted) {
        assert.ok(Math.abs(x+width/2-(face[0]+face[2]/2))<0.1&&Math.abs(y+height/2-(face[1]+face[3]/2))<0.1,`${id}: the picture and shine are centred on the face`);
        assert.ok(Math.abs(width-face[2]-2*spare)<0.1&&Math.abs(height-face[3]-2*spare)<0.1,`${id}: the picture and shine cover the face: ${width} by ${height}`);
      }
    }
  });
  await check('a discard from the draw is darker in its own colours; a claimed one has a solid dark green border inside its edge; both combine',async()=>{
    const border=[14,110,51], solid=`solid rgb(${border.join(', ')})`, shade='rgba(0, 0, 0, 0.28)';
    // The hairline inside the border is the fixture's ivory.
    const line='rgb(255, 250, 240) 0px 0px 0px 1px inset';
    // Both marks are one layer over the face: its shade, and its border with the hairline inside it.
    const marks=await page.evaluate(()=>['kept','thrown','taken','both'].map(id=>{
      const tile=document.querySelector(`#${id} .tile`), face=tile.querySelector('.face'), layer=getComputedStyle(face,'::after');
      return [getComputedStyle(tile).opacity,getComputedStyle(face).filter,getComputedStyle(tile,'::after').content,
        layer.content==='none'?'none':layer.backgroundColor,layer.content==='none'||layer.borderTopStyle==='none'?'none':`${layer.borderTopStyle} ${layer.borderTopColor}`,
        layer.content==='none'?'none':layer.boxShadow];
    }));
    assert.deepEqual(marks,[['1','none','none','none','none','none'],['1','none','none',shade,'none','none'],
      ['1','none','none','rgba(0, 0, 0, 0)',solid,line],['1','none','none',shade,solid,line]]);
    // The border keeps to the tile's proportions: one pixel on a phone's
    // smallest row, two on the table's and three on the largest.
    const [phone,tiny,small]=await page.evaluate(()=>['phone','tiny-taken','taken'].map(id=>
      parseFloat(getComputedStyle(document.querySelector(`#${id} .face`),'::after').borderTopWidth)));
    assert.ok(phone>=1&&phone<1.5&&tiny>=2&&tiny<3&&small===3,`border widths: ${[phone,tiny,small]}`);
    // Read the actual pixels: the middle of each blank face, the felt
    // beside the tile, and one pixel above the tile's top edge (where a
    // ring shows), one below it (where the border is) and one to its left.
    await freeze(0);
    const pixels={};
    for(const id of ['kept','thrown','taken','both','taken-dora']) {
      const box=await (await page.$(`#${id} .tile`)).boundingBox(), margin=6;
      const clip={x:box.x-margin,y:box.y-margin,width:box.width+2*margin,height:box.height+2*margin};
      const data=await page.screenshot({clip,encoding:'base64'});
      pixels[id]=await page.evaluate(async(data,width,margin)=>{
        const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));const image=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
        const canvas=document.createElement('canvas');canvas.width=image.width;canvas.height=image.height;
        const context=canvas.getContext('2d');context.drawImage(image,0,0);
        const scale=image.width/width, at=(x,y)=>[...context.getImageData(Math.round(x*scale),Math.round(y*scale),1,1).data.slice(0,3)];
        // In CSS pixels: the middle of the face, a corner of felt, one pixel above the tile's top
        // edge and one below it, and one pixel to the left of the tile halfway down.
        const height=image.height/scale;
        return {face:at(width/2,height/2),felt:at(1,1),ring:at(width/2,margin-1),edge:at(width/2,margin+1),beside:at(margin-1,height/2)};
      },data,clip.width,margin);
    }
    const near=(actual,expected,label)=>actual.forEach((value,channel)=>assert.ok(Math.abs(value-expected[channel])<=6,`${label}: ${actual} against ${expected.map(Math.round)}`));
    const luminance=rgb=>rgb.map(x=>x/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4).reduce((sum,x,i)=>sum+x*[.2126,.7152,.0722][i],0);
    const contrast=(a,b)=>{const x=luminance(a),y=luminance(b);return (Math.max(x,y)+.05)/(Math.min(x,y)+.05);};
    const {kept,thrown,taken,both}=pixels, dora=pixels['taken-dora'];
    near(thrown.face,kept.face.map(value=>value*0.72),'thrown from the draw: the same colours, darker');
    near(taken.face,kept.face,'claimed: the face keeps its colours');
    near(both.face,thrown.face,'claimed and from the draw: only the shade on the face');
    near(taken.edge,border,'claimed: the border lies inside the tile\'s edge');
    near(both.edge,border,'the shade leaves the border as it is');
    near(taken.beside,kept.beside,'the border stays inside the tile: the felt beside it is unchanged');
    // The border stands out from what it lies between: the felt, and the face plain or shaded.
    const ratios=[kept.felt,kept.face,thrown.face].map(colour=>contrast(border,colour));
    assert.ok(ratios[0]>=1.7&&ratios[1]>=4.5&&ratios[2]>=2.5,`border contrast with felt, face and shaded face: ${ratios.map(ratio=>ratio.toFixed(2))}`);
    // A claimed dora turned for riichi: the ring outside, the border inside it, both turned.
    assert.ok(dora.ring[0]>dora.ring[1]+40&&dora.ring[0]>dora.ring[2]+40,`the dora ring still shows red: ${dora.ring}`);
    near(dora.edge,border,'the border lies inside the ring, along the turned tile');
    near(dora.face,both.face,'the ring does not tint a claimed face');
  });
  await check('a claimed tile\'s border closes over the rim of its face, upright or turned, at any size, position and pixel density',async()=>{
    // The boxes agree to the fraction, so only the pixels can show this: a
    // face turned whole once fell between the device's pixels and showed
    // its rim past the border. Going in from the felt across the straight
    // part of each side, the first thing met must be the border, never the face.
    const faults=[];
    try {
      for(const scale of [1,2,3]) {
        await page.setViewport({width:1100,height:700,deviceScaleFactor:scale});
        await page.evaluate(()=>new Promise(done=>{scrollTo(0,0);requestAnimationFrame(()=>requestAnimationFrame(done));}));
        const {clip,boxes}=await page.$eval('#nudged',section=>{
          const box=element=>{const r=element.getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height};};
          return {clip:box(section),boxes:[...section.querySelectorAll('.tile')].map(tile=>({...box(tile.querySelector('.face')),
            radius:parseFloat(getComputedStyle(tile.querySelector('.face')).borderTopLeftRadius),
            label:`${tile.parentElement.getAttribute('style')} ${tile.classList.contains('rotated')?'turned':'upright'}`}))};
        });
        const margin=6, area={x:clip.x-margin,y:clip.y-margin,width:clip.width+2*margin,height:clip.height+2*margin};
        const data=await page.screenshot({clip:area,encoding:'base64',captureBeyondViewport:true});
        await writeFile(resolve(evidence,`claimed-borders-x${scale}.png`),Buffer.from(data,'base64'));
        faults.push(...await page.evaluate(async(data,area,boxes,scale)=>{
          const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));const image=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
          const canvas=document.createElement('canvas');canvas.width=image.width;canvas.height=image.height;
          const context=canvas.getContext('2d');context.drawImage(image,0,0);
          const pixels=context.getImageData(0,0,image.width,image.height).data;
          const at=(x,y)=>{const i=(y*image.width+x)*4;return [pixels[i],pixels[i+1],pixels[i+2]];};
          // The border, alone or blended with the felt; the face, ivory alone or blended with the felt.
          const border=([r,g,b])=>g-r>=40&&g-b>=20&&r<90, face=([r,g,b])=>r>110&&g>110&&b>100;
          const reach=Math.round(4*scale);
          return boxes.flatMap(({x,y,width,height,radius,label})=>{
            const [left,top,right,bottom]=[x-area.x,y-area.y,x+width-area.x,y+height-area.y].map(value=>Math.round(value*scale));
            // Every device pixel along the straight part of a side, clear of the rounded corners.
            const corner=Math.ceil(radius*scale)+1;
            const across=(from,to)=>{const start=from+corner,span=to-corner-start;return span>0?Array.from({length:span},(_,n)=>start+n):[Math.round((from+to)/2)];};
            // For each side, the lines that cross it and the step inwards along them.
            const sides={top:across(left,right).map(u=>[u,top,0,1]),bottom:across(left,right).map(u=>[u,bottom-1,0,-1]),
              left:across(top,bottom).map(v=>[left,v,1,0]),right:across(top,bottom).map(v=>[right-1,v,-1,0])};
            return Object.entries(sides).flatMap(([side,lines])=>{
              const met=lines.map(([u,v,du,dv])=>{
                for(let n=-reach;n<=reach;n++){const colour=at(u+n*du,v+n*dv);if(border(colour))return 'border';if(face(colour))return `face ${colour}`;}
                return 'nothing';
              });
              const wrong=met.filter(what=>what!=='border');
              return wrong.length?[`x${scale} ${label} ${side}: ${wrong.length}/${met.length} lines meet ${wrong[0]} first`]:[];
            });
          });
        },data,area,boxes,scale));
      }
    } finally {
      await page.setViewport({width:1100,height:700,deviceScaleFactor:2});
    }
    assert.deepEqual(faults,[]);
  });
  await check('a hairline of ivory parts a claimed tile\'s border from a painting of its own green, upright or turned, at any size and pixel density',async()=>{
    // The bamboo of every artist's set is painted to its edges in nearly the
    // border's green, and the border alone left such a tile looking
    // unclaimed. Going in from the felt across the straight part of each
    // side, the border must come first, then the hairline, then the
    // painting, and the mark must stand apart from the painting just inside
    // it: by 30 or more in CIE76 delta E, through whichever of its two
    // colours the painting is further from. The border alone managed about
    // 20 on these faces, and stands about 70 apart from an ivory one.
    const green=[14,110,51], ivory=[255,250,240], faults=[], found=[];
    await page.click('#greens-shown');
    await page.waitForFunction(()=>{const images=[...document.querySelectorAll('#greens img')];return images.length&&images.every(image=>image.complete&&image.naturalWidth>0);},{timeout:30000});
    try {
      for(const scale of [1,2,3]) {
        await page.setViewport({width:1100,height:700,deviceScaleFactor:scale});
        await page.evaluate(async()=>{
          scrollTo(0,0);
          await Promise.all([...document.querySelectorAll('#greens img')].map(image=>image.decode().catch(()=>null)));
          await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
        });
        const {clip,boxes}=await page.$eval('#greens',section=>{
          const box=element=>{const r=element.getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height};};
          return {clip:box(section),boxes:[...section.querySelectorAll('.tile')].map(tile=>{
            const face=tile.querySelector('.face'), holder=tile.parentElement;
            return {...box(face),radius:parseFloat(getComputedStyle(face).borderTopLeftRadius),border:parseFloat(getComputedStyle(face,'::after').borderTopWidth),
              images:face.querySelectorAll('img').length,
              label:`${holder.dataset.face} at ${holder.style.getPropertyValue('--tile-width')} ${tile.classList.contains('small')?'small':'tiny'} ${tile.classList.contains('rotated')?'turned':'upright'}`};
          })};
        });
        const margin=6, area={x:clip.x-margin,y:clip.y-margin,width:clip.width+2*margin,height:clip.height+2*margin};
        const data=await page.screenshot({clip:area,encoding:'base64',captureBeyondViewport:true});
        await writeFile(resolve(evidence,`claimed-greens-x${scale}.png`),Buffer.from(data,'base64'));
        const measured=await page.evaluate(async(data,area,boxes,scale,green,ivory)=>{
          const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));const image=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
          const canvas=document.createElement('canvas');canvas.width=image.width;canvas.height=image.height;
          const context=canvas.getContext('2d');context.drawImage(image,0,0);
          const pixels=context.getImageData(0,0,image.width,image.height).data;
          const at=(x,y)=>{const i=(y*image.width+x)*4;return [pixels[i],pixels[i+1],pixels[i+2]];};
          // CIE76 delta E, from sRGB through XYZ (D65) to Lab.
          const lab=rgb=>{
            const [r,g,b]=rgb.map(v=>v/255).map(c=>c<=.04045?c/12.92:((c+.055)/1.055)**2.4);
            const f=t=>t>(6/29)**3?Math.cbrt(t):t/(3*(6/29)**2)+4/29;
            const x=f((.4124564*r+.3575761*g+.1804375*b)/.95047),y=f(.2126729*r+.7151522*g+.072175*b),z=f((.0193339*r+.119192*g+.9503041*b)/1.08883);
            return [116*y-16,500*(x-y),200*(y-z)];
          };
          const de=(a,b)=>{const p=lab(a),q=lab(b);return Math.hypot(p[0]-q[0],p[1]-q[1],p[2]-q[2]);};
          return boxes.map(({x,y,width,height,radius,border,images,label})=>{
            // The box as reported can sit a device pixel or two off the one
            // painted, so each line finds the tile's edge in the pixels, and
            // keeps clear of the rounded corners by as much again.
            const [left,top,right,bottom]=[x-area.x,y-area.y,x+width-area.x,y+height-area.y].map(value=>Math.round(value*scale));
            const corner=Math.ceil(radius*scale)+3, outer=Math.round(border*scale), line=Math.round(scale), inside=Math.round(2*scale), reach=Math.round(4*scale);
            const lines=[];
            for(let u=left+corner;u<right-corner;u++)lines.push([u,top,0,1],[u,bottom-1,0,-1]);
            for(let v=top+corner;v<bottom-corner;v++)lines.push([left,v,1,0],[right-1,v,-1,0]);
            let crossed=0;const apart=[];
            for(const [u,v,du,dv] of lines){
              const pick=n=>at(u+n*du,v+n*dv), isGreen=n=>de(pick(n),green)<=12, isIvory=n=>de(pick(n),ivory)<=12;
              let edge=-reach;
              while(edge<=reach&&!isGreen(edge))edge++;
              if(edge>reach)continue;
              // From the felt: the whole border, then the whole hairline, then the painting.
              let run=0;
              while(isGreen(edge+run))run++;
              let light=0;
              while(light<line&&isIvory(edge+run+light))light++;
              if(run===outer&&light===line)crossed++;
              // The colours actually drawn where the border and the hairline belong, against the painting inside them.
              const mean=(from,count)=>[0,1,2].map(k=>Array.from({length:count},(_,n)=>pick(from+n)[k]).reduce((sum,value)=>sum+value,0)/count);
              const [rim,hairline]=[mean(edge,outer),mean(edge+outer,line)];
              for(let n=0;n<inside;n++){const paint=pick(edge+outer+line+n);apart.push(Math.max(de(rim,paint),de(hairline,paint)));}
            }
            return {label,images,lines:lines.length,crossed,apart:apart.reduce((sum,value)=>sum+value,0)/apart.length};
          });
        },data,area,boxes,scale,green,ivory);
        for(const {label,images,lines,crossed,apart} of measured) {
          if(images!==1) faults.push(`x${scale} ${label}: not painted`);
          if(crossed<lines) faults.push(`x${scale} ${label}: ${lines-crossed}/${lines} lines do not cross the border and then the hairline`);
          if(!(apart>=30)) faults.push(`x${scale} ${label}: the mark stands ${apart.toFixed(1)} apart from the painting`);
          found.push({scale,label,apart:Math.round(apart*10)/10});
        }
      }
    } finally {
      await page.setViewport({width:1100,height:700,deviceScaleFactor:2});
      await page.click('#greens-shown');
    }
    await writeFile(resolve(evidence,'claimed-greens.json'),JSON.stringify(found.sort((a,b)=>a.apart-b.apart),null,1));
    assert.ok(found.length>=3*2*4*2,`the fixture shows the greenest faces: ${found.length}`);
    assert.deepEqual(faults,[]);
  });
  await check('a lit tile turned for a call is lifted, not turned again: its painting lies and its written name reads as on any turned tile',async()=>{
    const shape=id=>page.$eval(`#${id} .tile`,tile=>{
      const box=element=>{const r=element.getBoundingClientRect();return [r.width,r.height];};
      const picture=tile.querySelector('.face > img'), name=tile.querySelector('.name b');
      return {classes:[...tile.classList],transform:getComputedStyle(tile).transform,tile:box(tile),
        picture:picture&&box(picture),turn:picture&&getComputedStyle(picture).transform,name:name&&box(name)};
    });
    const same=(actual,expected,label)=>actual.forEach((value,n)=>assert.ok(Math.abs(value-expected[n])<0.01,`${label}: ${actual} against ${expected}`));
    const pairs=[['lit-turned','turned-unlit'],['lit-turned-named','turned-unlit-named']].filter(([id])=>id==='lit-turned'||FIXTURE_APPROVED.length<TILE_TYPES.length);
    for(const [litId,unlitId] of pairs) {
      const [lit,unlit]=[await shape(litId),await shape(unlitId)];
      assert.ok(lit.classes.includes('in-shape')&&lit.classes.includes('rotated'),`${litId}: ${lit.classes}`);
      // Lifted six pixels and lit, and nothing else: no turn of its own.
      assert.equal(lit.transform,'matrix(1, 0, 0, 1, 0, -6)',litId);
      assert.equal(unlit.transform,'none',unlitId);
      assert.ok(lit.tile[0]>lit.tile[1],`${litId} lies on its side: ${lit.tile}`);
      same(lit.tile,unlit.tile,`${litId} has the turned tile's box`);
      if(unlit.picture) {
        same(lit.picture,unlit.picture,`${litId}: the painting lies as on the unlit tile`);
        assert.equal(lit.turn,unlit.turn,`${litId}: the painting is turned once`);
      } else {
        assert.equal(lit.picture,null,litId);
        same(lit.name,unlit.name,`${litId}: the written name reads as on the unlit tile`);
      }
    }
  });
  await check('a painting turned with its tile shows no ivory along its edges, at any size, position and pixel density',async()=>{
    // Only the picture turns, and it meets the screen's pixels apart from
    // the face around it, so it can fall a fraction short of an edge. What
    // shows there must never be a light line of ivory: change the ivory
    // alone, and no pixel of a face may change too, short of its rounded
    // corners, where an upright picture's edge blends with the face's just
    // the same.
    const changed=[];
    try {
      for(const scale of [1,2,3]) {
        await page.setViewport({width:1100,height:700,deviceScaleFactor:scale});
        const settle=()=>page.evaluate(()=>new Promise(done=>{scrollTo(0,0);requestAnimationFrame(()=>requestAnimationFrame(done));}));
        await settle();
        const {clip,boxes}=await page.$eval('#painted',section=>{
          const box=element=>{const r=element.getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height};};
          return {clip:box(section),boxes:[...section.querySelectorAll('.tile')].map(tile=>({...box(tile.querySelector('.face')),
            radius:parseFloat(getComputedStyle(tile.querySelector('.face')).borderTopLeftRadius),label:tile.parentElement.getAttribute('style')}))};
        });
        const area={x:clip.x-4,y:clip.y-4,width:clip.width+8,height:clip.height+8};
        const shot=()=>page.screenshot({clip:area,encoding:'base64',captureBeyondViewport:true});
        const before=await shot();
        await page.$eval('#painted',section=>section.style.setProperty('--ivory','#ff00ff'));
        await settle();
        const after=await shot();
        await page.$eval('#painted',section=>section.style.removeProperty('--ivory'));
        for(const [name,data] of [['plain',before],['magenta',after]])await writeFile(resolve(evidence,`turned-pictures-${name}-x${scale}.png`),Buffer.from(data,'base64'));
        changed.push(...await page.evaluate(async(shots,area,boxes,scale)=>{
          const [a,b]=await Promise.all(shots.map(async data=>{
            const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));const image=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
            const canvas=document.createElement('canvas');canvas.width=image.width;canvas.height=image.height;
            const context=canvas.getContext('2d');context.drawImage(image,0,0);return context.getImageData(0,0,image.width,image.height);
          }));
          return boxes.flatMap(({x,y,width,height,radius,label})=>{
            const [left,top,right,bottom]=[x-area.x,y-area.y,x+width-area.x,y+height-area.y].map(value=>Math.round(value*scale));
            const corner=Math.ceil(radius*scale)+1, inCorner=(column,row)=>(column<left+corner||column>=right-corner)&&(row<top+corner||row>=bottom-corner);
            let count=0;
            for(let row=top;row<bottom;row++)for(let column=left;column<right;column++){
              if(inCorner(column,row))continue;
              const i=(row*a.width+column)*4;
              if(Math.abs(a.data[i]-b.data[i])+Math.abs(a.data[i+1]-b.data[i+1])+Math.abs(a.data[i+2]-b.data[i+2])>12)count++;
            }
            return count?[`x${scale} ${label}: ${count} pixels show the face beneath`]:[];
          });
        },[before,after],area,boxes,scale));
      }
    } finally {
      await page.setViewport({width:1100,height:700,deviceScaleFactor:2});
    }
    assert.deepEqual(changed,[]);
  });
  await check('reused tiles restart both effects together and hint toggles remove them',async()=>{
    await page.click('#identity');await page.waitForSelector('#dynamic .haku-dragon-reveal');
    const clocks=await page.$eval('#dynamic .face',el=>el.getAnimations({subtree:true}).map(a=>a.startTime));
    assert.equal(clocks.length,2);assert.equal(clocks[0],clocks[1]);
    await page.click('#dynamic .tile');assert.equal(await page.$eval('output',el=>el.textContent),'1');
    await page.click('#mark');assert.equal(await page.$('#dynamic .haku-dragon-reveal'),null);
    await page.click('#mark');await page.waitForSelector('#dynamic .haku-dragon-reveal');
    await page.click('#identity');assert.equal(await page.$('#dynamic .haku-dragon-reveal'),null);
  });
  await freeze(2500);await page.screenshot({path:resolve(evidence,'white-dragon-fixture.png'),fullPage:true});
  const tile=await page.$('#dora .tile');
  for(let index=0;index<20;index++){await freeze(index*250);await tile.screenshot({path:resolve(evidence,`white-dragon-frame-${String(index).padStart(2,'0')}.png`)});}
  await check('reduced-motion stops both animations at the same static position',async()=>{
    await page.emulateMediaFeatures([{name:'prefers-reduced-motion',value:'reduce'}]);
    const styles=await page.$eval('#dora .face',el=>[...el.querySelectorAll('.haku-dragon-reveal,.foil')].map(e=>{const s=getComputedStyle(e);return {animation:s.animationName,will:s.willChange,position:e.classList.contains('foil')?s.backgroundPosition:s.maskPosition};}));
    assert.ok(styles.every(s=>s.animation==='none'));assert.equal(styles[0].position,styles[1].position);
    // What holds still is painted once, with the page: it has no layer of its own.
    assert.deepEqual(styles.map(s=>s.will),['auto','auto']);
  });
  await check('Matisse uses its approved quiet and lit faces with aligned foil and hidden tiles',async()=>{
    await page.click('#faces');
    await page.waitForSelector('#dora .haku-dragon-reveal.matisse');
    const state=await page.$eval('#dora .face',async el=>{
      const reveal=getComputedStyle(el.querySelector('.haku-dragon-reveal'));
      const image=new Image();image.src=reveal.backgroundImage.slice(5,-2);await image.decode();
      return {base:el.querySelector('img').getAttribute('src'),url:image.src,width:image.naturalWidth,height:image.naturalHeight,size:reveal.backgroundSize,blend:reveal.mixBlendMode,mask:reveal.maskPosition,shine:getComputedStyle(el.querySelector('.foil')).backgroundPosition};
    });
    assert.equal(state.base,'tiles/matisse/approved/Haku.svg');
    assert.match(state.url,/\/mahjong\/tiles\/matisse\/approved\/Haku-foil.svg$/);
    assert.deepEqual([state.width,state.height],[300,400]);
    assert.equal(state.size,'100% 100%');assert.equal(state.blend,'normal');assert.equal(state.mask,state.shine);
    assert.equal(await page.$('#blank .haku-dragon-reveal'),null);
    assert.equal(await page.$('#hidden .haku-dragon-reveal'),null);
    assert.match(await page.$eval('#hidden img',image=>image.src),/\/tiles\/Back.svg$/);
    await page.screenshot({path:resolve(evidence,'matisse-white-dragon-fixture.png'),fullPage:true});
  });
  await check('a tile its set has not painted is written out, upright, readable and inside its face, keeps its marks and loads nothing',async()=>{
    await page.click('#unpainted');
    await page.waitForSelector('#named .face.unpainted .name');
    // What a written tile shows at each width of its face: both words in a
    // hand; and from 40px down, as in a row, a number over its suit's
    // letter, or an honour's letters.
    const expected=(tile,width)=>{
      const [lead,rest]=tileWords(tile).split(' '), short=tileShorthand(tile);
      return width>40?[lead,rest]:tile[1]!=='z'?[lead,short.slice(lead.length)]:[short];
    };
    const unpainted=(await page.$$eval('.samples section .tile[data-tile]',tiles=>tiles.map(tile=>tile.dataset.tile))).filter(tile=>!FIXTURE_APPROVED.includes(tile));
    assert.ok(unpainted.length,'the fixture shows deliberately unpainted tiles');
    const tiers=new Set();
    for(const id of ['named','named-turned','named-row','named-small','named-suited-turned','named-honour-small','named-honour-turned','named-phone','named-suited-phone']) {
      if(!await page.$(`#${id}`)) continue;
      const shape=await page.$eval(`#${id}`,section=>{
        const box=element=>{const r=element.getBoundingClientRect();return [r.x,r.y,r.width,r.height];};
        const tile=section.querySelector('.tile'),face=section.querySelector('.face'),name=section.querySelector('.name'),layer=getComputedStyle(face,'::after');
        const style=getComputedStyle(face);
        return {tile:tile.dataset.tile,width:Math.min(parseFloat(style.width),parseFloat(style.height)),face:box(face),name:box(name),label:tile.getAttribute('aria-label'),
          images:section.querySelectorAll('img').length,classes:[...tile.classList],
          border:layer.content==='none'?0:parseFloat(layer.borderTopWidth),
          // The hairline inside the border: the spread of its inset shadow.
          hairline:layer.content==='none'||layer.boxShadow==='none'?0:parseFloat(layer.boxShadow.replace(/rgba?\([^)]*\)/,'').trim().split(/\s+/)[3]),
          lines:[...name.children].filter(line=>getComputedStyle(line).display!=='none').map(line=>({text:line.textContent,box:box(line),size:parseFloat(getComputedStyle(line).fontSize)}))};
      });
      assert.equal(shape.images,0,`${id}: nothing is loaded for a tile without a picture`);
      assert.ok(shape.label.startsWith(tileWords(shape.tile)),`${id}: ${shape.label}`);
      assert.ok(shape.classes.includes('van-gogh'),`${id}: the set's rounded corners`);
      const lines=expected(shape.tile,shape.width);
      assert.deepEqual(shape.lines.map(line=>line.text),lines,`${id} at ${shape.width}px`);
      tiers.add(lines.length===2&&lines[1].length===1?'number and letter':lines.length===2?'words':'letters');
      // An honour's letters fill their face, at least nearly half its width
      // tall, where its first word alone was a quarter.
      if(shape.tile[1]==='z'&&shape.width<=40) assert.ok(shape.lines[0].size>=0.45*shape.width,`${id}: ${shape.lines[0].text} is ${shape.lines[0].size}px on a ${shape.width}px face`);
      for(let n=0;n<4;n++)assert.ok(Math.abs(shape.name[n]-shape.face[n])<0.5,`${id}: the name covers its face`);
      // Inside the face, and inside a claimed tile's border and its hairline as well.
      const [fx,fy,fw,fh]=shape.face, inset=shape.border+shape.hairline;
      assert.equal(shape.border>0,shape.classes.includes('claimed'),`${id}: a border only on a claimed tile`);
      assert.equal(shape.hairline,shape.classes.includes('claimed')?1:0,`${id}: a hairline inside the border of a claimed tile`);
      for(const {text,box:[x,y,width,height],size} of shape.lines) {
        assert.ok(x>=fx+inset&&y>=fy+inset&&x+width<=fx+fw-inset&&y+height<=fy+fh-inset,`${id}: ${text} stays inside its face, border and hairline`);
        assert.ok(size>=6.5,`${id}: ${text} is ${size}px`);
      }
      // A suit's letter lies under its number, or beside it on a tile turned on its side.
      if(lines.length===2&&lines[1].length===1) {
        const [[nx,ny,nw],[lx,ly,lw]]=shape.lines.map(line=>line.box);
        if(shape.classes.includes('rotated')) assert.ok(lx>=nx+nw-0.5,`${id}: the letter follows its number`);
        else assert.ok(ly>ny&&Math.abs(lx+lw/2-(nx+nw/2))<1,`${id}: the letter stands under its number`);
      }
    }
    const left=TILE_TYPES.filter(tile=>!FIXTURE_APPROVED.includes(tile));
    const possible=new Set([...(left.some(tile=>tile[1]!=='z')?['number and letter','words']:[]),...(left.some(tile=>tile[1]==='z')?['letters','words']:[])]);
    assert.deepEqual([...tiers].sort(),[...possible].sort(),'the fixture shows every way a tile is written');
    // A turned honour's words still read across.
    if(await page.$('#named-honour-turned')) {
      const [width,height]=await page.$eval('#named-honour-turned .name b',b=>{const r=b.getBoundingClientRect();return [r.width,r.height];});
      assert.ok(width>height,`a turned name reads upright: ${width} by ${height}`);
    }
    // A turned honour that is dora has the shine but no dragon.
    if(await page.$('#named-turned')) {
      assert.ok(await page.$('#named-turned .foil'));
      assert.equal(await page.$('#named-turned .haku-dragon-reveal'),null);
      // Held still for reduced motion, the shine rests on a corner of the
      // face rather than across the name, which has nothing else to read.
      const still=await page.$eval('#named-turned .foil',foil=>{const style=getComputedStyle(foil);return [style.animationName,style.backgroundPosition];});
      assert.deepEqual(still,['none','100% 0px']);
    }
    if(!FIXTURE_APPROVED.includes('5z')) {
      // A white dragon written out, not painted, has the shine alone.
      await page.waitForSelector('#dora .face.unpainted');
      for(const id of ['dora','small','tiny','rotated','muted']) {
        assert.equal(await page.$(`#${id} .haku-dragon-reveal`),null,id);
        assert.ok(await page.$(`#${id} .foil`),id);
      }
    }
    assert.match(await page.$eval('#hidden img',image=>image.src),/\/tiles\/Back.svg$/);
    await freeze(2500);
    await page.screenshot({path:resolve(evidence,'unpainted-tiles-fixture.png'),fullPage:true});
  });
  await check('a written name keeps inside a claimed tile\'s border and hairline, and is the same size claimed or not and upright or turned, at every size and pixel density',async()=>{
    // A line's box is its advance, not its ink: a W's arms or a p's tail
    // reach past it. So each line's ink comes from canvas measureText at
    // 250px, which gives a glyph's outline to a 250th of an em (at a tile's
    // own few pixels it rounds the outline out to whole pixels), scaled to
    // the size the line is drawn at, which font-size-adjust can make other
    // than its computed size, and placed where the page lays the line out:
    // its start from a Range, its baseline from a zero-size inline-block.
    // On a claimed tile it must keep inside the face less the border and
    // the hairline, and the same tile unclaimed must be written the same.
    if(!writtenTiles.length) return;
    const faults=[], least={}, room={};
    await page.click('#written-shown');
    await page.waitForSelector('#written .name');
    try {
      for(const scale of [1,2,3]) {
        await page.setViewport({width:1100,height:700,deviceScaleFactor:scale});
        await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
        const tiles=await page.$eval('#written',section=>{
          const big=250, context=document.createElement('canvas').getContext('2d'), metrics=new Map();
          const ink=(style,text)=>{
            const font=`${style.fontStyle} ${style.fontWeight} ${big}px ${style.fontFamily}`, key=`${font}|${text}`;
            if(!metrics.has(key)){context.font=font;const m=context.measureText(text);metrics.set(key,{advance:m.width/big,left:m.actualBoundingBoxLeft/big,right:m.actualBoundingBoxRight/big,up:m.actualBoundingBoxAscent/big,down:m.actualBoundingBoxDescent/big});}
            return metrics.get(key);
          };
          const lines=[...section.querySelectorAll('.name > *')].filter(line=>getComputedStyle(line).display!=='none');
          // Every probe goes in before any is read, so the page lays out once.
          const probes=lines.map(line=>{const probe=document.createElement('i');probe.style.cssText='display:inline-block;width:0;height:0;vertical-align:baseline';line.append(probe);return probe;});
          const out=new Map();
          lines.forEach((line,n)=>{
            const tile=line.closest('.tile'), face=tile.querySelector('.face');
            if(!out.has(tile)){
              const r=face.getBoundingClientRect(), layer=getComputedStyle(face,'::after'), holder=tile.parentElement, claimed=tile.classList.contains('claimed');
              out.set(tile,{label:`${holder.dataset.face} at ${holder.style.getPropertyValue('--tile-width')} ${['tiny','small'].find(size=>tile.classList.contains(size))??'normal'}`,
                tile:tile.dataset.tile, rotated:tile.classList.contains('rotated'), claimed, origin:[r.x,r.y], face:[r.width,r.height],
                // The border and, inside it, the hairline: the inset shadow's spread.
                inset:claimed?parseFloat(layer.borderTopWidth)+parseFloat(layer.boxShadow.replace(/rgba?\([^)]*\)/,'').trim().split(/\s+/)[3]):0, lines:[]});
            }
            const record=out.get(tile), style=getComputedStyle(line), text=line.firstChild.textContent, m=ink(style,text);
            const range=document.createRange();range.setStart(line.firstChild,0);range.setEnd(line.firstChild,text.length);
            const box=range.getBoundingClientRect(), baseline=probes[n].getBoundingClientRect().bottom, drawn=box.width/m.advance, [fx,fy]=record.origin;
            record.lines.push({text,size:parseFloat(style.fontSize),ink:[box.x-m.left*drawn-fx,baseline-m.up*drawn-fy,box.x+m.right*drawn-fx,baseline+m.down*drawn-fy]});
          });
          probes.forEach(probe=>probe.remove());
          return [...out.values()];
        });
        assert.equal(tiles.length,writtenTiles.length*writtenSizes.length*4,`x${scale}: every written tile is measured`);
        for(const {label,tile,rotated,claimed,face:[width,height],inset,lines} of tiles) {
          if(!claimed) continue;
          if(!(inset>1)) faults.push(`x${scale} ${label}${rotated?' turned':''}: no border and hairline`);
          for(const {text,ink:[left,top,right,bottom]} of lines) {
            const sides={left:left-inset,top:top-inset,right:width-inset-right,bottom:height-inset-bottom};
            const side=Object.keys(sides).reduce((a,b)=>sides[a]<=sides[b]?a:b), clear=sides[side], kind=tile[1]==='z'?text:text.length>1?'suit word':/\d/.test(text)?'number':`letter ${text}`;
            if(!(clear>=0)) faults.push(`x${scale} ${label}${rotated?' turned':''}: ${text} reaches ${(-clear).toFixed(2)}px past the inner edge of the border and hairline, at its ${side}`);
            if(!(least[kind]?.clear<=clear)) least[kind]={clear:Math.round(clear*100)/100,at:`x${scale} ${label}${rotated?' turned':''}`};
          }
        }
        // The least room each side of a claimed face leaves, by row, so that a
        // run on another platform shows where its text sits as well as whether
        // it fits.
        if(scale===1) for(const {label,rotated,claimed,face:[width,height],inset,lines} of tiles) {
          if(!claimed) continue;
          const row=`${label.replace(/^\S+ at /,'')}${rotated?' turned':''}`;
          const mins=room[row]??={top:Infinity,bottom:Infinity,left:Infinity,right:Infinity};
          for(const {ink:[left,top,right,bottom]} of lines) {
            mins.top=Math.min(mins.top,top-inset); mins.bottom=Math.min(mins.bottom,height-inset-bottom);
            mins.left=Math.min(mins.left,left-inset); mins.right=Math.min(mins.right,width-inset-right);
          }
        }
        // Claimed or not, the same tile is written the same, in the same place.
        const twin=new Map(tiles.filter(t=>!t.claimed).map(t=>[`${t.label} ${t.rotated}`,t]));
        for(const t of tiles.filter(t=>t.claimed)) {
          const plain=twin.get(`${t.label} ${t.rotated}`);
          const same=plain&&plain.lines.length===t.lines.length&&plain.lines.every((line,n)=>line.text===t.lines[n].text&&Math.abs(line.size-t.lines[n].size)<0.01&&line.ink.every((value,k)=>Math.abs(value-t.lines[n].ink[k])<0.01));
          if(!same) faults.push(`x${scale} ${t.label}${t.rotated?' turned':''}: written differently claimed and plain`);
        }
        // One size for a row: every suited tile of a size alike, every
        // wind and dragon in one letter alike, upright or turned for riichi.
        const sizes=new Map();
        for(const {label,tile,lines} of tiles) {
          const row=`${label.replace(/^\S+ \S+ /,'')} ${tile[1]==='z'?(lines.length===1&&lines[0].text.length>1?'two letters':'honour'):'suit'}`;
          sizes.set(row,[...(sizes.get(row)??[]),lines.map(line=>line.size)]);
        }
        for(const [row,list] of sizes) if(list.some(each=>each.length!==list[0].length||each.some((size,n)=>Math.abs(size-list[0][n])>0.02))) faults.push(`x${scale} ${row}: sizes ${[...new Set(list.map(each=>each.map(size=>size.toFixed(2)).join('/')))].join(', ')}`);
        if(scale===2) {
          const clip=await page.$eval('#written',section=>{const r=section.getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height};});
          await page.screenshot({path:resolve(evidence,'written-names-x2.png'),clip,captureBeyondViewport:true});
        }
      }
      console.log('written names: least room inside a claimed face, by side (px at x1)');
      for(const [row,{top,bottom,left,right}] of Object.entries(room)) console.log(`  ${row.padEnd(18)} top ${top.toFixed(2)}  bottom ${bottom.toFixed(2)}  left ${left.toFixed(2)}  right ${right.toFixed(2)}`);
      // Name the fonts the lines were drawn in, so that a fault from another
      // machine's fallback font says which font it was.
      if(faults.length) {
        const client=await page.createCDPSession();
        try {
          await client.send('DOM.enable');
          await client.send('CSS.enable');
          const {root}=await client.send('DOM.getDocument',{depth:-1});
          const families=new Set();
          for(const selector of ['#written .name .lead','#written .name .letters']) {
            const {nodeId}=await client.send('DOM.querySelector',{nodeId:root.nodeId,selector});
            if(!nodeId) continue;
            const {fonts}=await client.send('CSS.getPlatformFontsForNode',{nodeId});
            for(const font of fonts) families.add(font.familyName);
          }
          faults.unshift(`drawn in ${[...families].join(', ')||'an unnamed font'}`);
        } finally {
          await client.detach();
        }
      }
    } finally {
      await page.setViewport({width:1100,height:700,deviceScaleFactor:2});
      await page.click('#written-shown');
    }
    await writeFile(resolve(evidence,'written-names.json'),JSON.stringify(least,null,1));
    assert.deepEqual(faults,[]);
  });
  assert.deepEqual(errors,[]);
} finally {
  await browser?.close();if(server)await new Promise(done=>server.close(done));await rm(temporary,{recursive:true,force:true});
  await report('tile-effect checks',resolve(evidence,'white-dragon-report.json'));
}
