import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import init, {Game} from '../src/wasm/riichi.js';
import {MatchSession} from '../src/lib/session.js';
import {meldLayout,placeLabel} from '../src/lib/ui.js';
await init({module_or_path:readFileSync(new URL('../src/wasm/riichi_bg.wasm',import.meta.url))});
function make(seed,mode='club'){const m=new MatchSession(Game,seed,mode);m.advance(false);return m;}
function step(m,c){m.apply({type:'choose',kind:c.kind,tile:c.tile});m.advance(false);}
function finish(seed){const m=make(seed,'beginner');let previous,oldLog;
 for(let n=0;n<3500&&!m.over;n++){
  if(m.engine.hand_is_over()){previous=m.view;oldLog=m.engine.log();m.apply({type:'next'});m.advance(false);}
  else {const c=m.choices;step(m,c.find(c=>c.kind==='ron'||c.kind==='tsumo')??c.find(c=>c.kind==='pass')??c.find(c=>c.kind==='discard')??c[0]);}}
 assert.ok(m.over);return {m,previous,oldLog};}

test('shared neural call asks the other player after human Pass and can be restored mid-window',()=>{
 const m=make(287,'neural');let restored;
 try {
  m.apply({type:'opponent',action:1});m.advance(false);
  assert.equal(m.view.pending_discard,'2m');assert.ok(m.choices.some(c=>c.kind==='pon'));
  step(m,{kind:'pass'});
  assert.equal(m.view.phase,'call');assert.ok(m.engine.needs_opponent_move());assert.deepEqual(m.choices,[]);
  restored=MatchSession.restore(Game,JSON.stringify(m.snapshot()));assert.equal(restored.stateKey(),m.stateKey());
  // Mortal's low chi claims the lowest tile of the sequence, which is the
  // one our own numbering calls high.
  const mask=m.engine.opponent_mask_mortal();assert.ok(mask[38],'The 2-3-4 characters Chii remains offered to South');
  m.apply({type:'opponent',action:38});m.advance(false);
  const events=m.engine.log().split('\n').map(JSON.parse);assert.ok(events.some(e=>e.type==='chi'&&e.pai==='2m'));
 } finally {m.dispose();restored?.dispose();}
});

test('Club recovery after a submitted human Pass gathers the remaining claim',()=>{
 const m=make(287,'neural');try{
  m.apply({type:'opponent',action:1});m.advance(false);step(m,{kind:'pass'});
  m.apply({type:'club'});m.advance(false);
  assert.ok(m.engine.log().split('\n').map(JSON.parse).some(e=>e.type==='chi'&&e.pai==='2m'));
  const r=MatchSession.restore(Game,JSON.stringify(m.snapshot()));assert.equal(r.stateKey(),m.stateKey());r.dispose();
 }finally{m.dispose();}
});

test('final table, last-hand log and standings preserve player identity after settlement and reload',()=>{
 const {m,previous,oldLog}=finish(14);try{
  assert.deepEqual(m.view.seats,previous.seats);
  assert.equal(m.engine.log(),oldLog,'Retained log must not rotate player ids');
  const rows=m.engine.standings();const yours=rows.find(r=>r.you);assert.equal(yours.score,previous.seats[0].score);assert.equal(yours.seat,previous.seats[0].seat);
  const r=MatchSession.restore(Game,JSON.stringify(m.snapshot()));assert.equal(r.stateKey(),m.stateKey());assert.equal(r.engine.log(),oldLog);r.dispose();
 }finally{m.dispose();}
});

test('equal final scores receive joint places and stable unique keys',()=>{
 const {m}=finish(2);try{
  const rows=m.engine.standings();const tied=rows.filter(r=>r.score===26600);
  assert.equal(tied.length,2);assert.equal(tied[0].place,tied[1].place);assert.ok(tied.every(r=>r.tied));assert.equal(placeLabel(tied[0]),'Joint 3rd');
  assert.equal(new Set(rows.map(r=>r.player)).size,4);
 }finally{m.dispose();}
});

test('Chii remembers the middle tile that was actually claimed',()=>{
 const m=make(1);try{
  for(const tile of ['9s','3m','8s','7p'])step(m,{kind:'discard',tile});
  assert.equal(m.view.pending_discard,'5m');step(m,{kind:'chii',tile:'4m'});
  const meld=m.view.seats[0].melds[0];assert.equal(meld.claimed_tile,'5m');assert.deepEqual(meldLayout(meld),{tiles:['5m','4m','6m'],turned:0});
  const r=MatchSession.restore(Game,JSON.stringify(m.snapshot()));assert.deepEqual(r.view.seats[0].melds,m.view.seats[0].melds);r.dispose();
 }finally{m.dispose();}
});

test('a match saved between 5 and 10 September 2026 is refused, and says when it was saved',()=>{
 const m=make(1);try{
  for(const tile of ['9s','3m','8s','7p'])step(m,{kind:'discard',tile});
  const saved=m.snapshot();
  // No format, then formats 2, 3 and 4: every save those builds wrote. Each
  // is refused before a move is replayed, and the network is never asked.
  for(const format of [undefined,2,3,4]){
   const old={...saved,format};if(format===undefined)delete old.format;
   assert.throws(()=>MatchSession.restore(Game,JSON.stringify(old),{ai(){throw new Error('Do not rerun past neural choices');}}),
    /It was saved between 5 and 10 September 2026 by an earlier version of this site/,`format ${format}`);
  }
  // Format 5, written from the evening of 10 September, is still resumed.
  const r=MatchSession.restore(Game,JSON.stringify({...saved,format:5}));assert.equal(r.stateKey(),m.stateKey());r.dispose();
 }finally{m.dispose();}
});

test('sequence layout handles claims on every position and leaves concealed quads unrotated',()=>{
 for(const claimed of ['4m','5m','6m'])assert.equal(meldLayout({kind:'chii',from:'left',claimed_tile:claimed,tiles:['4m','5m','6m']}).tiles[0],claimed);
 assert.deepEqual(meldLayout({kind:'concealed-kan',from:'self',claimed_tile:null,tiles:['1p','1p','1p','1p']}),{tiles:['1p','1p','1p','1p'],turned:-1});
 // The turned tile is on the side the set came from, and a set without its
 // claimed tile, as the guided table passes its sets, is turned the same.
 assert.equal(meldLayout({kind:'pon',from:'across',claimed_tile:'7z',tiles:['7z','7z','7z']}).turned,1);
 assert.equal(meldLayout({kind:'claimed-kan',from:'right',claimed_tile:'2s',tiles:['2s','2s','2s','2s']}).turned,3);
 assert.deepEqual(meldLayout({kind:'chii',from:'left',tiles:['5m','4m','6m']}),{tiles:['5m','4m','6m'],turned:0});
 // A quad added to a triplet turns the tile laid beside the triplet's too, which tells it from a claimed one (EMA 3.3.6).
 for(const [from,turned,added] of [['left',0,1],['across',1,2],['right',3,2]])
  assert.deepEqual(meldLayout({kind:'extended-kan',from,claimed_tile:'2s',tiles:['2s','2s','2s','2s']}),{tiles:['2s','2s','2s','2s'],turned,added});
});
