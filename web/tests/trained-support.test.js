import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { render } from 'svelte/server';
import { TRAINED_AGENT } from '../src/lib/agent-ids.js';
import { CANNOT_RUN, RUNS_TRAINED } from '../src/lib/trained-support.js';
import { reviewFallbackNote } from '../src/lib/ui.js';
import { componentLoader, moduleUrl, svelteModule } from './fixtures/load-component.js';
import { loadModule, moduleSource } from './fixtures/load-module.js';
import { text, unmarked } from './fixtures/markup-text.js';

test('whether a browser can run Trained AI is asked with the runtime\'s own bytes, and one without WebAssembly cannot', () => {
  assert.equal(RUNS_TRAINED, true, 'Node can');
  // The bytes the installed runtime tests SIMD with: a runtime that asks for more would leave a download for nothing again.
  const runtime = readFileSync(new URL('../node_modules/onnxruntime-web/lib/wasm/wasm-factory.ts', import.meta.url), 'utf8');
  const bytes = text => text.match(/\d+/g).map(Number);
  const theirs = /isSimdSupported = [^]*?new Uint8Array\(\[([\d,\s]+)\]\)/.exec(runtime)[1];
  assert.deepEqual(bytes(/Uint8Array\.of\(([\d,\s]+)\)/.exec(moduleSource('trained-support.js'))[1]), bytes(theirs));
  const answered = globals => loadModule('trained-support.js', globals, ['RUNS_TRAINED']).RUNS_TRAINED;
  assert.equal(answered({ WebAssembly: { validate: probe => probe.length !== 50 } }), false, 'as an iPhone before iOS 16.4 answers');
  // Lockdown Mode: no such name, and the page loads all the same.
  assert.equal(answered({ WebAssembly: undefined }), false);
});

test('nothing waits for Trained AI, or says that it comes back, in a browser that cannot run it', async () => {
  const component = componentLoader({ 'DecisionReplay.svelte': moduleUrl('export default function DecisionReplay() {}'),
    'trained-support.js': moduleUrl(`export const RUNS_TRAINED = false, CANNOT_RUN = ${JSON.stringify(CANNOT_RUN)};`) });
  const [GameReview, OpponentDialog] = [await component('GameReview.svelte'), await component('app/OpponentDialog.svelte')];
  const said = (Component, props) => text(render(Component, { props: { trainedAvailable: false, ...props } }).body);
  for (const requested of [false, true]) {
    const review = said(GameReview, { review: { id: '7:120', hands: [], busy: false, failure: '', complete: false, requested, over: true, onChange() {}, review() {}, stop() {} } });
    assert.ok(review.includes(CANNOT_RUN) && !/be reached/.test(review), review);
  }
  const dialog = said(OpponentDialog, { customDialog: null, draftOpponents: ['club', 'club', 'club'], opponents: ['club', 'club', 'club'], ready: true, saveConflict: '' });
  assert.ok(dialog.includes(CANNOT_RUN) && !/right now/.test(dialog), dialog);
  assert.equal(reviewFallbackNote({}, false), 'This browser cannot run Trained AI. Club reviews this hand.');
});

test('a guided game starts with Club as its adviser in a browser that cannot run Trained AI, and offers no Retry that could only fail', async () => {
  const modules = await Promise.all(['physical-position', 'action-weights', 'agent-ids', 'tiles', 'ui', 'guided-settlement'].map(name => import(`../src/lib/${name}.js`)));
  for (const [runs, adviser] of [[true, TRAINED_AGENT], [false, 'club']]) {
    const { emptyGuided } = loadModule('guided-game.js', Object.assign({}, ...modules, { RUNS_TRAINED: runs }), ['emptyGuided']);
    assert.deepEqual([undefined, 'nobody', 'beginner'].map(agent => emptyGuided(agent).state.agent), [adviser, adviser, 'beginner']);
  }
  const guide = readFileSync(new URL('../src/lib/GuidedPlay.svelte', import.meta.url), 'utf8'), around = [];
  const walk = node => {
    if (node?.type === 'IfBlock' && guide.slice(node.start, node.end).includes('Retry advice')) around.push(node);
    for (const child of Object.values(node ?? {})) if (typeof child === 'object') walk(child);
  };
  walk(parse(guide, { modern: true }).fragment);
  const { test: when } = around.reduce((least, node) => (node.end - node.start < least.end - least.start ? node : least));
  const offered = (agent, runsTrained) => vm.runInNewContext(guide.slice(when.start, when.end), { isTrained: agent => agent === TRAINED_AGENT, state: { agent }, offline: { runsTrained } });
  assert.deepEqual([offered(TRAINED_AGENT, false), offered(TRAINED_AGENT, true), offered(TRAINED_AGENT, undefined), offered('club', false)], [false, true, true, true]);
});

test('a table that waits for Trained AI offers Retry only where the browser can run it', async () => {
  // The recovery panel as App has it, with the page's state handed to it.
  const app = readFileSync(new URL('../src/App.svelte', import.meta.url), 'utf8');
  const panels = [];
  const walk = node => {
    if (node?.type === 'IfBlock' && app.slice(node.start, node.end).includes('recovery-actions')) { panels.push(app.slice(node.start, node.end)); return; }
    for (const child of Object.values(node ?? {})) if (typeof child === 'object') walk(child);
  };
  walk(parse(app, { modern: true }).fragment);
  assert.equal(panels.length, 1);
  const { default: Panel } = await import(await svelteModule(`<script>let { failure, mode, ready, recovery, pendingOpponent, offline, busy, difficulty, saveConflict, session,
    retryAi, continueThisOpponent, continueClub, dealOn } = $props();</script>${panels[0]}`));
  const shown = (failure, offline) => {
    const { body } = render(Panel, { props: { failure, offline, mode: 'play', ready: true, recovery: true, pendingOpponent: { player: 1, position: 'Right' }, difficulty: 'neural' } });
    const [note, buttons] = unmarked(body).split('<p class="recovery-note">')[1].split('</p>');
    return { note, buttons: buttons.split('</button>').slice(0, -1).map(button => text(button)) };
  };
  assert.deepEqual(shown(CANNOT_RUN, { runsTrained: false }), { note: 'Waiting for the right opponent. Switch that player to Club.',
    buttons: ['Use Club for right opponent only', 'Continue with Club opponents', 'New game'] });
  // Another failure of a browser that can, as before.
  assert.deepEqual(shown('No connection.', {}), { note: 'Waiting for the right opponent. Retry the network or explicitly switch that player to Club.',
    buttons: ['Retry trained opponent', 'Use Club for right opponent only', 'Continue with Club opponents', 'New game'] });
});
