/** When the page has the opponents' worker load the network, and when it lets
 * it go: App's own effect and its own start(), run as they are written with
 * the page's state stood in for. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parse } from 'svelte/compiler';
import { normalizeOpponents, standInFor, tableAfterStandIn, trainedAtHand, trainedUnderWay } from '../src/lib/opponents.js';

const source = readFileSync(new URL('../src/App.svelte', import.meta.url), 'utf8');
const body = parse(source, { modern: true }).instance.content.body, written = ({ start, end }) => source.slice(start, end);
const TRAINED = ['neural', 'neural', 'neural'], CLUB = ['club', 'club', 'club'];

test('the network is loaded unasked only for a match with a Trained seat, in Play, at the player\'s turn, once it is at hand or storage has refused it, and not after a failure', () => {
  const [effect, ...others] = body.filter(node => node.expression?.callee?.name === '$effect' && written(node).includes('warmPolicy('));
  assert.equal(others.length, 0);
  const starts = page => {
    let started = 0;
    vm.runInContext(`(${written(effect.expression.arguments[0])})()`, vm.createContext({ mode: 'play', session: {}, standings: null, busy: false, failure: '', opponents: TRAINED, offline: { network: 'ready' },
      navigator: { onLine: true }, untrack: run => run(), warmPolicy: () => { started++; }, ...page }));
    return started;
  };
  assert.equal(starts({}), 1);
  assert.equal(starts({ opponents: ['club', 'neural', 'beginner'] }), 1);
  assert.equal(starts({ navigator: { onLine: false } }), 1, 'without a connection, from this device');
  assert.equal(starts({ offline: { network: 'refused' } }), 1, 'the worker downloads it while the player thinks');
  for (const [name, page] of Object.entries({
    'no match yet, or one another window has taken on': { session: null },
    'a finished game, whose standings are read': { standings: [{}] },
    'opponents that have failed, until the player chooses Retry or Club': { failure: 'This device has too little free memory for Trained AI.' },
    'a move under way, whose opponents ask for themselves, or in which Club takes their seats': { busy: true },
    'Club opponents': { opponents: CLUB },
    'another mode on the screen': { mode: 'watch' },
    'a network still on its way': { offline: { network: 'downloading' } },
    'one that could not be had': { offline: { network: 'none' } },
    'one storage refused, without a connection to fetch it by': { offline: { network: 'refused' }, navigator: { onLine: false } },
  })) assert.equal(starts(page), 0, name);
});

test('a new match without a Trained seat lets the network\'s worker go, where the device has both of its parts saved', () => {
  const start = body.find(node => node.type === 'FunctionDeclaration' && node.id.name === 'start');
  const dealt = (table, page = {}) => {
    const done = [];
    const state = vm.createContext({ saveConflict: '', opponents: TRAINED, returnTable: null, offline: { network: 'ready', aiReady: true }, workerNote: '', Game: null, callbacks: {}, Date,
      session: { dispose: () => done.push('the old match goes') }, dropGameReview: () => done.push('its review goes'), matchStore: { newMatch() {} }, notes: [],
      MatchSession: class { constructor(_Game, _seed, opponents) { this.opponents = normalizeOpponents(opponents); } async run() { done.push('the match runs'); } },
      downloadAi: () => done.push('the network is asked for'), resetPolicy: () => done.push('its worker goes'), networkInWorker: () => true,
      standInFor, tableAfterStandIn, trainedAtHand, trainedUnderWay, ...page });
    vm.runInContext(`(${written(start)})`, state)(table);
    return done.slice(2);
  };
  // Nothing of the old match can be waiting on the worker by then, and the new one has asked nothing yet.
  for (const table of ['club', 'beginner', ['club', 'beginner', 'club']]) assert.deepEqual(dealt(table), ['its worker goes', 'the match runs'], String(table));
  for (const table of ['neural', ['club', 'club', 'neural'], null]) assert.deepEqual(dealt(table), ['the network is asked for', 'the match runs'], String(table));
  // Its runtime not saved, or the network's bytes the worker's alone: the next one would have it all to download again.
  assert.deepEqual(dealt('club', { offline: { network: 'ready', aiReady: false } }), ['the match runs']);
  // Club meanwhile, while the network is still on its way: Trained comes back once it is there.
  assert.deepEqual(dealt(null, { opponents: CLUB, returnTable: TRAINED, offline: { network: 'downloading', aiReady: true }, networkInWorker: () => false }), ['the network is asked for', 'the match runs']);
});
