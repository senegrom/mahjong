import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { tilesFor, litWords, noteFor, YAKU_NOTES } from '../src/lib/yaku.js';

// A yaku the engine can print must have something to say about it, or the
// result screen offers a person an empty explanation.
test('every yaku the engine names has a note', () => {
  const source = readFileSync(new URL('../../engine/riichi-core/src/yaku.rs', import.meta.url), 'utf8');
  const named = [...source.matchAll(/=> "([^"]+)"/g)].map(match => match[1]);
  assert.ok(named.length > 30, 'the engine names its yaku in one place');
  for (const name of named) assert.ok(noteFor(name), `no note for ${name}`);
});

const win = (hand, winning, melds = []) => ({ hand, winning_tile: winning, melds });

test('all simples lights the whole hand, called tiles included', () => {
  const hand = win(['2m', '3m', '4m', '5p', '6p', '7p', '3s', '3s'], '3s',
    [{ kind: 'pon', tiles: ['4s', '4s', '4s'] }, { kind: 'chi', tiles: ['6m', '7m', '8m'] }]);
  const places = tilesFor({ name: 'All Simples' }, hand);
  assert.equal(places.length, 9 + 6, 'nine in hand and two called sets');
  assert.ok(places.includes('won'));
});

test('a yaku about how the hand was won points at no tiles', () => {
  const hand = win(['2m', '3m', '4m', '5p', '6p', '7p', '3s', '4s', '5s', '1z', '1z', '2p', '3p'], '4p');
  for (const name of ['Riichi', 'Ippatsu', 'Under the Sea', 'Robbing a Quad', 'Fully Concealed Hand']) {
    assert.deepEqual(tilesFor({ name }, hand), [], name);
  }
  assert.ok(noteFor('Riichi').length > 10, 'but it still explains itself');
});

test('the tiles that make a yaku are named for a player who does not see them lifted', () => {
  const hand = win(['2m', '3m', '4m', '2m', '3m', '4m', '5p'], '5p', [{ kind: 'pon', tiles: ['1z', '1z', '1z'] }, { kind: 'concealed-kan', tiles: ['7z', '7z', '7z', '7z'] }]);
  const named = (...places) => litWords(new Set(places), hand);
  assert.equal(named(...tilesFor({ name: 'Half Flush' }, hand)), 'the whole hand');
  assert.equal(named('meld:0:0', 'meld:0:1', 'meld:0:2'), 'east wind three times');
  assert.equal(named('meld:1:0', 'meld:1:1', 'meld:1:2', 'meld:1:3'), 'red dragon four times');
  assert.equal(named('hand:0', 'hand:1', 'hand:2', 'hand:3', 'hand:4', 'hand:5'), '2 characters twice, 3 characters twice, 4 characters twice');
  assert.equal(named('hand:0', 'hand:1', 'hand:2', 'won'), '2 characters, 3 characters, 4 characters, 5 circles');
});

test('an unreadable hand asks for nothing rather than guessing', () => {
  assert.deepEqual(tilesFor({ name: 'Pure Straight' }, win(['1m'], '2m')), []);
  assert.deepEqual(tilesFor({ name: 'All Simples' }, null), []);
  assert.equal(noteFor('Not A Yaku'), '');
});

test('the notes are sentences, not labels', () => {
  for (const [name, note] of Object.entries(YAKU_NOTES)) {
    assert.ok(note.length > 20 && note.endsWith('.'), name);
  }
});
