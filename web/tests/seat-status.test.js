import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

import { calledSets, seatAnnouncement } from '../src/lib/ui.js';

test('a set called in front of the table is announced', () => {
  assert.deepEqual(calledSets([], ['chii']), ['Chii']);
  assert.deepEqual(calledSets([], ['pon']), ['Pon']);
  assert.deepEqual(calledSets([], ['claimed-kan']), ['Kan']);
  assert.deepEqual(calledSets([], ['concealed-kan']), ['Kan']);
  assert.deepEqual(calledSets(['chii'], ['chii', 'pon']), ['Pon']);
  // A triplet extended into a quad changes a set in place; it is a call.
  assert.deepEqual(calledSets(['pon', 'chii'], ['extended-kan', 'chii']), ['Kan']);
});

test('of two calls that reach the page at once both are announced', () => {
  assert.deepEqual(calledSets([], ['chii', 'pon']), ['Chii', 'Pon']);
  assert.deepEqual(calledSets(['chii'], ['chii', 'pon', 'pon']), ['Pon', 'Pon']);
  assert.deepEqual(calledSets(['pon'], ['extended-kan', 'chii']), ['Kan', 'Chii']);
  assert.equal(seatAnnouncement('West', ['Chii', 'Pon']), 'West called chii and pon');
  assert.equal(seatAnnouncement('West', ['Pon', 'Pon']), 'West called pon twice');
  assert.equal(seatAnnouncement('West', ['Pon', 'Chii', 'Pon']), 'West called pon twice and chii');
  assert.equal(seatAnnouncement('West', ['Kan', 'Kan', 'Kan']), 'West called kan 3 times');
});

test('sets that were already there when the seat came into view say nothing', () => {
  assert.deepEqual(calledSets(['pon'], ['pon']), [], 'nothing changed');
  assert.deepEqual(calledSets([], []), [], 'a closed hand on both sides');
  assert.deepEqual(calledSets(['pon', 'chii'], []), [], 'a new match in the middle of a hand');
  assert.deepEqual(calledSets(null, ['pon']), [], 'the first look at this seat');
  assert.deepEqual(calledSets(['pon'], undefined), [], 'nothing to compare with');
});

test('a screen reader is told which seat called or declared riichi', () => {
  assert.equal(seatAnnouncement('West', ['Pon']), 'West called pon');
  assert.equal(seatAnnouncement('North', ['Kan']), 'North called kan');
  assert.equal(seatAnnouncement('South', ['Riichi']), 'South declared riichi');
  assert.equal(seatAnnouncement('East', []), '', 'nothing to say');
});

test('the opponent seat keeps riichi and lets a call fade on its own', async () => {
  const source = await readFile(new URL('../src/lib/Seat.svelte', import.meta.url), 'utf8');
  // Riichi is a state and stays; a call is an event and is cleared again.
  // Each is said by a line of its own (component-check.mjs has them said), and
  // shown in a place of its own: a word that comes and goes in the header took
  // a line there, and moved the player's hand down and up again.
  const [, header, below] = /<header>([^]*?)<\/header>([^]*?)<style>/.exec(source);
  // The stick and its word are one, and go to another line together.
  assert.match(header, /\{#if seat\.riichi\}<span class="declared"><span class="stick"[^>]*><\/span><span class="called"[^>]*>Riichi<\/span><\/span>\{\/if\}/);
  assert.doesNotMatch(header, /class="[^"]*\bsaid\b/);
  assert.match(below, /\{#if called\.length\}<span class="called said" aria-hidden="true">\{called\.at\(-1\)\}<\/span>\{\/if\}/);
  assert.match(source, /\.said \{\s*position: absolute;/);
  assert.match(source, /setTimeout\(\(\) => \{ called = \[\]; \}/);
  // The badge must never be read straight off the melds, which would leave
  // a call from ten turns ago still announced.
  assert.doesNotMatch(source, /\$derived\([^\n]*seat\.melds\.at/);
});

test('a seat in a review says no call, and the review table tells each seat it is one', async () => {
  const seat = await readFile(new URL('../src/lib/Seat.svelte', import.meta.url), 'utf8');
  const table = await readFile(new URL('../src/lib/app/MatchTable.svelte', import.meta.url), 'utf8');
  // A call word left on its timer would still claim the call a step back,
  // and its going would move the table under the reader.
  assert.match(seat, /if \(!words\.length \|\| review\) return;/);
  const seats = [...table.matchAll(/<Seat [^>]*\/>/g)].map(([markup]) => markup);
  assert.equal(seats.length, 3, 'three opponents at the table');
  for (const markup of seats) assert.match(markup, /\{review\}/);
});
