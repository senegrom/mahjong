import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = path => readFileSync(new URL(path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const file = read('../public/LICENSE.txt');

test('the licence the site hands out names whose work is in the game, and leaves nothing open', () => {
  assert.ok(file.includes(read('../../LICENSE').trim()), 'the whole AGPL');
  assert.match(file, /Copyright \(C\) 2021-2022 Equim/);
  assert.match(file, /mortal_298k\.pth by VoidShine/);
  assert.ok(file.split('\n').includes('Its source code: https://github.com/senegrom/mahjong'), 'where the source is');
  assert.doesNotMatch(file, /awaited/, 'the copyright line and the networks\' licence are the owner\'s word');
});

test('the note beside the tiles says whose are whose: the painted sets are not given away by it', () => {
  const note = read('../public/tiles/LICENSE.md');
  assert.match(note, /^The Classic tiles, the pictures directly in this folder, are \[FluffyStuff's riichi-mahjong-tiles\]/);
  assert.match(note, /publicdomain\/zero\/1\.0\/\.\n/);
  assert.match(note, /`matisse\/` and `van-gogh\/`.*not covered by this note/s);
});

test('every package that ships in the page script and the runtime has its notice', () => {
  const { dependencies = {}, devDependencies = {} } = JSON.parse(read('../package.json'));
  for (const name of Object.keys({ ...dependencies, svelte: devDependencies.svelte ?? dependencies.svelte })) {
    const known = { 'onnxruntime-web': 'ONNX Runtime', svelte: 'Svelte' }[name];
    if (known) assert.ok(file.includes(known), name);
  }
  const runtime = JSON.parse(read('../node_modules/onnxruntime-web/package.json')).version;
  assert.ok(file.includes(`ONNX Runtime ${runtime}`), `the notices are of ONNX Runtime ${runtime}`);
});
