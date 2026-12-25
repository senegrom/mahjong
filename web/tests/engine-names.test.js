import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { withoutNames } from '../scripts/drop-engine-names.mjs';

const section = (id, ...content) => [id, content.length, ...content];
const custom = (title, ...content) => section(0, title.length, ...Buffer.from(title), ...content);
const ANSWER = [section(1, 1, 0x60, 0, 1, 0x7f), section(3, 1, 0), section(7, 1, 6, ...Buffer.from('answer'), 0, 0), section(10, 1, 4, 0, 0x41, 42, 0x0b)];
// A section longer than one length byte can say, as the real one is.
const NAMES = [0, 0x85, 0x04, 4, ...Buffer.from('name'), ...Array(512).fill(7)];
const module = (...extra) => Uint8Array.from([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, ...ANSWER.flat(), ...extra.flat()]);

test('the engine is sent without its functions\' names, and with everything else', () => {
  const others = [custom('producers', 1, 2), custom('target_features', 3), custom('names', 4)];
  const cut = withoutNames(module(others[0], NAMES, others[1], others[2]));
  assert.deepEqual([...cut], [...module(...others)]);
  assert.equal(new WebAssembly.Instance(new WebAssembly.Module(cut)).exports.answer(), 42);
  assert.deepEqual([...withoutNames(cut)], [...cut], 'nothing left to take');
});

test('started through a link to its folder too, the script cuts the engine there', t => {
  const folder = mkdtempSync(join(tmpdir(), 'mahjong-names-')), web = join(folder, 'web'), link = join(folder, 'link');
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  for (const part of ['scripts', 'src/wasm']) mkdirSync(join(web, part), { recursive: true });
  copyFileSync(new URL('../scripts/drop-engine-names.mjs', import.meta.url), join(web, 'scripts/drop-engine-names.mjs'));
  symlinkSync(web, link, 'junction');
  for (const from of [web, link]) {
    writeFileSync(join(web, 'src/wasm/riichi_bg.wasm'), module(NAMES));
    const { status, stderr } = spawnSync(process.execPath, [join(from, 'scripts/drop-engine-names.mjs')], { encoding: 'utf8' });
    assert.equal(status, 0, stderr);
    assert.deepEqual([...readFileSync(join(web, 'src/wasm/riichi_bg.wasm'))], [...module()], `started from ${from}`);
  }
});

test('the built engine without its names keeps its exports and its own account of what it needs', () => {
  const built = readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url));
  const [whole, cut] = [built, withoutNames(built)].map(bytes => new WebAssembly.Module(bytes));
  assert.deepEqual(WebAssembly.Module.exports(cut), WebAssembly.Module.exports(whole));
  assert.deepEqual(WebAssembly.Module.imports(cut), WebAssembly.Module.imports(whole));
  const has = (module, title) => WebAssembly.Module.customSections(module, title).length;
  assert.deepEqual(['name', 'producers', 'target_features'].map(title => has(cut, title)), [0, 1, 1]);
  // wasm-pack run by hand leaves them in. The engine CI reads here is the one it publishes.
  if (process.env.CI) assert.equal(has(whole, 'name'), 0, 'the engine to be published has its functions\' names still in it');
  const { scripts } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  assert.match(scripts.wasm, /^wasm-pack build .* && node scripts\/drop-engine-names\.mjs$/, 'every build of the engine ends so');
});
