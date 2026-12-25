import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import test from 'node:test';
import { Linter } from 'eslint';
import globals from 'globals';
import { compile } from 'svelte/compiler';

// ESLint reads no .svelte file, and svelte-check looks for unknown names only
// in the typed components: a name one of the others uses and never imports
// would break where a player presses that button. Compiled, a component is
// plain JavaScript, whose unknown names ESLint finds.
const rules = [{ languageOptions: { ecmaVersion: 'latest', sourceType: 'module', globals: globals.browser }, rules: { 'no-undef': 'error' } }];
const linter = new Linter();
const unknown = (source, filename) => linter.verify(compile(source, { filename, generate: 'client' }).js.code, rules).map(({ message }) => message);

const src = new URL('../src/', import.meta.url);
const components = readdirSync(src, { recursive: true }).map(name => name.replaceAll('\\', '/')).filter(name => name.endsWith('.svelte'));
const read = name => readFileSync(new URL(name, src), 'utf8');

test('no component uses a name it neither defines nor imports', () => {
  assert.ok(components.length >= 30, `${components.length} components`);
  assert.deepEqual(components.flatMap(name => unknown(read(name), name).map(message => `${name}: ${message}`)), []);
  // The control: a press whose function was never imported.
  const forgotten = '<script>import { ask } from "./ui.js";</script><button onclick={() => load(ask())}>Load</button>';
  assert.deepEqual(unknown(forgotten, 'Forgotten.svelte'), ["'load' is not defined."]);
});
