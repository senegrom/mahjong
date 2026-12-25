import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import test from 'node:test';

// The build's workflow cannot be tried out without publishing: what a release
// rests on is read here as it is written, and its own commands are run.
const ci = readFileSync(new URL('../../.github/workflows/ci.yml', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
/** A job as it is written, and a named step of it, each by its indentation. */
const job = name => { const from = ci.indexOf(`\n  ${name}:\n`) + 1, end = /\n {2}[\w-]+:\n/.exec(ci.slice(from + 1)); return ci.slice(from, end ? from + 1 + end.index : undefined); };
const step = (text, name) => { const from = text.indexOf(`      - name: ${name}\n`), end = text.indexOf('\n      - ', from + 1); return from < 0 ? '' : text.slice(from, end < 0 ? undefined : end); };

test('a build run again whole can be published, and a good one for two weeks', () => {
  const upload = step(job('web'), 'Upload Pages artifact');
  assert.match(upload, /^ {10}name: github-pages$/m);
  assert.match(upload, /^ {10}overwrite: true$/m, 'the publish job refuses two artifacts of one name');
  assert.match(upload, /^ {10}retention-days: 14$/m);
});

test('only a re-run is held to main\'s newest commit, and it can be told that going back is meant', t => {
  const deploy = job('deploy'), guard = step(deploy, 'Keep a re-run from publishing an older version');
  assert.equal(deploy.indexOf('      - '), deploy.indexOf(guard), 'before anything is published');
  assert.match(guard, /^ {8}if: github\.run_attempt > 1 && vars\.PUBLISH_OLDER != 'yes'$/m);
  assert.deepEqual(/permissions:\n((?: {6}.*\n)+)/.exec(deploy)[1].trim().split(/\n */), ['contents: read', 'pages: write', 'id-token: write']);
  // GitHub runs a step's commands so: bash -e.
  const commands = guard.slice(guard.indexOf('run: |\n') + 7).replaceAll(/^ {10}/gm, '');
  const bash = (script, env = {}) => spawnSync('bash', ['-e', '-c', script], { encoding: 'utf8', env: { ...process.env, ...env } });
  if (bash('echo ready').stdout?.trim() !== 'ready') return t.skip('needs bash');
  const newest = '1'.repeat(40), run = (sha, gh) => bash(`gh() { ${gh}; }\n${commands}`, { GITHUB_SHA: sha, GITHUB_REPOSITORY: 'owner/game' });
  assert.equal(run(newest, `echo ${newest}`).status, 0, 'main\'s newest is published again');
  const older = run('2'.repeat(40), `echo ${newest}`);
  assert.equal(older.status, 1);
  assert.match(older.stdout, /^::error::main has moved on to 1{40}/);
  assert.notEqual(run(newest, 'return 4').status, 0, 'GitHub did not answer: nothing is published');
});
