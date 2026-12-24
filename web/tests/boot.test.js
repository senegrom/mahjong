import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';

const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const script = page.split('<script>')[1].split('</script>')[0];

/** The shell's own script on a page as small as it needs, its clock moved by hand. */
function shell({ registration = null } = {}) {
  const heard = {}, timers = [], app = { childNodes: [] }, words = { textContent: 'Loading…' }, button = { hidden: true };
  const serviceWorker = { getRegistration: async () => registration, addEventListener: (type, body) => { heard[type] = body; } };
  let reloads = 0;
  const window = { addEventListener: (type, body) => { heard[type] = body; } };
  vm.runInNewContext(script, { window, navigator: { serviceWorker }, location: { reload() { reloads++; } }, setTimeout: (body, ms) => timers.push([ms, body]),
    MessageChannel: class { port1 = {}; port2 = { port1: this.port1 }; }, document: { getElementById: id => ({ app, 'boot-words': words, 'boot-reload': button })[id] } });
  return { app, words, button, heard, window, reloads: () => reloads, async pass(ms) { for (const [at, body] of timers.splice(0)) if (at <= ms) body(); else timers.push([at, body]); await new Promise(done => setImmediate(done)); } };
}

test('a game whose script does not come says so and offers Reload', () => {
  const s = shell(); assert.equal(s.button.hidden, true);
  s.heard.error({ target: { tagName: 'IMG' } }); assert.equal(s.button.hidden, true, 'a picture is not the game');
  s.heard.error({ target: { tagName: 'SCRIPT' } });
  assert.match(s.words.textContent, /could not be loaded/); assert.equal(s.button.hidden, false);
  s.button.onclick(); assert.equal(s.reloads(), 1);
});

test('a script that stalls gets the button after ten seconds, and a game that is there gets nothing', async () => {
  const s = shell(); await s.pass(10000); assert.equal(s.words.textContent, 'Loading…'); assert.equal(s.button.hidden, false);
  const fine = shell(); fine.app.childNodes.push({}); await fine.pass(15000); fine.heard.error({ target: fine.window });
  assert.equal(fine.button.hidden, true);
});

test('a version that does not start asks the one that waits to take over, once', async () => {
  const asked = [], waiting = { postMessage: (message, ports) => asked.push([message.type, ports[0]]) };
  const s = shell({ registration: { waiting } }); await s.pass(15000);
  assert.deepEqual(asked.map(([type]) => type), ['MAHJONG_TAKE_OVER']);
  s.heard.controllerchange(); s.heard.controllerchange(); assert.equal(s.reloads(), 1);
  asked[0][1].port1.onmessage({ data: { value: false } }); assert.match(s.words.textContent, /Close the other Mahjong windows/);
  const none = shell({ registration: { waiting: null } }); await none.pass(15000); assert.equal(none.heard.controllerchange, undefined);
  const drawn = shell({ registration: { waiting } }); drawn.app.childNodes.push({}); await drawn.pass(15000); assert.equal(asked.length, 1);
});
