import test from 'node:test';
import assert from 'node:assert/strict';
import { render } from 'svelte/server';
import { componentLoader } from './fixtures/load-component.js';
import { text } from './fixtures/markup-text.js';

// The page's own settings, drawn as App draws them, and what they say.
const Settings = await componentLoader()('app/AppSettings.svelte');
const saved = { coreReady: true, aiReady: true, hasModel: true, phase: 'ready', progress: 0 };
const settings = (props = {}) => render(Settings, { props: { tileFace: 'classic', difficulty: 'club', opponents: ['club', 'club', 'club'],
  ready: true, saveConflict: '', trainedAvailable: true, offline: saved, onnetworkchange: () => false, onsavegame() {},
  changeOpponents() {}, startFresh: () => true, configureTable() {}, downloadAi() {}, onfacechange() {}, onconfirmationchange() {}, onshortcutschange() {}, ...props } }).body;
/** The words of the settings from where they say `from` to where they next say `to`. */
const words = (from, to, props) => {
  const all = text(settings(props), { joined: true }), at = all.indexOf(from);
  assert.ok(at >= 0, `the settings say "${from}"`);
  return all.slice(at, all.indexOf(to, at)).trim();
};

test('Options calls Select before discarding by its name where it says what it does', () => {
  const options = words('Options', 'Trained network');
  assert.match(options, /With Select before discarding on, tap a tile to select it, then tap it again or press Discard\./);
  assert.doesNotMatch(options, /confirmation/);
});

test('the offline panel shows how far a save has got beside the words a screen reader is told, not in them', () => {
  const panel = (change) => {
    const markup = settings({ offline: { ...saved, aiReady: false, phase: 'ai', network: 'downloading', ...change } });
    const from = markup.indexOf('data-ai-status'), live = markup.indexOf('<span role="status"', from);
    assert.ok(from > 0 && live > from);
    return { said: text(markup.slice(live, markup.indexOf('</span>', live))), shown: text(markup.slice(live, markup.indexOf('</p>', live))) };
  };
  const { said, shown } = panel({ progress: 1 });
  assert.match(said, /Saving the trained network and runtime…$/);
  assert.equal(shown, `${said} 1%`);
  for (const progress of [37, 99]) assert.deepEqual(panel({ progress }), { said, shown: `${said} ${progress}%` });
  // No figure where the save waits its turn, has failed or is over.
  for (const change of [{ network: 'waiting' }, { phase: 'incomplete', warning: 'It failed.' }, { aiReady: true }]) assert.equal(panel({ progress: 37, ...change }).shown.includes('%'), false);
});

test('the offline panel says of no button that it is not needed, over the button it offers', () => {
  const panel = words('Game and all tile graphics', 'Your browser can remove', { offline: { ...saved, aiReady: false } });
  assert.match(panel, /Beginner and Club already work offline\. Trained AI/);
  assert.match(panel, /Download trained AI for offline play$/);
});

test('the settings promise a picked network no longer than until a newer one is published, which drops the pick', () => {
  const network = words('Trained network', 'Export game');
  assert.match(network, /play this network in every mode, until a newer one is published\. Changing it reloads the page/);
  assert.doesNotMatch(network, /until you change it/);
});

test('the guide says that a riichi needs 1,000 points of the games the page deals alone, in the same words in every mode', () => {
  // A real table goes by the rulebook, where the bet may be borrowed. A guide
  // a browser has translated must not change its words with the mode.
  for (const mode of ['play', 'watch', 'physical', 'guided']) {
    assert.match(words('Rules', 'Licence', { mode }), /1 January 2026\. Unlike there, riichi in Play and Watch needs 1,000 points in hand\.$/, mode);
  }
});
