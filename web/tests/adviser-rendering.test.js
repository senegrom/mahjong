import test from 'node:test';
import assert from 'node:assert/strict';
import { render } from 'svelte/server';
import { MANIFEST, NETWORKS } from '../src/lib/model-manifest.js';
import { playNetwork } from '../src/lib/trained-network.js';
import { DAMA_RULE, DECLINE_RULE, SILENT_RULE } from '../src/lib/trained-move.js';
import { readBeliefs } from '../src/lib/beliefs.js';
import { componentLoader, moduleUrl, svelteModule } from './fixtures/load-component.js';
import { text } from './fixtures/markup-text.js';

// Render the production presentation components. Only Tile, for its artwork,
// and the agent-name import (which otherwise initializes the browser worker)
// are stood in for; grouping, numeric formatting, branches, labels and
// buttons are real. The stand-in names a Trained agent as agents.js does,
// with the network the page plays.
const network = new URL('../src/lib/trained-network.js', import.meta.url).href;
const component = componentLoader({
  'Tile.svelte': await svelteModule('<script>let { tile } = $props();</script><span data-tile={tile}></span>'),
  'agents.js': moduleUrl(`import { trainedName } from ${JSON.stringify(network)};
export const AGENTS = { full: 'Trained', club: 'Club', beginner: 'Beginner' };
export const agentName = agent => agent === 'full' ? trainedName() : AGENTS[agent];`),
});
const html = async (name, props) => render(await component(name), { props }).body;
const discard = { kind: 'discard', tile: '3m', label: 'Discard 3m', weight: .2 };
const reachA = { kind: 'riichi', tile: '1m', label: 'Riichi 1m', weight: .8, conditionalWeight: .25 };
const reachB = { kind: 'riichi', tile: '2m', label: 'Riichi 2m', weight: .8, conditionalWeight: .75 };
const analysis = extra => ({ agent: 'full', kind: 'policy', choice: reachB, choices: [reachA, reachB, discard], ...extra });
/** What the eye reads of some markup, and what a screen reader hears of it,
 * each as textContent gives it: without what is visually hidden, or without
 * what is hidden from a screen reader, neither holding more than text and a
 * tag of text. */
const seen = markup => text(markup.replace(/<span class="visually-hidden[^"]*">[^<]*<\/span>/g, ''), { joined: true });
const heard = markup => text(markup.replace(/<span aria-hidden="true">(?:[^<]|<(span|strong)[^>]*>[^<]*<\/\1>)*<\/span>/g, ''), { joined: true });
/** The last hand's lines, as the rules' titles and notes give them. */
const DAMA_LINE = 'Last hand: every win leaves it first, so no riichi', DECLINE_LINE = 'Last hand: this win would leave it last';
const SILENT_LINE = 'Last hand: no win could lift it off last, so no riichi';

test('the list of weights can be scrolled by keyboard where no row of it is a button, as at the physical table', async () => {
  const box = markup => markup.slice(markup.indexOf('<div class="weight-list'), markup.indexOf('>', markup.indexOf('<div class="weight-list')) + 1);
  assert.match(box(await html('AgentWeights.svelte', { analysis: analysis() })), /tabindex="0" role="group" aria-label="Every move and its weight"/);
  assert.doesNotMatch(box(await html('AgentWeights.svelte', { analysis: analysis(), onchoose() {} })), /tabindex|role|aria-label/);
});

test('riichi is rendered once, with separate conditional meters and the actual selected tile', async () => {
  const body = await html('AgentWeights.svelte', { analysis: analysis(), onchoose() {} });
  assert.equal((body.match(/Riichi declaration weight/g) ?? []).length, 1);
  assert.equal((body.match(/80\.0%/g) ?? []).length, 1);
  assert.match(body, /75\.0%/); assert.match(body, /25\.0%/); assert.match(body, /20\.0%/);
  assert.match(body, /Riichi 2m, given riichi/);
  assert.match(body, /class="weight-row[^"]*\bbest\b[^"]*" data-choice="Riichi 2m"/);
  assert.equal((body.match(/<button /g) ?? []).length, 3, 'only actual moves are clickable, not the declaration heading');
  assert.doesNotMatch(body, /plays its highest weight|60\.0%/);
});

test("a row's button is called by what the row shows: the verb, the move, its weight and whose choice it is", async () => {
  // A button's own name replaces what is drawn in it, so it carries the
  // weight the row writes, in the row's own words.
  const names = markup => [...markup.matchAll(/<button class="choice-action[^"]*"[^>]* aria-label="([^"]*)"/g)].map(([, name]) => name);
  const body = await html('AgentWeights.svelte', { analysis: analysis(), onchoose() {} });
  assert.deepEqual(names(body), ['Play: Riichi 2m, 75.0% given riichi, agent choice', 'Play: Riichi 1m, 25.0% given riichi', 'Play: Discard 3m, 20.0%']);
  // The words under the chosen row are the name's last, so they are not read twice.
  assert.match(body, /<span class="selected-label[^"]*" aria-hidden="true">Agent choice<\/span>/);
  assert.match(body, /<p[^>]*>Weights are preferences, not win probabilities\. Press a move to play it\.<\/p>/);
  // A guided game records the move rather than plays it, and says so.
  const recorded = await html('AgentWeights.svelte', { analysis: analysis(), onchoose() {}, verb: 'Record' });
  assert.deepEqual(names(recorded).map(name => name.split(':')[0]), ['Record', 'Record', 'Record']);
  assert.match(recorded, /<p[^>]*>Weights are preferences, not win probabilities\. Press a move to record it\.<\/p>/);
  assert.doesNotMatch(recorded, /to play it/);
  // A stage not evaluated and a kan the network cannot name say so, not 0%.
  const kan = { kind: 'concealed-kan', tile: '7z', label: 'Extra kan', weight: null };
  const chosen = { ...discard, weight: .8 };
  const bare = await html('AgentWeights.svelte', { onchoose() {}, analysis: analysis({ choice: chosen,
    choices: [chosen, { ...reachA, weight: .2, conditionalWeight: null }, kan] }) });
  assert.deepEqual(names(bare), ['Play: Discard 3m, 80.0%, agent choice', 'Play: Riichi 1m, not evaluated', 'Play: Extra kan, unscored']);
  // A built-in agent has no weights: its rows are the move, and its choice is
  // said once, where a weight would be.
  const club = await html('AgentWeights.svelte', { onchoose() {}, analysis: { agent: 'club', kind: 'selection', choice: reachA,
    choices: [{ ...reachA, weight: 1 }, { ...discard, weight: 0 }] } });
  assert.deepEqual(names(club), ['Play: Riichi 1m, agent choice', 'Play: Discard 3m']);
  assert.equal(club.replace(/ aria-label="[^"]*"/g, '').match(/Agent choice/g).length, 1);
  // Rows that are not buttons are read as they are drawn, the words under the chosen one too.
  const read = await html('AgentWeights.svelte', { analysis: analysis() });
  assert.deepEqual(names(read), []);
  assert.match(read, /<span class="selected-label[^"]*">Agent choice<\/span>/);
});

test('display order and aggregate weights do not change the blue selected-move marker', async () => {
  const top = { ...discard, tile: '5m', label: 'Discard 5m', weight: .6 };
  const chosen = { ...discard, weight: .4 };
  const body = await html('AgentWeights.svelte', { analysis: analysis({ choice: chosen, choices: [top, chosen] }) });
  assert.match(body, /60\.0%/); assert.match(body, /40\.0%/);
  assert.match(body, /class="weight-row[^"]*\bbest\b[^"]*" data-choice="Discard 3m"/);
  assert.equal((body.match(/class="weight-row[^"]*\bbest\b/g) ?? []).length, 1);
  assert.match(body, /Agent choice/);
});

test('an unevaluated conditional stage is explicit, and its candidate moves remain available', async () => {
  const a = { ...reachA, weight: .2, conditionalWeight: null };
  const b = { ...reachB, weight: .2, conditionalWeight: null };
  const chosen = { ...discard, weight: .8 };
  const body = await html('AgentWeights.svelte', { analysis: analysis({ choice: chosen, choices: [chosen, a, b] }), onchoose() {}, disabled: true });
  assert.equal((body.match(/Not evaluated/g) ?? []).length, 2);
  assert.equal((body.match(/<meter /g) ?? []).length, 2, 'plain move and declaration only');
  assert.equal((body.match(/<button [^>]*disabled/g) ?? []).length, 3);
  assert.doesNotMatch(body, /NaN%|undefined%/);
});

test('zero conditional probability is not confused with missing data or an unscored kan', async () => {
  const extra = { kind: 'concealed-kan', tile: '7z', label: 'Extra kan', weight: null };
  const body = await html('AgentWeights.svelte', { analysis: analysis({ choices: [{ ...reachA, conditionalWeight: 0 }, { ...reachB, conditionalWeight: 1 }, extra] }) });
  assert.match(body, />0\.0%</); assert.match(body, /Unscored/);
  assert.doesNotMatch(body, /Not evaluated/);
});

test('the value is named and explained by the reward the network the page plays learned from, and hidden when unavailable', async t => {
  t.after(() => playNetwork(undefined));
  const shown = async version => {
    playNetwork(version);
    return html('AgentWeights.svelte', { analysis: analysis({ value: -1.25 }) });
  };
  // 810 and 410 learned from the hybrid reward, in mixed units.
  for (const version of ['0.1.810', '0.1.410']) {
    const body = await shown(version);
    assert.match(body, /Estimated training reward −1\.25/);
    assert.match(body, new RegExp(`Trained ${version.replaceAll('.', '\\.')} learned from a mixed reward`));
    assert.match(body, /point change ÷ 4,000/); assert.match(body, /final placement bonus/);
    assert.match(body, /not a predicted finishing place, place gain or win probability/);
    assert.doesNotMatch(body, /Hand worth|in places at the table|placement alone/);
  }
  // 3000, 2610 and 1410 learned the same at alpha 0.05: the hand's points
  // are paid beside the bonus, and the tooltip and the words under the value
  // say how much.
  for (const version of ['0.1.3000', '0.1.2610', '0.1.1410']) {
    const weighed = await shown(version);
    assert.match(weighed, /title="Estimated placement bonus plus 0\.05 × point change ÷ 4,000, not a win probability">Estimated placement reward −1\.25</);
    assert.match(weighed, new RegExp(`Trained ${version.replaceAll('.', '\\.')} was last trained on the placement bonus`));
    assert.match(weighed, /was last trained on the placement bonus \(\+1\.5 for first, \+0\.5 for second, −0\.5 for third and −1\.5 for fourth\) the scoreboard promises as each hand ends, plus 0\.05 × the hand(’|'|&#39;)s point change ÷ 4,000\. An estimate, not a win probability\./);
    assert.doesNotMatch(weighed, /training reward|mixed|finishing place|only through the places/);
  }
  // With no value nothing is said of one, whichever network plays.
  for (const network of NETWORKS) {
    playNetwork(network.version);
    const absent = await html('AgentWeights.svelte', { analysis: analysis({ value: null }) });
    assert.doesNotMatch(absent, /Estimated|reward-help|learned from/);
  }
});

test('what the weights are is said in a player\'s words, and the other hands are named as the page names its seats', async () => {
  // One plain sentence each: the weights' own workings are the docs' to tell.
  const trained = await html('AgentWeights.svelte', { analysis: analysis() });
  assert.match(trained, /<p[^>]*>Weights are preferences, not win probabilities\.<\/p>/);
  const club = await html('AgentWeights.svelte', { analysis: { agent: 'club', kind: 'selection', choice: reachA,
    choices: [{ ...reachA, weight: 1 }, { ...discard, weight: 0 }] } });
  assert.doesNotMatch(club, /<p\b/, 'nothing to explain where there are no weights');
  for (const body of [trained, club]) assert.doesNotMatch(body, /action space|Grouped display|policy percentages|tie-break/);
  // The network's reading of the three other hands, in its own order: the
  // next to play, the one across, the one before. Watch's table calls them
  // right, opposite and left of the followed seat; a page that names seats by
  // their winds hands those in.
  const beliefs = readBeliefs(new Float32Array(3 * 34).fill(-5), [13, 13, 10]);
  const who = markup => [...markup.matchAll(/<span class="who[^"]*">([^<]*)</g)].map(([, name]) => name);
  assert.deepEqual(who(await html('AgentWeights.svelte', { analysis: analysis({ beliefs }) })), ['Right', 'Opposite', 'Left']);
  assert.deepEqual(who(await html('AgentWeights.svelte', { analysis: analysis({ beliefs }), seats: ['South', 'West', 'North'] })),
    ['South', 'West', 'North']);
});

test('over the moves the panel says only what is needed to read and press them, and where the numbers come from is folded at its foot', async t => {
  t.after(() => playNetwork(undefined));
  const beliefs = readBeliefs(new Float32Array(3 * 34).fill(-5), [13, 13, 10]);
  const plain = markup => markup.replace(/<!--[^]*?-->/g, '').replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
  for (const network of NETWORKS) {
    playNetwork(network.version);
    const body = await html('AgentWeights.svelte', { analysis: analysis({ value: -1.25, beliefs }), onchoose() {}, verb: 'Record' });
    const [over, rest] = body.split('<div class="weight-list'), [shown, folded] = rest.split('<details class="about');
    assert.deepEqual([...over.matchAll(/<p\b[^>]*>([^<]*)<\/p>/g)].map(([, said]) => said), ['Weights are preferences, not win probabilities. Press a move to record it.']);
    assert.match(plain(shown), /Reading the other hands How many copies of a tile it expects each to hold\./);
    assert.match(plain(folded), /^[^>]*> About these numbers Trained .* (?:probability|win probability)\. Trained AI learned to read the other hands from the hands themselves, by the discards and calls it can see\.$/);
  }
  // With neither an estimate nor a reading there is nothing to fold.
  assert.doesNotMatch(await html('AgentWeights.svelte', { analysis: analysis({ value: null }), onchoose() {} }), /<details/);
});

test('built-in selection does not acquire percentages or a riichi probability group', async () => {
  const body = await html('AgentWeights.svelte', { analysis: { agent: 'club', kind: 'selection', choice: reachA,
    choices: [{ ...reachA, weight: 1 }, { ...discard, weight: 0 }] } });
  assert.match(body, /<strong[^>]*>Agent choice<\/strong>/);
  assert.match(body, /<strong>Club<\/strong>/);
  assert.doesNotMatch(body, /<meter |\d\.\d%|Riichi declaration weight|Estimated (training|placement) reward/);
});

test("a move one of the last hand's rules made says so after the next choice, the rule's line its title and, to a screen reader, said in full", async () => {
  // The probe: the network put 97% on a riichi on the 9 circles and 1% on
  // their plain discard, which the rule throws, the tile keeping it first.
  const plain = { kind: 'discard', tile: '9p', label: 'Discard 9p', weight: .01 };
  const reach = { kind: 'riichi', tile: '9p', label: 'Riichi 9p', weight: .97, conditionalWeight: 1 };
  const other = { kind: 'discard', tile: '3s', label: 'Discard 3s', weight: .02 };
  const advised = ruled => analysis({ choice: plain, choices: [reach, other, plain], ruled });
  const line = markup => /<div class="recommendation[^"]*">([^]*?)<\/div>/.exec(markup)[1];
  const body = await html('AgentWeights.svelte', { analysis: advised({ rules: [DAMA_RULE] }), onchoose() {} });
  assert.match(seen(line(body)), /Next choice: Discard 9p · by rule$/);
  assert.match(line(body), new RegExp(`<span class="rule[^"]*" title="${DAMA_LINE}">by rule</span>`));
  assert.match(heard(line(body)), /Next choice: Discard 9p, by rule \(last hand: every win leaves it first, so no riichi\)$/);
  // The rows keep the network's weights: the riichi it wanted on top, and
  // the move played ringed with its own small weight.
  assert.match(body, /class="weight-row[^"]*\bbest\b[^"]*" data-choice="Discard 9p"/);
  assert.equal((body.match(/class="weight-row[^"]*\bbest\b/g) ?? []).length, 1);
  assert.match(body, /97\.0%/); assert.match(body, /1\.0%/); assert.match(body, /100\.0%/);
  // Both rules: decline's line, then dama's.
  const both = line(await html('AgentWeights.svelte', { analysis: advised({ rules: [DECLINE_RULE, DAMA_RULE] }) }));
  assert.match(both, new RegExp(`title="${DECLINE_LINE} · ${DAMA_LINE}">by rule<`));
  assert.match(heard(both), /, by rule \(last hand: this win would leave it last; last hand: every win leaves it first, so no riichi\)$/);
  // No rule, and Club, which no rule plays: no tag.
  assert.doesNotMatch(await html('AgentWeights.svelte', { analysis: advised(null) }), /by rule|visually-hidden/);
  assert.doesNotMatch(await html('AgentWeights.svelte', { analysis: { agent: 'club', kind: 'selection', choice: plain,
    choices: [{ ...plain, weight: 1 }, { ...reach, weight: 0 }] } }), /by rule/);
});

test('trained advice names the network that gave it by version', async () => {
  const body = await html('AgentWeights.svelte', { analysis: analysis() });
  assert.match(body, new RegExp(`<strong>Trained ${MANIFEST.version.replaceAll('.', '\\.')}</strong>`));
});

test('historical review distinguishes shared declaration weights from different conditional discards', async () => {
  const body = await html('ReviewPreference.svelte', { note: { advised_kind: 'riichi', played_kind: 'riichi', agreed: false,
    preferred_weight: .8, played_weight: .8, preferred_conditional_weight: .75, played_conditional_weight: .25 } });
  assert.equal((body.match(/to declare riichi/g) ?? []).length, 2);
  assert.match(body, /Discard given riichi: 75\.0%/);
  assert.match(body, /Discard given riichi: 25\.0%/);
  assert.doesNotMatch(body, /60\.0%/);
});

test("the preference line's title says what its percentages are, and at a riichi that its two weights are separate decisions", async () => {
  const title = markup => /<p class="policy-preference[^"]*" title="([^"]*)"/.exec(markup)?.[1];
  const weights = 'How strongly Trained AI prefers each move, not a chance of winning';
  const discards = { advised_kind: 'discard', played_kind: 'discard', agreed: false, preferred_weight: .8, played_weight: .1 };
  const plain = await html('ReviewPreference.svelte', { note: discards });
  assert.equal(title(plain), weights);
  // Asked for, not read: nothing of it in the line's own words.
  assert.doesNotMatch(text(plain), /chance of winning|separate decisions/);
  // A riichi on the line, Trained AI's, the player's or one they both
  // declared, adds that its declaration and its discard are not one move.
  const reach = { preferred_conditional_weight: .75, played_conditional_weight: .25 };
  for (const kinds of [{ advised_kind: 'riichi' }, { played_kind: 'riichi' }, { advised_kind: 'riichi', played_kind: 'riichi', agreed: true }]) {
    assert.equal(title(await html('ReviewPreference.svelte', { note: { ...discards, ...reach, ...kinds } })),
      `${weights}. Declaring riichi and the discard given riichi are weighed as separate decisions, not as one move.`, JSON.stringify(kinds));
  }
});

test("the preference line says \"by rule\" in place of the weight of a move one of the last hand's rules made, its line the title and said in full", async () => {
  // The probe, the player declaring riichi on the tile the rule threw
  // undeclared: the player's move keeps its weights.
  const note = { advised_kind: 'discard', advised_tile: '9p', played_kind: 'riichi', played_tile: '9p', agreed: false,
    preferred_weight: .01, played_weight: .97, preferred_conditional_weight: null, played_conditional_weight: 1, ruled: { rules: [DAMA_RULE] } };
  const body = await html('ReviewPreference.svelte', { note });
  assert.equal(seen(body), 'Trained preference: by rule · Your move: 97.0% to declare riichi · Discard given riichi: 100.0%');
  assert.equal(heard(body), 'Trained preference, by rule (last hand: every win leaves it first, so no riichi) · Your move: 97.0% to declare riichi '
    + '· Discard given riichi: 100.0%');
  assert.match(body, new RegExp(`<strong class="rule[^"]*" title="${DAMA_LINE}">by rule</strong>`));
  assert.doesNotMatch(body, /1\.0%/, "the rule's move is not weighed");
  // Agreed, the line says the rule alone; two rules give both lines.
  const agreed = await html('ReviewPreference.svelte', { note: { ...note, played_kind: 'discard', agreed: true, ruled: { rules: [DECLINE_RULE, DAMA_RULE] } } });
  assert.equal(seen(agreed), 'Trained preference: by rule');
  assert.match(agreed, new RegExp(`title="${DECLINE_LINE} · ${DAMA_LINE}">by rule<`));
  // Silent-last's line, alone and after decline's.
  const silent = await html('ReviewPreference.svelte', { note: { ...note, ruled: { rules: [SILENT_RULE] } } });
  assert.equal(seen(silent), 'Trained preference: by rule · Your move: 97.0% to declare riichi · Discard given riichi: 100.0%');
  assert.equal(heard(silent), 'Trained preference, by rule (last hand: no win could lift it off last, so no riichi) · Your move: 97.0% to declare riichi '
    + '· Discard given riichi: 100.0%');
  assert.match(silent, new RegExp(`title="${SILENT_LINE}">by rule<`));
  const both = await html('ReviewPreference.svelte', { note: { ...note, played_kind: 'discard', agreed: true, ruled: { rules: [DECLINE_RULE, SILENT_RULE] } } });
  assert.match(both, new RegExp(`title="${DECLINE_LINE} · ${SILENT_LINE}">by rule<`));
  // Heard, each line begun in lower case and the two apart by a semicolon.
  assert.equal(heard(both), 'Trained preference, by rule (last hand: this win would leave it last; last hand: no win could lift it off last, '
    + 'so no riichi)');
  // No rule, the weight as ever.
  assert.equal(seen(await html('ReviewPreference.svelte', { note: { ...note, ruled: null } })),
    'Trained preference: 1.0% · Your move: 97.0% to declare riichi · Discard given riichi: 100.0%');
});

test('historical unevaluated riichi and unscored moves never acquire invented percentages', async () => {
  const body = await html('ReviewPreference.svelte', { note: { advised_kind: 'discard', played_kind: 'riichi', agreed: false,
    preferred_weight: .8, played_weight: .2, preferred_conditional_weight: null, played_conditional_weight: null } });
  assert.match(body, /Discard given riichi: Not evaluated/);
  const unscored = await html('ReviewPreference.svelte', { note: { advised_kind: 'discard', played_kind: 'concealed-kan', agreed: false,
    preferred_weight: .8, played_weight: null } });
  assert.match(unscored, /Your move:/); assert.match(unscored, /Unscored/);
  assert.doesNotMatch(unscored, /NaN%|undefined%|given riichi/);
});
