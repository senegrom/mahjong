import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import test from 'node:test';
import init, { Game } from '../src/wasm/riichi.js';
import { MatchSession } from '../src/lib/session.js';
import { callLabel, endsGame, openHands, overtaken, paymentWords, percent, points, quadOnOffer, shapeWords, signed, tableNews, unseenTileCounts, waitsLeft, winValue } from '../src/lib/ui.js';
import { SEAT_NAMES, TILE_TYPES, tileWords } from '../src/lib/tiles.js';
await init({ module_or_path: readFileSync(new URL('../src/wasm/riichi_bg.wasm', import.meta.url)) });

test('a win is headlined by what it is worth: a ron by its total, a self-draw by its shares', () => {
  const win = (by, total, fromDealer, fromEachOther) => ({ by, payments: { total, from_dealer: fromDealer, from_each_other: fromEachOther } });
  // A mangan: 8,000 for anyone else, paid 2,000 by each other player and
  // 4,000 by the dealer; 12,000 for the dealer, 4,000 from each.
  assert.equal(winValue(win('self-draw', 8000, 4000, 2000)), '2,000 / 4,000');
  assert.equal(winValue(win('self-draw', 12000, 0, 4000)), '4,000 all');
  assert.equal(winValue(win('discard', 8000, 0, 0)), '8,000');
  // A counter adds 100 to every share of a self-draw.
  assert.equal(winValue(win('self-draw', 2300, 1100, 600)), '600 / 1,100');
});

test('a payment is worded by who paid it: shares, the discarder, and whoever is liable for the hand they fed', () => {
  const win = (by, total, fromDealer = 0, fromEachOther = 0) => ({ by, payments: { total, from_dealer: fromDealer, from_each_other: fromEachOther } });
  const names = { east: 'East', south: 'you', west: 'West', north: 'North' }, nameOf = seat => names[seat];
  const paid = (payers, liable = null) => ({ payers: Object.entries(payers).map(([seat, share]) => ({ seat, points: share })), liable });
  assert.equal(paymentWords(win('self-draw', 6000, 0, 2000), paid({ south: 2000, west: 2000, north: 2000 }), nameOf), '2,000 from each');
  assert.equal(paymentWords(win('self-draw', 8000, 4000, 2000), paid({ east: 4000, south: 2000, north: 2000 }), nameOf), '4,000 from the dealer and 2,000 from the others');
  assert.equal(paymentWords(win('discard', 8000), paid({ west: 8000 }), nameOf), '8,000 from West');
  assert.equal(paymentWords(win('discard', 1300), paid({ south: 1300 }), nameOf), '1,300 from you');
  // Big Three Dragons: one player had fed the third dragon set. A self-draw
  // is theirs alone to pay, and its headline is the whole; a ron they share
  // with the discarder, who is named first.
  const alone = win('self-draw', 48000, 0, 16000), west = paid({ west: 48000 }, 'west');
  assert.equal(paymentWords(alone, west, nameOf), '48,000 from West (liable)');
  assert.equal(winValue(alone, west), '48,000');
  assert.equal(winValue(alone, paid({ south: 16000, west: 16000, north: 16000 })), '16,000 all');
  assert.equal(paymentWords(win('discard', 48000), paid({ south: 24000, north: 24000 }, 'south'), nameOf), '24,000 from North and 24,000 from you (liable)');
});

test('points are written one way in every browser: commas, and the true minus for a debt', () => {
  const own = Number.prototype.toLocaleString;
  // A browser set to German: a number that names no language is written in it.
  Number.prototype.toLocaleString = function (language = 'de', options) { return own.call(this, language, options); };
  try {
    assert.equal((30000).toLocaleString(), '30.000', 'the control');
    assert.deepEqual([30000, 0, -8800, 1234567].map(points), ['30,000', '0', '−8,800', '1,234,567']);
    assert.deepEqual([2000, -2000, 0].map(signed), ['+2,000', '−2,000', '0']);
    assert.equal(winValue({ by: 'self-draw', payments: { total: 8000, from_dealer: 4000, from_each_other: 2000 } }), '2,000 / 4,000');
    assert.equal(points(null), '', 'a field left empty');
  } finally { Number.prototype.toLocaleString = own; }
  // No screen writes a number in the browser's own language by itself.
  const left = readdirSync(new URL('../src', import.meta.url), { recursive: true }).filter(name => /\.(svelte|js|ts)$/.test(name) && !/^wasm/.test(name))
    .filter(name => readFileSync(new URL(`../src/${name.replaceAll('\\', '/')}`, import.meta.url), 'utf8').includes('toLocaleString()'));
  assert.deepEqual(left, []);
});

test('the game ends at South 4 unless the dealer deals again', () => {
  const at = (round, kyoku, outcome, phase = 'over') => ({ round, kyoku, phase, outcome });
  const draw = (...tenpai) => ({ kind: 'draw', wins: [], tenpai }), win = (...seats) => ({ kind: 'win', wins: seats.map(seat => ({ seat })), tenpai: [] });
  assert.equal(endsGame(at('south', 4, draw('west'))), true);
  assert.equal(endsGame(at('south', 4, draw())), true);
  assert.equal(endsGame(at('south', 4, draw('east', 'west'))), false, 'the dealer waits, and deals again');
  assert.equal(endsGame(at('south', 4, win('south', 'north'))), true);
  assert.equal(endsGame(at('south', 4, win('south', 'east'))), false, 'the dealer is among the winners');
  assert.equal(endsGame(at('south', 3, draw())), false);
  assert.equal(endsGame(at('east', 4, draw())), false);
  assert.equal(endsGame(at('south', 4, null, 'act')), false, 'not while it is played');
});

test('a call that another beat is said by whose it was', () => {
  const table = (mine, west, phase = 'act') => ({ phase, pending_discard: '7m', seats: [
    { seat: 'south', melds: mine }, { seat: 'west', melds: west }, { seat: 'north', melds: [] }, { seat: 'east', melds: [] }] });
  const set = (kind, tile) => ({ kind, tiles: [], claimed_tile: tile }), old = set('pon', '1z');
  const before = table([], [old], 'call');
  assert.equal(overtaken(before, table([], [old, set('pon', '7m')])), "West's pon took the tile.");
  assert.equal(overtaken(before, table([], [old, set('claimed-kan', '7m'), set('chii', '2s')])), "West's kan took the tile.");
  assert.equal(overtaken(before, table([set('chii', '7m')], [old])), '', 'the call was made');
  assert.equal(overtaken(before, table([], [old, set('pon', '7m')], 'over')), '', 'the result says what happened');
  assert.equal(overtaken(before, table([], [old, set('pon', '9s')])), '', 'a set made of another tile later');
  // A quad of the player's own turn claims no tile, and nor does another's.
  assert.equal(overtaken({ ...before, pending_discard: null }, table([], [old, set('concealed-kan', null)])), '');
});

/** The tiles the end of a hand lays face up, each once, besides those that lay so already: what each other winner holds and
 * drew to win, the tile a discard was won on, the ura indicators, and at a draw every other waiting hand. */
function laidOpen(view, tenpaiHands) {
  const { wins, line } = view.outcome, own = view.seats[0].seat, others = wins.filter(win => win.seat !== own);
  return [...others.flatMap(win => win.hand), ...others.filter(win => win.by === 'self-draw').map(win => win.winning_tile),
    ...(wins[0]?.by === 'discard' && !/robs/.test(line) ? [wins[0].winning_tile] : []),
    ...(wins.find(win => win.ura_indicators.length)?.ura_indicators ?? []), ...tenpaiHands.filter(hand => hand.seat !== own).flatMap(hand => hand.hand)];
}

test('after a hand is over every tile in sight is counted once: the one it was won on, the hands laid open and the ura indicators too', () => {
  const met = { ron: 0, drawn: 0, ura: 0, waiting: 0 };
  for (let seed = 1; seed <= 12; seed++) {
    const match = new MatchSession(Game, seed, 'club', { formerClub: true });
    try {
      match.advance(false);
      for (let step = 0; step < 700 && !match.over; step++) {
        const view = match.view, mine = view.seats[0];
        if (view.phase === 'over') {
          const hands = match.tenpaiHands, counts = unseenTileCounts(view, hands), open = laidOpen(view, hands), wins = view.outcome.wins;
          for (const tile of TILE_TYPES) {
            let seen = [...mine.hand, ...view.dora_indicators, ...open].filter(held => held === tile).length;
            for (const seat of view.seats) {
              seen += seat.discards.filter(discard => discard.tile === tile && !discard.claimed).length;
              for (const meld of seat.melds) seen += meld.tiles.filter(held => held === tile).length;
            }
            assert.ok(seen <= 4, `seed ${seed}: no ${tile} is counted twice`);
            assert.equal(counts.get(tile), 4 - seen, `seed ${seed}: ${tile}`);
          }
          assert.deepEqual(waitsLeft(view, counts), view.waits.map(tile => counts.get(tile)));
          met.ron += Number(wins[0]?.by === 'discard'); met.drawn += Number(wins[0]?.by === 'self-draw');
          met.ura += Number(wins.some(win => win.ura_indicators.length)); met.waiting += hands.filter(hand => hand.seat !== mine.seat).length;
          // Who paid, by the engine: as much as the win is worth.
          assert.deepEqual(match.winPayers.map(paid => paid.payers.reduce((sum, payer) => sum + payer.points, 0)), view.outcome.wins.map(entry => entry.payments.total));
          match.apply({ type: 'next' });
        } else {
          assert.deepEqual(match.winPayers, []);
          assert.deepEqual(waitsLeft(view, unseenTileCounts(view)), view.waits_left, 'while it is played the engine counts');
          const choices = match.choices, choice = choices.find(c => c.kind === 'pass') ?? choices.find(c => c.kind === 'discard' && c.tile === mine.drawn) ?? choices.find(c => c.kind === 'discard') ?? choices[0];
          match.apply({ type: 'choose', kind: choice.kind, tile: choice.tile ?? null });
        }
        match.advance(false);
      }
    } finally { match.dispose(); }
  }
  assert.ok(met.ron > 5 && met.drawn > 2 && met.ura > 2 && met.waiting > 2, JSON.stringify(met));
});

test('a finished hand\'s waits count what its end laid face up as seen, where the engine still has it unseen', () => {
  // Played by Club, whose hands wait: in these games hands end by a ron on a
  // tile the player was waiting on too, or lay such a tile open.
  let shared = 0, fewer = 0;
  for (const seed of [1, 3, 4, 5]) {
    const match = new MatchSession(Game, seed, 'club', { formerClub: true });
    try {
      match.advance(false);
      for (let step = 0; step < 250 && !match.over; step++) {
        const view = match.view, win = view.outcome?.wins[0];
        if (view.phase === 'over') {
          const hands = match.tenpaiHands, open = laidOpen(view, hands), left = waitsLeft(view, unseenTileCounts(view, hands));
          assert.deepEqual(left, view.waits_left.map((unseen, index) => unseen - open.filter(tile => tile === view.waits[index]).length), `seed ${seed}: ${view.outcome.line}`);
          shared += Number(win?.by === 'discard' && view.waits.includes(win.winning_tile));
          fewer += Number(left.some((unseen, index) => unseen < view.waits_left[index] - Number(win?.by === 'discard' && view.waits[index] === win.winning_tile)));
          match.apply({ type: 'next' });
        } else {
          const pick = match.engine.agent_pick('club');
          match.apply({ type: 'choose', kind: pick.kind, tile: pick.tile ?? null });
        }
        match.advance(false);
      }
    } finally { match.dispose(); }
  }
  assert.ok(shared >= 4, `${shared} such hands`);
  assert.ok(fewer >= 4, `${fewer} waits with a tile among the hands laid open or the ura indicators`);
});

test('a player who does not see the table is told each tile the others threw and each they drew, and nothing that is said elsewhere', () => {
  const met = { thrown: 0, riichi: 0, offered: 0, drawn: 0 };
  for (let seed = 1; seed <= 8; seed++) {
    const match = new MatchSession(Game, seed, 'club', { formerClub: true });
    try {
      match.advance(false);
      let heard = 0;
      for (let step = 0; step < 300 && match.view.phase !== 'over'; step++) {
        const { view, choices } = match, me = view.seats[0], lines = match.events.slice(heard), others = lines.filter(line => !line.startsWith(`${SEAT_NAMES[me.seat]} `));
        heard = match.events.length;
        // The tiles in the order thrown, a riichi's among them, by whose they are.
        const thrown = others.filter(line => /discards|declares riichi/.test(line)).map(line => `${line.split(' ')[0]}: ${/ the (.*)$/.exec(line)[1]}.`);
        const drawn = view.phase === 'act' && me.drawn ? [`You drew the ${tileWords(me.drawn)}.`] : [];
        // A tile on offer is said by the call itself.
        if (view.phase === 'call') { met.offered++; assert.ok(thrown.pop().endsWith(`: ${tileWords(view.pending_discard)}.`)); }
        const news = tableNews(lines, view);
        assert.equal(news, [...thrown, ...drawn].join(' '), `seed ${seed}, step ${step}`);
        // A match opened again tells what came since the player's last move, not the whole hand.
        if (lines.some(line => line.startsWith(`${SEAT_NAMES[me.seat]} `))) assert.equal(tableNews(match.events, view), news);
        assert.doesNotMatch(news, /riichi|call|triplet|sequence/);
        met.thrown += thrown.length; met.drawn += drawn.length; met.riichi += others.filter(line => /riichi/.test(line)).length;
        const choice = choices.find(c => c.kind === 'pass') ?? choices.find(c => c.kind === 'discard' && c.tile === me.drawn) ?? choices.find(c => c.kind === 'discard') ?? choices[0];
        match.apply({ type: 'choose', kind: choice.kind, tile: choice.tile ?? null });
        match.advance(false);
      }
    } finally { match.dispose(); }
  }
  assert.ok(met.thrown > 200 && met.riichi > 2 && met.offered > 5 && met.drawn > 80, JSON.stringify(met));
  // A quad that may be robbed is no discard: the one before it is still told.
  const quad = { phase: 'call', pending_discard: '7z', pending_from: 'west', seats: [{ seat: 'south', melds: [], drawn: null },
    { seat: 'west', melds: [{ kind: 'extended-kan', tiles: ['7z', '7z', '7z', '7z'] }] }] };
  assert.equal(tableNews(['South discards the east wind', 'West discards the 9 bamboo', 'West extends a triplet of red dragon'], quad), 'West: 9 bamboo.');
});

test('a chii that a pon beat is not in the history, and the player is told whose pon it was', () => {
  const match = new MatchSession(Game, 193, 'club', { formerClub: true });
  try {
    match.advance(false);
    const play = (kind, tile = null) => { match.apply({ type: 'choose', kind, tile }); match.advance(false); };
    play('discard', '6s'); play('pass'); play('discard', '8m'); play('discard', '1s'); play('discard', '9s');
    const before = match.view, said = match.events.length;
    assert.equal(before.seats[0].seat, 'north');
    assert.ok(match.choices.some(choice => choice.kind === 'chii' && choice.tile === '6m'));
    play('chii', '6m');
    const since = match.events.slice(said);
    assert.equal(since[0], 'East calls a triplet');
    assert.ok(!since.some(line => /^North calls/.test(line)), since.join('; '));
    assert.equal(match.view.seats[0].melds.length, before.seats[0].melds.length);
    assert.equal(overtaken(before, match.view), "East's pon took the tile.");
  } finally { match.dispose(); }
});

test('the result sheet, the standings and the advisers share one way of writing their figures', () => {
  assert.equal(percent(0.8), '80.0%');
  assert.equal(percent(0), '0.0%');
  assert.equal(percent(0.0004), '<0.1%', 'a weight too small to show is not shown as none');
});

test('a change of points is written one way everywhere: a plus for a gain, the true minus for a loss, a bare 0 for none', () => {
  // Play's result and standings, a guided settlement and the review's list of
  // hands all write a change with this one function.
  assert.equal(signed(8000), '+8,000');
  assert.equal(signed(-2000), '−2,000', 'the minus is U+2212, not a hyphen');
  assert.equal(signed(0), '0', 'no change has no sign');
  assert.equal(signed(-0), '0', 'nor has a negative nought');
  assert.equal(signed(300), '+300');
  assert.equal(signed(-700), '−700');
  assert.equal(signed(1234567), '+1,234,567');
  assert.equal(signed(-1234567), '−1,234,567');
  assert.doesNotMatch(signed(-2000), /-/, 'never a hyphen');
});

test("the line under a hand says how far it is from a wait in the same words in Play and in Watch", () => {
  assert.equal(shapeWords(-1), 'Complete tile shape');
  assert.equal(shapeWords(0), 'Ready hand');
  assert.equal(shapeWords(1), '1 tile from a wait');
  assert.equal(shapeWords(2), '2 tiles from a wait');
  assert.equal(shapeWords(6), '6 tiles from a wait');
  // Both lines ask it, and neither writes the words out itself.
  for (const path of ['../src/lib/app/PlayerHand.svelte', '../src/lib/AgentWatch.svelte']) {
    const source = readFileSync(new URL(path, import.meta.url), 'utf8');
    assert.match(source, /\{shapeWords\(/, path);
    assert.match(source, /handDistance\(view, discardHints, /, path);
    assert.doesNotMatch(source, /Complete tile shape|from a wait|Ready hand/, path);
  }
});

test('at an exhaustive draw every waiting hand is laid open, and at no other time is an opponent\'s hand told', () => {
  let draws = 0, own = 0, opponents = 0, kept = 0;
  for (let seed = 1; seed <= 6; seed++) {
    const match = new MatchSession(Game, seed, 'club', { formerClub: true });
    try {
      match.advance(false);
      for (let step = 0; step < 900 && !match.over; step++) {
        const view = match.view, hands = match.tenpaiHands;
        if (view.phase !== 'over' || view.outcome.kind !== 'draw') {
          assert.deepEqual(hands, [], `seed ${seed}, step ${step}`);
          assert.equal(openHands(view, hands), null, 'the table keeps every hand face down');
        } else {
          draws++;
          assert.deepEqual(hands.map(hand => hand.seat), view.outcome.tenpai);
          for (const { seat, hand, melds, waits } of hands) {
            const at = view.seats.find(entry => entry.seat === seat);
            assert.equal(hand.length, at.hand_size);
            assert.equal(hand.length + 3 * melds.length, 13);
            assert.deepEqual(melds, at.melds, 'its sets as the table shows them');
            assert.ok(waits.length > 0);
            if (at !== view.seats[0]) { opponents++; continue; }
            own++;
            assert.deepEqual([hand, waits], [at.hand, view.waits], 'the player\'s own hand, as they hold it');
          }
          // The table turns up those hands and no other.
          const table = openHands(view, hands);
          assert.deepEqual(table?.map(entry => entry && entry.seat) ?? [], hands.length ? view.seats.map(({ seat }) => (view.outcome.tenpai.includes(seat) ? seat : null)) : []);
          for (const entry of table ?? []) if (entry) assert.equal(entry.drawn, null);
          kept += 4 - hands.length;
        }
        if (view.phase === 'over') match.apply({ type: 'next' });
        else {
          // Club plays for the player, whose hand then waits at some of the draws.
          const pick = match.engine.agent_pick('club');
          match.apply({ type: 'choose', kind: pick.kind, tile: pick.tile ?? null });
        }
        match.advance(false);
      }
    } finally { match.dispose(); }
  }
  assert.ok(draws > 0 && own > 0 && opponents > 0 && kept > 0, `${draws} draws, ${own} of the player's hands and ${opponents} opponents' opened, ${kept} kept back`);
});

test('a call window offers a quad to be robbed only where the seat offering it holds that quad', () => {
  const quad = (kind, tile = '7z') => ({ kind, tiles: Array(4).fill(tile), from: kind === 'concealed-kan' ? 'self' : 'left', claimed_tile: null });
  const offering = melds => ({ phase: 'call', pending_discard: '7z', pending_from: 'west',
    seats: [{ seat: 'south', melds: [] }, { seat: 'west', melds }, { seat: 'north', melds: [quad('claimed-kan', '2m')] }] });
  assert.equal(quadOnOffer(offering([quad('concealed-kan')])), 'concealed-kan');
  assert.equal(quadOnOffer(offering([quad('pon', '1m'), quad('extended-kan')])), 'extended-kan');
  assert.equal(quadOnOffer(offering([quad('extended-kan', '1m')])), null, 'a quad of another tile');
  assert.equal(quadOnOffer(offering([])), null, 'an ordinary discard');
  assert.equal(quadOnOffer({ ...offering([quad('concealed-kan')]), phase: 'act' }), null, 'the quad went ahead');
  assert.equal(callLabel({ kind: 'ron' }, true), 'Ron — rob the quad');
  assert.equal(callLabel({ kind: 'ron' }), 'Ron — win on discard');
});

// Saves taken before format 7, replayed on an engine that shows the same
// position the way format 7 does. The engine stands in for the real one so
// each difference can be set out on its own.
const quad = { kind: 'extended-kan', tiles: ['1p', '1p', '1p', '1p'], from: 'left', claimed_tile: '1p' };
const others = ['south', 'west', 'north'].map((wind, index) => ({ player: index + 1, controller: 'club', seat: wind, hand_size: 13,
  hand: [], drawn: null, melds: [], discards: [], score: 25000, riichi: false, turn: false }));
/** East, the player, has added the drawn fourth 1 circles to its triplet. */
const declared = (extra = {}) => ({ round: 'east', kyoku: 1, hands_played: 0, counters: 0, riichi_sticks: 0, wall: 40,
  dora_indicators: ['3z'], phase: 'call', pending_discard: '1p', pending_from: 'east', dora_types: ['4z'], outcome: null,
  waits: ['9s'], waits_left: [3], dora: [], shanten: 0, furiten: false, safe: [],
  seats: [{ player: 0, controller: 'human', seat: 'east', hand_size: 10, hand: ['2m', '3m', '4m', '5m', '6m', '7m', '7s', '8s', '9s', '9s'],
    drawn: null, melds: [quad], discards: [], score: 25000, riichi: false, turn: true }, ...structuredClone(others)], ...extra });
/** The same once South has robbed the quad. */
const robbed = (line, payments = true) => declared({ phase: 'over', pending_discard: '1p', outcome: { kind: 'win', line, tenpai: [],
  changes: [-1300, 1300, 0, 0], wins: [{ seat: 'south', by: 'discard', from: 'east', hand: ['2p', '3p'], melds: [], winning_tile: '1p',
    yaku: [{ id: 'RobbingAQuad', tile: null, name: 'Robbing a Quad', han: 1 }], scoring: null, han: 2, dora: 0, dora_types: ['4z'],
    dora_indicators: ['3z'], ura_indicators: [], ura_dora: 0, fu: 30, limit: null, payment: '1300 from the discarder', bets: 0,
    ...(payments ? { payments: { total: 1300, from_dealer: 0, from_each_other: 0 } } : {}) }] } });
const replaying = view => class {
  view() { return structuredClone(view); }
  choices() { return []; }
  advance() { return []; }
  play_former_club() {}
  needs_opponent_move() { return false; }
  game_is_over() { return false; }
  hand_is_over() { return view.phase === 'over'; }
  free() {}
};
const save = (view, format = 6) => JSON.stringify({ version: 1, format, seed: 5, difficulty: 'club', opponents: ['club', 'club', 'club'],
  commands: [], state: JSON.stringify([view, [], false]) });
const restores = (now, before, format) => {
  const session = MatchSession.restore(replaying(now), save(before, format));
  try { return session.snapshot(); } finally { session.dispose(); }
};
/** What a format-6 engine showed: East's hand with the tile it had drawn
 * before the quad held apart, whether or not the hand still held it. */
const held = (view, drawn, hand = view.seats[0].hand) => {
  const old = structuredClone(view);
  Object.assign(old.seats[0], { drawn, hand });
  return old;
};

test('a format-6 save taken while the player\'s quad could be robbed still restores, and is saved as format 7', () => {
  // The quad took the drawn tile: the old view held a fifth 1 circles apart.
  const now = declared();
  assert.equal(restores(now, held(now, '1p')).format, 7);
  // The quad took a tile held from before, and the tile drawn this turn is
  // in the hand: the old view held it apart, and read no waits from the
  // hand without it.
  const kept = declared({ seats: [{ ...declared().seats[0], hand: ['2m', '3m', '4m', '5m', '6m', '7m', '5s', '7s', '8s', '9s'] }, ...others] });
  const old = held(kept, '5s', ['2m', '3m', '4m', '5m', '6m', '7m', '7s', '8s', '9s']);
  Object.assign(old, { waits: [], waits_left: [] });
  assert.equal(restores(kept, old).format, 7);
  // Every tile is still compared: a different hand is refused, and so is the
  // old view in a format-7 save, which shows no tile held apart there.
  assert.throws(() => restores(now, held(now, '1p', ['2m', '3m', '4m', '5m', '6m', '7m', '7s', '8s', '9s', '9p'])), /saved by another version of the game/);
  assert.throws(() => restores(now, held(now, '1p'), 7), /saved by another version of the game/);
  // In the middle of a turn the tile held apart is the drawn tile, as before.
  const acting = declared({ phase: 'act', pending_discard: null, pending_from: null });
  assert.throws(() => restores(acting, held(acting, '1p')), /saved by another version of the game/);
});

test('a format-6 save of a robbed quad\'s result still restores, without the numbers or words format 7 added', () => {
  const now = robbed("South robs East's quad");
  assert.equal(restores(now, held(robbed("South wins on East's discard", false), '1p')).format, 7);
  // The sentence and every other part of the win are still compared.
  const other = held(robbed("South wins on East's discard", false), '1p');
  other.outcome.wins[0].payment = '2000 from the discarder';
  assert.throws(() => restores(now, other), /saved by another version of the game/);
  assert.throws(() => restores(now, held(robbed("West wins on East's discard", false), '1p')), /saved by another version of the game/);
});

// Real saves the page wrote in format 6, at 4374bc0: a non-dealer's mangan by
// self-draw; the player's added quad robbed, once with the fourth tile just
// drawn and once with it held from before and another tile just drawn; and a
// window to rob a Trained opponent's added quad.
const saves = JSON.parse(readFileSync(new URL('./fixtures/format6-saves.json', import.meta.url)));
const restore = saved => MatchSession.restore(Game, JSON.stringify(saved));

test('real format-6 saves restore and show what format 7 adds: the value, no fifth tile, a robbed quad', () => {
  const checks = {
    selfDraw(view, old) {
      const win = view.outcome.wins[0];
      assert.equal(win.payment, old.outcome.wins[0].payment);
      assert.equal(winValue(win), '2,000 / 4,000', 'the old headline read 4,000');
    },
    robbedDrawn(view, old) {
      // The quad holds all four 4 characters, and the old view held a fifth apart.
      assert.equal(old.seats[0].drawn, '4m');
      assert.equal(view.seats[0].drawn ?? null, null);
      assert.deepEqual(view.seats[0].hand, old.seats[0].hand);
      assert.equal(old.outcome.line, "North wins on South's discard");
      assert.equal(view.outcome.line, "North robs South's quad");
    },
    robbedHeld(view, old) {
      // The 6 bamboo just drawn is in the hand, no longer held apart.
      assert.equal(old.seats[0].drawn, '6s');
      assert.equal(view.seats[0].drawn ?? null, null);
      assert.deepEqual([...view.seats[0].hand].sort(), [...old.seats[0].hand, '6s'].sort());
      assert.equal(view.outcome.line, "South robs North's quad");
    },
    robbing(view, old, match) {
      // Compared as a save holds it, where a field with no value is absent.
      assert.deepEqual(JSON.parse(JSON.stringify(view)), old, 'nothing in the window differs');
      assert.equal(quadOnOffer(view), 'extended-kan');
      assert.deepEqual(match.choices.map(choice => choice.kind), ['ron', 'pass']);
      match.apply({ type: 'choose', kind: 'ron', tile: null });
      match.advance(false);
      assert.equal(match.view.outcome.line, "South robs North's quad");
      assert.ok(match.events.includes('South robs the quad'), match.events.join('\n'));
    },
  };
  assert.deepEqual(Object.keys(saves), Object.keys(checks));
  for (const [name, saved] of Object.entries(saves)) {
    assert.equal(saved.format, 6, name);
    const match = restore(saved);
    try {
      checks[name](match.view, JSON.parse(saved.state)[0], match);
      // Saved again, a match is format 7 and restores exactly.
      const again = restore(match.snapshot());
      try { assert.equal(again.stateKey(), match.stateKey()); assert.equal(again.snapshot().format, 7); } finally { again.dispose(); }
    } finally { match.dispose(); }
    // Read as format 7, each result is refused: the rules for older saves are
    // what let it in. The window looks the same in both.
    if (name !== 'robbing') assert.throws(() => restore({ ...saved, format: 7 }), /saved by another version of the game/, name);
  }
});

// Saves the published site wrote: five of 7 December 2026 in format 7, with
// the Club of that time, and thirteen of 25 December (cb835762, and f49ca1e8
// for the robbed quad) in format 8.
const published = JSON.parse(readFileSync(new URL('./fixtures/published-saves.json', import.meta.url)));

test('a match the published site saved still opens, whatever move or result it was left at', () => {
  const offered = new Set(), results = new Set(), refused = [];
  for (const [name, saved] of Object.entries(published)) {
    const [view, choices] = JSON.parse(saved.state);
    for (const choice of choices) offered.add(choice.kind);
    for (const line of view.outcome?.line.split('; ') ?? []) results.add(line.replaceAll(/East|South|West|North/g, 'X'));
    try { restore(saved).dispose(); } catch (error) { refused.push(`${name}: ${error.message}`); }
  }
  assert.deepEqual(refused, [], 'Players would lose the match they are in: the engine\'s view() or choices() answers otherwise than it did, or a built-in player '
    + 'moves otherwise. A higher save format alone does not help, since `comparable` in session.js compares formats 7 and 8 as they were written: the older one needs a rule there.');
  // What the saves have to show between them for the test to mean anything.
  assert.deepEqual([...offered].sort(), ['chii', 'concealed-kan', 'discard', 'extended-kan', 'kan', 'pass', 'pon', 'riichi', 'ron', 'tsumo']);
  assert.deepEqual([...results].sort(), ['Exhaustive draw', 'Exhaustive draw, nobody waiting', "X robs X's quad", 'X wins by self-draw', "X wins on X's discard"]);
});

test('every call and win after the player passes on a discard is in the hand history', () => {
  const seat = name => name[0].toUpperCase() + name.slice(1);
  let checked = 0;
  for (let seed = 1; seed <= 150; seed++) {
    const game = new Game(seed, 'club'); game.play_former_club();
    try {
      game.advance();
      for (let n = 0; n < 500 && !game.hand_is_over(); n++) {
        const view = game.view(), choices = game.choices();
        if (view.phase !== 'call') {
          const discard = choices.find(choice => choice.kind === 'discard') ?? choices[0];
          game.choose(discard.kind, discard.tile ?? undefined);
          game.advance();
          continue;
        }
        const melds = view.seats.map(other => other.melds.length);
        game.choose('pass');
        const now = game.view(), lines = game.advance();
        const caller = now.seats.findIndex((other, index) => index > 0 && other.melds.length > melds[index]);
        if (caller > 0) {
          checked++;
          assert.ok(lines.some(line => line.startsWith(`${seat(now.seats[caller].seat)} calls a`)), `seed ${seed}: ${lines}`);
        }
        for (const win of now.outcome?.wins ?? []) {
          if (win.by !== 'discard') continue;
          checked++;
          assert.ok(lines.some(line => [`${seat(win.seat)} wins on the discard`, `${seat(win.seat)} robs the quad`].includes(line)),
            `seed ${seed}: ${lines}`);
        }
      }
    } finally { game.free(); }
  }
  assert.ok(checked >= 5, `only ${checked} calls and wins followed a pass`);
});
