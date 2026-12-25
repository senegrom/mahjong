import { parsePhysical } from './physical-position.js';
import { TILE_TYPES } from './tiles.js';

const seat = n => Number.isInteger(n) && n >= 0 && n < 4;
const vector = a => Array.isArray(a) && a.length === 4 && a.every(Number.isSafeInteger);
const tiles = a => Array.isArray(a) && a.length <= 18 && a.every(t => TILE_TYPES.includes(t));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const sum = a => a.reduce((total, n) => total + n, 0);
const seats = a => Array.isArray(a) && a.length <= 4 && a.every(seat) && new Set(a).size === a.length;
const count = n => Number.isInteger(n) && n >= 0 && n <= 100;
const flags = a => Array.isArray(a) && a.length === 4 && a.every(value => typeof value === 'boolean');

/** Keep the last actionable position, not the already-over display position.
 * A ron tile remains at its source; each winning hand uses it for scoring
 * without manufacturing extra physical copies for multiple winners. */
export function rememberEnding(state, kind, winners = []) {
  if (!['ron', 'tsumo', 'draw', 'manual'].includes(kind) || !seats(winners)) throw new Error('Choose a valid hand result');
  state.ending = { kind, winners, position: structuredClone(state.position), nextSeat: state.nextSeat, needsDraw: state.needsDraw };
  delete state.settlement;
  delete state.draft;
  // The same result again, after Undo and a correction, gets its form back.
  const { kept } = state;
  if (kept?.draft && kept.kind === kind && same(kept.winners, winners)) state.draft = structuredClone(kept.draft);
}

/** What a scored result's form holds before it is settled, `state.draft`: who
 * is ticked as a winner and as tenpai, the tiles revealed for each seat, the
 * winning draw, the ura indicators and the furiten tick. It is kept with the
 * saved game as it is typed, so that a reload at the result, a look at
 * another mode or a tab the phone let go brings the form back; before, each
 * emptied every revealed hand. It is what was typed and no more: the scorer
 * checks it when the settlement is calculated, and the settlement, once
 * applied, keeps its own input and lets the draft go. */
export function validDraft(draft) {
  return Boolean(draft) && flags(draft.selected) && flags(draft.tenpai)
    && Array.isArray(draft.hands) && draft.hands.length === 4 && draft.hands.every(tiles)
    && tiles(draft.winning) && draft.winning.length <= 1 && tiles(draft.ura) && draft.ura.length <= 5
    && typeof draft.confirmed === 'boolean';
}

/** What Undo keeps beside the table (undoGuided): the form of the result it
 * took back, with the result it was for, or the tiles of the starting hand. */
const validKept = kept => Boolean(kept) && (Array.isArray(kept.hand) ? tiles(kept.hand) && kept.hand.length <= 14
  : ['ron', 'tsumo', 'draw'].includes(kept.kind) && seats(kept.winners) && validDraft(kept.draft));

/** Whether a state's draft is one a result's form could hold: well formed,
 * beside a scored result not yet settled. */
export function draftBelongs(state) {
  return ['ron', 'tsumo', 'draw'].includes(state.ending?.kind) && state.settlement == null && validDraft(state.draft);
}

/** A saved state's draft is only what was typed, so one that does not fit
 * costs the draft, never the game. An older build leaves it in place when it
 * settles the hand or moves on to the next, and reads this build's saves, so
 * a draft beside a settlement or after the hand is what a round trip through
 * it leaves. Read from a save, the draft goes. */
export function dropStrayDraft(state) {
  if (state && typeof state === 'object' && Object.hasOwn(state, 'draft') && !draftBelongs(state)) delete state.draft;
  if (state && typeof state === 'object' && Object.hasOwn(state, 'kept') && !validKept(state.kept)) delete state.kept;
  return state;
}

function validSettlement(result, ending) {
  return result && result.kind === ending.kind
    && vector(result.before) && vector(result.after) && vector(result.deltas)
    && result.deltas.every((n, i) => n === result.after[i] - result.before[i])
    && count(result.sticks_before) && count(result.sticks_after)
    && result.sticks_before === ending.position.riichi_sticks
    && same(result.before, ending.position.players.map(p => p.score))
    && sum(result.after) + result.sticks_after * 1000 === sum(result.before) + result.sticks_before * 1000
    && typeof result.repeat === 'boolean' && Number.isInteger(result.next_counters)
    && result.next_counters === (ending.kind === 'draw' || result.repeat ? ending.position.counters + 1 : 0)
    && Array.isArray(result.winners) && result.winners.length <= 3
    && seats(result.winners.map(w => w.seat)) && seats(result.tenpai)
    && (result.refunded_riichi == null || seat(result.refunded_riichi))
    && (result.hand_deltas == null || vector(result.hand_deltas))
    && result.winners.every(w => TILE_TYPES.includes(w.winning_tile) && tiles(w.hand)
      && Number.isInteger(w.han) && w.han >= 0 && Number.isInteger(w.fu) && w.fu >= 0
      && Number.isInteger(w.dora) && w.dora >= 0 && Number.isInteger(w.ura_dora) && w.ura_dora >= 0
      && (w.limit == null || ['mangan', 'haneman', 'baiman', 'sanbaiman', 'yakuman'].includes(w.limit))
      && tiles(w.indicators) && w.indicators.length <= 5 && tiles(w.ura_indicators) && w.ura_indicators.length <= 5
      && Number.isInteger(w.hand_payment) && w.hand_payment >= 0
      && Array.isArray(w.yaku) && w.yaku.length > 0 && w.yaku.length <= 50
      && w.yaku.every(y => typeof y.name === 'string' && y.name.length < 100 && Number.isInteger(y.han) && y.han >= 0 && typeof y.yakuman === 'boolean')
      && Array.isArray(w.fu_detail) && w.fu_detail.length <= 20
      && w.fu_detail.every(f => Array.isArray(f) && f.length === 2 && typeof f[0] === 'string' && f[0].length < 100 && Number.isInteger(f[1]) && f[1] >= 0))
    && (ending.kind === 'draw'
      ? result.winners.length === 0 && result.repeat === result.tenpai.includes(0) && result.sticks_after === result.sticks_before
      : result.winners.length > 0 && (ending.kind !== 'tsumo' || result.winners.length === 1)
        && ending.winners.every(i => result.winners.some(w => w.seat === i))
        && result.repeat === result.winners.some(w => w.seat === 0) && result.tenpai.length === 0 && result.sticks_after === 0);
}

/** State validation is also used for old undo snapshots. Legacy finished
 * hands lack an ending and remain explicitly manual; never replay them. */
export function validEndingState(state) {
  if (state.opening != null && !vector(state.opening)) return false;
  const ending = state.ending;
  if (ending == null) return state.settlement == null;
  if (state.stage !== 'over' || !['ron', 'tsumo', 'draw', 'manual'].includes(ending.kind)
    || !seats(ending.winners) || !seat(ending.nextSeat) || typeof ending.needsDraw !== 'boolean'
    || !parsePhysical(JSON.stringify({ version: 1, position: ending.position }))) return false;
  // The draft is no part of the table: a stray one is dropped as it is read
  // (dropStrayDraft) and refused as it is typed (editGuided).
  if (ending.kind === 'manual') return state.settlement == null;
  if (state.settlement == null) return same(state.position.players.map(p => p.score), ending.position.players.map(p => p.score))
    && state.position.riichi_sticks === ending.position.riichi_sticks;
  return validSettlement(state.settlement, ending)
    && same(state.position.players.map(p => p.score), state.settlement.after)
    && state.position.riichi_sticks === state.settlement.sticks_after
    && (state.opening == null || same(state.settlement.hand_deltas, state.settlement.after.map((n, i) => n - state.opening[i])));
}

/** Only the injected Rust scorer supplies payouts. The UI never submits
 * trusted balances, cached previews, han, fu, or arbitrary payment amounts. */
export function applySettlement(state, input, score) {
  if (!state.ending || state.ending.kind === 'manual') throw new Error('This hand needs a manual table settlement');
  if (state.settlement) throw new Error('This hand has already been settled');
  if (!validEndingState(state)) throw new Error('The hand changed before settlement. Undo the last step.');
  if (typeof score !== 'function') throw new Error('The scoring engine is not ready');
  const result = structuredClone(score(structuredClone(state.ending), structuredClone(input)));
  if (!validSettlement(result, state.ending)) throw new Error('The scoring result is invalid; no points were changed');
  result.hand_deltas = state.opening ? result.after.map((n, i) => n - state.opening[i]) : null;
  result.input = structuredClone(input);
  state.position.players.forEach((p, i) => { p.score = result.after[i]; });
  state.position.riichi_sticks = result.sticks_after;
  if (result.refunded_riichi != null) {
    const p = state.position.players[result.refunded_riichi];
    p.riichi = 'none'; p.ippatsu = false;
    if (p.discards.at(-1)) p.discards.at(-1).riichi = false;
  }
  state.settlement = result;
  delete state.draft;
  return `Settlement · ${result.deltas.map(n => `${n >= 0 ? '+' : ''}${n}`).join(' / ')} · riichi bets ${result.sticks_after}`;
}

/** Recompute saved results on read, without applying them. A balanced but
 * altered ledger or yaku list is not an authoritative saved settlement.
 * The old result presentation included the winning tile in hand and lacked
 * scorer attribution. Migrate only after its exact former representation and
 * all payouts match; never change balances or apply settlement a second time. */
export function verifySettlement(state, score) {
  if (!state.settlement) return true;
  if (!state.settlement.input || typeof score !== 'function') return false;
  const actual = score(structuredClone(state.ending), structuredClone(state.settlement.input));
  if (!validSettlement(actual, state.ending)) return false;
  const matches = expected => Object.keys(expected).every(key => same(expected[key], state.settlement[key]));
  if (matches(actual)) return true;
  if (!actual.winners.length || actual.winners.length !== state.settlement.winners.length
    || state.settlement.winners.some(w => Object.hasOwn(w, 'scoring')
      || w.yaku.some(y => Object.hasOwn(y, 'id') || Object.hasOwn(y, 'tile')))
    || actual.winners.some(w => !Object.hasOwn(w, 'scoring'))) return false;
  const legacy = structuredClone(actual);
  for (const win of legacy.winners) {
    delete win.scoring;
    for (const yaku of win.yaku) { delete yaku.id; delete yaku.tile; }
    win.hand = [...win.hand, win.winning_tile].sort((a, b) => TILE_TYPES.indexOf(a) - TILE_TYPES.indexOf(b));
  }
  if (!matches(legacy)) return false;
  state.settlement.winners = structuredClone(actual.winners);
  return true;
}
