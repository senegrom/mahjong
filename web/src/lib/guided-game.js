import { completesHand, emptyPosition, parsePhysical, missingNumber, quadTurn, recordDraw, recordDiscard, recordChoice, remove, setTiles } from './physical-position.js';
import { sameMove } from './action-weights.js';
import { AGENT_IDS, TRAINED_AGENT } from './agent-ids.js';
import { TILE_TYPES, WINDS, runTiles, sequenceWords, tileWords } from './tiles.js';
import { meldWords, points } from './ui.js';
import { RUNS_TRAINED } from './trained-support.js';
import { rememberEnding, applySettlement, draftBelongs, dropStrayDraft, validEndingState, verifySettlement } from './guided-settlement.js';

export { setTiles };
export const GUIDED_KEY = 'riichi.guided.v1';
const STAGES = ['setup', 'hand', 'dora', 'turn', 'decision', 'responses', 'claim-response', 'kan-response', 'indicator', 'over', 'finished'];

/** A hand before East's first draw, whose wall the guide counts by its steps. */
function newHand() {
  const position = emptyPosition();
  position.wall = 70; position.phase = 'draw'; position.first_turns = true; delete position.wall_counted;
  return position;
}

/** A new guided game. Its adviser is the trained network unless one is
 * named: a game started from another keeps the adviser that one had. */
/** Who advises until another is picked: Club where the browser cannot run Trained AI. */
const ADVISER = RUNS_TRAINED ? TRAINED_AGENT : 'club';
export function emptyGuided(agent = ADVISER) {
  const position = newHand();
  if (!AGENT_IDS.includes(agent)) agent = ADVISER;
  return { state: { position, stage: 'setup', nextSeat: 0, needsDraw: true, agent, result: '' }, past: [], log: [] };
}

/** A player's recorded sets as Melds shows them: their tiles in display
 * order, and the side each came from rather than its count of seats from
 * the player (0 self, 1 right, 2 across, 3 left). */
export function viewMelds(player) {
  return player.melds.map(meld => ({ kind: meld.kind, tiles: setTiles(meld), from: ['self', 'right', 'across', 'left'][meld.from] }));
}

/** Whether the game ends with this hand: the deal passes on from the south
 * round's last dealer (EMA 3.5). A game set up in the west or north round goes
 * on as before. */
export const endsGame = (position, repeat) => !repeat && position.round === 1 && position.kyoku === 4;

/** What a table event's fifth copy says the player can do: the tile entered
 * now is the one on the table, so one of the four before it was not, and is
 * put right in place (the `correct` event) or undone back to. */
const MISTAKEN = 'Correct the one entered by mistake, or undo back to it.';

/** Count only tiles actually seen, with claimed discards counted in their set.
 * A fifth copy is refused, in a sentence that ends with `remedy` where the
 * caller has one: a tile typed into the starting hand was never entered, so
 * there nothing is to be undone. */
export function visibleCounts(position, remedy = '') {
  const counts = new Map(TILE_TYPES.map(tile => [tile, 0]));
  const add = tile => {
    if (!counts.has(tile)) throw new Error('Choose a valid tile');
    const count = counts.get(tile) + 1;
    if (count > 4) throw new Error(`All four copies of ${tileWords(tile)} are already accounted for.${remedy && ` ${remedy}`}`);
    counts.set(tile, count);
  };
  position.indicators.forEach(add);
  position.players.forEach(player => {
    player.hand.forEach(add);
    player.melds.forEach(meld => setTiles(meld).forEach(add));
    player.discards.filter(d => !d.claimed).forEach(d => add(d.tile));
  });
  return counts;
}

export function doraTiles(position) {
  return position.indicators.map(tile => {
    const rank = Number(tile[0]), suit = tile[1];
    return `${suit !== 'z' ? rank % 9 + 1 : rank <= 4 ? rank % 4 + 1 : (rank - 4) % 3 + 5}${suit}`;
  });
}

/** The table's numbers, each asked for by name and range (missingNumber),
 * and the player's seat, which that does not ask. */
function numbers(p) {
  const missing = missingNumber(p, 70);
  if (missing) throw new Error(missing);
  if (!(Number.isInteger(p.seat) && p.seat >= 0 && p.seat < 4)) throw new Error('Choose your seat');
}

function requireStage(state, ...stages) {
  if (!stages.includes(state.stage)) throw new Error('That event is no longer the next step. Use the current prompt.');
}

function requireTile(tile) {
  if (!TILE_TYPES.includes(tile)) throw new Error('Choose a tile');
}

function startTurn(state, seat, needsDraw = true, replacement = false) {
  const p = state.position;
  if (needsDraw && p.wall === 0) rememberEnding(state, 'draw');
  state.nextSeat = seat; state.needsDraw = needsDraw; state.stage = 'turn';
  p.turn = seat; p.phase = 'draw'; p.pending = null; p.pending_kind = 'discard';
  p.drawn = null; p.just_claimed = null; p.after_quad = replacement;
  if (needsDraw && p.wall === 0) {
    state.stage = 'over'; p.phase = 'over'; state.result = 'Exhaustive draw';
  }
}

function completeKan(state) {
  state.stage = 'indicator';
  state.nextSeat = state.position.turn;
  state.needsDraw = true;
}

function checkKan(p) {
  if (p.wall <= 0) throw new Error('A kan needs a replacement draw; the live wall is empty');
  if (p.players.flatMap(player => player.melds).filter(m => m.kind.includes('kan')).length >= 4) {
    throw new Error('Four kans have already been declared');
  }
}

/** Commit a set only after the table has resolved higher-priority calls. */
function applyClaim(state, claim) {
  const p = state.position, { seat, kind, tile } = claim;
  if (p.phase !== 'call' || p.pending_kind !== 'discard') throw new Error('A set needs a pending discard');
  if (!Number.isInteger(seat) || seat < 0 || seat > 3 || seat === p.turn) throw new Error('Choose the player who called');
  if (!['chii', 'pon', 'kan'].includes(kind)) throw new Error('Choose chii, pon or open kan');
  const player = p.players[seat], offered = p.pending;
  if (player.riichi !== 'none') throw new Error(`${WINDS[seat]} is in riichi and can only win on it`);
  if (player.melds.length >= 4) throw new Error(`${WINDS[seat]} already has four sets`);
  if (p.wall <= 0) throw new Error('The last discard can only be won on');
  if (kind === 'kan') checkKan(p);
  const meld = { kind, tile: kind === 'chii' ? tile : offered, from: (p.turn - seat + 4) % 4, claimed_tile: offered };
  if (kind === 'chii' && (!/^[1-7][mps]$/.test(tile ?? '') || meld.from !== 3 || !setTiles(meld).includes(offered))) {
    throw new Error('Chii must include the discard in a sequence from the left');
  }
  if (seat === p.seat) {
    state.position = recordChoice(p, claim, [claim]);
    state.stage = 'decision'; state.nextSeat = seat; state.needsDraw = false;
  } else {
    const discard = p.players[p.turn].discards.at(-1);
    if (!discard || discard.claimed || discard.tile !== offered) throw new Error('That discard is no longer available');
    discard.claimed = true; player.melds.push(meld); player.furiten = false;
    p.first_turns = false; p.players.forEach(player => { player.ippatsu = false; });
    startTurn(state, seat, kind === 'kan', kind === 'kan');
    if (kind !== 'kan') p.just_claimed = offered;
  }
  if (kind === 'kan') completeKan(state);
}

/** Refuses an opponent's set that needs more copies of its tile than nobody
 * has seen. With none left the count itself refuses it (visibleCounts); with
 * too few, the menu may have stood on another call, or a tile was entered
 * wrongly before. The player's own set comes out of the hand, counted. */
function copiesLeft(p, seat, tile, needed, call) {
  const left = 4 - visibleCounts(p).get(tile);
  if (seat === p.seat || left === 0 || left >= needed) return;
  throw new Error(`Only ${left} more ${tileWords(tile)} can be out, too few for this ${call}. Check the call, or correct a tile entered by mistake.`);
}

function queueClaim(state, claim) {
  if (['pon', 'kan'].includes(claim.kind)) copiesLeft(state.position, claim.seat, state.position.pending, claim.kind === 'pon' ? 2 : 3, claim.kind);
  // Validate the eventual move now, but keep its tiles at their original
  // positions so ron can still cancel the set and be scored correctly.
  const preview = structuredClone(state);
  applyClaim(preview, claim); visibleCounts(preview.position, MISTAKEN);
  state.claim = claim; state.stage = 'claim-response';
}

function validClaim(state) {
  if (state.stage !== 'claim-response') return state.claim == null;
  if (!state.claim) return false;
  const preview = structuredClone(state);
  applyClaim(preview, state.claim); visibleCounts(preview.position);
  return true;
}

function forbiddenAfterCall(p, player) {
  if (!p.just_claimed) return [];
  const forbidden = [p.just_claimed], meld = player.melds.at(-1);
  if (meld?.kind === 'chii') {
    const low = Number(meld.tile[0]), called = Number(p.just_claimed[0]);
    if (called === low && low <= 6) forbidden.push(`${low + 3}${meld.tile[1]}`);
    if (called === low + 2 && low >= 2) forbidden.push(`${low - 1}${meld.tile[1]}`);
  }
  return forbidden;
}

/** The riichi the player may declare on a borrowed bet, under 1,000 points
 * (EMA 4.1.4). The engine's own list asks for the points (docs/PLAN.md 1.2),
 * so it is asked of the same table with them in hand. */
export function borrowedRiichi(position, choicesOf) {
  const mine = position.players[position.seat];
  if (position.phase !== 'act' || mine.riichi !== 'none' || !(mine.score < 1000)) return [];
  const lent = structuredClone(position);
  lent.players[lent.seat].score = 1000;
  return choicesOf(lent).filter(choice => choice.kind === 'riichi');
}

/** The wins the player has let pass that its furiten flag stands on: each
 * other seat's discard, and each of their added or concealed kans, since the
 * player's own last discard, or in riichi since the declaration, less the one
 * on offer and not yet answered. A pass sets the flag where the passed tile
 * completes the hand (a choice that is ron or `causes_furiten`), the player's
 * own draw or call clears it, and in riichi it lasts the hand. Out of riichi,
 * once the player has drawn or called, there is none (null): the flag is
 * false whatever went before. */
function passesSince(state) {
  const p = state.position, mine = p.players[p.seat];
  let since;
  if (mine.riichi !== 'none') since = mine.discards.find(d => d.riichi)?.order ?? -1;
  else {
    if (p.turn === p.seat && !(state.stage === 'turn' && state.needsDraw && !p.after_quad)) return null;
    since = Math.max(-1, ...mine.discards.map(d => d.order));
  }
  const unanswered = state.stage === 'decision' && p.phase === 'call' && p.turn !== p.seat;
  const passes = [];
  p.players.forEach((player, seat) => {
    if (seat === p.seat) return;
    player.discards.forEach((d, index) => {
      if (d.order <= since) return;
      if (unanswered && p.pending_kind === 'discard' && seat === p.turn && index === player.discards.length - 1) return;
      passes.push({ seat, index, tile: d.tile, kind: 'discard' });
    });
    player.melds.forEach(m => {
      if (!SELF_KANS.includes(m.kind) || !(m.declared_turn > since)) return;
      if (unanswered && p.pending_kind === m.kind && seat === p.turn && m.tile === p.pending) return;
      passes.push({ seat, tile: m.tile, kind: m.kind });
    });
  });
  return passes;
}
const SELF_KANS = ['extended-kan', 'concealed-kan'];

/** The concealed tiles the player waits with, the draw held apart, or null
 * where the hand is not one that waits: after a pon or chii until the discard. */
function waitingTiles(p) {
  const { hand, melds } = p.players[p.seat], concealed = [...hand], waiting = 13 - 3 * melds.length;
  if (concealed.length === waiting + 1 && p.drawn && concealed.includes(p.drawn)) concealed.splice(concealed.indexOf(p.drawn), 1);
  return concealed.length === waiting ? concealed : null;
}

/** Whether a tile the player threw completes their hand: it is furiten then,
 * whatever it let pass (EMA 3.3.9). The engine is asked once a kind of tile. */
export function ownFuriten(p, choicesOf) {
  const concealed = waitingTiles(p), thrown = new Set(p.players[p.seat].discards.map(d => d.tile));
  return concealed !== null && [...thrown].some(tile => completesHand(p, p.seat, concealed, { tile, kind: 'discard' }, choicesOf));
}

/** Whether any of `passes` completes the player's hand, as the engine judged
 * it at each pass (completesHand). The waits hang on the concealed tiles and
 * the sets alone, which have not changed since the passes: out of riichi there
 * was no draw or call since, and in riichi only the draw, held apart, and a
 * concealed kan, which may not change the wait. */
function passedAWin(state, passes, choicesOf) {
  if (!passes.length) return false;
  if (typeof choicesOf !== 'function') throw new Error('The rules engine is not ready');
  const p = state.position, concealed = waitingTiles(p);
  if (!concealed) throw new Error('Your hand cannot be judged for furiten now: undo back to the mistaken entry');
  const asked = new Map();
  return passes.some(pass => {
    const key = `${pass.kind === 'concealed-kan' ? 'k' : 'd'}${pass.tile}`;
    if (!asked.has(key)) asked.set(key, completesHand(p, p.seat, concealed, pass, choicesOf));
    return asked.get(key);
  });
}

/** Another seat's riichi, ticked by mistake or left out, put right on the
 * discard it was declared with (`seat`, `index`, `riichi`): the mark, the bet
 * and the 1,000 points go together, and so do the marks of what its player
 * threw after it, which came from the draw in riichi alone. One that is added
 * counts as a double riichi and as in its ippatsu turn where the discards and
 * sets say so. Answers the history's words. */
function correctRiichi(p, { seat, index, riichi }) {
  const player = p.players[seat], entry = player?.discards[index];
  if (!Number.isInteger(seat) || seat === p.seat || !Number.isInteger(index) || !entry) throw new Error('That discard is no longer there');
  if (p.phase === 'call' && p.pending_kind === 'discard' && seat === p.turn && index === player.discards.length - 1) {
    throw new Error('Undo to enter the discard on offer again');
  }
  if (!riichi) {
    if (!entry.riichi) throw new Error('No riichi was declared with that discard');
    entry.riichi = false; player.riichi = 'none'; player.ippatsu = false; player.score += 1000; p.riichi_sticks--;
  } else {
    if (player.riichi !== 'none') throw new Error(`${WINDS[seat]} is in riichi already`);
    if (player.melds.some(m => m.kind !== 'concealed-kan')) throw new Error('Riichi requires a closed hand');
    // A kan that can still be robbed has interrupted nothing yet.
    const robbable = m => p.phase === 'call' && m.kind === p.pending_kind && m.tile === p.pending;
    const interrupted = within => p.players.some(other => other.discards.some(d => d.claimed && within(d.order))
      || other.melds.some(m => SELF_KANS.includes(m.kind) && within(m.declared_turn ?? 0) && !robbable(m)));
    entry.riichi = true; player.riichi = index === 0 && !interrupted(turn => turn < entry.order) ? 'double' : 'riichi';
    player.ippatsu = index === player.discards.length - 1 && !interrupted(turn => turn >= entry.order);
    player.score -= 1000; p.riichi_sticks++;
  }
  for (const later of player.discards.slice(index + 1)) later.drawn = riichi;
  return `Corrected ${WINDS[seat]}’s discard of the ${tileWords(entry.tile)}: ${riichi ? 'riichi' : 'no riichi'}`;
}

/** The player's pass on what an opponent offers is recorded: the others'
 * answers to it come next. */
const passed = state => { state.stage = state.position.pending_kind === 'discard' ? 'responses' : 'kan-response'; };

/** One table event at a time. validateDecision is the real rules engine in the UI.
 * Unknown opponents' hands remain empty throughout; no wall is simulated.
 * choicesOf, the engine's legal choices for a position, says where an
 * opponent's tile leaves the player only the pass, and judges a corrected
 * tile's furiten again (`correct`). */
export function guidedEvent(game, event, validateDecision = () => {}, scoreSettlement, choicesOf) {
  const state = structuredClone(game.state);
  let p = state.position, label, remedy = MISTAKEN;
  const actor = () => WINDS[state.nextSeat];
  switch (event.type) {
    case 'setup':
      requireStage(state, 'setup'); numbers(p);
      state.opening = p.players.map(player => player.score);
      state.stage = 'hand';
      // Typed before the seat was put right: the hand is the player's, wherever they sit.
      if (state.kept?.hand) p.players[p.seat].hand = [...state.kept.hand];
      label = `${WINDS[p.round]} ${p.kyoku} · You are ${WINDS[p.seat]} · ${points(p.players[p.seat].score)} points`;
      break;
    case 'hand':
      requireStage(state, 'hand');
      if (p.players[p.seat].hand.length !== 13) throw new Error('Choose exactly 13 starting tiles');
      state.stage = 'dora'; label = 'Starting hand recorded · 13 tiles';
      break;
    case 'indicator':
      requireStage(state, 'dora', 'indicator'); requireTile(event.tile);
      p.indicators.push(event.tile);
      label = `Dora indicator: ${tileWords(event.tile)}`;
      if (state.stage === 'dora') { startTurn(state, 0); break; }
      // Only now does the kan stand. Until then it can be robbed, also after
      // "No ron" pressed too soon, and that win keeps ippatsu (EMA 4.2.1).
      p.players.forEach(player => { player.ippatsu = false; });
      startTurn(state, state.nextSeat, true, true);
      break;
    case 'draw':
      requireStage(state, 'turn');
      if (state.nextSeat !== p.seat || !state.needsDraw) throw new Error('This prompt is not for your draw');
      label = `You draw ${tileWords(event.tile)}${p.after_quad ? ' · replacement' : ''}`;
      p = state.position = recordDraw(p, p.seat, event.tile);
      state.stage = 'decision'; state.needsDraw = false;
      break;
    case 'discard': {
      requireStage(state, 'turn'); requireTile(event.tile);
      if (state.nextSeat === p.seat) throw new Error('Choose one of your legal moves');
      if (state.needsDraw && p.wall <= 0) throw new Error('The live wall is empty');
      const player = p.players[state.nextSeat];
      if (!state.needsDraw && forbiddenAfterCall(p, player).includes(event.tile)) {
        throw new Error('Swap-calling is not allowed: choose a different discard after the call');
      }
      // EMA 2025 permits one live tile after the draw. This prompt still
      // includes the opponent's hidden draw, which recordDiscard counts below.
      if (event.riichi && (!state.needsDraw || p.wall < 2 || player.melds.some(m => m.kind !== 'concealed-kan'))) {
        throw new Error('Riichi requires a closed hand, a draw, and at least one live tile after it');
      }
      p = state.position = recordDiscard(p, state.nextSeat, event.tile, Boolean(event.riichi));
      p.players[state.nextSeat].discards.at(-1).drawn = state.needsDraw && (Boolean(event.drawn) || player.riichi !== 'none');
      state.stage = 'decision';
      label = `${actor()}: ${event.riichi ? 'riichi · ' : ''}discard ${tileWords(event.tile)}`;
      break;
    }
    case 'choice': {
      requireStage(state, 'decision');
      const { choice, choices } = event;
      if (!choice || !Array.isArray(choices) || !choices.some(c => sameMove(c, choice))) throw new Error('Analyse this decision again');
      if (['pon', 'chii', 'kan'].includes(choice.kind)) {
        queueClaim(state, { seat: p.seat, kind: choice.kind, tile: choice.tile ?? null });
        if (choices.some(c => c.kind === 'ron' || c.causes_furiten)) p.players[p.seat].furiten = true;
        // The engine's label is a sentence's end ("calls a triplet"), as in "You: discards …" below.
        label = `You: ${choice.label ?? choice.kind} · awaiting other responses`;
        break;
      }
      if (choice.kind === 'ron' || choice.kind === 'tsumo') rememberEnding(state, choice.kind, [p.seat]);
      p = state.position = recordChoice(p, choice, choices);
      label = `You: ${choice.label ?? choice.kind}`;
      if (choice.kind === 'pass') passed(state);
      else if (choice.kind === 'ron' || choice.kind === 'tsumo') { state.stage = 'over'; state.result = `You: ${choice.kind === 'ron' ? 'Ron' : 'Tsumo'}`; }
      else if (choice.kind === 'discard' || choice.kind === 'riichi') state.stage = 'responses';
      else if (choice.kind.includes('kan')) state.stage = 'kan-response';
      break;
    }
    case 'continue':
      requireStage(state, 'responses', 'claim-response', 'kan-response');
      if (state.stage === 'claim-response') {
        const claim = state.claim;
        applyClaim(state, claim); p = state.position; delete state.claim;
        label = `${WINDS[claim.seat]}: ${claim.kind} stands · no higher-priority calls`;
      } else if (state.stage === 'kan-response') { completeKan(state); label = 'Kan stands · no ron'; }
      else { startTurn(state, (p.turn + 1) % 4); label = state.stage === 'over' ? 'Exhaustive draw' : 'No other calls'; }
      break;
    case 'call': {
      requireStage(state, 'responses', 'claim-response');
      const seat = event.seat, kind = event.kind;
      if (!Number.isInteger(seat) || seat < 0 || seat > 3 || seat === p.turn || seat === p.seat) throw new Error('Choose the opponent who called');
      if (state.claim && (state.claim.kind !== 'chii' || !['pon', 'kan'].includes(kind) || seat === state.claim.seat)) {
        throw new Error('Only a simultaneous pon or kan takes precedence over chii; otherwise record ron or confirm the call');
      }
      queueClaim(state, { seat, kind, tile: event.tile ?? null });
      label = `${WINDS[seat]} calls ${kind} · awaiting other responses`;
      break;
    }
    case 'kan': {
      requireStage(state, 'turn'); requireTile(event.tile);
      if (state.nextSeat === p.seat || !state.needsDraw) throw new Error('A kan can only be declared after a draw');
      checkKan(p);
      const player = p.players[state.nextSeat];
      if (!['concealed-kan', 'extended-kan'].includes(event.kind)) throw new Error('Choose the kind of kan');
      // A quad's turn is that of the discard the turn will end with.
      const declared_turn = quadTurn(p);
      if (event.kind === 'extended-kan') {
        const meld = player.melds.find(m => m.kind === 'pon' && m.tile === event.tile);
        if (!meld) throw new Error('This opponent has no matching pon to extend');
        meld.kind = 'extended-kan'; meld.declared_turn = declared_turn;
      } else {
        if (player.melds.length >= 4) throw new Error('This opponent already has four sets');
        copiesLeft(p, state.nextSeat, event.tile, 4, 'concealed kan');
        player.melds.push({ kind: 'concealed-kan', tile: event.tile, from: 0, declared_turn });
      }
      // Count the opponent's unobserved draw before the kan, then the
      // replacement separately when their next event is entered.
      p.wall--;
      if (p.wall === 0) throw new Error('There is no replacement draw left after this draw');
      p.first_turns = false; p.turn = state.nextSeat;
      p.phase = 'call'; p.drawn = null; p.just_claimed = null;
      p.pending = event.tile; p.pending_kind = event.kind; p.after_quad = true;
      state.stage = 'decision'; state.needsDraw = false;
      label = `${actor()}: ${meldWords({ kind: event.kind, tiles: [event.tile] })}`;
      break;
    }
    case 'finish': {
      // A riichi found not ready at the draw, the commonest chombo, shows only
      // in the result's form: a result not yet settled is ended by hand too,
      // on the table as it was before it.
      if (event.kind === 'manual' && state.stage === 'over' && state.ending && state.ending.kind !== 'manual' && !state.settlement) {
        p = state.position = structuredClone(state.ending.position);
      } else requireStage(state, 'turn', 'decision', 'responses', 'claim-response', 'kan-response', 'indicator');
      if (typeof event.result !== 'string' || !event.result.trim() || event.result.length > 120) throw new Error('Choose the hand result');
      const kind = event.kind ?? (event.result === 'Exhaustive draw' ? 'draw' : 'manual');
      const winners = ['ron', 'tsumo'].includes(kind) ? [event.winner] : [];
      if (kind === 'ron' && p.phase !== 'call') throw new Error('Enter the tile it was called on first, or undo back to it');
      if (kind === 'ron' && event.winner === p.turn) throw new Error('Ron needs another player’s pending discard or kan');
      if (kind === 'tsumo' && !((state.stage === 'turn' && state.needsDraw && event.winner === state.nextSeat)
        || (p.phase === 'act' && p.drawn && event.winner === p.turn))) {
        const actor = p.phase === 'act' ? p.turn : state.nextSeat;
        throw new Error(state.stage === 'indicator' ? 'Enter the new dora indicator first'
          : p.phase === 'call' && state.stage !== 'turn' ? `Answer ${WINDS[p.turn]}’s ${p.pending_kind === 'discard' ? 'discard' : 'kan'} first: the actual draw comes after it`
          : event.winner !== actor ? `It is ${WINDS[actor]}’s turn: choose the winner again` : 'There is no draw after a called set');
      }
      if (kind === 'draw' && (p.wall !== 0 || p.phase !== 'call' || p.pending_kind !== 'discard')) throw new Error('An exhaustive draw needs the final discard and an empty live wall');
      rememberEnding(state, kind, winners);
      delete state.claim;
      state.stage = 'over'; p.phase = 'over'; state.result = event.result; label = event.result;
      break;
    }
    case 'correct': {
      // One tile of the remembered table put right in place: a discard of
      // any seat (`seat`, `index`), a tile of the player's own hand, a dora
      // indicator (`indicator`) or a chii's lowest tile (`seat`, `set`), each
      // named by the tile it was entered as (`from`). Undo keeps thirty steps
      // and a discard takes two or three, so a mistake a few go-arounds back
      // was out of its reach. It is a step like any other: the copies are
      // counted again, the engine reads the table again at a decision, and
      // Undo takes it back. It changes that tile, and the player's furiten
      // from a passed win where the tile bears on it, judged again by the
      // engine (passesSince, passedAWin) as it would have been recorded. What
      // depends on more than the tile is left to Undo: the discard on offer,
      // whose answer would change; a called discard, and so a pon, a kan and
      // the claimed tile of a chii; and a riichi hand, which the engine holds
      // to its wait.
      requireStage(state, 'turn', 'decision', 'responses', 'kan-response', 'indicator');
      // A pass nobody was asked about was for the hand as it stood entered:
      // the corrected one may win or call, so the tile is on offer again.
      if (typeof state.unasked === 'boolean' && ['responses', 'kan-response'].includes(state.stage) && p.turn !== p.seat) {
        p.players[p.seat].furiten = state.unasked; state.stage = 'decision';
      }
      if (typeof event.riichi === 'boolean') { label = correctRiichi(p, event); remedy = ''; break; }
      requireTile(event.tile);
      if (event.from === event.tile) throw new Error('It is already that tile');
      if (event.indicator != null) {
        if (!Number.isInteger(event.indicator) || p.indicators[event.indicator] !== event.from) throw new Error('That indicator is no longer there');
        p.indicators[event.indicator] = event.tile;
        visibleCounts(p);
        label = `Corrected a dora indicator: ${tileWords(event.from)} → ${tileWords(event.tile)}`;
      } else if (event.set != null) {
        const player = p.players[event.seat], set = player?.melds[event.set], own = event.seat === p.seat;
        if (set?.kind !== 'chii' || set.tile !== event.from) throw new Error('That chii is no longer there');
        // A set of an older save may lack the tile it took.
        if (!set.claimed_tile) throw new Error('Undo back to the call to enter this chii again');
        if (!/^[1-7][mps]$/.test(event.tile) || !runTiles(event.tile).includes(set.claimed_tile)) {
          throw new Error(`The chii must still hold the ${tileWords(set.claimed_tile)} it called`);
        }
        set.tile = event.tile;
        if (own) {
          // The run's other two tiles were the player's: those entered go
          // back to the hand and the real ones leave it, the draw apart.
          const others = low => runTiles(low).filter(tile => tile !== set.claimed_tile);
          const held = [...player.hand, ...others(event.from)], drawn = p.drawn ? [p.drawn] : [];
          for (const tile of [...drawn, ...others(event.tile)]) remove(held, tile);
          player.hand = [...held, ...drawn];
        }
        visibleCounts(p);
        const passes = own ? passesSince(state) : null;
        if (passes) player.furiten = passedAWin(state, passes, choicesOf);
        label = `Corrected ${own ? 'your' : `${WINDS[event.seat]}’s`} chii: ${sequenceWords(event.from)} → ${sequenceWords(event.tile)}`;
      } else if (event.seat == null) {
        // The tile just drawn is its own choice (`drawn`): the engine takes it
        // as a self-draw's winning tile and as the tile thrown from the draw,
        // so it moves with its correction, and a correction of another copy
        // of it in the hand leaves the draw alone.
        const mine = p.players[p.seat], at = mine.hand.indexOf(event.from), drawn = event.drawn === true;
        if (at < 0) throw new Error('That tile is not in your hand');
        if (mine.riichi !== 'none') throw new Error('A hand in riichi is not corrected: undo back to the mistaken entry');
        if (drawn && p.drawn !== event.from) throw new Error('That tile is not your draw');
        if (!drawn && p.drawn === event.from && mine.hand.filter(tile => tile === event.from).length < 2) {
          throw new Error('That tile is your draw: choose the drawn tile');
        }
        mine.hand[at] = event.tile;
        if (drawn) p.drawn = event.tile;
        visibleCounts(p);
        // Another hand waits on other tiles: the wins let pass since the last
        // discard are judged again against it.
        const passes = passesSince(state);
        if (passes) mine.furiten = passedAWin(state, passes, choicesOf);
        label = `Corrected your ${drawn ? 'draw' : 'hand'}: ${tileWords(event.from)} → ${tileWords(event.tile)}`;
      } else {
        // A whole number, or "1" would be found as discards["1"] and pass
        // the guard on the discard on offer below, which compares numbers.
        if (!Number.isInteger(event.seat) || !Number.isInteger(event.index)) throw new Error('That discard is no longer there');
        const discards = p.players[event.seat]?.discards ?? [], entry = discards[event.index];
        if (!entry || entry.tile !== event.from) throw new Error('That discard is no longer there');
        if (entry.claimed) throw new Error('That discard is in a called set: undo back to the call');
        if (p.phase === 'call' && p.pending_kind === 'discard' && event.seat === p.turn && event.index === discards.length - 1) {
          throw new Error('Undo to enter the discard on offer again');
        }
        entry.tile = event.tile;
        const mine = p.players[p.seat];
        let exchanged = false;
        try { visibleCounts(p); }
        catch (error) {
          // The player threw one of two tiles and pressed the other: with all
          // four copies of both in sight, the discard or the hand put right
          // alone would each show a fifth, so here the two change places.
          const at = event.seat === p.seat && mine.riichi === 'none' ? mine.hand.indexOf(event.tile) : -1;
          if (at < 0 || (p.drawn === event.tile && mine.hand.lastIndexOf(event.tile) === at)) throw error;
          mine.hand[at] = event.from; exchanged = true;
        }
        // A discard the player let pass, corrected, may now be a win passed
        // or no longer one: the flag is judged again as it would have been.
        const passes = passesSince(state);
        if (passes && (exchanged || passes.some(pass => pass.seat === event.seat && pass.index === event.index))) {
          mine.furiten = passedAWin(state, passes, choicesOf);
        }
        const change = (from, to) => `${tileWords(from)} → ${tileWords(to)}`;
        label = `Corrected ${WINDS[event.seat]}’s discard: ${change(event.from, event.tile)}${exchanged ? `, and your hand: ${change(event.tile, event.from)}` : ''}`;
      }
      // Nothing was entered, so a fifth copy here leaves nothing to undo.
      remedy = '';
      break;
    }
    case 'settle':
      requireStage(state, 'over');
      label = applySettlement(state, event.input ?? {}, scoreSettlement);
      break;
    case 'next-hand': {
      requireStage(state, 'over');
      // A settled hand's numbers have no field left to correct them in.
      if (!state.settlement) numbers(p);
      if (state.ending && state.ending.kind !== 'manual') {
        if (!state.settlement) throw new Error('Calculate and apply the hand settlement first');
        if (event.repeat !== state.settlement.repeat) throw new Error('Dealer continuation is determined by the settled result');
      }
      const nextCounters = state.settlement?.next_counters;
      const old = p;
      delete state.ending; delete state.settlement; delete state.opening; delete state.draft;
      state.result = '';
      // `end` ends it after any hand, as the clock does (EMA 3.7).
      if (event.end === true || endsGame(old, event.repeat)) {
        // The table stays as its last hand left it, for the standings.
        state.stage = 'finished'; label = 'The game is over';
        break;
      }
      p = state.position = newHand();
      const shift = event.repeat ? 0 : 1;
      p.seat = (old.seat - shift + 4) % 4;
      p.round = old.round + (shift && old.kyoku === 4 ? 1 : 0);
      if (p.round > 3) throw new Error('North 4 has finished. Start a new game.');
      p.kyoku = event.repeat ? old.kyoku : old.kyoku % 4 + 1;
      // Of a hand ended by hand only the table knows: a chombo leaves the
      // counters, a draw adds one. The form asks for the next hand's.
      p.counters = nextCounters ?? old.counters;
      p.riichi_sticks = old.riichi_sticks;
      p.players.forEach((player, i) => { player.score = old.players[(i + shift) % 4].score; });
      state.stage = 'setup'; state.nextSeat = 0; state.needsDraw = true;
      label = event.repeat ? 'Next hand · dealer repeats' : 'Next hand · dealer moves';
      break;
    }
    default: throw new Error('Unknown guided event');
  }
  if (event.type !== 'correct') delete state.kept;
  delete state.unasked;
  visibleCounts(p, remedy);
  // Nine of the others' discards in ten leave the player nothing but the
  // pass. It is recorded in the same step, as the player's own would be, a
  // win let go without a yaku marked furiten too, and one Undo takes both.
  // What the flag was before says that nobody was asked (`unasked`).
  if (state.stage === 'decision' && p.phase === 'call' && typeof choicesOf === 'function') {
    const open = choicesOf(p);
    if (open.length === 1 && open[0].kind === 'pass') {
      state.unasked = Boolean(p.players[p.seat].furiten);
      p = state.position = recordChoice(p, open[0], open); passed(state);
    }
  }
  if (state.stage === 'decision') validateDecision(p);
  return { state, past: [...game.past.slice(-29), { state: structuredClone(game.state), logLength: game.log.length }], log: [...game.log, label] };
}

/** Save setup/score inputs without turning every keystroke into a game move.
 * A scored hand's table is fixed until it is undone: only the adviser may
 * change beside it and, until it is settled, what its result's form holds
 * (`draft`, guided-settlement.js). */
export function editGuided(game, edit) {
  const next = structuredClone(game);
  edit(next.state);
  const table = ({ agent: _agent, draft: _draft, ...rest }) => JSON.stringify(rest);
  if (game.state.ending && game.state.ending.kind !== 'manual' && table(next.state) !== table(game.state)) {
    throw new Error('Undo the hand result before changing the scored table');
  }
  if (next.state.draft != null && !draftBelongs(next.state)) throw new Error('This hand has no result form open to keep');
  visibleCounts(next.state.position);
  return next;
}

/** The game a step back. Who advises is no step: it stays as chosen now. */
export function undoGuided(game) {
  const previous = game.past.at(-1);
  if (!previous) return game;
  const state = { ...structuredClone(previous.state), agent: game.state.agent };
  // The tiles typed for a result, or as the starting hand, are the most there
  // is to type, and what brings a player back is mostly another mistake: they
  // are kept beside the table (`kept`) for the same result (rememberEnding)
  // or the hand's prompt to give back. A move played on lets them go.
  const { ending, draft, kept, stage, position } = game.state, { hand } = position.players[position.seat];
  if (draft) state.kept = { kind: ending.kind, winners: ending.winners, draft };
  else if (stage === 'hand' && hand.length) state.kept = { hand };
  else if (kept) state.kept = kept;
  return { state: structuredClone(state), past: game.past.slice(0, -1), log: game.log.slice(0, previous.logLength) };
}

export function parseGuided(text, scoreSettlement) {
  try {
    if (typeof text !== 'string' || text.length > 2_000_000) return null;
    const value = JSON.parse(text), game = value?.game;
    // A draft that does not fit is dropped, in the state and in each past one.
    dropStrayDraft(game?.state);
    if (Array.isArray(game?.past)) game.past.forEach(entry => dropStrayDraft(entry?.state));
    const validState = state => state && STAGES.includes(state.stage) && AGENT_IDS.includes(state.agent)
      && Number.isInteger(state.nextSeat) && state.nextSeat >= 0 && state.nextSeat < 4
      && typeof state.needsDraw === 'boolean' && typeof state.result === 'string' && state.result.length <= 120
      && parsePhysical(JSON.stringify({ version: 1, position: state.position }))
      && state.position.indicators.length <= 5
      && state.position.players.every(p => p.hand.length <= 14 && p.melds.length <= 4 && p.discards.length <= 100)
      && visibleCounts(state.position) && validClaim(state) && validEndingState(state);
    if (value?.version !== 1 || !game || !validState(game.state) || !Array.isArray(game.past) || game.past.length > 30
      || !Array.isArray(game.log) || game.log.length > 10000 || game.log.some(line => typeof line !== 'string' || line.length > 500)
      || game.past.some(entry => !validState(entry.state) || !Number.isInteger(entry.logLength) || entry.logLength < 0 || entry.logLength > game.log.length)) return null;
    // A version that names or pays anything otherwise cannot bear out a hand
    // settled before it. That costs the steps up to that one, or takes a
    // settlement on the screen back to its form, and never the running game.
    const borneOut = ({ state }) => { try { return !scoreSettlement || verifySettlement(state, scoreSettlement); } catch { return false; } };
    game.past = game.past.slice(game.past.map(borneOut).lastIndexOf(false) + 1);
    if (borneOut(game)) return game;
    return game.past.length ? undoGuided(game) : null;
  } catch { return null; }
}

export const GUIDED_FORMAT = {
  key: GUIDED_KEY, lock: 'riichi.guided-game.writer', noun: 'guided game', empty: emptyGuided, parse: parseGuided,
  encode: game => JSON.stringify({ version: 1, game }),
};