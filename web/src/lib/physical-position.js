import { AGENT_IDS } from './agent-ids.js';
import { TILE_TYPES, WINDS, runTiles, tileWords } from './tiles.js';
import { sameMove } from './action-weights.js';

export const PHYSICAL_KEY = 'riichi.physical.v1';

/** The tiles of a line of notation. Capitals and the wide letters and digits
 * of a Japanese keyboard mean the same tiles, one way each. */
export function parseTiles(text) {
  const compact = text.normalize('NFKC').toLowerCase().replace(/[\s,]+/g, '');
  if (!compact) return [];
  const groups = compact.match(/[1-9]+[mpsz]/g);
  if (!groups || groups.join('') !== compact) throw new Error('Use tile notation such as 123m456p789s11z');
  const tiles = groups.flatMap(group => [...group.slice(0, -1)].map(rank => `${rank}${group.at(-1)}`));
  if (tiles.some(tile => !TILE_TYPES.includes(tile))) throw new Error('Honours are 1z to 7z');
  return tiles;
}

/** A new table. The physical table's page counts its live wall for it from
 * then on (`wall_counted`, withCount), until the player types a count: false
 * while that stands as typed, and gone once a move is recorded after it. It may
 * be one joined in mid-hand, so its first turns count as over until the player
 * says that the hand has just begun: a blessing taken for granted is a win
 * without a yaku. */
export function emptyPosition() {
  return { seat: 0, turn: 0, phase: 'act', round: 0, kyoku: 1, counters: 0, riichi_sticks: 0,
    wall: 69, wall_counted: true, indicators: [], drawn: null, pending: null, pending_kind: 'discard', just_claimed: null,
    after_quad: false, first_turns: false,
    players: Array.from({ length: 4 }, () => ({ hand: [], melds: [], discards: [], score: 30000, riichi: 'none', ippatsu: false, furiten: false })) };
}

export function parsePhysical(text) {
  try {
    if (typeof text !== 'string' || text.length > 100_000) return null;
    const value = JSON.parse(text);
    const p = value?.position;
    const number = value => value == null || Number.isFinite(value);
    const flag = value => value == null || typeof value === 'boolean';
    const optionalTile = value => value == null || TILE_TYPES.includes(value);
    // This is a draft, possibly incomplete. Rust validates the full state
    // before it can ever reach the policy or produce a legal action.
    if (value?.version === 1 && p && JSON.stringify(p).length < 100_000
      && Array.isArray(p.players) && p.players.length === 4 && Array.isArray(p.indicators) && p.indicators.every(tile => TILE_TYPES.includes(tile))
      && ['act', 'call', 'draw', 'over'].includes(p.phase)
      && ['', 'discard', 'extended-kan', 'concealed-kan'].includes(p.pending_kind ?? '')
      && ['round', 'kyoku', 'counters', 'riichi_sticks', 'wall'].every(key => number(p[key]))
      && ['drawn', 'pending', 'just_claimed'].every(key => optionalTile(p[key]))
      && flag(p.first_turns) && flag(p.after_quad) && flag(p.wall_counted)
      && p.players.every(player => player && Array.isArray(player.hand) && Array.isArray(player.melds)
        && Array.isArray(player.discards) && player.hand.every(tile => TILE_TYPES.includes(tile))
        && number(player.score) && ['none', 'riichi', 'double'].includes(player.riichi) && flag(player.ippatsu) && flag(player.furiten)
        && optionalTile(player.drew_at_riichi)
        && player.melds.every(m => m && TILE_TYPES.includes(m.tile) && number(m.from) && optionalTile(m.claimed_tile)
          && (m.declared_turn == null || (Number.isInteger(m.declared_turn) && m.declared_turn >= 0 && m.declared_turn < MAX_ORDER))
          && ['chii', 'pon', 'kan', 'extended-kan', 'concealed-kan'].includes(m.kind))
        && player.discards.every(d => d && TILE_TYPES.includes(d.tile) && number(d.order) && flag(d.drawn) && flag(d.riichi) && flag(d.claimed)))
      && Number.isInteger(p.seat) && p.seat >= 0 && p.seat < 4 && Number.isInteger(p.turn) && p.turn >= 0 && p.turn < 4) return p;
  } catch { /* An unreadable draft must not stop the normal game. */ }
  return null;
}

/** The agent the player picked for a saved table (`agent`, beside its
 * position), or null: none was, or this version has it no longer. */
export function pickedAgent(text) {
  try {
    const { agent } = JSON.parse(text);
    return AGENT_IDS.includes(agent) ? agent : null;
  } catch { return null; }
}

/** The first number a draft lacks or holds out of its range, as a sentence, or
 * null when every number is one the engine takes. A number field the person
 * has emptied is null in the draft, and so is one that holds what the browser
 * cannot read, 25,000 or E1, so the sentence says how to write it. A field
 * takes whatever number is typed into it, a negative count or one past its
 * `max` too. The engine's own answers to those are "invalid type: unit value"
 * and "invalid value: integer `-1`, expected u32". The ranges are the engine's
 * (`Position::build`); the live wall's also depends on the kans, which the
 * engine says itself. Once the dealer has drawn it holds 69 at most, `wall`; a
 * guided hand starts from 70. */
export function missingNumber(position, wall = 69) {
  const fields = [['wall', 'live wall count', 0, wall], ['kyoku', 'hand number', 1, 4], ['counters', 'honba count', 0, 100],
    ['riichi_sticks', 'riichi bets', 0, 100]];
  for (const [key, name, least, most] of fields) {
    const value = position?.[key];
    if (!Number.isInteger(value)) return `Enter the ${name} in digits, ${least} to ${most}`;
    if (value < least || value > most) return `The ${name} must be ${least} to ${most}`;
  }
  const within = (value, least, most) => Number.isInteger(value) && value >= least && value <= most;
  if (!within(position?.round, 0, 3)) return 'Choose the round wind';
  for (const [index, player] of (position?.players ?? []).entries()) {
    if (!Number.isFinite(player?.score)) return `Enter ${WINDS[index]}'s points as digits alone, such as 25000`;
    // Every payment is rounded up to a hundred (EMA 4.1.2). A number field
    // reads 25.000 as 25, and in some languages 25,000 too.
    if (player.score % 100) return `${WINDS[index]}'s points must be whole hundreds, typed as 25000`;
    if (!within(player.score, -100000, 200000)) return `${WINDS[index]}'s points must be -100,000 to 200,000`;
    if ((player.melds ?? []).some(m => !within(m?.from, 0, 3))) return `Choose who supplied each of ${WINDS[index]}'s called sets`;
    if ((player.discards ?? []).some(d => !within(d?.order, 0, MAX_ORDER - 1))) {
      return `Give each of ${WINDS[index]}'s discards an order number from 0 to ${MAX_ORDER - 1}`;
    }
  }
  return null;
}

/** Discard order numbers run below this; the engine refuses any other. */
export const MAX_ORDER = 400;

/** The order number the next discard at the table will carry. The one count
 * for the physical table's recorded moves, its editor's earlier discards and
 * a guided game's kans, which each used to count it. */
export function nextOrder(position) {
  return Math.max(-1, ...position.players.flatMap(player => player.discards.map(entry => entry.order))) + 1;
}

/** A discard typed in as an earlier one takes the lowest number that is free,
 * as where a mistaken one was removed, and comes before the tile on offer,
 * which was thrown last and moves up by one. The tile on offer itself, typed
 * into its own river, stays the latest. After a riichi of its seat it was
 * thrown from the draw. */
export function addPastDiscard(p, seat, tile) {
  const thrown = p.players.flatMap(player => player.discards), latest = nextOrder(p) - 1;
  const asked = p.phase === 'call' && p.pending_kind === 'discard' ? p.pending : null;
  const offered = asked && p.players[p.turn].discards.find(entry => entry.order === latest && entry.tile === asked);
  let order = 0;
  if (asked === tile && seat === p.turn && !offered) order = latest + 1;
  else while (thrown.some(entry => entry.order === order)) order++;
  if (offered && order > offered.order) { order = offered.order; offered.order++; }
  const { discards } = p.players[seat];
  discards.push({ tile, order, drawn: discards.some(entry => entry.riichi && entry.order < order), riichi: false, claimed: false });
  discards.sort((a, b) => a.order - b.order);
}

/** A quad's turn as recorded: the next discard's order number, or none where
 * that is past what a draft holds. */
export function quadTurn(position) {
  const turn = nextOrder(position);
  return turn < MAX_ORDER ? turn : undefined;
}

const SELF_QUADS = ['concealed-kan', 'extended-kan'];

/** The position as the engine is asked it. A draft keeps two facts of
 * Mortal's replay under names of its own, which the engine and every other
 * reader of the draft pass over: a seat's `drew_at_riichi`, the tile it drew
 * on the turn it declared riichi, and a quad's `declared_turn`, the order
 * number of the discard that turn ended with, or will. Here they become the
 * engine's `riichi_draw` and `order` where they still hold after any edit,
 * where the engine would otherwise refuse the table: the riichi draw for the
 * seat analysed alone while it is in riichi; a quad's turn while the set is
 * still a quad of the seat's own, that discard still its own or the turn
 * still being played, and for an added kan still after the discard its pon
 * took. Without them the engine guesses, as for a position typed in. The
 * engine's own two names are never a draft's: whatever a draft holds under
 * them is left out. Mortal's replay refuses a turn on one ground more, which
 * only the engine's pairing of sets and discards knows (analysisOf). */
export function analysisInput(position) {
  const p = structuredClone(position), made = nextOrder(p);
  const playingOn = (p.phase === 'act' && p.after_quad) || (p.phase === 'call' && SELF_QUADS.includes(p.pending_kind));
  p.players.forEach((player, index) => {
    const drawn = player.drew_at_riichi;
    delete player.drew_at_riichi;
    delete player.riichi_draw;
    if (drawn != null && index === p.seat && player.riichi !== 'none') player.riichi_draw = drawn;
    // After its riichi a seat throws what it draws, whatever a river typed in
    // tile by tile, or saved before that was marked, says of it.
    const declared = player.discards.find(entry => entry.riichi)?.order;
    if (declared != null) for (const entry of player.discards) if (entry.order > declared) entry.drawn = true;
    for (const meld of player.melds) {
      const turn = meld.declared_turn;
      delete meld.declared_turn;
      delete meld.order;
      if (turn == null || !SELF_QUADS.includes(meld.kind)) continue;
      const ended = player.discards.some(entry => entry.order === turn);
      const played = playingOn && index === p.turn && turn === made;
      // The discard an added kan's pon took, from the seat it came from: the
      // engine pairs a triplet with a claimed discard of the set's own tile.
      const supplier = p.players[(index + meld.from) % 4];
      const early = meld.kind === 'extended-kan' && Boolean(supplier?.discards.some(entry => entry.claimed
        && entry.tile === meld.tile && entry.order >= turn));
      if ((ended || played) && !early) meld.order = turn;
    }
  });
  return p;
}

/** The engine for a typed-in table, which the caller frees; `Analysis` is the
 * engine's PhysicalAnalysis. The table is told with the two facts
 * (analysisInput) only where the engine takes them, building the table and
 * replaying it for Mortal, and otherwise without them, as every table was
 * told before a draft kept them. An edit after the move can leave a fact
 * that fits the table no longer, in ways only the engine's own pairing of
 * sets and discards knows: a quad's turn on a discard that now follows a
 * call makes Mortal's replay refuse the whole table. So the engine itself is
 * asked, and a fact never costs a table the advice it had without it. */
export function analysisOf(Analysis, position) {
  const told = analysisInput(position);
  if (told.players.some(player => player.riichi_draw != null || player.melds.some(meld => meld.order != null))) {
    let engine = null;
    try {
      engine = new Analysis(told);
      engine.agent_observation_mortal();
      return engine;
    } catch {
      engine?.free();
    }
    for (const player of told.players) {
      delete player.riichi_draw;
      for (const meld of player.melds) delete meld.order;
    }
  }
  return new Analysis(told);
}

/** A typed-in table after a change to it, `after`, less a riichi draw the
 * change left without its declaration. The draw is of the turn a seat
 * declared on, and the table's editor can move the declaration to another
 * discard, or take it back and put it elsewhere, without touching the draw,
 * which would then be told of a turn it was not drawn on. A change that
 * records a draw itself (recordDiscard) keeps its own. */
export function withoutStaleDraw(before, after) {
  const declared = seat => (seat.riichi === 'none' ? null : seat.discards.find(entry => entry.riichi)?.order ?? null);
  after.players.forEach((player, index) => {
    const was = before.players[index];
    if (player.drew_at_riichi != null && player.drew_at_riichi === was?.drew_at_riichi && declared(player) !== declared(was)) {
      delete player.drew_at_riichi;
    }
  });
  return after;
}

export function remove(hand, tile) {
  const index = hand.indexOf(tile);
  if (index < 0) throw new Error(`This hand does not hold the ${tileWords(tile)}`);
  hand.splice(index, 1);
}

/** Whether the table can still be in its first turns, by what lies on it: no
 * set, one discard from each seat up to the one whose turn it is, and none
 * after it. A table joined in mid-hand may have no discards typed in, so its
 * wall counts too: North's first draw leaves 66 tiles, 65 on a table saved
 * while the count could be one short. Where it cannot, the engine takes the
 * first turns as broken whatever the table's flag says (`Position::build`),
 * and so does the page. */
export function firstTurnsLeft(position) {
  if (Number.isInteger(position.wall) && position.wall < 65) return false;
  const thrown = position.phase === 'act' ? position.turn : position.turn + 1;
  return position.players.every((player, seat) => !player.melds.length && player.discards.length === Number(seat < thrown));
}

/** The live wall as the table itself tells it, in whatever order its discards
 * and sets were entered. Every turn takes a tile of it but one that began
 * with a call, and every kan one more as its replacement is drawn. */
export function countedWall(p) {
  const sets = p.players.flatMap(player => player.melds), isKan = set => set.kind.includes('kan');
  const thrown = p.players.reduce((sum, player) => sum + player.discards.length, 0);
  // A kan's own turn goes on while it can be robbed and until its draw. The
  // caller's turn begins with the call (EMA 3.1): the tile that was on offer
  // is marked Claimed.
  const robbing = p.phase === 'call' && ['extended-kan', 'concealed-kan'].includes(p.pending_kind), waiting = p.phase === 'draw' && Boolean(p.after_quad);
  const called = p.phase === 'call' && !robbing && Boolean(p.players[p.turn].discards.at(-1)?.claimed);
  const turns = thrown + Number(p.phase === 'act' || robbing || waiting || called) - sets.filter(set => set.kind !== 'concealed-kan').length;
  const drawnFor = sets.filter(isKan).length - Number(waiting || (robbing && p.players[p.turn].melds.some(set => isKan(set) && set.tile === p.pending)));
  // The dealer's first draw is out of the wall, however little is entered yet.
  return Math.max(0, 70 - Math.max(1, turns) - drawnFor);
}
/** The table with its live wall counted, unless its player typed the count,
 * which only the moves recorded after it then change. */
export const withCount = p => (p.wall_counted && p.phase !== 'over' ? { ...p, wall: countedWall(p) } : p);

/** Whether the draw is the dealer's first, which the 69 tiles a new table
 * counts are already without: nobody has discarded or declared a kan. A
 * guided game starts from 70, and counts it. */
const dealersFirst = (p, seat) => seat === 0 && p.wall === 69 && nextOrder(p) === 0 && !p.players[0].melds.length;

/** Every discard at the table in the order they were made, each with the seat
 * it is `from`. */
const riverOf = p => p.players.flatMap((player, from) => player.discards.map(entry => ({ ...entry, from }))).sort((a, b) => a.order - b.order);

/** Whether a set of the seat, of one of `kinds`, took the discard `last`. */
const tookLast = (p, seat, last, ...kinds) => p.players[seat].melds.some(set => kinds.includes(set.kind) && last?.from === (seat + set.from) % 4
  && (set.kind === 'chii' ? runTiles(set.tile) : [set.tile]).includes(last.tile));

/** Whether the seat's turn began with a pon or chii of the last discard, and
 * so without a draw. The discard's mark, Claimed, may be entered later: until
 * then the seat has more called sets than claimed discards it played after. */
function beganWithCall(p, seat) {
  const river = riverOf(p), last = river.at(-1), called = p.players[seat].melds.filter(set => set.kind !== 'concealed-kan');
  if (!tookLast(p, seat, last, 'pon', 'chii')) return false;
  return last.claimed || called.length > river.filter((entry, at) => entry.claimed && river[at + 1]?.from === seat).length;
}

/** Physical sets in display order. A chii comes from the left, so its
 * actual claimed tile is first (the sideways position). Counting and call
 * validation use this same multiset; they do not depend on sequence order.
 * Older drafts without the optional metadata keep their previous ordering. */
export function setTiles(meld) {
  const tiles = meld.kind === 'chii'
    ? runTiles(meld.tile)
    : Array(meld.kind.includes('kan') ? 4 : 3).fill(meld.tile);
  const claimed = tiles.indexOf(meld.claimed_tile);
  if (meld.kind === 'chii' && claimed > 0) {
    tiles.splice(claimed, 1);
    tiles.unshift(meld.claimed_tile);
  }
  return tiles;
}

/** Whether `tile` completes `concealed`, the tiles `seat` waits with beside
 * its sets. Who lets such a tile go is furiten until they next draw or claim,
 * and in riichi to the end of the hand, also where the hand has no yaku (EMA
 * 3.3.9). The engine is asked (`choicesOf`, a position to its choices) about a
 * table of its own that holds the hand, its sets and the tile alone, since the
 * real one may be half entered. It offers ron, or says that a pass causes
 * furiten. A concealed kan is robbed only by thirteen orphans, so it is asked
 * as one. */
export function completesHand(p, seat, concealed, { tile, kind }, choicesOf) {
  const { melds } = p.players[seat], probe = emptyPosition(), from = (seat + 1) % 4, quad = kind === 'concealed-kan';
  Object.assign(probe, { seat, round: p.round, kyoku: p.kyoku, wall: 50, first_turns: false,
    turn: from, phase: 'call', pending: tile, pending_kind: quad ? kind : 'discard' });
  probe.players[seat].hand = concealed;
  probe.players[seat].melds = melds.map(({ kind, tile, from, claimed_tile }) => ({ kind, tile, from, claimed_tile }));
  if (quad) probe.players[from].melds = [{ kind, tile, from: 0 }];
  else probe.players[from].discards = [{ tile, order: 0, drawn: false, riichi: false, claimed: false }];
  // An indicator, and one for each of the player's kans: the table's own
  // where it has them, so no tile shows more copies than the table does.
  const needed = 1 + melds.filter(m => m.kind.includes('kan')).length;
  probe.indicators = p.indicators.slice(0, needed);
  while (probe.indicators.length < needed) {
    const shown = new Map(TILE_TYPES.map(t => [t, 0]));
    const seen = t => shown.set(t, shown.get(t) + 1);
    probe.indicators.forEach(seen); concealed.forEach(seen); melds.forEach(m => setTiles(m).forEach(seen));
    if (quad) setTiles(probe.players[from].melds[0]).forEach(seen); else seen(tile);
    probe.indicators.push(TILE_TYPES.find(t => shown.get(t) < 4));
  }
  return choicesOf(probe).some(c => c.kind === 'ron' || c.causes_furiten);
}

/** The table with its pending tile let go, as the next move recorded says it
 * was: whoever's entered hand it completes is furiten now, asked about it or
 * not. `acting` is the seat whose discard is recorded, and its tile, for a hand
 * its draw was typed into: it waited without the tile it throws in riichi. */
export function letGo(position, choicesOf, acting = null) {
  if (position.phase !== 'call' || !position.pending) return position;
  const p = structuredClone(position);
  p.players.forEach((player, seat) => {
    if (seat === p.turn || player.furiten) return;
    const concealed = [...player.hand], waiting = 13 - 3 * player.melds.length;
    // A hand the engine does not take, with five of a tile in it, must not
    // stop the move being recorded: it is said once its player asks.
    try {
      if (acting?.seat === seat && concealed.length === waiting + 1) remove(concealed, acting.tile);
      if (concealed.length === waiting) player.furiten = completesHand(p, seat, concealed, { tile: p.pending, kind: p.pending_kind }, choicesOf);
    } catch { /* Not known, so not marked. */ }
  });
  return p;
}

/** Refuses a move of a hand that does not hold the `wanted` tiles it has
 * `before` it, less three for each set: it may hold a set's own tiles still. */
function holds({ hand, melds }, seat, wanted, before) {
  const needed = wanted - 3 * melds.length;
  if (hand.length !== needed) throw new Error(`${WINDS[seat]} needs ${needed} concealed tile${needed === 1 ? '' : 's'} before ${before}, and has ${hand.length}`);
}

/** Whether the live wall's count was read off the table while somebody held
 * the tile they had drawn, and so is without it: as it stands typed with no
 * tile on offer, drawn or claimed. Typed in the moment before that draw it is
 * one too high instead, which is the rarer. */
const readAfterDraw = p => p.wall_counted === false && Number.isInteger(p.wall) && p.phase === 'act' && !p.drawn && !p.just_claimed;

/** Refuses a draw where the live wall has no tile for it, or no count. */
function wallHolds({ wall }) {
  if (!Number.isInteger(wall)) throw new Error('Enter the live wall count first');
  if (wall <= 0) throw new Error('The live wall is empty');
}

export function recordDraw(position, seat, tile) {
  if (!TILE_TYPES.includes(tile)) throw new Error('Choose the tile drawn at the physical table');
  wallHolds(position);
  const p = structuredClone(position);
  const player = p.players[seat];
  if (!player.hand.length) throw new Error('This hand is unknown: record its discard, which counts its draw');
  if (player.hand.length === 14 - 3 * player.melds.length) {
    // The table may know how this turn began: then the tile pressed is the one
    // thrown, with Move left at Draw.
    const begun = p.turn === seat && p.phase === 'act' && (p.drawn ? 'drawn' : p.just_claimed ? 'called' : '');
    throw new Error(begun ? `${WINDS[seat]} has ${begun} already: choose Discard as Move` : 'The drawn tile is already in this hand: choose it as Drawn tile');
  }
  holds(player, seat, 13, 'its draw');
  player.hand.push(tile);
  player.furiten = player.riichi !== 'none' && player.furiten;
  // An open kan of the tile on offer, entered in the seat's own panel, says so
  // too. One of an older discard does not, as at a table joined since, nor a
  // kan of the seat's own turn: an ordinary draw may follow either.
  const last = riverOf(p).at(-1), offered = p.phase === 'call' && p.pending_kind === 'discard' && last?.from === p.turn && last.tile === p.pending;
  p.after_quad = (offered && tookLast(p, seat, last, 'kan')) || (p.turn === seat && (p.after_quad
    || (p.phase === 'call' && ['extended-kan', 'concealed-kan'].includes(p.pending_kind))));
  // Ippatsu survives the kan's robbery window, then ends when the kan stands.
  if (p.after_quad) endIppatsu(p);
  p.turn = seat; p.seat = seat; p.phase = 'act'; p.drawn = tile;
  p.pending = null; p.pending_kind = 'discard'; p.just_claimed = null;
  if (!dealersFirst(position, seat)) p.wall--;
  if (p.wall_counted === false) delete p.wall_counted;
  return p;
}

/** Ends every seat's ippatsu, as any call or kan does (EMA 4.2.1). */
export function endIppatsu(p) { p.players.forEach(player => { player.ippatsu = false; }); }

export function recordDiscard(position, seat, tile, riichi = false) {
  if (!TILE_TYPES.includes(tile)) throw new Error('Choose the tile discarded at the physical table');
  const p = structuredClone(position);
  const player = p.players[seat];
  const known = player.hand.length > 0;
  if (known) {
    if (player.hand.length === 13 - 3 * player.melds.length) throw new Error('Record this player’s draw or call before discarding');
    holds(player, seat, 14, 'this discard');
    remove(player.hand, tile);
  }
  if (riichi && player.riichi !== 'none') throw new Error('This player has already declared riichi');
  if (riichi && !Number.isFinite(player.score)) throw new Error(`Enter ${WINDS[seat]}’s points first`);
  // An unknown hand's draw is counted with its discard, and so is the
  // replacement of its open kan, unless the table shows it counted or that the
  // turn had none. Another kan's turn took a tile more, which a typed count is
  // not told of: it is typed again after this discard, not before it.
  const begun = p.turn === seat && p.phase === 'act' && (p.drawn || p.just_claimed);
  if (!known && !begun && !readAfterDraw(p) && !dealersFirst(p, seat) && !beganWithCall(p, seat)) {
    wallHolds(p);
    p.wall--;
  }
  if (p.wall_counted === false) delete p.wall_counted;
  const double = p.first_turns && firstTurnsLeft({ ...p, phase: 'act', turn: seat });
  // Nobody discards without having drawn or claimed, which ends the furiten of
  // a win let go but for a riichi hand (EMA 3.3.9), also where the draw was
  // typed into the hand and not recorded.
  if (player.riichi === 'none') player.furiten = false;
  const order = nextOrder(p);
  // An added kan entered in the seat's panel this turn (`entered_turn`) stands
  // now: until this discard it could be robbed, with ippatsu.
  if (player.melds.some(set => set.kind === 'extended-kan' && set.entered_turn === order)) endIppatsu(p);
  // After a riichi every tile thrown is the one drawn, also where the hand is
  // not known.
  const drawn = (p.turn === seat && p.drawn === tile) || player.discards.some(entry => entry.riichi);
  player.discards.push({ tile, order, drawn, riichi, claimed: false });
  // The bet may take the points below zero: the player borrows it (EMA 4.1.4).
  if (riichi) { player.riichi = double ? 'double' : 'riichi'; player.ippatsu = true; player.score -= 1000; p.riichi_sticks++; }
  else player.ippatsu = false;
  // The tile drawn on the turn of the declaration, where the hand is known:
  // Mortal reads the hand of that turn for as long as the riichi stands. A
  // declaration whose draw is not known keeps none, nor that of an earlier
  // one the table's editor took back.
  if (riichi) {
    if (known && p.turn === seat && p.drawn) player.drew_at_riichi = p.drawn;
    else delete player.drew_at_riichi;
  }
  if (p.players.every(player => player.discards.length > 0)) p.first_turns = false;
  p.turn = seat; p.phase = 'call'; p.pending = tile; p.pending_kind = 'discard';
  p.drawn = null; p.just_claimed = null; p.after_quad = false;
  return p;
}

/** Record only the analysed seat's real choice. Never fill in unseen tiles,
 * other players' responses, a replacement draw, or another dora indicator. */
export function recordChoice(position, choice, choices) {
  if (!choices.some(entry => sameMove(entry, choice))) {
    throw new Error('Analyse this position again before recording a choice');
  }
  if (choice.kind === 'discard' || choice.kind === 'riichi') return recordDiscard(position, position.seat, choice.tile, choice.kind === 'riichi');
  const p = structuredClone(position), player = p.players[p.seat];
  if (choice.kind === 'pass') {
    if (choices.some(entry => entry.causes_furiten || entry.kind === 'ron')) player.furiten = true;
    // Keep the discard available for the other seats' real responses.
    return p;
  }
  if (choice.kind === 'ron' || choice.kind === 'tsumo') { p.phase = 'over'; return p; }
  if (['pon', 'chii', 'kan'].includes(choice.kind)) {
    const offered = p.pending;
    const discard = p.players[p.turn].discards.reduce((last, entry) => !last || entry.order > last.order ? entry : last, null);
    if (!discard || discard.tile !== offered || discard.claimed) throw new Error('This discard is no longer available');
    const tiles = choice.kind === 'chii'
      ? runTiles(choice.tile)
      : Array(choice.kind === 'kan' ? 4 : 3).fill(offered);
    if (!tiles.includes(offered)) throw new Error('The called set must include the offered tile');
    tiles.splice(tiles.indexOf(offered), 1);
    for (const tile of tiles) remove(player.hand, tile);
    discard.claimed = true;
    player.melds.push({ kind: choice.kind, tile: choice.kind === 'chii' ? choice.tile : offered, from: (p.turn - p.seat + 4) % 4, claimed_tile: offered });
    player.furiten = false;
    p.just_claimed = choice.kind === 'kan' ? null : offered;
  } else if (choice.kind === 'concealed-kan') {
    for (let i = 0; i < 4; i++) remove(player.hand, choice.tile);
    // A quad's turn is that of the discard the turn will end with.
    player.melds.push({ kind: choice.kind, tile: choice.tile, from: 0, declared_turn: quadTurn(p) });
  } else if (choice.kind === 'extended-kan') {
    const meld = player.melds.find(m => m.kind === 'pon' && m.tile === choice.tile);
    if (!meld) throw new Error('The pon is missing');
    remove(player.hand, choice.tile); meld.kind = choice.kind; meld.declared_turn = quadTurn(p);
  } else throw new Error('Unknown choice');
  p.first_turns = false;
  if (['pon', 'chii', 'kan'].includes(choice.kind)) endIppatsu(p);
  p.turn = p.seat; p.drawn = null; p.pending = null;
  p.after_quad = choice.kind.includes('kan');
  p.phase = p.after_quad ? 'draw' : 'act';
  if (choice.kind === 'concealed-kan' || choice.kind === 'extended-kan') {
    p.phase = 'call'; p.pending = choice.tile; p.pending_kind = choice.kind;
  }
  return p;
}
