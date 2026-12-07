import { emptyPosition, parseTiles } from '../../src/lib/physical-position.js';

/** The last hand's tables of riichi_core::all_last's tests, typed in as
 * Physical play takes a table: South 4, thirty tiles left, the south wind
 * the indicator, nothing thrown before, and nobody's tiles but those of
 * `seat`, the seat asked, which holds `hand`, `drawn` among them; the points
 * by seat. */
export function southFour({ seat = 3, hand, drawn = null, scores }) {
  const position = emptyPosition();
  Object.assign(position, { seat, turn: seat, round: 1, kyoku: 4, wall: 30, indicators: ['2z'], drawn, first_turns: false });
  position.players.forEach((player, at) => { player.score = scores[at]; });
  position.players[seat].hand = parseTiles(hand);
  return position;
}

/** North to move on 23456m 456p 678s 33s with the 9p drawn, the 9p its one
 * riichi tile; East on 20,000, South on 36,000 + `gap`, West on 28,000 -
 * `gap` and North on 36,000. Thrown undeclared, the 9p keeps North first
 * through every win while `gap` is under 1,000. */
export const probe = gap => southFour({ hand: '23456m456p678s33s9p', drawn: '9p', scores: [20000, 36000 + gap, 28000 - gap, 36000] });

/** North to move on 123456m 456p 678s 33s with the 1m drawn, which wins:
 * pinfu and menzen tsumo, which leaves North alone in last while West holds
 * 12,000 or more. Every tile is a riichi tile, and short. */
export const tsumo = west => southFour({ hand: '123456m456p678s33s', drawn: '1m', scores: [52000 - west, 38000, west, 10000] });

/** West has just thrown the 1m, which North, on 23456m 456p 678s 33s, may
 * chii or ron: pinfu, which leaves North alone in last while West holds more
 * than 12,000. */
export function ron(west) {
  const position = southFour({ hand: '23456m456p678s33s', scores: [52000 - west, 38000, west, 10000] });
  Object.assign(position, { turn: 2, phase: 'call', pending: '1m' });
  position.players[2].discards.push({ tile: '1m', order: 0, drawn: false, riichi: false, claimed: false });
  return position;
}

/** North on the probe's hand, 23456m 456p 678s 33s with the 9p drawn, on the
 * points `scores` by seat. Declared with the 9p, the hand waits on 1m, 4m and
 * 7m, and at the most a win is a haneman, or a baiman for a 4m or 7m
 * self-draw. On STAYS_LAST every win of that reach leaves North alone in
 * last, so silent-last throws the 9p undeclared; on COULD_LIFT a ron off
 * West lifts North past it, and the reach stands. Neither keeps North
 * first, so dama lets the reach stand at both. */
export const northOn = scores => southFour({ hand: '23456m456p678s33s9p', drawn: '9p', scores });
export const STAYS_LAST = Object.freeze([33000, 33000, 33000, 1000]);
export const COULD_LIFT = Object.freeze([30000, 36000, 20000, 14000]);

/** riichi_core::all_last's `lowly`: North on the probe's hand on 10,000,
 * South on 10,000 + `gap`, East and West on 60,000. At the most a ron off
 * South ties the two at a gap of 24,000 and a self-draw at 20,000, so at
 * 20,100 only that ron could lift North, which a furiten tick, read as it
 * stands, would bar. */
export const lowly = gap => northOn([60000, 10000 + gap, 60000, 10000]);
