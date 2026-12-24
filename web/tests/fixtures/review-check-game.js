import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { MatchSession } from '../../src/lib/session.js';
import { scanMatch } from '../../src/lib/game-review.js';

/** The review check's game (scripts/game-review-check.mjs): seed 5 against
 * Beginner players, played to its standings by a player who takes every win,
 * declares every riichi and otherwise throws the tile just drawn. It is the
 * game the "What would change its mind?" prototype was measured on. */
export function reviewCheckGame(Game) {
  const match = new MatchSession(Game, 5, 'beginner', { formerClub: true });
  try {
    match.advance(false);
    for (let step = 0; step < 5000 && !match.over; step++) {
      if (match.engine.hand_is_over()) { match.apply({ type: 'next' }); match.advance(false); continue; }
      const choices = match.choices, drawn = match.view.seats[0].drawn;
      const choice = choices.find(c => ['ron', 'tsumo', 'riichi'].includes(c.kind)) ?? choices.find(c => c.kind === 'pass')
        ?? choices.find(c => c.kind === 'discard' && c.tile === drawn) ?? choices.find(c => c.kind === 'discard') ?? choices[0];
      match.apply({ type: 'choose', kind: choice.kind, tile: choice.tile ?? null }); match.advance(false);
    }
    assert.ok(match.over, 'the game reaches its standings');
    return match.snapshot();
  } finally { match.dispose(); }
}

const MOVES = { d: 'discard', p: 'pass', r: 'riichi', o: 'pon', c: 'chii', k: 'kan', K: 'concealed-kan', E: 'extended-kan', R: 'ron', T: 'tsumo' };
const advised = JSON.parse(readFileSync(new URL('./club-advised-games.json', import.meta.url), 'utf8'));

/** A whole game against Club players in which the player made, at every
 * decision, the move the page's Club adviser picked for it. It comes to riichi
 * far more often than the review check's player, who throws the tile just
 * drawn, so a riichi's second question is asked in hands after the first. The
 * moves are written down (club-advised-games.json), since the tests count what
 * they find in these very games: Club has advised otherwise since 24 December
 * 2026, and may again. */
export function clubAdvisedGame(Game, seed) {
  const match = new MatchSession(Game, seed, 'club', { formerClub: true });
  try {
    match.advance(false);
    for (const move of advised[seed].split(' ')) {
      match.apply(move === 'n' ? { type: 'next' } : { type: 'choose', kind: MOVES[move[0]], tile: move.slice(1) || null }); match.advance(false);
    }
    assert.ok(match.over, 'the game reaches its standings');
    return match.snapshot();
  } finally { match.dispose(); }
}

/** Shows `visit` every decision of a finished game as the review reads it:
 * on a replay played on to each hand's end, where the engine still keeps the
 * hand's decisions, with the decision's table as the page showed it
 * (`view`), its review note, and its written position copied as plain data,
 * the way the page passes a position on. */
export function eachDecision(Game, snapshot, visit) {
  const hands = scanMatch(Game, snapshot);
  const match = MatchSession.dealt(Game, snapshot);
  try {
    match.advance(false);
    let at = 0;
    for (const hand of hands) {
      for (; at < hand.end; at++) { match.apply(snapshot.commands[at]); match.advance(false); }
      const engine = match.engine, notes = engine.review();
      hand.frames.forEach((frame, index) => {
        const position = JSON.parse(JSON.stringify(engine.review_position(index)));
        visit({ hand, index, view: frame.view, note: notes[index], engine, position });
      });
    }
  } finally { match.dispose(); }
}

/** The table at each of a hand's decisions, as the engine writes it at the
 * hand's end (Game.review_position), from a replay of the match of its own:
 * what a review keeps of a hand it has reviewed (MatchReview, `hand.tables`),
 * for a test that has no review to read it from. */
export function handTables(Game, snapshot, hand) {
  const match = MatchSession.dealt(Game, snapshot);
  try {
    match.advance(false);
    for (const command of snapshot.commands.slice(0, hand.end)) { match.apply(command); match.advance(false); }
    return hand.frames.map((_, index) => match.engine.review_position(index));
  } finally { match.dispose(); }
}
