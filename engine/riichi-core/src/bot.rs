//! A heuristic opponent: efficiency, a little value, and defence.
//!
//! This is the Club tier of the game, across the table and as an adviser
//! ([`Style::club`]), and without its care for a yaku the fixed benchmark the
//! trained opponents are measured against ([`Style::yardstick`]). It plays by
//! rules a competent club player would recognise rather than by search:
//!
//! - discard for speed, counting how many tiles would improve the hand and
//!   how many copies of each are still unseen;
//! - keep a hand that can actually be declared, since a complete hand with
//!   no yaku is not a win (EMA 2025 section 3.2);
//! - fold against a declared riichi when the hand is not close, preferring
//!   tiles that player has already discarded, which can never deal in
//!   (section 3.3.9 makes them furiten on their own discards).
//!
//! It is deliberately simple and deterministic given a seed.

use crate::game::{Action, Call, Hand, Player};
use crate::hand::TileSet;
use crate::rng::Rng;
use crate::score::WinBy;
use crate::shanten;
use crate::tile::Tile;
use crate::Wind;

/// How the bot weighs speed against safety.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Style {
    /// How far from a win the hand may be before the bot folds against a
    /// declared riichi. Zero means fold unless already waiting; a large
    /// number means never fold at all.
    pub fold_beyond_shanten: i32,
    /// How often to take a plausible discard rather than the best one, as a
    /// share between zero and one. A little of this is what separates a
    /// beginner from a player who counts.
    pub looseness: f64,
    /// What a dora is worth, counted in tiles of acceptance given up to keep
    /// it. Zero ignores dora entirely, which is how a beginner plays: fast
    /// hands worth nothing. The hand is only worth playing if it scores.
    pub dora_worth: i64,
    /// Whether an opened hand is played for a yaku it can win with: which
    /// tile goes, and which sets are worth calling. Without it a hand often
    /// ends up waiting for tiles that complete it and are no win.
    pub minds_yaku: bool,
}

impl Default for Style {
    fn default() -> Style {
        Style::yardstick()
    }
}

impl Style {
    /// Plays for speed, never folds, and is loose about which tile goes.
    pub fn beginner() -> Style {
        Style {
            fold_beyond_shanten: 99,
            looseness: 0.35,
            dora_worth: 0,
            minds_yaku: false,
        }
    }

    /// The club player people meet, across the table and as an adviser: the
    /// yardstick's play, and an opened hand that keeps a yaku in reach.
    ///
    /// Its moves are not in a saved match but made again from the seed, and so
    /// are the beginner's. A change to how either plays needs a new save
    /// format, with the player as it was kept for the matches of the one
    /// before, as the yardstick is.
    pub fn club() -> Style {
        Style {
            minds_yaku: true,
            ..Style::yardstick()
        }
    }

    /// The benchmark the trained networks are measured against: counts its
    /// tiles and folds against a riichi. It is the club player as everybody
    /// met it until 24 December 2026, and does not change, or no measurement
    /// could be set beside an earlier one. A match saved by then goes on with
    /// it too, since its moves are played again from the seed.
    pub fn yardstick() -> Style {
        Style {
            fold_beyond_shanten: 1,
            looseness: 0.0,
            // A dora is worth about twelve tiles of acceptance. Measured
            // in the duel against three club players with no dora sense,
            // over two seeds of eight thousand games each: 0.018 placement
            // on one and 0.031 on the other, which is 0.024 together at
            // three standard errors.
            dora_worth: 12,
            minds_yaku: false,
        }
    }
}

/// The heuristic player.
#[derive(Clone, Debug)]
pub struct Bot {
    /// Its style.
    pub style: Style,
    rng: Rng,
}

impl Bot {
    /// A bot of the yardstick's style.
    pub fn new(seed: u64) -> Bot {
        Bot {
            style: Style::default(),
            rng: Rng::from_seed(seed),
        }
    }

    /// A bot with a chosen style.
    pub fn with_style(seed: u64, style: Style) -> Bot {
        Bot {
            style,
            rng: Rng::from_seed(seed),
        }
    }

    /// Chooses among the actions the engine offers the turn player.
    pub fn act(&mut self, hand: &Hand) -> Action {
        let actions = hand.legal_actions();
        assert!(!actions.is_empty(), "a player always has something to do");

        // Take a win whenever it is there.
        if let Some(action) = actions
            .iter()
            .find(|action| matches!(action, Action::Tsumo))
        {
            return *action;
        }

        let seat = hand.turn;
        let player = &hand.players[seat.index()];
        let threats = threats(hand, seat);

        // Riichi whenever it is offered, both styles alike.
        let riichi: Vec<Action> = actions
            .iter()
            .copied()
            .filter(|action| matches!(action, Action::Riichi(_)))
            .collect();
        if !riichi.is_empty() {
            let choice = self.best_discard(
                hand,
                player,
                riichi.iter().filter_map(discarded_tile).collect(),
                &threats,
            );
            return Action::Riichi(choice);
        }

        // A concealed quad, but never one that costs the hand its shape.
        if let Some(action) = actions.iter().find(|action| match action {
            Action::ConcealedKan(tile) => !self.quad_hurts(player, *tile),
            _ => false,
        }) {
            return *action;
        }

        let candidates: Vec<Tile> = actions.iter().filter_map(discarded_tile).collect();
        Action::Discard(self.best_discard(hand, player, candidates, &threats))
    }

    /// Chooses among the calls the engine offers, or passes.
    pub fn call(&mut self, hand: &Hand, seat: Wind, offered: &[Call]) -> Call {
        // A win is always taken.
        if offered.contains(&Call::Ron) {
            return Call::Ron;
        }
        let player = &hand.players[seat.index()];
        let tile = match hand.pending_discard {
            Some((_, tile)) => tile,
            None => return Call::Pass,
        };
        // Do not open a hand that has nowhere to go, and do not open at all
        // while somebody is waiting on a declared riichi.
        if !threats(hand, seat).is_empty() {
            return Call::Pass;
        }
        let before = shanten::shanten(&player.hand, player.melds.len());
        let mut best = Call::Pass;
        let mut best_shanten = before;
        for call in offered {
            let Some(after) = distance_after_call(player, tile, call) else {
                continue;
            };
            // A tile that completes the hand and is no win leaves it waiting,
            // as it waited before.
            let after = if self.style.minds_yaku {
                after.max(shanten::TENPAI)
            } else {
                after
            };
            // Only call if it brings the hand closer and the hand can still
            // be declared once it is open.
            if after < best_shanten
                && (self.open_hand_has_a_future(hand, seat, tile, call)
                    || (self.style.minds_yaku
                        && !player.is_concealed()
                        && after == shanten::TENPAI
                        && waits_to_win_after(hand, seat, *call)))
            {
                best_shanten = after;
                best = *call;
            }
        }
        best
    }

    /// Whether an opened hand could still find a yaku: a triplet of dragons
    /// or of a wind that scores, or a hand with no terminals or honours at
    /// all, which All Simples covers. One that minds its yaku knows the
    /// triplet it has already, on the table or in the hand, and that a called
    /// set with a 1, a 9 or an honour in it is there to stay.
    fn open_hand_has_a_future(&self, hand: &Hand, seat: Wind, tile: Tile, call: &Call) -> bool {
        let player = &hand.players[seat.index()];
        if matches!(call, Call::Pon | Call::Kan) && scores(hand, seat, tile) {
            return true;
        }
        if self.style.minds_yaku {
            if has_value_set(hand, player, &player.hand) {
                return true;
            }
            let outside = match call {
                Call::Chii(low) => low
                    .sequence()
                    .is_some_and(|run| run.iter().any(|tile| tile.is_terminal_or_honour())),
                _ => tile.is_terminal_or_honour(),
            };
            if outside || bars_all_simples(player) {
                return false;
            }
        }
        // Otherwise the hand needs to be heading for All Simples.
        let mut tiles: Vec<Tile> = player.hand.tiles().collect();
        tiles.push(tile);
        for meld in &player.melds {
            tiles.extend(meld.tiles());
        }
        let terminals = tiles
            .iter()
            .filter(|tile| tile.is_terminal_or_honour())
            .count();
        terminals <= 1
    }

    /// Whether declaring a quad would leave the hand further from a win.
    fn quad_hurts(&self, player: &Player, tile: Tile) -> bool {
        let before = shanten::shanten(&player.hand, player.melds.len());
        let mut probe = player.hand;
        probe.counts_mut()[tile.idx()] = 0;
        let after = shanten::shanten(&probe, player.melds.len() + 1);
        after > before
    }

    /// Picks the discard: closest to a win, then nearest to a yaku where an
    /// opened hand has none, then widest, then safest.
    fn best_discard(
        &mut self,
        hand: &Hand,
        player: &Player,
        candidates: Vec<Tile>,
        threats: &[Wind],
    ) -> Tile {
        assert!(
            !candidates.is_empty(),
            "there is always something to discard"
        );
        let turn = self.read(hand, player, threats);
        // Two passes: shanten for every candidate first, which is cheap,
        // then the far more expensive acceptance count only for the ones
        // that are actually in the running.
        let mut scored: Vec<(Tile, i32)> = Vec::with_capacity(candidates.len());
        for tile in &candidates {
            let mut probe = player.hand;
            if probe.remove(*tile) {
                scored.push((*tile, shanten::shanten(&probe, player.melds.len())));
            }
        }
        let closest = scored
            .iter()
            .map(|(_, value)| *value)
            .min()
            .unwrap_or(shanten::TENPAI);
        // A wait the hand may not win on is weighed beside the throws that
        // leave it a tile further.
        let reach = closest + i32::from(turn.goes_on && closest == shanten::TENPAI);
        let shortlist: Vec<Tile> = scored
            .iter()
            .filter(|(_, value)| turn.folding || *value <= reach)
            .map(|(tile, _)| *tile)
            .collect();

        // A loose player sometimes keeps the wrong tile. It still has to be
        // a tile they hold, so the hand stays legal, just not the best.
        if self.style.looseness > 0.0
            && (self.rng.next_u64() as f64 / u64::MAX as f64) < self.style.looseness
        {
            let pick = self.rng.below(candidates.len());
            return candidates[pick];
        }

        let mut best = candidates[0];
        let mut best_key = ([i64::MIN; 5], 0u64);
        for tile in shortlist {
            let Some(rank) = self.rank(hand, player, &turn, tile) else {
                continue;
            };
            let key = (rank, self.rng.next_u64());
            if key > best_key {
                best_key = key;
                best = tile;
            }
        }
        best
    }

    /// The turn as this player sees it before it weighs a tile.
    fn read(&self, hand: &Hand, player: &Player, threats: &[Wind]) -> Turn {
        let current = shanten::shanten(&player.hand, player.melds.len());
        let needs_yaku = self.style.minds_yaku && !player.is_concealed();
        Turn {
            unseen: hand.unseen_by(player.seat),
            dora: hand
                .wall
                .dora_indicators()
                .into_iter()
                .map(|indicator| indicator.dora())
                .collect(),
            threats: threats.to_vec(),
            folding: !threats.is_empty() && current > self.style.fold_beyond_shanten,
            needs_yaku,
            goes_on: needs_yaku
                && threats.is_empty()
                && hand.wall.remaining() >= TILES_TO_GO_ON
                && !bars_all_simples(player),
        }
    }

    /// What a discard is worth to this player, the greater the better, and
    /// all that tells two of them apart but the lot it draws between equals.
    fn rank(&self, hand: &Hand, player: &Player, turn: &Turn, tile: Tile) -> Option<[i64; 5]> {
        let mut left = player.hand;
        if !left.remove(tile) {
            return None;
        }
        let after = shanten::shanten(&left, player.melds.len());
        let safety = turn
            .threats
            .iter()
            .map(|threat| safety_of(hand, *threat, tile))
            .min()
            .unwrap_or(100) as i64;
        // Folding puts safety first, and does not count what improves the
        // hand, the expensive part of this. Otherwise speed leads and safety
        // only breaks ties.
        if turn.folding {
            return Some([safety, -(after as i64), 0, 0, 0]);
        }
        // An opened hand that keeps no triplet that scores wins by All
        // Simples, unless a called set rules that out, or by whatever yaku
        // the scorer finds in it once it waits.
        let yaku_missing = turn.needs_yaku && !has_value_set(hand, player, &left);
        let to_simples = yaku_missing && !bars_all_simples(player);
        let waiting = after == shanten::TENPAI;
        let width = if waiting && yaku_missing {
            winning_width(hand, player, &left, &turn.unseen)
        } else {
            acceptance_width(&left, player, &turn.unseen)
        };
        // On the way to All Simples the tiles that lead there count before
        // all that improve the hand: a 1 that completes a set does not.
        let leading = if to_simples && !waiting {
            acceptance_width(&simples_of(&left), player, &simples_of(&turn.unseen))
        } else {
            width
        };
        // Waiting for nothing it could win on, the hand is further away than
        // it looks: as far as one a tile from waiting where it would go on to
        // a yaku, and otherwise halfway there. So the count is in halves.
        let in_vain = waiting && width == 0 && self.style.minds_yaku;
        let distance =
            2 * after + i32::from(in_vain) + i32::from(in_vain && yaku_missing && turn.goes_on);
        // Of the throws that leave an opened hand as near, the one nearest to
        // a yaku goes before the widest, since there is no win without it: one
        // that keeps a triplet that scores, or whose wait wins as it is, then
        // by the distance to All Simples, a tile at least from such a wait.
        let yaku = if !yaku_missing || (waiting && !in_vain) {
            0
        } else if to_simples {
            shanten::shanten(&simples_of(&left), player.melds.len()).max(1)
        } else {
            OUT_OF_REACH
        };
        // Throwing a dora costs a han. Counted here in tiles of acceptance,
        // so a hand only gives one up when what it gets back is worth more
        // than the value it loses. A tile that several indicators point at is
        // worth that much more.
        let value = self.style.dora_worth
            * turn.dora.iter().filter(|marked| **marked == tile).count() as i64;
        Some([
            -(distance as i64),
            -(yaku as i64),
            leading as i64 - value,
            width as i64 - value,
            safety,
        ])
    }

    /// Whether this player would as soon throw the one tile as the other in
    /// the turn at hand: what it ranks them by is the same, and only a lot
    /// decides between them. The review calls two tiles as good by this, so
    /// that it never calls a tile as good which this player would not throw.
    pub fn holds_alike(&self, hand: &Hand, one: Tile, other: Tile) -> bool {
        let player = &hand.players[hand.turn.index()];
        let turn = self.read(hand, player, &threats(hand, hand.turn));
        let rank = self.rank(hand, player, &turn, one);
        rank.is_some() && rank == self.rank(hand, player, &turn, other)
    }

    /// Whether it is for a yaku that this player throws `own` and not `other`
    /// in the turn at hand: speed, value and safety alone would not put it
    /// first, or the yaku comes before them. The review then names the yaku,
    /// which none of its numbers says.
    pub fn throws_for_a_yaku(&self, hand: &Hand, own: Tile, other: Tile) -> bool {
        let player = &hand.players[hand.turn.index()];
        let turn = self.read(hand, player, &threats(hand, hand.turn));
        if !turn.needs_yaku || turn.folding {
            return false;
        }
        // The two tiles compared by all they are ranked by, and by the two
        // numbers that come first, how near the hand and how near a yaku is.
        let compared = |turn: &Turn| {
            let own = self.rank(hand, player, turn, own)?;
            let other = self.rank(hand, player, turn, other)?;
            Some((own.cmp(&other), own[..2].cmp(&other[..2])))
        };
        let Some((whole, first)) = compared(&turn) else {
            return false;
        };
        let without = Turn {
            needs_yaku: false,
            goes_on: false,
            ..turn
        };
        compared(&without).is_some_and(|(plain_whole, plain_first)| {
            whole.is_gt() && (plain_whole.is_le() || (first.is_gt() && plain_first.is_le()))
        })
    }
}

/// How many tiles the wall must still hold for an opened hand to leave a wait
/// it cannot win on and go on to a yaku. With fewer it keeps the wait, since a
/// waiting hand is paid at a draw. The same deals played twice: going on was
/// worth 368 points a hand, give or take 92, with 24 or more, and cost 595,
/// give or take 187, with fewer.
const TILES_TO_GO_ON: usize = 24;

/// How far off a yaku is where no discard leads to one: further than any that
/// can be counted.
const OUT_OF_REACH: i32 = 99;

/// A turn as a player sees it before it weighs its tiles one by one.
struct Turn {
    /// What the player cannot see anywhere.
    unseen: TileSet,
    dora: Vec<Tile>,
    /// Who has declared riichi against it.
    threats: Vec<Wind>,
    /// Whether it gives the hand up and looks for safety alone.
    folding: bool,
    /// Whether the hand is open, so that it needs a yaku of its tiles, and
    /// this player minds.
    needs_yaku: bool,
    /// Whether it would leave a wait it cannot win on for a hand a tile
    /// further that may win ([`TILES_TO_GO_ON`]).
    goes_on: bool,
}

/// Whether a triplet of `tile` is a yaku for `seat`: a dragon, or the wind of
/// the seat or of the round.
fn scores(hand: &Hand, seat: Wind, tile: Tile) -> bool {
    tile.is_dragon() || tile == seat.tile() || tile == hand.round.tile()
}

/// Whether the player has a triplet that scores, called or in `held`, the
/// tiles in the hand. No sequence holds a dragon or a wind.
fn has_value_set(hand: &Hand, player: &Player, held: &TileSet) -> bool {
    player
        .melds
        .iter()
        .any(|meld| scores(hand, player.seat, meld.tile))
        || held
            .tiles()
            .any(|tile| held.count(tile) >= 3 && scores(hand, player.seat, tile))
}

/// Whether one of the player's sets holds a 1, a 9 or an honour, which no
/// discard can mend.
fn bars_all_simples(player: &Player) -> bool {
    player.melds.iter().any(|meld| {
        meld.tiles()
            .into_iter()
            .any(|tile| tile.is_terminal_or_honour())
    })
}

/// The tiles All Simples has room for. What a hand lacks without the others
/// is how far it is from All Simples.
fn simples_of(tiles: &TileSet) -> TileSet {
    TileSet::from_tiles(tiles.tiles().filter(|tile| !tile.is_terminal_or_honour()))
}

/// How many tiles are left that the waiting hand `left` can win on, by the
/// scorer's word. One that completes it without a yaku counts for nothing.
fn winning_width(hand: &Hand, player: &Player, left: &TileSet, unseen: &TileSet) -> u32 {
    let mut waiting = hand.clone();
    waiting.players[player.seat.index()].hand = *left;
    let visible = player.visible_to_self();
    shanten::acceptance(left, player.melds.len(), &visible)
        .into_iter()
        .filter(|(tile, _)| {
            waiting
                .would_win(player.seat, *tile, WinBy::Discard)
                .is_ok()
        })
        .map(|(tile, _)| unseen.count(tile) as u32)
        .sum()
}

/// Whether some discard after this call leaves a wait the hand wins on, by
/// whatever yaku the scorer finds in it, such as a hand of one suit. It is
/// asked of an open hand only: a closed one can still declare riichi, and was
/// no better for such a call, 81 points a hand, give or take 340, over 315
/// hands played both ways.
fn waits_to_win_after(hand: &Hand, seat: Wind, call: Call) -> bool {
    let mut called = hand.clone();
    // A kan is followed by a tile nobody has seen yet, so it is not tried.
    if call == Call::Kan || called.resolve_calls(&[(seat, call)]).is_err() {
        return false;
    }
    let player = &called.players[seat.index()];
    let unseen = called.unseen_by(seat);
    let discards = called.legal_actions();
    discards.iter().filter_map(discarded_tile).any(|tile| {
        let mut left = player.hand;
        left.remove(tile)
            && shanten::shanten(&left, player.melds.len()) == shanten::TENPAI
            && winning_width(&called, player, &left, &unseen) > 0
    })
}

/// How far the hand is from complete once the player has called `tile` for a
/// set, before the discard that follows; nothing for a pass or a win.
pub fn distance_after_call(player: &Player, tile: Tile, call: &Call) -> Option<i32> {
    let mut left = player.hand;
    match call {
        Call::Pon | Call::Kan => {
            let copies = if matches!(call, Call::Pon) { 2 } else { 3 };
            for _ in 0..copies {
                left.remove(tile);
            }
        }
        Call::Chii(low) => {
            for member in low.sequence()? {
                if member != tile {
                    left.remove(member);
                }
            }
        }
        _ => return None,
    }
    Some(shanten::shanten(&left, player.melds.len() + 1))
}

fn discarded_tile(action: &Action) -> Option<Tile> {
    match action {
        Action::Discard(tile) | Action::Riichi(tile) => Some(*tile),
        _ => None,
    }
}

/// The seats other than `seat` that have declared riichi and are therefore
/// waiting. The review reads a discard's danger against the same seats.
pub(crate) fn threats(hand: &Hand, seat: Wind) -> Vec<Wind> {
    Wind::ALL
        .into_iter()
        .filter(|other| *other != seat && hand.players[other.index()].has_riichi())
        .collect()
}

/// How many tiles would bring the hand closer, counting the copies left:
/// `unseen` is what the player cannot see anywhere ([`Hand::unseen_by`]).
fn acceptance_width(hand: &TileSet, player: &Player, unseen: &TileSet) -> u32 {
    let visible = player.visible_to_self();
    shanten::acceptance(hand, player.melds.len(), &visible)
        .into_iter()
        .map(|(tile, _)| unseen.count(tile) as u32)
        .sum()
}

/// How safe a tile is against everybody who has declared riichi against
/// `seat`, by the worst of them ([`safety_of`]).
pub(crate) fn safety(hand: &Hand, seat: Wind, tile: Tile) -> u8 {
    threats(hand, seat)
        .into_iter()
        .map(|threat| safety_of(hand, threat, tile))
        .min()
        .unwrap_or(100)
}

/// A rough safety score against one player who has declared riichi.
///
/// Anything the engine calls safe against them cannot deal in at all: their
/// own discards, and everything that passed after they declared (EMA section
/// 3.3.9). The rest is ranked by the shapes it can complete, which is why
/// honours and terminals are safer than the middle of a suit, and why a tile
/// whose suji partner has been discarded is safer than one that has not.
fn safety_of(hand: &Hand, threat: Wind, tile: Tile) -> u8 {
    if hand.safe_against(threat).count(tile) > 0 {
        return 100;
    }
    let player = &hand.players[threat.index()];
    if tile.is_honour() {
        // Honours cannot sit in a sequence, so only a pair or triplet wait
        // catches them, and every copy already gone makes that less likely.
        let seen = hand
            .players
            .iter()
            .flat_map(|other| other.discards.iter())
            .filter(|discard| discard.tile == tile)
            .count();
        return 60 + 10 * seen.min(3) as u8;
    }
    // Suji: if the tile three away has been discarded by the waiting player,
    // a two-sided wait on this one is ruled out.
    let rank = tile.rank();
    let suji = [
        rank.checked_sub(3),
        Some(rank + 3).filter(|value| *value <= 9),
    ]
    .into_iter()
    .flatten()
    .filter(|value| (1..=9).contains(value))
    .any(|value| {
        let other = Tile::numbered(tile.suit(), value);
        player.discards.iter().any(|discard| discard.tile == other)
    });
    let base = match rank {
        1 | 9 => 40,
        2 | 8 => 30,
        3 | 7 => 20,
        _ => 10,
    };
    if suji {
        base + 20
    } else {
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Phase;
    use crate::table::Table;

    /// Plays a whole game with four bots, which exercises the engine as much
    /// as it does the bot.
    fn play_a_game(seed: u64) -> Table {
        play_a_game_of(Style::yardstick(), seed, |_| ())
    }

    /// The same with four players of one style, each hand shown as it ends.
    fn play_a_game_of(style: Style, seed: u64, mut ended: impl FnMut(&Hand)) -> Table {
        let mut table = Table::new();
        let mut rng = Rng::from_seed(seed);
        let mut bots: Vec<Bot> = (0..4)
            .map(|index| Bot::with_style(seed + index, style))
            .collect();
        let mut guard = 0;
        while !table.finished {
            guard += 1;
            assert!(guard < 200, "a game of two rounds should not run this long");
            let mut hand = table.deal(&mut rng);
            let mut turns = 0;
            while !matches!(hand.phase, Phase::Over) {
                turns += 1;
                assert!(turns < 600, "a hand should end well before this");
                match hand.phase {
                    Phase::Draw => {
                        let _ = hand.draw();
                    }
                    Phase::Act => {
                        let seat = hand.turn;
                        let action = bots[table.player_at(seat)].act(&hand);
                        hand.act(action).expect("the bot chose a legal action");
                    }
                    Phase::CallWindow => {
                        let offered = hand.legal_calls();
                        let answers: Vec<(Wind, Call)> = offered
                            .iter()
                            .map(|(seat, calls)| {
                                let player = table.player_at(*seat);
                                (*seat, bots[player].call(&hand, *seat, calls))
                            })
                            .collect();
                        hand.resolve_calls(&answers)
                            .expect("the bots chose legal calls");
                    }
                    Phase::Over => break,
                }
            }
            table.finish(&hand);
            ended(&hand);
        }
        table
    }

    /// Every move of the games `seeds` with four players of one style, as one
    /// number (FNV-1a over the log).
    fn moves_of(style: Style, seeds: std::ops::Range<u64>) -> u64 {
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        for seed in seeds {
            play_a_game_of(style, seed, |hand| {
                for byte in hand
                    .log
                    .iter()
                    .flat_map(|event| event.to_json([0, 1, 2, 3]).into_bytes())
                {
                    digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                }
            });
        }
        digest
    }

    #[test]
    fn four_bots_play_a_whole_game() {
        let table = play_a_game(20260902);
        let total: i32 = table.scores.iter().sum::<i32>() + (table.riichi_sticks * 1000) as i32;
        assert_eq!(total, 120_000, "the table's points are conserved");
        assert!(table.hands_played >= 8);
        assert_eq!(table.final_scores().iter().sum::<i32>(), 0);
    }

    /// Every measurement of a trained network stands against this player, and
    /// a match saved until 24 December 2026 is played on by it, its moves made
    /// again from the seed: whole games of it end as they did then.
    #[test]
    fn the_yardstick_plays_as_it_always_has() {
        let ended: Vec<(usize, [i32; 4])> = (1..=4)
            .map(play_a_game)
            .map(|table| (table.hands_played, table.scores))
            .collect();
        assert_eq!(
            ended,
            vec![
                (12, [11900, 37700, 22200, 48200]),
                (14, [20100, 31800, 52300, 15800]),
                (9, [41300, 25300, 27900, 25500]),
                (10, [19800, 26500, 34400, 39300])
            ]
        );
    }

    /// A match in progress is saved without the moves of its built-in players:
    /// they are made again from the seed as it is opened. So where one of them
    /// comes to do a single thing otherwise, the matches it sits in are
    /// refused, unless the save format is raised and the player of the format
    /// before is kept beside it, as Club's was on 24 December 2026
    /// (`MatchSession.dealt` in web/src/lib/session.js). Do both before
    /// writing other numbers here.
    #[test]
    fn the_players_of_saved_matches_play_as_they_did() {
        let moves = [
            ("Beginner", moves_of(Style::beginner(), 1..5)),
            ("Club", moves_of(Style::club(), 1..9)),
        ];
        assert_eq!(
            moves,
            [
                ("Beginner", 14034772497433447338),
                ("Club", 9881118877707700170)
            ]
        );
    }

    #[test]
    fn games_are_reproducible_from_their_seed() {
        let first = play_a_game(7);
        let second = play_a_game(7);
        assert_eq!(first.scores, second.scores);
        let other = play_a_game(8);
        assert!(
            first.scores != other.scores || first.hands_played != other.hands_played,
            "different seeds should give different games"
        );
    }

    /// EMA 2025 section 3.3.9: a tile the waiting player has already
    /// discarded cannot deal in, so the bot must rank it as safe.
    #[test]
    fn discarded_tiles_are_safe_against_that_player() {
        let mut rng = Rng::from_seed(1);
        let mut hand = Hand::deal(&mut rng, Wind::East, 1, 0, 0, [25000; 4]);
        let tile: Tile = "5p".parse().unwrap();
        hand.players[1].riichi = crate::score::Riichi::Declared;
        hand.players[1].discards.push(crate::game::Discard {
            tile,
            order: 0,
            drawn: true,
            riichi: true,
            claimed: false,
        });
        assert_eq!(safety_of(&hand, Wind::South, tile), 100);
        let unknown: Tile = "4p".parse().unwrap();
        assert!(safety_of(&hand, Wind::South, unknown) < 100);
        // Honours are safer than the middle of a suit.
        assert!(
            safety_of(&hand, Wind::South, "1z".parse().unwrap())
                > safety_of(&hand, Wind::South, unknown)
        );
    }

    /// A claimed discard stays in its pond, turned sideways, and is counted
    /// with the set that took it. Counting it in the pond as well made the
    /// wait on it look thinner than it is: here two 3p were claimed, so two
    /// are still out, against one 5p, and the wider wait is kept.
    #[test]
    fn a_claimed_tile_is_counted_once() {
        let tile = |text: &str| -> Tile { text.parse().unwrap() };
        let discard = |text: &str, order: u32, claimed: bool| crate::game::Discard {
            tile: tile(text),
            order,
            drawn: false,
            riichi: false,
            claimed,
        };
        // A deal whose indicator is not a circle, so neither wait is dora
        // or pointed at, and only the counting separates the two.
        let mut hand = (0..)
            .map(|seed| Hand::deal(&mut Rng::from_seed(seed), Wind::East, 1, 0, 0, [25000; 4]))
            .find(|hand| hand.wall.dora_indicators()[0].suit() != crate::tile::Suit::Circles)
            .expect("some deal turns another suit");
        for player in hand.players.iter_mut() {
            player.discards.clear();
            player.melds.clear();
        }
        // Throwing 6p waits on 3p, throwing 2p waits on 5p.
        hand.players[0].hand = "123m789m234s55z246p".parse().unwrap();
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = Some(tile("6p"));
        // South took East's 3p for 1-2-3p, West took South's for 2-3-4p,
        // and three 5p lie in the ponds.
        hand.players[0].discards.push(discard("3p", 0, true));
        hand.players[1].melds = vec![crate::hand::Meld::chii(
            tile("1p"),
            crate::hand::ClaimedFrom::Left,
        )];
        hand.players[1].discards.push(discard("3p", 1, true));
        hand.players[2].melds = vec![crate::hand::Meld::chii(
            tile("2p"),
            crate::hand::ClaimedFrom::Left,
        )];
        hand.players[2].discards.push(discard("5p", 2, false));
        hand.players[3].discards.push(discard("5p", 3, false));
        hand.players[3].discards.push(discard("5p", 4, false));
        let unseen = hand.unseen_by(Wind::East);
        assert_eq!(unseen.count(tile("3p")), 2, "two 3p are in the sets");
        assert_eq!(unseen.count(tile("5p")), 1, "three 5p are in the ponds");

        match Bot::new(5).act(&hand) {
            Action::Discard(thrown) | Action::Riichi(thrown) => {
                assert_eq!(thrown, tile("6p"), "the two-tile wait on 3p is kept")
            }
            other => panic!("expected a discard, got {other:?}"),
        }
    }

    #[test]
    fn the_bot_folds_against_a_riichi_when_far_from_a_win() {
        let mut rng = Rng::from_seed(2);
        let mut hand = Hand::deal(&mut rng, Wind::East, 1, 0, 0, [25000; 4]);
        let safe: Tile = "1z".parse().unwrap();
        hand.players[1].riichi = crate::score::Riichi::Declared;
        hand.players[1].discards.push(crate::game::Discard {
            tile: safe,
            order: 0,
            drawn: true,
            riichi: true,
            claimed: false,
        });
        // A hand with nothing going on, holding one tile the riichi player
        // has already discarded.
        hand.players[0].hand = "19m19p19s1234567z".parse().unwrap();
        hand.players[0].hand.remove("7z".parse().unwrap());
        hand.players[0].hand.add(safe);
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = Some(safe);
        let mut bot = Bot::new(3);
        match bot.act(&hand) {
            Action::Discard(tile) => assert_eq!(tile, safe, "the known-safe tile should go"),
            other => panic!("expected a discard, got {other:?}"),
        }
    }
}
