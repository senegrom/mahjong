//! Looking back at a hand and saying where it went wrong.
//!
//! A player learns from the moves they would not have made, so a review has
//! to do more than mark a move right or wrong. Each note here carries the
//! numbers behind the judgement: how far the hand was from complete, how
//! many tiles would have improved it, and whether the tile was one a player
//! who had declared riichi could win on. The player can then disagree with
//! the advice and see exactly what they are trading away.
//!
//! The adviser is the heuristic bot, which is always available and instant.
//! The app can also ask a trained network the same question, on Mortal's
//! planes, through riichi-wasm's `review_observation_mortal` and the page's
//! `review-policy.js`, and the two answers together are more informative
//! than either alone, because they disagree in interesting places.

use crate::bot::{self, Bot};
use crate::game::{Action, Hand};
use crate::shanten;
use crate::tile::Tile;
use crate::Wind;

/// How exposed a discard was.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Danger {
    /// Nobody had declared riichi, so nothing was being read.
    Quiet,
    /// The tile could not deal in: it was already through, or the player
    /// waiting for it is furiten on it.
    Safe,
    /// The tile might have dealt in.
    Live,
}

/// Why the adviser would have played something else.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    /// The move played is the one advised.
    Agreed,
    /// The adviser would have taken a win that was passed up.
    Win,
    /// Both throw the same tile, or one as good, and only the adviser
    /// declares riichi on it.
    Riichi,
    /// Both throw the same tile, or one as good, and only the player declared
    /// riichi on it.
    NoRiichi,
    /// Nothing counted here tells the two tiles apart, and between such the
    /// adviser draws lots.
    Even,
    /// The advised tile leaves the hand closer to complete.
    Shape,
    /// The hand is open and lacks a yaku, and that is what tells the two tiles
    /// apart for the adviser: the wait one of them leaves cannot win, or a
    /// yaku is further off after it, whatever the numbers say.
    Yaku,
    /// Both leave the same distance, but more tiles improve the hand after
    /// the advised one.
    Acceptance,
    /// Both use the same tile, and only the adviser declares a quad with it.
    Quad,
    /// Both use the same tile, and only the player declared a quad with it.
    NoQuad,
    /// The advised tile was safe against the riichi, the one played was not.
    Defence,
    /// Neither tile was safe against the riichi, and the advised one is the
    /// less likely of the two to deal in.
    Safer,
    /// The tile played was dora, so throwing it gave up a han the advised
    /// tile would have kept.
    Value,
    /// The advice differs for a reason these numbers do not capture, which
    /// is usually the value of the hand rather than its speed.
    Judgement,
}

impl Reason {
    /// A short line a person can read.
    pub fn line(self) -> &'static str {
        match self {
            Reason::Agreed => "the move the adviser would have made",
            Reason::Win => "the adviser would take the available win",
            Reason::Riichi => "the adviser would declare riichi",
            Reason::NoRiichi => "the adviser would not declare riichi",
            Reason::Even => "as good as the adviser's move",
            Reason::Shape => "the advised tile leaves the hand closer to complete",
            Reason::Yaku => "an open hand needs a yaku, which the advised tile goes for",
            Reason::Acceptance => "the advised tile leaves more tiles that improve the hand",
            Reason::Quad => "the adviser would declare the quad",
            Reason::NoQuad => "the adviser would not declare the quad",
            Reason::Defence => {
                "the advised tile was safe against the riichi, the one played was not"
            }
            Reason::Safer => "the advised tile is safer against the riichi",
            Reason::Value => "the tile played was dora, which is a han thrown away",
            Reason::Judgement => "a trade of speed against value or safety",
        }
    }

    /// Whether the note's numbers set two hands side by side. A win ends the
    /// hand, and the same tile leaves the same one, riichi or not, and a quad
    /// or not where this is the reason given.
    pub fn compares(self) -> bool {
        !matches!(
            self,
            Reason::Win | Reason::Riichi | Reason::NoRiichi | Reason::Quad | Reason::NoQuad
        )
    }
}

/// What one decision looked like afterwards.
#[derive(Clone, Debug)]
pub struct Note {
    /// Whose decision it was.
    pub seat: Wind,
    /// Which discard of the hand this was, counting from zero.
    pub turn: u32,
    /// What was actually done.
    pub played: Action,
    /// What the adviser would have done.
    pub advised: Action,
    /// Distance to a complete hand after the move played, where zero is
    /// waiting and minus one is complete.
    pub shanten_played: i32,
    /// The same after the advised move.
    pub shanten_advised: i32,
    /// How many tiles, of those not yet seen, would improve the hand after
    /// the move played.
    pub acceptance_played: u32,
    /// The same after the advised move.
    pub acceptance_advised: u32,
    /// How exposed the tile played was.
    pub danger_played: Danger,
    /// How exposed the advised tile was.
    pub danger_advised: Danger,
    /// How many han the tile played was worth as dora, which is usually
    /// none and can be more than one when several indicators point at it.
    pub dora_played: u8,
    /// The same for the advised tile.
    pub dora_advised: u8,
    /// Why the two differ.
    pub reason: Reason,
}

impl Note {
    /// Whether the move played is the advised one, or a tile as good.
    pub fn agreed(&self) -> bool {
        matches!(self.reason, Reason::Agreed | Reason::Even)
    }

    /// How much acceptance the move gave up, which is zero when it gave up
    /// none. A hand that is further from complete has given up everything. A
    /// move as good as the advised one gave up nothing: folding, the adviser
    /// does not count what improves the hand.
    pub fn cost(&self) -> u32 {
        if self.agreed() {
            return 0;
        }
        if self.shanten_played > self.shanten_advised {
            return self.acceptance_advised;
        }
        self.acceptance_advised
            .saturating_sub(self.acceptance_played)
    }
}

/// The tile an action discards, if it discards one.
fn discarded(action: Action) -> Option<Tile> {
    match action {
        Action::Discard(tile) | Action::Riichi(tile) => Some(tile),
        Action::Tsumo | Action::ConcealedKan(_) | Action::ExtendedKan(_) => None,
    }
}

/// How many times over a tile is dora, which is none for most tiles and
/// more than one when several indicators point at the same kind.
fn dora_worth(hand: &Hand, tile: Tile) -> u8 {
    hand.wall
        .dora_indicators()
        .into_iter()
        .filter(|indicator| indicator.dora() == tile)
        .count() as u8
}

/// How exposed a tile is against everyone who has declared riichi.
fn danger_of(hand: &Hand, seat: Wind, tile: Tile) -> Danger {
    let declared = bot::threats(hand, seat);
    if declared.is_empty() {
        return Danger::Quiet;
    }
    if declared
        .iter()
        .all(|other| hand.safe_against(*other).count(tile) > 0)
    {
        Danger::Safe
    } else {
        Danger::Live
    }
}

/// The hand left after a move, and how it stands.
fn after(hand: &Hand, seat: Wind, action: Action) -> (i32, u32) {
    let player = &hand.players[seat.index()];
    let mut left = player.hand;
    // A quad's tiles stay the player's own, a tile thrown does not.
    let mut own = player.visible_to_self();
    let mut called = player.melds.len();
    match action {
        Action::Discard(tile) | Action::Riichi(tile) => {
            left.remove(tile);
            own.remove(tile);
        }
        Action::ConcealedKan(tile) => {
            for _ in 0..4 {
                left.remove(tile);
            }
            called += 1;
        }
        Action::ExtendedKan(tile) => {
            left.remove(tile);
        }
        // A win ends the hand, so there is nothing left to judge.
        Action::Tsumo => return (shanten::COMPLETE, 0),
    }
    // What is left of each tile is what could still come, counted as the
    // heuristic player and the observation count it.
    let seen = hand.seen_by(seat);
    let (distance, closer) = shanten::outlook(&left, called, &own, &seen);
    let acceptance: u32 = closer
        .into_iter()
        .map(|tile| (crate::tile::COPIES as i32 - seen.count(tile) as i32).max(0) as u32)
        .sum();
    (distance, acceptance)
}

/// Why the adviser would have played something else, where the two moves say
/// so and no number does. `alike` is whether the adviser would as soon throw
/// the one tile as the other, and `level` whether the two moves leave the same
/// distance and as many tiles that improve the hand.
fn by_the_moves(played: Action, advised: Action, alike: bool, level: bool) -> Option<Reason> {
    use Action::{ConcealedKan, Discard, ExtendedKan};
    match (played, advised) {
        (Discard(ours), ConcealedKan(theirs) | ExtendedKan(theirs)) if level && ours == theirs => {
            Some(Reason::Quad)
        }
        (ConcealedKan(ours) | ExtendedKan(ours), Discard(theirs)) if level && ours == theirs => {
            Some(Reason::NoQuad)
        }
        (_, Action::Tsumo) => Some(Reason::Win),
        (Action::Discard(ours), Action::Riichi(theirs)) if alike || ours == theirs => {
            Some(Reason::Riichi)
        }
        (Action::Riichi(ours), Action::Discard(theirs)) if alike || ours == theirs => {
            Some(Reason::NoRiichi)
        }
        (Action::Discard(_), Action::Discard(_)) | (Action::Riichi(_), Action::Riichi(_))
            if alike =>
        {
            Some(Reason::Even)
        }
        _ => None,
    }
}

/// Judges one decision. `hand` is the position as it stood before the move,
/// and `played` is what was done from it.
pub fn judge(hand: &Hand, played: Action, adviser: &mut Bot) -> Note {
    let seat = hand.turn;
    let advised = adviser.act(hand);
    let (shanten_played, acceptance_played) = after(hand, seat, played);
    let (shanten_advised, acceptance_advised) = after(hand, seat, advised);
    let danger_played = discarded(played)
        .map(|tile| danger_of(hand, seat, tile))
        .unwrap_or(Danger::Quiet);
    let danger_advised = discarded(advised)
        .map(|tile| danger_of(hand, seat, tile))
        .unwrap_or(Danger::Quiet);
    let dora_played = discarded(played).map_or(0, |tile| dora_worth(hand, tile));
    let dora_advised = discarded(advised).map_or(0, |tile| dora_worth(hand, tile));

    let tiles = discarded(played).zip(discarded(advised));
    let alike = tiles.is_some_and(|(ours, theirs)| adviser.holds_alike(hand, ours, theirs));
    let level = (shanten_played, acceptance_played) == (shanten_advised, acceptance_advised);
    let for_a_yaku =
        tiles.is_some_and(|(ours, theirs)| adviser.throws_for_a_yaku(hand, theirs, ours));
    let safer = tiles.is_some_and(|(ours, theirs)| {
        bot::safety(hand, seat, theirs) > bot::safety(hand, seat, ours)
    });
    let reason = if played == advised {
        Reason::Agreed
    } else if let Some(reason) = by_the_moves(played, advised, alike, level) {
        reason
    } else if shanten_advised < shanten_played {
        Reason::Shape
    } else if for_a_yaku {
        Reason::Yaku
    } else if danger_played == Danger::Live && danger_advised == Danger::Safe {
        Reason::Defence
    } else if shanten_advised == shanten_played && acceptance_advised > acceptance_played {
        Reason::Acceptance
    } else if dora_played > dora_advised {
        // Neither closer nor wider, and the tile thrown was worth a han.
        Reason::Value
    } else if safer {
        Reason::Safer
    } else {
        Reason::Judgement
    };

    Note {
        seat,
        turn: hand.discards_made,
        played,
        advised,
        shanten_played,
        shanten_advised,
        acceptance_played,
        acceptance_advised,
        danger_played,
        danger_advised,
        dora_played,
        dora_advised,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::Style;
    use crate::game::Phase;
    use crate::hand::{ClaimedFrom, Meld, TileSet};
    use crate::rng::Rng;
    use crate::table::Table;

    /// A note about a move the adviser itself made must agree with it, and
    /// must say so for the right reason.
    #[test]
    fn the_adviser_agrees_with_itself() {
        let table = Table::new();
        let mut rng = Rng::from_seed(5);
        let mut bots: Vec<Bot> = (0..4).map(Bot::new).collect();
        let mut hand = table.deal(&mut rng);
        let mut judged = 0;

        while !matches!(hand.phase, Phase::Over) && judged < 30 {
            match hand.phase {
                Phase::Draw => {
                    let _ = hand.draw();
                }
                Phase::Act => {
                    let seat = hand.turn;
                    let played = bots[table.player_at(seat)].act(&hand);
                    // The same bot, at the same point, asked again.
                    let mut adviser = Bot::new(table.player_at(seat) as u64);
                    let note = judge(&hand, played, &mut adviser);
                    if note.agreed() {
                        assert_eq!(note.cost(), 0, "agreeing costs nothing");
                        judged += 1;
                    }
                    hand.act(played).expect("the bot chose a legal action");
                }
                Phase::CallWindow => {
                    let answers: Vec<(Wind, crate::game::Call)> = hand
                        .legal_calls()
                        .iter()
                        .map(|(seat, calls)| {
                            (
                                *seat,
                                bots[table.player_at(*seat)].call(&hand, *seat, calls),
                            )
                        })
                        .collect();
                    hand.resolve_calls(&answers)
                        .expect("the calls were offered");
                }
                Phase::Over => break,
            }
        }
        assert!(judged > 10, "only {judged} moves were judged");
    }

    /// Throwing away a tile the hand needs is marked as costing shape, and
    /// the numbers back the label up.
    #[test]
    fn a_bad_discard_is_named_as_one() {
        let mut hand = crate::game::Hand::deal(
            &mut Rng::from_seed(20260903),
            Wind::East,
            1,
            0,
            0,
            [30000; 4],
        );
        // Give East a hand one tile from waiting, then throw the wrong tile.
        let player = &mut hand.players[0];
        player.hand = TileSet::new();
        for tile in [
            "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "1p", "2p", "3p", "9s",
        ] {
            player.hand.add(tile.parse().unwrap());
        }
        hand.drawn = Some("9s".parse().unwrap());
        hand.phase = Phase::Act;
        hand.turn = Wind::East;

        let mut adviser = Bot::new(1);
        // Both discards reach tenpai, so this is not about distance. Letting
        // the lone nine go waits on 1p and 4p, six tiles; breaking the pair
        // waits on the last three nines. The adviser takes the wider wait,
        // and declares riichi on it.
        let note = judge(&hand, Action::Discard("1p".parse().unwrap()), &mut adviser);
        assert_eq!(discarded(note.advised), Some("9s".parse().unwrap()));
        assert!(
            matches!(note.advised, Action::Riichi(_)),
            "{:?}",
            note.advised
        );
        assert!(!note.agreed());
        assert_eq!(
            note.shanten_played, note.shanten_advised,
            "both are waiting"
        );
        assert_eq!(note.acceptance_played, 3, "three nines are left");
        assert_eq!(note.acceptance_advised, 6, "two 1p and four 4p");
        assert_eq!(note.cost(), 3, "the narrower wait gave up three tiles");
        assert_eq!(note.reason, Reason::Acceptance);
    }

    /// East to act on `hand`, which holds `drawn`, the tile just drawn.
    fn east_to_act(hand: &str, drawn: &str) -> Hand {
        let mut dealt = Hand::deal(
            &mut Rng::from_seed(20260903),
            Wind::East,
            1,
            0,
            0,
            [30000; 4],
        );
        dealt.players[0].hand = hand.parse().unwrap();
        dealt.drawn = Some(drawn.parse().unwrap());
        dealt.phase = Phase::Act;
        dealt.turn = Wind::East;
        dealt
    }

    /// Throwing the 9 bamboo leaves only a fifth 1 characters to complete the
    /// hand, which waits for nothing (EMA section 3.3.8): the note says it is
    /// one tile from waiting, and what would bring it there. Letting a 1
    /// characters go waits on the 9 bamboo.
    #[test]
    fn a_hand_left_waiting_for_nothing_is_not_called_waiting() {
        let hand = east_to_act("1111m234567p345s9s", "9s");
        let [one, nine]: [Tile; 2] = ["1m", "9s"].map(|tile| tile.parse().unwrap());
        let note = judge(&hand, Action::Discard(nine), &mut Bot::new(1));
        assert_eq!(discarded(note.advised), Some(one));
        assert_eq!((note.shanten_played, note.shanten_advised), (1, 0));
        // Every tile out of sight, for all four 1 characters are held.
        assert_eq!(
            note.acceptance_played,
            hand.unseen_by(Wind::East).len() as u32
        );
        let left = 3 - hand
            .wall
            .dora_indicators()
            .iter()
            .filter(|tile| **tile == nine)
            .count();
        assert_eq!(note.acceptance_advised, left as u32);
        assert_eq!(note.reason, Reason::Shape);
        // The quad of them is the player's own too: the hand then waits.
        let quad = after(&hand, Wind::East, Action::ConcealedKan(one));
        assert_eq!(quad, (0, left as u32));
    }

    /// A self-draw passed up is named as the win it was, whatever was done
    /// instead, and not as a tile that left the hand further from complete.
    #[test]
    fn a_self_draw_passed_up_is_named_as_a_win() {
        let hand = east_to_act("123456789m11p234p", "4p");
        for thrown in ["4p", "1p", "9m"] {
            let played = Action::Discard(thrown.parse().unwrap());
            let note = judge(&hand, played, &mut Bot::new(1));
            assert_eq!(note.advised, Action::Tsumo, "{thrown}");
            assert_eq!(note.reason, Reason::Win, "{thrown}");
            assert!(!note.reason.compares(), "a win leaves no hand to compare");
        }
        let taken = judge(&hand, Action::Tsumo, &mut Bot::new(1));
        assert_eq!(taken.reason, Reason::Agreed);
    }

    /// The same tile with a riichi and without leaves the same hand, so the
    /// note names the riichi, and which way, rather than weigh the tile
    /// against itself. Another tile is judged by the numbers as before.
    #[test]
    fn the_same_tile_is_told_apart_by_the_riichi_alone() {
        let hand = east_to_act("123456789m11p23p9s", "9s");
        let [nine, one]: [Tile; 2] = ["9s", "1p"].map(|tile| tile.parse().unwrap());
        let note = judge(&hand, Action::Discard(nine), &mut Bot::new(1));
        assert_eq!(note.advised, Action::Riichi(nine));
        assert_eq!(note.reason, Reason::Riichi);
        assert!(!note.reason.compares());
        assert_eq!(
            (note.shanten_played, note.acceptance_played),
            (note.shanten_advised, note.acceptance_advised)
        );
        // This adviser declares whenever it may, so the other way round is
        // read from the two moves alone.
        assert_eq!(
            by_the_moves(Action::Riichi(nine), Action::Discard(nine), true, false),
            Some(Reason::NoRiichi)
        );
        for (played, advised) in [
            (Action::Discard(one), Action::Riichi(nine)),
            (Action::Riichi(one), Action::Riichi(nine)),
            (Action::ConcealedKan(nine), Action::Discard(nine)),
            (Action::ExtendedKan(nine), Action::ConcealedKan(one)),
        ] {
            assert_eq!(by_the_moves(played, advised, false, false), None);
        }
        // A tile as good stands for the same one, and a quad throws none.
        assert_eq!(
            by_the_moves(Action::Discard(one), Action::Riichi(nine), true, false),
            Some(Reason::Riichi)
        );
        assert_eq!(
            by_the_moves(
                Action::ConcealedKan(nine),
                Action::Discard(one),
                true,
                false
            ),
            None
        );
    }

    /// Between tiles that nothing here tells apart the adviser draws lots, so
    /// that another of them is as good as the one it drew, and counts as
    /// agreed. It read "a trade of speed against value or safety".
    #[test]
    fn a_tile_as_good_as_the_advised_one_is_no_mistake() {
        let hand = east_to_act("123456m789s11p234z", "4z");
        let winds: Vec<Tile> = ["2z", "3z", "4z"]
            .map(|tile| tile.parse().unwrap())
            .into_iter()
            .filter(|tile| dora_worth(&hand, *tile) == 0)
            .collect();
        assert!(winds.len() > 1, "the indicator leaves two of them alike");
        let mut even = 0;
        for tile in &winds {
            let note = judge(&hand, Action::Discard(*tile), &mut Bot::new(1));
            assert!(note.agreed(), "{tile}, and {:?} is advised", note.advised);
            even += usize::from(note.reason == Reason::Even);
        }
        assert_eq!(even, winds.len() - 1);
        // A tile that leaves the hand worse is told apart as before.
        let worse = judge(
            &hand,
            Action::Discard("1m".parse().unwrap()),
            &mut Bot::new(1),
        );
        assert_eq!(worse.reason, Reason::Shape);
        assert!(!worse.agreed());
    }

    fn tile(name: &str) -> Tile {
        name.parse().unwrap()
    }

    /// East to act on `hand`, which holds `drawn`, beside the sets it called,
    /// at a table whose dora is the south wind, which no hand here holds.
    fn east_beside(called: &[Meld], hand: &str, drawn: &str) -> Hand {
        let mut dealt = (0..)
            .map(|seed| Hand::deal(&mut Rng::from_seed(seed), Wind::East, 1, 0, 0, [30000; 4]))
            .find(|hand| hand.wall.dora_indicators() == [tile("1z")])
            .expect("some deal turns an east wind");
        dealt.players[0].hand = hand.parse().unwrap();
        dealt.players[0].melds = called.to_vec();
        dealt.drawn = Some(tile(drawn));
        dealt.phase = Phase::Act;
        dealt.turn = Wind::East;
        dealt
    }

    /// South in riichi, having thrown these tiles and no others.
    fn south_in_riichi(hand: &mut Hand, thrown: &[&str]) {
        let south = &mut hand.players[Wind::South.index()];
        south.riichi = crate::score::Riichi::Declared;
        south.riichi_order = Some(thrown.len() as u32 - 1);
        south.discards = thrown
            .iter()
            .enumerate()
            .map(|(order, name)| crate::game::Discard {
                tile: tile(name),
                order: order as u32,
                drawn: false,
                riichi: order + 1 == thrown.len(),
                claimed: false,
            })
            .collect();
    }

    /// Club's note on throwing `thrown`, as the page asks for it.
    fn noted(hand: &Hand, thrown: &str) -> Note {
        noted_by(1, hand, thrown)
    }

    /// The same by a Club that draws other lots.
    fn noted_by(lots: u64, hand: &Hand, thrown: &str) -> Note {
        let mut club = Bot::with_style(lots, Style::club());
        judge(hand, Action::Discard(tile(thrown)), &mut club)
    }

    /// Two tiles that may both deal in, and leave the hand alike: the one the
    /// riichi is less likely to wait for is advised, and the other is not
    /// called as good. A 1 is safer once a 4 of its suit has been thrown.
    #[test]
    fn of_two_live_tiles_the_safer_one_is_named_as_that() {
        let mut hand = east_beside(&[], "123456789m19p5s55z", "5s");
        south_in_riichi(&mut hand, &["4p"]);
        let note = noted(&hand, "9p");
        assert_eq!(note.advised, Action::Discard(tile("1p")), "{note:?}");
        assert_eq!(
            (note.danger_played, note.danger_advised),
            (Danger::Live, Danger::Live)
        );
        assert_eq!(
            (note.shanten_played, note.acceptance_played),
            (note.shanten_advised, note.acceptance_advised)
        );
        assert_eq!(note.reason, Reason::Safer);
        assert!(!note.agreed());
    }

    /// Folding, the adviser looks for safety and does not count what improves
    /// the hand, so of two safe tiles either is as good, however many tiles
    /// each leaves, and gives nothing up.
    #[test]
    fn while_folding_a_tile_as_safe_is_as_good() {
        let mut hand = east_beside(&[], "2356m459p229s4567z", "7z");
        south_in_riichi(&mut hand, &["9p", "4z"]);
        let mut left_fewer = 0;
        for lots in 0..8 {
            let notes = ["9p", "4z"].map(|thrown| noted_by(lots, &hand, thrown));
            for note in &notes {
                assert!(note.agreed(), "{note:?}");
                assert_eq!(note.cost(), 0, "{note:?}");
                left_fewer += usize::from(note.acceptance_played < note.acceptance_advised);
            }
            let even = notes.iter().filter(|note| note.reason == Reason::Even);
            assert_eq!(even.count(), 1);
        }
        assert!(left_fewer > 0, "a tile that leaves fewer is as good too");
    }

    /// The same tile thrown or declared a quad leaves the same hand, so the
    /// note names the quad, and which way, over no table.
    #[test]
    fn a_quad_that_changes_nothing_else_is_named_as_that() {
        let hand = east_beside(&[], "1678m2479p1111s56z", "1s");
        let note = noted(&hand, "1s");
        assert_eq!(note.advised, Action::ConcealedKan(tile("1s")), "{note:?}");
        assert_eq!(note.reason, Reason::Quad);
        assert!(!note.reason.compares());

        let hand = east_beside(
            &[Meld::pon(tile("5z"), ClaimedFrom::Left)],
            "234567m78p99s5z",
            "5z",
        );
        let mut club = Bot::with_style(1, Style::club());
        let note = judge(&hand, Action::ExtendedKan(tile("5z")), &mut club);
        assert_eq!(note.advised, Action::Discard(tile("5z")), "{note:?}");
        assert_eq!(note.reason, Reason::NoQuad);
        assert!(!note.reason.compares());
    }

    /// Where an open hand lacks a yaku and that is what decides, the note says
    /// so, since its numbers speak for the tile played or say nothing.
    #[test]
    fn a_tile_thrown_for_a_yaku_is_named_as_that() {
        let chii = |low| Meld::chii(tile(low), ClaimedFrom::Left);
        for (called, held, drawn, thrown, advised) in [
            // A wait on the 3 circles, no yaku, or All Simples.
            (
                Meld::pon(tile("5s"), ClaimedFrom::Left),
                "678m122p23488s",
                "8s",
                "2p",
                "1p",
            ),
            // Ready for the 8 characters, no yaku, or on to All Simples.
            (chii("5m"), "379m234456p88s", "9m", "3m", "9m"),
            // The dragons, its yaku, broken up for a wider wait.
            (chii("2m"), "34p456678s555z", "4p", "5z", "34p"),
            // Not yet ready, and the 1 in the way of All Simples.
            (chii("5s"), "1234m12255p24s", "4m", "4m", "1m"),
        ] {
            let hand = east_beside(&[called], held, drawn);
            let note = noted(&hand, thrown);
            let advised: TileSet = advised.parse().unwrap();
            let own = discarded(note.advised).expect("a tile is advised");
            assert!(advised.count(own) > 0, "{note:?}");
            assert!(note.shanten_played <= note.shanten_advised, "{note:?}");
            assert_eq!(note.reason, Reason::Yaku, "{note:?}");
            assert!(note.reason.compares());
        }
        // With its yaku on the table the numbers say it, as they do for the
        // yardstick, which does not ask for one.
        let hand = east_beside(
            &[Meld::pon(tile("5z"), ClaimedFrom::Left)],
            "234567m788p99s",
            "8p",
        );
        assert_eq!(noted(&hand, "7p").reason, Reason::Acceptance);
        let hand = east_beside(&[chii("5m")], "379m234456p88s", "9m");
        let note = judge(&hand, Action::Discard(tile("9m")), &mut Bot::new(1));
        assert_eq!(note.reason, Reason::Shape);
    }

    /// With somebody waiting on a declared riichi, a tile that is already
    /// through cannot deal in and a fresh one can. Throwing the fresh one
    /// when the safe one was there is named as a defence note.
    #[test]
    fn throwing_into_a_riichi_is_named_as_the_reason() {
        // A deal whose indicator is a suited tile, so neither honour below
        // is dora or pointed at, and only the riichi separates the two.
        let mut hand = (0..)
            .map(|seed| {
                crate::game::Hand::deal(&mut Rng::from_seed(seed), Wind::East, 1, 0, 0, [30000; 4])
            })
            .find(|hand| !hand.wall.dora_indicators()[0].is_honour())
            .expect("some deal turns a suited tile");

        // South declares, and their own discards are safe against them.
        let through: Tile = "4z".parse().unwrap();
        let fresh: Tile = "3z".parse().unwrap();
        {
            let south = &mut hand.players[Wind::South.index()];
            south.riichi = crate::score::Riichi::Declared;
            south.riichi_order = Some(0);
            south.discards.push(crate::game::Discard {
                tile: through,
                order: 0,
                drawn: false,
                riichi: true,
                claimed: false,
            });
        }

        // East holds two isolated honours, alike in shape: whichever stays
        // waits for its pair. South has thrown one North, so one fewer is
        // left to pair it with, and letting the North go is the wider
        // choice as well as the safe one. The adviser throws it.
        {
            let east = &mut hand.players[Wind::East.index()];
            east.hand = TileSet::new();
            for tile in [
                "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "1p", "1p", "2p",
            ] {
                east.hand.add(tile.parse().unwrap());
            }
            east.hand.add(through);
            east.hand.add(fresh);
        }
        hand.drawn = Some(fresh);
        hand.turn = Wind::East;
        hand.phase = Phase::Act;

        assert_eq!(
            danger_of(&hand, Wind::East, through),
            Danger::Safe,
            "a tile South has already thrown cannot deal into South"
        );
        assert_eq!(
            danger_of(&hand, Wind::East, fresh),
            Danger::Live,
            "a tile nobody has seen might"
        );

        // The safe tile was also the wider choice, by the copy South threw,
        // and the note names the danger ahead of the acceptance.
        let mut adviser = Bot::new(9);
        let note = judge(&hand, Action::Discard(fresh), &mut adviser);
        assert_eq!(discarded(note.advised), Some(through), "{note:?}");
        assert_eq!(note.reason, Reason::Defence, "{note:?}");
        assert_eq!(note.danger_played, Danger::Live);
        assert_eq!(note.danger_advised, Danger::Safe);
        assert_eq!(note.shanten_played, note.shanten_advised, "{note:?}");
        assert_eq!(
            note.acceptance_advised,
            note.acceptance_played + 1,
            "{note:?}"
        );

        // And with nobody waiting, neither tile is dangerous at all.
        hand.players[Wind::South.index()].riichi = crate::score::Riichi::None;
        assert_eq!(danger_of(&hand, Wind::East, fresh), Danger::Quiet);
    }

    /// Every reason has a line, and none of them is empty.
    #[test]
    fn every_reason_reads_as_a_sentence() {
        for reason in [
            Reason::Agreed,
            Reason::Win,
            Reason::Riichi,
            Reason::NoRiichi,
            Reason::Even,
            Reason::Shape,
            Reason::Yaku,
            Reason::Acceptance,
            Reason::Quad,
            Reason::NoQuad,
            Reason::Defence,
            Reason::Safer,
            Reason::Value,
            Reason::Judgement,
        ] {
            assert!(reason.line().len() > 10, "{reason:?} has no line");
        }
    }
}
