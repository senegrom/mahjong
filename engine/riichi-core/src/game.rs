//! The turn state machine of a single hand.
//!
//! Follows EMA 2025 chapter 3. A hand runs as draw, act, and a window in
//! which the other players may claim the discard, until somebody declares a
//! win or the wall runs out. Every action a player may take is offered by
//! [`Hand::legal_actions`] and [`Hand::legal_calls`], so nothing has to be
//! trusted: an action that was not offered is refused.
//!
//! Timing at a physical table is a referee matter (section 3.3.1). Software
//! cannot reproduce who spoke first, and does not need to: every player is
//! given the same window on a discard and the claims are resolved by the
//! rulebook's priority, which is the faithful reading of a table where all
//! calls are simultaneous.

use crate::hand::{ClaimedFrom, Meld, MeldKind, TileSet};
use crate::mjai;
use crate::rng::Rng;
use crate::score::{self, Riichi, Score, Situation, WinBy};
use crate::shanten;
use crate::tile::{Tile, COPIES};
use crate::wall::Wall;
use crate::Wind;

/// A tile in a player's discard row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Discard {
    /// The tile discarded.
    pub tile: Tile,
    /// Where this discard falls in the hand, counting every player's
    /// discards together. This is what makes "was it discarded after that
    /// riichi" answerable.
    pub order: u32,
    /// Whether it was the tile just drawn, discarded unchanged.
    pub drawn: bool,
    /// Whether it was turned sideways to declare riichi.
    pub riichi: bool,
    /// Whether another player claimed it. A claimed discard still counts as
    /// this player's discard for furiten (EMA section 3.3.9).
    pub claimed: bool,
}

/// One player's state within a hand.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Player {
    /// The seat wind.
    pub seat: Wind,
    /// Concealed tiles, the drawn tile included while it is the player's turn.
    pub hand: TileSet,
    /// Called sets, and any concealed quads.
    pub melds: Vec<Meld>,
    /// The discard row, in order.
    pub discards: Vec<Discard>,
    /// Riichi state.
    pub riichi: Riichi,
    /// Whether the one-shot chance is still alive.
    pub ippatsu: bool,
    /// Points.
    pub score: i32,
    /// Permanent furiten (EMA section 3.3.9): a wait sits among the
    /// player's own discards, or the player passed a winning tile after
    /// declaring riichi. A player who has not declared leaves it by
    /// changing their wait; after riichi it lasts to the end of the hand.
    pub furiten: bool,
    /// Furiten until the next draw or claim, after passing a winning tile.
    pub temporary_furiten: bool,
    /// Where the riichi declaration falls in the hand's order of discards.
    pub riichi_order: Option<u32>,
}

impl Player {
    fn new(seat: Wind, score: i32) -> Player {
        Player {
            seat,
            hand: TileSet::new(),
            melds: Vec::new(),
            discards: Vec::new(),
            riichi: Riichi::None,
            ippatsu: false,
            score,
            furiten: false,
            temporary_furiten: false,
            riichi_order: None,
        }
    }

    /// Whether the hand is concealed, i.e. no call but a concealed quad.
    pub fn is_concealed(&self) -> bool {
        self.melds.iter().all(|meld| !meld.kind.opens_hand())
    }

    /// Whether the player has declared riichi.
    pub fn has_riichi(&self) -> bool {
        !matches!(self.riichi, Riichi::None)
    }

    /// Every tile the player can see of their own: hand plus called sets.
    /// A hand holding all four copies of a kind cannot wait on a fifth
    /// (EMA section 3.3.8).
    pub fn visible_to_self(&self) -> TileSet {
        let mut set = self.hand;
        for meld in &self.melds {
            for tile in meld.tiles() {
                set.add(tile);
            }
        }
        set
    }

    /// The hand's waits, if it is waiting.
    pub fn waits(&self) -> TileSet {
        shanten::waits(&self.hand, self.melds.len(), &self.visible_to_self())
    }

    /// Whether the hand is waiting (EMA section 3.3.8).
    ///
    /// A hand whose only candidate is a fifth copy is noten, which is why
    /// this asks for the waits rather than the shanten number alone.
    pub fn is_tenpai(&self) -> bool {
        !self.waits().is_empty()
    }

    /// Whether a win by discard is barred (EMA section 3.3.9).
    pub fn is_furiten(&self) -> bool {
        self.furiten || self.temporary_furiten
    }

    /// Recomputes permanent furiten from the discard row.
    ///
    /// A player who has not declared riichi may change their wait to leave
    /// furiten, so the flag is recomputed. A player who has declared cannot
    /// change anything, and furiten they have incurred lasts to the end of
    /// the hand, so theirs is never cleared here (EMA section 3.3.9).
    pub fn refresh_furiten(&mut self) {
        let waits = self.waits();
        let from_discards = self
            .discards
            .iter()
            .any(|discard| waits.count(discard.tile) > 0);
        self.furiten = if self.has_riichi() {
            self.furiten || from_discards
        } else {
            from_discards
        };
    }

    /// Who answers for this player's Big Three Dragons and who for their
    /// Big Four Winds, if anyone (EMA section 3.3.7): whoever fed the set
    /// that made the third dragon triplet or quad, or the fourth wind one,
    /// when that set was claimed from their discard.
    ///
    /// The sets are read in the order they were declared, and every quad
    /// counts towards the three or four, a concealed one too, since a quad
    /// is declared by calling "kan" (section 3.3.4) and so is called before
    /// the last set is fed. But nobody feeds a concealed quad, so a hand
    /// whose last such set is its own concealed quad answers to nobody; a
    /// sequence holds no honour, so a later chii never names anyone; and a
    /// triplet extended to a quad keeps its place and its feeder, since the
    /// feed was the triplet.
    pub fn liability(&self) -> (Option<Wind>, Option<Wind>) {
        let mut dragons = 0;
        let mut winds = 0;
        let mut liable = (None, None);
        for meld in self.melds.iter().filter(|meld| meld.is_triplet_or_quad()) {
            let feeder = match meld.from {
                ClaimedFrom::Right => Some(self.seat.plus(1)),
                ClaimedFrom::Across => Some(self.seat.plus(2)),
                ClaimedFrom::Left => Some(self.seat.plus(3)),
                ClaimedFrom::SelfDrawn => None,
            };
            if meld.tile.is_dragon() {
                dragons += 1;
                if dragons == 3 {
                    liable.0 = feeder;
                }
            } else if meld.tile.is_wind() {
                winds += 1;
                if winds == 4 {
                    liable.1 = feeder;
                }
            }
        }
        liable
    }
}

/// What the player whose turn it is may do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    /// Discard a tile, ending the turn.
    Discard(Tile),
    /// Declare riichi and discard the tile sideways.
    Riichi(Tile),
    /// Declare a win on the drawn tile.
    Tsumo,
    /// Declare a quad from four concealed tiles.
    ConcealedKan(Tile),
    /// Add the fourth tile to a melded triplet.
    ExtendedKan(Tile),
}

/// What another player may do with a discard.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Call {
    /// Claim the discard for a win.
    Ron,
    /// Claim it for a triplet.
    Pon,
    /// Claim it for a quad.
    Kan,
    /// Claim it for a sequence, named by the sequence's lowest tile.
    Chii(Tile),
    /// Decline.
    Pass,
}

impl Call {
    /// Higher wins. A win beats any set call; a triplet or quad beats a
    /// sequence (EMA section 3.3.1).
    const fn priority(self) -> u8 {
        match self {
            Call::Ron => 3,
            Call::Pon | Call::Kan => 2,
            Call::Chii(_) => 1,
            Call::Pass => 0,
        }
    }
}

/// Where a hand is in its cycle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    /// The player to move must draw.
    Draw,
    /// The player to move has drawn and must act.
    Act,
    /// A discard is on the table and the others may claim it.
    CallWindow,
    /// The hand is over.
    Over,
}

/// Who paid one winner, and how much.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WinShares {
    /// The winner.
    pub winner: Wind,
    /// What each player paid them for the hand, by seat: counters included,
    /// riichi bets not.
    pub shares: [i32; 4],
    /// Who paid because they had fed the winner's Big Three Dragons or Big
    /// Four Winds, where that is not the discarder, who pays anyway (EMA
    /// section 3.3.7).
    pub liable: Option<Wind>,
}

/// The answers to a discard that take it: every win declared on it, or else
/// the one set call with the highest priority (EMA section 3.3.1). A pass
/// takes nothing, and a call another beat was never made.
pub fn standing_answers(answers: &[(Wind, Call)]) -> Vec<(Wind, Call)> {
    let wins: Vec<(Wind, Call)> = answers
        .iter()
        .copied()
        .filter(|(_, call)| matches!(call, Call::Ron))
        .collect();
    if !wins.is_empty() {
        return wins;
    }
    answers
        .iter()
        .copied()
        .filter(|(_, call)| !matches!(call, Call::Pass))
        .max_by_key(|(_, call)| call.priority())
        .into_iter()
        .collect()
}

/// How a hand ended.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// One or more players declared a win.
    Win {
        /// The winners, in turn order from the discarder, with their scores.
        winners: Vec<(Wind, Score)>,
        /// Who discarded the winning tile, if it was not self-drawn.
        discarder: Option<Wind>,
    },
    /// The wall ran out with no win (EMA section 3.4.2).
    ExhaustiveDraw {
        /// The seats that showed a waiting hand.
        tenpai: Vec<Wind>,
    },
}

/// Why an action was refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The action does not fit the phase the hand is in.
    WrongPhase,
    /// The action was not among those offered.
    NotLegal,
    /// The hand is over.
    Over,
}

/// A single hand in progress.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Hand {
    /// The wall and dead wall.
    pub wall: Wall,
    /// The four players, indexed by seat.
    pub players: [Player; 4],
    /// The round wind: East in the east round, South in the south round.
    pub round: Wind,
    /// Which hand of the round this is, counting from one. The log records
    /// it, and the observation shows it, since how many hands are left
    /// is most of what placement play turns on.
    pub kyoku: u8,
    /// Counters on the table (EMA section 3.4.4).
    pub counters: u32,
    /// Riichi bets carried on the table.
    pub riichi_sticks: u32,
    /// Bets placed during this hand, by seat, so they can go back to their
    /// owners when the rules say they should (EMA section 3.3.10).
    pub bets_this_hand: [u32; 4],
    /// Whose turn it is.
    pub turn: Wind,
    /// Where the hand is in its cycle.
    pub phase: Phase,
    /// The tile just drawn, while the turn player is acting.
    pub drawn: Option<Tile>,
    /// The discard awaiting claims, and who made it.
    pub pending_discard: Option<(Wind, Tile)>,
    /// Whether the first set of turns is still unbroken, which the blessings
    /// and double riichi depend on.
    pub first_turns_unbroken: bool,
    /// Whether the last tile drawn came from the dead wall after a quad.
    pub after_quad: bool,
    /// Whether the most recent quad may be robbed, and its tile.
    pub robbable_quad: Option<Tile>,
    /// Whether that quad was a concealed one, which may only be robbed to
    /// win with Thirteen Orphans (EMA section 3.3.13).
    pub robbing_concealed: bool,
    /// How many discards the hand has seen, which numbers each one.
    pub discards_made: u32,
    /// The tile just claimed for a set, which the claimer may not turn
    /// straight back out (EMA section 3.3.2).
    pub just_claimed: Option<Tile>,
    /// Points held when the hand was dealt, by seat, so a log can say what
    /// the hand moved.
    pub opening: [i32; 4],
    /// What happened, in the interchange format other riichi programs read.
    pub log: Vec<mjai::Event>,
    /// The outcome, once there is one.
    pub outcome: Option<Outcome>,
}

impl Hand {
    /// Deals a new hand. `scores` are the players' points, by seat, and
    /// `kyoku` is which hand of the round this is, counting from one.
    pub fn deal(
        rng: &mut Rng,
        round: Wind,
        kyoku: u8,
        counters: u32,
        riichi_sticks: u32,
        scores: [i32; 4],
    ) -> Hand {
        let mut wall = Wall::shuffled(rng);
        let mut players = [
            Player::new(Wind::East, scores[0]),
            Player::new(Wind::South, scores[1]),
            Player::new(Wind::West, scores[2]),
            Player::new(Wind::North, scores[3]),
        ];
        // Thirteen tiles each, and a fourteenth for the dealer, who then acts
        // without drawing (EMA section 2.8).
        for player in players.iter_mut() {
            for tile in wall.deal(13) {
                player.hand.add(tile);
            }
        }
        // The log wants the thirteen dealt tiles, before the dealer's
        // fourteenth, because that is where every other program starts.
        let dealt = [
            players[0].hand.tiles().collect::<Vec<Tile>>(),
            players[1].hand.tiles().collect::<Vec<Tile>>(),
            players[2].hand.tiles().collect::<Vec<Tile>>(),
            players[3].hand.tiles().collect::<Vec<Tile>>(),
        ];
        let extra = wall.draw().expect("a fresh wall has tiles");
        players[0].hand.add(extra);
        let log = vec![
            mjai::Event::StartKyoku {
                round,
                kyoku,
                honba: counters,
                kyotaku: riichi_sticks,
                indicator: wall.dora_indicators()[0],
                scores,
                hands: dealt,
            },
            mjai::Event::Tsumo {
                actor: Wind::East,
                tile: extra,
            },
        ];

        Hand {
            wall,
            players,
            round,
            kyoku,
            counters,
            riichi_sticks,
            turn: Wind::East,
            phase: Phase::Act,
            drawn: Some(extra),
            pending_discard: None,
            first_turns_unbroken: true,
            after_quad: false,
            robbable_quad: None,
            robbing_concealed: false,
            discards_made: 0,
            just_claimed: None,
            bets_this_hand: [0; 4],
            opening: scores,
            log,
            outcome: None,
        }
    }

    /// The player whose turn it is.
    pub fn current(&self) -> &Player {
        &self.players[self.turn.index()]
    }

    fn player_mut(&mut self, seat: Wind) -> &mut Player {
        &mut self.players[seat.index()]
    }

    /// The actions the turn player may take.
    pub fn legal_actions(&self) -> Vec<Action> {
        if !matches!(self.phase, Phase::Act) {
            return Vec::new();
        }
        let player = self.current();
        let mut actions = Vec::new();

        // A win on the drawn tile, if the hand is complete and has a yaku.
        // The shape is checked first because it is memoised and cheap, and
        // scoring the hand is neither.
        if let Some(drawn) = self.drawn {
            if shanten::shanten(&player.hand, player.melds.len()) == shanten::COMPLETE
                && self.would_win(self.turn, drawn, WinBy::SelfDraw).is_ok()
            {
                actions.push(Action::Tsumo);
            }
        }

        // After riichi the hand is frozen: the drawn tile is discarded, and
        // only a concealed quad that keeps the waits is allowed
        // (EMA section 3.3.10).
        if player.has_riichi() {
            if let Some(drawn) = self.drawn {
                actions.push(Action::Discard(drawn));
                if self.wall.can_declare_quad() && self.riichi_kan_is_valid(drawn) {
                    actions.push(Action::ConcealedKan(drawn));
                }
            }
            return actions;
        }

        // Swap-calling is barred (EMA section 3.3.2). A call is only offered
        // if it leaves the caller something else to discard (see
        // `leaves_a_discard`), so the bar never empties the list.
        let forbidden = self.forbidden_discards();
        for tile in Tile::all() {
            if player.hand.count(tile) > 0 && !forbidden.contains(&tile) {
                actions.push(Action::Discard(tile));
            }
        }
        debug_assert!(
            actions
                .iter()
                .any(|action| matches!(action, Action::Discard(_))),
            "a player always has a tile they may discard"
        );

        // Riichi: concealed, waiting, and at least one tile left in the wall
        // (EMA 2025 section 3.3.10, changed from four in the 2016 edition).
        // The 1,000 points for the bet are this game's house rule, not the
        // rulebook's, which lets a player go below zero for it (section
        // 4.1.4); docs/PLAN.md section 1.2 says why. The cheap check first:
        // a hand can only be waiting after a discard if the whole hand is at
        // most tenpai already.
        if player.is_concealed()
            && self.wall.remaining() >= 1
            && player.score >= 1000
            && shanten::shanten(&player.hand, player.melds.len()) <= shanten::TENPAI
        {
            let mut probe = player.clone();
            for tile in Tile::all() {
                if player.hand.count(tile) == 0 {
                    continue;
                }
                probe.hand = player.hand;
                probe.hand.remove(tile);
                if probe.is_tenpai() {
                    actions.push(Action::Riichi(tile));
                }
            }
        }

        // Quads, but only in a turn where a tile was drawn: a turn that
        // began with a claim does not allow one (EMA section 3.3.4).
        if self.wall.can_declare_quad() && self.drawn.is_some() {
            for tile in Tile::all() {
                if player.hand.count(tile) == 4 {
                    actions.push(Action::ConcealedKan(tile));
                }
                let has_triplet = player
                    .melds
                    .iter()
                    .any(|meld| matches!(meld.kind, MeldKind::Pon) && meld.tile == tile);
                if has_triplet && player.hand.count(tile) == 1 {
                    actions.push(Action::ExtendedKan(tile));
                }
            }
        }

        actions
    }

    /// Whether the concealed quad a riichi player wants is allowed.
    ///
    /// It must be the fourth copy of a triplet the hand already held, it
    /// must leave the waits exactly as they were declared, and the three
    /// tiles must read only as a triplet in every hand a waiting tile would
    /// complete (EMA sections 3.3.10 and 6.7.1). A quad of a tile the hand
    /// was waiting on always changes the waits, since it takes that tile
    /// out of them.
    fn riichi_kan_is_valid(&self, tile: Tile) -> bool {
        let player = self.current();
        let drawn = match self.drawn {
            Some(drawn) if drawn == tile => drawn,
            _ => return false,
        };
        // The hand as it was frozen at the declaration, without the draw.
        let mut frozen = player.hand;
        if !frozen.remove(drawn) {
            return false;
        }
        if frozen.count(tile) != 3 {
            return false;
        }
        // The waits the quad must keep are the ones declared, so they are
        // counted without the draw. Counting the drawn fourth copy as seen
        // would drop its kind from them even when it is one of the waits,
        // and a quad of the very tile the hand is waiting on would then
        // look as if it changed nothing: it is only a fifth copy a hand
        // cannot wait on (EMA section 3.3.8).
        let visible = player.visible_to_self();
        let mut declared = visible;
        declared.remove(drawn);
        let before = shanten::waits(&frozen, player.melds.len(), &declared);
        if before.is_empty() {
            return false;
        }

        // The same hand with the three tiles set aside as a quad, which
        // holds all four copies, so its kind can no longer be waited on.
        let mut without = frozen;
        without.counts_mut()[tile.idx()] = 0;
        let after = shanten::waits(&without, player.melds.len() + 1, &visible);
        if before != after {
            return false;
        }

        // In no completed hand may those tiles be read as part of a sequence.
        for wait in before.tiles() {
            let mut complete = frozen;
            complete.add(wait);
            for reading in crate::agari::readings(&complete, player.melds.len()) {
                let in_a_sequence = reading.blocks.iter().any(|block| {
                    matches!(block, crate::agari::Block::Sequence(_)) && block.contains(tile)
                });
                if in_a_sequence {
                    return false;
                }
            }
        }
        true
    }

    /// Scores the hand as if `seat` won on `tile`, without changing anything.
    pub fn would_win(
        &self,
        seat: Wind,
        tile: Tile,
        win_by: WinBy,
    ) -> Result<Score, score::ScoreError> {
        let player = &self.players[seat.index()];
        let mut concealed = player.hand;
        if matches!(win_by, WinBy::Discard) {
            concealed.add(tile);
        }
        let mut situation = Situation::new(seat, self.round, win_by, tile);
        situation.riichi = player.riichi;
        situation.ippatsu = player.ippatsu;
        situation.counters = self.counters;
        situation.dora_indicators = self.wall.dora_indicators();
        if player.has_riichi() {
            situation.ura_indicators = self.wall.ura_indicators();
        }
        situation.after_quad = self.after_quad && matches!(win_by, WinBy::SelfDraw);
        situation.robbing_quad = self.robbable_quad.is_some() && matches!(win_by, WinBy::Discard);
        situation.under_the_sea = self.wall.is_empty() && matches!(win_by, WinBy::SelfDraw);
        situation.under_the_river = self.wall.is_empty() && matches!(win_by, WinBy::Discard);
        // The blessings, all of which need the first set of turns unbroken
        // (EMA section 4.2.6, and Blessing of Man in section 4.2.4).
        let untouched = self.first_turns_unbroken && player.discards.is_empty();
        let nobody_has_discarded = self.players.iter().all(|other| other.discards.is_empty());
        situation.blessing_of_heaven = matches!(seat, Wind::East)
            && matches!(win_by, WinBy::SelfDraw)
            && nobody_has_discarded
            && player.melds.is_empty();
        situation.blessing_of_earth = !matches!(seat, Wind::East)
            && matches!(win_by, WinBy::SelfDraw)
            && untouched
            && player.melds.is_empty();
        situation.blessing_of_man = matches!(win_by, WinBy::Discard) && untouched;
        score::score(&concealed, &player.melds, &situation)
    }

    /// Draws for the player to move.
    pub fn draw(&mut self) -> Result<Tile, Error> {
        if !matches!(self.phase, Phase::Draw) {
            return Err(Error::WrongPhase);
        }
        match self.wall.draw() {
            Some(tile) => {
                self.player_mut(self.turn).hand.add(tile);
                self.player_mut(self.turn).temporary_furiten = false;
                self.drawn = Some(tile);
                self.after_quad = false;
                self.phase = Phase::Act;
                self.log.push(mjai::Event::Tsumo {
                    actor: self.turn,
                    tile,
                });
                Ok(tile)
            }
            None => {
                self.finish_exhaustive();
                Err(Error::Over)
            }
        }
    }

    /// Takes the turn player's action.
    pub fn act(&mut self, action: Action) -> Result<(), Error> {
        if matches!(self.phase, Phase::Over) {
            return Err(Error::Over);
        }
        if !matches!(self.phase, Phase::Act) {
            return Err(Error::WrongPhase);
        }
        if !self.legal_actions().contains(&action) {
            return Err(Error::NotLegal);
        }
        match action {
            Action::Tsumo => {
                let tile = self.drawn.expect("a self-draw needs a drawn tile");
                let score = self
                    .would_win(self.turn, tile, WinBy::SelfDraw)
                    .expect("the win was offered");
                self.apply_win(vec![(self.turn, score)], None);
            }
            Action::Discard(tile) => self.discard(tile, false),
            Action::Riichi(tile) => {
                let seat = self.turn;
                // Double riichi is a declaration in the player's very first
                // turn, with the first set of turns unbroken (EMA 4.2.2).
                let double =
                    self.first_turns_unbroken && self.players[seat.index()].discards.is_empty();
                let player = self.player_mut(seat);
                player.ippatsu = true;
                self.log.push(mjai::Event::Reach { actor: seat });
                self.discard(tile, true);
                let player = self.player_mut(seat);
                player.riichi = if double {
                    Riichi::Double
                } else {
                    Riichi::Declared
                };
                player.score -= 1000;
                self.riichi_sticks += 1;
                self.bets_this_hand[seat.index()] += 1;
            }
            Action::ConcealedKan(tile) => self.declare_quad(tile, MeldKind::ConcealedKan),
            Action::ExtendedKan(tile) => self.declare_quad(tile, MeldKind::ExtendedKan),
        }
        Ok(())
    }

    fn declare_quad(&mut self, tile: Tile, kind: MeldKind) {
        let seat = self.turn;
        {
            let player = self.player_mut(seat);
            let take = if matches!(kind, MeldKind::ConcealedKan) {
                4
            } else {
                1
            };
            for _ in 0..take {
                player.hand.remove(tile);
            }
            if matches!(kind, MeldKind::ExtendedKan) {
                for meld in player.melds.iter_mut() {
                    if matches!(meld.kind, MeldKind::Pon) && meld.tile == tile {
                        meld.kind = MeldKind::ExtendedKan;
                        break;
                    }
                }
            } else {
                player.melds.push(Meld::concealed_kan(tile));
            }
        }
        // A quad breaks the first set of turns. It also ends every one-shot
        // chance, but only once it has actually succeeded: Robbing a Quad
        // may combine with Ippatsu (EMA sections 4.2.1 and 4.2.2), so that
        // is left to finish_quad_draw.
        self.first_turns_unbroken = false;
        self.log.push(if matches!(kind, MeldKind::ConcealedKan) {
            mjai::Event::Ankan {
                actor: seat,
                consumed: vec![tile; 4],
            }
        } else {
            mjai::Event::Kakan {
                actor: seat,
                tile,
                consumed: vec![tile; 3],
            }
        });
        // The turn's draw has been used: the quad may have taken it, and what
        // the hand holds next is the quad's replacement, which
        // finish_quad_draw draws once nobody robs the quad. Kept, it named a
        // tile the hand might no longer hold through the robbing window, and
        // after a robbed quad to the end of the hand.
        self.drawn = None;
        // An extended quad may be robbed for a win, and a concealed one only
        // by a hand of Thirteen Orphans (EMA section 3.3.13).
        self.robbable_quad = Some(tile);
        self.robbing_concealed = matches!(kind, MeldKind::ConcealedKan);
        self.pending_discard = Some((seat, tile));
        self.phase = Phase::CallWindow;
        if self.legal_calls().is_empty() {
            self.finish_quad_draw();
        }
    }

    fn finish_quad_draw(&mut self) {
        self.robbable_quad = None;
        self.robbing_concealed = false;
        self.pending_discard = None;
        // The quad stands, so every one-shot chance is gone.
        for player in self.players.iter_mut() {
            player.ippatsu = false;
        }
        let replacement = self.wall.take_replacement();
        match replacement {
            Some(tile) => {
                let seat = self.turn;
                self.player_mut(seat).hand.add(tile);
                self.drawn = Some(tile);
                self.after_quad = true;
                self.phase = Phase::Act;
                if let Some(indicator) = self.wall.dora_indicators().last() {
                    self.log.push(mjai::Event::Dora {
                        indicator: *indicator,
                    });
                }
                self.log.push(mjai::Event::Tsumo { actor: seat, tile });
            }
            None => self.finish_exhaustive(),
        }
    }

    fn discard(&mut self, tile: Tile, riichi: bool) {
        let seat = self.turn;
        let drawn = self.drawn;
        let order = self.discards_made;
        self.discards_made += 1;
        {
            let player = self.player_mut(seat);
            player.hand.remove(tile);
            if riichi {
                player.riichi_order = Some(order);
            }
            player.discards.push(Discard {
                tile,
                order,
                drawn: drawn == Some(tile),
                riichi,
                claimed: false,
            });
            // The one-shot chance runs to the declarer's own next discard
            // (EMA section 4.2.1).
            if !riichi {
                player.ippatsu = false;
            }
            player.refresh_furiten();
        }
        // The first set of turns is over once everyone has discarded once.
        if self
            .players
            .iter()
            .all(|player| !player.discards.is_empty())
        {
            self.first_turns_unbroken = false;
        }
        self.log.push(mjai::Event::Dahai {
            actor: seat,
            tile,
            drawn: drawn == Some(tile),
        });
        self.drawn = None;
        self.just_claimed = None;
        self.pending_discard = Some((seat, tile));
        self.phase = Phase::CallWindow;
        if self.legal_calls().is_empty() {
            self.resolve_calls(&[]).expect("no calls to resolve");
        }
    }

    /// The seats whose hand this discard would complete, whether or not
    /// they could declare a win on it. Passing one of these makes a player
    /// temporarily furiten even when the hand has no yaku (EMA 3.3.9).
    fn seats_completed_by(&self, tile: Tile) -> Vec<Wind> {
        let from = match self.pending_discard {
            Some((from, _)) => from,
            None => return Vec::new(),
        };
        Wind::ALL
            .into_iter()
            .filter(|seat| *seat != from)
            .filter(|seat| {
                let player = &self.players[seat.index()];
                let mut completed = player.hand;
                completed.add(tile);
                shanten::shanten(&completed, player.melds.len()) == shanten::COMPLETE
                    && self.could_rob_with(*seat, tile)
            })
            .collect()
    }

    /// Whether the tile on the table could be won by this seat as far as the
    /// kind of window allows: a discard or an added kan by any complete
    /// shape, a concealed kan only by thirteen orphans (EMA section 3.3.13).
    /// Passing a tile that could not have been won leaves no furiten.
    pub fn could_rob_with(&self, seat: Wind, tile: Tile) -> bool {
        if !self.robbing_concealed {
            return true;
        }
        let player = &self.players[seat.index()];
        let mut completed = player.hand;
        completed.add(tile);
        crate::agari::readings(&completed, player.melds.len())
            .iter()
            .any(|reading| matches!(reading.shape, crate::agari::Shape::ThirteenOrphans))
    }

    /// What each other player may do with the discard on the table.
    pub fn legal_calls(&self) -> Vec<(Wind, Vec<Call>)> {
        if !matches!(self.phase, Phase::CallWindow) {
            return Vec::new();
        }
        let (from, tile) = match self.pending_discard {
            Some(pair) => pair,
            None => return Vec::new(),
        };
        let robbing = self.robbable_quad.is_some();
        let last_discard = self.wall.is_empty();
        let mut result = Vec::new();

        for seat in Wind::ALL {
            if seat == from {
                continue;
            }
            let player = &self.players[seat.index()];
            let mut calls = Vec::new();

            // A win, unless furiten (EMA section 3.3.9). The cheap shape
            // check comes first: scoring every discard for every player
            // would otherwise dominate the cost of a hand.
            let mut completed = player.hand;
            completed.add(tile);
            let complete_shape =
                shanten::shanten(&completed, player.melds.len()) == shanten::COMPLETE;
            if complete_shape
                && self.could_rob_with(seat, tile)
                && !player.is_furiten()
                && self.would_win(seat, tile, WinBy::Discard).is_ok()
            {
                calls.push(Call::Ron);
            }

            // A quad being robbed offers nothing but the win, and neither
            // does the last discard (EMA sections 3.3.13 and 3.4.1).
            if !robbing && !last_discard && !player.has_riichi() {
                if player.hand.count(tile) >= 2 && self.leaves_a_discard(seat, tile, None) {
                    calls.push(Call::Pon);
                    if player.hand.count(tile) >= 3 && self.wall.can_declare_quad() {
                        calls.push(Call::Kan);
                    }
                }
                // A sequence, only from the player on the left.
                if seat == from.next() && !tile.is_honour() {
                    for low in sequence_starts(tile) {
                        if self.can_form_sequence(seat, low, tile)
                            && self.leaves_a_discard(seat, tile, Some(low))
                        {
                            calls.push(Call::Chii(low));
                        }
                    }
                }
            }

            if !calls.is_empty() {
                calls.push(Call::Pass);
                result.push((seat, calls));
            }
        }
        result
    }

    /// Whether a player who made this call would still have a tile they
    /// are allowed to discard.
    ///
    /// Claiming a tile bars handing it straight back, and for a sequence it
    /// bars the tile from the other side too (EMA section 3.3.2). A player
    /// holding nothing else would be stuck, so that call is not offered.
    fn leaves_a_discard(&self, seat: Wind, claimed: Tile, sequence: Option<Tile>) -> bool {
        let player = &self.players[seat.index()];
        let mut rest = player.hand;
        match sequence {
            None => {
                rest.remove(claimed);
                rest.remove(claimed);
            }
            Some(low) => {
                let Some(run) = low.sequence() else {
                    return false;
                };
                for member in run {
                    if member != claimed {
                        rest.remove(member);
                    }
                }
            }
        }
        let mut barred = vec![claimed];
        if let Some(other) = sequence.and_then(|low| other_side(low, claimed)) {
            barred.push(other);
        }
        Tile::all()
            .filter(|tile| rest.count(*tile) > 0)
            .any(|tile| !barred.contains(&tile))
    }

    fn can_form_sequence(&self, seat: Wind, low: Tile, claimed: Tile) -> bool {
        let player = &self.players[seat.index()];
        let Some(run) = low.sequence() else {
            return false;
        };
        let needed: Vec<Tile> = run.into_iter().filter(|tile| *tile != claimed).collect();
        if needed.len() != 2 {
            return false;
        }
        let mut probe = player.hand;
        needed.iter().all(|tile| probe.remove(*tile))
    }

    /// Applies the players' answers to the discard.
    ///
    /// Every seat offered a call must be represented; a missing answer counts
    /// as a pass. A win beats a set call, and a triplet or quad beats a
    /// sequence (EMA section 3.3.1).
    pub fn resolve_calls(&mut self, answers: &[(Wind, Call)]) -> Result<(), Error> {
        if !matches!(self.phase, Phase::CallWindow) {
            return Err(Error::WrongPhase);
        }
        let offered = self.legal_calls();
        for (seat, call) in answers {
            let allowed = offered
                .iter()
                .find(|(who, _)| who == seat)
                .map(|(_, calls)| calls.contains(call))
                .unwrap_or(false);
            if !allowed {
                return Err(Error::NotLegal);
            }
        }
        let (from, tile) = self.pending_discard.expect("a call window has a discard");

        // Wins first, and several players may win on the same discard
        // (EMA section 3.3.1).
        let winners: Vec<Wind> = answers
            .iter()
            .filter(|(_, call)| matches!(call, Call::Ron))
            .map(|(seat, _)| *seat)
            .collect();
        if !winners.is_empty() {
            // A declaration that is won on never happened: the bet goes
            // back and the hand was never a riichi (EMA section 3.3.10).
            let declaring = self.players[from.index()]
                .discards
                .last()
                .map(|discard| discard.riichi)
                .unwrap_or(false);
            if declaring && self.robbable_quad.is_none() {
                let declarer = self.player_mut(from);
                declarer.score += 1000;
                declarer.riichi = Riichi::None;
                declarer.ippatsu = false;
                self.riichi_sticks = self.riichi_sticks.saturating_sub(1);
                self.bets_this_hand[from.index()] =
                    self.bets_this_hand[from.index()].saturating_sub(1);
                if let Some(discard) = self.player_mut(from).discards.last_mut() {
                    discard.riichi = false;
                }
            }
            let mut scored = Vec::new();
            // In turn order from the discarder, which is how riichi bets and
            // counters are settled.
            for step in 1..4 {
                let seat = from.plus(step);
                if winners.contains(&seat) {
                    let score = self
                        .would_win(seat, tile, WinBy::Discard)
                        .expect("the win was offered");
                    scored.push((seat, score));
                }
            }
            // A robbed quad is not a discard, so there is no discard to
            // mark as claimed (EMA section 3.3.13).
            if self.robbable_quad.is_none() {
                self.mark_claimed(from);
            }
            self.apply_win(scored, Some(from));
            return Ok(());
        }

        // Nobody won on the tile, so a declaration made on it stands.
        if self.robbable_quad.is_none()
            && self.players[from.index()]
                .discards
                .last()
                .is_some_and(|discard| discard.riichi)
        {
            self.log.push(mjai::Event::ReachAccepted { actor: from });
        }

        // Anyone whose hand this tile completed and who did not take it is
        // furiten until their next draw, even if the hand had no yaku to
        // declare (EMA section 3.3.9).
        for seat in self.seats_completed_by(tile) {
            let player = self.player_mut(seat);
            player.temporary_furiten = true;
            if player.has_riichi() {
                player.furiten = true;
            }
        }

        // A quad that nobody robbed goes ahead.
        if self.robbable_quad.is_some() {
            self.finish_quad_draw();
            return Ok(());
        }

        match standing_answers(answers).first().copied() {
            Some((seat, call)) => {
                self.mark_claimed(from);
                self.take_call(seat, from, tile, call);
            }
            None => {
                if self.wall.is_empty() {
                    self.finish_exhaustive();
                } else {
                    self.pending_discard = None;
                    self.turn = from.next();
                    self.phase = Phase::Draw;
                }
            }
        }
        Ok(())
    }

    fn mark_claimed(&mut self, from: Wind) {
        if let Some(discard) = self.player_mut(from).discards.last_mut() {
            discard.claimed = true;
        }
    }

    fn take_call(&mut self, seat: Wind, from: Wind, tile: Tile, call: Call) {
        let source = match (from.index() + 4 - seat.index()) % 4 {
            3 => ClaimedFrom::Left,
            2 => ClaimedFrom::Across,
            _ => ClaimedFrom::Right,
        };
        // Any call breaks the first set of turns and every one-shot chance.
        self.first_turns_unbroken = false;
        for player in self.players.iter_mut() {
            player.ippatsu = false;
        }
        self.pending_discard = None;
        self.turn = seat;
        {
            let player = self.player_mut(seat);
            player.temporary_furiten = false;
            match call {
                Call::Pon => {
                    player.hand.remove(tile);
                    player.hand.remove(tile);
                    player.melds.push(Meld {
                        kind: MeldKind::Pon,
                        tile,
                        from: source,
                    });
                }
                Call::Kan => {
                    for _ in 0..3 {
                        player.hand.remove(tile);
                    }
                    player.melds.push(Meld {
                        kind: MeldKind::ClaimedKan,
                        tile,
                        from: source,
                    });
                }
                Call::Chii(low) => {
                    let run = low.sequence().expect("a sequence starts below 8");
                    for member in run {
                        if member != tile {
                            player.hand.remove(member);
                        }
                    }
                    player.melds.push(Meld {
                        kind: MeldKind::Chii,
                        tile: low,
                        from: source,
                    });
                }
                Call::Ron | Call::Pass => unreachable!("handled before"),
            }
        }
        let meld = self.players[seat.index()]
            .melds
            .last()
            .expect("a claim just made a set");
        let consumed = mjai::consumed_by(meld, tile);
        self.log.push(match call {
            Call::Pon => mjai::Event::Pon {
                actor: seat,
                target: from,
                tile,
                consumed,
            },
            Call::Kan => mjai::Event::Daiminkan {
                actor: seat,
                target: from,
                tile,
                consumed,
            },
            Call::Chii(_) => mjai::Event::Chi {
                actor: seat,
                target: from,
                tile,
                consumed,
            },
            Call::Ron | Call::Pass => unreachable!("handled before"),
        });
        if matches!(call, Call::Kan) {
            self.finish_quad_draw();
        } else {
            self.drawn = None;
            self.just_claimed = Some(tile);
            self.phase = Phase::Act;
        }
    }

    /// Who, if anyone, answers for this player's winning hand.
    ///
    /// [`Player::liability`] names a feeder only once the third dragon set
    /// or the fourth wind set stands among the player's sets. Sets are
    /// never taken back or reordered, so a later call never moves the
    /// liability, and a hand with a feeder named is always the Big Three
    /// Dragons or Big Four Winds that feeder answers for.
    fn liable_for(&self, seat: Wind) -> Option<Wind> {
        let (dragons, winds) = self.players[seat.index()].liability();
        dragons.or(winds)
    }

    /// What each player pays `seat` for a win, by seat, counters included
    /// and riichi bets not.
    fn shares(&self, seat: Wind, score: &Score, discarder: Option<Wind>) -> [i32; 4] {
        let payments = score.payments;
        let mut shares = [0; 4];
        match (discarder, self.liable_for(seat)) {
            // Somebody answers for the hand they fed. On a self-draw they
            // pay all of it; on another player's discard the two split it,
            // and only the discarder pays for the counters (EMA section
            // 3.3.7).
            (None, Some(feeder)) => {
                shares[feeder.index()] = if matches!(seat, Wind::East) {
                    payments.from_each_other * 3
                } else {
                    payments.from_dealer + payments.from_each_other * 2
                } as i32;
            }
            (Some(from), Some(feeder)) if feeder != from => {
                let counters = (self.counters * 300) as i32;
                let hand_value = payments.from_discarder as i32 - counters;
                // Half each, with the odd hundred falling to the discarder,
                // who also covers the counters.
                let share = (hand_value / 200) * 100;
                shares[feeder.index()] = share;
                shares[from.index()] = hand_value - share + counters;
            }
            (Some(from), _) => shares[from.index()] = payments.from_discarder as i32,
            (None, None) => {
                for other in Wind::ALL {
                    if other != seat {
                        shares[other.index()] =
                            if matches!(other, Wind::East) && !matches!(seat, Wind::East) {
                                payments.from_dealer
                            } else {
                                payments.from_each_other
                            } as i32;
                    }
                }
            }
        }
        shares
    }

    /// Who paid each winner of a finished hand, in the order the outcome
    /// names them. Empty where nobody won.
    pub fn win_shares(&self) -> Vec<WinShares> {
        let Some(Outcome::Win { winners, discarder }) = &self.outcome else {
            return Vec::new();
        };
        winners
            .iter()
            .map(|(winner, score)| WinShares {
                winner: *winner,
                shares: self.shares(*winner, score, *discarder),
                liable: self
                    .liable_for(*winner)
                    .filter(|feeder| Some(*feeder) != *discarder),
            })
            .collect()
    }

    /// Everything `seat` can see of the tiles: their own hand and sets,
    /// everybody's called sets, every discard on the table, and the dora
    /// indicators that have been turned.
    ///
    /// What is left, [`Hand::unseen_by`], is what the other hands and the
    /// rest of the wall hold between them. The heuristic player and the
    /// review count acceptance against it, the page counts how many of each
    /// wait could still come, and the observation shows it to a network, so
    /// they all ask this one question.
    pub fn seen_by(&self, seat: Wind) -> TileSet {
        let mut seen = self.players[seat.index()].hand;
        for player in &self.players {
            for meld in &player.melds {
                for tile in meld.tiles() {
                    seen.add(tile);
                }
            }
            for discard in &player.discards {
                // A tile claimed for a set stays in the pond it came from,
                // turned sideways against the set that took it. It is counted
                // with that set, so counting it here as well counts it twice,
                // which made a wait look a tile thinner than it is.
                if !discard.claimed {
                    seen.add(discard.tile);
                }
            }
        }
        for indicator in self.wall.dora_indicators() {
            seen.add(indicator);
        }
        // A tile awaiting a claim needs nothing more: a discard is already in
        // the discarder's pond by the time anybody may claim it, and the tile
        // added to a quad that is being robbed is already in the quad.
        seen
    }

    /// How many copies of each kind `seat` cannot see: four less what
    /// [`Hand::seen_by`] counts.
    pub fn unseen_by(&self, seat: Wind) -> TileSet {
        let seen = self.seen_by(seat);
        let mut unseen = TileSet::new();
        for tile in Tile::all() {
            unseen.add_n(tile, COPIES.saturating_sub(seen.count(tile)));
        }
        unseen
    }

    /// Tiles that cannot deal into `seat`.
    ///
    /// A player is furiten on their own discards, so those are always safe
    /// against them (EMA section 3.3.9). Once they have declared riichi they
    /// can no longer change their hand, so everything discarded from that
    /// point on and not claimed for a win is safe as well.
    pub fn safe_against(&self, seat: Wind) -> TileSet {
        let mut safe = TileSet::new();
        let player = &self.players[seat.index()];
        for discard in &player.discards {
            safe.add(discard.tile);
        }
        if let Some(declared) = player.riichi_order {
            for other in &self.players {
                for discard in &other.discards {
                    if discard.order >= declared {
                        safe.add(discard.tile);
                    }
                }
            }
        }
        safe
    }

    /// Tiles the player may not discard after a call, because swap-calling is
    /// forbidden (EMA section 3.3.2).
    pub fn forbidden_discards(&self) -> Vec<Tile> {
        let mut forbidden = Vec::new();
        let claimed = match self.just_claimed {
            Some(tile) if matches!(self.phase, Phase::Act) => tile,
            _ => return forbidden,
        };
        // The claimed tile can never go straight back out.
        forbidden.push(claimed);

        // For a sequence, nor can the tile at the other side of it: claim a
        // 4 for 4-5-6 and the 7 is barred as well, because discarding it
        // would leave the same shape the hand started with.
        let player = self.current();
        if let Some(meld) = player.melds.last().filter(|meld| meld.is_sequence()) {
            forbidden.extend(other_side(meld.tile, claimed));
        }
        forbidden
    }

    pub(crate) fn apply_win(&mut self, winners: Vec<(Wind, Score)>, discarder: Option<Wind>) {
        // Allocate bets exactly once. Every riichi winner gets their own bet
        // back; the first winner in turn order collects the remaining pool.
        let mut pool = self.riichi_sticks;
        let mut awards = [0; 4];
        for (seat, _) in &winners {
            let own = self.bets_this_hand[seat.index()].min(pool);
            awards[seat.index()] = (own * 1000) as i32;
            pool -= own;
        }
        if let Some((seat, _)) = winners.first() {
            awards[seat.index()] += (pool * 1000) as i32;
            pool = 0;
        }
        for (seat, score) in &winners {
            // MJAI deltas describe this event, not the whole hand. Previous
            // reach_accepted and hora events have already changed the ledger.
            let before = self.scores();
            for (payer, share) in self.shares(*seat, score, discarder).into_iter().enumerate() {
                self.players[payer].score -= share;
                self.players[seat.index()].score += share;
            }
            self.players[seat.index()].score += awards[seat.index()];
            let scores = self.scores();
            let riichi = self.players[seat.index()].has_riichi();
            self.log.push(mjai::Event::Hora {
                actor: *seat,
                target: discarder.unwrap_or(*seat),
                tile: score.winning_tile,
                ura: if riichi {
                    self.wall.ura_indicators()
                } else {
                    Vec::new()
                },
                fu: score.fu,
                han: score.han,
                points: mjai::hora_points(score, discarder.is_some()),
                deltas: core::array::from_fn(|index| scores[index] - before[index]),
                scores,
            });
        }
        self.riichi_sticks = pool;
        self.bets_this_hand = [0; 4];
        self.log.push(mjai::Event::EndKyoku);
        self.outcome = Some(Outcome::Win { winners, discarder });
        self.phase = Phase::Over;
    }

    fn finish_exhaustive(&mut self) {
        let before = self.scores();
        let tenpai: Vec<Wind> = Wind::ALL
            .into_iter()
            .filter(|seat| self.players[seat.index()].is_tenpai())
            .collect();
        // The noten penalty totals 3,000 (EMA section 3.4.2).
        let waiting = tenpai.len();
        if waiting > 0 && waiting < 4 {
            let noten = 4 - waiting;
            let per_winner = (3000 / waiting) as i32;
            let per_loser = (3000 / noten) as i32;
            for seat in Wind::ALL {
                if tenpai.contains(&seat) {
                    self.players[seat.index()].score += per_winner;
                } else {
                    self.players[seat.index()].score -= per_loser;
                }
            }
        }
        let mut waiting = [false; 4];
        for seat in &tenpai {
            waiting[seat.index()] = true;
        }
        self.log.push(mjai::Event::Ryukyoku {
            reason: "howanpai",
            tenpai: waiting,
            deltas: core::array::from_fn(|index| self.players[index].score - before[index]),
            scores: self.scores(),
        });
        self.log.push(mjai::Event::EndKyoku);
        self.outcome = Some(Outcome::ExhaustiveDraw { tenpai });
        self.phase = Phase::Over;
    }

    /// Points held now, by seat.
    pub fn scores(&self) -> [i32; 4] {
        let mut scores = [0; 4];
        for seat in Wind::ALL {
            scores[seat.index()] = self.players[seat.index()].score;
        }
        scores
    }

    /// What each seat has gained or lost over the hand so far.
    pub fn deltas(&self) -> [i32; 4] {
        let now = self.scores();
        let mut deltas = [0; 4];
        for seat in Wind::ALL {
            deltas[seat.index()] = now[seat.index()] - self.opening[seat.index()];
        }
        deltas
    }
}

/// The tile at the far end of a sequence from the tile claimed for it,
/// which swap-calling bars as well (EMA section 3.3.2): claim a 4 for 4-5-6
/// and the 7 is barred, claim the 6 and the 3 is. `low` is the sequence's
/// lowest tile. The middle tile has no such partner, and neither has an end
/// whose partner would fall off the suit.
fn other_side(low: Tile, claimed: Tile) -> Option<Tile> {
    let rank = claimed.rank();
    let other = if rank == low.rank() {
        rank + 3
    } else if rank == low.rank() + 2 {
        rank.checked_sub(3)?
    } else {
        return None;
    };
    (1..=9)
        .contains(&other)
        .then(|| Tile::numbered(claimed.suit(), other))
}

/// The lowest tiles of the sequences a claimed tile could complete.
fn sequence_starts(tile: Tile) -> Vec<Tile> {
    if tile.is_honour() {
        return Vec::new();
    }
    let rank = tile.rank();
    let suit = tile.suit();
    let mut starts = Vec::new();
    for offset in 0..3u8 {
        if rank < offset + 1 {
            continue;
        }
        let low = rank - offset;
        if (1..=7).contains(&low) {
            starts.push(Tile::numbered(suit, low));
        }
    }
    starts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh() -> Hand {
        Hand::deal(
            &mut Rng::from_seed(20260902),
            Wind::East,
            1,
            0,
            0,
            [25000; 4],
        )
    }

    /// EMA 2025 section 2.8: the dealer starts with fourteen tiles and the
    /// others with thirteen, and the dealer acts without drawing.
    #[test]
    fn the_deal_gives_the_dealer_the_extra_tile() {
        let hand = fresh();
        assert_eq!(hand.players[0].hand.len(), 14);
        for seat in 1..4 {
            assert_eq!(hand.players[seat].hand.len(), 13);
        }
        assert_eq!(hand.turn, Wind::East);
        assert!(matches!(hand.phase, Phase::Act));
        assert_eq!(hand.wall.remaining(), 69);
    }

    #[test]
    fn a_discard_passes_the_turn() {
        let mut hand = fresh();
        let tile = match hand
            .legal_actions()
            .into_iter()
            .find_map(|action| match action {
                Action::Discard(tile) => Some(tile),
                _ => None,
            }) {
            Some(tile) => tile,
            None => panic!("the dealer must be able to discard"),
        };
        hand.act(Action::Discard(tile)).unwrap();
        // With nobody calling, the turn moves on and the next player draws.
        if matches!(hand.phase, Phase::CallWindow) {
            hand.resolve_calls(&[]).unwrap();
        }
        assert!(matches!(hand.phase, Phase::Draw) || matches!(hand.phase, Phase::Act));
        assert_eq!(hand.players[0].discards.len(), 1);
    }

    /// EMA 2025 section 3.3.4: "After declaring a quad, the player in front
    /// of the dead wall reveals a new kan dora indicator... The player who
    /// declared the quad then draws the replacement tile." So the indicator
    /// is up before the replacement is in hand, and a hand won on that
    /// replacement counts it.
    #[test]
    fn a_quad_turns_its_indicator_before_the_replacement_is_drawn() {
        let mut hand = fresh();
        let tile: Tile = "5s".parse().unwrap();
        // Three sequences, a 9 circles and all four 5 bamboo, the last of
        // them just drawn: fourteen tiles, as at any turn.
        hand.players[0].hand = "123m456m789m9p".parse().unwrap();
        for _ in 0..4 {
            hand.players[0].hand.add(tile);
        }
        hand.drawn = Some(tile);
        hand.turn = Wind::East;
        hand.phase = Phase::Act;

        let before = hand.wall.dora_indicators().len();
        assert_eq!(before, 1, "a hand starts with one indicator");

        hand.act(Action::ConcealedKan(tile))
            .expect("four in hand make a quad");

        assert_eq!(
            hand.wall.dora_indicators().len(),
            before + 1,
            "the quad turned its indicator"
        );
        assert!(
            hand.drawn.is_some(),
            "and the replacement is drawn after it"
        );
        // The log says the same, in the same order.
        let kinds: Vec<&str> = hand
            .log
            .iter()
            .rev()
            .take(3)
            .map(|event| match event {
                mjai::Event::Ankan { .. } => "ankan",
                mjai::Event::Dora { .. } => "dora",
                mjai::Event::Tsumo { .. } => "tsumo",
                _ => "other",
            })
            .collect();
        assert_eq!(kinds, ["tsumo", "dora", "ankan"], "in that order");
    }

    /// EMA 2025 section 3.3.13: "Since the quad was not declared
    /// successfully, no kan dora indicator is revealed." A player who robs a
    /// quad does not get an extra dora out of the quad they stopped.
    #[test]
    fn a_robbed_quad_turns_no_indicator() {
        let mut hand = fresh();
        let tile: Tile = "1p".parse().unwrap();

        // East has a melded triplet of 1 circles and the fourth in hand, so
        // they may extend it to a quad.
        hand.players[0].melds.clear();
        hand.players[0].melds.push(Meld {
            kind: MeldKind::Pon,
            tile,
            from: ClaimedFrom::Left,
        });
        hand.players[0].hand = "234m567m789s".parse().unwrap();
        hand.players[0].hand.add(tile);
        let drawn: Tile = "5s".parse().unwrap();
        hand.players[0].hand.add(drawn);
        hand.drawn = Some(drawn);
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.just_claimed = None;

        // South is waiting on that very tile, with riichi declared for the
        // yaku a win by robbing needs.
        let south = &mut hand.players[1];
        south.hand = "23p456p789p111z22z".parse().unwrap();
        south.discards.clear();
        south.riichi = Riichi::Declared;
        south.riichi_order = Some(0);
        south.furiten = false;
        south.temporary_furiten = false;

        let before = hand.wall.dora_indicators().len();
        hand.act(Action::ExtendedKan(tile))
            .expect("the fourth tile extends the triplet");

        assert_eq!(
            hand.wall.dora_indicators().len(),
            before,
            "the indicator waits while the quad can still be robbed"
        );

        let offered = hand.legal_calls();
        assert!(
            offered
                .iter()
                .any(|(seat, calls)| *seat == Wind::South && calls.contains(&Call::Ron)),
            "South is waiting on the tile that was added: {offered:?}"
        );

        hand.resolve_calls(&[(Wind::South, Call::Ron)])
            .expect("the win was offered");

        assert_eq!(
            hand.wall.dora_indicators().len(),
            before,
            "a quad that was robbed never turned its indicator"
        );
        assert!(
            !hand
                .log
                .iter()
                .any(|event| matches!(event, mjai::Event::Dora { .. })),
            "and the log does not claim one was turned"
        );
    }

    /// A declared quad uses the turn's draw. While the quad may be robbed,
    /// and after it has been, no tile is held apart as drawn: the quad may
    /// have taken it, and the next drawn tile is the quad's replacement. A
    /// page shows the drawn tile beside the hand, so a stale one was a fifth
    /// copy of the quad's tile.
    #[test]
    fn a_quad_that_may_be_robbed_leaves_no_drawn_tile() {
        let tile: Tile = "1p".parse().unwrap();
        // East adds the fourth 1 circles to its triplet, having just drawn
        // it, or having held it while drawing the 5 bamboo.
        for (held, drawn) in [("234m567m789s5s", "1p"), ("234m567m789s1p", "5s")] {
            let mut hand = fresh();
            let drawn: Tile = drawn.parse().unwrap();
            hand.players[0].melds = vec![Meld {
                kind: MeldKind::Pon,
                tile,
                from: ClaimedFrom::Left,
            }];
            hand.players[0].hand = held.parse().unwrap();
            hand.players[0].hand.add(drawn);
            hand.drawn = Some(drawn);
            hand.turn = Wind::East;
            hand.phase = Phase::Act;
            hand.just_claimed = None;
            // South waits on the 1 circles with riichi declared, as above.
            let south = &mut hand.players[1];
            south.hand = "23p456p789p111z22z".parse().unwrap();
            south.discards.clear();
            south.riichi = Riichi::Declared;
            south.riichi_order = Some(0);
            south.furiten = false;
            south.temporary_furiten = false;

            hand.act(Action::ExtendedKan(tile))
                .expect("the fourth tile extends the triplet");
            assert!(matches!(hand.phase, Phase::CallWindow), "South may rob it");
            assert_eq!(hand.drawn, None, "drawing the {drawn}");
            assert_eq!(
                hand.players[0].hand.count(tile),
                0,
                "the quad holds all four"
            );
            assert_eq!(
                hand.players[0].hand.count("5s".parse().unwrap()),
                1,
                "the 5 bamboo is in the hand either way"
            );
            hand.resolve_calls(&[(Wind::South, Call::Ron)])
                .expect("the win was offered");
            assert!(matches!(hand.phase, Phase::Over));
            assert_eq!(hand.drawn, None, "drawing the {drawn}, once robbed");
        }

        // A concealed quad, which only Thirteen Orphans may rob.
        let mut hand = fresh();
        let red: Tile = "7z".parse().unwrap();
        hand.players[1].hand = "119m19p19s123456z".parse().unwrap();
        hand.players[0].hand = "7777z".parse().unwrap();
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = Some(red);
        hand.declare_quad(red, MeldKind::ConcealedKan);
        assert!(
            matches!(hand.phase, Phase::CallWindow),
            "Thirteen Orphans may rob it"
        );
        assert_eq!(hand.drawn, None);
        hand.resolve_calls(&[(Wind::South, Call::Ron)])
            .expect("the win was offered");
        assert!(matches!(hand.phase, Phase::Over));
        assert_eq!(hand.drawn, None, "once robbed");
    }

    /// EMA 2025 section 3.3.1: a win beats a set call, and a triplet beats a
    /// sequence.
    #[test]
    fn call_priority_is_win_then_triplet_then_sequence() {
        assert!(Call::Ron.priority() > Call::Pon.priority());
        assert!(Call::Pon.priority() > Call::Chii("1m".parse().unwrap()).priority());
        assert!(Call::Kan.priority() == Call::Pon.priority());
    }

    /// EMA 2025 section 3.3.3: a sequence may only be claimed from the player
    /// on the left.
    #[test]
    fn only_the_left_neighbour_may_claim_a_sequence() {
        let mut hand = fresh();
        // Give South a shape that could take 3 characters as a sequence, and
        // make East discard it.
        // Real hands, so the claim leaves something legal to discard.
        hand.players[1].hand = "45m123p99s".parse().unwrap();
        hand.players[2].hand = "45m123p99s".parse().unwrap();
        hand.players[0].hand = "3m".parse().unwrap();
        hand.drawn = None;
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.discard("3m".parse().unwrap(), false);
        let calls = hand.legal_calls();
        let south = calls.iter().find(|(seat, _)| *seat == Wind::South);
        let west = calls.iter().find(|(seat, _)| *seat == Wind::West);
        assert!(
            south.is_some_and(|(_, calls)| calls.iter().any(|call| matches!(call, Call::Chii(_))))
        );
        assert!(
            west.is_none()
                || !west
                    .unwrap()
                    .1
                    .iter()
                    .any(|call| matches!(call, Call::Chii(_)))
        );
    }

    /// EMA 2025 sections 3.3.11 and 3.3.12, which differ on exactly one
    /// word: a player may win by self-draw "with the tile just drawn... A
    /// furiten player may still call tsumo", but may win by discard only
    /// "unless they are furiten". The same hand, the same tile, and the
    /// answer turns on where the tile came from.
    #[test]
    fn furiten_bars_the_discard_but_not_the_self_draw() {
        let waiting = "123m456m789m11s34p";
        let tile: Tile = "2p".parse().unwrap();

        // The same furiten hand is set up twice, so the only thing that
        // differs between the two halves is how the tile arrives. South is
        // furiten on a wait among their own discards (EMA section 3.3.9).
        let furiten_south = |hand: &mut Hand| {
            hand.players[1].hand = waiting.parse().unwrap();
            hand.players[1].discards.push(Discard {
                tile,
                order: 0,
                drawn: true,
                riichi: false,
                claimed: false,
            });
            hand.players[1].refresh_furiten();
            assert!(hand.players[1].is_furiten(), "the wait is in their pond");
        };

        // By discard: refused.
        let mut hand = fresh();
        furiten_south(&mut hand);
        hand.players[0].hand = "2p".parse().unwrap();
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = None;
        hand.discard(tile, false);
        let offered = hand.legal_calls();
        let south = offered.iter().find(|(seat, _)| *seat == Wind::South);
        assert!(
            south.is_none() || !south.unwrap().1.contains(&Call::Ron),
            "furiten bars the win by discard"
        );

        // By self-draw: allowed, on the very same hand and tile.
        let mut hand = fresh();
        furiten_south(&mut hand);
        hand.players[1].hand.add(tile);
        hand.turn = Wind::South;
        hand.phase = Phase::Act;
        hand.drawn = Some(tile);
        assert!(
            hand.legal_actions().contains(&Action::Tsumo),
            "furiten does not bar the win by self-draw: {:?}",
            hand.legal_actions()
        );
    }

    /// EMA 2025 section 3.3.10, changed in 2025: riichi needs only one tile
    /// left in the wall, where the 2016 edition asked for four.
    #[test]
    fn riichi_is_allowed_with_one_tile_left() {
        let mut hand = fresh();
        hand.players[0].hand = "123m456m789m11s34p".parse().unwrap();
        hand.players[0].hand.add("9p".parse().unwrap());
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = Some("9p".parse().unwrap());
        while hand.wall.remaining() > 1 {
            hand.wall.draw();
        }
        assert_eq!(hand.wall.remaining(), 1);
        let actions = hand.legal_actions();
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::Riichi(_))));
        // With the wall empty there is no declaration to make.
        hand.wall.draw();
        assert!(!hand
            .legal_actions()
            .iter()
            .any(|action| matches!(action, Action::Riichi(_))));
    }

    /// EMA 2025 section 3.4.1: the last discard may be claimed for a win
    /// only, not for a set.
    ///
    /// South holds a pair of the 5 characters East throws, and the 1 and 9
    /// circles to discard after claiming it, so while tiles remain South is
    /// offered the triplet. Thrown as the last discard, the same tile is
    /// offered to nobody and the hand ends in a draw. A hand of the pair
    /// alone would be offered nothing either way, since a claim must leave
    /// a tile to discard, and so could not tell the rule from its absence.
    #[test]
    fn the_last_discard_is_only_open_to_a_win() {
        let five: Tile = "5m".parse().unwrap();
        let east_throws_the_five = |wall_empty: bool| -> Hand {
            let mut hand = fresh();
            if wall_empty {
                while hand.wall.draw().is_some() {}
            }
            hand.players[1].hand = "55m19p".parse().unwrap();
            hand.players[0].hand = "5m".parse().unwrap();
            hand.turn = Wind::East;
            hand.phase = Phase::Act;
            hand.drawn = None;
            hand.discard(five, false);
            hand
        };

        let hand = east_throws_the_five(false);
        assert_eq!(
            hand.legal_calls(),
            vec![(Wind::South, vec![Call::Pon, Call::Pass])],
            "with tiles left South may claim the triplet, and nobody else may claim"
        );

        let hand = east_throws_the_five(true);
        assert!(
            hand.legal_calls().is_empty(),
            "the last discard is offered for no set: {:?}",
            hand.legal_calls()
        );
        assert!(
            matches!(hand.outcome, Some(Outcome::ExhaustiveDraw { .. })),
            "so the hand ends in a draw: {:?}",
            hand.outcome
        );
    }

    /// EMA 2025 section 3.4.2: the noten penalty totals 3,000 points.
    #[test]
    fn the_noten_penalty_totals_three_thousand() {
        let mut hand = fresh();
        // One waiting hand, three not.
        hand.players[0].hand = "123m456m789m11s34p".parse().unwrap();
        for seat in 1..4 {
            hand.players[seat].hand = "19m19p19s1234z".parse().unwrap();
            hand.players[seat].hand.remove("1z".parse().unwrap());
        }
        let before: i32 = hand.players.iter().map(|player| player.score).sum();
        hand.finish_exhaustive();
        let after: i32 = hand.players.iter().map(|player| player.score).sum();
        assert_eq!(before, after, "the table's points are conserved");
        match &hand.outcome {
            Some(Outcome::ExhaustiveDraw { tenpai }) => {
                assert_eq!(tenpai, &[Wind::East]);
                assert_eq!(hand.players[0].score, 25000 + 3000);
                assert_eq!(hand.players[1].score, 25000 - 1000);
            }
            other => panic!("expected an exhaustive draw, got {other:?}"),
        }
    }

    /// EMA 2025 section 3.3.2, with the rulebook's own examples: a claimed
    /// tile may not be turned straight back out, and neither may the tile
    /// from the other side of a claimed sequence. Claim a 4 for 4-5-6 and
    /// the 7 is barred as well; claim the 6 and the 3 is.
    #[test]
    fn swap_calling_is_barred() {
        let mut hand = fresh();
        hand.turn = Wind::South;
        hand.phase = Phase::Act;
        hand.drawn = None;

        // The 4 was claimed to make 4-5-6.
        hand.players[1]
            .melds
            .push(Meld::chii("4m".parse().unwrap(), ClaimedFrom::Left));
        hand.just_claimed = Some("4m".parse().unwrap());
        let forbidden = hand.forbidden_discards();
        assert!(
            forbidden.contains(&"4m".parse().unwrap()),
            "the claimed tile"
        );
        assert!(forbidden.contains(&"7m".parse().unwrap()), "the other side");
        assert!(!forbidden.contains(&"5m".parse().unwrap()));
        assert!(!forbidden.contains(&"1m".parse().unwrap()));

        // The 6 was claimed for the same sequence.
        hand.just_claimed = Some("6m".parse().unwrap());
        let forbidden = hand.forbidden_discards();
        assert!(
            forbidden.contains(&"6m".parse().unwrap()),
            "the claimed tile"
        );
        assert!(forbidden.contains(&"3m".parse().unwrap()), "the other side");

        // The middle tile has no partner on either side.
        hand.just_claimed = Some("5m".parse().unwrap());
        assert_eq!(hand.forbidden_discards(), vec!["5m".parse().unwrap()]);

        // A claimed triplet bars only the tile itself.
        hand.players[1].melds.clear();
        hand.players[1]
            .melds
            .push(Meld::pon("2p".parse().unwrap(), ClaimedFrom::Across));
        hand.just_claimed = Some("2p".parse().unwrap());
        assert_eq!(hand.forbidden_discards(), vec!["2p".parse().unwrap()]);
    }

    /// However the restriction falls, a player must always be left with
    /// something they may discard. A hand of two tiles both barred by the
    /// old reading of the rule used to leave a player with no move at all.
    #[test]
    fn a_player_always_has_a_tile_they_may_discard() {
        let mut hand = fresh();
        hand.turn = Wind::South;
        hand.phase = Phase::Act;
        hand.drawn = None;
        hand.players[1].hand = "99p".parse().unwrap();
        for low in ["1m", "4m", "7m"] {
            hand.players[1]
                .melds
                .push(Meld::chii(low.parse().unwrap(), ClaimedFrom::Left));
        }
        hand.players[1]
            .melds
            .push(Meld::chii("7p".parse().unwrap(), ClaimedFrom::Left));
        hand.just_claimed = Some("7p".parse().unwrap());
        let actions = hand.legal_actions();
        assert!(
            actions
                .iter()
                .any(|action| matches!(action, Action::Discard(_))),
            "the hand holds only 9 circles, which the sequence 7-8-9 must not bar"
        );
    }

    /// EMA 2025 section 3.3.9: a player who declared riichi and passed a
    /// winning discard is furiten "until the end of the hand", so their own
    /// next discard must not clear it.
    #[test]
    fn riichi_furiten_lasts_the_whole_hand() {
        let mut hand = fresh();
        hand.players[1].hand = "123m456m789m11s34p".parse().unwrap();
        hand.players[1].riichi = crate::score::Riichi::Declared;
        hand.players[1].furiten = true;
        hand.players[1].temporary_furiten = true;

        // The declarer takes another turn and discards.
        hand.turn = Wind::South;
        hand.phase = Phase::Act;
        hand.drawn = Some("9p".parse().unwrap());
        hand.players[1].hand.add("9p".parse().unwrap());
        hand.discard("9p".parse().unwrap(), false);
        assert!(
            hand.players[1].furiten,
            "riichi furiten must survive the declarer's own discard"
        );

        // A player who has not declared may leave furiten by changing wait.
        let mut hand = fresh();
        hand.players[2].hand = "123m456m789m11s34p".parse().unwrap();
        hand.players[2].furiten = true;
        hand.players[2].refresh_furiten();
        assert!(!hand.players[2].furiten, "an open hand may leave furiten");
    }

    /// EMA 2025 section 3.3.9: passing a tile that completes the hand makes
    /// a player temporarily furiten even when the hand has no yaku.
    #[test]
    fn passing_a_yakuless_completion_is_still_furiten() {
        let mut hand = fresh();
        // West: an open hand with a terminal sequence, so no yaku at all.
        hand.players[2]
            .melds
            .push(Meld::chii("1m".parse().unwrap(), ClaimedFrom::Left));
        hand.players[2].hand = "456m789p22s34s".parse().unwrap();
        hand.players[0].hand = "5s".parse().unwrap();
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = None;
        hand.discard("5s".parse().unwrap(), false);

        // Nobody is offered the win, because there is no yaku to declare.
        // Nobody could declare, so the window closed on its own.
        assert!(hand.legal_calls().is_empty());
        assert!(
            hand.players[2].temporary_furiten,
            "the hand was completed and passed, so the player is furiten"
        );
    }

    /// EMA 2025 section 3.3.4: a quad may only be declared in a turn where a
    /// tile was drawn, not in one that began with a claim.
    #[test]
    fn no_quad_in_a_turn_that_began_with_a_claim() {
        let mut hand = fresh();
        hand.players[1].hand = "1111m234p567p9s".parse().unwrap();
        hand.turn = Wind::South;
        hand.phase = Phase::Act;

        // Straight after a claim there is no drawn tile, and no quad.
        hand.drawn = None;
        hand.just_claimed = Some("5z".parse().unwrap());
        hand.players[1]
            .melds
            .push(Meld::pon("5z".parse().unwrap(), ClaimedFrom::Left));
        assert!(!hand
            .legal_actions()
            .iter()
            .any(|action| matches!(action, Action::ConcealedKan(_))));

        // After an ordinary draw it is offered again.
        hand.just_claimed = None;
        hand.drawn = Some("9s".parse().unwrap());
        assert!(hand
            .legal_actions()
            .iter()
            .any(|action| matches!(action, Action::ConcealedKan(_))));
    }

    /// EMA 2025 section 3.3.13: a concealed quad may be robbed, but only to
    /// win with Thirteen Orphans.
    #[test]
    fn a_concealed_quad_is_robbable_only_for_thirteen_orphans() {
        let mut hand = fresh();
        // South is waiting on the red dragon for Thirteen Orphans.
        hand.players[1].hand = "119m19p19s123456z".parse().unwrap();
        // West is waiting on it for an ordinary hand, on the pair.
        hand.players[2].hand = "123m456m789m123p7z".parse().unwrap();
        hand.players[0].hand = "7777z".parse().unwrap();
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = Some("7z".parse().unwrap());
        hand.declare_quad("7z".parse().unwrap(), MeldKind::ConcealedKan);

        let offered = hand.legal_calls();
        let south = offered.iter().find(|(seat, _)| *seat == Wind::South);
        let west = offered.iter().find(|(seat, _)| *seat == Wind::West);
        assert!(
            south.is_some_and(|(_, calls)| calls.contains(&Call::Ron)),
            "Thirteen Orphans may rob a concealed quad"
        );
        assert!(
            west.is_none() || !west.unwrap().1.contains(&Call::Ron),
            "an ordinary hand may not"
        );
    }

    /// EMA 2025 sections 3.3.9 and 3.3.13: passing a concealed quad leaves
    /// furiten only on a hand that could have robbed it, thirteen orphans.
    #[test]
    fn passing_a_concealed_quad_is_furiten_only_where_it_could_be_robbed() {
        let mut hand = fresh();
        hand.players[1].hand = "119m19p19s123456z".parse().unwrap();
        hand.players[2].hand = "123m456m789m123p7z".parse().unwrap();
        hand.players[0].hand = "7777z".parse().unwrap();
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = Some("7z".parse().unwrap());
        hand.declare_quad("7z".parse().unwrap(), MeldKind::ConcealedKan);
        assert!(
            matches!(hand.phase, Phase::CallWindow),
            "the quad is offered to be robbed"
        );
        hand.resolve_calls(&[]).unwrap();
        assert!(
            hand.players[1].temporary_furiten,
            "thirteen orphans declined the win it could have taken"
        );
        assert!(
            !hand.players[2].temporary_furiten,
            "an ordinary hand could not have won, so it declined nothing"
        );
    }

    /// EMA 2025 section 3.3.10: if the riichi declaration itself is won on,
    /// the declaration is void and the bet goes back.
    #[test]
    fn a_declaration_that_is_won_on_is_void() {
        let mut hand = fresh();
        hand.players[0].hand = "123m456m789m11s34p".parse().unwrap();
        hand.players[0].hand.add("2p".parse().unwrap());
        hand.players[1].hand = "123m456m789m11s34p".parse().unwrap();
        hand.players[1].riichi = crate::score::Riichi::Declared;
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = Some("2p".parse().unwrap());

        let before = hand.players[0].score;
        hand.act(Action::Riichi("2p".parse().unwrap())).unwrap();
        assert_eq!(hand.players[0].score, before - 1000, "the bet is placed");

        let offered = hand.legal_calls();
        let south = offered.iter().find(|(seat, _)| *seat == Wind::South);
        assert!(south.is_some_and(|(_, calls)| calls.contains(&Call::Ron)));
        hand.resolve_calls(&[(Wind::South, Call::Ron)]).unwrap();
        assert!(!hand.players[0].has_riichi(), "the declaration never stood");
        assert_eq!(hand.riichi_sticks, 0, "no bet was left on the table");

        // The declarer is out exactly the value of the hand they fed, and
        // not a further thousand for a declaration that never stood.
        let paid = match &hand.outcome {
            Some(Outcome::Win { winners, .. }) => winners[0].1.payments.from_discarder as i32,
            other => panic!("expected a win, got {other:?}"),
        };
        assert_eq!(hand.players[0].score, before - paid);
    }

    /// EMA 2025 section 3.3.1: every win on a discard counts, before any set
    /// call; a triplet or a quad comes before a sequence; a pass is nothing.
    #[test]
    fn the_answers_that_take_a_discard_are_the_wins_or_the_first_call_by_priority() {
        let chii = Call::Chii("3m".parse().unwrap());
        let (south, west, north) = (Wind::South, Wind::West, Wind::North);
        assert_eq!(standing_answers(&[]), []);
        assert_eq!(standing_answers(&[(south, Call::Pass)]), []);
        assert_eq!(
            standing_answers(&[(south, chii), (west, Call::Pass)]),
            [(south, chii)]
        );
        assert_eq!(
            standing_answers(&[(south, chii), (west, Call::Pon)]),
            [(west, Call::Pon)]
        );
        assert_eq!(
            standing_answers(&[(south, chii), (west, Call::Kan), (north, Call::Pass)]),
            [(west, Call::Kan)]
        );
        assert_eq!(
            standing_answers(&[(south, Call::Ron), (west, Call::Pon), (north, Call::Ron)]),
            [(south, Call::Ron), (north, Call::Ron)]
        );
    }

    /// EMA 2025 section 3.3.7: whoever feeds the last of three called
    /// dragon sets answers for the Big Three Dragons. On a self-draw they
    /// pay the whole yakuman alone; on another player's discard the two
    /// share it, and only the discarder pays for the counters.
    #[test]
    fn feeding_the_third_dragon_set_carries_the_hand() {
        // South holds two called dragon sets and takes a third from West.
        let mut hand = fresh();
        hand.players[1].melds = vec![
            Meld::pon("5z".parse().unwrap(), ClaimedFrom::Left),
            Meld::pon("6z".parse().unwrap(), ClaimedFrom::Left),
        ];
        hand.players[1].hand = "77z123m456m99p".parse().unwrap();
        assert_eq!(hand.players[1].hand.len(), 10);
        hand.players[2].hand = "7z".parse().unwrap();
        hand.turn = Wind::West;
        hand.phase = Phase::Act;
        hand.drawn = None;
        hand.discard("7z".parse().unwrap(), false);
        hand.resolve_calls(&[(Wind::South, Call::Pon)]).unwrap();
        assert_eq!(
            hand.players[1].liability(),
            (Some(Wind::West), None),
            "West fed the third dragon set"
        );

        // South completes the hand by self-draw. West pays all of it.
        hand.turn = Wind::South;
        hand.phase = Phase::Act;
        // Three called sets leave one set and a pair to hold.
        hand.players[1].hand = "123m9p".parse().unwrap();
        hand.players[1].hand.add("9p".parse().unwrap());
        hand.drawn = Some("9p".parse().unwrap());
        let before: Vec<i32> = hand.players.iter().map(|player| player.score).collect();
        let score = hand
            .would_win(
                Wind::South,
                "9p".parse().unwrap(),
                crate::score::WinBy::SelfDraw,
            )
            .expect("a big three dragons hand");
        assert_eq!(score.limit, Some(crate::score::Limit::Yakuman));
        hand.act(Action::Tsumo).unwrap();

        let gained = hand.players[1].score - before[1];
        assert_eq!(
            hand.players[2].score,
            before[2] - gained,
            "the player who fed the third dragon set pays the whole hand"
        );
        assert_eq!(hand.players[0].score, before[0], "the others pay nothing");
        assert_eq!(hand.players[3].score, before[3], "the others pay nothing");
        assert_eq!(
            hand.players.iter().map(|player| player.score).sum::<i32>(),
            before.iter().sum::<i32>(),
            "points are only moved"
        );
    }

    #[test]
    fn a_later_call_does_not_move_dragon_liability() {
        for self_draw in [false, true] {
            let mut hand = fresh();
            hand.players[0].melds = vec![
                Meld::pon("5z".parse().unwrap(), ClaimedFrom::Left),
                Meld::pon("6z".parse().unwrap(), ClaimedFrom::Across),
            ];
            hand.players[0].hand = "77z44z89m1p".parse().unwrap();
            let before: Vec<i32> = hand.players.iter().map(|player| player.score).collect();

            // South supplies the third dragon; West later supplies an
            // unrelated wind pon and, in the ron case, the winning tile.
            for (from, offered, discarded) in [(Wind::South, "7z", "1p"), (Wind::West, "4z", "8m")]
            {
                hand.players[from.index()].hand = offered.parse().unwrap();
                hand.turn = from;
                hand.phase = Phase::Act;
                hand.drawn = None;
                hand.discard(offered.parse().unwrap(), false);
                hand.resolve_calls(&[(Wind::East, Call::Pon)]).unwrap();
                hand.act(Action::Discard(discarded.parse().unwrap()))
                    .unwrap();
            }
            assert_eq!(hand.players[0].liability(), (Some(Wind::South), None));

            if self_draw {
                hand.turn = Wind::East;
                hand.phase = Phase::Act;
                hand.players[0].hand.add("9m".parse().unwrap());
                hand.drawn = Some("9m".parse().unwrap());
                hand.act(Action::Tsumo).unwrap();
            } else {
                hand.turn = Wind::West;
                hand.phase = Phase::Act;
                hand.players[2].hand = "9m".parse().unwrap();
                hand.discard("9m".parse().unwrap(), false);
                hand.resolve_calls(&[(Wind::East, Call::Ron)]).unwrap();
            }
            let deltas: Vec<i32> = hand
                .players
                .iter()
                .zip(before)
                .map(|(player, score)| player.score - score)
                .collect();
            assert_eq!(
                deltas,
                if self_draw {
                    vec![48000, -48000, 0, 0]
                } else {
                    vec![48000, -24000, -24000, 0]
                }
            );
        }
    }

    /// Everybody's change in points since `before`.
    fn moved(hand: &Hand, before: &[i32; 4]) -> [i32; 4] {
        std::array::from_fn(|index| hand.players[index].score - before[index])
    }

    /// EMA 2025 section 3.3.7 with section 3.3.4: every quad is declared by
    /// calling "kan", so a concealed quad is one of the sets already called,
    /// and whoever feeds the third dragon set on top of it answers for the
    /// hand: alone on a self-draw, and on another player's discard half each
    /// with the discarder, who alone pays the counters.
    #[test]
    fn a_concealed_dragon_quad_counts_among_the_called_sets() {
        let tile = |text: &str| -> Tile { text.parse().unwrap() };
        for self_draw in [true, false] {
            let mut hand = fresh();
            hand.counters = 2;
            // South holds a concealed quad of white and a called triplet of
            // green; West discards red and South takes it.
            hand.players[1].melds = vec![
                Meld::concealed_kan(tile("5z")),
                Meld::pon(tile("6z"), ClaimedFrom::Left),
            ];
            hand.players[1].hand = "77z23m99p5s".parse().unwrap();
            hand.players[2].hand = "7z".parse().unwrap();
            hand.turn = Wind::West;
            hand.phase = Phase::Act;
            hand.drawn = None;
            hand.discard(tile("7z"), false);
            hand.resolve_calls(&[(Wind::South, Call::Pon)]).unwrap();
            assert_eq!(hand.players[1].liability(), (Some(Wind::West), None));

            // South throws 5s and waits on 1m-4m.
            hand.players[1].hand = "23m99p".parse().unwrap();
            let before = hand.scores();
            if self_draw {
                hand.players[1].hand.add(tile("4m"));
                hand.turn = Wind::South;
                hand.phase = Phase::Act;
                hand.drawn = Some(tile("4m"));
                hand.just_claimed = None;
                hand.act(Action::Tsumo).unwrap();
                assert_eq!(moved(&hand, &before), [0, 32600, -32600, 0]);
                let paid = WinShares {
                    winner: Wind::South,
                    shares: [0, 0, 32600, 0],
                    liable: Some(Wind::West),
                };
                assert_eq!(hand.win_shares(), [paid], "West alone pays");
            } else {
                // North deals in: North pays half and the counters.
                hand.players[3].hand = "4m".parse().unwrap();
                hand.turn = Wind::North;
                hand.phase = Phase::Act;
                hand.drawn = None;
                hand.just_claimed = None;
                hand.discard(tile("4m"), false);
                hand.resolve_calls(&[(Wind::South, Call::Ron)]).unwrap();
                assert_eq!(moved(&hand, &before), [0, 32600, -16000, -16600]);
            }
            match &hand.outcome {
                Some(Outcome::Win { winners, .. }) => {
                    assert_eq!(winners[0].1.limit, Some(crate::score::Limit::Yakuman))
                }
                other => panic!("expected a win, got {other:?}"),
            }
        }
    }

    /// When the last dragon set is the player's own concealed quad nobody
    /// fed it, so nobody answers for the hand, and a sequence claimed after
    /// it cannot make its feeder answer either.
    #[test]
    fn a_hand_completed_by_its_own_concealed_quad_answers_to_nobody() {
        let tile = |text: &str| -> Tile { text.parse().unwrap() };
        let mut hand = fresh();
        hand.players[1].melds = vec![
            Meld::pon(tile("5z"), ClaimedFrom::Left),
            Meld::pon(tile("6z"), ClaimedFrom::Across),
        ];
        hand.players[1].hand = "7777z23m9p5s".parse().unwrap();
        hand.turn = Wind::South;
        hand.phase = Phase::Act;
        hand.drawn = Some(tile("7z"));
        hand.just_claimed = None;
        hand.act(Action::ConcealedKan(tile("7z"))).unwrap();
        assert_eq!(hand.players[1].melds.len(), 3);
        assert_eq!(hand.players[1].liability(), (None, None));

        // South throws what the quad drew and later takes East's 4m for 2-3-4m.
        hand.players[1].hand = "23m9p5s".parse().unwrap();
        hand.players[0].hand = "4m".parse().unwrap();
        hand.turn = Wind::East;
        hand.phase = Phase::Act;
        hand.drawn = None;
        hand.just_claimed = None;
        hand.discard(tile("4m"), false);
        hand.resolve_calls(&[(Wind::South, Call::Chii(tile("2m")))])
            .unwrap();
        assert_eq!(hand.players[1].melds.len(), 4);
        assert_eq!(
            hand.players[1].liability(),
            (None, None),
            "a sequence claimed after the last dragon set names nobody"
        );

        // South throws 5s and draws the second 9p: an ordinary self-draw.
        hand.players[1].hand = "99p".parse().unwrap();
        hand.turn = Wind::South;
        hand.phase = Phase::Act;
        hand.drawn = Some(tile("9p"));
        hand.just_claimed = None;
        let before = hand.scores();
        hand.act(Action::Tsumo).unwrap();
        assert_eq!(moved(&hand, &before), [-16000, 32000, -8000, -8000]);
    }

    /// The same for Big Four Winds, and a triplet extended to a quad
    /// afterwards is no new feed: the liability stays where it was.
    #[test]
    fn a_concealed_wind_quad_counts_among_the_called_sets() {
        let tile = |text: &str| -> Tile { text.parse().unwrap() };
        let mut hand = fresh();
        hand.players[1].melds = vec![
            Meld::concealed_kan(tile("1z")),
            Meld::pon(tile("2z"), ClaimedFrom::Left),
            Meld::pon(tile("3z"), ClaimedFrom::Across),
        ];
        hand.players[1].hand = "44z9p5s".parse().unwrap();
        hand.players[2].hand = "4z".parse().unwrap();
        hand.turn = Wind::West;
        hand.phase = Phase::Act;
        hand.drawn = None;
        hand.discard(tile("4z"), false);
        hand.resolve_calls(&[(Wind::South, Call::Pon)]).unwrap();
        assert_eq!(hand.players[1].liability(), (None, Some(Wind::West)));

        // South throws 5s, later draws the last south wind and extends.
        hand.players[1].hand = "2z9p".parse().unwrap();
        hand.turn = Wind::South;
        hand.phase = Phase::Act;
        hand.drawn = Some(tile("2z"));
        hand.just_claimed = None;
        hand.act(Action::ExtendedKan(tile("2z"))).unwrap();
        if hand.phase == Phase::CallWindow {
            hand.resolve_calls(&[]).unwrap();
        }
        assert_eq!(hand.players[1].liability(), (None, Some(Wind::West)));

        hand.players[1].hand = "99p".parse().unwrap();
        hand.turn = Wind::South;
        hand.phase = Phase::Act;
        hand.drawn = Some(tile("9p"));
        hand.just_claimed = None;
        let before = hand.scores();
        hand.act(Action::Tsumo).unwrap();
        let moved = moved(&hand, &before);
        assert!(moved[1] >= 32000, "a yakuman: {moved:?}");
        assert_eq!(moved, [0, moved[1], -moved[1], 0], "West pays it all");
    }

    #[test]
    fn a_whole_hand_can_be_played_out() {
        let mut hand = fresh();
        let mut guard = 0;
        while !matches!(hand.phase, Phase::Over) {
            guard += 1;
            assert!(guard < 400, "a hand should end well before this");
            match hand.phase {
                Phase::Draw => {
                    let _ = hand.draw();
                }
                Phase::Act => {
                    // Always discard the drawn tile, or the first tile held.
                    let actions = hand.legal_actions();
                    let discard = actions
                        .iter()
                        .find_map(|action| match action {
                            Action::Discard(tile) => Some(*tile),
                            _ => None,
                        })
                        .expect("a player can always discard");
                    hand.act(Action::Discard(discard)).unwrap();
                }
                Phase::CallWindow => {
                    hand.resolve_calls(&[]).unwrap();
                }
                Phase::Over => break,
            }
        }
        assert!(hand.outcome.is_some());
        let total: i32 = hand.players.iter().map(|player| player.score).sum();
        assert_eq!(total, 100_000, "points are conserved across a hand");
    }
}
