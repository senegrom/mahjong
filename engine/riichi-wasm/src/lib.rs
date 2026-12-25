//! WebAssembly bindings: the same rules engine the training runs on, in the
//! browser.
//!
//! A game played in the page, in Play or Watch, is one object, [`Game`],
//! which owns a table and the hand in progress and hands out plain data: a
//! view of the table from one seat, the actions that seat may take, and the
//! result of taking one. Nothing about the rules of such a game lives on the
//! JavaScript side, so the game a person plays and the game the opponents
//! were trained on cannot drift apart.
//!
//! A table typed in rather than played has three more: `PhysicalAnalysis`,
//! which validates a position entered by hand and advises on it,
//! `settle_physical`, which scores the hand's end, and `physical_standings`,
//! which places the players at the game's end. The guided game that records
//! such a table checks a few rules itself as it goes, among them
//! swap-calling, the riichi preconditions and the kan limit.

// Mortal's crate is packaged as `libriichi` but its library is named
// `riichi`, which is the name Rust sees it by.
use riichi::consts::obs_shape;
use riichi::mjai::Event as MortalEvent;
use riichi::state::PlayerState as MortalState;
use riichi_core::bot::{Bot, Style};
use riichi_core::encoding::{self, ACTIONS};
use riichi_core::game::{Action, Call, Hand, Outcome, Phase};
use riichi_core::review;
use riichi_core::rng::Rng;
use riichi_core::table::Table;
use riichi_core::tile::Tile;
use riichi_core::Wind;
use serde::Serialize;
use wasm_bindgen::prelude::*;

/// Which of Mortal's observations the networks are trained on.
const MORTAL_VERSION: u32 = 4;

/// Mortal's moves: thirty-four discards, three red fives, then the rest.
const MORTAL_ACTIONS: usize = riichi::consts::ACTION_SPACE;
const MORTAL_REACH: usize = 37;
const MORTAL_CHI_LOW: usize = 38;
const MORTAL_CHI_MID: usize = 39;
const MORTAL_CHI_HIGH: usize = 40;
const MORTAL_PON: usize = 41;
const MORTAL_KAN: usize = 42;
const MORTAL_AGARI: usize = 43;
const MORTAL_PASS: usize = 45;

/// The tile one of Mortal's discards names, as one of our thirty-four
/// kinds, or nothing where the move is not a plain discard.
///
/// Mortal's three red fives (34 to 36) name nothing: our rules have no red
/// fives, so the mask never opens them and no answer is read from them.
/// Opened as aliases of the plain fives, they split a five's weight in two
/// and let the network pick a move whose value it was never trained on.
fn mortal_discard(action: usize) -> Option<usize> {
    (action < 34).then_some(action)
}

/// Our moves that one of Mortal's could mean, best first.
///
/// The same table as `meanings` in `neural/zoo.py`, which is what the
/// network was trained through; the two must not drift. A red five and an
/// abortive draw mean nothing here, our rules offering neither.
fn meanings(action: usize) -> Vec<usize> {
    if let Some(tile) = mortal_discard(action) {
        return vec![encoding::DISCARD + tile];
    }
    match action {
        // Which tile the riichi discards is a second question.
        MORTAL_REACH => (encoding::RIICHI_DISCARD..encoding::TSUMO).collect(),
        // The names cross over: Mortal's low chi has the claimed tile
        // lowest in the sequence, and ours calls that one high.
        MORTAL_CHI_LOW => vec![encoding::CHII_HIGH],
        MORTAL_CHI_MID => vec![encoding::CHII_MIDDLE],
        MORTAL_CHI_HIGH => vec![encoding::CHII_LOW],
        MORTAL_PON => vec![encoding::PON],
        MORTAL_KAN => vec![
            encoding::CLAIMED_KAN,
            encoding::CONCEALED_KAN,
            encoding::EXTENDED_KAN,
        ],
        MORTAL_AGARI => vec![encoding::TSUMO, encoding::RON],
        MORTAL_PASS => vec![encoding::PASS],
        _ => Vec::new(),
    }
}

mod analysis;
mod last_hand;
#[path = "mortal_log.rs"]
mod mortal_log;
#[cfg(test)]
mod mortal_planes_digest;
mod yaku_view;

/// Which of Mortal's moves our rules allow that seat, and, once a reach is
/// declared, only the tiles it may discard.
///
/// Our rules decide, not Mortal's: the two do not agree about a late reach,
/// and the game being played is ours. That includes the pass a seat may make
/// on a discard it cannot claim, which Mortal is never asked about but which
/// a guided or physical table asks for at every discard.
pub(crate) fn mortal_mask_of(hand: &Hand, seat: Wind, after_reach: bool) -> Vec<bool> {
    let ours = analysis::legal_moves(hand, seat);
    let mut theirs = vec![false; MORTAL_ACTIONS];
    if after_reach {
        theirs[..34]
            .copy_from_slice(&ours[encoding::RIICHI_DISCARD..encoding::RIICHI_DISCARD + 34]);
        return theirs;
    }
    for (action, allowed) in theirs.iter_mut().enumerate() {
        *allowed = meanings(action).into_iter().any(|index| ours[index]);
    }
    theirs
}

/// Our move that one of Mortal's means for that seat, where it means one the
/// seat may make. With `after_reach` the answer is the tile a declaration
/// discards, which is a riichi rather than a plain discard.
fn move_from_mortal(hand: &Hand, seat: Wind, action: usize, after_reach: bool) -> Option<usize> {
    let ours = analysis::legal_moves(hand, seat);
    if after_reach {
        let index = encoding::RIICHI_DISCARD + mortal_discard(action)?;
        return ours[index].then_some(index);
    }
    meanings(action).into_iter().find(|index| ours[*index])
}

/// The same for the page, which reads -1 where the move means nothing the
/// seat may do.
pub(crate) fn action_from_mortal(hand: &Hand, seat: Wind, action: usize, after_reach: bool) -> i32 {
    move_from_mortal(hand, seat, action, after_reach).map_or(-1, |index| index as i32)
}

/// The other way: which of Mortal's moves one of ours is, so a page showing
/// weights against our choices can find the right one. Every riichi discard
/// is the one reach.
pub(crate) fn mortal_action_for(ours: usize) -> i32 {
    if ours >= ACTIONS {
        return -1;
    }
    (0..MORTAL_ACTIONS)
        .find(|action| meanings(*action).contains(&ours))
        .map_or(-1, |action| action as i32)
}

/// Whether that seat may declare a reach at all.
///
/// Asked before one is put to Mortal's state: telling it about a reach that
/// is not legal there does not return an error, it panics, and a panic
/// leaves the whole game unusable behind it.
pub(crate) fn may_reach_from(hand: &Hand, seat: Wind) -> bool {
    analysis::legal_moves(hand, seat)[encoding::RIICHI_DISCARD..encoding::TSUMO]
        .iter()
        .any(|allowed| *allowed)
}

/// One of the lines Mortal is told, as Mortal reads it, or nothing where it
/// cannot read it. With `renamed` it is the line of the renamed game, every
/// character named as the circle of its number and every circle as the
/// character: Mortal's own augmentation (`Event::augment`), which
/// `neural/suits.py` measured its renamed game against. Under our rules the
/// two suits are interchangeable, so the renamed game is another game played
/// the same way, and Trained AI asks a question it hesitates over of both.
pub(crate) fn read_event(json: &str, renamed: bool) -> Option<MortalEvent> {
    let mut event = serde_json::from_str::<MortalEvent>(json).ok()?;
    if renamed {
        event.augment();
    }
    Some(event)
}

/// Tells Mortal's four states the events they have not been told, renamed
/// for the renamed game's. Every seat is told everything, as the training
/// side does it: a state that misses an event is wrong from then on. A line
/// Mortal cannot read, which only an event the two engines no longer share
/// would be, is told to none of the four.
fn catch_up(states: &mut [MortalState], events: &[String], told: &mut usize, renamed: bool) {
    for json in &events[*told..] {
        if let Some(event) = read_event(json, renamed) {
            for state in states.iter_mut() {
                let _ = state.update(&event);
            }
        }
    }
    *told = events.len();
}

/// What Mortal's encoder answers for `player` from its state, flattened row
/// by row, and with `after_reach` once that player has declared a reach.
///
/// A declared reach is put to a copy, never to the state itself: the real
/// declaration arrives later through the engine's own log, and telling it
/// twice would describe a game nobody is playing. This is how the training
/// side asks the second question too.
fn planes_of(state: &MortalState, player: usize, after_reach: bool) -> Vec<f32> {
    let state = if after_reach {
        let mut preview = state.clone();
        let _ = preview.update(&MortalEvent::Reach {
            actor: player as u8,
        });
        std::borrow::Cow::Owned(preview)
    } else {
        std::borrow::Cow::Borrowed(state)
    };
    let (observation, _mask) = state.encode_obs(MORTAL_VERSION, false);
    observation.iter().copied().collect()
}

/// One tile in a discard row, as the interface needs it.
#[derive(Serialize)]
pub struct DiscardView {
    /// The tile, as `"3p"`.
    pub tile: String,
    /// Whether it was the tile just drawn.
    pub drawn: bool,
    /// Whether it was turned sideways for a riichi declaration.
    pub riichi: bool,
    /// Whether somebody claimed it.
    pub claimed: bool,
}

/// A called set in front of a player.
#[derive(Serialize)]
pub struct MeldView {
    /// `"chii"`, `"pon"`, `"claimed-kan"`, `"extended-kan"` or `"concealed-kan"`.
    pub kind: String,
    /// The tiles of the set, in order.
    pub tiles: Vec<String>,
    /// Which side the claimed tile came from: `"left"`, `"across"`, `"right"`
    /// or `"self"` for a concealed quad.
    pub from: String,
    /// The actual claimed tile, retained by the event log (not necessarily the lowest).
    pub claimed_tile: Option<String>,
}

/// One player, as the person at the table can see them.
#[derive(Serialize)]
pub struct SeatView {
    /// Stable person identity, independent of the changing seat wind.
    pub player: usize,
    /// "human", "beginner", "club" or "neural" for this person.
    pub controller: String,
    /// The seat wind: `"east"`, `"south"`, `"west"` or `"north"`.
    pub seat: String,
    /// How many tiles are in hand.
    pub hand_size: usize,
    /// The concealed tiles, but only for the seat the view belongs to.
    /// The tile just drawn is not among them; it is kept apart below.
    pub hand: Vec<String>,
    /// The tile just drawn, held apart as it would be at the table.
    pub drawn: Option<String>,
    /// Called sets, which everyone can see.
    pub melds: Vec<MeldView>,
    /// The discard row.
    pub discards: Vec<DiscardView>,
    /// Points.
    pub score: i32,
    /// Whether this player has declared riichi.
    pub riichi: bool,
    /// Whether it is this player's turn.
    pub turn: bool,
}

/// Everything the interface needs to draw the table.
#[derive(Serialize)]
pub struct TableView {
    /// The round wind.
    pub round: String,
    /// Hand number within the round (East 1 through South 4).
    pub kyoku: u8,
    /// Completed hands, including dealer repeats.
    pub hands_played: usize,
    /// Counters on the table.
    pub counters: u32,
    /// Riichi bets on the table.
    pub riichi_sticks: u32,
    /// Tiles left to draw.
    pub wall: usize,
    /// The dora indicators face up.
    pub dora_indicators: Vec<String>,
    /// The four seats, starting with the viewer's own.
    pub seats: Vec<SeatView>,
    /// Where the hand is: `"draw"`, `"act"`, `"call"` or `"over"`.
    pub phase: String,
    /// The tile awaiting claims, if any.
    pub pending_discard: Option<String>,
    /// The seat that offered the pending tile.
    pub pending_from: Option<String>,
    /// Global dora types, once per indicator; repeated entries mean extra han.
    /// Unlike `dora`, this does not depend on the viewer holding any copies.
    pub dora_types: Vec<String>,
    /// How the hand ended, once it has.
    pub outcome: Option<OutcomeView>,
    /// The viewer's waits, when the hand is waiting.
    pub waits: Vec<String>,
    /// How many of each wait nobody can see yet, in the same order. A wait
    /// on a tile three of which are already on the table is a much thinner
    /// hand than the number of waits alone suggests.
    pub waits_left: Vec<u8>,
    /// The viewer's tiles that are dora, each worth a han.
    pub dora: Vec<String>,
    /// How many changes the viewer's hand is from complete.
    pub shanten: i32,
    /// Whether the viewer may not win by discard.
    pub furiten: bool,
    /// Tiles that cannot deal into anybody who has declared riichi: their
    /// own discards, and whatever passed after they declared. Empty while
    /// nobody has declared (EMA 2025 section 3.3.9).
    pub safe: Vec<String>,
}

/// Waiting tiles after a proposed legal discard, without applying it.
#[derive(Serialize)]
pub struct DiscardHint {
    /// Distance of the resulting hand from a wait.
    pub shanten: i32,
    /// Tiles completing that exact resulting shape.
    pub waits: Vec<String>,
    /// Unseen copies of each wait, in the same order.
    pub waits_left: Vec<u8>,
}

/// A hand that won, with the working shown.
#[derive(Serialize)]
pub struct WinView {
    /// The winner's seat.
    pub seat: String,
    /// Whether it was won by discard or by self-draw.
    pub by: String,
    /// Who let the tile go, when it was not self-drawn.
    pub from: Option<String>,
    /// The winner's concealed tiles, without the winning tile.
    pub hand: Vec<String>,
    /// Their called sets.
    pub melds: Vec<MeldView>,
    /// The tile that completed the hand, shown apart from it.
    pub winning_tile: String,
    /// The yaku, each with the han it was worth here.
    pub yaku: Vec<YakuView>,
    /// The scorer's chosen groups and exact displayed tile locations.
    pub scoring: Option<yaku_view::ScoringView>,
    /// Han in total, dora included.
    pub han: u8,
    /// How many of those han came from dora.
    pub dora: u8,
    /// This winner's dora types, including ura-dora when riichi applies.
    pub dora_types: Vec<String>,
    /// Face-up indicators used to score this winner, including kan indicators.
    pub dora_indicators: Vec<String>,
    /// Revealed only for a riichi winner after the hand has ended.
    pub ura_indicators: Vec<String>,
    /// The ura-dora portion of `dora`; zero for yakuman, where dora do not score.
    pub ura_dora: u8,
    /// Minipoints.
    pub fu: u32,
    /// The limit reached, if any.
    pub limit: Option<String>,
    /// What the hand is worth, said the way a table would say it.
    pub payment: String,
    /// The same as numbers, which the page writes its headline from rather
    /// than reading them back out of the sentence.
    pub payments: PaymentsView,
    /// Riichi bets the winner also collected, which is why the points moved
    /// by more than the hand was worth.
    pub bets: i32,
}

/// What a winning hand is worth, as the payments that settle it: counters
/// included and riichi bets not, as in the rules engine's own `Payments`.
#[derive(Serialize)]
pub struct PaymentsView {
    /// Everything the winner receives for the hand.
    pub total: u32,
    /// On a self-draw, what the dealer pays: zero when the winner is the
    /// dealer, and on a win by discard, which the discarder pays alone.
    pub from_dealer: u32,
    /// On a self-draw, what each non-dealer pays; zero on a win by discard.
    pub from_each_other: u32,
}

/// One yaku and its han.
#[derive(Serialize)]
pub struct YakuView {
    /// Stable scoring identity, including the specific dragon where relevant.
    pub id: String,
    /// The actual tile for a dragon/seat/round value triplet.
    pub tile: Option<String>,
    /// Its name.
    pub name: String,
    /// The han it was worth in this hand.
    pub han: u8,
}

/// How a hand ended.
#[derive(Serialize)]
pub struct OutcomeView {
    /// `"win"` or `"draw"`.
    pub kind: String,
    /// A one-line summary.
    pub line: String,
    /// The winning hands, of which there may be more than one.
    pub wins: Vec<WinView>,
    /// At an exhaustive draw, the seats that were waiting.
    pub tenpai: Vec<String>,
    /// What each seat gained or lost over the hand, in the view's own seat
    /// order, so the first entry is always the player's.
    pub changes: Vec<i32>,
}

/// Who paid one winner, for the page to say.
#[derive(Serialize)]
pub struct WinPayersView {
    /// Each player who paid, from East round, and how much: counters
    /// included, riichi bets not.
    pub payers: Vec<PayerView>,
    /// The seat among them that paid because it had fed the winner's Big
    /// Three Dragons or Big Four Winds (EMA section 3.3.7).
    pub liable: Option<String>,
}

/// One player's payment.
#[derive(Serialize)]
pub struct PayerView {
    pub seat: String,
    pub points: i32,
}

/// A hand laid open at an exhaustive draw (EMA section 3.4.2).
#[derive(Serialize)]
pub struct TenpaiHandView {
    /// The seat whose hand it is.
    pub seat: String,
    /// The concealed tiles, in order.
    pub hand: Vec<String>,
    /// The called sets beside them.
    pub melds: Vec<MeldView>,
    /// What the hand was waiting on.
    pub waits: Vec<String>,
}

/// Where one player finished.
#[derive(Serialize)]
pub struct StandingView {
    /// Stable player identity, independent of seat wind and tied place.
    pub player: usize,
    /// Whether another player shares this finishing place.
    pub tied: bool,
    /// First to fourth.
    pub place: usize,
    /// The seat they hold in the last hand, which is what the table shows.
    pub seat: String,
    /// Points at the table when the game ended, without the riichi bets
    /// still on the table.
    pub score: i32,
    /// The winner bonus their place earned, or the penalty it cost, plus,
    /// for the leader, the riichi bets still on the table, split on a tie for
    /// the lead (EMA 3.7.1). It is `total` less the points over the return
    /// score, which is how the page's Bonus column shows it.
    pub uma: i32,
    /// What the game was worth to them: points less the return score, plus
    /// `uma`.
    pub total: i32,
    /// Whether this is the person playing.
    pub you: bool,
}

/// One decision of the player's, looked at again after the hand.
#[derive(Serialize)]
pub struct NoteView {
    /// Which discard of the hand this was, counting from one.
    pub turn: u32,
    /// What the player did, in words.
    pub played: String,
    /// The structured action kind, for matching a trained policy choice.
    pub played_kind: String,
    /// The move's tile, including a sequence's lowest tile for chii.
    pub played_tile: Option<String>,
    /// The offered tile and its source for a response decision.
    pub call_tile: Option<String>,
    pub call_from: Option<String>,
    /// What the adviser would have done.
    pub advised: String,
    /// The tile that would have discarded.
    pub advised_tile: Option<String>,
    /// Whether the two are the same.
    pub agreed: bool,
    /// Distance after a turn action; absent for calls awaiting a discard/draw,
    /// and, with the three after it, where the moves leave nothing to compare
    /// (`Reason::compares`).
    pub shanten_played: Option<i32>,
    /// The same after the advised move.
    pub shanten_advised: Option<i32>,
    /// Tiles still out there that would improve the hand, after each move.
    pub acceptance_played: Option<u32>,
    /// The same after the advised move.
    pub acceptance_advised: Option<u32>,
    /// How exposed each tile was: `quiet`, `safe` or `live`.
    pub danger_played: String,
    /// The same for the advised tile.
    pub danger_advised: String,
    /// How many han the tile played was worth as dora.
    pub dora_played: u8,
    /// The same for the advised tile.
    pub dora_advised: u8,
    /// Dora types at this decision, not at the end of the hand.
    pub dora_types: Vec<String>,
    /// Why they differ, in words.
    pub reason: String,
}

/// The numbers a note gives the move played, for any one turn move.
#[derive(Serialize, Debug, PartialEq, Eq)]
pub struct MeasureView {
    /// Distance after the move, where zero is waiting and minus one is
    /// complete.
    pub shanten: i32,
    /// Unseen tiles that would improve the hand after the move.
    pub acceptance: u32,
    /// How exposed the tile was: `quiet`, `safe` or `live`.
    pub danger: String,
    /// How many han the tile was worth as dora.
    pub dora: u8,
}

/// One player's concealed tiles at a recorded decision: what the table hid
/// from the player then, which a review shows once the hand is over.
#[derive(Serialize, Debug, PartialEq, Eq)]
pub struct HiddenHandView {
    /// The seat wind: `"east"`, `"south"`, `"west"` or `"north"`.
    pub seat: String,
    /// Stable person identity, as the view's seats give it.
    pub player: usize,
    /// The concealed tiles, sorted, without the tile just drawn.
    pub hand: Vec<String>,
    /// The tile just drawn, held apart, while it is this seat's turn.
    pub drawn: Option<String>,
}

/// One thing the player may do. A saved match is compared with these word
/// for word, as with the view, when it is restored: a word changed here, or
/// a field added, refuses every match saved at such a move.
#[derive(Serialize)]
pub struct ActionView {
    /// `"discard"`, `"riichi"`, `"tsumo"`, `"concealed-kan"`, `"extended-kan"`,
    /// `"ron"`, `"pon"`, `"kan"`, `"chii"` or `"pass"`.
    pub kind: String,
    /// The tile the action concerns, where there is one.
    pub tile: Option<String>,
    /// A label the interface can show.
    pub label: String,
}

/// Controllers belong to people, not to changing seat winds. A neural
/// player's built-in bot is kept at Club strength for explicit recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Controller {
    Beginner,
    Club,
    Neural,
}

impl Controller {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "beginner" => Some(Self::Beginner),
            "club" => Some(Self::Club),
            "neural" => Some(Self::Neural),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Beginner => "beginner",
            Self::Club => "club",
            Self::Neural => "neural",
        }
    }

    fn style(self) -> Style {
        match self {
            Self::Beginner => Style::beginner(),
            _ => Style::club(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ReviewedMove {
    Action(Action),
    Call(Call),
}

struct RecordedDecision {
    position: Hand,
    seat: Wind,
    played: ReviewedMove,
    /// How much of the run of events had happened, so Mortal's reading of
    /// this position can be rebuilt exactly rather than approximately.
    told: usize,
    /// Where in that run the decision's hand began, at its deal, which is
    /// where a review starts rebuilding it.
    began: usize,
}

/// What Mortal's encoder answers for one person, flattened row by row.
///
/// Kept apart from the exported methods because the states are only ever
/// read after `tell_mortal`, or `tell_renamed` for the renamed game: one that
/// has not been told about the moves just played would encode a position
/// nobody is in.
impl Game {
    fn pending_reach_for(&self, seat: Wind) -> bool {
        self.mortal_awaiting_riichi
            == Some((self.hand_seating[seat.index()], self.hand.discards_made))
    }

    /// With `renamed`, read from the renamed game's four.
    fn mortal_planes(&self, player: usize, after_reach: bool, renamed: bool) -> Vec<f32> {
        let states = if renamed {
            &self.mortal_renamed
        } else {
            &self.mortal
        };
        planes_of(&states[player], player, after_reach)
    }

    /// Writes down everything that has happened since the last writing, as
    /// Mortal is told it. A move does no more than this: only a question put
    /// to a network reads Mortal's states, and a table of the built-in
    /// players asks none.
    fn record_events(&mut self) {
        if self.mortal_events.is_empty() {
            let names = std::array::from_fn(|player| format!("player {player}"));
            let opening = riichi_core::mjai::Event::StartGame { names };
            self.mortal_events.push(opening.to_json([0, 1, 2, 3]));
        }
        if self.mortal_logged == 0 {
            // Nothing of the hand has been written yet, so the next event is
            // its deal.
            self.mortal_began = self.mortal_events.len();
        }
        let seating = self.hand_seating;
        let fresh = self.hand.log[self.mortal_logged..].iter();
        self.mortal_events
            .extend(fresh.map(|event| event.to_json(seating)));
        self.mortal_logged = self.hand.log.len();
    }

    /// Brings Mortal's four states up to date for a question. The first one
    /// asked, of a restored match too, catches them up in one pass.
    fn tell_mortal(&mut self) {
        self.record_events();
        catch_up(
            &mut self.mortal,
            &self.mortal_events,
            &mut self.mortal_told,
            false,
        );
    }

    /// The same for the renamed game's four, which only a renamed view asks.
    fn tell_renamed(&mut self) {
        self.record_events();
        catch_up(
            &mut self.mortal_renamed,
            &self.mortal_events,
            &mut self.renamed_told,
            true,
        );
    }

    /// Mortal's reading of a position the player decided from, rebuilt by
    /// replaying the events that had happened by then, and with `renamed`
    /// the renamed game's reading of it. Only the game's opening and the
    /// decision's own hand are replayed: a deal sets afresh everything
    /// Mortal reads, so the hands before it change nothing, and replaying
    /// them made a review of South 4 replay the whole game at every
    /// decision.
    fn mortal_planes_at(
        &self,
        decision: &RecordedDecision,
        after_reach: bool,
        renamed: bool,
    ) -> Vec<f32> {
        let told = decision.told.min(self.mortal_events.len());
        let began = decision.began.min(told);
        let player = self.hand_seating[decision.seat.index()];
        let mut state = MortalState::new(player as u8);
        let opening = &self.mortal_events[..began.min(1)];
        for json in opening.iter().chain(&self.mortal_events[began..told]) {
            if let Some(event) = read_event(json, renamed) {
                let _ = state.update(&event);
            }
        }
        planes_of(&state, player, after_reach)
    }
}

/// A game against three independently assigned opponents.
#[wasm_bindgen]
pub struct Game {
    table: Table,
    hand: Hand,
    rng: Rng,
    bots: Vec<Bot>,
    /// Which of the four people at the table is the person playing. The
    /// seats move between hands; this does not.
    player: usize,
    seat: Wind,
    /// Mapping belonging to the retained hand, including after match settlement.
    hand_seating: [usize; 4],
    log: Vec<String>,
    /// Mortal's own reading of the table, one for each of the four people,
    /// brought up to date from the events below when a question is asked
    /// (`tell_mortal`). A network trained on Mortal's planes is encoded from
    /// these.
    mortal: Vec<MortalState>,
    /// How many of `mortal_events` they have been told.
    mortal_told: usize,
    /// Every event of the whole game, in the order Mortal is told them.
    /// Kept so a review can rebuild any position the player decided from.
    mortal_events: Vec<String>,
    /// How much of the hand's log is in them.
    mortal_logged: usize,
    /// Where the hand being played begins in `mortal_events`, at its deal.
    mortal_began: usize,
    /// Mortal's reading of the renamed game, characters and circles trading
    /// names, one for each of the four people: the second view Trained AI
    /// asks of a question it hesitates over. Fed the same events as
    /// `mortal`, each renamed (`read_event`), but only when a renamed view
    /// is asked, by `tell_renamed`.
    mortal_renamed: Vec<MortalState>,
    /// How many of `mortal_events` the renamed four have been told.
    renamed_told: usize,
    /// Every hand this game has finished, oldest first, each as the mjai
    /// lines `log` wrote for it under the seating it was dealt with. Kept so
    /// the whole game can be saved as one log. A saved match is replayed
    /// from its first deal, so a restored game has every hand here again.
    finished_hands: Vec<String>,
    /// Whether a reach has been declared and the tile it discards is still
    /// to be named. The declaration is not played until the tile is known,
    /// our engine taking the two as one move.
    mortal_awaiting_riichi: Option<(usize, u32)>,
    /// The position before each of the player's own decisions, with what
    /// they did from it, which is all a review needs.
    decisions: Vec<RecordedDecision>,
    /// Whether the opponents are answered from outside, which is what a
    /// trained network needs: it runs in the page, not in the engine.
    external: bool,
    /// Indexed by stable player identity, never by wind or drawing position.
    controllers: [Controller; 4],
    /// Seats that still owe an answer to the claim on the table.
    asking: Vec<Wind>,
    /// Answers gathered so far in this claim window.
    gathered: Vec<(Wind, Call)>,
}

#[wasm_bindgen]
impl Game {
    /// Starts a game against opponents of the named strength: `"beginner"`
    /// presses on regardless and is loose about which tile goes, `"club"`
    /// counts its tiles and folds against a declared riichi.
    ///
    /// Which seat the player begins in is drawn by lot, as the players would
    /// draw wind tiles for it (EMA 2025 section 2.3).
    #[wasm_bindgen(constructor)]
    pub fn new(seed: f64, difficulty: Option<String>) -> Game {
        let seed = seed as u64;
        let controller = difficulty
            .as_deref()
            .and_then(Controller::parse)
            .unwrap_or(Controller::Club);
        let external = controller == Controller::Neural;
        let style = controller.style();
        let table = Table::new();
        let mut rng = Rng::from_seed(seed);
        let player = rng.below(4);
        let hand = table.deal(&mut rng);
        let seat = table.seat_of(player);
        let hand_seating = table.seating();
        Game {
            table,
            hand,
            rng,
            bots: (0..4)
                .map(|index| Bot::with_style(seed.wrapping_add(index), style))
                .collect(),
            player,
            seat,
            hand_seating,
            log: Vec::new(),
            mortal: (0..4)
                .map(|player| MortalState::new(player as u8))
                .collect(),
            mortal_told: 0,
            mortal_events: Vec::new(),
            mortal_logged: 0,
            mortal_began: 0,
            mortal_renamed: (0..4)
                .map(|player| MortalState::new(player as u8))
                .collect(),
            renamed_told: 0,
            finished_hands: Vec::new(),
            mortal_awaiting_riichi: None,
            decisions: Vec::new(),
            external,
            controllers: [controller; 4],
            asking: Vec::new(),
            gathered: Vec::new(),
        }
    }

    /// Creates a custom table. The order is right, opposite, left relative
    /// to the human, and those people retain their controllers all match.
    /// No extra random draws: a uniform assignment exactly matches `new`.
    pub fn with_opponents(
        seed: f64,
        right: &str,
        across: &str,
        left: &str,
    ) -> Result<Game, JsValue> {
        let mut assigned = [Controller::Club; 3];
        for (index, name) in [right, across, left].iter().enumerate() {
            assigned[index] = Controller::parse(name)
                .ok_or_else(|| JsValue::from_str("invalid opponent type"))?;
        }
        let mut game = Game::new(seed, Some("club".into()));
        for (index, controller) in assigned.iter().enumerate() {
            let who = (game.player + index + 1) % 4;
            game.controllers[who] = *controller;
            game.bots[who] =
                Bot::with_style((seed as u64).wrapping_add(who as u64), controller.style());
        }
        game.refresh_external();
        Ok(game)
    }

    /// Goes on with Club as it played until 24 December 2026, for a match
    /// saved by then. Its Club players' moves are not in the save but played
    /// again from the seed, so they have to be the ones they made, and the
    /// match ends with the players it began with.
    pub fn play_former_club(&mut self) {
        for (bot, controller) in self.bots.iter_mut().zip(self.controllers) {
            if controller != Controller::Beginner {
                bot.style = Style::yardstick();
            }
        }
    }

    /// Stable identity of the trained opponent currently owing an answer.
    pub fn opponent_player(&self) -> Option<usize> {
        self.opponent_owing()
            .map(|seat| self.hand_seating[seat.index()])
    }

    /// Whether an opponent owes a decision that the page must answer.
    pub fn needs_opponent_move(&self) -> bool {
        self.external && self.opponent_owing().is_some()
    }

    /// The observation for the opponent who owes a decision, as Mortal
    /// builds it: 1012 planes over the tile kinds, that seat's own view. The
    /// moves it is asked about are still our engine's, and
    /// `opponent_mask_mortal` says which of them are legal.
    pub fn opponent_observation_mortal(&mut self) -> Vec<f32> {
        self.tell_mortal();
        self.opponent_planes(false)
    }

    /// The same observation of the renamed game, characters and circles
    /// trading names, for a question Trained AI hesitates over, the tile a
    /// declared reach still has to name included. Its moves are the ones
    /// `opponent_mask_mortal` opens with the same names traded, which the
    /// page trades itself.
    pub fn opponent_observation_mortal_renamed(&mut self) -> Vec<f32> {
        self.tell_renamed();
        self.opponent_planes(true)
    }

    /// The planes of the opponent owing a decision, once a declared reach is
    /// still to name its tile previewing that reach, or nothing but zeros
    /// when nobody owes one.
    fn opponent_planes(&self, renamed: bool) -> Vec<f32> {
        let (planes, positions) = obs_shape(MORTAL_VERSION);
        match self.opponent_owing() {
            Some(seat) => {
                let after_reach = self.pending_reach_for(seat);
                self.mortal_planes(self.hand_seating[seat.index()], after_reach, renamed)
            }
            None => vec![0.0; planes * positions],
        }
    }

    /// Which of Mortal's forty-six moves that seat may make.
    ///
    /// Our engine decides, and Mortal's numbering only names the move. The
    /// two rule sets differ over a late riichi, and asking both would drop
    /// one our rules allow.
    pub fn opponent_mask_mortal(&mut self) -> Vec<u8> {
        let allowed = match self.opponent_owing() {
            Some(seat) => mortal_mask_of(&self.hand, seat, self.pending_reach_for(seat)),
            None => vec![false; MORTAL_ACTIONS],
        };
        allowed.iter().map(|flag| u8::from(*flag)).collect()
    }

    /// The reach of the opponent owing a decision, previewed on a copy
    /// before anything is played or recorded: the planes
    /// `opponent_observation_mortal` gives once `play_opponent_mortal(37)`
    /// has noted the reach, asked before the last hand's rules decide
    /// whether the reach is declared at all. The plain planes where that
    /// seat may not declare, as `agent_observation_after_reach` gives them,
    /// and nothing but zeros when nobody owes a decision.
    pub fn opponent_observation_after_reach(&mut self) -> Vec<f32> {
        self.tell_mortal();
        self.opponent_preview(false)
    }

    /// The same of the renamed game. Its moves are
    /// `opponent_mask_after_reach`'s renamed.
    pub fn opponent_observation_after_reach_renamed(&mut self) -> Vec<f32> {
        self.tell_renamed();
        self.opponent_preview(true)
    }

    /// The planes of the opponent owing a decision once it has declared a
    /// reach, where it may, or nothing but zeros when nobody owes one.
    fn opponent_preview(&self, renamed: bool) -> Vec<f32> {
        let (planes, positions) = obs_shape(MORTAL_VERSION);
        match self.opponent_owing() {
            Some(seat) => {
                let reachable = may_reach_from(&self.hand, seat);
                self.mortal_planes(self.hand_seating[seat.index()], reachable, renamed)
            }
            None => vec![0.0; planes * positions],
        }
    }

    /// Which tiles the reach of the opponent owing a decision may discard,
    /// in Mortal's numbering, or none when nobody owes a decision.
    pub fn opponent_mask_after_reach(&self) -> Vec<u8> {
        match self.opponent_owing() {
            Some(seat) => mortal_mask_of(&self.hand, seat, true),
            None => vec![false; MORTAL_ACTIONS],
        }
        .iter()
        .map(|flag| u8::from(*flag))
        .collect()
    }

    /// The all-last dama codes of the opponent owing a decision, a byte a
    /// tile kind (`last_hand::dama_codes`). Zeros when nobody owes one, in a
    /// claim window, and while a reach that opponent has declared still
    /// names its tile: the declaration is recorded, and nothing takes it
    /// back.
    pub fn opponent_all_last_dama(&self) -> Vec<u8> {
        match self.opponent_owing() {
            Some(seat) if !self.pending_reach_for(seat) => last_hand::dama_codes(&self.hand, seat),
            _ => last_hand::dama_absent(),
        }
    }

    /// The lift codes of the opponent owing a decision, a byte a tile kind
    /// (`last_hand::lift_codes`), silent-last's. Zeros where its dama codes
    /// are: when nobody owes one, in a claim window, and while a reach that
    /// opponent has declared still names its tile.
    pub fn opponent_all_last_lift(&self) -> Vec<u8> {
        match self.opponent_owing() {
            Some(seat) if !self.pending_reach_for(seat) => last_hand::lift_codes(&self.hand, seat),
            _ => last_hand::lift_absent(),
        }
    }

    /// The decline-last code of the opponent owing a decision
    /// (`last_hand::decline_code`), or 0 when nobody owes one. In a claim
    /// window it is asked of the seat asked now, whichever of the seats the
    /// window asks that is: the window changes nothing until every one has
    /// answered.
    pub fn opponent_all_last_decline(&self) -> u8 {
        self.opponent_owing()
            .map_or(0, |seat| last_hand::decline_code(&self.hand, seat))
    }

    /// Plays one of Mortal's moves, or, for a reach, notes that the tile it
    /// discards is still to be named.
    ///
    /// Answers whether that tile is still owed, as the next move, one of
    /// Mortal's first thirty-four. The page asks the network for it before
    /// the reach is played, of `opponent_observation_after_reach`, and plays
    /// the two back to back; for a reach a save holds without its tile, it
    /// asks from the observation this call leaves behind.
    pub fn play_opponent_mortal(&mut self, action: usize) -> Result<bool, JsValue> {
        let seat = self
            .opponent_owing()
            .ok_or_else(|| JsValue::from_str("no opponent owes a decision"))?;
        if action >= MORTAL_ACTIONS {
            return Err(JsValue::from_str("that is not one of Mortal's moves"));
        }
        if self.pending_reach_for(seat) {
            if mortal_discard(action).is_none() {
                return Err(JsValue::from_str("a declared reach must name a tile"));
            }
            let index = move_from_mortal(&self.hand, seat, action, true)
                .ok_or_else(|| JsValue::from_str("that tile is not a legal riichi discard"))?;
            self.play_opponent(index)?;
            self.mortal_awaiting_riichi = None;
            return Ok(false);
        }
        if action == MORTAL_REACH {
            if !may_reach_from(&self.hand, seat) {
                return Err(JsValue::from_str("that seat cannot declare riichi now"));
            }
            self.mortal_awaiting_riichi =
                Some((self.hand_seating[seat.index()], self.hand.discards_made));
            return Ok(true);
        }
        let chosen = move_from_mortal(&self.hand, seat, action, false)
            .ok_or_else(|| JsValue::from_str("that move is not one this seat may make"))?;
        self.play_opponent(chosen).map(|()| false)
    }

    /// The followed player's observation as Mortal builds it.
    pub fn agent_observation_mortal(&mut self) -> Vec<f32> {
        self.tell_mortal();
        self.mortal_planes(self.hand_seating[self.seat.index()], false, false)
    }

    /// The same observation of the renamed game, for a question Trained AI
    /// hesitates over. Its moves are `agent_mask_mortal`'s renamed.
    pub fn agent_observation_mortal_renamed(&mut self) -> Vec<f32> {
        self.tell_renamed();
        self.mortal_planes(self.hand_seating[self.seat.index()], false, true)
    }

    /// How many concealed tiles each of the three other seats holds, in the
    /// order the belief head answers in: the next player, the one across,
    /// then the previous. A guessed hand is a share of these.
    pub fn concealed_counts(&self) -> Vec<u32> {
        analysis::concealed_counts(&self.hand, self.seat)
    }

    /// Which of Mortal's moves the followed player may make, by our rules.
    pub fn agent_mask_mortal(&self) -> Vec<u8> {
        mortal_mask_of(&self.hand, self.seat, false)
            .iter()
            .map(|flag| u8::from(*flag))
            .collect()
    }

    /// The same seat once a reach is declared, for the second question a
    /// declaration asks. Nothing is declared: the reach is put to a copy.
    pub fn agent_observation_after_reach(&mut self) -> Vec<f32> {
        self.tell_mortal();
        let reachable = may_reach_from(&self.hand, self.seat);
        self.mortal_planes(self.hand_seating[self.seat.index()], reachable, false)
    }

    /// The same of the renamed game. Its moves are
    /// `agent_mask_after_reach`'s renamed.
    pub fn agent_observation_after_reach_renamed(&mut self) -> Vec<f32> {
        self.tell_renamed();
        let reachable = may_reach_from(&self.hand, self.seat);
        self.mortal_planes(self.hand_seating[self.seat.index()], reachable, true)
    }

    /// Which tiles that declaration may discard, in Mortal's numbering.
    pub fn agent_mask_after_reach(&self) -> Vec<u8> {
        mortal_mask_of(&self.hand, self.seat, true)
            .iter()
            .map(|flag| u8::from(*flag))
            .collect()
    }

    /// The followed seat's all-last dama codes, a byte a tile kind
    /// (`last_hand::dama_codes`): zeros but at that seat's own move.
    pub fn agent_all_last_dama(&self) -> Vec<u8> {
        last_hand::dama_codes(&self.hand, self.seat)
    }

    /// The followed seat's lift codes, a byte a tile kind
    /// (`last_hand::lift_codes`): zeros but at that seat's own move.
    pub fn agent_all_last_lift(&self) -> Vec<u8> {
        last_hand::lift_codes(&self.hand, self.seat)
    }

    /// The followed seat's decline-last code (`last_hand::decline_code`).
    pub fn agent_all_last_decline(&self) -> u8 {
        last_hand::decline_code(&self.hand, self.seat)
    }

    /// Our move that one of Mortal's means for the followed seat, or -1
    /// where it means nothing that seat may do.
    ///
    /// With `after_reach` the answer is the tile a declaration discards,
    /// which is a riichi rather than a plain discard.
    pub fn agent_action_from_mortal(&self, action: usize, after_reach: bool) -> i32 {
        action_from_mortal(&self.hand, self.seat, action, after_reach)
    }

    /// The other way: which of Mortal's moves one of ours is, so a page
    /// showing weights against our choices can find the right one. Every
    /// riichi discard is the one reach.
    pub fn mortal_action_of(&self, ours: usize) -> i32 {
        mortal_action_for(ours)
    }

    /// Legal encoded choices, including every kind of claim, for Watch mode.
    pub fn agent_choices(&self) -> Result<JsValue, JsValue> {
        analysis::choices_value(&self.hand, self.seat)
    }

    /// Samples a built-in agent once. The page retains this exact choice until
    /// it is played; displaying it never asks the bot to make another choice.
    pub fn agent_pick(&mut self, kind: &str) -> Result<JsValue, JsValue> {
        let style = Controller::parse(kind)
            .filter(|controller| *controller != Controller::Neural)
            .ok_or_else(|| JsValue::from_str("choose a built-in agent"))?
            .style();
        self.bots[self.player].style = style;
        analysis::pick_value(&self.hand, self.seat, &mut self.bots[self.player])
    }

    /// Plays one of our own moves for the opponent owing a decision: the
    /// move a trained opponent's answer meant, once `play_opponent_mortal`
    /// has translated it.
    fn play_opponent(&mut self, index: usize) -> Result<(), JsValue> {
        let seat = match self.opponent_owing() {
            Some(seat) => seat,
            None => return Err(JsValue::from_str("no opponent owes a decision")),
        };
        if !self.asking.is_empty() {
            let call = encoding::decode_call(&self.hand, seat, index)
                .or_else(|| encoding::decode_call(&self.hand, seat, encoding::PASS))
                .unwrap_or(Call::Pass);
            self.asking.retain(|other| *other != seat);
            self.gathered.push((seat, call));
            if self.asking.is_empty() {
                let answers = std::mem::take(&mut self.gathered);
                self.settle_calls(&answers)?;
            }
            return Ok(());
        }
        let action = encoding::decode_action(&self.hand, index)
            .or_else(|| self.hand.legal_actions().into_iter().next());
        match action {
            Some(action) => {
                self.note(seat, &describe_action(action).label);
                self.hand.act(action).map_err(refused)
            }
            None => Err(JsValue::from_str("that seat has nothing it may do")),
        }
    }

    /// Continue the same position with the built-in Club opponents.
    /// Any neural claims already gathered remain binding. Finish gathering
    /// the others before resolving the window, then leave external mode.
    pub fn continue_with_club(&mut self) -> Result<(), JsValue> {
        self.mortal_awaiting_riichi = None;
        if !self.external {
            return Ok(());
        }
        if !self.asking.is_empty() {
            let offered = self.hand.legal_calls();
            let mut answers = self.gathered.clone();
            for seat in &self.asking {
                if let Some((_, calls)) = offered.iter().find(|(other, _)| other == seat) {
                    let who = self.table.player_at(*seat);
                    let call = self.bots[who].call(&self.hand, *seat, calls);
                    answers.push((*seat, call));
                }
            }
            self.settle_calls(&answers)?;
        }
        self.asking.clear();
        self.gathered.clear();
        for controller in &mut self.controllers {
            if *controller == Controller::Neural {
                *controller = Controller::Club;
            }
        }
        self.refresh_external();
        Ok(())
    }

    /// Recover only the pending trained player. Other players' assignments
    /// and any already submitted claims remain unchanged and binding.
    pub fn continue_opponent_with_club(&mut self, player: usize) -> Result<(), JsValue> {
        let seat = self
            .opponent_owing()
            .filter(|seat| self.hand_seating[seat.index()] == player)
            .ok_or_else(|| JsValue::from_str("that trained opponent is not awaiting an answer"))?;
        if self
            .mortal_awaiting_riichi
            .is_some_and(|(who, _)| who == player)
        {
            self.mortal_awaiting_riichi = None;
        }
        self.controllers[player] = Controller::Club;
        self.refresh_external();
        if self.asking.contains(&seat) {
            let offered = self.hand.legal_calls();
            let calls = &offered
                .iter()
                .find(|(who, _)| *who == seat)
                .ok_or_else(|| JsValue::from_str("the pending call is no longer available"))?
                .1;
            let call = self.bots[player].call(&self.hand, seat, calls);
            self.asking.retain(|who| *who != seat);
            self.gathered.push((seat, call));
            if self.asking.is_empty() {
                let answers = std::mem::take(&mut self.gathered);
                self.settle_calls(&answers)?;
            }
        }
        Ok(())
    }

    /// The table as the player sees it.
    pub fn view(&self) -> Result<JsValue, JsValue> {
        serde_wasm_bindgen::to_value(&self.table_view())
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// The same before it is handed to the page, which a native test can
    /// read: a JsValue is only built inside a browser.
    fn table_view(&self) -> TableView {
        let player = &self.hand.players[self.seat.index()];
        // Waits belong to a 13-tile shape (fewer with melds), never a
        // 14-tile hand plus an imaginary fifteenth tile. Keep the locked
        // riichi wait stable across draws; before riichi this is the shape
        // before the draw, not a prediction of the player's next discard.
        let mut waiting = player.clone();
        if let Some(drawn) = self.drawn_tile(self.seat) {
            waiting.hand.remove(drawn);
        }
        let waits = if waiting.hand.len() % 3 == 1 {
            waiting.waits()
        } else {
            riichi_core::TileSet::new()
        };
        let seen = self.hand.seen_by(self.seat);
        TableView {
            round: wind_name(self.hand.round).to_string(),
            kyoku: self.hand.kyoku,
            hands_played: self.table.hands_played,
            counters: self.hand.counters,
            riichi_sticks: self.hand.riichi_sticks,
            wall: self.hand.wall.remaining(),
            dora_indicators: self
                .hand
                .wall
                .dora_indicators()
                .iter()
                .map(ToString::to_string)
                .collect(),
            seats: (0..4)
                .map(|offset| {
                    let seat = self.seat.plus(offset);
                    let player = &self.hand.players[seat.index()];
                    let who = self.hand_seating[seat.index()];
                    SeatView {
                        player: who,
                        controller: if who == self.player {
                            "human"
                        } else {
                            self.controllers[who].name()
                        }
                        .into(),
                        seat: wind_name(seat).to_string(),
                        hand_size: player.hand.len(),
                        hand: if seat == self.seat {
                            let mut tiles = player.hand;
                            if let Some(drawn) = self.drawn_tile(seat) {
                                tiles.remove(drawn);
                            }
                            tiles.tiles().map(|tile| tile.to_string()).collect()
                        } else {
                            Vec::new()
                        },
                        drawn: if seat == self.seat {
                            self.drawn_tile(seat).map(|tile| tile.to_string())
                        } else {
                            None
                        },
                        melds: meld_views(&self.hand, seat),
                        discards: player
                            .discards
                            .iter()
                            .map(|discard| DiscardView {
                                tile: discard.tile.to_string(),
                                drawn: discard.drawn,
                                riichi: discard.riichi,
                                claimed: discard.claimed,
                            })
                            .collect(),
                        score: player.score,
                        riichi: player.has_riichi(),
                        turn: self.hand.turn == seat,
                    }
                })
                .collect(),
            phase: match self.hand.phase {
                Phase::Draw => "draw",
                Phase::Act => "act",
                Phase::CallWindow => "call",
                Phase::Over => "over",
            }
            .to_string(),
            pending_discard: self.hand.pending_discard.map(|(_, tile)| tile.to_string()),
            pending_from: self
                .hand
                .pending_discard
                .map(|(seat, _)| wind_name(seat).to_string()),
            dora_types: dora_types(&self.hand),
            outcome: self.describe_outcome(),
            waits: waits.tiles().map(|tile| tile.to_string()).collect(),
            waits_left: waits
                .tiles()
                .map(|tile| riichi_core::tile::COPIES.saturating_sub(seen.count(tile)))
                .collect(),
            dora: {
                let mut marked: Vec<String> = Vec::new();
                for indicator in self.hand.wall.dora_indicators() {
                    let tile = indicator.dora();
                    for _ in 0..player.hand.count(tile) {
                        marked.push(tile.to_string());
                    }
                    for meld in &player.melds {
                        for member in meld.tiles() {
                            if member == tile {
                                marked.push(tile.to_string());
                            }
                        }
                    }
                }
                marked.sort();
                marked
            },
            shanten: riichi_core::shanten::shanten(&player.hand, player.melds.len()),
            furiten: player.is_furiten(),
            safe: self.safe_tiles(),
        }
    }

    /// Who paid each winner of the finished hand, in the order the outcome
    /// names them; none where nobody won. Like `tenpai_hands` it is no part
    /// of `view`, whose own words for a payment (`WinView::payment`) stay for
    /// the saves compared with them, and name no liability.
    pub fn win_payers(&self) -> Result<JsValue, JsValue> {
        serde_wasm_bindgen::to_value(&self.payers())
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    fn payers(&self) -> Vec<WinPayersView> {
        self.hand
            .win_shares()
            .into_iter()
            .map(|win| WinPayersView {
                payers: Wind::ALL
                    .into_iter()
                    .filter(|seat| win.shares[seat.index()] > 0)
                    .map(|seat| PayerView {
                        seat: wind_name(seat).to_string(),
                        points: win.shares[seat.index()],
                    })
                    .collect(),
                liable: win.liable.map(|seat| wind_name(seat).to_string()),
            })
            .collect()
    }

    /// The hands laid open at an exhaustive draw, in the order the outcome
    /// names them: every waiting player's, the viewer's own among them, since
    /// those in riichi and those who announce tenpai, as every waiting hand
    /// here does, reveal theirs (EMA section 3.4.2). None at any other
    /// time: no hand is told while it is played, and after a win only the
    /// winners show theirs, which the outcome holds.
    ///
    /// Not a part of `view`: a saved match is compared with its view word for
    /// word as it is restored, so anything new there would refuse the matches
    /// saved before it.
    pub fn tenpai_hands(&self) -> Result<JsValue, JsValue> {
        serde_wasm_bindgen::to_value(&self.open_hands())
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// The same before it is handed to the page, which a native test can
    /// read.
    fn open_hands(&self) -> Vec<TenpaiHandView> {
        let Some(Outcome::ExhaustiveDraw { tenpai }) = &self.hand.outcome else {
            return Vec::new();
        };
        tenpai
            .iter()
            .map(|seat| {
                let player = &self.hand.players[seat.index()];
                TenpaiHandView {
                    seat: wind_name(*seat).to_string(),
                    hand: player.hand.tiles().map(|tile| tile.to_string()).collect(),
                    melds: meld_views(&self.hand, *seat),
                    waits: player
                        .waits()
                        .tiles()
                        .map(|tile| tile.to_string())
                        .collect(),
                }
            })
            .collect()
    }

    /// A read-only preview of a legal discard, using the resulting hand.
    pub fn discard_hint(&self, tile: &str) -> Result<JsValue, JsValue> {
        let tile: Tile = tile
            .parse()
            .map_err(|_| JsValue::from_str("invalid tile"))?;
        if self.hand.turn != self.seat
            || !self.hand.legal_actions().contains(&Action::Discard(tile))
        {
            return Err(JsValue::from_str("that tile cannot be discarded"));
        }
        let mut player = self.hand.players[self.seat.index()].clone();
        player.hand.remove(tile);
        let waits = player.waits();
        // The discard stays visible, so it still counts among seen copies.
        let seen = self.hand.seen_by(self.seat);
        let hint = DiscardHint {
            shanten: riichi_core::shanten::shanten(&player.hand, player.melds.len()),
            waits: waits.tiles().map(|tile| tile.to_string()).collect(),
            waits_left: waits
                .tiles()
                .map(|tile| riichi_core::tile::COPIES.saturating_sub(seen.count(tile)))
                .collect(),
        };
        serde_wasm_bindgen::to_value(&hint).map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// What the player may do right now, which may be nothing while the
    /// opponents are playing.
    pub fn choices(&self) -> Result<JsValue, JsValue> {
        let mut list: Vec<ActionView> = Vec::new();
        match self.hand.phase {
            Phase::Act if self.hand.turn == self.seat => {
                for action in self.hand.legal_actions() {
                    list.push(describe_action(action));
                }
            }
            Phase::CallWindow => {
                for (seat, calls) in self.hand.legal_calls() {
                    if seat != self.seat || self.gathered.iter().any(|(who, _)| *who == seat) {
                        continue;
                    }
                    for call in calls {
                        list.push(describe_call(call));
                    }
                }
            }
            _ => {}
        }
        serde_wasm_bindgen::to_value(&list).map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// Plays the opponents and the draws until the player has something to
    /// decide, or the hand ends. Returns the lines describing what happened.
    pub fn advance(&mut self) -> Result<JsValue, JsValue> {
        self.play_on()?;
        // The log is drained rather than cleared: moves the page answered
        // for the opponents were noted before this call and would otherwise
        // be thrown away unread.
        let lines = std::mem::take(&mut self.log);
        serde_wasm_bindgen::to_value(&lines).map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// The playing `advance` does, without the lines it hands back. Those
    /// can only be built for a page, and a test drives this loop natively.
    fn play_on(&mut self) -> Result<(), JsValue> {
        let mut guard = 0;
        loop {
            guard += 1;
            if guard > 1000 {
                return Err(JsValue::from_str("the hand did not settle"));
            }
            match self.hand.phase {
                Phase::Over => break,
                Phase::Draw => {
                    let _ = self.hand.draw();
                }
                Phase::Act => {
                    if self.hand.turn == self.seat {
                        break;
                    }
                    if self.external_for(self.hand.turn) {
                        break;
                    }
                    let seat = self.hand.turn;
                    let who = self.table.player_at(seat);
                    let action = self.bots[who].act(&self.hand);
                    self.note(seat, &describe_action(action).label);
                    self.hand.act(action).map_err(refused)?;
                }
                Phase::CallWindow => {
                    // The human may already have answered. Do not present that
                    // decision again or resolve other claimants as implicit passes.
                    if self.external && !self.asking.is_empty() {
                        break;
                    }
                    let offered = self.hand.legal_calls();
                    if offered.iter().any(|(seat, _)| *seat == self.seat) {
                        break;
                    }
                    if self.external && !offered.is_empty() {
                        self.begin_mixed_calls(&offered, None)?;
                        if !self.asking.is_empty() {
                            break;
                        }
                        continue;
                    }
                    let answers: Vec<(Wind, Call)> = offered
                        .iter()
                        .map(|(seat, calls)| {
                            let who = self.table.player_at(*seat);
                            (*seat, self.bots[who].call(&self.hand, *seat, calls))
                        })
                        .collect();
                    self.settle_calls(&answers)?;
                }
            }
        }
        Ok(())
    }

    /// Takes the player's choice, named as `choices` returned it.
    pub fn choose(&mut self, kind: &str, tile: Option<String>) -> Result<(), JsValue> {
        let tile = tile_named(tile)?;
        match self.hand.phase {
            Phase::Act if self.hand.turn == self.seat => {
                let action = action_named(kind, tile)
                    .ok_or_else(|| JsValue::from_str("that is not an action"))?;
                if !self.hand.legal_actions().contains(&action) {
                    return Err(JsValue::from_str("that action is not legal now"));
                }
                // Written down before the mark is taken, so the mark counts
                // everything that had happened and nothing that had not.
                self.record_events();
                let (told, began) = (self.mortal_events.len(), self.mortal_began);
                let before = self.hand.clone();
                self.hand.act(action).map_err(refused)?;
                self.note(self.seat, &describe_action(action).label);
                self.decisions.push(RecordedDecision {
                    told,
                    began,
                    position: before,
                    seat: self.seat,
                    played: ReviewedMove::Action(action),
                });
                Ok(())
            }
            Phase::CallWindow => {
                let call = match (kind, tile) {
                    ("ron", _) => Call::Ron,
                    ("pon", _) => Call::Pon,
                    ("kan", _) => Call::Kan,
                    ("chii", Some(tile)) => Call::Chii(tile),
                    ("pass", _) => Call::Pass,
                    _ => return Err(JsValue::from_str("that is not a call")),
                };
                let offered = self.hand.legal_calls();
                if !offered
                    .iter()
                    .any(|(seat, calls)| *seat == self.seat && calls.contains(&call))
                {
                    return Err(JsValue::from_str("that call is not legal now"));
                }
                if self.gathered.iter().any(|(seat, _)| *seat == self.seat) {
                    return Err(JsValue::from_str(
                        "this player has already answered the claim",
                    ));
                }
                // As above: the mark counts everything that had happened by
                // the time this seat had to answer.
                self.record_events();
                let (told, began) = (self.mortal_events.len(), self.mortal_began);
                let before = self.hand.clone();
                if self.external {
                    self.begin_mixed_calls(&offered, Some(call))?;
                } else {
                    let mut answers: Vec<(Wind, Call)> = vec![(self.seat, call)];
                    for (seat, calls) in &offered {
                        if *seat == self.seat {
                            continue;
                        }
                        let who = self.table.player_at(*seat);
                        answers.push((*seat, self.bots[who].call(&self.hand, *seat, calls)));
                    }
                    self.asking.clear();
                    self.gathered.clear();
                    self.settle_calls(&answers)?;
                }
                // Retain the decision once, before other claims resolve it.
                // Even a pass or a pon superseded by ron belongs in the review.
                self.decisions.push(RecordedDecision {
                    told,
                    began,
                    position: before,
                    seat: self.seat,
                    played: ReviewedMove::Call(call),
                });
                Ok(())
            }
            _ => Err(JsValue::from_str("there is nothing to choose now")),
        }
    }

    /// Every decision the player made this hand, judged against what the
    /// adviser would have done. Meant to be read once the hand is over.
    pub fn review(&self) -> Result<JsValue, JsValue> {
        serde_wasm_bindgen::to_value(&self.review_notes())
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    fn review_notes(&self) -> Vec<NoteView> {
        // A fresh adviser, so the review does not depend on what the bots
        // happened to roll while they were playing.
        let mut adviser = Bot::with_style(0x5eed_5eed, Style::club());
        self.decisions
            .iter()
            .map(|decision| {
                let position = &decision.position;
                let played = match decision.played {
                    ReviewedMove::Action(action) => action,
                    ReviewedMove::Call(call) => {
                        return describe_call_review(position, decision.seat, call, &mut adviser);
                    }
                };
                let note = review::judge(position, played, &mut adviser);
                let compares = note.reason.compares();
                NoteView {
                    turn: note.turn + 1,
                    played: describe_action(note.played).label,
                    played_kind: describe_action(note.played).kind,
                    played_tile: action_tile(note.played).map(|tile| tile.to_string()),
                    call_tile: None,
                    call_from: None,
                    advised: describe_action(note.advised).label,
                    advised_tile: action_tile(note.advised).map(|tile| tile.to_string()),
                    agreed: note.agreed(),
                    shanten_played: compares.then_some(note.shanten_played),
                    shanten_advised: compares.then_some(note.shanten_advised),
                    acceptance_played: compares.then_some(note.acceptance_played),
                    acceptance_advised: compares.then_some(note.acceptance_advised),
                    danger_played: danger_name(note.danger_played).to_string(),
                    danger_advised: danger_name(note.danger_advised).to_string(),
                    dora_played: note.dora_played,
                    dora_advised: note.dora_advised,
                    dora_types: dora_types(position),
                    reason: note.reason.line().to_string(),
                }
            })
            .collect()
    }

    /// The deciding player's observation before a recorded decision, as
    /// Mortal read it, for a review by the network the opponents play.
    /// Historical advice sees only what was known when the move was played.
    pub fn review_observation_mortal(&self, index: usize) -> Result<Vec<f32>, JsValue> {
        self.review_planes(index, false, false)
    }

    /// The same observation of the renamed game, for a question Trained AI
    /// hesitates over. Its moves are `review_mask_mortal`'s renamed.
    pub fn review_observation_mortal_renamed(&self, index: usize) -> Result<Vec<f32>, JsValue> {
        self.review_planes(index, false, true)
    }

    /// The same decision once a reach is declared, for the second question
    /// a declaration asks. Nothing is declared: it is put to a fresh state.
    pub fn review_observation_after_reach(&self, index: usize) -> Result<Vec<f32>, JsValue> {
        self.review_planes(index, true, false)
    }

    /// The same of the renamed game. Its moves are
    /// `review_mask_after_reach`'s renamed.
    pub fn review_observation_after_reach_renamed(
        &self,
        index: usize,
    ) -> Result<Vec<f32>, JsValue> {
        self.review_planes(index, true, true)
    }

    /// The planes of a recorded decision, plain or renamed, and with
    /// `after_reach` once a reach is declared where one could be.
    fn review_planes(
        &self,
        index: usize,
        after_reach: bool,
        renamed: bool,
    ) -> Result<Vec<f32>, JsValue> {
        let decision = self
            .decisions
            .get(index)
            .ok_or_else(|| JsValue::from_str("No recorded decision at this index"))?;
        let reachable = after_reach && may_reach_from(&decision.position, decision.seat);
        Ok(self.mortal_planes_at(decision, reachable, renamed))
    }

    /// Which tiles that declaration could have discarded, in Mortal's
    /// numbering.
    pub fn review_mask_after_reach(&self, index: usize) -> Result<Vec<u8>, JsValue> {
        let decision = self
            .decisions
            .get(index)
            .ok_or_else(|| JsValue::from_str("No recorded decision at this index"))?;
        Ok(mortal_mask_of(&decision.position, decision.seat, true)
            .iter()
            .map(|flag| u8::from(*flag))
            .collect())
    }

    /// Which of Mortal's moves were open at that decision, by our rules.
    pub fn review_mask_mortal(&self, index: usize) -> Result<Vec<u8>, JsValue> {
        let decision = self
            .decisions
            .get(index)
            .ok_or_else(|| JsValue::from_str("No recorded decision at this index"))?;
        Ok(mortal_mask_of(&decision.position, decision.seat, false)
            .iter()
            .map(|flag| u8::from(*flag))
            .collect())
    }

    /// The all-last dama codes of that decision, a byte a tile kind
    /// (`last_hand::dama_codes`): what `agent_all_last_dama` answered then,
    /// read from the hand the decision was made in. Zeros but at the
    /// player's own move.
    pub fn review_all_last_dama(&self, index: usize) -> Result<Vec<u8>, JsValue> {
        let decision = self
            .decisions
            .get(index)
            .ok_or_else(|| JsValue::from_str("No recorded decision at this index"))?;
        Ok(last_hand::dama_codes(&decision.position, decision.seat))
    }

    /// The lift codes of that decision, a byte a tile kind
    /// (`last_hand::lift_codes`): what `agent_all_last_lift` answered then,
    /// read from the hand the decision was made in. Zeros but at the
    /// player's own move.
    pub fn review_all_last_lift(&self, index: usize) -> Result<Vec<u8>, JsValue> {
        let decision = self
            .decisions
            .get(index)
            .ok_or_else(|| JsValue::from_str("No recorded decision at this index"))?;
        Ok(last_hand::lift_codes(&decision.position, decision.seat))
    }

    /// The decline-last code of that decision (`last_hand::decline_code`),
    /// as `agent_all_last_decline` answered it then.
    pub fn review_all_last_decline(&self, index: usize) -> Result<u8, JsValue> {
        let decision = self
            .decisions
            .get(index)
            .ok_or_else(|| JsValue::from_str("No recorded decision at this index"))?;
        Ok(last_hand::decline_code(&decision.position, decision.seat))
    }

    /// Our move that one of Mortal's meant at that decision, or -1.
    pub fn review_action_from_mortal(&self, index: usize, action: usize, after_reach: bool) -> i32 {
        self.decisions.get(index).map_or(-1, |decision| {
            action_from_mortal(&decision.position, decision.seat, action, after_reach)
        })
    }

    /// Named legal moves at the same recorded decision, including unscored kans.
    pub fn review_choices(&self, index: usize) -> Result<JsValue, JsValue> {
        let decision = self
            .decisions
            .get(index)
            .ok_or_else(|| JsValue::from_str("No recorded decision at this index"))?;
        analysis::choices_value(&decision.position, decision.seat)
    }

    /// The numbers a note gives the move played, for any turn move the
    /// player could have made at a recorded decision: how far the hand was
    /// left from complete, how many unseen tiles would improve it, whether
    /// the tile could deal into a declared riichi, and what it was worth as
    /// dora. A whole-game review shows them beside the trained network's
    /// choice. A response to a discard has none, as its note has none, so
    /// it answers null.
    pub fn review_measure(
        &self,
        index: usize,
        kind: &str,
        tile: Option<String>,
    ) -> Result<JsValue, JsValue> {
        let action = action_named(kind, tile_named(tile)?)
            .ok_or_else(|| JsValue::from_str("that is not an action"))?;
        match self.measure_at(index, action).map_err(JsValue::from_str)? {
            Some(measure) => serde_wasm_bindgen::to_value(&measure)
                .map_err(|error| JsValue::from_str(&error.to_string())),
            None => Ok(JsValue::NULL),
        }
    }

    /// What `review_measure` answers, before it is handed to the page.
    fn measure_at(
        &self,
        index: usize,
        action: Action,
    ) -> Result<Option<MeasureView>, &'static str> {
        let decision = self
            .decisions
            .get(index)
            .ok_or("No recorded decision at this index")?;
        if matches!(decision.played, ReviewedMove::Call(_)) {
            return Ok(None);
        }
        if !decision.position.legal_actions().contains(&action) {
            return Err("that move was not open at this decision");
        }
        // The judge measures the move it is given as the one played; the
        // adviser's own move, which it measures as well, is not wanted here.
        let mut adviser = Bot::with_style(0x5eed_5eed, Style::club());
        let note = review::judge(&decision.position, action, &mut adviser);
        Ok(Some(MeasureView {
            shanten: note.shanten_played,
            acceptance: note.acceptance_played,
            danger: danger_name(note.danger_played).to_string(),
            dora: note.dora_played,
        }))
    }

    /// The table at a recorded decision as a typed-in position, the form
    /// `PhysicalAnalysis` and `review_facts` read: the deciding player's
    /// tiles and everything public, the other hands left out as the table
    /// hid them, with what Mortal's reading needs that a table typed in by
    /// hand does not say: the turn of each quad a seat declared itself, and
    /// the tile the player drew on the turn they declared riichi. Who sits
    /// where follows from the hand number, as `Table::player_at` seats
    /// them. A review that asks what would change Trained AI's mind edits
    /// it and asks again, and unedited it replays to exactly the planes and
    /// mask `review_observation_mortal` and `review_mask_mortal` give, and
    /// renamed to the planes `review_observation_mortal_renamed` gives. It
    /// shows the player nothing they did not see, so it is answered while
    /// the hand is played as well as after.
    pub fn review_position(&self, index: usize) -> Result<JsValue, JsValue> {
        let decision = self
            .decisions
            .get(index)
            .ok_or_else(|| JsValue::from_str("No recorded decision at this index"))?;
        analysis::review_position_value(&decision.position, decision.seat)
    }

    /// Every player's concealed tiles at a recorded decision, the deciding
    /// player's seat first and then round the table in the order `view`
    /// gives the seats, each with the tile just drawn held apart. A
    /// whole-game review shows them beside the table as it stood.
    ///
    /// Answered only once the hand is over. While it is played they are the
    /// tiles the table hides from the player, so they are refused then, as
    /// `game_log` leaves out the hand in play.
    pub fn review_hands(&self, index: usize) -> Result<JsValue, JsValue> {
        let hands = self.hands_at(index).map_err(JsValue::from_str)?;
        serde_wasm_bindgen::to_value(&hands).map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// What `review_hands` answers, before it is handed to the page. The
    /// tiles are read from the position the decision was made from, which
    /// the engine kept whole for the review.
    fn hands_at(&self, index: usize) -> Result<Vec<HiddenHandView>, &'static str> {
        if !matches!(self.hand.phase, Phase::Over) {
            return Err("the hand is still being played");
        }
        let decision = self
            .decisions
            .get(index)
            .ok_or("No recorded decision at this index")?;
        let position = &decision.position;
        Ok((0..4)
            .map(|offset| {
                let seat = decision.seat.plus(offset);
                let mut tiles = position.players[seat.index()].hand;
                // Only the seat whose turn it is holds a tile just drawn,
                // as `drawn_tile` reads it for the view.
                let drawn = position.drawn.filter(|_| position.turn == seat);
                if let Some(tile) = drawn {
                    tiles.remove(tile);
                }
                HiddenHandView {
                    seat: wind_name(seat).to_string(),
                    player: self.hand_seating[seat.index()],
                    hand: tiles.tiles().map(|tile| tile.to_string()).collect(),
                    drawn: drawn.map(|tile| tile.to_string()),
                }
            })
            .collect())
    }

    /// The hand as an mjai event log, one JSON object per line.
    ///
    /// This is the format other riichi programs read, so a player can take
    /// a hand to a replayer or a reviewer that has never heard of this one.
    /// Players are numbered rather than seated, and number 0 is whoever
    /// dealt first, which is what those programs expect.
    pub fn log(&self) -> String {
        let seating = self.hand_seating;
        self.hand
            .log
            .iter()
            .map(|event| event.to_json(seating))
            .collect::<Vec<String>>()
            .join("\n")
    }

    /// The whole game as one mjai log, one JSON object per line: the
    /// game's opening, every hand finished so far from the first deal of
    /// East 1 on, in the order they were played, and the game's close once
    /// it is over. Players are numbered as `log` numbers them, and `names`
    /// names them by number; a name left out is written as `player 0` and
    /// so on.
    ///
    /// A hand still being played is left out. An mjai hand opens with all
    /// four dealt hands, so the file would show the player the tiles the
    /// opponents are still hiding. Once a hand is over it is in the log,
    /// before the next one is dealt as well as after.
    pub fn game_log(&self, names: Vec<String>) -> String {
        use riichi_core::mjai::Event;
        // Each player keeps their number all game, so the opening and the
        // close are written in number order rather than under a seating.
        const BY_NUMBER: [usize; 4] = [0, 1, 2, 3];
        let names = std::array::from_fn(|player| {
            // The writer turns a double quote into a single one and escapes
            // nothing else, so a backslash or a control character in a name
            // would break the line.
            let name: String = names
                .get(player)
                .map(|name| {
                    name.chars()
                        .filter(|letter| !letter.is_control() && *letter != '\\')
                        .collect()
                })
                .unwrap_or_default();
            if name.trim().is_empty() {
                format!("player {player}")
            } else {
                name
            }
        });
        let mut lines = vec![Event::StartGame { names }.to_json(BY_NUMBER)];
        lines.extend(self.finished_hands.iter().cloned());
        if self.hand_over_unrecorded() {
            lines.push(self.log());
        }
        if self.table.finished {
            lines.push(Event::EndGame.to_json(BY_NUMBER));
        }
        lines.join("\n")
    }

    /// How many hands `game_log` holds now.
    pub fn game_log_hands(&self) -> usize {
        self.finished_hands.len() + usize::from(self.hand_over_unrecorded())
    }

    /// Whether the hand on the table is over and not yet among the finished
    /// hands, which it joins when the next hand is dealt. The last hand of
    /// the game joins them as the game ends, and stays on the table.
    fn hand_over_unrecorded(&self) -> bool {
        !self.table.finished && matches!(self.hand.phase, Phase::Over)
    }

    /// Whether the hand has finished.
    pub fn hand_is_over(&self) -> bool {
        matches!(self.hand.phase, Phase::Over)
    }

    /// Whether the whole game has finished.
    pub fn game_is_over(&self) -> bool {
        self.table.finished
    }

    /// Settles the finished hand and deals the next one.
    pub fn next_hand(&mut self) -> Result<(), JsValue> {
        if self.table.finished {
            return Err(JsValue::from_str("the match has already finished"));
        }
        if !matches!(self.hand.phase, Phase::Over) {
            return Err(JsValue::from_str("the hand is still being played"));
        }
        // Written down before the seats move: the events just played belong
        // to the seating they were played under.
        self.record_events();
        self.mortal_awaiting_riichi = None;
        // Written down before the seats move too, for the same reason.
        self.finished_hands.push(self.log());
        self.table.finish(&self.hand);
        // A finished match retains its last hand and that hand's identities.
        // Only rotate the displayed seats when a new hand actually exists.
        if !self.table.finished {
            self.seat = self.table.seat_of(self.player);
            self.hand_seating = self.table.seating();
            self.hand = self.table.deal(&mut self.rng);
            self.decisions.clear();
            self.mortal_logged = 0;
        }
        Ok(())
    }

    /// Where everybody finished, best first, once the game is over.
    pub fn standings(&self) -> Result<JsValue, JsValue> {
        let standings = self.standing_rows();
        serde_wasm_bindgen::to_value(&standings)
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    fn standing_rows(&self) -> Vec<StandingView> {
        standing_rows(&self.table, self.hand_seating, self.player)
    }

    /// The tile the seat has just drawn and not yet used, if any.
    fn drawn_tile(&self, seat: Wind) -> Option<Tile> {
        if self.hand.turn != seat {
            return None;
        }
        self.hand.drawn
    }

    /// The opponent seat owing a decision, when the page answers for them.
    fn opponent_owing(&self) -> Option<Wind> {
        if !self.external {
            return None;
        }
        if let Some(seat) = self.asking.first() {
            return Some(*seat);
        }
        match self.hand.phase {
            Phase::Act if self.external_for(self.hand.turn) => Some(self.hand.turn),
            _ => None,
        }
    }

    fn external_for(&self, seat: Wind) -> bool {
        seat != self.seat && self.controllers[self.hand_seating[seat.index()]] == Controller::Neural
    }

    fn refresh_external(&mut self) {
        self.external = self
            .controllers
            .iter()
            .enumerate()
            .any(|(who, controller)| who != self.player && *controller == Controller::Neural);
    }

    /// Gather native responses without treating any trained player as a pass.
    /// The human is asked first (as in historical saves), then all remaining
    /// controllers answer before the core resolves Ron/Pon/Chii priority.
    fn begin_mixed_calls(
        &mut self,
        offered: &[(Wind, Vec<Call>)],
        human: Option<Call>,
    ) -> Result<(), JsValue> {
        self.asking.clear();
        self.gathered.clear();
        if let Some(call) = human {
            self.gathered.push((self.seat, call));
        }
        for (seat, calls) in offered {
            if *seat == self.seat {
                continue;
            }
            if self.external_for(*seat) {
                self.asking.push(*seat);
            } else {
                let who = self.hand_seating[seat.index()];
                let call = self.bots[who].call(&self.hand, *seat, calls);
                self.gathered.push((*seat, call));
            }
        }
        if self.asking.is_empty() {
            let answers = std::mem::take(&mut self.gathered);
            self.settle_calls(&answers)?;
        }
        Ok(())
    }

    /// The tiles that cannot deal into anybody currently waiting on a
    /// declared riichi. A tile has to be safe against every one of them.
    fn safe_tiles(&self) -> Vec<String> {
        let declared: Vec<Wind> = Wind::ALL
            .into_iter()
            .filter(|seat| *seat != self.seat)
            .filter(|seat| self.hand.players[seat.index()].has_riichi())
            .collect();
        if declared.is_empty() {
            return Vec::new();
        }
        let sets: Vec<riichi_core::TileSet> = declared
            .iter()
            .map(|seat| self.hand.safe_against(*seat))
            .collect();
        riichi_core::tile::Tile::all()
            .filter(|tile| sets.iter().all(|safe| safe.count(*tile) > 0))
            .map(|tile| tile.to_string())
            .collect()
    }

    /// How the hand ended, with enough to show a score screen.
    fn describe_outcome(&self) -> Option<OutcomeView> {
        let outcome = self.hand.outcome.as_ref()?;
        let moved = self.hand.deltas();
        let changes = (0..4)
            .map(|offset| moved[self.seat.plus(offset).index()])
            .collect();

        Some(match outcome {
            Outcome::Win { winners, discarder } => {
                let wins: Vec<WinView> = winners
                    .iter()
                    .map(|(seat, score)| {
                        let player = &self.hand.players[seat.index()];
                        let mut hand = player.hand;
                        // A hand won by discard does not hold the tile it
                        // won on; one won by self-draw does.
                        if discarder.is_none() {
                            hand.remove(score.winning_tile);
                        }
                        let ura = if player.has_riichi() {
                            self.hand.wall.ura_indicators()
                        } else {
                            Vec::new()
                        };
                        let ura_dora = if score.dora == 0 {
                            0
                        } else {
                            let mut all = player.visible_to_self();
                            if discarder.is_some() {
                                all.add(score.winning_tile);
                            }
                            ura.iter()
                                .map(|indicator| all.count(indicator.dora()))
                                .sum()
                        };
                        WinView {
                            seat: wind_name(*seat).to_string(),
                            by: if discarder.is_some() {
                                "discard"
                            } else {
                                "self-draw"
                            }
                            .to_string(),
                            from: discarder.map(|from| wind_name(from).to_string()),
                            hand: hand.tiles().map(|tile| tile.to_string()).collect(),
                            melds: meld_views(&self.hand, *seat),
                            winning_tile: score.winning_tile.to_string(),
                            yaku: score
                                .yaku
                                .iter()
                                .map(|(yaku, han)| YakuView {
                                    id: yaku_view::identity(*yaku),
                                    tile: yaku_view::value_tile(*yaku, *seat, self.hand.round),
                                    name: yaku.name().to_string(),
                                    han: *han,
                                })
                                .collect(),
                            scoring: yaku_view::scoring_view(
                                score,
                                &hand.tiles().collect::<Vec<_>>(),
                                &player.melds,
                                discarder.is_some(),
                            ),
                            han: score.han,
                            dora: score.dora,
                            dora_types: {
                                let mut types = dora_types(&self.hand);
                                if player.has_riichi() {
                                    types.extend(
                                        self.hand
                                            .wall
                                            .ura_indicators()
                                            .iter()
                                            .map(|tile| tile.dora().to_string()),
                                    );
                                }
                                types
                            },
                            dora_indicators: self
                                .hand
                                .wall
                                .dora_indicators()
                                .iter()
                                .map(ToString::to_string)
                                .collect(),
                            ura_indicators: ura.iter().map(ToString::to_string).collect(),
                            ura_dora,
                            fu: score.fu,
                            limit: score.limit.map(|limit| limit.name().to_string()),
                            payment: describe_payment(
                                score,
                                matches!(seat, Wind::East),
                                discarder.is_some(),
                            ),
                            payments: PaymentsView {
                                total: score.payments.total,
                                from_dealer: score.payments.from_dealer,
                                from_each_other: score.payments.from_each_other,
                            },
                            bets: moved[seat.index()] - score.payments.total as i32,
                        }
                    })
                    .collect();
                let how = match discarder {
                    // A win on a quad being declared robs it: nobody
                    // discarded the tile (EMA section 3.3.13). Only the
                    // quad going ahead clears the mark, so a hand won on
                    // the quad still carries it.
                    Some(from) if self.hand.robbable_quad.is_some() => {
                        format!("robs {}'s quad", seat_title(*from))
                    }
                    Some(from) => format!("wins on {}'s discard", seat_title(*from)),
                    None => "wins by self-draw".to_string(),
                };
                let line = winners
                    .iter()
                    .map(|(seat, _)| format!("{} {how}", seat_title(*seat)))
                    .collect::<Vec<String>>()
                    .join("; ");
                OutcomeView {
                    kind: "win".to_string(),
                    line,
                    wins,
                    tenpai: Vec::new(),
                    changes,
                }
            }
            Outcome::ExhaustiveDraw { tenpai } => OutcomeView {
                kind: "draw".to_string(),
                line: if tenpai.is_empty() {
                    "Exhaustive draw, nobody waiting".to_string()
                } else {
                    "Exhaustive draw".to_string()
                },
                wins: Vec::new(),
                tenpai: tenpai
                    .iter()
                    .map(|seat| wind_name(*seat).to_string())
                    .collect(),
                changes,
            },
        })
    }

    fn note(&mut self, seat: Wind, what: &str) {
        // Seats read as names in the commentary, not as identifiers.
        let name = seat_title(seat);
        self.log.push(format!("{name} {what}"));
    }

    /// Settles every seat's answer to the tile on the table, and notes those
    /// that took it: a chii that another player's pon beat was never made,
    /// and in the history it read as if it had been. A win on a quad being
    /// declared robs it, as the result says, rather than taking a discard
    /// (EMA section 3.3.13).
    fn settle_calls(&mut self, answers: &[(Wind, Call)]) -> Result<(), JsValue> {
        let robbing = self.hand.robbable_quad.is_some();
        self.hand.resolve_calls(answers).map_err(refused)?;
        for (seat, call) in riichi_core::game::standing_answers(answers) {
            match call {
                Call::Ron if robbing => self.note(seat, "robs the quad"),
                _ => self.note(seat, &describe_call(call).label),
            }
        }
        Ok(())
    }
}

/// A call is judged from the responder's information before any answers are
/// resolved. Do not invent a subsequent discard or a hidden kan replacement
/// merely to fill in the turn-action metrics.
fn describe_call_review(hand: &Hand, seat: Wind, played: Call, adviser: &mut Bot) -> NoteView {
    let offered = hand
        .legal_calls()
        .into_iter()
        .find(|(who, _)| *who == seat)
        .map(|(_, calls)| calls)
        .expect("a recorded response was offered to its player");
    let advised = adviser.call(hand, seat, &offered);
    let agreed = played == advised;
    let reason = if agreed {
        "the call the adviser would have made"
    } else if advised == Call::Ron {
        review::Reason::Win.line()
    } else if advised == Call::Pass {
        if Wind::ALL
            .iter()
            .any(|other| *other != seat && hand.players[other.index()].has_riichi())
        {
            "the adviser avoids calling while an opponent has declared riichi"
        } else {
            "the adviser would not call here"
        }
    } else if played == Call::Pass {
        "the adviser would call here"
    } else {
        // Two calls of one tile: a number only where it tells them apart.
        let player = &hand.players[seat.index()];
        let distance = |call: &Call| {
            let (_, tile) = hand.pending_discard?;
            riichi_core::bot::distance_after_call(player, tile, call)
        };
        if distance(&advised) < distance(&played) {
            "the advised call leaves the hand closer to complete"
        } else {
            "the adviser would make the other call"
        }
    };
    let played = describe_call(played);
    let advised = describe_call(advised);
    NoteView {
        turn: hand.discards_made.max(1),
        played: played.label,
        played_kind: played.kind,
        played_tile: played.tile,
        call_tile: hand.pending_discard.map(|(_, tile)| tile.to_string()),
        call_from: hand
            .pending_discard
            .map(|(from, _)| seat_title(from).into()),
        advised: advised.label,
        advised_tile: advised.tile,
        agreed,
        shanten_played: None,
        shanten_advised: None,
        acceptance_played: None,
        acceptance_advised: None,
        danger_played: "quiet".into(),
        danger_advised: "quiet".into(),
        dora_played: 0,
        dora_advised: 0,
        dora_types: dora_types(hand),
        reason: reason.into(),
    }
}

fn refused(error: riichi_core::game::Error) -> JsValue {
    JsValue::from_str(&format!("the engine refused that: {error:?}"))
}

/// Where each player of a finished game placed, best first. `seating` says
/// who sat in each seat of the last hand, and `you` who is the person playing.
fn standing_rows(table: &Table, seating: [usize; 4], you: usize) -> Vec<StandingView> {
    let totals = table.final_scores();
    let mut order: Vec<usize> = (0..4).collect();
    order.sort_by_key(|player| core::cmp::Reverse(table.scores[*player]));
    order
        .into_iter()
        .map(|player| {
            let score = table.scores[player];
            let seat = seating.iter().position(|who| *who == player);
            StandingView {
                player,
                tied: table.scores.iter().filter(|other| **other == score).count() > 1,
                place: 1 + table.scores.iter().filter(|other| **other > score).count(),
                seat: wind_name(Wind::ALL[seat.expect("four players")]).to_string(),
                score,
                uma: totals[player] - (score - riichi_core::table::RETURN_SCORE),
                total: totals[player],
                you: player == you,
            }
        })
        .collect()
}

/// A tile named the way a person would say it, for the commentary.
fn tile_words(tile: Tile) -> String {
    use riichi_core::Suit;
    if tile.is_honour() {
        return match tile.rank() {
            1 => "east wind",
            2 => "south wind",
            3 => "west wind",
            4 => "north wind",
            5 => "white dragon",
            6 => "green dragon",
            _ => "red dragon",
        }
        .to_string();
    }
    let suit = match tile.suit() {
        Suit::Characters => "characters",
        Suit::Circles => "circles",
        Suit::Bamboo => "bamboo",
        Suit::Honours => "honours",
    };
    format!("{} {suit}", tile.rank())
}

fn wind_name(wind: Wind) -> &'static str {
    match wind {
        Wind::East => "east",
        Wind::South => "south",
        Wind::West => "west",
        Wind::North => "north",
    }
}

/// The same seat, written as a name rather than an identifier.
fn seat_title(wind: Wind) -> &'static str {
    match wind {
        Wind::East => "East",
        Wind::South => "South",
        Wind::West => "West",
        Wind::North => "North",
    }
}

fn meld_kind_name(kind: riichi_core::MeldKind) -> &'static str {
    use riichi_core::MeldKind::*;
    match kind {
        Chii => "chii",
        Pon => "pon",
        ClaimedKan => "claimed-kan",
        ExtendedKan => "extended-kan",
        ConcealedKan => "concealed-kan",
    }
}

fn claimed_from_name(from: riichi_core::ClaimedFrom) -> &'static str {
    use riichi_core::ClaimedFrom::*;
    match from {
        Left => "left",
        Across => "across",
        Right => "right",
        SelfDrawn => "self",
    }
}

fn describe_action(action: Action) -> ActionView {
    match action {
        Action::Discard(tile) => ActionView {
            kind: "discard".into(),
            tile: Some(tile.to_string()),
            label: format!("discards the {}", tile_words(tile)),
        },
        Action::Riichi(tile) => ActionView {
            kind: "riichi".into(),
            tile: Some(tile.to_string()),
            label: format!("declares riichi on the {}", tile_words(tile)),
        },
        Action::Tsumo => ActionView {
            kind: "tsumo".into(),
            tile: None,
            label: "wins by self-draw".into(),
        },
        Action::ConcealedKan(tile) => ActionView {
            kind: "concealed-kan".into(),
            tile: Some(tile.to_string()),
            label: format!("declares a quad of {}", tile_words(tile)),
        },
        Action::ExtendedKan(tile) => ActionView {
            kind: "extended-kan".into(),
            tile: Some(tile.to_string()),
            label: format!("extends a triplet of {}", tile_words(tile)),
        },
    }
}

fn describe_call(call: Call) -> ActionView {
    match call {
        Call::Ron => ActionView {
            kind: "ron".into(),
            tile: None,
            label: "wins on the discard".into(),
        },
        Call::Pon => ActionView {
            kind: "pon".into(),
            tile: None,
            label: "calls a triplet".into(),
        },
        Call::Kan => ActionView {
            kind: "kan".into(),
            tile: None,
            label: "calls a quad".into(),
        },
        Call::Chii(low) => ActionView {
            kind: "chii".into(),
            tile: Some(low.to_string()),
            label: format!("calls a sequence from the {}", tile_words(low)),
        },
        Call::Pass => ActionView {
            kind: "pass".into(),
            tile: None,
            label: "passes".into(),
        },
    }
}

/// Presentation-only information comes from the authoritative event log. This
/// keeps the training/scoring Meld representation unchanged. A kakan extends an
/// existing pon, so it must not occupy a new slot in this list.
fn meld_views(hand: &Hand, seat: Wind) -> Vec<MeldView> {
    use riichi_core::mjai::Event;
    let claimed: Vec<Option<Tile>> = hand
        .log
        .iter()
        .filter_map(|event| match event {
            Event::Chi { actor, tile, .. }
            | Event::Pon { actor, tile, .. }
            | Event::Daiminkan { actor, tile, .. }
                if *actor == seat =>
            {
                Some(Some(*tile))
            }
            Event::Ankan { actor, .. } if *actor == seat => Some(None),
            _ => None,
        })
        .collect();
    hand.players[seat.index()]
        .melds
        .iter()
        .enumerate()
        .map(|(slot, meld)| MeldView {
            kind: meld_kind_name(meld.kind).to_string(),
            tiles: meld.tiles().iter().map(ToString::to_string).collect(),
            from: claimed_from_name(meld.from).to_string(),
            claimed_tile: claimed
                .get(slot)
                .copied()
                .flatten()
                .map(|tile| tile.to_string()),
        })
        .collect()
}

fn dora_types(hand: &Hand) -> Vec<String> {
    hand.wall
        .dora_indicators()
        .iter()
        .map(|tile| tile.dora().to_string())
        .collect()
}

/// What a hand is worth, said the way a table would say it.
fn describe_payment(score: &riichi_core::score::Score, dealer: bool, by_discard: bool) -> String {
    let payments = score.payments;
    if by_discard {
        return format!("{} from the discarder", payments.from_discarder);
    }
    if dealer {
        format!("{} from each", payments.from_each_other)
    } else {
        format!(
            "{} from the dealer and {} from the others",
            payments.from_dealer, payments.from_each_other
        )
    }
}

/// How exposed a tile was, in a word.
fn danger_name(danger: review::Danger) -> &'static str {
    match danger {
        review::Danger::Quiet => "quiet",
        review::Danger::Safe => "safe",
        review::Danger::Live => "live",
    }
}

/// A tile the page named, if it named one.
fn tile_named(tile: Option<String>) -> Result<Option<Tile>, JsValue> {
    tile.map(|text| {
        text.parse::<Tile>()
            .map_err(|error| JsValue::from_str(&format!("not a tile: {error}")))
    })
    .transpose()
}

/// The turn move a page names as `choices` named it, if it names one.
fn action_named(kind: &str, tile: Option<Tile>) -> Option<Action> {
    match (kind, tile) {
        ("discard", Some(tile)) => Some(Action::Discard(tile)),
        ("riichi", Some(tile)) => Some(Action::Riichi(tile)),
        ("tsumo", _) => Some(Action::Tsumo),
        ("concealed-kan", Some(tile)) => Some(Action::ConcealedKan(tile)),
        ("extended-kan", Some(tile)) => Some(Action::ExtendedKan(tile)),
        _ => None,
    }
}

/// The tile an action puts down, if it puts one down.
fn action_tile(action: Action) -> Option<Tile> {
    match action {
        Action::Discard(tile) | Action::Riichi(tile) => Some(tile),
        Action::ConcealedKan(tile) | Action::ExtendedKan(tile) => Some(tile),
        Action::Tsumo => None,
    }
}

#[cfg(test)]
mod ui_review_tests {
    use super::*;

    fn pending_reach_game() -> Game {
        let mut game = Game::new(81.0, Some("neural".into()));
        game.player = 3;
        game.seat = Wind::North;
        game.hand_seating = [0, 1, 2, 3];
        game.hand.turn = Wind::East;
        game.hand.phase = Phase::Act;
        game.hand.players[0].hand = "123m123p123s11122z".parse().unwrap();
        game.hand.drawn = Some("2z".parse().unwrap());
        assert!(may_reach_from(&game.hand, Wind::East));
        assert!(game.play_opponent_mortal(MORTAL_REACH).unwrap());
        assert!(game.pending_reach_for(Wind::East));
        game
    }

    #[test]
    fn club_recovery_clears_only_the_abandoned_reach() {
        let mut game = pending_reach_game();
        game.continue_opponent_with_club(0).unwrap();
        assert_eq!(game.mortal_awaiting_riichi, None);
        // The next trained player's ordinary discard must not become the
        // second half of a different player's abandoned declaration.
        game.hand.turn = Wind::South;
        game.hand.players[1].hand = "147m147p147s12345z".parse().unwrap();
        game.hand.drawn = Some("5z".parse().unwrap());
        assert!(!game.pending_reach_for(Wind::South));
        let mask = game.opponent_mask_mortal();
        assert!(mask[..34].iter().any(|flag| *flag != 0));
        assert_eq!(mask[MORTAL_REACH], 0);
        assert!(game.external_for(Wind::South));
    }

    #[test]
    fn global_club_recovery_clears_pending_reach() {
        let mut game = pending_reach_game();
        game.continue_with_club().unwrap();
        assert_eq!(game.mortal_awaiting_riichi, None);
    }

    #[test]
    fn pending_reach_is_bound_to_player_and_discard_position() {
        let mut game = pending_reach_game();
        assert!(!game.pending_reach_for(Wind::South));
        game.hand.discards_made += 1;
        assert!(!game.pending_reach_for(Wind::East));
    }

    /// East, a trained opponent, to act holding `hand`, which includes the
    /// tile it has just drawn, `drawn`, with nothing declared.
    pub(super) fn east_to_act(hand: &str, drawn: &str) -> Game {
        let mut game = Game::new(81.0, Some("neural".into()));
        game.player = 3;
        game.seat = Wind::North;
        game.hand_seating = [0, 1, 2, 3];
        game.hand.turn = Wind::East;
        game.hand.phase = Phase::Act;
        game.hand.players[0].hand = hand.parse().unwrap();
        game.hand.drawn = Some(drawn.parse().unwrap());
        game
    }

    #[test]
    fn mortals_red_fives_mean_nothing_at_our_tables() {
        // Our rules have no red fives. Opened as aliases of the plain fives,
        // Mortal's 34 to 36 split a five's weight in two and let the network
        // pick a move it was never trained to value; `neural/zoo.py`
        // translates the same way.
        for red in 34..37 {
            assert!(meanings(red).is_empty(), "Mortal's {red} means something");
            assert_eq!(mortal_discard(red), None);
        }
        // (A refused move is answered with a JsValue, which a native test
        // cannot build, so the refusals are read from the translation that
        // `play_opponent_mortal` asks.)
        let mut game = east_to_act("555m555p555s11223z", "3z");
        let open = mortal_mask_of(&game.hand, Wind::East, false);
        assert!(open[4] && open[13] && open[22]);
        assert!(!open[34..37].iter().any(|flag| *flag));
        for red in 34..37 {
            for after_reach in [false, true] {
                assert_eq!(
                    move_from_mortal(&game.hand, Wind::East, red, after_reach),
                    None
                );
                assert_eq!(
                    action_from_mortal(&game.hand, Wind::East, red, after_reach),
                    -1
                );
            }
        }
        for plain in [4, 13, 22] {
            assert_eq!(mortal_action_for(encoding::DISCARD + plain), plain as i32);
        }
        assert_eq!(game.opponent_mask_mortal()[34..37], [0, 0, 0]);
        assert!(!game.play_opponent_mortal(4).unwrap());
    }

    #[test]
    fn a_declared_reach_names_a_plain_five_and_never_a_red_one() {
        // Throwing the drawn five leaves a single south wind to wait on, so
        // the five may be thrown with the declaration.
        let mut game = east_to_act("1235m123p123s1112z", "5m");
        assert!(game.play_opponent_mortal(MORTAL_REACH).unwrap());
        let mask = game.opponent_mask_mortal();
        assert_eq!(mask[4], 1);
        assert_eq!(mask[34..37], [0, 0, 0]);
        assert_eq!(move_from_mortal(&game.hand, Wind::East, 34, true), None);
        assert_eq!(
            move_from_mortal(&game.hand, Wind::East, 4, true),
            Some(encoding::RIICHI_DISCARD + 4)
        );
        assert!(!game.play_opponent_mortal(4).unwrap());
        assert!(game.hand.players[0].has_riichi());
    }

    #[test]
    fn second_reach_answer_finishes_and_clears_the_declaration() {
        let mut game = pending_reach_game();
        let tile = game.opponent_mask_mortal()[..34]
            .iter()
            .position(|flag| *flag != 0)
            .unwrap();
        assert!(!game.play_opponent_mortal(tile).unwrap());
        assert_eq!(game.mortal_awaiting_riichi, None);
        assert!(game.hand.players[0].has_riichi());
    }

    fn shared_window(human_wins: bool) -> Game {
        let mut game = Game::new(287.0, Some("neural".into()));
        game.player = 2;
        game.seat = Wind::West;
        game.hand_seating = [0, 1, 2, 3];
        let hands = [
            "3m123456789p1112s",
            "12m123456789p11z",
            if human_wins {
                "12m123456789p22z"
            } else {
                "33m123456789s55p"
            },
            "147m147p147s1234z",
        ];
        for (index, text) in hands.iter().enumerate() {
            game.hand.players[index].hand = text.parse().unwrap();
            game.hand.players[index].discards.clear();
        }
        game.hand.turn = Wind::East;
        game.hand.phase = Phase::Act;
        game.hand.drawn = Some("3m".parse().unwrap());
        game.hand.first_turns_unbroken = false;
        game.hand
            .act(Action::Discard("3m".parse().unwrap()))
            .unwrap();
        assert!(game
            .hand
            .legal_calls()
            .iter()
            .any(|(seat, calls)| *seat == Wind::South && calls.contains(&Call::Ron)));
        game
    }

    #[test]
    fn reviews_keep_every_call_from_the_responders_original_position() {
        for external in [false, true] {
            for call in [
                Call::Pass,
                Call::Ron,
                Call::Pon,
                Call::Kan,
                Call::Chii("1m".parse().unwrap()),
            ] {
                let mut game = shared_window(matches!(call, Call::Pass | Call::Ron));
                game.external = external;
                match call {
                    Call::Kan => {
                        game.hand.players[Wind::West.index()].hand =
                            "333m123456s1155z".parse().unwrap();
                    }
                    Call::Chii(_) => {
                        game.player = 1;
                        game.seat = Wind::South;
                    }
                    _ => {}
                }
                // What the responder saw, before anybody's answer was known.
                let planes = game.agent_observation_mortal();
                let before = game.hand.clone();
                let seat = game.seat;
                let choice = describe_call(call);
                game.choose(&choice.kind, choice.tile.clone()).unwrap();
                assert_eq!(game.decisions.len(), 1, "{external}: {call:?}");
                let decision = &game.decisions[0];
                assert_eq!(decision.position, before);
                assert_eq!(decision.seat, seat);
                assert_eq!(decision.played, ReviewedMove::Call(call));
                assert_eq!(game.review_observation_mortal(0).unwrap(), planes);
                let mask = |seat| -> Vec<u8> {
                    mortal_mask_of(&before, seat, false)
                        .into_iter()
                        .map(u8::from)
                        .collect()
                };
                assert_eq!(game.review_mask_mortal(0).unwrap(), mask(seat));
                assert_ne!(game.review_mask_mortal(0).unwrap(), mask(before.turn));

                while !game.asking.is_empty() {
                    game.play_opponent(encoding::PASS).unwrap();
                }
                assert_eq!(game.decisions.len(), 1, "resolution must not record twice");
                let after = game.hand.clone();
                let notes = game.review_notes();
                assert_eq!(notes.len(), 1);
                let note = &notes[0];
                assert_eq!(note.played_kind, choice.kind);
                assert_eq!(note.played_tile, choice.tile);
                assert_eq!(note.call_tile.as_deref(), Some("3m"));
                assert_eq!(note.call_from.as_deref(), Some("East"));
                assert_eq!(note.shanten_played, None);
                assert_eq!(note.shanten_advised, None);
                assert_eq!(note.acceptance_played, None);
                assert_eq!(note.acceptance_advised, None);
                if call == Call::Pass {
                    assert!(!note.agreed);
                    assert_eq!(note.advised, "wins on the discard");
                    assert_eq!(note.reason, "the adviser would take the available win");
                }
                assert_eq!(game.hand, after, "reviewing must not change the game");
            }
        }
    }

    /// Of two calls of one tile a number is named only where it tells them
    /// apart: a call that leaves the hand as near is just the other one. And
    /// where one of the two passes, that is all that is known.
    #[test]
    fn a_call_is_told_from_the_advisers_by_what_sets_them_apart() {
        // East throws the 6 bamboo, which South may take in three sequences.
        let mut hand = shared_window(false).hand;
        let six: Tile = "6s".parse().unwrap();
        hand.pending_discard = Some((Wind::East, six));
        hand.players[0].discards.last_mut().unwrap().tile = six;
        let told = |held: &str, played: Call| {
            let mut hand = hand.clone();
            hand.players[Wind::South.index()].hand = held.parse().unwrap();
            let mut club = Bot::with_style(1, Style::club());
            let note = describe_call_review(&hand, Wind::South, played, &mut club);
            (note.agreed, note.reason)
        };
        let chii = |low: &str| Call::Chii(low.parse().unwrap());
        for (held, played, agreed, reason) in [
            // The 6-7-8 it takes leaves the hand one from waiting, and so
            // does the 4-5-6; the 5-6-7 brings it no nearer.
            (
                "566m22777p4578s6z",
                chii("6s"),
                true,
                "the call the adviser would have made",
            ),
            (
                "566m22777p4578s6z",
                chii("4s"),
                false,
                "the adviser would make the other call",
            ),
            (
                "566m22777p4578s6z",
                chii("5s"),
                false,
                "the advised call leaves the hand closer to complete",
            ),
            (
                "566m22777p4578s6z",
                Call::Pass,
                false,
                "the adviser would call here",
            ),
            // A pair of dragons in the way of All Simples.
            (
                "566m2277p4578s66z",
                chii("4s"),
                false,
                "the adviser would not call here",
            ),
        ] {
            assert_eq!(told(held, played), (agreed, reason.to_string()), "{held}");
        }
    }

    /// A self-draw passed up is said in the words of a ron passed up, and a
    /// riichi not declared as just that. Neither has numbers beside it, and
    /// `review_measure` gives the move's own all the same.
    #[test]
    fn a_win_or_a_riichi_passed_up_is_said_without_numbers() {
        for (hand, thrown, advised, reason) in [
            (
                "123456789m11p234p",
                "4p",
                "wins by self-draw",
                "the adviser would take the available win",
            ),
            (
                "123456789m11p23p9s",
                "9s",
                "declares riichi on the 9 bamboo",
                "the adviser would declare riichi",
            ),
        ] {
            let mut game = east_to_act(hand, thrown);
            game.player = 0;
            game.seat = Wind::East;
            game.choose("discard", Some(thrown.to_string())).unwrap();
            let notes = game.review_notes();
            assert_eq!(notes.len(), 1);
            let note = &notes[0];
            assert_eq!((note.advised.as_str(), note.agreed), (advised, false));
            assert_eq!(note.reason, reason);
            assert_eq!((note.shanten_played, note.shanten_advised), (None, None));
            assert_eq!(
                (note.acceptance_played, note.acceptance_advised),
                (None, None)
            );
            let played = Action::Discard(thrown.parse().unwrap());
            let measure = game.measure_at(0, played).unwrap().unwrap();
            assert_eq!(measure.shanten, 0, "{thrown} leaves the hand waiting");
        }
    }

    #[test]
    fn human_pon_cannot_preempt_an_opponents_ron() {
        let mut game = shared_window(false);
        game.choose("pon", None).unwrap();
        assert_eq!(game.hand.phase, Phase::CallWindow);
        assert!(game.asking.contains(&Wind::South));
        game.play_opponent(encoding::RON).unwrap();
        // Any other eligible players must still answer before resolution.
        while !game.asking.is_empty() {
            game.play_opponent(encoding::PASS).unwrap();
        }
        match game.hand.outcome.as_ref().unwrap() {
            Outcome::Win { winners, .. } => assert_eq!(
                winners.iter().map(|(seat, _)| *seat).collect::<Vec<_>>(),
                vec![Wind::South]
            ),
            _ => panic!("ron must win over pon"),
        }
        assert!(game.hand.players[Wind::West.index()].melds.is_empty());
    }

    #[test]
    fn a_human_ron_does_not_suppress_another_ron() {
        let mut game = shared_window(true);
        game.choose("ron", None).unwrap();
        assert_eq!(game.hand.phase, Phase::CallWindow);
        game.play_opponent(encoding::RON).unwrap();
        while !game.asking.is_empty() {
            game.play_opponent(encoding::PASS).unwrap();
        }
        match game.hand.outcome.as_ref().unwrap() {
            Outcome::Win { winners, .. } => assert_eq!(
                winners.iter().map(|(seat, _)| *seat).collect::<Vec<_>>(),
                vec![Wind::South, Wind::West]
            ),
            _ => panic!("both winning claims must be retained"),
        }
    }

    #[test]
    fn equal_points_share_placement_but_never_share_player_identity() {
        let mut game = Game::new(2.0, Some("beginner".into()));
        game.table.scores = [33400, 33400, 26600, 26600];
        let rows = game.standing_rows();
        assert_eq!(
            rows.iter().map(|row| row.place).collect::<Vec<_>>(),
            vec![1, 1, 3, 3]
        );
        assert!(rows.iter().all(|row| row.tied));
        let mut ids = rows.iter().map(|row| row.player).collect::<Vec<_>>();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 4);
    }
    #[test]
    fn mixed_native_ron_is_not_suppressed_by_human_pon_or_neural_pass() {
        let mut game = shared_window(false);
        game.controllers[Wind::South.index()] = Controller::Club;
        game.controllers[Wind::North.index()] = Controller::Neural;
        game.hand.players[Wind::North.index()].hand = "12m123456789p33z".parse().unwrap();
        game.choose("pon", None).unwrap();
        assert_eq!(game.hand.phase, Phase::CallWindow);
        assert_eq!(game.asking, vec![Wind::North]);
        assert!(game.gathered.contains(&(Wind::South, Call::Ron)));
        assert_eq!(game.opponent_player(), Some(3));
        game.play_opponent(encoding::PASS).unwrap();
        match game.hand.outcome.as_ref().unwrap() {
            Outcome::Win { winners, .. } => assert_eq!(
                winners.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
                vec![Wind::South]
            ),
            _ => panic!("native ron must beat the human pon"),
        }
        assert!(game.hand.players[Wind::West.index()].melds.is_empty());
    }

    #[test]
    fn three_controllers_can_all_win_the_same_discard() {
        let mut game = shared_window(true);
        game.controllers[Wind::South.index()] = Controller::Beginner;
        game.hand.players[Wind::North.index()].hand = "12m123456789p33z".parse().unwrap();
        game.choose("ron", None).unwrap();
        assert_eq!(game.asking, vec![Wind::North]);
        assert!(game.gathered.contains(&(Wind::South, Call::Ron)));
        game.play_opponent(encoding::RON).unwrap();
        match game.hand.outcome.as_ref().unwrap() {
            Outcome::Win { winners, .. } => assert_eq!(winners.len(), 3),
            _ => panic!("all three winning claims must be retained"),
        }
    }

    #[test]
    fn mixed_claim_recovery_preserves_human_and_other_neural_answers() {
        let mut game = shared_window(true);
        game.hand.players[Wind::North.index()].hand = "12m123456789p33z".parse().unwrap();
        game.choose("ron", None).unwrap();
        game.play_opponent(encoding::RON).unwrap();
        assert_eq!(game.asking, vec![Wind::North]);
        game.continue_opponent_with_club(3).unwrap();
        assert_eq!(game.controllers[1], Controller::Neural);
        assert_eq!(game.controllers[3], Controller::Club);
        match game.hand.outcome.as_ref().unwrap() {
            Outcome::Win { winners, .. } => assert_eq!(winners.len(), 3),
            _ => panic!("fallback must not erase earlier winning claims"),
        }
    }

    #[test]
    fn custom_controller_identity_survives_every_wind_and_final_settlement() {
        let mut game = Game::with_opponents(81.0, "beginner", "neural", "club").unwrap();
        let human = game.player;
        let controllers = game.controllers;
        for _ in 0..8 {
            for offset in 1..4 {
                let who = game.hand_seating[game.seat.plus(offset).index()];
                assert_eq!(who, (human + offset) % 4);
                assert_eq!(game.controllers[who], controllers[who]);
            }
            game.hand.phase = Phase::Over;
            game.hand.outcome = Some(Outcome::ExhaustiveDraw { tenpai: Vec::new() });
            game.next_hand().unwrap();
        }
        assert!(game.table.finished);
        assert_eq!(game.controllers, controllers);
        assert_eq!(game.hand_seating[game.seat.index()], human);
    }

    /// East, the player, holds a triplet of 1 circles claimed from the left
    /// and has just drawn the fourth. South, a trained opponent, waits on
    /// the 1 circles with riichi declared, so adding it to the triplet opens
    /// a window the page has to answer for South.
    fn quad_to_rob() -> Game {
        let mut game = Game::new(81.0, Some("neural".into()));
        game.player = 0;
        game.seat = Wind::East;
        game.hand_seating = [0, 1, 2, 3];
        game.hand.turn = Wind::East;
        game.hand.phase = Phase::Act;
        game.hand.just_claimed = None;
        let tile: Tile = "1p".parse().unwrap();
        let east = &mut game.hand.players[0];
        east.melds = vec![riichi_core::Meld {
            kind: riichi_core::MeldKind::Pon,
            tile,
            from: riichi_core::ClaimedFrom::Left,
        }];
        east.hand = "234m567m789s1p5s".parse().unwrap();
        game.hand.drawn = Some(tile);
        let south = &mut game.hand.players[1];
        south.hand = "23p456p789p111z22z".parse().unwrap();
        south.discards.clear();
        south.riichi = riichi_core::score::Riichi::Declared;
        south.riichi_order = Some(0);
        south.furiten = false;
        south.temporary_furiten = false;
        game
    }

    #[test]
    fn a_quad_that_may_be_robbed_shows_no_drawn_tile_and_robbing_it_is_said_so() {
        let mut game = quad_to_rob();
        game.choose("extended-kan", Some("1p".into())).unwrap();
        game.play_on().unwrap();
        assert_eq!(game.hand.phase, Phase::CallWindow);
        assert_eq!(
            game.opponent_player(),
            Some(1),
            "the page answers for South"
        );
        // The hand beside the quad, and no fifth 1 circles held apart.
        let held = |view: &TableView| (view.seats[0].hand.join(" "), view.seats[0].drawn.clone());
        let view = game.table_view();
        assert_eq!(view.phase, "call");
        assert_eq!(
            held(&view),
            ("2m 3m 4m 5m 6m 7m 5s 7s 8s 9s".to_string(), None)
        );

        game.play_opponent(encoding::RON).unwrap();
        while !game.asking.is_empty() {
            game.play_opponent(encoding::PASS).unwrap();
        }
        assert_eq!(game.hand.phase, Phase::Over);
        let view = game.table_view();
        assert_eq!(
            held(&view),
            ("2m 3m 4m 5m 6m 7m 5s 7s 8s 9s".to_string(), None),
            "nor once it is robbed"
        );
        // Nobody discarded the 1 circles: the result and the history say
        // the quad was robbed.
        let outcome = view.outcome.expect("South won");
        assert_eq!(outcome.line, "South robs East's quad");
        assert!(
            game.log.iter().any(|line| line == "South robs the quad"),
            "{:?}",
            game.log
        );
        assert!(
            !game.log.iter().any(|line| line.contains("discard")),
            "{:?}",
            game.log
        );
    }

    /// The page writes a win's headline from these numbers, so they must be
    /// the payments the sentence beside them names.
    #[test]
    fn a_win_is_worth_the_same_in_numbers_as_in_words() {
        for winner in [Wind::East, Wind::South] {
            let mut game = Game::new(81.0, Some("club".into()));
            game.hand.first_turns_unbroken = false;
            // Somebody has discarded, so the dealer's draw is no blessing.
            game.hand.players[3]
                .discards
                .push(riichi_core::game::Discard {
                    tile: "9p".parse().unwrap(),
                    order: 0,
                    drawn: false,
                    riichi: false,
                    claimed: false,
                });
            game.hand.turn = winner;
            game.hand.phase = Phase::Act;
            game.hand.players[winner.index()].hand = "123m456m789m123p55s".parse().unwrap();
            game.hand.drawn = Some("5s".parse().unwrap());
            game.hand.act(Action::Tsumo).unwrap();
            let outcome = game.describe_outcome().unwrap();
            let win = &outcome.wins[0];
            let paid = &win.payments;
            if winner == Wind::East {
                assert_eq!(paid.from_dealer, 0);
                assert_eq!(paid.total, 3 * paid.from_each_other);
                assert_eq!(win.payment, format!("{} from each", paid.from_each_other));
            } else {
                assert!(paid.from_dealer > paid.from_each_other);
                assert_eq!(paid.total, paid.from_dealer + 2 * paid.from_each_other);
                assert_eq!(
                    win.payment,
                    format!(
                        "{} from the dealer and {} from the others",
                        paid.from_dealer, paid.from_each_other
                    )
                );
            }
        }
        // A win by discard is paid by the discarder alone, here for a quad.
        let mut game = quad_to_rob();
        game.choose("extended-kan", Some("1p".into())).unwrap();
        game.play_on().unwrap();
        game.play_opponent(encoding::RON).unwrap();
        while !game.asking.is_empty() {
            game.play_opponent(encoding::PASS).unwrap();
        }
        let outcome = game.describe_outcome().unwrap();
        let win = &outcome.wins[0];
        assert_eq!(
            (win.payments.from_dealer, win.payments.from_each_other),
            (0, 0)
        );
        assert_eq!(
            win.payment,
            format!("{} from the discarder", win.payments.total)
        );
    }

    /// At a table of bots alone the player is asked first, and the bots then
    /// answer the same discard: what they do is said in the hand's history,
    /// as it is when the player is not asked at all.
    #[test]
    fn a_bots_answer_to_a_discard_the_player_passed_is_noted() {
        // East's 3 characters: West, the player, could pon it and South wins
        // on it.
        let mut game = shared_window(false);
        game.external = false;
        game.controllers = [Controller::Club; 4];
        game.choose("pass", None).unwrap();
        assert!(matches!(game.hand.outcome, Some(Outcome::Win { .. })));
        assert_eq!(game.log, ["South wins on the discard"]);

        // East's red dragon: South, the player, could win on it, and West,
        // holding a pair of it, pons it.
        let mut game = Game::new(287.0, Some("club".into()));
        game.player = 1;
        game.seat = Wind::South;
        game.hand_seating = [0, 1, 2, 3];
        let hands = [
            "568m268p2358s3457z",
            "123456789m123p7z",
            "239m1459p167s177z",
            "147m147p147s1234z",
        ];
        for (index, text) in hands.iter().enumerate() {
            game.hand.players[index].hand = text.parse().unwrap();
            game.hand.players[index].discards.clear();
        }
        let red: Tile = "7z".parse().unwrap();
        game.hand.turn = Wind::East;
        game.hand.phase = Phase::Act;
        game.hand.drawn = Some(red);
        game.hand.first_turns_unbroken = false;
        game.hand.act(Action::Discard(red)).unwrap();
        let offered = game.hand.legal_calls();
        assert!(
            offered.contains(&(Wind::South, vec![Call::Ron, Call::Pass])),
            "{offered:?}"
        );
        assert!(
            offered.contains(&(Wind::West, vec![Call::Pon, Call::Pass])),
            "{offered:?}"
        );
        game.choose("pass", None).unwrap();
        assert_eq!(
            game.hand.players[Wind::West.index()].melds.len(),
            1,
            "West pons it"
        );
        assert_eq!(game.log, ["West calls a triplet"]);
    }

    /// EMA section 3.3.1: a triplet comes before a sequence, so the player's
    /// chii was never made, and the history does not say it was.
    #[test]
    fn a_call_another_beat_is_not_in_the_history() {
        let mut game = Game::new(287.0, Some("club".into()));
        game.player = 1;
        game.seat = Wind::South;
        game.hand_seating = [0, 1, 2, 3];
        let hands = [
            "5678m268p2358s345z",
            "56m123456789p11z",
            "77m159p159s12345z",
            "147m147p147s1234z",
        ];
        for (index, text) in hands.iter().enumerate() {
            game.hand.players[index].hand = text.parse().unwrap();
            game.hand.players[index].discards.clear();
        }
        // West answers with the triplet: the answer is put to the engine as
        // a bot's would be, whatever a bot would rather do.
        let seven: Tile = "7m".parse().unwrap();
        game.hand.turn = Wind::East;
        game.hand.phase = Phase::Act;
        game.hand.drawn = Some(seven);
        game.hand.first_turns_unbroken = false;
        game.hand.act(Action::Discard(seven)).unwrap();
        let chii = Call::Chii("5m".parse().unwrap());
        game.settle_calls(&[(Wind::South, chii), (Wind::West, Call::Pon)])
            .unwrap();
        assert!(game.hand.players[Wind::South.index()].melds.is_empty());
        assert_eq!(game.hand.players[Wind::West.index()].melds.len(), 1);
        assert_eq!(game.log, ["West calls a triplet"]);
    }

    /// A whole-game review asks for the numbers of moves the player did not
    /// make. The move they made gets its note's own numbers, where the note
    /// has any to compare, every other move open at the turn gets its own, a
    /// response to a discard has none, and a move that was not open is refused.
    #[test]
    fn a_recorded_turn_measures_every_move_that_was_open() {
        for seed in [5.0, 31.0, 81.0] {
            let mut game = Game::new(seed, Some("club".into()));
            // The player throws their first legal tile and passes every call.
            for _ in 0..400 {
                game.play_on().unwrap();
                match game.hand.phase {
                    Phase::Act => {
                        let tile = game
                            .hand
                            .legal_actions()
                            .into_iter()
                            .find_map(|action| match action {
                                Action::Discard(tile) => Some(tile),
                                _ => None,
                            })
                            .expect("a player always has a tile they may discard");
                        game.choose("discard", Some(tile.to_string())).unwrap();
                    }
                    Phase::CallWindow => game.choose("pass", None).unwrap(),
                    _ => break,
                }
            }
            let notes = game.review_notes();
            assert!(notes.len() > 3, "seed {seed}: {} decisions", notes.len());
            for (index, (note, decision)) in notes.iter().zip(&game.decisions).enumerate() {
                let ReviewedMove::Action(played) = decision.played else {
                    assert_eq!(game.measure_at(index, Action::Tsumo), Ok(None));
                    continue;
                };
                let measure = game.measure_at(index, played).unwrap().unwrap();
                let compares = ![review::Reason::Win, review::Reason::Riichi]
                    .iter()
                    .any(|reason| note.reason == reason.line());
                assert_eq!(compares.then_some(measure.shanten), note.shanten_played);
                assert_eq!(
                    compares.then_some(measure.acceptance),
                    note.acceptance_played
                );
                assert_eq!(measure.danger, note.danger_played);
                assert_eq!(measure.dora, note.dora_played);
                for action in decision.position.legal_actions() {
                    assert!(game.measure_at(index, action).unwrap().is_some());
                }
                let held = &decision.position.players[decision.seat.index()].hand;
                let absent = Tile::all()
                    .into_iter()
                    .find(|tile| held.count(*tile) == 0)
                    .expect("a hand never holds every kind");
                assert_eq!(
                    game.measure_at(index, Action::Discard(absent)),
                    Err("that move was not open at this decision")
                );
            }
            assert_eq!(
                game.measure_at(notes.len(), Action::Tsumo),
                Err("No recorded decision at this index")
            );
        }
    }
}

/// The whole game's log, read back the way Mortal reads a log.
#[cfg(test)]
mod game_log_tests {
    use super::*;
    use riichi::chi_type::ChiType;
    use riichi::mjai::Event as Read;
    use riichi::state::{ActionCandidate, PlayerState};
    use serde_json::Value;
    use std::collections::BTreeSet;

    /// The opening a game's log has when the page names nobody.
    const OPENING: &str =
        r#"{"type":"start_game","names":["player 0","player 1","player 2","player 3"]}"#;
    const CLOSE: &str = r#"{"type":"end_game"}"#;

    /// Plays a whole game the way the page plays it: `play_on` moves the
    /// opponents and the draws, the player answers through `choose`, and
    /// `next_hand` deals on. `stop` sees the game at every point the page
    /// waits at, which is the player's every decision, every hand's end and
    /// the end of the game.
    fn play_whole_game(game: &mut Game, mut stop: impl FnMut(&Game)) {
        for _ in 0..10_000 {
            game.play_on().expect("the table plays on");
            stop(game);
            if game.table.finished {
                return;
            }
            if game.hand_is_over() {
                game.next_hand().expect("the next hand is dealt");
                continue;
            }
            let choice = players_choice(game);
            game.choose(&choice.kind, choice.tile)
                .expect("the player chose a legal move");
        }
        panic!("the game did not finish");
    }

    /// The page words a payment from who paid it, so those must be the
    /// payments the hand was settled by.
    #[test]
    fn every_win_names_who_paid_it_and_how_much() {
        let (mut wins, mut drawn) = (0, 0);
        for seed in 1..=4u32 {
            let mut game = Game::new(f64::from(seed), Some("club".into()));
            play_whole_game(&mut game, |game| {
                let paid = game.payers();
                let Some(Outcome::Win { winners, discarder }) = &game.hand.outcome else {
                    assert!(paid.is_empty(), "seed {seed}");
                    return;
                };
                assert_eq!(paid.len(), winners.len(), "seed {seed}");
                for ((winner, score), win) in winners.iter().zip(&paid) {
                    let total: i32 = win.payers.iter().map(|payer| payer.points).sum();
                    assert_eq!(total, score.payments.total as i32, "seed {seed}");
                    let seats: Vec<&str> = win.payers.iter().map(|payer| &*payer.seat).collect();
                    let expected: Vec<&str> = Wind::ALL
                        .into_iter()
                        .filter(|seat| match discarder {
                            Some(from) => seat == from,
                            None => seat != winner,
                        })
                        .map(wind_name)
                        .collect();
                    assert_eq!(seats, expected, "seed {seed}");
                    assert!(win.liable.is_none(), "seed {seed}");
                    wins += 1;
                    drawn += usize::from(discarder.is_none());
                }
            });
        }
        assert!(
            wins > drawn && drawn > 0,
            "{wins} wins, {drawn} by self-draw"
        );
    }

    /// EMA section 3.4.2: at an exhaustive draw every waiting hand is laid
    /// open, and at no other time is an opponent's hand told.
    #[test]
    fn waiting_hands_are_laid_open_at_an_exhaustive_draw_and_only_there() {
        let (mut draws, mut opened, mut in_riichi, mut with_sets, mut hidden) = (0, 0, 0, 0, 0);
        for seed in 1..=8u32 {
            let mut game = Game::new(f64::from(seed), Some("club".into()));
            play_whole_game(&mut game, |game| {
                let open = game.open_hands();
                let Some(Outcome::ExhaustiveDraw { tenpai }) = &game.hand.outcome else {
                    assert!(open.is_empty(), "seed {seed}: a hand told too soon");
                    return;
                };
                draws += 1;
                let named = game
                    .table_view()
                    .outcome
                    .expect("a draw is an outcome")
                    .tenpai;
                let shown: Vec<&str> = open.iter().map(|hand| hand.seat.as_str()).collect();
                assert_eq!(shown, named, "seed {seed}");
                for (seat, hand) in tenpai.iter().zip(&open) {
                    let player = &game.hand.players[seat.index()];
                    let tiles: riichi_core::TileSet = hand.hand.concat().parse().unwrap();
                    assert_eq!(tiles, player.hand, "seed {seed}");
                    assert_eq!(hand.hand.len() + 3 * hand.melds.len(), 13, "seed {seed}");
                    assert_eq!(hand.melds.len(), player.melds.len(), "seed {seed}");
                    assert!(!hand.waits.is_empty(), "seed {seed}");
                    for wait in &hand.waits {
                        let mut complete = tiles;
                        complete.add(wait.parse().unwrap());
                        assert_eq!(
                            riichi_core::shanten::shanten(&complete, player.melds.len()),
                            riichi_core::shanten::COMPLETE,
                            "seed {seed}: {wait} completes it"
                        );
                    }
                    opened += 1;
                    in_riichi += usize::from(player.has_riichi());
                    with_sets += usize::from(!player.melds.is_empty());
                }
                hidden += 4 - open.len();
            });
        }
        // The games reach every kind there is to show, and hands kept back.
        assert!(
            draws > 0 && opened > 0 && in_riichi > 0 && with_sets > 0 && hidden > 0,
            "{draws} draws, {opened} hands, {in_riichi} in riichi, {with_sets} with sets, {hidden} kept back"
        );
    }

    /// What the player does: wins whenever it can and declares every quad
    /// it is offered, concealed, added or claimed, and otherwise does what
    /// its own built-in bot would. The bots seldom claim a quad and never
    /// add to a triplet, so this is what puts every kind of quad in a log.
    fn players_choice(game: &mut Game) -> ActionView {
        let (seat, player) = (game.seat, game.player);
        match game.hand.phase {
            Phase::Act => {
                let actions = game.hand.legal_actions();
                let quad = actions.iter().copied().find(|action| {
                    matches!(action, Action::ConcealedKan(_) | Action::ExtendedKan(_))
                });
                match quad {
                    Some(quad) if !actions.contains(&Action::Tsumo) => describe_action(quad),
                    _ => describe_action(game.bots[player].act(&game.hand)),
                }
            }
            Phase::CallWindow => {
                let offered = game
                    .hand
                    .legal_calls()
                    .into_iter()
                    .find(|(other, _)| *other == seat)
                    .map(|(_, calls)| calls)
                    .expect("the player is only asked about a call offered to them");
                if offered.contains(&Call::Kan) && !offered.contains(&Call::Ron) {
                    describe_call(Call::Kan)
                } else {
                    describe_call(game.bots[player].call(&game.hand, seat, &offered))
                }
            }
            phase => panic!("the player is never asked anything in {phase:?}"),
        }
    }

    /// Reads a log the way Mortal does, with one player's state for each
    /// of the four, and holds every move to what the mover's own state says
    /// they could do, which is the check Mortal's `validate_logs` makes.
    /// That includes its rough check of what a win paid, which needs the
    /// ura indicators under Mortal's name for them.
    /// Every line must parse and every state must follow every event.
    /// Answers the kinds of event read, a self-draw win as `tsumo-hora`.
    fn read_as_mortal(log: &str) -> Vec<String> {
        let mut states: [PlayerState; 4] =
            std::array::from_fn(|player| PlayerState::new(player as u8));
        let mut cans = [ActionCandidate::default(); 4];
        let mut kinds = Vec::new();
        // Draws made this hand, which is how Mortal counts down the wall,
        // and who has declared riichi without throwing its tile yet.
        let mut drawn = 0;
        let mut declared = None;
        for (index, line) in log.lines().enumerate() {
            let at = index + 1;
            let event: Read = serde_json::from_str(line)
                .unwrap_or_else(|error| panic!("line {at} does not read: {error}\n{line}"));
            let written: Value = serde_json::from_str(line).unwrap();
            let mut kind = written["type"]
                .as_str()
                .expect("every event says what it is")
                .to_owned();
            match &event {
                Read::StartKyoku { .. } => drawn = 0,
                Read::Tsumo { .. } => drawn += 1,
                Read::Dahai { actor, pai, .. } => {
                    let state = &states[*actor as usize];
                    assert!(cans[*actor as usize].can_discard, "line {at}: {line}");
                    assert!(
                        state.discard_candidates_aka()[pai.as_usize()],
                        "line {at}: {line}\n{}",
                        state.brief_info()
                    );
                }
                Read::Chi {
                    actor,
                    target,
                    pai,
                    consumed,
                } => {
                    assert_eq!((target + 1) % 4, *actor, "line {at}: {line}");
                    let can = cans[*actor as usize];
                    let allowed = match ChiType::new(*consumed, *pai) {
                        ChiType::Low => can.can_chi_low,
                        ChiType::Mid => can.can_chi_mid,
                        ChiType::High => can.can_chi_high,
                    };
                    assert!(allowed, "line {at}: {line}");
                }
                Read::Pon { actor, .. } => {
                    assert!(cans[*actor as usize].can_pon, "line {at}: {line}");
                }
                Read::Daiminkan { actor, .. } => {
                    assert!(cans[*actor as usize].can_daiminkan, "line {at}: {line}");
                }
                Read::Ankan { actor, consumed } => {
                    assert!(cans[*actor as usize].can_ankan, "line {at}: {line}");
                    assert!(
                        states[*actor as usize]
                            .ankan_candidates()
                            .contains(&consumed[0].deaka()),
                        "line {at}: {line}"
                    );
                }
                Read::Kakan { actor, pai, .. } => {
                    assert!(cans[*actor as usize].can_kakan, "line {at}: {line}");
                    assert!(
                        states[*actor as usize]
                            .kakan_candidates()
                            .contains(&pai.deaka()),
                        "line {at}: {line}"
                    );
                }
                Read::Reach { actor } => {
                    // Our rules allow riichi while a tile is left in the
                    // wall (EMA 2025 section 3.3.10), Mortal's only while
                    // four are. That late riichi alone may pass Mortal's
                    // check, and its hand must wait once the tile is thrown.
                    let left = 70 - drawn;
                    assert!(
                        cans[*actor as usize].can_riichi || (1..4).contains(&left),
                        "line {at}: {line}"
                    );
                    declared = Some(*actor);
                }
                Read::Hora {
                    actor,
                    target,
                    deltas,
                    ura_markers,
                } => {
                    let can = cans[*actor as usize];
                    let ron = actor != target;
                    if ron {
                        assert!(can.can_ron_agari, "line {at}: {line}");
                    } else {
                        assert!(can.can_tsumo_agari, "line {at}: {line}");
                        kind = "tsumo-hora".to_owned();
                    }
                    let state = &states[*actor as usize];
                    let ura = ura_markers
                        .as_ref()
                        .expect("Mortal reads the ura indicators");
                    let deltas = deltas.expect("a win says what it moved");
                    let points = state
                        .agari_points(ron, ura)
                        .unwrap_or_else(|error| panic!("line {at}: {error:?}\n{line}"));
                    let least = if ron {
                        points.ron
                    } else if state.is_oya() {
                        points.tsumo_oya
                    } else {
                        points.tsumo_ko
                    };
                    // EMA has no counted yakuman: thirteen han or more that
                    // are not a yakuman are paid as sanbaiman, which Mortal
                    // would call a yakuman. Its check is waived for those.
                    let counted = written["fan"].as_u64().is_some_and(|han| han >= 13);
                    assert!(
                        deltas[*actor as usize] >= least || counted,
                        "line {at}: Mortal makes the win worth {least}\n{line}"
                    );
                }
                _ => {}
            }
            for (state, can) in states.iter_mut().zip(&mut cans) {
                let player = state.player_id();
                *can = state
                    .update_with_keep_cans(&event, true)
                    .unwrap_or_else(|error| {
                        panic!("line {at}: player {player} cannot follow it: {error:?}\n{line}")
                    });
            }
            if let Read::Dahai { actor, .. } = &event {
                if declared == Some(*actor) {
                    declared = None;
                    let waiting = states[*actor as usize].shanten();
                    assert_eq!(waiting, 0, "line {at}: a riichi's tile leaves it waiting");
                }
            }
            kinds.push(kind);
        }
        kinds
    }

    /// Where a deal stands: the round wind, the hand of the round, the
    /// counters, the riichi bets on the table and the dealer.
    fn standing(deal: &Value) -> (String, u64, u64, u64, u64) {
        let number = |key: &str| deal[key].as_u64().expect("a count");
        (
            deal["bakaze"].as_str().expect("a wind").to_owned(),
            number("kyoku"),
            number("honba"),
            number("kyotaku"),
            number("oya"),
        )
    }

    /// The deal that must follow a hand, worked out from the hand's own
    /// events by EMA 2025 sections 3.4.4, 3.4.5 and 3.5, or nothing when the
    /// game ends with it. The dealer keeps the deal by winning or by waiting
    /// at a draw, and a counter goes on after a dealer's win and after every
    /// draw; any other win clears them. A win takes the bets on the table, a
    /// draw leaves them there with the hand's own. The deal passing on from
    /// South 4 ends the game.
    fn deal_after(hand: &[Value]) -> Option<(String, u64, u64, u64, u64)> {
        let (round, kyoku, honba, kyotaku, oya) = standing(&hand[0]);
        let winners: Vec<u64> = hand
            .iter()
            .filter(|event| event["type"] == "hora")
            .map(|event| event["actor"].as_u64().expect("a winner"))
            .collect();
        let bets = hand
            .iter()
            .filter(|event| event["type"] == "reach_accepted")
            .count() as u64;
        let keeps = if winners.is_empty() {
            let draw = hand
                .iter()
                .find(|event| event["type"] == "ryukyoku")
                .expect("a hand nobody won is drawn");
            draw["tenpais"][oya as usize]
                .as_bool()
                .expect("who was waiting")
        } else {
            winners.contains(&oya)
        };
        let honba = if winners.is_empty() || keeps {
            honba + 1
        } else {
            0
        };
        let kyotaku = if winners.is_empty() {
            kyotaku + bets
        } else {
            0
        };
        if keeps {
            return Some((round, kyoku, honba, kyotaku, oya));
        }
        let (round, kyoku) = match (round.as_str(), kyoku) {
            ("E", 4) => ("S".to_owned(), 1),
            ("S", 4) => return None,
            _ => (round, kyoku + 1),
        };
        Some((round, kyoku, honba, kyotaku, (oya + 1) % 4))
    }

    /// The hands of a log, each as its own events.
    fn hands_of(log: &str) -> Vec<Vec<Value>> {
        let mut hands: Vec<Vec<Value>> = Vec::new();
        for line in log.lines() {
            let event: Value = serde_json::from_str(line).expect("one JSON object a line");
            match event["type"].as_str() {
                Some("start_kyoku") => hands.push(vec![event]),
                Some("start_game" | "end_game") => {}
                _ => hands
                    .last_mut()
                    .expect("every event belongs to a hand")
                    .push(event),
            }
        }
        hands
    }

    /// Whole games at three kinds of table, the player's seat played
    /// through the page's calls. At every stop the game's log must be the
    /// hands finished so far, from East 1, exactly as the per-hand log wrote
    /// each at its score screen, and never the hand being played. At the
    /// end Mortal's reader must follow the whole log, opening to close, and
    /// the games must between them have claimed, declared riichi, made
    /// every kind of quad, won both ways and drawn.
    #[test]
    fn the_game_log_is_every_finished_hand_from_east_one_and_mortal_reads_it() {
        let tables: [fn(f64) -> Game; 3] = [
            |seed| Game::new(seed, Some("club".into())),
            |seed| Game::new(seed, Some("beginner".into())),
            |seed| Game::with_opponents(seed, "beginner", "club", "beginner").expect("a table"),
        ];
        let wanted = [
            "chi",
            "pon",
            "ankan",
            "kakan",
            "daiminkan",
            "dora",
            "reach",
            "reach_accepted",
            "hora",
            "tsumo-hora",
            "ryukyoku",
        ];
        let mut seen = BTreeSet::new();
        let mut games = 0;
        for seed in 1..=30u32 {
            let mut game = tables[seed as usize % tables.len()](f64::from(seed));
            let mut hands: Vec<String> = Vec::new();
            let mut midway = None;
            play_whole_game(&mut game, |game| {
                let log = game.game_log(Vec::new());
                if game.hand_is_over() && !game.table.finished {
                    hands.push(game.log());
                } else if !game.table.finished {
                    let deal = game.log().lines().next().unwrap().to_owned();
                    assert!(
                        !log.contains(&deal),
                        "seed {seed}: the hand in play is in the log"
                    );
                }
                let mut expected = vec![OPENING.to_owned()];
                expected.extend(hands.iter().cloned());
                if game.table.finished {
                    expected.push(CLOSE.to_owned());
                }
                assert_eq!(log, expected.join("\n"), "seed {seed}");
                assert_eq!(game.game_log_hands(), hands.len(), "seed {seed}");
                if hands.len() == 3 && midway.is_none() {
                    midway = Some(log);
                }
            });
            games += 1;

            let log = game.game_log(Vec::new());
            assert_eq!(hands.len(), game.table.hands_played, "seed {seed}");
            assert!(hands.len() >= 8, "seed {seed}: a game is two rounds");
            let deal: Value = serde_json::from_str(hands[0].lines().next().unwrap()).unwrap();
            assert_eq!(deal["type"], "start_kyoku");
            assert_eq!(
                (
                    &deal["bakaze"],
                    &deal["kyoku"],
                    &deal["honba"],
                    &deal["kyotaku"]
                ),
                (
                    &Value::from("E"),
                    &Value::from(1),
                    &Value::from(0),
                    &Value::from(0)
                ),
                "seed {seed}: the log opens at East 1"
            );
            assert_eq!(deal["oya"], 0, "player 0 dealt first");
            assert_eq!(
                deal["scores"],
                serde_json::json!([30000, 30000, 30000, 30000])
            );

            // Each hand opens on the points the one before closed on, so
            // none is missing and they are in the order they were played.
            // Its wind, number, counters, bets and dealer are the ones the
            // hand before leaves, so repeats and counters are right too, and
            // the game ends with the first hand after which it must.
            let opened = hands_of(&log);
            assert_eq!(opened.len(), hands.len());
            for (before, after) in opened.iter().zip(&opened[1..]) {
                let closed = before
                    .iter()
                    .rev()
                    .find(|event| matches!(event["type"].as_str(), Some("hora" | "ryukyoku")))
                    .expect("every hand settles");
                assert_eq!(after[0]["scores"], closed["scores"], "seed {seed}");
                assert_eq!(before.last().unwrap()["type"], "end_kyoku");
                assert_eq!(
                    deal_after(before),
                    Some(standing(&after[0])),
                    "seed {seed}: {}",
                    after[0]
                );
            }
            let last = opened.last().expect("a game has hands");
            assert_eq!(last.last().unwrap()["type"], "end_kyoku");
            assert_eq!(deal_after(last), None, "seed {seed}: the game ends here");
            for hand in &opened {
                let (_, kyoku, _, _, oya) = standing(&hand[0]);
                assert_eq!(kyoku, oya + 1, "seed {seed}: player 0 marks the round");
            }

            // Shown only if the reading fails, to say which game it was.
            println!("reading seed {seed}");
            let kinds = read_as_mortal(&log);
            let once = |kind: &str| kinds.iter().filter(|read| *read == kind).count();
            assert_eq!((once("start_game"), once("end_game")), (1, 1));
            assert_eq!(
                (
                    kinds.first().map(String::as_str),
                    kinds.last().map(String::as_str)
                ),
                (Some("start_game"), Some("end_game"))
            );
            seen.extend(kinds);
            // The log as it stood partway, without the game's close.
            if let Some(midway) = midway {
                let kinds = read_as_mortal(&midway);
                assert_eq!(kinds.iter().filter(|kind| *kind == "start_game").count(), 1);
                assert!(!kinds.iter().any(|kind| kind == "end_game"));
                assert_eq!(kinds.last().map(String::as_str), Some("end_kyoku"));
            }
            // Every kind of table has been played by the third game.
            if games >= tables.len() && wanted.iter().all(|kind| seen.contains(*kind)) {
                println!("{games} games read, covering {seen:?}");
                return;
            }
        }
        panic!("thirty games never covered every kind of event: {seen:?}");
    }

    /// What the view showed of one seat at one of the player's decisions.
    struct SeatSeen {
        seat: String,
        player: usize,
        hand_size: usize,
        hand: Vec<String>,
        drawn: Option<String>,
    }

    /// Where one of our tiles is counted in Mortal's thirty-four.
    fn mortal_index(tile: &str) -> usize {
        let ours: Tile = tile.parse().expect("one of our tiles");
        riichi_core::mjai::name(ours)
            .parse::<riichi::tile::Tile>()
            .expect("Mortal reads every tile the log writes")
            .as_usize()
    }

    /// Every player's concealed tiles at each of the player's decisions, as
    /// a whole-game review shows them, against a rebuild that shares nothing
    /// with the engine's own state: Mortal's reader follows the game's
    /// events as they had been told by the decision, one state for each of
    /// the four players, and each state's own tiles, the tile just drawn
    /// among them, must be the ones the engine held. The seats come in the
    /// view's order, the player's own exactly as the view showed it, and
    /// every seat holds as many tiles as the view said. While the hand is
    /// played the tiles are refused, since the table hides them.
    ///
    /// The same states hold the review to the whole game told at each
    /// hand's first and last decision, as the written positions' test does
    /// at every decision: the review replays a decision's hand alone, from
    /// its deal, and must read as the deciding player's state does, plain
    /// and renamed, and once a reach is declared where one could be.
    /// A table with no trained player never asks a live view, and the
    /// reviews' views are replayed, so Mortal's own states of the game, and
    /// of the renamed game, are told nothing.
    #[test]
    fn every_hand_at_every_decision_is_the_one_mortal_rebuilds_from_the_events() {
        let tables: [fn(f64) -> Game; 3] = [
            |seed| Game::new(seed, Some("club".into())),
            |seed| Game::new(seed, Some("beginner".into())),
            |seed| Game::with_opponents(seed, "beginner", "club", "beginner").expect("a table"),
        ];
        let (mut decisions, mut answers, mut drawn, mut called, mut quads) = (0, 0, 0, 0, 0);
        let (mut riichi, mut wins) = (0, 0);
        for seed in 1..=6u32 {
            let mut game = tables[seed as usize % tables.len()](f64::from(seed));
            let mut states: [PlayerState; 4] =
                std::array::from_fn(|player| PlayerState::new(player as u8));
            // The deciding player's state of the renamed game.
            let mut renamed = PlayerState::new(game.player as u8);
            let mut told = 0;
            let mut seen: Vec<Vec<SeatSeen>> = Vec::new();
            play_whole_game(&mut game, |game| {
                if !game.hand_is_over() {
                    assert_eq!(
                        game.hands_at(0),
                        Err("the hand is still being played"),
                        "seed {seed}"
                    );
                    let view = game.table_view();
                    seen.push(
                        view.seats
                            .into_iter()
                            .map(|seat| SeatSeen {
                                seat: seat.seat,
                                player: seat.player,
                                hand_size: seat.hand_size,
                                hand: seat.hand,
                                drawn: seat.drawn,
                            })
                            .collect(),
                    );
                    return;
                }
                // The last hand is seen once more as the game ends, with
                // its decisions already compared.
                if seen.is_empty() {
                    return;
                }
                assert_eq!(game.decisions.len(), seen.len(), "seed {seed}");
                for (index, (decision, view)) in game.decisions.iter().zip(&seen).enumerate() {
                    for json in &game.mortal_events[told..decision.told] {
                        let mut event: Read = serde_json::from_str(json).expect("Mortal reads it");
                        for state in &mut states {
                            state
                                .update(&event)
                                .unwrap_or_else(|error| panic!("seed {seed}: {error:?}\n{json}"));
                        }
                        event.augment();
                        renamed
                            .update(&event)
                            .unwrap_or_else(|error| panic!("seed {seed}: {error:?}\n{json}"));
                    }
                    told = decision.told;
                    let player = game.hand_seating[decision.seat.index()];
                    let mut reviewed = Vec::new();
                    if index == 0 || index + 1 == seen.len() {
                        reviewed.extend([
                            (
                                game.review_observation_mortal(index),
                                &states[player],
                                false,
                            ),
                            (
                                game.review_observation_mortal_renamed(index),
                                &renamed,
                                false,
                            ),
                        ]);
                        if may_reach_from(&decision.position, decision.seat) {
                            reviewed.extend([
                                (
                                    game.review_observation_after_reach(index),
                                    &states[player],
                                    true,
                                ),
                                (
                                    game.review_observation_after_reach_renamed(index),
                                    &renamed,
                                    true,
                                ),
                            ]);
                        }
                    }
                    for (kind, (planes, state, after_reach)) in reviewed.into_iter().enumerate() {
                        assert!(
                            planes.expect("a recorded decision")
                                == planes_of(state, player, after_reach),
                            "seed {seed}, decision {index}: review {kind} reads otherwise \
                             than the whole game"
                        );
                    }
                    let hands = game.hands_at(index).expect("the hand is over");
                    assert_eq!(hands.len(), 4);
                    assert_eq!(
                        (&hands[0].hand, &hands[0].drawn),
                        (&view[0].hand, &view[0].drawn),
                        "seed {seed}: the player's own tiles as the view showed them"
                    );
                    for (hand, seat) in hands.iter().zip(view) {
                        assert_eq!((&hand.seat, hand.player), (&seat.seat, seat.player));
                        let held = hand.hand.len() + usize::from(hand.drawn.is_some());
                        assert_eq!(held, seat.hand_size, "seed {seed}, {}", hand.seat);
                        let mut counts = [0u8; 34];
                        for tile in hand.hand.iter().chain(&hand.drawn) {
                            counts[mortal_index(tile)] += 1;
                        }
                        let state = &states[hand.player];
                        assert_eq!(
                            counts,
                            state.tehai(),
                            "seed {seed}, decision {index}, {}: {:?} against Mortal's\n{}",
                            hand.seat,
                            hand,
                            state.brief_info()
                        );
                        if let Some(tile) = &hand.drawn {
                            let last = state.last_self_tsumo().map(|tile| tile.deaka().as_usize());
                            assert_eq!(last, Some(mortal_index(tile)), "seed {seed}");
                            drawn += 1;
                        }
                        if held < 13 && hand.player != view[0].player {
                            called += 1;
                        }
                    }
                    if matches!(decision.played, ReviewedMove::Call(_)) {
                        answers += 1;
                    }
                    if decision
                        .position
                        .players
                        .iter()
                        .any(|player| player.melds.iter().any(|meld| meld.tiles().len() == 4))
                    {
                        quads += 1;
                    }
                    if decision
                        .position
                        .players
                        .iter()
                        .any(|player| player.has_riichi())
                    {
                        riichi += 1;
                    }
                    if matches!(
                        decision.played,
                        ReviewedMove::Action(Action::Tsumo) | ReviewedMove::Call(Call::Ron)
                    ) {
                        wins += 1;
                    }
                    decisions += 1;
                }
                assert_eq!(
                    game.hands_at(game.decisions.len()),
                    Err("No recorded decision at this index")
                );
                seen.clear();
            });
            assert_eq!(
                (game.mortal_told, game.renamed_told),
                (0, 0),
                "seed {seed}: Mortal's states were told"
            );
        }
        // Turns with a drawn tile, answers to discards, opponents holding
        // fewer tiles for their calls, quads and riichi on the table, and
        // the player's own wins were all seen.
        assert!(decisions > 500, "{decisions} decisions");
        let kinds = [drawn, answers, called, quads, riichi, wins];
        assert!(
            kinds.iter().all(|count| *count > 0),
            "{drawn} drawn tiles, {answers} answers, {called} opponents after a call, \
             {quads} decisions with a quad, {riichi} with riichi, {wins} wins"
        );
    }

    /// Names go in by number and come out on one line whatever they hold;
    /// a name not given is the player's number.
    #[test]
    fn players_are_named_by_number_and_a_name_cannot_break_the_line() {
        let game = Game::new(5.0, Some("club".into()));
        let log = game.game_log(vec![
            "You".into(),
            String::new(),
            "Club \"left\"\n\\".into(),
        ]);
        assert_eq!(log.lines().count(), 1, "no hand has finished: {log}");
        let opening: Value = serde_json::from_str(&log).expect("one JSON object");
        assert_eq!(
            opening["names"],
            serde_json::json!(["You", "player 1", "Club 'left'", "player 3"])
        );
        assert_eq!(game.game_log_hands(), 0);
    }
}

/// Characters and circles renamed in a game's planes, as
/// `neural/tests/test_suits.py` renames them: what the renamed game's
/// planes are held to outside the efficiency lookahead.
#[cfg(test)]
pub(crate) mod renamed_rows {
    /// Tile kind `kind` of a game as the renamed game names it: characters
    /// (0-8) and circles (9-17) trade places, and bamboo and honours stay
    /// (`suits.KINDS`).
    pub(crate) fn kind(kind: usize) -> usize {
        match kind {
            0..=8 => kind + 9,
            9..=17 => kind - 9,
            _ => kind,
        }
    }

    /// Which row of a game's planes row `row` of the renamed game's planes
    /// reads, renamed (`TILE_ROWS`): the same row, bar the rows that name a
    /// tile as well as their columns. Those are the tiles each discard
    /// needs, keeping the hand's distance from waiting (891-924) or
    /// lowering it (925-958), a row a discard, and the red fives, a row a
    /// suit, which our tables never deal.
    pub(crate) fn row(row: usize) -> usize {
        match row {
            891..=924 => 891 + kind(row - 891),
            925..=958 => 925 + kind(row - 925),
            4 | 32 | 727 | 734 | 741 | 748 => row + 1,
            5 | 33 | 728 | 735 | 742 | 749 => row - 1,
            _ => row,
        }
    }

    /// Whether the efficiency lookahead fills the row (`LOOKAHEAD`): its
    /// best expected points, the discard with the most tiles needed, and
    /// its tables by imagined turn. It breaks ties by tile index,
    /// characters before circles, so there the renamed game may read
    /// otherwise than the game renamed.
    pub(crate) fn lookahead(row: usize) -> bool {
        matches!(row, 889 | 890 | 959..=1011)
    }

    /// The rows of `renamed` that do not read as `plain` renamed: the rows
    /// outside the lookahead (`EXACT`), which must be none, or with
    /// `everywhere` every row.
    pub(crate) fn not_renamed(plain: &[f32], renamed: &[f32], everywhere: bool) -> Vec<usize> {
        assert_eq!(plain.len(), renamed.len());
        (0..plain.len() / 34)
            .filter(|at| everywhere || !lookahead(*at))
            .filter(|at| {
                (0..34)
                    .any(|column| renamed[at * 34 + column] != plain[row(*at) * 34 + kind(column)])
            })
            .collect()
    }
}

/// Trained AI's second view, the renamed game, at a table of trained
/// opponents played as the page plays it.
#[cfg(test)]
mod renamed_game_tests {
    use super::*;
    use crate::renamed_rows::not_renamed;

    /// The rows of thirty-four on which two observations differ.
    fn differing(want: &[f32], got: &[f32]) -> Vec<usize> {
        assert_eq!(want.len(), got.len());
        (0..want.len() / 34)
            .filter(|row| want[row * 34..][..34] != got[row * 34..][..34])
            .collect()
    }

    /// The renamed game replayed for `player`: a fresh state told every
    /// event of the game so far from its opening, each renamed, and with
    /// `after_reach` a reach declared. Every renamed view must read so.
    fn replayed_renamed(game: &Game, player: usize, after_reach: bool) -> Vec<f32> {
        let mut state = MortalState::new(player as u8);
        for json in &game.mortal_events {
            let mut event: MortalEvent = serde_json::from_str(json).expect("Mortal reads it");
            event.augment();
            state
                .update(&event)
                .unwrap_or_else(|error| panic!("{error:?}\n{json}"));
        }
        if after_reach {
            state
                .update(&MortalEvent::Reach {
                    actor: player as u8,
                })
                .expect("a reach is told");
        }
        let (observation, _mask) = state.encode_obs(MORTAL_VERSION, false);
        observation.iter().copied().collect()
    }

    /// Holds a renamed view to the renamed game replayed, `want`, and its
    /// rows outside the efficiency lookahead to the plain view's renamed.
    /// Answers whether the lookahead's rows read otherwise, which they may.
    fn renamed_as_replayed(plain: &[f32], renamed: &[f32], want: &[f32], at: &str) -> bool {
        let wrong = differing(want, renamed);
        assert!(
            wrong.is_empty(),
            "{at}: rows {:?} are not the renamed game's",
            &wrong[..wrong.len().min(8)]
        );
        let wrong = not_renamed(plain, renamed, false);
        assert!(
            wrong.is_empty(),
            "{at}: rows {:?} are not the game's renamed",
            &wrong[..wrong.len().min(8)]
        );
        !not_renamed(plain, renamed, true).is_empty()
    }

    /// A trained opponent's answer here, in Mortal's moves: a reach whenever
    /// one is open, then the first tile it may name, and otherwise the move
    /// its built-in player would make.
    pub(super) fn trained_answer(game: &mut Game) -> usize {
        let seat = game.opponent_owing().expect("an opponent owes a move");
        let mask = game.opponent_mask_mortal();
        if game.pending_reach_for(seat) {
            return mask
                .iter()
                .position(|open| *open != 0)
                .expect("a declared reach names a tile");
        }
        if mask[MORTAL_REACH] != 0 {
            return MORTAL_REACH;
        }
        let who = game.hand_seating[seat.index()];
        let ours = if game.asking.is_empty() {
            encoding::action_index(game.bots[who].act(&game.hand))
        } else {
            let offered = game
                .hand
                .legal_calls()
                .into_iter()
                .find(|(other, _)| *other == seat)
                .map(|(_, calls)| calls)
                .expect("a seat is asked about a tile offered to it");
            let call = game.bots[who].call(&game.hand, seat, &offered);
            let claimed = game.hand.pending_discard.map(|(_, tile)| tile);
            encoding::call_index(call, claimed).expect("every call it may make has a number")
        };
        usize::try_from(mortal_action_for(ours)).expect("every move of ours is one of Mortal's")
    }

    /// The player's move: what its own built-in player would do.
    pub(super) fn players_move(game: &mut Game) -> ActionView {
        let (seat, player) = (game.seat, game.player);
        match game.hand.phase {
            Phase::Act => describe_action(game.bots[player].act(&game.hand)),
            Phase::CallWindow => {
                let offered = game
                    .hand
                    .legal_calls()
                    .into_iter()
                    .find(|(other, _)| *other == seat)
                    .map(|(_, calls)| calls)
                    .expect("the player is only asked about a call offered to them");
                describe_call(game.bots[player].call(&game.hand, seat, &offered))
            }
            phase => panic!("the player is never asked anything in {phase:?}"),
        }
    }

    /// A whole game against three trained opponents, played as the page
    /// plays it: each opponent's question answered with one of Mortal's
    /// moves, a reach declared whenever one is open and its tile asked
    /// again. Every renamed view asked is the renamed game replayed from
    /// its opening: the opponents', a reach's tile included, the player's,
    /// and the player's once a reach is declared; and the review's of each
    /// of the player's decisions reads what the player was shown. Outside
    /// the efficiency lookahead each is the plain view renamed.
    ///
    /// The renamed game is asked now and then, as the page asks it only of
    /// a question it hesitates over, and nothing at all is asked in the
    /// first hand, which both games' states must then catch up on at once,
    /// as a restored match's do. Until then they have been told nothing.
    #[test]
    fn every_renamed_view_is_the_renamed_game_replayed() {
        /// How many renamed views of each kind were compared.
        #[derive(Default, Debug)]
        struct Compared {
            opponents: usize,
            answering: usize,
            previews: usize,
            player: usize,
            player_reaches: usize,
            reviewed: usize,
            lookahead_renamed_otherwise: usize,
        }
        let mut compared = Compared::default();
        let mut game = Game::new(5.0, Some("neural".into()));
        let mut questions = 0usize;
        // The player's decisions this hand whose renamed views were asked,
        // with the planes, and the planes after a reach where one was open.
        let mut shown: Vec<(usize, Vec<f32>, Option<Vec<f32>>)> = Vec::new();
        for _ in 0..20_000 {
            game.play_on().expect("the table plays on");
            let hand = game.table.hands_played + 1;
            if hand == 1 {
                assert_eq!(
                    (game.mortal_told, game.renamed_told),
                    (0, 0),
                    "nothing has been asked"
                );
            }
            if game.needs_opponent_move() {
                let seat = game.opponent_owing().expect("an opponent owes a move");
                let player = game.hand_seating[seat.index()];
                let preview = game.pending_reach_for(seat);
                questions += 1;
                if hand > 1 && (preview || questions.is_multiple_of(3)) {
                    let at = format!("hand {hand}, question {questions}, player {player}");
                    let plain = game.opponent_observation_mortal();
                    let renamed = game.opponent_observation_mortal_renamed();
                    let want = replayed_renamed(&game, player, preview);
                    compared.lookahead_renamed_otherwise +=
                        usize::from(renamed_as_replayed(&plain, &renamed, &want, &at));
                    compared.opponents += 1;
                    compared.previews += usize::from(preview);
                    compared.answering += usize::from(!game.asking.is_empty());
                }
                let action = trained_answer(&mut game);
                game.play_opponent_mortal(action)
                    .expect("the opponent's move is legal");
                continue;
            }
            if game.table.finished {
                break;
            }
            if game.hand_is_over() {
                for (index, planes, reach) in shown.drain(..) {
                    let reviewed = game.review_observation_mortal_renamed(index).unwrap();
                    assert!(reviewed == planes, "hand {hand}, decision {index}");
                    if let Some(reach) = reach {
                        let reviewed = game.review_observation_after_reach_renamed(index).unwrap();
                        assert!(reviewed == reach, "hand {hand}, decision {index}, reach");
                    }
                    compared.reviewed += 1;
                }
                game.next_hand().expect("the next hand is dealt");
                continue;
            }
            let index = game.decisions.len();
            let reachable = may_reach_from(&game.hand, game.seat);
            if hand > 1 && (reachable || index.is_multiple_of(2)) {
                let at = format!("hand {hand}, decision {index}");
                let plain = game.agent_observation_mortal();
                let renamed = game.agent_observation_mortal_renamed();
                let want = replayed_renamed(&game, game.player, false);
                compared.lookahead_renamed_otherwise +=
                    usize::from(renamed_as_replayed(&plain, &renamed, &want, &at));
                compared.player += 1;
                let mut reach = None;
                if reachable {
                    let plain = game.agent_observation_after_reach();
                    let renamed = game.agent_observation_after_reach_renamed();
                    let want = replayed_renamed(&game, game.player, true);
                    renamed_as_replayed(&plain, &renamed, &want, &format!("{at}, reach"));
                    compared.player_reaches += 1;
                    reach = Some(renamed);
                }
                shown.push((index, renamed, reach));
            }
            let choice = players_move(&mut game);
            game.choose(&choice.kind, choice.tile)
                .expect("the player's move is legal");
        }
        assert!(game.table.finished, "the game did not finish");
        println!("{compared:?}");
        assert!(compared.opponents > 50, "{compared:?}");
        assert!(compared.answering > 5, "{compared:?}");
        assert!(compared.previews > 2, "{compared:?}");
        assert!(compared.player > 20, "{compared:?}");
        assert!(compared.player_reaches > 0, "{compared:?}");
        assert_eq!(compared.reviewed, compared.player, "{compared:?}");
        assert!(compared.lookahead_renamed_otherwise > 0, "{compared:?}");
    }
}

/// The last hand's codes as a game hands them to the page (`last_hand`): the
/// opponent owing a decision, the followed seat and a recorded decision, each
/// asked about its own seat alone, and the opponent's reach previewed before
/// anything is played. The built tables are the core's own
/// (`last_hand::tests`), each person sitting in the seat of their number.
#[cfg(test)]
mod last_hand_tests {
    use super::*;
    use crate::last_hand::tests::{claim, lowly, position, probe, ron, tile, tsumo};
    use crate::last_hand::{dama_absent, lift_absent};
    use crate::renamed_game_tests::{players_move, trained_answer};
    use crate::ui_review_tests::east_to_act;
    use riichi_core::all_last::{Dama, Decline, Lift};
    use riichi_core::hand::{ClaimedFrom, Meld, MeldKind};

    /// The core's dama codes for the turn player, a byte a kind, as the
    /// bindings hand them over.
    fn core_dama(hand: &Hand) -> Vec<u8> {
        hand.all_last_dama()
            .iter()
            .map(|code| *code as u8)
            .collect()
    }

    /// The core's lift codes for the turn player, a byte a kind, as the
    /// bindings hand them over.
    fn core_lift(hand: &Hand) -> Vec<u8> {
        hand.all_last_lift()
            .iter()
            .map(|code| *code as u8)
            .collect()
    }

    /// A game at `hand` with the person playing in `player`'s seat and the
    /// other three Trained, each of the four sitting in the seat of their
    /// own number.
    fn seated(hand: Hand, player: Wind) -> Game {
        let mut game = Game::new(81.0, Some("neural".into()));
        game.player = player.index();
        game.seat = player;
        game.hand_seating = [0, 1, 2, 3];
        game.hand = hand;
        game
    }

    /// `hand`, a turn player's table, with the log a deal of that turn would
    /// have written: the tiles each seat holds, the turn player's without the
    /// tile it has just drawn, and then that draw. A built table keeps the
    /// log of the deal it changed, and Mortal's states, which are told the
    /// log, must hold what the table holds before a plane is read.
    fn told(mut hand: Hand) -> Hand {
        let drawn = hand.drawn.expect("the turn player has drawn");
        let hands = std::array::from_fn(|index| {
            let mut held = hand.players[index].hand;
            if Wind::ALL[index] == hand.turn {
                held.remove(drawn);
            }
            held.tiles().collect()
        });
        hand.log = vec![
            riichi_core::mjai::Event::StartKyoku {
                round: hand.round,
                kyoku: hand.kyoku,
                honba: hand.counters,
                kyotaku: hand.riichi_sticks,
                indicator: hand.wall.dora_indicators()[0],
                scores: hand.scores(),
                hands,
            },
            riichi_core::mjai::Event::Tsumo {
                actor: hand.turn,
                tile: drawn,
            },
        ];
        hand
    }

    /// The owing opponent's reach previewed before anything is played,
    /// against the pending reach that `play_opponent_mortal(37)` leaves,
    /// from which the page asked the reach's tile until now: the planes,
    /// the renamed game's planes and the mask must be the same. Plays the
    /// reach.
    fn preview_is_the_pending_reach(game: &mut Game, at: &str) {
        let preview = (
            game.opponent_observation_after_reach(),
            game.opponent_observation_after_reach_renamed(),
            game.opponent_mask_after_reach(),
        );
        assert!(
            game.play_opponent_mortal(MORTAL_REACH)
                .expect("a reach is open"),
            "{at}: a reach asks for its tile"
        );
        let pending = (
            game.opponent_observation_mortal(),
            game.opponent_observation_mortal_renamed(),
            game.opponent_mask_mortal(),
        );
        // Compared whole rather than with assert_eq, which would print
        // thirty-four thousand planes.
        assert!(preview.0 == pending.0, "{at}: the planes differ");
        assert!(preview.1 == pending.1, "{at}: the renamed planes differ");
        assert_eq!(preview.2, pending.2, "{at}: the masks differ");
    }

    /// Dama codes that are not all zero code exactly the tiles a riichi may
    /// throw, `reach` (Mortal's mask after a reach), 1 to 4, and every other
    /// kind `seat` holds 5, as `neural/tests/test_all_last.py` holds
    /// Python's to.
    fn coded_as_the_mask(codes: &[u8], hand: &Hand, seat: Wind, reach: &[u8], at: &str) {
        if codes.iter().all(|code| *code == Dama::Absent as u8) {
            return;
        }
        let held = hand.players[seat.index()].hand;
        for kind in Tile::all() {
            let code = codes[kind.idx()];
            if reach[kind.idx()] != 0 {
                assert!(
                    (1..=4).contains(&code),
                    "{at}: riichi may throw {kind}, coded {code}"
                );
            } else if held.count(kind) > 0 {
                assert_eq!(code, Dama::NotWaiting as u8, "{at}: {kind}");
            } else {
                assert_eq!(code, Dama::Absent as u8, "{at}: {kind} is not held");
            }
        }
    }

    /// Lift codes that are not all zero code exactly the tiles a riichi may
    /// throw, `reach`, 1 to 3, and every other kind `seat` holds 4, as
    /// `neural/tests/test_all_last.py` holds Python's to; and they are asked
    /// exactly where the dama codes are.
    fn lift_coded_as_the_mask(
        lift: &[u8],
        dama: &[u8],
        hand: &Hand,
        seat: Wind,
        reach: &[u8],
        at: &str,
    ) {
        assert_eq!(
            lift.iter().any(|code| *code != 0),
            dama.iter().any(|code| *code != 0),
            "{at}: lift is asked where dama is"
        );
        if lift.iter().all(|code| *code == Lift::Absent as u8) {
            return;
        }
        let held = hand.players[seat.index()].hand;
        for kind in Tile::all() {
            let code = lift[kind.idx()];
            if reach[kind.idx()] != 0 {
                assert!(
                    (1..=3).contains(&code),
                    "{at}: riichi may throw {kind}, lift coded {code}"
                );
            } else if held.count(kind) > 0 {
                assert_eq!(code, Lift::NotWaiting as u8, "{at}: {kind}");
            } else {
                assert_eq!(code, Lift::Absent as u8, "{at}: {kind} is not held");
            }
        }
    }

    /// The opponent owing a decision is asked at its own turn what the core
    /// answers for the turn player, in a claim window about its own ron
    /// alone, and about no dama and no lift while a reach it has declared
    /// still names its tile.
    #[test]
    fn the_opponent_owing_a_decision_is_asked_what_the_core_answers_for_it() {
        for hand in [
            probe(0),
            probe(1_500),
            tsumo(11_900),
            tsumo(12_000),
            lowly(24_000),
            lowly(24_100),
        ] {
            let want = (
                core_dama(&hand),
                hand.all_last_decline(Wind::North) as u8,
                core_lift(&hand),
            );
            let game = seated(hand, Wind::South);
            assert_eq!(game.opponent_owing(), Some(Wind::North));
            assert_eq!(
                (
                    game.opponent_all_last_dama(),
                    game.opponent_all_last_decline(),
                    game.opponent_all_last_lift()
                ),
                want
            );
        }
        let game = seated(probe(0), Wind::South);
        assert_eq!(
            game.opponent_all_last_dama()[tile("9p").idx()],
            Dama::KeepsFirst as u8
        );
        for (gap, want) in [(24_000, Lift::CouldLift), (24_100, Lift::StaysLast)] {
            let game = seated(lowly(gap), Wind::South);
            assert_eq!(
                game.opponent_all_last_lift()[tile("9p").idx()],
                want as u8,
                "a gap of {gap}"
            );
        }
        let game = seated(tsumo(12_000), Wind::South);
        assert_eq!(game.opponent_all_last_decline(), Decline::Last as u8);

        // West's 1m, which North alone may claim: East and South hold
        // nothing that takes it.
        let mut window = ron(12_100);
        window.players[Wind::East.index()].hand = "1112223334445z".parse().unwrap();
        window.players[Wind::South.index()].hand = "5556667778889p".parse().unwrap();
        let mut game = seated(window, Wind::South);
        game.play_on().unwrap();
        assert_eq!(game.asking, [Wind::North]);
        assert_eq!(game.opponent_all_last_dama(), dama_absent());
        assert_eq!(game.opponent_all_last_lift(), lift_absent());
        assert_eq!(
            game.opponent_all_last_decline(),
            game.hand.all_last_decline(Wind::North) as u8
        );
        assert_eq!(game.opponent_all_last_decline(), Decline::Last as u8);

        for hand in [probe(0), lowly(24_100)] {
            let mut game = seated(hand, Wind::South);
            assert!(game.play_opponent_mortal(MORTAL_REACH).unwrap());
            assert!(game.pending_reach_for(Wind::North));
            assert_eq!(game.opponent_all_last_dama(), dama_absent());
            assert_eq!(game.opponent_all_last_lift(), lift_absent());
        }
    }

    /// The followed seat is asked at its own move, and at another seat's
    /// turn about no dama and no lift, whatever the core answers for the
    /// turn player.
    #[test]
    fn the_followed_seat_is_asked_about_its_own_move_alone() {
        for hand in [probe(0), tsumo(12_000), lowly(24_100)] {
            let want = (
                core_dama(&hand),
                hand.all_last_decline(Wind::North) as u8,
                core_lift(&hand),
            );
            let mine = seated(hand.clone(), Wind::North);
            assert_eq!(
                (
                    mine.agent_all_last_dama(),
                    mine.agent_all_last_decline(),
                    mine.agent_all_last_lift()
                ),
                want
            );
            assert_eq!(mine.opponent_owing(), None);
            assert_eq!(mine.opponent_all_last_dama(), dama_absent());
            assert_eq!(mine.opponent_all_last_lift(), lift_absent());
            let theirs = seated(hand, Wind::South);
            assert_eq!(theirs.agent_all_last_dama(), dama_absent());
            assert_eq!(theirs.agent_all_last_decline(), 0);
            assert_eq!(theirs.agent_all_last_lift(), lift_absent());
            assert_eq!(theirs.opponent_all_last_dama(), want.0);
            assert_eq!(theirs.opponent_all_last_lift(), want.2);
        }
        let mine = seated(lowly(24_100), Wind::North);
        assert_eq!(
            mine.agent_all_last_lift()[tile("9p").idx()],
            Lift::StaysLast as u8
        );
    }

    /// South 4: West, a Trained opponent, extends its pon of 4m to a quad,
    /// and North, Trained too, waiting on 1m and 4m, may rob it: robbing
    /// and pinfu, 2,000 from West, which leaves North on 7,000 alone in
    /// last. The window is the quad's, and only the win and the pass are
    /// open; decline reads the quad's tile, dama nothing, and the pass lets
    /// the quad stand.
    #[test]
    fn a_robbed_quad_is_asked_about_and_passed() {
        let mut hand = position(
            Wind::South,
            4,
            Wind::West,
            "4567m123p789s1z",
            "1z",
            [35_000, 30_000, 30_000, 5_000],
        );
        hand.players[Wind::West.index()].melds = vec![Meld::pon(tile("4m"), ClaimedFrom::Left)];
        hand.players[Wind::North.index()].hand = "23m456p678s789s33s".parse().unwrap();
        hand.players[Wind::East.index()].hand = "1112223335556z".parse().unwrap();
        hand.players[Wind::South.index()].hand = "5556667778889p".parse().unwrap();
        let mut game = seated(hand, Wind::South);
        assert_eq!(game.opponent_owing(), Some(Wind::West));
        assert!(!game.play_opponent_mortal(MORTAL_KAN).unwrap());
        assert_eq!(game.hand.phase, Phase::CallWindow);
        assert_eq!(game.hand.robbable_quad, Some(tile("4m")));
        game.play_on().unwrap();
        assert_eq!(game.asking, [Wind::North]);
        let mask = game.opponent_mask_mortal();
        let open: Vec<usize> = (0..MORTAL_ACTIONS)
            .filter(|action| mask[*action] != 0)
            .collect();
        assert_eq!(open, [MORTAL_AGARI, MORTAL_PASS]);
        assert_eq!(game.hand.all_last_decline(Wind::North), Decline::Last);
        assert_eq!(game.opponent_all_last_decline(), Decline::Last as u8);
        assert_eq!(game.opponent_all_last_dama(), dama_absent());
        assert_eq!(game.opponent_all_last_lift(), lift_absent());

        assert!(!game.play_opponent_mortal(MORTAL_PASS).unwrap());
        assert_eq!(game.hand.robbable_quad, None);
        assert_eq!(game.hand.outcome, None);
        assert_eq!((game.hand.phase, game.hand.turn), (Phase::Act, Wind::West));
        assert!(game.hand.players[Wind::West.index()]
            .melds
            .iter()
            .any(|meld| meld.kind == MeldKind::ExtendedKan && meld.tile == tile("4m")));
    }

    /// South 4: East, the dealer, has just thrown a 1m that South and North,
    /// both Trained, may ron, each for pinfu, 1,000 from East. North, on
    /// 5,000, would be left alone in last; South, on 40,000, would pass
    /// East. With `west_wins` West, the person playing, may ron it too, and
    /// would stay above North; otherwise West holds honours alone and East
    /// is the person playing.
    fn two_claimants(west_wins: bool) -> Game {
        let mut hand = claim(
            Wind::South,
            4,
            Wind::East,
            "1m",
            Wind::North,
            "23456m456p678s33s",
            [40_000, 40_000, 15_000, 5_000],
        );
        hand.players[Wind::South.index()].hand = "23456m789p345s55s".parse().unwrap();
        hand.players[Wind::West.index()].hand = if west_wins {
            "23m456p789p678s99s"
        } else {
            "1112223334445z"
        }
        .parse()
        .unwrap();
        seated(hand, if west_wins { Wind::West } else { Wind::East })
    }

    /// The window asks South and North in turn, each about its own ron on
    /// the hand as it stands: South's pass changes nothing until North has
    /// answered too. A binding that read the first seat `legal_calls` names,
    /// South, or the turn's seat, East, would answer North wrongly.
    fn each_claimant_in_turn(game: &mut Game) {
        assert_eq!(game.asking, [Wind::South, Wind::North]);
        let before = game.hand.clone();
        for seat in [Wind::South, Wind::North] {
            assert_eq!(game.opponent_owing(), Some(seat));
            assert_eq!(game.hand, before);
            assert_eq!(
                game.opponent_all_last_decline(),
                before.all_last_decline(seat) as u8,
                "{seat:?}"
            );
            assert_eq!(game.opponent_all_last_dama(), dama_absent());
            assert_eq!(game.opponent_all_last_lift(), lift_absent());
            if seat == Wind::South {
                assert_eq!(game.opponent_all_last_decline(), Decline::NotLast as u8);
                assert!(!game.play_opponent_mortal(MORTAL_PASS).unwrap());
            }
        }
        assert_eq!(game.opponent_all_last_decline(), Decline::Last as u8);
    }

    #[test]
    fn two_trained_claimants_are_each_asked_about_their_own_ron() {
        let mut game = two_claimants(false);
        game.play_on().unwrap();
        each_claimant_in_turn(&mut game);
    }

    /// As above, with the person playing offered the ron too: the window
    /// asks them first, and gathers the Trained answers once they have
    /// passed.
    #[test]
    fn the_person_playing_answers_first_and_the_claimants_are_asked_after() {
        let mut game = two_claimants(true);
        game.play_on().unwrap();
        assert!(!game.needs_opponent_move());
        assert!(game.asking.is_empty());
        let mine = game.hand.all_last_decline(Wind::West) as u8;
        assert_eq!(mine, Decline::NotLast as u8);
        assert_eq!(
            (
                game.agent_all_last_dama(),
                game.agent_all_last_decline(),
                game.agent_all_last_lift()
            ),
            (dama_absent(), mine, lift_absent())
        );
        game.choose("pass", None).unwrap();
        assert_eq!(
            (
                game.review_all_last_dama(0).unwrap(),
                game.review_all_last_decline(0).unwrap(),
                game.review_all_last_lift(0).unwrap()
            ),
            (dama_absent(), mine, lift_absent())
        );
        each_claimant_in_turn(&mut game);
    }

    /// The table on which the page plays both rules in turn for a Trained
    /// opponent: North's self-draw would leave it alone in last, and riichi
    /// is open beside it, so the page strikes the win and judges the reach
    /// by dama. North's dama codes are the core's: every tile it holds may
    /// be thrown with riichi, and on 10,000 every win leaves it short of
    /// first, a wait no ron has a yaku on being one on the tile thrown,
    /// which leaves the hand furiten and the self-draw's menzen tsumo to
    /// count. So dama keeps the reach, and the reach's lift codes, which
    /// silent-last reads next, are the core's too. The preview is the
    /// pending reach.
    #[test]
    fn a_declined_self_draw_beside_a_reach_is_coded_as_the_core_codes_it() {
        let hand = told(tsumo(12_000));
        let codes = core_dama(&hand);
        let lifts = core_lift(&hand);
        let mut game = seated(hand, Wind::South);
        assert_eq!(game.opponent_all_last_decline(), Decline::Last as u8);
        let mask = game.opponent_mask_mortal();
        assert_eq!((mask[MORTAL_AGARI], mask[MORTAL_REACH]), (1, 1));
        let dama = game.opponent_all_last_dama();
        assert_eq!(dama, codes);
        let reach = game.opponent_mask_after_reach();
        coded_as_the_mask(&dama, &game.hand, Wind::North, &reach, "the tsumo table");
        let held = game.hand.players[Wind::North.index()].hand;
        for kind in Tile::all() {
            let want = if held.count(kind) > 0 {
                Dama::Short
            } else {
                Dama::Absent
            };
            assert_eq!(dama[kind.idx()], want as u8, "{kind}");
        }
        let lift = game.opponent_all_last_lift();
        assert_eq!(lift, lifts);
        lift_coded_as_the_mask(
            &lift,
            &dama,
            &game.hand,
            Wind::North,
            &reach,
            "the tsumo table",
        );
        preview_is_the_pending_reach(&mut game, "the tsumo table");
    }

    /// The person playing North at the core's `lowly` table, which it types
    /// in, at a gap of 24,100, where a riichi with the 9p stays last, and at
    /// 24,000, where a ron off South could lift North: the lift codes the
    /// followed seat is answered before it moves are the core's, and once it
    /// has thrown the 9p the review gives the recorded decision the same
    /// codes, so a real code of 1 reaches the page through both bindings and
    /// is told apart from 2.
    #[test]
    fn a_tile_that_stays_last_is_reviewed_as_it_was_answered() {
        for (gap, want) in [(24_100, Lift::StaysLast), (24_000, Lift::CouldLift)] {
            let hand = told(lowly(gap));
            let core = core_lift(&hand);
            let mut game = seated(hand, Wind::North);
            let answered = game.agent_all_last_lift();
            assert_eq!(answered, core, "a gap of {gap}");
            assert_eq!(answered[tile("9p").idx()], want as u8, "a gap of {gap}");
            game.choose("discard", Some("9p".into()))
                .expect("the 9p may be thrown");
            assert_eq!(game.decisions.len(), 1, "a gap of {gap}");
            let reviewed = game.review_all_last_lift(0).unwrap();
            assert_eq!(reviewed, answered, "a gap of {gap}");
            assert_eq!(reviewed[tile("9p").idx()], want as u8, "a gap of {gap}");
            assert_eq!(
                game.agent_all_last_lift(),
                lift_absent(),
                "a gap of {gap}: moved"
            );
        }
    }

    /// The seeds of the whole games below, the fewest from the first that
    /// meet both: a win that leaves the player alone in last comes in game
    /// 1, and a tile that keeps first in game 3.
    const WHOLE_GAMES: std::ops::Range<u64> = 1..4;

    /// Whole games against three Trained opponents, played as the page plays
    /// them: an opponent takes every win and declares every reach
    /// (`trained_answer`), and the person playing plays its built-in player.
    /// At every decision the codes are the core's under the gate the Python
    /// arena reads them through (`riichi-py`'s `all_last_codes` and
    /// `deciding`): dama and lift for the seat owing the decision at its own
    /// turn, decline for the seat deciding now; dama codes that are not all
    /// zero code the riichi tiles 1 to 4, and lift codes, asked where dama
    /// is, 1 to 3; every reach an opponent declares is
    /// previewed first and is the pending reach; and once the hand is over
    /// the review gives each of the player's decisions the codes taken live.
    /// The seats move with the hands, so the opponents' bindings are read
    /// through the hand's seating, which the built tables cannot test.
    #[test]
    fn whole_games_are_asked_what_the_core_answers_at_every_decision() {
        /// How many decisions were asked, of opponents and of the player;
        /// how many opponents' were read through a seating that is not the
        /// identity; how many had dama codes, and a tile that keeps first;
        /// how many lift codes, which must be as many as had dama codes; how
        /// many a decline code, and Last; how many reaches were previewed;
        /// and how many of the player's decisions reviewed. These games meet
        /// no tile that stays last: a real code of 1 through the bindings is
        /// `a_tile_that_stays_last_is_reviewed_as_it_was_answered`'s.
        #[derive(Default, Debug)]
        struct Asked {
            opponents: usize,
            reseated: usize,
            players: usize,
            dama: usize,
            keeps_first: usize,
            lift: usize,
            declines: usize,
            last: usize,
            previews: usize,
            reviewed: usize,
        }
        impl Asked {
            fn tally(&mut self, dama: &[u8], decline: u8, lift: &[u8]) {
                if dama.iter().any(|code| *code != Dama::Absent as u8) {
                    self.dama += 1;
                    self.keeps_first += usize::from(dama.contains(&(Dama::KeepsFirst as u8)));
                }
                if lift.iter().any(|code| *code != Lift::Absent as u8) {
                    self.lift += 1;
                }
                if decline != Decline::Absent as u8 {
                    self.declines += 1;
                    self.last += usize::from(decline == Decline::Last as u8);
                }
            }
        }
        let began = std::time::Instant::now();
        let mut asked = Asked::default();
        for seed in WHOLE_GAMES {
            let mut game = Game::new(seed as f64, Some("neural".into()));
            // The yardstick's games are always the same, and the rare cases
            // asked for below were found in them.
            game.play_former_club();
            // What the player's decisions of the hand were answered live.
            let mut live: Vec<(Vec<u8>, u8, Vec<u8>)> = Vec::new();
            let mut questions = 0;
            while !game.table.finished {
                questions += 1;
                assert!(questions < 20_000, "seed {seed}: the game did not end");
                game.play_on().expect("the table plays on");
                let hand = game.table.hands_played + 1;
                if game.needs_opponent_move() {
                    let seat = game.opponent_owing().expect("an opponent owes a move");
                    let at = format!("seed {seed}, hand {hand}, {seat:?}");
                    let at_turn = game.asking.is_empty();
                    let asks = at_turn && !game.pending_reach_for(seat);
                    let want = (
                        if asks {
                            core_dama(&game.hand)
                        } else {
                            dama_absent()
                        },
                        game.hand.all_last_decline(seat) as u8,
                        if asks {
                            core_lift(&game.hand)
                        } else {
                            lift_absent()
                        },
                    );
                    let dama = game.opponent_all_last_dama();
                    let decline = game.opponent_all_last_decline();
                    let lift = game.opponent_all_last_lift();
                    assert_eq!((&dama, decline, &lift), (&want.0, want.1, &want.2), "{at}");
                    let reach = game.opponent_mask_after_reach();
                    coded_as_the_mask(&dama, &game.hand, seat, &reach, &at);
                    lift_coded_as_the_mask(&lift, &dama, &game.hand, seat, &reach, &at);
                    asked.tally(&dama, decline, &lift);
                    asked.opponents += 1;
                    asked.reseated += usize::from(game.hand_seating[seat.index()] != seat.index());
                    if !game.pending_reach_for(seat)
                        && game.opponent_mask_mortal()[MORTAL_REACH] != 0
                    {
                        preview_is_the_pending_reach(&mut game, &at);
                        asked.previews += 1;
                        continue;
                    }
                    let action = trained_answer(&mut game);
                    game.play_opponent_mortal(action)
                        .expect("the opponent's move is legal");
                    continue;
                }
                if game.hand_is_over() {
                    for (index, answered) in live.drain(..).enumerate() {
                        let reviewed = (
                            game.review_all_last_dama(index).unwrap(),
                            game.review_all_last_decline(index).unwrap(),
                            game.review_all_last_lift(index).unwrap(),
                        );
                        assert_eq!(
                            reviewed, answered,
                            "seed {seed}, hand {hand}, decision {index}"
                        );
                        asked.reviewed += 1;
                    }
                    game.next_hand().expect("the next hand is dealt");
                    continue;
                }
                let (seat, at) = (game.seat, format!("seed {seed}, hand {hand}, the player"));
                let own = game.hand.phase == Phase::Act;
                let want = (
                    if own {
                        core_dama(&game.hand)
                    } else {
                        dama_absent()
                    },
                    game.hand.all_last_decline(seat) as u8,
                    if own {
                        core_lift(&game.hand)
                    } else {
                        lift_absent()
                    },
                );
                let answered = (
                    game.agent_all_last_dama(),
                    game.agent_all_last_decline(),
                    game.agent_all_last_lift(),
                );
                assert_eq!(answered, want, "{at}");
                let reach = game.agent_mask_after_reach();
                coded_as_the_mask(&answered.0, &game.hand, seat, &reach, &at);
                lift_coded_as_the_mask(&answered.2, &answered.0, &game.hand, seat, &reach, &at);
                asked.tally(&answered.0, answered.1, &answered.2);
                asked.players += 1;
                assert_eq!(live.len(), game.decisions.len(), "{at}");
                live.push(answered);
                let choice = players_move(&mut game);
                game.choose(&choice.kind, choice.tile)
                    .expect("the player's move is legal");
            }
        }
        println!("{asked:?} in {:.1} s", began.elapsed().as_secs_f64());
        let missing: Vec<&str> = [
            (asked.keeps_first, "a tile that keeps first"),
            (asked.last, "a win that leaves the player last"),
        ]
        .into_iter()
        .filter(|(count, _)| *count == 0)
        .map(|(_, what)| what)
        .collect();
        assert!(
            missing.is_empty(),
            "no game of seeds {WHOLE_GAMES:?} met {missing:?}: {asked:?}"
        );
        assert_eq!(asked.reviewed, asked.players, "{asked:?}");
        assert_eq!(asked.lift, asked.dama, "{asked:?}");
        assert!(asked.reseated > 0 && asked.previews > 0, "{asked:?}");
    }

    /// A reach's two commands, played back to back, leave the game the page
    /// left when it advanced between them, as it did until now: what
    /// `advance` plays (`play_on`) has nothing to play while a Trained
    /// opponent owes the tile its reach discards.
    #[test]
    fn a_reach_and_its_tile_need_no_advance_between_them() {
        let pair = |between: bool| {
            let mut game = east_to_act("123m123p123s11122z", "2z");
            assert!(game.play_opponent_mortal(MORTAL_REACH).unwrap());
            if between {
                game.play_on().unwrap();
            }
            let tile = game.opponent_mask_mortal()[..34]
                .iter()
                .position(|open| *open != 0)
                .expect("a reach names a tile");
            assert!(!game.play_opponent_mortal(tile).unwrap());
            game
        };
        let (apart, together) = (pair(true), pair(false));
        assert!(together.hand.players[Wind::East.index()].has_riichi());
        assert_eq!(together.hand, apart.hand);
        assert_eq!(together.log, apart.log);
        assert_eq!(
            serde_json::to_value(together.table_view()).unwrap(),
            serde_json::to_value(apart.table_view()).unwrap()
        );
    }
}
