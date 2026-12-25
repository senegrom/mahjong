//! Read-only analysis of a manually entered, partially observed table.
//! Unknown opponents' hands stay empty; only the selected hand is required.
#[path = "discard_facts.rs"]
mod discard_facts;
#[path = "review_position.rs"]
mod review_position;
#[path = "physical_settlement.rs"]
mod settlement;

use super::mortal_log::{self, History};
use super::{describe_action, describe_call, seat_title, tile_words};
use riichi::mjai::Event as MortalEvent;
use riichi_core::bot::{Bot, Style};
use riichi_core::encoding::{self, ACTIONS};
use riichi_core::game::{Call, Discard, Hand, Phase};
use riichi_core::hand::{ClaimedFrom, Meld, MeldKind, TileSet};
use riichi_core::rng::Rng;
use riichi_core::score::Riichi;
use riichi_core::tile::Tile;
use riichi_core::wall::Wall;
use riichi_core::Wind;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct Choice {
    index: Option<usize>,
    kind: String,
    tile: Option<String>,
    label: String,
    causes_furiten: bool,
}

/// Our moves that seat may make at this decision: the engine's own mask,
/// and a pass for every seat answering another seat's discard or quad.
///
/// A physical player can always decline a discard even when no call is
/// available. The game driver normally skips such a decision entirely, but a
/// guided or physical table stops at every discard. The listed choices,
/// Mortal's mask and the translation of Mortal's moves back all start from
/// this one answer, so no adviser is offered a decision it cannot make.
pub(super) fn legal_moves(hand: &Hand, seat: Wind) -> Vec<bool> {
    let mut mask = vec![false; ACTIONS];
    encoding::legal_mask(hand, seat, &mut mask);
    if hand.phase == Phase::CallWindow && hand.turn != seat {
        mask[encoding::PASS] = true;
    }
    mask
}

fn choices(hand: &Hand, seat: Wind) -> Vec<Choice> {
    let mut choices: Vec<Choice> = legal_moves(hand, seat)
        .into_iter()
        .enumerate()
        .filter(|(_, allowed)| *allowed)
        .filter_map(|(index, _)| {
            let action = if hand.phase == Phase::CallWindow {
                if index == encoding::PASS {
                    Some(describe_call(Call::Pass))
                } else {
                    encoding::decode_call(hand, seat, index).map(describe_call)
                }
            } else {
                encoding::decode_action(hand, index).map(describe_action)
            }?;
            Some(Choice {
                index: Some(index),
                kind: action.kind,
                tile: action.tile,
                label: action.label,
                // Passing a complete shape also causes furiten without a
                // scoring yaku. Use the engine's waits, not the Ron button.
                causes_furiten: index == encoding::PASS
                    && hand.pending_discard.is_some_and(|(_, tile)| {
                        let player = &hand.players[seat.index()];
                        player.waits().count(tile) > 0 && hand.could_rob_with(seat, tile)
                    }),
            })
        })
        .collect();
    // The trained action space names only the first kan of each kind. Keep
    // other legal kans available to a physical player and to built-in agents,
    // without inventing a separate network weight for them.
    if hand.phase == Phase::Act && hand.turn == seat {
        for action in hand.legal_actions().into_iter().map(describe_action) {
            if !choices
                .iter()
                .any(|c| c.kind == action.kind && c.tile == action.tile)
            {
                choices.push(Choice {
                    index: None,
                    kind: action.kind,
                    tile: action.tile,
                    label: action.label,
                    causes_furiten: false,
                });
            }
        }
    }
    choices
}

pub(super) fn choices_value(hand: &Hand, seat: Wind) -> Result<JsValue, JsValue> {
    serde_wasm_bindgen::to_value(&choices(hand, seat)).map_err(js_error)
}

pub(super) fn pick_value(hand: &Hand, seat: Wind, bot: &mut Bot) -> Result<JsValue, JsValue> {
    let action = match hand.phase {
        Phase::Act if hand.turn == seat => describe_action(bot.act(hand)),
        Phase::CallWindow if hand.turn != seat => {
            let offered = hand.legal_calls().into_iter().find(|(who, _)| *who == seat);
            let call = offered.map_or(Call::Pass, |(_, calls)| bot.call(hand, seat, &calls));
            describe_call(call)
        }
        _ => return Err(JsValue::from_str("no decision for this seat")),
    };
    serde_wasm_bindgen::to_value(&action).map_err(js_error)
}

fn js_error(error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

// Unknown keys are dropped, not refused: the serde bridge to JavaScript does
// not honour `deny_unknown_fields`, and a draft saved by an older page may
// carry fields this version no longer reads. A position is also written, as
// a game played here gives one of its decisions to a review that asks what
// would change Trained AI's mind (`review_position`), so it reads back as it
// was written.
//
// Who the players are is not written: Mortal numbers them from the game's
// first dealer, and the deal moves on one seat a hand, so the hand number
// says which player sits where (`History::of_kyoku`), for a played game and
// a typed-in table alike, and a table edited to another hand number is
// numbered as a game at that hand would be.
#[derive(Serialize, Deserialize)]
struct Position {
    seat: usize,
    turn: usize,
    phase: String,
    round: usize,
    kyoku: u8,
    counters: u32,
    riichi_sticks: u32,
    wall: usize,
    indicators: Vec<String>,
    players: [Seat; 4],
    drawn: Option<String>,
    pending: Option<String>,
    #[serde(default)]
    pending_kind: String,
    just_claimed: Option<String>,
    #[serde(default)]
    after_quad: bool,
    #[serde(default)]
    first_turns: bool,
}

#[derive(Serialize, Deserialize)]
struct Seat {
    hand: Vec<String>,
    melds: Vec<Set>,
    discards: Vec<Thrown>,
    score: i32,
    riichi: String,
    ippatsu: bool,
    furiten: bool,
    /// For the deciding seat in riichi, the tile it drew on the turn it
    /// declared, which the seat saw and a game played here recorded; Mortal
    /// reads the hand of that turn for as long as the riichi stands
    /// (`History::riichi_draw`). Left out where nobody recorded it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    riichi_draw: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Set {
    kind: String,
    tile: String,
    from: usize,
    /// For a quad the seat declared itself, the turn it was declared on:
    /// the order number of the discard that turn ended with, the same
    /// number that discard carries in the river, or for the turn being
    /// played now the number its discard will carry. Left out where nobody
    /// recorded it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    order: Option<u32>,
}

#[derive(Serialize, Deserialize)]
struct Thrown {
    tile: String,
    order: u32,
    drawn: bool,
    riichi: bool,
    claimed: bool,
}

/// The least the live wall holds while a first turn is left: North's first
/// draw leaves 66 tiles, and a table saved while the page's count could be
/// one short has 65.
const FIRST_TURNS_WALL: usize = 65;

fn tile(value: &str) -> Result<Tile, String> {
    value.parse().map_err(|_| format!("Invalid tile: {value}"))
}

fn count_visible(seen: &mut TileSet, tile: Tile) -> Result<(), String> {
    if seen.count(tile) >= 4 {
        return Err(format!(
            "More than four copies of {} are visible",
            tile_words(tile)
        ));
    }
    seen.add(tile);
    Ok(())
}

/// A set as it was entered, as the engine keeps one.
fn meld(set: &Set) -> Result<Meld, String> {
    let t = tile(&set.tile)?;
    let from = match set.from {
        0 => ClaimedFrom::SelfDrawn,
        1 => ClaimedFrom::Right,
        2 => ClaimedFrom::Across,
        3 => ClaimedFrom::Left,
        _ => return Err("Invalid call direction".into()),
    };
    let kind = match set.kind.as_str() {
        "chii" if t.rank() <= 7 && !t.is_honour() && set.from == 3 => MeldKind::Chii,
        "pon" => MeldKind::Pon,
        "kan" => MeldKind::ClaimedKan,
        "extended-kan" => MeldKind::ExtendedKan,
        "concealed-kan" => MeldKind::ConcealedKan,
        _ => return Err("Invalid meld: chii must be a suited sequence from the left".into()),
    };
    if (kind == MeldKind::ConcealedKan) != (set.from == 0) {
        return Err("Choose who supplied the call, or Self for a concealed kan".into());
    }
    Ok(Meld {
        kind,
        tile: t,
        from,
    })
}

/// The refusal of a called set whose discard is not marked as claimed.
fn unmarked(claimer: Wind, set: &Meld, target: Wind) -> String {
    format!(
        "{}'s {} needs the discard it took marked Claimed in {}'s river",
        seat_title(claimer),
        set_named(set),
        seat_title(target)
    )
}

fn wind(value: usize) -> Result<Wind, String> {
    [Wind::East, Wind::South, Wind::West, Wind::North]
        .get(value)
        .copied()
        .ok_or_else(|| "Invalid seat wind".into())
}

impl Position {
    fn build(&self) -> Result<(Hand, Wind), String> {
        self.build_selected(true)
    }

    /// Whether the table can still be in its first turns, by what lies on it:
    /// no set, one discard from each seat up to the one whose turn it is, and
    /// none after it. The page asks the same (`firstTurnsLeft`).
    fn first_turns_left(&self) -> bool {
        let thrown = self.turn + usize::from(self.phase != "act");
        self.wall >= FIRST_TURNS_WALL
            && self.players.iter().enumerate().all(|(seat, player)| {
                player.melds.is_empty() && player.discards.len() == usize::from(seat < thrown)
            })
    }

    /// What a fifth copy of `copy` is refused with: where a called set took it
    /// and that discard is not marked, the two count it twice, and the set is
    /// named. A discard marked there already may be that set's, and the copies
    /// then lie on the table.
    fn fifth_copy(&self, copy: Tile, said: String) -> String {
        for (index, player) in self.players.iter().enumerate() {
            for input in player.melds.iter().filter(|set| set.from != 0) {
                let Ok(set) = meld(input) else { continue };
                let took = set.tiles();
                let target = (index + input.from) % 4;
                let lies = |claimed: bool, tiles: &[Tile]| {
                    self.players[target].discards.iter().any(|thrown| {
                        thrown.claimed == claimed
                            && tile(&thrown.tile).is_ok_and(|tile| tiles.contains(&tile))
                    })
                };
                if took.contains(&copy) && lies(false, &[copy]) && !lies(true, &took) {
                    return unmarked(Wind::ALL[index], &set, Wind::ALL[target]);
                }
            }
        }
        said
    }

    // Settlement may select an unknown seat to validate the final discard.
    // Every supplied hand is still checked; winning/tenpai hands are required
    // separately by the settlement adapter. Advice always requires its hand.
    fn build_selected(&self, require_selected_hand: bool) -> Result<(Hand, Wind), String> {
        let seat = wind(self.seat)?;
        let turn = wind(self.turn)?;
        let round = wind(self.round)?;
        if !(1..=4).contains(&self.kyoku) || self.counters > 100 || self.riichi_sticks > 100 {
            return Err("Invalid round, honba or riichi bets".into());
        }
        let robbing = matches!(self.pending_kind.as_str(), "extended-kan" | "concealed-kan");
        let phase = match self.phase.as_str() {
            "act" if seat == turn => Phase::Act,
            "call" if seat != turn => Phase::CallWindow,
            "over" => return Err("This hand is finished".into()),
            // The seat's own kan, whether or not it can still be robbed.
            "draw" => return Err("Record the replacement draw first".into()),
            "call" if robbing => return Err("Record the replacement draw first".into()),
            _ => return Err("Select the acting seat, or another seat answering a discard".into()),
        };
        let scores = std::array::from_fn(|index| self.players[index].score);
        let mut hand = Hand::deal(
            &mut Rng::from_seed(0),
            round,
            self.kyoku,
            self.counters,
            self.riichi_sticks,
            scores,
        );
        hand.log.clear();
        hand.turn = turn;
        hand.phase = phase;
        hand.drawn = self.drawn.as_deref().map(tile).transpose()?;
        hand.just_claimed = self.just_claimed.as_deref().map(tile).transpose()?;
        hand.after_quad = self.after_quad;
        // A table typed in mid-hand may still have the flag of a new one. Taken
        // at its word, a hand with no yaku won by a blessing.
        hand.first_turns_unbroken = self.first_turns && self.first_turns_left();
        hand.pending_discard = self
            .pending
            .as_deref()
            .map(tile)
            .transpose()?
            .map(|t| (turn, t));
        hand.robbable_quad = if robbing {
            hand.pending_discard.map(|(_, t)| t)
        } else {
            None
        };
        hand.robbing_concealed = self.pending_kind == "concealed-kan";
        hand.discards_made = 0;
        if !matches!(
            self.pending_kind.as_str(),
            "" | "discard" | "extended-kan" | "concealed-kan"
        ) {
            return Err("Invalid pending call type".into());
        }
        if phase == Phase::CallWindow && hand.pending_discard.is_none() {
            return Err("Choose the pending tile".into());
        }
        if hand.pending_discard.is_some()
            && (phase == Phase::Act || hand.drawn.is_some() || hand.just_claimed.is_some())
        {
            return Err("A pending tile is answered without a drawn or just-claimed tile".into());
        }
        let mut visible = TileSet::new();
        let mut count = |copy: Tile| {
            count_visible(&mut visible, copy).map_err(|said| self.fifth_copy(copy, said))
        };
        let mut orders = std::collections::HashSet::new();
        let mut quads = 0usize;
        for (index, input) in self.players.iter().enumerate() {
            if input.hand.len() > 14
                || input.melds.len() > 4
                || input.discards.len() > 100
                || !(-100_000..=200_000).contains(&input.score)
            {
                return Err(format!(
                    "Seat {} has too many tiles, sets or discards, or an invalid score",
                    index + 1
                ));
            }
            let player = &mut hand.players[index];
            player.hand = TileSet::new();
            for value in &input.hand {
                let t = tile(value)?;
                player.hand.add(t);
                count(t)?;
            }
            player.melds.clear();
            for set in &input.melds {
                let meld = meld(set)?;
                for t in meld.tiles() {
                    count(t)?;
                }
                quads += usize::from(meld.kind.is_kan());
                player.melds.push(meld);
            }
            if input.riichi != "none"
                && player
                    .melds
                    .iter()
                    .any(|m| m.kind != MeldKind::ConcealedKan)
            {
                return Err(
                    "Riichi requires a closed hand: only concealed kans may stand beside it".into(),
                );
            }
            let expected = 13 - 3 * player.melds.len()
                + usize::from(phase == Phase::Act && index == self.turn);
            if ((index == self.seat && require_selected_hand) || !input.hand.is_empty())
                && player.hand.len() != expected
            {
                return Err(format!(
                    "{} needs {expected} concealed tiles, including any drawn tile",
                    ["East", "South", "West", "North"][index]
                ));
            }
            player.discards.clear();
            for entry in &input.discards {
                if entry.order >= 400 || !orders.insert(entry.order) {
                    return Err("Discard order numbers must be unique and below 400".into());
                }
                let t = tile(&entry.tile)?;
                if !entry.claimed {
                    count(t)?;
                }
                hand.discards_made = hand.discards_made.max(entry.order + 1);
                player.discards.push(Discard {
                    tile: t,
                    order: entry.order,
                    drawn: entry.drawn,
                    riichi: entry.riichi,
                    claimed: entry.claimed,
                });
            }
            player.discards.sort_by_key(|entry| entry.order);
            player.riichi = match input.riichi.as_str() {
                "none" => Riichi::None,
                "riichi" => Riichi::Declared,
                "double" => Riichi::Double,
                _ => return Err("Invalid riichi declaration".into()),
            };
            let declarations: Vec<_> = player.discards.iter().filter(|d| d.riichi).collect();
            if declarations.len() != usize::from(player.has_riichi()) {
                let who = seat_title(Wind::ALL[index]);
                return Err(if player.has_riichi() {
                    format!("Mark one discard as the one {who} declared riichi with")
                } else {
                    format!("{who}'s discard is marked Riichi, but its Declaration says No riichi")
                });
            }
            player.riichi_order = declarations.first().map(|d| d.order);
            if input.ippatsu && !player.has_riichi() {
                return Err("Ippatsu requires riichi".into());
            }
            if let Some(drawn) = &input.riichi_draw {
                tile(drawn)?;
                if index != self.seat || !player.has_riichi() {
                    return Err(
                        "Only the deciding seat in riichi records the tile it drew on the turn it declared"
                            .into(),
                    );
                }
            }
            player.ippatsu = input.ippatsu;
            player.furiten = false;
            player.temporary_furiten = input.furiten;
            // Permanent furiten is evaluated on the shape before the draw.
            let mut waiting = player.clone();
            if index == self.turn {
                if let Some(t) = hand.drawn {
                    waiting.hand.remove(t);
                }
            }
            waiting.refresh_furiten();
            // A hand still holding its draw waits without it: which tile that
            // is has to be said first, and is asked for below.
            let undrawn = index == self.turn && hand.drawn.is_none() && input.hand.len() % 3 == 2;
            if player.has_riichi() && !input.hand.is_empty() && !undrawn && !waiting.is_tenpai() {
                return Err(format!(
                    "{} is in riichi, but the tiles entered for it are not waiting",
                    ["East", "South", "West", "North"][index]
                ));
            }
            player.furiten = waiting.furiten;
        }
        // Only a quad the seat declared itself has a turn of its own: one
        // that one of the seat's own discards ended, or the turn being
        // played now, whose discard will carry the next order number, while
        // the seat that declared it still holds the replacement or waits on
        // the answer to a quad open to robbery. A set taken from a river is
        // told at the discard it took.
        let playing_on = (phase == Phase::Act && hand.after_quad) || robbing;
        for (index, input) in self.players.iter().enumerate() {
            for set in &input.melds {
                let Some(order) = set.order else {
                    continue;
                };
                let ended_it = input.discards.iter().any(|entry| entry.order == order);
                let being_played = playing_on && index == self.turn && order == hand.discards_made;
                if !matches!(set.kind.as_str(), "concealed-kan" | "extended-kan")
                    || !(ended_it || being_played)
                {
                    return Err(format!(
                        "Only a concealed or added kan records its turn, as the order number of one of {}'s own discards",
                        ["East", "South", "West", "North"][index]
                    ));
                }
            }
        }
        // Every discard marked as claimed must be explained by a called set
        // that took it from that seat; without this, marking extra copies of
        // a tile as claimed put a fifth one on the table.
        let taken = claims(&hand).map_err(|(seat, tile)| {
            format!(
                "{0}'s claimed {1} needs a called set that took it from {0}",
                seat_title(seat),
                tile_words(tile)
            )
        })?;
        // An added kan extends a triplet its seat claimed, so the turn it
        // records came after that claim.
        for (index, input) in self.players.iter().enumerate() {
            for (at, set) in input.melds.iter().enumerate() {
                let Some(order) = set.order.filter(|_| set.kind == "extended-kan") else {
                    continue;
                };
                if taken.iter().any(|claim| {
                    claim.claimer.index() == index && claim.meld == at && claim.order >= order
                }) {
                    return Err(format!(
                        "{}'s added kan of {} records a turn before its pon was called",
                        ["East", "South", "West", "North"][index],
                        tile_words(tile(&set.tile)?)
                    ));
                }
            }
        }
        // The editor keeps the flag through the kan's robbery window, so the
        // replacement that follows is known to be one; only a plain discard
        // window cannot be waiting for a replacement.
        if hand.after_quad && phase != Phase::Act && !robbing {
            return Err("Untick Replacement draw after kan: a discard is being answered".into());
        }
        if phase == Phase::Act {
            if hand.after_quad
                && (hand.drawn.is_none() || !hand.current().melds.iter().any(|m| m.kind.is_kan()))
            {
                return Err(
                    "A replacement draw needs a kan in the acting seat's sets and a drawn tile"
                        .into(),
                );
            }
            if let Some(t) = hand.drawn {
                if hand.current().hand.count(t) == 0 {
                    return Err("The drawn tile must be included in the acting hand".into());
                }
            } else if hand.just_claimed.is_none() {
                return Err("Choose the drawn tile, or the tile just claimed for a set".into());
            }
            if hand.drawn.is_some() && hand.just_claimed.is_some() {
                return Err("A turn starts with either a draw or a call".into());
            }
            if let Some(t) = hand.just_claimed {
                let took = |set: &Meld| {
                    matches!(set.kind, MeldKind::Chii | MeldKind::Pon) && set.tiles().contains(&t)
                };
                let sets = &hand.current().melds;
                if !sets.last().is_some_and(took) {
                    return Err(if sets.iter().any(took) {
                        "Enter the set just claimed last"
                    } else {
                        "The just-claimed tile must belong to a chii or pon"
                    }
                    .into());
                }
                // Swap-calling bars the claimed tile, and for a sequence the
                // tile at its other side (EMA section 3.3.2). A call that
                // leaves nothing else to discard is never offered, so no
                // game reaches this hand, and the engine offers it no move.
                let barred = hand.forbidden_discards();
                let held = &hand.current().hand;
                if !held.is_empty() && held.tiles().all(|tile| barred.contains(&tile)) {
                    return Err(
                        "Swap-calling bars every tile left in this hand, so that call could not have been made"
                            .into(),
                    );
                }
            }
        } else if let Some((_, t)) = hand.pending_discard {
            if robbing {
                let expected_kind = if hand.robbing_concealed {
                    MeldKind::ConcealedKan
                } else {
                    MeldKind::ExtendedKan
                };
                if !hand.players[self.turn]
                    .melds
                    .iter()
                    .any(|m| m.kind == expected_kind && m.tile == t)
                {
                    return Err("The pending kan must match its tile and kind in the declaring seat's called sets".into());
                }
            } else {
                let last = hand.players[self.turn].discards.last();
                if !last.is_some_and(|d| d.tile == t) {
                    let (who, what) = (seat_title(turn), tile_words(t));
                    return Err(format!(
                        "{who}'s last discard here is not the {what}: check Offered by, or add it to {who}'s discards"
                    ));
                }
                if !last.is_some_and(|d| !d.claimed && d.order + 1 == hand.discards_made) {
                    return Err("The pending tile must be the most recent unclaimed discard".into());
                }
            }
        }
        let indicators = self
            .indicators
            .iter()
            .map(|value| tile(value))
            .collect::<Result<Vec<_>, _>>()?;
        if quads > 4 {
            return Err("At most four kans can be declared in a hand".into());
        }
        // Before a kan's robbery window closes, its new indicator is not yet
        // exposed and no replacement tile has been taken.
        let completed_quads =
            quads.saturating_sub(usize::from(robbing && phase == Phase::CallWindow));
        if self.wall + completed_quads > 69 {
            return Err(
                "The live wall holds at most 69 tiles once the dealer has drawn, one fewer for each kan"
                    .into(),
            );
        }
        hand.wall =
            Wall::for_analysis(self.wall, &indicators, completed_quads).ok_or_else(|| {
                "Enter one dora indicator, and one more for each completed kan".to_string()
            })?;
        for t in indicators {
            count(t)?;
        }
        Ok((hand, seat))
    }

    /// What Mortal's replay of the position reads beyond the hand itself:
    /// who the players are, by the hand number, and where the position
    /// records them, the turn of each quad a seat declared itself and what
    /// the deciding seat drew on the turn it declared riichi.
    fn history(&self) -> History {
        let mut history = History::of_kyoku(self.kyoku);
        history.quads = std::array::from_fn(|index| {
            self.players[index]
                .melds
                .iter()
                .map(|set| set.order)
                .collect()
        });
        history.riichi_draw = self
            .players
            .get(self.seat)
            .and_then(|seat| seat.riichi_draw.as_deref())
            .and_then(|drawn| tile(drawn).ok());
        history
    }
}

/// A decision of a game played here as the position `PhysicalAnalysis`
/// reads, for `Game::review_position`: the decision's hand from the
/// deciding seat's side.
pub(super) fn review_position_value(hand: &Hand, seat: Wind) -> Result<JsValue, JsValue> {
    review_position::written(hand, seat)
        .map_err(js_error)?
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(js_error)
}

/// Owns an immutable validated position. It cannot draw random tiles or play
/// opponents; the physical table remains the authority for all updates.
#[wasm_bindgen]
pub struct PhysicalAnalysis {
    hand: Hand,
    seat: Wind,
    history: History,
}

#[wasm_bindgen]
impl PhysicalAnalysis {
    #[wasm_bindgen(constructor)]
    pub fn new(value: JsValue) -> Result<PhysicalAnalysis, JsValue> {
        let position: Position = serde_wasm_bindgen::from_value(value).map_err(js_error)?;
        let (hand, seat) = position.build().map_err(js_error)?;
        let history = position.history();
        Ok(Self {
            hand,
            seat,
            history,
        })
    }
    pub fn agent_choices(&self) -> Result<JsValue, JsValue> {
        choices_value(&self.hand, self.seat)
    }
    pub fn agent_pick(&self, kind: &str) -> Result<JsValue, JsValue> {
        let style = match kind {
            "beginner" => Style::beginner(),
            "club" => Style::club(),
            _ => return Err(JsValue::from_str("choose a built-in agent")),
        };
        pick_value(
            &self.hand,
            self.seat,
            &mut Bot::with_style(self.hand.discards_made as u64, style),
        )
    }

    /// This seat's observation as Mortal builds it, rebuilt from the
    /// position by replaying what it says happened.
    pub fn agent_observation_mortal(&self) -> Result<Vec<f32>, JsValue> {
        self.planes(false, false)
    }

    /// The same observation of the renamed game, characters and circles
    /// trading names, for a question Trained AI hesitates over. Its moves
    /// are `agent_mask_mortal`'s renamed.
    pub fn agent_observation_mortal_renamed(&self) -> Result<Vec<f32>, JsValue> {
        self.planes(false, true)
    }

    /// The same seat once a reach is declared, for the second question a
    /// declaration asks. Nothing is declared: it is put to a copy.
    pub fn agent_observation_after_reach(&self) -> Result<Vec<f32>, JsValue> {
        self.planes(true, false)
    }

    /// The same of the renamed game. Its moves are
    /// `agent_mask_after_reach`'s renamed.
    pub fn agent_observation_after_reach_renamed(&self) -> Result<Vec<f32>, JsValue> {
        self.planes(true, true)
    }

    /// Which of Mortal's moves this seat may make, by our rules.
    pub fn agent_mask_mortal(&self) -> Vec<u8> {
        super::mortal_mask_of(&self.hand, self.seat, false)
            .iter()
            .map(|flag| u8::from(*flag))
            .collect()
    }

    /// Which tiles a declaration may discard, in Mortal's numbering.
    pub fn agent_mask_after_reach(&self) -> Vec<u8> {
        super::mortal_mask_of(&self.hand, self.seat, true)
            .iter()
            .map(|flag| u8::from(*flag))
            .collect()
    }

    pub fn agent_action_from_mortal(&self, action: usize, after_reach: bool) -> i32 {
        super::action_from_mortal(&self.hand, self.seat, action, after_reach)
    }

    pub fn mortal_action_of(&self, ours: usize) -> i32 {
        super::mortal_action_for(ours)
    }

    /// How many concealed tiles each of the three other seats holds, in the
    /// order the belief head answers in: the next player, the one across,
    /// then the previous. A guessed hand is a share of these.
    pub fn concealed_counts(&self) -> Vec<u32> {
        concealed_counts(&self.hand, self.seat)
    }

    /// This seat's all-last dama codes, a byte a tile kind
    /// (`last_hand::dama_codes`): zeros but at the seat's own move, and read
    /// as play would leave a furiten tick there, cleared.
    pub fn agent_all_last_dama(&self) -> Vec<u8> {
        super::last_hand::dama_codes(&self.hand, self.seat)
    }

    /// This seat's lift codes, a byte a tile kind (`last_hand::lift_codes`):
    /// zeros but at the seat's own move, and read as play would leave a
    /// furiten tick there, cleared.
    pub fn agent_all_last_lift(&self) -> Vec<u8> {
        super::last_hand::lift_codes(&self.hand, self.seat)
    }

    /// This seat's decline-last code (`last_hand::decline_code`), a furiten
    /// tick read as it stands.
    pub fn agent_all_last_decline(&self) -> u8 {
        super::last_hand::decline_code(&self.hand, self.seat)
    }
}

impl PhysicalAnalysis {
    fn planes(&self, after_reach: bool, renamed: bool) -> Result<Vec<f32>, JsValue> {
        replayed_planes(&self.hand, self.seat, &self.history, after_reach, renamed)
            .ok_or_else(|| JsValue::from_str(&replay_refusal(&self.hand, self.seat)))
    }
}

/// The planes Mortal's encoder builds for `seat` of a position replayed with
/// `history`, and with `after_reach`, where the seat may declare riichi, the
/// planes once it has, for the second question a declaration asks. With
/// `renamed` they are the renamed game's, every event replayed with
/// characters and circles trading names. `None` where the replay refuses
/// the position.
///
/// The declaration is put to a copy of the state, never to a game: it is
/// recorded only when the move is actually made. It is told as the seat's
/// player number, which the replay numbered the seat by. Told as another
/// number it would be another player's riichi, and the seat's own state
/// would read it as holding a tile too many.
pub(super) fn replayed_planes(
    hand: &Hand,
    seat: Wind,
    history: &History,
    after_reach: bool,
    renamed: bool,
) -> Option<Vec<f32>> {
    let mut state = mortal_log::state_named(hand, seat, history, renamed)?;
    if after_reach && super::may_reach_from(hand, seat) {
        let _ = state.update(&MortalEvent::Reach {
            actor: history.seating[seat.index()] as u8,
        });
    }
    let (observation, _mask) = state.encode_obs(super::MORTAL_VERSION, false);
    Some(observation.iter().copied().collect())
}

/// Why the replay refused a position. The editor takes a called set and the
/// Claimed tick on the discard it took as two separate edits, so a missing
/// tick is the likeliest cause, and the set is named. So is a set of the seat
/// asked about that no discard of its own follows: its tiles are known only
/// with the one thrown after the call. Anything else gets the general refusal.
fn replay_refusal(hand: &Hand, seat: Wind) -> String {
    let taken = claims(hand).ok();
    let Some((claimer, set, target)) = taken.as_ref().and_then(|taken| unclaimed_set(hand, taken))
    else {
        if let Some((set, order)) =
            taken.and_then(|taken| mortal_log::unfollowed_set(hand, &taken, seat))
        {
            let (who, named) = (seat_title(seat), set_named(&set));
            // The set took the last discard at the table, and a drawn tile was
            // chosen: either the call was just made, or the table was joined in
            // mid-hand and what was thrown since is not entered.
            if hand.phase == Phase::Act && hand.turn == seat && order + 1 == hand.discards_made {
                return format!("{who}'s {named}: enter the tile {who} threw after it, or choose it as Tile just claimed");
            }
            return format!("{who}'s {named} needs the tile {who} threw after it in {who}'s discards, numbered after the one it took");
        }
        return "This position cannot be replayed as a hand: check the discard order numbers, the called sets and the wall count".into();
    };
    unmarked(claimer, &set, target)
}

/// A called set as the refusals name it, its tiles as the page's menus do.
fn set_named(set: &Meld) -> String {
    let tile = tile_words(set.tile);
    match set.kind {
        MeldKind::Chii => {
            let run = set.tiles();
            let last = tile_words(run[2]);
            format!("chii of {}–{}–{last}", run[0].rank(), run[1].rank())
        }
        MeldKind::Pon => format!("pon of {tile}"),
        MeldKind::ClaimedKan => format!("open kan of {tile}"),
        MeldKind::ExtendedKan => format!("added kan of {tile}"),
        MeldKind::ConcealedKan => format!("concealed kan of {tile}"),
    }
}

/// The three other seats' concealed tile counts, from the seat asked
/// outwards. The drawn tile counts: it is in the hand until it is let go,
/// and that is how the hands the belief head was trained against were
/// counted too.
///
/// A typed-in table leaves the hands nobody has shown empty, but they are
/// hidden, not empty: every seat holds thirteen tiles less three for each
/// set it has called, and one more while it is the seat to act.
pub(super) fn concealed_counts(hand: &Hand, seat: Wind) -> Vec<u32> {
    (1..4)
        .map(|offset| {
            let other = seat.plus(offset);
            let player = &hand.players[other.index()];
            let held = if player.hand.is_empty() {
                13 - 3 * player.melds.len()
                    + usize::from(hand.phase == Phase::Act && hand.turn == other)
            } else {
                player.hand.len()
            };
            held as u32
        })
        .collect()
}

/// A discard marked as claimed, paired with the called set that took it.
pub(super) struct Claim {
    /// Whose river the discard lies in.
    pub(super) target: Wind,
    /// The discard's order number, which is when the set was called.
    pub(super) order: u32,
    /// The tile taken.
    pub(super) tile: Tile,
    /// The seat that called.
    pub(super) claimer: Wind,
    /// Which of the claimer's sets took it.
    pub(super) meld: usize,
}

/// A called set that took a tile from somebody's river.
struct Taker {
    /// Whose river it took from.
    from: Wind,
    /// The tiles it could have taken: any of a chii's three.
    tiles: Vec<Tile>,
    claimer: Wind,
    meld: usize,
}

/// Pairs every discard marked as claimed with a called set that took it:
/// one taken from that seat and holding that tile, no set taking two.
///
/// A chii can explain more than one tile kind, so this is an injective
/// matching rather than a first fit: an earlier pairing may have to move to
/// make room for a later one. It never reorders the recorded meld history.
/// Where more than one pairing would do, it keeps to what the position says
/// happened: a claim gave the turn to its caller, so a claimed discard goes
/// first to the seat that made the next discard, and the tiles one seat took
/// from another go to its sets in the order they were recorded.
///
/// The position's validation and Mortal's replay of it both read this one
/// answer, so the replay pairs every claim the way validation did; only the
/// replay also needs every called set paired (`unclaimed_set`). The error
/// names the first claimed discard no set explains.
pub(super) fn claims(hand: &Hand) -> Result<Vec<Claim>, (Wind, Tile)> {
    let mut takers: Vec<Taker> = Vec::new();
    for claimer in Wind::ALL {
        for (meld, set) in hand.players[claimer.index()].melds.iter().enumerate() {
            let offset = match set.from {
                ClaimedFrom::Right => 1,
                ClaimedFrom::Across => 2,
                ClaimedFrom::Left => 3,
                ClaimedFrom::SelfDrawn => continue,
            };
            let tiles = match set.kind {
                MeldKind::Chii => set.tiles(),
                MeldKind::ConcealedKan => continue,
                _ => vec![set.tile],
            };
            takers.push(Taker {
                from: claimer.plus(offset),
                tiles,
                claimer,
                meld,
            });
        }
    }
    let mut played: Vec<(u32, Wind)> = Wind::ALL
        .into_iter()
        .flat_map(|seat| {
            hand.players[seat.index()]
                .discards
                .iter()
                .map(move |discard| (discard.order, seat))
        })
        .collect();
    played.sort_unstable_by_key(|(order, _)| *order);
    let claimed: Vec<(Wind, u32, Tile)> = Wind::ALL
        .into_iter()
        .flat_map(|seat| {
            hand.players[seat.index()]
                .discards
                .iter()
                .filter(|discard| discard.claimed)
                .map(move |discard| (seat, discard.order, discard.tile))
        })
        .collect();
    // For each claimed discard, the sets that could have taken it, the
    // likeliest first. A claim nothing has followed yet belongs to the seat
    // that holds the turn now.
    let candidates: Vec<Vec<usize>> = claimed
        .iter()
        .map(|&(seat, order, tile)| {
            let caller = played
                .iter()
                .find(|(later, _)| *later > order)
                .map_or(hand.turn, |(_, next)| *next);
            let mut sets: Vec<usize> = (0..takers.len())
                .filter(|&at| takers[at].from == seat && takers[at].tiles.contains(&tile))
                .collect();
            sets.sort_by_key(|&at| takers[at].claimer != caller);
            sets
        })
        .collect();
    let mut owners = vec![None; takers.len()];
    for (claim, &(seat, _, tile)) in claimed.iter().enumerate() {
        if !assign_claim(
            claim,
            &candidates,
            &mut owners,
            &mut vec![false; takers.len()],
        ) {
            return Err((seat, tile));
        }
    }
    let mut paired: Vec<Claim> = owners
        .iter()
        .zip(&takers)
        .filter_map(|(owner, taker)| {
            let (target, order, tile) = claimed[(*owner)?];
            Some(Claim {
                target,
                order,
                tile,
                claimer: taker.claimer,
                meld: taker.meld,
            })
        })
        .collect();
    paired.sort_unstable_by_key(|claim| claim.order);
    Ok(paired)
}

/// The first set taken from a river that no claimed discard was paired
/// with, if any: the seat that called it, the set, and whose river it took
/// from.
///
/// Validation lets such a set stand, since Club and Beginner read the sets
/// themselves. The trained adviser's replay cannot: it tells a set at the
/// discard it took, so a set with no claimed discard would be left out of
/// the network's view, together with any indicator its quad turned.
pub(super) fn unclaimed_set(hand: &Hand, taken: &[Claim]) -> Option<(Wind, Meld, Wind)> {
    Wind::ALL.into_iter().find_map(|claimer| {
        let melds = &hand.players[claimer.index()].melds;
        melds.iter().enumerate().find_map(|(at, set)| {
            let offset = match set.from {
                ClaimedFrom::Right => 1,
                ClaimedFrom::Across => 2,
                ClaimedFrom::Left => 3,
                ClaimedFrom::SelfDrawn => return None,
            };
            let paired = taken
                .iter()
                .any(|claim| claim.claimer == claimer && claim.meld == at);
            if paired || set.kind == MeldKind::ConcealedKan {
                return None;
            }
            Some((claimer, *set, claimer.plus(offset)))
        })
    })
}

/// Finds a set for one claimed discard, moving earlier pairings along where
/// that makes room. A free set is taken before any pairing is disturbed, so
/// one already made moves only when nothing else will do. The visited set
/// bounds a search to the public meld count (at most sixteen), including
/// cycles.
fn assign_claim(
    claim: usize,
    candidates: &[Vec<usize>],
    owners: &mut [Option<usize>],
    visited: &mut [bool],
) -> bool {
    if let Some(&free) = candidates[claim].iter().find(|&&set| owners[set].is_none()) {
        owners[free] = Some(claim);
        return true;
    }
    for &set in &candidates[claim] {
        if visited[set] {
            continue;
        }
        visited[set] = true;
        if let Some(previous) = owners[set] {
            if assign_claim(previous, candidates, owners, visited) {
                owners[set] = Some(claim);
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seat(hand: &str) -> Seat {
        Seat {
            hand: hand
                .split(' ')
                .filter(|t| !t.is_empty())
                .map(String::from)
                .collect(),
            melds: Vec::new(),
            discards: Vec::new(),
            score: 30000,
            riichi: "none".into(),
            ippatsu: false,
            furiten: false,
            riichi_draw: None,
        }
    }

    fn thrown(tile: &str, order: u32, claimed: bool) -> Thrown {
        Thrown {
            tile: tile.into(),
            order,
            drawn: false,
            riichi: false,
            claimed,
        }
    }

    fn set(kind: &str, tile: &str, from: usize) -> Set {
        Set {
            kind: kind.into(),
            tile: tile.into(),
            from,
            order: None,
        }
    }

    /// East to act after a draw, holding a plain hand with the drawn tile in it.
    fn acting() -> Position {
        Position {
            seat: 0,
            turn: 0,
            phase: "act".into(),
            round: 0,
            kyoku: 1,
            counters: 0,
            riichi_sticks: 0,
            wall: 60,
            indicators: vec!["3s".into()],
            players: [
                seat("1m 2m 3m 4p 5p 6p 7s 8s 9s 1z 1z 2z 3z 5z"),
                seat(""),
                seat(""),
                seat(""),
            ],
            drawn: Some("5z".into()),
            pending: None,
            pending_kind: "discard".into(),
            just_claimed: None,
            after_quad: false,
            first_turns: false,
        }
    }

    fn overlapping_chii() -> Position {
        let mut position = acting();
        position.seat = 1;
        position.turn = 1;
        position.players[0] = seat("");
        position.players[1] = seat("1s 1s 1s 5z 5z");
        position.players[1].melds = vec![
            set("chii", "1p", 3),
            set("chii", "1m", 3),
            set("chii", "3m", 3),
        ];
        position.players[0].discards = vec![
            thrown("1p", 0, true),
            thrown("3m", 4, true),
            thrown("5m", 8, true),
        ];
        position
    }

    #[test]
    fn complete_chii_matching_is_independent_of_meld_and_discard_order() {
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for meld_order in permutations {
            for discard_order in permutations {
                let mut position = overlapping_chii();
                let tiles = ["1p", "1m", "3m"];
                position.players[1].melds = meld_order.map(|i| set("chii", tiles[i], 3)).into();
                let claimed = ["1p", "3m", "5m"];
                position.players[0].discards = discard_order
                    .iter()
                    .enumerate()
                    .map(|(i, &kind)| thrown(claimed[kind], (4 * i) as u32, true))
                    .collect();
                // Exercise the position-builder used by physical advice AND settlement.
                for require_hand in [true, false] {
                    let (hand, _) = position.build_selected(require_hand).unwrap();
                    let actual: Vec<_> = hand.players[1].melds.iter().map(|m| m.tile).collect();
                    let expected: Vec<_> = meld_order
                        .iter()
                        .map(|&i| tile(tiles[i]).unwrap())
                        .collect();
                    assert_eq!(actual, expected, "validation must preserve meld history");
                }
            }
        }
    }

    /// The planes the trained network reads for a position, from the replay.
    fn trained_planes(position: &Position) -> Vec<f32> {
        let (hand, seat) = position.build().expect("a valid position");
        let state = mortal_log::state_for(&hand, seat, &History::of_kyoku(hand.kyoku))
            .expect("the replay builds");
        let (planes, _) = state.encode_obs(crate::MORTAL_VERSION, false);
        planes.iter().copied().collect()
    }

    /// A hand as it is really played: South calls East's 1p as 1-2-3p, its
    /// 3m as 1-2-3m and its 5m as 3-4-5m, discarding after each, and now
    /// holds a draw. The sets are entered in `meld_order`.
    fn three_chii(meld_order: [usize; 3]) -> Position {
        let tiles = ["1p", "1m", "3m"];
        let mut position = acting();
        position.seat = 1;
        position.turn = 1;
        position.wall = 59;
        position.players[0] = seat("");
        position.players[0].discards = vec![
            thrown("1p", 0, true),
            thrown("3m", 4, true),
            thrown("5m", 8, true),
            thrown("6z", 12, false),
        ];
        position.players[1] = seat("1s 1s 1s 5z 5z");
        position.players[1].melds = meld_order
            .iter()
            .map(|&at| set("chii", tiles[at], 3))
            .collect();
        position.players[1].discards = vec![
            thrown("9s", 1, false),
            thrown("9s", 5, false),
            thrown("8s", 9, false),
        ];
        position.players[2].discards = vec![
            thrown("1z", 2, false),
            thrown("1z", 6, false),
            thrown("2z", 10, false),
        ];
        position.players[3].discards = vec![
            thrown("3z", 3, false),
            thrown("3z", 7, false),
            thrown("4z", 11, false),
        ];
        position
    }

    #[test]
    fn every_order_of_the_same_sets_replays_to_the_same_planes() {
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let first = trained_planes(&three_chii(permutations[0]));
        for meld_order in permutations {
            let planes = trained_planes(&three_chii(meld_order));
            assert!(planes == first, "sets entered as {meld_order:?}");
        }
    }

    /// South called 1-2-3m on East's first 3m and 3-4-5m on its second,
    /// discarding after each, with the two sets entered as `melds`.
    fn twice_claimed(melds: [&str; 2]) -> Position {
        let mut position = acting();
        position.seat = 1;
        position.turn = 1;
        position.wall = 62;
        position.players[0] = seat("");
        position.players[0].discards = vec![
            thrown("3m", 0, true),
            thrown("3m", 4, true),
            thrown("6z", 8, false),
        ];
        position.players[1] = seat("1s 1s 1s 5z 5z 7p 8p 9p");
        position.players[1].melds = melds.iter().map(|low| set("chii", low, 3)).collect();
        position.players[1].discards = vec![thrown("9s", 1, false), thrown("9s", 5, false)];
        position.players[2].discards = vec![thrown("1z", 2, false), thrown("1z", 6, false)];
        position.players[3].discards = vec![thrown("3z", 3, false), thrown("3z", 7, false)];
        position
    }

    #[test]
    fn one_tile_claimed_twice_from_one_seat_replays_in_the_order_entered() {
        for melds in [["1m", "3m"], ["3m", "1m"]] {
            let (hand, seat) = twice_claimed(melds).build().expect("a valid position");
            let paired: Vec<(u32, usize)> = claims(&hand)
                .expect("both discards are explained")
                .iter()
                .map(|claim| (claim.order, claim.meld))
                .collect();
            assert_eq!(paired, vec![(0, 0), (4, 1)], "sets entered as {melds:?}");
            assert!(
                mortal_log::state_for(&hand, seat, &History::of_kyoku(hand.kyoku)).is_some(),
                "sets entered as {melds:?}"
            );
        }
    }

    #[test]
    fn a_claimed_discard_goes_to_the_seat_that_played_next() {
        // West pons East's first 3m and discards; North plays; East lets
        // another 3m go, South chiis it as 1-2-3m and discards; South has
        // since drawn. Either set could hold either 3m.
        let mut position = acting();
        position.seat = 1;
        position.turn = 1;
        position.wall = 63;
        position.players[0] = seat("");
        position.players[0].discards = vec![
            thrown("3m", 0, true),
            thrown("3m", 3, true),
            thrown("6z", 7, false),
        ];
        position.players[1] = seat("1s 1s 1s 5z 5z 7p 8p 9p 9p 9p 2z");
        position.players[1].melds = vec![set("chii", "1m", 3)];
        position.players[1].discards = vec![thrown("9s", 4, false)];
        position.players[2].melds = vec![set("pon", "3m", 2)];
        position.players[2].discards = vec![thrown("1z", 1, false), thrown("1z", 5, false)];
        position.players[3].discards = vec![thrown("3z", 2, false), thrown("3z", 6, false)];
        let (hand, seat) = position.build().expect("a valid position");
        let paired: Vec<(u32, Wind)> = claims(&hand)
            .expect("both discards are explained")
            .iter()
            .map(|claim| (claim.order, claim.claimer))
            .collect();
        assert_eq!(paired, vec![(0, Wind::West), (3, Wind::South)]);
        assert!(mortal_log::state_for(&hand, seat, &History::of_kyoku(hand.kyoku)).is_some());
    }

    #[test]
    fn complete_matching_still_rejects_reused_unexplained_and_wrong_source_claims() {
        let mut position = overlapping_chii();
        position.players[0].discards.push(thrown("1p", 12, true));
        assert!(position.build().unwrap_err().contains("needs a called set"));
        let mut position = overlapping_chii();
        position.players[0].discards[2].tile = "9p".into();
        assert!(position.build().unwrap_err().contains("needs a called set"));
        let mut position = overlapping_chii();
        position.players[2].discards = std::mem::take(&mut position.players[0].discards);
        assert!(position.build().unwrap_err().contains("needs a called set"));
    }

    #[test]
    fn a_claimed_discard_needs_a_set_that_took_it() {
        let mut position = acting();
        // Four in hand and a fifth on the table, hidden behind "claimed".
        position.players[0] = seat("1m 1m 1m 1m 4p 5p 6p 7s 8s 9s 1z 2z 3z 5z");
        position.players[1].discards.push(thrown("1m", 0, true));
        assert_eq!(
            position.build().map(|_| ()).unwrap_err(),
            "South's claimed 1 characters needs a called set that took it from South"
        );

        // A pon that took it from South explains the claimed discard.
        let mut position = acting();
        position.players[0] = seat("4p 5p 6p 7s 8s 9s 1z 2z 3z 5z 5z");
        position.players[0].melds.push(set("pon", "1m", 1));
        position.players[1].discards.push(thrown("1m", 0, true));
        position
            .build()
            .expect("a claimed discard matched by a pon is fine");
    }

    /// East to act on its draw after two rounds nobody called, with no hand
    /// but East's typed in, and West showing a pon of red dragons taken
    /// from North, though nothing in North's river is marked Claimed.
    fn unticked_pon() -> Position {
        let mut position = acting();
        position.wall = 61;
        let rivers = [["9m", "8m"], ["9p", "8p"], ["9s", "8s"], ["4z", "6z"]];
        for (at, river) in rivers.iter().enumerate() {
            position.players[at].discards = river
                .iter()
                .enumerate()
                .map(|(turn, tile)| thrown(tile, (4 * turn + at) as u32, false))
                .collect();
        }
        position.players[2].melds.push(set("pon", "7z", 1));
        position
    }

    /// The replay tells each called set at the claimed discard it took, so
    /// a set with none would be missing from the planes, and a quad's
    /// indicator with it. Validation lets the set stand, since Club and
    /// Beginner read the sets themselves; only the replay refuses, naming
    /// the set and the river its discard lies in.
    #[test]
    fn a_called_set_without_its_claimed_discard_is_refused_by_the_replay() {
        let (hand, seat) = unticked_pon().build().expect("validation lets it stand");
        assert!(mortal_log::state_for(&hand, seat, &History::of_kyoku(hand.kyoku)).is_none());
        assert_eq!(
            replay_refusal(&hand, seat),
            "West's pon of red dragon needs the discard it took marked Claimed in North's river"
        );

        // Ticked: North's second discard was the dragon West called, and West
        // and then North have discarded since.
        let mut position = unticked_pon();
        position.players[3].discards[1] = thrown("7z", 7, true);
        position.players[2].discards.push(thrown("1p", 8, false));
        position.players[3].discards.push(thrown("2p", 9, false));
        position.wall = 60;
        let (hand, seat) = position.build().expect("a valid position");
        assert!(mortal_log::state_for(&hand, seat, &History::of_kyoku(hand.kyoku)).is_some());

        let mut position = unticked_pon();
        position.players[2].melds[0] = set("kan", "7z", 1);
        position.indicators.push("9p".into());
        position.wall = 60;
        let (hand, seat) = position.build().expect("validation lets it stand");
        assert!(mortal_log::state_for(&hand, seat, &History::of_kyoku(hand.kyoku)).is_none());
        assert_eq!(
            replay_refusal(&hand, seat),
            "West's open kan of red dragon needs the discard it took marked Claimed in North's river"
        );
        assert_eq!(
            set_named(&meld(&set("chii", "2m", 3)).unwrap()),
            "chii of 2–3–4 characters"
        );

        // Ticked, but without the tile West threw after its pon: West's hand
        // at the deal is not known, and West is told which tile is missing.
        // Another seat asked of the same table is not sent there.
        let mut position = unticked_pon();
        position.players[3].discards[1] = thrown("7z", 7, true);
        position.players[3].discards.push(thrown("2p", 8, false));
        position.wall = 61;
        let (hand, _) = position.build().expect("validation lets it stand");
        assert_eq!(
            replay_refusal(&hand, Wind::West),
            "West's pon of red dragon needs the tile West threw after it in West's discards, numbered after the one it took"
        );
        assert!(!replay_refusal(&hand, Wind::East).contains("West threw"));
    }

    fn refused(position: &Position) -> String {
        position.build().map(|_| ()).expect_err("a refusal")
    }

    /// An open kan holds all four copies of its tile, so the discard it took,
    /// not marked yet, is a fifth: the page takes the set and the mark as two
    /// edits, and what is missing is the mark. A tile really typed too often
    /// is still said to be, whatever sets lie beside it.
    #[test]
    fn a_set_whose_discard_is_not_marked_is_named_before_a_fifth_copy() {
        let mut position = unticked_pon();
        position.players[2].melds[0] = set("kan", "7z", 1);
        position.players[3].discards[1] = thrown("7z", 7, false);
        position.indicators.push("9p".into());
        let missing = "West's open kan of red dragon needs the discard it took marked Claimed in North's river";
        assert_eq!(refused(&position), missing);
        // The same where the copies meet in another order: a pon, its discard
        // and one in the hand.
        let mut position = unticked_pon();
        position.players[3].discards[1] = thrown("7z", 7, false);
        position.players[0].hand[13] = "7z".into();
        position.drawn = Some("7z".into());
        assert_eq!(refused(&position), missing.replace("open kan", "pon"));
        // Marked, a second one there is a tile typed twice; so is one the set
        // did not take, and one in another river.
        let fifth = "More than four copies of red dragon are visible";
        position.players[3].discards[1].claimed = true;
        position.players[3].discards.push(thrown("7z", 11, false));
        assert_eq!(refused(&position), fifth);
        position.players[3].discards.truncate(1);
        position.players[1].discards[1] = thrown("7z", 5, false);
        assert_eq!(refused(&position), fifth);
    }

    /// What a decision lacks is named by the field that has to be put right.
    #[test]
    fn a_refused_table_names_the_next_step() {
        let phase = |phase: &str, kind: &str| {
            let mut position = pass_only_response();
            position.turn = 0;
            position.phase = phase.into();
            position.pending_kind = kind.into();
            refused(&position)
        };
        // After the seat's own kan, a win, and a discard of its own.
        assert_eq!(
            phase("draw", "discard"),
            "Record the replacement draw first"
        );
        assert_eq!(
            phase("call", "concealed-kan"),
            "Record the replacement draw first"
        );
        assert_eq!(phase("over", "discard"), "This hand is finished");
        assert_eq!(
            phase("call", "discard"),
            "Select the acting seat, or another seat answering a discard"
        );
        // A response with no tile chosen, offered by the wrong seat, or not
        // typed into that seat's river; and to a tile already taken.
        let mut position = pass_only_response();
        position.pending = None;
        assert_eq!(refused(&position), "Choose the pending tile");
        position.pending = Some("8s".into());
        assert_eq!(
            refused(&position),
            "South's last discard here is not the 8 bamboo: check Offered by, or add it to South's discards"
        );
        let mut position = pass_only_response();
        position.players[2].melds.push(set("pon", "9m", 3));
        position.players[1].discards[0].claimed = true;
        assert_eq!(
            refused(&position),
            "The pending tile must be the most recent unclaimed discard"
        );
        // The tick of an earlier replacement, and the indicators.
        let mut position = pass_only_response();
        position.after_quad = true;
        assert_eq!(
            refused(&position),
            "Untick Replacement draw after kan: a discard is being answered"
        );
        let mut position = acting();
        position.indicators.clear();
        assert_eq!(
            refused(&position),
            "Enter one dora indicator, and one more for each completed kan"
        );
    }

    /// A riichi is entered in two places, at the head of the seat's panel and
    /// at the discard it was declared with, and either can be forgotten.
    #[test]
    fn a_riichi_entered_in_one_place_alone_says_which_is_missing() {
        let declared = |riichi: &str, marks: &[bool]| {
            let mut position = acting();
            for (at, mark) in marks.iter().enumerate() {
                let mut entry = thrown(["9m", "8m"][at], at as u32, false);
                entry.riichi = *mark;
                position.players[2].discards.push(entry);
            }
            position.players[2].riichi = riichi.into();
            position.build().map(|_| ()).err()
        };
        let mark = "Mark one discard as the one West declared riichi with";
        assert_eq!(declared("riichi", &[false, true]), None);
        assert_eq!(
            declared("none", &[true, false]).as_deref(),
            Some("West's discard is marked Riichi, but its Declaration says No riichi")
        );
        assert_eq!(declared("riichi", &[false, false]).as_deref(), Some(mark));
        assert_eq!(declared("riichi", &[true, true]).as_deref(), Some(mark));
    }

    /// Trained advice after a call, with a tile chosen as drawn: the call was
    /// just made, or the table was joined in mid-hand with what was thrown
    /// since left out. One sentence names both ways on.
    #[test]
    fn a_drawn_tile_after_the_last_call_says_both_ways_on() {
        let mut position = unticked_pon();
        position.players[0].melds.push(set("pon", "7z", 3));
        position.players[0].hand.truncate(10);
        position.players[0].hand.push("5z".into());
        position.players[2].melds.clear();
        position.players[3].discards[1] = thrown("7z", 7, true);
        let (hand, seat) = position.build().expect("validation lets it stand");
        assert_eq!(
            replay_refusal(&hand, seat),
            "East's pon of red dragon: enter the tile East threw after it, or choose it as Tile just claimed"
        );
        position.drawn = None;
        position.just_claimed = Some("7z".into());
        let (hand, seat) = position.build().expect("the call as it was made");
        assert!(mortal_log::state_for(&hand, seat, &History::of_kyoku(hand.kyoku)).is_some());
    }

    /// Which set a call has just made is read from the order the sets were
    /// entered in, so a pon entered before an older chii is not taken for it:
    /// the refusal says what to do. A tile in no set is told apart.
    #[test]
    fn the_set_just_claimed_is_the_one_entered_last() {
        let claimed = |melds: Vec<Set>| {
            let mut position = acting();
            position.drawn = None;
            position.just_claimed = Some("5z".into());
            position.players[0] = seat("2m 3m 4p 5p 6p 9s 9s 1z");
            position.players[0].melds = melds;
            position.build().map(|_| ()).err()
        };
        let (pon, chii) = (|| set("pon", "5z", 3), || set("chii", "1s", 3));
        assert_eq!(claimed(vec![chii(), pon()]), None);
        assert_eq!(
            claimed(vec![pon(), chii()]).as_deref(),
            Some("Enter the set just claimed last")
        );
        assert_eq!(
            claimed(vec![chii(), set("pon", "6z", 3)]).as_deref(),
            Some("The just-claimed tile must belong to a chii or pon")
        );
    }

    /// Claiming 4 characters for 4-5-6 bars the 4 and the 7 (EMA section
    /// 3.3.2). A hand left holding nothing else could not have made the
    /// call, so the position is refused rather than offered no move.
    #[test]
    fn a_call_that_leaves_only_barred_tiles_is_refused() {
        let called = || {
            vec![
                set("pon", "1z", 1),
                set("pon", "2z", 2),
                set("chii", "4m", 3),
            ]
        };
        let mut position = acting();
        position.drawn = None;
        position.just_claimed = Some("4m".into());
        position.players[0] = seat("4m 4m 7m 7m 7m");
        position.players[0].melds = called();
        let error = position.build().unwrap_err();
        assert!(error.contains("Swap-calling"), "{error}");

        // With one tile the rule allows, the call stands, and that tile is
        // the only thing to discard.
        position.players[0] = seat("4m 4m 7m 7m 9p");
        position.players[0].melds = called();
        let (hand, _) = position.build().expect("a tile is left to discard");
        assert_eq!(
            hand.legal_actions(),
            [riichi_core::game::Action::Discard(tile("9p").unwrap())]
        );
    }

    /// South may answer East's 7 bamboo, which completes a hand without a
    /// yaku, before its own first discard. With the first turns unbroken the
    /// win is Blessing of Man (EMA section 4.2.4); North's first draw leaves
    /// 66 tiles, and under that no first turn is left, whatever the table's
    /// flag still says.
    #[test]
    fn a_table_past_the_first_turns_has_no_blessings() {
        let answering = |wall: usize| {
            let mut position = acting();
            position.seat = 1;
            position.phase = "call".into();
            position.wall = wall;
            position.first_turns = true;
            position.drawn = None;
            position.pending = Some("7s".into());
            position.players[0] = seat("");
            position.players[0].discards.push(thrown("7s", 0, false));
            position.players[1] = seat("1m 2m 3m 7m 8m 9m 3s 4s 5s 6s 8s 2z 2z");
            position
        };
        let offers_ron = |position: &Position| {
            let (hand, seat) = position.build().expect("a valid response");
            choices(&hand, seat)
                .iter()
                .any(|choice| choice.kind == "ron")
        };
        assert!(offers_ron(&answering(69)));
        assert!(offers_ron(&answering(FIRST_TURNS_WALL)));
        for wall in [FIRST_TURNS_WALL - 1, 30, 1] {
            assert!(!offers_ron(&answering(wall)), "{wall} tiles left");
        }
        // Nor is there one where the discards are not a first go-around's,
        // the wall still counted as a new table's: the discard on offer typed
        // in alone, thrown by a seat that others play before, or a second one
        // of East's.
        let mut alone = answering(69);
        alone.turn = 3;
        alone.players[3].discards = core::mem::take(&mut alone.players[0].discards);
        assert!(!offers_ron(&alone));
        let mut second = answering(69);
        second.players[0].discards.insert(0, thrown("9m", 0, false));
        second.players[0].discards[1].order = 1;
        assert!(!offers_ron(&second));
    }

    /// The network's own look ahead gives a riichi a han more while the seat
    /// may still declare a double one. Mortal's state holds it so until the
    /// seat has thrown a tile or somebody has called, which a table joined in
    /// mid-hand with its own discards left out never tells it. A double riichi
    /// the seat did declare stays one.
    #[test]
    fn a_table_past_the_first_turns_offers_the_network_no_double_riichi() {
        let told = |position: &Position| {
            let (hand, seat) = position.build().expect("a valid position");
            mortal_log::state_for(&hand, seat, &position.history()).expect("the replay builds")
        };
        let mut position = ready_to_declare(1);
        assert!(told(&position).can_w_riichi(), "the first turn of the hand");
        position.first_turns = false;
        assert!(!told(&position).can_w_riichi(), "joined in mid-hand");
        position.players[3].discards.push(thrown("4z", 0, false));
        assert!(
            !told(&position).can_w_riichi(),
            "another seat's discard entered"
        );
        // The network is shown the difference, in the look ahead's planes.
        position.players[3].discards.clear();
        let joined = trained_planes(&position);
        position.first_turns = true;
        assert!(trained_planes(&position) != joined);
        // East declared on its first turn, the 3 circles, and South throws the
        // 4 circles it waits on at once: with ippatsu three han of 40
        // minipoints, which are two where the riichi is no double one.
        position.first_turns = false;
        position.phase = "call".into();
        position.turn = 1;
        position.drawn = None;
        position.pending = Some("4p".into());
        position.wall = 68;
        position.players[0].hand.remove(6);
        position.players[0].riichi = "double".into();
        position.players[0].discards = vec![Thrown {
            riichi: true,
            ..thrown("3p", 0, false)
        }];
        position.players[1].discards = vec![thrown("4p", 1, false)];
        let state = told(&position);
        assert!(!state.can_w_riichi());
        assert_eq!(state.agari_points(true, &[]).expect("a win").ron, 7700);
    }

    #[test]
    fn a_replacement_draw_needs_a_kan() {
        let mut position = acting();
        position.after_quad = true;
        let error = position.build().unwrap_err();
        assert!(error.contains("replacement draw"), "{error}");
    }

    #[test]
    fn the_live_wall_cannot_exceed_what_a_decision_can_see() {
        let mut position = acting();
        position.wall = 70;
        let error = position.build().unwrap_err();
        assert!(error.contains("69"), "{error}");
        position.wall = 69;
        position
            .build()
            .expect("69 is the most the dealer can see after drawing");
    }

    #[test]
    fn riichi_beside_an_open_set_says_so() {
        let mut position = acting();
        position.players[0] = seat("4p 5p 6p 7s 8s 9s 1z 2z 3z 5z 5z");
        position.players[0].melds.push(set("pon", "1m", 1));
        position.players[0].riichi = "riichi".into();
        position.players[1].discards.push(thrown("1m", 0, true));
        let error = position.build().unwrap_err();
        assert!(error.contains("closed hand"), "{error}");
    }

    /// South answers East's concealed kan. Only thirteen orphans could rob
    /// it, so only that shape declines a win by passing.
    fn passing_is_furiten(kan: &str, east: &str, south: &str) -> bool {
        let mut position = acting();
        position.seat = 1;
        position.phase = "call".into();
        position.drawn = None;
        position.pending = Some(kan.into());
        position.pending_kind = "concealed-kan".into();
        position.players[0] = seat(east);
        position.players[0].melds.push(set("concealed-kan", kan, 0));
        position.players[1] = seat(south);
        let (hand, seat) = position.build().expect("a valid robbery window");
        choices(&hand, seat)
            .into_iter()
            .find(|choice| choice.kind == "pass")
            .expect("passing is always offered")
            .causes_furiten
    }

    /// East answers South's 9m, which East can do nothing with: the decision
    /// a guided or physical table stops at after every discard.
    fn pass_only_response() -> Position {
        let mut position = acting();
        position.turn = 1;
        position.phase = "call".into();
        position.drawn = None;
        position.pending = Some("9m".into());
        position.players[0] = seat("1p 2p 3p 4p 5p 6p 7s 8s 9s 1z 2z 3z 5z");
        position.players[0].discards.push(thrown("6z", 0, false));
        position.players[1].discards.push(thrown("9m", 1, false));
        position
    }

    #[test]
    fn a_discard_nothing_can_claim_is_one_the_trained_adviser_answers() {
        let (hand, seat) = pass_only_response().build().expect("a valid response");
        let listed: Vec<(String, Option<usize>)> = choices(&hand, seat)
            .into_iter()
            .map(|choice| (choice.kind, choice.index))
            .collect();
        assert_eq!(listed, vec![("pass".to_string(), Some(encoding::PASS))]);
        // Mortal's mask opens its pass, and its pass is ours, both ways.
        let theirs = crate::mortal_mask_of(&hand, seat, false);
        let open: Vec<usize> = (0..theirs.len()).filter(|&at| theirs[at]).collect();
        assert_eq!(open, vec![crate::MORTAL_PASS]);
        assert_eq!(
            crate::action_from_mortal(&hand, seat, crate::MORTAL_PASS, false),
            encoding::PASS as i32
        );
        assert_eq!(
            crate::mortal_action_for(encoding::PASS),
            crate::MORTAL_PASS as i32
        );
        // And the network can be asked: the replay builds its planes.
        let state = mortal_log::state_for(&hand, seat, &History::of_kyoku(hand.kyoku))
            .expect("the replay builds");
        let (planes, _) = state.encode_obs(crate::MORTAL_VERSION, false);
        assert_eq!(
            planes.nrows(),
            riichi::consts::obs_shape(crate::MORTAL_VERSION).0
        );
    }

    #[test]
    fn a_hidden_hand_is_counted_by_its_sets_not_as_empty() {
        // East answers South's discard; nobody else's hand was typed in, and
        // West has called a pon.
        let mut position = pass_only_response();
        position.players[2].melds.push(set("pon", "7z", 1));
        let (hand, seat) = position.build().expect("a valid response");
        assert_eq!(concealed_counts(&hand, seat), vec![13, 10, 13]);
        // East to act with a typed-in hand of fourteen. Asked from South,
        // East is the previous seat; hidden, it still holds its draw.
        let (mut hand, _) = acting().build().expect("a valid turn");
        assert_eq!(concealed_counts(&hand, Wind::South), vec![13, 13, 14]);
        hand.players[0].hand = TileSet::new();
        assert_eq!(concealed_counts(&hand, Wind::South), vec![13, 13, 14]);
        // The live game knows every hand and counts what is there.
        let game = riichi_core::table::Table::new().deal(&mut Rng::from_seed(3));
        let held: Vec<u32> = (1..4)
            .map(|offset| game.players[offset].hand.len() as u32)
            .collect();
        assert_eq!(concealed_counts(&game, Wind::East), held);
    }

    /// The trained mask, the translation of its moves and the listed choices,
    /// checked against each other for one seat at one decision.
    fn trained_and_listed_agree(hand: &Hand, seat: Wind) {
        let listed = choices(hand, seat);
        let open = crate::mortal_mask_of(hand, seat, false);
        // Our rules have no red fives, so Mortal's are never offered.
        assert!(
            !open[34..37].iter().any(|flag| *flag),
            "a red five is open for {seat:?}"
        );
        for (action, allowed) in open.iter().enumerate() {
            let ours = crate::action_from_mortal(hand, seat, action, false);
            assert_eq!(*allowed, ours >= 0, "Mortal's move {action} at {seat:?}");
            if *allowed {
                assert!(
                    listed
                        .iter()
                        .any(|choice| choice.index == Some(ours as usize)),
                    "Mortal's move {action} means {ours}, which is not listed for {seat:?}"
                );
            }
        }
        for choice in &listed {
            if let Some(index) = choice.index {
                let theirs = crate::mortal_action_for(index);
                assert!(
                    theirs >= 0 && open[theirs as usize],
                    "{} has no open trained move for {seat:?}",
                    choice.kind
                );
            }
        }
    }

    #[test]
    fn the_trained_mask_and_the_listed_choices_agree_at_every_decision() {
        let (mut decisions, mut passes_only) = (0, 0);
        for seed in 1..9u64 {
            let table = riichi_core::table::Table::new();
            let mut rng = Rng::from_seed(seed);
            let mut hand = table.deal(&mut rng);
            let mut bot = Bot::with_style(seed, Style::club());
            for _ in 0..1000 {
                match hand.phase {
                    Phase::Over => break,
                    Phase::Draw => {
                        let _ = hand.draw();
                        continue;
                    }
                    Phase::Act | Phase::CallWindow => {}
                }
                // Every seat a table would ask: the one to act, or all three
                // others once a tile is offered, claim or no claim.
                for seat in Wind::ALL {
                    if (hand.phase == Phase::Act) != (seat == hand.turn) {
                        continue;
                    }
                    trained_and_listed_agree(&hand, seat);
                    decisions += 1;
                    passes_only +=
                        usize::from(choices(&hand, seat).len() == 1 && seat != hand.turn);
                }
                if hand.phase == Phase::Act {
                    let action = bot.act(&hand);
                    hand.act(action).expect("the bot plays legal moves");
                } else {
                    let answers: Vec<_> = hand
                        .legal_calls()
                        .into_iter()
                        .map(|(who, calls)| (who, bot.call(&hand, who, &calls)))
                        .collect();
                    hand.resolve_calls(&answers).expect("the bot calls legally");
                }
            }
        }
        assert!(decisions > 400, "only {decisions} decisions were checked");
        assert!(
            passes_only > 150,
            "only {passes_only} had nothing but a pass"
        );
    }

    #[test]
    fn passing_a_concealed_kan_is_furiten_only_for_thirteen_orphans() {
        assert!(
            passing_is_furiten(
                "1m",
                "2m 3m 4m 4p 5p 6p 7s 8s 9s 1z",
                "9m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z"
            ),
            "thirteen orphans waiting on the one of characters could have robbed it"
        );
        assert!(
            !passing_is_furiten(
                "5m",
                "1m 2m 3m 4p 5p 6p 7s 8s 9s 1z",
                "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 1s 3m 4m"
            ),
            "an ordinary shape waiting on the five could not, so it declined nothing"
        );
    }

    /// East to act on the first turn of the `kyoku`th hand, typed in as a
    /// guided or physical table gives it, ready to declare riichi with
    /// fourteen tiles of fourteen kinds: the 5 bamboo just drawn makes
    /// 3-4-5 bamboo, and either the 3 or the 4 circles goes.
    fn ready_to_declare(kyoku: u8) -> Position {
        let mut position = acting();
        position.kyoku = kyoku;
        position.wall = 69;
        position.indicators = vec!["7z".into()];
        position.first_turns = true;
        position.players[0] = seat("1m 2m 3m 6m 7m 8m 3p 4p 6p 7p 8p 3s 4s 5s");
        position.drawn = Some("5s".into());
        position
    }

    /// A riichi's second question is asked of the seat once it has declared.
    /// Mortal numbers the players from the game's first dealer, so from the
    /// second hand on a seat's player number is not its seat's. Told as the
    /// seat's player number, the declaration is the seat's own at every hand
    /// number, and changes exactly the planes it changes in the first hand,
    /// where the two numbers agree. Told as the seat's index it was another
    /// player's riichi, which left the seat reading a tile too many, and with
    /// fourteen kinds held the encoder panicked.
    #[test]
    fn a_riichis_second_question_is_the_seats_own_declaration_at_every_hand_number() {
        let changed = |kyoku: u8| -> Vec<usize> {
            let position = ready_to_declare(kyoku);
            let (hand, seat) = position.build().expect("a valid position");
            assert!(
                crate::may_reach_from(&hand, seat),
                "riichi is offered in hand {kyoku}"
            );
            let history = position.history();
            let before =
                replayed_planes(&hand, seat, &history, false, false).expect("the replay builds");
            let after =
                replayed_planes(&hand, seat, &history, true, false).expect("the riichi is told");
            (0..before.len() / 34)
                .filter(|plane| before[plane * 34..][..34] != after[plane * 34..][..34])
                .collect()
        };
        let first = changed(1);
        assert!(
            !first.is_empty(),
            "a declaration changes what the seat reads"
        );
        for kyoku in 2..=4 {
            assert_eq!(changed(kyoku), first, "hand {kyoku}");
        }
    }

    /// A quad a seat added to its triplet was declared on one of its turns
    /// after the pon was called, so a position that records the quad's turn
    /// as one before the call describes a hand nobody played, and is refused
    /// rather than replayed.
    #[test]
    fn an_added_kan_is_refused_a_turn_before_its_pon_was_called() {
        // South pons East's 9m at order 4, discarding the 1m straight from
        // its hand, then draws and throws the 9s at order 9, and the 2s at
        // order 13. It has since added the fourth 9m and holds the
        // replacement: fifteen draws in all, the replacement among them.
        let mut position = acting();
        position.seat = 1;
        position.turn = 1;
        position.after_quad = true;
        position.wall = 55;
        position.indicators = vec!["3s".into(), "6m".into()];
        position.players[0] = seat("");
        position.players[0].discards = vec![
            thrown("1z", 0, false),
            thrown("9m", 4, true),
            thrown("3z", 8, false),
            thrown("4z", 12, false),
        ];
        position.players[1] = seat("2m 3m 4m 4s 5s 6s 5z 5z 6z 6z 7z");
        position.drawn = Some("7z".into());
        position.players[1].melds = vec![set("extended-kan", "9m", 3)];
        position.players[1].discards = vec![
            thrown("1s", 1, false),
            thrown("1m", 5, false),
            thrown("9s", 9, false),
            thrown("2s", 13, false),
        ];
        position.players[2].discards = vec![
            thrown("6z", 2, false),
            thrown("2p", 6, false),
            thrown("8p", 10, false),
        ];
        position.players[3].discards = vec![
            thrown("8m", 3, false),
            thrown("3p", 7, false),
            thrown("1p", 11, false),
        ];
        for (order, stands) in [(9, true), (13, true), (14, true), (1, false)] {
            position.players[1].melds[0].order = Some(order);
            let built = position.build();
            assert_eq!(built.is_ok(), stands, "the quad on order {order}");
            if !stands {
                assert_eq!(
                    built.err().as_deref(),
                    Some("South's added kan of 9 characters records a turn before its pon was called")
                );
            }
        }
    }
}
