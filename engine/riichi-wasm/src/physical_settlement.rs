//! Settlement adapter for a real table. All scoring and transfers go through
//! Hand::act / Hand::resolve_calls / Hand::draw (only on an empty wall).
//! Unknown hands and wall tiles are never filled in or simulated.
use super::*;
use crate::{standing_rows, yaku_view, StandingView};
use riichi_core::game::{Action, Error, Outcome};
use riichi_core::score::{FuReason, Score, ScoreError, WinBy};
use riichi_core::table::Table;

#[derive(Deserialize)]
struct Ending {
    position: Position,
    kind: String,
    #[serde(rename = "nextSeat")]
    next_seat: usize,
    #[serde(rename = "needsDraw")]
    needs_draw: bool,
    winners: Vec<usize>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Input {
    winners: Vec<usize>,
    // Standing concealed tiles, EXCLUDING the winning tile. Known hands
    // cannot be replaced; the guide already has their authoritative tiles.
    hands: [Vec<String>; 4],
    winning_tile: Option<String>,
    ura: Vec<String>,
    tenpai: [bool; 4],
    confirmed_no_furiten: bool,
}

#[derive(Serialize, Debug)]
struct YakuLine {
    id: String,
    tile: Option<String>,
    name: &'static str,
    han: u8,
    yakuman: bool,
}

#[derive(Serialize, Debug)]
struct WinResult {
    seat: usize,
    winning_tile: String,
    hand: Vec<String>,
    yaku: Vec<YakuLine>,
    scoring: Option<yaku_view::ScoringView>,
    han: u8,
    fu: u32,
    fu_detail: Vec<(String, u32)>,
    limit: Option<&'static str>,
    dora: u8,
    ura_dora: u8,
    indicators: Vec<String>,
    ura_indicators: Vec<String>,
    hand_payment: u32,
}

#[derive(Serialize, Debug)]
struct Settlement {
    kind: String,
    before: [i32; 4],
    after: [i32; 4],
    deltas: [i32; 4],
    sticks_before: u32,
    sticks_after: u32,
    repeat: bool,
    next_counters: u32,
    winners: Vec<WinResult>,
    tenpai: Vec<usize>,
    refunded_riichi: Option<usize>,
}

/// Computes an immutable settlement using the same rules as the browser game.
/// The caller persists and applies this result once, not on every render.
#[wasm_bindgen]
pub fn settle_physical(ending: JsValue, input: JsValue) -> Result<JsValue, JsValue> {
    let ending: Ending = serde_wasm_bindgen::from_value(ending).map_err(js_error)?;
    let input: Input = serde_wasm_bindgen::from_value(input).map_err(js_error)?;
    let result = settle(ending, input).map_err(js_error)?;
    result
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(js_error)
}

/// Where everybody finished a game played at a real table, as `Game::standings`
/// places a game played here: the points as the last hand left them and `you`,
/// both by the seats of that hand, and the riichi bets still on the table,
/// which go to the leader (EMA 2025 sections 3.7 and 3.7.1).
#[wasm_bindgen]
pub fn physical_standings(
    scores: Vec<i32>,
    riichi_sticks: u32,
    you: usize,
) -> Result<JsValue, JsValue> {
    serde_wasm_bindgen::to_value(&placed(&scores, riichi_sticks, you).map_err(js_error)?)
        .map_err(js_error)
}

fn placed(scores: &[i32], riichi_sticks: u32, you: usize) -> Result<Vec<StandingView>, String> {
    let table = Table {
        scores: scores
            .try_into()
            .map_err(|_| "Enter the points of four seats")?,
        riichi_sticks,
        ..Table::new()
    };
    Ok(standing_rows(&table, [0, 1, 2, 3], you))
}

fn settle(ending: Ending, input: Input) -> Result<Settlement, String> {
    let mut p = ending.position;
    wind(p.seat)?;
    wind(p.turn)?;
    wind(ending.next_seat)?;
    let draw = ending.kind == "draw";
    let tsumo = ending.kind == "tsumo";
    if !draw && !tsumo && ending.kind != "ron" {
        return Err("This hand end requires a manual table settlement".into());
    }
    let winners = &input.winners;
    if winners.iter().any(|seat| *seat >= 4)
        || winners
            .iter()
            .enumerate()
            .any(|(i, s)| winners[..i].contains(s))
        || ending.winners.iter().any(|s| !winners.contains(s))
        || (draw && !winners.is_empty())
        || (tsumo && winners.len() != 1)
        || (!draw && !tsumo && (winners.is_empty() || winners.len() > 3))
    {
        return Err("Choose each winning seat once, including the recorded winner".into());
    }
    let before = std::array::from_fn(|i| p.players[i].score);
    let sticks_before = p.riichi_sticks;
    let riichi_before = p.players.each_ref().map(|player| player.riichi != "none");
    if riichi_before.iter().filter(|r| **r).count() as u32 > sticks_before {
        return Err("The riichi pot is smaller than the recorded declarations".into());
    }

    let unknown_ron = !draw && !tsumo && winners.iter().any(|i| p.players[*i].hand.is_empty());
    for (i, tiles) in input.hands.iter().enumerate() {
        let needed = if draw {
            input.tenpai[i]
        } else {
            winners.contains(&i)
        };
        if !tiles.is_empty() {
            if !needed || !p.players[i].hand.is_empty() {
                return Err("Only reveal a previously unknown winning or tenpai hand".into());
            }
            if tiles.len() > 13 {
                return Err(
                    "Enter the standing hand without the winning tile or called sets".into(),
                );
            }
            p.players[i].hand = tiles.clone();
        }
        if needed && p.players[i].hand.is_empty() {
            return Err(format!("Reveal {}'s concealed tiles", seat_name(i)));
        }
    }

    if unknown_ron && !input.confirmed_no_furiten {
        return Err("Confirm that every ron winner is free of temporary and riichi furiten".into());
    }

    if tsumo {
        let winner = winners[0];
        if p.phase == "draw" {
            if winner != ending.next_seat || winner != p.turn || !ending.needs_draw || p.wall == 0 {
                return Err("Tsumo must be the current player's actual draw".into());
            }
            let winning = input
                .winning_tile
                .as_deref()
                .ok_or("Enter the winning drawn tile")?;
            tile(winning)?;
            p.players[winner].hand.push(winning.to_string());
            p.wall -= 1; // The previously unobserved live/replacement draw, once.
            p.drawn = Some(winning.to_string());
            p.phase = "act".into();
        } else if p.phase != "act" || p.turn != winner || p.drawn.is_none() {
            return Err("Tsumo needs the actual drawn tile, before discarding".into());
        } else if input
            .winning_tile
            .as_ref()
            .is_some_and(|t| Some(t) != p.drawn.as_ref())
        {
            return Err("The winning tile must be the recorded draw".into());
        }
        p.seat = winner;
    } else {
        if p.phase != "call" || p.pending.is_none() {
            return Err("Finish the actual discard or kan response before settling".into());
        }
        if input
            .winning_tile
            .as_ref()
            .is_some_and(|t| Some(t) != p.pending.as_ref())
        {
            return Err("The winning tile must be the pending discard or kan".into());
        }
        if draw {
            if p.wall != 0 || p.pending_kind != "discard" {
                return Err(
                    "An exhaustive draw needs an empty live wall and the final discard".into(),
                );
            }
            p.seat = (p.turn + 1) % 4;
        } else {
            if winners.contains(&p.turn) {
                return Err("The discarder cannot win their own discard".into());
            }
            p.seat = winners[0];
        }
    }

    let (mut hand, _) = p.build_selected(false)?;
    hand.bets_this_hand = riichi_before.map(u32::from);

    let reveal_ura = !draw && winners.iter().any(|i| riichi_before[*i]);
    if input.ura.len() != if reveal_ura { p.indicators.len() } else { 0 } {
        return Err(if reveal_ura {
            "Enter every revealed ura indicator, one for each dora indicator"
        } else {
            "Ura indicators are only revealed for a riichi winner"
        }
        .into());
    }
    if reveal_ura {
        let ura = input
            .ura
            .iter()
            .map(|t| tile(t))
            .collect::<Result<Vec<_>, _>>()?;
        // Include revealed ura in the physical copy budget. For multi-ron,
        // the pending tile is counted ONCE at its source, not per winner.
        let mut visible = TileSet::new();
        for player in &hand.players {
            for t in player.hand.tiles() {
                count_visible(&mut visible, t)?;
            }
            for meld in &player.melds {
                for t in meld.tiles() {
                    count_visible(&mut visible, t)?;
                }
            }
            for discard in player.discards.iter().filter(|d| !d.claimed) {
                count_visible(&mut visible, discard.tile)?;
            }
        }
        for t in hand
            .wall
            .dora_indicators()
            .into_iter()
            .chain(ura.iter().copied())
        {
            count_visible(&mut visible, t)?;
        }
        hand.wall = hand
            .wall
            .with_revealed_ura(&ura)
            .ok_or("Invalid ura indicators")?;
    }

    if draw {
        for (i, player) in hand.players.iter_mut().enumerate() {
            if player.has_riichi() && !input.tenpai[i] {
                return Err("A riichi player must reveal a valid tenpai hand".into());
            }
            if input.tenpai[i] && !player.is_tenpai() {
                return Err(format!("{}'s revealed hand is not tenpai", seat_name(i)));
            }
            // EMA permits a non-riichi player to declare noten. Clearing
            // only this private copy lets the core settle that declaration.
            if !input.tenpai[i] {
                player.hand = TileSet::new();
            }
        }
        hand.phase = Phase::Draw;
        if hand.draw() != Err(Error::Over) {
            return Err("The live wall must be empty; no unknown tile may be drawn".into());
        }
    } else if tsumo {
        if let Some(drawn) = hand.drawn {
            let who = seat_name(p.turn);
            let wrong = match hand.would_win(wind(p.turn)?, drawn, WinBy::SelfDraw) {
                Err(ScoreError::NoYaku) => format!("{who}'s hand has no yaku"),
                Err(_) => format!(
                    "{who}'s hand is not complete with the {}",
                    crate::tile_words(drawn)
                ),
                Ok(_) => String::new(),
            };
            if !wrong.is_empty() {
                return Err(format!("This is not a legal tsumo: {wrong}"));
            }
        }
        hand.act(Action::Tsumo)
            .map_err(|_| "This is not a legal tsumo: check the winning hand and yaku")?;
    } else {
        // Each winner alone first, so that the refusal can say whose hand it
        // is and what is wrong with it, and on which tile the win was taken.
        if let Some((from, won)) = hand.pending_discard {
            let tile = format!("the {} from {}", crate::tile_words(won), seat_title(from));
            for winner in winners {
                let (seat, who) = (wind(*winner)?, seat_name(*winner));
                let wrong = match hand.would_win(seat, won, WinBy::Discard) {
                    Err(ScoreError::NoYaku) => format!("{who}'s hand has no yaku with {tile}"),
                    Err(_) => format!("{who}'s hand is not complete with {tile}"),
                    Ok(_) if !hand.could_rob_with(seat, won) => {
                        "a concealed kan can only be robbed by thirteen orphans".into()
                    }
                    Ok(_) if hand.players[seat.index()].is_furiten() => {
                        format!("{who} is furiten")
                    }
                    Ok(_) => continue,
                };
                return Err(format!("This is not a legal ron: {wrong}"));
            }
        }
        let calls = winners
            .iter()
            .map(|i| Ok((wind(*i)?, Call::Ron)))
            .collect::<Result<Vec<_>, String>>()?;
        hand.resolve_calls(&calls)
            .map_err(|_| "This is not a legal ron: check the hand, yaku and furiten")?;
    }

    let (results, tenpai, repeat) = match &hand.outcome {
        Some(Outcome::Win { winners, discarder }) => (
            winners
                .iter()
                .map(|(seat, score)| win_result(&hand, *seat, score, discarder.is_some()))
                .collect(),
            Vec::new(),
            winners.iter().any(|(seat, _)| *seat == Wind::East),
        ),
        Some(Outcome::ExhaustiveDraw { tenpai }) => (
            Vec::new(),
            tenpai.iter().map(|s| s.index()).collect(),
            tenpai.contains(&Wind::East),
        ),
        None => return Err("The physical hand did not finish".into()),
    };
    let after = hand.scores();
    if after.iter().map(|s| i64::from(*s)).sum::<i64>() + i64::from(hand.riichi_sticks) * 1000
        != before.iter().map(|s| i64::from(*s)).sum::<i64>() + i64::from(sticks_before) * 1000
    {
        return Err("Settlement does not conserve points and the riichi pot".into());
    }
    Ok(Settlement {
        kind: ending.kind,
        before,
        after,
        deltas: std::array::from_fn(|i| after[i] - before[i]),
        sticks_before,
        sticks_after: hand.riichi_sticks,
        repeat,
        next_counters: if draw || repeat { p.counters + 1 } else { 0 },
        winners: results,
        tenpai,
        refunded_riichi: (0..4).find(|i| riichi_before[*i] && !hand.players[*i].has_riichi()),
    })
}

fn seat_name(index: usize) -> &'static str {
    ["East", "South", "West", "North"][index]
}

fn win_result(hand: &Hand, seat: Wind, score: &Score, ron: bool) -> WinResult {
    let player = &hand.players[seat.index()];
    let mut concealed: Vec<_> = player.hand.tiles().collect();
    if ron {
        concealed.push(score.winning_tile);
    }
    let mut all_tiles = concealed.clone();
    for meld in &player.melds {
        all_tiles.extend(meld.tiles());
    }
    let indicators = hand.wall.dora_indicators();
    let dora = if score.dora == 0 {
        0
    } else {
        indicators
            .iter()
            .map(|indicator| all_tiles.iter().filter(|t| **t == indicator.dora()).count() as u8)
            .sum()
    };
    // Match the ordinary result schema: show the winning tile once, apart
    // from the standing hand. Scoring/dora above still use all the tiles.
    let mut standing = player.hand;
    if !ron {
        standing.remove(score.winning_tile);
    }
    let standing: Vec<_> = standing.tiles().collect();
    WinResult {
        seat: seat.index(),
        winning_tile: score.winning_tile.to_string(),
        hand: standing.iter().map(ToString::to_string).collect(),
        scoring: yaku_view::scoring_view(score, &standing, &player.melds, ron),
        yaku: score
            .yaku
            .iter()
            .map(|(y, han)| YakuLine {
                id: yaku_view::identity(*y),
                tile: yaku_view::value_tile(*y, seat, hand.round),
                name: y.name(),
                han: *han,
                yakuman: y.is_yakuman(),
            })
            .collect(),
        han: score.han,
        fu: score.fu,
        fu_detail: score
            .fu_detail
            .iter()
            .map(|(reason, fu)| {
                (
                    match reason {
                        FuReason::Base => "Base".into(),
                        FuReason::ConcealedRon => "Concealed ron".into(),
                        FuReason::SelfDraw => "Self-draw".into(),
                        FuReason::Set(t) => format!("Set of {t}"),
                        FuReason::ValuePair => "Value pair".into(),
                        FuReason::Wait => "Wait".into(),
                        FuReason::OpenPinfu => "Open pinfu".into(),
                    },
                    *fu,
                )
            })
            .collect(),
        limit: score.limit.map(|limit| limit.name()),
        dora,
        ura_dora: score.dora.saturating_sub(dora),
        indicators: indicators.iter().map(ToString::to_string).collect(),
        ura_indicators: if player.has_riichi() {
            hand.wall
                .ura_indicators()
                .iter()
                .map(ToString::to_string)
                .collect()
        } else {
            Vec::new()
        },
        hand_payment: score.payments.total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// North wins Big Three Dragons by self-draw at a physical table, with
    /// two counters on the table, holding `melds` in the order they were
    /// declared: green claimed from South's pond across the table, red from
    /// West's on the left, and a concealed quad of white, whose kan turned
    /// a second indicator; as the guided game enters them.
    fn big_three_dragons(melds: serde_json::Value) -> Settlement {
        let empty = json!({"hand": [], "melds": [], "discards": [], "score": 30000,
            "riichi": "none", "ippatsu": false, "furiten": false});
        let mut players = vec![empty.clone(), empty.clone(), empty.clone(), empty];
        players[3]["hand"] = json!(["1m", "2m", "3m", "2p", "2p"]);
        players[3]["melds"] = melds;
        let claimed = |tile: &str, order: u32| json!([{"tile": tile, "order": order, "drawn": false, "riichi": false, "claimed": true}]);
        players[1]["discards"] = claimed("6z", 1);
        players[2]["discards"] = claimed("7z", 2);
        let ending: Ending = serde_json::from_value(json!({
            "position": {"seat": 3, "turn": 3, "phase": "act", "round": 0, "kyoku": 1,
                "counters": 2, "riichi_sticks": 0, "wall": 50, "indicators": ["8m", "9m"],
                "players": players, "drawn": "2p", "pending": null, "pending_kind": "discard",
                "just_claimed": null, "after_quad": false, "first_turns": false},
            "kind": "tsumo", "nextSeat": 3, "needsDraw": false, "winners": [3]
        }))
        .unwrap();
        let input = Input {
            winners: vec![3],
            ..Input::default()
        };
        settle(ending, input).unwrap()
    }

    /// EMA 2025 sections 3.7 and 3.7.1 at a real table: the two leaders share
    /// the bets left on it and the first two bonuses, and each row is named by
    /// its seat in the last hand.
    #[test]
    fn a_real_tables_players_are_placed_by_seat_with_the_bets_left_to_the_leaders() {
        let rows = placed(&[20_000, 35_000, 28_000, 35_000], 2, 3).unwrap();
        let shown: Vec<_> = rows
            .iter()
            .map(|row| {
                (
                    row.seat.as_str(),
                    row.place,
                    row.tied,
                    row.score,
                    row.uma,
                    row.total,
                    row.you,
                )
            })
            .collect();
        assert_eq!(
            shown,
            [
                ("south", 1, true, 35_000, 11_000, 16_000, false),
                ("north", 1, true, 35_000, 11_000, 16_000, true),
                ("west", 3, false, 28_000, -5_000, -7_000, false),
                ("east", 4, false, 20_000, -15_000, -25_000, false),
            ]
        );
        assert!(placed(&[30_000; 3], 0, 0).is_err());
    }

    /// EMA 2025 section 3.3.7 with section 3.3.4, as the engine reads them:
    /// a concealed quad is one of the called sets, so West, whose red
    /// completed the three, pays North's whole yakuman; when the concealed
    /// quad is itself the last set nobody fed it, and the hand is paid as
    /// any other self-draw.
    #[test]
    fn a_concealed_dragon_quad_counts_among_the_called_sets() {
        let fed = big_three_dragons(json!([
            {"kind": "concealed-kan", "tile": "5z", "from": 0},
            {"kind": "pon", "tile": "6z", "from": 2},
            {"kind": "pon", "tile": "7z", "from": 3}
        ]));
        assert_eq!(fed.deltas, [0, 0, -32600, 32600]);
        let own = big_three_dragons(json!([
            {"kind": "pon", "tile": "6z", "from": 2},
            {"kind": "pon", "tile": "7z", "from": 3},
            {"kind": "concealed-kan", "tile": "5z", "from": 0}
        ]));
        assert_eq!(own.deltas, [-16200, -8200, -8200, 32600]);
    }
}
