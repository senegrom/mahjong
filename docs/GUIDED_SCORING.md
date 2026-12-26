# Guided physical hand settlement

Guided physical games score wins and exhaustive draws using the existing Rust
rules engine. The adapter calls the same win and draw resolvers as normal play;
it does not simulate unknown hands or draw placeholder wall tiles.

## At the table

Record your ron/tsumo choice, or choose the actual winner under **Someone won /
hand ended**. A ron must refer to the pending discard or robbable kan. A tsumo
must refer to the current player's draw. Exhaustive draws retain the last
actual discard and happen only after its response window closes.

The result form uses your recorded hand. For an unknown winning opponent,
enter their revealed **standing concealed tiles**, excluding the winning tile
and called sets. An unknown opponent's tsumo additionally requires their
actual winning draw. All simultaneous ron winners must be selected. Confirm
that opponents have not incurred temporary or riichi furiten by passing a win;
that history cannot be recovered from previously hidden hands. The engine
still checks the winning shape, yaku and furiten from the recorded discards.

For any riichi winner, enter every actual ura indicator, one per dora indicator,
even when the bonus is zero. Indicators and all revealed hands share the physical
four-copy budget. The common ron tile is counted once, not once per winner.
Dora and ura are displayed separately; neither can supply the required yaku.
The result retains actual indicators even when hints are off.

For an exhaustive draw, select each tenpai declaration and reveal any unknown
hand being declared tenpai. Riichi players must show a valid waiting hand.
Non-riichi players may declare noten. The Rust engine applies the noten split.

**Calculate hand settlement** previews the yaku, han, minipoints, limit and
four-seat ledger without changing any balance. **Apply settlement** recomputes
and applies it once. The result determines dealer continuation, next honba and
remaining riichi bets. You cannot advance an unpaid scored hand or override
its dealer continuation.

Once the deal passes on from South 4, or **End the game here** is pressed
beside an earlier **Next hand**, the next step is the final standings. The
engine works them out as it does for a game played here (`physical_standings`,
by `Table::final_scores`): the bonus of each place, shared on a tie, and the
bets left on the table to the winner (EMA 3.7 and 3.7.1). They are not saved:
the game keeps its last hand's points and bets, and shows them again from
those.

## Accounting and persistence

**Change** includes win/draw transfers, honba, awarded riichi bets, and any
refund for ron on a riichi declaration discard. Where a riichi was declared in
the hand, **Whole hand** beside it also includes the bets paid then, so that an
own riichi bet does not appear as an extra 1,000-point profit. **Points** are
what each has after it.

Multi-ron and responsibility payments use the existing EMA resolver. Each
winning riichi player's own bet is returned, then the closest winner collects
the remaining pool. The pool is awarded once. A draw leaves the pot on the table.

A saved result contains the pre-settlement position, the entered physical facts
and the calculated ledger. Reload verifies it with Rust without paying again.
Undo restores the pre-settlement balances and pot; another undo restores the
winning decision. Direct score edits cannot silently alter a pending or applied
scored result. Use Undo to correct the recorded table first.

A settlement that the scorer does not bear out, as after an update that names a
yaku or pays a hand otherwise, never costs the game. The result on the screen
goes back to its form, with the points from before, to be calculated again; one
among the Undo snapshots takes itself and those before it out of Undo's reach.

What is typed into the result form before the settlement is applied (the
winners and tenpai declarations ticked, each revealed hand, the winning draw,
the ura indicators and the furiten confirmation) is saved with the game as it
is typed, as the hand's `draft`. A reload at the result, a look at another
mode, a tab the phone let go or **Reload saved game** after another window
typed on brings the form back as it was saved; before, each emptied it or kept
an older one. The draft is only what was typed: the engine checks it when the
settlement is calculated. Applying the settlement keeps the input it was made
from and drops the draft, Undo brings the form back, and beside the adviser the
draft is the only thing of a scored hand that may change without Undo. A draft
that does not fit, malformed or with no scored and unsettled result to belong
to (what an older build leaves when it settles the hand or moves on without
deleting it), is dropped as the save is read, in the current state and in each
Undo snapshot: it costs the form, never the game.

Older finished saves remain explicitly manual and are never retrospectively
paid. **Other hand end** remains an explicitly labelled manual path for referee
adjudications, penalties and results outside normal win/exhaustive settlement.
It does not pretend to compute yaku or transfers. It asks for each seat's
points, the riichi bets remaining and the **Honba next hand**, filled with
the count on the table, which a chombo leaves as it was and a draw raises by
one: the next hand has what was entered, whether the dealer moves or repeats.

## Regression checks

Run `npm run verify` in `web/`, or `./check.sh --web` from the repository root
to add the engine's formatting, lints and tests.

`guided-settlement-state.test.js` isolates the bookkeeping boundary with a mock
scorer. `guided-settlement.test.js` uses real WASM for ron, dealer/nondealer
tsumo, minipoint exceptions, dora/ura, no-yaku and furiten rejection, declaration-bet
refunds, multi-ron, first-turn yaku, chankan, rinshan, responsibility payments,
and every exhaustive-draw split. The production guided browser checks cover
preview/apply, reload, undo, next hand and narrow-screen ura display with hints
off. Chromium checks are not physical-iPhone or Safari certification.
