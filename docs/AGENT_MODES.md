# Agent modes

Use the mode bar or **Game settings → Game mode** on the smallest screens.
Normal Play, Watch, Physical, and Guided modes keep their own lifecycles;
opening a direct Watch/Physical/Guided link does not overwrite a regular match.

## Advisers and weights

Beginner and Club are built-in agents. Trained plays one of the networks the
model manifest lists, picked by version under **Game settings → Trained
network**: 0.1.3000, the default, or 0.1.2610, 0.1.1410, 0.1.810 or 0.1.410,
which the site played before it. 3000 is generation 3000 of fusion-place-ruled,
which went on from 2610 with the same reward at half its learning rates, the
last hand's two kept rules (below) played in its self-play games; 2610 and 1410
are generations 2610 and 1410 of the placement fork that pays the hand's points
at alpha 0.05 (fusion-place-a005), trained on the placement reward from
fusion-long's generation 1010; 810 and 410 are fusion-long's own, trained on
the hybrid reward (see the value, below). 0.1.1110, the default from 19 to 21
October, is no longer listed, and a pick of it plays the default. The section's
title names the network the page plays, and so does every place that names
Trained as an opponent, adviser or watched agent: the opponents menu and custom
table, each opponent's badge, the watch lineup, the guided and physical
advisers and the decision weights say **Trained 0.1.3000**, or the version
picked, and the review adviser and the offline panel **Trained AI 0.1.3000**,
the panel adding **· GPU** once a review's batches run on the graphics card
(see [WebGPU on desktops](ONNX_RUNTIME.md#webgpu-on-desktops)). Saved game logs
say Trained alone, since a restored match may have been played by another
network.

Picking another version asks first, then reloads the page with the other
network, in the mode it was in: a match, a guided game and a physical
table come back as they were, though the physical table's undo history
starts afresh, and a watched game ends. One network plays
in a page, so its opponents, advisers and offline status never mix two.
A player who has never picked plays the default, and the next network
published becomes theirs too. Picking the default's version is no pick: it
clears an earlier one, so that player also moves on with the default. Any
other version is kept until it is changed or another network becomes the
default, and a version the site no longer
lists plays the default. The pick is the settings record's `trainedNetwork`,
written only when a player picks a version other than the default. When
generation 1110 became the default, every pick saved until then was dropped
once, at the owner's word, so that every player met 1110 on their next visit
whatever they had picked (settings record version 3). The releases that
made 1410, 2610 and 3000 the default followed that example (versions 4, 5
and 6).
Everything else in the record was kept, and so was a saved match, which goes
on against the new default.

On a phone, a Trained seat's badge says Trained alone: with the version it
took a narrow seat's last header line to itself (the dealer's header ran to
three lines at 320 px). The page's header shows the version, and a screen
reader still hears it.

Trained is offered once the network it plays is available, including after
reconnect or download without reloading. A saved choice is not silently
replaced with Club.

Trained is the default wherever nothing has been chosen: the opponents of a
first match, every Agent watch seat, the hand-review adviser and a new guided
game's adviser. Physical agent play switches to Trained as soon as the network
is available, unless another agent was already picked; the pick is kept with
the table, over a reload and a look at another mode. When generation 810
became the network, every saved choice of opponents and review adviser went
back to Trained once, Club and Beginner included (settings record version 2):
the record is written in full on a first visit, so a Club saved by an earlier
version could not be told from a Club that was chosen. Hints, keys and tile
faces were kept. Choices saved since then are kept as they are, and only a
setting the record does not hold takes the default. Where the network cannot be had (offline before its first download,
too little memory, a failed download, a browser whose WebAssembly has no SIMD instructions, as on an iPhone before iOS
16.4, which is told **This browser cannot run Trained AI.** before anything of it is downloaded), every mode keeps a way on with Club:
the recovery choices in Play, **Review with Club**, **Use Club as adviser** in
a guided game and **Watch with Club instead**. The hand review shows Club's
review, and says why, while the network cannot be reached at all. The
whole-game review has no Club stand-in, since it ranks moves by the network's
weights, which Club does not have: it says it is waiting for the network and
starts once it can be reached ([UI](UI.md#whole-game-review)).

Trained weights are normalized preferences over legal network actions, not
win probabilities. Built-in agents mark the selected move instead of displaying
invented percentages. Additional legal kans that the network cannot name stay
available but unscored. Advice for physical play uses the table data entered by
the player; enter visible history accurately, and leave unknown hands empty.

Trained AI averages over the suits, as the ruler's averaging player does
([Ruler](RULER.md#averaging-over-the-suits)): characters and circles are
interchangeable under our rules, so a question whose answer puts under 0.9 on
its best move is asked again of the game with the two renamed, and the move
played and the weights shown are the softmax of the mean of the two answers'
logits (the square root of each move's two weights multiplied, normalised),
each question on its own answer, a riichi's tile included. Play's opponents,
Watch's trained seats, the adviser in Watch, guided and physical play, the
hand's notes, the game's review and its reasoning all ask so, so Trained AI is
one player everywhere, but for the last hand's rules, which the reasoning
leaves out (below); the value and the belief stay the first answer's. About
one question in six is asked twice. Saves, replays and the exported log are
unchanged: a save keeps the move played, which the plain mask allows.

In South 4, the last hand, Trained AI then plays three rules over its averaged
answer, greedily, as the ruler plays them: decline-last, which declines a win
that would leave it alone in last, a ron for the pass and a self-draw for its
best other move
([Ruler](RULER.md#declining-a-win-that-leaves-the-player-last-decline-last));
then all-last dama, which throws a riichi's tile undeclared where every win
the hand could then make leaves it first ([Ruler](RULER.md#all-last-dama)); then
silent-last, which throws a riichi's tile undeclared where no win the reach
could make would leave it anywhere but alone in last
([Ruler](RULER.md#riichi-that-could-not-lift-the-player-off-last-silent-last)).
The first two are the rules the ruler kept for 2610, played in the training's
order; silent-last, measured on 3000, comes last, around a reach dama let
stand. Self-play and the ruler's `--last-hand-rules` play the first two only.
The engine says which wins do; the page plays the rules in one place
(`lib/trained-move.js`), for every place above but the reasoning, whichever
network it plays. A move whose codes no legal move could have would be the
engine's fault, and is refused: "A last-hand rule could not be applied". The
adviser's **Next choice** says **by rule** where a rule made the move, the
rule's line its title; the weights shown stay the network's. The reasoning
explains the network's own weights: it is not offered at a decision a rule
made, and its search leaves out an edited table where a rule would decide.
Saves record the move played, a riichi thrown undeclared as a plain discard.

Riichi is one row for the declaration, carrying the network's weight for
declaring, with its candidate discards beneath it. Each candidate's
`conditionalWeight` is the answer to the second question a declaration asks,
which is put only where the move is a riichi, the network's or one
decline-last left; otherwise the candidates show as not evaluated, never as
zero, and no extra request is made to score them. The two stages are never
multiplied into one weight, and Trained AI's move stays the advice whatever
the rows show. The declaration row is not a button: a discard must still be
chosen and confirmed.

Where the rows are buttons, in Watch and a guided game, a screen reader hears
each by what its row shows, since a button's name stands in place of what is
drawn in it: what pressing it does, the move, its weight, and that it is the
agent's choice ("Play: discards the 3 circles, 62.5%, agent choice"; "Record:
…" in a guided game, "not evaluated" or "unscored" where the row says so). A
built-in agent's chosen row shows "Agent choice" in the weight's place.

**Reading the other hands**, under Trained's weights, names the three other
seats as the page around it does: Right, Opposite and Left of the followed
seat in Watch, and by their winds in a guided game and physical play.

Above the moves stands only what is needed to read and press them. Where the
numbers come from, the reward behind the estimate and how the other hands are
read, is folded at the panel's foot (**About these numbers**).

The value is the network's estimate of the reward it learned from, which the
model manifest records for each network as its trainer was given it, so it is
named and explained by the network the page plays. 0.1.810 and 0.1.410 show
**Estimated training reward**, the hybrid reward: the hand's point change
divided by 4,000, plus the game's final placement bonus (+1.5 for first, +0.5
for second, −0.5 for third and −1.5 for fourth). It is not a predicted
finishing place or a win probability. 0.1.3000, 0.1.2610 and 0.1.1410 show
**Estimated placement reward**: the placement bonus the scoreboard promises
when the hand ends, or after the game's last hand the bonus itself, plus 0.05
× the hand's point change ÷ 4,000, as their tooltips say too, so that a place
is worth 80,000 points. Neither is a win probability.

## Custom tables

Choose **Opponents → Custom table** to pick Beginner, Club or Trained separately
for the Left, Opposite and Right players, then press **Start custom game**.
Cancel leaves the running match unchanged. Starting a different table confirms
abandonment when the existing match has progress. The quick all-opponents
selector remains available; **Edit opponents** reopens a custom setup.

The dialog says in one line that opponents keep their type as the seat winds
change. How each type plays is its option's title, shown as a tooltip:
Beginner plays simply, Club uses tile efficiency and defence, and Trained plays
the network picked under **Trained network** in the settings, all Trained
players sharing one loaded model. Club also plays an opened hand for a yaku it
can win with. While the trained network cannot be had and
no Trained player sits at the table, Trained cannot be picked, and the dialog
says "The trained network is not available right now.", or that this browser
cannot run Trained AI.

Each opponent's panel displays its type. Assignments belong to fixed player
identities, not East/South/West/North winds, and stay with those people through
dealer changes, repeat hands, the final result and reload. New game reuses the
current assignments. A custom table can contain two or more Trained opponents;
they share the existing model and worker, not separate downloads or servers.

Only Trained players request inference. Beginner and Club use their respective
native bots for both turns and calls. All eligible responses are gathered before
claim priority is resolved, including native and trained competing Ron claims.
The human cannot implicitly pass another opponent's decision.

When inference fails, **Retry trained opponent** keeps the table unchanged. It
is not offered where the browser cannot run Trained AI at all.
**Use Club for … opponent only** changes just the pending trained player, without
redealing or discarding already submitted claims. **Use Club for all Trained
opponents** changes every remaining Trained player to Club, never a Beginner.
Fallback decisions are recorded and replayed exactly like other match commands.

Saves record the three assignments, and a restore checks each controller's
identity as well as every tile, phase, score and legal choice. A save from
before format 5, written between 5 and 10 September 2026, is no longer
resumed: see [UI reliability](UI_RELIABILITY.md).

`npm run verify` covers all 27 combinations, mixed simultaneous wins,
pending-claim recovery, complete matches, cancellation,
mobile layouts, and two Trained players sharing one load of the published model
(the browser check counts its downloads). These test controller routing, not
neural strength, in Chromium at desktop and six portrait and landscape sizes,
not on a physical iPhone or in Safari.

## Watch

Choose the followed agent and each other seat independently, then **Start
watching**. Every seat starts as Trained once the network is available, and as
Club until then; the Play table is not copied. **Watch with Club instead**,
offered when an agent fails, deals the same table again with Club in every
Trained seat. Assignments follow players when seat winds rotate. Pause to inspect
weights or use Auto play at the chosen pace. The pause-at-hand-end option waits
for the watcher to deal the next hand; disabling it permits automatic continuation.
One line under the controls says that the game is paused before the followed
agent's next choice, that the agents are thinking, or that a hand is over and
Auto play waits. The three others stand on the sides they are called by, Left,
Opposite and Right, and where the followed agent answers a discard, or a kan
that may be robbed, the tile and whose it is are named over the weights.

**Play this choice** applies the displayed decision. It keeps a keyboard's
focus while the agents think, so that Enter plays on, one move a press;
**Start watching**, a move chosen by hand, **Retry agent**, the result's **Next
hand** and **Play again** hand focus on to it, and the page goes with it. A
hand's result takes focus as it comes, unless Auto play is about to deal over
it. Choosing another legal
move asks for confirmation, pauses autoplay, and applies only that original
decision. A press on a tile of the hand throws it, and on the ringed one makes
the agent's own move, its riichi too: the question names the move. Cancelling
leaves the position unchanged. Watched games start fresh and do not replace
regular saves, nor are they saved themselves: leaving Watch, or starting a new
watched game, ends the one on the table, and asks first once something of it has
been played ("End this watched game?"). Hints and markings
apply here too; blue marks the recommendation and combines with dora,
readiness, and safety markings. Once a hand has ended, the watched game can be
saved as one mjai log from East 1, as in Play; the hand being played is left
out until it ends. The hand results and the final standings call the followed
seat the followed agent, and an exhaustive draw lays the waiting hands open and
notes the riichi bets left on the table, as Play's do.

## Physical table editor

Select the seat being analysed and enter its concealed hand, including any
drawn tile. Keep unknown hands empty. Tile notation is `123m456p789s11z`:
`m` means characters, `p` circles, `s` bamboo, and `1z` through `7z` mean
East, South, West, North, White, Green, Red. Capitals, and the wide letters of
a Japanese keyboard, mean the same. Tap entered tiles to remove them.
A palette draws nine tiles to a row where its panel leaves each 44 px wide,
and five where it does not, as on a phone: each suit as 1 to 5 over 6 to 9,
then the winds and the dragons. It stays where it is on the screen as the
tiles entered are drawn above it, so that two quick taps on one tile enter it
twice; a guided game's palettes do the same, and that of **Correct a tile**
stays there as the adviser answers anew. By keyboard a palette is one stop of
Tab, and the arrow keys, Home and End go over its tiles. A panel or a palette
stays open or folded as you leave it.

Set the current round, scores, riichi bets, wall count, dora indicators, melds, and
discards. Scores are after paid riichi declarations. Discard order starts at
zero across the whole table; retain claimed discards and mark their claim. For
chii enter the lowest tile and Left as the source. Concealed kan uses Self.
Each completed kan needs its additional indicator. **First turns unbroken** is
what a double riichi and the blessings ask for. A new table has it unticked,
since it may be joined in mid-hand: tick it at the deal. It ends with a set, with a
discard that no first go-around has, and with under 65 tiles left: the box then
shows unticked and cannot be ticked, and the engine takes the first turns as
broken, as does what Trained AI is shown. A discard added as an earlier one
unticks it too; it can be ticked again.

**Tiles left (live wall)** is counted from the table: its discards, its sets and
kans, and the turn under way, in whatever order they were entered. Type a count
and it stands, as for a table joined in mid-hand without every discard: only
the moves recorded after it then change it, an unknown hand's draw with its
discard. A count typed while no tile is on offer, drawn or claimed is taken as
read while somebody holds the tile they drew, so the first discard after it
takes none off, and the last discard of a hand is taken with a count of 0;
typed in the short moment before that draw, it is one too high. A draw typed
into the hand and an opponent's kan entered in its panel are no recorded moves:
type the count again after such a draw, and after a kan once that player has
thrown, since the discard still takes a tile off. A table saved before the page
counted keeps its count in the same way.

For a draw decision identify the tile already included in hand. After a set
call identify the tile just claimed, its set entered last. For a response
identify the discarding seat and pending tile; kan-robbery windows have
separate kinds. **Show agent weights** validates the table and analyses it. A
number typed out of its range is asked for by name first ("The honba count must
be 0 to 100"), since a number field takes whatever is typed; one left empty, or
holding what the browser cannot read, as 25,000 or E1, with how to write it
("Enter the hand number in digits, 1 to 4"); and points that are not whole
hundreds, since a field reads 25.000 as 25.
While Trained is asked, a line says that the agent is thinking and, during the
network's first download, how far that has got, as Watch and a guided game say
it. Editing cancels stale advice, and what was pressed below it stays where it
is on the screen as the advice goes. Record the move actually played, even when
it differs from the suggestion; a double tap records that move alone. What was
recorded is said at the head of **Record the next physical move**, which opens
for it, is brought into view and takes focus on that line: the weights go with
the button that was pressed. The line goes with the next edit, and what was
pressed for that stays in its place too. A win ends the hand, and the line says
so.

**Record the next physical move** adds a known hand's actual draw or records
a discard, once for a double click or a double tap.
A discard that would need a draw from an empty wall is refused and
changes nothing. A refused move is said under the palette it was pressed in, not
in the line under the toolbar, which is a screen above it on a phone; the page
moves by as little as shows it, and it goes with another move or seat and with
any change of the table. A riichi is recorded as it was declared, under 1,000
points too: the player borrows the bet and goes below zero (EMA 4.1.4), though
no agent advises it.
**Add an earlier discard** edits visible history without advancing play.

Calls consume only held tiles and retain the claimed discard. Newly recorded
sets remember exactly which tile was claimed, so chii rotates the correct
tile even after save/reload. Legacy manually entered sets without this metadata
remain readable; the display does not guess a new claimed tile. Validation
matches claimed discards to called sets one to one, so an ambiguous chii
explains whichever discard needs it, and no set explains two claims. Trained
advice also needs every called set to have its claimed discard: it replays the
hand and tells each set at the discard it took, so it names a set whose
discard is not marked Claimed rather than advise on a table without that set.
An open kan is named so to every agent, since its discard would be a fifth copy.
Each called set of the seat asked about needs the tile that seat threw after it
too, but for the one just called, and is named where that is missing.
A riichi or a kan recorded as a move also keeps what that replay reads, as a
played game does: the tile drawn on the turn of the declaration, for a hand
entered, and the turn of the kan. Sets and discards entered or edited by hand
carry neither, and the replay guesses them. An edit can leave either unfit
for the table it was recorded at: a riichi moved to another discard keeps no
draw, and a turn the engine or its replay will not take is left out, so the
table is advised on as it was before these were kept.
Beginner and Club read the sets as entered. After kan, enter the real
replacement tile and newly exposed indicator. The draw recorded next after an
open kan of the tile on offer, entered in its player's own panel, is known as
the replacement; after any other kan entered there, tick **Replacement draw
after kan**. No random wall or unknown hand is manufactured. Passed wins record
furiten, and so does the next recorded move after a tile that completes an
entered hand, a hand without a yaku too: nobody won on it, whether or not the
agent was asked. Any call or kan ends ippatsu (EMA 4.2.1), one entered in
another player's panel too; of an older set typed in late the box can be ticked
again. Kan robbery preserves it until the kan stands: until its replacement is
recorded, or, for a pon made an added kan in a panel, its player's next discard.

**Undo edit / move** reverses tile edits, recorded moves, selectors, checkboxes,
and numeric fields. Consecutive typing in one focused numeric field forms one
undo step; changing fields or leaving the field ends that step. Clear table is
undoable for a readable draft. A recorded pass that let no win go changes nothing
on the table: Undo takes back the line that says it, and the next one the discard
it answered. Undo history is window-local; the latest draft
is persisted separately from normal Play. Conflicting edits in another window
pause this editor and offer **Reload saved table**; an agent picked there does
not. Unreadable saves are preserved until explicitly cleared. Storage warnings
mean persistence failed.

## Guided physical game

Start from points and seat, enter exactly 13 starting tiles, then the real dora
indicator. East also supplies its extra dealer tile at the first draw prompt.
The guide asks for opponents' discards and your actual draws in turn order,
then offers advice and records the choice selected. Choose the adviser in the
mode's selector; Trained is offered as described above. A new guided
game starts with Trained, and **New guided game** keeps the adviser in use.
When Trained advice cannot load, **Use Club as adviser** sits beside **Retry
advice**.

An opponent's tile that leaves you only the pass, as nine in ten do, is passed
in the same step, with no question and no advice, and one Undo takes both back.
A win without a yaku let go that way makes the hand furiten all the same. If a
correction lets the hand take that tile while it is still on offer, the guide
asks after all. **Furiten · no ron** stands over your hand for as long as that
lasts, whether you let a win pass or a tile you wait for is among your own
discards.

**Record suggested move** plays the suggestion. It stands between the question
and the advice, which is longer than a phone's screen. Where a single move is
legal, as in riichi, the button names it ("Record: discards the 9 circles") and
is there before the adviser has answered. Another legal choice asks for
confirmation, and so does a press on a tile of the hand, which records its
discard, or on the ringed one the advice, a riichi too. After a discard or
pass, report other calls or choose **No other calls · continue**. Calls wait
for higher-priority responses before committing. Chii asks for its lowest tile;
the offered tile is recorded automatically for both your calls and opponents'
calls. Undo and saved snapshots retain it. Pon/chii is followed by a discard
without an extra draw. Your own riichi under 1,000 points, which no agent
advises, is recorded from **Declare riichi on a borrowed bet**, shown under the
advice whenever your hand may declare one.

For concealed or added kan, use the kan entry at the opponent-turn prompt.
Resolve robbery before recording the additional indicator and replacement.
Replacement draws count once; chained kans repeat this sequence. Invalid
counts, directions, and stale actions cannot alter the saved game.

A fifth copy of a tile is refused where it is entered. Typed into the
starting hand it was never entered, so the line says only that all four
copies are accounted for, and what was typed stays in the field to be
corrected. At a draw, a discard, an indicator or a call the tile is the one
on the table, so the line adds: "Correct the one entered by mistake, or undo
back to it." An opponent's pon or kan that needs more copies than nobody has
seen is refused with how many are left, and asks for the call to be checked
as well: its menu may have stood on another one.

**Correct a tile**, under the remembered table, puts one tile right in place:
a discard of any seat, a tile of your own hand, a dora indicator, or a chii,
by its lowest tile. Choose where it is and which it is, then the tile it
really is; Enter held down there corrects once. For another seat's discard,
**It was no riichi** or **Riichi was declared with it** puts a declaration
right with its bet, its 1,000 points and the marks of what was thrown after it,
which in riichi comes from the draw.
The tile you have just drawn is a choice of its own ("· drawn"):
corrected, it stays the draw, which the engine takes as a self-draw's winning
tile and as a tile thrown from the draw, while another copy of it in the hand,
corrected, leaves the draw as it was. A chii keeps the discard it called and
changes around it; your own takes the real tiles from your hand and gives back
those entered. Undo keeps thirty steps and a discard takes two or three, so a
mistake a few go-arounds back was out of its reach, and the only ways on were
to enter a tile that was not played or to end the hand by hand. A correction
is a step of its own: the history says what was changed, Undo takes it back,
and the adviser is asked again of the corrected table. It changes that one
tile, so a move of your own recorded wrongly is two corrections, the discard
and the tile left in the hand. Where all four copies of both are in sight
either alone would make a fifth, and there correcting the discard exchanges
the two. Your furiten from a passed win is set again as it would have been had
the tile been entered right: the wins you let pass since your own last discard
(in riichi, since the declaration), each other seat's discard and each added
or concealed kan, are put to the rules engine against the corrected hand,
which says whether each tile completes it, as it said at the pass.

What depends on more than the one tile is left to Undo: the discard still on
offer, since the answer to it would change; a discard that was called, and
with it a pon, a kan and the tile a chii called; and a hand in riichi. A
finished hand's table is corrected after its result is undone: the tiles typed
into its form are kept, and are there again once the same result is recorded,
as a starting hand is when its seat is put right. Where and Which
follow the table: a step or Undo that takes away the chosen seat's last
discard, or the chosen tile, sets them back to your hand and to nothing
chosen.

Each step draws the next prompt in place of the one that was pressed, and the
control that had focus goes with it. Focus is handed on to the new prompt's
heading, which says what the guide asks now and is what a screen reader reads
next, rather than falling to the page; a refused step leaves it where it was
pressed, and so does **Correct a tile**, unless the question changes with the
correction. The page moves with it, by as little as shows the heading below the
game's bar, for a tap as for a press by keyboard: the next prompt is of
another height, and Safari, which unlike Chrome does not follow that by
itself, left the question above the screen, often with its button. The line
that says why a press was refused comes after the palette, on a phone a screen
below the tile that was pressed, and is brought into view the same way, as are
the preview and the refusal under **Calculate hand settlement**.

**Someone won / hand ended** opens the result flow. Known results can use the
Rust scorer after the missing winning-hand and indicator data are entered;
the guide does not invent unseen winning hands or payments. Apply a validated
settlement once, then continue to the next hand with scores and seat winds
rotated together. Manual hand-end results remain explicitly manual. See
[Guided scoring](GUIDED_SCORING.md) for the settlement inputs and safeguards.

The game ends as the deal passes on from South 4 (EMA 3.5). Its last hand's
result offers **Final standings** in place of the next hand: the places,
points, bonus and result as Play and Watch show them. Undo goes back from them,
and **New guided game** starts another. A game set up in the west or north
round goes on, to the end of North 4. **End the game here**, beside any other
hand's **Next hand**, brings the same standings for a game that ends sooner, by
the clock (EMA 3.7) or because it is broken off.

**Undo last step** and resume work after reload. Undo leaves the adviser as
chosen now. A new guided game requires confirmation and replaces only the
guided save. Cross-window conflicts, unreadable records, and storage failures
are handled explicitly as in the physical editor; a late analysis cannot
modify a newer position. A guided game saved by the two-network builds of 9
and 10 September names an adviser this version does not have (quick or
strong): it is no longer carried over to Trained, but opens as unreadable, is
kept, and **New guided game** replaces it.

## Developer checks

`npm run verify` in `web/` is the canonical local verification command; CI runs
the same checks in parallel jobs (see the [README](../README.md#run-and-verify)).
It includes real browser interactions and the saved-state, cancellation,
claimed-tile, grouped-Undo, and offline regressions. Historical implementation
reports are preserved in [the evidence index](HISTORY.md).
