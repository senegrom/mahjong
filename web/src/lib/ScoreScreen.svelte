<script>
  import { onMount, tick, untrack } from 'svelte';
  import Tile from './Tile.svelte';
  import Melds from './Melds.svelte';
  import { tilesFor, litWords, noteFor, isCircumstance } from './yaku.js';
  import { RESULT_SHEET, byMouse, onePress, paymentWords, points, signed, winValue } from './ui.js';
  import { SEAT_NAMES as NAMES } from './tiles.js';

  let {
    outcome,
    seats = [],
    // The hands laid open at an exhaustive draw, each `{ seat, hand, melds,
    // waits }` (MatchSession.tenpaiHands).
    tenpaiHands = [],
    // Who paid each win, in the order of outcome.wins (MatchSession.winPayers).
    winPayers = [],
    // Whether the hand is the game's last (endsGame): the riichi bets a draw
    // leaves on the table then go to the winner of the game (EMA 3.7).
    lastHand = false,
    onnext,
    // Opens the hand's review, and answers false when it could not be
    // built.
    onreview,
    reviewed = false,
    // Save the hand, and the game, each to a file, and may answer false
    // when they could not.
    onlog,
    ongame,
    // Why the last press on these buttons that failed could not be done,
    // said in a line after them: empty while there is nothing to say, and
    // null where the page says such failures elsewhere (AgentWatch).
    failure = null,
    // Opens Trained AI's review of the game, of the game so far from any
    // hand's result and of the whole game from the final hand's, and answers
    // false when the game could not be replayed for it.
    ongamereview,
    // Whether that review is open, from this sheet or from the standings.
    gameReviewOpen = false,
    // How many presses on the standings' own buttons have failed, each said
    // beside them (App).
    standingsFailures = 0,
    finalHand = false,
    dora = [],
    bets = 0,
    busy = false,
    // Another window has taken the match on (App): these buttons can do
    // nothing and cannot be pressed, and the line after them says what to do
    // instead (failure). Only View table can, which on a phone uncovers the
    // page's alert, with its Reload latest match.
    blocked = false,
    hints = true,
    // What the first seat, the one the view belongs to, is called: the
    // person playing, or in Watch the agent being followed.
    playerLabel = 'You',
    // Hands focus to the standings, and brings them into view (App,
    // AgentWatch): called where this result is drawn with them already
    // there, and as the screen turns.
    onstandings = null,
    // Whether the next watched game's agents are open to be chosen
    // (AgentWatch), above the table.
    choosing = false,
    // Takes focus in the chip's place as the sheet is put aside, where the
    // player puts it aside for something: the page's alert (App).
    onaside = null,
    // Whether the next hand is dealt over this result by itself, as Auto play
    // does (AgentWatch): it takes no focus then, which would go with it.
    passing = false,
    // Told whether the chip shows, for the page to keep its foot clear of
    // it (App).
    onchip = null,
  } = $props();

  // The result is named by its headline, which a screen reader reads as focus
  // comes to it: how the hand ended.
  const uid = $props.id();

  // What becomes of the riichi bets a draw leaves on the table.
  let betsWords = $derived(`${bets} riichi bet${bets > 1 ? 's' : ''} ${lastHand || finalHand
    ? `go${bets > 1 ? '' : 'es'} to the winner of the game.` : `stay${bets > 1 ? '' : 's'} on the table for the next winner.`}`);

  // Whether the sheet has stepped aside, on a phone, leaving its chip. It
  // does for the standings, as the game ends (below) and where they are
  // already there as this is drawn, a finished match loaded or come back to:
  // up, it showed nothing of where the player finished, and no Play again.
  // So it does on a phone for the hand's notes, open below it as Play is come
  // back to from another mode.
  let minimized = $state(untrack(() => finalHand || (reviewed && (globalThis.matchMedia?.(RESULT_SHEET).matches ?? false))));
  // The page is told as the chip comes and goes, and that it is gone when
  // the result itself goes: it keeps its foot clear of the chip (App).
  $effect(() => {
    const shown = minimized;
    onchip?.(shown);
    return () => { if (shown) onchip?.(false); };
  });
  // Which yaku the reader is asking about, and the tiles that make it. A
  // yaku about how the hand was won lights nothing, and says why instead.
  let asking = $state(null);
  let shape = $derived(asking ? new Set(tilesFor(asking.yaku, asking.win)) : null);
  const ask = (win, yaku) => { asking = { win, yaku }; };
  const stopAsking = () => { asking = null; };
  const showing = (win, yaku) => asking?.win === win && asking?.yaku === yaku;
  // The win the headline gives: of two on one discard the first seat's own,
  // the player's or in Watch the followed agent's, where it has one.
  let primary = $derived(Math.max(0, outcome?.wins?.findIndex(win => win.seat === seats[0]?.seat) ?? 0));
  let primaryWin = $derived(outcome?.wins?.[primary] ?? null);
  let primaryValue = $derived(primaryWin ? winValue(primaryWin, winPayers[primary]) : '');
  // Who holds a hand laid open, as the table of changes below names them.
  const holder = seat => (seat === seats[0]?.seat ? playerLabel : NAMES[seat]);
  // A payment's words, "8,000 from West", or "from you" in play.
  const paidWords = (win, paid) => (paid ? paymentWords(win, paid, seat => (seat === seats[0]?.seat && playerLabel === 'You' ? 'you' : NAMES[seat])) : win.payment);

  // The result takes focus as it is drawn, and the page goes to it where it
  // is no sheet. A finished match shown again (loaded, or come back to from
  // another mode) is shown by its places instead, at every size: its last
  // hand's result alone did not say that the game was over.
  function reveal(node) {
    const id = requestAnimationFrame(() => {
      if (finalHand && onstandings) { onstandings(); return; }
      const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
      if (!matchMedia(RESULT_SHEET).matches) node.scrollIntoView({ block: 'nearest', behavior: reduced ? 'instant' : 'smooth' });
      if (!passing) node.focus({ preventScroll: true });
    });
    return { destroy: () => cancelAnimationFrame(id) };
  }

  // A phone or a small tablet that turns makes a sheet of the result, or a
  // part of the page far below what is on the screen. The page goes on to it
  // there, unless it was put aside, and once the game is over to its places,
  // either way, and on a small phone too, where it is a sheet both ways. That
  // waits until two frames have passed with nothing easing: with reduced
  // motion the sizes on the page do, one after another, for up to ten
  // (app.css), and Safari moves the page itself as it turns.
  onMount(() => {
    const media = matchMedia(RESULT_SHEET), upright = matchMedia('(orientation: portrait)');
    // One that has finished stays listed for good where a folded panel hides it: Chrome updates nothing in there.
    const easing = () => document.getAnimations().some(motion => motion instanceof CSSTransition && motion.playState !== 'finished');
    const turned = async () => {
      // The review of the game lies over all this, and brings the page to a
      // place of its own as it closes (App).
      if (gameReviewOpen) return;
      // While the last hand's notes are open, or the next watched game's
      // agents, whoever has focus neither at the standings nor in the result
      // may be at those: Safari leaves it nowhere after a tap.
      const elsewhere = (reviewed || choosing) && !document.activeElement?.closest('.standings, .screen, .result-chip');
      if (finalHand && !elsewhere) minimized = true;
      for (let still = 0; still < 2; still = easing() ? 0 : still + 1) await new Promise(requestAnimationFrame);
      if (!finalHand) { if (!media.matches && !minimized) sheet?.scrollIntoView({ block: 'nearest' }); return; }
      if (elsewhere) return;
      // A button of the standings keeps focus, as the one that a review just
      // closed has handed it to.
      const heading = document.activeElement?.closest('.standings')?.querySelector('h2');
      if (heading) heading.scrollIntoView({ block: 'start' }); else onstandings?.();
    };
    const stillSheet = () => { if (media.matches) void turned(); };
    media.addEventListener('change', turned);
    upright.addEventListener('change', stillSheet);
    return () => { media.removeEventListener('change', turned); upright.removeEventListener('change', stillSheet); };
  });

  // A press that could not be done, a review that could not be built, a game
  // that could not be replayed for its review or a file that could not be
  // saved, answers false: the result stays as it was, the button too, with
  // focus, and the line after the buttons says why (failure). Where the
  // buttons scroll with the result, that line may fall below the screen, so
  // it is brought into view; on a phone it stays at the foot of the sheet
  // with them. Says whether the press was done.
  let failureLine = $state(null);
  // A button that has focus as another window takes the match on is
  // disabled under it, and focus would fall to the page: it goes on to the
  // line that says to reload, which a screen reader then reads. Where focus
  // is, is read before the buttons are disabled.
  let buttonRow = $state(null);
  // Its height, which on a phone a control in the sheet above it is brought
  // clear of as focus comes to it.
  let buttonsHigh = $state(0);
  $effect.pre(() => {
    if (blocked && untrack(() => buttonRow)?.contains(document.activeElement)) void tick().then(() => failureLine?.focus());
  });
  function done(answer) {
    if (answer !== false) return true;
    void tick().then(() => { if (buttonRow && getComputedStyle(buttonRow).position !== 'sticky') failureLine?.scrollIntoView({ block: 'nearest' }); });
    return false;
  }

  // The hand's review opens below the result, and on a phone this sheet steps
  // aside for it and for the table and the hand that it covers. The button
  // goes once the review is open, so opening it hands focus on to the review
  // (App) rather than leaving it to drop to the page. The press goes along:
  // on a phone, whether the keyboard made it decides whether the page moves
  // to the review.
  function reviewTable(event) {
    if (done(onreview?.(event))) minimized = true;
  }

  // Puts the sheet aside where no button that opens something does it: once
  // the hand's review is open, in Watch, which has none, and once another
  // window has taken the match on. The chip takes its place, and focus.
  let chip = $state(null);
  async function stepAside() {
    minimized = true;
    await tick();
    if (onaside) onaside(); else chip?.focus({ preventScroll: true });
  }

  // The chip goes as it brings the result back, so focus goes with it to the
  // result, as when the result first appeared, rather than to the page.
  let sheet = $state(null);
  async function showResult() {
    minimized = false;
    await tick();
    sheet?.focus({ preventScroll: true });
  }

  // The whole game's review comes back to the standings, so on a phone this
  // sheet steps aside for it as it does for the hand's review, whichever
  // button opened it: its own, or the standings' own, which the sheet covers
  // but a keyboard or a screen reader still reaches. The standings are then
  // in view, and not under the sheet, either way. The review of the game so
  // far, opened before the last hand, comes back to this sheet instead, to
  // the button that opened it; while it is open it hides the sheet with the
  // table, so the sheet stays up for it, to be found as it was left.
  $effect(() => { if (gameReviewOpen && finalHand) minimized = true; });
  // The sheet steps aside as the game ends, however it did, in Watch too:
  // the page and focus go on to the standings, which lie under it.
  $effect(() => { if (finalHand) minimized = true; });
  // And it steps aside each time a press on the standings' own buttons
  // fails, which beneath it only a keyboard or a screen reader reaches, so
  // that the words they say beside those buttons, and the button with focus,
  // are seen: also after the chip has brought the result back. An effect of
  // its own reads the count every time, whatever the other two are.
  $effect(() => { if (standingsFailures) minimized = true; });
  // Under the open review of the game so far it is up, for the way back to
  // find its button. The hand's notes would have it aside where it is drawn
  // again meanwhile, after a look at another mode, or is a sheet only now, the
  // phone turned upright.
  $effect(() => { if (gameReviewOpen && !finalHand) minimized = false; });
</script>

{#if minimized}
  <button class="result-chip" bind:this={chip} onclick={onePress(showResult)}>Show result · {outcome.line}</button>
{:else}
  <!-- What the sheet shades on a phone is not to be pressed: a press there
       puts the sheet aside, as View table does. A capture handler is on the
       shade itself, not on the page with Svelte's others: a browser moves a
       tap close to the sheet onto the sheet, unless the shade answers too. -->
  <div class="shade" role="presentation" onclickcapture={onePress(stepAside)}></div>
{/if}

<section class="screen" class:minimized aria-labelledby="{uid}-line" tabindex="-1" bind:this={sheet} use:reveal style:--buttons-high={`${buttonsHigh}px`}>
  <header class="result-header">
    <div class="result-title">
      <span class="eyebrow">Hand result</span>
      <h2 id="{uid}-line">{outcome.line}</h2>
    </div>
    {#if primaryWin}
      <div class="hero-score" role="img" aria-label={`${NAMES[primaryWin.seat]} ${primaryWin.by === 'self-draw' ? 'Tsumo' : 'Ron'}, ${primaryWin.limit ?? `${primaryWin.han} han`}, ${primaryValue}`}>
        <span>{NAMES[primaryWin.seat]} · {primaryWin.by === 'self-draw' ? 'Tsumo' : 'Ron'}</span>
        <strong>{primaryWin.limit ? primaryWin.limit.toUpperCase() : `${primaryWin.han} HAN`}</strong>
        <b>{primaryValue}</b>
      </div>
    {/if}
    {#if outcome.kind === 'draw' && bets > 0}
      <p class="bets">{betsWords}</p>
    {/if}
  </header>

  <!-- At an exhaustive draw every waiting hand is laid open, as at a table
       (EMA section 3.4.2), each beside what it was waiting on. -->
  {#each tenpaiHands as open (open.seat)}
    <article class="open-hand" data-open-hand={open.seat}>
      <div class="win-heading">
        <h3>{holder(open.seat)}</h3>
        <span class="waits">waiting on {#each open.waits as tile (tile)}<Tile {tile} size="tiny" dora={dora.includes(tile)} />{/each}</span>
      </div>
      <div class="tiles" role="group" aria-label={`${holder(open.seat)}: the hand laid open`}>
        {#each open.hand as tile, index (index)}<Tile {tile} size="small" dora={dora.includes(tile)} />{/each}
        {#if open.melds.length}<span class="gap"></span><Melds melds={open.melds} size="small" {dora} />{/if}
      </div>
    </article>
  {/each}

  {#each outcome.wins as win, index (win.seat)}
    <article class="win">
      <!-- One win is named by the title and the headline; more are told apart. -->
      {#if outcome.wins.length > 1}
        <div class="win-heading">
          <h3>{NAMES[win.seat]} — {win.by === 'self-draw' ? 'Tsumo' : 'Ron'}</h3>
          <span>{win.limit === 'yakuman' ? 'yakuman' : `${win.han} han${win.fu ? ` · ${win.fu} minipoints` : ''}`}</span>
        </div>
      {/if}
      <div class="tiles">
        {#each win.hand as tile, index (tile + index)}
          <Tile {tile} size="small" dora={hints && (win.dora_types ?? dora).includes(tile)}
            inShape={asking?.win === win && Boolean(shape?.has(`hand:${index}`))} />
        {/each}
        <span class="gap"></span>
        <span class="winning"><Tile tile={win.winning_tile} size="small" note="the winning tile" dora={hints && (win.dora_types ?? dora).includes(win.winning_tile)}
          inShape={asking?.win === win && Boolean(shape?.has('won'))} /></span>
        {#if win.melds.length}
          <span class="gap"></span>
          <Melds melds={win.melds} size="small" dora={hints ? (win.dora_types ?? dora) : []}
            shape={asking?.win === win ? shape : null} />
        {/if}
      </div>

      <div class="bonus-indicators">
        <div class="indicator-row" role="group" aria-label="winning hand dora indicators">
          <span>Dora indicators</span>
          <div class="indicator-tiles">{#each win.dora_indicators ?? [] as tile, slot (slot)}<Tile {tile} size="small" />{/each}</div>
        </div>
        {#if win.ura_indicators?.length}
          <div class="indicator-row ura" role="group" aria-label="winning hand ura-dora indicators">
            <span>Ura-dora indicators</span>
            <div class="indicator-tiles">{#each win.ura_indicators as tile, slot (slot)}<Tile {tile} size="small" />{/each}</div>
          </div>
          <details class="indicator-help">
            <summary>ⓘ Ura-dora</summary>
            <p>Revealed after a riichi win. Each indicator points to the next tile and repeated indicators count again.{win.limit === 'yakuman' ? ' Dora do not add han to yakuman.' : ''}</p>
          </details>
        {/if}
      </div>

      <div class="working">
        <ul class="yaku">
          {#each win.yaku as yaku, index (yaku.id ?? `${yaku.name}:${index}`)}
            <li>
              <button type="button" class="yaku-name" class:asking={showing(win, yaku)}
                aria-describedby={showing(win, yaku) ? 'yaku-note' : undefined}
                onmouseenter={byMouse(() => ask(win, yaku))} onmouseleave={byMouse(stopAsking)}
                onfocus={() => ask(win, yaku)} onblur={byMouse(stopAsking)}
                onclick={() => ask(win, yaku)}>
                <span>{yaku.name}</span><b>{win.limit === 'yakuman' ? 'yakuman' : yaku.han}</b>
              </button>
              {#if showing(win, yaku)}
                <p class="yaku-note" id="yaku-note" role="status">
                  {noteFor(yaku.name)}
                  {#if shape?.size}<span class="lit">The tiles that make it are lifted above<span class="visually-hidden">: {litWords(shape, win)}</span>.</span>
                  {:else if isCircumstance(yaku.name)}<span class="lit">It is about how the hand was won, so no tile makes it.</span>
                  {:else}<span class="lit">Tile attribution is unavailable for this saved result.</span>{/if}
                </p>
              {/if}
            </li>
          {/each}
          <!-- A yakuman has no use for dora, and a hand with one says nothing of them (EMA 4.2). -->
          {#if win.limit !== 'yakuman' && (win.dora || win.ura_indicators?.length)}<li class="dora-count"><span>Dora</span><b>{win.dora - (win.ura_dora ?? 0)}</b></li>{/if}
          {#if win.limit !== 'yakuman' && win.ura_indicators?.length}<li class="ura-count"><span>Ura-dora</span><b>{win.ura_dora ?? 0}</b></li>{/if}
        </ul>
        <!-- A yakuman is a limit of its own and no number of han (EMA 4.2). -->
        <p class="total">{#if win.limit !== 'yakuman'}<b>{win.han}</b> han{#if win.fu}<span class="fu">, {win.fu} minipoints</span>{/if}{' '}{/if}{#if win.limit}<span class="limit">{win.limit}</span>{/if}</p>
        <p class="payment">{paidWords(win, winPayers[index])}{#if win.bets > 0}, and {points(win.bets)} in bets from the table{/if}</p>
      </div>
    </article>
  {/each}

  <table class="changes">
    <thead><tr><th scope="col">Player</th><th scope="col">Change</th><th scope="col">Points</th></tr></thead>
    <tbody>
      {#each seats as seat, index (seat.seat)}
        <tr><th scope="row">{index === 0 ? playerLabel : NAMES[seat.seat]}</th>
          <td class:up={outcome.changes[index] > 0} class:down={outcome.changes[index] < 0}>{signed(outcome.changes[index] ?? 0)}</td>
          <td class="after">{points(seat.score)}</td></tr>
      {/each}
    </tbody>
  </table>

  <div class="buttons" bind:this={buttonRow} bind:clientHeight={buttonsHigh}>
    {#if finalHand}<span class="final-caption">Final hand</span>
    {:else}<button disabled={busy || blocked} class="primary" onclick={onePress(onnext)}>Next hand</button>{/if}
    {#if onreview && !reviewed && !blocked}<button class="quiet" onclick={onePress(reviewTable)}>{#if finalHand}Review <span class="qualifier">final</span> hand{:else}View table <span class="qualifier">/ my hand</span>{/if}</button>
    {:else}<button class="quiet aside" onclick={onePress(stepAside)}>View table</button>{/if}
    {#if onlog}<button class="quiet" disabled={blocked} onclick={onePress(() => done(onlog()))} title="The hand as an mjai event log, which replayers and other riichi programs read">Save <span class="qualifier">{finalHand ? 'final' : 'this'}</span> hand</button>{/if}
    <!-- At the end the standings offer the whole game, its review and its
         file, close and all. On a phone this sheet covers them, so it offers
         both there too. Before the end nothing else offers the review of the
         game so far or the file, so this sheet offers them at every size. -->
    {#if ongamereview && finalHand}<button class="quiet whole-game" data-review-game disabled={blocked} onclick={onePress(() => done(ongamereview()))}>Review <span class="whole">whole</span> game</button>
    {:else if ongamereview}<button class="quiet" data-review-game disabled={blocked} onclick={onePress(() => done(ongamereview()))} title="Trained AI's review of every hand so far, this one first">Review game <span class="so-far">so far</span></button>{/if}
    {#if ongame && finalHand}<button class="quiet whole-game" data-save-game disabled={blocked} onclick={onePress(() => done(ongame()))} title="Every hand of this game from East 1 as one mjai event log">Save <span class="whole">whole</span> game</button>
    {:else if ongame}<button class="quiet" data-save-game disabled={blocked} onclick={onePress(() => done(ongame()))} title="Every finished hand of this game from East 1, this one included, as one mjai event log">Save game <span class="so-far">so far</span></button>{/if}
    <!-- Why a press on these buttons could not be done, said where the
         player pressed one. A screen reader hears a status line only once it
         knows it, so the line waits here, empty and out of sight, for its
         words. -->
    {#if failure !== null}<p class="result-failure" class:visually-hidden={!failure} data-result-failure role="status"
      tabindex="-1" bind:this={failureLine}>{failure}</p>{/if}
  </div>
</section>

<style>
  .result-chip, .shade { display: none; }
  .screen {
    display: grid;
    min-width: 0;
    max-width: 100%;
    box-sizing: border-box;
    gap: 14px;
    padding: 18px 20px;
    border: 1px solid rgba(216,161,42,.42);
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(2,31,20,.62), rgba(0,0,0,.31));
    box-shadow: inset 0 1px 0 rgba(255,255,255,.04), 0 14px 34px rgba(0,0,0,.12);
  }
  .result-header { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 10px 20px; }
  .result-title { min-width: min(100%, 260px); }
  .eyebrow { display: block; margin-bottom: 3px; color: var(--gold-text); font-size: .68rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; }
  h2 { margin: 0; font-size: 1.12rem; font-weight: 650; }
  h3 { margin: 0; font-size: .9rem; }
  /* At the right of the title, and under a title with no room beside it. */
  .hero-score { display: grid; justify-items: end; margin-inline-start: auto; line-height: 1.08; }
  .hero-score span { font-size: .72rem; opacity: .7; }
  .hero-score strong { margin-top: 3px; color: var(--gold-text); font-size: 1.02rem; letter-spacing: .08em; }
  .hero-score b { margin-top: 3px; font-size: 1.75rem; font-variant-numeric: tabular-nums; }
  .bets { flex-basis: 100%; margin: 0; font-size: .83rem; opacity: .78; }
  .win, .open-hand { display: grid; gap: 10px; padding-top: 12px; border-top: 1px solid rgba(255,255,255,.12); }
  .win-heading { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 6px 12px; }
  .win-heading span { font-size: .72rem; opacity: .7; }
  .tiles { display: flex; align-items: flex-end; gap: 2px; flex-wrap: wrap; }
  /* A hand laid open keeps its thirteen tiles in one row on a phone, each as
     wide as the result leaves room for, up to the winning hand's size: a
     small tile is 0.62 of --tile-width, and 26 pixels are the twelve gaps
     and two to spare. Called sets that do not fit beside them go under them,
     set by set. A browser without container units keeps the winning hand's
     size, and wraps as that does. */
  .open-hand { container-type: inline-size; gap: 6px; }
  @supports (width: 1cqi) {
    .open-hand .tiles { --tile-width: min(46px, calc((100cqi - 26px) / 8.06)); }
  }
  .open-hand .win-heading { justify-content: flex-start; align-items: center; }
  .win-heading .waits { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px; font-size: .8rem; opacity: 1; }
  .gap { width: 12px; }
  .winning { display: inline-flex; border-radius: 6px; box-shadow: 0 0 0 2px var(--gold), 0 0 14px rgba(216,161,42,.18); }
  /* Lifted among a yaku's tiles, which have a ring each, it left this one
     behind as an empty frame. */
  .winning:has(:global(.in-shape)) { box-shadow: none; }
  .bonus-indicators { display: flex; flex-wrap: wrap; gap: 10px 22px; min-width: 0; }
  .indicator-row { display: grid; gap: 6px; min-width: 0; font-size: .78rem; }
  .indicator-tiles { display: flex; flex-wrap: wrap; gap: 5px; }
  .indicator-help { flex-basis: 100%; font-size: .76rem; }
  .indicator-help summary { min-height: 36px; padding: 7px 0; color: var(--gold-text); cursor: pointer; }
  .indicator-help p { margin: 2px 0 0; max-width: 62ch; opacity: .85; }
  .final-caption { align-self: center; font-size: .85rem; }
  .working { display: grid; gap: 4px; }
  .yaku { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,210px),1fr)); gap: 1px 18px; font-size: .88rem; }
  .yaku li { display: block; padding: 1px 0; border-bottom: 1px dotted rgba(255,255,255,.16); }
  /* The dora rows are counts, not controls, so they keep the row shape the
     yaku rows had before their names became buttons: label left, count right,
     in the middle of a row that a name beside them may make higher. */
  .yaku li.dora-count, .yaku li.ura-count { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  /* The name is the control: hovering or tabbing to it explains the yaku and
     lifts the tiles that make it. It must not look like a button in a row of
     numbers, so it keeps the row's own shape. It is 24 pixels high at the
     least, the least a control may be under a mouse: its line alone made it
     23. Under a finger it is 32 (below). */
  .yaku-name { display: flex; width: 100%; min-height: 24px; align-items: center; justify-content: space-between; gap: 12px; padding: 1px 0;
    border: 0; background: none; color: inherit; font: inherit; text-align: left; cursor: help; }
  .yaku-name:hover, .yaku-name.asking { color: var(--gold-text, #f0c869); }
  .yaku-name:focus-visible { outline: 2px solid var(--gold, #d8a12a); outline-offset: 2px; border-radius: 4px; }
  .yaku-note { margin: 2px 0 6px; font-size: .82rem; line-height: 1.35; opacity: .9; }
  .yaku-note .lit { display: block; opacity: .7; font-size: .78rem; }
  .total { margin: 4px 0 0; font-size: 1rem; }
  .total > .limit:first-child { margin-left: 0; }
  .fu { opacity: .85; }
  .limit { margin-left: 4px; color: var(--gold-text); font-size: .75rem; letter-spacing: .08em; text-transform: uppercase; }
  .payment { margin: 0; font-size: .9rem; opacity: .9; }
  .changes { width: 100%; max-width: 100%; table-layout: fixed; border-collapse: collapse; font-size: .88rem; font-variant-numeric: tabular-nums; }
  .changes th { padding: 2px 16px 2px 0; text-align: left; font-weight: 500; opacity: .84; }
  .changes td { padding: 2px 16px 2px 0; }
  .up { color: #7fd1a0; }
  .down { color: var(--warning-text); }
  .after { opacity: .7; }
  .result-header, .win, .open-hand, .tiles, .bonus-indicators, .working, .buttons { min-width: 0; max-width: 100%; box-sizing: border-box; }
  .buttons { display: flex; flex-wrap: wrap; gap: 8px; }
  /* A row of its own below the buttons, kept a little clear of the foot of
     the screen when it is brought into view. */
  .result-failure { flex-basis: 100%; margin: 0; font-size: .82rem; scroll-margin: 8px 0; }
  .buttons button { min-width: 0; max-width: 100%; min-height: 44px; padding: 8px 18px; border: 1px solid var(--button-accent); border-radius: 999px; background: var(--button-accent); color: var(--button-text); font-weight: 650; cursor: pointer; }
  .buttons button.quiet { border-color: rgba(255,255,255,.25); background: transparent; color: inherit; font-weight: 500; }
  /* One that cannot be pressed, under a save conflict or Next hand while the
     turn is busy, is drawn as the standings' and the app's other controls
     draw theirs (controls.css). */
  .buttons button:disabled { opacity: .55; cursor: default; }
  /* Beside the standings, which offer the same review and file, they are not
     repeated. */
  .buttons .whole-game { display: none; }
  /* Nothing is covered where the result is not a sheet. */
  .buttons .aside { display: none; }

  @media (max-width: 760.98px) {
    .buttons .whole-game, .buttons .aside { display: block; }
    .screen {
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0;
      width: 100%;
      max-width: 100vw;
      box-sizing: border-box;
      z-index: 50;
      max-height: 88dvh;
      overflow: auto;
      padding: 18px 18px max(14px, env(safe-area-inset-bottom));
      border-width: 1px 0 0;
      border-radius: 22px 22px 0 0;
      background: color-mix(in srgb, var(--felt-deep) 97%, black 3%);
      box-shadow: 0 -18px 55px rgba(0,0,0,.42), inset 0 1px 0 rgba(255,255,255,.05);
      animation: result-up .28s cubic-bezier(.2,.8,.2,1) both;
      overscroll-behavior: contain;
    }
    .screen.minimized { display: none; }
    .shade { display: block; position: fixed; inset: 0; z-index: 49; background: rgba(0,0,0,.6); animation: shade-in .28s both; }
    .result-chip {
      display: block;
      position: fixed;
      right: 10px;
      bottom: max(10px, env(safe-area-inset-bottom));
      z-index: 42;
      max-width: calc(100vw - 20px);
      min-height: 44px;
      /* One line whatever the result's words, which its name still gives
         whole: the page's foot keeps one line's room clear of it (App). */
      overflow: hidden;
      white-space: nowrap;
      text-overflow: ellipsis;
      padding: 8px 13px;
      border: 1px solid rgba(216,161,42,.65);
      border-radius: 999px;
      background: rgba(8,42,28,.94);
      box-shadow: 0 8px 25px rgba(0,0,0,.35);
      font-size: .78rem;
    }
    /* On a phone every line above the changes of points pushes them on under
       the buttons. */
    .eyebrow { display: none; }
    .result-header { position: relative; }
    .hero-score { flex-basis: 100%; justify-items: start; margin: 0; padding: 9px 0 3px; border-top: 1px solid rgba(255,255,255,.09); }
    .hero-score b { max-width: 100%; font-size: 2rem; overflow-wrap: anywhere; }
    .changes th, .changes td { min-width: 0; padding-right: 6px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    /* "Followed agent", in Watch, takes a second line rather than lose its end. */
    .changes th[scope=row] { white-space: normal; }
    /* The buttons stay at the foot of the sheet over what scrolls beneath
       them, so their row spans the sheet's whole width, its margins reaching
       over the sheet's padding on either side. Held to the width inside the
       padding, the row would leave a strip at the right where the yaku
       counts and the points scroll into view beside it. */
    .buttons {
      position: sticky;
      bottom: calc(-1 * max(14px, env(safe-area-inset-bottom)));
      z-index: 2;
      max-width: none;
      margin: 2px -18px calc(-1 * max(14px, env(safe-area-inset-bottom)));
      padding: 10px 18px max(14px, env(safe-area-inset-bottom));
      /* Clear above the buttons alone: beside them a line beneath would be read through them. */
      background: linear-gradient(180deg, transparent, color-mix(in srgb,var(--felt-deep) 97%,black 3%) 10px);
    }
    .buttons .primary { flex: 1 1 145px; }
    .yaku-name, .indicator-help summary { scroll-margin-bottom: calc(var(--buttons-high) + 4px); }
    @keyframes result-up { from { opacity: 0; transform: translateY(28px); } to { opacity: 1; transform: none; } }
    @keyframes shade-in { from { opacity: 0; } }
  }
  /* On a screen this low, a laptop's at 400 per cent zoom, the buttons' rows
     would cover all but fifty pixels of the sheet: they scroll with it. A
     phone held sideways is higher, and keeps Next hand in view. */
  @media (max-width: 760.98px) and (max-height: 300px) {
    .buttons { position: static; background: none; }
    .yaku-name, .indicator-help summary { scroll-margin-bottom: 4px; }
  }
  /* Windows' high contrast draws no gradient, and the buttons' row, which
     covers what scrolls beneath it, had no other backing. */
  @media (forced-colors: active) { .buttons { background: Canvas; } }
  /* On a phone the final hand's buttons read "Review hand", "Save hand",
     "Review game" and "Save game", and the other hands' "View table", "Save
     hand", "Review game" and "Save game". The full labels take a third row
     of buttons over the result even on the largest phones, and a fourth on
     the narrowest, as the phone's fonts allow, so the short ones start above
     the largest phones. */
  @media (max-width: 480px) {
    .buttons button { padding-inline: 12px; }
    .qualifier, .so-far, .whole { display: none; }
  }

  /* Under a mouse the words come and go as it passes over the names, so they
     lie over what is below them: in the page they pushed Next hand down, off
     a laptop's screen, and back as the mouse left. Under a finger they open
     in their place. */
  @media not all and (pointer: coarse) {
    .yaku li { position: relative; }
    .yaku-note { position: absolute; z-index: 3; top: calc(100% + 2px); left: 0; right: 0; margin: 0; padding: 8px 10px; border: 1px solid rgba(216,161,42,.45);
      border-radius: 8px; background: var(--felt-deep); box-shadow: 0 8px 24px rgba(0,0,0,.4); opacity: 1; pointer-events: none; }
  }

  /* Under a finger a yaku's name, which is pressed for what it means, and the
     note under the indicators have more of a line each: the names were 23
     pixels high, one under the other. */
  @media (pointer: coarse) {
    .yaku-name { min-height: 32px; align-items: center; }
    .indicator-help summary { min-height: 44px; padding: 11px 0; }
  }

  @media (prefers-reduced-motion: reduce) { .screen, .shade { animation: none; } }
</style>
