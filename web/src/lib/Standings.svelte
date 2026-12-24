<script>
  import { tick, untrack } from 'svelte';
  import { placeLabel, points, signed } from './ui.js';
  import { SEAT_NAMES as NAMES } from './tiles.js';
  /**
   * Where everybody finished. A game is played for placement rather than
   * points, so the places lead and the arithmetic follows: what was on the
   * table, the bonus the place earned or cost, and what the game came to.
   * `onsave`, where given, saves the whole game as one mjai log, and
   * `onreview` opens the review of every decision the player made in it;
   * each may answer false when it could not. `failure` is why the last press
   * on these buttons that failed could not be done, said in a line after
   * them: empty while there is nothing to say, and null where the page says
   * such failures elsewhere (AgentWatch). `blocked` says that none of the
   * buttons can do anything, another window having taken the match on (App):
   * they cannot be pressed, and the same line says what to do instead.
   * `playerLabel` is what the row the
   * engine marks as `you` is called: the person playing, or in Watch the
   * agent being followed. `again` is what its first button is called, which
   * a guided game calls otherwise. `heading` is bound so that focus can go to
   * it as the game ends: the last hand's Next hand, which goes as it brings
   * the standings, hands focus on to it (App, AgentWatch, GuidedPlay).
   */
  let { standings = [], onagain, onsave, onreview, failure = null, blocked = false, playerLabel = 'You', again = 'Play again', heading = $bindable(null) } = $props();

  let yours = $derived(standings.find((row) => row.you));

  // A press that could not be done answers false: the buttons stay as they
  // were, the pressed one with focus, and the line after them says why
  // (failure). The buttons and the line are brought into view, by as little
  // movement as will show them, clear of the game's bar and the result's
  // chip: on a phone the line may fall under the chip or below the screen,
  // and the press may have come from beneath the result's sheet, which steps
  // aside for it (App).
  let buttons = $state(null);
  function done(answer) {
    if (answer === false) void tick().then(() => buttons?.scrollIntoView({ block: 'nearest' }));
  }
  // A button that has focus as another window takes the match on is
  // disabled under it, and focus would fall to the page: it goes on to the
  // line that says to reload, as the result's does (ScoreScreen).
  let failureLine = $state(null);
  $effect.pre(() => {
    if (blocked && untrack(() => buttons)?.contains(document.activeElement)) void tick().then(() => failureLine?.focus());
  });
</script>

<section class="standings" aria-label="final standings">
  <h2 tabindex="-1" bind:this={heading}>
    {#if yours}
      {playerLabel} finished {placeLabel(yours).toLowerCase()}
    {:else}
      The game is over
    {/if}
  </h2>

  <table>
    <thead>
      <tr>
        <th scope="col">Place</th>
        <th scope="col">Seat</th>
        <th scope="col" class="number">Points</th>
        <th
          scope="col"
          class="number"
          title="The winner bonus for the place, and any riichi bets still on the table, which go to the leader"
        >
          Bonus
        </th>
        <th scope="col" class="number">Result</th>
      </tr>
    </thead>
    <tbody>
      {#each standings as row (row.player)}
        <tr class:you={row.you}>
          <td>{placeLabel(row)}</td>
          <td>{row.you ? playerLabel : NAMES[row.seat]}</td>
          <td class="number">{points(row.score)}</td>
          <td class="number" class:up={row.uma > 0} class:down={row.uma < 0}>
            {signed(row.uma)}
          </td>
          <td class="number" class:up={row.total > 0} class:down={row.total < 0}>
            {signed(row.total)}
          </td>
        </tr>
      {/each}
    </tbody>
  </table>

  <div class="buttons" bind:this={buttons}>
    <button class="primary" disabled={blocked} onclick={onagain}>{again}</button>
    {#if onreview}<button class="quiet" data-review-game disabled={blocked} onclick={() => done(onreview())}>Review whole game</button>{/if}
    {#if onsave}<button class="quiet" data-save-game disabled={blocked} onclick={() => done(onsave())} title="Every hand of this game from East 1 as one mjai event log, which replayers and other riichi programs read">Save whole game</button>{/if}
    <!-- Why a press on these buttons could not be done, said where the
         player pressed one. A screen reader hears a status line only once it
         knows it, so the line waits here, empty and out of sight, from the
         moment the standings appear. -->
    {#if failure !== null}<p class="standings-failure" class:visually-hidden={!failure} data-standings-failure role="status" tabindex="-1" bind:this={failureLine}>{failure}</p>{/if}
  </div>
</section>

<style>
  .standings {
    display: grid;
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
    gap: 14px;
    padding: 16px 18px;
    border-radius: 12px;
    background: rgba(0, 0, 0, 0.32);
    border: 1px solid rgba(216, 161, 42, 0.4);
    justify-items: start;
    min-width: 0;
    overflow-x: auto;
  }

  h2 {
    margin: 0;
    font-size: 1.2rem;
    font-weight: 600;
  }

  /* The heading takes focus as the game ends, and a press by keyboard, the
     only press that moves the page to it, scrolls to it with as little
     movement as will show it and the focus ring drawn just outside it (App).
     So it lands a ring's width and a little from the edge of the screen,
     below the game's bar where that stays at the top of the screen
     (AppSettings), and on a phone clear of the result's chip at the foot of
     the screen (ScoreScreen). */
  h2:focus { outline: none; }
  h2:focus-visible { outline: 3px solid var(--gold); outline-offset: 2px; }
  h2 { scroll-margin: 8px 0; }
  @media (max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    h2 { scroll-margin-top: 72px; }
  }
  @media (max-width: 760.98px) {
    h2 { scroll-margin-bottom: calc(72px + env(safe-area-inset-bottom, 0px)); }
  }

  table {
    border-collapse: collapse;
    font-variant-numeric: tabular-nums;
    font-size: 0.92rem;
  }

  th {
    text-align: left;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    opacity: 0.65;
    font-weight: 600;
    padding: 0 18px 4px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.16);
  }

  td {
    padding: 4px 18px 4px 0;
  }

  .number {
    text-align: right;
  }

  .you td {
    font-weight: 600;
  }

  .you {
    color: var(--gold-text);
  }

  .up {
    color: #7fd1a0;
  }

  .down {
    color: var(--warning-text);
  }

  /* Keep all five columns visible on phones; scrolling the whole panel hid
     the result column even when the document itself had no overflow. A column
     takes the room its longest number needs, and larger text stops growing
     where the five would no longer fit, in a wide font such as Verdana or
     DejaVu Sans too: a digit cut off is another amount. */
  @media (max-width: 600px) {
    .standings { padding: 12px 10px; container-type: inline-size; }
    table { width: 100%; max-width: 100%; font-size: .82rem; font-size: min(.82rem, 4.7cqi); }
    th { font-size: .62rem; font-size: min(.62rem, 3.8cqi); letter-spacing: .02em; }
    th, td { padding-right: 4px; }
    th:last-child, td:last-child { padding-right: 0; }
    .number { min-width: 0; white-space: nowrap; }
  }

  .buttons {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    max-width: 100%;
  }

  /* A row of its own below the buttons. Not called .failure, which names
     the page's recovery section. */
  .standings-failure {
    flex-basis: 100%;
    margin: 0;
    font-size: 0.82rem;
  }

  /* When a press fails, the buttons and the line that says why are brought
     into view with as little movement as will show them, a little from the
     edge of the screen, as the heading is: below the game's bar where that
     stays at the top of the screen, and on a phone clear of the result's chip
     at the foot of the screen. */
  .buttons { scroll-margin: 8px 0; }
  @media (max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    .buttons { scroll-margin-top: 72px; }
  }
  @media (max-width: 760.98px) {
    .buttons { scroll-margin-bottom: calc(72px + env(safe-area-inset-bottom, 0px)); }
  }

  button {
    min-height: 44px;
    max-width: 100%;
    padding: 8px 18px;
    border-radius: 999px;
    border: 1px solid var(--button-accent);
    background: var(--button-accent);
    color: var(--button-text);
    font-weight: 600;
    cursor: pointer;
  }

  button.quiet {
    border-color: rgba(255, 255, 255, 0.25);
    background: transparent;
    color: inherit;
    font-weight: 500;
  }

  /* One that cannot be pressed is drawn as the app's other controls draw
     theirs (controls.css). */
  button:disabled {
    opacity: 0.55;
    cursor: default;
  }
</style>
