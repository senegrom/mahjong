<script>
  import { onDestroy, tick } from 'svelte';
  import { Game } from '../wasm/riichi.js';
  import { analyzePolicy } from './policy.js';
  import { AGENTS, agentName, evaluateAgent, isTrained } from './agents.js';
  import { pressedMove } from './action-weights.js';
  import { SEAT_NAMES } from './tiles.js';
  import { WatchSession } from './watch-session.js';
  import AgentWeights from './AgentWeights.svelte';
  import AgentSelect from './AgentSelect.svelte';
  import Tile from './Tile.svelte';
  import HandTile from './HandTile.svelte';
  import { analyzeDiscards, endsGame, heldSafeCount, land, points, pressedByKeyboard, shapeWords, unseenTileCounts, waitingNote, waitsLeft } from './ui.js';
  import Discards from './Discards.svelte';
  import Melds from './Melds.svelte';
  import ScoreScreen from './ScoreScreen.svelte';
  import Standings from './Standings.svelte';
  import { finishedHands, gameFileName, playerNames, saveLogFile } from './game-log.js';

  // onchip is the result's word to the page that its chip shows (ScoreScreen).
  let { trainedAvailable, hints = true, offline = null, workerNote = '', held = false, onchip = null } = $props();
  // Trained at every seat by default, the followed one and the three it plays
  // against. Club stands in only while the network cannot be had.
  let lineup = $state(['club', 'club', 'club', 'club']);
  let watch = $state.raw(null);
  let view = $state(null);
  // Retain the session's exact decision identity while a confirmation is open.
  let analysis = $state.raw(null);
  let busy = $state(false);
  let failure = $state('');
  let auto = $state(false);
  let holdAtHandEnd = $state(true);
  let waiting = $state(false);
  let showWeights = $state(true);
  let speed = $state(1400);
  let standings = $state(null);
  // The hands laid open at an exhaustive draw, which the result shows.
  let tenpaiHands = $state.raw([]);
  // Who paid each win of the hand just ended, for the result to say.
  let winPayers = $state.raw([]);
  // The final standings' heading, which takes focus as the game ends, and
  // whether the keyboard sent it there, for the result to step aside for it.
  let standingsHeading = $state(null);
  let standingsFocused = $state(false);
  let log = $state([]);
  // How many hands the game's log holds: the finished ones only.
  let loggedHands = $state(0);
  let fileNote = $state('');
  // Whether the table's setup is open: until a game starts, then as the
  // watcher leaves it. Set from the game instead (`open={!view}`), Svelte set
  // it again at every move, so it shut under a watcher choosing the next
  // game's agents while this one played on.
  let setupOpen = $state(true);
  let configured = false;
  const positions = ['Followed agent', 'Right', 'Opposite', 'Left'];
  let recommendedTile = $derived(!busy && ['discard', 'riichi'].includes(analysis?.choice.kind) ? analysis.choice.tile : null);
  let discardChoices = $derived(new Map((analysis?.choices ?? []).filter(choice => choice.kind === 'discard').map(choice => [choice.tile, choice])));
  let discardHints = $derived(hints && analysis && view?.phase === 'act' && view.seats[0].turn && !busy && !failure && !watch?.closed
    ? analyzeDiscards(watch.match.engine, [...discardChoices.values()]) : new Map());
  let shownDora = $derived(hints ? view?.dora_types ?? [] : []);
  let remainingByTile = $derived(hints && view ? unseenTileCounts(view) : new Map());
  let safeCount = $derived(heldSafeCount(view));
  let recommendedHint = $derived(recommendedTile ? discardHints.get(recommendedTile) : null);
  let displayWaits = $derived(recommendedHint?.waits ?? view?.waits ?? []);
  let displayLeft = $derived(recommendedHint?.waits_left ?? waitsLeft(view, remainingByTile));
  let hintShanten = $derived(recommendedHint?.shanten ?? view?.shanten);
  // A Trained seat may be waiting for the network's first download.
  let download = $derived(watch?.lineup.some(isTrained) ? waitingNote(workerNote, offline, { held }) : '');
  $effect(() => {
    if (!configured) {
      // Availability may arrive after selected-set startup. Keep an untouched
      // draft provisional, but freeze it on explicit edits or Start watching.
      if (trainedAvailable) configured = true;
      lineup = Array(4).fill(trainedAvailable ? 'full' : 'club');
    }
  });
  // A hand's end moves the page down to its result, where that is no sheet
  // (ScoreScreen). Once the next one is dealt, or a new game, and the agents
  // have moved up to the first choice, the controls come back into view with
  // the round and the followed hand under them, by the shortest scroll, and by
  // none where they are there already.
  let controlsRow = $state(null);
  let dealt = false;
  async function showTable() {
    await tick();
    controlsRow?.scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  }
  function update(owner) {
    if (watch !== owner) return;
    if (view?.phase === 'over' && owner.match.view.phase !== 'over') dealt = true;
    view = owner.match.view;
    analysis = owner.analysis;
    busy = owner.busy;
    failure = owner.failure || owner.match.failure;
    auto = owner.autoplay;
    waiting = owner.waitingOnHandEnd;
    log = owner.match.events;
    standings = owner.match.over ? owner.match.engine.standings() : null;
    tenpaiHands = view.phase === 'over' ? owner.match.tenpaiHands : [];
    winPayers = view.phase === 'over' ? owner.match.winPayers : [];
    loggedHands = owner.match.engine.game_log_hands();
    if (dealt && !busy) { dealt = false; void showTable(); }
  }
  // The whole game from East 1, as Play saves it. The engine leaves out a
  // hand still being played, whose deal would show every seat's tiles.
  function saveGame() {
    const owner = watch;
    if (!owner || owner.closed || !view) return;
    try {
      const labels = owner.lineup.map((agent, index) => `${positions[index]} (${AGENTS[agent]})`);
      saveLogFile(gameFileName(), owner.match.engine.game_log(playerNames(view, labels)));
      fileNote = '';
    } catch { fileNote = 'The game could not be saved to a file. The watched game is unchanged.'; }
  }
  function start() {
    configured = true;
    setupOpen = false;
    fileNote = '';
    standingsFocused = false;
    watch?.dispose();
    // A Trained seat plays as Play's opponents do, asked again of the renamed
    // game where it hesitates (MatchSession.trainedMove).
    watch = new WatchSession(Game, Date.now() % 2 ** 31, lineup, {
      ai: (planes, mask, signal) => analyzePolicy(planes, mask, signal),
      evaluate: evaluateAgent, onChange: update, delay: speed,
    });
    watch.autoplay = auto;
    watch.pauseAtHandEnd = holdAtHandEnd;
    void watch.prepare();
  }
  // When the network cannot be loaded (offline before its download, too
  // little memory, a failed download), watch the same table with Club in
  // every Trained seat. A watched game cannot change agents midway, so this
  // deals a new one.
  function watchWithClub() {
    lineup = (watch?.lineup ?? lineup).map(agent => isTrained(agent) ? 'club' : agent);
    start();
  }
  // The controls' button plays the followed agent's choice or, at a hand's
  // end, deals the next hand, as the result's Next hand does. On the last
  // hand Next hand brings the standings in place of another deal: the
  // result's button goes for the Final hand caption and the controls' can no
  // longer be pressed, so focus goes on to the standings' heading, which
  // says where the followed agent finished, rather than to the page (land),
  // as in Play. Only a keyboard's press moves the page to show the heading:
  // that player follows focus, and is shown a ring there. A mouse's or a
  // finger's press is shown no ring, and the page is left as the browser
  // leaves it when the standings come in (pressedByKeyboard). On a phone the
  // result is a sheet over the standings, which steps aside for a keyboard's
  // press, so that focus is not hidden under it; a tap leaves it up.
  async function play(event) {
    const owner = watch, byKeyboard = pressedByKeyboard(event);
    if (!owner || !await owner.step() || watch !== owner || !owner.match.over) return;
    standingsFocused = byKeyboard;
    await tick();
    land(standingsHeading, byKeyboard);
  }
  function chooseAlternative(choice) {
    const owner = watch, expected = analysis;
    if (!choice || !owner || busy || !expected || owner.analysis !== expected) return;
    const resume = owner.autoplay;
    owner.setAutoplay(false);
    const accepted = confirm(`Play "${choice.label}" for the followed agent?`);
    if (watch !== owner || owner.closed || owner.analysis !== expected) return;
    if (accepted) void owner.choose(choice, expected);
    owner.setAutoplay(resume);
  }
  onDestroy(() => watch?.dispose());
</script>

<section class="agent-watch" aria-label="Agent watch">
  <div class="watch-heading"><h2>Agent watch</h2><span>Follow one seat through a full game.</span></div>
  <details bind:open={setupOpen} class="watch-setup">
    <summary>Agents at the table{#if watch} · following {agentName(watch.lineup[0])}{/if}</summary>
    <div class="agent-fields">
      {#each positions as position, index (index)}
        <label>{position}<AgentSelect bind:value={lineup[index]} {trainedAvailable} label={position} onchange={() => configured = true} /></label>
      {/each}
    </div>
    <button class="primary" onclick={start}>{view ? 'Start a new watched game' : 'Start watching'}</button>
  </details>
  <div class="watch-controls" bind:this={controlsRow}>
    <label><input type="checkbox" checked={auto} onchange={event => { auto = event.currentTarget.checked; watch?.setAutoplay(auto); }} /> Auto play</label>
    <label><input type="checkbox" checked={holdAtHandEnd} onchange={event => { holdAtHandEnd = event.currentTarget.checked; watch?.setPauseAtHandEnd(holdAtHandEnd); }} /> Wait at the end of a hand</label>
    <label><input type="checkbox" bind:checked={showWeights} /> Show choice weights</label>
    <label>Pace<select value={speed} onchange={event => { speed = Number(event.currentTarget.value); if (watch) { watch.delay = speed; watch.schedule(); } }} aria-label="Watch pace"><option value={700}>Fast</option><option value={1400}>Normal</option><option value={3000}>Slow</option></select></label>
    {#if view}<button onclick={play} disabled={busy || Boolean(standings)}>{view.phase === 'over' ? 'Next hand' : 'Play this choice'}</button>{/if}
    {#if view}<button data-save-game onclick={saveGame} disabled={!loggedHands}
      title="Every finished hand of this game from East 1 as one mjai log. The hand being played is left out until it ends.">{standings ? 'Save whole game' : loggedHands ? `Save game so far (${finishedHands(loggedHands)})` : 'No hand has finished yet'}</button>{/if}
  </div>
  {#if failure}<div role="alert">{failure} <button disabled={busy} onclick={() => watch.prepare()}>Retry agent</button>
    {#if watch?.lineup.some(isTrained)}<button data-watch-club disabled={busy} onclick={watchWithClub}>Watch with Club instead</button>{/if}</div>{/if}
  {#if fileNote}<p role="status">{fileNote}</p>{/if}
  {#if view}
    <div class="watch-round"><strong>{view.round} {view.kyoku}</strong><span>{view.wall} tiles left · {view.counters} honba · {view.riichi_sticks} riichi sticks</span><span class="tiles" role="group" aria-label="dora indicators" title="Dora indicators">{#each view.dora_indicators as tile, index (index)}<Tile {tile} size="tiny" />{/each}</span></div>
    <div class="watch-table">
      {#each view.seats as seat, index (index)}
        <section class:followed={index === 0} class:turn={seat.turn}>
          <header><strong>{index === 0 ? 'Following' : positions[index]} · {SEAT_NAMES[seat.seat]}</strong><span>{agentName(watch.lineup[index])} · {points(seat.score)}{seat.riichi ? ' · Riichi' : ''}</span></header>
          {#if index === 0}
            <div class="tiles hand" role="group" aria-label="Followed agent hand">
              {#each [...seat.hand, ...(seat.drawn ? [seat.drawn] : [])] as tile, slot (slot)}
                <HandTile {tile} size="small" handIndex={slot} drawn={Boolean(seat.drawn) && slot === seat.hand.length}
                  onclick={() => chooseAlternative(pressedMove(analysis, tile))} disabled={busy || !discardChoices.has(tile)} muted={view.phase === 'over'}
                  selected={Boolean(recommendedTile && tile === recommendedTile && (seat.drawn === recommendedTile ? slot === seat.hand.length : slot === seat.hand.indexOf(recommendedTile)))}
                  discardShanten={discardHints.get(tile)?.shanten ?? null} remaining={remainingByTile.get(tile) ?? null} showRemaining={hints}
                  safe={hints && view.phase !== 'over' && view.safe.includes(tile)} dora={shownDora.includes(tile)} />
              {/each}
            </div>
            {#if hints}
              <div class="hand-hints">
                <span>{#if recommendedHint}After the recommended discard:{' '}{/if}{shapeWords(hintShanten)}</span>
                {#if displayWaits.length}<span class="waits">Waiting on {#each displayWaits as tile, slot (slot)}<span class="wait"><Tile {tile} size="tiny" dora={shownDora.includes(tile)} /><span role="img" aria-label={`${displayLeft[slot]} unseen`}>{displayLeft[slot]}</span></span>{/each}</span>{/if}
                {#if view.dora.length}<span>{view.dora.length} dora han in hand</span>{/if}
                {#if safeCount}<span>{safeCount} held tile{safeCount === 1 ? '' : 's'} safe against declared riichi</span>{/if}
                {#if view.furiten}<span>Furiten — self-draw wins only</span>{/if}
              </div>
            {/if}
          {/if}
          <Discards discards={seat.discards} compact={index !== 0} dora={shownDora} />
          {#if seat.melds.length}<Melds melds={seat.melds} size="small" dora={shownDora} />{/if}
        </section>
      {/each}
    </div>
    {#if busy}<p role="status">The agents are thinking…{download ? ` ${download}` : ''}</p>
    {:else if waiting}<p role="status">The hand is over. Auto play is waiting; deal the next hand when you have read it.</p>
    {:else if analysis && !showWeights}<p role="status">{auto ? 'Auto play is running.' : 'Paused before the followed agent’s next choice.'}</p>{/if}
    {#if showWeights}<AgentWeights {analysis} onchoose={chooseAlternative} disabled={busy || Boolean(standings)} dora={shownDora} />{/if}
    <!-- The first seat is the followed agent, not the person watching. -->
    {#if standings}<Standings {standings} onagain={start} onsave={saveGame} playerLabel={positions[0]} bind:heading={standingsHeading} />{/if}
    {#if view.phase === 'over' && view.outcome}
      <ScoreScreen outcome={view.outcome} seats={view.seats} {tenpaiHands} {winPayers} lastHand={endsGame(view)} finalHand={Boolean(standings)} {busy} {hints} dora={shownDora}
        bets={view.riichi_sticks ?? 0} playerLabel={positions[0]} onnext={play} ongame={saveGame} {standingsFocused} {onchip} />
    {/if}
    <details><summary>Hand history · {log.length} events</summary>{#each log as line, index (index)}<p class="log-line">{line}</p>{/each}</details>
  {/if}
</section>

<style>
  .agent-watch { display: grid; gap: 14px; grid-column: 1 / -1; }
  .watch-heading, .watch-controls, .watch-round { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 20px; }
  /* Where the game's bar stays at the top of the screen (AppSettings). */
  @media (max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    .watch-controls { scroll-margin-top: 72px; }
  }
  h2 { font-size: 1.15rem; margin: 0; }
  /* On the bare felt: at .7 it was 3.75 to 1 in the light theme, .9 is 4.7
     on the lightest felt there is. */
  .watch-heading > span { font-size: .85rem; opacity: .9; }
  .watch-setup { padding: 12px; background: #0003; border-radius: 12px; }
  /* What a finger presses is 44 px tall: a summary, its words in the middle,
     and a tick box's label. */
  summary { cursor: pointer; min-height: 44px; padding-block: 11px; }
  .agent-fields { display: grid; grid-template-columns: repeat(auto-fit,minmax(145px,1fr)); gap: 12px; margin: 8px 0 16px; }
  .agent-fields label { display: grid; gap: 6px; font-size: .8rem; }
  .watch-controls label { display: flex; align-items: center; gap: 6px; font-size: .82rem; min-height: 44px; }
  input[type=checkbox] { width: 20px; height: 20px; accent-color: var(--gold); }
  /* The seats' selects are AgentSelect's, which these reach by their place. */
  select, .agent-fields :global(select), button { min-height: 44px; color: inherit; background: #0004; border: 1px solid #ffffff55; border-radius: 8px; padding: 8px 12px; font: inherit; }
  select, .agent-fields :global(select) { max-width: 100%; }
  option, .agent-fields :global(option) { background: #17241f; color: var(--ivory); }
  button { cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
  .primary { background: var(--button-accent); color: var(--button-text); }
  .watch-round { font-size: .82rem; text-transform: capitalize; }
  .watch-table { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: 12px; }
  .watch-table section { min-width: 0; padding: 10px; border-radius: 10px; border: 1px solid #ffffff22; background: #0003; }
  .watch-table .followed { grid-column: 1 / -1; border-color: #d8a12a88; }
  .watch-table .turn { box-shadow: inset 0 2px var(--gold); }
  .watch-table section :global(.pool + .melds) { margin-block-start: 8px; }
  header { display: flex; flex-wrap: wrap; gap: 5px 14px; font-size: .82rem; margin-bottom: 12px; }
  header > span { opacity: .8; }
  .tiles { display: flex; align-items: end; flex-wrap: wrap; gap: 5px; }
  .hand { margin-bottom: 12px; }
  .hand :global(.hand-tile[data-hand-drawn=true]) { margin-left: 10px; }
  .hand-hints { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; font-size: .78rem; margin: 8px 0 14px; }
  .waits, .wait { display: inline-flex; align-items: center; gap: 5px; }
  .log-line { margin: 4px 0; font-size: .8rem; }
  @media (max-width: 640px) { .watch-table { grid-template-columns: 1fr; } .watch-table section { grid-column: 1; } .hand { --tile-width: 42px; } }
</style>