<script>
  import { onDestroy, tick } from 'svelte';
  import { Game } from '../wasm/riichi.js';
  import { analyzePolicy } from './policy.js';
  import { AGENTS, agentName, evaluateAgent, isTrained } from './agents.js';
  import { pressedMove } from './action-weights.js';
  import { SEAT_NAMES, tileWords } from './tiles.js';
  import { WatchSession } from './watch-session.js';
  import AgentWeights from './AgentWeights.svelte';
  import AgentSelect from './AgentSelect.svelte';
  import Tile from './Tile.svelte';
  import HandTile from './HandTile.svelte';
  import { RESULT_SHEET, analyzeDiscards, endsGame, handDistance, heldSafeCount, isFuriten, land, partedNote, points, pressedByKeyboard, quadOnOffer, repeatedClick, shapeWords, unseenTileCounts, waitingNote, waitsLeft } from './ui.js';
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
  // The final standings' heading, which takes focus as the game ends.
  let standingsHeading = $state(null);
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
  let remainingByTile = $derived(hints && view ? unseenTileCounts(view, tenpaiHands) : new Map());
  let safeCount = $derived(heldSafeCount(view));
  let recommendedHint = $derived(recommendedTile ? discardHints.get(recommendedTile) : null);
  let displayWaits = $derived(recommendedHint?.waits ?? view?.waits ?? []);
  let displayLeft = $derived(recommendedHint?.waits_left ?? waitsLeft(view, remainingByTile));
  let hintShanten = $derived(view && handDistance(view, discardHints, recommendedHint));
  // A Trained seat may be waiting for the network's first download.
  let download = $derived(watch?.lineup.some(isTrained) ? waitingNote(workerNote, offline, { held }) : '');
  // What the watch is doing, said under its controls, where a phone shows it
  // too. Auto play says nothing between two moves, which its ticked box does.
  // How far a download has got is drawn beside the words, not in them: a
  // status line is read out at every change (partedNote).
  let waitingFor = $derived(partedNote(busy ? download : ''));
  let said = $derived(busy ? `The agents are thinking…${waitingFor.words ? ` ${waitingFor.words}` : ''}`
    : waiting ? 'The hand is over. Auto play is waiting.' : analysis && !auto ? 'Paused before the followed agent’s next choice.' : '');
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
  // As the game ends, the standings come in between the table and the last
  // hand's result, a sheet over them on a phone, which steps aside
  // (ScoreScreen). Whoever watches is shown them: focus goes to their
  // heading, as in Play, and the page with it, however the game ended: by
  // the result's Next hand, by the controls' or by Auto play with no press at
  // all. The heading goes to the top of the screen, for the places to be on
  // it; only a press on the result itself, where that is no sheet and they
  // come in just above it, moves the page by no more than shows it. A watcher
  // who is choosing the next game's agents is left to it.
  let ended = false, onResult = false;
  async function showPlaces(block) {
    await tick();
    if (setupOpen && document.activeElement?.closest('.watch-setup')) return;
    land(standingsHeading, true, block);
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
    if (owner.match.over && !standings) ended = true;
    standings = owner.match.over ? owner.match.engine.standings() : null;
    tenpaiHands = view.phase === 'over' ? owner.match.tenpaiHands : [];
    winPayers = view.phase === 'over' ? owner.match.winPayers : [];
    loggedHands = owner.match.engine.game_log_hands();
    if (dealt && !busy) { dealt = false; void showTable(); }
    if (ended && !busy) { ended = false; void showPlaces(onResult && !matchMedia(RESULT_SHEET).matches ? 'nearest' : 'start'); }
  }
  // The controls' button plays the next choice, move after move, so a
  // keyboard's press leaves focus on it: it can be focused while the agents
  // think, and its presses are let go meanwhile (play). A press on a button
  // that goes or is disabled as it acts, Start watching, a move chosen by
  // hand, Retry agent, the result's Next hand and Play again, hands focus on
  // to it, rather than dropping it to the page. The page goes along (`show`),
  // since the button is far above the list of weights and the standings; not
  // from its own press, over which the watcher may be reading the weights,
  // nor from the result's, which brings the page to the next hand or to the
  // standings itself (showTable, showPlaces).
  let nextButton = $state(null);
  async function toNextButton(event, show = true) {
    if (!pressedByKeyboard(event)) return;
    await tick();
    land(nextButton, show);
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
  // Whether the game on the table may end, for another mode (App) or a new
  // one. Nothing keeps it, so once something has been played it is asked.
  export function mayEnd() { return !watch?.match.progressed || confirm('End this watched game?'); }
  function start(event, agents = lineup) {
    if (!mayEnd()) return;
    lineup = agents;
    configured = true;
    setupOpen = false;
    fileNote = '';
    watch?.dispose();
    // A Trained seat plays as Play's opponents do, asked again of the renamed
    // game where it hesitates (MatchSession.trainedMove).
    watch = new WatchSession(Game, Date.now() % 2 ** 31, lineup, {
      ai: (planes, mask, signal) => analyzePolicy(planes, mask, signal),
      evaluate: evaluateAgent, onChange: update, delay: speed,
    });
    watch.autoplay = auto;
    watch.pauseAtHandEnd = holdAtHandEnd;
    const answered = watch.prepare();
    void toNextButton(event);
    return answered;
  }
  // When the network cannot be loaded (offline before its download, too
  // little memory, a failed download), watch the same table with Club in
  // every Trained seat. A watched game cannot change agents midway, so this
  // deals a new one.
  function watchWithClub(event) {
    return start(event, (watch?.lineup ?? lineup).map(agent => isTrained(agent) ? 'club' : agent));
  }
  function retry(event) {
    const answered = watch.prepare();
    void toNextButton(event);
    return answered;
  }
  // The two ways on beside a failure go with it as they are pressed, and hand
  // focus on (toNextButton). Where an agent fails again, the new failure's
  // first button takes it from there.
  let failureRow = $state(null);
  async function goOn(event, act) {
    const answered = act(event), owner = watch;
    await answered;
    await tick();
    if (pressedByKeyboard(event) && watch === owner && [document.body, nextButton].includes(document.activeElement)) failureRow?.querySelector('button')?.focus();
  }
  // The controls' button plays the followed agent's choice or, at a hand's
  // end, deals the next hand, as the result's Next hand does. On the last
  // hand Next hand brings the standings in place of another deal (showPlaces).
  async function play(event) {
    const owner = watch;
    if (!owner || owner.busy) return;
    onResult = Boolean(event.target.closest('.screen'));
    void toNextButton(event, false);
    await owner.step();
    onResult = false;
  }
  function chooseAlternative(choice, event) {
    const owner = watch, expected = analysis;
    // The second press of a double click on the result's Next hand lands on the
    // next hand's choices, which come where that button was.
    if (!choice || !owner || busy || !expected || owner.analysis !== expected || repeatedClick(event)) return;
    const resume = owner.autoplay;
    owner.setAutoplay(false);
    const accepted = confirm(`Play "${choice.label}" for the followed agent?`);
    if (watch !== owner || owner.closed || owner.analysis !== expected) return;
    if (accepted) { void owner.choose(choice, expected); void toNextButton(event); }
    owner.setAutoplay(resume);
  }
  onDestroy(() => watch?.dispose());
</script>

<section class="agent-watch" aria-label="Agent watch">
  <!-- The move advised, for a screen reader, while the watch waits for its
       watcher: Auto play would talk over every move. -->
  <p class="visually-hidden" role="status">{analysis && !busy && !auto ? `Next choice: ${analysis.choice.label}.` : ''}</p>
  <div class="watch-heading"><h2>Agent watch</h2><span>Follow one seat through a full game.</span></div>
  <details bind:open={setupOpen} class="watch-setup">
    <summary>Agents at the table{#if watch}{' '}· following {agentName(watch.lineup[0])}{/if}</summary>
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
    {#if view}<button bind:this={nextButton} onclick={play} disabled={Boolean(standings)} aria-disabled={busy}>{view.phase === 'over' ? 'Next hand' : 'Play this choice'}</button>{/if}
    {#if view}<button data-save-game onclick={saveGame} disabled={!loggedHands}
      title="Every finished hand of this game from East 1 as one mjai log. The hand being played is left out until it ends.">{standings ? 'Save whole game' : `Save game so far${loggedHands ? ` (${finishedHands(loggedHands)})` : ''}`}</button>{/if}
  </div>
  {#if view}<p class="watch-said"><span role="status">{said}</span>{#if waitingFor.figure}{' '}<span data-figure>{waitingFor.figure}</span>{/if}</p>{/if}
  {#if failure}<div role="alert" bind:this={failureRow}>{failure} <button disabled={busy} onclick={press => goOn(press, retry)}>Retry agent</button>
    {#if watch?.lineup.some(isTrained)}<button data-watch-club disabled={busy} onclick={press => goOn(press, watchWithClub)}>Watch with Club instead</button>{/if}</div>{/if}
  {#if fileNote}<p role="status">{fileNote}</p>{/if}
  {#if view}
    <div class="watch-round"><strong>{SEAT_NAMES[view.round]} {view.kyoku}</strong><span>{view.wall} tile{view.wall === 1 ? '' : 's'} left · {view.counters} honba · {view.riichi_sticks} riichi bet{view.riichi_sticks === 1 ? '' : 's'}</span><span class="tiles">Dora indicators <span class="tiles" role="group" aria-label="dora indicators">{#each view.dora_indicators as tile, index (index)}<Tile {tile} size="tiny" />{/each}</span></span></div>
    <div class="watch-table">
      {#each view.seats as seat, index (index)}
        <section class:followed={index === 0} class:turn={seat.turn}>
          <header><strong>{index === 0 ? 'Following' : positions[index]} · {SEAT_NAMES[seat.seat]}</strong><span>{agentName(watch.lineup[index])} · {points(seat.score)}{seat.riichi ? ' · Riichi' : ''}</span></header>
          {#if index === 0}
            <div class="tiles hand" role="group" aria-label="Followed agent hand">
              {#each [...seat.hand, ...(seat.drawn ? [seat.drawn] : [])] as tile, slot (slot)}
                <HandTile {tile} size="small" handIndex={slot} drawn={Boolean(seat.drawn) && slot === seat.hand.length}
                  onclick={(_, press) => chooseAlternative(pressedMove(analysis, tile), press)} disabled={busy || !discardChoices.has(tile)} muted={view.phase === 'over'}
                  selected={Boolean(recommendedTile && tile === recommendedTile && (seat.drawn === recommendedTile ? slot === seat.hand.length : slot === seat.hand.indexOf(recommendedTile)))}
                  discardShanten={discardHints.get(tile)?.shanten ?? null} remaining={remainingByTile.get(tile) ?? null} showRemaining={hints}
                  safe={hints && view.phase !== 'over' && view.safe.includes(tile)} dora={shownDora.includes(tile)} />
              {/each}
            </div>
            {#if hints}
              <div class="hand-hints">
                <span>{#if recommendedHint}After the recommended discard:{' '}{/if}{shapeWords(hintShanten)}</span>
                {#if displayWaits.length && hintShanten >= 0}<span class="waits">Waiting on {#each displayWaits as tile, slot (slot)}<span class="wait"><Tile {tile} size="tiny" dora={shownDora.includes(tile)} /><span class:none={displayLeft[slot] === 0} role="img" aria-label={`${displayLeft[slot]} unseen`}>{displayLeft[slot]}</span></span>{/each}</span>{/if}
                {#if view.dora.length}<span>{view.dora.length} dora han in hand</span>{/if}
                {#if safeCount}<span>{safeCount} held tile{safeCount === 1 ? '' : 's'} safe against declared riichi</span>{/if}
                {#if isFuriten(view) && view.phase !== 'over'}<span>Furiten · no ron</span>{/if}
              </div>
            {/if}
          {/if}
          <Discards discards={seat.discards} compact={index !== 0} dora={shownDora} />
          {#if seat.melds.length}<Melds melds={seat.melds} size="small" dora={shownDora} />{/if}
        </section>
      {/each}
    </div>
    <!-- The tile the followed agent answers, as Play says it with a call. -->
    {#if analysis && view.phase === 'call' && view.pending_discard}
      <p class="offered"><Tile tile={view.pending_discard} size="tiny" dora={shownDora.includes(view.pending_discard)} /> {SEAT_NAMES[view.pending_from]} {quadOnOffer(view) ? 'declared a kan of' : 'discarded'} the {tileWords(view.pending_discard)}</p>
    {/if}
    {#if showWeights}<AgentWeights {analysis} onchoose={chooseAlternative} disabled={busy || Boolean(standings)} dora={shownDora} />{/if}
    <!-- The first seat is the followed agent, not the person watching. -->
    {#if standings}<Standings {standings} onagain={start} onsave={saveGame} playerLabel={positions[0]} bind:heading={standingsHeading} />{/if}
    {#if view.phase === 'over' && view.outcome}
      <ScoreScreen outcome={view.outcome} seats={view.seats} {tenpaiHands} {winPayers} lastHand={endsGame(view)} finalHand={Boolean(standings)} {busy} {hints} dora={shownDora}
        bets={view.riichi_sticks ?? 0} playerLabel={positions[0]} onnext={play} ongame={saveGame}
        onstandings={() => land(standingsHeading, true, 'start')} choosing={setupOpen} passing={auto && !holdAtHandEnd} {onchip} />
    {/if}
    <details><summary>Hand history · {log.length} event{log.length === 1 ? '' : 's'}</summary>{#each log as line, index (index)}<p class="log-line">{line}</p>{/each}</details>
  {/if}
</section>

<style>
  .agent-watch { display: grid; gap: 14px; grid-column: 1 / -1; }
  .watch-heading, .watch-controls, .watch-round { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 20px; }
  /* The button that focus is handed on to comes in with its ring. */
  .watch-controls > button { scroll-margin-top: 8px; }
  /* Where the game's bar stays at the top of the screen (AppSettings). */
  @media (max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    .watch-controls, .watch-controls > button { scroll-margin-top: 72px; }
  }
  h2 { font-size: 1.15rem; margin: 0; }
  /* On the bare felt: at .7 it was 3.75 to 1 in the light theme, .9 is 4.7
     on the lightest felt there is. */
  .watch-heading > span { font-size: .85rem; opacity: .9; }
  .watch-setup { padding: 12px; background: #0003; border-radius: 12px; }
  /* What a finger presses is 44 px tall: a summary, its words in the middle,
     and a tick box's label. */
  summary { cursor: pointer; min-height: 44px; padding-block: 11px; }
  /* Four in a row, two on a phone, and one where a wide font or larger text
     leaves a menu no room for its words. */
  .agent-fields { display: flex; flex-wrap: wrap; gap: 12px; margin: 8px 0 16px; }
  .agent-fields label { display: grid; flex: 1 1 calc(50% - 6px); gap: 6px; font-size: .8rem; }
  @media (min-width: 680px) { .agent-fields label { flex-basis: 145px; } }
  .watch-controls label { display: flex; align-items: center; gap: 6px; font-size: .82rem; min-height: 44px; }
  input[type=checkbox] { width: 20px; height: 20px; accent-color: var(--gold); }
  /* The seats' selects are AgentSelect's, which these reach by their place. */
  select, .agent-fields :global(select), button { min-height: 44px; color: inherit; background: #0004; border: 1px solid #ffffff55; border-radius: 8px; padding: 8px 12px; font: inherit; }
  select, .agent-fields :global(select) { max-width: 100%; }
  option, .agent-fields :global(option) { background: #17241f; color: var(--ivory); }
  button { cursor: pointer; }
  button:disabled, button[aria-disabled=true] { opacity: .5; cursor: default; }
  .primary { background: var(--button-accent); color: var(--button-text); }
  /* Always there from a game's start, so that nothing below it moves as its
     words come and go. */
  .watch-said { margin: 0; min-height: 1.5em; font-size: .85rem; }
  .offered { display: flex; align-items: center; gap: 8px; margin: 0; font-size: .9rem; }
  .watch-round { font-size: .82rem; }
  .watch-round .tiles { align-items: center; }
  .watch-table { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: 12px; }
  /* The seats come in the order of play after the followed one, Right,
     Opposite and Left, and each stands on its own side, as at Play's table. */
  .watch-table section:nth-child(2) { grid-area: 2 / 3; }
  .watch-table section:nth-child(3) { grid-area: 2 / 2; }
  .watch-table section:nth-child(4) { grid-area: 2 / 1; }
  .watch-table section { min-width: 0; padding: 10px; border-radius: 10px; border: 1px solid #ffffff22; background: #0003; }
  .watch-table .followed { grid-column: 1 / -1; border-color: #d8a12a88; }
  .watch-table .turn { box-shadow: inset 0 2px var(--gold); }
  .watch-table section :global(.pool + .melds) { margin-block-start: 8px; }
  header { display: flex; flex-wrap: wrap; gap: 5px 14px; font-size: .82rem; margin-bottom: 12px; }
  header > span { opacity: .8; }
  .tiles { display: flex; align-items: end; flex-wrap: wrap; gap: 5px; }
  /* The recommended tile rises six pixels, and its ring three more: under the
     numbers of the row above. */
  .hand { margin-bottom: 12px; row-gap: 10px; }
  .hand :global(.hand-tile[data-hand-drawn=true]) { margin-left: 10px; }
  .hand-hints { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; font-size: .78rem; margin: 8px 0 14px; }
  .waits, .wait { display: inline-flex; align-items: center; gap: 5px; }
  .none { color: var(--warning-text); font-weight: 650; }
  .log-line { margin: 4px 0; font-size: .8rem; }
  @media (max-width: 640px) { .watch-table { grid-template-columns: 1fr; } .watch-table section:nth-child(n) { grid-area: auto; } .hand { --tile-width: 42px; } }
</style>