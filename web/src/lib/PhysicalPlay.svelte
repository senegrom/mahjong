<script>
  import { onMount, onDestroy, tick } from 'svelte';
  import { PhysicalAnalysis } from '../wasm/riichi.js';
  import { isTrained } from './agents.js';
  import { TableAdviser } from './table-adviser.js';
  import { addPastDiscard, analysisOf, emptyPosition, firstTurnsLeft, letGo, missingNumber, recordDraw, recordDiscard, recordChoice, withCount, withoutStaleDraw } from './physical-position.js';
  import { sameMove } from './action-weights.js';
  import { PhysicalStore } from './physical-store.js';
  import { TILE_TYPES, WINDS, tileWords } from './tiles.js';
  import { land, points, pressedByKeyboard, waitingNote, wheelMovesPage } from './ui.js';
  import TileEntry from './TileEntry.svelte';
  import Tile from './Tile.svelte';
  import AgentWeights from './AgentWeights.svelte';
  import AgentSelect from './AgentSelect.svelte';

  // `onwarning` is told why the table cannot be saved, for App to say so
  // before it loads a new version.
  let { trainedAvailable, storage, offline = null, workerNote = '', held = false, onwarning = null } = $props();
  let position = $state(emptyPosition());
  let agent = $state('club');
  // A Trained analysis may be waiting for the network's first download.
  let download = $derived(isTrained(agent) ? waitingNote(workerNote, offline, { held }) : '');
  let agentChosen = $state(false);
  let analysis = $state(null);
  let analyzedKey = '';
  let busy = $state(false);
  let failure = $state('');
  let recorded = $state(null);
  let saveWarning = $state('');
  let saveConflict = $state('');
  let unreadable = $state(false);
  let history = $state([]);
  // Consecutive keystrokes in one focused numeric field form one undo step.
  let numericEdit = null;
  let eventSeat = $state(0);
  let eventKind = $state('draw');
  // Which seats' panels are open, which is the player's to say. A saved table
  // opens on the analysed seat's alone, and a seat's panel opens as it becomes
  // the analysed one (below). Set from the table instead (`open={index ===
  // position.seat}`), Svelte set them again at every edit, so a panel opened
  // for another seat shut at the first key typed into it.
  let seatOpen = $state([true, false, false, false]);
  let openedSeat = 0;
  // The agent asked about the table, one question at a time (table-adviser.js).
  const adviser = new TableAdviser();
  let loaded = $state(false);
  let closed = false;
  let revision = '';
  let store;
  const createStore = () => new PhysicalStore(storage, navigator.locks, {
    onWarning: message => { if (!closed) { saveWarning = message; onwarning?.(message); } },
    onConflict: message => {
      if (closed) return;
      saveConflict = message; adviser.cancel(); busy = false; analysis = null;
    },
  });
  async function load() {
    if (closed) return;
    loaded = false;
    numericEdit = null;
    const saved = await store.read();
    if (closed) return;
    position = saved; unreadable = store.unreadable; saveConflict = ''; history = []; recorded = null; loaded = true;
    openedSeat = saved.seat;
    seatOpen = saved.players.map((_, index) => index === saved.seat);
  }
  // Reload saved table goes with the line it stands in: focus goes on to the
  // screen's heading, which the page moves to for a keyboard's press alone.
  let heading = $state(null);
  async function reload(press) {
    await load();
    await tick();
    if (!closed) land(heading, pressedByKeyboard(press));
  }
  onMount(() => {
    store = createStore();
    void load();
    const changed = event => store.changed(event);
    window.addEventListener('storage', changed);
    return () => window.removeEventListener('storage', changed);
  });
  // Selected-set startup can finish before the availability probe. Choose the
  // richer default when it arrives, but never replace an explicit adviser or
  // interrupt an analysis the user already started with Club.
  $effect(() => {
    if (!agentChosen && trainedAvailable) {
      agent = 'full';
      agentChosen = true;
    }
  });
  $effect(() => {
    const key = JSON.stringify(position) + agent;
    if (key !== revision) {
      revision = key; adviser.cancel(); busy = false;
      analysis = null; failure = '';
    }
    if (loaded && !unreadable && !saveConflict) void store.save(snapshot());
  });
  // Another seat analysed, by the selector, a recorded draw or Undo, opens
  // that seat's panel. No other change opens or folds one.
  $effect(() => {
    const seat = position.seat;
    if (seat !== openedSeat) { openedSeat = seat; seatOpen[seat] = true; }
  });
  const snapshot = () => JSON.parse(JSON.stringify(position));
  function edit(change, group = null) {
    if (closed || !loaded || saveConflict || unreadable) return false;
    const before = snapshot();
    const next = structuredClone(before);
    try {
      // A riichi the editor moved or took back keeps no draw of the turn it left.
      const result = withCount(withoutStaleDraw(before, change(next) ?? next));
      if (JSON.stringify(result) === JSON.stringify(before)) return true;
      if (group === null || group !== numericEdit) history = [...history.slice(-29), before];
      numericEdit = group;
      position = result;
      return true;
    } catch (error) { failure = error.message ?? String(error); return false; }
  }
  function editNumber(value, field, change) {
    // Keep Svelte's native number binding (including blank/partial input),
    // but store incomplete numbers as null so the draft survives a reload.
    return edit(p => { change(p, value ?? null); }, field);
  }
  function endNumberEdit() { numericEdit = null; }
  function undo() {
    if (closed || !loaded || saveConflict || unreadable || !history.length) return;
    numericEdit = null;
    position = history.at(-1);
    history = history.slice(0, -1);
    failure = '';
  }
  function appendPastDiscard(index, tile) {
    edit(p => {
      addPastDiscard(p, index, tile);
      // A table whose discards are typed in was joined in mid-hand. Where it
      // was not, the box can be ticked again.
      p.first_turns = false;
    });
  }
  // A draw or a discard the table refuses is thrown back to the palette that
  // was pressed, which says it there (TileEntry): the line under the toolbar
  // is a screen or more above it on a phone.
  function choicesOf(p) {
    const engine = analysisOf(PhysicalAnalysis, p);
    try { return engine.agent_choices(); } finally { engine.free(); }
  }
  function recordEvent(tile) {
    // Whatever is recorded next, nobody won on the tile that was on offer.
    const table = letGo(snapshot(), choicesOf, eventKind === 'draw' ? null : { seat: eventSeat, tile });
    const next = eventKind === 'draw' ? recordDraw(table, eventSeat, tile) : recordDiscard(table, eventSeat, tile, eventKind === 'riichi');
    edit(() => next);
  }
  async function analyze() {
    if (!loaded || saveConflict || unreadable) return;
    agentChosen = true;
    const missing = missingNumber(snapshot());
    if (missing) { failure = missing; analysis = null; return; }
    const input = snapshot(), key = JSON.stringify(input) + agent;
    busy = true; failure = ''; analysis = null;
    await adviser.ask(input, agent, {
      current: () => key === JSON.stringify(position) + agent,
      onanswer: result => { analysis = result; analyzedKey = key; },
      onfailure: message => { failure = message; },
      ondone: () => { busy = false; },
    });
  }
  function record(choice) {
    if (!analysis || analyzedKey !== JSON.stringify(position) + agent) { failure = 'Analyse the current table before recording a choice.'; return; }
    const choices = analysis.choices;
    if (edit(p => recordChoice(p, choice, choices))) {
      analysis = null;
      recorded = { key: JSON.stringify(position), message: `${WINDS[position.seat]}: ${choice.label}. Enter the next physical move or choose another seat to analyse.` };
    }
  }
  function setDecision(event) {
    const value = event.currentTarget.value;
    edit(p => {
      p.phase = value === 'act' ? 'act' : 'call';
      p.pending_kind = value === 'act' ? 'discard' : value;
      if (p.phase === 'act') { p.turn = p.seat; p.pending = null; }
      else { p.drawn = null; p.just_claimed = null; if (p.turn === p.seat) p.turn = (p.seat + 3) % 4; }
    });
  }
  async function clearTable() {
    if (!loaded || saveConflict) return;
    if (unreadable) {
      if (await store.save(emptyPosition(), { clearUnreadable: true })) await load();
    } else edit(() => emptyPosition());
  }
  onDestroy(() => { closed = true; adviser.cancel(); store?.close(); });
</script>

<section class="physical-play" use:wheelMovesPage aria-label="Physical agent play">
  <div class="physical-heading"><h2 tabindex="-1" bind:this={heading}>Physical agent play</h2><button onclick={undo} disabled={!history.length || !loaded || Boolean(saveConflict) || unreadable}>Undo edit / move</button><button onclick={clearTable} disabled={!loaded || Boolean(saveConflict)}>Clear table</button></div>
  {#if !loaded}<p role="status">Loading the saved physical table…</p>{/if}
  {#if saveConflict}<p role="alert">{saveConflict} <button onclick={reload}>Reload saved table</button></p>{/if}
  {#if unreadable}<p role="alert">The saved physical table could not be read. It has been preserved. Use Clear table to start a new draft.</p>{/if}
  {#if saveWarning}<p role="status">{saveWarning}</p>{/if}
  <fieldset class="physical-editor" disabled={!loaded || Boolean(saveConflict) || unreadable}>
  <p class="intro">Enter the table in front of you. Include the drawn tile in the concealed hand; leave unknown hands empty. Tap entered tiles to remove them. All draws and calls are recorded by you.</p>
  <div class="physical-toolbar">
    <label>Analyse seat<select value={position.seat} onchange={event => edit(p => { p.seat = Number(event.currentTarget.value); if (p.phase === 'act') { p.turn = p.seat; p.drawn = null; p.just_claimed = null; } })} aria-label="Analyse seat">{#each WINDS as wind, index (wind)}<option value={index}>{wind}</option>{/each}</select></label>
    <label>Agent<AgentSelect bind:value={agent} {trainedAvailable} label="Physical play agent" onchange={() => agentChosen = true} /></label>
    <button class="primary" onclick={analyze} disabled={busy}>{busy ? 'Analysing…' : 'Show agent weights'}</button>
  </div>
  <!-- Trained takes a second or two a table, and minutes while its network
       is first downloaded, which the line says as Watch and a guided game do. -->
  {#if busy && isTrained(agent)}<p role="status">The agent is thinking…{download ? ` ${download}` : ''}</p>{/if}
  {#if failure}<p class="failure" role="alert">{failure}</p>{/if}
  {#if recorded?.key === JSON.stringify(position)}<p role="status">{recorded.message}</p>{/if}
  {#if analysis}
    <!-- The other seats' hands are read by their winds, as the table names them. -->
    <AgentWeights {analysis} seats={[1, 2, 3].map(step => WINDS[(position.seat + step) % 4])} />
    <div class="record-choices"><span>Record what was played:</span>{#each analysis.choices as choice, index (index)}<button class:primary={sameMove(choice, analysis.choice)} onclick={() => record(choice)}>{choice.label}</button>{/each}</div>
  {/if}
  <details class="table-fields" open>
    <summary>Round and current decision</summary>
    <div class="fields">
      <label>Round wind<select value={position.round} onchange={event => edit(p => { p.round = Number(event.currentTarget.value); })}>{#each WINDS as wind, index (wind)}<option value={index}>{wind}</option>{/each}</select></label>
      <label>Hand<input type="number" min="1" max="4" bind:value={() => position.kyoku, value => editNumber(value, 'kyoku', (p, n) => { p.kyoku = n; })} onblur={endNumberEdit} /></label>
      <label>Honba<input type="number" min="0" max="100" bind:value={() => position.counters, value => editNumber(value, 'counters', (p, n) => { p.counters = n; })} onblur={endNumberEdit} /></label>
      <label>Riichi bets<input type="number" min="0" max="100" bind:value={() => position.riichi_sticks, value => editNumber(value, 'riichi_sticks', (p, n) => { p.riichi_sticks = n; })} onblur={endNumberEdit} /></label>
      <label>Live wall remaining<input type="number" min="0" max="70" bind:value={() => position.wall, value => editNumber(value, 'wall', (p, n) => { p.wall = n; p.wall_counted = false; })} onblur={endNumberEdit} /></label>
      <label class="wide">Decision<select value={position.phase === 'call' ? position.pending_kind : position.phase} onchange={setDecision}>
        <option value="act">After a draw / set call</option><option value="discard">Respond to discard</option><option value="extended-kan">Rob added kan</option><option value="concealed-kan">Rob concealed kan</option>
        {#if position.phase === 'draw'}<option value="draw">Waiting for a real draw</option>{/if}{#if position.phase === 'over'}<option value="over">Hand finished</option>{/if}
      </select></label>
      {#if position.phase === 'call'}
        <label>Offered by<select value={position.turn} onchange={event => edit(p => { p.turn = Number(event.currentTarget.value); })}>{#each WINDS as wind, index (wind)}<option value={index}>{wind}</option>{/each}</select></label>
        <label>Pending tile<select value={position.pending ?? ''} onchange={event => edit(p => { p.pending = event.currentTarget.value || null; })}><option value="">Choose tile</option>{#each TILE_TYPES as tile (tile)}<option value={tile}>{tileWords(tile)}</option>{/each}</select></label>
      {:else if position.phase === 'act'}
        <label class="wide">Drawn tile · already in hand<select value={position.drawn ?? ''} aria-label="Drawn tile" onchange={event => edit(p => { p.drawn = event.currentTarget.value || null; if (p.drawn) p.just_claimed = null; })}><option value="">No draw · after calling a set</option>{#each [...new Set(position.players[position.seat].hand)] as tile (tile)}<option value={tile}>{tileWords(tile)}</option>{/each}</select></label>
        {#if !position.drawn}<label>Tile just claimed<select value={position.just_claimed ?? ''} onchange={event => edit(p => { p.just_claimed = event.currentTarget.value || null; })}><option value="">Choose tile</option>{#each TILE_TYPES as tile (tile)}<option value={tile}>{tileWords(tile)}</option>{/each}</select></label>{/if}
      {/if}
    </div>
    <div class="flags"><label><input type="checkbox" checked={position.first_turns && firstTurnsLeft(position)} disabled={!firstTurnsLeft(position)} onchange={event => edit(p => { p.first_turns = event.currentTarget.checked; })} /> First turns unbroken</label><label><input type="checkbox" checked={position.after_quad} onchange={event => edit(p => { p.after_quad = event.currentTarget.checked; })} /> Replacement draw after kan</label></div>
    <TileEntry label="Dora indicators · one plus one per completed kan" tiles={position.indicators} limit={5} onchange={tiles => edit(p => { p.indicators = tiles; })} />
  </details>
  <details class="record-event" open>
    <summary>Record the next physical move</summary>
    <div class="fields"><label>Seat<select bind:value={eventSeat}>{#each WINDS as wind, index (wind)}<option value={index}>{wind}</option>{/each}</select></label><label class="wide">Move<select bind:value={eventKind}><option value="draw">Draw / replacement draw</option><option value="discard">Discard</option><option value="riichi">Declare riichi and discard</option></select></label></div>
    <TileEntry label={`${WINDS[eventSeat]} · ${eventKind}`} onadd={recordEvent} />
    <p class="help">Draw adds to a known hand, and Discard takes from it. A discard that would have completed an entered hand is a passed win once the next move is recorded. After a kan, enter the new indicator and the real replacement tile. The live wall is counted from the discards and sets until you type your own count.</p>
  </details>
  <div class="physical-seats">
    {#each position.players as player, index (index)}
      <details class="physical-seat" bind:open={seatOpen[index]}>
        <summary><strong>{WINDS[index]}</strong> · {player.hand.length ? `${player.hand.length} concealed tile${player.hand.length === 1 ? '' : 's'}` : 'Unknown hand'} · {points(player.score)}</summary>
        <div class="seat-content">
          <div class="fields"><label>Points<input type="number" min="-100000" max="200000" step="100" bind:value={() => player.score, value => editNumber(value, `score-${index}`, (p, n) => { p.players[index].score = n; })} onblur={endNumberEdit} /></label>
            <label>Declaration<select value={player.riichi} onchange={event => edit(p => { p.players[index].riichi = event.currentTarget.value; })}><option value="none">No riichi</option><option value="riichi">Riichi</option><option value="double">Double riichi</option></select></label></div>
          <div class="flags"><label><input type="checkbox" checked={player.ippatsu} onchange={event => edit(p => { p.players[index].ippatsu = event.currentTarget.checked; })} /> Ippatsu active</label><label><input type="checkbox" checked={player.furiten} onchange={event => edit(p => { p.players[index].furiten = event.currentTarget.checked; })} /> Passed ron · furiten</label></div>
          <TileEntry label={`${WINDS[index]} concealed hand · drawn tile included`} tiles={player.hand} onchange={tiles => edit(p => { p.players[index].hand = tiles; })} />
          <div class="meld-editor"><strong>Called sets and concealed kans</strong>
            {#each player.melds as meld, slot (slot)}
              <div class="meld-fields">
                <label>Set<select value={meld.kind} aria-label="Set kind" onchange={event => edit(p => { const set = p.players[index].melds[slot]; set.kind = event.currentTarget.value; if (set.kind === 'chii') set.from = 3; else if (set.kind === 'concealed-kan') set.from = 0; else if (set.from === 0) set.from = null; })}>
                  <option value="chii">Chii</option><option value="pon">Pon</option><option value="kan">Open kan</option><option value="extended-kan">Added kan</option><option value="concealed-kan">Concealed kan</option>
                </select></label>
                <label>{meld.kind === 'chii' ? 'Lowest tile' : 'Tile'}<select value={meld.tile} onchange={event => edit(p => { p.players[index].melds[slot].tile = event.currentTarget.value; })}>{#each TILE_TYPES as tile (tile)}<option value={tile}>{tileWords(tile)}</option>{/each}</select></label>
                <label>From<select value={meld.from ?? ''} onchange={event => edit(p => { p.players[index].melds[slot].from = Number(event.currentTarget.value); })}><option value="" disabled>Choose</option><option value={3}>Left</option><option value={2}>Opposite</option><option value={1}>Right</option><option value={0}>Self</option></select></label>
                <button onclick={() => edit(p => { p.players[index].melds.splice(slot, 1); })} aria-label={`Remove ${WINDS[index]} set ${slot + 1}`}>Remove</button>
              </div>
            {/each}
            <button onclick={() => edit(p => { p.first_turns = false; p.players[index].melds.push({ kind: 'pon', tile: '1m', from: null }); })} disabled={player.melds.length >= 4}>Add called set</button>
          </div>
          <div class="discard-editor"><strong>Discards · chronological order across the table</strong>
            {#each player.discards as discard, slot (slot)}
              <div class="discard-fields"><Tile tile={discard.tile} size="tiny" claimed={discard.claimed} fromDraw={discard.drawn} />
                <label>Order<input type="number" min="0" max="399" bind:value={() => discard.order, value => editNumber(value, `order-${index}-${slot}`, (p, n) => { p.players[index].discards[slot].order = n; })} onblur={endNumberEdit} /></label>
                <label><input type="checkbox" checked={discard.drawn} onchange={event => edit(p => { p.players[index].discards[slot].drawn = event.currentTarget.checked; })} /> From draw</label>
                <label><input type="checkbox" checked={discard.riichi} onchange={event => edit(p => { p.players[index].discards[slot].riichi = event.currentTarget.checked; })} /> Riichi</label>
                <label><input type="checkbox" checked={discard.claimed} onchange={event => edit(p => { p.players[index].discards[slot].claimed = event.currentTarget.checked; })} /> Claimed</label>
                <button onclick={() => edit(p => { p.players[index].discards.splice(slot, 1); })} aria-label={`Remove ${WINDS[index]} discard ${slot + 1}`}>×</button>
              </div>
            {/each}
            <TileEntry label={`${WINDS[index]} · add an earlier discard`} onadd={tile => appendPastDiscard(index, tile)} />
            <p class="help">Order starts at 0 and counts all players’ discards. Typed in river by river, the numbers need putting right. Mark the riichi declaration tile, tiles taken into calls (shown with a dark green border) and tiles thrown straight from the draw (shown darker).</p>
          </div>
        </div>
      </details>
    {/each}
  </div>
  </fieldset>
</section>

<style>
  .physical-play { display: grid; gap: 14px; grid-column: 1 / -1; min-width: 0; }
  .physical-editor { display: grid; gap: 14px; min-width: 0; margin: 0; padding: 0; border: 0; }
  h2 { margin: 0; font-size: 1.15rem; margin-right: auto; }
  .physical-heading, .physical-toolbar, .flags, .record-choices { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; }
  /* The intro lies on the bare felt, where .8 was 4.2 to 1 in the light
     theme; .9 is 4.7 on the lightest felt there is. */
  .intro, .help { font-size: .82rem; line-height: 1.5; opacity: .9; margin: 0; max-width: 85ch; }
  .physical-toolbar { padding: 12px; background: #0004; border-radius: 12px; }
  .physical-toolbar > label, .fields > label, .meld-fields > label { display: grid; gap: 5px; font-size: .78rem; min-width: 0; }
  .fields { display: grid; grid-template-columns: repeat(auto-fit,minmax(150px,1fr)); gap: 12px; }
  /* The agent's select is AgentSelect's, which these reach by its place. */
  select, .physical-toolbar :global(select), input:not([type=checkbox]), button { min-height: 44px; color: inherit; background: #0004; border: 1px solid #ffffff55; border-radius: 8px; padding: 8px 10px; font: inherit; box-sizing: border-box; min-width: 0; max-width: 100%; }
  select option, .physical-toolbar :global(select option) { background: #17241f; color: var(--ivory); }
  button { cursor: pointer; font-size: .82rem; }
  button:disabled { opacity: .5; cursor: default; }
  .primary { background: var(--button-accent); color: var(--button-text); font-weight: 600; }
  .record-choices { font-size: .82rem; }
  .record-choices > span { width: 100%; }
  .table-fields, .record-event, .physical-seat { padding: 14px; background: #0003; border: 1px solid #ffffff22; border-radius: 12px; }
  /* What a finger presses is 44 px tall: a panel's summary, its words in the
     middle, a tick box's label, and the button that removes a discard, which
     is as wide too. */
  summary { min-height: 44px; padding-block: 12px; cursor: pointer; font-size: .9rem; }
  .table-fields > :not(summary), .record-event > :not(summary) { margin-top: 12px; }
  .flags label, .discard-fields label { display: flex; align-items: center; gap: 5px; font-size: .78rem; min-height: 44px; }
  .discard-fields button { min-width: 44px; }
  input[type=checkbox] { width: 20px; height: 20px; accent-color: var(--gold); flex-shrink: 0; }
  .physical-seats { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 12px; align-items: start; }
  .seat-content, .meld-editor, .discard-editor { display: grid; gap: 12px; }
  .meld-editor, .discard-editor { border-top: 1px solid #ffffff22; padding-top: 12px; font-size: .8rem; }
  .meld-fields { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 8px; align-items: end; }
  .discard-fields { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; padding: 8px 0; border-bottom: 1px solid #ffffff18; }
  .discard-fields input[type=number] { width: 66px; }
  .failure { margin: 0; padding: 12px; border-radius: 10px; background: var(--accent-soft); color: var(--accent-text); }
  @media (max-width: 740px) { .physical-seats { grid-template-columns: 1fr; } }
  /* A menu whose words are cut in half a phone's width has the row to itself,
     and on the narrowest phones each of a set's fields has. */
  @media (max-width: 560px) { .wide { grid-column: 1 / -1; } }
  @media (max-width: 340px) { .meld-fields { grid-template-columns: 1fr; } }
</style>