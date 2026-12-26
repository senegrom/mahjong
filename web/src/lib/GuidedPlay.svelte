<script>
  import { onMount, onDestroy, tick, untrack } from 'svelte';
  import { PhysicalAnalysis, physical_standings, settle_physical } from '../wasm/riichi.js';
  import { isTrained } from './agents.js';
  import { pressedMove } from './action-weights.js';
  import { TableAdviser } from './table-adviser.js';
  import { holdStill } from './hold-still.js';
  import { analysisOf } from './physical-position.js';
  import { PhysicalStore } from './physical-store.js';
  import { borrowedRiichi, emptyGuided, endsGame, guidedEvent, editGuided, ownFuriten, undoGuided, GUIDED_FORMAT, parseGuided, visibleCounts, doraTiles, viewMelds } from './guided-game.js';
  import { TILE_TYPES, WINDS, sequenceWords, tileWords } from './tiles.js';
  import { focusReload, heldPress, land, partedNote, points, repeatedClick, waitingNote, wheelMovesPage } from './ui.js';
  import TileEntry from './TileEntry.svelte';
  import Tile from './Tile.svelte';
  import HandTile from './HandTile.svelte';
  import Discards from './Discards.svelte';
  import Melds from './Melds.svelte';
  import AgentWeights from './AgentWeights.svelte';
  import AgentSelect from './AgentSelect.svelte';
  import GuidedResult from './GuidedResult.svelte';
  import Standings from './Standings.svelte';

  // `onwarning` as in PhysicalPlay.
  let { trainedAvailable, storage, hints = true, offline = null, workerNote = '', held = false, onwarning = null } = $props();
  // Every change replaces the whole record, so it is kept raw: tracked in
  // depth, the thirty tables Undo keeps made each step slower than the last.
  let game = $state.raw(emptyGuided());
  let state = $derived(game.state);
  let position = $derived(state.position);
  let mine = $derived(position.players[position.seat]);
  // Furiten by a win let pass, or by a wait among the player's own discards,
  // for which the engine is asked anew only as the hand or its river changes.
  let waitKey = $derived(JSON.stringify([position.drawn, mine.hand, mine.melds, mine.discards.map(d => d.tile)]));
  let threwWait = $derived.by(() => { void waitKey; try { return untrack(() => ownFuriten(position, choicesOf)); } catch { return false; } });
  let furiten = $derived(!['over', 'finished'].includes(state.stage) && (mine.furiten || threwWait));
  let dora = $derived(hints ? doraTiles(position) : []);
  let counts = $derived(visibleCounts(position));
  // In order, and the tile just drawn last and apart, as in Play.
  let hand = $derived.by(() => {
    const row = [...mine.hand].sort((a, b) => TILE_TYPES.indexOf(a) - TILE_TYPES.indexOf(b)), at = row.lastIndexOf(position.drawn);
    return at < 0 ? row : [...row.slice(0, at), ...row.slice(at + 1), position.drawn];
  });
  let loaded = $state(false), unreadable = $state(false), conflict = $state(''), warning = $state(''), reloadButton = $state(null);
  // Counts the loads and undos: each draws a result's form anew, from its draft.
  let loads = $state(0);
  let failure = $state(''), busy = $state(false), analysis = $state(null);
  let discardRiichi = $state(false), discardDrawn = $state(false);
  let caller = $state(-1), callKind = $state('pon'), callTile = $state('');
  let kanKind = $state('concealed-kan');
  let resultSeat = $state(0), resultKind = $state('Tsumo');
  let loadedStore, analyzedKey = '', closed = false;
  // The adviser asked about the table, one question at a time (table-adviser.js).
  const adviser = new TableAdviser();
  const snapshot = () => JSON.parse(JSON.stringify(game));
  const decisionKey = () => JSON.stringify([state.stage, position, state.agent]);
  // What the guide asks next: the ticks and the caller chosen for it stay over
  // a tile corrected or another adviser, and go with the prompt. So does its
  // palette, which the next prompt has open again: drawn anew for a correction
  // too, half a screen above the finger, it made Safari's engine lose its place
  // on the page.
  let promptKey = $derived(JSON.stringify([state.stage, state.nextSeat, position.players.map(player => player.discards.length)]));
  let blocked = $derived(!loaded || unreadable || Boolean(conflict));
  let ownTurn = $derived(state.nextSeat === position.seat);
  let inputPrompt = $derived(ownTurn
    ? position.after_quad ? 'What is your replacement tile?' : 'What did you draw?'
    : `${WINDS[state.nextSeat]} discard?`);
  let candidates = $derived(WINDS.map((name, seat) => ({ name, seat })).filter(s => s.seat !== position.turn && s.seat !== position.seat && s.seat !== state.claim?.seat));
  // The three other seats by their winds, from the next to play round: what
  // the adviser's reading of their hands is named by, as the rest of the
  // guide names seats.
  let others = $derived([1, 2, 3].map(step => WINDS[(position.seat + step) % 4]));
  // The one tile Correct a tile puts right (guided-game.js, `correct`): where
  // it is, your hand, the dora indicators, a seat's discards or its chii
  // ('chii-1', South's), and which, a tile of the hand by its name or another
  // by its place in that row. The tile just drawn is an entry of its own,
  // since the draw moves with its correction.
  let fixPlace = $state('hand'), fixWhich = $state('');
  let fixChii = $derived(/^chii-\d$/.test(fixPlace) ? Number(fixPlace.slice(5)) : null);
  let drawnHeld = $derived(position.drawn != null && hand.includes(position.drawn) ? position.drawn : null);
  let fixTiles = $derived(fixPlace === 'dora' ? position.indicators.map((tile, index) => ({ key: String(index), words: `${index + 1} · ${tileWords(tile)}` }))
    : fixChii !== null ? (position.players[fixChii]?.melds ?? []).flatMap((set, index) => (set.kind === 'chii' ? [{ key: String(index), words: sequenceWords(set.tile) }] : []))
    : fixPlace === 'hand'
    ? [...(drawnHeld ? [{ key: 'drawn', words: `${tileWords(drawnHeld)} · drawn` }] : []),
      ...[...new Set(drawnHeld ? hand.filter((_, i) => i !== hand.lastIndexOf(drawnHeld)) : hand)].map(tile => ({ key: tile, words: tileWords(tile) }))]
    : (position.players[fixPlace]?.discards ?? []).map((discard, index) => ({ key: String(index),
      words: `${index + 1} · ${tileWords(discard.tile)}${discard.claimed ? ' · called' : ''}` })));
  // The one legal move, where there is but one, as in riichi. It is recorded
  // without waiting for the adviser, whose reading of the table comes in under it.
  let only = $derived.by(() => {
    if (state.stage !== 'decision') return null;
    try { const open = choicesOf(position); return open.length === 1 ? open[0] : null; } catch { return null; }
  });
  // What the player may declare that no agent advises: riichi under 1,000 points.
  let borrowed = $derived(analysis ? borrowedRiichi(JSON.parse(JSON.stringify(position)), choicesOf) : []);
  // Where everybody finished, by the engine's own arithmetic, as in Play and Watch.
  let standings = $derived(state.stage === 'finished'
    ? physical_standings(Int32Array.from(position.players, player => player.score), position.riichi_sticks, position.seat) : []);
  // Trained advice may be waiting for the network's first download.
  let download = $derived(isTrained(state.agent) ? waitingNote(workerNote, offline, { held }) : '');
  // What a screen reader hears of what comes without focus going to it: that
  // the adviser is thinking, without a download's percents, the move it then
  // advises, and the question an Undo goes back to, whose button keeps focus.
  // The line is there from the start, or its first words are often missed.
  let undone = $state.raw(null);
  let said = $derived([undone?.game === game ? undone.question : '', busy ? `Your adviser is thinking… ${partedNote(download).words}`.trim()
    : analysis ? `Next choice: ${analysis.choice.label}.` : ''].filter(Boolean).join(' '));

  async function load() {
    adviser.cancel(); analysis = null; busy = false; loaded = false;
    const saved = await loadedStore.read();
    if (closed) return;
    game = saved; loads += 1; unreadable = loadedStore.unreadable; conflict = ''; failure = ''; loaded = true;
  }
  onMount(() => {
    loadedStore = new PhysicalStore(storage, navigator.locks, {
      format: { ...GUIDED_FORMAT, parse: text => parseGuided(text, settle_physical) },
      onWarning: message => { if (!closed) { warning = message; onwarning?.(message); } },
      onConflict: message => {
        if (closed) return;
        void focusReload(tick, () => reloadButton);
        conflict = message; adviser.cancel(); analysis = null; busy = false;
      },
    });
    void load();
    const changed = event => loadedStore.changed(event);
    window.addEventListener('storage', changed);
    return () => window.removeEventListener('storage', changed);
  });
  $effect(() => {
    if (loaded && !unreadable && !conflict) void loadedStore.save(snapshot());
  });
  $effect(() => {
    const key = decisionKey(), enabled = !blocked;
    untrack(() => {
      adviser.cancel(); analysis = null; busy = false; failure = '';
      if (enabled && state.stage === 'decision') void analyze(key);
    });
  });
  $effect(() => {
    void promptKey;
    untrack(() => { discardRiichi = false; discardDrawn = false; caller = -1; callTile = ''; });
  });
  // Why a press was refused, said after the prompt's palette, which on a phone
  // is a screen below the tile that was pressed: the page moves by as little
  // as shows it, or the press looks as if it had done nothing.
  let failureLine = $state(null);
  async function refuse(error) {
    failure = error.message ?? String(error);
    await tick();
    failureLine?.scrollIntoView({ block: 'nearest' });
  }
  // Whether the change was taken. A refused one is said in the prompt's own
  // line, so a tile entry keeps what was typed for it to be corrected.
  function edit(change) {
    if (blocked) return false;
    try { game = editGuided(snapshot(), change); failure = ''; return true; }
    catch (error) { void refuse(error); return false; }
  }
  function validate(p) { analysisOf(PhysicalAnalysis, p).free(); }
  // The engine's choices at a position: a corrected tile's furiten is judged
  // again by them (guided-game.js, `correct`).
  function choicesOf(p) {
    const engine = analysisOf(PhysicalAnalysis, p);
    try { return engine.agent_choices(); } finally { engine.free(); }
  }
  function act(event) {
    if (blocked) return false;
    try { game = guidedEvent(snapshot(), event, validate, settle_physical, choicesOf); failure = ''; return true; }
    catch (error) { void refuse(error); return false; }
  }
  // The prompt's heading, which says what the guide asks now. Each step draws
  // the next prompt in place of the one that was pressed, and the control that
  // had focus goes with it: focus fell to the page, and nothing said what was
  // asked next. So focus goes on to the new prompt's heading, as it goes to
  // the standings' in Watch and Play (land). The page moves by as little as
  // shows it, for a tap too: the next prompt is of another height, and in
  // Safari, which does not follow, its question stayed above the screen.
  let promptHeading = $state(null);
  async function arrive() {
    await tick();
    if (!closed) land(promptHeading, true);
  }
  /** One table event from a press: whether it was taken, and focus then on
   * the prompt it leads to. A refused one leaves focus where it was pressed,
   * and brings the line that says why into view (refuse). The second press of
   * a double click is let go: the first has put the next prompt there, whose
   * tile or button it would press. Not where a dialog has just been answered. */
  function step(event, press, answered = false) {
    if (!answered && repeatedClick(press)) return false;
    const taken = act(event);
    if (taken) void arrive();
    return taken;
  }
  // A correction takes the advice from far above the panel it is made in, and
  // the answer brings it back. Trained's comes a moment later: the panel is
  // held at both (holdStill), unless the guide went on to another question,
  // and focus with it. Club's is there before the page is drawn again, and
  // nothing has moved. It must not be measured in between: Safari would scroll
  // the page back, which is shorter just then, for good.
  function holdCorrected() {
    if (isTrained(state.agent) && game.log.at(-1)?.startsWith('Corrected ') && document.activeElement !== promptHeading) void holdStill(document.querySelector('.guided-play .correct'));
  }
  async function analyze(key = decisionKey()) {
    if (blocked || state.stage !== 'decision') return;
    busy = true; failure = ''; analysis = null;
    await adviser.ask(JSON.parse(JSON.stringify(position)), state.agent, {
      current: () => !closed && key === decisionKey(),
      onanswer: result => { holdCorrected(); analysis = result; analyzedKey = key; },
      onfailure: message => { if (!closed) failure = message; },
      ondone: () => { busy = false; },
    });
  }
  function choose(choice, press, confirm = true) {
    const source = analysis, key = analyzedKey;
    // The second press of a double tap on a palette's tile lands on the advice
    // that the first one brought: it asks nothing.
    if (blocked || !source || key !== decisionKey() || repeatedClick(press)) return;
    if (confirm && !window.confirm(`Record this physical move: ${choice.label}?`)) return;
    if (closed || blocked || source !== analysis || key !== decisionKey()) return;
    step({ type: 'choice', choice, choices: JSON.parse(JSON.stringify([...source.choices, ...borrowed])) }, press, confirm);
  }
  async function undo() {
    // A result undone to is drawn anew from what was typed for it. With
    // nothing left to undo the button keeps a keyboard's focus.
    if (blocked || !game.past.length) return;
    game = undoGuided(snapshot()); loads += 1; failure = '';
    await tick();
    undone = { game, question: promptHeading?.textContent ?? '' };
  }
  // Another seat's discard chosen there: whether it stands as its riichi, or
  // could be one; null where neither.
  let fixRiichi = $derived.by(() => {
    const player = typeof fixPlace === 'number' && fixPlace !== position.seat && fixWhich !== '' ? position.players[fixPlace] : null;
    if (player?.discards[Number(fixWhich)]?.riichi) return true;
    return player?.riichi === 'none' && !player.melds.some(set => set.kind !== 'concealed-kan') ? false : null;
  });
  // Why a correction was refused, said beside what was pressed (`at`), the
  // riichi's button or the palette: the prompt's own line is a screen above
  // the remembered table, and a refusal already in it stays. It goes with a
  // step, an Undo or another choice, when what it asks for has been done.
  let fixRefusal = $state(null), fixLine = $state(null), fixSelect = $state(null);
  let fixKey = $derived(`${game.log.length} ${fixPlace} ${fixWhich}`);
  $effect(() => { void fixKey; fixRefusal = null; });
  async function refuseFix(error, at) {
    fixRefusal = { at, words: error.message ?? String(error) };
    await tick();
    fixLine?.scrollIntoView({ block: 'nearest' });
  }
  function correctRiichi() {
    if (blocked || fixRiichi === null) return;
    try {
      game = guidedEvent(snapshot(), { type: 'correct', seat: fixPlace, index: Number(fixWhich), riichi: !fixRiichi }, validate, settle_physical, choicesOf);
      fixWhich = ''; fixSelect?.focus({ preventScroll: true });
    } catch (error) { void refuseFix(error, 'riichi'); }
  }
  // Focus stays on the palette, which the correction leaves in place, but where
  // the question changes with it: the tile on offer can be taken after all, or
  // no longer. A double click's second press corrects nothing more (step).
  function correct(tile, press) {
    if (blocked || repeatedClick(press)) return;
    const asked = state.stage, which = Number(fixWhich), event = fixPlace === 'hand'
      ? fixWhich === 'drawn' ? { type: 'correct', from: position.drawn, tile, drawn: true } : { type: 'correct', from: fixWhich, tile }
      : fixPlace === 'dora' ? { type: 'correct', indicator: which, from: position.indicators[which], tile }
      : fixChii !== null ? { type: 'correct', seat: fixChii, set: which, from: position.players[fixChii]?.melds[which]?.tile, tile }
      : { type: 'correct', seat: fixPlace, index: which, from: position.players[fixPlace]?.discards[which]?.tile, tile };
    try {
      if (fixWhich === '') throw new Error('Choose the tile to correct first');
      game = guidedEvent(snapshot(), event, validate, settle_physical, choicesOf);
      fixWhich = '';
      if (state.stage !== asked) void arrive();
    } catch (error) { void refuseFix(error, 'tile'); }
  }
  // Nor does an Enter held down on the palette's tile, which keeps focus: its
  // repeats asked for the next correction under the one just taken.
  function pressedOnce(node) {
    const held = event => { if (heldPress(event)) event.preventDefault(); };
    node.addEventListener('keydown', held);
    return { destroy: () => node.removeEventListener('keydown', held) };
  }
  // A step or Undo can take away what Where and Which have chosen: a seat's
  // last discard, or the draw. Where goes back to the hand and Which to
  // nothing, rather than showing a blank choice that still stands.
  $effect(() => {
    if (fixPlace !== 'hand' && !fixTiles.length) { fixPlace = 'hand'; fixWhich = ''; }
    else if (fixWhich !== '' && !fixTiles.some(entry => entry.key === fixWhich)) fixWhich = '';
  });
  // A question is asked of a press of its own alone: the second of a double tap
  // on what stood there before, such as Calculate hand settlement, whose
  // preview moves the page, is let go (step).
  async function restart(press) {
    if (!loaded || conflict || repeatedClick(press) || !window.confirm('Start a new guided game? This replaces its saved progress.')) return;
    if (unreadable) {
      if (await loadedStore.save(emptyGuided(), { clearUnreadable: true })) await load();
    } else { game = emptyGuided(state.agent); failure = ''; }
  }
  // The standings' own button goes with them, so focus goes on to the new game's prompt.
  async function restartFromStandings() {
    await restart();
    if (state.stage === 'setup') void arrive();
  }
  function finish(press) {
    if (repeatedClick(press)) return;
    const result = resultKind === 'Exhaustive draw' || resultKind === 'Other hand end' ? resultKind : `${WINDS[resultSeat]}: ${resultKind}`;
    // A ron is taken on the tile on offer, which may not be the one meant: a
    // discard the guide has not been told of yet is not it.
    const on = resultKind === 'Ron' && position.phase === 'call' && position.pending
      ? ` on ${WINDS[position.turn]}'s ${position.pending_kind === 'discard' ? '' : 'kan of the '}${tileWords(position.pending)}` : '';
    if (window.confirm(`Finish this hand: ${result}${on}?`)) step({ type: 'finish', result,
      kind: resultKind === 'Exhaustive draw' ? 'draw' : resultKind === 'Other hand end' ? 'manual' : resultKind.toLowerCase(), winner: resultSeat }, press, true);
  }
  onDestroy(() => { closed = true; adviser.cancel(); loadedStore?.close(); });
</script>

<section class="guided-play" use:wheelMovesPage aria-label="Guided physical game">
  <header class="guided-heading"><h2>Guided physical game</h2><div class="buttons"><button onclick={undo} disabled={blocked} aria-disabled={!game.past.length}>Undo last step</button><button onclick={restart} disabled={!loaded || Boolean(conflict)}>New guided game</button></div></header>
  {#if !loaded}<p role="status">Loading your guided game…</p>{/if}
  {#if conflict}<p role="alert">{conflict} <button bind:this={reloadButton} onclick={press => { void load().then(() => arrive(press)); }}>Reload saved game</button></p>{/if}
  {#if unreadable}<p role="alert">The saved guided game could not be read: it is damaged, or was saved by an earlier version of this site. It has been preserved. Choose New guided game to replace it.</p>{/if}
  {#if warning}<p role="status">{warning}</p>{/if}
  <p class="visually-hidden" role="status">{said}</p>
  <fieldset class="guided-controls" disabled={blocked}>
    <div class="guide-meta">
      <span>{WINDS[position.round]} {position.kyoku} · You: {WINDS[position.seat]} · {points(mine.score)} points</span>
      <label>Adviser<AgentSelect label="Guided game adviser" bind:value={() => state.agent, value => { edit(s => { s.agent = value; }); }} {trainedAvailable} /></label>
    </div>
    {#if !['setup', 'hand', 'dora'].includes(state.stage)}
      <div class="your-hand" role="group" aria-label="Your guided hand">
        <div class="hand-caption"><strong>Your hand</strong><span>{mine.riichi !== 'none' ? 'Riichi · ' : ''}{furiten ? 'Furiten · no ron · ' : ''}{position.wall} tile{position.wall === 1 ? '' : 's'} left</span></div>
        <div class="held-tiles">{#each hand as tile, i (i)}{@const choice = analysis && pressedMove(analysis, tile)}
          <HandTile {tile} size="small" dora={dora.includes(tile)} remaining={4 - counts.get(tile)} showRemaining={hints}
            drawn={tile === position.drawn && hand.lastIndexOf(tile) === i}
            selected={Boolean(analysis && ['discard', 'riichi'].includes(analysis.choice.kind) && analysis.choice.tile === tile
              && i === (position.drawn === tile ? hand.lastIndexOf(tile) : hand.indexOf(tile)))}
            onclick={choice ? (_, press) => choose(choice, press) : null} />
        {/each}</div>
        <Melds melds={viewMelds(mine)} {dora} />
      </div>
    {/if}
    <div class="guide-prompt" data-stage={state.stage}>
      {#if state.stage === 'setup'}
        <p class="eyebrow">1 · Table setup</p><h3 tabindex="-1" bind:this={promptHeading}>Your points and seat?</h3>
        <p>Start with your points and seat wind. Then enter your first 13 tiles and the dora indicator.</p>
        <div class="fields">
          <label>Your seat<select aria-label="Your seat" value={position.seat} onchange={e => edit(s => { const seat = Number(e.currentTarget.value), players = s.position.players; [players[seat].score, players[s.position.seat].score] = [players[s.position.seat].score, players[seat].score]; s.position.seat = seat; })}>{#each WINDS as wind, index (wind)}<option value={index}>{wind}</option>{/each}</select></label>
          <label>Your points<input aria-label="Your points" type="number" step="100" bind:value={() => mine.score, value => edit(s => { s.position.players[s.position.seat].score = value ?? null; })} /></label>
          {#each position.players as player, i (i)}{#if i !== position.seat}<label>{WINDS[i]} points<input type="number" step="100" bind:value={() => player.score, value => edit(s => { s.position.players[i].score = value ?? null; })} /></label>{/if}{/each}
        </div>
        <details><summary>Round and riichi bets</summary><div class="fields">
          <label>Round wind<select value={position.round} onchange={e => edit(s => { s.position.round = Number(e.currentTarget.value); })}>{#each WINDS as wind, index (wind)}<option value={index}>{wind}</option>{/each}</select></label>
          {#each [['kyoku', 'Hand number', 1, 4], ['counters', 'Honba', 0, 100], ['riichi_sticks', 'Riichi bets', 0, 100]] as [key, label, min, max] (key)}<label>{label}<input type="number" {min} {max} bind:value={() => position[key], value => edit(s => { s.position[key] = value ?? null; })} /></label>{/each}
        </div></details>
        <button class="primary" onclick={press => step({ type: 'setup' }, press)}>Next · starting tiles</button>
      {:else if state.stage === 'hand'}
        <p class="eyebrow">2 · Starting hand</p><h3 tabindex="-1" bind:this={promptHeading}>Choose your first 13 tiles</h3>
        <p>Tap tiles below. Tap an entered tile to remove it. If you are East, enter the extra dealer tile at the draw prompt.</p>
        <TileEntry label="Your starting hand" tiles={mine.hand} limit={13} expanded onchange={tiles => edit(s => { s.position.players[s.position.seat].hand = tiles; })} />
        <button class="primary" disabled={mine.hand.length !== 13} onclick={press => step({ type: 'hand' }, press)}>Next · dora indicator</button>
      {:else if state.stage === 'dora' || state.stage === 'indicator'}
        <p class="eyebrow">{state.stage === 'dora' ? '3 · Dora indicator' : 'Kan · new indicator'}</p><h3 tabindex="-1" bind:this={promptHeading}>{state.stage === 'dora' ? 'Which dora indicator is showing?' : 'Which new dora indicator was revealed?'}</h3>
        <p>Enter the face-up indicator tile itself.</p>
        <TileEntry label={state.stage === 'dora' ? 'First dora indicator' : 'New kan indicator'} expanded onadd={(tile, press) => step({ type: 'indicator', tile }, press)} />
      {:else if state.stage === 'turn'}
        <p class="eyebrow">{ownTurn ? 'Your turn' : `${WINDS[state.nextSeat]} · ${position.after_quad ? 'replacement draw' : state.needsDraw ? 'draw and discard' : 'discard after calling'}`}</p><h3 tabindex="-1" bind:this={promptHeading}>{inputPrompt}</h3>
        {#if ownTurn}<p>Enter the tile you actually drew. Your adviser will show the legal moves.</p>
        {:else}<p>{state.needsDraw ? 'Enter the discarded tile; the hidden draw is counted automatically.' : 'Enter the caller’s discard. No draw is counted.'}</p>
          <div class="flags"><label><input type="checkbox" bind:checked={discardRiichi} disabled={position.players[state.nextSeat].riichi !== 'none' || !state.needsDraw} /> Declares riichi</label><label><input type="checkbox" bind:checked={discardDrawn} disabled={!state.needsDraw} /> Discarded from the draw</label></div>
        {/if}
        {#key promptKey}<TileEntry label={inputPrompt} expanded onadd={(tile, press) => step(ownTurn ? { type: 'draw', tile } : { type: 'discard', tile, riichi: discardRiichi, drawn: discardDrawn }, press)} />{/key}
        {#if !ownTurn && state.needsDraw}<details><summary>{WINDS[state.nextSeat]} declared a kan instead</summary>
          <label>Kan type<select bind:value={kanKind}><option value="concealed-kan">Concealed kan</option><option value="extended-kan">Added kan · extend a pon</option></select></label>
          <TileEntry label={`${WINDS[state.nextSeat]} kan tile`} onadd={(tile, press) => step({ type: 'kan', kind: kanKind, tile }, press)} />
        </details>{/if}
      {:else if state.stage === 'decision'}
        <p class="eyebrow">Agent advice</p><h3 tabindex="-1" bind:this={promptHeading}>{position.phase === 'call' ? `${WINDS[position.turn]} ${position.pending_kind === 'discard' ? 'discarded' : 'declared a kan of'} ${tileWords(position.pending)}` : 'What should you play?'}</h3>
        <!-- What records the move comes before the advice, which is longer than a phone's screen. -->
        {#if only}<button class="primary record-best" onclick={press => step({ type: 'choice', choice: only, choices: [only] }, press)}>Record: {only.label}</button>{/if}
        {#if busy}<p>Your adviser is thinking…{download ? ` ${download}` : ''}</p>{/if}
        {#if analysis}{#if !only}<button class="primary record-best" onclick={press => choose(analysis.choice, press, false)}>Record suggested move</button>{/if}
          <AgentWeights {analysis} {dora} onchoose={choose} verb="Record" seats={others} disabled={busy || blocked} />
          {#if borrowed.length}<details class="borrowed"><summary>Declare riichi on a borrowed bet</summary><div class="buttons">{#each borrowed as choice (choice.tile)}<button onclick={press => choose(choice, press)}>{choice.label}</button>{/each}</div></details>{/if}
        {:else if !busy}<!-- Asking again takes these two buttons from the page as a step does. -->{#if offline?.runsTrained !== false || !isTrained(state.agent)}<button onclick={() => { void analyze(); void arrive(); }}>Retry advice</button>{/if}
          {#if failure && isTrained(state.agent)}<button data-guided-club onclick={() => { if (edit(s => { s.agent = 'club'; })) void arrive(); }}>Use Club as adviser</button>{/if}{/if}
        <p>Record the move you play at the table. The hand, calls and discards update together.</p>
      {:else if state.stage === 'responses' || state.stage === 'claim-response'}
        <p class="eyebrow">Other players’ responses</p><h3 tabindex="-1" bind:this={promptHeading}>{state.claim ? `${WINDS[state.claim.seat]} called ${state.claim.kind}. Did anyone call ron?` : `Did anyone call ${tileWords(position.pending)}?`}</h3>
        {#if state.claim}<p>Ron takes precedence. Record a win below, or confirm that the set stands.{state.claim.kind === 'chii' ? ' A simultaneous pon or open kan also takes precedence over chii.' : ''}</p>{/if}
        <button class="primary no-calls" onclick={press => step({ type: 'continue' }, press)}>{state.claim ? 'No higher-priority calls · confirm set' : 'No other calls · continue'}</button>
        {#if !state.claim || state.claim.kind === 'chii'}<details><summary>{state.claim ? 'Record a simultaneous opponent pon or kan' : 'Record an opponent’s chii, pon or kan'}</summary><div class="fields">
          <label class="wide">Who called?<select aria-label="Who called?" bind:value={caller}><option value={-1}>Choose opponent</option>{#each candidates as candidate (candidate.seat)}<option value={candidate.seat}>{candidate.name}</option>{/each}</select></label>
          <label>Call<select aria-label="Opponent call" bind:value={callKind}><option value="pon">Pon</option><option value="chii" disabled={Boolean(state.claim)}>Chii</option><option value="kan">Open kan</option></select></label>
          {#if callKind === 'chii'}<label>Lowest tile in sequence<select aria-label="Lowest tile in sequence" bind:value={callTile}><option value="">Choose tile</option>{#each TILE_TYPES.filter(t => /^[1-7][mps]$/.test(t)) as tile (tile)}<option value={tile}>{tileWords(tile)}</option>{/each}</select></label>{/if}
        </div><button disabled={caller === -1 || (callKind === 'chii' && (!callTile || Boolean(state.claim)))} onclick={press => step({ type: 'call', seat: caller, kind: callKind, tile: callTile }, press)}>Record opponent call</button></details>{/if}
      {:else if state.stage === 'kan-response'}
        <p class="eyebrow">Kan response</p><h3 tabindex="-1" bind:this={promptHeading}>Did anyone win by robbing the kan?</h3>
        <button class="primary" onclick={press => step({ type: 'continue' }, press)}>No ron · enter new indicator</button>
        <p>If someone won, record the hand result below.</p>
      {:else if state.stage === 'over'}
        <p class="eyebrow">Hand complete</p><h3 tabindex="-1" bind:this={promptHeading}>{state.result || 'Hand finished'}</h3>
        {#if state.ending && state.ending.kind !== 'manual'}
          {#key `${loads} ${JSON.stringify(state.ending)}`}<GuidedResult {state} onsettle={(input, press) => step({ type: 'settle', input }, press)} onnext={(repeat, press) => step({ type: 'next-hand', repeat }, press)}
            onend={(repeat, press) => step({ type: 'next-hand', repeat, end: true }, press)}
            onmanual={press => { if (!repeatedClick(press) && window.confirm('End this hand without a settlement? You type the points yourself.')) step({ type: 'finish', kind: 'manual', result: 'Other hand end' }, press, true); }}
            ondraft={draft => edit(s => { s.draft = draft; })} />{/key}
        {:else}
          <p>This hand is not scored automatically.</p>
        <p>Settle at the physical table, then enter the points, riichi bets and honba.</p>
        <div class="fields">{#each position.players as player, i (i)}<label>{WINDS[i]} points<input type="number" step="100" bind:value={() => player.score, value => edit(s => { s.position.players[i].score = value ?? null; })} /></label>{/each}
          <label>Riichi bets remaining<input aria-label="Riichi bets remaining" type="number" min="0" max="100" bind:value={() => position.riichi_sticks, value => edit(s => { s.position.riichi_sticks = value ?? null; })} /></label>
          <label>Honba next hand<input aria-label="Honba next hand" type="number" min="0" max="100" bind:value={() => position.counters, value => edit(s => { s.position.counters = value ?? null; })} /></label>
        </div><div class="buttons"><button class="primary" onclick={press => step({ type: 'next-hand', repeat: false }, press)}>{endsGame(position, false) ? 'Final standings' : 'Next hand'} · dealer moves</button><button onclick={press => step({ type: 'next-hand', repeat: true }, press)}>Next hand · dealer repeats</button>
            {#if !endsGame(position, false)}<button onclick={press => step({ type: 'next-hand', repeat: false, end: true }, press)}>End the game here</button>{/if}</div>
        {/if}
      {:else if state.stage === 'finished'}
        <Standings {standings} again="New guided game" onagain={restartFromStandings} bind:heading={promptHeading} />
      {/if}
      {#if failure}<p class="failure" role="alert" bind:this={failureLine}>{failure}</p>{/if}
    </div>
    {#if !['setup', 'hand', 'dora', 'over', 'finished'].includes(state.stage)}
      <details class="end-hand"><summary>Someone won / hand ended</summary><div class="fields"><label class="wide">Result<select bind:value={resultKind}><option>Tsumo</option><option>Ron</option><option>Exhaustive draw</option><option>Other hand end</option></select></label><label>Winner<select bind:value={resultSeat}>{#each WINDS as wind, index (wind)}<option value={index}>{wind}</option>{/each}</select></label></div><button onclick={finish}>Record hand result</button></details>
    {/if}
    {#if !['setup', 'hand', 'dora'].includes(state.stage)}
      <details class="remembered" open><summary>Remembered table · {position.counters} honba · {position.riichi_sticks} riichi bet{position.riichi_sticks === 1 ? '' : 's'}</summary>
        <div class="indicators"><span>Dora indicators</span>{#each position.indicators as tile, i (i)}<Tile {tile} size="tiny" />{/each}</div>
        <div class="guided-seats">{#each position.players as player, i (i)}<section class:followed={i === position.seat} aria-label={`${WINDS[i]} remembered table`}><svelte:element this={state.stage === 'finished' ? 'h3' : 'h4'} class="seat-name">{WINDS[i]}{i === position.seat ? ' · You' : ''} <span>{points(player.score)}{player.riichi !== 'none' ? ' · Riichi' : ''}</span></svelte:element><Discards discards={player.discards} {dora} /><Melds melds={viewMelds(player)} {dora} size="tiny" /></section>{/each}</div>
        <!-- One tile entered by mistake, put right in place: Undo reaches a
             few go-arounds back and no further. Not while a call waits for its
             answer or once the hand is over, where Undo comes first. -->
        {#if !['claim-response', 'over', 'finished'].includes(state.stage)}
          <details class="correct" use:pressedOnce><summary>Correct a tile</summary>
            <div class="fields">
              <label class="wide">Where<select aria-label="Where the tile to correct is" bind:value={fixPlace} onchange={() => fixWhich = ''}>
                <option value="hand">Your hand</option><option value="dora">Dora indicators</option>
                {#each position.players as player, i (i)}{#if player.discards.length}<option value={i}>{WINDS[i]} discards</option>{/if}{/each}
                {#each position.players as player, i (i)}{#if player.melds.some(set => set.kind === 'chii')}<option value={`chii-${i}`}>{WINDS[i]} chii</option>{/if}{/each}
              </select></label>
              <label class="wide">Which<select aria-label="Which tile to correct" bind:value={fixWhich} bind:this={fixSelect}>
                <option value="">Choose tile</option>
                {#each fixTiles as entry (entry.key)}<option value={entry.key}>{entry.words}</option>{/each}
              </select></label>
            </div>
            <!-- Turned off rather than gone while no discard is chosen, or one
                 that can be no riichi: a correction takes the choice back, and
                 the palette under it moved up from the finger. -->
            {#if typeof fixPlace === 'number' && fixPlace !== position.seat}<button onclick={correctRiichi} disabled={blocked || fixRiichi === null}>{fixRiichi ? 'It was no riichi' : 'Riichi was declared with it'}</button>{/if}
            {#snippet refused(at)}{#if fixRefusal?.at === at}<p class="failure" role="alert" bind:this={fixLine}>{fixRefusal.words}</p>{/if}{/snippet}
            {@render refused('riichi')}
            <TileEntry label={fixChii === null ? 'The tile it really is' : 'Its lowest tile'} still={isTrained(state.agent)} onadd={correct} />
            {@render refused('tile')}
          </details>
        {/if}
      </details>
    {/if}
    {#if game.log.length}<details class="guided-log"><summary>Game history · {game.log.length} step{game.log.length === 1 ? '' : 's'}</summary>
      <!-- The list scrolls and takes focus for it, as Play's history does. -->
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <ol tabindex="0" aria-label="Game history">{#each game.log as entry, i (i)}<li>{entry}</li>{/each}</ol></details>{/if}
  </fieldset>
</section>

<style>
  .guided-play, .guided-controls { display: grid; gap: 14px; min-width: 0; grid-column: 1 / -1; }
  .guided-controls { border: 0; margin: 0; padding: 0; }
  .guided-heading, .buttons, .guide-meta, .hand-caption { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; justify-content: space-between; }
  .borrowed .buttons { justify-content: start; }
  h2 { margin: 0; font-size: 1.15rem; } h3 { margin: 0; font-size: 1.25rem; line-height: 1.35; }
  /* The prompt's heading takes focus at each step, and the page scrolls by as
     little as shows it and its ring: below the game's bar where that stays at
     the top of the screen (AppSettings), as the standings' heading lands. */
  h3:focus { outline: none; }
  h3:focus-visible { outline: 3px solid var(--gold); outline-offset: 2px; }
  h3, .failure { scroll-margin: 8px 0; }
  @media (max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    h3, .failure { scroll-margin-top: 72px; }
  }
  /* A heading under the prompt's, or, at the end, under the standings'. */
  .seat-name { margin: 0 0 10px; font-size: .88rem; } .seat-name span { font-weight: 400; font-size: .78rem; }
  p { margin: 0; font-size: .84rem; line-height: 1.5; }
  /* The round, seat and points, and the adviser's label, in the page's ivory:
     they lie on the felt itself, where the gold they were in read at 2.9 to
     3.6 to 1, under the 4.5 that text this small needs. */
  .guide-meta { font-size: .82rem; }
  label { display: grid; gap: 6px; font-size: .8rem; }
  .fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 12px; }
  .guide-prompt { display: grid; gap: 16px; padding: 20px; border-radius: 14px; border: 1px solid #d8a12a77; background: #0004; }
  /* At a draw and a discard the heading is the palette's own name, which the
     group of its tiles keeps: over them it was asked, and read out, twice. */
  .guide-prompt[data-stage=turn] > :global(.tile-entry > .entry-label) { display: none; }
  /* The standings have a panel of their own. */
  .guide-prompt[data-stage=finished] { padding: 0; border: 0; background: none; }
  .eyebrow { color: var(--gold-text); font-size: .72rem; text-transform: uppercase; letter-spacing: .09em; }
  /* The adviser's select is AgentSelect's, which these reach by its place. */
  select, .guide-meta :global(select), input:not([type=checkbox]), button { min-height: 44px; color: inherit; background: #0004; border: 1px solid #ffffff55; border-radius: 8px; padding: 8px 10px; font: inherit; box-sizing: border-box; min-width: 0; max-width: 100%; }
  select option, .guide-meta :global(select option) { background: #17241f; color: var(--ivory); }
  button { cursor: pointer; font-size: .82rem; }
  :is(button, select, input:not([type=checkbox])):disabled, button[aria-disabled=true], .guide-meta :global(select:disabled) { opacity: .5; cursor: default; }
  .primary { background: var(--button-accent); color: var(--button-text); font-weight: 600; min-height: 48px; }
  .guide-prompt > .primary { justify-self: start; }
  /* What a finger presses is 44 px tall: a summary, its words in the middle,
     and a tick box's label (below). */
  summary { min-height: 44px; padding-block: 12px; cursor: pointer; font-size: .85rem; line-height: 1.5; }
  details > :not(summary) { margin-top: 10px; }
  /* A palette is TileEntry's own, which the rule above does not reach. */
  details > :global(.tile-entry) { margin-top: 10px; }
  .your-hand { display: grid; gap: 12px; padding: 14px; border: 1px solid #ffffff25; border-radius: 12px; background: #0002; }
  .hand-caption { font-size: .8rem; } .held-tiles, .indicators { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  /* The adviser's tile rises six pixels, and its ring three more: under the
     numbers of the row above. */
  .held-tiles { row-gap: 10px; }
  .held-tiles :global(.hand-tile[data-hand-drawn=true]) { margin-left: 10px; }
  .flags { display: flex; gap: 12px; flex-wrap: wrap; } .flags label { display: flex; align-items: center; gap: 8px; min-height: 44px; }
  input[type=checkbox] { width: 20px; height: 20px; accent-color: var(--gold); }
  .end-hand, .remembered, .guided-log { border: 1px solid #ffffff22; border-radius: 12px; padding: 12px; }
  .indicators { font-size: .8rem; }
  .correct { border-top: 1px solid #ffffff22; }
  .guided-seats { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  .guided-seats section { min-width: 0; padding: 12px; background: #0003; border-radius: 10px; }
  .guided-seats .followed { outline: 1px solid #d8a12a77; }
  .guided-seats :global(.melds:not(:empty)) { margin-top: 12px; }
  .guided-log ol { max-height: 320px; overflow: auto; font-size: .8rem; line-height: 1.7; padding-left: 28px; }
  .failure { color: var(--warning-text); background: #5c201c55; border-radius: 8px; padding: 12px; }
  /* On a phone a menu whose words are cut in half its width has the row to itself. */
  @media (max-width: 560px) { .wide { grid-column: 1 / -1; } .guide-prompt { padding: 14px; } .guided-seats { grid-template-columns: 1fr; } .guide-meta > span { width: 100%; } .guided-heading .buttons { width: 100%; } }
</style>
