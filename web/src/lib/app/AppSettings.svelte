<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { cycleDialogFocus } from '../dialog-focus.js';
  import { TILE_FACE_OPTIONS } from '../tile-faces.js';
  import { finishedHands } from '../game-log.js';
  import { onePress, repeatedClick } from '../ui.js';
  import { MANIFEST, NETWORKS, playedNetwork } from '../trained-network.js';
  import OfflineStatus from './OfflineStatus.svelte';
  import type { SettingsProps, GameMode, TileFace } from './types';

  // App owns persistence and match lifecycle; only panel/focus state is local.
  // network is the version of the trained network the page plays; App reloads
  // the page to play another (onnetworkchange), or answers false to keep it;
  // runtime is where a review's batches run, which the offline panel names
  // (OfflineStatus).
  // reviewHideMove and reviewHideTiles are the review's two settings, which
  // the review of the game offers in its header too (GameReview).
  let {
    mode = $bindable('play'), settingsOpen = $bindable(false),
    hints = $bindable(true), confirmDiscards = $bindable(false),
    shortcuts = $bindable(true), reviewHideMove = $bindable(false), reviewHideTiles = $bindable(false),
    tileFace, pendingTileFace = null, faceWarning = '',
    network = playedNetwork().version, runtime = null, onnetworkchange,
    difficulty, opponents, ready, saveConflict, trainedAvailable, offline, standIn = false,
    changeOpponents, startFresh, configureTable, downloadAi, onfacechange,
    onconfirmationchange, onshortcutschange, loggedHands = 0, onsavegame, exportFailure = '',
    updating = false, onupdate, mayLeave = () => true,
  }: SettingsProps = $props();
  // A new version waits for the player's press, or is taking over at it: the
  // page then loads again.
  let update = $derived(offline.updateReady || updating);
  // Each mode's name in three parts: on a phone its buttons show the middle
  // one alone, "Watch", "Physical", "Guided", so that the four fit one row;
  // their names, said to a screen reader, and their text stay whole.
  const MODES: [GameMode, string, string, string][] = [['play', '', 'Play', ''], ['watch', 'Agent ', 'watch', ''], ['physical', '', 'Physical', ' agent play'], ['guided', '', 'Guided', ' physical game']];
  const COMPACT = '(max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape)';
  let compact = $state(false);
  let guideOpen = $state(false), optionsOpen = $state(false), offlineOpen = $state(false), exportOpen = $state(false), networkOpen = $state(false);
  let settingsDialog = $state<HTMLDialogElement | null>(null);
  let settingsTrigger = $state<HTMLButtonElement | null>(null);
  let preferencesElement = $state<HTMLDivElement | null>(null);

  function pickNetwork(picker: HTMLSelectElement) {
    // A pick App does not take leaves the network that plays on show.
    if (!onnetworkchange?.(picker.value)) picker.value = network;
  }

  // Why the tile face picked could not load (faceWarning) is said by the
  // page, in an alert under the settings. While the settings are a dialog
  // and open, that alert lies behind it, unheard and dimmed, with the select
  // that snapped back in front of it: so the dialog says it instead, to a
  // screen reader whole and to the eye in a word beside the select, since a
  // line of its own moved the boxes under a finger. App shows it on the page
  // once the dialog is closed (both go by settingsOpen, so never both),
  // saying it there only if the dialog has not.
  let faceNote = $derived(settingsOpen ? faceWarning : '');

  // Export game says why the game could not be saved in a line after its
  // button (exportFailure), where it was pressed. On a phone the settings
  // are a modal dialog, and while it is open everything outside it is
  // hidden from a screen reader and, behind the backdrop, from sight. A save
  // that failed brings the line into view, in the dialog or on the page, by
  // as little movement as will.
  let exportLine = $state<HTMLParagraphElement | null>(null);
  function exported(answer: boolean | void) {
    if (answer === false) void tick().then(() => exportLine?.scrollIntoView({ block: 'nearest' }));
  }

  function closeSettings() {
    settingsOpen = false;
    settingsDialog?.close(); // Restores the opener before another dialog opens.
  }
  function openTable() { closeSettings(); configureTable(); }
  // Leaving Play never stops its match: the session plays on behind the other
  // modes, each move saved as it is made, and is there as it stands on coming
  // back. So a match that is busy holds nobody in Play, least of all one whose
  // Trained opponent waits for the network's whole download. The guard that
  // did (mode === 'play' && busy) kept nothing safe: it only kept the few
  // moves of a turn already asked ahead of another mode's questions at the
  // one worker, where they now take turns. A watched game is not kept, and
  // App asks before it ends (mayLeave). Answers whether the mode is `next`.
  function changeMode(next: GameMode) {
    if (!ready || (next !== mode && !mayLeave())) return false;
    mode = next;
    closeSettings();
    return true;
  }
  onMount(() => {
    let alive = true;
    const media = matchMedia(COMPACT);
    compact = media.matches;
    const changed = () => {
      const restore = settingsOpen || preferencesElement?.contains(document.activeElement);
      closeSettings();
      compact = media.matches;
      if (restore) void tick().then(() => {
        if (!alive) return;
        (compact ? settingsTrigger : preferencesElement?.querySelector<HTMLElement>('summary'))?.focus({ preventScroll: true });
      });
    };
    media.addEventListener('change', changed);
    return () => { alive = false; media.removeEventListener('change', changed); settingsDialog?.close(); };
  });
  $effect(() => {
    if (compact && settingsOpen && settingsDialog && !settingsDialog.open) {
      settingsDialog.showModal();
      settingsDialog.querySelector<HTMLElement>('[data-close-settings]')?.focus({ preventScroll: true });
    } else if ((!compact || !settingsOpen) && settingsDialog?.open) settingsDialog.close();
  });

  // A section's name leaves the pointer as the section opens: its neighbour's
  // comes to stand there. The second press of a double click is let go,
  // whatever it lands on.
  function foldsOnce(node: HTMLElement) {
    let folded = false;
    const pressed = (event: MouseEvent) => {
      const again = folded && repeatedClick(event);
      folded = !again && event.target instanceof Element && Boolean(event.target.closest('summary'));
      if (again) { event.preventDefault(); event.stopPropagation(); }
    };
    node.addEventListener('click', pressed, true);
    return { destroy: () => node.removeEventListener('click', pressed, true) };
  }
</script>

<header class="bar">
  <h1 class:beside={update}>Riichi</h1>
  {#if update}<button class="app-control update" data-update aria-disabled={updating} onclick={onupdate}>{updating ? 'Updating…' : 'Update'}</button>{/if}
  <!-- A screen reader hears a status line only once it knows it, so this one
       waits here, empty, before its words arrive. -->
  <p class="visually-hidden" data-update-said role="status">{update ? 'A new version is ready.' : ''}</p>
  {#if mode === 'play'}<label class="opponents">
    <span>Opponents</span>
    <!-- While Club stands in for Trained (Play Club meanwhile), the select
         says so in an entry of its own, so that Club is not read as the
         player's choice; picking Club or Trained there is a pick (App). -->
    <select class="app-control" value={standIn ? 'meanwhile' : difficulty} onchange={changeOpponents} disabled={!ready || Boolean(saveConflict)} aria-label="Opponents">
      {#if standIn}<option value="meanwhile">Club meanwhile</option>{/if}
      <option value="beginner">Beginner</option>
      <option value="club">Club</option>
      {#if trainedAvailable || opponents.includes('neural')}<option value="neural">Trained {network}</option>{/if}
      <option value="custom">Custom table</option>
    </select>
  </label>{/if}
  <button class="app-control settings-trigger" aria-label="Game settings" aria-expanded={settingsOpen} aria-controls="game-preferences"
    bind:this={settingsTrigger} onclick={() => settingsOpen = !settingsOpen}>
    <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M4 7h3m4 0h9M4 17h9m4 0h3" /><circle cx="9" cy="7" r="2" /><circle cx="15" cy="17" r="2" /></svg>
  </button>
  {#if mode === 'play'}<button class="app-control restart" onclick={() => startFresh()} disabled={!ready || Boolean(saveConflict)}>New game</button>{/if}
</header>

<nav class="game-modes" aria-label="Game mode">
  {#each MODES as [key, before, word, after] (key)}
    <button class="app-control" aria-label={`${before}${word}${after}`} aria-pressed={mode === key} disabled={!ready} onclick={onePress(() => changeMode(key))}>{#if before}<span class="rest">{before}</span>{/if}{word}{#if after}<span class="rest">{after}</span>{/if}</button>
  {/each}
</nav>

{#snippet preferences()}
<div id="game-preferences" class="preferences" use:foldsOnce class:mobile-open={compact && settingsOpen} bind:this={preferencesElement}>
<div class="mobile-preferences-head"><strong id="game-settings-title">Game settings</strong><button class="app-control" data-close-settings onclick={closeSettings}>Done</button></div>
<label class="compact-mode-selector">Game mode
  <select class="app-control" value={mode} aria-label="Game mode" disabled={!ready}
    onchange={event => { if (!changeMode(event.currentTarget.value as GameMode)) event.currentTarget.value = mode; }}>
    <option value="play">Play</option><option value="watch">Agent watch</option><option value="physical">Physical agent play</option><option value="guided">Guided physical game</option>
  </select>
</label>
{#if mode === 'play'}<button class="app-control mobile-new-game" onclick={() => { if (startFresh()) closeSettings(); }} disabled={!ready || Boolean(saveConflict)}>New game</button>{/if}
{#if mode === 'play' && difficulty === 'custom'}
  <button class="app-control edit-table" onclick={openTable} disabled={!ready || Boolean(saveConflict)}>Edit opponents</button>
{/if}
<details class="options" bind:open={optionsOpen}>
  <summary>Options</summary>
  <div class="option-fields">
    <!-- The word beside the menu has its place kept while there is none, so
         that no box moves under a finger as it comes and goes, and it waits
         there empty, as the line after it does. -->
    <label class="face">Tile face
      <select class="app-control" value={pendingTileFace ?? tileFace} aria-label="Tile face" disabled={!ready} aria-busy={pendingTileFace !== null}
        onchange={event => onfacechange(event.currentTarget.value as TileFace)}>
        {#each TILE_FACE_OPTIONS as face}
          <option value={face.value}>{face.label}</option>
        {/each}
      </select>
      <span role="status" data-face-progress={pendingTileFace ? '' : undefined}>{pendingTileFace ? 'Loading…' : ''}{#if faceNote}<span aria-hidden="true">Failed</span>{/if}</span>
    </label>
    <!-- A screen reader hears a status line only once it knows it, so this
         one waits here, empty, before its words arrive. -->
    <p class="visually-hidden" data-face-failure role="status">{faceNote}</p>
    <label><input type="checkbox" bind:checked={hints} /> Hints and markings</label>
    <label><input type="checkbox" bind:checked={confirmDiscards} onchange={onconfirmationchange} /> Select before discarding</label>
    <label><input type="checkbox" bind:checked={shortcuts} onchange={onshortcutschange} /> Keyboard shortcuts in your hand</label>
    <!-- After the others, so that the checks that find a checkbox by its
         place find the same ones. -->
    <label><input type="checkbox" bind:checked={reviewHideMove} data-hide-move /> Hide Trained AI's move in reviews</label>
    <label><input type="checkbox" bind:checked={reviewHideTiles} data-hide-tiles /> Hide other players' tiles in reviews</label>
    <p>With Select before discarding on, tap a tile to select it, then tap it again or press Discard. Your match and preferences are saved on this device.</p>
  </div>
</details>
<details class="network-choice" bind:open={networkOpen}>
  <summary data-trained-network>Trained network {network}</summary>
  <div class="option-fields">
    <label>Version
      <select class="app-control" value={network} aria-label="Version of the trained network" disabled={!ready || !onnetworkchange}
        onchange={event => pickNetwork(event.currentTarget)}>
        {#each NETWORKS as listed (listed.version)}
          <option value={listed.version}>{listed.version}{listed === MANIFEST ? ' (default)' : ''}</option>
        {/each}
      </select>
    </label>
    <p>Trained opponents and advisers play this network in every mode, until a newer one is published. Changing it reloads the page: a saved match is kept, and a watched game ends.</p>
  </div>
</details>
{#if mode === 'play' && onsavegame}
  <details class="game-export" bind:open={exportOpen}>
    <summary>Export game</summary>
    <div class="option-fields">
      <p>Saves every finished hand of this match, from East 1 on, as one mjai log that replayers and other riichi programs read. The hand being played is left out until it ends, so the file never shows tiles that are still hidden.</p>
      <button class="app-control" data-save-game onclick={() => exported(onsavegame?.())} disabled={!loggedHands || Boolean(saveConflict)}>{loggedHands ? `Save ${finishedHands(loggedHands)}` : 'No hand has finished yet'}</button>
      <!-- A screen reader hears a status line only once it knows it, so this
           one waits here, empty and out of sight, before its words arrive. -->
      <p class:visually-hidden={!exportFailure} data-export-failure role="status" bind:this={exportLine}>{exportFailure}</p>
    </div>
  </details>
{/if}
<!-- The one part a browser may translate (App): nothing in it changes. -->
<details class="guide" translate="yes" bind:open={guideOpen}>
  <summary>Tile markings, rules and licence</summary>
  <div class="guide-body">
    <dl>
      <dt>3 tiles from a wait</dt>
      <dd>
        How many tiles you must still exchange before one more tile would
        win. At a wait you are one tile from a complete hand; players call
        this the shanten count.
      </dd>

      <dt>Waiting on</dt>
      <dd>
        The tiles that would complete your hand, each with how many of the
        four nobody has seen yet. A wait with none left is marked in red.
        Select a tile for discard to see the waits of the hand you would keep;
        the preview does not play the move. Enable Select before discarding
        in Options to preview with a mouse or touch, or use the arrow keys.
      </dd>

      <dt>The number below a tile</dt>
      <dd>How many copies of that same tile nobody can see yet. Zero is red and one is gold, so thin tiles stand out without covering the artwork.</dd>

      <dt><span class="swatch dora"></span> a red ring, and a shine</dt>
      <dd>The tile is dora and adds a han to whatever your hand scores.</dd>

      <dt><span class="swatch safe"></span> a green ring</dt>
      <dd>
        The tile is safe against the opponents who have declared riichi, because
        they threw it themselves or it has already passed them. It can still deal into an undeclared hand. The safe count includes copies in your concealed hand only.
      </dd>

      <dt><span class="swatch one-away"></span> a broken silver ring</dt>
      <dd>Discarding this tile leaves your hand one tile from ready (one shanten).</dd>

      <dt><span class="swatch ready"></span> a gold ring</dt>
      <dd>
        Discarding this tile leaves a ready hand (tenpai), whether closed or open.
        This marks the tile shape, not a guaranteed win: you still need a yaku,
        and riichi is available only when its other conditions are met.
      </dd>

      <dt>A tile held apart</dt>
      <dd>The tile you just drew is separated by a gap, not given its own border.</dd>

      <dt><span class="swatch marker"></span> a blue ring</dt>
      <dd>
        The tile under the keyboard marker. In Agent watch and the Guided
        physical game, the agent's choice; in a review, Trained AI's.
      </dd>

      <dt><span class="swatch striped"></span> stripes</dt>
      <dd>More than one of those at once: each colour takes its turn around the tile.</dd>

      <dt><span class="swatch from-draw"></span> a darker face, in a discard row</dt>
      <dd>The tile was thrown straight from the draw (tsumogiri), not from the hand.</dd>

      <dt><span class="swatch claimed"></span> a dark green border, in a discard row</dt>
      <dd>Another player claimed the tile for a call, so it now sits in their set. A thin ivory line inside the border keeps it apart from a painting as green as itself. If it was thrown from the draw, its face is darker as well.</dd>

    </dl>

    <dl>
      <dt>furiten</dt>
      <dd>
        You may not win on a discard: a wait is in your own discards, or you have passed a winning discard. You may still win on your own draw.
      </dd>

      <dt>Trained AI's percentages</dt>
      <dd>How strongly it prefers each move, not a chance of winning. Declaring riichi and the discard given riichi are weighed separately.</dd>

      <dt>by rule</dt>
      <dd>In South 4, the last hand, Trained AI skips riichi where every win leaves it first or none could lift it off last, and declines a win that would leave it last.</dd>

      <dt>Flagged</dt>
      <dd>In a review, a decision where your move had under 5% and Trained AI's choice 60% or more, or where you took a last-hand win that leaves you last.</dd>

      <dt>Keys</dt>
      <dd>
        Focus your hand first. An arrow key brings the marker up on the tile you drew, the arrows
        move it along your hand, and Enter throws the marked tile. The
        numbers 1 to 9 throw a tile directly and 0 throws the one you just
        drew. With Select before discarding on, the first press selects and
        the second throws. Press r to focus the riichi choices and t to win on your own draw. These never run while you are using another control.
        In a review, ← and → step, Shift+← and Shift+→ change hand, s shows the answer, 1 to 9 and 0 pick a tile while it is hidden,
        and Esc goes back, from any control but a form field. Shortcuts can be turned off in Options.
      </dd>

      <dt>Rules</dt>
      <dd>
        The European Mahjong Association's Riichi Competition Rules, 2025
        edition, in force since 1 January 2026. Unlike there, riichi in Play
        and Watch needs 1,000 points in hand.
      </dd>

      <!-- In a tab of their own: leaving the page would end a watched game. -->
      <dt>Licence</dt>
      <dd>
        Free software under the <a href="LICENSE.txt" target="_blank" rel="noopener">GNU AGPL</a>, without any warranty:
        its <a href="https://github.com/senegrom/mahjong" target="_blank" rel="noopener">source code</a>.
        The engine contains Mortal by Equim, changed here, and Trained AI goes on from a network by VoidShine.
      </dd>
    </dl>
  </div>
</details>
<OfflineStatus {offline} {downloadAi} {network} {runtime} bind:open={offlineOpen} />
</div>
{/snippet}

<dialog class="settings-dialog" bind:this={settingsDialog} aria-labelledby="game-settings-title"
  onkeydown={cycleDialogFocus} oncancel={closeSettings} onclose={() => { if (!settingsDialog?.open) settingsOpen = false; }}>
  {#if compact}{@render preferences()}{/if}
</dialog>
{#if !compact}{@render preferences()}{/if}

<style>
  /* A second row only where the words themselves have no room, as with larger text. */
  .game-modes { display: flex; flex-wrap: wrap; gap: 4px; grid-column: 1 / -1; padding: 3px; border-radius: 12px; background: #0002; }
  .game-modes button { flex: 1; min-width: min-content; padding: 8px 6px; border-color: transparent; border-radius: 9px; background: transparent; color: color-mix(in srgb, var(--ivory) 88%, transparent); font-size: .8rem; }
  .game-modes button[aria-pressed=true] { color: var(--ivory); background: #ffffff16; box-shadow: 0 1px 3px #0002; }
  .compact-mode-selector { display: none; }
  /* Under 620 pixels wide the four names took two and three lines each, 82
     pixels of a phone's height. There each button shows one word, and the
     row is 50 pixels high. */
  @media (max-width: 619.98px) {
    .game-modes .rest { display: none; }
    .game-modes button { text-transform: capitalize; }
  }
  @media (max-width: 360px) and (max-height: 640px) {
    .game-modes { display: none; }
    .compact-mode-selector { display: flex; flex-basis: 100%; align-items: center; justify-content: space-between; gap: 8px; margin: 4px 0 8px; font-size: .8rem; }
    .compact-mode-selector select { min-width: 0; max-width: 70%; }
  }
  .edit-table { font-size: .8rem; padding: 4px 8px; }
  .bar { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; border-bottom: 1px solid #ffffff28; padding-bottom: 8px; }
  h1 { margin: 0; font-size: 1.1rem; letter-spacing: .16em; text-transform: uppercase; }
  .opponents { margin-left: auto; display: flex; align-items: center; gap: 8px; font-size: .85rem; }
  .opponents select { padding-right: 34px; border-color: #ffffff24; border-radius: 12px; background-color: #ffffff09; }
  .restart, .update { font-size: .85rem; white-space: nowrap; }
  /* Nothing under the bar moves as this one comes: in the modes whose bar
     holds the site's name alone it stands past the line of its words. */
  .update { min-height: 36px; margin-block: -5px; padding: 4px 14px; }
  @media (pointer: coarse) { .update { min-height: 44px; margin-block: -9px; } }
  .preferences { display: flex; flex-wrap: wrap; align-items: center; gap: 0 20px; min-width: 0; }
  .preferences :global(details[open]) { flex-basis: 100%; order: 1; }
  /* An opened section's name keeps its place in the row, where the next press
     folds it again, and what it holds comes under the row. A browser that
     cannot part the two moves the whole section there (above): the next
     section's name came under the pointer, and a second press opened that. */
  @supports selector(::details-content) {
    .preferences:not(.mobile-open) :global(details[open]) { display: contents; }
    .preferences:not(.mobile-open) :global(details[open]::details-content) { order: 1; flex-basis: 100%; min-width: 0; }
  }
  .options, .network-choice, .guide, .game-export { font-size: .85rem; min-width: 0; }
  summary { cursor: pointer; min-height: 36px; padding: 6px 0; }
  /* A finger needs more of a line to press than a pointer. */
  @media (pointer: coarse) { summary { min-height: 44px; padding: 10px 0; } }
  /* A button beside a paragraph keeps its own height (OfflineStatus the same). */
  .option-fields { display: flex; align-items: flex-start; gap: 4px 20px; flex-wrap: wrap; background: #0003; padding: 10px; border-radius: 8px; }
  .option-fields label { min-height: 44px; display: flex; gap: 8px; align-items: center; }
  .option-fields p { flex-basis: 100%; margin: 4px 0; max-width: 70ch; }
  /* On a narrow phone, or in large letters, the word's place gives way: the
     row stays one line, and in its panel. */
  .face { white-space: nowrap; min-width: 0; }
  .face > span { width: 5em; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
  input[type=checkbox] { width: 20px; height: 20px; accent-color: var(--gold); }
  .guide-body { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)); gap: 8px 28px; padding: 10px 14px; border-radius: 10px; background: #0003; }
  .guide dl { margin: 0; min-width: 0; }
  /* The browser's own blue cannot be read on the felt. */
  .guide a { color: inherit; }
  .guide dt { font-weight: 600; margin-top: 8px; display: flex; align-items: center; gap: 6px; }
  .guide dd { margin: 2px 0 0; max-width: 62ch; }
  .swatch { display: inline-block; width: 12px; height: 16px; margin-right: 4px; border-radius: 3px; background: var(--ivory); flex: none; }
  .swatch.dora { box-shadow: 0 0 0 2px #e2453d; }
  .swatch.safe { box-shadow: 0 0 0 2px #7fd1a0; }
  .swatch.one-away { outline: 2px dashed #c5cbd3; }
  .swatch.ready { box-shadow: 0 0 0 2px var(--gold); }
  .swatch.marker { box-shadow: 0 0 0 2px #4ea3ff; }
  .swatch.striped { border: 3px solid transparent; background: linear-gradient(var(--ivory),var(--ivory)) padding-box, repeating-linear-gradient(45deg,#e2453d 0 4px,var(--gold) 4px 8px,#7fd1a0 8px 12px) border-box; }
  .swatch.from-draw { background-image: linear-gradient(var(--from-draw-shade), var(--from-draw-shade)); }
  .swatch.claimed { border: 2px solid var(--claimed-border); }
  /* An upright tablet's 768 pixels hold the row's names in a phone's size. In
     their own it broke in two as Trained AI was saved, and the hand moved down
     44 pixels (OfflineStatus the same). */
  @media (max-width: 799.98px) {
    .preferences { column-gap: 12px; }
    .options, .network-choice, .guide, .game-export { font-size: .8rem; }
  }
  @media (max-width: 760.98px) {
    .bar { gap: 8px; flex-wrap: nowrap; }
    h1 { font-size: 1rem; letter-spacing: .1em; }
    .bar select, .restart { padding: 8px; }
    .preferences { gap: 0 16px; }
    .opponents { gap: 5px; }
    .opponents > span { display: none; }
  }
  @media (max-width: 359px) {
    .preferences { column-gap: 8px; }
    .opponents { min-width: 0; }
    .bar select { min-width: 0; max-width: 100%; }
    .restart { white-space: nowrap; flex-shrink: 0; }
  }
  @media (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    .bar, .preferences { grid-column: 1 / -1; }
  }
  .settings-trigger, .mobile-preferences-head, .mobile-new-game { display: none; }

  @media (max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    .bar {
      position: sticky;
      top: 0;
      z-index: 18;
      min-height: 56px;
      padding: 4px 2px;
      gap: 8px;
      border-bottom: 0;
      background: color-mix(in srgb, var(--felt) 92%, transparent);
      backdrop-filter: blur(12px);
    }
    /* Brought into view, by a script or by focus reaching one, the mode
       buttons stop below the bar, which stays at the top of the screen, as
       the standings' heading does. */
    .game-modes, .game-modes button { scroll-margin-top: 72px; }
    h1:not(.beside), .update { margin-right: auto; }
    h1 { font-size: 1rem; letter-spacing: .18em; white-space: nowrap; }
    .update { min-height: 44px; margin-block: 0; padding: 8px 10px; border-color: #ffffff24; border-radius: 12px; }
    /* The bar of an upright phone has no room for both: the site's name gives
       way to Update, and only a screen reader still finds it. */
    @media (max-width: 479.98px) {
      h1.beside { position: absolute; clip-path: inset(50%); }
      .opponents, .opponents select { min-width: 0; }
    }
    .opponents { margin-left: 0; }
    /* Wide enough to show the Trained network with its version, "Trained 0.1.3000", whole: a select cuts its
       text off where its right padding, which holds the chevron, begins. Those sixteen characters take about
       13.5 digit widths (ch) in the fonts phones and desktops draw them in; 44px is the padding and border. */
    .opponents select { --menu-end: 30px; min-height: 44px; width: calc(14ch + 44px); max-width: calc(14ch + 44px); padding: 5px 30px 5px 12px; font-size: .82rem; }
    /* On the narrowest phones the site's name gives the menu the room its
       words of 16 pixels need (app.css). */
    @media (max-width: 359.98px) {
      .bar { gap: 6px; }
      .update { padding: 8px 6px; }
      h1 { font-size: .9rem; letter-spacing: .06em; }
      .opponents select { --menu-end: 26px; padding-left: 8px; }
    }
    .settings-trigger {
      display: inline-flex;
      width: 44px;
      min-height: 44px;
      align-items: center;
      justify-content: center;
      padding: 0;
      flex: none;
      border-color: #ffffff24;
      border-radius: 12px;
      background: #ffffff09;
    }
    .settings-trigger svg { width: 22px; height: 22px; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; }
    .restart { display: none; }

    .preferences.mobile-open :global(details), .preferences.mobile-open .edit-table { flex-basis: 100%; }
    /* On a wide screen an opened section goes below the row of the others'
       names (above). In the dialog they stand one under the other, where
       that sent the section just pressed to the foot of the list. */
    .preferences.mobile-open :global(details[open]) { order: 0; }
    /* It stays at the top as the list scrolls under it, over the dialog's
       padding: Done is an iPhone's only way out of the settings. */
    .mobile-preferences-head {
      position: sticky;
      top: 0;
      z-index: 1;
      display: flex;
      flex-basis: calc(100% + 28px);
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-inline: -14px;
      padding: 14px 14px 6px;
      background: var(--felt-deep);
      font-size: 1rem;
    }
    /* On a screen this low, a laptop's at 400 per cent zoom, it would cover
       half of the dialog and goes with the list. A phone held sideways is
       wider, and keeps Done in view. */
    @media (max-width: 500px) and (max-height: 300px) { .mobile-preferences-head { position: static; } }
    .mobile-preferences-head button { min-height: 44px; padding: 5px 11px; }
    .mobile-new-game { display: block; flex-basis: 100%; margin-bottom: 5px; }
    .preferences :global(.option-fields) { background: rgba(0,0,0,.24); }
  }

  /* Of one height, folded or not: growing as a section opened, from the foot
     of the screen, it took the name from under the finger and put a tick box
     there. */
  .settings-dialog { width: calc(100% - 16px); max-width: 680px; height: min(82dvh, 680px); max-height: min(82dvh, 680px); margin: auto auto max(8px, env(safe-area-inset-bottom)); padding: 0 14px 14px; border: 1px solid rgba(216,161,42,.45); border-radius: 20px; color: var(--ivory); background: var(--felt-deep); box-shadow: 0 22px 70px rgba(0,0,0,.48); overflow: auto; }
  .settings-dialog::backdrop { background: rgba(0,0,0,.58); }
  .preferences.mobile-open { align-items: stretch; align-content: flex-start; gap: 2px 12px; }
</style>
