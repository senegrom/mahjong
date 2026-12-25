<script lang="ts">
  import type { PlayerHandProps } from './types';
  import Tile from '../Tile.svelte';
  import HandTile from '../HandTile.svelte';
  import Discards from '../Discards.svelte';
  import Melds from '../Melds.svelte';
  import { heldSafeCount, analyzeDiscards, handDistance, isFuriten, points, shapeWords, unseenTileCounts, waitsLeft } from '../ui.js';
  import { tileWords, SEAT_NAMES as NAMES } from '../tiles.js';

  // Selection and keyboard focus stay owned by App across turn changes.
  // Only read-only presentation and hypothetical discard analysis live here.
  // On a phone held sideways App draws the player's choices here, right
  // under the hand (`controls`). A review shows this hand as one of the
  // table's four, so it can name the tiles for the seat (`handLabel`), make
  // them a list (`listed`), say what the player was doing (`note`) and put
  // words over the tiles its moves concern (`tags`, by each tile's place in
  // the hand).
  let {
    view, engine, closed, hints, busy, blocked, discardChoices, confirmDiscards, picked, selected,
    canDiscard, selectTile, syncHandFocus, handElement = $bindable(null), controls = null,
    handLabel = 'your tiles', listed = false, note = '', tags = null, keys = false, touch = false, tenpaiHands = [],
  }: PlayerHandProps = $props();
  let me = $derived(view?.seats[0]);
  let handTiles = $derived(me ? [...me.hand, ...(me.drawn ? [me.drawn] : [])] : []);
  let myTurn = $derived(view?.phase === 'act' && me?.turn);
  let shownDora = $derived(hints ? (view?.dora_types ?? []) : []);
  let safeCount = $derived(heldSafeCount(view));
  let previewIndex = $derived(selected ?? picked);
  let previewTile = $derived(previewIndex === null ? null : handTiles[previewIndex] ?? null);
  // Recompute once when the engine offers a new decision, not on every hover,
  // selection or animation frame. The selected tile and all readiness rings
  // use the same hypothetical-discard results, including open hands.
  let discardHints = $derived(hints && myTurn && !busy && !blocked && !closed
    ? analyzeDiscards(engine, discardChoices) : new Map());
  let discardHint = $derived(previewTile ? discardHints.get(previewTile) ?? null : null);
  let displayWaits = $derived(discardHint?.waits ?? view?.waits ?? []);
  let distance = $derived(handDistance(view, discardHints, discardHint));
  let remainingByTile = $derived(hints && view ? unseenTileCounts(view, tenpaiHands) : new Map());
  let displayLeft = $derived(discardHint?.waits_left ?? waitsLeft(view, remainingByTile));
  // A hand of fourteen that some discard leaves waiting: how to see the
  // waits without throwing a tile. A press throws one unless Select before
  // discarding is on, and the arrow keys preview each where the hand's keys
  // are on.
  let readyWords = $derived(confirmDiscards ? 'Select a discard to see its waits'
    : keys ? `${shapeWords(0)}: the arrow keys show each discard's waits` : shapeWords(0));
  // A selected tile is thrown by a second press on it. The button that says so
  // too comes after the seat's discards, below the screen of a phone or of a
  // tablet held sideways; this line is in sight wherever the hand is.
  let again = $derived(confirmDiscards && myTurn && selected !== null && previewTile
    ? `${touch ? 'Tap' : 'Press'} again to discard ${tileWords(previewTile)}` : '');
  // Marked for as long as it lasts, and said once as it begins.
  let furiten = $derived(hints && view && view.phase !== 'over' && isFuriten(view));
</script>

<section class="mine" class:turn={myTurn} class:listed class:over={view.phase === 'over'} aria-label="your seat">
  <header>
    <strong>You are {NAMES[me.seat]}</strong>
    <span class="score">{points(me.score)}</span>
    {#if me.seat === 'east'}<span class="my-dealer">Dealer</span>{/if}
    {#if me.riichi}<span class="riichi">Riichi</span>{/if}
    {#if furiten}<span class="furiten" title="One of your waits is among your discards, or you let a winning tile pass. Your own draw can still win.">Furiten · no ron</span>{/if}
    {#if !listed}<span class="visually-hidden" role="status">{furiten ? 'You are furiten: no win on a discard.' : ''}</span>{/if}
    {#if note}<span class="note">{note}</span>{/if}
    {#if hints}
      <span class="hint">
        {#if !discardHint && view.shanten < 0}{shapeWords(view.shanten)}
        {:else if displayWaits.length}
          {discardHint ? (again ? `${again} and wait on` : `After discarding ${tileWords(previewTile)}, waiting on`) : me.riichi || !me.drawn ? 'Waiting on' : 'Wait before this draw:'}
          {#each displayWaits as wait, index (index)}
            <span class="wait"><Tile tile={wait} size="tiny" dora={shownDora.includes(wait)} /><span class="remaining" class:none={displayLeft[index] === 0} role="img" aria-label="{displayLeft[index]} unseen">{displayLeft[index]}</span></span>
          {/each}
        {:else if distance === 0}
          {readyWords}
        {:else}
          {#if discardHint}{again || `After discarding ${tileWords(previewTile)}`}: {/if}
          {shapeWords(distance)}
        {/if}
      </span>
    {:else if again}<span class="hint">{again}</span>
    {/if}
  </header>
  {#if hints && (safeCount || view.dora.length)}
    <div class="hand-facts">
      {#if safeCount}<span class="safe-note">{safeCount} held tile{safeCount === 1 ? '' : 's'} safe against declared riichi</span>{/if}
      {#if view.dora.length}<span class="dora-note">{view.dora.length} dora han in hand</span>{/if}
    </div>
  {/if}
  <!-- A tile is a toggle only while a press selects it for confirmation.
       Without confirmation a press discards it, so it is a plain button.
       Either way the arrow keys' marker is drawn as a selection is, but is
       not announced as pressed: only the tile a press selected is. -->
  <div class="hand" class:has-draw={Boolean(me.drawn)} role={listed ? 'list' : 'group'} aria-label={handLabel} aria-describedby={view.phase === 'over' ? undefined : 'hand-help'} tabindex="-1" bind:this={handElement} onfocusin={syncHandFocus}>
    {#each handTiles as tile, index (index)}
      <HandTile {tile} {listed} tag={tags ? (tags[index] ?? []) : null} handIndex={index} onclick={(_: string, event: MouseEvent) => selectTile(tile, index, event)} toggle={confirmDiscards}
        disabled={!canDiscard(tile)} muted={view.phase === 'over'} selected={myTurn && (picked === index || selected === index)}
        pressed={myTurn && selected === index}
        drawn={Boolean(me.drawn) && index === me.hand.length}
        discardShanten={discardHints.get(tile)?.shanten ?? null}
        remaining={remainingByTile.get(tile) ?? null} showRemaining={hints}
        safe={hints && view.phase !== 'over' && view.safe.includes(tile)} dora={shownDora.includes(tile)} />
    {/each}
  </div>
  {@render controls?.()}
  {#if me.melds.length}<div class="my-melds"><Melds melds={me.melds} size="small" dora={shownDora} /></div>{/if}
  <div class="own-discards">
    <span class="caption">Your discards ({me.discards.length})</span>
    <Discards discards={me.discards} compact={false} dora={shownDora} />
  </div>
</section>

<style>
  .mine { display: grid; gap: 10px; padding: 10px 12px; border-radius: 12px; background: #0004; border: 1px solid #d8a12a60; min-width: 0; }
  .mine header { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; font-size: .9rem; }
  .score { font-variant-numeric: tabular-nums; }
  .riichi { color: var(--warning-text); font-weight: 600; }
  .furiten { padding: 1px 8px; border: 1px solid var(--warning-text); border-radius: 999px; background: rgba(255,184,164,.14); color: var(--warning-text); font-size: .76rem; font-weight: 700; }
  /* As a review's seats say it: a word beside the gold edge of the turn. */
  .note { padding: 1px 7px; border-radius: 999px; background: rgba(216,161,42,.16); color: var(--gold-text); font-size: .7rem; font-weight: 650; }
  .hint { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 5px; margin-left: auto; font-size: .85rem; }
  .hand-facts { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: .8rem; }
  .safe-note { color: #9cddb5; }
  .dora-note { color: var(--gold-text); }
  .hand { --draw-gap: 18px; display: flex; gap: 5px; align-items: flex-end; flex-wrap: wrap; padding: 6px 4px; min-width: 0; }
  /* The hand takes focus on every turn, so its ring is a hint, not a
     frame: softer than a control's, and set out from the tiles. */
  .hand:focus-visible { border-radius: 8px; outline: 2px solid rgba(216, 161, 42, 0.45); outline-offset: 6px; }
  .my-melds { padding: 4px; }
  /* Always in view: the row is your furiten record and what the table
     sees of you, so it is not folded away on any screen. */
  .own-discards { display: grid; gap: 4px; }
  .own-discards .caption { font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; opacity: .8; }
  @media (max-width: 760.98px) {
    .mine { padding: 8px; gap: 4px; }
    .mine header { font-size: .8rem; }
    .hint { margin-left: 0; font-size: .75rem; }
    /* A selected tile rises six pixels, and its ring three more: under the
       numbers of the row above. The foot gives those four pixels back, for
       the turn's line to stay on the smallest phone's screen. */
    .hand { display: grid; grid-template-columns: repeat(7,minmax(0,1fr)); gap: 10px 6px; padding: 6px 3px 2px; }
    .hand :global(button.tile) { width: 100%; min-height: 44px; }
  }
  @media (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    .mine { padding: 6px 8px; gap: 4px; }
    .mine header { font-size: .8rem; }
    .hand { display: grid; grid-template-columns: repeat(7,minmax(0,44px)); gap: 10px 5px; padding: 6px 3px; }
    .own-discards .caption { font-size: .62rem; }
    .hand :global(button.tile) { width: 100%; min-height: 44px; }
    .hint { margin-left: 0; }
  }
  /* Held sideways, a phone's screen has room under the game's bar for the
     hand and the choices drawn under it (App) only at the size the hand
     has on a wider phone held sideways, so the tiles stay 44 pixels wide
     under 640 pixels wide too, rather than a seventh of the width, which
     made the hand alone taller than the room. A finished hand, shown with
     its result, and a review's, one of four, keep their size. */
  @media (max-height: 500.98px) and (orientation: landscape) {
    .mine:not(.listed):not(.over) .hand { grid-template-columns: repeat(7,minmax(0,44px)); }
  }

  .my-dealer {
    padding: 1px 7px;
    border: 1px solid rgba(216, 161, 42, .55);
    border-radius: 999px;
    color: var(--gold-text);
    font-size: .66rem;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
  }

  .mine.turn {
    border-color: rgba(216, 161, 42, .9);
    box-shadow: 0 0 0 1px rgba(216, 161, 42, .16), 0 0 24px rgba(216, 161, 42, .10);
  }

  /* Counts sit below both hand tiles and wait tiles; never cover artwork. */
  .wait {
    position: static;
    display: inline-grid;
    justify-items: center;
    align-items: end;
    gap: 3px;
    margin-right: 5px;
  }
  .remaining {
    position: static;
    min-width: 18px;
    padding: 2px 3px 0;
    border-top: 1px solid rgba(247, 242, 228, .26);
    border-radius: 0;
    background: none;
    color: rgba(247, 242, 228, .75);
    font-size: .62rem;
    text-align: center;
    font-weight: 650;
    line-height: 1;
  }
  .remaining.none {
    border-color: rgba(255, 184, 164, .55);
    background: none;
    color: var(--warning-text);
  }

  .hand :global(.hand-tile[data-hand-drawn=true]) { margin-inline-start: var(--draw-gap); }

  /* A review may draw the hand smaller where it has less room than play's
     table (--mine-tile); play sets its own below. */
  @media (min-width: 761px) and (min-height: 501px) {
    .mine {
      --tile-width: var(--mine-tile, 52px);
      padding: 14px 16px;
      border-radius: 16px;
      background: rgba(4, 30, 20, .43);
      box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
    }
  }
  /* In play the hand is one row from 761 pixels wide, and fourteen tiles of
     52 pixels, their gaps, the drawn tile's and the hand's padding take 819
     pixels of the seat's inside, which a window has from 889 pixels wide.
     Under that the tile just drawn wrapped onto a row of its own, and the
     seat grew and shrank by a row at every turn, on an upright tablet as in
     a narrow window. So the seat is measured, as a container, which counts a
     scrollbar and a zoomed page as they are, and the hand's tiles are as
     wide as fourteen fit with three pixels to spare: 52 pixels from a seat
     822 wide inside, 48 from 766, 44 from 710 and 40 under that (a window
     761 wide leaves 674 beside a scrollbar, and forty-pixel tiles take
     651). The called sets and the discards under the hand keep their size. */
  @media (min-width: 761px) and (min-height: 501px) {
    .mine:not(.listed) { container: mine / inline-size; }
  }
  @container mine (max-width: 821.98px) { .hand { --tile-width: 48px; } }
  @container mine (max-width: 765.98px) { .hand { --tile-width: 44px; } }
  @container mine (max-width: 709.98px) { .hand { --tile-width: 40px; } }
  /* A browser without container queries steps by the window's width instead,
     each step counted with a scrollbar's 17 pixels and seven to spare. */
  @supports not (container-type: inline-size) {
    @media (min-width: 761px) and (max-width: 912.98px) and (min-height: 501px) {
      .mine:not(.listed) .hand { --tile-width: 48px; }
    }
    @media (min-width: 761px) and (max-width: 856.98px) and (min-height: 501px) {
      .mine:not(.listed) .hand { --tile-width: 44px; }
    }
    @media (min-width: 761px) and (max-width: 800.98px) and (min-height: 501px) {
      .mine:not(.listed) .hand { --tile-width: 40px; }
    }
  }

  @media (max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    .mine { border-radius: 15px; background: rgba(3,29,19,.40); }
    .hand { --draw-gap: 14px; }
    .hand :global(.hand-tile) { width: 100%; }
    .hand.has-draw { padding-inline-end: calc(3px + var(--draw-gap)); }
  }
</style>
