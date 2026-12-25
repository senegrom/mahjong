<script>
  import Tile from './Tile.svelte';
  import { tileWords } from './tiles.js';

  /**
   * A discard row, six to a line as at a real table, with the riichi
   * declaration turned sideways, tiles thrown straight from the draw
   * shaded darker, and claimed tiles bordered in dark green. The tile's
   * name says the same, for the pointer and for screen readers.
   *
   * `marked` is the index of a tile outlined in gold: in a review, the tile
   * on offer at a decision that answers it, in the row of the seat that let
   * it go, whose edge is the same gold (Seat). Its name says so too.
   */
  let { discards = [], compact = false, dora = [], marked = null } = $props();
</script>

{#snippet thrown(discard, offered)}
  <Tile
    tile={discard.tile}
    rotated={discard.riichi}
    claimed={discard.claimed}
    fromDraw={discard.drawn}
    dora={dora.includes(discard.tile)}
    size={compact ? 'tiny' : 'small'}
    title={`${tileWords(discard.tile)}${discard.claimed ? ', claimed' : ''}${discard.riichi ? ', riichi declaration' : ''}${discard.drawn ? ', discarded from the draw' : ''}${dora.includes(discard.tile) ? ', dora' : ''}${offered ? ', the tile on offer' : ''}`}
  />
{/snippet}

<div class="pool" class:compact role="group" aria-label="discards">
  {#each discards as discard, index (index)}
    {#if index === marked}<span class="offered">{@render thrown(discard, true)}</span>{:else}{@render thrown(discard, false)}{/if}
  {/each}
</div>

<style>
  .pool {
    /* How wide a tile is drawn here (Tile), and the gap between two. */
    --wide: calc(var(--tile-width) * 0.62);
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    align-content: flex-start;
    gap: 2px var(--pool-gap, 2px);
    /* Six to a row, a riichi's tile among them, which lies a third wider: a
       seventh never fits, and no row is as wide as another needs, which left
       a hole in it. The pixel to spare is for a browser that rounds. */
    max-width: calc(var(--wide) * 19 / 3 + 5 * var(--pool-gap, 2px) + 1px);
    /* The player's own row sits directly above their hand, so it grows
       rather than reserving space that would push the hand down. */
    min-height: calc(var(--wide) * 1.35);
  }

  /* Keep the caption visible, without reserving a blank row before any discard. */
  .pool:not(.compact):empty { min-height: 0; }

  /* The tile on offer: a gold outline around the tile, in the gap the row
     leaves between tiles, so it covers none of its neighbours and moves
     nothing as it comes and goes. It lies over a dora's ring, which the
     tile's shine and its name still give. */
  .offered {
    display: inline-flex;
    border-radius: 4px;
    outline: 2px solid var(--gold);
  }

  .compact {
    --wide: calc(var(--tile-width) * 0.5);
    min-height: calc(var(--wide) * 1.35 * 3);
  }

  /* Down a phone the seats are stacked, so reserved space costs scrolling
     rather than steadiness. The rows grow as the discards come. */
  @media (max-width: 760.98px) {
    .compact {
      min-height: calc(var(--wide) * 1.35);
    }
  }
</style>
