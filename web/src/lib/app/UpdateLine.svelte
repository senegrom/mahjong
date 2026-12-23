<script lang="ts">
  import type { UpdateLineProps } from './types';
  // A new version never takes over by itself, whatever the mode: it waits
  // here for the player's press.
  let { ready = false, mode, take }: UpdateLineProps = $props();
  const TAKING = 'Updating…';
  let said = $state('');
  async function update() {
    if (said === TAKING) return;
    said = TAKING;
    said = await take() || TAKING;
  }
</script>

<!-- A screen reader hears a status line only once it knows it, so this one
     waits in the page, empty and out of sight, before its words arrive. -->
<div class="update-line" class:visually-hidden={!ready} data-update>
  <p role="status">{ready ? said || 'A new version is ready.' : ''}</p>
  {#if ready}
    <button class="app-control" aria-disabled={said === TAKING} onclick={update}
      title={mode === 'watch' ? 'The page loads again, and the watched game ends.' : 'The page loads again. What you were playing is kept.'}>Update</button>
  {/if}
</div>

<style>
  .update-line { grid-column: 1 / -1; display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px; font-size: .85rem; }
  .update-line p { margin: 0; }
  .update-line button { min-height: 36px; padding: 4px 14px; }
  /* A finger needs more to press than a pointer. */
  @media (pointer: coarse) { .update-line button { min-height: 44px; } }
</style>
