<script lang="ts">
  import { untrack } from 'svelte';
  import type { OfflineStatusProps } from './types';
  // network, when given, is the version the page plays, which is the one saved,
  // and runtime where a review's batches run, named "GPU" once on the card.
  let { offline, downloadAi, network = '', runtime = null, open = $bindable(false) }: OfflineStatusProps = $props();
  // The download's button keeps focus while it runs, saying that it cannot be
  // pressed, and goes once all is saved: focus goes on to the section's name.
  let summary = $state<HTMLElement | null>(null), button = $state<HTMLButtonElement | null>(null), held = false;
  $effect.pre(() => { void offline; held = untrack(() => Boolean(button) && document.activeElement === button); });
  $effect(() => { if (!button && held) { held = false; summary?.focus({ preventScroll: true }); } });
</script>

<details class="offline-settings" bind:open>
  <summary data-offline-status bind:this={summary}>{offline.aiReady && offline.coreReady ? 'Offline: game + AI ready' : offline.phase === 'ai' ? (offline.network === 'waiting' ? 'Saving AI… waiting' : `Saving AI… ${offline.progress}%`) : offline.coreReady ? 'Offline: game ready' : 'Offline: not ready'}</summary>
  <div class="option-fields">
    <p data-core-status data-core-ready={offline.coreReady} role="status"><strong>Game and all tile graphics — automatic.</strong>
      {offline.coreWarning || (offline.coreReady
        ? 'Fully saved on this device. Beginner and Club already work offline.'
        : offline.supported === false ? 'Offline storage is unavailable here. The selected tile graphics are loaded for this session.'
        : 'Play can start with the selected tiles while the complete game and every tile graphic save automatically. Stay connected until this status says ready.')}</p>
    <!-- How far a save has got stands beside its line, which a screen reader
         would else read out at every percent. -->
    <p data-ai-status data-runtime={runtime}><span role="status"><strong>Trained AI{network ? ` ${network}` : ''}{runtime === 'webgpu' ? ' · GPU' : ''} — optional.</strong>
      {(offline.phase === 'incomplete' && offline.warning) || (offline.aiReady
        ? 'The network and its runtime are saved too.'
        : offline.phase === 'ai' ? (offline.network === 'waiting' ? 'Waiting for another window to download the trained network…'
          : 'Saving the trained network and runtime…')
        : 'Only the trained network and its runtime need this extra download. Trained opponents and advisers, the default, start it automatically; Beginner and Club never need it.')}</span>{#if offline.phase === 'ai' && !offline.aiReady && offline.network !== 'waiting'}{' '}<span data-figure>{offline.progress}%</span>{/if}</p>
    <!-- The worker says what its build has once it is installed; a save that
         failed before that can be tried again all the same. -->
    {#if offline.runsTrained !== false && (offline.hasModel || offline.phase === 'incomplete') && !offline.aiReady}
      <button class="app-control" data-download-ai bind:this={button} onclick={() => { if (offline.phase !== 'ai') downloadAi(); }}
        disabled={offline.supported === false} aria-disabled={offline.phase === 'ai' ? 'true' : undefined}>{offline.phase === 'incomplete' ? 'Retry trained AI download' : 'Download trained AI for offline play'}</button>
    {/if}
    <p class="offline-detail">{offline.persistent ? 'Persistent storage granted.' : 'Your browser can remove website downloads when storage is low.'} Clearing website data removes downloads. Safari removes everything saved here, matches too, after seven days without a visit, but not from the Home Screen app. On iPhone, check this status inside the Home Screen app before flying.</p>
  </div>
</details>

<style>
  .offline-settings { font-size: .85rem; min-width: 0; }
  summary { cursor: pointer; min-height: 36px; padding: 6px 0; }
  .option-fields { display: flex; align-items: flex-start; gap: 4px 20px; flex-wrap: wrap; background: #0003; padding: 10px; border-radius: 8px; }
  .option-fields p { flex-basis: 100%; margin: 4px 0; max-width: 70ch; }
  @media (max-width: 760.98px) { .offline-settings { font-size: .8rem; } }
  @media (pointer: coarse) { summary { min-height: 44px; padding: 10px 0; } }
</style>
