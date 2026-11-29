<script>
  import { AGENTS, agentName, isTrained } from './agents.js';

  /**
   * The select of an agent, the one way every mode lists them: Guided play's
   * adviser, Physical play's agent and each of Agent watch's seats. Every
   * agent of AGENTS is offered, in its order, as the mode names it
   * (agentName). Trained is listed while the network can be had, and also
   * while it is already the pick, disabled then, so that a saved or default
   * choice still shows rather than a blank select. The caller keeps its label,
   * the select's `label` (its aria-label) and what a change does: `onchange`,
   * and how `value` is bound, to the caller's own state or through a function
   * binding that edits a saved game. Bound either way, `value` reads the
   * caller's pick, by which the rule for Trained is judged. The select is
   * drawn in its caller's styles, which reach it by :global under the
   * caller's own class.
   */
  let { value = $bindable(), trainedAvailable, label, onchange = null } = $props();
</script>

<select bind:value aria-label={label} {onchange}>
  {#each Object.keys(AGENTS) as key (key)}{#if !isTrained(key) || trainedAvailable || value === key}<option value={key} disabled={isTrained(key) && !trainedAvailable}>{agentName(key)}</option>{/if}{/each}
</select>
