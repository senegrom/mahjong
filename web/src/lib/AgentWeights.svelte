<script>
  import Tile from './Tile.svelte';
  import { agentName } from './agents.js';
  import { likeliest } from './beliefs.js';
  import { groupPolicyChoices, sameMove } from './action-weights.js';
  import { percent } from './ui.js';
  import { valueWords } from './trained-network.js';
  import { RULE_WORDS, ruleLine, ruleSaid } from './trained-move.js';
  // With `onchoose(choice, press)` each row is a button, which hands on the
  // move and its click, and `verb` is what pressing it does with the move:
  // Play in Agent watch, Record in a guided game.
  // `seats` names the three other seats where the page names its seats by
  // their winds, in the order the network reads them: the next to play, the
  // one across and the one before. Without it they are Right, Opposite and
  // Left of the seat that was asked, as Watch's table has them.
  let { analysis = null, onchoose = null, disabled = false, dora = [], verb = 'Play', seats = null } = $props();
  // What a row's button is called. A button's own name stands in place of all
  // that is drawn in it, so the name says what the row shows: the move, its
  // weight as the row writes it, and that it is the agent's choice. Named by
  // the move alone, every row read alike and no weight was ever heard. A
  // built-in agent has no weights: its row says "Agent choice" in their place.
  const rowName = (choice, weight, conditional, selected) => [
    `${verb}: ${choice.label}`,
    analysis.kind !== 'policy' ? '' : weight == null ? (conditional ? 'not evaluated' : 'unscored')
      : `${percent(weight)}${conditional ? ' given riichi' : ''}`,
    selected ? 'agent choice' : '',
  ].filter(Boolean).join(', ');
  // A signed estimate of the reward the network learned from, which differs
  // between networks: the words name it and say what it pays.
  const worth = value => `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(2)}`;
  const words = valueWords();
  // A share of a hand, read as copies: a guess of .15 against thirteen tiles
  // is about two of them.
  const copies = entry => entry.expected == null
    ? percent(entry.chance)
    : `${entry.expected.toFixed(1)}×`;
  let reads = $derived(analysis?.beliefs?.map(belief => ({ ...belief, top: likeliest(belief, 7) })) ?? []);
  let rows = $derived(analysis?.kind === 'policy'
    ? groupPolicyChoices(analysis.choices) : (analysis?.choices ?? []).map(choice => ({ choice })));
</script>

{#if analysis}
  <section class="weights" aria-label="Agent decision weights">
    <!-- A move one of the last hand's rules made says "by rule" after it,
         the rule's line its title, which a screen reader hears in the tag's
         place: the move's own weight, in the list, did not choose it. -->
    <div class="recommendation"><strong>{agentName(analysis.agent)}</strong><span>Next choice: {analysis.choice.label}{#if analysis.ruled}<span
      aria-hidden="true">{' '}· <span class="rule" title={ruleLine(analysis.ruled)}>{RULE_WORDS.tag}</span></span><span
      class="visually-hidden">{ruleSaid(analysis.ruled)}</span>{/if}</span>
      {#if analysis.value != null}<span class="worth" title={words.title}>{words.label} {worth(analysis.value)}</span>{/if}
    </div>
    {#if analysis.kind === 'policy' || onchoose}<p>{[analysis.kind === 'policy' && 'Weights are preferences, not win probabilities.', onchoose && `Press a move to ${verb.toLowerCase()} it.`].filter(Boolean).join(' ')}</p>{/if}
    {#snippet rowContent(choice, weight, conditional = false)}
      <span class="choice-label">{#if choice.tile}<Tile tile={choice.tile} size="tiny" dora={dora.includes(choice.tile)} />{/if}{choice.label}</span>
      {#if analysis.kind === 'policy' && weight == null}<strong title={conditional ? 'The agent did not evaluate the conditional discard stage' : 'The trained agent scores one kan at a time'}>{conditional ? 'Not evaluated' : 'Unscored'}</strong>
      {:else if analysis.kind === 'policy'}<meter min="0" max="1" value={weight} aria-label={conditional ? `${choice.label}, given riichi` : choice.label}></meter><strong>{percent(weight)}</strong>
      {:else if sameMove(choice, analysis.choice)}<strong>Agent choice</strong>{/if}
    {/snippet}
    {#snippet choiceRow(choice, conditional = false)}
      {@const selected = sameMove(choice, analysis.choice)}
      {@const weight = conditional ? choice.conditionalWeight : choice.weight}
      <div class="weight-row" class:best={selected} data-choice={choice.label}>
        {#if onchoose}
          <button class="choice-action" {disabled} onclick={press => onchoose(choice, press)} aria-label={rowName(choice, weight, conditional, selected)}>{@render rowContent(choice, weight, conditional)}</button>
        {:else}{@render rowContent(choice, weight, conditional)}{/if}
        <!-- The button's name has said it already. -->
        {#if selected && analysis.kind === 'policy'}<span class="selected-label" aria-hidden={onchoose ? 'true' : undefined}>Agent choice</span>{/if}
      </div>
    {/snippet}
    <!-- The box scrolls. Where its rows are no buttons it takes focus itself,
         for the arrow keys to scroll it: Safari gives such a box none. -->
    <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
    <div class="weight-list" tabindex={onchoose ? undefined : 0} role={onchoose ? undefined : 'group'} aria-label={onchoose ? undefined : 'Every move and its weight'}>
      {#each rows as row, index (index)}
        {#if row.choice}{@render choiceRow(row.choice)}
        {:else}
          <div class="reach-group" role="group" aria-label="Riichi declaration and conditional discards">
            <div class="reach-heading"><strong>Declare riichi</strong><meter min="0" max="1" value={row.weight} aria-label="Riichi declaration weight"></meter><strong>{percent(row.weight)}</strong></div>
            {#if row.choices.some(choice => choice.conditionalWeight != null)}<p>Weights of the discard, given riichi.</p>{/if}
            <div class="reach-discards">
              {#each row.choices as choice, index (index)}{@render choiceRow(choice, true)}{/each}
            </div>
          </div>
        {/if}
      {/each}
    </div>
    {#if reads.length}
      <section class="beliefs" aria-label="What the network reads the other hands as">
        <h3>Reading the other hands</h3>
        <p>How many copies of a tile it expects each to hold.</p>
        {#each reads as belief (belief.seat)}
          <div class="belief">
            <span class="who">{seats?.[belief.seat] ?? belief.relative}{#if belief.held != null}<em>{belief.held} tile{belief.held === 1 ? '' : 's'}</em>{/if}</span>
            <span class="guesses">
              {#each belief.top as entry (entry.tile)}
                <span class="guess"><Tile tile={entry.tile} size="tiny" dora={dora.includes(entry.tile)} /><strong>{copies(entry)}</strong></span>
              {/each}
            </span>
          </div>
        {/each}
      </section>
    {/if}
    <!-- Where the numbers come from. It stood above the moves at every
         decision, with the rest up to 80 words, and on a phone put the moves
         a screen lower. -->
    {#if analysis.value != null || reads.length}
      <details class="about"><summary>About these numbers</summary>
        {#if analysis.value != null}<p class="reward-help">{words.help}</p>{/if}
        {#if reads.length}<p>Trained AI learned to read the other hands from the hands themselves, by the discards and calls it can see.</p>{/if}
      </details>
    {/if}
  </section>
{/if}

<style>
  .weights { padding: 14px; border: 1px solid #d8a12a66; border-radius: 12px; background: #0003; min-width: 0; }
  .recommendation { display: flex; flex-wrap: wrap; gap: 6px 16px; }
  .recommendation > span { color: var(--gold-text); }
  /* "by rule", its dotted line saying that its title says more. */
  .rule { text-decoration: underline dotted; text-underline-offset: 3px; cursor: help; }
  p { font-size: .78rem; line-height: 1.45; opacity: .8; margin: 8px 0 12px; }
  .weight-list { max-height: 360px; overflow-y: auto; }
  .weight-row { position: relative; flex-wrap: wrap; display: flex; align-items: center; gap: 8px; padding: 5px 6px; border: 2px solid transparent; border-top-color: #ffffff15; border-radius: 8px; font-size: .82rem; margin-bottom: 4px; }
  .choice-action { display: flex; align-items: center; gap: 8px; width: 100%; min-height: 44px; border: 0; padding: 4px 0; background: transparent; color: inherit; font: inherit; text-align: left; cursor: pointer; }
  .choice-action:focus-visible { outline: 2px solid #4ea3ff; outline-offset: 2px; border-radius: 4px; }
  .choice-action:disabled { opacity: .5; cursor: default; }
  .choice-label { display: flex; align-items: center; gap: 8px; flex: 1; min-width: 0; }
  .weight-row strong { min-width: 56px; text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
  meter { flex-shrink: 0; width: 90px; accent-color: var(--gold); }
  .best { color: var(--gold-text); border-color: #4ea3ff; }
  .selected-label { flex-basis: 100%; font-size: .7rem; }
  .reach-group { margin: 4px 0 10px; border: 1px solid #ffffff28; border-radius: 8px; padding: 8px; }
  .reach-heading { display: flex; align-items: center; gap: 8px; font-size: .82rem; font-variant-numeric: tabular-nums; }
  .reach-heading > strong:first-child { flex: 1; min-width: 0; }
  .reach-heading > strong:last-child { min-width: 56px; text-align: right; }
  .reach-group p { margin: 6px 0; }
  .reach-discards { border-left: 2px solid #ffffff28; padding-left: 4px; }
  .worth { color: var(--gold-text); font-variant-numeric: tabular-nums; }
  .beliefs { margin-top: 14px; padding-top: 12px; border-top: 1px solid #ffffff22; }
  .beliefs h3 { margin: 0; font-size: .84rem; font-weight: 600; }
  .belief { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; padding: 5px 0; border-top: 1px solid #ffffff10; }
  .who { display: flex; align-items: baseline; gap: 6px; min-width: 84px; font-size: .8rem; }
  /* At six tenths the number of tiles was 3.9 to 1 on a phone. */
  .who em { font-style: normal; font-size: .72rem; opacity: .7; font-variant-numeric: tabular-nums; }
  .guesses { display: flex; flex-wrap: wrap; gap: 4px 8px; flex: 1; min-width: 0; }
  .guess { display: flex; align-items: center; gap: 3px; font-size: .76rem; }
  .guess strong { min-width: 0; font-weight: 500; opacity: .85; font-variant-numeric: tabular-nums; }
  .about { margin-top: 10px; }
  .about p { margin-top: 2px; }
  summary { cursor: pointer; min-height: 36px; padding: 6px 0; font-size: .8rem; }
  @media (pointer: coarse) { summary { min-height: 44px; padding: 10px 0; } }
  @media (max-width: 400px) { meter { width: 48px; } }
</style>
