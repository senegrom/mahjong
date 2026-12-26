<script>
  import { tick, untrack } from 'svelte';
  import { settle_physical } from '../wasm/riichi.js';
  import { WINDS, tileWords } from './tiles.js';
  import { endsGame, viewMelds } from './guided-game.js';
  import TileEntry from './TileEntry.svelte';
  import Tile from './Tile.svelte';
  import Melds from './Melds.svelte';
  import { tilesFor, litWords, noteFor, isCircumstance } from './yaku.js';
  import { byMouse, points, signed } from './ui.js';

  /** Physical facts consumed by the Rust settlement adapter.
   * @typedef {object} PhysicalSettlementInput
   * @property {boolean} confirmed_no_furiten
   * @property {number[]} winners
   * @property {string[][]} hands
   * @property {string | null} winning_tile
   * @property {string[]} ura
   * @property {boolean[]} tenpai
   */

  // Keep the public `state` prop without shadowing Svelte's $state rune.
  // `onsettle(input, press)` and `onnext(repeat, press)` take the click too.
  // `ondraft(draft)` is told what the form holds as it changes (below).
  // `onmanual(press)` ends the hand by hand in place of a settlement, and
  // `onend(repeat, press)` the game after this hand, as `onnext` deals another.
  let { state: gameState, onsettle, onnext, onend = null, onmanual = null, ondraft = null } = $props();
  let ending = $derived(gameState.ending);
  let p = $derived(ending.position);
  // What the form held when the game was last saved (`state.draft`,
  // guided-settlement.js): the form starts from it, so a reload at the
  // result, a look at another mode or a tab the phone let go brings back the
  // revealed hands instead of an empty form. The recorded winners and the
  // riichi players stay ticked whatever it says.
  const kept = untrack(() => JSON.parse(JSON.stringify(gameState.draft ?? null)));
  let selected = $state(untrack(() => WINDS.map((_, i) => ending.winners.includes(i) || Boolean(kept?.selected[i]))));
  let tenpai = $state(untrack(() => p.players.map((player, i) => player.riichi !== 'none' || Boolean(kept?.tenpai[i]))));
  let hands = $state(kept?.hands ?? [[], [], [], []]);
  let winning = $state(kept?.winning ?? []), ura = $state(kept?.ura ?? []);
  let confirmedNoFuriten = $state(kept?.confirmed ?? false);
  // The form as it stands, handed up to be saved with the game whenever it
  // changes. Nothing is handed up until something is typed, nor once the
  // hand is settled, when the settlement keeps the input it was made from.
  let draft = $derived(JSON.stringify({ selected, tenpai, hands, winning, ura, confirmed: confirmedNoFuriten }));
  let handed = untrack(() => draft);
  $effect(() => {
    if (draft === handed) return;
    handed = draft;
    untrack(() => { if (!gameState.settlement) ondraft?.(JSON.parse(draft)); });
  });
  let unknownRon = $derived(ending.kind === 'ron' && p.players.some((player, i) => selected[i] && !player.hand.length));
  let preview = $state(null), failure = $state('');
  let draw = $derived(ending.kind === 'draw');
  let needsUra = $derived(!draw && p.players.some((player, i) => selected[i] && player.riichi !== 'none'));
  // How many tiles a revealed hand's field takes: without its sets, and
  // without the tile it won on, which the scorer's own count takes in.
  const standing = player => 13 - 3 * player.melds.length;
  const wanted = player => `${standing(player)} tile${standing(player) === 1 ? '' : 's'}`;
  const asked = (player, i) => !player.hand.length && (draw ? tenpai[i] : selected[i]);
  let unfinished = $derived(p.players.findIndex((player, i) => asked(player, i) && hands[i].length !== standing(player)));
  /** @type {PhysicalSettlementInput} */
  let input = $derived({
    confirmed_no_furiten: confirmedNoFuriten,
    winners: draw ? [] : selected.flatMap((yes, i) => yes ? [i] : []),
    hands: hands.map((tiles, i) => !p.players[i].hand.length && (draw ? tenpai[i] : selected[i]) ? tiles : []),
    winning_tile: ending.kind === 'tsumo' && p.phase === 'draw' ? winning[0] ?? null : null,
    ura: needsUra ? ura : [],
    tenpai: draw ? tenpai : [false, false, false, false],
  });
  let inputKey = $derived(JSON.stringify(input));
  let result = $derived(gameState.settlement ?? preview);
  let last = $derived(Boolean(result) && endsGame(p, result.repeat));
  // What each has won or lost over the whole hand is a figure of its own only
  // where a riichi was declared in it, whose bet was paid at once.
  let whole = $derived(!result || !gameState.opening ? null : result.after.map((score, i) => score - gameState.opening[i]));
  let betsPaid = $derived(Boolean(whole) && whole.some((change, i) => change !== result.deltas[i]));
  // The scorer names a set by its tile's code, "Set of 5z". It is put into
  // words here: a settled hand is saved with the scorer's own, and is compared
  // with them as it is read back.
  const fuWords = reason => reason.replace(/\b[1-9][mpsz]$/, code => tileWords(code));
  $effect(() => { inputKey; preview = null; failure = ''; });
  // The preview comes under the button: a screen reader hears whose hand it
  // is, and for how much, from a line that was there before it.
  let said = $derived(!preview ? '' : `Settlement preview: ${draw ? `tenpai ${preview.tenpai.map(i => WINDS[i]).join(', ') || 'none'}`
    : preview.winners.map(winner => `${WINDS[winner.seat]}, ${winner.limit ?? `${winner.han} han, ${winner.fu} minipoints`}`).join('; ')}.`);
  // The settlement or the refusal comes under the button, which may be the
  // last thing on the screen: the page moves by as little as shows which.
  let answer = $state(null);
  async function calculate() {
    try {
      if (unfinished >= 0) throw new Error(`${WINDS[unfinished]} needs ${wanted(p.players[unfinished])} here, and has ${hands[unfinished].length}`);
      preview = settle_physical(JSON.parse(JSON.stringify(ending)), JSON.parse(inputKey)); failure = '';
    } catch (error) { failure = error.message ?? String(error); preview = null; }
    await tick();
    answer?.scrollIntoView({ block: 'nearest' });
  }
  // Which yaku the reader is asking about, and the tiles that make it. Kept
  // raw: it is compared with the very yaku drawn (`showing`), and wrapped by
  // `$state` it is another object than the one in the guide's raw record.
  let asking = $state.raw(null);
  let shape = $derived(asking ? new Set(tilesFor(asking.yaku, asking.win)) : null);
  const handOf = winner => ({ hand: winner.hand, winning_tile: winner.winning_tile,
    scoring: winner.scoring, melds: viewMelds(p.players[winner.seat]) });
  const ask = (winner, yaku) => { asking = { seat: winner.seat, yaku, win: handOf(winner) }; };
  const stopAsking = () => { asking = null; };
  const showing = (winner, yaku) => asking?.seat === winner.seat && asking?.yaku === yaku;
</script>

<section class="guided-result" aria-label="Guided hand settlement">
  <p class="visually-hidden" role="status">{said}</p>
  {#if !gameState.settlement}
    <h4>{draw ? 'Confirm revealed tenpai hands' : 'Confirm the winning hand'} </h4>
    {#if p.players.some(asked)}<p>Enter only tiles revealed at the table; called sets are already recorded.</p>{/if}
    {#if ending.kind === 'ron'}
      <p>Winning tile <Tile tile={p.pending} size="tiny" /> · from {WINDS[p.turn]}. Select all simultaneous ron winners.</p>
      <div class="flags">{#each WINDS as wind, i (wind)}{#if i !== p.turn}
        <label><input type="checkbox" bind:checked={selected[i]} disabled={ending.winners.includes(i)} /> {wind} wins</label>
      {/if}{/each}</div>
    {:else if ending.kind === 'tsumo'}
      {#if p.phase === 'draw'}
        <TileEntry label="Winning drawn tile" tiles={winning} limit={1} expanded onchange={tiles => { winning = tiles; }} />
      {:else}<p>Winning tile <Tile tile={p.drawn} size="tiny" /></p>{/if}
    {:else}
      <p>Riichi players must reveal tenpai. A player without riichi may declare noten. The engine checks every declared tenpai hand.</p>
      <div class="flags">{#each WINDS as wind, i (wind)}
        <label><input type="checkbox" bind:checked={tenpai[i]} disabled={p.players[i].riichi !== 'none'} /> {wind} declares tenpai</label>
      {/each}</div>
    {/if}
    {#each p.players as player, i (i)}
      {#if asked(player, i)}
        <TileEntry label={`${WINDS[i]} revealed concealed hand`} tiles={hands[i]} limit={standing(player)}
          expanded onchange={tiles => { hands[i] = tiles; }} />
        <p>Enter {wanted(player)}, excluding {draw ? '' : 'the winning tile and '}all called sets.</p>
      {/if}
    {/each}
    {#if unknownRon}<label class="furiten-confirm"><input type="checkbox" bind:checked={confirmedNoFuriten} /> All selected ron winners confirm no temporary or riichi furiten from passing a win.</label>{/if}
    {#if needsUra}
      <TileEntry label="Revealed ura-dora indicators" tiles={ura} limit={p.indicators.length} expanded onchange={tiles => { ura = tiles; }} />
      <p>{p.indicators.length === 1 ? 'Enter the ura indicator, even when it adds no han.' : `Enter all ${p.indicators.length} ura indicators, even when they add no han.`}</p>
    {/if}
    <button class="primary" onclick={calculate}>Calculate hand settlement</button>
    {#if onmanual}<button onclick={press => onmanual(press)}>End it by hand instead</button>{/if}
    {#if failure}<p class="answer" role="alert" bind:this={answer}>{failure}</p>{/if}
  {/if}

  {#if result}
    <h4 class="answer" bind:this={answer}>{gameState.settlement ? 'Points applied' : 'Settlement preview'}</h4>
    {#each result.winners as winner (winner.seat)}
      <article aria-label={`${WINDS[winner.seat]} scored hand`}>
        <h4>{WINDS[winner.seat]} · {winner.limit ?? `${winner.han} han · ${winner.fu} minipoints`}</h4>
        <div class="tiles">{#each winner.hand as tile, i (i)}<Tile {tile} size="tiny"
          inShape={asking?.seat === winner.seat && Boolean(shape?.has(`hand:${i}`))} />{/each}</div>
        <Melds melds={viewMelds(p.players[winner.seat])} size="tiny"
          shape={asking?.seat === winner.seat ? shape : null} />
        <p>Winning tile <Tile tile={winner.winning_tile} size="tiny"
          inShape={asking?.seat === winner.seat && Boolean(shape?.has('won'))} /></p>
        <ul class="yaku">{#each winner.yaku as yaku, i (yaku.id ?? `${yaku.name}:${i}`)}
          <li>
            <button type="button" class="yaku-name" class:asking={showing(winner, yaku)}
              onmouseenter={byMouse(() => ask(winner, yaku))} onmouseleave={byMouse(stopAsking)}
              onfocus={() => ask(winner, yaku)} onblur={byMouse(stopAsking)}
              onclick={() => ask(winner, yaku)}>
              {yaku.name} · {yaku.yakuman ? 'yakuman' : `${yaku.han} han`}
            </button>
            {#if showing(winner, yaku)}
              <p class="yaku-note" role="status">{noteFor(yaku.name)}
                {#if shape?.size}<span class="lit">The tiles that make it are lifted above<span class="visually-hidden">: {litWords(shape, asking.win)}</span>.</span>
                {:else if isCircumstance(yaku.name)}<span class="lit">It is about how the hand was won, so no tile makes it.</span>
                {:else}<span class="lit">Tile attribution is unavailable for this saved result.</span>{/if}
              </p>
            {/if}
          </li>
        {/each}</ul>
        <p>{#if winner.limit === 'yakuman'}Total: yakuman. Dora add nothing to it.{:else}Dora: {winner.dora} han · Ura-dora: {winner.ura_dora} han · Total: {winner.han} han{/if}</p>
        <div class="tiles" role="group" aria-label={`${WINDS[winner.seat]} dora indicators`}><span>Dora indicators</span>{#each winner.indicators as tile, i (i)}<Tile {tile} size="tiny" />{/each}</div>
        {#if winner.ura_indicators.length}<div class="tiles" role="group" aria-label={`${WINDS[winner.seat]} ura-dora indicators`}><span>Ura-dora indicators</span>{#each winner.ura_indicators as tile, i (i)}<Tile {tile} size="tiny" />{/each}</div>{/if}
        {#if winner.fu_detail.length}<details><summary>Minipoints · {winner.fu}</summary><ul>{#each winner.fu_detail as [reason, fu], i (i)}<li>{fuWords(reason)}: {fu}</li>{/each}</ul></details>{/if}
      </article>
    {/each}
    {#if draw}<p>Tenpai: {result.tenpai.length ? result.tenpai.map(i => WINDS[i]).join(', ') : 'none'}.</p>{/if}
    <div class="ledger"><table aria-label="Guided score changes"><thead><tr><th>Seat</th><th>Change</th>{#if betsPaid}<th>Whole hand</th>{/if}<th>Points</th></tr></thead><tbody>
      {#each WINDS as wind, i (wind)}<tr><th>{wind}</th><td>{signed(result.deltas[i])}</td>{#if betsPaid}<td>{signed(whole[i])}</td>{/if}<td>{points(result.after[i])}</td></tr>{/each}
    </tbody></table></div>
    {#if !draw && (p.counters || result.sticks_before)}<p>The change includes honba and riichi bets.</p>{/if}
    {#if betsPaid}<p>Riichi bets were paid as they were declared; the whole hand counts them.</p>{/if}
    <p>{#if result.sticks_before || result.sticks_after}Riichi bets: {result.sticks_before} → {result.sticks_after}.{' '}{/if}{#if last}The game ends.{:else}Dealer {result.repeat ? 'repeats' : 'moves'}; next hand has {result.next_counters} honba.{/if}</p>
    {#if result.refunded_riichi != null}<p>{WINDS[result.refunded_riichi]}’s 1,000-point declaration bet is refunded because the declaration discard was won on.</p>{/if}
    <!-- Each takes its button from the page, so the click goes with it for
         focus to be handed on (GuidedPlay). -->
    {#if gameState.settlement}<button class="primary" onclick={press => onnext(result.repeat, press)}>{last ? 'Final standings' : `Next hand · dealer ${result.repeat ? 'repeats' : 'moves'}`}</button>
      {#if onend && !last}<button onclick={press => onend(result.repeat, press)}>End the game here</button>{/if}
    {:else}<button class="primary" onclick={press => onsettle(JSON.parse(inputKey), press)}>Apply settlement</button>{/if}
  {/if}
</section>

<style>
  /* The yaku name is the control: hovering or tabbing to it explains the
     yaku and lifts the tiles that make it. */
  .yaku { list-style: none; margin: 0; padding: 0; }
  .yaku-name { display: block; width: 100%; min-height: 24px; padding: 1px 0; border: 0; background: none;
    color: inherit; font: inherit; text-align: left; cursor: help; }
  /* As high under a finger as on Play's result. */
  @media (pointer: coarse) { .yaku-name { min-height: 32px; } }
  .yaku-name:hover, .yaku-name.asking { color: var(--gold-text, #f0c869); }
  .yaku-name:focus-visible { outline: 2px solid var(--gold, #d8a12a); outline-offset: 2px; border-radius: 4px; }
  .yaku-note { margin: 2px 0 6px; font-size: .85rem; line-height: 1.35; opacity: .9; }
  .yaku-note .lit { display: block; opacity: .7; font-size: .8rem; }
  /* Under a mouse the words lie over what is below them, as in Play's result
     (ScoreScreen): in the page they pushed the points and the button under
     them down, and back, at every name the mouse passed. */
  @media not all and (pointer: coarse) {
    .yaku li { position: relative; }
    .yaku-note { position: absolute; z-index: 3; top: calc(100% + 2px); left: 0; right: 0; margin: 0; padding: 8px 10px; border: 1px solid rgba(216,161,42,.45);
      border-radius: 8px; background: var(--felt-deep); box-shadow: 0 8px 24px rgba(0,0,0,.4); opacity: 1; pointer-events: none; }
  }

  .guided-result, article { display: grid; gap: 12px; min-width: 0; }
  h4, p, ul { margin: 0; }
  h4 { font-size: 1rem; } p, li, label, table { font-size: .84rem; line-height: 1.5; }
  p :global(.tile) { vertical-align: middle; }
  article { padding: 12px; border: 1px solid #ffffff33; border-radius: 10px; }
  .flags, .tiles { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .furiten-confirm, .flags label { display: flex; gap: 8px; align-items: center; min-height: 44px; }
  input { flex: none; width: 20px; height: 20px; accent-color: var(--gold); }
  .ledger { overflow-x: auto; } table { width: 100%; border-collapse: collapse; }
  th, td { padding: 8px; text-align: right; white-space: nowrap; border-bottom: 1px solid #ffffff33; }
  /* The points, last in their row, are what a table with sticks needs, and
     were cut off on a small phone. "Whole hand" takes two lines there. */
  thead th { white-space: normal; vertical-align: bottom; }
  @media (max-width: 359.98px) { th, td { padding-inline: 5px; } }
  th:first-child { text-align: left; }
  /* What is not the main step is the guide's own plain button: without a
     ground of its own it was the browser's, pale words on white. */
  button { min-height: 48px; color: inherit; background: #0004; border: 1px solid #ffffff55; border-radius: 8px; padding: 10px 16px; font: inherit; cursor: pointer; justify-self: start; }
  /* Its edge is not seen but in Windows' high contrast, where it is all that
     makes a button of the words. */
  .primary { background: var(--button-accent); color: var(--button-text); border-color: transparent; font-weight: 600; }
  [role=alert] { color: var(--warning-text); }
  /* Brought into view as it answers, the preview's heading with the first line under it. */
  .answer { scroll-margin: 8px 0; } h4.answer { scroll-margin-bottom: 72px; }
  summary { cursor: pointer; min-height: 44px; padding-block: 11px; }
</style>
