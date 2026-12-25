<script>
  import { TREND_WINDOW, judgedBy, matchedShare } from './review-trend.js';
  import { playedNetwork, trainedName } from './trained-network.js';

  /**
   * How much of this game matched Trained AI, against the games reviewed
   * before it in this browser: the figure, its change from the earlier games'
   * average, and the last dozen games as a line, with a table of the same.
   * Matching Trained AI is not the same as playing well, so the change is
   * stated, not coloured as good or bad. Another version of Trained AI judges
   * differently, so only the games judged by the version this page plays are
   * compared and shown; the rest wait for that version to be picked again.
   * Nor are the games it judged before the review averaged over the suits
   * (review-trend.js): the note on the games not counted counts both as
   * judged otherwise. `complete` is whether this game is whole and every
   * hand of it reviewed, and `over` whether the match is over at all: a game
   * reviewed so far, as it is played, joins the trend only once it is over.
   *
   * It is folded to one line, the figure, as the review's list of hands
   * opens with it, above the decisions it is a figure of; the rest is inside,
   * for the player to open. `expanded` is whether it is open, and `open`
   * whether the table of the games inside it is, both of which the review's
   * screen keeps as the player leaves them.
   */
  let { figure, complete = false, over = true, games = [], current = '', open = $bindable(false), expanded = $bindable(false) } = $props();
  const SHOWN = 12;
  // The line's box: a 4px end-dot and its 2px ring fit inside the margin.
  const WIDTH = 240, HEIGHT = 56, MARGIN = 7;

  const percent = share => `${Math.round(share * 100)}%`;
  const when = at => new Date(at).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });

  let judged = $derived(judgedBy(games, playedNetwork().version));
  let elsewhere = $derived(games.length - judged.length);
  let earlier = $derived(judged.filter(game => game.id !== current).slice(-TREND_WINDOW));
  let earlierShare = $derived(matchedShare(earlier));
  let change = $derived(complete && figure.share != null && earlierShare != null
    ? Math.round(figure.share * 100) - Math.round(earlierShare * 100) : null);
  let shown = $derived(judged.slice(-SHOWN));
  let points = $derived(shown.map((game, index) => ({
    game,
    x: shown.length === 1 ? WIDTH / 2 : MARGIN + index * (WIDTH - 2 * MARGIN) / (shown.length - 1),
    y: MARGIN + (1 - game.matched / game.decisions) * (HEIGHT - 2 * MARGIN),
  })));
  // What the line says to a screen reader: its first and last figures, which
  // are what a listener uses of it. The scale is the drawing's.
  let summary = $derived(shown.length
    ? `Matched Trained AI in your last ${shown.length} reviewed game${shown.length === 1 ? '' : 's'}: from ${percent(shown[0].matched / shown[0].decisions)} to ${percent(shown.at(-1).matched / shown.at(-1).decisions)}`
    : '');
</script>

<!-- The summary's one line names the version that judged and gives the
     figure, so the lines inside are short: the count gives the decisions the
     figure takes, those with a choice (a move with only one is left out), and
     the notes what it is compared with and which games are not counted. -->
<details class="trend" data-trend bind:open={expanded}>
  <summary>Matched {trainedName('Trained AI')}: {figure.share == null ? '—' : percent(figure.share)}{#if !complete && figure.share != null}{' so far'}{/if}</summary>
  <div class="inside">
    <p class="count">{figure.matched} of {figure.decisions} decision{figure.decisions === 1 ? '' : 's'} with a choice</p>
    {#if change !== null}
      <p class="change">{change === 0 ? 'Same as' : `${change > 0 ? '+' : '−'}${Math.abs(change)} point${Math.abs(change) === 1 ? '' : 's'} against`} your {earlier.length === 1 ? 'previous game' : `previous ${earlier.length} games`} ({percent(earlierShare)})</p>
    {:else if !complete && earlier.length && !judged.some(game => game.id === current)}
      <!-- A game reviewed whole before, its review gone with a reload, is in
           the table below already. -->
      <p class="change">Joins your trend once {over ? '' : 'the game is over and '}fully reviewed.</p>
    {/if}
    {#if elsewhere}
      <p class="change">Not counted: {elsewhere} game{elsewhere === 1 ? '' : 's'} judged otherwise.</p>
    {/if}
    {#if points.length >= 2}
      <svg class="line" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label={summary}>
        <line class="base" x1={MARGIN} x2={WIDTH - MARGIN} y1={HEIGHT - MARGIN} y2={HEIGHT - MARGIN} />
        <polyline points={points.map(point => `${point.x},${point.y}`).join(' ')} />
        {#each points as point (point.game.id)}
          {#if point.game.id === current}<circle class="now" cx={point.x} cy={point.y} r="4" />{/if}
          <circle class="hit" cx={point.x} cy={point.y} r="12"><title>{when(point.game.at)}: {percent(point.game.matched / point.game.decisions)}</title></circle>
        {/each}
      </svg>
    {/if}
    {#if shown.length}
      <details class="games" bind:open>
        <summary>Your reviewed games ({shown.length})</summary>
        <table>
          <thead><tr><th scope="col">Reviewed</th><th scope="col">Matched</th><th scope="col">Decisions</th></tr></thead>
          <tbody>
            {#each [...shown].reverse() as game (game.id)}
              <tr class:now={game.id === current}><td>{when(game.at)}{game.id === current ? ' (this game)' : ''}</td>
                <td>{percent(game.matched / game.decisions)}</td><td>{game.decisions}</td></tr>
            {/each}
          </tbody>
        </table>
      </details>
    {/if}
  </div>
</details>

<style>
  /* Folded, a line as tall as the review's other summaries, with the rest
     under it as it is opened. */
  .trend { min-width: 0; padding: 0 10px; border-radius: 10px; background: #0003; border: 1px solid #ffffff1f; }
  .trend summary { cursor: pointer; min-height: 36px; padding: 6px 0; font-size: .86rem; font-weight: 600; font-variant-numeric: tabular-nums; }
  .inside { display: grid; gap: 4px; padding-bottom: 8px; }
  p { margin: 0; }
  .count, .change { font-size: .8rem; opacity: .85; }
  .line { width: 100%; max-width: 240px; height: auto; margin-top: 4px; overflow: visible; }
  .base { stroke: #ffffff26; stroke-width: 1; }
  polyline { fill: none; stroke: color-mix(in srgb, var(--ivory) 50%, transparent); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .now { fill: var(--gold); stroke: var(--felt-deep); stroke-width: 2; }
  .hit { fill: transparent; }
  .games { font-size: .8rem; }
  .games summary { cursor: pointer; min-height: 36px; padding: 6px 0; }
  table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th { text-align: left; font-weight: 500; opacity: .7; padding: 2px 14px 2px 0; }
  td { padding: 2px 14px 2px 0; }
  tr.now td { font-weight: 600; }
</style>
