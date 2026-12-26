<script module>
  // A look at another mode takes the notes from the page, and the page has the
  // same hand's to give again: Trained AI's answers, once it gave them all,
  // and the filter and the shown answers are kept here for it.
  let cached = null, left = null;
</script>

<script>
  import { onMount, untrack } from 'svelte';
  import Tile from './Tile.svelte';
  import ReviewPreference from './ReviewPreference.svelte';
  import { tileWords } from './tiles.js';
  import { analyzePolicy } from './policy.js';
  import { agreement, dangerWords } from './game-review.js';
  import { reviewWithStrong } from './review-policy.js';
  import { fromWaiting, land, pressedByKeyboard, reviewFallbackNote, waitingNote } from './ui.js';
  import { trainedName } from './trained-network.js';

  /**
   * What the hand looked like afterwards. A review that only marks moves
   * right or wrong teaches nothing, so each line shows what the choice
   * traded: how far the hand was left from complete, how many tiles would
   * have improved it, and whether the tile could have dealt in.
   */
  // Trained AI is the default adviser, as readSettings has it. The heading
  // is bound so that the result's button, which goes as it opens the review,
  // can hand focus to it (App). It is a second-level heading, as the
  // result's own, the standings' and the review of the game's are: the
  // review is a part of the page beside the result, not a part of it, and on
  // a phone the result's sheet steps aside as it opens, its heading out of
  // the page's outline with it, where a third-level one then followed the
  // page's first or the standings'. `onask` is told as the review begins to ask
  // Trained AI, and answers what to call once it stops asking: the review of
  // the game so far, which asks the same worker, waits for it meanwhile
  // (App). Without a listener there is nothing to tell. `hideAnswers` is the
  // player's setting that Trained AI's reviews keep its move back until they
  // ask for it (App): these notes are a second way into the hand, so with it
  // on they keep back what the adviser would have done, whichever adviser it
  // is, rather than give away what the review of the game asks the player to
  // find.
  let { notes = [], hints = true, engine = null, trainedAvailable = false, offline = null, workerNote = '', held = false, adviser = $bindable('strong'),
    heading = $bindable(null), onask = () => () => {}, hideAnswers = false } = $props();
  // "discards the 9 bamboo instead of the 9 characters": the verb once.
  const adviceWords = note => (note.advised_tile && /^discards the /.test(note.played) && /^discards the /.test(note.advised)
    ? `the ${tileWords(note.advised_tile)}` : note.advised);
  let trainedNotes = $state.raw(null);
  let reviewing = $state(false);
  let completed = $state(0);
  let failure = $state('');
  let retry = $state(0);
  const before = untrack(() => (left?.source === notes ? left : null));
  // Trained AI needs the network. While it cannot be had (offline before it
  // was downloaded, or no hand left to ask about), Club reviews in its place
  // and says so; the chosen adviser is kept, and takes over once it can.
  let trainedPossible = $derived(trainedAvailable && Boolean(engine));
  let reviewer = $derived(adviser === 'strong' && trainedPossible ? 'strong' : 'club');
  // A decision with one legal move, such as the discard after a riichi, was
  // no choice. Trained AI's notes say which those were (reviewWithStrong);
  // Club's do not, so the engine is asked how many moves were open at each,
  // while the hand is still there to ask. Without it every decision counts
  // as a choice, as before.
  let clubNotes = $derived.by(() => {
    if (!engine) return notes;
    try {
      return notes.map((note, index) => ({ ...note, forced: engine.review_choices(index).length === 1 }));
    } catch { return notes; }
  });
  // Each decision by its number in the hand, one to the hand's last, which
  // the filter leaves as it is: the number the review of the game gives it.
  let activeNotes = $derived((reviewer === 'strong' ? trainedNotes ?? [] : clubNotes).map((note, index) => ({ ...note, number: index + 1 })));
  // A first Trained review can be what downloads the network.
  let download = $derived(waitingNote(workerNote, offline, { held }));

  // The review's two status lines come into the page with it, and a screen
  // reader hears a status line only once it knows it. So the lines wait in
  // the review, empty, until it has been drawn and a tenth of a second more,
  // the time a screen reader may take to see what came into the page, before
  // any words arrive; from then on their words change as the review does.
  let linesKnown = $state(false);
  onMount(() => {
    let timer = 0;
    const frame = requestAnimationFrame(() => { timer = setTimeout(() => { linesKnown = true; }, 100); });
    return () => { cancelAnimationFrame(frame); clearTimeout(timer); };
  });
  // Why Club reviews in Trained AI's place, while it does, and that Trained
  // AI is reviewing, while it does. How far it has got is drawn beside that
  // line, not in it: the count changes at every decision, and the download's
  // note at every percent, too often to be read out, and a status line is
  // read out whenever its words change.
  let fallback = $derived(linesKnown && adviser === 'strong' && reviewer === 'club' && notes.length ? reviewFallbackNote(engine) : '');
  let progress = $derived(linesKnown && reviewing ? 'Trained AI is reviewing your decisions…' : '');
  let count = $derived(progress ? `${completed} of ${notes.length}${download ? ` · ${download}` : ''}` : '');

  let disputed = $derived(activeNotes.filter((note) => !note.agreed));
  let shown = $state(before?.shown ?? 'disputed');
  // How many of the decisions with a choice matched the adviser, counted as
  // the review of the game counts them (agreement), so that the two give a
  // hand the same figure: an only move is left out, and its line says so
  // in place of an answer. Where the hand has one, the count says what it
  // counts, since it then falls short of the decisions listed.
  let figure = $derived(agreement(activeNotes));
  let onlyMoves = $derived(activeNotes.some((note) => note.forced));

  // A whole hand played as well as the adviser would have is worth saying: a
  // tile Club ranks as its own counts as matched, though it named another.
  let clean = $derived(activeNotes.length > 0 && disputed.length === 0);
  let listed = $derived(shown === 'all' || clean ? activeNotes : disputed);

  // Whether the player has asked to see the adviser's answers, which the
  // setting keeps back until they do: what each decision's adviser would have
  // done instead, with its preference, or Club's reason and numbers. The
  // count of decisions matched, the filter and its counts stay, since they
  // say how far the player went wrong, not what was better. So does the move
  // made, but not whether the adviser agreed with it, which would give its
  // answer away: until they are shown, every decision is edged alike. Once
  // asked, the answers stay for as long as the notes are open, through a
  // change of filter or of adviser, or a look at another mode.
  let answersShown = $state(before?.answersShown ?? false);
  let hiding = $derived(hideAnswers && !answersShown);
  $effect(() => { left = { source: notes, shown, answersShown }; });

  $effect(() => {
    const source = notes, owner = engine;
    void retry;
    reviewing = false;
    failure = '';
    if (reviewer !== 'strong' || !source.length) return;
    if (cached?.source === source && cached.engine === owner) { trainedNotes = cached.rows; return; }
    const abort = new AbortController();
    trainedNotes = null;
    completed = 0;
    reviewing = true;
    // Said before the first question goes to the worker, so that the review
    // of the game so far sends nothing more until this review stops asking,
    // and said again, once, as it stops, whichever way comes first: as its
    // answers settle, whether they came, failed or ran out of time, or
    // sooner, as it is closed, as the player leaves Play or changes its
    // adviser, or as it is asked again, which the next run says afresh. Told
    // untracked, so that nothing the listener reads becomes a reason to ask
    // again.
    let asking = untrack(() => onask());
    const stopAsking = () => { asking?.(); asking = null; };
    // An only move is not asked about, as in the review of the game: a hand
    // in riichi is mostly those, and each cost a phone seconds.
    void reviewWithStrong(owner, source, analyzePolicy, {
      signal: abort.signal, skipForced: true, onProgress: count => { if (!abort.signal.aborted) completed = count; },
    }).then(rows => {
      if (abort.signal.aborted) return;
      cached = { source, engine: owner, rows };
      trainedNotes = rows;
    }).catch(error => {
      if (!abort.signal.aborted) failure = error?.message ?? String(error);
    }).finally(() => {
      stopAsking();
      if (!abort.signal.aborted) reviewing = false;
    });
    return () => {
      abort.abort();
      stopAsking();
    };
  });

  // Retry Trained review and Review with Club go from the page with the
  // failure they answer, which would drop keyboard focus to the page. So
  // focus goes on, before the press is acted on and while its button is
  // still there, to the review's heading, where it came as the review opened;
  // the page moves to show it only for a keyboard's press, as it does then
  // (land).
  const leaveFailure = event => land(heading, pressedByKeyboard(event));
</script>

<!-- Not marked busy while Trained AI reviews: a screen reader may keep what a
     busy region says until it is busy no longer, and the line that says the
     review is under way is in it, empty again by then. `data-reviewing` is
     for the checks, which wait for the review by it. -->
<section class="review" class:hiding aria-label="your decisions this hand" data-reviewing={reviewing ? '' : undefined}>
  <header>
    <h2 tabindex="-1" bind:this={heading}>Your hand, looked at again</h2>
    <label class="adviser">Review adviser
      <select bind:value={adviser} aria-label="Review adviser">
        <option value="club">Club</option>
        <option value="strong" disabled={!trainedPossible}>{trainedName('Trained AI')}</option>
      </select>
    </label>
    <!-- This status line, and the one after the header, wait empty and out
         of sight for their words (linesKnown). -->
    <p class="policy-help" class:visually-hidden={!fallback} data-review-fallback role="status">{fallback}</p>
    {#if figure.decisions && !reviewing && !failure}
      <p class="summary">
        {figure.matched} of {figure.decisions}
        {figure.decisions === 1 ? 'decision' : 'decisions'}{onlyMoves ? ' with a choice' : ''} matched {reviewer === 'strong' ? trainedName('Trained AI') : 'Club'}.
      </p>
    {/if}
  </header>

  <!-- The status line says only that Trained AI is reviewing, once; how far
       it has got is beside it, on the same line, where it is read when it is
       looked for and never read out as it changes. -->
  <div class="progress" class:visually-hidden={!progress}>
    <p data-review-progress role="status">{progress}</p>
    {#if count}<p data-review-count>{count}</p>{/if}
  </div>
  {#if !notes.length}
    <p class="empty">You made no decisions this hand.</p>
  {:else if reviewing}<!-- The line above says that it is, and how far it has got. -->
  {:else if failure}
    <p role="alert">{failure} <button class="retry" data-review-retry onclick={event => { leaveFailure(event); retry++; }}>Retry Trained review</button>
      <button class="retry" data-review-club onclick={event => { leaveFailure(event); adviser = 'club'; }}>Review with Club</button></p>
  {:else}
    {#if clean}<p class="clean">Every move was as good as the adviser's.</p>{/if}
    {#if !clean}
    <div class="tabs" role="group" aria-label="which decisions to show">
      <button class:on={shown === 'disputed'} aria-pressed={shown === 'disputed'} onclick={() => (shown = 'disputed')}>
        Where it differs ({disputed.length})
      </button>
      <button class:on={shown === 'all'} aria-pressed={shown === 'all'} onclick={() => (shown = 'all')}>
        Every decision ({activeNotes.length})
      </button>
    </div>
    {/if}

    {#if !clean || reviewer === 'strong'}
    {#if hideAnswers}
      <!-- One button for every decision's answer. It stays in its place as
           it is pressed, its words saying what the next press does, so
           keyboard focus stays on it. -->
      <button class="answers" data-show-answers onclick={() => { answersShown = !answersShown; }}>{answersShown ? 'Hide answers' : 'Show answers'}</button>
    {/if}
    <!-- The list scrolls in a box of its own, and nothing in it takes
         focus, so the box does, for the keys that scroll to scroll it: a
         browser that gives such a box no focus by itself, as Safari, left
         a keyboard no way to its lower lines. It says that it is a list in
         so many words, as the review of the game's lists do (ReviewIndex):
         Safari does not tell VoiceOver that one drawn without markers is. -->
    <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
    <ol role="list" aria-label="decisions" tabindex="0">
      {#each listed as note, index (index)}
        <li class:agreed={note.agreed && !hiding}>
          {#if note.call_tile}<p class="call-context">Response to <Tile tile={note.call_tile} size="tiny" dora={hints && (note.dora_types ?? []).includes(note.call_tile)} /> from {note.call_from}</p>{/if}
          <div class="moves">
            <span class="number">{note.number}</span>
            <span class="played">
              {#if note.played_tile}
                <Tile tile={note.played_tile} size="small" dora={hints && (note.dora_types ?? []).includes(note.played_tile)} />
              {/if}
              <span class="what">{note.played}</span>
            </span>
            {#if !note.agreed && !hiding}
              <span class="instead">instead of</span>
              <span class="advised">
                {#if note.advised_tile}
                  <Tile tile={note.advised_tile} size="small" dora={hints && (note.dora_types ?? []).includes(note.advised_tile)} />
                {/if}
                <span class="what">{adviceWords(note)}</span>
              </span>
            {/if}
          </div>

          <!-- An only move has no answer to keep back or to show. -->
          {#if note.forced}<p class="only">Only move</p>
          {:else if hiding}<!-- The adviser's answer waits for Show answers. -->
          {:else if reviewer === 'strong'}
            <ReviewPreference {note} />
          {:else if !note.agreed}
            <p class="why">{note.reason}</p>
            {#if note.shanten_played != null && note.shanten_advised != null}
            <table class="numbers">
              <thead>
                <tr>
                  <!-- The corner heads nothing, so it is no header: an empty
                       one is announced as a column without a name. -->
                  <td></td>
                  <th scope="col">{note.played_tile ? tileWords(note.played_tile) : 'played'}</th>
                  <th scope="col">
                    {note.advised_tile ? tileWords(note.advised_tile) : 'advised'}
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Hand left</th>
                  <td>{fromWaiting(note.shanten_played)}</td>
                  <td>{fromWaiting(note.shanten_advised)}</td>
                </tr>
                <tr>
                  <th scope="row">Tiles that improve it</th>
                  <td class:worse={note.acceptance_played < note.acceptance_advised}>
                    {note.acceptance_played}
                  </td>
                  <td>{note.acceptance_advised}</td>
                </tr>
                {#if note.danger_played !== 'quiet' || note.danger_advised !== 'quiet'}
                  <tr>
                    <th scope="row">Against the riichi</th>
                    <td class:worse={note.danger_played === 'live'}>{dangerWords(note.danger_played)}</td>
                    <td>{dangerWords(note.danger_advised)}</td>
                  </tr>
                {/if}
                {#if note.dora_played || note.dora_advised}
                  <tr>
                    <th scope="row">Dora thrown away</th>
                    <td class:worse={note.dora_played > note.dora_advised}>
                      {note.dora_played === 0
                        ? 'nothing'
                        : `${note.dora_played} han`}
                    </td>
                    <td>
                      {note.dora_advised === 0 ? 'nothing' : `${note.dora_advised} han`}
                    </td>
                  </tr>
                {/if}
              </tbody>
            </table>
            {/if}
          {:else}
            <p class="why quiet">{note.reason}</p>
          {/if}
        </li>
      {/each}
    </ol>
    {/if}
  {/if}
</section>

<style>
  .review {
    display: grid;
    gap: 12px;
    padding: 12px;
    min-width: 0;
    border-radius: 12px;
    background: rgba(0, 0, 0, 0.28);
    border: 1px solid rgba(255, 255, 255, 0.12);
  }

  h2 {
    margin: 0;
    font-size: 1rem;
    font-weight: 600;
  }

  /* The heading takes focus as the review opens, and a press by keyboard, or
     any press where the result is not a sheet, scrolls to it with as little
     movement as will show it and the focus ring drawn just outside it for a
     keyboard (App). So it lands a ring's width and a little from
     the edge of the screen, below the game's bar where that stays at the top
     of the screen (AppSettings), and on a phone clear of the result's chip at
     the foot of the screen (ScoreScreen). */
  h2:focus { outline: none; }
  h2:focus-visible { outline: 3px solid var(--gold); outline-offset: 2px; }
  h2 { scroll-margin: 8px 0; }
  @media (max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    h2 { scroll-margin-top: 72px; }
  }
  @media (max-width: 760.98px) {
    h2 { scroll-margin-bottom: calc(72px + env(safe-area-inset-bottom, 0px)); }
  }

  .adviser { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 14px; margin-top: 10px; font-size: .85rem; }
  select, .retry { min-height: 44px; padding: 8px 12px; background: #0004; color: inherit; border: 1px solid #ffffff55; border-radius: 8px; font: inherit; }
  option { background: #17241f; color: var(--ivory); }
  .retry { cursor: pointer; }
  .policy-help { font-size: .8rem; opacity: .75; margin: 8px 0 0; }
  /* That Trained AI is reviewing, and how far it has got, read as one line,
     a word's space apart, with a paragraph's room above and below; the count
     takes a line of its own where the two do not fit. */
  .progress { display: flex; flex-wrap: wrap; gap: 0 .3em; }
  .progress:not(.visually-hidden) { margin: 1em 0; }
  .progress p { margin: 0; }
  .call-context { display: flex; align-items: center; gap: 6px; margin: 0; font-size: .8rem; }

  .summary,
  .empty,
  .clean {
    margin: 4px 0 0;
    font-size: 0.88rem;
    opacity: 0.82;
  }

  .clean {
    color: #7fd1a0;
    opacity: 1;
  }

  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }

  .tabs button {
    padding: 8px 12px;
    min-height: 44px;
    border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background: transparent;
    color: inherit;
    font: inherit;
    font-size: 0.8rem;
    cursor: pointer;
  }

  .tabs button.on {
    border-color: var(--gold);
    color: var(--gold-text);
  }

  /* Sized as the filter's buttons are, a finger's width tall, but
     square-cornered and never gold, since it is no filter: it shows or hides
     the answers in whichever list the filter keeps. */
  .answers {
    justify-self: start;
    padding: 8px 12px;
    min-height: 44px;
    border-radius: 8px;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background: transparent;
    color: inherit;
    font: inherit;
    font-size: 0.8rem;
    cursor: pointer;
  }

  ol {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    gap: 10px;
    max-height: 42vh;
    overflow-y: auto;
  }

  li {
    display: grid;
    min-width: 0;
    gap: 6px;
    padding: 8px 10px;
    border-radius: 8px;
    background: rgba(0, 0, 0, 0.24);
    border-left: 3px solid var(--accent);
  }

  li.agreed {
    border-left-color: rgba(127, 209, 160, 0.7);
  }

  /* While the answers are kept back, an edge that neither agrees nor
     differs: under Every decision, green would say which moves were the
     adviser's own. */
  .hiding li {
    border-left-color: rgba(255, 255, 255, 0.16);
  }

  .moves {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 0.9rem;
  }

  /* Half the ivory was 4.4 to 1 on the dark theme's list; 0.6 is 5.8. */
  .number {
    font-variant-numeric: tabular-nums;
    opacity: 0.6;
    min-width: 1.4em;
    text-align: right;
  }

  .played,
  .advised {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }

  /* At six tenths 4.2 to 1 on the lightest felt. */
  .instead {
    opacity: 0.7;
    font-size: 0.82rem;
  }

  .advised .what {
    color: var(--gold-text);
  }

  .why {
    margin: 0;
    font-size: 0.84rem;
    opacity: 0.85;
  }

  .why.quiet,
  .only {
    opacity: 0.6;
  }

  .only {
    margin: 0;
    font-size: 0.84rem;
  }

  /* No wider than it needs to be read across, as the review of the game
     draws the same numbers (DecisionReplay), and each column's values under
     its heading: across the whole review a column was hundreds of pixels
     wide, and a value set at its right edge read as the next column's. */
  .numbers {
    border-collapse: collapse;
    width: 100%;
    max-width: 560px;
    table-layout: fixed;
    overflow-wrap: anywhere;
    font-size: 0.82rem;
    font-variant-numeric: tabular-nums;
  }

  .numbers th {
    text-align: left;
    font-weight: 500;
    opacity: 0.7;
    padding: 1px 14px 1px 0;
  }

  .numbers thead th {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.6;
  }

  .numbers td {
    padding: 1px 14px 1px 0;
  }

  .worse {
    color: var(--warning-text);
  }
</style>
