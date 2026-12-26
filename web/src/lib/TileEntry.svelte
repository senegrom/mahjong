<script>
  import { tick, untrack } from 'svelte';
  import Tile from './Tile.svelte';
  import { holdStill } from './hold-still.js';
  import { parseTiles } from './physical-position.js';
  import { TILE_TYPES, tileWords } from './tiles.js';
  // `onadd(tile, press)` takes one tile, and the click that chose it, by which
  // a caller can tell a keyboard's press (pressedByKeyboard); `onchange(tiles)`
  // takes the whole list. Either refuses by throwing, and the refusal is said
  // here, under the palette that was pressed. One that says the refusal
  // itself, or lets the press go, answers false. Whichever way, what was typed
  // stays in the field to be corrected, and beside a tile taken from the
  // palette, which brings its click along, to be added.
  // `still` says whether the palette is held where it is as a tile is taken: a
  // list's is, above which that tile is drawn. What else a tile changes above
  // it is the caller's to hold, or to ask for. `table` is what a caller's
  // refusals are of, where it is not the list alone.
  let { label, tiles = [], table = null, onchange = null, onadd = null, limit = 14, expanded = false, still = !onadd } = $props();
  // The palette is the player's to open and fold: `expanded` only says how it
  // starts. Set from the prop (`open={expanded}`), Svelte set it again whenever
  // anything drawn beside it changed, the count in its summary among them, so
  // it shut under the player after every tile.
  let open = $state(untrack(() => expanded));
  let text = $state('');
  let error = $state('');
  let palette = $state(null), heading = $state(null), refusal = $state(null), entered = $state(null);
  let full = $derived(!onadd && tiles.length >= limit);
  // Why nothing was entered is said under the palette, on a phone a screen
  // below the tile that was pressed: the page moves by as little as shows it.
  async function refuse(problem) {
    error = problem.message ?? String(problem);
    await tick();
    refusal?.scrollIntoView({ block: 'nearest' });
  }
  // It goes with what it was about: another move or seat, another list, or a
  // table changed since, where what it asked for may be done.
  $effect(() => { void label; void tiles; void table; error = ''; });
  // Opened, the palette has room for the first tile above its heading
  // (.entered), and the heading that was pressed stays where it was.
  $effect.pre(() => { void open; untrack(() => { void holdStill(heading); }); });
  function add(values, press) {
    // The palette stays under the finger: a pair is two quick taps on one tile.
    if (still) void holdStill(palette);
    try {
      if (onadd) { for (const tile of values) if (onadd(tile, press) === false) return; }
      else {
        if (tiles.length + values.length > limit) throw new Error(`At most ${limit} tile${limit === 1 ? '' : 's'} here`);
        if (onchange([...tiles, ...values]) === false) { error = ''; return; }
      }
      error = '';
      if (!press) text = '';
    } catch (e) { void refuse(e); }
  }
  // The last of the tiles entered goes with its button as it is taken out:
  // focus goes to the one before it, or to the palette's heading, rather than
  // to the page.
  async function takeOut(index) {
    const had = entered?.contains(document.activeElement);
    onchange(tiles.filter((_, i) => i !== index));
    await tick();
    if (had && document.activeElement === document.body) (entered?.children[tiles.length - 1] ?? heading)?.focus({ preventScroll: true });
  }
  function enter() { try { add(parseTiles(text)); } catch (e) { void refuse(e); } }
  // The palette is one stop of Tab, and the arrow keys go over its tiles as
  // they lie, nine or five to a row, as they go over the hand's in play: with
  // a stop each, a discard was up to 37 presses away. Home and End go to the
  // first and the last. Tab comes back to the tile it left.
  function walk(node) {
    const all = [...node.querySelectorAll('button')], stopAt = tile => { for (const other of all) other.tabIndex = other === tile ? 0 : -1; };
    const beside = (at, way) => {
      const { offsetTop: top, offsetLeft: left } = all[at], rows = all.filter(tile => (tile.offsetTop - top) * way > 0);
      const next = rows.at(way > 0 ? 0 : -1)?.offsetTop, row = rows.filter(tile => tile.offsetTop === next);
      return row.length ? all.indexOf(row.reduce((best, tile) => (Math.abs(tile.offsetLeft - left) < Math.abs(best.offsetLeft - left) ? tile : best))) : at;
    };
    const steps = { ArrowLeft: at => at - 1, ArrowRight: at => at + 1, ArrowUp: at => beside(at, -1), ArrowDown: at => beside(at, 1), Home: () => 0, End: () => all.length - 1 };
    const focused = ({ target }) => { if (all.includes(target)) stopAt(target); };
    const pressed = event => {
      const at = all.indexOf(event.target), step = steps[event.key];
      if (at < 0 || !step || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      all[step(at)]?.focus();
    };
    stopAt(all[0]);
    node.addEventListener('focusin', focused);
    node.addEventListener('keydown', pressed);
    return { destroy() { node.removeEventListener('focusin', focused); node.removeEventListener('keydown', pressed); } };
  }
  // Enter adds what is typed, but for the one that ends a Japanese keyboard's
  // composition, which Safari sends after it with the composition's key code.
  function typing(event) {
    if (event.key !== 'Enter' || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    enter();
  }
</script>

<div class="tile-entry">
  <span class="entry-label">{label}</span>
  {#if tiles.length || (open && !onadd)}<div class="entered" bind:this={entered}>{#each tiles as tile, index (index)}<Tile {tile} size="small" title={`Remove ${tileWords(tile)}`} onclick={onchange ? () => takeOut(index) : null} />{/each}</div>{/if}
  <details bind:open>
    <!-- Both controls say whose tiles they are to a screen reader: the
         physical table has ten palettes. -->
    <summary bind:this={heading}>{onadd ? 'Choose a tile' : `Add tiles · ${tiles.length}/${limit}`}<span class="visually-hidden">{' '}· {label}</span></summary>
    <!-- A full list's tiles are grey, and a press says why: turned off, they
         would drop a keyboard's focus as the last tile is entered. -->
    <div class="palette" role="group" aria-label={label} aria-disabled={full || undefined} bind:this={palette} use:walk>
      {#each TILE_TYPES as tile (tile)}<Tile {tile} size="small" title={onadd ? '' : `Add ${tileWords(tile)} to ${label}`} onclick={(_, press) => add([tile], press)} />{/each}
    </div>
    {#if !onadd}<div class="notation"><input aria-label={`${label} in tile notation`} bind:value={text} placeholder="123m456p789s11z" onkeydown={typing} /><button onclick={enter} aria-label={`Add to ${label}`}>Add</button></div>{/if}
  </details>
  {#if error}<p role="alert" bind:this={refusal}>{error}</p>{/if}
</div>

<style>
  /* The entry measures itself, since how wide it is follows from the panel it
     is in, not from the screen: a seat's panel beside another on a tablet is
     as narrow as a phone. */
  .tile-entry { display: grid; grid-template-columns: minmax(0, 1fr); gap: 8px; min-width: 0; container-type: inline-size; }
  .entry-label { font-size: .8rem; font-weight: 600; }
  /* The first tile's row has its room from the start while the palette is
     open: where the page is too short to scroll, nothing else could keep the
     palette still (holdStill). */
  .entered { display: flex; flex-wrap: wrap; gap: 5px; align-items: end; min-height: 44px; }
  /* Pressed with a finger too: 44 px, its words in the middle. */
  summary { cursor: pointer; min-height: 44px; padding-block: 13px; font-size: .8rem; color: var(--gold-text); }
  .palette { display: grid; grid-template-columns: repeat(9,minmax(0,1fr)); gap: 6px; max-width: 510px; padding: 7px 3px; }
  .palette :global(button.tile) { width: 100%; min-height: 44px; }
  /* As a tile that is off is drawn in the hand (Tile), and so are the tiles of
     a table that is blocked. */
  .palette[aria-disabled=true] :global(.face), .tile-entry :global(button.tile:disabled .face) { filter: grayscale(0.7) brightness(0.75); }
  /* Nine columns leave a tile 44 px wide, the least a finger presses surely,
     only where the entry is 450 px wide; on a 390 px phone they left 32 by
     42. In less the palette has five: each suit as 1 to 5 over 6 to 9, then
     the winds and the dragons, a row each, so a tile is still where the eye
     looks for it. Each button is as wide as its column, 48 px or more, and
     its picture is drawn 36 px wide in the middle: pictures as wide as the
     columns would make the eight rows 640 px tall on that phone, and these
     make them 440. */
  @container (max-width: 449px) {
    .palette { grid-template-columns: repeat(5,minmax(0,1fr)); max-width: 310px; }
    .palette :global(button.tile) { --face-width: 36px; padding-inline: calc((100% - 36px) / 2); }
    .palette :global(button.tile:is([data-tile^='1'], [data-tile='5z'])) { grid-column-start: 1; }
    .entered { min-height: 59px; }
    .entered :global(button.tile) { --face-width: 44px; }
  }
  /* The tiles already entered, pressed to take one out, are 44 px wide there
     too, and wherever a finger presses them: on a tablet the entry is wide
     and they were 28 px, 5 apart, so that a tap beside one took out the next. */
  @media (pointer: coarse) {
    .entered { min-height: 59px; }
    .entered :global(button.tile) { --face-width: 44px; }
  }
  .notation { display: flex; gap: 8px; margin-top: 8px; }
  input { min-width: 0; flex: 1; }
  /* The example is the field's only words, and in the browser's own grey it
     was 3.1 to 1 on the field. */
  input::placeholder { color: inherit; opacity: .75; }
  input, button { min-height: 44px; color: inherit; background: #0004; border: 1px solid #ffffff55; border-radius: 8px; padding: 6px 10px; font: inherit; box-sizing: border-box; }
  :is(input, button):disabled { opacity: .5; cursor: default; }
  p { color: var(--warning-text); font-size: .8rem; margin: 0; scroll-margin: 8px 0; }
</style>
