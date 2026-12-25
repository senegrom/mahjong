<script lang="ts">
  import { setContext } from 'svelte';
  import AppSettings from '../../src/lib/app/AppSettings.svelte';
  import OpponentDialog from '../../src/lib/app/OpponentDialog.svelte';
  import PlayerHand from '../../src/lib/app/PlayerHand.svelte';
  import Seat from '../../src/lib/Seat.svelte';
  import DecisionFilter from '../../src/lib/DecisionFilter.svelte';
  import TurnChoices from '../../src/lib/app/TurnChoices.svelte';
  import { TILE_FACE_CONTEXT } from '../../src/lib/tile-faces.js';
  import { MANIFEST } from '../../src/lib/model-manifest.js';
  import type { GameMode, TileFace, Opponent, GameView, LegalChoice, OfflineState, DiscardAnalyser, SeatName, SeatView, MeldView } from '../../src/lib/app/types';

  let mode = $state<GameMode>('play'), settingsOpen = $state(false);
  let hints = $state(true), confirmDiscards = $state(true), shortcuts = $state(true);
  let tileFace = $state<TileFace>('classic');
  let opponents = $state<Opponent[]>(['club', 'club', 'club']);
  let draftOpponents = $state<Opponent[]>(['club', 'club', 'club']);
  let customDialog = $state<HTMLDialogElement | null>(null);
  let handElement = $state<HTMLDivElement | null>(null);
  let selected = $state<number | null>(0);
  let callbacks = $state<string[]>([]);
  let loggedHands = $state(0);
  let offline = $state<OfflineState>({ coreReady: true, aiReady: false, hasModel: true, phase: 'incomplete', progress: 0, warning: 'Interrupted fixture download' });
  const seats: SeatName[] = ['east', 'south', 'west', 'north'];
  const view: GameView = {
    phase: 'act', round: 'east', kyoku: 1, wall: 60, counters: 0, riichi_sticks: 0,
    seats: seats.map((seat, player) => ({ seat, player, score: 30000, turn: player === 0, riichi: false,
      hand: player === 0 ? ['1m', '2m'] : [], drawn: player === 0 ? '3m' : null, discards: [], melds: [] })),
    dora_indicators: ['4z'], dora_types: [], dora: [], safe: [], shanten: 0,
    waits: ['1m'], waits_left: [2], furiten: false, pending_discard: null, pending_from: null,
  };
  // An opponent who calls a chii and is then seen without it again, as a
  // review stepping back past the call sees them, at a seat in play and at
  // one in a review.
  const chii: MeldView = { kind: 'chii', tiles: ['3p', '4p', '5p'], from: 'north', claimed_tile: '3p' };
  let opponentMelds = $state<MeldView[]>([]);
  // Whether they are in riichi, in which they declare a quad, and which hand
  // is being played.
  const quad: MeldView = { kind: 'concealed-kan', tiles: ['1p', '1p', '1p', '1p'], from: 'self', claimed_tile: null };
  const pon: MeldView = { kind: 'pon', tiles: ['5z', '5z', '5z'], from: 'east', claimed_tile: '5z' };
  let riichi = $state(false), deal = $state('first');
  let opponent = $derived<SeatView>({ seat: 'south', player: 1, score: 25000, turn: false, riichi, hand: [], drawn: null,
    discards: [], melds: opponentMelds });
  // The game review's filter over counts that grow as a review going on
  // flags another decision.
  let filter = $state('flagged');
  let filterCounts = $state({ flagged: 2, differed: 5, every: 9 });
  let filterComplete = $state(false);
  const choices: LegalChoice[] = ['1m', '2m', '3m'].map(tile => ({ kind: 'discard', tile }));
  const engine: DiscardAnalyser = { discard_hint: () => ({ shanten: 0, waits: ['1m'], waits_left: [2] }) };
  setContext(TILE_FACE_CONTEXT, () => tileFace);
  function configureTable() { draftOpponents = [...opponents]; customDialog?.showModal(); }
</script>

<main>
  <AppSettings bind:mode bind:settingsOpen bind:hints bind:confirmDiscards bind:shortcuts {tileFace}
    network={MANIFEST.version} onnetworkchange={version => { callbacks.push(`network:${version}`); return false; }}
    difficulty="custom" {opponents} ready={true} saveConflict="" trainedAvailable={false} {offline}
    changeOpponents={() => configureTable()} startFresh={() => { callbacks.push('new'); return true; }} {configureTable}
    downloadAi={() => { callbacks.push('download'); offline = { ...offline, phase: 'ready', aiReady: true }; }}
    onfacechange={face => { tileFace = face; callbacks.push(`face:${face}`); }}
    onconfirmationchange={() => { selected = null; callbacks.push('confirmation'); }}
    onshortcutschange={() => callbacks.push('shortcuts')}
    {loggedHands} onsavegame={() => { callbacks.push(`save-game:${loggedHands}`); }} />
  <button type="button" data-fixture-finish-hand onclick={() => loggedHands += 1}>Finish a hand</button>
  <OpponentDialog bind:customDialog bind:draftOpponents {opponents} trainedAvailable={false} ready={true} saveConflict=""
    startCustomTable={() => { opponents = [...draftOpponents]; callbacks.push('custom'); customDialog?.close(); }} />
  <PlayerHand {view} {engine} closed={false} {hints} busy={false} blocked={false} discardChoices={choices} {confirmDiscards}
    picked={null} {selected} canDiscard={() => true} selectTile={(_tile, index) => selected = index}
    syncHandFocus={() => {}} bind:handElement />
  <TurnChoices {view} shownDora={[]} busy={false} thinking={false} failure="" saveConflict="" loadNote=""
    pendingOpponent={null} myTurn={true} {confirmDiscards} {shortcuts} touch={false}
    selectedTile={selected === null ? null : ['1m', '2m', '3m'][selected]} callChoices={[{ kind: 'riichi', tile: '1m' }]}
    choose={choice => { callbacks.push(choice.kind); }} discard={tile => callbacks.push(`discard:${tile}`)} oncancel={() => selected = null} />
  <div data-fixture-seat="play"><Seat seat={{ ...opponent, hand_size: 10 }} {deal} /></div>
  <div data-fixture-seat="review"><Seat seat={{ ...opponent, hand_size: 10 }} review /></div>
  <button type="button" data-fixture-call onclick={() => opponentMelds = [chii]}>Call a chii</button>
  <button type="button" data-fixture-uncall onclick={() => opponentMelds = []}>Step back before the chii</button>
  <button type="button" data-fixture-riichi onclick={() => riichi = true}>Declare riichi</button>
  <button type="button" data-fixture-quad onclick={() => opponentMelds = [quad]}>Declare a quad</button>
  <button type="button" data-fixture-deal onclick={() => { deal = `${deal} next`; riichi = false; opponentMelds = [{ ...chii }]; }}>Deal another hand with a chii in it</button>
  <button type="button" data-fixture-pon onclick={() => opponentMelds = [...opponentMelds, { ...pon }]}>Call a pon</button>
  <button type="button" data-fixture-both onclick={() => opponentMelds = [...opponentMelds, { ...chii }, { ...pon }]}>Call a chii and a pon at once</button>
  <div data-fixture-filter><DecisionFilter bind:value={filter} counts={filterCounts} complete={filterComplete} over={true}
    label="Which decisions to step through" /></div>
  <button type="button" data-fixture-flag onclick={() => filterCounts = { ...filterCounts, flagged: filterCounts.flagged + 1, differed: filterCounts.differed + 1 }}>Flag another decision</button>
  <button type="button" data-fixture-unflag onclick={() => filterCounts = { ...filterCounts, flagged: 0 }}>Flag none</button>
  <button type="button" data-fixture-complete onclick={() => filterComplete = true}>Review every hand</button>
  <output data-parent-state>{JSON.stringify({ mode, settingsOpen, hints, confirmDiscards, shortcuts, tileFace, opponents, selected, callbacks, handBound: Boolean(handElement) })}</output>
</main>

<style>
  main { display: grid; gap: 12px; padding: 10px; }
  output { overflow-wrap: anywhere; }
</style>
