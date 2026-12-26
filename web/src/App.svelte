<script>
  import './lib/app/controls.css';
  import AppSettings from './lib/app/AppSettings.svelte';
  import OpponentDialog from './lib/app/OpponentDialog.svelte';
  import MatchTable from './lib/app/MatchTable.svelte';
  import PlayerHand from './lib/app/PlayerHand.svelte';
  import TurnChoices from './lib/app/TurnChoices.svelte';
  import { onMount, setContext, tick, untrack } from 'svelte';
  import init, { Game, PhysicalAnalysis, review_facts } from './wasm/riichi.js';
  import { preloadTiles } from './lib/tile-preload.js';
  import { deadline } from './lib/awake.js';
  import { restShines } from './lib/shine.js';
  import { INITIAL_OFFLINE, startOffline, watchOffline, prepareOfflineAi, refreshOffline, takeUpdate } from './lib/offline.js';
  import ScoreScreen from './lib/ScoreScreen.svelte';
  import Standings from './lib/Standings.svelte';
  import Review from './lib/Review.svelte';
  import GameReview from './lib/GameReview.svelte';
  import { Asking, MatchReview, batchMostFor } from './lib/game-review.js';
  import { MatchInsight, anyGate, countedBatches, reviewInsight } from './lib/review-insight-policy.js';
  import { readTrend, recordTrend } from './lib/review-trend.js';
  import AgentWatch from './lib/AgentWatch.svelte';
  import PhysicalPlay from './lib/PhysicalPlay.svelte';
  import GuidedPlay from './lib/GuidedPlay.svelte';
  import { analyzeBatch, analyzePolicy, modelIsAvailable, networkInWorker, reportLoading, reportProgress, resetPolicy, warmPolicy } from './lib/policy.js';
  import { watchNetworkHeld } from './lib/network-held.js';
  import { policyRuntime, reportRuntime } from './lib/gpu-batches.js';
  import { watchModelAvailability } from './lib/model-availability.js';
  import { MatchSession, readSettings, writeSettings } from './lib/session.js';
  import { HELD_ELSEWHERE, MEANWHILE_AFTER_MS, RELOAD_TO_CONTINUE, RESULT_SHEET, acceptsHandKey, handKeyActs, heldPress, digitOf, endsGame, focusReload, land, letterOf, moveHandFocus, networkQuestion, openHands, overtaken, pressedByKeyboard, repeatedClick, showMarked, startupWords,
    updateQuestion, waitIsDownload, waitingNote } from './lib/ui.js';
  import { MatchStore, PLAYING_ELSEWHERE } from './lib/save-store.js';
  import { leftUnsaved } from './lib/physical-store.js';
  import { gameFileName, matchLabels, playerNames, saveLogFile } from './lib/game-log.js';
  import { TILE_FACE_CONTEXT, normalizeTileFace } from './lib/tile-faces.js';
  import { DEFAULT_OPPONENT, normalizeOpponents, opponentPreset, OPPONENT_TYPES, sameOpponents, standInFor, tableAfterStandIn,
    trainedAtHand, trainedUnderWay } from './lib/opponents.js';
  import { MANIFEST, playNetwork } from './lib/trained-network.js';

  const storage = (() => { try { return window.localStorage; } catch { return null; } })();
  const touch = matchMedia('(pointer: coarse)').matches;
  const preferences = readSettings(storage, touch);
  // The version of the trained network the player picked, if any, and the
  // network the page plays for it, the default without one. Picking another
  // reloads the page (changeNetwork), so every download, digest check and
  // offline report this page makes is about this network.
  let trainedNetwork = preferences.trainedNetwork;
  const network = playNetwork(trainedNetwork);
  const requested = new URLSearchParams(location.search).get('opponents');
  const requestedMode = new URLSearchParams(location.search).get('mode');
  let mode = $state(['watch', 'physical', 'guided'].includes(requestedMode) ? requestedMode : 'play');
  let opponents = $state(normalizeOpponents(OPPONENT_TYPES.includes(requested) ? requested : preferences.opponents ?? preferences.difficulty));
  // The player's own table as their record holds it, seat by seat, or null
  // where it holds none: a record from before tables were stored so, one a
  // reset read as Trained, or a page whose address asks for a table, which
  // is no stored choice. A stand-in is known by it after a reload (below).
  const storedTable = !OPPONENT_TYPES.includes(requested) && Array.isArray(preferences.opponents) ? preferences.opponents : null;
  // On a page whose address asks for a table, the one the settings held: it
  // stays the stored one, whatever is played there, until the player picks
  // opponents on that page. Null on any other page.
  let ownTable = $state.raw(OPPONENT_TYPES.includes(requested) ? normalizeOpponents(preferences.opponents ?? preferences.difficulty) : null);
  // The table as the settings name it: the one type when all three opponents
  // match, otherwise 'custom'. It follows the opponents, so the two agree.
  let difficulty = $derived(opponentPreset(opponents));
  // The table this match's Club opponents stand in for, or null while it
  // plays no stand-in (opponents.js). A player who would not wait for the
  // trained network to download took Club meanwhile: the match is Club's and
  // shows it, and this, the table they chose, stays their stored preference,
  // for the next game to go back to once the network is at hand. It ends as
  // the player picks opponents themself (start).
  let returnTable = $state.raw(null);
  // Replaced by the current table each time the dialog opens.
  let draftOpponents = $state(normalizeOpponents(DEFAULT_OPPONENT));
  let customDialog = $state(null);
  let pendingOpponent = $state(null);
  let hints = $state(preferences.hints);
  let confirmDiscards = $state(preferences.confirmDiscards);
  let shortcuts = $state(preferences.shortcuts);
  let tileFace = $state(preferences.tileFace);
  let pendingTileFace = $state(null);
  let faceWarning = $state('');
  let faceLoad = null;
  let reviewAdviser = $state(preferences.reviewAdviser);
  // Whether Trained AI's reviews keep its move back until the player asks to
  // see it, and the other players' tiles too. Both are stored with the other
  // preferences, so a quiz the player set up is still one after a reload.
  let reviewHideMove = $state(preferences.reviewHideMove);
  let reviewHideTiles = $state(preferences.reviewHideTiles);
  // Which decisions the review of the game steps through, stored with the
  // other preferences, so that it is as the player left it in the next game
  // and after a reload.
  let reviewFilter = $state(preferences.reviewFilter);
  setContext(TILE_FACE_CONTEXT, () => tileFace);
  onMount(() => restShines());
  let ready = $state(false);
  let startupNote = $state(startupWords(null, false, false));
  // A page plays one trained network, so its download is the only optional
  // one: readiness and availability are read straight from offline.
  let offline = $state(INITIAL_OFFLINE);
  let failure = $state('');
  let storageWarning = $state('');
  let saveConflict = $state('');
  let reloadButton = $state(null);
  // The same beside whatever cannot be pressed for it.
  let conflictLine = $derived(!saveConflict ? '' : saveConflict === PLAYING_ELSEWHERE ? HELD_ELSEWHERE : RELOAD_TO_CONTINUE);
  let notice = $state('');
  let loadNote = $state('');
  // What the opponent's worker last said of the network while it loads it,
  // for the modes other than Play, which show it beside their own thinking.
  let workerNote = $state('');
  // Whether the opponents' worker holds the network (network-held.js), as
  // state of the page's own: each screen that names a wait is handed it, and
  // computes its note again when it changes.
  let workerHolds = $state(false);
  let session = $state.raw(null);
  let view = $state(null);
  // Which hand is on the table, for the seats to know its calls from the last one's (Seat).
  let deal = $state('');
  let choices = $state([]);
  let log = $state([]);
  let busy = $state(false);
  let thinking = $state(false);
  let recovery = $state(false);
  let trainedAvailable = $state(false);
  let standings = $state(null);
  // The hands the waiting players lay open at an exhaustive draw, which the
  // result shows and the table turns face up; none at any other time.
  let tenpaiHands = $state.raw([]);
  // Who paid each win of the hand just ended, for the result to say.
  let winPayers = $state.raw([]);
  // Whose call beat the player's last one to its tile, until they next choose.
  let beaten = $state('');
  // How many hands the game's log holds: the finished ones only.
  let loggedHands = $state(0);
  let notes = $state(null);
  // The hand review's heading, which takes focus as the review opens.
  let reviewHeading = $state(null);
  // Why a press on a set of buttons could not be done, which is said beside
  // them (say): the result's (ScoreScreen), the final standings' (Standings)
  // and the settings' Export game's (AppSettings).
  let failures = $state({ result: '', standings: '', export: '' });
  // How many presses on the standings' own buttons have failed, for the
  // result to step aside on a phone, where it is a sheet over them.
  let standingsFailures = $state(0);
  // The final standings' heading, which takes focus as the game ends.
  let standingsHeading = $state(null);
  // Whether the result's chip shows (ScoreScreen says): the page then ends
  // lower, so that its last line can be scrolled clear of the chip.
  let resultChip = $state(false);
  let picked = $state(null);
  let selected = $state(null);
  let handElement = $state(null);
  let callElement = $state(null);
  let settingsOpen = $state(false);
  let watchScreen = $state(null);
  // Trained AI's review of the match, kept while that match is: of the game
  // so far from any hand's result, taken on to each later one, and of the
  // whole game once it is over. And whether its screen is open. It reviews
  // on while the screen is shut, until the next deal (nextHand), and waits
  // while the hand's own notes ask Trained AI (notesAsking), and while its
  // reasoning about a decision does (insightAsking).
  let matchReview = $state.raw(null);
  let reviewingGame = $state(false);
  // The review's reasoning about the match's decisions (MatchInsight): each
  // decision's Why line and what would change Trained AI's mind, kept beside
  // the review for the match, and stopped wherever the review stops for the
  // next deal.
  let matchInsight = $state.raw(null);
  // Where the player is in that review, `{ hand, step }`, kept for the match
  // so that closing the review and opening it again comes back to the same
  // decision. It is let go when the review is taken on to hands played since,
  // so that the review opens on the newest of them, and with the review.
  let reviewPlace = $state(null);
  // What the player has revealed in that review, decision by decision
  // ("hand:step"), where the settings keep Trained AI's move or the other
  // players' tiles back, with any move they picked there: kept for the match
  // beside the place, so that no decision asks again, through steps, closing
  // and opening and the hands added later. Nothing of it is saved: a new
  // review of another match, a new game or a reload asks afresh.
  let reviewRevealed = $state({});
  // The hand's own notes, opened by View table / my hand or Review final
  // hand, ask Trained AI a decision at a time (Review), of the page's one
  // worker, which answers its requests in turn. The review asks the same
  // worker up to eight decisions a request, so each note would wait behind
  // one of its batches: a hand's notes would take twenty seconds rather than
  // two or three. So the notes say when they begin and stop asking, and
  // before each batch the review waits for them at its gate, then goes on
  // exactly where it was: the same hand, the same hands queued and the same
  // word from the player. Nothing need start it again, so the review of the
  // whole game behind the standings still reaches the trend. Each time the
  // notes begin to ask, only their first question can still wait behind a
  // batch, the one already sent, whichever of the two was opened first, the
  // review's screen open or shut. Its deadline runs from when the worker
  // begins it (requestPolicy), so that wait slows it but cannot make it run
  // out of time. Once the review has timed the device (batchFor), the wait is
  // about ten seconds at most on one that takes up to ten seconds a position:
  // the decisions Trained AI hesitates over are asked again in a batch of
  // their own (suits.js), which waits at the gate as the first did.
  const notesAsking = new Asking();
  // The review's reasoning asks the same worker, in passes that take about as
  // long as the review's batch, the tables it hesitates over asked again
  // (review-insight-policy.js), each request sent only while the notes
  // ask nothing and no batch is with the worker: the review's, counted as it
  // is sent (workerBatches), or another pass. Its spells (insightAsking)
  // shut the review's gate as the notes' do, so the review waits there for
  // the whole of a Why line or a search, until the worker has answered its
  // last pass, and sends no batch to wait behind one. Neither ever waits in
  // the worker's queue for the other, only at its gate in the page. The
  // notes' first question waits behind whichever of the two is with the
  // worker, one at most, as it waited behind a batch before.
  const insightAsking = new Asking(), workerBatches = new Asking();
  const reviewBatch = countedBatches(analyzeBatch, workerBatches);
  // A review and its reasoning ask bigger batches once their batches run on
  // the graphics card (batchMostFor, gpu-batches.js), which the settings
  // name too. Play never runs there.
  const batchMost = () => batchMostFor(policyRuntime());
  let trainedRuntime = $state(policyRuntime());
  const reasoning = reviewInsight({ PhysicalAnalysis, review_facts, analyzeBatch, asking: insightAsking, notes: notesAsking,
    batches: workerBatches, positionMs: () => matchReview?.positionMs ?? null, batchMost });
  // The reviewed games this browser keeps, which a finished review joins.
  let reviewTrend = $state.raw(readTrend(storage));

  let me = $derived(view?.seats[0]);
  let handTiles = $derived(me ? [...me.hand, ...(me.drawn ? [me.drawn] : [])] : []);
  let discardChoices = $derived(choices.filter((choice) => choice.kind === 'discard'));
  let callChoices = $derived(choices.filter((choice) => choice.kind !== 'discard'));
  let myTurn = $derived(view?.phase === 'act' && me?.turn);
  let shownDora = $derived(hints ? (view?.dora_types ?? []) : []);
  let selectedTile = $derived(selected === null ? null : handTiles[selected]);

  // Stored when a preference changes, not whenever this effect reruns. A
  // player who has not picked a network has no trainedNetwork in the record.
  let storedSettings = null;
  const currentSettings = () => {
    // While a stand-in holds, the preference is the table it stands in for,
    // not the Club this one match plays.
    const table = ownTable ?? returnTable ?? opponents;
    return { difficulty: opponentPreset(table), opponents: [...table], hints, confirmDiscards, shortcuts, tileFace, reviewAdviser, reviewHideMove,
      reviewHideTiles, reviewFilter, trainedNetwork };
  };
  $effect(() => {
    storedSettings = writeSettings(storage, currentSettings(), storedSettings);
  });

  // Held sideways, a phone's screen has room under the game's bar for the
  // hand and the player's choices only with nothing between them, so while
  // a hand is played the choices are drawn in the player's seat, right under
  // the hand and over the called sets and discards (PlayerHand), rather
  // than after the seat. They are drawn in one place or the other rather
  // than moved by CSS, so that a screen reader and the keyboard go through
  // them in the order they are seen. As the screen turns, a choice that had
  // focus would go with the place it was in, dropping focus to the page, so
  // the same choice where they are now drawn has it instead.
  const SIDEWAYS = '(max-height: 500.98px) and (orientation: landscape)';
  let sideways = $state(matchMedia(SIDEWAYS).matches);
  let choicesInSeat = $derived(sideways && view?.phase !== 'over' && !standings);
  onMount(() => {
    const media = matchMedia(SIDEWAYS);
    const turned = async () => {
      const kept = [...(callElement?.querySelectorAll('button') ?? [])].indexOf(document.activeElement);
      sideways = media.matches;
      if (kept < 0) return;
      await tick();
      callElement?.querySelectorAll('button')[kept]?.focus();
    };
    media.addEventListener('change', turned);
    return () => media.removeEventListener('change', turned);
  });

  // Where the game's bar ends, which stays at the top of a phone's screen
  // (AppSettings), and 0 where it goes with the page.
  const roof = () => {
    const bar = document.querySelector('.bar');
    return bar && getComputedStyle(bar).position === 'sticky' ? bar.getBoundingClientRect().bottom : 0;
  };

  // A call is offered under a table that fills the window, so the choices
  // can sit below the fold on an ordinary screen. Being asked a question
  // whose answers are off screen is no question at all, so the buttons are
  // brought into view when they appear, by the shortest scroll that does
  // it and none at all when they are already there. They are measured
  // themselves: held sideways they share their rows with the staged
  // discard, and their own row has no box (TurnChoices). Held sideways, the
  // hand the player answers from comes into view too, below the game's bar,
  // which stays at the top of the screen (AppSettings): with the buttons in
  // view and the hand's top above that, as at the foot of the page, the
  // page scrolls back up to the hand, as far as keeps the buttons in view.
  // Upright and on a desktop the page stays where it is once the buttons
  // show. All is measured once the play area has finished easing and the
  // choices have slid in (TurnChoices): with reduced motion every change of
  // style eases over a hundredth of a millisecond (app.css), which takes a
  // frame or two, and until then a hand that has just thrown its drawn tile
  // keeps that tile's gap, its tiles a pixel narrower and the buttons that
  // much higher; and the slide's delay is not shortened, so until it ends
  // the buttons sit 4 pixels low.
  // The offer of Club, while a first visit downloads the network, is all the
  // player can press then, and lay under the edge of a laptop's low window.
  // It can wait, as a call cannot: only a player who has the hand before
  // them, its upper half at least, is brought to it, not one who reads the
  // tile guide.
  // A tablet turned meanwhile lays the table out anew, so it is done again as
  // the screen turns, a frame later: Safari moves the page itself as it turns.
  let turns = $state(0);
  onMount(() => {
    const media = matchMedia('(orientation: portrait)'), turned = () => requestAnimationFrame(() => { turns++; });
    media.addEventListener('change', turned);
    return () => media.removeEventListener('change', turned);
  });
  $effect(() => {
    void turns;
    const asked = callChoices.length > 0;
    if (mode !== 'play' || !(asked || offerMeanwhile) || !callElement) return;
    const section = callElement, hand = handElement;
    let live = true;
    const bringIntoView = () => {
      if (!live) return;
      const buttons = [...section.querySelectorAll('.call-options button, [data-club-meanwhile]')];
      if (!buttons.length) return;
      const held = hand?.getBoundingClientRect();
      if (!asked && !(held && held.top >= 0 && (held.top + held.bottom) / 2 <= window.innerHeight)) return;
      const boxes = buttons.map(button => button.getBoundingClientRect());
      const room = parseFloat(getComputedStyle(buttons[0]).scrollMarginBottom) || 0;
      const top = Math.min(...boxes.map(box => box.top)), bottom = Math.max(...boxes.map(box => box.bottom));
      const gentle = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
      const behavior = gentle ? 'auto' : 'smooth';
      if (bottom + room > window.innerHeight || top < 0) {
        buttons[boxes.findIndex(box => box.bottom === bottom)].scrollIntoView({ block: 'end', behavior });
        return;
      }
      if (!sideways || !asked) return;
      const lift = Math.min(roof() - (held?.top ?? roof()), window.innerHeight - bottom);
      if (lift > 0) window.scrollBy({ top: -lift, behavior });
    };
    const easing = [
      ...section.closest('.play-area')?.getAnimations({ subtree: true }).filter(animation => animation instanceof CSSTransition) ?? [],
      ...section.getAnimations({ subtree: true }).filter(animation => animation instanceof CSSAnimation
        && Number.isFinite(animation.effect?.getComputedTiming().endTime)),
    ];
    void Promise.allSettled(easing.map(motion => motion.finished)).then(bringIntoView);
    return () => { live = false; };
  });

  // When the turn comes to you and nothing else has focus, the hand takes
  // it, so the arrows and Enter work at once: the shortcuts only run with
  // focus inside the hand, which keeps them off the controls.
  $effect(() => {
    if (mode !== 'play' || busy || failure || saveConflict || !myTurn || !handElement || !shortcuts || touch) return;
    const active = document.activeElement;
    if (!active || active === document.body || handElement.contains(active)) {
      handElement.focus({ preventScroll: true });
    }
  });

  // And a hand that ends below the screen, or begins under the game's bar, is
  // brought onto it, by as little as will: in a window neither wide nor high,
  // as a foldable's on its side, a called set or a riichi pushes it down
  // (MatchTable). A choice offered with the turn brings its buttons into view,
  // and the hand over them (above).
  $effect(() => {
    if (mode !== 'play' || busy || !myTurn || !handElement || callChoices.length) return;
    const { top, bottom } = handElement.getBoundingClientRect();
    if (top >= roof() && bottom <= window.innerHeight) return;
    handElement.scrollIntoView({ block: 'nearest', behavior: window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  });

  function update(owner) {
    if (session !== owner) return;
    view = owner.view;
    // The end of the game counts one hand more, and deals none.
    if (!owner.over) deal = `${owner.seed} ${view.hands_played}`;
    choices = owner.choices;
    log = owner.events;
    busy = owner.busy;
    thinking = owner.thinking;
    failure = owner.failure;
    recovery = owner.needsRecovery;
    // Every move updates the view. A fresh copy of an unchanged table would
    // rerun the preferences effect each time, over other tabs' changes.
    if (!sameOpponents(opponents, owner.opponents)) {
      // Given to Club while a Trained opponent was awaited, the match plays
      // a stand-in, and the table it had stays the player's preference.
      // Club taken after a failure is the player's new table, as before.
      if (owner.stoodIn && !returnTable) returnTable = standInFor(opponents, owner.opponents);
      opponents = [...owner.opponents];
    }
    pendingOpponent = owner.pendingOpponent;
    standings = owner.over ? owner.engine.standings() : null;
    tenpaiHands = view.phase === 'over' ? owner.tenpaiHands : [];
    winPayers = view.phase === 'over' ? owner.winPayers : [];
    loggedHands = owner.engine.game_log_hands();
    if (!thinking) loadNote = '';
  }

  function stopForConflict(message) {
    // Closed first: it hands focus back to the menu that opened it, which is
    // disabled with the rest.
    customDialog?.close();
    // A finished hand's or game's button hands focus to the line beside it.
    if (view?.phase !== 'over') void focusReload(tick, () => reloadButton);
    saveConflict = message;
    session?.dispose();
    session = null;
    choices = [];
    busy = false;
    thinking = false;
    recovery = false;
    pendingOpponent = null;
    // What failed here is the other window's now, and its ways on with it. The
    // finished hands stay finished, though Export game cannot be pressed.
    failure = '';
    selected = null;
    picked = null;
    // One that is open stays until the player closes it: it is made from a
    // copy of the match, and a finished game's cannot be had again once
    // another window has dealt the next one over it.
    if (!reviewingGame) dropGameReview();
  }

  const matchStore = new MatchStore(storage, navigator.locks, {
    onConflict: stopForConflict,
    onWarning: (message) => { storageWarning = message; },
  });

  const callbacks = {
    // Greedy: the opponent plays its best move, by the last hand's rules
    // where they apply, not a sample of them. Its weights say whether it
    // hesitates, and the renamed game is then asked too
    // (MatchSession.trainedMove).
    ai: (planes, mask, signal) => analyzePolicy(planes, mask, signal),
    onChange: update,
    onSave: (snapshot) => matchStore.save(snapshot),
    guard: (task) => matchStore.run(task),
  };

  // Direct links to Watch or Physical play must not resume, create or save a
  // regular match. Restore it once, when the user first enters Play.
  let playStarted = false;
  $effect(() => {
    if (!ready || mode !== 'play' || playStarted) return;
    playStarted = true;
    // Only readiness and the mode decide this; what the restore reads on the
    // way must not make it run again on every change of opponent or network.
    untrack(() => {
      const saved = matchStore.read();
      if (saved) {
        try {
          session = MatchSession.restore(Game, saved, callbacks);
          // Nothing saved marks a stand-in. A match that plays Club exactly
          // where the player's own stored table says Trained is one, taken
          // before the page was loaded again: the table stays their
          // preference rather than being written over with the match's, and
          // the network they wait for is asked for again where it can be
          // saved (where it cannot, nothing fetches it until a Trained move
          // asks, and the next new game is their table: opponents.js). A record that
          // holds no table of its own is written over, as it always was. The
          // table is the one stored by now: another window may have changed
          // it since this page was loaded in another mode.
          returnTable = standInFor(storedTable && (readSettings(storage, touch).opponents ?? storedTable), session.opponents);
          update(session);
          if (session.opponents.includes('neural') || returnTable) downloadAi();
          void session.run();
          // A finished match opens on its standings, which take focus and the
          // top of the screen (ScoreScreen's onstandings).
        } catch (error) {
          // Preserve the only saved copy until the user chooses New game.
          failure = `The saved match could not be restored: ${error.message}. Choose New game to start again.`;
        }
      } else start();
    });
  });

  // Trained opponents are asked as the player throws a tile, and their worker
  // has the network to load first, a second or more, or all of it to download
  // where storage refused it. It does so while the player still thinks: not
  // for a table without a Trained seat, nor at the end of a game, whose player
  // reads the standings, nor while the opponents move and ask for themselves.
  // Nor once they have failed: the player may go on with Club, whose run still
  // finds the seats Trained as it begins (busy).
  $effect(() => {
    if (mode === 'play' && session && !standings && !busy && !failure && opponents.includes('neural')
      && (offline.network === 'ready' || (offline.network === 'refused' && navigator.onLine))) untrack(() => warmPolicy());
  });

  onMount(() => {
    let mounted = true;
    const unwatchOffline = watchOffline(value => { if (mounted) offline = value; });
    let ended = () => {};
    const started = new Promise(done => { ended = done; });
    const unwatchModel = watchModelAvailability({
      probe: modelIsAvailable, watchOffline, refreshOffline, watchHeld: watchNetworkHeld, started,
      onChange: available => { if (mounted) trainedAvailable = available; },
    });
    reportProgress((note) => { if (mounted && thinking) loadNote = note; });
    reportLoading((note) => { if (mounted) workerNote = note; });
    const unwatchHeld = watchNetworkHeld(value => { if (mounted) workerHolds = value; });
    // Where a review's batches run decides its time a position, which is none
    // once they run elsewhere than where it was measured (MatchReview): its
    // screen keeps what it last read, so the review tells it to read again.
    reportRuntime((value) => {
      if (!mounted) return;
      trainedRuntime = value;
      matchReview?.notify();
    });
    const startup = new AbortController();
    // The page waits for the engine and the selected tile graphics at once,
    // and its line says which it still waits for (startupWords).
    let tiles = null, drawn = false, engine = false;
    const show = () => { if (mounted) startupNote = startupWords(tiles, drawn, engine); };
    // The whole game is saved for offline play only once the page has started,
    // also where the player came back to the page or online meanwhile
    // (started): beside the page's own start it shared a slow line with it. It
    // has its own honest status. An engine that never comes does not hold it
    // back for good: a minute after the graphics it goes ahead, and a page
    // loaded again finds the engine among what is saved. So the page then says
    // that it still waits, with Reload, until the engine comes after all.
    let saving = false, late = null;
    const save = () => {
      clearInterval(late);
      if (saving || startup.signal.aborted) return;
      saving = true;
      ended();
      void startOffline();
    };
    const notLoaded = why => `The game could not finish loading: ${why}. Reconnect and reload to retry.`;
    // What the browser says of an engine that did not come, or of a web page
    // that came in its place, tells a player nothing.
    const engineStart = init().catch(() => { throw new Error('its rules engine could not be fetched from the site'); });
    const overdue = () => {
      if (mounted && !startup.signal.aborted) failure = notLoaded('its rules engine has not arrived yet');
      save();
    };
    Promise.all([engineStart.then(() => { engine = true; show(); }), preloadTiles((done, total) => {
      tiles = { done, total };
      show();
    }, { face: tileFace, signal: startup.signal }).then(() => { drawn = true; show(); if (!engine && !saving) late = deadline(60000, overdue); })]).then(() => {
      if (mounted && !startup.signal.aborted) { failure = ''; ready = true; }
    }).catch((error) => {
      if (!mounted || startup.signal.aborted) return;
      failure = globalThis.WebAssembly ? notLoaded(error.message ?? error) : 'This browser has WebAssembly switched off, and the game needs it. Lockdown Mode does that.';
    }).finally(save);
    // Completed actions are already saved inside their writer transaction.
    // Never write an old snapshot during pagehide. A cached page must restore
    // the current record rather than resume a stale engine on Back navigation.
    const leave = () => { startup.abort(); faceLoad?.abort(); matchInsight?.stop(); matchReview?.dispose(); session?.dispose(); resetPolicy(); matchStore.close(); };
    const returnToPage = (event) => { if (event.persisted) location.reload(); };
    const storageChanged = (event) => { if (playStarted) matchStore.changed(event); };
    window.addEventListener('pagehide', leave);
    window.addEventListener('pageshow', returnToPage);
    window.addEventListener('storage', storageChanged);
    return () => {
      mounted = false;
      startup.abort();
      faceLoad?.abort();
      unwatchOffline();
      unwatchModel();
      unwatchHeld();
      window.removeEventListener('pagehide', leave);
      window.removeEventListener('pageshow', returnToPage);
      window.removeEventListener('storage', storageChanged);
      matchStore.close();
      matchInsight?.stop();
      matchReview?.dispose();
      session?.dispose();
      reportProgress(null);
      reportLoading(null);
      reportRuntime(null);
      resetPolicy();
    };
  });

  // Whether the tile face's failure has been said in the settings' dialog,
  // under its select (AppSettings). The page's line then shows it, once the
  // dialog is closed, without saying it again: inserted as an alert as the
  // dialog closed, it was heard a second time.
  let faceWarningSaid = $state(false);
  $effect(() => { if (faceWarning && settingsOpen) faceWarningSaid = true; });
  async function changeTileFace(value) {
    if (!ready) return;
    const next = normalizeTileFace(value);
    faceLoad?.abort();
    faceWarning = '';
    faceWarningSaid = false;
    const owner = new AbortController();
    faceLoad = owner;
    pendingTileFace = next === tileFace ? null : next;
    if (next === tileFace) { faceLoad = null; return; }
    try {
      await preloadTiles(() => {}, { face: next, signal: owner.signal });
      if (faceLoad === owner && !owner.signal.aborted) tileFace = next;
    } catch (error) {
      if (faceLoad === owner && !owner.signal.aborted) faceWarning = `The selected tile graphics could not load: ${error.message ?? error}. Your previous tiles and match are unchanged. Select the face again to retry.`;
    } finally {
      if (faceLoad === owner) { pendingTileFace = null; faceLoad = null; }
    }
  }

  // A new game or a restored match asks for the trained save; the offline
  // panel's button is the player's own ask, the one that tries again a save
  // storage refused in this page (offline.js prepareOfflineAi).
  function downloadAi() { void prepareOfflineAi().catch(() => {}); }
  function downloadAiForPlayer() { void prepareOfflineAi({ byPlayer: true }).catch(() => {}); }

  // Another network is loaded with the page, not swapped into this one: the
  // opponents' worker, every adviser and the offline status are about the
  // network a page plays. So the pick is saved and the page loads again, in
  // the mode it was in. Matches, guided games and physical tables are saved
  // and come back as they were; a watched game is not saved, and ends, and
  // the physical table's undo history lives only in the page.
  function changeNetwork(version) {
    if (version === network.version) return true;
    // Offline, a network that was never saved here cannot be loaded, and
    // Trained then waits for a connection. The one playing now stays saved
    // if it was, so picking it again brings it back.
    if (!confirm(networkQuestion(version, mode, { unsaved: Boolean(storageWarning || (modeWarning?.mode === mode && modeWarning.message)), left: leftUnsaved(),
      reviewed: Boolean(matchReview?.decisions.length), online: navigator.onLine }))) return false;
    // Picking the default is no pick, so the page moves on with the default
    // when a newer network is published, with which any other pick goes too
    // (readSettings).
    trainedNetwork = version === MANIFEST.version ? undefined : version;
    storedSettings = writeSettings(storage, currentSettings(), storedSettings);
    // A pick that is not kept would be lost as the page reloads.
    if (readSettings(storage, touch).trainedNetwork !== trainedNetwork) {
      trainedNetwork = preferences.trainedNetwork;
      storedSettings = writeSettings(storage, currentSettings(), storedSettings);
      notice = 'This browser is not keeping your settings, so another trained network cannot be loaded here.';
      return false;
    }
    loadAgain();
    return true;
  }

  // Why the mode on the screen cannot save what is played in it, `{ mode,
  // message }`: Physical and Guided play keep saves of their own. What was
  // left unsaved for another mode, their store knows (leftUnsaved).
  let modeWarning = $state.raw(null);

  // A new version is taken at the player's word alone, asked for as another
  // network is: the page loads again with it once it has taken over. Why it
  // could not is said over whatever is on the screen, as the question was:
  // the page's notice line may have been scrolled away.
  let updating = $state(false);
  async function takeNewVersion() {
    if (updating || !confirm(updateQuestion(mode, { unsaved: Boolean(storageWarning || (modeWarning?.mode === mode && modeWarning.message)), left: leftUnsaved(),
      reviewed: Boolean(matchReview?.decisions.length), downloading: waitIsDownload(workerNote, offline, { held: workerHolds }),
      offline: !navigator.onLine && Boolean(offline.aiReady) }))) return;
    updating = true;
    const refused = await takeUpdate(loadAgain);
    if (!refused) return;
    updating = false;
    alert(refused);
  }

  // Loads the page again in the mode it is in.
  function loadAgain() {
    const address = new URL(location.href);
    if (mode === 'play') address.searchParams.delete('mode');
    else address.searchParams.set('mode', mode);
    // The same address with a fragment would only scroll, not load again.
    if (address.href === location.href) location.reload();
    else location.replace(address.href);
  }

  // Deals a new match: at the table named, which is the player's own pick
  // and ends a stand-in, or else at the table as it is. While a stand-in
  // holds, that is the table it stands in for, and the stand-in ends, unless
  // the network is not at hand and its download is under way: then the
  // stand-in again, which goes on holding (opponents.js).
  function start(strength = null) {
    if (saveConflict) return;
    let table = strength ?? opponents;
    if (strength) { returnTable = null; ownTable = null; }
    else if (returnTable) {
      table = tableAfterStandIn(returnTable, {
        atHand: trainedAtHand({ network: offline.network, workerLoaded: networkInWorker() }),
        underWay: trainedUnderWay({ network: offline.network, workerNote }),
      });
      if (!standInFor(returnTable, table)) returnTable = null;
    }
    session?.dispose();
    dropGameReview();
    matchStore.newMatch();
    picked = null;
    selected = null;
    beaten = '';
    notes = null;
    failures = { result: '', standings: '', export: '' };
    standingsFailures = 0;
    notice = '';
    loadNote = '';
    session = new MatchSession(Game, Date.now() % 2 ** 31, table, callbacks);
    if (session.opponents.includes('neural') || returnTable) downloadAi();
    // No seat asks the network any more, for which its worker holds some 400 MB,
    // and a phone closes the pages that hold most first. The notes and the
    // review that ask it start it again, from what is saved on the device.
    else if (offline.aiReady) resetPolicy();
    void session.run();
  }

  function startFresh(strength = null) {
    if (!ready || saveConflict) return false;
    if (session?.progressed && !confirm('Leave this unfinished match and deal a new one?')) return false;
    start(strength);
    return true;
  }

  // Play again, and New game beside a failure, go as they are pressed: focus
  // goes on to the new hand where the keyboard pressed them, at once, since
  // its Trained opponents may have a download to wait for.
  async function dealOn(event) {
    const byKeyboard = pressedByKeyboard(event);
    if (!startFresh()) return;
    await tick();
    if (byKeyboard && (!document.activeElement || document.activeElement === document.body)) handElement?.focus({ preventScroll: true });
  }

  function configureTable() {
    settingsOpen = false;
    // The player's own table: during a stand-in the match plays another.
    draftOpponents = [...(returnTable ?? opponents)];
    customDialog?.showModal();
  }

  function startCustomTable() {
    if (startFresh([...draftOpponents])) customDialog?.close();
  }

  // While a stand-in holds, the select shows "Club meanwhile", and any pick
  // there is the player's own. The table the match already plays, Club for
  // a choice of Trained, becomes their choice as the match stands: nothing
  // is dealt for it, the match goes on, and the stand-in ends (the stored
  // choice follows the match's table once no other is kept for it). Any
  // other pick deals its table, as a pick always does.
  function changeOpponents(event) {
    const strength = event.currentTarget.value;
    // The control displays the active mode until the change is confirmed.
    event.currentTarget.value = returnTable ? 'meanwhile' : difficulty;
    if (strength === 'meanwhile') return;
    if (strength === 'custom') configureTable();
    else if (returnTable && strength === difficulty) { returnTable = null; ownTable = null; }
    else if (strength !== difficulty || returnTable) startFresh(strength);
  }

  function canDiscard(tile) { return !busy && !failure && !saveConflict && discardChoices.some((choice) => choice.tile === tile); }

  // A move made from the hand, or from the buttons of a call, hands focus to
  // the hand as the next decision comes: with the hand's keys on, for its
  // arrows and Enter; and with them off where the keyboard pressed it, whose
  // player would otherwise tab back from the page every time (`byKeyboard`).
  // The pressed tile was disabled while the opponents played, and a call's
  // button goes with the call, which dropped focus to the page.
  async function choose(choice, byKeyboard = false) {
    if (!session || busy) return;
    const owner = session, before = $state.snapshot(view);
    const held = handElement?.contains(document.activeElement) || callElement?.contains(document.activeElement);
    picked = null;
    selected = null;
    beaten = '';
    await owner.choose(choice);
    await tick();
    // An opponent has failed, or another window has the match: the ways on
    // stand above the hand, and Tab would go on below it from the tile that is
    // gone.
    if (failure || saveConflict) {
      const lost = !document.activeElement || document.activeElement === document.body;
      if (held && byKeyboard && lost) (document.querySelector('.recovery-actions button') ?? reloadButton)?.focus();
      return;
    }
    if (session !== owner || owner.closed) return;
    if (['chii', 'pon', 'kan'].includes(choice.kind)) beaten = overtaken(before, view);
    if (!held || busy || view.phase === 'over') return;
    if ((!shortcuts || touch) && !byKeyboard) return;
    const active = document.activeElement;
    if (active === document.body || handElement?.contains(active)) handElement?.focus({ preventScroll: true });
  }

  function discard(tile, byKeyboard = false) {
    const choice = discardChoices.find((entry) => entry.tile === tile);
    if (choice && canDiscard(tile)) void choose(choice, byKeyboard);
  }

  // Without confirmation a press throws its tile, and against opponents that
  // answer at once the next turn's tile is in its place before the second
  // press of a double click lands, which is let go (repeatedClick). With
  // confirmation the first press only selects, and a second on the same tile
  // is how it is thrown. The line over the hand grows a row as it shows what
  // the hand would wait on, so the page moves by as much: the tile stays under
  // the finger, and the choices where they were. As the selection goes, and
  // the row with it, the page moves back: a row further down at every turn, it
  // took the hand under the bar of a phone held sideways. A page that ends
  // on the screen, as on a tall phone, has no room to move: its foot is given
  // what it lacks, for as long as the tile is selected, by an element of its
  // own, which is as high at once as it comes: with reduced motion a change of
  // style eases for a moment (app.css), and there was no room yet.
  let lent = 0, room = $state(0);
  $effect.pre(() => {
    if (selected !== null || !(lent || room)) return;
    window.scrollBy({ top: -lent, behavior: 'instant' });
    lent = 0;
    room = 0;
  });
  async function selectTile(tile, index, event) {
    if (!canDiscard(tile) || (!confirmDiscards && repeatedClick(event))) return;
    picked = null;
    if (!confirmDiscards || selected === index) { discard(tile, pressedByKeyboard(event)); return; }
    const top = handElement?.getBoundingClientRect().top;
    selected = index;
    await tick();
    const moved = handElement ? handElement.getBoundingClientRect().top - top : 0, from = window.scrollY;
    if (moved) window.scrollBy({ top: moved, behavior: 'instant' });
    const short = moved - (window.scrollY - from);
    if (short >= 1) {
      const foot = handElement.closest('main').getBoundingClientRect().bottom;
      room = Math.ceil(window.innerHeight - foot + short);
      await tick();
      window.scrollBy({ top: short, behavior: 'instant' });
    }
    lent += window.scrollY - from;
  }

  // The confirmation's two buttons go as either is pressed. Where one of
  // them had focus, the hand it answered for takes it, rather than the page,
  // with the keys on or off and on a touch screen too: nothing else is left
  // to hold it.
  async function confirmation(act) {
    const held = Boolean(document.activeElement?.closest?.('.confirm-discard'));
    act();
    if (!held) return;
    await tick();
    const active = document.activeElement;
    if (!active || active === document.body) handElement?.focus({ preventScroll: true });
  }

  // A tile pressed by its key: with Select before discarding on, the first
  // press selects it and a second throws it, as presses of a pointer do.
  function pressTile(index) {
    const tile = handTiles[index];
    if (!canDiscard(tile)) return;
    if (!confirmDiscards || selected === index) { discard(tile, true); return; }
    picked = null;
    handElement?.querySelector(`[data-hand-index="${index}"]`)?.focus({ preventScroll: true });
    selected = index;
    void tick().then(() => showMarked(handElement));
  }

  function syncHandFocus(event) {
    const tile = event.target.closest('[data-hand-index]');
    const index = tile ? Number(tile.dataset.handIndex) : null;
    if (picked !== null) picked = index;
    // Native Tab navigation must not leave a confirmation for a different tile.
    // A press moves focus too, before it selects its own tile: a selection that
    // went first would move the hand, and the press would land beside its tile.
    if (selected !== null && selected !== index && event.target.matches(':focus-visible')) selected = null;
  }

  async function onKey(event) {
    if (mode !== 'play' && mode !== 'watch') return;
    // Enter held down presses nothing twice in play: its repeats would press
    // whatever took the pressed control's place, a tile or a call of the
    // next decision, or wherever focus went as it did, such as New game and
    // its confirmation (heldPress). Nor in Watch, whose button keeps focus
    // and would play move after move. The physical table and the guided
    // game keep a held Enter's repeats, on Undo and a palette's tiles: there
    // nothing takes a pressed button's place that a repeat could harm.
    if (heldPress(event)) { event.preventDefault(); return; }
    if (mode !== 'play' || !shortcuts || !myTurn || busy || failure || !acceptsHandKey(event, handElement)) return;
    if (event.key === 'Escape') { picked = null; selected = null; return; }
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      const owner = session;
      const step = event.key === 'ArrowLeft' ? -1 : 1;
      selected = null;
      await tick();
      if (session !== owner || busy || failure || saveConflict || !myTurn || !handElement?.contains(document.activeElement)) return;
      // Only enabled, actually focused tiles can acquire a keyboard marker.
      picked = moveHandFocus(handElement, step);
      // Once the line over the hand has its words, which can push it down.
      await tick();
      showMarked(handElement);
      return;
    }
    // A key held down throws no second tile and makes no second choice. Only
    // the keys that act here are taken from the browser: a held arrow down,
    // Page Down or Tab still scrolls the page or moves focus on.
    if (event.repeat) {
      if (handKeyActs(event)) event.preventDefault();
      return;
    }
    if (event.key === 'Enter' || event.key === ' ') {
      const focused = event.target.closest('[data-hand-index]');
      const index = focused ? Number(focused.dataset.handIndex) : picked;
      if (index !== null && canDiscard(handTiles[index])) {
        event.preventDefault();
        pressTile(index);
      }
      return;
    }
    const digit = digitOf(event), letter = letterOf(event);
    if (digit && digit !== '0') {
      const index = Number(digit) - 1;
      if (me.hand[index]) { event.preventDefault(); pressTile(index); }
    } else if (digit === '0' && me.drawn) {
      event.preventDefault();
      pressTile(me.hand.length);
    } else if (letter === 'r') {
      const first = callElement?.querySelector('[data-choice="riichi"]');
      if (first) { event.preventDefault(); first.focus(); }
    } else if (letter === 't') {
      const tsumo = choices.find((choice) => choice.kind === 'tsumo');
      if (tsumo) { event.preventDefault(); void choose(tsumo, true); }
    }
  }

  // A Trained opponent's first move waits for the network, which on a first
  // visit is a download of minutes on a slow link. Once the wait has been
  // that download, and not the network starting or thinking, for
  // MEANWHILE_AFTER_MS without a break, the turn's controls offer Club
  // meanwhile (TurnChoices): this match's Trained seats are Club's from the
  // press on, as after recovery's Continue with Club opponents, while the
  // download carries on. A download over sooner never shows the button. It
  // goes as the wait ends, and a new wait counts its two seconds anew. A tile
  // thrown while the worker loads the network unasked finds what it said last
  // in workerNote.
  // Nothing is reset here, so the worker and whatever is fetching the
  // network go on; the table the player chose stays their preference
  // (update, returnTable).
  let downloadWait = $derived(thinking && !failure && !saveConflict && waitIsDownload(loadNote || workerNote, offline, { held: workerHolds }));
  let downloadWaitLong = $state(false);
  $effect(() => {
    if (!downloadWait) { downloadWaitLong = false; return; }
    const timer = setTimeout(() => { downloadWaitLong = true; }, MEANWHILE_AFTER_MS);
    return () => clearTimeout(timer);
  });
  // Both, so that the button goes in the same update as the wait, never a
  // moment after it.
  let offerMeanwhile = $derived(downloadWait && downloadWaitLong);
  let standInPressed = false;
  function playClubMeanwhile() {
    session?.clubMeanwhile();
    standInPressed = true;
  }
  // Its button goes as the wait ends. Pressed, it had focus, which the hand
  // takes rather than the page, with the keys on or off: also after a press
  // that came too late to be taken (the last answer already in, the run
  // still holding the save lock), whose button goes a moment later all the
  // same.
  $effect(() => {
    if (downloadWait || !standInPressed) return;
    standInPressed = false;
    const active = document.activeElement;
    if (!active || active === document.body) handElement?.focus({ preventScroll: true });
  });

  // The three ways on beside a failure go with it as they are pressed. Where
  // the keyboard pressed one, focus goes on to the hand, as New game's does,
  // at once: Retry may have the network to fetch first. Should an opponent
  // fail again, the new failure's first button takes it on.
  async function goOn(event, act) {
    const owner = session, byKeyboard = pressedByKeyboard(event);
    const onPage = () => !document.activeElement || document.activeElement === document.body;
    resetPolicy();
    const answered = act(owner);
    if (!byKeyboard) return;
    await tick();
    if (onPage()) handElement?.focus({ preventScroll: true });
    await answered;
    await tick();
    if (session === owner && recovery && (onPage() || document.activeElement === handElement)) document.querySelector('.recovery-actions button')?.focus();
  }
  function retryAi(event) { void goOn(event, match => match?.retry()); }
  function continueClub(event) { void goOn(event, match => match?.continueWithClub()); }
  function continueThisOpponent(event) { void goOn(event, match => match?.continueOpponentWithClub()); }
  // Next hand on the last hand brings the standings in place of another
  // deal, and its button goes for the Final hand caption, so focus goes on
  // to the standings' heading, which says where the player finished, rather
  // than to the page, and the page goes with it however the button was
  // pressed (land). Where the result is not a sheet they come in just above
  // it, often above the screen, on which nothing then said that the game was
  // over: the page moves up to them by as little as shows the heading, with
  // the places and Play again under it, and not at all where it shows. On a
  // phone the result is a sheet over them, which steps aside, leaving its
  // chip (ScoreScreen), and the heading goes to the top of the screen, for
  // the places and the buttons to be on it.
  async function nextHand(event) {
    if (busy || !session) return;
    const owner = session, byKeyboard = pressedByKeyboard(event);
    picked = null;
    selected = null;
    beaten = '';
    // The next deal's trained opponents ask the same network as the review
    // of the game so far, which answers one question at a time, and they go
    // first: the review stops, keeping every hand it has reviewed, and goes
    // on when it is next opened. Its reasoning stops too, keeping whatever
    // it had.
    matchReview?.stop();
    matchInsight?.stop();
    const recorded = owner.commands.length;
    const advanced = await owner.nextHand();
    if (session !== owner || owner.closed) return;
    // The deal is recorded before the new hand's opponents are asked, so a
    // Trained opponent that fails on its first move leaves the hand dealt and
    // the press unanswered. The notes and the failure line of the hand before
    // go with that hand all the same, by what the engine did: kept, they
    // would open as the next result's review, of a hand no longer there.
    if (owner.commands.length > recorded && !owner.over) { notes = null; failures.result = ''; }
    if (advanced && !owner.over && byKeyboard) {
      // The button went with the result, and focus with it, to the page.
      await tick();
      if (session === owner && !failure && (!document.activeElement || document.activeElement === document.body)) handElement?.focus({ preventScroll: true });
    }
    if (!advanced || !owner.over) return;
    // A game whose every hand was reviewed as it was played joins the trend
    // as it ends, rather than whenever its review is next opened, which may
    // be never. Should the review not be taken on to the finished match, the
    // standings' Review whole game tries again, and says why.
    try { takeReviewOn(owner.snapshot()); } catch { /* Said by the standings' button when pressed. */ }
    await tick();
    land(standingsHeading, true, matchMedia(RESULT_SHEET).matches ? 'start' : 'nearest');
  }

  // What is said beside a set of buttons when a press on one could not be
  // done, where the player pressed it (say). The page's notice line would
  // not do: it sits at the top of the page, above the screen at desktop
  // width while the result's and the standings' buttons are pressed, and on
  // a phone under the result's sheet, or behind the settings' dialog, which
  // leaves all outside it unheard by a screen reader while it is open.
  const REVIEW_NOT_BUILT = 'The review could not be built. Your match is unchanged.';
  const HAND_NOT_SAVED = 'The hand could not be saved to a file. Your current match is unchanged.';
  const GAME_NOT_SAVED = 'The game could not be saved to a file. Your current match is unchanged.';
  // How a replay that failed begins; what follows names its error.
  const NOT_REPLAYED = 'The game could not be replayed for review:';

  // Says beside the result's, the standings' or Export game's buttons
  // (`line`) why a press on one failed, or, once the same thing is done from
  // any of them, takes back what was said of it wherever it shows, since it
  // is no longer true; a different failure's words stay. What was said of it
  // is the same words (`same`), or for a replay, which names its error, any
  // reason it could not be replayed. Answers whether it was done, which
  // tells the buttons whether to bring the line into view (ScoreScreen,
  // Standings, AppSettings). On a phone the result is a sheet over the
  // standings, whose buttons a keyboard or a screen reader still reaches
  // beneath it, so a press there that fails has the sheet step aside, for
  // its words and the button with focus to be seen (ScoreScreen).
  function say(line, words, done, same = text => text === words) {
    if (!done) {
      failures[line] = words;
      if (line === 'standings') standingsFailures += 1;
    } else {
      for (const other of Object.keys(failures)) if (failures[other] && same(failures[other])) failures[other] = '';
    }
    return done;
  }

  // The hand as one mjai log, from the result's button.
  function saveLog() {
    if (!session) return;
    try {
      saveLogFile(`riichi-${view.round}-${view.kyoku}-${Date.now()}.mjai.jsonl`, session.engine.log());
    } catch { return say('result', HAND_NOT_SAVED, false); }
    return say('result', HAND_NOT_SAVED, true);
  }

  // The whole game from East 1, from the result, the standings or Export
  // game (`line`). The engine leaves out a hand still being played, whose
  // deal would show the opponents' tiles. Says whether the file was made.
  function saveGame(line) {
    if (!session || session.closed || !view) return;
    try {
      const names = playerNames(view, matchLabels(session.initialOpponents, session.opponents));
      saveLogFile(gameFileName(), session.engine.game_log(names));
    } catch { return say(line, GAME_NOT_SAVED, false); }
    return say(line, GAME_NOT_SAVED, true);
  }

  // The result's button goes as it opens the hand's review, and on a phone
  // the result steps aside with it, so focus goes on to the review, to its
  // heading, rather than to the page (land). Where the result is not a
  // sheet, the heading is brought into view however the button was pressed:
  // nothing was covered there, and the review opens below the result, often
  // below the screen, where a player who clicked would see the button go and
  // nothing else. Where the result is a sheet, on a phone, only a keyboard's
  // press moves the page, since that player follows focus and is shown a
  // ring there. A mouse's or a finger's press is shown no ring and leaves the
  // page where it was: it asked for what the sheet covers, which the sheet
  // uncovers by stepping aside, and the scroll would take the top of the
  // table off a small screen (pressedByKeyboard). The way back to the result
  // is the control just before the review: on a phone the result's chip,
  // which hands focus back to it, and where the result is not a sheet, its
  // own buttons. A review the engine cannot build opens nothing, and false
  // tells the result so: it stays as it was, its button too, with focus, and
  // says why beside its buttons (say).
  function showReview(event) {
    const byKeyboard = pressedByKeyboard(event);
    try { notes = session?.engine.review() ?? []; }
    catch { return say('result', REVIEW_NOT_BUILT, false); }
    say('result', REVIEW_NOT_BUILT, true);
    void tick().then(() => land(reviewHeading, byKeyboard || !matchMedia(RESULT_SHEET).matches));
    return true;
  }

  // Why the match could not be replayed for review, the last time it could
  // not, for the same press to take back once a review opens.
  let replayFailure = '';
  // Takes the review on to the match as it now stands (MatchReview.extend).
  // Where that adds hands, the player's place is let go, so that the review
  // opens next on the newest of them, the hand just played or the final one,
  // as it did when first opened. Throws as extend does, changing nothing.
  function takeReviewOn(snapshot) {
    const known = matchReview?.hands.length ?? 0;
    matchReview?.extend(snapshot);
    if ((matchReview?.hands.length ?? 0) > known) reviewPlace = null;
  }
  // The match is replayed from its saved commands on an engine of the
  // review's own, so the match and its save are left as they are. The first
  // press builds the review; each press after takes it on to the match as it
  // now stands, so a hand reviewed at an earlier result is not asked about
  // again. Says whether the review is open. The network this page plays
  // judges it, averaging over the suits, and the trend keeps which version
  // that was and that it averaged (review-trend.js). Its batches are
  // counted as they go to the worker, and it waits at the gate of the notes'
  // spells and of its reasoning's, which is built with it for the match, and
  // of the worker's batches: a batch the review let go at Stop runs on in the
  // worker, and Continue waits for it here rather than in the worker's queue.
  // Running, the review sends a batch only once its last is answered, so
  // that gate is open then.
  function openGameReview() {
    try {
      if (matchReview) takeReviewOn(session.snapshot());
      else {
        matchReview = new MatchReview(Game, session.snapshot(), { analyzeBatch: reviewBatch, gate: anyGate(notesAsking, insightAsking, workerBatches), batchMost,
          onComplete: review => {
            reviewTrend = recordTrend(storage, { ...review.summary, network: network.version, at: Date.now() });
          } });
        matchInsight = new MatchInsight(matchReview, reasoning);
        reviewPlace = null;
        reviewRevealed = {};
      }
    } catch (error) {
      replayFailure = `${NOT_REPLAYED} ${error?.message ?? error}. Your saved match is unchanged.`;
      return false;
    }
    // The review fills the page as one of its own would, so the browser's
    // Back closes it, rather than leaving the site and every answer it has.
    history.scrollRestoration = 'manual';
    history.pushState({ review: true }, '');
    reviewingGame = true;
    return true;
  }
  // The entry the review added, taken away again as it closes by itself.
  function leaveReviewEntry() { if (history.state?.review) history.back(); }
  onMount(() => {
    // A page loaded again with the review open has the entry and no review.
    if (history.state?.review) history.replaceState(null, '');
    // The entry come back to has the address of before the review.
    const back = () => { if (reviewingGame) void closeGameReview(); nameMode(); };
    window.addEventListener('popstate', back);
    return () => window.removeEventListener('popstate', back);
  });
  // Offered wherever a hand's result is shown (`line`): any hand's result,
  // and once the match is over the standings, beside which the last hand
  // stays on the table, and on a phone the final result over them. Not while
  // the next hand is being dealt, which would leave the review open over a
  // table that has moved on. A match that could not be replayed is said
  // beside the button pressed (say).
  function reviewGame(line) {
    if (!session || session.closed || busy || view?.phase !== 'over') return;
    const opened = openGameReview();
    return say(line, replayFailure, opened, text => text.startsWith(NOT_REPLAYED));
  }

  // Back to the button that opened the review. While the match is under way
  // that is the result's own. Where the result is a sheet, on a phone, the
  // sheet is up again as it was left, with the button in its row at its
  // foot, so nothing need move; elsewhere the button is brought to the
  // middle of the screen. Once the match is over it is the standings' own,
  // wherever the review was opened from: on a phone the result sheet that
  // offered it has stepped aside for them. It is brought to the middle of
  // the screen, clear of the bar at the top and the result's chip at the
  // bottom. Where another window has taken the match on meanwhile, the button
  // cannot be pressed, and the line beside it that says so has focus; the
  // review, which nothing can open again, goes.
  async function closeGameReview() {
    const over = Boolean(standings);
    reviewingGame = false;
    leaveReviewEntry();
    if (!session) dropGameReview();
    await tick();
    const from = document.querySelector(over ? `.standings ${saveConflict ? '[data-standings-failure]' : '[data-review-game]'}`
      : `.screen ${saveConflict ? '[data-result-failure]' : '[data-review-game]'}`);
    from?.focus({ preventScroll: true });
    if (over || !matchMedia(RESULT_SHEET).matches) from?.scrollIntoView({ block: 'center' });
  }

  function dropGameReview() {
    matchInsight?.stop();
    matchInsight = null;
    matchReview?.dispose();
    matchReview = null;
    if (reviewingGame) leaveReviewEntry();
    reviewingGame = false;
    reviewPlace = null;
    reviewRevealed = {};
  }

  // The address names the mode on the screen, Play by naming none: a phone that
  // lets the page go loads it again by its address, and a real table must not
  // come back as another game.
  function nameMode() {
    const address = new URL(location.href);
    if ((address.searchParams.get('mode') ?? 'play') === mode) return;
    if (mode === 'play') address.searchParams.delete('mode'); else address.searchParams.set('mode', mode);
    history.replaceState(history.state, '', address);
  }
  $effect(nameMode);

  // Watch, Guided and Physical play ask the same network, and go first.
  $effect(() => {
    if (mode !== 'play') untrack(() => { matchReview?.stop(); matchInsight?.stop(); });
  });

</script>

<svelte:window onkeydown={onKey} />

<!-- A browser may translate the guide alone (AppSettings): it puts nodes of
     its own in the words' place, which then never change, and a button that
     calls chii went on reading Pass. The page then has the reader's language. -->
<main translate="no" lang="en" class:chip={resultChip}>
  <AppSettings bind:mode bind:settingsOpen bind:hints bind:confirmDiscards bind:shortcuts bind:reviewHideMove bind:reviewHideTiles
    {tileFace} {pendingTileFace} {faceWarning} onfacechange={changeTileFace}
    network={network.version} runtime={trainedRuntime} onnetworkchange={changeNetwork}
    {difficulty} opponents={returnTable ?? opponents} {ready} {saveConflict} {trainedAvailable} {offline} standIn={Boolean(returnTable)}
    {changeOpponents} {startFresh} {configureTable} downloadAi={downloadAiForPlayer} {loggedHands} onsavegame={() => saveGame('export')} exportFailure={failures.export}
    {updating} onupdate={takeNewVersion} mayLeave={() => watchScreen?.mayEnd() ?? true}
    onconfirmationchange={() => selected = null} onshortcutschange={() => picked = null} />
  <!-- On a phone the Tile face select is in the settings' dialog, and while
       that is open this alert would lie behind it, unheard and dimmed: the
       dialog says it under the select instead (AppSettings), and the page
       shows it once the dialog is closed, as an alert only if the dialog has
       not said it already (faceWarningSaid). -->
  {#if faceWarning && !settingsOpen}<p class="notice" data-face-error role={faceWarningSaid ? null : 'alert'}>{faceWarning}</p>{/if}
  <!-- A screen reader hears a status line only once it knows it, so this one
       waits in the page, empty and out of sight, before its words arrive. -->
  <p class={notice ? 'notice' : 'visually-hidden'} data-notice role="status">{notice}</p>

  <OpponentDialog bind:customDialog bind:draftOpponents opponents={returnTable ?? opponents} {trainedAvailable}
    {ready} {saveConflict} {startCustomTable} />

  <!-- Another mode goes on without Play's match, and is not told to reload,
       which would end a watched game: Play says it once it is opened. -->
  {#if saveConflict && mode === 'play'}
    <section class="save-conflict" role="alert">
      <p>{saveConflict}</p>
      <button class="app-control" bind:this={reloadButton} onclick={() => location.reload()}>Reload latest match</button>
    </section>
  {/if}

  {#if failure && (mode === 'play' || !ready)}
    <section class="failure" aria-label="game recovery">
      <p role="alert">{failure}</p>
      {#if !ready}<button class="app-control" onclick={() => location.reload()}>Reload to retry</button>{/if}
      {#if recovery && pendingOpponent}<p class="recovery-note">Waiting for the {pendingOpponent.position.toLowerCase()} opponent.</p>{/if}
      {#if recovery}
        <div class="recovery-actions">
          {#if offline.runsTrained !== false}<button class="app-control" onclick={retryAi} disabled={busy}>Retry trained opponent</button>{/if}
          {#if pendingOpponent}
            <button class="app-control" onclick={continueThisOpponent} disabled={busy}>Use Club for {pendingOpponent.position.toLowerCase()} opponent only</button>
          {/if}
          <button class="app-control" onclick={continueClub} disabled={busy}>{difficulty === 'custom' ? 'Use Club for all Trained opponents' : 'Continue with Club opponents'}</button>
          <button class="app-control" onclick={dealOn} disabled={!ready || Boolean(saveConflict)}>New game</button>
        </div>
      {:else if ready && !session && !saveConflict}
        <!-- A match that could not be restored: on a phone the page's own New
             game is inside the settings. -->
        <div class="recovery-actions"><button class="app-control" onclick={dealOn}>New game</button></div>
      {/if}
    </section>
  {/if}
  <!-- Waits in the page, empty and out of sight, for its words, as the
       notice does. -->
  <p class={storageWarning ? 'notice' : 'visually-hidden'} data-storage-warning role="status">{storageWarning}</p>

  {#if !ready && !failure}
    <!-- Only the words are read out, not the count at every picture. -->
    <p class="loading"><span role="status">{startupNote.words}</span>{#if startupNote.figure}{' '}<span data-figure>{startupNote.figure}</span>{/if}</p>
  {:else if ready && mode === 'watch'}
    <AgentWatch bind:this={watchScreen} {trainedAvailable} {hints} {offline} {workerNote} held={workerHolds} onchip={shown => { resultChip = shown; }} />
  {:else if ready && mode === 'guided'}
    <GuidedPlay {trainedAvailable} {storage} {hints} {offline} {workerNote} held={workerHolds} onwarning={message => { modeWarning = { mode, message }; }} />
  {:else if ready && mode === 'physical'}
    <PhysicalPlay {trainedAvailable} {storage} {offline} {workerNote} held={workerHolds} onwarning={message => { modeWarning = { mode, message }; }} />
  {:else if mode === 'play' && view}
    {#if reviewingGame && matchReview}
      <GameReview review={matchReview} insight={matchInsight} trend={reviewTrend} {hints} {trainedAvailable} {offline} {workerNote} held={workerHolds} onclose={closeGameReview} {shortcuts} {touch}
        bind:filter={reviewFilter} bind:place={reviewPlace} bind:revealed={reviewRevealed} bind:hideMove={reviewHideMove}
        bind:hideTiles={reviewHideTiles} />
    {/if}
    <!-- Hidden rather than closed while the review is open, so the result
         and the standings come back as they were left. -->
    <div class="match-view" class:away={reviewingGame && matchReview}>
      <MatchTable {view} {hints} {thinking} {pendingOpponent} hands={openHands(view, tenpaiHands)} {deal} />

      <div class="play-area" class:ended={view.phase === 'over' || Boolean(standings)}>
        <PlayerHand {view} engine={session?.engine} closed={session?.closed ?? false}
          {hints} {touch} keys={shortcuts && !touch} {busy} blocked={Boolean(failure || saveConflict)} {discardChoices} {confirmDiscards} {picked} {selected}
          {canDiscard} {selectTile} {syncHandFocus} bind:handElement controls={choicesInSeat ? controls : null} {tenpaiHands} />

        {#if !choicesInSeat}{@render controls()}{/if}
      </div>

      <!-- The player's choices, or the hand's result and the standings once
           it is over: after the player's seat, or in it, under the hand,
           while a hand is played on a phone held sideways (choicesInSeat). -->
      {#snippet controls()}
        <section class="controls" aria-label="your choices" bind:this={callElement}>
          <!-- Once another window has taken the match on, no button of the
               standings or of the result can do anything here but put the
               result aside: they cannot be pressed, and each set's own line
               says to reload, as the turn's prompt does while a hand is
               played. -->
          {#if standings}
            <Standings {standings} onagain={dealOn} onsave={() => saveGame('standings')} onreview={() => reviewGame('standings')}
              failure={conflictLine || failures.standings} blocked={Boolean(saveConflict)} bind:heading={standingsHeading} />
          {/if}
          {#if view.phase === 'over' && view.outcome}
            <ScoreScreen outcome={view.outcome} seats={view.seats} {tenpaiHands} {winPayers} lastHand={endsGame(view)} dora={shownDora} {hints} {busy}
              bets={view.riichi_sticks ?? 0} onnext={nextHand} blocked={Boolean(saveConflict)}
              onreview={showReview} reviewed={notes !== null} failure={conflictLine || failures.result} onlog={saveLog} ongame={() => saveGame('result')}
              ongamereview={() => reviewGame('result')} gameReviewOpen={reviewingGame} {standingsFailures} finalHand={Boolean(standings)}
              onstandings={() => land(standingsHeading, true, 'start')}
              onaside={saveConflict ? () => land(reloadButton, true, 'center') : null}
              onchip={shown => { resultChip = shown; }} />
            {#if notes !== null}<Review {notes} {hints} engine={session?.engine} {trainedAvailable} {offline} {workerNote} held={workerHolds} bind:adviser={reviewAdviser} bind:heading={reviewHeading}
              onask={() => notesAsking.begin()} hideAnswers={reviewHideMove} />{/if}
          {:else}
            <TurnChoices {view} {shownDora} {busy} {thinking} {failure} saveConflict={conflictLine}
              loadNote={waitingNote(loadNote || workerNote, offline, { held: workerHolds })} onclub={offerMeanwhile ? playClubMeanwhile : null}
              {pendingOpponent} {myTurn} {confirmDiscards} {shortcuts} {touch}
              {selectedTile} {callChoices} {choose} overtaken={beaten} events={log} discard={tile => confirmation(() => discard(tile))}
              oncancel={() => confirmation(() => { selected = null; })} />
          {/if}
        </section>
      {/snippet}

      <details class="history">
        <summary>Hand history · {log.length} event{log.length === 1 ? '' : 's'}</summary>
        <!-- A list that scrolls, which a keyboard scrolls only with focus in
             it: Safari gives such a box none by itself. -->
        <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
        <section class="log" aria-label="what happened, oldest first" tabindex="0">
          {#each log as line, index (index)}<p>{line}</p>{/each}
        </section>
      </details>
    </div>

  {/if}
</main>
{#if room}<div style:height={`${room}px`}></div>{/if}

<style>
  .match-view { display: contents; }
  .match-view.away { display: none; }
  .save-conflict { padding: 12px; border: 1px solid var(--gold); border-radius: 8px; background: var(--felt-deep); }
  .save-conflict p { margin: 0 0 8px; }
  .save-conflict button { min-height: 44px; padding: 8px 14px; }
  main { width: 100%; max-width: 1100px; box-sizing: border-box; margin: 0 auto; grid-template-columns: minmax(0, 1fr); padding: max(10px, env(safe-area-inset-top)) max(10px, env(safe-area-inset-right)) max(24px, env(safe-area-inset-bottom)) max(10px, env(safe-area-inset-left)); display: grid; gap: 10px; }
  .history { font-size: .85rem; min-width: 0; }
  summary { cursor: pointer; min-height: 36px; padding: 6px 0; }
  .play-area { display: grid; gap: 10px; min-width: 0; }
  .controls { display: grid; gap: 8px; min-width: 0; }
  /* What went wrong, and the ways on, on a pale panel in the light theme and
     a dark one in the dark: its words in a red that reads on either (5.2 and
     4.8 to 1), and its buttons filled, as the page's other buttons that act
     are. As plain controls they were the panel's red on a grey wash of it,
     2.3 to 1, and 1.3 under the pointer. */
  .failure { background: var(--accent-soft); color: var(--accent-text); padding: 12px; border-radius: 8px; }
  .failure p { margin: 0; }
  .failure :global(button.app-control) { background: var(--button-accent); color: var(--button-text); border-color: var(--button-accent); }
  .failure :global(button.app-control:hover:not(:disabled)) { background: var(--button-accent-hover); }
  .recovery-actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
  .notice { margin: 0; font-size: .8rem; }
  .log { font-size: .82rem; display: grid; gap: 4px; max-height: 40vh; overflow-y: auto; padding: 8px 12px; background: #0003; border-radius: 8px; }
  .log p { margin: 0; }
  /* A finger needs more of a line to press than a pointer. */
  @media (pointer: coarse) {
    summary { min-height: 44px; padding: 10px 0; }
  }
  /* On a phone the play area scrolls with the page. It used to stay at the
     top of the screen as the page moved, six pixels down, where the game's
     bar, which stays there too (AppSettings), covered the head of the
     player's seat; and a play area taller than the screen, as with a call
     late in a hand, held its own foot, the call's buttons, under the
     screen's. */
  @media (max-width: 760.98px) {
    main { gap: 6px; }
    .play-area:not(.ended) { background: var(--felt-deep); padding: 6px 0 max(6px, env(safe-area-inset-bottom)); border-radius: 10px; box-shadow: 0 -6px 16px #0003; }
    .controls { padding: 0 8px; }
    /* The result's chip lies over the foot of the screen (ScoreScreen), so
       while it shows the page ends that much lower, and its last line, the
       hand's history, can be scrolled clear of it. The page is told that
       the chip shows (resultChip), so that the room is kept in a browser
       without :has too, by which a style could look for the chip itself. */
    main.chip { padding-bottom: calc(max(10px, env(safe-area-inset-bottom)) + 56px); }
  }
  @media (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    main { max-width: none; grid-template-columns: minmax(270px, .85fr) minmax(340px, 1.15fr); align-items: start; }
    .notice, .failure, .save-conflict, .loading, .history, main > :global(.game-review) { grid-column: 1 / -1; }
    .play-area { grid-column: 2; grid-row: auto; }
    .controls { font-size: .8rem; }
  }
  /* Held sideways, a phone's screen leaves the play area less room than it
     takes under the game's bar, which stays at the top (AppSettings): the
     hand's two rows alone are 162 pixels of the 264 to 374 left. It used to
     stick to the top of the screen, where it hid its own foot and the bar hid
     the hand; a finished hand's lay over the hand's history, and kept the
     result's sheet under the bar. So it scrolls with the page. While a hand
     is played its choices are drawn right under the hand, in the seat
     (choicesInSeat), and a call brings the hand and its buttons into view
     together (above). */
  @media (max-height: 500.98px) and (orientation: landscape) {
    .play-area:not(.ended) .controls { padding: 0; }
  }

  @media (min-width: 761px) and (min-height: 501px) {
    main { max-width: 1280px; padding-inline: 18px; gap: 14px; }
  }
  /* A window under 700 pixels high, as a 1280 by 720 laptop's browser is,
     keeps the table and the player's hand on one screen only with less
     between the page's rows (MatchTable has the table's own part). */
  @media (min-width: 761px) and (min-height: 501px) and (max-height: 699.98px) {
    main { gap: 8px; }
  }

  @media (max-width: 760.98px), (min-width: 640px) and (max-height: 500.98px) and (orientation: landscape) {
    main { padding-top: max(5px, env(safe-area-inset-top)); gap: 5px; }
    .notice {
      padding: 8px 12px;
      border: 1px solid rgba(255,255,255,.10);
      border-radius: 10px;
      background: #0002;
      font-size: .78rem;
    }
  }
</style>
