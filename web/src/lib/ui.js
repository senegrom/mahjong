import { SEAT_NAMES, TILE_TYPES, runTiles, sequenceWords, tileWords } from './tiles.js';
import { playedNetwork } from './trained-network.js';
import { CANNOT_RUN, RUNS_TRAINED } from './trained-support.js';

/** What the page says while it starts, which waits for two things at once:
 * the engine and the selected face's tile graphics. `tiles` is how many of
 * the graphics are in, `{ done, total }`, or null before the first; `drawn`
 * says they all are, and `engine` that the engine is. On a slow link the
 * graphics are often in first, and the line went on reading "37/37" for
 * seconds while the engine was what was still loading: then it says so. The
 * count is a part of its own, `figure`, which the page shows beside the
 * words, as a waiting note's (partedNote). */
export function startupWords(tiles, drawn, engine) {
  if (drawn && !engine) return { words: 'Loading the game engine…', figure: '' };
  return tiles ? { words: 'Loading selected tile graphics…', figure: `${tiles.done}/${tiles.total}` }
    : { words: 'Loading the game and selected tile graphics…', figure: '' };
}

// What a page that is loaded again ends, in the words Update and another
// network both use: the game on the screen, and what was left unsaved for
// another mode, by its store's name for it (leftUnsaved).
const GAME_ENDS = 'This browser cannot save your game: it ends.';
const REVIEW_AFRESH = "Trained AI's review of your match starts afresh.";
const TYPED_IN = { 'physical table': 'physical', 'guided game': 'guided' };
const leftEnds = (left, mode) => left.filter(what => TYPED_IN[what] !== mode).map(what => ` Your ${what} could not be saved: it ends.`).join('');

/** What the page asks before it loads itself again to play another network:
 * what goes with it, as Update says it (updateQuestion). `online` is whether
 * a network that was never saved here can be fetched. */
export function networkQuestion(version, mode, { unsaved = false, left = [], reviewed = false, online = true } = {}) {
  const lost = unsaved ? '' : { watch: ', and the watched game ends', physical: ', and undo history starts afresh' }[mode] ?? '';
  return `Switch to Trained ${version}? The page reloads to load it${lost}.${unsaved ? ` ${GAME_ENDS}` : reviewed ? ` ${REVIEW_AFRESH}` : ''}${leftEnds(left, mode)}${
    online ? '' : ' Offline, it plays only if it was saved on this device.'}`;
}

/** What the page asks before it loads a new version (App): what of the mode
 * on the screen is kept and what is not, and Trained AI's review of the
 * match, which is the page's alone, where there is one (`reviewed`). A
 * browser that saves no match (`unsaved`) keeps nothing in any mode, and one
 * that could not save a table left for another mode loses that (`left`). The
 * bytes under way (`downloading`) of a `network` published whole are the
 * page's alone too, where a packed one's are kept as they come, and a new
 * version may play a network it could not save yet, which an offline player
 * who has Trained now would miss (`offline`). */
export function updateQuestion(mode, { unsaved = false, left = [], reviewed = false, downloading = false, offline = false, network = playedNetwork() } = {}) {
  const what = {
    play: 'Your match is kept.',
    watch: 'The watched game ends.',
    physical: 'The table is kept, and its undo history starts afresh.',
    guided: 'The guided game is kept.',
  }[mode];
  return `Load the new version now? ${unsaved ? GAME_ENDS
    : `${what}${reviewed ? ` ${REVIEW_AFRESH}` : ''}`}${leftEnds(left, mode)}${downloading && !network.packing ? " Trained AI's download starts afresh." : ''}${
    offline ? ' Offline, Trained AI plays only if the new version has saved it.' : ''}`;
}

/** A network's download in whole megabytes: what is fetched and kept
 * (storedBytes), or the network's own size where its listing gives no other. */
const megabytes = network => Math.round((network.storedBytes ?? network.bytes) / 1e6);

/** What the table says while a Trained opponent waits for the network. The
 * opponent's worker reports its own loading; before that worker starts, the
 * page is saving the network for offline play (on a first visit, the whole
 * 59 MB), and that download is the wait. It is read from where the network
 * itself stands, `offline.network` (offline.js), never from the whole save's
 * phase: the opponent plays as soon as the network is in hand, while the
 * phase stays 'ai' until the runtime is saved too, and a first visit's
 * install, which saves the game beside the network, delays it no more.
 * While the network downloads, `offline.progress` is the percent of it
 * received. The note says how much the download is, the size of the
 * `network` the page plays, once, so that a player on a slow or metered link
 * knows what the wait is ("downloading the trained network (59 MB) 37%").
 *
 * `held` says the opponents' worker holds the network already (policy.js
 * networkInWorker): then nothing waits for the page's download, which a new
 * game may start again where the network is not stored, and only the
 * worker's own note is said. */
export function waitingNote(note, offline, { held = false, network = playedNetwork() } = {}) {
  if (note) return note;
  if (held) return '';
  if (offline?.network === 'downloading') return `downloading the trained network (${megabytes(network)} MB) ${offline.progress ?? 0}%`;
  if (offline?.network === 'waiting') return 'waiting for another window to download the trained network';
  return '';
}

/** Whether a note of the opponent's worker says it is fetching the network
 * itself, or waits its turn behind another window's download of it
 * ("downloading the network 12%", "waiting for another window to download
 * the network"), rather than loading it from this device or thinking. */
export function noteIsDownload(note) {
  return /^(downloading|waiting for another window)\b/.test(note ?? '');
}

/** Whether what a Trained opponent waits for is a download, the wait
 * waitingNote names, rather than the network starting from this device's
 * copy or thinking: the worker's own note where it has one (noteIsDownload),
 * and with none, where the network itself stands, `offline.network`
 * 'downloading' or 'waiting'. Never by the whole save's phase, which stays
 * 'ai' while the runtime is saved and the opponents already play, nor by a
 * first visit's install, which the network does not wait for. Only then does
 * play offer Club meanwhile: a start or a thought takes seconds, a download
 * minutes. Never where the opponents' worker holds the network (`held`), as
 * waitingNote has it. */
export function waitIsDownload(note, offline, { held = false } = {}) {
  if (note) return noteIsDownload(note);
  if (held) return false;
  return offline?.network === 'downloading' || offline?.network === 'waiting';
}

/** How long, in milliseconds, a wait that is a download (waitIsDownload)
 * goes on before play offers Club meanwhile. On a fast line the download is
 * over in one to three seconds, and a button offered at once would show for
 * a second and go, a control nobody has time to use. A download over within
 * this long never shows the button; one a little longer still shows it for
 * the moment it outlasts this. Only the button waits: the note and its
 * figure are said at once. Each new wait counts it anew. */
export const MEANWHILE_AFTER_MS = 2000;

/** A waiting note parted from the figure it ends with, how far a download
 * has got: "downloading the trained network (59 MB) 37%" is its words and
 * "37%". Play's prompt says the words in a live region, which a screen
 * reader then hears once, and shows the figure beside them, outside it: said
 * with them, every percent of a download would be read out, a hundred lines
 * in a row on a first visit. */
export function partedNote(note) {
  const [, words, figure = ''] = /^(.*?)(?:\s+(\d+%))?$/s.exec(note ?? '');
  return { words, figure };
}

export function heldSafeCount(view) {
  const me = view?.seats?.[0];
  if (!me || view.phase === 'over') return 0;
  // Count physical, discardable concealed tiles, not all globally safe types.
  return [...me.hand, ...(me.drawn ? [me.drawn] : [])].filter((tile) => view.safe.includes(tile)).length;
}

/** A choice as its button says it. `robbing` is true in a window to rob a
 * quad, where the win is on the tile added to it, not on a discard. */
export function callLabel(choice, robbing = false) {
  const tile = tileWords(choice.tile);
  switch (choice.kind) {
    case 'chii': return `Chii — ${sequenceWords(choice.tile)}`;
    case 'pon': return 'Pon — triplet';
    case 'kan': return 'Kan — quad';
    case 'ron': return robbing ? 'Ron — rob the quad' : 'Ron — win on discard';
    case 'tsumo': return 'Tsumo — self-draw win';
    case 'riichi': return `Riichi — discard the ${tile}`;
    case 'concealed-kan': return `Kan — concealed quad of ${tile}`;
    case 'extended-kan': return `Kan — extend the ${tile} triplet`;
    default: return 'Pass';
  }
}

/** The kind of quad a call window offers to be robbed, `'extended-kan'` or
 * `'concealed-kan'`, or `null` at an ordinary discard. The engine puts a
 * declared quad's tile on the table as it puts a discard, so the window is
 * told apart by the quad itself: all four copies are in it, so no other
 * seat's tile can be one of them (EMA section 3.3.13). */
export function quadOnOffer(view) {
  if (view?.phase !== 'call' || !view.pending_discard) return null;
  const from = view.seats?.find(seat => seat.seat === view.pending_from);
  return from?.melds?.find(meld => ['extended-kan', 'concealed-kan'].includes(meld.kind)
    && meld.tiles.includes(view.pending_discard))?.kind ?? null;
}

/** Points as every screen writes them: "30,000", and a debt with the true
 * minus sign (U+2212), "−8,800". Grouped as English groups them, whatever the
 * browser's own language: the page is in English, and a German browser wrote
 * "30.000" for the player beside "30.0k" for an opponent. A field left empty
 * has none. */
export function points(value) {
  return value == null ? '' : `${value < 0 ? '−' : ''}${Math.abs(value).toLocaleString('en')}`;
}

/** What a win is worth, as a table announces it, written from the engine's
 * numbers rather than read out of its sentence: a win by discard as its
 * total, a dealer's self-draw as what each of the others pays ("4,000 all"),
 * and anyone else's as each non-dealer's share and then the dealer's
 * ("2,000 / 4,000"). A self-draw's first payment alone is only a part of the
 * hand. Counters are in every figure; riichi bets are not. `paid` is who paid
 * it (the engine's win_payers): one player who is liable for a self-draw pays
 * it whole, so it is its total then. */
export function winValue(win, paid = null) {
  const { total, from_dealer: dealer, from_each_other: each } = win.payments;
  if (win.by !== 'self-draw' || paid?.liable) return points(total);
  return dealer ? `${points(each)} / ${points(dealer)}` : `${points(each)} all`;
}

/** Who paid a win and how much, as the result says it under the yaku: "2,000
 * from each", "4,000 from the dealer and 2,000 from the others", "8,000 from
 * West". A player who paid because they had fed the winner's Big Three
 * Dragons or Big Four Winds is said to be liable (EMA section 3.3.7). `paid`
 * is the engine's win_payers for the win, and `nameOf` names a seat. */
export function paymentWords(win, paid, nameOf) {
  if (win.by === 'self-draw' && !paid.liable) {
    const { from_dealer: dealer, from_each_other: each } = win.payments;
    return dealer ? `${points(dealer)} from the dealer and ${points(each)} from the others` : `${points(each)} from each`;
  }
  // The discarder first, then whoever shares the payment with them.
  const payers = [...paid.payers].sort((a, b) => Number(a.seat === paid.liable) - Number(b.seat === paid.liable));
  return payers.map(({ seat, points: share }) => `${points(share)} from ${nameOf(seat)}${seat === paid.liable ? ' (liable)' : ''}`).join(' and ');
}

/** Whether the hand whose result `view` shows is the game's last: South 4,
 * unless the dealer deals again, by a win or by waiting at a draw. */
export function endsGame(view) {
  if (view?.phase !== 'over' || !view.outcome || view.round !== 'south' || view.kyoku !== 4) return false;
  const { kind, wins, tenpai } = view.outcome;
  return !(kind === 'draw' ? tenpai.includes('east') : wins.some(win => win.seat === 'east'));
}

/** A change of points as a score sheet writes it: "+8,000", "−2,000" with the
 * true minus sign (U+2212), as the app writes "−1.25" and "−0.5", and "0" for
 * none. Play's result and standings, a guided hand's settlement and the
 * review's list of hands all write a change this one way. */
export function signed(value) {
  if (value === 0) return '0';
  return `${value > 0 ? '+' : ''}${points(value)}`;
}

/** A weight or a chance from 0 to 1 as a percentage to one decimal place.
 * Anything above nothing but under 0.1% is written "<0.1%", so that it does
 * not read as 0.0%. */
export function percent(weight) {
  return weight > 0 && weight < .001 ? '<0.1%' : `${(weight * 100).toFixed(1)}%`;
}

/** How far a hand is from waiting, by its shanten, in the words every review
 * gives it: "complete", "waiting", "2 from waiting". */
export function fromWaiting(shanten) {
  if (shanten < 0) return 'complete';
  return shanten === 0 ? 'waiting' : `${shanten} from waiting`;
}

/** How far a hand is from a wait, by its shanten, in the words the line under
 * a hand gives it in Play and in Watch: "Complete tile shape", "Ready hand",
 * "1 tile from a wait", "2 tiles from a wait". Each caller puts its own words
 * before them for a discard it looks past: Play the tile the player picked
 * ("After discarding 7 characters: "), Watch the agent's recommendation
 * ("After the recommended discard: "). Play says a ready hand by its waits
 * once a discard is picked; until then its hand of fourteen is a "Ready
 * hand", with the way to see the waits where a press would not throw a tile
 * (PlayerHand). */
export function shapeWords(shanten) {
  if (shanten < 0) return 'Complete tile shape';
  if (shanten === 0) return 'Ready hand';
  return `${shanten} tile${shanten === 1 ? '' : 's'} from a wait`;
}

export function callTiles(choice, pending) {
  if (choice.kind === 'chii' && /^[1-7][mps]$/.test(choice.tile ?? '')) return runTiles(choice.tile);
  if (choice.kind === 'pon' && pending) return [pending, pending, pending];
  if (choice.kind === 'kan' && pending) return Array(4).fill(pending);
  if (choice.kind === 'concealed-kan' || choice.kind === 'extended-kan') return Array(4).fill(choice.tile);
  return choice.tile ? [choice.tile] : choice.kind === 'ron' && pending ? [pending] : [];
}

/** Whether a button's click came from the keyboard, Enter or Space on the
 * focused button, rather than from a mouse, a finger or a pen. A click's
 * detail is its click count (UI Events): a press of a mouse button, a tap or
 * a pen's touch counts at least one, in every browser, while the click a
 * browser makes for a key counts none, as does a script's click(). A screen
 * reader's press counts none in Chromium and may count one elsewhere. Either
 * answer is safe for what it decides, whether what is on the screen moves to
 * show where focus went: focus moves either way, and a screen reader follows
 * it. */
export function pressedByKeyboard(event) {
  return event?.detail === 0;
}

/** Whether a click is the second or a later one of a multiple click, such as
 * a double click's second press: a click's detail counts them (UI Events).
 * Play draws each decision where the last one was, a tile or a button in the
 * same place, and against opponents that answer at once the next is there
 * before a double click's second press lands, which would answer it too: two
 * tiles thrown by one double click. So a control whose first press has
 * already acted lets the rest of a multiple click go, as the review's buttons
 * that take each other's place do. Safari on an iPhone counts every tap as
 * one, so a press close upon another is its second whatever its count
 * (followsPress). A click made for a key counts none, and is never let go
 * here (heldPress). */
export function repeatedClick(event) {
  return (event?.detail ?? 0) > 1 || seconds.has(event);
}

/** Whether a press comes upon `last`, the press before it, as the second of a
 * double tap does: within a third of a second and a finger's width. */
export function followsPress(last, event) {
  return Boolean(last) && event.detail > 0 && event.timeStamp - last.timeStamp <= 350
    && Math.hypot(event.clientX - last.clientX, event.clientY - last.clientY) <= 24;
}
const seconds = new WeakSet();
let lastPress = null;
globalThis.window?.addEventListener?.('click', event => {
  if (!event.detail) return;
  if (followsPress(lastPress, event)) seconds.add(event);
  const { timeStamp, clientX, clientY } = event;
  lastPress = { timeStamp, clientX, clientY };
}, true);

/** Lets go of a number field as the wheel turns over it (an action for what
 * holds the fields): Chrome and Edge would change the number just typed and
 * leave the page where it is. The listener is passive, so the page moves from
 * the first notch on. */
export function wheelMovesPage(node) {
  const turned = ({ target }) => { if (target === document.activeElement && target.type === 'number') target.blur(); };
  node.addEventListener('wheel', turned, { passive: true });
  return { destroy: () => node.removeEventListener('wheel', turned) };
}

/** `act` for a mouse alone. Under a finger the browser makes up a mouse's
 * coming and going around a tap, and what opened and closed at them moved the
 * next name from under it: there only the press itself counts. */
export const byMouse = act => event => { if (!matchMedia('(pointer: coarse)').matches) act(event); };

/** `act` for each press but the second of a double click or tap
 * (repeatedClick): for a button that stands where the button pressed first
 * may have stood, as the result's stand under its chip. */
export const onePress = act => event => { if (!repeatedClick(event)) act(event); };

/** Hands focus on to a heading that says where the player now is, and moves
 * the page to show it only when the caller asks: for a press by keyboard,
 * whose player follows focus and is shown a ring there, and for any press
 * where what it brought may lie off the screen. It moves by as little as will
 * show the heading, unless the caller asks for the heading at the top of the
 * screen (`block` 'start'), below the bar its scroll margin keeps clear, for
 * what the heading opens to be on the screen with it: the final standings on
 * a phone, as the result's sheet steps aside for them. */
export function land(heading, scroll, block = 'nearest') {
  heading?.focus({ preventScroll: true });
  if (scroll) heading?.scrollIntoView({ block });
}

/** Another window has played on, and what had focus here is disabled with the
 * rest, or gone: focus fell to the page, and the next Tab went on below the
 * alert that says so. The alert's Reload, which `button` gives once the page is
 * `drawn`, takes it and comes into view. */
export async function focusReload(drawn, button) {
  const held = document.activeElement;
  await drawn();
  if (held && held !== document.body && (!held.isConnected || held.matches(':disabled'))) land(button(), true, 'center');
}

/** What play says wherever a press can do nothing because another window has
 * saved a newer match (App's saveConflict): in the turn's prompt while a hand
 * is played, and beside the result's and the standings' buttons, which
 * cannot be pressed meanwhile. The page's own alert, with its Reload latest
 * match, is at the top of the page, above the screen from the result at
 * desktop width and under the result's sheet on a phone. While the other
 * window's move is still under way reloading is no help, and the same places
 * say so instead. */
export const RELOAD_TO_CONTINUE = 'Reload the latest match to continue here.';
export const HELD_ELSEWHERE = 'Another window is playing this match.';

/** Where a hand's result is a sheet over the table and the hand, as
 * ScoreScreen's styles have it: on a phone held upright, and on a small one
 * held sideways, up to 760 pixels wide. */
export const RESULT_SHEET = '(max-width: 760.98px)';

/** Where the game's review has room for its list of hands and decisions in a
 * column of its own beside the decision on show, rather than folded above it. */
export const REVIEW_WIDE = '(min-width: 1100px) and (min-height: 600px)';

/** What each word a review tags a move with says to a screen reader: the
 * word is for the eye, and too short to be heard alone. */
export const TAG_SAID = Object.freeze({ You: 'your move', Now: 'your pick', AI: "Trained AI's choice" });

/** Why Club reviews a hand in Trained AI's place: the network cannot be
 * reached now, or this browser cannot run it at all, or, once the match has
 * no engine (another window took it over), there is no hand left to put to
 * Trained AI. */
export function reviewFallbackNote(engine, runs = RUNS_TRAINED) {
  if (!engine) return 'This hand can no longer be put to Trained AI, so Club reviews it.';
  return runs ? 'The trained network is not available right now, so Club reviews this hand. Trained AI takes over again once the network can be reached.'
    : `${CANNOT_RUN} Club reviews this hand.`;
}

/** The digit a keydown means, or null: the one it types, with Shift too, where
 * French, Belgian, Czech and Slovak keyboards have their digits; and else,
 * without Shift, the one whose place in the row above the letters it has,
 * where those keyboards type a sign. Never by a place on the number pad, whose
 * keys move the page while Num Lock is off. */
export function digitOf(event) {
  if (/^[0-9]$/.test(event.key ?? '')) return event.key;
  return event.shiftKey ? null : /^Digit([0-9])$/.exec(event.code ?? '')?.[1] ?? null;
}

/** The Latin letter a keydown means, in lower case, or null: the one it
 * types, and on a keyboard of another script, such as a Russian or a Greek
 * one, the one of its place. */
export function letterOf(event) {
  const key = event.key ?? '';
  if (/^[a-z]$/i.test(key)) return key.toLowerCase();
  return /^\p{L}$/u.test(key) && !/^\p{Script=Latin}$/u.test(key) ? /^Key([A-Z])$/.exec(event.code ?? '')?.[1].toLowerCase() ?? null : null;
}

export function acceptsHandKey(event, hand) {
  if (!hand || event.defaultPrevented || event.isComposing || event.altKey || event.ctrlKey || event.metaKey
    || (event.shiftKey && !digitOf(event))) return false;
  const target = event.target;
  if (!target || !hand.contains(target)) return false;
  if (target.closest('input, select, textarea, a, [contenteditable]:not([contenteditable="false"])')) return false;
  const button = target.closest('button');
  return !button || button.classList.contains('tile');
}

/** Whether play's keys in the hand act on this key, each once however long
 * it is held: Enter and Space throw the marked tile, a digit the tile of its
 * place, r goes to the riichi choices and t wins by self-draw. A repeat of
 * one of these is cancelled, so that a held key throws no second tile. A
 * repeat of any other key is left to the browser, to scroll the page or to
 * move focus with. The arrows move the marker at every repeat, and Escape
 * clears it; both are handled before this is asked. */
export function handKeyActs(event) {
  return event.key === 'Enter' || event.key === ' ' || digitOf(event) !== null || ['r', 't'].includes(letterOf(event));
}

/** Whether a keydown is Enter held down on something Enter presses: a
 * button, a summary, a link or anything with role="button". App asks this of
 * every key in play and in Watch. Enter presses as it goes down and again at every
 * repeat, and what takes a pressed control's place, or wherever focus lands
 * as it goes, is pressed in turn: a tile or a call of the next decision drawn
 * where the last one was, or New game, whose confirmation then holds the page.
 * So a held key presses nothing twice; App cancels these repeats. Text fields
 * and selects are left alone, which Enter does not press. Space presses a
 * button as it is let go, once however long it is held, so only Enter needs
 * this. */
export function heldPress(event) {
  if (!event?.repeat || event.key !== 'Enter') return false;
  const target = event.target;
  if (!target?.closest || target.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"])')) return false;
  return Boolean(target.closest('button, summary, a[href], [role="button"]'));
}

/** What a key does in the game's review, by name, or null: 'previous' and
 * 'next' for ← and →, 'previous-hand' and 'next-hand' with Shift, 'reveal'
 * for s and 'back' for Esc; and, while the player's `hand` is live for them
 * to pick a move from, 'pick-1' to 'pick-9' for its first nine tiles and
 * 'pick-drawn' for the tile just drawn (0), as in play. Keys are left to
 * whatever else has them as play leaves them: while a dialog is open over the
 * page (`dialogOpen`), with Ctrl, Alt or Meta held, while text is composed,
 * once something has handled them, and in a field. In the live hand ← and →
 * move along it, as in play, rather than step: 'previous-tile' and
 * 'next-tile'. */
export function reviewKey(event, { hand = null, dialogOpen = false } = {}) {
  if (dialogOpen || event.defaultPrevented || event.isComposing || event.ctrlKey || event.altKey || event.metaKey) return null;
  const target = event.target;
  if (target?.closest?.('input, select, textarea, [contenteditable]:not([contenteditable="false"])')) return null;
  // Chrome sends a keydown with no key when a field is filled in for the player.
  const key = event.key ?? '', inHand = Boolean(hand && target && hand.contains(target));
  if (key === 'ArrowLeft' || key === 'ArrowRight') {
    const step = key === 'ArrowLeft' ? 'previous' : 'next';
    if (event.shiftKey) return `${step}-hand`;
    return inHand ? `${step}-tile` : step;
  }
  if (key === 'Escape') return 'back';
  if (letterOf(event) === 's') return 'reveal';
  const digit = hand ? digitOf(event) : null;
  if (digit === null) return null;
  return digit === '0' ? 'pick-drawn' : `pick-${digit}`;
}

/** Whether a keydown is Enter held down on a button of the review's step bar,
 * of Trained AI's reasoning, of the review's own controls or of its list,
 * which the browser would press again at every repeat. Enter presses a button as it
 * goes down, and all four hand focus on as a button goes: a reveal to Next,
 * so that held on Show answer or a tile of the live hand it would step past
 * the answer it had just shown; "What would change its mind?" to Cancel and
 * Cancel back to it, so that held on either it would start and stop the
 * search by turns; Stop to Continue and Continue back to Stop, so that it
 * would stop and start the review by turns; and a hand's Review to the hand's
 * name, so that it would go to that hand. So, as play's held keys throw no
 * tile, a held Enter presses them once. Space presses a button as it is let
 * go, once however long it is held, and the arrows step on as they repeat. */
export function heldEnter(event) {
  return Boolean(event.repeat && event.key === 'Enter' && event.target?.closest?.('[data-steps], [data-insight], [data-review-controls], [data-review-index]'));
}

/** A called set as the table lays it out: its tiles, and `turned`, the slot
 * of the tile turned sideways on the side of the player it came from, or -1
 * for a concealed quad, which turns none. The tile actually claimed is moved
 * into that slot; an added kan keeps its pon's and turns the tile beside it
 * too, `added`, where the fourth tile is laid (EMA 3.3.6). A set without its
 * claimed tile, as the guided table passes its sets, keeps its order and is
 * still turned on the side it came from. */
export function meldLayout(meld) {
  const tiles = [...meld.tiles];
  if (meld.kind === 'concealed-kan') return { tiles, turned: -1 };
  const turned = meld.from === 'left' ? 0 : meld.from === 'across' ? 1 : tiles.length - 1;
  const source = tiles.indexOf(meld.claimed_tile);
  if (source >= 0) {
    tiles.splice(source, 1);
    tiles.splice(turned, 0, meld.claimed_tile);
  }
  if (meld.kind === 'extended-kan') return { tiles, turned, added: turned === tiles.length - 1 ? turned - 1 : turned + 1 };
  return { tiles, turned };
}

// The game's view names an open kan 'claimed-kan'; the physical and guided
// tables name it 'kan'.
const MELD_WORDS = { chii: 'Chii', pon: 'Pon', kan: 'Open kan', 'claimed-kan': 'Open kan', 'extended-kan': 'Added kan', 'concealed-kan': 'Concealed kan' };

/** A called set in words, as a screen reader should say it: "Pon of 5 bamboo". */
export function meldWords(meld) {
  const lowest = [...(meld.tiles ?? [])].sort()[0];
  const tiles = meld.kind === 'chii' ? sequenceWords(lowest) : tileWords(lowest);
  return `${MELD_WORDS[meld.kind] ?? 'Called set'} of ${tiles}`;
}

/** The hands laid open at an exhaustive draw (MatchSession.tenpaiHands) as
 * the table draws hands: one for each seat in the order of view.seats, null
 * for a seat that shows none, and null in place of them all where nobody
 * does. */
export function openHands(view, tenpaiHands = []) {
  if (!tenpaiHands.length) return null;
  return view.seats.map(({ seat, player }) => {
    const open = tenpaiHands.find(entry => entry.seat === seat);
    return open ? { seat, player, hand: open.hand, drawn: null } : null;
  });
}

export function placeLabel(row) {
  const place = ['1st', '2nd', '3rd', '4th'][row.place - 1] ?? String(row.place);
  return row.tied ? `Joint ${place}` : place;
}

/** Move among legal tile buttons, not array slots that may be disabled.
 * The returned marker always names the element that actually owns focus.
 */
export function moveHandFocus(hand, direction) {
  if (!hand || ![-1, 1].includes(direction)) return null;
  const buttons = [...hand.querySelectorAll('button[data-hand-index]')].filter(button => !button.disabled);
  if (!buttons.length) return null;
  const document = hand.ownerDocument;
  const active = document.activeElement;
  if (!hand.contains(active)) return null;
  const current = active?.closest('[data-hand-index]');
  const position = buttons.indexOf(current);
  const next = position < 0 ? buttons.length - 1 : Math.max(0, Math.min(buttons.length - 1, position + direction));
  const target = buttons[next];
  target.focus({ preventScroll: true });
  const focused = buttons.find(button => button === document.activeElement);
  return focused ? Number(focused.dataset.handIndex) : null;
}

/** Brings the hand's tile that has focus into view, by as little as will: on
 * a page zoomed to 400 per cent the arrows else walk along a hand below the
 * screen, and Enter throws a tile the player cannot see. */
export function showMarked(hand) {
  const tile = hand?.ownerDocument.activeElement?.closest('[data-hand-index]');
  if (tile && hand.contains(tile)) tile.scrollIntoView({ block: 'nearest' });
}

/** Analyse each distinct legal discard once for a decision. The previews and
 * border hints share these exact, read-only engine results. In particular, do
 * not infer readiness from the 14-tile hand or require a riichi action: an open
 * hand can be tenpai too. Callers invalidate this map when choices change.
 *
 * A hand that only a fifth copy of a tile would complete has the shape of a
 * ready one, distance 0, and waits for nothing (EMA 3.3.8): it is one tile
 * from a wait, and its hint says so.
 */
export function analyzeDiscards(engine, choices = []) {
  const hints = new Map();
  if (!engine) return hints;
  for (const choice of choices) {
    if (choice.kind !== 'discard' || hints.has(choice.tile)) continue;
    const hint = engine.discard_hint(choice.tile);
    hints.set(choice.tile, hint.shanten === 0 && !hint.waits.length ? { ...hint, shanten: 1 } : hint);
  }
  return hints;
}

/** How far the player's hand is from a wait, as the line under it says: after
 * the discard it looks past (`hint`), on a turn by what its discards leave
 * (`hints`), and between turns by its waits: `view.shanten` is 0 for a hand
 * that waits for nothing too (analyzeDiscards). */
export function handDistance(view, hints, hint = null) {
  if (hint) return hint.shanten;
  if (view.shanten !== 0) return view.shanten;
  if (hints.size) return Math.min(...[...hints.values()].map(({ shanten }) => shanten));
  const { hand, drawn } = view.seats[0];
  // A turn without hints, as a review draws it, cannot tell: it goes by the shape.
  return !drawn && hand.length % 3 === 1 && !view.waits.length ? 1 : 0;
}

/** The discard the hand was won on, as `view` shows it once it is over: it
 * lies in the discarder's row marked as claimed, though no set holds it. Null
 * for any other end; a robbed quad's tile is in the quad. */
const wonOn = view => {
  const win = view?.outcome?.wins?.[0];
  const from = win?.by === 'discard' ? view.seats.find(seat => seat.seat === win.from) : null, last = from?.discards?.at(-1);
  return last?.claimed && last.tile === win.winning_tile ? last : null;
};

/** Copies of every tile kind nobody can currently see from the human seat.
 * This is the same public information used for wait width: own concealed
 * tiles, unclaimed discards, all called sets and the exposed dora indicators.
 * Once the hand is over it has what the end laid face up besides: the other
 * winners' hands, the tile one of them drew to win, the ura-dora indicators
 * and the other waiting hands at a draw (`tenpaiHands`, MatchSession).
 */
export function unseenTileCounts(view, tenpaiHands = []) {
  const left = new Map(TILE_TYPES.map(tile => [tile, 4])), won = wonOn(view);
  const see = tile => {
    if (!left.has(tile)) return;
    left.set(tile, Math.max(0, left.get(tile) - 1));
  };
  for (const [index, seat] of (view?.seats ?? []).entries()) {
    if (index === 0) {
      for (const tile of seat.hand ?? []) see(tile);
      if (seat.drawn) see(seat.drawn);
    }
    for (const discard of seat.discards ?? []) if (!discard.claimed || discard === won) see(discard.tile);
    for (const meld of seat.melds ?? []) for (const tile of meld.tiles ?? []) see(tile);
  }
  for (const tile of view?.dora_indicators ?? []) see(tile);
  const own = view?.seats?.[0]?.seat, wins = view?.outcome?.wins ?? [];
  for (const win of wins) {
    if (win.seat === own) continue;
    for (const tile of win.hand ?? []) see(tile);
    if (win.by === 'self-draw') see(win.winning_tile);
  }
  for (const tile of wins.find(win => win.ura_indicators?.length)?.ura_indicators ?? []) see(tile);
  for (const { seat, hand } of tenpaiHands) if (seat !== own) for (const tile of hand) see(tile);
  return left;
}

/** How many of each of the hand's waits nobody can see, in their order: the
 * engine's count while the hand is played, and the page's own once it is
 * over, since the engine's leaves out what the end laid face up. */
export function waitsLeft(view, counts) {
  return view?.phase === 'over' && counts.size ? view.waits.map(tile => counts.get(tile) ?? 0) : view?.waits_left ?? [];
}

/** Whether the player's hand is furiten, as the page marks it. The engine
 * works its flag out at a throw, so in the player's own turn it is still of
 * the hand before the tile drawn or called, and either ends a win let pass
 * (EMA 3.3.9). There the waits say it, and with a tile to throw after a call
 * there are none. In riichi it lasts. */
export function isFuriten(view) {
  const me = view.seats[0];
  if (me.riichi || !(me.drawn || (view.phase === 'act' && me.turn))) return view.furiten;
  return view.waits.some(wait => me.discards.some(({ tile }) => tile === wait));
}

/** What a player who does not see the table is told as a choice comes: what
 * the others threw, in the `lines` of the hand's history after their own last
 * move, "South: 9 bamboo.", and what they drew. A riichi and a call are said
 * at the seat (Seat), and the discard on offer by the call (TurnChoices). */
export function tableNews(lines, view) {
  const me = view.seats[0];
  let news = [];
  for (const line of lines) {
    const [, seat, tile] = /^(\w+) (?:discards|declares riichi on) the (.+)$/.exec(line) ?? [];
    if (line.startsWith(`${SEAT_NAMES[me.seat]} `)) news = [];
    else if (seat) news.push(`${seat}: ${tile}.`);
  }
  if (view.phase === 'call' && !quadOnOffer(view)) news.pop();
  if (view.phase === 'act' && me.drawn) news.push(`You drew the ${tileWords(me.drawn)}.`);
  return news.join(' ');
}

/** What the player is told where another player's call beat theirs to a
 * discard, such as "West's pon took the tile.", and otherwise ''. A pon and a
 * kan go before a chii, however quick it was (EMA 3.3.1). `before` is the
 * view the player called at, and `view` the one play came to. */
export function overtaken(before, view) {
  if (!before.pending_discard || view.phase === 'over' || view.seats[0].melds.length > before.seats[0].melds.length) return '';
  for (const [index, seat] of view.seats.entries()) {
    const set = index && seat.melds[before.seats[index].melds.length];
    if (set && set.claimed_tile === before.pending_discard) return `${SEAT_NAMES[seat.seat]}'s ${CALL_WORDS[set.kind].toLowerCase()} took the tile.`;
  }
  return '';
}

// What each kind of set is called when it is made. A quad is a Kan however
// it came about: claimed from a discard, drawn concealed, or extended from
// a triplet already on the table.
const CALL_WORDS = {
  chii: 'Chii',
  pon: 'Pon',
  'claimed-kan': 'Kan',
  'extended-kan': 'Kan',
  'concealed-kan': 'Kan',
};

/**
 * The sets a seat has just called, as the words said at the table: none when
 * nothing was, and two where Club calls twice before the player's next choice,
 * which the page sees as one change. `before` and `after` are that seat's meld
 * kinds, oldest first, either side of it.
 *
 * A call is an event rather than a state: it is said when it happens and
 * then goes quiet, because the meld itself goes on showing what was
 * called. Sets that were already there when the seat came into view — a
 * restored match, a different person in the chair — were not called in
 * front of anyone, so they say nothing: `before` is then null. A new deal
 * starts from none (Seat), so a call made in it before the player's first
 * turn is said. Extending a triplet into a quad changes a set in place
 * without adding one, and that is a call too.
 */
export function calledSets(before, after) {
  if (!Array.isArray(before) || !Array.isArray(after) || after.length < before.length) return [];
  return after.filter((kind, at) => kind !== before[at] && CALL_WORDS[kind]).map(kind => CALL_WORDS[kind]);
}

/**
 * What the words at a seat say to a screen reader, or `''` for none. Its
 * listener hears them without seeing which seat they appeared at, so the seat
 * is named: "South declared riichi", "West called pon", "West called chii and
 * pon", "West called pon twice". `words` is ['Riichi'] or what calledSets gave.
 */
export function seatAnnouncement(wind, words) {
  if (words[0] === 'Riichi') return `${wind} declared riichi`;
  const often = count => (count === 1 ? '' : count === 2 ? ' twice' : ` ${count} times`);
  const calls = [...new Set(words)].map(word => `${word.toLowerCase()}${often(words.filter(other => other === word).length)}`);
  return calls.length ? `${wind} called ${calls.join(' and ')}` : '';
}
