/** Presentation contracts. App owns mutation, persistence and engine lifetime. */
import type { Snippet } from 'svelte';
export type GameMode = 'play' | 'watch' | 'physical' | 'guided';
export type TileFace = 'classic' | 'matisse' | 'van-gogh';
export type Opponent = 'beginner' | 'club' | 'neural';
export type Difficulty = Opponent | 'custom';
export type SeatName = 'east' | 'south' | 'west' | 'north';
export type Tile = string;
export type LegalChoice =
  | { kind: 'discard' | 'chii' | 'concealed-kan' | 'extended-kan' | 'riichi'; tile: Tile }
  | { kind: 'pon' | 'kan' | 'ron' | 'tsumo' | 'pass'; tile?: Tile | null };
export interface MeldView {
  kind: string;
  tiles: Tile[];
  from: string;
  claimed_tile?: Tile | null;
}
export interface DiscardView { tile: Tile; claimed: boolean; riichi: boolean; drawn?: boolean }
export interface SeatView {
  seat: SeatName; player: number; score: number; turn: boolean; riichi: boolean;
  hand: Tile[]; drawn: Tile | null; discards: DiscardView[]; melds: MeldView[];
}
export interface GameView {
  phase: 'act' | 'call' | 'over';
  seats: SeatView[]; round: SeatName; kyoku: number; wall: number;
  dora_indicators: Tile[]; dora_types: Tile[]; dora: Tile[]; safe: Tile[];
  shanten: number; waits: Tile[]; waits_left: number[]; furiten: boolean;
  counters: number; riichi_sticks: number;
  pending_discard: Tile | null; pending_from: SeatName | null;
  outcome?: { wins?: { ura_indicators?: Tile[] }[] } | null;
}
export interface DiscardHint { shanten: number; waits: Tile[]; waits_left: number[] }
export interface DiscardAnalyser { discard_hint(tile: Tile): DiscardHint }
export interface PendingOpponent { player: number; position: string }
export interface OfflineState {
  supported?: boolean | null;
  /** False where this browser cannot run Trained AI (trained-support.js):
   * `warning` says so, and nothing of it is offered or fetched. */
  runsTrained?: boolean;
  coreReady: boolean; aiReady: boolean; hasModel: boolean;
  /** 'ai' while a trained save runs, from the moment a Trained player is
   * chosen until the network and its runtime are both saved, and 'incomplete'
   * once one has failed, with `warning` saying why. Otherwise what the start
   * found: 'checking', 'ready' or 'unavailable'. */
  phase: 'checking' | 'ready' | 'ai' | 'incomplete' | 'unavailable';
  /** While the phase is 'ai', the percent of the network received, held at
   * 99 until the runtime is saved too: read only then, and by the table's
   * note while `network` is 'downloading'. A save that ends whole with its
   * worker told sets 100. Any other end (one with no worker yet to save the
   * runtime, one that found everything saved already, one that failed or
   * that storage refused) leaves the last value, which means nothing once
   * the phase has moved on. */
  progress: number; warning?: string; coreWarning?: string;
  persistent?: boolean;
  /** A new version waits for the player to take it: said once the network
   * and runtime it plays are saved too, where the player has asked for them,
   * or could not be. */
  updateReady?: boolean;
  /** A first visit's service worker is still saving the game to activate.
   * A trained save runs beside it and does not wait for it. */
  installing?: boolean;
  /** Where the trained network itself stands, apart from the whole save
   * (`phase`), which also waits for the runtime:
   * - 'none': no network asked for, or the ask failed; or nothing can be
   *   saved here, and the page leaves it to the opponent's worker to fetch.
   * - 'refused': the page leaves it to that worker because storage had no
   *   room for it or refused it on an earlier visit, or because the bytes it
   *   refused on this one have gone with the worker that took them.
   * - 'waiting': asked for, and waiting its turn behind another window's or
   *   worker's download of it.
   * - 'downloading': its bytes are arriving, and `progress` is the percent
   *   of the network received.
   * - 'ready': the page has it verified, stored or, where storage refused
   *   it, held for the opponent's worker: a Trained opponent loads it
   *   without a long download. Never said while that worker would still
   *   have to fetch it.
   * Set by offline.js at every turn: the start's look at what is stored, each
   * save, its failure and retry. A pick of another network reloads the page,
   * which starts again from 'none'. */
  network?: 'none' | 'refused' | 'waiting' | 'downloading' | 'ready';
}
export interface OfflineStatusProps {
  offline: OfflineState; downloadAi: () => void; open?: boolean;
  /** The version of the trained network the page plays, such as '0.1.3000'. */
  network?: string;
  /** Where a review's batches run: 'webgpu' once they run on the graphics
   * card, 'wasm' otherwise (gpu-batches.js, policyRuntime). */
  runtime?: 'webgpu' | 'wasm' | null;
}
export interface SettingsProps extends OfflineStatusProps {
  mode?: GameMode; settingsOpen?: boolean;
  hints?: boolean; confirmDiscards?: boolean; shortcuts?: boolean;
  /** Whether reviews keep Trained AI's move back, and the other players'
   * tiles, until the player asks to see them at each decision. */
  reviewHideMove?: boolean; reviewHideTiles?: boolean;
  tileFace: TileFace; pendingTileFace?: TileFace | null;
  /** Why the tile face picked could not load, which the settings say under
   * its select while they are an open dialog, and App on the page otherwise. */
  faceWarning?: string;
  /** Asked to play another listed network by version: true once App takes
   * the pick (it reloads the page), false to keep the one playing. */
  onnetworkchange?: (version: string) => boolean;
  /** `difficulty` is the match's table by its name; `opponents` the table
   * the player chose, which is the match's but for a stand-in, whose match
   * plays Club in the chosen table's Trained seats. */
  difficulty: Difficulty; opponents: Opponent[];
  ready: boolean; saveConflict: string; trainedAvailable: boolean;
  /** Club plays this match in place of the Trained table the player chose
   * (Play Club meanwhile): the Opponents select says so. */
  standIn?: boolean;
  changeOpponents: (event: Event & { currentTarget: HTMLSelectElement }) => void;
  startFresh: () => boolean; configureTable: () => void;
  onfacechange: (face: TileFace) => void | Promise<void>;
  onconfirmationchange: () => void; onshortcutschange: () => void;
  /** Hands the game's log holds, the finished ones only, and what saves it,
   * which may answer false when it could not; why it could not, said beside
   * Export game's button. */
  loggedHands?: number; onsavegame?: () => boolean | void; exportFailure?: string;
  /** Update's press, which the bar offers while a new version waits
   * (OfflineState.updateReady): App asks first, and `updating` says that the
   * version is taking over, until the page loads again. */
  onupdate?: () => void; updating?: boolean;
  /** Asked before the player leaves the mode on the screen: false keeps it. */
  mayLeave?: () => boolean;
}
export interface OpponentDialogProps {
  customDialog?: HTMLDialogElement | null; draftOpponents: Opponent[];
  opponents: Opponent[]; trainedAvailable: boolean; ready: boolean;
  saveConflict: string; startCustomTable: () => void;
}
/** One seat's concealed tiles face up: at a past decision, as a review shows
 * them, or laid open at an exhaustive draw. */
export interface HiddenHand { seat: SeatName; player: number; hand: Tile[]; drawn: Tile | null }
export interface MatchTableProps {
  view: GameView; hints: boolean; thinking: boolean; pendingOpponent: PendingOpponent | null;
  /** The seats' tiles to draw face up, in the order of view.seats: every
   * seat's in a review, and in play those laid open at an exhaustive draw,
   * with null for a seat that shows none. Null keeps them all face down. */
  hands?: (HiddenHand | null)[] | null;
  /** What each seat was doing at a review's decision, in the same order, such as "To play". */
  notes?: string[] | null;
  /** A table drawn for a review names each opponent by where they sat, and on a
   * phone held upright stacks them, so their face-up hands have room. */
  review?: boolean;
  /** A review's `hands` of the three opponents turned face down in their racks,
   * until the player asks to see them. */
  concealed?: boolean;
  /** Names the hand being played, another word for each deal. */
  deal?: string;
}
export interface PlayerHandProps {
  view: GameView; engine?: DiscardAnalyser | null; closed: boolean;
  hints: boolean; busy: boolean; blocked: boolean; discardChoices: LegalChoice[];
  /** A press selects a tile for confirmation, rather than discarding it. */
  confirmDiscards: boolean;
  picked: number | null; selected: number | null;
  canDiscard: (tile: Tile) => boolean;
  /** A tile pressed, with the click that pressed it, by which a review tells
   * a keyboard's press from a pointer's. */
  selectTile: (tile: Tile, index: number, event?: MouseEvent) => void;
  syncHandFocus: (event: FocusEvent) => void; handElement?: HTMLDivElement | null;
  /** The player's choices, drawn under the hand, over the called sets and
   * discards, where play has room for nothing between the hand and them (App);
   * null, as in a review, for nothing there. */
  controls?: Snippet | null;
  /** What a screen reader calls the tiles; a review names them for the seat. */
  handLabel?: string;
  /** The tiles as a list, one of a review's four hands, rather than a group. */
  listed?: boolean;
  /** What the player was doing at a review's decision, such as "To play". */
  note?: string;
  /** Whether the arrow keys mark a tile and preview its discard. */
  keys?: boolean;
  /** Whether the hand is tapped with a finger rather than pressed with a mouse. */
  touch?: boolean;
  /** The hands laid open at an exhaustive draw, whose tiles the counts then see. */
  tenpaiHands?: { seat: SeatName; hand: Tile[] }[];
  /** A review's words over each tile, by its place in the hand, such as
   * ['You', 'AI'], a line kept for them on every tile; null, as in play, for none. */
  tags?: string[][] | null;
}
export interface TurnChoicesProps {
  view: GameView; shownDora: Tile[]; busy: boolean; thinking: boolean;
  failure: string; loadNote: string;
  /** What to say where another window has the match, '' where none has. */
  saveConflict: string;
  pendingOpponent: PendingOpponent | null; myTurn: boolean;
  confirmDiscards: boolean; shortcuts: boolean; touch: boolean;
  selectedTile: Tile | null; callChoices: LegalChoice[];
  /** Makes a choice; `byKeyboard` says the keyboard pressed it. */
  choose: (choice: LegalChoice, byKeyboard?: boolean) => void | Promise<void>;
  discard: (tile: Tile) => void; oncancel: () => void;
  /** Gives this match's Trained seats to Club, offered as "Play Club
   * meanwhile": given only once what a Trained opponent waits for has been
   * the network's download for two seconds (MEANWHILE_AFTER_MS) and while
   * it still is, and null otherwise (App). */
  onclub?: (() => void) | null;
  /** Whose call beat the player's last one, such as "West's pon took the tile.",
   * until they next choose; '' for none. */
  overtaken?: string;
  /** The hand's history, oldest first, for a screen reader to hear what was
   * thrown since the player's last choice. */
  events?: string[];
}
