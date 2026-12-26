# Offline play and first-download preparation

## Before travelling

Open the updated game while connected. On iPhone, open the actual Home Screen
app you will use on the flight. The complete game and all tile graphics download
and save automatically once the page has started. **No click is required for the game, graphics,
Beginner or Club opponents.** Play becomes available once the engine and selected
face set are ready; this does not mean the full offline package has finished.

Only the trained network and its runtime are optional. The network is the one
picked under **Game settings → Trained network**, 0.1.3000 unless another was
picked; the offline panel's Trained AI line names it, and after picking
another, wait for **Offline: game + AI ready** again before flying. Trained
opponents are the default for a new player, so a first match starts their
download by itself, and
the table shows its progress while a Trained opponent waits for it; the hand
review, Agent watch and a guided game show it too when their first Trained
advice is what starts the download. The network's download begins at once, on
a first visit beside the saving of the game and every tile graphic, which it
does not wait for; the first Trained move waits for the network alone.
A player whose saved table is Club or
Beginner can select a Trained opponent, or choose **Download trained AI for
offline play** in the status panel without changing the current match. Wait
for **Offline: game + AI ready** when you need Trained opponents; **Offline:
game ready** is enough for Beginner and Club. When the network cannot be
downloaded, the table offers **Continue with Club opponents**.
Closing and reopening the app, restoring a match and starting another game use
saved files. There is no need to clear website data or reinstall; either can
remove downloads.

## Artwork loading and readiness

The production build generates a scoped service worker from an inventory of the
actual output, including hashed JavaScript chunks, the rules engine, all runtime
tile graphics, the white-dragon artwork, icons and installation manifest.

Interactive startup loads and decodes only the selected face set and its back,
fallback and foil images. Other sets are saved by the service worker.
An unavailable unused set therefore does not prevent play, but the offline panel
correctly remains incomplete until every required core file has been verified.
A failed selected-set load stops startup rather than showing missing artwork.
A rules engine that has not come a minute after the graphics is said to be on
its way still, with **Reload to retry**, until it comes after all.

The service worker begins to save the game only once the page is ready, or has
failed to start, or a minute after the graphics where the engine still has not
come, also where the player leaves meanwhile and comes back, or reconnects:
beside the page's own start it shared a slow link with it, and a first table
waited half as long again. It takes each file from the browser's own cache,
where the page has just left a good part of them, and from the server, past
that cache, where it is not there or its digest does not fit.
For the same reason the engine is sent without two things the first table does
not need: Mortal's shanten tables, whose rows are worked out as they are asked
for (`engine/libriichi/src/algo/rows.rs`), and the names of its functions,
which are cut out after the build (`scripts/drop-engine-names.mjs`). Sent, it
is about 460 KB, where it was 670. Mortal's table of winning shapes, 43 KB of
that, is not needed there either and is still in it.

Changing tile faces decodes the new set before displaying or saving that choice.
Failure keeps the previous tiles and match; select the desired face again to
retry. Loading has bounded concurrency and a timeout covering both transport
and decode, which starts again for a player who comes back from another app.
Replacement attempts cancel and drain old work, ignore stale progress,
reuse successful decodes and release images no longer needed by the displayed set.

The status panel separates **Game and tile graphics**, which are saved by
themselves, from **Trained AI**, which is optional. Missing core files are
repaired automatically at
startup, on reconnect and when returning to the app. This recovery never opts
into AI. A first install that outlasts the page's two-minute wait, one that
failed, one that a failed connection kept from beginning, and a page that a hard
reload loaded past its worker are each named in the game's line, never reported
as storage the browser lacks; the panel checks again by itself when the finished
worker takes control of the page. A first install that fails, within that wait
or after it, or could not begin, is said in the same line and
tried again by itself while the page stays open and connected: after five
seconds, then twice as long each time, up to five minutes, each attempt
keeping the files it finished. Offline, a reconnect starts it instead. An
install or a repair that storage refused, for want of room or otherwise, is
not told as a lost connection: the line says what was refused, and that the
device has too little free storage for it or that the browser would not keep
it ("The game is not saved offline: …"), never in the browser's own words, as
the install's worker told the page before it went, and such an install is not
tried again by itself. The same holds for the trained AI, whose line names the
runtime or the network and says that online play is still available. The
optional download/retry button requests only the trained AI package, not an
already complete game or its graphics.

## Trained opponents and storage

Selecting any Trained opponent, including in a custom table, downloads and saves
the complete AI package: model weights, worker code, runtime module and WASM.
This starts even when the human has the first turn. Abandoning a match detaches
its request without cancelling shared asset preparation or applying the old
response to a replacement match.

A build lists every network a player may pick, and its service worker knows
them all. A page plays one, the one picked (or the default), for as long as
it is open: picking another reloads the page. That network alone is what
the page asks for, checks against its own size and SHA-256, saves and runs,
and every message to the worker names the pick, so the worker reports
whether that network is saved, never another. The worker keeps the network
saved last, the one saved before it, its build's default, and every network
the player picked for as long as the build lists it, which it remembers in
its retention record: a player who goes back to a network picked earlier
finds it still saved, at the cost of keeping each one picked (about 117 MB
apiece for a network published whole, 59 MB for one published packed at half
precision; see [half precision on the
wire](ONNX_RUNTIME.md#half-precision-on-the-wire)). A former default that the player never picked is not kept for being
listed: it goes once two newer networks are saved, and is downloaded again
if it is ever picked. Listed networks go only after a page has saved one,
never when a new version first starts, so an update takes nothing away on a
plane. A network the site stops listing goes the way an older
version's does: it is kept only while it is the one saved before the current
one. A page that plays a picked network and finds it saved already tells the
worker once, so that a pick made before picks were remembered, and never
downloaded since, is kept like any other.

On a device with no room for one network more the others go for the one the
page plays: where storage refuses it, once it has arrived and been checked, the
worker lets go of every other network, picks included, and the page saves it
again. After a release with a new default the old one would otherwise fill the
room the new one needs for good, and neither would play offline. Nothing goes
before the new one is in hand, nor for one that would not fit all the same, nor
while a newer version waits, whose page may play any of them; and a waiting
version's network never takes the room of the one being played. A second window
that is still open and plays the one that went does not save it again by itself,
only at the player's press: the two would take the room from each other by turns,
a whole download each time.

Loading the network into the opponent's worker is its own phase. The worker is
asked only once the page has the network in hand, so the two never fetch it
side by side, and it does not wait for the runtime to be saved, which it loads
from the site. Where the page cannot save the network (a browser without
service workers or Cache Storage, or storage with no room for it), the worker
downloads it itself, showing its
progress. That phase has no fixed deadline: it ends when the worker has reported
nothing for two minutes. The 20-second deadline for a move starts only once the
network is loaded and the worker begins that move. A Retry after a failed start
tries offline saving again. A match under way with a Trained seat has the worker
load the network as soon as it is at hand, or, where storage refused it, begin
to download it as the page opens, while the player still thinks about the first
tile, rather than once that tile is thrown. Nothing asks for it early at the end
of a game, for a table without a Trained seat or in another mode, once the
opponents have failed and the table offers Retry or Club, nor in a page that
finds that the last one was closed, in the player's sight, as the network
started; and one that fails says nothing, since the first move asks again. A new
match without a Trained seat lets the worker go, and the 400 MB it holds with
it, where the network and its runtime are both saved: the hand's notes or a
review that ask Trained AI start it again from there, at the cost of that one
load.

On a desktop whose reviews run on its graphics card (see [WebGPU on
desktops](ONNX_RUNTIME.md#webgpu-on-desktops)), the WebGPU runtime's 29.9 MB
are not part of that package, so no player downloads them for offline play:
the build lists them in their own group, `webgpu`, which no status counts and
no download prepares, and the service worker saves each file, checked like
any other, the first time a page fetches it. Offline, a desktop that brought
its card up before can again; one that never did, or whose copy is gone,
reviews on WebAssembly, for that visit, as everyone else does. Play is never
on the card.

The service worker saves the runtime (a few megabytes); the page saves the
network itself (59 MB packed, over 100 MB for a network published whole),
because a browser cuts a service worker's work short after a few minutes, too
soon for the network on a slow link (see [cache lifetime and
upgrades](ONNX_RUNTIME.md#cache-lifetime-and-upgrades)). A page has no such
deadline: a transfer that keeps receiving bytes may take up to three hours,
which begin again where a computer asleep has overrun them.
A packed network's transfer that has received bytes and then stalls for a
minute, whose connection drops, or whose host cannot answer just now (408, 429
or 5xx), keeps them and asks for the rest after a
pause of two seconds, then four, eight, sixteen and thirty-two while
nothing new arrives, about a minute in all, the pauses starting over once
bytes come again; the whole file's digest still decides. One that fails
before any byte arrived is said at once and offers Club, as before. One
that fails after its pauses, and any stall of a network published whole,
which its host stores gzipped and cannot serve in part, fails and can be
retried. Once the game itself is saved, what has arrived of a packed network is
kept as it comes, a piece of
eight megabytes at a time beside the networks, so that a retry, and a page
opened again after it was closed in the middle or let go by a phone, ask only
for the rest. The pieces go before the whole is saved, which may find no room
beside them, and wherever the whole does not fit its digest, so that a wrong
byte among them costs one download and never the next. They go too where storage
refuses a file of the game beside them, a new version's above all, the last one
first and no more than the file needs, and the download goes on from the others.
A network published whole starts from its first byte each time.
Every percentage and size said of the network is of what is downloaded, the
packed file where the network is packed, and never goes back.
The two are saved side by side, in either order. The page begins the network
the moment a Trained player is chosen and waits for no service worker; the
worker saves the runtime once it is active, on a first visit after its
install, or, where that install outlasts the page's wait for it or fails the
first time, when it takes control of the page, or once the network has
arrived where it was still arriving then. The panel's percentage, and the table's, is the share of
the network received; the panel's is held at 99 until the runtime is saved
too, and the panel says **Offline: game + AI ready** only once both are
saved. The table speaks only of the network itself: it shows the percentage
while the network downloads, says so while another window's download of it
goes first, and says nothing once the network is in hand, when the opponent
plays though the runtime may still be saving. The offline state says where
the network stands apart from the whole save (`network`: none, refused, waiting,
downloading or ready; see `OfflineState` in `web/src/lib/app/types.ts`), and
a returning player's saved network is ready from the start. A network that
cannot be fetched fails the Trained opponent at once; a runtime that cannot
be saved is said in the panel once the network has been, and the opponent
plays on with the runtime the site serves. Where the network failed during a
first visit's install, the panel's retry does not wait for the install.

One window or worker at a time fetches a network. A second tab, or the
installed app beside a tab, that asks for the same network meanwhile waits its
turn under a Web Lock and then finds it saved, where each used to fetch all of
it beside the other; a page or an opponent's worker that waits says so, in
the panel and on the table, as soon as its wait begins. A page that only
saves the network finds it by the record the other window's write left, and
does not read it again. The window that holds the lock says it is alive as
its bytes arrive, at most once a second, and as it asks again for the rest of
a packed network, on a BroadcastChannel, and is waited for however slow its
link: one that waits goes ahead regardless only after
75 seconds without a word, the download's own minute without bytes and a
little more, since the window it waits for may have been suspended by the
browser. Without BroadcastChannel it goes ahead after three minutes, as
before; without Web Locks each fetches for itself. The graphics card's
review worker reads only a network already saved and never fetches one, so
it takes no turn.

Cached availability does not need a successful online HEAD request. Reopening,
reloading, retrying an AI worker or starting another match reads the downloaded
bytes, not the server. Offline, Trained is offered only when the service worker
reports the runtime saved as well as the network: the opponent's worker can
store the network by itself, and a network without its runtime cannot play.
Once that worker has loaded the network, Trained is offered whatever is stored
or an earlier look at its host said.

Every file is checked against its build-time byte length and SHA-256 before it
is marked as saved. Captive portals, partial responses and failed writes cannot
become successful downloads. Retrying requests only missing files. No file has
a fixed time limit of its own: one that keeps arriving goes on, and one that
stops for a minute is tried again later. A file that fails does not stop the
others, and every file an attempt finishes stays saved, so an install the
browser abandons after its few minutes (five in Chrome) resumes with only what
is still missing: by itself while the page stays open, and on the next visit
or reconnect. Only a link too slow to bring the largest file, the rules
engine's 1.4 MB, within those minutes, a few tens of kilobits a second,
never completes it; play still works online. Storage is scoped to this app;
other projects on the same GitHub Pages origin are untouched.
The service worker responds cache-first and caches neither unknown URLs nor
error responses. A page whose own saved copy is lost while a newer version is
published is loaded as the server has it. Equal content is stored once,
including unchanged files across application updates. A version's files go as the
next one takes over, or at the takeover after that where a still newer version
is being saved or waits meanwhile. The runtime is served from
a folder named by a hash of its files (`ort/<hash>/`), so no address ever holds
two versions' bytes in a browser, CDN or service-worker cache. A version
whose runtime was never saved cannot fetch it once a later deploy has removed
its folder; Trained opponents then wait for the update to take over, and the
table says **Trained AI's runtime could not be fetched from the site.**, as it
does without a connection.

The app requests persistent storage where supported, once a trained AI has
been saved, and reports whether the browser granted it; at every start it
only reads the answer. Firefox puts that question to the player, so it is
left until the download they asked for by choosing a Trained player is on the
device, and asked once for each such download. Clearing website data removes
downloads. Browsers may also evict non-persistent storage under storage
pressure, and Safari removes all that a site has stored, its saved matches too,
after seven days without a visit, though not from the Home Screen app; no web app
can guarantee retention after the operating system deletes its data. Readiness
is checked
against CacheStorage at startup and when the app returns to the foreground,
not inferred from a flag in the saved match: website data deleted while the app
is open is noticed then, and the game is saved again by itself. Unsupported storage is explicitly
labelled online-only. Saved matches remain a separate, unchanged mechanism.
When the browser reports too little free storage for the network, what would go
for it counted as free, the page does not download it only to have it refused;
the opponent's worker fetches it once for the session. Chrome never reports too
little: it tells every page that there are ten gigabytes. When storage refuses
a network the page has already verified, those bytes go to the worker instead
of being downloaded again. A network that storage refused is not downloaded to
be saved again by itself, at the next new game or worker or for a waiting
update, nor on a later visit, which says as before why it is not saved: the
page remembers the refusal, and only the player's own press of the offline
panel's download button tries again. A Trained opponent plays all the same, on
the network its own worker fetches for the session and saves should there be
room by then, which ends the refusal. One that others could not go for while a
newer version waited is tried again once none does. A waiting version's network
that storage refused beside the one being played is not downloaded again
either; its own page tries it once it runs. A refusal of
the runtime alone, beside a network that is stored, is tried again at the
next ask, as it always was: it costs a few megabytes, not the network. Until then the
network is 'ready' while the worker holds the bytes it was handed, and 'refused'
once that worker is gone, when the next worker fetches it for itself.
These checks never read the network again: they read the size and digest
recorded when the network was verified and stored. The network is checked in
full again each time it is loaded to play (see [verification and
memory](ONNX_RUNTIME.md#verification-and-memory)).

## How a new version reaches a player

The page is loaded from its saved copy, so a version published since does not
show, however often it is reloaded. The browser looks for one as the page
loads, and the page asks again once it has started, whenever the player comes
back to it or the connection does, and where Trained AI could not be saved,
every ten minutes at most: a page may stay open for days, and one opened
offline has not asked yet. A page whose storage refused the new version asks no
more, since each time would download it only to have it refused; the next one
does. An update installs beside the version that runs, with
the game and graphics alone, never the network, and on a slow link, or one that
breaks, it resumes over several attempts like a first install. Then it waits,
and a button, **Update**, comes into the game's bar, in every mode, whether the
browser found it before the page began to watch for one or after.
Nothing under the bar moves, so that no press meant for a tile lands on another,
and a screen reader hears **A new version is ready.** Nothing changes by itself.

Pressed, **Update** asks first, and says what the new version keeps and what it
does not: a match, a guided game and a physical table come back as they were; a
watched game ends, and the physical table's undo history starts afresh, as do
Trained AI's review of the match, whose answers the page alone holds, and the
download, still under way, of a network published whole. Where the browser
saves nothing, in Play or in the mode on the screen, it says that instead. A
table or guided game that could not be saved and was left for another mode it
names beside that, as ending, and an offline player who has Trained AI is told
that it plays only if the new version has saved it.
Then the waiting version takes over, the button reads **Updating…**, and the
page loads again in the mode it was in. The files of the version it replaces go
with that version's worker, so the waiting version counts the site's windows
and refuses while another is open, a tab or the installed app beside a tab: the
page then says **Close the other Mahjong windows first.** over whatever is on
the screen, as it asked. Closing every window brings the new version too, the
next time one is opened. On a phone a hand's result shades the bar with the
page, and is put aside before **Update** can be pressed.

When Trained AI was ever requested, the update's runtime and network are saved
while you play, and the update is offered only once they are, or could not be,
or after half an hour with the page awake: taken before, it would have the rest
of them still to fetch, and all of a network published whole. Where the
connection failed that save, it is tried again once there is one. If it does not
finish, the update saves them itself once it starts, with the status panel
showing progress (see [cache lifetime and
upgrades](ONNX_RUNTIME.md#cache-lifetime-and-upgrades)). The update plays the
network you picked while it still lists it, and its own default otherwise. An
update that makes a new network the default forgets every earlier pick and
plays that default, which is saved ahead only if you had picked nothing;
otherwise the update saves it once it runs while connected. Until the network
it plays is saved, **Offline: game ready** is shown and Trained opponents need
a connection. So take an update before a flight, not on it, and check for
**Offline: game + AI ready** after it. The previous network stays stored until
the new one is saved, or, where there is no room for both, until it has
arrived. No downloaded model is replaced merely because a newer UI was
published.

## Verification

Run `npm run verify` in `web` for the checks of CI's npm audit and web app jobs.
The component tests mount real components under a reactive parent and exercise
bindings, context, download callbacks, modal focus, breakpoint changes and
unmount. Production checks cover saved preferences across reload, unchanged
matches, unavailable unused artwork and failed face switches. Unit tests cover
preload cancellation and retry.

`scripts/offline-check.mjs`, part of `npm run test:browser`, exercises the real
production service worker and the default network, including a browser-process restart with HTTP cache cleared, disabled
network access, all graphics reloaded offline, continued mixed-opponent play,
interrupted downloads and version updates, **Update** in the game's bar at each
size and in each mode, with a second window open and without. It also checks that the optional
button downloads only trained-AI bytes without changing the match, and that
missing tile and icon entries are repaired on reconnect without downloading
AI. Unit tests independently cover hash/length validation, quotas, eviction,
cache isolation and failed upgrades.
The cold-restart checks also refuse game assets at the HTTP server, so ordinary
HTTP caching cannot conceal a missing offline file. Existing small-phone layout
assertions remain part of verification.
`scripts/packed-network-check.mjs` packs the default network, serves it
through the model worker's code from a stand-in bucket and builds the site
listing it packed: the first download is cut twice and must resume by byte
ranges, store the packed file and play, the opponents' worker widening it,
and a page opened again plays from what is stored with the bucket refusing. A
page closed in the middle of the download is followed by one that asks for the
rest alone, and where Chrome's storage is held to room for one network, the one
an earlier version left goes for the one the page plays.
`scripts/network-picker-check.mjs` picks each listed network but the default
in the production build and then the default again, and checks that each page
asks for its own network's address alone, names it, and that the real service
worker reports on it, and that settings saved before 3000 (record version 5,
4 from before 2610, 3 from before 1410, or 2 from before 1110) play the
default whatever they picked, keep every other choice and resume their match;
unit tests run the worker with several listed networks, picked, saved,
updated and pruned.

Automated browser checks use Chromium. They do not replace physical iPhone,
Safari installation or VoiceOver testing. Inspect the PR's CI results for the
exact tested revision rather than treating an old test count as current evidence.
