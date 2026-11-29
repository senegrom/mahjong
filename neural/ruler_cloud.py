"""Running rulers on Modal from the desktop: a series read look by look, and
the timing of the old duel against the new.

A series is registered under a tag before its first call: its players, how
they are asked and what it compares (`series.json`), and the rule it is read
by (`design.json`, see `neural.looks`), both kept in the local folder and
beside the reports on the volume. `series` then spawns one look's seeds at a
time, waits for them, reads the look, and spawns the next only if the rule
says to go on, so a series that stops at its first look pays for five seeds
rather than twenty. It can be stopped and run again: the calls it spawned are
in `calls.txt`, and the reports are kept on the volume (`rulers/<tag>/`, see
`modal_app.ruler`) and mirrored locally, the registration with them into a
folder that lacks it: a tag is one series wherever it is run from, and a
folder registered otherwise than the volume is refused.

The rule stops a series on the comparison it was registered with:

- with `--also`, the first challenger against the second, deal by deal, the
  two played in every call against the same incumbent;
- with `--against <tag>`, the challenger against the challenger of another
  series of single rulers, deal by deal on the same seeds: an old ruler kept
  with `keep`, say, whose games a series asked by seating plays again bit for
  bit, so that only the new challenger is paid for;
- with neither, the challenger against the incumbent.

The generations measured lately are all far ahead of published Mortal (910
crossed the bound at the first look, z +5.95), so a series of one of them
against it stops after five seeds, and two such series read against each
other afterwards (`looks --against`) never get past their first look. Two
generations are compared by a series registered with `--also` or
`--against`. A checkpoint is compared with itself averaging over the suits
(see `neural.suits`) by a series that names it again with `--also` and
says `--average-suits first`: the first challenger averages and the
second plays as it always did. With itself leaving the last hand's riichi
undeclared where its tile keeps it first through every win (see
`neural.all_last`) it is compared the same way, `--all-last-dama first`,
but only on an app deployed under another name from the checkout being
measured, named with `--app`; never on the live app (`mahjong-train`),
which keeps the code its training runs on: a series must play the rule of
the checkout it measures, and deploying that checkout there would change
the live code (a `mahjong-train` deployed before the rules would also fail
every such call). Every report of such a series must pass the rule's check
(see `looks.dama_problem`): the arm with the rule fired, the plain arm said
nothing of it, and every table the two arms ended differently at is one the
rule fired at. The first report that fails stops the series, kept, and no
seed of it is spawned again. A series of the checkpoint with the late rule
of the last hand (see `neural.late_rules`) is registered the same way,
`--late-rule decline-last` in place of `--all-last-dama` (one rule of the
last hand a series), the first challenger following the rule: on an app
named with `--app`, one checkpoint asked alike, each report held to the
rule's check (see `looks.late_problem`).

Networks are measured against each other with `--last-hand-rules`: every
player at the table, each challenger and the incumbent, follows both kept
rules of the last hand as the site plays them (decline-last, then all-last
dama; see `neural.ruler`), since the site plays every network so and the
networks differ by a few thousandths. Such a series is played only on an
app named with `--app`, in fixed rows with the reach's tile asked with the
reach, and never with `--all-last-dama` or `--late-rule decline-last`; each
report must show that every player followed both rules (see
`looks.rules_problem`). A rule whose premise is a kept rule is measured as
what it adds over them: `--last-hand-rules --late-rule silent-last --also
<the challenger>` seats every player with the kept rules and the first
challenger alone with silent-last too (see `neural.late_rules`), one
checkpoint asked alike, on an app named with `--app`; `--late-rule
silent-last` without `--last-hand-rules` is refused. Each report must show
the kept rules followed as above, the new rule's account in the first arm
having judged at least one riichi, none in the second, and its check passed
(see `looks.silent_problem`). Such a series is a pair and so is never read
`--against` another; registering it takes `--also`, which excludes
`--against`.

The app's ruler is looked up before anything is registered, and a call
that failed on an argument the app's code does not take (an app deployed
from an older checkout) is never spawned again: every call there fails
alike.

`--looks`, `--per-look` and `--bound` register another rule than the
usual (see `looks.design`): one look of twenty seeds read at z above 2.0,
say, in place of four looks of five read at Pocock's bound.

    python -m neural.ruler_cloud series <tag> <challenger> <incumbent> --local <folder>
        [--also <second> | --against <tag>] [--expected 0.006] [--graphs]
        [--questions fixed --graphs --skip-forced --preview-reach] [--run fusion-long]
        [--average-suits first|second|both] [--all-last-dama first|second|both --app <app>]
        [--late-rule decline-last --app <app>]
        [--last-hand-rules [--late-rule silent-last --also <challenger>] --app <app>]
        [--looks <looks> --per-look <seeds> --bound <z>]
    python -m neural.ruler_cloud looks <tag> --local <folder> [--against <tag>]
    python -m neural.ruler_cloud keep <tag> <call file> --local <folder>
    python -m neural.ruler_cloud timing <challenger> <incumbent> --local <folder>
        [--run fusion-long] [--seed 9100000]

`keep` saves the finished calls of a ruler measured the old way
(`modal-duel-many.py`, which writes a seed and a call id a line) as a
series' reports, so a new series can be read against it deal by deal after
Modal has let its calls go. `looks --against` reads one series of single
rulers against another; a series registered with `--also` is read only as
its first challenger against its second, and `--against` is refused for it.

At the spend limit Modal refuses a launch, which is asked again later, or
takes it and leaves the call in its queue with no container. Such a call
has not failed and is never spawned again. Modal counts the calls in its
queue function by function and never says which call a container took up,
so the launchers say when the ruler's queue starts holding calls, again
every hour it holds them, and when it empties. A call Modal cannot be
asked about at all, poll after poll, may be playing or lost, and nothing
says which: after an hour of such polls, none more than a quarter of an
hour after the one before, a launcher stops, naming the call and the
error. Run again, it asks about the call again, and never spawns it again
while it may still be playing.

Checkpoints are named as `modal_app` names them: within `--run`, or by their
path from the volume's root (`zoo/mortal_298k`). Run with the Modal client's
Python from the repository root; it needs nothing but the client.

`timing` plays one call of 1,000 deals four ways on the same seed and says
how they compare: the old duel (`neural.duel`, its four tables one after
another); the ruler asking as the old duel asked (`--questions seating`),
once without graphs and once with graphs at the sizes asked, so that a ruler
that changed games is known to have done it by its arena or by its graphs;
and the ruler asking in fixed rows with every switch, none of which then
changes an answer. It prints a block for each, always in that order, then
the verdict; for 910 against published Mortal on seed 9,100,000 it should
read about so:

    old duel                 placement 2.4110 +- 0.0183 over 1000 deals; play about 1250 s, ...
                             engine ..., follow ..., encode ..., challengers ..., incumbent ..., other ...
    ruler, seating           placement 2.4110 +- 0.0183 over 1000 deals; play ...
                             ...
                             the same placements as the old duel on 1000 of 1000 deals; x.xx times as fast
    ruler, seating, graphs   placement 2.4110 +- 0.0183 over 1000 deals; play ...
                             ...
                             ... graphs recorded in ... s, ... questions answered from them
                             the same placements as the old duel on 1000 of 1000 deals; x.xx times as fast
    ruler, fixed 256         placement 2.4... over 1000 deals; play ...
                             ...
                             the same placements as the old duel on many of the 1000 deals, not all; ...
    the seating ruler with graphs plays the old duel's games bit for bit, x.xx times as fast: keep it

The old duel's 2.4110 +- 0.0183 is the published ruler's first seed, read
again if nothing in the engine or the image has changed since 14 October;
its play time is most of the 21 minutes a published call took. A seating
ruler must place exactly as the old duel on every deal, or it has changed
games and must not continue a series measured the old way. One that changed
games without graphs did it by its arena or its weights cast once, and then
no seating ruler may; one that changed them only with graphs did it by its
graphs, and a series continued the old way is then asked without them. The
roadmap keeps the port only if a seating ruler that kept the games is at
least 1.5 times as fast. On the desktop, at 8 deals a seating, the seating
ruler was 1.5 times as fast without graphs and 7.3 with them, and the fixed
one 6.9, but there small questions are nearly all of the work, and at 1,000
deals the encoder, the same in every way, weighs far more: expect less, and
read the parts to see where the rest goes. The fixed ruler plays other
games, so its placement differs within its error.

Each report is kept in the folder, whole or not at all, as its call
finishes. A call that fails stops the timing with its reason; the same
command run again spawns again only the ways whose call failed, says so,
and waits for the rest.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from . import looks

APP = "mahjong-train"
VOLUME = "mahjong-train"
#: The folder the reports are kept in on the volume (see `modal_app.RULERS`).
RULERS = "rulers"
#: How often a waiting series asks Modal how its calls are doing.
POLL = 60
#: How often a launcher says again that calls still wait in Modal's queue.
REMIND = 60 * 60
#: How long a launcher goes on asking about a call Modal cannot be asked
#: about, poll after poll, before it stops rather than wait on it forever:
#: such a call may be playing or lost, and nothing says which. A refused
#: launch and a call in Modal's queue are waited for however long the spend
#: limit holds.
PATIENCE = 60 * 60
#: A call left unasked for longer than this, as the seeds after one whose
#: launch Modal refuses are, starts its `PATIENCE` again at its next poll:
#: what Modal could not answer before says nothing of the time between.
#: Fifteen polls long, so that polls spaced out by Modal's slow answers
#: still add up to the hour.
LAPSE = 15 * 60
#: How often a seed whose call failed is spawned again, with its own seed.
RESPAWNS = 2
#: A call's failure (as `reason` words it) when the app's ruler does not
#: take an argument the series gives every call: the app was deployed from
#: a checkout without it, and every call there fails alike, so the seed is
#: never spawned again. So too when it takes the argument but refuses its
#: value as one it does not know: an app deployed before silent-last refuses
#: `late_rule` "silent-last" (`modal_app.ruler`'s "late_rule must be one of").
UNTAKEN = re.compile(r"TypeError: .*unexpected keyword argument '?(\w+)'?|ValueError: (late_rule) must be one of")
#: What `modal_app.ruler` is told for every seed of a series.
CALLED = ("challenger", "incumbent", "games", "questions", "rows", "graphs", "skip_forced", "preview_reach", "run")
#: The players, the asking and the comparison a series keeps from its first
#: call to its last: its calls' arguments, the second challenger played in
#: every call (`also`), and the series of single rulers it is read against
#: (`against`).
SERIES = (*CALLED, "also", "against")
#: What a series holds, and its calls are told, only when it is asked for:
#: the challengers that average over the suits (see `neural.suits`), those
#: that leave the last hand's riichi undeclared where its tile keeps them
#: first through every win (see `neural.all_last`), the late rule of the
#: last hand the first challenger follows (see `neural.late_rules`), and
#: both kept rules of the last hand followed by every player at the table
#: (`last_hand_rules`, see `neural.ruler`). A series registered before they
#: existed is then resumed as it was, and a call that asks for none of them
#: is made as before, which an app deployed before they existed still takes.
OPTIONAL = ("average_suits", "all_last_dama", "late_rule", "last_hand_rules")
#: A tag names a folder here and on the volume, so it is held to what
#: `modal_app.ruler` takes for one (see `cloud_runs.validate_run`), before
#: any folder is made.
TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
#: Named every time rather than taken for granted: a series' folder holds
#: its registration, and one written into the checkout by accident would be
#: lost with it.
LOCAL = "the folder the series' folders are kept in, outside the checkout"
#: The timing's ways of playing, in the order it prints them; the ruler in
#: fixed rows comes after them, named with its rows.
OLD, SEATING, GRAPHED = "old duel", "ruler, seating", "ruler, seating, graphs"
WAYS = (OLD, SEATING, GRAPHED)
#: A series' registration, as its folder and the volume keep it.
REGISTRATION = ("series.json", "design.json")


def say(*words) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *words, flush=True)


class Series:
    """A registered series: its local folder, what it plays, its rule, and
    the calls it has spawned, a line each (`seed<TAB>call id`)."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    @property
    def tag(self) -> str:
        return self.folder.name

    def beside(self, tag: str) -> Series:
        """The series of `tag` kept in the same folder as this one."""
        return Series(self.folder.parent / tag)

    def settings(self) -> dict:
        """What the series was registered to play and compare, or nothing
        for a folder never registered, as an old ruler kept with `keep` is."""
        path = self.folder / "series.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def register(self, settings: dict, rule: looks.Design) -> looks.Design:
        """Writes what the series plays and its rule, or, registered before,
        checks that nothing has changed and answers the rule it was
        registered with: a series read by a rule chosen after its first look
        would make the rule's error rate fiction."""
        self.folder.mkdir(parents=True, exist_ok=True)
        kept = self.folder / "series.json"
        if kept.exists():
            before = json.loads(kept.read_text(encoding="utf-8"))
            if before != settings:
                changed = sorted(name for name in set(before) | set(settings) if before.get(name) != settings.get(name))
                raise SystemExit(f"{self.tag} was registered with other {', '.join(changed)}: "
                                 "a series keeps what it plays; register a new tag")
            registered = looks.Design.load(self.folder / "design.json")
            # Every field but when it was written down: a bound or an error
            # rate changed after the first look falsifies the error rate as
            # surely as more looks or other seeds would.
            mine, theirs = asdict(rule), asdict(registered)
            changed = sorted(name for name in mine if name != "registered" and mine[name] != theirs.get(name))
            if changed:
                raise SystemExit(f"{self.tag} was registered with another rule ({', '.join(changed)} differ): "
                                 f"{theirs}")
            return registered
        kept.write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")
        rule.save(self.folder / "design.json")
        return rule

    def calls(self) -> dict[int, list[str]]:
        """The calls spawned for each seed, oldest first, leaving out a line
        a kill cut short."""
        found: dict[int, list[str]] = {}
        path = self.folder / "calls.txt"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2:
                    found.setdefault(int(parts[0]), []).append(parts[1])
        return found

    def note(self, seed: int, call_id: str) -> None:
        with open(self.folder / "calls.txt", "a", encoding="utf-8") as handle:
            handle.write(f"{seed}\t{call_id}\n")
            handle.flush()

    def reports(self) -> dict[int, dict]:
        return looks.load_folder(self.folder)

    def keep(self, report: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        write_whole(self.folder / f"seed-{report['seed']}.json", json.dumps(report, indent=1))


def write_whole(path: Path, text: str | bytes) -> None:
    """Writes `text` to `path` whole or not at all: staged beside it and put
    in its place, so a kill mid-write leaves what was there before, and a
    launcher run again never reads a file cut short. Bytes are written as
    they are, as a file copied from the volume."""
    staged = path.with_suffix(".partial")
    if isinstance(text, bytes):
        staged.write_bytes(text)
    else:
        staged.write_text(text, encoding="utf-8")
    staged.replace(path)


def upload(modal, series: Series) -> None:
    """Puts the series' registration beside its reports on the volume."""
    volume = modal.Volume.from_name(VOLUME)
    with volume.batch_upload(force=True) as batch:
        for name in REGISTRATION:
            batch.put_file(str(series.folder / name), f"{RULERS}/{series.tag}/{name}")


def registration_problem(series: Series, theirs: dict[str, bytes]) -> str | None:
    """Why the registration the volume holds for the series' tag (`theirs`,
    each file's bytes by name) is not the one its folder holds, if it is
    not: other settings, or another rule (every field of it but when it was
    written down, as `Series.register` compares them)."""
    if json.loads(theirs["series.json"]) != series.settings():
        return "other settings"
    design = series.folder / "design.json"
    if "design.json" in theirs and design.exists():
        mine, other = (json.loads(text) for text in (design.read_text(encoding="utf-8"), theirs["design.json"]))
        if {**mine, "registered": ""} != {**other, "registered": ""}:
            return "another rule"
    return None


def mirror(modal, series: Series) -> int:
    """Copies the series' reports the volume holds and the folder does not,
    and the registration the volume holds (`series.json`, `design.json`)
    when the folder holds none, so that a series registered from another
    folder is read by its own rule and comparison, and registered again only
    as it was (see `Series.register`). A folder whose registration is not
    the volume's is refused: the reports on the volume were played for the
    other. Answers how many reports it copied."""
    volume = modal.Volume.from_name(VOLUME)
    have = {path.name for path in series.folder.glob("seed-*.json")}
    copied = 0
    try:
        entries = volume.listdir(f"{RULERS}/{series.tag}")
    except modal.exception.NotFoundError:
        return 0
    names = [entry.path.rstrip("/").rsplit("/", 1)[-1] for entry in entries]

    def read(name: str) -> bytes:
        return b"".join(volume.read_file(f"{RULERS}/{series.tag}/{name}"))

    if "series.json" in names:
        theirs = {name: read(name) for name in REGISTRATION if name in names}
        if (series.folder / "series.json").exists():
            problem = registration_problem(series, theirs)
            if problem:
                raise SystemExit(f"{series.tag} is registered on the volume with {problem} than in {series.folder}, "
                                 "and its reports there were played for that registration: register a new tag")
        else:
            series.folder.mkdir(parents=True, exist_ok=True)
            for name, text in theirs.items():
                write_whole(series.folder / name, text)
    for name in names:
        if not name.startswith("seed-") or name in have:
            continue
        series.keep(json.loads(read(name)))
        copied += 1
    return copied


def unasked(modal) -> tuple[type, ...]:
    """The client's errors that say Modal could not be asked, or refused a
    launch for now (the spend limit, a full queue), rather than that a call
    failed: what is met with asking again later, never with a respawn,
    which would pay for a seed twice."""
    names = ("ConnectionError", "ServiceError", "InternalError", "ResourceExhaustedError")
    found = (getattr(modal.exception, name, None) for name in names)
    return tuple(error for error in found if isinstance(error, type))


def reason(error: BaseException) -> str:
    """An error as a launcher says it: its kind and the end of its message."""
    return f"{type(error).__name__}: {str(error)[-200:]}"


def outcome(modal, call_id: str):
    """("done", report), ("unfinished", None) while the call waits in Modal's
    queue or plays, ("unknown", why) when Modal could not be asked about it,
    or ("failed", why)."""
    call = modal.FunctionCall.from_id(call_id)
    try:
        answer = call.get(timeout=0)
    except TimeoutError as error:
        # The builtin is get()'s "not yet"; the call's own timeout carries a message.
        if error.args:
            return "failed", str(error)[-200:]
        return "unfinished", None
    except unasked(modal) as error:
        # Not a failure: the call may still be playing, and is asked about again.
        return "unknown", reason(error)
    except Exception as error:  # noqa: BLE001 - whatever ended the call
        return "failed", reason(error)
    report = json.loads(answer) if isinstance(answer, str) and answer.strip() else answer
    return ("done", report) if isinstance(report, dict) and report else ("failed", "an empty answer")


def queue_of(modal, function: str, app: str = APP) -> tuple[int, int] | None:
    """How many calls of `app`'s `function` wait in Modal's queue with no
    container, and how many play: Modal's count for the whole function,
    whoever spawned them. No call says whether a container took it up: its
    call graph leaves the task blank while it plays and after it finished
    (20 Oct 2026). A function spawned with options is counted apart, not
    here. None when Modal cannot be asked."""
    try:
        stats = modal.Function.from_name(app, function).get_current_stats()
    except Exception:  # noqa: BLE001 - the count only words what is said, never an outcome
        return None
    return stats.backlog, stats.num_running_inputs


def calls(count: int) -> str:
    return f"{count} call{'' if count == 1 else 's'}"


class Heard:
    """What a launcher last heard of its calls and of Modal's queue, so it
    says when the queue of a function it waits on starts holding calls with
    no container, again every `REMIND` seconds it goes on holding them, and
    when it empties; and so it stops, saying which call, why and `resume`,
    once Modal could not be asked about a call at any poll for `PATIENCE`
    seconds, none of the polls more than `LAPSE` after the one before."""

    def __init__(self, resume: str = "The call may still be playing: run the same command again "
                                     "to ask about it again.") -> None:
        # Whether each function's queue held calls, since when, and when it was last said.
        self.queues: dict[str, tuple[bool, float, float]] = {}
        # Since when Modal could not be asked about each call, poll after
        # poll, and when it was last asked.
        self.unknown: dict[str, tuple[float, float]] = {}
        self.resume = resume

    def __call__(self, label: str, state: str, now: float | None = None, call_id: str = "",
                 what: object = None) -> None:
        """Hears one poll of the call `label` names: its state, and with it
        `what` the poll answered, the error when the state is "unknown"."""
        now = time.time() if now is None else now
        if state != "unknown":
            self.unknown.pop(label, None)
            return
        since, asked = self.unknown.get(label, (now, now))
        if now - asked > LAPSE:
            # Left unasked a while: the polls before say nothing of the
            # time between, so the hour starts again here.
            since = now
        self.unknown[label] = (since, now)
        if now - since >= PATIENCE:
            raise SystemExit(f"{label}: Modal could not be asked about its call {call_id} for "
                             f"{(now - since) / 60:.0f} minutes, poll after poll ({what}). {self.resume}")

    def queue(self, function: str, count: tuple[int, int] | None, now: float | None = None) -> None:
        """Hears Modal's count of `function`'s queue (see `queue_of`): the
        calls with no container and those playing, or None for no news."""
        if count is None:
            return
        waiting, playing = count
        now = time.time() if now is None else now
        before, since, said = self.queues.get(function, (False, now, now))
        if (waiting > 0) != before:
            self.queues[function] = (waiting > 0, now, now)
            if waiting:
                say(f"Modal's queue holds {calls(waiting)} of the {function} with no container, {playing} playing "
                    "(at the spend limit Modal takes launches and runs none)")
            else:
                say(f"Modal's queue holds no call of the {function} any more, after {(now - since) / 60:.0f} "
                    f"minutes; {playing} playing")
        elif waiting and now - said >= REMIND:
            self.queues[function] = (True, since, now)
            say(f"Modal's queue has held calls of the {function} for {(now - since) / 3600:.1f} hours: "
                f"{calls(waiting)} with no container, {playing} playing")


def app_of(settings: dict) -> str:
    """The app a series spawns its calls on: the one it was registered
    with, which its settings name only when it is not the live app."""
    return settings.get("app", APP)


def require_ruler(modal, app: str) -> None:
    """Stops, before a series is registered, if `app` has no ruler deployed:
    every call of the series would fail, and the series, which keeps its
    app, could not be resumed on the right one."""
    try:
        modal.Function.from_name(app, "ruler").hydrate()
    except modal.exception.NotFoundError as error:
        raise SystemExit(f"{app} has no ruler deployed ({reason(error)}): deploy it, or name the app that has one "
                         "with --app; nothing was registered") from None


def refuse_failed_check(series: Series, settings: dict | None = None,
                        reports: dict[int, dict] | None = None) -> None:
    """Stops if a report the series keeps, or one of `reports`, fails the
    all-last dama rule's check (see `looks.dama_problem`), a late rule's
    (see `looks.late_problem`), the kept rules' (`looks.rules_problem`) or
    silent-last's (`looks.silent_problem`), by what the series was registered to play
    (`settings`, or its own): it is then not one network played twice but
    where the rule fired, which no other seed, and no seed spawned again,
    can mend, and none of its looks is read. The report stays kept, so a
    launcher run again stops here again, before it spawns anything."""
    problem = looks.failed_check(series.reports() if reports is None else reports,
                                 series.settings() if settings is None else settings)
    if problem:
        raise SystemExit(f"{series.tag}: {problem}. The series is invalid: none of its looks is read and no seed of "
                         f"it is spawned again; the report is kept in {series.folder}, and calls already spawned end "
                         "on their own")


def spawn_seed(modal, series: Series, settings: dict, seed: int) -> str:
    ruler = modal.Function.from_name(app_of(settings), "ruler")
    arguments = {name: settings[name] for name in CALLED}
    arguments.update({name: settings[name] for name in OPTIONAL if settings.get(name)})
    call = ruler.spawn(also=settings["also"] or "", seed=seed, tag=series.tag, **arguments)
    series.note(seed, call.object_id)
    say(f"{series.tag}: seed {seed} spawned as {call.object_id}")
    return call.object_id


def settle(modal, series: Series, settings: dict, seeds: list[int], heard: Heard | None = None) -> bool:
    """Spawns whatever of `seeds` has no call yet, keeps the reports of the
    calls that have finished, and spawns a failed seed again, at most
    `RESPAWNS` times; a call that waits or plays is waited for, as is one
    Modal could not be asked about, up to `heard`'s patience. True once
    every one of `seeds` has a report. Stops the series, spawning nothing
    more, on a report that fails the all-last dama rule's check (see
    `refuse_failed_check`) and on a call the app's ruler failed for an
    argument it does not take (`UNTAKEN`), which every call on that app
    would fail alike."""
    heard = heard or Heard()
    # First what the volume kept: a launcher started again after Modal let a
    # finished call's answer go would otherwise take it to have failed, and
    # pay for its seed twice.
    mirror(modal, series)
    refuse_failed_check(series, settings)
    reports = series.reports()
    calls = series.calls()
    for seed in seeds:
        if seed in reports:
            continue
        spawned = calls.get(seed, [])
        if not spawned:
            spawn_seed(modal, series, settings, seed)
            continue
        state, what = outcome(modal, spawned[-1])
        heard(f"{series.tag}: seed {seed}", state, call_id=spawned[-1], what=what)
        if state == "done":
            series.keep(what)
            refuse_failed_check(series, settings, {seed: what})
        elif state == "failed":
            untaken = UNTAKEN.search(what)
            if untaken:
                raise SystemExit(f"{series.tag}: seed {seed}'s call failed on an argument {app_of(settings)}'s code "
                                 f"does not take, {next(name for name in untaken.groups() if name)} ({what}): every "
                                 "call there fails alike, so none "
                                 "is spawned again. Deploy the app from a checkout that takes it and register the "
                                 "series under a new tag: run again, this one stops at the same failed calls, none of "
                                 "which played")
            if len(spawned) > RESPAWNS:
                raise SystemExit(f"{series.tag}: seed {seed} failed {len(spawned)} times, last: {what}")
            say(f"{series.tag}: seed {seed} failed ({what}); spawning it again")
            spawn_seed(modal, series, settings, seed)
    heard.queue("ruler", queue_of(modal, "ruler", app_of(settings)))
    mirror(modal, series)
    refuse_failed_check(series, settings)
    return all(seed in series.reports() for seed in seeds)


def differences_of(series: Series, settings: dict) -> dict[int, list[float]]:
    """Each seed's per-deal differences, by the comparison the series was
    registered with (see the module's notes), positive when its first
    player is the stronger."""
    reports = series.reports()
    if settings.get("against"):
        return looks.against_each(reports, series.beside(settings["against"]).reports())
    return {seed: looks.differences(report) for seed, report in reports.items()}


def challenger_name(settings: dict, which: str) -> str:
    """The first or the second challenger of a series as it is named where
    the series names its players: the checkpoint, said to average over the
    suits when it does and to follow the all-last dama rule or a late rule
    when it does, so one checkpoint played both ways reads as two."""
    name = settings["challenger" if which == "first" else "also"]
    return (name + (looks.AVERAGED if settings.get("average_suits") in (which, "both") else "")
            + (looks.RULED if settings.get("all_last_dama") in (which, "both") else "")
            + (looks.late_named(settings.get("late_rule") or "") if which == "first" else "")
            + (looks.RULES if settings.get("last_hand_rules") else ""))


def incumbent_name(settings: dict) -> str:
    """The incumbent of a series as it is named where the series names its
    players: said to follow the rules of the last hand when every player
    does."""
    return settings["incumbent"] + (looks.RULES if settings.get("last_hand_rules") else "")


def compared(series: Series, settings: dict) -> tuple[str, str]:
    """The two players a series' rule reads against each other."""
    if settings.get("also"):
        return challenger_name(settings, "first"), challenger_name(settings, "second")
    if settings.get("against"):
        return challenger_name(settings, "first"), names_of(series.beside(settings["against"]))[0]
    return challenger_name(settings, "first"), incumbent_name(settings)


def run_series(modal, series: Series, settings: dict, rule: looks.Design, poll: float = POLL) -> str:
    """Plays a registered series look by look until its rule stops it, and
    answers how it ended: "first", "second" or "level"."""
    order = rule.seeds
    names = compared(series, settings)
    heard = Heard("The call may still be playing, so its seed is not spawned again: run the same command "
                  "again to resume the series, which asks about the call again.")
    shown = 0
    while True:
        # Before any look is read: one read of an invalid series is one too
        # many, and so is one against an invalid series.
        refuse_failed_check(series, settings)
        if settings.get("against"):
            refuse_failed_check(series.beside(settings["against"]))
        taken, state = looks.read(rule, differences_of(series, settings))
        if len(taken) > shown:
            print(looks.describe(rule, taken, state, names), flush=True)
            shown = len(taken)
        if state != "waiting":
            return state
        wanted = order[: (len(taken) + 1) * rule.per_look]
        lacking = settings.get("against") and against_lacks(series, series.beside(settings["against"]), rule,
                                                            len(taken))
        if lacking:
            # Registration refuses such a series; this is one whose
            # reports went missing since.
            raise SystemExit(f"{series.tag}: {lacking}")
        try:
            ready = settle(modal, series, settings, wanted, heard)
        except unasked(modal) as error:
            say(f"{series.tag}: Modal could not be asked, or refused a launch for now "
                f"({type(error).__name__}); asking again")
            ready = False
        if not ready:
            time.sleep(poll)


def against_lacks(series: Series, against: Series, rule: looks.Design, taken: int) -> str | None:
    """Why the look after the `taken` looks of `series`, read against
    `against`, waits though every seed of its own is in, if it does: the
    seeds of it `against` holds no report for, which no call of `series`
    can bring."""
    wanted = rule.seeds[: (taken + 1) * rule.per_look]
    if not set(wanted) <= set(series.reports()):
        return None
    others = against.reports()
    missing = [str(seed) for seed in wanted if seed not in others]
    if not missing:
        return None
    return f"the seeds of look {taken + 1} are in, but {against.tag} holds no report for {', '.join(missing)}"


def keep_calls(modal, series: Series, lines: list[str]) -> tuple[int, list[str]]:
    """Keeps the reports of finished calls, a `seed<TAB>call id` line each,
    as `modal-duel-many.py` writes them, as the series' own: the old
    rulers' results otherwise last only as long as Modal keeps their calls,
    about a fortnight. Answers how many it kept, and the seeds it could
    not, with why."""
    series.folder.mkdir(parents=True, exist_ok=True)
    have = series.reports()
    kept, missing = 0, []
    for line in lines:
        parts = line.split()
        if len(parts) != 2 or int(parts[0]) in have:
            continue
        state, what = outcome(modal, parts[1])
        if state == "done":
            series.keep(what)
            kept += 1
        else:
            missing.append(f"seed {parts[0]}: {state}{f' ({what})' if what else ''}")
    return kept, missing


#: A checkpoint as a report names it, as the volume names it (kept in
#: `neural.looks`, which reads a folder's table without this module).
checkpoint_name = looks.checkpoint_name


def names_of(series: Series) -> tuple[str, str]:
    """The two players a series' reports set against each other: two
    challengers, or a challenger and its incumbent."""
    sample = next(iter(series.reports().values()), {})
    arms = sample.get("arms")
    if arms:
        return (checkpoint_name(arms[0].get("challenger", "the first")) + looks.averaged(arms[0])
                + looks.ruled(arms[0]),
                checkpoint_name(arms[1].get("challenger", "the second")) + looks.averaged(arms[1])
                + looks.ruled(arms[1]))
    return (checkpoint_name(sample.get("challenger", "the challenger")) + looks.averaged(sample)
            + looks.ruled(sample),
            checkpoint_name(sample.get("incumbent", "the incumbent"))
            + (looks.ruled(sample["incumbent_rules"]) if sample.get("incumbent_rules") else ""))


def moves(checkpoint: str) -> bool:
    """Whether a checkpoint so named is a run's latest or best, which its
    run replaces as it trains, by its name in the run or its path from the
    volume's root."""
    return checkpoint.removesuffix(".pt").rsplit("/", 1)[-1] in ("latest", "best")


def asking_problem(settings: dict) -> str | None:
    """Why a series cannot ask its players as `settings` say, if it cannot:
    found before anything is registered, where `modal_app.ruler` and
    `neural.ruler` would find it only in each call, failing every one."""
    if settings["questions"] != "fixed" and (settings["skip_forced"] or settings["preview_reach"]):
        # Each changes the batches a network is asked in, and with them the
        # last bits of answers, unless every batch has one size.
        return "--skip-forced and --preview-reach change answers unless the questions are fixed (--questions fixed)"
    if settings["questions"] == "fixed" and settings["rows"] <= 0:
        return "--rows must be a positive whole number"
    if settings["games"] <= 0:
        return "--games must be a positive whole number"
    for which, name in (("challenger", settings["challenger"]), ("incumbent", settings["incumbent"]),
                        ("--also", settings["also"])):
        if name and moves(name):
            # Each call finds the name again, so the seeds of a run that
            # trains meanwhile would play other generations under it.
            return (f"the {which} {name} is whichever generation holds that name when each call begins: name "
                    "the generation (history/gen-NNNNN)")
    if settings.get("average_suits") in ("second", "both") and not settings["also"]:
        return f"--average-suits {settings['average_suits']} names a second challenger: name it with --also"
    rule = settings.get("all_last_dama")
    if rule in ("second", "both") and not settings["also"]:
        return f"--all-last-dama {rule} names a second challenger: name it with --also"
    if rule and (settings["questions"] != "fixed" or not settings["preview_reach"]):
        # Asked by seating, a firing changes the batches the rest of its
        # seating is asked in; without the preview, a reach is told before
        # the rule has decided whether there is one.
        return "--all-last-dama needs --questions fixed and --preview-reach"
    if rule and settings["also"] != settings["challenger"]:
        # Its check reads every table the arms ended differently at as one
        # the rule fired at, which holds only of one network played twice.
        return "--all-last-dama compares a checkpoint with itself: --also must name the challenger as it is named"
    if rule and settings.get("average_suits") not in (None, "", "both"):
        return (f"--all-last-dama needs both arms asked alike, and --average-suits {settings['average_suits']} "
                "averages one of them: average both or neither")
    if rule and app_of(settings) == APP:
        return (f"--all-last-dama is played only on an app deployed from a checkout that holds it, never on "
                f"{APP}, which keeps the live code: deploy one under another name and name it with --app")
    late = settings.get("late_rule")
    if late in looks.PREMISE and not settings.get("last_hand_rules"):
        # As `neural.ruler` refuses it.
        return (f"--late-rule {late} presupposes {looks.PREMISE[late]}: it is measured as what it adds over the "
                "kept rules, with --last-hand-rules")
    if late and rule:
        return "--late-rule and --all-last-dama are two rules of the last hand: a series plays one"
    if late and (settings["questions"] != "fixed" or not settings["preview_reach"]):
        # As for --all-last-dama.
        return "--late-rule needs --questions fixed and --preview-reach"
    if late and settings["also"] != settings["challenger"]:
        return "--late-rule compares a checkpoint with itself: --also must name the challenger as it is named"
    if late and settings.get("average_suits") not in (None, "", "both"):
        return (f"--late-rule needs both arms asked alike, and --average-suits {settings['average_suits']} "
                "averages one of them: average both or neither")
    if late and app_of(settings) == APP:
        return (f"--late-rule is played only on an app deployed from a checkout that holds it, never on {APP}, "
                "which keeps the live code: deploy one under another name and name it with --app")
    if settings.get("last_hand_rules") and (rule or (late and late not in looks.PREMISE)):
        return ("--last-hand-rules plays both kept rules of the last hand for every player: it takes neither "
                f"--all-last-dama nor --late-rule {late or 'decline-last'}, which measure one rule against plain "
                "play")
    if settings.get("last_hand_rules") and (settings["questions"] != "fixed" or not settings["preview_reach"]):
        # As for --all-last-dama.
        return "--last-hand-rules needs --questions fixed and --preview-reach"
    if settings.get("last_hand_rules") and app_of(settings) == APP:
        return (f"--last-hand-rules is played only on an app deployed from a checkout that holds it, never on "
                f"{APP}, which keeps the live code: deploy one under another name and name it with --app")
    return None


def against_problem(settings: dict, rule: looks.Design, other: Series) -> str | None:
    """Why the series of `settings` cannot be read against `other` by `rule`,
    if it cannot: `other` must be a series of single rulers holding a report
    of as many deals for every seed the rule reads, each passing its rules'
    check, played against the same incumbent and asked the same way. A ruler asked in fixed rows plays other
    games than one asked by seating, whose games are the old duel's, so a
    folder never registered, an old ruler kept with `keep`, counts as asked
    by seating."""
    reports = other.reports()
    if not reports:
        return f"{other.folder} holds no reports"
    missing = [seed for seed in rule.seeds if seed not in reports]
    if missing:
        shown = ", ".join(str(seed) for seed in missing[:3]) + (", ..." if len(missing) > 3 else "")
        return (f"it holds {len(rule.seeds) - len(missing)} of the {len(rule.seeds)} seeds the rule reads "
                f"(not {shown}), and a look waits for every one of them")
    for seed in rule.seeds:
        if "arms" in reports[seed]:
            return "it is a series of paired rulers; a series is read against one of single rulers"
        if reports[seed].get("games_per_seat") != settings["games"]:
            return f"it played {reports[seed].get('games_per_seat')} deals at seed {seed}, not {settings['games']}"
    # A report of it that fails its rules' check makes it invalid, as its
    # own launcher and a reading against it find (see `refuse_failed_check`).
    problem = looks.failed_check(reports, other.settings())
    if problem:
        return problem
    # The table each was played at, as a reading against it checks it too
    # (see `reading`): the incumbent, its run, the asking and the rules of
    # the last hand. A folder never registered says so by its reports.
    return looks.unlike_problem({}, settings, reports, other.settings())


def plays_two(series: Series) -> bool:
    """Whether a series plays two challengers in every call: registered with
    `--also`, or, never registered, holding a paired call's report."""
    settings = series.settings()
    if settings:
        return bool(settings.get("also"))
    return any("arms" in report for report in series.reports().values())


def paired_problem(series: Series, against: Series) -> str | None:
    """Why `series` cannot be read against `against`, if one of them plays
    two challengers in every call: its reports hold each challenger's
    placements and none of their own, and it is read only as its first
    challenger against its second. Found from what the local folders hold:
    asked before the volume is, and again once a series only the volume
    held has been mirrored, before any report is compared."""
    if plays_two(series):
        return (f"{series.tag} plays two challengers in every call (--also) and is read only as the first "
                f"against the second; read it with `looks {series.tag}`, without --against")
    if plays_two(against):
        return (f"{against.tag} plays two challengers in every call (--also), and a series is read against "
                "one of single rulers, as a ruler kept with `keep` is")
    return None


def refuse_paired(series: Series, against: Series) -> None:
    """Stops with `paired_problem`'s reason, if there is one."""
    problem = paired_problem(series, against)
    if problem:
        raise SystemExit(f"{series.tag} cannot be read against {against.tag}: {problem}")


def what_of(settings: dict) -> str:
    """What a series compares, in words, as its rule records it."""
    first = challenger_name(settings, "first")
    if settings["also"]:
        pair = f"{first} against {challenger_name(settings, 'second')} at {incumbent_name(settings)}'s table"
    elif settings["against"]:
        pair = (f"{first} against the challenger of {settings['against']}, deal by deal, "
                f"both at {incumbent_name(settings)}'s table")
    else:
        pair = f"{first} against {incumbent_name(settings)}"
    return f"{pair}, questions {settings['questions']}"


def reading(modal, series: Series, against: Series | None = None) -> list[str]:
    """A series' looks so far, by its registered rule and the comparison it
    was registered with; with `against`, read instead against that series
    of single rulers on the same seeds, deal by deal (the first's edge less
    the second's), which is said when the rule was registered for another.
    A folder with no registered rule is read by the usual one, and says so.
    A series of two challengers a call is read only by its own comparison:
    read against another, or another against it, it is refused before any
    report is compared: before anything is mirrored when the local folders
    show it, and otherwise as soon as the reports of `against` are mirrored
    (see `paired_problem`). So is either series once a report of it fails
    the all-last dama rule's check or a late rule's (see
    `refuse_failed_check`), and a pair not played at one table: another
    incumbent, or its run's checkpoint of the same name, other asking,
    the rules of the last hand at one and not the other, or other deal
    counts (see `looks.table_problem`)."""
    path = series.folder / "design.json"
    lines = []
    if path.exists():
        rule = looks.Design.load(path)
    else:
        # Not registered, so it says when it was not.
        rule = replace(looks.design(), registered="")
        lines.append(f"no design at {path}: read by the usual rule, which was not registered for it")
    registered = series.settings().get("against", "")
    if against is None and registered:
        against = series.beside(registered)
    elif against is not None and path.exists() and against.tag != registered:
        lines.append(f"read against {against.tag}, a comparison {series.tag}'s rule was not registered for: "
                     "its looks did not decide when the series stopped")
    if against is not None:
        refuse_paired(series, against)
    reports = series.reports()
    refuse_failed_check(series)
    if against is not None:
        mirror(modal, against)
        # A series only the volume held shows what it plays once mirrored.
        refuse_paired(series, against)
        refuse_failed_check(against)
        # The two must have played at one table, as a series registered
        # against another is held to (see `against_problem`), before the
        # reading says they did.
        problem = looks.unlike_problem(reports, series.settings(), against.reports(), against.settings())
        if problem:
            raise SystemExit(f"{series.tag} cannot be read against {against.tag}: {problem}")
        by_seed = looks.against_each(reports, against.reports())
        names = (names_of(series)[0], names_of(against)[0])
        if against.tag != registered:
            # Said as read, not as the rule records the comparison it was registered for.
            questions = series.settings().get("questions")
            asked = f", questions {questions}" if questions else ""
            rule = replace(rule, what=f"{names[0]} against {names[1]} of {against.tag}, deal by deal, both at "
                                      f"{names_of(series)[1]}'s table{asked}")
    else:
        by_seed = {seed: looks.differences(report) for seed, report in reports.items()}
        names = names_of(series)
    taken, state = looks.read(rule, by_seed)
    lines.append(looks.describe(rule, taken, state, names))
    lacking = state == "waiting" and against is not None and against_lacks(series, against, rule, len(taken))
    if lacking:
        # Not waiting for anything this series' calls bring: the other's
        # reports are neither here nor on the volume, as a ruler kept with
        # `keep` in another folder is not.
        lines.append(f"{lacking}, here or on the volume")
    return lines


def wait_for(modal, call_ids: dict[str, str], poll: float = POLL, keep=None,
             functions: tuple[str, ...] = ()) -> dict[str, dict]:
    """The timing's reports of the calls named, once all have finished,
    each handed to `keep(name, report)` as its call finishes. A failure
    ends the wait with its reason, as does a call Modal could not be asked
    about for `PATIENCE` seconds in a row, and says how the timing goes on.
    What waits in Modal's queue is said for each of `functions`."""
    done: dict[str, dict] = {}
    heard = Heard("The call may still be playing, so it is not spawned again: run the same command again "
                  "to wait for it again.")
    while len(done) < len(call_ids):
        for name, call_id in call_ids.items():
            if name in done:
                continue
            state, what = outcome(modal, call_id)
            heard(name, state, call_id=call_id, what=what)
            if state == "done":
                done[name] = what
                if keep is not None:
                    keep(name, what)
                say(f"{name} finished")
            elif state == "failed":
                raise SystemExit(f"{name} ({call_id}) failed: {what}. Run the same command again to spawn it "
                                 "again: the calls that finished are kept, and the others are waited for")
        for function in functions:
            heard.queue(function, queue_of(modal, function))
        if len(done) < len(call_ids):
            time.sleep(poll)
    return done


def order(name: str) -> tuple[int, str]:
    """Where the timing prints a way of playing: the old duel, the seating
    ruler without graphs and with them, then the rest by name."""
    return (WAYS.index(name), "") if name in WAYS else (len(WAYS), name)


def speed_of(old: dict, report: dict) -> float:
    """How many times as fast as the old duel a way played; NaN if either
    was not timed."""
    seconds = report.get("play", {}).get("seconds")
    return old.get("play", {}).get("seconds", math.nan) / seconds if seconds else math.nan


def compare(reports: dict[str, dict]) -> list[str]:
    """What the timing says: each way's placement, play time and parts, how
    many deals each ruler placed as the old duel did, and how much faster,
    in the same order whichever call finished first; then the verdict."""
    old = reports[OLD]
    lines = []
    for name in sorted(reports, key=order):
        report = reports[name]
        play = report.get("play", {})
        n = len(report["by_deal"])
        # A ruler times its loading, graphs recorded before the first move
        # included; the old duel does not, so none is said for it rather
        # than nought.
        loading = f", loading {play['loading']:.0f} s" if "loading" in play else ""
        lines.append(f"{name:<24} placement {report['placement']:.4f} +- {report['standard_error']:.4f} over {n} "
                     f"deals; play {play.get('seconds', math.nan):.0f} s{loading}, "
                     f"{play.get('decisions_per_second') or 0:.0f} decisions a second")
        parts = play.get("parts", {})
        if parts:
            lines.append(" " * 25 + ", ".join(f"{part} {seconds:.0f}" for part, seconds in parts.items())
                         + f"; encoded aside {play.get('aside', 0):.0f}")
        if "graph_seconds" in play:
            # Recorded while playing, at each size asked often, so inside the
            # play's own time: at 1,000 deals perhaps hundreds a network.
            # Elsewhere `graphs` is only the switch it was asked with.
            lines.append(" " * 25 + f"{play['graphs']} graphs recorded in {play['graph_seconds']:.0f} s, "
                         f"{play.get('from_graphs', 0)} questions answered from them")
        if name != OLD:
            same = sum(1 for a, b in zip(old["by_deal"], report["by_deal"]) if a == b)
            lines.append(" " * 25 + f"the same placements as the old duel on {same} of {n} deals; "
                         f"{speed_of(old, report):.2f} times as fast")
    return lines + verdict(reports)


def verdict(reports: dict[str, dict]) -> list[str]:
    """Whether a seating ruler may continue a series measured the old way,
    and which: one that placed exactly as the old duel on every deal, the
    faster if both did. Without graphs the seating ruler asks the old
    duel's very batches, so one that changed games there did it by its
    arena or its weights cast once, which no graphs can undo; one that
    changed games only with graphs did it by its graphs."""
    old = reports[OLD]
    plain, graphed = reports.get(SEATING), reports.get(GRAPHED)
    if plain is None and graphed is None:
        return []
    if plain is not None and plain["by_deal"] != old["by_deal"]:
        return ["the seating ruler changed games without graphs: its arena or its weights cast once play otherwise "
                "than the old duel here, so no seating ruler may continue a series measured the old way"]
    lines = []
    if graphed is not None and graphed["by_deal"] != old["by_deal"]:
        if plain is None:
            lines.append("the seating ruler changed games with graphs, and with no call without them the arena "
                         "cannot be told from the graphs: it must not continue a series measured the old way")
        else:
            lines.append("the seating ruler changed games with graphs and not without: graphs at the sizes asked "
                         "turned answers here, so a series measured the old way is continued without --graphs")
    kept = [(speed_of(old, report), name) for name, report in ((SEATING, plain), (GRAPHED, graphed))
            if report is not None and report["by_deal"] == old["by_deal"]]
    timed = [(speed, name) for speed, name in kept if not math.isnan(speed)]
    if timed:
        # As fast either way, the ruler without graphs, which has less to go wrong.
        speed, name = max(timed, key=lambda item: (item[0], item[1] == SEATING))
        which = "the seating ruler " + ("with graphs" if name == GRAPHED else "without graphs")
        if speed >= 1.5:
            lines.append(f"{which} plays the old duel's games bit for bit, {speed:.2f} times as fast: keep it")
        else:
            lines.append(f"{which} plays the old duel's games bit for bit but only {speed:.2f} times as fast, "
                         "short of the 1.5 the roadmap asks")
    return lines


def timing_file(folder: Path, name: str) -> Path:
    """Where the timing keeps the report of one way of playing."""
    return folder / f"timing-{name.replace(',', '').replace(' ', '-')}.json"


def timing(modal, folder: Path, challenger: str, incumbent: str, run: str, seed: int, games: int,
           rows: int, poll: float = POLL) -> list[str]:
    """Spawns the four timing calls, or those not spawned yet for these
    arguments (`folder/timing-calls.json`, written as each is spawned, so a
    launch refused partway loses none of the calls before it), waits for
    them, keeps each report in the folder, whole or not at all, as its call
    finishes and answers the comparison. Run again, it spawns again exactly
    the ways whose call failed, and says so: a way whose report is kept has
    finished, whatever Modal still holds of its call, and a call that waits
    or plays is waited for. The failed calls are written down under
    `failed`. A kept report that cannot be read is said, and its call asked
    about again."""
    folder.mkdir(parents=True, exist_ok=True)
    kept = folder / "timing-calls.json"
    arguments = {"challenger": challenger, "incumbent": incumbent, "run": run, "seed": seed, "games": games,
                 "rows": rows}
    saved = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else {"arguments": arguments, "calls": {}}
    if saved["arguments"] != arguments:
        raise SystemExit(f"{kept} holds the calls spawned for {saved['arguments']}: name another folder")

    def note() -> None:
        write_whole(kept, json.dumps(saved, indent=1) + "\n")

    def keep(name: str, report: dict) -> None:
        write_whole(timing_file(folder, name), json.dumps(report, indent=1))

    def kept_report(name: str) -> dict | None:
        """The report kept for a way of playing, if one can be read. One
        cut short, as a report written in place could be, is said, and
        its call is asked about below as if none were kept."""
        path = timing_file(folder, name)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:  # cut short, or not text at all
            say(f"{name}: its report {path.name} could not be read ({reason(error)}); asking about its call again")
            return None

    found = {name: kept_report(name) for name in saved["calls"]}
    reports = {name: report for name, report in found.items() if report is not None}
    # The calls an earlier run spawned and left unfinished, each asked about
    # once: a failure is known only by asking, and may have come after that
    # run stopped. A failed call is set aside, and its way spawned below as
    # one never spawned.
    for name, call_id in list(saved["calls"].items()):
        if name in reports:
            continue
        state, what = outcome(modal, call_id)
        if state == "done":
            keep(name, what)
            reports[name] = what
        elif state == "failed":
            say(f"{name} ({call_id}) failed: {what}; spawning it again")
            saved.setdefault("failed", {}).setdefault(name, []).append(call_id)
            del saved["calls"][name]
            note()
    common = dict(challenger=challenger, incumbent=incumbent, games=games, seed=seed, run=run)
    ways = {
        # 48 GiB, as the published rulers' launcher asks: a fusion's duel died
        # of signal 9 at the function's own 32 once in twenty calls.
        OLD: ("duel", {"memory": 49152}, {}),
        # The old duel's very batches, without graphs and with graphs at the
        # sizes asked: either should keep the old duel's games, and the two
        # tell which of the arena and the graphs changed them if one did not.
        SEATING: ("ruler", {}, {"questions": "seating"}),
        GRAPHED: ("ruler", {}, {"questions": "seating", "graphs": True}),
        f"ruler, fixed {rows}": ("ruler", {}, {"questions": "fixed", "rows": rows, "graphs": True,
                                               "skip_forced": True, "preview_reach": True}),
    }
    for name, (function, options, asked) in ways.items():
        if name in saved["calls"]:
            continue
        # A report left from a call no longer written down would otherwise
        # be read, run again, as this call's.
        timing_file(folder, name).unlink(missing_ok=True)
        spawner = modal.Function.from_name(APP, function)
        if options:
            spawner = spawner.with_options(**options)
        try:
            call = spawner.spawn(timing=True, **common, **asked)
        except unasked(modal) as error:
            raise SystemExit(f"Modal could not be asked, or refused a launch for now ({type(error).__name__}): "
                             f"the {len(saved['calls'])} calls spawned before it are kept in {kept}; "
                             "run the same command again later to spawn the rest") from None
        saved["calls"][name] = call.object_id
        note()
        say(f"spawned {name} as {saved['calls'][name]}")
    unfinished = {name: call_id for name, call_id in saved["calls"].items() if name not in reports}
    # The old duel, spawned with options, is a function apart that Modal's count of the duel leaves out.
    reports.update(wait_for(modal, unfinished, poll, keep, functions=("ruler",)))
    return compare(reports)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    play = commands.add_parser("series", help="register a series and play it look by look")
    play.add_argument("tag")
    play.add_argument("challenger")
    play.add_argument("incumbent")
    second = play.add_mutually_exclusive_group()
    second.add_argument("--also", default="",
                        help="a second challenger on the same deals in every call; the rule reads the two "
                             "challengers against each other")
    second.add_argument("--against", default="",
                        help="the tag of a series of single rulers on the same seeds, kept beside this one "
                             "(an old ruler kept with keep, say); the rule reads the challenger against its "
                             "challenger, deal by deal")
    play.add_argument("--expected", type=float, default=None,
                      help="the effect looked for; 0.006 or less is read over forty seeds")
    play.add_argument("--first-seed", type=int, default=looks.FIRST_SEED)
    play.add_argument("--games", type=int, default=1000)
    play.add_argument("--questions", choices=("seating", "fixed"), default="seating")
    play.add_argument("--rows", type=int, default=256)
    play.add_argument("--graphs", action="store_true")
    play.add_argument("--skip-forced", action="store_true")
    play.add_argument("--preview-reach", action="store_true")
    play.add_argument("--average-suits", choices=("first", "second", "both"), default="",
                      help="the challengers that ask the questions they hesitate over of the game with "
                           "characters and circles renamed too, and play the mean of the two answers")
    play.add_argument("--all-last-dama", choices=("first", "second", "both"), default="",
                      help="the challengers that leave the last hand's riichi undeclared where its tile keeps "
                           "them first through every win; played only on an app named with --app")
    play.add_argument("--late-rule", choices=tuple(looks.LATE), default="",
                      help="the late rule of the last hand the first challenger follows, the second, its own "
                           "checkpoint, playing without it (see neural.late_rules); played only on an app named "
                           "with --app; silent-last only with --last-hand-rules")
    play.add_argument("--last-hand-rules", action="store_true",
                      help="every player at the table, each challenger and the incumbent, follows both kept rules "
                           "of the last hand as the site plays them: decline-last, then all-last dama; played only "
                           "on an app named with --app, with --questions fixed and --preview-reach, and with no "
                           "--late-rule but silent-last")
    play.add_argument("--app", default=APP,
                      help=f"the deployed app whose ruler the calls are spawned on; {APP}, the live app, unless "
                           "another is named, which the series then keeps")
    play.add_argument("--looks", type=int, default=None,
                      help="how many looks the rule takes, in place of the usual four")
    play.add_argument("--per-look", type=int, default=None,
                      help="how many seeds a look covers, in place of the usual five, or ten for a small effect")
    play.add_argument("--bound", type=float, default=0.0,
                      help="the |z| a look must pass to stop the series, in place of Pocock's for the looks")
    play.add_argument("--run", default="w1012-run")
    play.add_argument("--local", type=Path, required=True, help=LOCAL)
    read = commands.add_parser("looks", help="mirror a series' reports and read its looks")
    read.add_argument("tag")
    read.add_argument("--against", default=None,
                      help="a second series of single rulers on the same seeds, in place of the comparison "
                           "the series was registered with")
    read.add_argument("--local", type=Path, required=True, help=LOCAL)
    clock = commands.add_parser("timing", help="the old duel against the ruler, one call each way")
    clock.add_argument("challenger")
    clock.add_argument("incumbent")
    clock.add_argument("--run", default="w1012-run")
    clock.add_argument("--seed", type=int, default=looks.FIRST_SEED)
    clock.add_argument("--games", type=int, default=1000)
    clock.add_argument("--rows", type=int, default=256)
    clock.add_argument("--local", type=Path, required=True, help="where the four reports are kept")
    hold = commands.add_parser("keep", help="keep an old ruler's finished calls as a series' reports")
    hold.add_argument("tag")
    hold.add_argument("calls", type=Path, help="its call file, a seed and a call id a line")
    hold.add_argument("--local", type=Path, required=True, help=LOCAL)
    args = parser.parse_args()

    # Refused before the client is asked or any folder is made.
    for tag in (getattr(args, "tag", None), getattr(args, "against", None)):
        if tag and not TAG.fullmatch(tag):
            parser.error(f"{tag!r} is not a tag: one folder name of letters, digits, '_', '.' and '-', "
                         "beginning with a letter or digit, as the volume takes")
    if args.command == "series":
        settings = {name: getattr(args, name) for name in SERIES}
        settings.update({name: getattr(args, name) for name in OPTIONAL if getattr(args, name)})
        if not args.app:
            parser.error("--app names a deployed app")
        if args.app != APP:
            # Kept only where it is not the live app, so that a series
            # registered before there was a choice resumes as it was.
            settings["app"] = args.app
        problem = asking_problem(settings)
        if problem:
            parser.error(problem)
        for name in ("looks", "per_look"):
            if getattr(args, name) is not None and getattr(args, name) <= 0:
                parser.error(f"--{name.replace('_', '-')} must be a positive whole number")
        if args.bound < 0:
            parser.error("--bound is a size of z, nought for Pocock's")
    if args.command == "looks" and args.against:
        # As `reading` refuses it, but before the series is mirrored.
        refuse_paired(Series(args.local / args.tag), Series(args.local / args.against))

    import modal

    if args.command == "timing":
        for line in timing(modal, args.local, args.challenger, args.incumbent, args.run, args.seed, args.games,
                           args.rows):
            print(line)
        return
    series = Series(args.local / args.tag)
    if args.command == "keep":
        kept, missing = keep_calls(modal, series, args.calls.read_text(encoding="utf-8").splitlines())
        say(f"{series.tag}: kept {kept} reports, {len(series.reports())} in all")
        for line in missing:
            print(f"  not kept: {line}")
        sys.exit(1 if missing else 0)
    if args.command == "looks":
        say(f"{mirror(modal, series)} new reports from the volume")
        for line in reading(modal, series, series.beside(args.against) if args.against else None):
            print(line)
        return
    rule = looks.design(args.expected, what_of(settings), args.first_seed, looks=args.looks,
                        per_look=args.per_look, bound=args.bound)
    require_ruler(modal, app_of(settings))
    # The tag's registration and reports from the volume, before anything is
    # registered: registered from another folder, the series is registered
    # again only as it was, and reports with no registration may have been
    # played for anything.
    mirror(modal, series)
    if not series.settings() and series.reports():
        raise SystemExit(f"{series.tag} holds {len(series.reports())} reports, here or on the volume, and no "
                         "registration of what they played: register a new tag")
    if args.against:
        other = series.beside(args.against)
        mirror(modal, other)
        problem = against_problem(settings, rule, other)
        if problem:
            raise SystemExit(f"{series.tag} cannot be read against {other.tag}: {problem}")
    rule = series.register(settings, rule)
    upload(modal, series)
    state = run_series(modal, series, settings, rule)
    say(f"{series.tag}: {state}")
    sys.exit(0)


if __name__ == "__main__":
    main()
