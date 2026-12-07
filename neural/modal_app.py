"""Self-play training on Modal.

The desktop card runs the learning step at about a tenth of its arithmetic:
the same generation took 481 milliseconds a step one round and 825 the
next, because the process runs at lowest priority on a machine whose
terminal holds half the cores. Nothing in the loop is wrong; the machine
is. This runs the same loop on a container that has the card to itself.

The image builds two Rust extensions from source: our rules engine, which
plays the games, and Mortal's, vendored, whose encoder is what the network
sees. Self-play is those two, and both must match the checkpoint exactly.

    modal deploy neural/modal_app.py
    modal run neural/modal_app.py::smoke
    modal run --detach neural/modal_app.py --generations 40

The last runs `main`, the app's local entrypoint, which trains the default
run by `train` with its other options at their defaults. `modal run` builds
its options from a function's type hints and has none for a list, so
`modal run ...::train`, and the same for the other trainers and the two
pre-tests, stops before anything is launched ("Parameter `opponents` has
unparseable annotation"). Those are called from Python once the app is
deployed, `modal.Function.from_name("mahjong-train", "train").spawn(...)`
with any of their options, as the launchers do. A call made either way is
not retried unless it asks to be (see `TRAINER`).

Runs live side by side on the volume, each in its own directory: `w1012-run`
is the lineage that sees Mortal's planes, and `w320-run` the retired one
that saw the engine's, whose checkpoints read an encoding of those planes
the engine no longer writes and are refused on loading (see
`model.require_engine_observation`). Every function takes the run it works
in, and a checkpoint from another run can be named by its path from the
volume's root, so one lineage can be duelled against another, or against
the published Mortal in `zoo`, and seat it as an opponent.

The run directory lives on the container's own disk, because the replay
ring is a few gigabytes a round and a network volume is the wrong place
for it. Only the checkpoints and the log go to the volume, after every
generation, so a container that is preempted costs one generation.
"""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from neural.training_safety import training_control_arguments
from neural.checkpoints import (
    copy_checkpoint, publish_training_snapshot, staging_file, validate_checkpoint,
)
from neural.cloud_runs import workspace, validate_run, managed_process
from neural.cloud_requests import (
    RULE_CHECK_EXIT, RULE_CHECK_FILE, placement_arguments, round_arguments, rule_arguments,
    validate_cloud_request, stage_opponents,
)

HERE = Path(__file__).parent.parent

# The image is built with the tools CI tests, never with whatever is newest:
# Modal keeps every layer it has built, so open pins held the versions of the
# first build until some rebuild took releases no test had run. The toolchain
# is the one the workflows install. numpy, maturin and PyTorch's own
# dependencies are at the pins of CI's constraints.txt, which Dependabot keeps
# current for both, so a change there rebuilds this image at its next deploy.
# PyTorch is pinned here and in that action, which takes its CPU build.
RUST_TOOLCHAIN = "1.98.1"
TORCH = "torch==2.8.0"
PINS = HERE / ".github" / "actions" / "python-engines" / "constraints.txt"

# Debian with a Rust toolchain, because the engines are compiled and the
# wheels have to be built for the container's own libc.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "pkg-config", "git")
    .run_commands(
        "curl https://sh.rustup.rs -sSf | sh -s -- -y "
        f"--default-toolchain {RUST_TOOLCHAIN} --profile minimal"
    )
    .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin"})
    .add_local_file(PINS, "/src/constraints.txt", copy=True)
    .pip_install(TORCH, "numpy", "maturin", extra_options="-c /src/constraints.txt")
    # The sources the wheels are built from, and the training package itself.
    .add_local_dir(HERE / "engine", "/src/engine", copy=True, ignore=["**/target", "**/pkg"])
    .add_local_file(HERE / "Cargo.toml", "/src/Cargo.toml", copy=True)
    .add_local_file(HERE / "Cargo.lock", "/src/Cargo.lock", copy=True)
    .run_commands(
        # --locked, as CI builds them: a lockfile that no longer matches its
        # Cargo.toml fails the build instead of being re-resolved to newer
        # crates.
        "cd /src/engine/riichi-py && maturin build --release --locked --out /src/wheels",
        # Mortal's engine, its own workspace and its own PyO3; see
        # engine/libriichi/NOTICE.md.
        "cd /src/engine/libriichi && maturin build --release --locked --out /src/wheels",
        "pip install /src/wheels/*.whl",
    )
    # The training code last, so editing it does not rebuild the engines.
    .add_local_dir(HERE / "neural", "/src/neural", copy=True, ignore=["**/__pycache__"])
    .env({"PYTHONPATH": "/src", "PYTHONUNBUFFERED": "1"})
)

app = modal.App("mahjong-train", image=image)
volume = modal.Volume.from_name("mahjong-train", create_if_missing=True)
VOLUME = Path("/vol")
# The lineage that sees Mortal's planes, trained from September 2026.
DEFAULT_RUN = "w1012-run"


def _checkpoint(run: str, name: str) -> Path:
    """Where a checkpoint named by a caller is on the volume: in the run's
    own directory, or, named by its path from the volume's root, in
    another run's, so `zoo/mortal_298k` reaches across lineages."""
    # Named with or without the suffix: the launchers that predate the
    # runs living side by side say "latest.pt", and a name that resolved to
    # nothing could not resume the run (see `_resume_source`).
    validate_run(run)
    # A leading slash is absolute on the volume whatever the host thinks
    # of it: `Path` on Windows calls "/tmp/other" relative.
    if (not isinstance(name, str) or not name or "\\" in name
            or name.startswith("/") or Path(name).is_absolute()
            or ".." in Path(name).parts):
        raise ValueError("checkpoint must be a relative path within the volume")
    name = name.removesuffix(".pt")
    own = VOLUME / run / f"{name}.pt"
    if own.exists():
        return own
    return VOLUME / f"{name}.pt"


#: What a trainer's publications leave in a run. A run holding any of them is
#: never started afresh (see `_resume_source`). An old lineage's best or
#: reference set aside (`best-before-g40.pt`, see `_set_aside`) is not among
#: them: no publication writes to that name, so a fresh start beside it
#: loses nothing.
RUN_STATE = ("latest.pt", "generation.txt", "log.jsonl", "best.pt", "reference.pt", "history")


def _resume_source(run: str, resume: str) -> Path:
    """The checkpoint a trainer's block resumes from, found as `_checkpoint`
    finds it, so it may be another run's: a block can start a run from
    another lineage. When the name finds nothing the trainer starts a new
    one, from a fresh network, the published Mortal or a join, and that is
    refused in a run that already holds anything a trainer published
    (`RUN_STATE`), its latest.pt or not. There the new lineage's first
    publication overwrote the run's latest, best, reference, log and
    generation marker, and its archives as it reached them, which nothing
    can bring back, and every retry of the call did it again; a typo was
    enough, or a generation that was never archived, as only every tenth
    is, or a run whose latest.pt alone had been lost."""
    source = _checkpoint(run, resume)
    if not source.exists():
        held = [name for name in RUN_STATE if (VOLUME / run / name).exists()]
        if held:
            raise FileNotFoundError(
                f"no checkpoint {resume!r} to resume from, in {VOLUME / run} or at {source}, and "
                f"{run} already holds {', '.join(held)}, which a fresh start would overwrite: name a "
                "checkpoint that exists, or a new run to start afresh"
            )
    return source


#: What a trainer's call writes in its run with its first publication: the
#: call, and what it resumed from (see `_resume_of_call`).
CALL_MARKER = "call.json"


def _current_call() -> str | None:
    """The Modal call this container is running, which every attempt Modal
    makes of it shares, or None outside one."""
    asking = getattr(modal, "current_function_call_id", None)
    return asking() if asking is not None else None


def _resume_of_call(run: str, resume: str) -> tuple[Path, dict | None]:
    """The checkpoint a trainer's block resumes from, and the marker its
    first publication writes (None when there is no call to name).

    Modal starts a preempted call again on the same input, and a retry keeps
    it too, so every attempt is handed the same `resume`. Resolved again, a
    `resume` other than "latest" (an archive, the run's best, another run's
    checkpoint, or a name that found nothing and started afresh) took the
    attempt back to that start: the log was cut back to it and the next
    publication replaced the latest, generation.txt and the archives the
    attempt before had published, and a block that needed more than one
    call's time from its start could never finish. So the first publication
    of a call writes `CALL_MARKER` in the run, naming the call and the source
    it resumed from, and an attempt that finds the marker naming its own call
    goes on from the run's latest.pt, which that call published."""
    call = _current_call()
    if call is not None:
        try:
            marked = json.loads((VOLUME / run / CALL_MARKER).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            marked = {}
        latest = VOLUME / run / "latest.pt"
        if isinstance(marked, dict) and marked.get("call") == call and latest.exists():
            print(f"this call published to {run} before it was started again: resuming from its latest.pt, "
                  f"not from {resume!r} again", flush=True)
            return latest, None
    source = _resume_source(run, resume)
    if call is None:
        return source, None
    return source, {"call": call, "resume": resume, "source": str(source) if source.exists() else None}


class AnotherWriter(RuntimeError):
    """Another call published to the run a trainer's call publishes to,
    after this call last saw it (see `_publish`)."""


def _run_state(run: str) -> tuple[str | None, str | None]:
    """What says who last published to a run: its `generation.txt`, and the
    call its `CALL_MARKER` names (None for either it does not hold)."""
    folder = VOLUME / run
    try:
        generation = (folder / "generation.txt").read_text(encoding="utf-8").strip()
    except OSError:
        generation = None
    try:
        marked = json.loads((folder / CALL_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        marked = None
    return generation, marked.get("call") if isinstance(marked, dict) else None


def _set_aside(saved: Path, resumed_at: int) -> None:
    """Moves an old lineage's best.pt or reference.pt out of the names the
    run's own lineage is read by, to `<stem>-before-g<resumed_at>.pt` in the
    same folder (`best-before-g40.pt`), `resumed_at` being the generation
    the new lineage's block started from; `-2`, `-3`, ... are added to a
    name already taken, so nothing is ever replaced. A best is a copy of
    whichever generation measured best, and only every tenth generation is
    archived, so deleting it could lose the only copy of that network. The
    file kept can be duelled or resumed from by its name, as any product in
    the run's folder can, and counts as another lineage there (see
    `_same_lineage`)."""
    if not saved.exists():
        return
    stem = f"{saved.stem}-before-g{resumed_at}"
    kept, count = saved.with_name(f"{stem}.pt"), 1
    while kept.exists():
        count += 1
        kept = saved.with_name(f"{stem}-{count}.pt")
    os.rename(saved, kept)
    print(f"the old lineage's {saved.name} set aside as {saved.parent.name}/{kept.name}", flush=True)


def _publish(run: Path, generation: int, target_run: str, resumed_at: int,
             published: dict[str, tuple[int, int, int]], marker: dict | None = None,
             *, new_lineage: bool = False, held: dict | None = None) -> int:
    """Publish only copied, fully validated checkpoints of completed
    generations. `resumed_at` is the generation the block resumed from:
    archives past it belong to this timeline (see
    `publish_training_snapshot`). `published` is what this call has
    published of the run's best and reference so far, one mapping for the
    whole call, so that neither is copied again until it changes. `marker`,
    when given, is written as the run's `CALL_MARKER` after the checkpoints
    and committed with them (see `_resume_of_call`).

    `new_lineage` is for a block that did not resume from the run's own
    lineage (see `_same_lineage`), so carried none of its best or
    reference: the run's best.pt and reference.pt that the block's
    workspace does not hold are the old lineage's and are set aside under
    names of their own (see `_set_aside`). Left there, the run's best
    stayed the old lineage's network, and the next block, resumed from the
    run's own latest, carried the old reference in and was leashed to the
    old lineage's start.

    `held`, when given, holds under "state" what `_run_state` said of the
    run when this call resolved its resume, or after its own last
    publication, and is brought up to date here. Nothing keeps a run to one
    writer: Modal runs one container of a trainer at a time only for one
    set of options, and a launcher gives every run options of its own, so
    a second call on a run that is training (a `modal run` by hand, a
    bench, another launcher) got a container of its own, and the two
    published over each other every generation, the latest alternating
    between two timelines and the log keeping the last committer's. So
    the volume is reloaded before each publication, and a run that another
    call has published to since raises `AnotherWriter` and publishes
    nothing: whichever of two calls finds the other's publication first
    stops, and the run goes on as one timeline."""
    validate_run(target_run)
    if held is not None:
        try:
            volume.reload()
        except Exception as error:  # noqa: BLE001
            # The check is a safeguard and must never cost a publication:
            # an open file, a connection that failed or any other error of
            # the request leaves the container seeing the run as it last
            # saw it, after its own last publication's commit, so the
            # check below passes and the generation is published as before.
            print(f"the volume could not be reloaded before publishing ({type(error).__name__}: {error}); "
                  "another writer would not be seen", flush=True)
        found = _run_state(target_run)
        if found != held["state"]:
            raise AnotherWriter(
                f"another call published to {target_run} while this one trained: its generation.txt says "
                f"{found[0]} and its marker names call {found[1]}, where this call last saw {held['state'][0]} "
                f"and {held['state'][1]}; this call's generation {generation} was not published"
            )
    actual = publish_training_snapshot(run, VOLUME / target_run, generation, resumed_at,
                                       published=published)
    if new_lineage:
        for name in ("best.pt", "reference.pt"):
            if not (run / name).exists():
                _set_aside(VOLUME / target_run / name, resumed_at)
    if marker is not None:
        written = VOLUME / target_run / CALL_MARKER
        with staging_file(written) as staged:
            staged.write_text(json.dumps(marker, indent=1) + "\n", encoding="utf-8")
            os.replace(staged, written)
    volume.commit()
    if held is not None:
        held["state"] = (str(actual), marker["call"] if marker is not None else held["state"][1])
    return actual


def _same_lineage(run: str, source: Path) -> bool:
    """Whether a checkpoint a block resumes from is the run's own: its
    latest, best or reference, or one of its archives under `history/`.
    Resuming from anything else starts another lineage, which must not
    inherit the run's log, best or leash: another run's checkpoint, and a
    distillation's or a re-heading's product kept in the run's folder too
    (`<run>/<name>.pt`), which no generation of the run's log describes."""
    own = VOLUME / run
    return ((source.parent == own and source.name in ("latest.pt", "best.pt", "reference.pt"))
            or source.is_relative_to(own / "history"))


def _carry_log(run: str, where: Path, generation: int) -> None:
    """The run's log into the workspace, so the block appends to it, cut
    after the records of the generation it resumes from. A record past it
    belongs to the timeline a resume from the run's history abandons, or
    to a generation that finished after the checkpoint was copied, and the
    block is about to write that generation's record again."""
    history = VOLUME / run / "log.jsonl"
    if not history.exists():
        return
    kept, dropped = [], 0
    for line in history.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            done = int(record.get("checkpoint_generation", record["generation"] + 1))
        except (ValueError, TypeError, KeyError, AttributeError):
            done = None
        if done is not None and done <= generation:
            kept.append(line + "\n")
        elif line.strip():
            dropped += 1
    (where / "log.jsonl").write_text("".join(kept), encoding="utf-8")
    if dropped:
        print(f"the log carried stops at generation {generation}: {dropped} later "
              "records left behind", flush=True)


def _carry(run: str, source: Path, where: Path, *, leashed: bool = False) -> int:
    """The checkpoint a block resumes from, into its workspace as its
    `latest.pt`, and its generation. When the checkpoint is the run's own,
    the rest of what the block continues comes too: the run's best, its
    log cut at that generation, and, for a leashed trainer, the policy the
    run is leashed to. A start from another lineage inherits none of it:
    not the run's baseline, its record or its leash, and its publications
    set the old lineage's best and reference aside in the run (see
    `_publish`)."""
    generation = copy_checkpoint(source, where / "latest.pt", require_generation=True)
    if _same_lineage(run, source):
        for name in ("best.pt", "reference.pt") if leashed else ("best.pt",):
            saved = VOLUME / run / name
            if saved.exists():
                copy_checkpoint(saved, where / name)
        # Carried so a resumed run appends to its record rather than
        # starting a fresh one every container.
        _carry_log(run, where, generation)
    return generation


def _generation_of(checkpoint: Path) -> int:
    """Missing starts at zero; an unreadable existing checkpoint is an error."""
    if not checkpoint.exists():
        return 0
    return validate_checkpoint(checkpoint, require_generation=True)


def _generation_or_zoo(checkpoint: Path) -> str:
    """A generation to print beside a player at a table. A player from the
    zoo -- a published Mortal -- has none, and a table is not a promotion:
    the file is checked, and it is described rather than refused."""
    generation = validate_checkpoint(checkpoint, require_generation=False)
    return str(generation) if generation is not None else "none (a player from the zoo)"


# Processors for the three trainers. Self-play, not the card, is the long
# pole, and it is bound by their number: the engine and Mortal's encoder
# spread a step's decisions over all of them, and the encoder's efficiency
# lookahead cost about two milliseconds a decision on one of them (since
# October 2026 its shanten checks are incremental, 2.2 times as fast in the
# trainer's own calls, so about 0.9 there; the planes are unchanged). With sixteen,
# the first block of Mortal's fine-tuning spent 242 of a generation's 390
# seconds playing. Sixteen is the figure measured on 6 September with the
# engine's own planes, when thirty-two made self-play slower, 93 seconds
# against 78 a round of 1024 tables, and processors are billed whether or
# not the engine can use them. Thirty-two against sixteen has not been
# measured again on Mortal's planes.
TRAINER_CPUS = 16

# The longest one call of a trainer may run. Modal ends it there, in the
# middle of a generation if one is under way, and a retry, where the caller
# asked for retries, starts again from the last checkpoint published, the
# partial generation lost.
TRAINER_TIMEOUT = 24 * 60 * 60
# What is kept in hand when a trainer is stopped ahead of the timeout (see
# `_run_trainer`): a generation can run longer than the one before it, by
# a slower mode or by a measurement, and stopping the trainer and saving
# the compiler cache take a while themselves.
TRAINER_SPARE = 10 * 60

# What the three trainers run on, one container at a time for each set of
# options a caller asks for (so not one a run: see `_publish`): an L40S, and
# no other card without the owner's word (19 October 2026). Self-play, on the
# processors, is most of a generation, and an L40S played one in 9.5 minutes
# against an H100's 9.0 for half the card's price. A card asked for at the
# call (`with_options`) still wins, as a benchmark of another card does.
# No retries are declared here: Modal hands a failed call back to its caller
# unless the call asked for retries (`with_options(retries=...)`, as the
# long-run watcher's do), and only a preempted container is started again
# on the same input whatever the call asked for. A call launched without
# retries that fails, or stops before its timeout, ends there.
#
# That is meant, and was looked at again in November 2026 when the owner left
# it to be decided. Retries declared here would start every failed call again
# on the card, watched or not, at the owner's cost and with its first error
# out of sight. Nor is a retry a repair: on 24 October 2026 the ten retries a
# call had asked for all ran in the one container where an import of torch
# had broken, each failing on the half-imported module, and the watcher's
# next call, in a fresh container, ran. A caller that means a block to go on
# says so at the call, and `test_cards` holds every function of the app to
# declaring none.
TRAINER = dict(
    gpu="L40S",
    cpu=TRAINER_CPUS,
    memory=98304,
    timeout=TRAINER_TIMEOUT,
    volumes={str(VOLUME): volume},
    max_containers=1,
)


class StoppedBeforeTimeout(RuntimeError):
    """A trainer stopped on purpose between two generations, because the
    next would not have finished before the call's timeout. Raised so that
    the call fails and the retries its caller asked for start it again at
    once, in a fresh container, from the checkpoint just published: a call
    that returned instead would simply have ended, and nothing would start
    it again. A call launched without retries (see `TRAINER`) ends here."""


LOCAL_CACHE = Path("/tmp/inductor-cache")
SHARED_CACHE = VOLUME / "inductor-cache"
#: How many files a container seeding its cache copies from the volume at
#: once. Each is a round trip to the volume, and the cache holds tens of
#: thousands, mostly kernels of a few kilobytes: one at a time, 89,442
#: files (4 GB) took about an hour on 20 October 2026, longer than
#: compiling every graph again.
SEED_THREADS = 64
#: The files of the local cache the volume holds too, by their paths within
#: it, with the size and modification time each had when it was seeded from
#: the volume or saved to it: what a save need not copy again.
_ON_VOLUME: dict[str, tuple[int, int]] = {}


def _cache_files() -> dict[str, tuple[int, int]]:
    """Every file of the local cache, by its path within it, with its size
    and modification time."""
    found = {}
    for folder, _folders, names in os.walk(LOCAL_CACHE):
        for name in names:
            path = Path(folder) / name
            try:
                stat = path.stat()
            except OSError:
                continue  # gone while we looked, as a lock file goes
            found[path.relative_to(LOCAL_CACHE).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return found


def _seed_cache() -> Path:
    """The local compiler cache, filled from the volume's copy once."""
    if not LOCAL_CACHE.exists():
        LOCAL_CACHE.mkdir(parents=True, exist_ok=True)
        if SHARED_CACHE.exists():
            began = time.time()
            try:
                copied, failed = _copy_tree(SHARED_CACHE, LOCAL_CACHE)
                print(f"compiler cache seeded from the volume: {copied} files in {time.time() - began:.0f}s"
                      + (f"; {len(failed)} not copied, first {failed[0]}" if failed else ""), flush=True)
            except OSError as error:
                print(f"compiler cache not seeded: {error}", flush=True)
        # What came from the volume need not go back to it.
        _ON_VOLUME.update(_cache_files())
    return LOCAL_CACHE


def _copy_tree(source: Path, target: Path, threads: int = SEED_THREADS) -> tuple[int, list[str]]:
    """Copies the tree `source` into `target` on `threads` threads: its
    folders listed a level at a time, then its files, each whole or not at
    all. Without the hidden copies a save left behind when its container
    died in the middle of one (see `_save_cache`): the graph cache of the
    torch this image installs reads every file in a graph's folder,
    whatever its name. Answers how many files it copied, and why each of
    the others, or a folder that could not be listed, was not."""
    files: list[str] = []
    failed: list[str] = []
    with ThreadPoolExecutor(threads) as pool:
        level = [""]
        while level:
            listed = list(pool.map(lambda folder: (folder, _listing(source / folder)), level))
            level = []
            for folder, entries in listed:
                if isinstance(entries, str):
                    failed.append(entries)
                    continue
                (target / folder).mkdir(parents=True, exist_ok=True)
                for entry in entries:
                    name = f"{folder}/{entry.name}" if folder else entry.name
                    if entry.is_dir(follow_symlinks=False):
                        level.append(name)
                    elif not fnmatch.fnmatch(entry.name, ".*.partial"):
                        files.append(name)
        copies = list(pool.map(lambda name: _copy_file(source / name, target / name), files))
    failed += [why for why in copies if why]
    return copies.count(""), failed


def _listing(folder: Path) -> list[os.DirEntry] | str:
    """A folder's entries, or why it could not be listed."""
    try:
        return list(os.scandir(folder))
    except OSError as error:
        return f"{folder.name}/: {error}"


def _copy_file(source: Path, target: Path) -> str:
    """Copies one file of the cache by a hidden name renamed into place, so a
    copy that fails leaves nothing under the file's name: the compiler never
    rewrites a file it finds there. Answers why it failed, or nothing."""
    try:
        with staging_file(target) as staged:
            shutil.copy2(source, staged)
            os.replace(staged, target)
    except OSError as error:
        return f"{source.name}: {error}"
    return ""


def _save_cache() -> None:
    """What the compiler has built here since the cache was seeded or last
    saved, back to the volume for the next container. Called after every
    generation published, as well as when a trainer's block ends: a
    container stopped by the timeout or preempted never reaches its end,
    and when only what the first generation built was saved, the next
    container compiled every graph a later one first needed all over
    again. Only files new or changed are copied, and with none nothing is
    copied or committed, so a generation that compiled nothing costs a
    walk of the local directory."""
    if not LOCAL_CACHE.exists():
        return
    try:
        new = {name: kind for name, kind in _cache_files().items() if _ON_VOLUME.get(name) != kind}
        copied = {}
        for name, kind in new.items():
            target = SHARED_CACHE / name
            # Copied to a hidden name beside its own and renamed into place,
            # so a copy cut short, by a failure, by a container preempted
            # in the middle of it or by a commit taken while it was under
            # way, never leaves a truncated file under the name. The
            # compiler never rewrites a file it finds there, and every
            # container seeded with a broken one failed to load it. A
            # hidden copy left behind is never seeded (see `_seed_cache`).
            try:
                with staging_file(target) as staged:
                    shutil.copy2(LOCAL_CACHE / name, staged)
                    os.replace(staged, target)
            except FileNotFoundError:
                continue  # gone since the walk
            copied[name] = kind
        if not copied:
            return
        volume.commit()
        _ON_VOLUME.update(copied)
        print(f"compiler cache saved to the volume: {len(copied)} new files", flush=True)
    except OSError as error:
        print(f"compiler cache not saved: {error}", flush=True)


def _environment(cpus: int | None = None, compiled: bool = False) -> dict[str, str]:
    """The environment a function's child runs in. `compiled` is for a
    child that compiles, a trainer or the smoke test's: only that one is
    given the compiler's cache. The measurements, the distillation and the
    re-heading compile nothing, and seeding the cache had each of them copy
    every graph any trainer ever compiled before it began."""
    environment = dict(os.environ)
    # The container reports the host's processors, not its share of them;
    # more threads than the share only queue.
    environment["RAYON_NUM_THREADS"] = str(int(cpus or min(os.cpu_count() or 16, 16)))
    environment["PYTHONPATH"] = "/src"
    # The trainers' saves keep no `<name>.previous` here (see
    # `ppo_loop.keeps_previous`): the workspace is deleted when the call
    # ends and publication never uploads one, so the backup was a read, a
    # write and an fsync of the whole checkpoint every generation, on the
    # trainer's own time, for a file nothing could ever use.
    environment["MAHJONG_KEEP_PREVIOUS"] = "0"
    if compiled:
        # Compiled kernels are kept on the container's own disk and seeded
        # from the volume, so a block that resumes in a fresh container
        # finds the ones the last one built (compiling the network's graphs
        # took the first generation of a block a quarter of an hour)
        # without the compiler writing to the network volume while
        # training: a recompile that wrote there stalled a generation by
        # about five minutes.
        environment["TORCHINDUCTOR_CACHE_DIR"] = str(_seed_cache())
        # The compiler's workers, one a processor of the container's share:
        # by itself it starts one for every processor the container shows,
        # up to thirty-two, the same miscount the encoder's threads are
        # spared above.
        environment["TORCHINDUCTOR_COMPILE_THREADS"] = environment["RAYON_NUM_THREADS"]
    # Say what the container actually has, since the count above is a
    # request: the cgroup's quota is the truth.
    try:
        quota = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()
        share = "unlimited" if quota[0] == "max" else f"{int(quota[0]) / int(quota[1]):.1f}"
    except Exception:
        share = "unknown"
    print(
        f"processors: {os.cpu_count()} visible, quota {share}, "
        f"rayon threads {environment['RAYON_NUM_THREADS']}",
        flush=True,
    )
    return environment


def _target(command: list[str], start: int) -> int:
    """The generation a trainer's command stops at, worked out as every
    trainer works it out: `--rounds` more from the one it resumes at, or,
    with none, `--generations` itself."""
    rounds = int(command[command.index("--rounds") + 1])
    return start + rounds if rounds else int(command[command.index("--generations") + 1])


def _stopped_on_rule_check(where: Path, run: str, seen: int) -> str:
    """What a trainer that a check of the last hand's rules stopped leaves
    behind (`train_combined --last-hand-rules`, exit
    `cloud_requests.RULE_CHECK_EXIT`): `rule-check-failed.json` in the run's
    directory, with the generation the run's `generation.txt` says it has
    published (null where it says none), the trainer's message and the time,
    committed to the volume, and the answer the call ends with. Nothing new
    is published: the round the check refused was neither learned nor
    saved, and the last generation completed was published before this
    (see `_run_trainer`). A launcher's watcher stops on the answer's start,
    and refuses to launch a run whose directory holds the file."""
    written = where / RULE_CHECK_FILE
    message = (written.read_text(encoding="utf-8").strip() if written.exists()
               else "the trainer wrote no message")
    try:
        generation = int((VOLUME / run / "generation.txt").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        generation = None
    from datetime import datetime, timezone

    marker = VOLUME / run / "rule-check-failed.json"
    record = {"generation": generation, "message": message, "time": datetime.now(timezone.utc).isoformat()}
    with staging_file(marker) as staged:
        staged.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(staged, marker)
    volume.commit()
    answer = (f"stopped: rule check failed at generation {seen if generation is None else generation}: "
              f"{message[:300]}")
    print(answer, flush=True)
    return answer


def _stopped_by_another_writer(other: AnotherWriter) -> str:
    """The answer of a trainer's call that found another call publishing
    to its run (see `_publish`)."""
    answer = f"stopped: {other}"
    print(answer, flush=True)
    return answer


def _run_trainer(command: list[str], where: Path, run: str, called: float, marker: dict | None = None,
                 *, new_lineage: bool = False, held: tuple[str | None, str | None] | None = None) -> str:
    """Runs a trainer over the workspace `where` and publishes it to the
    run as it goes: each generation as its record arrives, so a preempted
    container costs a single round, and the last once the trainer exits
    cleanly; whatever the compiler built goes to the volume with each (see
    `_save_cache`). Answers how it ended.

    A trainer that a check of the last hand's rules stopped (exit
    `cloud_requests.RULE_CHECK_EXIT`) is answered for, not raised: its round
    would fail the check again on every retry, so the call ends, leaving
    `rule-check-failed.json` in the run (see `_stopped_on_rule_check`), once
    the last generation it completed is published as a clean exit's last
    is; it stopped before learning or saving anything of the round.

    A call that cannot finish the run raises rather than answers, so that
    the retries its caller asked for resume it from the checkpoint
    published last (a call launched without retries ends with the raise:
    see `TRAINER`). A call
    that returns has ended, and on 1 October a trainer killed at generation
    147 left the run standing for hours with nothing to start it again.
    So a trainer that exits with an error short of the generation it was to
    reach raises `CalledProcessError`. And once the next generation would
    not finish before the call's timeout, counted from `called`, when the
    call began, the trainer is stopped as soon as a generation has been
    published, seconds into the next one, rather than killed by the timeout
    in the middle of it, and `StoppedBeforeTimeout` is raised.

    `marker`, from `_resume_of_call`, goes to the run with the call's first
    publication, so that the attempt Modal starts after it goes on from
    what this one published. `new_lineage` is for a block that did not
    resume from the run's own lineage (see `_publish`).

    `held` is what `_run_state` said of the run when the call resolved its
    resume. A run that another call has published to since this one last
    saw it is not published to (see `_publish`): the trainer is stopped and
    the call answers, starting "stopped: another call", rather than raise,
    so that no retry of it starts a second writer again."""
    environment = _environment(TRAINER_CPUS, compiled=True)
    print(" ".join(command), flush=True)
    began = time.time()
    started_at = _generation_of(where / "latest.pt")
    target = _target(command, started_at)
    seen = started_at
    # A fresh record for every call, so its first publication copies the
    # run's best and reference whatever an earlier call published.
    published: dict[str, tuple[int, int, int]] = {}
    publishing = {"new_lineage": new_lineage, "held": None if held is None else {"state": held}}
    print(f"the checkpoint says generation {started_at}", flush=True)
    try:
        with managed_process(subprocess.Popen(
            command,
            cwd="/src",
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # One undecodable byte in a warning or a native message must not
            # end the reader, and with it the trainer, partway through a
            # generation, as it would at every retry if it recurred.
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )) as process:
            assert process.stdout is not None
            # When the last generation was published, or the trainer began.
            last = time.time()
            for line in process.stdout:
                print(line.rstrip(), flush=True)
                # A finished generation is a JSON record.
                if line.startswith("{") and '"generation"' in line:
                    try:
                        record = json.loads(line)
                        seen = int(record.get("checkpoint_generation", record["generation"] + 1))
                    except Exception:
                        continue
                    seen = _publish(where, seen, run, started_at, published, marker, **publishing)
                    marker = None
                    # Whatever the generation compiled, kept at once.
                    _save_cache()
                    now = time.time()
                    lasted, last = now - last, now
                    # The next generation is judged by the last, which
                    # includes its measurement and its checkpoint's save.
                    if seen < target and now - called + 1.3 * lasted + TRAINER_SPARE > TRAINER_TIMEOUT:
                        raise StoppedBeforeTimeout(
                            f"stopped after publishing generation {seen}, {now - called:.0f}s into "
                            f"the call: the next, at about {lasted:.0f}s, would not finish before "
                            f"the {TRAINER_TIMEOUT}s timeout; a retry resumes from it"
                        )
            code = process.wait()
    except StoppedBeforeTimeout as stopped:
        # The trainer has been stopped on the way out of the block above.
        print(stopped, flush=True)
        _save_cache()
        raise
    except AnotherWriter as other:
        # The trainer has been stopped on the way out, as above.
        _save_cache()
        return _stopped_by_another_writer(other)
    _save_cache()
    # A last publication once the trainer has exited cleanly. The trainer
    # prints a generation's record before it appends it to the log, so the
    # publication made when the record arrived can find the log without it,
    # and for the last generation no later one would bring it; and a last
    # generation whose record could not be read has not been published at
    # all. Skipped when no generation finished: there is nothing to add.
    if code == 0 and seen > started_at:
        try:
            seen = _publish(where, seen, run, started_at, published, marker, **publishing)
        except AnotherWriter as other:
            return _stopped_by_another_writer(other)
    elif code == RULE_CHECK_EXIT and seen > started_at:
        # A trainer a check of the last hand's rules stopped ended before it
        # learned or saved the round it refused, so the workspace holds the
        # last generation it completed, each of whose rounds passed every
        # check: published as a clean exit publishes its last, for the same
        # reason, its record perhaps not yet in the volume's log. Nothing of
        # the refused round exists to publish. The call must still end as a
        # rule check's stop, so a failure here is only said.
        try:
            seen = _publish(where, seen, run, started_at, published, marker, **publishing)
        except Exception as error:  # noqa: BLE001
            print(f"the last completed generation {seen} was not published again ({type(error).__name__}: "
                  f"{error}); the volume keeps what was published as each record arrived", flush=True)
    else:
        print(f"no final publication (exit={code}); last completed generation {seen}", flush=True)
    if code == RULE_CHECK_EXIT:
        return _stopped_on_rule_check(where, run, seen)
    if code != 0 and seen < target:
        raise subprocess.CalledProcessError(
            code, command, output=f"the trainer stopped at generation {seen} of {target}"
        )
    return f"exit={code} generation={seen} from {started_at} after {time.time() - began:.0f}s"


def _run_child(command: list[str], tail: int | None = None) -> str:
    """Runs the child of a measurement, a duel, a distillation or a
    re-heading, and answers what it wrote to stdout, or the last `tail`
    characters of it when given.

    Every line goes to the call's log as the child writes it, and its
    stderr's to the log's stderr: run whole and printed when it ended, a
    distillation cut off by the six-hour timeout or a preemption left
    nothing in the log but its command line. A child that exits with an
    error raises `CalledProcessError` carrying its output: its stdout,
    tailed the same way, and then its stderr, where its traceback is."""
    print(" ".join(command), flush=True)
    written: list[str] = []
    errors: list[str] = []
    with managed_process(subprocess.Popen(
        command,
        cwd="/src",
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        # A stray undecodable byte must not end the stderr reader, or a child
        # that keeps writing would fill the pipe and stall until the timeout.
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )) as process:
        assert process.stdout is not None and process.stderr is not None

        # Both pipes are read at once, so a child that fills one while the
        # other is being read never stalls.
        def read_errors() -> None:
            for line in process.stderr:
                errors.append(line)
                print(line, end="", file=sys.stderr, flush=True)

        reader = threading.Thread(target=read_errors, daemon=True)
        reader.start()
        for line in process.stdout:
            written.append(line)
            print(line, end="", flush=True)
        code = process.wait()
        reader.join()
        process.stderr.close()
    output = "".join(written)
    if tail:
        output = output[-tail:]
    if code:
        raise subprocess.CalledProcessError(code, command, output=output + "".join(errors))
    return output


#: A run's own checkpoints, which a trainer's publications write and the next
#: block resumes from: never a distillation's or a re-heading's product.
TRAINED = ("latest", "best", "reference")


def _product_name(name: str) -> None:
    """Refuses a product's name that is not one folder name, or that is one
    of the run's own checkpoints (`TRAINED`): `<run>/latest.pt` replaced by
    a product left the run's log, generation marker and history describing
    a network it no longer held, and the next block resumed from the
    product. Checked before any work."""
    validate_run(name)
    if name in TRAINED:
        raise ValueError(f"{name!r} is one of a run's own checkpoints ({', '.join(TRAINED)}): name the product "
                         "something else")


def _product_free(run: str, name: str, overwrite: bool) -> None:
    """Refuses a product whose `<run>/<name>.pt` is already there, unless
    `overwrite` says to replace it, before the child starts: an earlier
    product of that name was replaced without a word."""
    taken = VOLUME / run / f"{name}.pt"
    if taken.exists() and not overwrite:
        raise FileExistsError(f"{taken} is already there: name the product afresh, or pass overwrite=True "
                              "to replace it")


def _publish_product(out: Path, run: str, name: str) -> str:
    """A distillation's or a re-heading's product, the `latest.pt` its
    child saved in `out`, validated on its way to the run's directory as
    `name`, and what the answer adds to say so: nothing when the child
    saved none. Called only once the child has succeeded, so a failed
    one's leftovers are never published; the caller has checked `name`
    before its child ran."""
    product = out / "latest.pt"
    if not product.exists():
        return ""
    target = VOLUME / run
    target.mkdir(parents=True, exist_ok=True)
    copy_checkpoint(product, target / f"{name}.pt")
    volume.commit()
    wrote = f"wrote {run}/{name}.pt"
    print(wrote, flush=True)
    return f"\n{wrote}"


@app.function(**TRAINER)
def train(
    generations: int = 40,
    games: int = 1024,
    batch: int = 4096,
    epochs: int = 2,
    lr: float = 4e-5,
    entropy: float = 0.005,
    measure_every: int = 5,
    measure_games: int = 512,
    replay_rounds: int = 8,
    replay_steps: int = 180,
    resume: str = "latest",
    opponents: list[str] | None = None,
    opponent_share: float = 0.0,
    run: str = DEFAULT_RUN,
    channels: int = 320,
    blocks: int = 24,
    target_kl: float = 0.0,
    baseline_batch: int | None = None,
    until: int = 0,
) -> str:
    """Runs `generations` rounds of self-play and learning, resuming from the
    checkpoint of that name in the run's directory on the volume when it is
    there, and from a fresh network of `channels` by `blocks` when not; a
    run that already holds anything a trainer published is never started
    afresh (see `_resume_source`).

    `until`, when given, is the generation to stop at rather than a count
    from wherever it resumes, as for `train_mortal`: a call that Modal
    started again from the top then finishes the run instead of playing
    `generations` more.

    The defaults are not the desktop's. A container with the card to itself
    and sixteen processors can play many more games and hold a far larger
    batch, and fresh games are the thing the desktop run is short of: it
    passes over each round three times and its critic learns the round by
    heart.
    """
    # The timeout counts from here, not from when the trainer starts.
    called = time.time()
    validate_cloud_request(generations, opponents, opponent_share)
    rounds = round_arguments(generations, until)
    controls = training_control_arguments(target_kl, baseline_batch)
    with workspace(run) as where:
        volume.reload()
        started_from = None
        held = _run_state(run)
        source, marker = _resume_of_call(run, resume)
        if source.exists():
            started_from = str(source)
            _carry(run, source, where)
        print(f"resuming from {started_from or 'nothing: a fresh network'}", flush=True)

        command = [
            sys.executable,
            "-m",
            "neural.train",
            *rounds,
            "--games",
            str(games),
            "--batch",
            str(batch),
            "--epochs",
            str(epochs),
            "--lr",
            str(lr),
            "--entropy",
            str(entropy),
            "--measure-every",
            str(measure_every),
            "--measure-games",
            str(measure_games),
            "--replay-rounds",
            str(replay_rounds),
            "--replay-steps",
            str(replay_steps),
            "--channels",
            str(channels),
            "--blocks",
            str(blocks),
            "--amp",
            "--compile",
            "--out",
            str(where),
        ]
        if started_from is not None:
            command += ["--resume", str(where / "latest.pt")]

        # Older selves to seat in a share of the games, named relative to the
        # run's directory on the volume, or to the volume's root for another
        # lineage's, so "history/gen-00290" and "zoo/mortal_298k" both work.
        # Measured 6 September: the old run recovered fully against its own
        # past and only halfway against a foreign network, so a large part of
        # what it gained was knowing its own family. An older self is foreign
        # enough to be worth playing, and another lineage more so.
        command += stage_opponents(
            where, opponents, opponent_share, lambda name: _checkpoint(run, name)
        )
        command += controls
        return _run_trainer(command, where, run, called, marker, new_lineage=not _same_lineage(run, source),
                            held=held)


@app.function(**TRAINER)
def train_mortal(
    generations: int = 40,
    games: int = 1024,
    batch: int = 2048,
    epochs: int = 2,
    lr: float = 1e-5,
    entropy: float = 0.005,
    temperature: float | None = None,
    measure_every: int = 5,
    measure_games: int = 512,
    resume: str = "latest",
    mortal: str = "zoo/mortal_298k",
    opponents: list[str] | None = None,
    opponent_share: float = 0.0,
    seat_share: float = 0.0,
    run: str = "mortal-run",
    target_kl: float = 0.0,
    baseline_batch: int | None = None,
    until: int = 0,
    skip_forced: bool = False,
    baseline_from_play: bool = False,
    check_baseline: bool = False,
    preview_reach: bool = False,
) -> str:
    """Fine-tunes a published Mortal on our rules by self-play, in a run
    directory of its own: see `neural/train_mortal.py`. Resumes from the
    checkpoint of that name in the run when it is there, and starts from
    the published Mortal named otherwise, unless the run already holds
    anything a trainer published (see `_resume_source`). Its own function, so it runs
    beside the other lineage's training rather than queueing behind it.

    `until`, when given, is the generation to stop at rather than a count
    from wherever it resumes: a call the spend limit stalled and Modal
    started again from the top then finishes the run instead of playing
    `generations` more.

    `temperature` is passed on only when given: a run resumes at the one
    its checkpoint was trained at, and one from the published Mortal
    starts at 1.0 (see `neural/train_mortal.py`).

    `skip_forced` has the seated others leave the rows with one move open
    unasked, the trainer's `--skip-forced`; off, they play as they did.

    `baseline_from_play` takes the baseline from the values the learner
    recorded as it played rather than a pass over the round, and
    `check_baseline` makes the pass as well and records how far the two
    are apart: the trainer's `--baseline-from-play` and `--check-baseline`.
    Each is passed on only when true.

    `preview_reach` has the learner and the seated others ask a reach's
    tile in the forward that decides on the reach, the trainer's
    `--preview-reach`; passed on only when true.
    """
    # The timeout counts from here, not from when the trainer starts.
    called = time.time()
    validate_cloud_request(generations, opponents, opponent_share, seat_share)
    rounds = round_arguments(generations, until)
    controls = training_control_arguments(target_kl, baseline_batch)
    with workspace(run) as where:
        volume.reload()
        held = _run_state(run)
        source, marker = _resume_of_call(run, resume)
        command = [
            sys.executable, "-m", "neural.train_mortal", *rounds,
            "--games", str(games), "--batch", str(batch), "--epochs", str(epochs),
            "--lr", str(lr), "--entropy", str(entropy),
            "--measure-every", str(measure_every), "--measure-games", str(measure_games),
            "--amp", "--compile", "--out", str(where),
        ]
        if temperature is not None:
            command += ["--temperature", str(temperature)]
        if skip_forced:
            command.append("--skip-forced")
        if baseline_from_play:
            command.append("--baseline-from-play")
        if check_baseline:
            command.append("--check-baseline")
        if preview_reach:
            command.append("--preview-reach")
        if source.exists():
            _carry(run, source, where)
            command += ["--resume", str(where / "latest.pt")]
            print(f"resuming from {source}", flush=True)
        else:
            origin = _checkpoint(run, mortal)
            if not origin.exists():
                raise FileNotFoundError(f"no Mortal at {origin}")
            shutil.copyfile(origin, where / "origin.pt")
            command += ["--mortal", str(where / "origin.pt")]
            print(f"starting from {origin}", flush=True)

        # The seating by player goes in the staged manifest as well as on
        # the trainer's command line, so the run records how it was seated.
        command += stage_opponents(
            where, opponents, opponent_share, lambda name: _checkpoint(run, name),
            seat_share=seat_share,
        )
        command += controls
        return _run_trainer(command, where, run, called, marker, new_lineage=not _same_lineage(run, source),
                            held=held)


@app.function(**TRAINER)
def train_combined(
    generations: int = 20,
    games: int = 1024,
    batch: int = 2048,
    epochs: int = 2,
    lr: float = 1e-4,
    lr_ours: float = 4e-5,
    lr_mortal: float = 3e-5,
    entropy: float = 0.0005,
    leash: float = 0.0,
    fixed: list[str] | None = None,
    measure_every: int = 5,
    measure_games: int = 512,
    resume: str = "latest",
    # The re-headed checkpoint, which answers over Mortal's forty-six moves.
    # `w1012-run/latest` is the same trunk with our old seventy-eight, and
    # joining that one refuses rather than quietly mistranslating.
    ours: str = "w1012-run/mortal-space",
    mortal: str = "mortal-run/latest",
    opponents: list[str] | None = None,
    opponent_share: float = 0.0,
    seat_share: float = 0.0,
    explore: float = 0.0,
    run: str = "joined-run",
    compile: bool = True,
    target_kl: float = 0.0,
    baseline_batch: int | None = None,
    entropy_target: float = 0.0,
    entropy_max: float = 0.05,
    until: int = 0,
    skip_forced: bool = False,
    baseline_from_play: bool = False,
    check_baseline: bool = False,
    reuse_phi: bool = False,
    compile_learning: bool = False,
    preview_reach: bool = False,
    play_ahead: bool = False,
    play_graphs: bool = False,
    compile_play: bool = False,
    reward: str = "hybrid",
    alpha: float = 0.0,
    place_model: str = "",
    place_refit_every: int = 0,
    place_refit_rounds: int = 4,
    value_warm_up: int = 0,
    value_warm_up_lr: float = 1e-4,
    seed: int | None = None,
    last_hand_rules: list[str] | None = None,
) -> str:
    """Trains the joined player, our network and a Mortal beneath one
    fusion head, in a run directory of its own: see
    `neural/train_combined.py`. Resumes from the checkpoint of that name
    in the run when it is there, and otherwise joins the two checkpoints
    named, which may be any run's, unless the run already holds anything
    a trainer published (see `_resume_source`). `until`, `skip_forced`,
    `baseline_from_play`, `check_baseline` and `preview_reach` are as for
    `train_mortal`.

    `reward` "placement" pays the placement reward credited hand by hand
    (see `neural/place_model.py`) at `alpha`, the trainer's `--reward
    placement --alpha`; `place_model` names the U a run starting the reward
    settles by, a file on the volume such as
    `fusion-long/pretest-g1010/place-model`, staged into the workspace; a
    resumed run settles by the U its checkpoint carries. `place_refit_every`,
    `place_refit_rounds`, `value_warm_up` and `value_warm_up_lr` are the
    trainer's options of those names. None of them is passed on unless the
    reward is "placement", and any of them asked for without it is refused
    before anything is staged.

    `seed`, when given, is the trainer's `--seed`, the base its deals come
    from (a resumed run's draws go on from its checkpoint): a replication
    of a recipe on other deals, any base at least a round's games from
    another giving deals of their own. Left out, the trainer's own default
    stands, as it always has; a run must be resumed with the seed it began
    with.

    `reuse_phi` has a generation that holds Mortal still learn from
    Mortal's vectors as the pass that values the round worked them out,
    the trainer's `--reuse-phi`; passed on only when true.

    `compile_learning` compiles the learning step alone, the trainer's
    `--compile-learning`: play and the seated others stay eager. It is
    taken instead of `compile` whatever that says, since `compile`, on by
    default, would compile them all.

    `play_ahead` plays each round on a worker while the round before is
    learned, by the weights the learner had a generation earlier, the
    trainer's `--play-ahead`; passed on only when true. Its rounds are
    played eagerly, so it is refused with `compile` unless the learning
    step is compiled alone (`compile_learning`), before any work is done.

    `play_graphs` has play's small questions answered from CUDA graphs,
    the trainer's `--play-graphs`; passed on only when true, and refused
    likewise with `compile` unless `compile_learning` is set: the graphs
    record play's eager forwards.

    `compile_play` has play's bigger questions answered from forwards
    compiled before the first round, the trainer's `--compile-play`; passed
    on only when true, and only beside `play_graphs`, which keeps the small
    questions from them.

    `last_hand_rules` names rules of the last hand (`all-last-dama`,
    `decline-last`) that the learner's own self-play is played by, the
    trainer's `--last-hand-rules`: passed on only when some are named, and
    refused before anything is staged without `preview_reach`, or for a name
    it does not know or names twice (`cloud_requests.rule_arguments`). A
    trainer whose check of them refuses a round ends the call with an answer
    starting "stopped: rule check failed", rather than fail it for Modal to
    retry (see `_run_trainer`).
    """
    # The timeout counts from here, not from when the trainer starts.
    called = time.time()
    if play_ahead and compile and not compile_learning:
        raise ValueError("play_ahead plays eagerly beside the learning: pass compile=False, "
                         "or compile_learning=True to compile the learning step alone")
    if play_graphs and compile and not compile_learning:
        raise ValueError("play_graphs records play's eager forwards: pass compile=False, "
                         "or compile_learning=True to compile the learning step alone")
    if compile_play and not play_graphs:
        raise ValueError("compile_play compiles play's bigger questions beside the graphs that answer "
                         "its small ones: pass play_graphs=True too")
    placement = placement_arguments(reward, alpha, place_model, place_refit_every, place_refit_rounds,
                                    value_warm_up, value_warm_up_lr)
    ruled = rule_arguments(last_hand_rules, preview_reach)
    seeded = []
    if seed is not None:
        if type(seed) is not int or not 0 <= seed < 1 << 63:
            raise ValueError("seed must be a nonnegative integer")
        seeded = ["--seed", str(seed)]
    # Named after the run: a container that has already trained another
    # must not leave its log where this one will append to it.
    validate_cloud_request(generations, opponents, opponent_share, seat_share)
    rounds = round_arguments(generations, until)
    controls = training_control_arguments(target_kl, baseline_batch)
    with workspace(run) as where:
        volume.reload()
        held = _run_state(run)
        source, marker = _resume_of_call(run, resume)
        if place_model:
            # U, as the trainer reads it, beside the checkpoint it starts from.
            found = _checkpoint(run, place_model)
            if not found.exists():
                raise FileNotFoundError(f"no place model at {found}")
            copy_checkpoint(found, where / "place-model.pt")
            placement += ["--place-model", str(where / "place-model.pt")]
        command = [
            sys.executable, "-m", "neural.train_combined", *rounds,
            "--games", str(games), "--batch", str(batch), "--epochs", str(epochs),
            "--lr", str(lr), "--lr-ours", str(lr_ours), "--lr-mortal", str(lr_mortal),
            "--entropy", str(entropy), "--leash", str(leash),
            "--entropy-target", str(entropy_target), "--entropy-max", str(entropy_max),
            "--explore", str(explore),
            "--measure-every", str(measure_every), "--measure-games", str(measure_games),
            "--amp", "--out", str(where),
        ]
        # Six networks compile here, the joined player twice over and its four
        # seated others once, which took a fresh container over an hour before
        # its first generation; eager is the choice when that is not worth it,
        # and compiling the learning step alone the one between.
        if compile_learning:
            command.append("--compile-learning")
        elif compile:
            command.append("--compile")
        if skip_forced:
            command.append("--skip-forced")
        if baseline_from_play:
            command.append("--baseline-from-play")
        if check_baseline:
            command.append("--check-baseline")
        if reuse_phi:
            command.append("--reuse-phi")
        if preview_reach:
            command.append("--preview-reach")
        if play_ahead:
            command.append("--play-ahead")
        if play_graphs:
            command.append("--play-graphs")
        if compile_play:
            command.append("--compile-play")
        command += ruled
        if fixed:
            command += ["--fixed", *fixed]
        command += placement + seeded
        if source.exists():
            _carry(run, source, where, leashed=True)
            command += ["--resume", str(where / "latest.pt")]
            print(f"resuming from {source}", flush=True)
        else:
            parts = []
            for label, name in (("--ours", ours), ("--mortal", mortal)):
                found = _checkpoint(run, name)
                if not found.exists():
                    raise FileNotFoundError(f"no checkpoint at {found}")
                local = where / (name.replace("/", "--") + ".pt")
                shutil.copyfile(found, local)
                parts += [label, str(local)]
            command += parts
            print(f"joining {ours} and {mortal}", flush=True)

        # As for `train_mortal`: the manifest and the command line both say
        # how the others were seated.
        command += stage_opponents(
            where, opponents, opponent_share, lambda name: _checkpoint(run, name),
            seat_share=seat_share,
        )
        command += controls
        return _run_trainer(command, where, run, called, marker, new_lineage=not _same_lineage(run, source),
                            held=held)


@app.function(
    # The round, its planes and Mortal's vector of every decision are held
    # at once, as a trainer's are: a trainer's card and memory.
    gpu="L40S",
    cpu=TRAINER_CPUS,
    memory=98304,
    timeout=4 * 60 * 60,
    volumes={str(VOLUME): volume},
    max_containers=1,
)
def placement_pretest(
    checkpoint: str = "latest",
    run: str = "fusion-long",
    games: int = 4096,
    opponents: list[str] | None = None,
    seat_share: float = 0.5,
    probes: int = 20000,
    seed: int = 9_700_000,
    alphas: list[float] | None = None,
    lr: float = 2e-6,
    name: str = "",
) -> str:
    """The placement reward's pre-test (see `neural/placement_pretest.py`) on
    a checkpoint of `run`, with `opponents` seated by player at `seat_share`
    as the run seats them: one round of `games`, U fitted and checked on it,
    and the split-half agreement of one update for today's return and the
    placement reward at each of `alphas` (0 and 0.05 when not given), read
    on `probes` hesitant positions at `lr`, the head's rate the fork would
    train at.

    Its report, the round's ledger and U fitted on the whole round go to
    the run's directory under `name`, `pretest-g<generation>` when it is
    empty; a fork starts from that U (`train_combined`'s `place_model`).
    A folder there that already holds anything is refused before the child
    starts, unless this call's own earlier attempt left it (see
    `_claim_folder`). The answer is the child's output, ending with its
    verdict.

    `opponents` must be named: the child plays its probes against the
    first of them that is not the Club, and the default seat share seats
    them. A roster that names no such network is refused here, before
    anything is staged; the child found out only after its round."""
    if not any(other != "club" for other in opponents or []):
        raise ValueError("opponents must name a network other than the club: the probes are played against "
                         "the first one, and the run's tables seat them (for example ['zoo/mortal_298k', 'club'])")
    validate_cloud_request(1, opponents, 0.0, seat_share)
    if name:
        validate_run(name)
    with workspace(f"{run}-pretest") as where:
        volume.reload()
        source = _checkpoint(run, checkpoint)
        if not source.exists():
            raise FileNotFoundError(f"no checkpoint at {source}")
        local = where / "checkpoint.pt"
        generation = copy_checkpoint(source, local)
        target = VOLUME / run / (name or f"pretest-g{generation}")
        # One folder a call, as for the noise pre-test: a second pre-test of
        # the same generation, with other alphas or another seed, replaced
        # the first's report, ledger and U, the one a fork settles by.
        _claim_folder(target)
        print(f"pre-test of {source}, generation {generation}", flush=True)
        out = where / "out"
        command = [
            sys.executable, "-m", "neural.placement_pretest", str(local),
            "--games", str(games), "--probes", str(probes), "--seed", str(seed), "--lr", str(lr),
            "--amp", "--out", str(out),
            *stage_opponents(where, opponents, 0.0, lambda found: _checkpoint(run, found),
                             seat_share=seat_share),
        ]
        if alphas:
            command += ["--alphas", *(str(float(alpha)) for alpha in alphas)]
        answer = _run_child(command, tail=6000)
        _mark_folder(target)
        for kept in ("report.json", "ledger.npz"):
            shutil.copyfile(out / kept, target / kept)
        copy_checkpoint(out / "place-model.pt", target / "place-model.pt")
        volume.commit()
        return answer + f"\nwrote {target}"


#: Where the noise pre-test writes on the volume, and the only place: one
#: folder a call, named by the caller.
NOISE_RUN = "noise-pretest"


def _claim_folder(target: Path) -> None:
    """Refuses a measurement's folder on the volume that already holds
    anything, before its child starts: one folder a call, since an earlier
    call's files beside this one's would be read as this one's. The one
    folder taken is one this call's own earlier attempt left, as its
    `CALL_MARKER` says (see `_mark_folder`): Modal starts a preempted call
    again on the same input, and the attempt it stopped kept what its child
    had written on the way out, so its restart was refused by its own
    files. Those are removed, and the restart writes them again."""
    if not (target.exists() and any(target.iterdir())):
        return
    call = _current_call()
    try:
        marked = json.loads((target / CALL_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        marked = None
    if call is not None and isinstance(marked, dict) and marked.get("call") == call:
        print(f"{target} holds what an earlier attempt of this call kept: removed, to be written again", flush=True)
        shutil.rmtree(target)
        volume.commit()
        return
    raise FileExistsError(f"{target} already holds an earlier call's files; name this call afresh")


def _mark_folder(target: Path) -> None:
    """Makes a measurement's folder on the volume and, within a Modal call,
    writes `CALL_MARKER` in it naming the call, before any output is kept
    there, so that the call's restart knows the folder for its own (see
    `_claim_folder`)."""
    target.mkdir(parents=True, exist_ok=True)
    call = _current_call()
    if call is None:
        return
    with staging_file(target / CALL_MARKER) as staged:
        staged.write_text(json.dumps({"call": call}) + "\n", encoding="utf-8")
        os.replace(staged, target / CALL_MARKER)


def _keep_outputs(out: Path, target: Path, failed: bool) -> None:
    """Every file a child wrote to `out` copied to `target` on the volume,
    and the volume committed. Called whether the child succeeded or not, so
    one that fails late still leaves what it wrote; when it failed, a copy
    that fails too is said and its own error left to stand. A hidden copy
    that a child stopped while writing left behind (`staging_file`'s) is
    not kept: the file it was to become is there as it was before, or not
    at all."""
    try:
        written = sorted(path for path in out.iterdir()
                         if path.is_file() and not fnmatch.fnmatch(path.name, ".*.partial")) if out.is_dir() else []
        if written:
            _mark_folder(target)
            for path in written:
                shutil.copyfile(path, target / path.name)
            volume.commit()
        print(f"kept {[path.name for path in written]} in {target}", flush=True)
    except Exception as error:
        if not failed:
            raise
        print(f"what the child wrote could not be kept in {target}: {error!r}", file=sys.stderr, flush=True)


@app.function(
    # As the placement pre-test: the round, its planes, the oracle's and
    # every decision's features are held at once, as a trainer's are.
    gpu="L40S",
    cpu=TRAINER_CPUS,
    memory=98304,
    timeout=4 * 60 * 60,
    volumes={str(VOLUME): volume},
    max_containers=1,
)
def noise_pretest(
    checkpoint: str,
    name: str = "",
    games: int = 4096,
    opponents: list[str] | None = None,
    seat_share: float = 0.5,
    seed: int = 9_700_000,
    groups: int = 20,
    gradient_chunk: int = 512,
    critic_epochs: int = 10,
    preview_reach: bool = True,
    max_minutes: float = 75.0,
) -> str:
    """The noise pre-test (see `neural/noise_pretest.py`) on `checkpoint`,
    named by its path from the volume's root, such as
    `fusion-place-a005/history/gen-02820`, with `opponents` seated by player
    at `seat_share` as its run seats them: one round of `games` paid the
    reward the checkpoint carries, the oracle's term and its control taught
    for at most `critic_epochs`, and the gradient's noise summed over
    `groups` groups of deals, `gradient_chunk` rows at a time. A pre-test
    whose preflight projects more than `max_minutes` stops before it plays.
    `opponents` has no usable default: the default `seat_share` seats
    them by player, and is refused without them.

    It writes only `noise-pretest/<name>` on the volume, `g<generation>`
    when `name` is empty: whatever the child wrote, its report, the round's
    ledger, the baselines and the Gram matrices, copied whether or not the
    child succeeded, so a child that fails in its last pass, the gradient's,
    still leaves the round's readings and the report it wrote before it. A
    folder there that already holds anything is refused before the child
    starts, unless this call's own earlier attempt left it (see
    `_claim_folder`). The answer is the child's output, ending with its
    verdict."""
    validate_cloud_request(1, opponents, 0.0, seat_share)
    if name:
        validate_run(name)
    with workspace(NOISE_RUN) as where:
        volume.reload()
        source = _checkpoint(NOISE_RUN, checkpoint)
        if not source.exists():
            raise FileNotFoundError(f"no checkpoint at {source}")
        local = where / "checkpoint.pt"
        generation = copy_checkpoint(source, local)
        target = VOLUME / NOISE_RUN / (name or f"g{generation}")
        _claim_folder(target)
        print(f"noise pre-test of {source}, generation {generation}", flush=True)
        out = where / "out"
        command = [
            sys.executable, "-m", "neural.noise_pretest", str(local),
            "--games", str(games), "--seed", str(seed), "--groups", str(groups),
            "--gradient-chunk", str(gradient_chunk), "--critic-epochs", str(critic_epochs),
            "--max-minutes", str(max_minutes), "--amp", "--out", str(out),
            *stage_opponents(where, opponents, 0.0, lambda found: _checkpoint(NOISE_RUN, found),
                             seat_share=seat_share),
        ]
        if not preview_reach:
            command.append("--no-preview-reach")
        failed = True
        try:
            answer = _run_child(command, tail=6000)
            failed = False
        finally:
            _keep_outputs(out, target, failed)
        return answer + f"\nwrote {target}"


@app.function(
    gpu="L40S",
    cpu=16.0,
    memory=32768,
    timeout=2 * 60 * 60,
    volumes={str(VOLUME): volume},
)
def arena(
    which: str = "best",
    games: int = 1000,
    seed: int = 555_000,
    run: str = DEFAULT_RUN,
) -> str:
    """Measures a checkpoint from the volume against the heuristic players.

    Its own container, so a strength check never shares a card with the
    learning step and never has to stop it. The training loop's own
    placement figure is 1024 games in one seat and its error is around
    0.035, which cannot separate this network from the one the browser
    plays; this is the same deals four times over with the network in each
    seat, and its error comes from the deals.

    The answer is the report. A missing checkpoint raises
    `FileNotFoundError`, and a measurement that exits with an error raises
    `CalledProcessError` carrying its output, as `duel` does.
    """
    volume.reload()
    source = _checkpoint(run, which)
    if not source.exists():
        raise FileNotFoundError(f"no checkpoint at {source}")
    with workspace("arena") as local:
        name = Path(which).name
        shutil.copyfile(source, local / f"{name}.pt")
        # Say which generation this is. The report named only the file it
        # copied, so two runs on an unchanged checkpoint were indistinguishable
        # from two on different ones, and at a fixed seed they give the same
        # number: one of them was a container spent to learn nothing. A
        # player from the zoo has none, and is described rather than
        # refused, as at a duel: it was refused before it was measured.
        generation = _generation_or_zoo(local / f"{name}.pt")
        print(f"measuring {which}.pt, generation {generation}", flush=True)

        # The checkpoint says its own shape (see `model.shape_of`).
        command = [
            sys.executable, "-m", "neural.arena", str(local / f"{name}.pt"),
            "--games", str(games), "--seed", str(seed),
        ]
        report = _run_child(command)
    # Prefixed so the caller can tell one measurement from another without
    # parsing the report; the JSON still starts at the first brace.
    return f"generation {generation}\n{report}"


@app.function(
    gpu="L40S",
    cpu=16.0,
    memory=32768,
    timeout=3 * 60 * 60,
    volumes={str(VOLUME): volume},
)
def duel(
    challenger: str = "latest",
    incumbent: str = "zoo/mortal_298k",
    games: int = 1000,
    seed: int = 555_000,
    run: str = DEFAULT_RUN,
    timing: bool = False,
) -> str:
    """Sits two checkpoints from the volume at the same table.

    Measuring each against the heuristic players and subtracting has a
    floor of about 0.024 on the difference, so two close networks never
    separate. At one table the luck of the deal falls on both at once, and
    what comes back is a single placement against the 2.50 two identical
    players would average. The two may be of different lineages: each is
    served the planes it sees.

    The answer is the table's report and nothing else. A missing checkpoint
    raises `FileNotFoundError`, and a table that exits with an error raises
    `CalledProcessError` carrying its output, so a caller pooling many duels
    counts that call as failed instead of reading an error as a report.
    With `timing` the report says where the time went, as `play`; the
    games are the same (see `neural.duel.Split`).
    """
    volume.reload()
    sources = [_checkpoint(run, name) for name in (challenger, incumbent)]
    for source in sources:
        if not source.exists():
            raise FileNotFoundError(f"no checkpoint at {source}")
    with workspace("duel") as local:
        files = []
        for name, source in zip((challenger, incumbent), sources):
            # Two names may share a file name across runs, so keep the run's
            # name in the copy's.
            copied = local / (name.replace("/", "--") + ".pt")
            shutil.copyfile(source, copied)
            files.append(copied)
        print(
            f"challenger {challenger}.pt generation {_generation_or_zoo(files[0])} "
            f"against {incumbent}.pt generation {_generation_or_zoo(files[1])}",
            flush=True,
        )

        command = [
            sys.executable, "-m", "neural.duel", str(files[0]), str(files[1]),
            "--games", str(games), "--seed", str(seed),
        ]
        if timing:
            command.append("--timing")
        return _run_child(command)


#: Where the rulers' reports are kept on the volume: a folder a series, named
#: by its tag, holding one report a seed (`seed-<seed>.json`) and the rule
#: it is read by (`design.json`, see `neural.looks`). A call's own answer
#: lasts only as long as Modal keeps it: the rulers of fusion-long's 110,
#: spawned on 29 September, could no longer be read on 14 October.
RULERS = "rulers"


def _ruler_folder(tag: str) -> Path:
    """A series' folder on the volume, its tag checked as a run's name is."""
    try:
        validate_run(tag)
    except ValueError:
        raise ValueError("tag must be one nonempty folder name, without path separators") from None
    return VOLUME / RULERS / tag


def _keep(folder: Path, name: str, text: str) -> None:
    """Writes `text` to `folder/name` on the volume whole or not at all, and
    commits it."""
    folder.mkdir(parents=True, exist_ok=True)
    with staging_file(folder / name) as staged:
        staged.write_text(text, encoding="utf-8")
        os.replace(staged, folder / name)
    volume.commit()


#: The late rules of the last hand a ruler's first challenger may follow (see
#: `neural.late_rules`, whose `RULES` these are; the app's image is not
#: asked to import it to check a name), and those of them measured only
#: around the kept rules (`last_hand_rules`), by the rule each presupposes
#: (`neural.late_rules.PREMISE`).
LATE_RULES = ("decline-last", "silent-last")
LATE_PREMISE = {"silent-last": "decline-last"}


@app.function(
    gpu="L40S",
    cpu=16.0,
    # A table and its follower take a few tenths of a megabyte on the host
    # (4,000 on the desktop: 0.4 GB more), so a paired call's 8,000 are not
    # what needs room; a fusion's duel died of signal 9 at 32 GiB once in
    # twenty calls, and its launcher asks 48 (see `duel`), so this asks
    # more again for the second challenger.
    memory=65536,
    timeout=3 * 60 * 60,
    volumes={str(VOLUME): volume},
)
def ruler(
    challenger: str = "latest",
    incumbent: str = "zoo/mortal_298k",
    also: str = "",
    games: int = 1000,
    seed: int = 9_100_000,
    tag: str = "",
    questions: str = "seating",
    rows: int = 256,
    graphs: bool = False,
    skip_forced: bool = False,
    preview_reach: bool = False,
    timing: bool = True,
    run: str = DEFAULT_RUN,
    average_suits: str = "",
    all_last_dama: str = "",
    late_rule: str = "",
    last_hand_rules: bool = False,
) -> str:
    """A duel played the faster way, with a second challenger if `also`
    names one (see `neural.ruler`): every table of the duel in one arena,
    the second challenger on the same deals against the same incumbent.
    `questions` "seating" plays the old duel's games bit for bit, `graphs`
    answering the sizes asked often from a graph each at its own size;
    "fixed" asks every question in pieces of `rows`, where `graphs`,
    `skip_forced` and `preview_reach` change no answer. `average_suits`,
    "first", "second" or "both", names the challengers that ask the
    questions they hesitate over of the game with characters and circles
    renamed too, and play the mean of the two answers (see `neural.suits`).
    `all_last_dama`, the same way, names the challengers that leave the
    last hand's riichi undeclared where its tile keeps them first through
    every win (see `neural.all_last`), which needs fixed questions,
    `preview_reach`, `also` naming the challenger and both arms averaging
    alike (`average_suits` "" or "both"); the report says under
    `all_last_check` whether the arms played one game wherever the rule did
    not fire, and is kept either way, so that the launcher can stop a
    series on it (see `neural.ruler_cloud`). `late_rule`, one of
    `LATE_RULES`, has the first challenger follow that rule of the last hand
    in place of the all-last dama rule (see `neural.late_rules`), with the
    same needs, the report saying under `late_rule_check` what it says
    under `all_last_check`. `last_hand_rules` has every player at the
    table, each challenger and the incumbent, follow both kept rules of the
    last hand as the site plays them (decline-last, then all-last dama),
    which needs fixed questions and `preview_reach` and takes neither
    `all_last_dama` nor a `late_rule` but one of `LATE_PREMISE`; the
    incumbent's account is the report's `incumbent_rules`, and no pair is
    checked but that of such a rule. `late_rule` "silent-last" is taken only
    with `last_hand_rules`: the first challenger follows it around the kept
    rules, and the report says under `silent_last_check` what it says under
    `all_last_check`.

    The answer is the report, with the checkpoints named as the volume
    names them. With a `tag` it is also kept on the volume, at
    `rulers/<tag>/seed-<seed>.json`, so a series is read from there (see
    `neural.looks`) rather than from the calls, whose answers Modal keeps
    only for a while. Failures raise as `duel`'s do."""
    if questions not in ("seating", "fixed"):
        raise ValueError("questions must be seating or fixed")
    if questions != "fixed" and (skip_forced or preview_reach):
        raise ValueError("skip_forced and preview_reach change answers unless the questions are fixed")
    if average_suits not in ("", "first", "second", "both"):
        raise ValueError("average_suits must name the first challenger, the second or both")
    if average_suits in ("second", "both") and not also:
        raise ValueError("average_suits names a second challenger, and also names none")
    if all_last_dama not in ("", "first", "second", "both"):
        raise ValueError("all_last_dama must name the first challenger, the second or both")
    if all_last_dama in ("second", "both") and not also:
        raise ValueError("all_last_dama names a second challenger, and also names none")
    if all_last_dama and (questions != "fixed" or not preview_reach):
        raise ValueError("all_last_dama needs fixed questions and preview_reach")
    if all_last_dama and also != challenger:
        # Its check holds only of one network played twice (see `neural.ruler`).
        raise ValueError("all_last_dama compares a checkpoint with itself: also must name the challenger")
    if all_last_dama and average_suits not in ("", "both"):
        raise ValueError("all_last_dama needs both arms asked alike: average_suits must be '' or 'both'")
    if late_rule not in ("", *LATE_RULES):
        raise ValueError(f"late_rule must be one of {', '.join(LATE_RULES)}")
    if late_rule and all_last_dama:
        raise ValueError("late_rule and all_last_dama are two rules of the last hand: a call plays one")
    if late_rule and (questions != "fixed" or not preview_reach):
        raise ValueError("late_rule needs fixed questions and preview_reach")
    if late_rule and also != challenger:
        # As for all_last_dama.
        raise ValueError("late_rule compares a checkpoint with itself: also must name the challenger")
    if late_rule and average_suits not in ("", "both"):
        raise ValueError("late_rule needs both arms asked alike: average_suits must be '' or 'both'")
    if late_rule in LATE_PREMISE and not last_hand_rules:
        raise ValueError(f"late_rule {late_rule} presupposes {LATE_PREMISE[late_rule]}: it is taken only with "
                         "last_hand_rules")
    if last_hand_rules and (all_last_dama or (late_rule and late_rule not in LATE_PREMISE)):
        raise ValueError("last_hand_rules plays both kept rules of the last hand for every player: it takes neither "
                         "all_last_dama nor late_rule decline-last")
    if last_hand_rules and (questions != "fixed" or not preview_reach):
        raise ValueError("last_hand_rules needs fixed questions and preview_reach")
    folder = _ruler_folder(tag) if tag else None
    volume.reload()
    names = [challenger, incumbent, *([also] if also else [])]
    sources = [_checkpoint(run, name) for name in names]
    for source in sources:
        if not source.exists():
            raise FileNotFoundError(f"no checkpoint at {source}")
    with workspace("ruler") as local:
        files = []
        for index, (name, source) in enumerate(zip(names, sources)):
            # Two names may share a file name across runs, and one may be
            # named twice, as a check of the pairing.
            copied = local / f"{index}-{name.replace('/', '--')}.pt"
            shutil.copyfile(source, copied)
            files.append(copied)
        generations = {name: _generation_or_zoo(file) for name, file in zip(names, files)}
        print(
            f"challenger {challenger}.pt generation {generations[challenger]} "
            + (f"and {also}.pt generation {generations[also]} " if also else "")
            + f"against {incumbent}.pt generation {generations[incumbent]}",
            flush=True,
        )
        # Each checkpoint says its own shape (see `model.shape_of`).
        command = [
            sys.executable, "-m", "neural.ruler", str(files[0]), str(files[1]),
            "--games", str(games), "--seed", str(seed), "--questions", questions,
        ]
        if also:
            command += ["--also", str(files[2])]
        if questions == "fixed":
            command += ["--rows", str(rows)]
        if average_suits:
            command += ["--average-suits", average_suits]
        if all_last_dama:
            command += ["--all-last-dama", all_last_dama]
        if late_rule:
            command += ["--late-rule", late_rule]
        for flag, wanted in (("--graphs", graphs), ("--skip-forced", skip_forced),
                             ("--preview-reach", preview_reach), ("--last-hand-rules", last_hand_rules),
                             ("--timing", timing)):
            if wanted:
                command.append(flag)
        report = json.loads(_run_child(command))
    # The checkpoints as the volume names them, not the container's copies.
    if "arms" in report:
        for arm, name in zip(report["arms"], (challenger, also)):
            arm["challenger"] = name
    else:
        report["challenger"] = challenger
    report["incumbent"] = incumbent
    report["run"] = run
    report["generations"] = generations
    text = json.dumps(report, indent=1)
    if folder is not None:
        _keep(folder, f"seed-{seed}.json", text)
        print(f"kept {RULERS}/{tag}/seed-{seed}.json", flush=True)
    return text


@app.function(
    # An L40S, as for the trainers.
    gpu="L40S",
    cpu=16.0,
    memory=65536,
    timeout=6 * 60 * 60,
    volumes={str(VOLUME): volume},
    max_containers=1,
)
def distil(
    teacher: str,
    student: str = "",
    rounds: int = 60,
    games: int = 256,
    lr: float = 2e-4,
    channels: int = 320,
    blocks: int = 24,
    student_planes: str = "mortal",
    attention: bool = True,
    run: str = DEFAULT_RUN,
    name: str = "distilled",
    overwrite: bool = False,
) -> str:
    """Teaches a network another's moves, or the heuristic player's.

    With a `student`, that checkpoint is fine-tuned; without one, a fresh
    network of `channels` by `blocks` is taught from nothing, which is how
    a lineage begins: a network that discards at random has most of the
    game still to discover, and imitation hands it the part that is not
    strategy at all. The teacher has no default and must be named: a
    network of either lineage, since each is served the planes it sees, or
    an empty name for the heuristic player that ships with the game. The
    old default, `w320-run/published`, reads an encoding of the engine's
    planes the engine no longer writes and is refused on loading. The
    student learns the teacher's whole distribution rather than its choice
    alone.

    With `student_planes` set to `engine` the student reads the engine's
    ninety-seven planes instead of Mortal's thousand. The browser plays
    only networks that read Mortal's (see `neural.export`).

    The result goes to the run's directory under `name`, so it can be
    duelled before anything decides to train on from it. A `name` that is
    not one directory name, or names one of the run's own checkpoints
    (latest, best, reference), raises `ValueError`, and a missing
    checkpoint `FileNotFoundError`, both before anything runs, as does
    `FileExistsError` for a product of that name already there unless
    `overwrite` is true; a failed run raises
    `CalledProcessError` carrying its output, and publishes nothing.
    """
    # Checked before the hours of work it names, not after them.
    _product_name(name)
    with workspace(run) as where:
        volume.reload()
        _product_free(run, name, overwrite)
        local = where / "inputs"
        local.mkdir()
        out = where / "out"
        command = [
            sys.executable, "-m", "neural.imitate",
            "--rounds", str(rounds), "--games", str(games), "--lr", str(lr),
            "--channels", str(channels), "--blocks", str(blocks),
            "--student", student_planes,
            "--measure-every", "10", "--measure-games", "512",
            "--out", str(out),
        ]
        if not attention:
            command.append("--no-attention")
        for label, which in (("--resume", student), ("--teacher", teacher)):
            if not which:
                continue
            source = _checkpoint(run, which)
            if not source.exists():
                raise FileNotFoundError(f"no checkpoint at {source}")
            copied = local / (which.replace("/", "--") + ".pt")
            shutil.copyfile(source, copied)
            command += [label, str(copied)]
        answer = _run_child(command, tail=4000)
        return answer + _publish_product(out, run, name)


@app.function(
    gpu="L40S",
    cpu=16.0,
    memory=65536,
    timeout=6 * 60 * 60,
    volumes={str(VOLUME): volume},
    max_containers=1,
)
def rehead(
    teacher: str = "w1012-run/latest",
    resume: str = "",
    rounds: int = 40,
    games: int = 64,
    lr: float = 1e-3,
    batch: int = 2048,
    epochs: int = 2,
    temperature: float = 1.0,
    run: str = DEFAULT_RUN,
    name: str = "mortal-space",
    overwrite: bool = False,
    first_round: int = -1,
) -> str:
    """Teaches one of our networks to answer in Mortal's action space.

    The trunk is the teacher's and does not move; only the last layer is
    replaced, by one over Mortal's forty-six moves, and taught to say what
    the old head said. See `neural/rehead.py`. The result goes to the run's
    directory under `name`, to be duelled against the teacher before
    anything is built on it. A `name` that is not one directory name, or
    names one of the run's own checkpoints (latest, best, reference),
    raises `ValueError`, and a missing checkpoint `FileNotFoundError`, both
    before anything runs, as does `FileExistsError` for a product of that
    name already there unless `overwrite` is true; a failed run raises `CalledProcessError` carrying its
    output, and publishes nothing.

    A student taught further (`resume`) says the round it goes on from,
    `first_round`: the one after the last round the calls that made it
    played, which is the sum of their `rounds` where the first began at
    round 0, since only a call that ran all its rounds published it. A
    round's deals come from the seed and the round's number, so one resumed
    at round 0 was dealt the rounds it had learnt a second time; a `resume`
    without a `first_round` raises `ValueError` before anything runs.
    """
    # Checked before the hours of work it names, not after them.
    _product_name(name)
    if resume and first_round < 0:
        raise ValueError(
            "a resumed re-heading needs first_round, the round after the last its student was taught, "
            "or it is dealt the rounds it has learnt again (see neural/rehead.py)"
        )
    with workspace(run) as where:
        volume.reload()
        _product_free(run, name, overwrite)
        out = where / "out"
        source = _checkpoint(run, teacher)
        if not source.exists():
            raise FileNotFoundError(f"no checkpoint at {source}")
        local = where / "teacher.pt"
        shutil.copyfile(source, local)
        command = [
            sys.executable, "-m", "neural.rehead",
            "--teacher", str(local),
            "--rounds", str(rounds), "--games", str(games), "--lr", str(lr),
            "--batch", str(batch), "--epochs", str(epochs),
            "--temperature", str(temperature),
            "--out", str(out),
        ]
        if first_round >= 0:
            command += ["--first-round", str(first_round)]
        if resume:
            found = _checkpoint(run, resume)
            if not found.exists():
                raise FileNotFoundError(f"no checkpoint at {found}")
            carried = where / "student.pt"
            shutil.copyfile(found, carried)
            command += ["--resume", str(carried)]
        answer = _run_child(command, tail=4000)
        return answer + _publish_product(out, run, name)


# The longest the smoke test may run, and the longest each of its two
# trainers may: together they end inside it, with five minutes left for the
# rest. Each was let run forty minutes, so a child that ran its time out
# raised past the report, and two slow ones met the function's own
# timeout, which stopped the test with the report unwritten.
SMOKE_TIMEOUT = 45 * 60
SMOKE_PART_TIMEOUT = 20 * 60
# The smoke test's scratch. Nothing in it is published, and no trainer
# resumes from what an earlier test left in it.
SMOKE_OUT = Path("/scratch/smoke")


def _written(output: str | bytes | None) -> str:
    """What a child stopped by its timeout had written, as text: on Linux
    `subprocess` hands it over as bytes whatever `text` asked for, and as
    nothing at all when the child wrote nothing."""
    if output is None:
        return ""
    return output.decode(errors="replace") if isinstance(output, bytes) else output


def _smoke_part(name: str, command: list[str], kept: int) -> tuple[list[str], bool]:
    """Runs one of the smoke test's trainers for at most
    `SMOKE_PART_TIMEOUT` seconds, and answers what the report says of it:
    how it ended, the last `kept` characters it wrote, and its stderr when
    it failed or was stopped, and whether it did either. Printed as soon as
    it is known, so a part that finished is in the log whatever becomes of
    the next."""
    try:
        result = subprocess.run(
            command,
            cwd="/src",
            env=_environment(compiled=True),
            capture_output=True,
            text=True,
            # As for the trainers: a byte that is not UTF-8 must not end the
            # test without its report.
            encoding="utf-8",
            errors="replace",
            timeout=SMOKE_PART_TIMEOUT,
        )
        part = [f"{name} exit={result.returncode}", (result.stdout or "")[-kept:]]
        failed = result.returncode != 0
        if failed:
            part.append((result.stderr or "")[-2500:])
    except subprocess.TimeoutExpired as stopped:
        part = [
            f"{name} stopped after {SMOKE_PART_TIMEOUT}s",
            _written(stopped.stdout)[-kept:],
            _written(stopped.stderr)[-2500:],
        ]
        failed = True
    print("\n".join(part), flush=True)
    return part, failed


@app.function(
    gpu="L40S",
    cpu=8.0,
    memory=32768,
    timeout=SMOKE_TIMEOUT,
    volumes={str(VOLUME): volume},
)
def smoke() -> str:
    """A tiny round end to end: both engines load, self-play runs, the
    learning step runs, a checkpoint is written. Cheap, and it fails for
    the same reasons the real run would. Each part of the report is
    printed as soon as it is known as well as returned: the container's
    output is what streams back to a `modal run`, and a return value alone
    shows nothing. A trainer that exited with an error or was stopped by
    its timeout fails the call once both have been tried, with the report
    as the error's message: answered as text, `modal run ...::smoke` ended
    well whichever trainer crashed, and a script that went by its status
    went ahead."""
    import torch

    import libriichi
    import riichi_py

    report = [
        f"torch {torch.__version__} cuda={torch.cuda.is_available()} "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
        f"riichi_py planes={riichi_py.PLANES} actions={riichi_py.ACTIONS} "
        f"oracle={riichi_py.ORACLE_PLANES}",
        f"libriichi obs={libriichi.consts.obs_shape(4)}",
        f"cpus={os.cpu_count()}",
    ]
    print("\n".join(report), flush=True)
    out = SMOKE_OUT
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    part, stopped = _smoke_part("train", [
        sys.executable, "-m", "neural.train",
        "--generations", "1", "--games", "24", "--batch", "512", "--epochs", "1",
        "--measure-every", "1", "--measure-games", "8",
        "--replay-rounds", "2", "--replay-steps", "4",
        "--amp", "--compile",
        "--out", str(out),
    ], kept=2500)
    report += part
    failed += ["train"] if stopped else []
    # Mortal's fine-tuning too, from the published Mortal on the volume,
    # into scratch: nothing is published.
    volume.reload()
    origin = _checkpoint("mortal-run", "zoo/mortal_298k")
    if origin.exists():
        local = out / "origin.pt"
        shutil.copyfile(origin, local)
        part, stopped = _smoke_part("train_mortal", [
            sys.executable, "-m", "neural.train_mortal",
            "--mortal", str(local), "--rounds", "1", "--games", "16", "--batch", "512",
            "--measure-every", "1", "--measure-games", "8",
            "--amp", "--compile", "--out", str(out / "mortal"),
        ], kept=1500)
        report += part
        failed += ["train_mortal"] if stopped else []
    else:
        missing = f"no Mortal at {origin}; its trainer not tried"
        print(missing, flush=True)
        report.append(missing)
    if failed:
        raise RuntimeError(f"smoke test failed: {', '.join(failed)}\n" + "\n".join(report))
    return "\n".join(report)


@app.local_entrypoint()
def main(generations: int = 40, games: int = 1024, batch: int = 4096,
         target_kl: float = 0.0, baseline_batch: int | None = None) -> None:
    print(train.remote(generations=generations, games=games, batch=batch,
                       target_kl=target_kl, baseline_batch=baseline_batch))
