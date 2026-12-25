# Security and quality checks

The browser game and the Python training extension share a repository but have
separate dependency graphs. An npm audit alone does not cover the PyO3 crates
used by the training extension. `engine/libriichi` is also a standalone Cargo
workspace: the root audit is not a substitute for auditing its own lockfile.

## Reproduce the checks

From the repository root, run `cargo fmt --all --check`,
`cargo clippy --locked --workspace --all-targets -- -D warnings`,
`cargo test --locked --workspace`, `cargo audit`, and
`(cd engine/libriichi && cargo audit)`.
The CI audit tool is pinned to cargo-audit 0.22.2. The build workflow audits
the root graph on every change, and the neural workflow audits the standalone
graph on relevant changes and weekly, with no advisory exemptions.

Build the training extension with `cargo build --locked -p riichi-py` and run
`python3 engine/riichi-py/smoke-test.py`, as CI does on Linux; the script also
finds the library under its Windows and macOS names. This loads the real
extension, checks its observation and legality buffers, and exercises a batch
of legal moves. The Python binding requires Rust 1.85 or newer; CI and the
Modal training image use Rust 1.98.1.

In `web/`, run `npm ci` and then `npm run verify`, which runs the checks of
CI's npm audit and web app jobs; the [README](../README.md#run-and-verify)
lists its steps. Its npm audit, `scripts/npm-audit.mjs`, fails on any
advisory rated low or above. One can be excused there, and none is now: an
excuse holds only while the case is the one reviewed, the same package, used
by the same packages and no others, at the same severity and over the same
versions (a fixed release changes them), with no fix available. CI runs that
audit as a job of its own, so an
advisory or a registry outage fails the audit without stopping the tests.
Generated WASM, third-party runtime files, build output and screenshots are
not linted as handwritten application source.

## Dependency and workflow policy

Dependabot checks both Cargo workspaces, at `/` and `/engine/libriichi`, npm
at `/web`, GitHub Actions at `/`, and pip at `/.github/actions/python-engines`,
the exact CPU export and training tools CI installs, and at `/web/runtime`,
the runtime rebuild's tools. `onnxruntime-web` gets a pull request of its own,
which fails until the runtime is rebuilt at that release (see
[ONNX_RUNTIME.md](ONNX_RUNTIME.md)).
The root Python binding uses PyO3
0.30.1 and explicitly retains the previous GIL requirement. The vendored
observation engine has its own dependency versions (PyO3 0.29.3, which numpy
0.29 holds it to) and must pass its own audit; a clean root audit makes no claim about that separate lockfile.

The Modal training image (`neural/modal_app.py`) is built with the tools CI
tests: Rust 1.98.1, PyTorch 2.8.0, the packages pinned in the python-engines
action's `constraints.txt` (numpy, maturin and PyTorch's dependencies), and
both engines from their lockfiles with `--locked`. An update to those pins
reaches the image only when the app is next deployed. The ONNX export tools,
pinned in `export-constraints.txt` beside it, are CI's alone. CI installs
PyTorch without its dependencies, so that only their pinned releases run, then
fails on any unmet requirement (`pip check`) and on any package that arrived
unpinned.

Actions are pinned to full upstream commit IDs. The JavaScript actions use
Node 24 internally; the application build still uses Node 22. wasm-pack is
pinned to 0.15.0 and installed with Cargo's locked dependency resolution,
instead of an old Node 20 installer requesting `latest`.

The Pages tar is packaged explicitly and uploaded with the pinned Node 24
artifact action: the upstream `upload-pages-artifact` v4 wrapper still embeds
a Node 20 uploader. Keep the artifact named `github-pages` with an
`artifact.tar` file containing the built site.

Every job that builds, installs or tests has only `contents: read`, and
checkouts do not persist credentials. CodeQL's job can upload its findings as
well, the deployment job has Pages and OIDC write permissions, and one job
alone can write to the code: the second of the runtime rebuild
(`reduce-onnx-runtime.yml`). It takes the files the first job built and tested,
five by name, and runs nothing but git to push them to a branch. The rebuild's
Python tools are pinned with every package they need and installed with
`--no-deps`: one that the pins lack fails `pip check`, where pip would have
taken its newest release.

Deployment requires the Rust job (with the root dependency audit), the npm audit, all
three browser shards and the browser-worker parity job to succeed. The
standalone observation-engine audit is reported by the separate neural
workflow; it is not a cross-workflow Pages deployment dependency.

## Going back to an earlier version

Every build of main keeps its site for 14 days. To put a good one back online,
set the repository variable `PUBLISH_OLDER` to `yes` (Settings > Secrets and
variables > Actions > Variables), open that build and run its publish job
again; delete the variable afterwards. Without it a re-run is refused once
main has moved on, since clearing the red mark of an old failed build would
otherwise put its older version online unasked. The next merge publishes main
again, so revert the broken change first. Two cautions: a build from before
this rule kept its site for one day and is refused nothing, and no commit has
been published twice yet, so try this once before it is needed.

## Training and browser-export regressions

Install the pinned CPU training and export tools and both native Python
engines as `.github/actions/python-engines/action.yml` does for CI (the pins
are in `constraints.txt` and `export-constraints.txt` beside it), then run:

```sh
python -m unittest discover -s neural/tests -v
```

The build workflow's browser-worker parity job, which Pages deployment
requires, exports tiny real networks and runs them through the production
`policy.worker.js` and the reduced WASM runtime after `npm ci` in `web/`:

```sh
python -m neural.tests.export_worker_fixture /tmp/policy-worker-fixture
node web/tests/policy-export-parity.mjs /tmp/policy-worker-fixture
```

The same job holds the page's three last-hand rules
(`web/src/lib/trained-move.js`) to the Python wrappers they are written from,
nested as the ruler nests them, and the learner's greedy play by the two
rules self-play plays to those two wrappers:

```sh
python -m neural.tests.export_rules_fixture /tmp/rules-fixture
node web/tests/last-hand-rules-parity.mjs /tmp/rules-fixture
```

The browser export contract is Mortal version 4: 1,012 observation planes,
34 tile positions and 46 actions, with named policy, value and hands outputs.
Engine-plane students and mismatched action heads are rejected before touching
the destination. A fusion checkpoint, which the published network is, is
exported whole: Mortal, our network and the head joining them, with the
legality mask as a second `legal` input. Its half alone is refused, and so is
a fusion without `--float32`, since int8 weights blunt its value head.
The exporter checks real positions
from deterministic native-engine play rather than random binary inputs.
All three heads must be finite, have the expected shape and have mean absolute
error at most 10% of the reference standard deviation (with a 0.01 scale floor).
Best legal actions must agree on at least 90% of non-forced test decisions.
These are export acceptance thresholds, not playing-strength measurements.
Missing runtime-operator metadata fails closed unless the explicit
`--allow-any-operator` development option is supplied; that option never bypasses
the observation/action contract or numerical checks. A validated graph replaces
the destination atomically. Tests cover failed-export preservation, successful
replacement, every non-finite head, legal masks, and real ONNX export/inference.

## Test-server regression coverage

The static fixture server that the browser checks share is a loopback-only
test tool, not part of the published game. It reads files before sending
success headers, uses explicit 400/403/404/405/500 statuses, and constrains
both lexical and symlink-resolved paths to the intended fixture root. Tests
cover successful index/script/tile loads, missing files, malformed encoding,
null bytes, traversal, escaping symlinks, HEAD requests and unsupported
methods.

A successful CodeQL workflow means the scan ran; it does not by itself prove
that every dashboard alert is closed. Review alert records separately rather
than dismissing alerts simply to clear a counter.
