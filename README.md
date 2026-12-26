# Riichi

[Play Riichi Mahjong](https://senegrom.github.io/mahjong/) against Beginner,
Club, Trained, or a custom mix of opponents. The shared Rust rules engine
implements the EMA Riichi Competition Rules, 2025 edition, and is compiled
for the browser and Python training tools.

The app includes normal play, Agent watch, a physical-table editor, a guided
physical game, hand and whole-game review, learning aids, and mjai log
export. All approved Classic, Matisse, and Van Gogh artwork remains
available. See the [mode guide](docs/AGENT_MODES.md) and
[scoring guide](docs/GUIDED_SCORING.md).

## Run and verify

Install Rust, the `wasm32-unknown-unknown` target, wasm-pack, Node satisfying
`web/package.json`, and Chrome/Chromium. CI pins its tools in
[the build workflow](.github/workflows/ci.yml).

```sh
cd web
npm ci
npm run wasm
npm run dev                 # VITE_LAN=1 exposes the dev server to your LAN
npm run verify              # the checks of CI's npm audit and web app jobs, in one command
```

`verify` audits dependencies, builds WebAssembly, runs JavaScript lint and
Svelte diagnostics, builds production assets, and runs unit, browser, offline,
and icon checks. Set `CHROME_BIN` when Chrome is not at the test scripts'
standard locations. No separate dev server is required. `test:unit` and
`test:browser` are useful after a build.

CI runs the same checks in parallel jobs: the npm audit on its own, so that an
advisory or a registry outage cannot stop the tests reporting, and the rest in
three shards that each build the app and run their share of the browser suite;
the third also runs lint, Svelte diagnostics and the unit and icon checks.

The browser suite runs every script even after one fails, then gives each
failed script a second try: one more run, at the end. A script that fails
again fails the suite. One that passes is flaky: the suite passes and prints
`FLAKY <script>: passed on its second try`. A failed script's first-try
screenshots and report are kept in `test-results/first-try/`.
`BROWSER_SHARD=2/3 npm run test:browser` runs one shard, and
`node scripts/browser-suite.mjs --list` prints what it would run. Script names
after `browser-suite.mjs` run only those scripts, whatever the shard.

From the repository root, `./check.sh` runs engine formatting, lint, tests,
the Python binding smoke test, arena games, and randomized legal play.
`./check.sh --web` also runs web verification. Rust dependency auditing is a
separate CI step. On Windows run it from Git Bash, with `PYTHON` naming the
interpreter when `python3` is only the Microsoft Store alias.

## Offline play and the trained model

The game and every playable tile graphic are prepared automatically. Trained is
the default opponent, watch agent and review adviser for a new player; using it
additionally prepares its runtime and the network picked under Game settings →
Trained network (0.1.3000 unless another version is picked).
The app distinguishes a working resident model from a model durably saved for
an offline restart. Check the displayed offline status before disconnecting.

The authoritative identity, precision, sizes, and download location of each
network are in [model-manifest.js](web/src/lib/model-manifest.js), not copied benchmark
numbers in this README. The model is remote; do not export ONNX into
`web/public`. See [runtime and delivery](docs/ONNX_RUNTIME.md).

Production copies only runtime artwork from the art workspace. Source crops,
provenance, and design galleries stay in the repository, but duplicate PNGs
and design-only files do not enter the mandatory offline download. Approved
SVG files are copied without recompression or visual changes. Each build
reports core, runtime, remote-model, and excluded-workspace byte totals.

## Engine and training

The `engine/` workspace supplies the CLI, browser, and Python bindings. The
[rules and engine reference](docs/PLAN.md) lists the rules it enforces, what
it leaves out, and how it is tested.
`neural/` contains self-play, evaluation, export, checkpoint management, and
cloud training. See [training safety](docs/TRAINING_SAFETY.md) for
checkpoints, runs, rewards and the controls on each policy update, and
[the ruler](docs/RULER.md) for measuring one network against another and
reading a series of such measurements by a rule fixed in advance.

Dated benchmark narratives and earlier implementation reports are indexed in
[historical evidence](docs/HISTORY.md). They describe the recorded revision,
not necessarily the currently published network or current operating steps.

## Licence

The GNU AGPL, version 3 or later: see [LICENSE](LICENSE), the vendored engine
notices, and the asset licences. The engine contains Mortal by Equim, and the
Trained networks go on from
[mortal_298k.pth by VoidShine](https://huggingface.co/VoidShine/mortal-298k),
AGPL-3.0, trained further by this project since September 2026, and come under
the same licence. So do the Matisse and Van Gogh tile pictures, made for this
project with ChatGPT; the Classic ones are FluffyStuff's, in the public domain
([web/public/tiles/LICENSE.md](web/public/tiles/LICENSE.md)). What the site hands
out with the game is in [web/public/LICENSE.txt](web/public/LICENSE.txt).
