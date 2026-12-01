# StochasticGoose CUDA (CMPE 214)

Course project for CMPE 214 (GPU Architecture & Programming), SJSU, Fall 2026.

The goal is to show the StochasticGoose ARC-AGI-3 agent running faster mainly
through better use of the GPU, with ideas from the class: our own CUDA kernels
on the agent's data path, and GPU settings for the CNN math, which stays in
PyTorch. Each improvement sits behind its own switch, off by default.
Everything is built, tested and measured on Google Colab with a T4 GPU, and
every reported number comes from there.

- **Plan:** [docs/plan.md](docs/plan.md) (the parts, their order and how each one is checked)
- **The two kernels:** [docs/kernels.md](docs/kernels.md) (what `expand` and `pick` must do, and how to work on one from Colab)
- **How we work:** [CONTRIBUTING.md](CONTRIBUTING.md) (branches, switches, merging)
- **Who did what:** [docs/contributions.md](docs/contributions.md)
- **Kept results:** [docs/results/](docs/results/README.md) (the T4 baseline, and one record per part)

## Where the code comes from

- **StochasticGoose** is by Dries Smit at Tufa Labs, first place in the
  ARC-AGI-3 Preview Agent Competition:
  [DriesSmit/ARC3-solution](https://github.com/DriesSmit/ARC3-solution).
  That repository has no license file; we use it here for coursework, with credit.
- **The baseline** is that agent as instrumented in Matt's capstone repo
  (`sauerpatchkid/ARC3-solution` at commit `f7c611b`): reproducible seeding,
  xxhash duplicate checks, `torch.compile` with CUDA graphs, an in-process game
  runner and logging switches. These files are copied from that commit
  unchanged: `custom_agents/action.py`, `custom_agents/view_utils.py`,
  `utils.py`, `eval_common.py`, `run_local.py`, `random_agent.py`. Some of their
  comments mention capstone tools that aren't in this repo; they're left as-is
  so the baseline stays byte-for-byte identical. The only lines added since
  are tagged: `# [PROF]` for the stage timers, and `# [OPT D]` and the like
  where a part plugs in. With every switch off they do nothing.
- **`ARC-AGI-3-Agents/agents/structs.py`** comes from
  [arcprize/ARC-AGI-3-Agents](https://github.com/arcprize/ARC-AGI-3-Agents)
  (MIT); see [that folder's README](ARC-AGI-3-Agents/README.md).
- The tag **`baseline-v0`** marks the frozen starting point. It never moves.

## Setup: Google Colab

Every step of the project has its own Colab notebook in
[notebooks/](notebooks/README.md), numbered in the order the project runs them.
Open one from GitHub in Colab (*File → Open notebook → GitHub*, this repo,
branch `main`) and choose a T4 GPU runtime. Cloning this private repo needs a
GitHub personal access token, saved in Colab's Secrets panel as `GH_TOKEN`. It
has to be a **classic** token with the **repo** scope: GitHub does not let a
fine-grained token push to a repo in someone else's account, even for a
collaborator.

Every notebook starts the same way: your name and email, the GPU, the clone,
and the setup (the pinned environment, the CUDA compiler, and the kernels built
for the T4, ending with `READY`). Then come the step's own cells, and the last
cell packs everything the run printed into one zip and downloads it.

| Notebook | What it is for |
|---|---|
| `00_setup_check` | Is this session ready? Its apply run brings in hand-off files of notebooks and docs |
| `02_aa_check` | The measuring method with a switch nothing reads: it must show no difference |
| `03_D_float16` | Part D: a probe of its settings, the apply of its code, and its measuring sessions |
| `04_level_check` | The level check: its code, its size, the unchanged agent twice, and a part's check |
| `06_part1_pick`, `07_part1_expand` | Part 1's two kernels: your branch, build and check, save |
| the others | Outlines of the steps still to come |

Run all is for the start of a session; after that, run cells one at a time.
Colab wipes the machine when the runtime disconnects, so save before you stop.
`notebooks/colab_setup.ipynb` is the old single notebook. It stays until the
numbered ones have replaced it.

## Without Colab

The same commands work on any Linux machine with an NVIDIA GPU, but no number
for the report comes from one:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # uv, if you don't have it
git clone https://github.com/sauerpatchkid/stochasticgoose-cuda.git
cd stochasticgoose-cuda
make setup       # Python 3.12 environment in .venv, exact pinned versions
make toolchain   # the CUDA 12.8 compiler, in .toolchain/
make ready       # builds the kernels for this GPU and checks the machine
make test
```

`make games` downloads the games once. An ARC API key is optional: put
`ARC_API_KEY=...` in a `.env` file at the repo root (free at
[three.arcprize.org](https://three.arcprize.org)). Without one the toolkit
uses an anonymous key. `make smoke` then plays ls20 for 5,000 moves with a fixed
seed and logging off, offline, and prints the steady moves per second.

### CUDA compiler

Building our kernels needs the CUDA compiler, `nvcc`. PyTorch brings the
libraries that run GPU code but not the compiler. `make toolchain`, which the
Colab notebook runs, downloads NVIDIA's own nvcc 12.8.93 packages (87 MB),
checks each against a pinned checksum and unpacks them into `.toolchain/`
inside the repo. No sudo, and nothing outside that folder changes; delete the
folder to remove it. A system-wide CUDA 12.8 toolkit works too.

Either way nvcc must match PyTorch's CUDA version (12.8 here). `make env` shows
which nvcc it found and warns if the versions differ. Colab ships a CUDA toolkit
of its own, in whatever version Colab is on, so the notebook runs
`make toolchain` there.

### Our kernels

`make kernels` compiles the CUDA sources in `kernels/` into one shared library,
`kernels/libgoose.so`. `goose_cuda.py` loads it with `ctypes` and passes each
kernel the GPU address of a PyTorch tensor, so a kernel works on memory PyTorch
owns and nothing is copied. The library carries no CUDA runtime of its own
(`--cudart shared`): it uses the one PyTorch has loaded, and its kernels run in
PyTorch's CUDA context on its default stream, in order with PyTorch's own work.

The library is built for the GPU of the machine it is built on: `sm_75` on a
Colab T4. The build asks `nvidia-smi` which GPU that is; `make kernels
ARCH=sm_75` chooses by hand.

`make ready` tells you whether a machine can work on the kernels: it builds the
library, checks the GPU, the compiler and a check kernel, says where each of our
kernels stands, and ends with `READY` or `NOT READY`.

`make build-check` goes further: it runs a kernel on PyTorch tensors, keeps
doing so next to a running agent, and times what one kernel call costs from
Python.

The two kernels of the project are `expand` (`kernels/expand.cu`) and `pick`
(`kernels/pick.cu`). Their contracts are in `kernels/goose.h`, and each has a
plain and a tuned version. Both files start as stubs that compile and return
"not written yet". `make test-expand` and `make test-pick` check a kernel
against the saved references on the T4 (or any NVIDIA GPU); a version that is
still a stub is skipped. [docs/kernels.md](docs/kernels.md) is the walk-through.

## Commands

| Command | What it does |
|---|---|
| `make setup` | Create `.venv` with the pinned versions |
| `make env` | Record GPU, driver, CUDA, PyTorch and package versions in `results/env.json` |
| `make toolchain` | Put the CUDA 12.8 compiler (`nvcc`) in `.toolchain/`: no sudo, 87 MB download |
| `make kernels` | Compile `kernels/` into `kernels/libgoose.so` with nvcc, for this machine's GPU |
| `make ready` | Is this machine ready to work on the kernels? GPU, compiler, library, each kernel's state |
| `make test-expand`, `make test-pick` | One kernel against the saved references (needs a GPU) |
| `make build-check` | Run the check kernels on PyTorch tensors and next to a running agent; time one kernel call |
| `make d-first-look` | Time the training step and the guess with each training-math setting on, alone and together; the agent is not changed |
| `make games` | Download the games in `games.txt` into `environment_files/` (once) |
| `make game-versions` | List the cached game versions |
| `make smoke` | Baseline agent, one game, offline, logging off; prints the steady moves per second |
| `make random-floor` | The same loop with a no-model random agent: the game engine's own speed |
| `make test` | Plumbing checks on a fake game; no game files needed |
| `make baseline` | The first Part 0 set, as run on the RTX 5090 on Nov 2 (20,000-move runs), then `make report`. On Colab the baseline is `make baseline-t4` |
| `make baseline-t4` | The baseline on a T4, the agreed way: a throwaway run, 5 timed runs and 1 profiled run of the fixed test (5,000 moves), then the record `docs/results/baseline-t4.md` (about 35 min) |
| `make measure-part SWITCH=OPT_...` | One part's switch off against on, the agreed way: a throwaway run, then 4 off/on pairs that take turns at which goes first (`PAIRS=`), and with `STAGES=1` one profiled pair; then the part's record `docs/results/<switch>.md`, one row per session (about 50 min) |
| `make bench` | 5 fresh 20,000-move runs: steady speed and start-up time, median and range (about 90 min on a T4) |
| `make bench-stages` | One profiled run: where each move's time goes, stage by stage |
| `make micro` | Microbenchmarks for the metric rows (copies, one-hot, sampling, hashing...) |
| `make reference` | Save the correctness-check references in `tests/reference/` |
| `make det-check` | Do two fixed-seed runs match in deterministic mode? |
| `make report` | Write `docs/results/baseline-v0.md`, the RTX 5090 record of Nov 2, and its chart from the newest results (`REPORT=` names another record) |
| `make nsys` | Nsight Systems timeline of 2,000 steady moves; needs `nsys`, which Colab does not have |

`smoke` and `random-floor` take `GAME=`, `SEED=` and `CAP=`, e.g.
`make smoke GAME=ft09 CAP=10000`.

## Test conditions for every timed run

The plan's fixed test: one game (ls20, which never levels up, so the model and
buffer are never reset mid-run), one seed, a fixed move count, logging and
pictures off (`EVAL_LOG_METRICS=0 EVAL_LOG_TRANSITIONS=0 EVAL_SAVE_VIS=0`) and
games loaded offline, on a Colab T4. `make smoke`, `make baseline-t4` and
`make measure-part` set all of these; the last two use 5,000 moves.

## Measuring

Speed has two parts. The first moves of every run are slower while
`torch.compile` and cuDNN set up: about 8 s extra on a Colab T4 (the median of
the baseline's timed runs), and longer on the very first run after an install,
while the caches fill. Every tool reports the **steady speed** (moves per second
after move 2,000) and the **one-time start-up cost** separately, so a change
that affects start-up can't hide inside a speed number.

### The agreed way, on Colab

- **Inside one session only.** Speeds are compared only within one Colab
  session (one machine, from start to restart), never across sessions.
- **A part:** `make measure-part SWITCH=OPT_...`, which the part's measuring
  notebook runs (for D, `03_D_float16`). A throwaway run with the switch off, then 4 off/on pairs that take turns
  at which goes first, each a fresh process, and one profiled pair (`STAGES=1`)
  for the time of each stage. Each pair gives one ratio, on over off. The noise
  floor is the largest ratio between two runs with the same setting in that
  session. A session shows the part faster when its smallest ratio is above the
  floor, and slower when its largest is below one over the floor. The result
  counts once three sessions on different days, measuring the same code, agree.
  The record `docs/results/<switch>.md` says all of this, session by session.
- **The switch must be read by name.** Before the first run, `make measure-part`
  checks that some code outside `tests/`, `bench/`, `tools/`, `docs/` and
  `notebooks/` names the switch, so a typo cannot pass for "no speed-up". A
  switch that nothing reads is measured only on purpose, as an A/A check
  (`AA_CHECK=1`).
- **The baseline:** `make baseline-t4`: a throwaway run, five timed runs and one
  profiled run (measured on Nov 19 with the old notebook).
- **The level check:** `bench/levels.py` (the notebook `04_level_check`), for the
  parts that change the arithmetic or the random draws: levels completed over a
  few games and seeds with the part's switches on, against the unchanged agent
  run twice at the same size. A part passes when its total is at least the
  lower of the two.
- **Nothing is lost.** Every row saves the GPU, driver, CPU, RAM, commit,
  switches and session, and is written as soon as its run finishes. The
  notebooks push the record before the session ends and download a copy.

| Switch | What it does |
|---|---|
| `PROF_STAGES=1` | Time every stage of a move. Syncs the GPU at each stage boundary, so it is slightly slower: use it for the breakdown, not for speed |
| `PROF_NVTX=1` | Mark the stages for Nsight Systems and capture 2,000 steady moves |
| `PROF_WARMUP=N` | Moves counted as start-up (default 2000) |

The stage markers in the code are the lines tagged `# [PROF]`; with the
switches off they do nothing.

`make bench`, `make micro` and `make bench-stages` label their output
`baseline` when no `OPT_*` switch is on, and after the switches otherwise
(e.g. `OPT_GPU_PICK=1 make bench` is labelled `gpu_pick`). Outputs go to
`results/bench/`. `make report` turns the newest `baseline` ones into a record
(`docs/results/baseline-v0.md` unless `REPORT=` says otherwise).

`make nsys` makes a timeline picture with Nsight Systems (`nsys`). Colab does
not have it, and the plan does not use it.

## Branches and switches

- `main` always runs, and with every `OPT_*` switch off it behaves exactly like `baseline-v0`.
- One branch per part, named after it, e.g. `opt/a-gpu-pick`.
- Each part sits behind its own `OPT_*` environment switch (D has one per
  setting), off by default, with its code in its own file under `opt/`. With a
  switch off, the original code path runs.
- A part's branch merges into `main` through a pull request once `make test`
  and its check pass, with its record from `make measure-part`. A part's number
  counts only after its check passes.

The list of parts with their branches and switches is in
[CONTRIBUTING.md](CONTRIBUTING.md).

## Layout

```
custom_agents/action.py   the StochasticGoose agent (baseline)
run_local.py              game loop against the in-process arc-agi engine
random_agent.py           no-model agent: times the game loop alone
eval_common.py, utils.py  seeding, move cap, logging switches, output folders
ARC-AGI-3-Agents/         vendored harness types (MIT)
kernels/                  our CUDA kernels (expand.cu, pick.cu, check.cu) and their Makefile; builds libgoose.so
goose_cuda.py             loads libgoose.so with ctypes: one Python function per kernel
prof.py, bench_summary.py stage timers; start-up vs steady speed (Part 0)
bench/                    Part 0 benchmarks and records; off/on pairs for a part (pairs.py); the level check (levels.py); reference capture; build check; first look at D
tools/                    game download, environment report, CUDA compiler download, `make ready`
tests/                    pytest checks; tests/reference/ holds the saved references
notebooks/                Colab: one notebook per step (notebooks/README.md lists them), and the old single notebook
docs/                     the plan, the two kernels, contribution log, kept results
games.txt                 the games this project uses
```

Run outputs go to `results/`, which git ignores.
