# StochasticGoose CUDA (CMPE 214)

Course project for CMPE 214 (GPU Architecture & Programming), SJSU, Fall 2026.

The goal is to show the StochasticGoose ARC-AGI-3 agent running faster mainly
through better use of the GPU, with ideas from the class: our own CUDA kernels
on the agent's data path, and GPU settings for the CNN math, which stays in
PyTorch. Each improvement sits behind its own switch, off by default. Every
reported number comes from one RTX 5090. Code can be written and tested on any
NVIDIA GPU, including Colab.

- **Plan:** [docs/plan.md](docs/plan.md) (the parts, their order and how each one is checked)
- **The two kernels:** [docs/kernels.md](docs/kernels.md) (what `expand` and `pick` must do, and how to work on one from Colab)
- **How we work:** [CONTRIBUTING.md](CONTRIBUTING.md) (branches, switches, merging)
- **Who did what:** [docs/contributions.md](docs/contributions.md)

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
  so the baseline stays byte-for-byte identical.
- **`ARC-AGI-3-Agents/agents/structs.py`** comes from
  [arcprize/ARC-AGI-3-Agents](https://github.com/arcprize/ARC-AGI-3-Agents)
  (MIT); see [that folder's README](ARC-AGI-3-Agents/README.md).
- The tag **`baseline-v0`** marks the frozen starting point. It never moves.

## Setup: WSL2 or Linux with an NVIDIA GPU

Clone into your Linux home folder (`~`), not under `/mnt/c` or OneDrive: file
access is much faster there and OneDrive can't corrupt `.git`.

1. Install uv if you don't have it: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Clone and install the pinned environment:
   ```bash
   cd ~
   git clone https://github.com/sauerpatchkid/stochasticgoose-cuda.git
   cd stochasticgoose-cuda
   make setup     # Python 3.12 environment in .venv, exact pinned versions
   make env       # prints GPU, driver, CUDA and PyTorch versions; warns on mismatches
   ```
3. Download the games once: `make games`. An ARC API key is optional: put
   `ARC_API_KEY=...` in a `.env` file at the repo root (free at
   [three.arcprize.org](https://three.arcprize.org)). Without one the toolkit
   uses an anonymous key.
4. Run the baseline: `make smoke`. It plays ls20 for 5,000 moves with a fixed
   seed and logging off, offline, and prints the steady moves per second.

### CUDA compiler

Building our kernels needs the CUDA compiler, `nvcc`. PyTorch brings the
libraries that run GPU code but not the compiler, so get it in one of two ways:

- **`make toolchain`** (what the 5090 machine uses). It downloads NVIDIA's own
  nvcc 12.8.93 packages (87 MB), checks each against a pinned checksum and
  unpacks them into `.toolchain/` inside the repo. No sudo, and nothing outside
  that folder changes; delete the folder to remove it.
- **Or install the full toolkit system-wide.** In WSL2 that is
  `cuda-toolkit-12-8` from NVIDIA's WSL-Ubuntu repository, and never a Linux
  display driver: the Windows driver already serves WSL2.

Either way nvcc must match PyTorch's CUDA version (12.8 here). `make env` shows
which nvcc it found and warns if the versions differ. Colab ships a CUDA toolkit
of its own, in whatever version Colab is on, so the notebook runs
`make toolchain` there too.

### Our kernels

`make kernels` compiles the CUDA sources in `kernels/` into one shared library,
`kernels/libgoose.so`. `goose_cuda.py` loads it with `ctypes` and passes each
kernel the GPU address of a PyTorch tensor, so a kernel works on memory PyTorch
owns and nothing is copied. The library carries no CUDA runtime of its own
(`--cudart shared`): it uses the one PyTorch has loaded, and its kernels run in
PyTorch's CUDA context on its default stream, in order with PyTorch's own work.

The library is built for the GPU of the machine it is built on: `sm_120` on the
RTX 5090, `sm_75` on a Colab T4. The build asks `nvidia-smi` which one that is;
`make kernels ARCH=sm_75` chooses by hand.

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
against the saved references on any NVIDIA GPU; a version that is still a stub
is skipped. [docs/kernels.md](docs/kernels.md) is the walk-through.

## Setup: Google Colab

Open [notebooks/colab_setup.ipynb](notebooks/colab_setup.ipynb) in Colab and
choose a T4 GPU runtime. Cloning this private repo needs a GitHub personal
access token, saved in Colab's Secrets panel as `GH_TOKEN`. It has to be a
**classic** token with the **repo** scope: GitHub does not let a fine-grained
token push to a repo in someone else's account, even for a collaborator.

*Runtime → Run all* clones the repo, installs the same pinned environment and
the CUDA compiler, builds the kernels for the T4, runs the tests and ends with
`READY` or `NOT READY`. The cells after that are for working: switch to your
branch, build and test your kernel, commit and push. Colab wipes the machine
when the runtime disconnects, so push before you stop. Colab numbers are for
development only; reported numbers come from the 5090.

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
| `make baseline` | All of Part 0, the baseline measurements, in one go (about 30 min on the 5090), then `make report` |
| `make baseline-t4` | The baseline on a T4, the agreed way: a throwaway run, 5 timed runs and 1 profiled run of the fixed test (5,000 moves), then the record `docs/results/baseline-t4.md` (about 35 min) |
| `make measure-part SWITCH=OPT_...` | One part's switch off against on, the agreed way: a throwaway run, then 4 off/on pairs that take turns at which goes first (`PAIRS=`), and with `STAGES=1` one profiled pair; then the part's record `docs/results/<switch>.md`, one row per session (about 50 min) |
| `make bench` | 5 fresh 20,000-move runs: steady speed and start-up time, median and range |
| `make bench-stages` | One profiled run: where each move's time goes, stage by stage |
| `make micro` | Microbenchmarks for the metric rows (copies, one-hot, sampling, hashing...) |
| `make reference` | Save the correctness-check references in `tests/reference/` |
| `make det-check` | Do two fixed-seed runs match in deterministic mode? |
| `make report` | Write `docs/results/baseline-v0.md` and its chart from the newest results |
| `make nsys` | Nsight Systems timeline of 2,000 steady moves (needs `nsys`) |

`smoke` and `random-floor` take `GAME=`, `SEED=` and `CAP=`, e.g.
`make smoke GAME=ft09 CAP=10000`.

## Test conditions for every timed run

The plan's fixed test: one game (ls20, which never levels up, so the model and
buffer are never reset mid-run), one seed, a fixed move count, logging and
pictures off (`EVAL_LOG_METRICS=0 EVAL_LOG_TRANSITIONS=0 EVAL_SAVE_VIS=0`) and
games loaded offline. `make smoke` sets all of these.

## Measuring

Speed has two parts. The first moves of every run are slower while
`torch.compile` and cuDNN set up: about 3 s extra on the 5090 once their caches
are warm, and over 30 s on the very first run after an install, while the
caches fill. Every tool reports the **steady speed** (moves per second after
move 2,000) and the **one-time start-up cost** separately, so a change that
affects start-up can't hide inside a speed number.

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
`results/bench/`; `make report` turns the newest `baseline` ones into
`docs/results/baseline-v0.md`, which is committed.

For the optional timeline picture, `make nsys` needs Nsight Systems (`nsys`)
inside WSL2. `make toolchain` does not install it; it comes with the full CUDA
toolkit. Run `make nsys`, then open `results/nsys/ls20-baseline-v0.nsys-rep` in
the Nsight Systems app on Windows.

## Branches and switches

- `main` always runs, and with every `OPT_*` switch off it behaves exactly like `baseline-v0`.
- One branch per part, named after it, e.g. `opt/a-gpu-pick`.
- Each part sits behind its own `OPT_*` environment switch (D has four, one per
  setting), off by default, with its code in its own file under `opt/`. With a
  switch off, the original code path runs.
- A part's branch merges into `main` once `make test` passes, with one
  before-and-after line from the 5090. A part's number counts only after its
  check passes.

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
bench/                    Part 0 benchmarks, reference capture, report; build check; first look at D
tools/                    game download, environment report, CUDA compiler download, `make ready`
tests/                    pytest checks; tests/reference/ holds the saved references
notebooks/                Colab: setup in one Run all, then cells to work on a branch
docs/                     the plan, the two kernels, contribution log, kept results
games.txt                 the games this project uses
```

Run outputs go to `results/`, which git ignores.
