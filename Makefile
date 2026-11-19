# StochasticGoose CUDA (CMPE 214): common commands.
# Override the variables on the command line, e.g.  make smoke GAME=ft09 CAP=5000
#
# Every timed run uses the plan's fixed test conditions (docs/plan.md): one game,
# one seed, a fixed move cap, logging and pictures off, and games loaded OFFLINE
# so no network call can land inside a measurement.

GAME ?= ls20
SEED ?= 0
CAP  ?= 5000
# REPORT, not NAME: WSL sets NAME to the computer's hostname, which would win.
REPORT ?= baseline-v0

RUN_ENV = PYTHONHASHSEED=0 EVAL_SEED=$(SEED) EVAL_MAX_ACTIONS=$(CAP) \
          EVAL_LOG_METRICS=0 EVAL_LOG_TRANSITIONS=0 EVAL_SAVE_VIS=0

# Plots are only ever saved to files, so matplotlib needs no screen. Saying so
# here also keeps a notebook's own setting from breaking these commands: a
# Jupyter or Colab kernel exports MPLBACKEND for inline plots, this environment
# cannot load that backend, and the game toolkit imports matplotlib.
export MPLBACKEND := Agg

# The project runs in its own environment (.venv). A PYTHONPATH inherited from
# the caller, which a notebook may set, could put other packages in front of it.
unexport PYTHONPATH

.PHONY: setup env toolchain kernels build-check ready test-expand test-pick d-first-look \
        games game-versions smoke random-floor test clean bench bench-stages micro reference \
        det-check report baseline baseline-t4 measure-part nsys

setup:          # create .venv with the pinned versions (Python 3.12)
	uv sync --frozen

env:            # record GPU, driver, CUDA, PyTorch and WSL versions in results/env.json
	uv run --frozen python tools/env_report.py

toolchain:      # put the CUDA 12.8 compiler (nvcc) in .toolchain/: no sudo, 87 MB download
	uv run --no-project --with zstandard python tools/get_nvcc.py

# --- Our CUDA kernels (see README "Our kernels") ------------------------------
# CUDA_HOME is the folder that holds bin/nvcc: the repo's own copy from
# `make toolchain` if it is there, otherwise a system-wide CUDA toolkit, and
# last whatever nvcc is on PATH. tools/env_report.py looks in the same order.
CUDA_HOME ?= $(firstword $(wildcard .toolchain/cuda-12.8 /usr/local/cuda-12.8 /usr/local/cuda) \
                         $(patsubst %/bin/nvcc,%,$(shell command -v nvcc 2>/dev/null)))

kernels:        # compile kernels/ into kernels/libgoose.so with nvcc, for this machine's GPU
	$(MAKE) -C kernels CUDA_HOME="$(abspath $(CUDA_HOME))"

build-check: kernels  # run the check kernels next to a running agent; time one kernel call
	uv run --frozen python bench/build_check.py

ready: kernels        # is this machine ready to work on the kernels? GPU, compiler, library, each kernel
	uv run --frozen python tools/ready.py

# Part 1 and E: one kernel against the saved references (needs a GPU). -rs lists
# what was skipped and why, e.g. a version that is still its starter stub.
test-expand: kernels  # is the expand kernel right yet?
	uv run --frozen pytest -q -rs tests/test_expand.py

test-pick: kernels    # is the pick kernel right yet?
	uv run --frozen pytest -q -rs tests/test_pick.py

# --- D, the training-math settings: a first look, with no change to the agent ---
d-first-look:   # time the training step and the guess with each setting on, alone and together
	uv run --frozen python bench/d_first_look.py

games:          # one-time download of the games in games.txt into environment_files/
	uv run --frozen python tools/fetch_games.py

game-versions:  # list the game versions cached in environment_files/
	uv run --frozen python tools/fetch_games.py --list

smoke:          # baseline agent on one game, offline; prints steady moves per second
	$(RUN_ENV) uv run --frozen python run_local.py --game=$(GAME) --offline

random-floor:   # same loop with the no-model random agent: the game engine's own speed
	$(RUN_ENV) uv run --frozen python run_local.py --game=$(GAME) --agent=random --offline

test:           # plumbing checks (CPU or GPU)
	uv run --frozen pytest -q

clean:          # delete run outputs (keeps results/env.json)
	rm -rf results/runs

# --- Part 0: measure the baseline (see README "Measuring") -------------------
# These are Part 0's first tools, run on the RTX 5090 on Nov 2. They work on any
# GPU and every output records its GPU. On Colab the baseline is `make
# baseline-t4` and a part is `make measure-part` (both below).

bench:          # 5 fresh 20,000-move runs of the fixed test: steady speed, start-up (~90 min on a T4)
	uv run --frozen python bench/e2e.py

bench-stages:   # one profiled 20,000-move run: where each move's time goes (~18 min on a T4)
	uv run --frozen python bench/e2e.py --repeats 1 --stages

micro:          # microbenchmarks for the metric rows (~2 min)
	uv run --frozen python bench/micro.py

reference:      # save the correctness-check references in tests/reference/ (~2 min)
	uv run --frozen python bench/reference.py capture

det-check:      # do two fixed-seed runs match in deterministic mode? (~3 min)
	uv run --frozen python bench/reference.py det

report:         # fill docs/results/$(REPORT).md and its chart from the newest results
	uv run --frozen python bench/report.py --name $(REPORT)

baseline: env bench bench-stages micro reference report det-check  # Part 0's first set (RTX 5090, Nov 2)

# --- The baseline on a Colab T4 (docs/results/baseline-t4.md) ----------------
# The fixed test the agreed way, inside one session: one throwaway run that is not
# counted, five timed runs, then one profiled run for the split of a move, each a
# fresh process; then the record. About 35 minutes on a T4 at CAP=5000. The Colab
# notebook's "Measure the T4 baseline" cell runs this after checking the GPU, and
# commits and pushes the record.
BENCH_RUN = uv run --frozen python bench/e2e.py --game $(GAME) --seed $(SEED) --moves $(CAP)

baseline-t4: env      # the T4 baseline record: throwaway + 5 timed + 1 profiled run (~35 min)
	$(BENCH_RUN) --repeats 1 --label throwaway
	$(BENCH_RUN) --repeats 5
	$(BENCH_RUN) --repeats 1 --stages
	uv run --frozen python bench/report.py --name baseline-t4

# --- One part, off against on, on a Colab T4 (docs/results/<switch>.md) -----
# The agreed way, inside one session: one throwaway run with the switch off, then
# PAIRS off/on pairs that take turns at which goes first, each a fresh process;
# with STAGES=1, one profiled pair as well. Then the part's record. About 50
# minutes on a T4 at CAP=5000 with 4 pairs and the profiled pair. The Colab
# notebook's "Measure my part" cell runs this after checking the GPU, and commits
# and pushes the record to the part's branch.
#   make measure-part SWITCH=OPT_GPU_PICK STAGES=1
#   make measure-part SWITCH=OPT_AA_CHECK AA_CHECK=1    (an A/A check: nothing reads it)
PAIRS ?= 4

measure-part: env     # one part's off/on pairs and its record (~50 min): SWITCH=OPT_...
	uv run --frozen python bench/pairs.py --game $(GAME) --seed $(SEED) --moves $(CAP) \
	  --pairs $(PAIRS) $(foreach s,$(SWITCH),--switch $(s)) \
	  $(if $(filter 1,$(STAGES)),--stages) $(if $(filter 1,$(AA_CHECK)),--aa-check)

nsys: CAP = 4100
nsys:           # Nsight Systems timeline of 2,000 steady moves in results/nsys/ (needs nsys)
	mkdir -p results/nsys
	PROF_NVTX=1 PROF_WARMUP=2000 PROF_CAPTURE=2000 $(RUN_ENV) nsys profile \
	  --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
	  --capture-range=cudaProfilerApi --capture-range-end=stop \
	  --force-overwrite=true -o results/nsys/$(GAME)-$(REPORT) \
	  .venv/bin/python run_local.py --game=$(GAME) --offline
