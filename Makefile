# StochasticGoose CUDA (CMPE 214): common commands.
# Override the variables on the command line, e.g.  make smoke GAME=ft09 CAP=5000
#
# Every timed run uses the plan's fixed test conditions (Section 1.2): one game,
# one seed, a fixed move cap, logging and pictures off, and games loaded OFFLINE
# so no network call can land inside a measurement.

GAME ?= ls20
SEED ?= 0
CAP  ?= 2000

RUN_ENV = PYTHONHASHSEED=0 EVAL_SEED=$(SEED) EVAL_MAX_ACTIONS=$(CAP) \
          EVAL_LOG_METRICS=0 EVAL_LOG_TRANSITIONS=0 EVAL_SAVE_VIS=0

.PHONY: setup env games game-versions smoke random-floor test clean

setup:          # create .venv with the pinned versions (Python 3.12)
	uv sync --frozen

env:            # record GPU, driver, CUDA, PyTorch and WSL versions in results/env.json
	uv run --frozen python tools/env_report.py

games:          # one-time download of the games in games.txt into environment_files/
	uv run --frozen python tools/fetch_games.py

game-versions:  # list the game versions cached in environment_files/
	uv run --frozen python tools/fetch_games.py --list

smoke:          # baseline agent on one game, offline; prints moves per second
	$(RUN_ENV) uv run --frozen python run_local.py --game=$(GAME) --offline

random-floor:   # same loop with the no-model random agent: the game engine's own speed
	$(RUN_ENV) uv run --frozen python run_local.py --game=$(GAME) --agent=random --offline

test:           # plumbing checks (CPU or GPU)
	uv run --frozen pytest -q

clean:          # delete run outputs (keeps results/env.json)
	rm -rf results/runs
