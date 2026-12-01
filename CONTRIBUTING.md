# How we work

The rules come from the plan's ground rules ([docs/plan.md](docs/plan.md)): GPU
parts first and extras last, one switch and one file per part, every reported
number from the same test on a Colab T4 and compared only inside one session,
and a part's number counts only after it passes its check.

## Branches

- **`main`** always runs. With every switch off it behaves exactly like the
  tag `baseline-v0`.
- **One branch per part**, cut from `main` and named after the part:

  | Part | Branch | Switch |
  |---|---|---|
  | Part 0. Baseline | `infra/s1-timers` | none |
  | Setup: compiler, build check, first look at D | `infra/setup` | none |
  | Starter for the two kernel lanes: stubs, tests, Colab notebook | `infra/team-starter` | none |
  | First real run on Colab: the fixes it turned up, and the hand-off cell | `infra/colab-first-run` | none |
  | The baseline on a T4: `make baseline-t4` and the notebook cell that measures it | `infra/t4-baseline` | none |
  | Work cells for any part, and measuring a part off against on: `make measure-part` and its notebook cell | `infra/partner-cells` | none |
  | The docs for Colab only: README, CONTRIBUTING, the plan, the kernels guide | `infra/colab-docs` | none |
  | The A/A check of the measuring method, and its record | `infra/aa-check` | `OPT_AA_CHECK`, which nothing reads |
  | One Colab notebook per step, and the docs for them | `infra/notebooks`, `infra/notebooks-2` | none |
  | The level check: `bench/levels.py` | `infra/level-check` for its code, `infra/level-records` for its records | none |
  | Part 1. Our CUDA kernel `expand`, plain version | `infra/part1-expand` | none: the agent is unchanged |
  | Part 1. Our CUDA kernel `pick`, plain version | `infra/part1-pick` | none: the agent is unchanged |
  | A. GPU move pick | `opt/a-gpu-pick` | `OPT_GPU_PICK` |
  | B. Compact screens | `opt/b-compact-screens` | `OPT_COMPACT_SCREENS` |
  | D. Training in float16 | `opt/d-train-math` for its records; its code came in as `opt/d-fp16` and `opt/d-settings` | `OPT_FP16`, `OPT_CHANNELS_LAST`, `OPT_CUDNN_BENCHMARK`, `OPT_FUSED_ADAM` |
  | E. Tuned kernels | `opt/e-tuned-kernels` | not named yet |
  | I. Train-ahead on a second stream (stretch) | `opt/i-train-ahead` | `OPT_TRAIN_AHEAD` |
  | L1. GPU-resident replay buffer | `opt/l1-gpu-buffer` | `OPT_GPU_BUFFER` |
  | L2. GPU compare and hash kernels | `opt/l2-gpu-compare` | `OPT_GPU_COMPARE` |
  | L3. Overlap with CUDA streams | `opt/l3-overlap` | `OPT_OVERLAP` |
  | C. Direct sampling (extra) | `opt/c-fast-sample` | `OPT_FAST_SAMPLE` |
  | F. Skip the unused head (extra) | `opt/f-skip-unused-head` | `OPT_SKIP_UNUSED_HEAD` |
  | G. Train once per distinct screen (extra) | `opt/g-batch-dedup` | `OPT_BATCH_DEDUP` |
  | H. Reuse the guess (extra) | `opt/h-reuse-guess` | `OPT_REUSE_GUESS` |

  The order the parts are built in is in [docs/plan.md](docs/plan.md). A second
  try at the same part gets a suffix, e.g. `opt/a-gpu-pick-parallel-scan`.
- **Attempts that don't pay off stay as branches.** Don't delete them: they
  become the report's "what didn't help".

Start a branch: your part's notebook in `notebooks/` switches to its branch
(for Part 1, `06_part1_pick` and `07_part1_expand`). A branch GitHub does not
have yet starts from `main`. The same from a terminal:

```bash
git switch main && git pull
git switch -c opt/a-gpu-pick
```

Before merging, bring in what others merged:
`git fetch origin && git merge origin/main`. Each lane edits its own files, so
this merge should never conflict; if it does, run `git merge --abort` and ask.

## The two kernel lanes

Each kernel has one owner, who takes it from the plain version (Part 1) through
the part of the agent that uses it (A or B) to the tuned version (E).
[docs/kernels.md](docs/kernels.md) is the walk-through.

| Lane | Files it owns | Check |
|---|---|---|
| expand | `kernels/expand.cu`, later `opt/compact_screens.py` | `make test-expand` |
| pick | `kernels/pick.cu`, later `opt/gpu_pick.py` | `make test-pick` |

`kernels/goose.h`, `goose_cuda.py` and the tests are shared between the lanes
and the agent: talk to Matt before changing one. The kernels are written and
checked on a Colab T4 (cell 5 of `06_part1_pick` or `07_part1_expand`). The tests
compare them with saved data, not with a machine. When a lane's tests pass, its
owner saves the branch and opens a pull request.

## Switches

- Every improvement is one environment variable named `OPT_<NAME>`, off by
  default, e.g. `OPT_GPU_PICK=1`. Read it with
  `eval_common.env_flag("OPT_GPU_PICK", False)`, with the switch's full name
  written out: `make measure-part` checks that some code names the switch
  before it starts measuring.
- A part's code lives in its own file under `opt/`, e.g. `opt/gpu_pick.py`. It
  plugs into the agent through a few lines tagged with the part's letter, e.g.
  `# [OPT D]` in `custom_agents/action.py`.
- With a switch off, the code path is exactly the original one.
- If a switch needs our kernels and `kernels/libgoose.so` is missing or will
  not load, print a warning and fall back to the original Python path, so a
  teammate without a working build can still run the agent.
- Add every new switch to the table below in the same branch.
- `PROF_*` switches are measurement tools, not improvements: they never go in
  this table (see README "Measuring").

Switches that exist in `main`:

| Switch | Part | What it turns on |
|---|---|---|
| `OPT_FP16` | D | The training step runs in float16 under autocast, with a gradient scaler (`opt/train_math.py`). The weights and the guess stay 32-bit. A labeled variant: the arithmetic differs |
| `OPT_CHANNELS_LAST` | D | The network keeps its numbers in the channels-last layout, for the training step and the guess (`opt/train_math.py`). The same math in another order, so the last digits can differ |
| `OPT_CUDNN_BENCHMARK` | D | cuDNN times its convolution algorithms on the first batch of each size and keeps the fastest (`torch.backends.cudnn.benchmark`). The same math; the last digits can differ |
| `OPT_FUSED_ADAM` | D | Adam updates all the weights in one fused operation (`fused=True`), with the agent's own settings. The same update to within rounding |

D's three settings are put on the model and the optimizer right after the agent has
built them, at the first move and at every new level. Several switches can be measured
together: a part's measuring notebook names them (D's is `03_D_float16`), or run:

```bash
make measure-part SWITCH="OPT_FP16 OPT_CHANNELS_LAST OPT_CUDNN_BENCHMARK OPT_FUSED_ADAM" STAGES=1
```

The "off" runs still have no switch at all.

## Measuring a part

Every number in the report comes from a Colab T4, measured the agreed way
([docs/plan.md](docs/plan.md), "How results are measured"). A part's measuring
notebook does it for one session in about 40 to 55 minutes:
`make measure-part SWITCH=OPT_...`. It commits the record
`docs/results/<switch>.md` to your branch and pushes it. Measure in three
sessions on different days; the record says when the result counts.

## Merging into `main`

A part's branch (`opt/...`) merges through a pull request. Copy this checklist
into its description:

```
- [ ] One part, its switch off by default, its code in its own file
- [ ] `make test` passes
- [ ] The part's check and its result: exact match with the saved references /
      move for move / level check (if a check is still running or not built
      yet, say so)
- [ ] A link to the part's record, docs/results/<switch>.md on the branch, and
      what it says under "Does it count?"
- [ ] docs/contributions.md updated
```

The report's final numbers come from `20_final_measurements`: each switch
alone, then all of them together, each measured the agreed way. A merge
needs the part's own record. Every reported number comes from a Colab T4; a
session on another GPU stays in the record but never counts.

Setup and measurement branches (`infra/...`) add no switch and leave the agent
unchanged. They are fast-forwarded into `main` once `make test` passes on
Colab. Part D's code comes in the same way, as hand-off files, with its
switches off by default; it is measured on `opt/d-train-math`, and its numbers
count only after its check and its record, like any part's. A kernel lane's
`infra/part1-...` branch comes in through a pull request once its owner's
`make test-expand` or `make test-pick` passes on a Colab T4.

## Results

`results/` holds raw run output and is ignored by git. Numbers worth keeping
(a summary CSV, a chart) go in `docs/results/` and are committed with the
branch that produced them, together with that run's `results/env.json`.
`make baseline-t4` and `make measure-part` do this themselves: each session
gets its own folder of raw files, and the record has one row per session.

## Commits

- Commit under your own name and the email on your GitHub account. In Colab,
  type them into the notebook's details cell, near the top: its save and
  measuring cells commit under them. The professor grades individual contributions, and commit
  history is part of the evidence.
- Never commit `.env`, API keys or GitHub tokens.
