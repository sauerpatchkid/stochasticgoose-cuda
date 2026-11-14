# How we work

The rules come from the plan's ground rules ([docs/plan.md](docs/plan.md)): GPU
parts first and extras last, one switch and one file per part, every reported
number from the same test on the same machine, and a part's number counts only
after it passes its check.

## Branches

- **`main`** always runs. With every switch off it behaves exactly like the
  tag `baseline-v0`.
- **One branch per part**, cut from `main` and named after the part:

  | Part | Branch | Switch |
  |---|---|---|
  | Part 0. Baseline | `infra/s1-timers` | none |
  | Setup: compiler, build check, first look at D | `infra/setup` | none |
  | Part 1. Our CUDA kernels `expand` and `pick` | `infra/part1-kernels` | none: the agent is unchanged |
  | A. GPU move pick | `opt/a-gpu-pick` | `OPT_GPU_PICK` |
  | B. Compact screens | `opt/b-compact-screens` | `OPT_COMPACT_SCREENS` |
  | D. Training-math settings | `opt/d-train-math` | `OPT_CUDNN_BENCHMARK`, `OPT_FUSED_ADAM`, `OPT_CHANNELS_LAST`, `OPT_BF16` |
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

Start a branch:

```bash
git switch main && git pull
git switch -c opt/a-gpu-pick
```

Before merging, bring in what others merged:
`git fetch origin && git rebase origin/main`.

## Switches

- Every improvement is one environment variable named `OPT_<NAME>`, off by
  default, e.g. `OPT_GPU_PICK=1`. Read it with
  `eval_common.env_flag("OPT_GPU_PICK", False)`.
- A part's code lives in its own file under `opt/`, e.g. `opt/gpu_pick.py`.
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
| (none yet) | | |

## Merging into `main`

A part's branch (`opt/...`) merges through a pull request. Copy this checklist
into its description:

```
- [ ] One part, its switch off by default, its code in its own file
- [ ] `make test` passes
- [ ] The part's check and its result: exact match with the saved references /
      saved 2,000-move trace / level check (if a level check is still running,
      say so)
- [ ] One before-and-after line from the 5090: the command and both numbers
- [ ] docs/contributions.md updated
```

The report's final numbers come from one ladder run after the code freeze, so a
merge needs only the one line. Only numbers from the RTX 5090 are reported.
Numbers from Colab or other GPUs are fine for development but stay out of the
results tables.

Setup and measurement branches (`infra/...`) add no switch and leave the agent
unchanged. They are fast-forwarded into `main` once `make test` passes.

## Results

`results/` holds raw run output and is ignored by git. Numbers worth keeping
(a summary CSV, a chart) go in `docs/results/` and are committed with the
branch that produced them, together with that run's `results/env.json`.

## Commits

- Commit under your own name and the email on your GitHub account
  (`git config user.name`, `git config user.email`). The professor grades
  individual contributions, and commit history is part of the evidence.
- Never commit `.env`, API keys or GitHub tokens.
