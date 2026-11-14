# How we work

The rules come from the plan's ground rules: only the hot spots become CUDA,
every change is an on/off setting, every reported number comes from the same
test on the same machine, and a change counts only after it passes its
correctness check.

## Branches

- **`main`** always runs. With every switch off it behaves exactly like the
  tag `baseline-v0`.
- **One branch per attempt**, cut from `main` and named after its plan section:

  | Branch | Plan section |
  |---|---|
  | `infra/s1-timers` | 1. Measure the baseline |
  | `infra/setup` | Setup for the CUDA work: compiler, build check |
  | `infra/s2-cuda-pipeline` | 2. Build pipeline and first kernel |
  | `opt/s3-gpu-screens` | 3. Keep screens on the GPU |
  | `opt/s4-batch-sampling` | 4. Pick 64 memories directly |
  | `opt/s5-gpu-pick` | 5. The GPU picks the move |
  | `opt/s6-frame-compare` | 6. Frame comparison and hashing |
  | `opt/s7-overlap` | 7. Work in parallel |
  | `opt/s8-train-math` | 8. Tune the training math |

  A second try at the same section gets a suffix, e.g. `opt/s5-gpu-pick-inverse-cdf`.
- **Attempts that don't pay off stay as branches.** Don't delete them: they
  become the report's "what didn't help".

Start a branch:

```bash
git switch main && git pull
git switch -c opt/s5-gpu-pick
```

Before opening a pull request, bring in what others merged:
`git fetch origin && git rebase origin/main`.

## Switches

- Every optimization is one environment variable named `OPT_<NAME>`, off by
  default, e.g. `OPT_GPU_EXPAND=1`. Read it with
  `eval_common.env_flag("OPT_GPU_EXPAND", False)`.
- With a switch off, the code path is exactly the original one.
- If a CUDA extension fails to build, print a warning and fall back to the
  original Python path, so a teammate without a working build can still run
  the agent.
- Add every new switch to the table below in the same pull request.
- `PROF_*` switches are measurement tools, not optimizations: they never go in
  this table (see README "Measuring").

| Switch | Plan section | What it turns on |
|---|---|---|
| (none yet) | | |

## Pull requests into `main`

Copy this checklist into the pull request description:

```
- [ ] One plan section, one switch (off by default)
- [ ] With the switch off, `make smoke` behaves as before
- [ ] Correctness check passed (say which: unit check against saved reference
      outputs / deterministic first 2,000 moves / statistical check), output pasted
- [ ] Before/after numbers from the 5090: `make bench` and `make micro` with the
      switch off and on (5 repeats each; paste both summaries)
- [ ] `make test` passes
- [ ] docs/contributions.md updated
```

Only numbers from the RTX 5090 are reported. Numbers from Colab or other GPUs
are fine for development but stay out of the results tables.

## Results

`results/` holds raw run output and is ignored by git. Numbers worth keeping
(a summary CSV, a chart) go in `docs/results/` and are committed with the pull
request that produced them, together with that run's `results/env.json`.

## Commits

- Commit under your own name and the email on your GitHub account
  (`git config user.name`, `git config user.email`). The professor grades
  individual contributions, and commit history is part of the evidence.
- Never commit `.env`, API keys or GitHub tokens.
