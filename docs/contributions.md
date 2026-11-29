# Contribution log

Prof. Wang checks each member's contribution twice: an individual-contribution
section in the final report and a presentation evaluation in class. Add a row
whenever you build, measure or write something, in the same branch as the work.

| Date | Who | Part | What (built / measured / wrote) | Branch or PR |
|---|---|---|---|---|
| 2026-11-02 | Matt | Setup | Repo, frozen baseline from capstone `f7c611b`, pinned environment, Colab notebook | `main` |
| 2026-11-02 | Matt | Part 0. Baseline | Stage timers, end-to-end and micro benchmarks, reference capture, deterministic check, report | `infra/s1-timers` |
| 2026-11-14 | Matt | Setup | CUDA compiler without sudo (`make toolchain`); `make env` reports which nvcc it found | `infra/setup` |
| 2026-11-14 | Matt | Setup | Build path for our kernels: `kernels/` to `libgoose.so` to `goose_cuda.py`; build check and the cost of one kernel call (`make build-check`) | `infra/setup` |
| 2026-11-14 | Matt | Setup | First look at the training-math settings: training step and guess timed with each one on (`make d-first-look`) | `infra/setup` |
| 2026-11-14 | Matt | Setup | Docs moved to the Nov 14 plan: parts instead of sections, D before Part 1; the Oct 28 plan kept as `docs/plan-2026-10-28.md` | `infra/setup` |
| 2026-11-17 | Matt | Part 1 | Starter for the two kernel lanes: contracts for `expand` and `pick` in `kernels/goose.h`, stub files, Python wrappers, tests against the saved references (`make test-expand`, `make test-pick`), `make ready`, a build that picks this machine's GPU, and the Colab notebook rebuilt around one Run all | `infra/team-starter` |
| 2026-11-18 | Matt | Setup | First real run of the notebook on a Colab T4, and fixes for what it turned up: the timing script for the training-math settings read the last step's gradients too late (fixed, with a test that fails without the fix); the notebook trims the GitHub token and refuses a value that is not one; a notebook cell that applies a hand-off file, tests it and pushes it | `infra/colab-first-run` |
| 2026-11-18 | Matt | Part 0 on a T4 | The way to measure the baseline on a Colab T4: `make baseline-t4` (a throwaway run, five timed runs, one profiled run); every row saved as its run finishes, with the GPU, driver, CPU, RAM and session; a record with one row per session, its spread and its noise floor (`docs/results/baseline-t4.md`); a notebook cell that measures it, commits the record and pushes it | `infra/t4-baseline` |
| 2026-11-19 | Matt | Part 0 on a T4 | The way to measure one part on a Colab T4: `make measure-part` (a throwaway run, then off/on pairs that take turns at which goes first, and one profiled pair); the switch must be read by the agent's code, so a typo cannot pass for no speed-up; a record per part with one row per session, its noise floor, what it shows, and whether three sessions with the same code agree (`docs/results/<switch>.md`); notebook cells that work for any part, a guard that keeps `tests/reference/` out of a save, a cell that measures a part and pushes its record to the part's branch, and a cell that packs a branch into a file for Claude | `infra/partner-cells` |
| 2026-11-19 | Matt | Setup | The docs reworked for Colab only: README (Colab first, the notebook's sections, the agreed way of measuring), CONTRIBUTING (measuring a part, the pull-request checklist with the part's record), `docs/plan.md` (T4 shares, D as the float16 recipe, the checks still to build, the float16 timings); the Nov 14 plan kept as `docs/plan-2026-11-14.md` | `infra/colab-docs` |
| 2026-11-29 | Matt | D. Training in float16 | The first setting, `OPT_FP16`: the training step in float16 under autocast with a gradient scaler (`opt/train_math.py`), three tagged lines in the agent where it plugs in, and tests that the switch-off path never enters it, that it trains in float16 with finite weights, and that its loss equals the 32-bit loss within rounding | `opt/d-fp16` |
