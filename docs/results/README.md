# Kept results

Numbers worth keeping go here: a record per measurement (a page and its chart)
with the raw files it came from, including the `results/env.json` of the
machine that produced them. Raw run output stays in `results/`, which git
ignores.

- `baseline-t4.md`: the baseline on a Colab T4, where every number in the
  report comes from. `baseline-t4/` holds one folder of raw files per session.
  Speeds are compared only inside one session.
- `<switch>.md`, e.g. `opt-gpu-pick.md`: one part with its switch off against
  on (`make measure-part`, run by the part's measuring notebook). It is
  committed to the part's branch. `<switch>/` holds one folder of raw files per
  session; the record has one row per session and says when three sessions with
  the same code agree.
- `opt-aa-check.md`, on the branch `infra/aa-check`: the A/A check of the
  measuring method, a switch that nothing reads measured off against on.
- `level-check/<size>.md`, on the branch `infra/level-records`: the level check
  at one size (`bench/levels.py`, the notebook `04_level_check`). It lists the
  unchanged agent's two sets of runs and each part's runs, with the verdicts.
  `level-check/<size>/` holds one CSV per set, one row per run.
- `baseline-v0.md`: the baseline on the RTX 5090 (Nov 2), kept as history.
