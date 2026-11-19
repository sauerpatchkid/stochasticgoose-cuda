#!/usr/bin/env python3
"""End-to-end speed of the fixed test, repeated (plan Sections 1.2 and 1.6).

Each repeat is a fresh run_local.py process under the fixed test conditions:
same game, seed and move count, logging off, games loaded offline. The script
prints the median and range of the steady speed and the one-time start-up
cost, and saves one CSV row per repeat in results/bench/. Each row is written
as soon as its repeat finishes, so a repeat that fails loses none before it.

    uv run python bench/e2e.py --moves 5000           # 5 runs of the fixed test on a T4
    uv run python bench/e2e.py --repeats 1 --stages   # one profiled run: stage breakdown
    OPT_GPU_EXPAND=1 uv run python bench/e2e.py       # an optimization (labelled automatically)

Every row records where it ran: the GPU, its driver, the CPU, the RAM and the
session (tools/env_report.py, session_id). Rows from different sessions are
never compared.

E2E_RUNNER, if set, is the command each repeat runs in place of
`python run_local.py`. It is for trying the measuring steps on a machine that
has no games, with tests/fake_runner.py; it is never set for a real number.
"""
import argparse
import csv
import json
import os
import shlex
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from bench_summary import default_label, rel  # noqa: E402
from env_report import machine  # noqa: E402

OUT_DIR = ROOT / "results" / "bench"
FIXED = {"PYTHONHASHSEED": "0", "EVAL_LOG_METRICS": "0",
         "EVAL_LOG_TRANSITIONS": "0", "EVAL_SAVE_VIS": "0"}
# The command each repeat runs (tests swap in a fake game engine here).
RUNNER = (shlex.split(os.environ["E2E_RUNNER"]) if os.environ.get("E2E_RUNNER")
          else [sys.executable, "run_local.py"])
COLUMNS = ["label", "repeat", "game", "seed", "moves", "warmup_moves", "steady_moves_per_s", "one_time_s",
           "startup_s", "total_s", "moves_per_s", "clock_drift_pct", "profiled", "gpu", "torch",
           "git_commit", "git_dirty", "switches",
           "session", "driver", "cpu", "cpu_threads", "ram_gib"]


def run_once(args, log, base_env=None):
    """One fresh process of the fixed test; returns its SUMMARY dict.

    The run gets `base_env` (default: this process's environment) plus the fixed
    test conditions. bench/pairs.py passes the environment of each setting.
    """
    env = dict(os.environ if base_env is None else base_env)
    env.update(FIXED)
    env.update({"EVAL_SEED": str(args.seed), "EVAL_MAX_ACTIONS": str(args.moves),
                "PROF_STAGES": "1" if args.stages else "0"})
    cmd = RUNNER + [f"--game={args.game}", "--offline"]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    summary, tail = None, []
    for line in proc.stdout:
        log.write(line)
        if line.startswith("SUMMARY "):
            summary = json.loads(line[len("SUMMARY "):])
        else:
            tail = (tail + [line.rstrip()])[-25:]
    proc.wait()
    if proc.returncode != 0 or summary is None:
        print("\n".join(tail))
        sys.exit(f"run failed (exit {proc.returncode}); full log: {rel(log.name)}")
    return summary


def summary_row(s, args, **fields):
    """One CSV row from a run's SUMMARY. `fields` fills the columns it lacks (label, repeat, machine)."""
    row = {
        "game": args.game, "seed": args.seed,
        "moves": s["moves"], "warmup_moves": s["warmup_moves"],
        "steady_moves_per_s": s["steady_moves_per_s"],
        "one_time_s": s["one_time_s"], "startup_s": s["startup_s"],
        "total_s": s["total_s"], "moves_per_s": s["moves_per_s"],
        "clock_drift_pct": s["clock_drift_pct"],
        "profiled": args.stages, "gpu": s["gpu"], "torch": s["torch"],
        "git_commit": s["git_commit"], "git_dirty": s["git_dirty"],
        "switches": json.dumps(s["switches"], sort_keys=True),
    }
    row.update(fields)
    return row


def describe(values, fmt):
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    med = statistics.median(values)
    text = f"{fmt.format(med)} (median)"
    if len(values) > 1:
        lo, hi = min(values), max(values)
        text += f", range {fmt.format(lo)}-{fmt.format(hi)}"
        if med:
            text += f" ({100 * (hi - lo) / med:.1f}% spread)"
    return text


def main():
    ap = argparse.ArgumentParser(description="Repeated end-to-end runs of the fixed test.")
    ap.add_argument("--game", default="ls20")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--moves", type=int, default=20000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--stages", action="store_true",
                    help="profile stages (PROF_STAGES=1); slower, for the breakdown only")
    ap.add_argument("--label", default=None, help="name for this arm (default: OPT_* switches)")
    args = ap.parse_args()

    label = args.label or default_label()
    kind = "stages" if args.stages else "e2e"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = OUT_DIR / f"{kind}_{label}_{args.game}_{stamp}"
    where = machine()
    print(f"{kind}: {args.repeats} x {args.moves:,} moves of {args.game}, seed {args.seed}, "
          f"label '{label}', session {where['session']}")

    rows = []
    with open(f"{base}.log", "w") as log, open(f"{base}.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        out.flush()
        for r in range(1, args.repeats + 1):
            s = run_once(args, log)
            row = summary_row(s, args, label=label, repeat=r, **where)
            rows.append(row)
            writer.writerow(row)       # on disk before the next repeat starts
            out.flush()
            steady = s["steady_moves_per_s"]
            print(f"  repeat {r}/{args.repeats}: steady {steady:.1f} moves/s, "
                  f"one-time start-up {s['one_time_s']:.1f} s, total {s['total_s']:.1f} s"
                  if steady is not None else f"  repeat {r}: no steady window (too few moves)")
            if args.stages and s["stages"]:
                with open(f"{base}_r{r}.json", "w") as f:
                    json.dump(s, f, indent=2)

    print(f"\n{label} on {rows[0]['gpu']} ({len(rows)} runs):")
    print(f"  steady speed      {describe([r['steady_moves_per_s'] for r in rows], '{:.1f}')} moves/s")
    print(f"  one-time start-up {describe([r['one_time_s'] for r in rows], '{:.1f}')} s")
    print(f"  {args.moves:,}-move run    {describe([r['total_s'] for r in rows], '{:.1f}')} s")
    if rows[0]["git_dirty"]:
        print("  WARNING: uncommitted changes in tracked files; commit before reporting numbers")
    print(f"Saved {rel(base)}.csv (+ .log)")


if __name__ == "__main__":
    main()
