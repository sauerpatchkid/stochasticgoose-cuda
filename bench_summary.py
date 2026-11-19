"""bench_summary.py: start-up vs steady-state speed for run_local.py (plan Section 1).

The first moves of every run are slow while torch.compile builds its CUDA graphs
and cuDNN picks its algorithms: about 8 s extra on a Colab T4 (3 s on the RTX
5090) with warm caches, and longer on the first run after an install. So a run's
speed is split in two:

  start-up   the first PROF_WARMUP moves (default 2000); `one_time_s` is how much
             longer they took than the same moves at steady speed
  steady     every move after that; `steady_moves_per_s` is the headline number

At the end of a run, run_local.py prints one line

    SUMMARY {"steady_moves_per_s": ..., ...}

which bench/e2e.py parses, and writes the same dict to <run dir>/summary.json.
"""
import json
import os
import subprocess
import time

import torch

from prof import PROF

ROOT = os.path.dirname(os.path.abspath(__file__))
SWITCH_PREFIXES = ("OPT_", "PROF_", "EVAL_")


def rel(path):
    """`path` relative to the repo root when it is inside it, for printing."""
    try:
        return os.path.relpath(path, ROOT) if os.path.abspath(path).startswith(ROOT) else str(path)
    except ValueError:
        return str(path)


def default_label():
    """Name a benchmark arm after its OPT_* switches, or 'baseline' if none is on."""
    opts = sorted(k[4:].lower() for k, v in os.environ.items()
                  if k.startswith("OPT_") and v not in ("", "0"))
    return "+".join(opts) if opts else "baseline"


def git_info():
    return _git("rev-parse", "--short", "HEAD"), bool(_git("status", "--porcelain",
                                                           "--untracked-files=no"))


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _git(*args):
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT, timeout=10)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class RunClock:
    """Times a run on the monotonic clock. It also reads the system clock
    (time.time) at both ends: under WSL2 the two can drift apart by a few
    percent, and `clock_drift_pct` records how much they did."""

    def __init__(self):
        _sync()
        self.t0, self.r0 = time.perf_counter(), time.time()
        self.t_warm = self.t_end = self.r_end = None

    def tick(self, moves):
        """Call after each move with the move count."""
        if moves == PROF.warmup:
            _sync()
            self.t_warm = time.perf_counter()

    def stop(self):
        """Call right after the game loop, so post-run work never counts."""
        if self.t_end is None:
            _sync()
            self.t_end, self.r_end = time.perf_counter(), time.time()
            PROF.end_window()

    def summary(self, moves, **info):
        self.stop()
        t_end = self.t_end
        total_s = t_end - self.t0
        out = dict(info)
        out.update({
            "moves": moves,
            "total_s": total_s,
            "moves_per_s": moves / total_s if total_s > 0 else None,
            "warmup_moves": PROF.warmup,
            "startup_s": None,
            "one_time_s": None,
            "steady_moves": None,
            "steady_s": None,
            "steady_moves_per_s": None,
        })
        if self.t_warm is not None and moves > PROF.warmup:
            steady_s = t_end - self.t_warm
            steady_rate = (moves - PROF.warmup) / steady_s
            startup_s = self.t_warm - self.t0
            out.update({
                "startup_s": startup_s,
                "one_time_s": startup_s - PROF.warmup / steady_rate,
                "steady_moves": moves - PROF.warmup,
                "steady_s": steady_s,
                "steady_moves_per_s": steady_rate,
            })
        out["clock_drift_pct"] = (100.0 * ((self.r_end - self.r0) - total_s) / total_s
                                  if total_s > 0 else None)
        out.update({
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
            "git_commit": git_info()[0],
            "git_dirty": git_info()[1],
            "switches": {k: v for k, v in sorted(os.environ.items())
                         if k.startswith(SWITCH_PREFIXES)},
            "stages": PROF.summary(),
        })
        return out


def report(clock, agent, **info):
    """Print the steady-speed line and the SUMMARY line; save summary.json."""
    s = clock.summary(agent.action_counter, **info)
    if s["steady_moves_per_s"] is not None:
        print(f"[run_local] steady: {s['steady_moves_per_s']:.1f} act/s over moves "
              f"{PROF.warmup}-{s['moves']}; start-up: first {PROF.warmup} moves took "
              f"{s['startup_s']:.1f}s ({s['one_time_s']:.1f}s one-time)")
    else:
        print(f"[run_local] no steady window: run more than PROF_WARMUP={PROF.warmup} moves")
    if s["clock_drift_pct"] is not None and abs(s["clock_drift_pct"]) > 0.5:
        print(f"[run_local] note: the system clock ran {s['clock_drift_pct']:+.1f}% against the "
              f"monotonic clock this run (all numbers use the monotonic clock)")
    stages = s["stages"].get("stages") if s["stages"] else None
    if stages:
        p = s["stages"]
        print(f"[run_local] stages over {p['window_moves']} moves (profiled {p['moves_per_s']:.1f} "
              f"act/s; {p['boundary_us']:.1f} us per stage boundary removed -> "
              f"{p['net_moves_per_s']:.1f} act/s):")
        for name, st in stages.items():
            print(f"    {name:<16} {st['ms_per_move']:8.3f} ms/move  {100 * st['share']:5.1f}%")
        print(f"    {'other':<16} {p['other_ms_per_move']:8.3f} ms/move  "
              f"{100 * p['other_share']:5.1f}%")
    log_dir = getattr(agent, "log_dir", None)
    if log_dir:
        with open(os.path.join(log_dir, "summary.json"), "w") as f:
            json.dump(s, f, indent=2)
    print("SUMMARY " + json.dumps(s))
    return s
