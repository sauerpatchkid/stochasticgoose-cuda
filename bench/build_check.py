#!/usr/bin/env python3
"""Build check for our CUDA kernels (Setup, before any real kernel is written).

Shows that the whole path works on this machine:

  1. nvcc built kernels/libgoose.so, and it shares PyTorch's CUDA runtime;
  2. Python loaded it with ctypes and a kernel ran on PyTorch tensors;
  3. the kernels keep working next to a running agent, and the agent next to them;
  4. what one kernel call costs from Python.

    make build-check                               # builds the library first
    uv run python bench/build_check.py --quick     # plumbing check on any machine; numbers meaningless

Without a GPU the kernels cannot run. The script then swaps in stand-ins written
in PyTorch, so its own plumbing can still be tested, and says so in its last line.
Writes results/bench/buildcheck_<label>_<time>.csv.
"""
import argparse
import contextlib
import csv
import io
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("EVAL_SEED", "0")
for _name in ("EVAL_LOG_METRICS", "EVAL_LOG_TRANSITIONS", "EVAL_SAVE_VIS"):
    os.environ[_name] = "0"
# The agent makes a run folder on start-up; keep this one out of results/runs.
os.environ.setdefault("EVAL_RESULTS_DIR", tempfile.mkdtemp(prefix="sg_buildcheck_"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.benchmark import Timer  # noqa: E402

import goose_cuda  # noqa: E402
import run_local  # noqa: E402,F401  minimal `agents` package; puts custom_agents/ on sys.path
from action import Action  # noqa: E402
from agents.structs import GameAction, GameState  # noqa: E402
from bench_summary import default_label, git_info, rel  # noqa: E402

OUT_DIR = ROOT / "results" / "bench"
ALL_ACTIONS = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3,
               GameAction.ACTION4, GameAction.ACTION5, GameAction.ACTION6]
COLUMNS = ["label", "item", "median_us", "iqr_us", "samples", "kernels", "gpu", "torch",
           "git_commit", "git_dirty"]


class StandIn:
    """The check kernels written in PyTorch: the same calls as goose_cuda, for machines with no GPU."""

    @staticmethod
    def wait():
        pass

    @staticmethod
    def noop():
        pass

    @staticmethod
    def add_one(x):
        x.add_(1.0)

    @staticmethod
    def roundtrip(gpu_value, value):
        gpu_value.fill_(value)
        return int(gpu_value.item())


class Frame:
    """The four attributes the agent reads. The engine's screens are int8 arrays."""

    def __init__(self, grid):
        self.frame = [grid]
        self.score = 0
        self.state = GameState.NOT_FINISHED
        self.available_actions = ALL_ACTIONS


class Checks:
    """Prints one PASS or FAIL line per check and remembers the failures."""

    def __init__(self):
        self.count, self.failed = 0, []

    def check(self, ok, text):
        self.count += 1
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
        if not ok:
            self.failed.append(text)
        return ok


def cudart_copies():
    """Every CUDA runtime library (libcudart) loaded into this process."""
    try:
        with open("/proc/self/maps") as f:
            return sorted({line.split(None, 5)[-1].strip() for line in f if "libcudart" in line})
    except OSError:
        return []


def check_library(c):
    print("\n1. The library")
    if not goose_cuda.is_built():   # only reachable without a GPU: main() stops earlier with one
        print(f"  SKIP  {rel(goose_cuda.LIB_PATH)} is not built (`make kernels`)")
        return
    c.check(True, f"{rel(goose_cuda.LIB_PATH)} exists")
    goose_cuda.load()
    print(f"        built with {goose_cuda.build_info()}, "
          f"{goose_cuda.LIB_PATH.stat().st_size:,} bytes")
    runtime = goose_cuda.runtime_version()
    c.check(runtime == torch.version.cuda,
            f"it runs on CUDA runtime {runtime}; PyTorch was built with {torch.version.cuda}")
    copies = cudart_copies()
    c.check(len(copies) == 1, f"one CUDA runtime is loaded in this process, not two: "
                              f"{', '.join(rel(p) for p in copies) or 'none found'}")


def check_tensors(c, k, dev):
    print("\n2. A kernel on PyTorch tensors")
    start = torch.arange(1000, dtype=torch.float32, device=dev)
    x = start.clone()
    k.add_one(x)
    c.check(torch.equal(x, start + 1), "add_one changed all 1,000 values of a tensor PyTorch allocated")

    k.add_one(x[100:200])  # a view: it shares x's memory and starts 100 values in
    expect = start + 1
    expect[100:200] += 1
    c.check(torch.equal(x, expect), "on a slice it changed those 100 values and no others")

    n = 1_000_003          # does not fill the last block of 256 threads
    big = torch.zeros(n + 512, device=dev)
    k.add_one(big[:n])
    c.check(bool((big[:n] == 1).all()) and bool((big[n:] == 0).all()),
            f"on {n:,} values it changed every one and nothing past the end")

    slot = torch.zeros(1, dtype=torch.int64, device=dev)
    back = k.roundtrip(slot, 123456789)
    c.check(back == 123456789 and int(slot.item()) == 123456789,
            "a value a kernel wrote on the GPU came back to Python")


def check_agent(c, k, dev, quick):
    """Run a real agent and call our kernels after every one of its moves."""
    print("\n3. Next to a running agent")
    warmup, moves = (12, 20) if quick else (100, 200)
    rng = np.random.default_rng(0)
    scratch = torch.zeros(1024, device=dev)
    slot = torch.zeros(1, dtype=torch.int64, device=dev)
    trained = wrong = 0

    chatter = io.StringIO()   # the agent's own start-up lines; shown only if something breaks
    try:
        with contextlib.redirect_stdout(chatter):
            agent = Action(game_id="buildcheck")
            if quick:
                agent.batch_size = 4
            grid = rng.integers(0, 16, (64, 64)).astype(np.int8)
            # Warm-up, as in bench/micro.py: the buffer fills past one batch and training
            # steps run, so torch.compile has built its CUDA graphs before our kernels join in.
            for move in range(warmup + moves):
                counter = agent.action_counter
                agent.choose_action([Frame(grid)], Frame(grid))
                grid = grid.copy()
                grid[rng.integers(64), rng.integers(64)] = rng.integers(16)
                agent.action_counter += 1
                if move < warmup:
                    continue
                if (counter % agent.train_frequency == 0
                        and len(agent.experience_buffer) >= agent.batch_size):
                    trained += 1
                k.noop()
                k.add_one(scratch)
                if k.roundtrip(slot, move) != move:
                    wrong += 1
            k.wait()
    except Exception:
        print(chatter.getvalue(), end="")
        raise

    c.check(trained > 0, f"the agent played {moves} moves and ran {trained} training steps "
                         "with 3 kernel calls after every move")
    c.check(wrong == 0 and bool((scratch == moves).all()),
            f"every kernel result was right: {moves} values read back, and a tensor counted up to {moves}")
    if dev == "cuda":
        torch.cuda.synchronize()   # raises if any GPU work failed along the way
        c.check(True, "PyTorch reports no GPU error afterwards")


def time_calls(k, dev, quick, min_time):
    """Median time of one call, with the timer bench/micro.py uses."""
    print("\n4. What one kernel call costs from Python")
    slot = torch.zeros(1, dtype=torch.int64, device=dev)
    scores = torch.randn(4101, device=dev)
    g = {"k": k, "slot": slot, "scores": scores, "torch": torch}
    items = [("our kernel: launch, not waiting for it", "k.noop()"),
             ("our kernel: launch, then wait for it", "k.noop(); k.wait()"),
             ("our kernel: launch, then read 8 bytes back", "k.roundtrip(slot, 7)")]
    if dev == "cuda":
        items.append(("for scale: wait on an idle GPU (torch.cuda.synchronize)",
                      "torch.cuda.synchronize()"))
    items.append(("for scale: one PyTorch operation read back (sum of 4,101 scores)",
                  "scores.sum().item()"))
    rows = []
    for item, stmt in items:
        m = Timer(stmt=stmt, globals=g, num_threads=torch.get_num_threads()).blocked_autorange(
            min_run_time=0.02 if quick else min_time)
        rows.append({"item": item, "median_us": round(m.median * 1e6, 3),
                     "iqr_us": round(m.iqr * 1e6, 3), "samples": len(m.times)})
        print(f"  {item:<66} {m.median * 1e6:8.2f} us")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Build check for kernels/libgoose.so.")
    ap.add_argument("--quick", action="store_true",
                    help="few moves and short timings, to check the script runs")
    ap.add_argument("--min-time", type=float, default=1.0,
                    help="seconds of timing per item (default 1.0)")
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    label = args.label or default_label()

    cuda = torch.cuda.is_available()
    dev = "cuda" if cuda else "cpu"
    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
    print(f"build check on {gpu}, PyTorch {torch.__version__}{' (quick)' if args.quick else ''}")
    if cuda and not goose_cuda.is_built():
        sys.exit(f"{rel(goose_cuda.LIB_PATH)} is not built yet: run `make kernels` "
                 "(`make build-check` does it for you)")
    k = goose_cuda if cuda else StandIn
    kernels = "libgoose.so" if cuda else "stand-in (no GPU)"
    if not cuda:
        print("NOTE: no GPU here, so parts 2 to 4 use stand-in kernels written in PyTorch")

    c = Checks()
    check_library(c)
    check_tensors(c, k, dev)
    check_agent(c, k, dev, args.quick)
    rows = time_calls(k, dev, args.quick, args.min_time)

    commit, dirty = git_info()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"buildcheck_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r, label=label, kernels=kernels, gpu=gpu, torch=torch.__version__,
                                 git_commit=commit, git_dirty=dirty))
    print(f"\nSaved {rel(out)}")

    if c.failed:
        print(f"BUILD CHECK FAILED: {len(c.failed)} of {c.count} checks")
        for text in c.failed:
            print(f"  - {text}")
        sys.exit(1)
    if not cuda:
        print(f"NOT A REAL RUN: {c.count} checks passed, but with stand-in kernels (no GPU here)")
    else:
        print(f"BUILD CHECK PASSED: {c.count} checks on {gpu}")


if __name__ == "__main__":
    main()
