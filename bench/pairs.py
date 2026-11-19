#!/usr/bin/env python3
"""One part's before and after: off/on pairs, the agreed way (PLAN_AND_LOG 2.4).

Everything happens inside one session, on one machine, and every run is a
fresh process of the fixed test:

  1. one throwaway run with the switch off, which is not counted;
  2. --pairs off/on pairs (4 by default). The pairs take turns at which setting
     goes first (off, on / on, off / ...), so a slow drift over the session
     cancels out;
  3. with --stages, one profiled pair (off, then on) with the stage timers on:
     how long each stage of a move takes with the switch off and on.

Each pair gives one ratio: the steady speed with the switch on over the speed
with it off. The noise floor is the largest ratio between two timed runs with
the same setting. A session shows the part faster only when its smallest ratio
is above the floor, and slower only when its largest ratio is below 1/floor.

Every run's row goes to results/bench/pairs_<name>_<game>_<stamp>.csv as soon
as the run finishes. After the last run, the session's files are copied to
docs/results/<name>/<session>/ and the record docs/results/<name>.md is
rewritten from every session folder (bench/pairs_report.py).

    uv run python bench/pairs.py --switch OPT_GPU_PICK --moves 5000 --stages
    uv run python bench/pairs.py --switch OPT_AA_CHECK --aa-check    # an A/A check

Before the first run, each switch must be read somewhere in the agent's code
(a .py file outside tests/, bench/, tools/, docs/ and notebooks/), so a typo
in its name cannot pass for "no speed-up". --aa-check asks for the opposite: a
switch that nothing reads, on purpose, to check the method itself.

Every OPT_* variable in this process's environment is left out of both
settings, so only the switches named here differ between off and on.

--check-only makes those checks and stops before the first run: the notebook's
"Measure my part" cell uses it so that a wrong name stops it at once.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools"))
import e2e  # noqa: E402
import pairs_report  # noqa: E402
from bench_summary import rel  # noqa: E402
from env_report import machine  # noqa: E402

OUT_DIR = ROOT / "results" / "bench"
COLUMNS = (e2e.COLUMNS[:2] + ["arm", "pair", "code", "read_by"] + e2e.COLUMNS[2:])
SWITCH_RE = re.compile(r"(OPT_[A-Z0-9_]+)(?:=([A-Za-z0-9_.-]+))?")
# Top-level folders that hold no agent code: a switch named only there is read by nothing.
NOT_AGENT_CODE = {".git", ".venv", ".toolchain", "tests", "bench", "tools", "docs", "notebooks",
                  "results", "runs", "recordings", "environment_files"}
# What is left out of the code id: records and notes, which never change a run.
NOT_CODE = ("docs/", "notebooks/")


def parse_switches(items):
    """{"OPT_NAME": value} from words like OPT_NAME or OPT_NAME=VALUE (value 1 if not given)."""
    switches = {}
    for item in items:
        for word in item.split():
            m = SWITCH_RE.fullmatch(word)
            if not m:
                sys.exit(f"'{word}' is not a switch. Write it as OPT_NAME or OPT_NAME=VALUE, in capitals, "
                         f"e.g. OPT_GPU_PICK.")
            value = m.group(2) or "1"
            if value == "0":
                sys.exit(f"{word} is the switch turned off. Name the setting the 'on' runs use.")
            switches[m.group(1)] = value
    if not switches:
        sys.exit("No switch given. Name one with --switch, e.g. --switch OPT_GPU_PICK.")
    return dict(sorted(switches.items()))


def record_name(switches):
    """The record's name: opt-gpu-pick for OPT_GPU_PICK=1; several switches joined by '+'."""
    return "+".join(name.lower().replace("_", "-") + ("" if value == "1" else f"-{value.lower()}")
                    for name, value in switches.items())


def readers(name, root=ROOT):
    """The agent's code files that mention `name` as a word, relative to the repo."""
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath).relative_to(root)
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and
                             not (here == Path(".") and d in NOT_AGENT_CODE))
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                path = Path(dirpath) / fn
                try:
                    if pattern.search(path.read_text(errors="replace")):
                        found.append(str(path.relative_to(root)))
                except OSError:
                    continue
    return found


def code_id(root=ROOT):
    """A short id for the code that runs, or None if there are changes that are not committed.

    It is a hash of the files at HEAD outside docs/ and notebooks/, so two commits
    that differ only in records or notes (each session commits its own) have the
    same id. Sessions are only ever counted together when their ids match.
    """
    def git(*args):
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        return done.stdout if done.returncode == 0 else None

    changes = git("status", "--porcelain", "--untracked-files=all")
    files = git("ls-tree", "-r", "HEAD")
    if changes is None or files is None:
        return None
    if any(not line[3:].startswith(NOT_CODE) for line in changes.splitlines() if line.strip()):
        return None
    keep = [line for line in files.splitlines() if not line.split("\t", 1)[-1].startswith(NOT_CODE)]
    return hashlib.sha1("\n".join(keep).encode()).hexdigest()[:7]


def plan(pairs, stages):
    """The runs in order: (setting, pair, profiled)."""
    runs = [("throwaway", "", False)]
    for i in range(1, pairs + 1):
        first, second = ("off", "on") if i % 2 else ("on", "off")
        runs += [(first, str(i), False), (second, str(i), False)]
    if stages:
        runs += [("off", "profiled", True), ("on", "profiled", True)]
    return runs


def main():
    ap = argparse.ArgumentParser(description="Off/on pairs for one part's switch, in one session.")
    ap.add_argument("--switch", action="append", default=[],
                    help="OPT_NAME or OPT_NAME=VALUE, the setting of the 'on' runs (repeat for several)")
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--game", default="ls20")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--moves", type=int, default=5000)
    ap.add_argument("--stages", action="store_true", help="add one profiled pair (stage timers on)")
    ap.add_argument("--aa-check", action="store_true",
                    help="the switch is read by nothing, on purpose: check the method itself")
    ap.add_argument("--expect-gpu", default="Tesla T4",
                    help="sessions on any other GPU are flagged in the record, to be kept apart")
    ap.add_argument("--check-only", action="store_true",
                    help="only check the switches and settings, then stop before the first run")
    args = ap.parse_args()

    switches = parse_switches(args.switch)
    if args.pairs < 3:
        sys.exit(f"--pairs {args.pairs}: the agreed way needs at least 3 pairs.")
    read_by = {name: readers(name) for name in switches}
    unread = [name for name, files in read_by.items() if not files]
    if args.aa_check and len(unread) < len(switches):
        name = next(n for n in switches if read_by[n])
        sys.exit(f"An A/A check needs a switch that nothing reads, and {name} is read in "
                 f"{', '.join(read_by[name])}. Pick a name no code uses, e.g. OPT_AA_CHECK.")
    if unread and not args.aa_check:
        sys.exit(f"Nothing in the agent's code reads {', '.join(unread)}, so the 'on' runs would be "
                 f"the same as the 'off' runs. Check the name: it must be the exact name your code "
                 f"reads. (Searched every .py file outside tests/, bench/, tools/, docs/ and notebooks/.) "
                 f"A switch that nothing reads is measured only on purpose, as an A/A check: "
                 f"--aa-check, or the AA_CHECK box in the notebook.")

    name = record_name(switches)
    if args.check_only:
        for sw, files in read_by.items():
            print(f"{sw}: " + (f"read in {', '.join(files)}" if files else "read by nothing (an A/A check)"))
        print(f"Ready to measure: {args.pairs} pairs; the record will be docs/results/{name}.md")
        return
    code = code_id()
    where = machine()
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("OPT_")}
    left_out = sorted(k for k in os.environ if k.startswith("OPT_"))
    runs = plan(args.pairs, args.stages)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = OUT_DIR / f"pairs_{name}_{args.game}_{stamp}"
    on_text = " ".join(f"{k}={v}" for k, v in switches.items())
    print(f"pairs: {on_text} against off, {args.pairs} pairs, {len(runs)} runs of {args.moves:,} moves "
          f"of {args.game}, seed {args.seed}; session {where['session']}, code "
          f"{code or 'with uncommitted changes'}")
    if args.aa_check:
        print("  A/A check: nothing reads the switch, so both settings run the same code.")
    if left_out:
        print(f"  left out of both settings, from this process's environment: {', '.join(left_out)}")
    if code is None:
        print("  WARNING: there are uncommitted changes. This session will not count with any other.")

    rows, stage_files = [], {}
    with open(f"{base}.log", "w") as log, open(f"{base}.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        out.flush()
        for k, (arm, pair, profiled) in enumerate(runs, 1):
            env = dict(base_env)
            if arm == "on":
                env.update(switches)
            run_args = argparse.Namespace(game=args.game, seed=args.seed, moves=args.moves,
                                          stages=profiled)
            s = e2e.run_once(run_args, log, base_env=env)
            row = e2e.summary_row(s, run_args, label=name, repeat=k, arm=arm, pair=pair,
                                  code=code or "", read_by=";".join(sorted(set(sum(read_by.values(), [])))),
                                  **where)
            rows.append(row)
            writer.writerow(row)       # on disk before the next run starts
            out.flush()
            what = {"throwaway": "off, throwaway"}.get(arm, arm) + (", profiled" if profiled else "")
            pair_text = f", pair {pair}" if pair not in ("", "profiled") else ""
            steady = s["steady_moves_per_s"]
            print(f"  run {k}/{len(runs)} ({what}{pair_text}): "
                  + (f"steady {steady:.2f} moves/s, whole run {s['total_s']:.0f} s"
                     if steady is not None else "no steady window (too few moves)"))
            if profiled and s.get("stages"):
                path = Path(f"{base}_{arm}_stages.json")
                path.write_text(json.dumps(s, indent=2))
                stage_files[arm] = path

    session = pairs_report.load_session(Path(f"{base}.csv"))
    print()
    for line in pairs_report.summary_lines(session):
        print(line)
    record = pairs_report.write_record(name, Path(f"{base}.csv"), list(stage_files.values()),
                                       expect_gpu=args.expect_gpu)
    print(f"\nSaved {rel(base)}.csv (+ .log); wrote {rel(record)}")


if __name__ == "__main__":
    main()
