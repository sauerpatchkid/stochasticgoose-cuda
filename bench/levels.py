#!/usr/bin/env python3
"""The level check: how many levels the agent completes on a few games and seeds
(docs/plan.md, "How each part is checked"). It is the check for the parts that
change the arithmetic or the random draws (C, D, F, G, H, I). Their moves can't
match the unchanged agent's move for move, so instead they must not complete
fewer levels.

    uv run --frozen python bench/levels.py run --name size --games ft09,cd82 --seeds 0 --moves 10000
    uv run --frozen python bench/levels.py run --name on --games ft09 --seeds 0,1,2 --moves 5000 \\
        --switch OPT_FP16 --switch OPT_CHANNELS_LAST
    uv run --frozen python bench/levels.py verdict --off off-a.csv --off off-b.csv --on on.csv

`run` plays one fresh run_local.py process per game and seed: the move cap,
logging off, the games offline, every OPT_* switch off except the ones given.
It writes one CSV row per run the moment that run finishes (by default
results/levels/<name>.csv, with the runs' output in <name>.log next to it),
prints a line for each run as it finishes and a table at the end. The levels
come from the agent's own lines "Score changed from A to B at action N": a
run's levels are the highest score it reached, and the actions at which each
new level was reached are kept too. A run that wins the game gets one more
level, at its last action: the engine raises the score and ends the game in
the same step, and run_local.py stops before the agent prints that change.

A run that fails stops everything, so a set of runs is never left with a hole
in it. With --keep-going the other runs are still played and the failed ones
are named at the end (exit code 4): that is for looking at several games at
once, where one game that fails should not cost the others.

`verdict` compares the runs with the switches on against two sets of runs with
every switch off, over the same games, seeds and move cap. The two switch-off
sets show how much the total moves on its own, from one run of the unchanged
agent to the next. The check passes when the switch-on total is at least the
lower of the two switch-off totals. Exit code 0: passed; 3: failed; 2: the files
don't match.

E2E_RUNNER, as in bench/e2e.py, is the command each run starts in place of
`python run_local.py`. It is for trying this on a machine with no games, with
tests/fake_runner.py; it is never set for a real check.
"""
import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bench"))
from env_report import machine  # noqa: E402
from pairs import code_id  # noqa: E402

OUT_DIR = ROOT / "results" / "levels"
FIXED = {"PYTHONHASHSEED": "0", "EVAL_LOG_METRICS": "0", "EVAL_LOG_TRANSITIONS": "0",
         "EVAL_SAVE_VIS": "0", "PROF_STAGES": "0"}
RUNNER = (shlex.split(os.environ["E2E_RUNNER"]) if os.environ.get("E2E_RUNNER")
          else [sys.executable, "run_local.py"])
SCORE = re.compile(r"^Score changed from (-?\d+) to (-?\d+) at action (\d+)")
DONE = re.compile(r"^\[run_local\] done: (\d+) actions in ([\d.]+)s")
WON = re.compile(r"^\[run_local\] is_done at (\d+) \(state=WIN\)")
COLUMNS = ["name", "game", "seed", "moves", "switches", "levels", "level_ups", "actions", "won",
           "seconds", "moves_per_s", "gpu", "torch", "git_commit", "git_dirty", "code", "session"]


def parse(lines):
    """What one run's output says: levels, when each new level came, actions played, a win."""
    best, ups, actions, seconds, won_at, summary = 0, [], None, None, None, {}
    for line in lines:
        m = SCORE.match(line)
        if m:
            new, at = int(m.group(2)), int(m.group(3))
            if new > best:
                ups += [(level, at) for level in range(best + 1, new + 1)]
                best = new
            continue
        m = DONE.match(line)
        if m:
            actions, seconds = int(m.group(1)), float(m.group(2))
            continue
        m = WON.match(line)
        if m:
            won_at = int(m.group(1))
        elif line.startswith("SUMMARY "):
            try:
                summary = json.loads(line[len("SUMMARY "):])
            except ValueError:
                pass
    if won_at is not None:
        # The last level of a won game. The engine raises the score and sets WIN in the same
        # step (arcengine's next_level()), and run_local.py leaves its loop on WIN before the
        # agent sees that frame, so no "Score changed" line is ever printed for it.
        best += 1
        ups.append((best, won_at))
    return {"levels": best, "level_ups": ups, "actions": actions, "seconds": seconds,
            "won": won_at is not None, "summary": summary}


def _git(*args):
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def one_run(game, seed, moves, switches, log):
    """One fresh process; returns (what parse() found, None), or (None, why it failed)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPT_")}
    env.update(FIXED)
    env.update({"EVAL_SEED": str(seed), "EVAL_MAX_ACTIONS": str(moves)})
    env.update({s: "1" for s in switches})
    cmd = RUNNER + [f"--game={game}", "--offline"]
    log.write(f"\n===== {game}, seed {seed}, {moves} moves, switches: {' '.join(switches) or 'none'}\n")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in proc.stdout:
        log.write(line)
        lines.append(line.rstrip("\n"))
    proc.wait()
    log.flush()
    found = parse(lines)
    if proc.returncode != 0 or found["actions"] is None:
        print("\n".join(lines[-25:]))
        return None, f"run failed: {game}, seed {seed} (exit {proc.returncode}); full log: {log.name}"
    return found, None


def ups_text(ups):
    return " ".join(f"{level}@{at}" for level, at in ups)


def cmd_run(args):
    games = [g.strip() for g in args.games.split(",") if g.strip()]
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    bad = [s for s in args.switch if not re.fullmatch(r"OPT_[A-Z0-9_]+", s)]
    if not games or not seeds or args.moves <= 0 or bad:
        sys.exit("need --games, --seeds and a positive --moves; switches look like OPT_NAME"
                 + (f" (not: {', '.join(bad)})" if bad else ""))
    out = Path(args.out) if args.out else OUT_DIR / f"{args.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    where = machine()
    commit = _git("rev-parse", "--short", "HEAD")
    dirty = "1" if _git("status", "--porcelain") else "0"
    code = code_id(ROOT) or ""   # empty when files are changed and not committed
    switches = sorted(set(args.switch))
    rows, failed = [], []
    print(f"Level check runs '{args.name}': {', '.join(games)}; seeds {', '.join(map(str, seeds))}; "
          f"{args.moves:,} moves each; switches: {' '.join(switches) or 'none'}. {len(games) * len(seeds)} runs.")
    with open(out, "w", newline="") as f, open(out.with_suffix(".log"), "w") as log:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for game in games:
            for seed in seeds:
                start = time.perf_counter()
                found, why = one_run(game, seed, args.moves, switches, log)
                if why:
                    if not args.keep_going:
                        sys.exit(why)
                    failed.append(why)
                    print(f"  {game} seed {seed}: FAILED (its last lines are above); going on to the next run")
                    continue
                seconds = found["seconds"] or (time.perf_counter() - start)
                s = found["summary"]
                row = {"name": args.name, "game": game, "seed": seed, "moves": args.moves,
                       "switches": "+".join(switches) or "none", "levels": found["levels"],
                       "level_ups": ups_text(found["level_ups"]), "actions": found["actions"],
                       "won": int(found["won"]), "seconds": round(seconds, 1),
                       "moves_per_s": round(found["actions"] / seconds, 2) if seconds else "",
                       "gpu": s.get("gpu", ""), "torch": s.get("torch", ""), "git_commit": commit,
                       "git_dirty": dirty, "code": code, "session": where["session"]}
                writer.writerow(row)
                f.flush()
                rows.append(row)
                print(f"  {game} seed {seed}: {row['levels']} level(s)"
                      + (f" (at {row['level_ups']})" if row["level_ups"] else "")
                      + (", won" if row["won"] else "")
                      + f", {row['actions']:,} actions in {row['seconds'] / 60:.1f} min")
    width = max([4] + [len(r["game"]) for r in rows])
    print(f"\n{'game':<{width}} {'seed':>4} {'levels':>6}  {'reached at (level@action)':<28} {'minutes':>7}")
    for r in rows:
        print(f"{r['game']:<{width}} {r['seed']:>4} {r['levels']:>6}  {r['level_ups'] or '-':<28} "
              f"{r['seconds'] / 60:7.1f}")
    print(f"\nTotal: {sum(r['levels'] for r in rows)} level(s) in {sum(r['seconds'] for r in rows) / 60:.1f} "
          f"minutes of runs. Rows: {out}")
    if failed:
        print(f"\n{len(failed)} run(s) failed and have no row:")
        for why in failed:
            print("  " + why)
        return 4
    return 0


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def runs_of(rows):
    return sorted((r["game"], int(r["seed"]), int(r["moves"])) for r in rows)


def per_game(rows):
    games = {}
    for r in rows:
        games[r["game"]] = games.get(r["game"], 0) + int(r["levels"])
    return games


def describe(rows):
    return ", ".join(f"{g} {n}" for g, n in sorted(per_game(rows).items()))


def cmd_verdict(args):
    if len(args.off) != 2:
        sys.exit("give exactly two --off files: two sets of runs of the unchanged agent")
    offs = [read_rows(p) for p in args.off]
    on = read_rows(args.on)
    if not on or any(not rows for rows in offs):
        print("NOT JUDGED: a file has no runs.")
        return 2
    if not (runs_of(offs[0]) == runs_of(offs[1]) == runs_of(on)):
        print("NOT JUDGED: the three files don't cover the same games, seeds and move cap.")
        return 2
    if any(r["switches"] != "none" for rows in offs for r in rows):
        print("NOT JUDGED: an --off file has runs with switches on.")
        return 2
    a, b = (sum(int(r["levels"]) for r in rows) for rows in offs)
    c = sum(int(r["levels"]) for r in on)
    switches = on[0]["switches"]
    print(f"off, {args.off[0]}: {a} level(s) ({describe(offs[0])})")
    print(f"off, {args.off[1]}: {b} level(s) ({describe(offs[1])})")
    print(f"on ({switches}), {args.on}: {c} level(s) ({describe(on)})")
    rule = f"It passes when on is at least the lower of the two off totals, {min(a, b)}."
    if c >= min(a, b):
        print(f"LEVEL CHECK PASSED: with {switches} on the agent completed {c} level(s); the unchanged "
              f"agent completed {a} and {b}. {rule}")
        return 0
    print(f"LEVEL CHECK FAILED: with {switches} on the agent completed {c} level(s); the unchanged "
          f"agent completed {a} and {b}. {rule}")
    return 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="play the runs and write one CSV row per run")
    r.add_argument("--name", required=True, help="names the CSV and log files")
    r.add_argument("--games", required=True, help="comma-separated game ids, e.g. ft09,cd82")
    r.add_argument("--seeds", required=True, help="comma-separated seeds, e.g. 0,1,2")
    r.add_argument("--moves", type=int, required=True, help="the move cap of every run")
    r.add_argument("--switch", action="append", default=[], help="an OPT_* switch to turn on (repeat)")
    r.add_argument("--out", help="the CSV file (default results/levels/<name>.csv)")
    r.add_argument("--keep-going", action="store_true",
                   help="after a run that fails, play the others; the failed ones are named at the end")
    v = sub.add_parser("verdict", help="the switch-on runs against two sets of switch-off runs")
    v.add_argument("--off", action="append", default=[], help="a CSV of switch-off runs (give two)")
    v.add_argument("--on", required=True, help="the CSV of switch-on runs")
    args = ap.parse_args(argv)
    # A notebook reads this output through a pipe, where Python would hold the lines back until
    # the end. Each run's line should show the moment that run finishes.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if args.cmd == "run":
        return cmd_run(args)
    return cmd_verdict(args)


if __name__ == "__main__":
    sys.exit(main())
