#!/usr/bin/env python3
"""The record of one part's off/on pairs: docs/results/<name>.md.

bench/pairs.py calls write_record() after its last run. That copies the
session's files into docs/results/<name>/<session>/ and rewrites the record
from every session folder there:

  - one row per session: its ratios, noise floor and what it shows;
  - whether the result counts yet: three sessions on different days, with the
    same code, on a T4, that all agree;
  - for the newest session: the machine, every run, every pair, and the time of
    each stage with the switch off and on (if a profiled pair was run).

To rebuild a record from the session folders already in docs/results/<name>/:

    uv run python bench/pairs_report.py --name opt-gpu-pick

Speeds are compared only inside a session. Across sessions, only the verdicts
are compared.
"""
import argparse
import csv
import json
import shutil
import statistics
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "results"
ENV_PATH = ROOT / "results" / "env.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from bench_summary import rel  # noqa: E402
from report import STAGE_TEXT, driver, fmt, gpu_memory, num  # noqa: E402

SESSIONS_NEEDED = 3
MIN_PAIRS = 3


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def steady_of(row):
    return num(row.get("steady_moves_per_s"))


def load_session(path):
    """One session's runs from its pairs CSV, with its pairs, floor and verdict."""
    rows = read_rows(path)
    first = rows[0]
    by_pair = {}
    for r in rows:
        if r["arm"] in ("off", "on") and r["pair"] not in ("", "profiled"):
            by_pair.setdefault(int(r["pair"]), {})[r["arm"]] = r
    pairs = []
    for p in sorted(by_pair):
        d = by_pair[p]
        if "off" in d and "on" in d and steady_of(d["off"]) and steady_of(d["on"]):
            off, on = steady_of(d["off"]), steady_of(d["on"])
            went_first = "off" if int(d["off"]["repeat"]) < int(d["on"]["repeat"]) else "on"
            pairs.append({"pair": p, "first": went_first, "off": off, "on": on, "ratio": on / off})
    off = [x["off"] for x in pairs]
    on = [x["on"] for x in pairs]
    ratios = [x["ratio"] for x in pairs]
    floor_off = max(off) / min(off) if len(off) > 1 else None
    floor_on = max(on) / min(on) if len(on) > 1 else None
    floor = max(floor_off, floor_on) if floor_off and floor_on else None
    if len(pairs) < MIN_PAIRS or floor is None:
        verdict = "too few pairs"
    elif min(ratios) > floor:
        verdict = "faster"
    elif max(ratios) < 1 / floor:
        verdict = "slower"
    else:
        verdict = "no difference shown"
    switches_on = {}
    for r in rows:
        if r["arm"] == "on":
            switches_on = {k: v for k, v in json.loads(r["switches"] or "{}").items()
                           if k.startswith("OPT_")}
            break
    return {
        "path": path, "rows": rows, "session": first.get("session") or "no-session",
        "gpu": first["gpu"], "commit": first["git_commit"], "code": first.get("code") or None,
        "read_by": first.get("read_by") or "", "game": first["game"], "seed": first["seed"],
        "moves": int(first["moves"]), "warmup": int(first.get("warmup_moves") or 2000),
        "dirty": any(r["git_dirty"] == "True" for r in rows),
        "pairs": pairs, "ratios": ratios, "off": off, "on": on,
        "floor": floor, "floor_off": floor_off, "floor_on": floor_on, "verdict": verdict,
        "median": statistics.median(ratios) if ratios else None,
        "switches_on": switches_on,
    }


def pct(ratio):
    """1.012 -> '+1.2%'."""
    return f"{100 * (ratio - 1):+.1f}%"


def summary_lines(s):
    """What one session shows, in a few lines for the console."""
    L = [f"{s['session']} on {s['gpu']}: {len(s['pairs'])} pairs"]
    for x in s["pairs"]:
        L.append(f"  pair {x['pair']} ({x['first']} first): off {x['off']:.2f}, on {x['on']:.2f} "
                 f"moves/s, on/off {x['ratio']:.4f}")
    if s["ratios"]:
        L.append(f"  on/off: median {s['median']:.4f} ({pct(s['median'])}), range "
                 f"{min(s['ratios']):.4f}-{max(s['ratios']):.4f}; noise floor "
                 f"{s['floor']:.4f}" if s["floor"] else "  noise floor: too few runs")
    L.append(f"  this session: {s['verdict']}")
    return L


def newest_csv(folder):
    """The last pairs CSV in a session folder. File names end in their start time, so they sort."""
    files = sorted(folder.glob("pairs_*.csv"))
    return files[-1] if files else None


def counts_line(sessions, expect_gpu, aa_check):
    """Does the result count yet? Only sessions with the newest session's code, on expect_gpu."""
    newest = sessions[-1]
    if newest["code"] is None:
        return ("**Does it count?** No: the newest session ran with uncommitted changes, so it "
                "cannot be counted with any other. Save the work, then measure again.")
    same = [s for s in sessions if s["code"] == newest["code"] and s["gpu"] == expect_gpu]
    older = [s for s in sessions if s["code"] != newest["code"]]
    days = sorted({s["session"][:8] for s in same})
    verdicts = [s["verdict"] for s in same]
    text = (f"**Does it count?** {len(same)} session{'s' if len(same) != 1 else ''} on "
            f"{len(days)} day{'s' if len(days) != 1 else ''} measured this code (`{newest['code']}`) on a "
            f"{expect_gpu}")
    if not same:
        return (f"**Does it count?** No: the newest session was not on a {expect_gpu}, and only "
                f"{expect_gpu} sessions count.")
    if aa_check:
        odd = [f"`{s['session']}` ({s['verdict']})" for s in same if s["verdict"] in ("faster", "slower")]
        if odd:
            text += (f". **{', '.join(odd)} {'shows' if len(odd) == 1 else 'show'} a difference that "
                     f"cannot be there.** Look at the runs before trusting a result measured this way.")
        elif all(v == "no difference shown" for v in verdicts):
            text += (". None shows a difference, as it should be for an A/A check: the method does "
                     "not invent a speed-up here.")
        else:
            text += ", but with too few pairs to judge."
    elif len(set(verdicts)) > 1:
        text += (". **They disagree** (" + ", ".join(f"{verdicts.count(v)} {v}" for v in sorted(set(verdicts)))
                 + "), so the result does not count.")
    elif verdicts[0] == "too few pairs":
        text += ", but with too few pairs to judge."
    elif len(same) >= SESSIONS_NEEDED and len(days) >= SESSIONS_NEEDED:
        word = {"faster": "faster", "slower": "slower", "no difference shown": "no different"}[verdicts[0]]
        text += f". All show it {word}: **the result counts.**"
    else:
        text += (f". So far all show: {verdicts[0]}. It counts once {SESSIONS_NEEDED} sessions on "
                 f"different days agree.")
    if older:
        text += (f" {len(older)} older session{'s' if len(older) != 1 else ''} measured other code "
                 f"and {'do' if len(older) != 1 else 'does'} not count for this one.")
    return text


def run_lines(s):
    L = ["| Run | Setting | Pair | Steady speed | One-time start-up | Whole run |",
         "|---|---|---|---|---|---|"]
    for r in s["rows"]:
        profiled = r["profiled"] == "True"
        setting = {"throwaway": "off, throwaway (not counted)"}.get(r["arm"], r["arm"])
        if profiled:
            setting += ", profiled (stage timers on, slower)"
        pair = r["pair"] if r["pair"] not in ("", "profiled") else ""
        L.append(f"| {r['repeat']} | {setting} | {pair} | "
                 f"{fmt(num(r.get('steady_moves_per_s')), '.2f', 'moves/s', 'no steady window')} | "
                 f"{fmt(num(r.get('one_time_s')), '.1f', 's', '?')} | "
                 f"{fmt(num(r.get('total_s')), '.0f', 's', '?')} |")
    return L


def stage_lines(off, on):
    """Each stage's time per move with the switch off and on, from one profiled pair."""
    a, b = off["stages"], on["stages"]
    names = sorted(set(a["stages"]) | set(b["stages"]),
                   key=lambda n: -(a["stages"].get(n, {}).get("ms_per_move", 0)))
    L = ["| Stage | Off (ms per move) | On (ms per move) | Change |", "|---|---|---|---|"]

    def line(text, x, y):
        change = f"{100 * (y - x) / x:+.1f}%" if x else ("new" if y else "")
        return f"| {text} | {x:.3f} | {y:.3f} | {change} |"

    for n in names:
        L.append(line(STAGE_TEXT.get(n, n), a["stages"].get(n, {}).get("ms_per_move", 0.0),
                      b["stages"].get(n, {}).get("ms_per_move", 0.0)))
    L.append(line(STAGE_TEXT["other"], a["other_ms_per_move"], b["other_ms_per_move"]))
    L.append(line("**A whole profiled move**", 1000 / a["moves_per_s"], 1000 / b["moves_per_s"]))
    return L


def write_record(name, csv_path, stage_paths=(), expect_gpu="Tesla T4", docs=None, env_path=None):
    """Copy this session's files into docs/results/<name>/<session>/, then rewrite the record."""
    docs = Path(docs or DOCS)
    env_path = Path(env_path or ENV_PATH)
    session = load_session(csv_path)
    raw_dir = docs / name / session["session"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    for p in [csv_path, *stage_paths]:
        shutil.copy2(p, raw_dir / Path(p).name)
    if env_path.exists():
        env = json.loads(env_path.read_text())
        if env.get("session") == session["session"]:
            shutil.copy2(env_path, raw_dir / "env.json")
    return rebuild(name, docs, expect_gpu)


def rebuild(name, docs=None, expect_gpu="Tesla T4"):
    """Rewrite docs/results/<name>.md from every session folder in docs/results/<name>/."""
    docs = Path(docs or DOCS)
    sessions = []
    for folder in sorted(p for p in (docs / name).iterdir() if p.is_dir()):
        path = newest_csv(folder)
        if path:
            sessions.append(load_session(path))
    if not sessions:
        sys.exit(f"No session folders with runs in {rel(docs / name)}.")
    newest = sessions[-1]
    aa_check = all(not s["read_by"] for s in sessions)
    on_text = ", ".join(f"`{k}={v}`" for k, v in newest["switches_on"].items()) or "?"

    L = [f"# {name}: the switch off against on", ""]
    L.append(f"Written by `bench/pairs_report.py` on {date.today().isoformat()}. Raw files: "
             f"[`{name}/`]({name}/), one folder per session.")
    L += ["", f"**On:** {on_text}. **Off:** no `OPT_*` switch. Nothing else differs between the two."]
    if aa_check:
        names = ", ".join(f"`{k}`" for k in newest["switches_on"])
        L += ["", f"**This is an A/A check.** Nothing in the agent's code reads {names}, so the "
              f"'on' runs run exactly the same code as the 'off' runs. It checks the method: a "
              f"session that shows a difference here shows one that is not there."]
    L += ["", f"**Test:** {newest['game']}, seed {newest['seed']}, {newest['moves']:,} moves per run, "
          f"logging off, games offline, each run a fresh process; the steady speed is taken from "
          f"move {newest['warmup']:,} to the end of the run. A session is one throwaway run with "
          f"the switch off (not counted), then off/on pairs that take turns at which goes first, "
          f"and sometimes one profiled pair for the stage times."]
    L += ["", "**How a session is judged:** each pair gives one ratio, the steady speed on over "
          "off. The noise floor is the largest ratio between two timed runs with the same setting "
          "in that session. The session shows the switch faster when its smallest ratio is above "
          "the floor, and slower when its largest ratio is below one over the floor; otherwise it "
          "shows no difference. Speeds are never compared across sessions."]

    L += ["", "## One row per session", "",
          "| Session | GPU | Code | Pairs | On/off (median) | Range | Noise floor | Shows |",
          "|---|---|---|---|---|---|---|---|"]
    others = []
    for s in sessions:
        ratio = (f"**{s['median']:.3f}** ({pct(s['median'])})" if s["median"] else "n/a")
        span = f"{min(s['ratios']):.3f}–{max(s['ratios']):.3f}" if s["ratios"] else "n/a"
        floor = f"{s['floor']:.3f}" if s["floor"] else "n/a"
        code = f"`{s['code']}`" if s["code"] else "uncommitted changes"
        L.append(f"| `{s['session']}` | {s['gpu']} | {code} | {len(s['pairs'])} | {ratio} | {span} | "
                 f"{floor} | {s['verdict']} |")
        if s["gpu"] != expect_gpu:
            others.append(f"`{s['session']}` ({s['gpu']})")
    L += ["", counts_line(sessions, expect_gpu, aa_check)]
    L += ["", "The code id names the files that run, everything outside `docs/` and `notebooks/`: "
          "commits that only add records have the same id."]
    if others:
        L += ["", f"**Not a {expect_gpu}:** {', '.join(others)}. Keep these apart from the "
              f"{expect_gpu} rows; they never count."]

    s = newest
    L += ["", f"## Session `{s['session']}`, the newest", ""]
    folder = docs / name / s["session"]
    env_file = folder / "env.json"
    env = json.loads(env_file.read_text()) if env_file.exists() else {}
    first = s["rows"][0]
    memory = gpu_memory(env)
    L.append(f"**Machine:** {env.get('gpu') or s['gpu']}" + (f" ({memory})" if memory else "") +
             f", driver {driver(env) if env else first.get('driver') or '?'}; "
             f"{env.get('cpu') or first.get('cpu') or '?'}, "
             f"{env.get('cpu_threads') or first.get('cpu_threads') or '?'} threads; "
             f"{env.get('ram_gib') or first.get('ram_gib') or '?'} GiB RAM; "
             f"PyTorch {env.get('torch') or first.get('torch') or '?'}"
             f" (CUDA {env.get('torch_cuda', '?')}), Python {env.get('python', '?')}; "
             f"commit `{s['commit']}`, code `{s['code'] or 'uncommitted changes'}`.")
    if s["read_by"]:
        L.append(f"**Read by:** {', '.join(f'`{p}`' for p in s['read_by'].split(';'))}.")
    if s["dirty"]:
        L.append("**Warning:** these runs had uncommitted changes.")
    L += [""] + run_lines(s)
    if s["pairs"]:
        L += ["", "| Pair | Went first | Off | On | On/off |", "|---|---|---|---|---|"]
        L += [f"| {x['pair']} | {x['first']} | {x['off']:.2f} | {x['on']:.2f} | {x['ratio']:.4f} |"
              for x in s["pairs"]]
        L += ["", f"Off: median {statistics.median(s['off']):.2f} moves/s, range "
              f"{min(s['off']):.2f}–{max(s['off']):.2f}"
              + (f" (largest ratio {s['floor_off']:.4f})" if s["floor_off"] else "") + ". "
              f"On: median {statistics.median(s['on']):.2f}, range {min(s['on']):.2f}–{max(s['on']):.2f}"
              + (f" (largest ratio {s['floor_on']:.4f})" if s["floor_on"] else "") + ". "
              + (f"Noise floor {s['floor']:.4f}; on/off median {s['median']:.4f}, range "
                 f"{min(s['ratios']):.4f}–{max(s['ratios']):.4f}: **{s['verdict']}**."
                 if s["floor"] else f"**{s['verdict']}**.")]

    stage_files = {arm: folder / f"{s['path'].stem}_{arm}_stages.json" for arm in ("off", "on")}
    L += ["", "### What the switch changes inside a move", ""]
    if all(p.exists() for p in stage_files.values()):
        off, on = (json.loads(stage_files[a].read_text()) for a in ("off", "on"))
        L += [f"One profiled pair, {off['stages']['window_moves']:,} steady moves each. Each stage "
              f"boundary waits for the GPU, so a profiled run is a little slower than a timed one, "
              f"and the cost of the boundaries is taken out of each stage. These times show where "
              f"the switch acts; the speed-up of the whole loop is the on/off ratio above.", ""]
        L += stage_lines(off, on)
    else:
        L.append("No profiled pair in this session.")

    out = docs / f"{name}.md"
    out.write_text("\n".join(L) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description="Rebuild a part's record from its session folders.")
    ap.add_argument("--name", required=True, help="the record's name, e.g. opt-gpu-pick")
    ap.add_argument("--expect-gpu", default="Tesla T4")
    args = ap.parse_args()
    if not (DOCS / args.name).is_dir():
        sys.exit(f"No folder {rel(DOCS / args.name)}: nothing to rebuild.")
    print(f"Wrote {rel(rebuild(args.name, DOCS, args.expect_gpu))}")


if __name__ == "__main__":
    main()
