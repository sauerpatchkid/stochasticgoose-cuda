#!/usr/bin/env python3
"""Write a baseline record from the benchmark outputs.

Reads the newest results for a label from results/bench/ (the timed e2e runs,
the throwaway run, the profiled run and its stage summary, and the micro
benchmarks if there are any) plus results/env.json. It copies them into a
folder for their session, docs/results/<name>/<session>/, and writes

  docs/results/<name>.md           the steady speed of every session with its
                                   spread and noise floor; for the newest session
                                   the machine, each run, where a move's time
                                   goes and the speed-up ceiling
  docs/results/<name>-stages.png   chart: where one move's time goes

    uv run python bench/report.py --name baseline-t4

A session is one machine from start to restart (tools/env_report.py,
session_id). Speeds from different sessions are never compared, so each
session gets its own row.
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
BENCH = ROOT / "results" / "bench"
DOCS = ROOT / "docs" / "results"
ENV_PATH = ROOT / "results" / "env.json"
sys.path.insert(0, str(ROOT))
from bench_summary import rel  # noqa: E402

GROUPS = {
    "CNN math": ["train_step", "model_guess"],
    "Data movement and prep": ["batch_build", "sample", "move_pick", "onehot_cpu",
                               "copy_screen_h2d", "copy_out", "hash", "store",
                               "frame_compare", "raw_frame"],
    "Game and other": ["game_step", "action_text", "other"],
}
GROUP_OF = {stage: g for g, stages in GROUPS.items() for stage in stages}
# Categorical slots 1-3 of the reference palette, validated light-mode (CVD dE 9.2).
COLORS = {"CNN math": "#2a78d6", "Data movement and prep": "#eb6834",
          "Game and other": "#1baf7a"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
STAGE_TEXT = {
    "train_step": "Training step (forward, backward, Adam)",
    "model_guess": "Model guess (forward, batch 1)",
    "batch_build": "Build training batch + copy to GPU",
    "sample": "Pick 64 memories",
    "move_pick": "Move pick (incl. 2 score copies)",
    "onehot_cpu": "Screen to 16 layers (CPU)",
    "copy_screen_h2d": "Screen copy to GPU",
    "copy_out": "Screen copy back to CPU",
    "hash": "Hash (one-hot state + move)",
    "store": "Store in buffer",
    "frame_compare": "Frame comparison",
    "raw_frame": "Screen to array",
    "game_step": "Game step (engine)",
    "action_text": "Action + reasoning text",
    "other": "Other Python work",
}
SCREEN_BYTES = 16 * 64 * 64 * 4            # one expanded screen, float32
SCORES_BYTES = (5 + 64 * 64) * 4           # one score list, float32
BYTES_PER_CYCLE = 5 * SCREEN_BYTES * 2 + 64 * SCREEN_BYTES + 64 * 8 + 64 * 4 + 10 * SCORES_BYTES
NO_SESSION = "no-session"                  # rows written before e2e.py recorded sessions


def newest(pattern, where=None, session=None):
    """The newest file in `where` matching `pattern`; with `session`, the newest whose rows carry it."""
    files = sorted((where or BENCH).glob(pattern), key=lambda p: p.stat().st_mtime)
    if session is not None:
        files = [p for p in files if session_of(read_rows(p)) == session]
    return files[-1] if files else None


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def session_of(rows):
    return (rows[0].get("session") or NO_SESSION) if rows else None


def steady(rows):
    return [float(r["steady_moves_per_s"]) for r in rows if r.get("steady_moves_per_s")]


def load_e2e(path):
    rows = [r for r in read_rows(path) if r["steady_moves_per_s"]]
    speeds = steady(rows)
    return {
        "rows": rows, "n": len(rows), "gpu": rows[0]["gpu"], "commit": rows[0]["git_commit"],
        "moves": int(rows[0]["moves"]), "game": rows[0]["game"], "seed": rows[0]["seed"],
        "session": session_of(rows),
        "steady": statistics.median(speeds), "lo": min(speeds), "hi": max(speeds),
        "floor": max(speeds) / min(speeds),
        "one_time": statistics.median(float(r["one_time_s"]) for r in rows),
        "total": statistics.median(float(r["total_s"]) for r in rows),
        "dirty": any(r["git_dirty"] == "True" for r in rows),
        "warmup": int(rows[0].get("warmup_moves") or 2000),
        "drift": statistics.median(float(r["clock_drift_pct"]) for r in rows)
        if rows[0].get("clock_drift_pct") not in (None, "") else None,
    }


def load_micro(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def micro_us(rows, metric_row, item_prefix):
    for r in rows:
        if r["metric_row"] == metric_row and r["item"].startswith(item_prefix):
            return float(r["median_us"])
    return None


def driver(env):
    parts = (env.get("nvidia_smi") or "").split(", ")
    return parts[1] if len(parts) >= 2 else "?"


def gpu_memory(env):
    parts = (env.get("nvidia_smi") or "").split(", ")
    return parts[2] if len(parts) >= 3 else None


def fmt(v, spec, unit, missing="not measured"):
    """`v` with its unit text, or `missing` (the unit text is dropped with the value)."""
    return missing if v is None else f"{v:{spec}} {unit}"


def chart(stages, other_ms, title, subtitle, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    items = sorted([(st["ms_per_move"], name) for name, st in stages.items()] +
                   [(other_ms, "other")], reverse=True)
    names = [STAGE_TEXT.get(n, n) for _, n in items]
    values = [v for v, _ in items]
    colors = [COLORS[GROUP_OF.get(n, "Game and other")] for _, n in items]

    fig, ax = plt.subplots(figsize=(8.6, 0.36 * len(items) + 1.7), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    y = list(range(len(items)))[::-1]
    ax.barh(y, values, height=0.62, color=colors, linewidth=0, zorder=2)
    for yi, v in zip(y, values):
        ax.text(v, yi, f"  {v:.2f}" if v >= 0.1 else f"  {v:.3f}", va="center", ha="left",
                fontsize=8, color=INK2)
    ax.set_yticks(y, names, fontsize=8.5, color=INK)
    ax.set_xlabel("ms per move (steady window)", fontsize=8.5, color=INK2)
    ax.tick_params(axis="x", labelsize=8, colors=INK2, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlim(0, max(values) * 1.15)
    totals = {g: sum(v for v, n in items if GROUP_OF.get(n, "Game and other") == g)
              for g in GROUPS}
    ax.legend(handles=[Patch(color=COLORS[g], label=f"{g}: {totals[g]:.2f} ms")
                       for g in sorted(GROUPS, key=lambda g: -totals[g])],
              loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
    height = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.8 / height))
    fig.text(0.02, 1 - 0.18 / height, title, ha="left", va="top", fontsize=11.5,
             color=INK, fontweight="bold")
    fig.text(0.02, 1 - 0.48 / height, subtitle, ha="left", va="top", fontsize=8.5, color=INK2)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def sessions_table(raw_root, label, expect_gpu):
    """One line per session folder under raw_root: its timed runs' spread and noise floor."""
    L = ["| Session | GPU | Commit | Runs | Steady speed (median) | Range | Noise floor |",
         "|---|---|---|---|---|---|---|"]
    others = []
    for folder in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        path = newest(f"e2e_{label}_*.csv", where=folder)
        if not path:
            continue
        e = load_e2e(path)
        L.append(f"| `{folder.name}` | {e['gpu']} | `{e['commit']}` | {e['n']} | "
                 f"**{e['steady']:.1f} moves/s** | {e['lo']:.1f}–{e['hi']:.1f} | "
                 f"{e['floor']:.3f} ({100 * (e['floor'] - 1):.1f}%) |")
        if expect_gpu and e["gpu"] != expect_gpu:
            others.append(f"`{folder.name}` ({e['gpu']})")
    return L, others


def num(text):
    """A CSV cell as a float, or None when it is empty."""
    return float(text) if text not in (None, "") else None


def run_line(name, r):
    return (f"| {name} | {fmt(num(r.get('steady_moves_per_s')), '.1f', 'moves/s', 'no steady window')} | "
            f"{fmt(num(r.get('one_time_s')), '.1f', 's', '?')} | "
            f"{fmt(num(r.get('total_s')), '.0f', 's', '?')} |")


def main():
    ap = argparse.ArgumentParser(description="Write a baseline record.")
    ap.add_argument("--name", default="baseline-v0")
    ap.add_argument("--label", default="baseline", help="benchmark arm to report")
    ap.add_argument("--expect-gpu", default="Tesla T4",
                    help="sessions on any other GPU are flagged to be kept apart")
    args = ap.parse_args()

    e2e_path = newest(f"e2e_{args.label}_*.csv")
    if not e2e_path:
        sys.exit(f"No timed runs to report: no {rel(BENCH)}/e2e_{args.label}_*.csv. "
                 f"Run bench/e2e.py first.")
    e2e = load_e2e(e2e_path)
    session = e2e["session"]
    throwaway_path = newest("e2e_throwaway_*.csv", session=session)
    prof_csv = newest(f"stages_{args.label}_*.csv", session=session)
    stages_path = prof_csv and prof_csv.with_name(prof_csv.stem + "_r1.json")
    stages_path = stages_path if stages_path and stages_path.exists() else None
    micro_path = newest(f"micro_{args.label}_*.csv")
    env_path = ENV_PATH
    prof = json.loads(stages_path.read_text()) if stages_path else None
    micro = load_micro(micro_path) if micro_path else []
    env = json.loads(env_path.read_text()) if env_path.exists() else {}
    if env.get("session") not in (None, session):
        env = {}                       # env.json is from another session: say nothing from it

    raw_root = DOCS / args.name
    raw_dir = raw_root / session
    raw_dir.mkdir(parents=True, exist_ok=True)
    for p in (e2e_path, throwaway_path, prof_csv, stages_path, micro_path,
              env_path if env else None):
        if p:
            shutil.copy2(p, raw_dir / p.name)

    first = e2e["rows"][0]
    gpu = env.get("gpu") or e2e["gpu"]
    L = [f"# {args.name}: baseline measurements", ""]
    L.append(f"Written by `bench/report.py` on {date.today().isoformat()}. Raw files: "
             f"[`{args.name}/`]({args.name}/), one folder per session.")
    L.append("")
    L.append(f"**Test:** {e2e['game']}, seed {e2e['seed']}, {e2e['moves']:,} moves per run, logging "
             f"off, games offline, each run a fresh process. The steady speed is taken from move "
             f"{e2e['warmup']:,} to the end of the run. A session starts with a throwaway run, "
             f"which is not counted.")

    L += ["", "## Steady speed, one row per session", ""]
    table, others = sessions_table(raw_root, args.label, args.expect_gpu)
    L += table
    L += ["", "Moves per second is compared only inside one session. The noise floor is the "
          "largest ratio between two timed runs of the same session: an improvement measured in "
          "that session counts as shown only when its smallest off/on ratio is above it."]
    if others:
        L += ["", f"**Not a {args.expect_gpu}:** {', '.join(others)}. Keep these numbers apart "
              f"from the {args.expect_gpu} rows."]

    L += ["", f"## Session `{session}`", ""]
    cpu = env.get("cpu") or first.get("cpu")
    threads = env.get("cpu_threads") or first.get("cpu_threads")
    ram = env.get("ram_gib") or first.get("ram_gib")
    memory = gpu_memory(env)
    L.append(f"**Machine:** {gpu}" + (f" ({memory})" if memory else "") +
             f", driver {driver(env) if env else first.get('driver') or '?'}; "
             f"{cpu or '?'}, {threads or '?'} threads; {ram or '?'} GiB RAM; "
             f"PyTorch {env.get('torch') or first.get('torch') or '?'}"
             f" (CUDA {env.get('torch_cuda', '?')}), Python {env.get('python', '?')}; "
             f"commit `{e2e['commit']}`.")
    if e2e["drift"] is not None and abs(e2e["drift"]) > 0.5:
        L.append(f"**Clock:** the system clock ran {e2e['drift']:+.1f}% against the monotonic clock "
                 f"during these runs. Every number here uses the monotonic clock, so ratios are "
                 f"unaffected and absolute speeds carry that much doubt.")
    if e2e["dirty"]:
        L.append("**Warning:** these runs had uncommitted changes.")
    L += ["", "| Run | Steady speed | One-time start-up | Whole run |", "|---|---|---|---|"]
    if throwaway_path:
        L += [run_line("throwaway (not counted)", r) for r in read_rows(throwaway_path)]
    L += [run_line(r["repeat"], r) for r in e2e["rows"]]
    if prof_csv:
        L += [run_line("profiled (stage timers on, slower)", r) for r in read_rows(prof_csv)]
    L += ["", f"Timed runs: median **{e2e['steady']:.1f} moves/s**, range "
          f"{e2e['lo']:.1f}–{e2e['hi']:.1f}, noise floor {e2e['floor']:.3f}; one-time start-up "
          f"{e2e['one_time']:.1f} s (median); a whole run {e2e['total']:.0f} s (median)."]

    if micro:
        m = lambda row, item: micro_us(micro, row, item)  # noqa: E731
        transfer_ms = sum(float(r["per_cycle_ms"]) for r in micro
                          if r["metric_row"] == "CPU-GPU transfer") or None
        sampling = [(int(r["item"].split()[0].replace(",", "")), float(r["median_us"]) / 1000)
                    for r in micro if r["metric_row"] == "Experience-buffer sampling"
                    and "as the agent does" in r["item"]]
        onehot_batch = m("One-hot encoding", "per training step")
        train = m("CNN training update", "per step")
        guess = m("Model guess (new row)", "per move")
        L += ["", "### Microbenchmarks", "",
              "| Metric row | Baseline | Measured as |", "|---|---|---|"]
        L.append(f"| One-hot encoding | {fmt(m('One-hot encoding', 'per move'), '.1f', 'µs per move')}; "
                 f"{fmt(onehot_batch and onehot_batch / 1000, '.2f', 'ms per training batch')} | "
                 f"CPU one-hot of the screen; the baseline stores screens already expanded, so its "
                 f"batch cost is stacking 64 stored screens + converting to float |")
        L.append(f"| CPU–GPU transfer | "
                 f"{fmt(transfer_ms, '.2f', 'ms per 5-move cycle', 'not measured (needs a GPU)')} | "
                 f"23 copies, {BYTES_PER_CYCLE / 1e6:.1f} MB: 5 x (screen in + screen out + 2 score "
                 f"lists) + batch + 2 label copies |")
        L.append("| Experience-buffer sampling | " +
                 (" · ".join(f"{n:,}: {ms:.3f} ms" for n, ms in sampling) or "not measured") +
                 " | pick 64 entries (np.random.choice) + read them from the deque |")
        L.append(f"| Frame comparison | {fmt(m('Frame comparison', 'per move'), '.2f', 'µs per move')} "
                 f"| np.array_equal on two 4 KB screens |")
        L.append(f"| Frame hashing | {fmt(m('Frame hashing', 'per move'), '.2f', 'µs per move')} | "
                 f"xxh64 of the 64 KB one-hot state + move (raw 4 KB screen: "
                 f"{fmt(m('Frame hashing', 'for comparison'), '.2f', 'µs')}) |")
        L.append(f"| CNN training update | {fmt(train and train / 1000, '.2f', 'ms per step')} | "
                 f"forward + backward + Adam, batch 64 |")
        L.append(f"| Model guess | {fmt(guess and guess / 1000, '.2f', 'ms per move')} | "
                 f"forward pass, batch 1 |")
        L.append(f"| Move-pick time | "
                 f"{fmt(m('Move-pick time (new row)', 'per move'), '.1f', 'µs per move')} | "
                 f"_sample_from_combined_output: mask, sigmoid, normalize, 2 copies, "
                 f"np.random.choice |")

    if prof and prof.get("stages"):
        st = prof["stages"]
        stages, other_ms = st["stages"], st["other_ms_per_move"]
        how = (f"Each stage boundary waits for the GPU, so each stage's time includes its own GPU "
               f"work. A boundary also costs {st['boundary_us']:.1f} µs by itself "
               f"({st['profiling_ms_per_move']:.2f} ms per move in total); that is measured when the "
               f"window opens and subtracted, so the table approximates an unprofiled move: "
               f"{st['net_moves_per_s']:.1f} moves/s after the correction, against "
               f"{e2e['steady']:.1f} in the timed runs.")
        L += ["", "### Where one move's time goes", "",
              f"One profiled run, {st['window_moves']:,} steady moves at "
              f"{st['moves_per_s']:.1f} moves/s. {how}",
              "", f"![Where one move's time goes]({args.name}-stages.png)", "",
              "| Stage | Group | ms per move | Share |", "|---|---|---|---|"]
        shares = {}
        for name, s in sorted(stages.items(), key=lambda kv: -kv[1]["ms_per_move"]):
            group = GROUP_OF.get(name, "Game and other")
            shares[group] = shares.get(group, 0) + s["share"]
            L.append(f"| {STAGE_TEXT.get(name, name)} | {group} | {s['ms_per_move']:.3f} | "
                     f"{100 * s['share']:.1f}% |")
        shares["Game and other"] = shares.get("Game and other", 0) + st["other_share"]
        L.append(f"| {STAGE_TEXT['other']} | Game and other | {other_ms:.3f} | "
                 f"{100 * st['other_share']:.1f}% |")
        ms_move = 1000 / st["moves_per_s"]
        fixed = shares.get("CNN math", 0) + shares.get("Game and other", 0)
        L += ["", "### Ceiling (Amdahl's law)", "",
              f"A profiled move takes {ms_move:.2f} ms here: CNN math "
              f"{100 * shares.get('CNN math', 0):.0f}%, data movement and prep "
              f"{100 * shares.get('Data movement and prep', 0):.0f}%, game and other "
              f"{100 * shares.get('Game and other', 0):.0f}%.",
              "",
              f"If every data-movement stage took zero time, the loop could be at most "
              f"**{1 / fixed:.2f}x** faster. That is the most all the parts aimed at data "
              f"movement can give together; anything beyond it has to come from the CNN math."]
        chart(stages, other_ms, "Where one move's time goes",
              f"{args.name} · {gpu} · session {session} · {prof.get('game', '')} · "
              f"{st['window_moves']:,} steady moves, profiled, boundary cost removed",
              DOCS / f"{args.name}-stages.png")
    else:
        L += ["", "### Where one move's time goes", "",
              "Not measured in this session: run `bench/e2e.py --repeats 1 --stages`."]

    out = DOCS / f"{args.name}.md"
    out.write_text("\n".join(L) + "\n")
    print(f"Wrote {rel(out)}" +
          (f" and {args.name}-stages.png" if prof and prof.get("stages") else "") +
          f"; raw files in {rel(raw_dir)}")
    for name, p in (("timed", e2e_path), ("throwaway", throwaway_path),
                    ("profiled", prof_csv), ("stages", stages_path), ("micro", micro_path)):
        print(f"  {name:<9} {rel(p) if p else 'missing'}")


if __name__ == "__main__":
    main()
