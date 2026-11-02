#!/usr/bin/env python3
"""Microbenchmarks for the Baseline column's metric rows (plan Sections 1.3 and 1.6).

Times each data-path operation of the baseline agent on its own with
torch.utils.benchmark, which synchronizes the GPU, warms up before timing and
reports a median over many repeats. It calls the agent's own methods where the
operation is a method, and copies the exact line from custom_agents/action.py
where the operation is inline (each is marked "same as action.py").

    uv run python bench/micro.py            # about 2 minutes on the 5090
    uv run python bench/micro.py --quick    # plumbing check on any machine; numbers meaningless

Writes results/bench/micro_<label>_<time>.csv. Every row records the GPU.
"""
import argparse
import csv
import os
import sys
import tempfile
from collections import deque
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("EVAL_SEED", "0")
for _name in ("EVAL_LOG_METRICS", "EVAL_LOG_TRANSITIONS", "EVAL_SAVE_VIS"):
    os.environ[_name] = "0"
# The agent makes a run folder on start-up; keep this one out of results/runs.
os.environ.setdefault("EVAL_RESULTS_DIR", tempfile.mkdtemp(prefix="sg_micro_"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import xxhash  # noqa: E402
from torch.utils.benchmark import Timer  # noqa: E402

import run_local  # noqa: E402,F401  minimal `agents` package; puts custom_agents/ on sys.path
from action import Action  # noqa: E402
from agents.structs import GameAction, GameState  # noqa: E402
from bench_summary import default_label, git_info, rel  # noqa: E402

OUT_DIR = ROOT / "results" / "bench"
BUFFER_SIZES = (10_000, 100_000, 200_000)
ALL_ACTIONS = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3,
               GameAction.ACTION4, GameAction.ACTION5, GameAction.ACTION6]
COLUMNS = ["label", "metric_row", "item", "median_us", "iqr_us", "samples", "per_cycle",
           "per_cycle_ms", "gpu", "torch", "git_commit", "git_dirty"]


class Frame:
    """The four attributes the agent reads. The engine's screens are int8 arrays."""

    def __init__(self, grid):
        self.frame = [grid]
        self.score = 0
        self.state = GameState.NOT_FINISHED
        self.available_actions = ALL_ACTIONS


def train_step(agent, states, action_indices, rewards):
    """Same as action.py _train_action_model, from zero_grad() to optimizer.step()."""
    agent.optimizer.zero_grad()
    combined_logits = agent.action_model(states)
    selected_logits = combined_logits.gather(1, action_indices.unsqueeze(1)).squeeze(1)
    main_loss = F.binary_cross_entropy_with_logits(selected_logits, rewards)
    all_probs = torch.sigmoid(combined_logits)
    action_probs = all_probs[:, :5]
    coord_probs = all_probs[:, 5:]
    action_confidence = action_probs.mean()
    coord_confidence = coord_probs.mean()
    total_loss = main_loss - 0.0001 * action_confidence - 0.00001 * coord_confidence
    total_loss.backward()
    agent.optimizer.step()


def make_buffer(n, pool):
    """A replay buffer of n entries shaped like the agent's, sharing `pool` states."""
    buf = deque(maxlen=200_000)
    for i in range(n):
        buf.append({"state": pool[i % len(pool)], "action_idx": i % 4101,
                    "reward": float(i % 2), "hash": i})
    return buf


def main():
    ap = argparse.ArgumentParser(description="Microbenchmarks for the metric rows.")
    ap.add_argument("--quick", action="store_true",
                    help="tiny sizes and short timings, to check the script runs")
    ap.add_argument("--min-time", type=float, default=1.0,
                    help="seconds of timing per item (default 1.0)")
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    min_time = 0.02 if args.quick else args.min_time
    sizes = (1_000, 2_000, 4_000) if args.quick else BUFFER_SIZES
    label = args.label or default_label()

    cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if cuda else "cpu")
    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
    rng = np.random.default_rng(0)
    print(f"micro: label '{label}' on {gpu}{' (quick)' if args.quick else ''}")

    # --- A real agent, warmed up through its own move function ------------------
    # 100 moves fill the buffer past 64 entries and run training steps, so
    # torch.compile has built its graphs for both shapes before anything is timed.
    agent = Action(game_id="micro")
    if args.quick:
        agent.batch_size = 4
    grid = rng.integers(0, 16, (64, 64)).astype(np.int8)
    for _ in range(12 if args.quick else 100):
        agent.choose_action([Frame(grid)], Frame(grid))
        grid = grid.copy()
        grid[rng.integers(64), rng.integers(64)] = rng.integers(16)
        agent.action_counter += 1
    frame = Frame(grid)

    # --- Inputs shaped like the agent's ------------------------------------------
    screen_gpu = agent._frame_to_tensor(frame)                  # (16, 64, 64) float32 on dev
    screen_cpu = screen_gpu.cpu()
    state_bool = screen_cpu.numpy().astype(bool)                # what the buffer stores
    raw = np.array(frame.frame, dtype=np.uint8)[-1]             # 4 KB screen
    raw_b = raw.copy()
    raw_b[0, 0] = (raw_b[0, 0] + 1) % 16                        # one pixel differs
    with torch.no_grad():
        # .clone(): a CUDA-graph replay reuses its output memory on the next call
        logits = agent.action_model(screen_gpu.unsqueeze(0)).squeeze(0).clone()   # (4101,)
    scores_gpu = torch.sigmoid(logits)
    pool_size = 64 if args.quick else 2048                       # 2,048 x 64 KB = 128 MB, beyond CPU caches
    pool = [rng.integers(0, 2, (16, 64, 64)).astype(bool) for _ in range(pool_size)]
    bsz = agent.batch_size                                       # 64, or 4 in --quick
    batch = [{"state": pool[i], "action_idx": i, "reward": float(i % 2)} for i in range(bsz)]
    batch_cpu = torch.from_numpy(np.stack([e["state"] for e in batch])).float()
    states_dev = batch_cpu.to(dev)
    action_idx_dev = torch.tensor([e["action_idx"] for e in batch], dtype=torch.long, device=dev)
    rewards_dev = torch.tensor([e["reward"] for e in batch], dtype=torch.float32, device=dev)
    g = dict(globals(), agent=agent, frame=frame, screen_gpu=screen_gpu, screen_cpu=screen_cpu,
             state_bool=state_bool, raw=raw, raw_b=raw_b, logits=logits, scores_gpu=scores_gpu,
             batch=batch, batch_cpu=batch_cpu, states_dev=states_dev, dev=dev,
             action_idx_dev=action_idx_dev, rewards_dev=rewards_dev, ALL_ACTIONS=ALL_ACTIONS)

    rows = []

    def bench(metric_row, item, stmt, per_cycle, gl=None, setup="pass"):
        t = Timer(stmt=stmt, setup=setup, globals=gl or g, num_threads=torch.get_num_threads())
        m = t.blocked_autorange(min_run_time=min_time)
        us, iqr = m.median * 1e6, m.iqr * 1e6
        rows.append({"label": label, "metric_row": metric_row, "item": item,
                     "median_us": round(us, 3), "iqr_us": round(iqr, 3), "samples": len(m.times),
                     "per_cycle": per_cycle, "per_cycle_ms": round(us * per_cycle / 1000, 4),
                     "gpu": gpu, "torch": torch.__version__})
        print(f"  {metric_row:<28} {item:<58} {us:10.1f} us")

    # One-hot encoding
    bench("One-hot encoding", "per move: screen to 16 layers on the CPU",
          "f = np.array(frame.frame, dtype=np.int64)[-1]\n"
          "t = torch.zeros(16, 64, 64, dtype=torch.float32)\n"
          "t.scatter_(0, torch.from_numpy(f).unsqueeze(0), 1)", 5)
    bench("One-hot encoding", f"per training step: stack {bsz} stored screens + float",
          "torch.from_numpy(np.stack([exp['state'] for exp in batch])).float()", 1)
    bench("One-hot encoding", "check: _frame_to_tensor (one-hot + copy to GPU)",
          "agent._frame_to_tensor(frame)", 0)

    # CPU-GPU transfer (23 copies per 5-move cycle: 5 + 5 + 10 + 1 + 2)
    if cuda:
        bench("CPU-GPU transfer", "per move: screen to GPU (256 KB)",
              "screen_cpu.to(dev)", 5)
        bench("CPU-GPU transfer", "per move: screen back to CPU (256 KB) + bool",
              "screen_gpu.cpu().numpy().astype(bool)", 5)
        bench("CPU-GPU transfer", "per move: score list to CPU (16 KB), twice",
              "scores_gpu.cpu().numpy()", 10)
        bench("CPU-GPU transfer", "per training step: batch to GPU (16.8 MB)",
              "batch_cpu.to(dev)", 1)
        bench("CPU-GPU transfer", "per training step: moves + labels to GPU (2 copies)",
              "torch.tensor([exp['action_idx'] for exp in batch], dtype=torch.long, device=dev)\n"
              "torch.tensor([exp['reward'] for exp in batch], dtype=torch.float32, device=dev)", 1)

    # Experience-buffer sampling, at three buffer sizes
    for n in sizes:
        gb = dict(g, buf=make_buffer(n, pool), idx=rng.choice(n, 64, replace=False))
        bench("Experience-buffer sampling", f"{n:,} entries: pick + read 64 (as the agent does)",
              "batch_indices = np.random.choice(len(buf), 64, replace=False)\n"
              "b = [buf[i] for i in batch_indices]", 1, gb)
        bench("Experience-buffer sampling", f"{n:,} entries: pick 64 (np.random.choice)",
              "np.random.choice(len(buf), 64, replace=False)", 0, gb)
        bench("Experience-buffer sampling", f"{n:,} entries: read 64 from the deque",
              "[buf[i] for i in idx]", 0, gb)
        del gb

    # Frame comparison and hashing
    bench("Frame comparison", "per move: np.array_equal on two 4 KB screens",
          "np.array_equal(raw, raw_b)", 5)
    bench("Frame hashing", "per move: xxh64 of the 64 KB one-hot state + move",
          "agent._compute_experience_hash(state_bool, 1234)", 5)
    bench("Frame hashing", "for comparison: xxh64 of the raw 4 KB screen + move",
          "h = xxhash.xxh64(raw.tobytes())\nh.update((1234).to_bytes(4, 'little'))\nh.intdigest()",
          0)

    # The CNN, and the move pick
    bench("Model guess (new row)", "per move: forward pass, batch 1",
          "with torch.no_grad():\n    agent.action_model(screen_gpu.unsqueeze(0))", 5)
    bench("Move-pick time (new row)", "per move: _sample_from_combined_output",
          "agent._sample_from_combined_output(logits, ALL_ACTIONS)", 5)
    bench("CNN training update", f"per step: forward + backward + Adam, batch {len(batch)}",
          "train_step(agent, states_dev, action_idx_dev, rewards_dev)", 1)
    gt = dict(g, n=sizes[0])
    agent.experience_buffer = make_buffer(sizes[0], pool)
    bench("CNN training update", f"check: _train_action_model at {sizes[0]:,} entries",
          "agent._train_action_model()", 0, gt)

    commit, dirty = git_info()
    for r in rows:
        r.update(git_commit=commit, git_dirty=dirty)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"micro_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    transfer_ms = sum(r["per_cycle_ms"] for r in rows if r["metric_row"] == "CPU-GPU transfer")
    print(f"\nCPU-GPU transfer per 5-move cycle: {transfer_ms:.3f} ms over 23 copies"
          if cuda else "\n(no GPU: transfer rows skipped)")
    if dirty:
        print("WARNING: uncommitted changes in tracked files; commit before reporting numbers")
    print(f"Saved {rel(out)}")


if __name__ == "__main__":
    main()
