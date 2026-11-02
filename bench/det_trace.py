#!/usr/bin/env python3
"""One deterministic-mode run of the fixed test (plan Section 1.5, option B).

Plays `--moves` moves with torch.use_deterministic_algorithms(True) and records
the move chosen at every step plus a checksum of the CNN's weights every 50
moves. bench/reference.py runs this twice in fresh processes and compares the
two traces: if they match, a fixed seed is repeatable and later sections can
use the trace as a strict end-to-end check.

    uv run python bench/det_trace.py --game ls20 --moves 2000 --out trace.npz
"""
import os
import sys

# cuBLAS reads this when CUDA starts, so it must be set before torch is imported.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("EVAL_SEED", "0")
for _name in ("EVAL_LOG_METRICS", "EVAL_LOG_TRANSITIONS", "EVAL_SAVE_VIS"):
    os.environ[_name] = "0"
os.environ["PYTHONHASHSEED"] = os.environ.get("PYTHONHASHSEED", "0")

import argparse  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

import run_local  # noqa: E402
from eval_common import resolve_seed  # noqa: E402

CHECK_EVERY = 50


def weights_checksum(model):
    return float(sum(p.detach().double().sum().item() for p in model.parameters()))


def main():
    ap = argparse.ArgumentParser(description="One deterministic-mode trace.")
    ap.add_argument("--game", default="ls20")
    ap.add_argument("--moves", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seed, _ = resolve_seed(args.game)
    arc = run_local.make_arcade(True)
    env = run_local.make_env(arc, args.game, seed % (2 ** 31 - 1), None)
    if env is None:
        sys.exit(f"failed to make env for {args.game} (run `make games` first)")
    agent = run_local.build_agent(args.game)
    space = getattr(env, "action_space", None)
    frame = run_local.ShimFrame(env.reset(), space)

    actions, checksums = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        while agent.action_counter < args.moves:
            action = agent.choose_action([frame], frame)
            eng, data, is_reset = run_local.to_engine_action(action, agent.prev_action_idx)
            obs = env.reset() if is_reset else env.step(eng, data=data)
            frame = run_local.ShimFrame(obs, getattr(env, "action_space", None))
            actions.append(-1 if is_reset else agent.prev_action_idx)
            agent.action_counter += 1
            if agent.action_counter % CHECK_EVERY == 0 and agent.action_model is not None:
                checksums.append(weights_checksum(agent.action_model))
    messages = sorted({str(w.message).splitlines()[0] for w in caught
                       if "deterministic" in str(w.message).lower()})
    np.savez(args.out, actions=np.array(actions, dtype=np.int64),
             checksums=np.array(checksums, dtype=np.float64),
             warnings=np.array(messages, dtype=str))
    print(f"[det_trace] {len(actions)} moves, {len(checksums)} checksums, "
          f"{len(messages)} nondeterminism warnings -> {args.out}")


if __name__ == "__main__":
    main()
