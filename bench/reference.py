#!/usr/bin/env python3
"""Reference outputs for correctness checks (plan Section 1.5).

Every later section must reproduce the baseline before its speedup counts.
This script saves what they check against, in tests/reference/ (committed, so
teammates on any GPU check against the same numbers):

  capture   Plays 500 moves each of ls20 and ft09 with the baseline agent and
            saves, as baseline_v0.npz plus a provenance file baseline_v0.json:
              screens       the 1,000 raw 4 KB screens it saw (uint8)
              onehot        _frame_to_tensor's output for 64 of them (exact)
              pair_*        consecutive screen pairs + np.array_equal labels
              hash_*        _compute_experience_hash values (one-hot state + move)
              buffer_*      a replay-buffer snapshot (raw screens, moves, labels, hashes)
              batch_*       fixed 64-entry index lists + the baseline batch build output
              score_*       64 CNN score lists, their move masks and the exact
                            probabilities the baseline samples from
              edge_*        the same for edge cases: clicks unavailable, only clicks,
                            extreme scores, all-zero scores
  det       Runs bench/det_trace.py twice (2,000 moves of ls20 in deterministic
            mode, fresh process each) and compares the traces. If they match,
            the trace is saved as det_<game>_<moves>.npz: a strict end-to-end
            check for data-path changes (Sections 3 and 6).

    uv run python bench/reference.py capture
    uv run python bench/reference.py det
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF_DIR = ROOT / "tests" / "reference"
os.environ.setdefault("EVAL_SEED", "0")
for _name in ("EVAL_LOG_METRICS", "EVAL_LOG_TRANSITIONS", "EVAL_SAVE_VIS"):
    os.environ[_name] = "0"
os.environ.setdefault("EVAL_RESULTS_DIR", tempfile.mkdtemp(prefix="sg_ref_"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_local  # noqa: E402
from agents.structs import GameAction  # noqa: E402
from bench_summary import git_info, rel  # noqa: E402
from eval_common import resolve_seed  # noqa: E402

GAMES = ("ls20", "ft09")
MOVES_PER_GAME = 500
DET_RUNNER = [sys.executable, str(ROOT / "bench" / "det_trace.py")]


class Frame:
    """The attributes the agent reads, for feeding it a saved screen."""

    def __init__(self, screen, available=()):
        self.frame = [screen.astype(np.int8)]
        self.score = 0
        self.state = None
        self.available_actions = list(available)


def play(arc, game, moves):
    """Play `moves` moves with the baseline agent, as run_local.py does."""
    seed, _ = resolve_seed(game)
    env = run_local.make_env(arc, game, seed % (2 ** 31 - 1), None)
    if env is None:
        sys.exit(f"failed to make env for {game} (run `make games` first)")
    agent = run_local.build_agent(game)
    frame = run_local.ShimFrame(env.reset(), getattr(env, "action_space", None))
    screens, actions, available = [], [], []
    while agent.action_counter < moves:
        screens.append(np.array(frame.frame, dtype=np.uint8)[-1].copy())
        available.append([a.value for a in frame.available_actions])
        action = agent.choose_action([frame], frame)
        eng, data, is_reset = run_local.to_engine_action(action, agent.prev_action_idx)
        actions.append(-1 if is_reset else agent.prev_action_idx)
        obs = env.reset() if is_reset else env.step(eng, data=data)
        frame = run_local.ShimFrame(obs, getattr(env, "action_space", None))
        agent.action_counter += 1
    return agent, screens, actions, available


def onehot_bool(agent, screen):
    """What the agent stores for a screen: _frame_to_tensor, back on the CPU, as bool."""
    return agent._frame_to_tensor(Frame(screen)).cpu().numpy().astype(bool)


def pick_probabilities(agent, logits, available):
    """The exact probability vector _sample_from_combined_output samples from."""
    seen = {}
    real_choice = np.random.choice

    def spy(a, size=None, replace=True, p=None):
        seen["p"] = np.array(p, dtype=np.float32)
        return real_choice(a, size=size, replace=replace, p=p)

    np.random.choice = spy
    try:
        actions = [GameAction.from_id(a) for a in available]
        agent._sample_from_combined_output(logits, actions)
    except ValueError:
        # The baseline itself fails when every allowed move's probability rounds
        # to zero (the normalized vector is NaN). Recorded as NaN: the pick
        # kernel must not inherit this crash.
        pass
    finally:
        np.random.choice = real_choice
    return seen.get("p", np.full(5 + 64 * 64, np.nan, dtype=np.float32))


def mask_of(available):
    m = np.zeros(6, dtype=bool)
    for a in available:
        if 1 <= a <= 6:
            m[a - 1] = True
    return m


def game_versions():
    found = {}
    for meta in (ROOT / "environment_files").rglob("metadata.json"):
        try:
            d = json.loads(meta.read_text())
        except (OSError, ValueError):
            continue
        gid = d.get("game_id", "")
        found.setdefault(gid.split("-")[0], []).append((d.get("date_downloaded", ""), gid))
    return {g: sorted(v)[-1][1] for g, v in found.items()}


def capture(args):
    arc = run_local.make_arcade(True)
    rng = np.random.default_rng(0)
    screens, game_of, actions, available, agents = [], [], [], [], []
    for gi, game in enumerate(GAMES):
        agent, s, a, av = play(arc, game, args.moves)
        print(f"  {game}: {len(s)} moves, buffer {len(agent.experience_buffer)} entries")
        screens += s
        actions += a
        available += av
        game_of += [gi] * len(s)
        agents.append(agent)
    screens = np.stack(screens).astype(np.uint8)
    game_of = np.array(game_of, dtype=np.int8)
    agent = max(agents, key=lambda ag: len(ag.experience_buffer))  # the richer buffer
    out = {"screens": screens, "screen_game": game_of,
           "moves": np.array(actions, dtype=np.int64)}

    # Expansion: the baseline's one-hot for 32 screens of each game
    first = [np.flatnonzero(game_of == gi)[:32] for gi in range(len(GAMES))]
    sel = np.concatenate(first)
    out["onehot_index"] = sel
    out["onehot"] = np.stack([onehot_bool(agent, screens[i]) for i in sel]).astype(np.uint8)

    # Frame comparison: every consecutive pair within a game
    pairs = np.array([(i, i + 1) for i in range(len(screens) - 1)
                      if game_of[i] == game_of[i + 1]], dtype=np.int64)
    out["pair_index"] = pairs
    out["pair_changed"] = np.array([not np.array_equal(screens[i], screens[j]) for i, j in pairs])

    # Hashing: the baseline hash of (one-hot screen, move) for every non-reset move
    hidx = np.array([i for i, m in enumerate(actions) if m >= 0], dtype=np.int64)
    out["hash_index"] = hidx
    out["hash_value"] = np.array([agent._compute_experience_hash(onehot_bool(agent, screens[i]),
                                                                 int(actions[i])) for i in hidx],
                                 dtype=np.uint64)

    # Replay-buffer snapshot, fixed sample lists, and one baseline batch build
    buf = list(agent.experience_buffer)
    out["buffer_screens"] = np.stack([e["state"].argmax(axis=0) for e in buf]).astype(np.uint8)
    out["buffer_moves"] = np.array([e["action_idx"] for e in buf], dtype=np.int64)
    out["buffer_labels"] = np.array([e["reward"] for e in buf], dtype=np.float32)
    out["buffer_hashes"] = np.array([e["hash"] for e in buf], dtype=np.uint64)
    k = min(64, len(buf))
    out["batch_index"] = np.stack([rng.choice(len(buf), k, replace=False) for _ in range(10)])
    first_batch = [buf[i] for i in out["batch_index"][0]]
    out["batch_onehot"] = torch.from_numpy(
        np.stack([e["state"] for e in first_batch])).float().numpy().astype(np.uint8)

    # Move pick: 64 score lists from the trained CNN, with each screen's move mask
    with torch.no_grad():
        # .clone(): a CUDA-graph replay reuses its output memory on the next call
        logits = [agent.action_model(agent._frame_to_tensor(Frame(screens[i])).unsqueeze(0))
                  .squeeze(0).clone() for i in sel]
    out["score_index"] = sel
    out["score_logits"] = np.stack([l.float().cpu().numpy() for l in logits])
    out["score_mask"] = np.stack([mask_of(available[i]) for i in sel])
    out["score_p"] = np.stack([pick_probabilities(agent, logits[n], available[i])
                               for n, i in enumerate(sel)])

    # Edge cases for the pick kernel (plan 5.6)
    base = logits[0]
    edges = [("no clicks", base, [1, 2, 3, 4, 5]), ("only clicks", base, [6]),
             ("extreme scores", base * 50, [1, 2, 3, 4, 5, 6]),
             ("all-zero scores", torch.zeros_like(base), [1, 2, 3, 4, 5, 6])]
    out["edge_name"] = np.array([e[0] for e in edges])
    out["edge_logits"] = np.stack([e[1].float().cpu().numpy() for e in edges])
    out["edge_mask"] = np.stack([mask_of(e[2]) for e in edges])
    out["edge_p"] = np.stack([pick_probabilities(agent, e[1], e[2]) for e in edges])
    for name, p in zip(out["edge_name"], out["edge_p"]):
        if np.isnan(p).any():
            print(f"  note: the baseline cannot sample the '{name}' case (all-zero probabilities)")

    REF_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(REF_DIR / "baseline_v0.npz", **out)
    commit, dirty = git_info()
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit, "git_dirty": dirty,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "games": list(GAMES), "game_versions": game_versions(),
        "moves_per_game": args.moves, "eval_seed": os.environ["EVAL_SEED"],
        "arrays": {name: [list(a.shape), str(a.dtype)] for name, a in out.items()},
    }
    (REF_DIR / "baseline_v0.json").write_text(json.dumps(meta, indent=2) + "\n")
    size = (REF_DIR / "baseline_v0.npz").stat().st_size / 1e6
    print(f"Saved {rel(REF_DIR / 'baseline_v0.npz')} ({size:.1f} MB) and baseline_v0.json")
    if dirty:
        print("WARNING: uncommitted changes in tracked files; capture from a clean commit")


def det(args):
    with tempfile.TemporaryDirectory() as tmp:
        traces = []
        for r in (1, 2):
            path = os.path.join(tmp, f"trace{r}.npz")
            print(f"  deterministic run {r}/2: {args.det_moves:,} moves of {args.game}")
            subprocess.run(DET_RUNNER + ["--game", args.game, "--moves", str(args.det_moves),
                                         "--out", path], cwd=ROOT, check=True)
            traces.append(dict(np.load(path)))
        a, b = traces
        n = min(len(a["actions"]), len(b["actions"]))
        diff = np.flatnonzero(a["actions"][:n] != b["actions"][:n])
        c = min(len(a["checksums"]), len(b["checksums"]))
        cdiff = np.flatnonzero(a["checksums"][:c] != b["checksums"][:c])
        for w in sorted(set(a["warnings"]) | set(b["warnings"])):
            print(f"  nondeterministic op: {w}")
        if len(diff) == 0 and len(cdiff) == 0:
            REF_DIR.mkdir(parents=True, exist_ok=True)
            out = REF_DIR / f"det_{args.game}_{args.det_moves}.npz"
            np.savez_compressed(out, **a)
            print(f"REPEATABLE: both runs chose the same {n:,} moves and the weights matched at "
                  f"every check. Saved {rel(out)}")
        else:
            first_move = int(diff[0]) if len(diff) else None
            first_check = int((cdiff[0] + 1) * 50) if len(cdiff) else None
            print(f"NOT REPEATABLE: first different move at {first_move}, weights first differ "
                  f"by move {first_check}. Sections 3 and 6 fall back to the unit checks.")


def main():
    ap = argparse.ArgumentParser(description="Reference outputs for correctness checks.")
    ap.add_argument("what", choices=["capture", "det"])
    ap.add_argument("--moves", type=int, default=MOVES_PER_GAME, help="capture: moves per game")
    ap.add_argument("--game", default="ls20", help="det: game")
    ap.add_argument("--det-moves", type=int, default=2000, help="det: moves per run")
    args = ap.parse_args()
    capture(args) if args.what == "capture" else det(args)


if __name__ == "__main__":
    main()
