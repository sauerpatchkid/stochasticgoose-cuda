#!/usr/bin/env python3
"""First look at D, the training-math settings: is each one worth building?

The training step and the per-move guess are 77% of a move. This script builds
the agent's model the way the agent does (ActionModel, torch.compile with CUDA
graphs, Adam at 1e-4) and times, for each setting alone and then together:

  - one training step on a 64-screen batch (forward, backward, Adam update),
    the same lines as custom_agents/action.py;
  - the Adam update inside that step, on its own;
  - one guess (forward pass on 1 screen, no gradients).

It changes nothing in the agent. It only measures, so we know which settings
deserve an OPT_* switch. Every setting runs in its own fresh process, because
cuDNN's choices and torch.compile's graphs would otherwise carry over.

    make d-first-look
    uv run python bench/d_first_look.py --quick --in-process   # plumbing check; numbers meaningless

Writes results/bench/dlook_<label>_<time>.csv. Every row records the GPU.
"""
import argparse
import contextlib
import csv
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("EVAL_SEED", "0")
for _name in ("EVAL_LOG_METRICS", "EVAL_LOG_TRANSITIONS", "EVAL_SAVE_VIS"):
    os.environ[_name] = "0"
os.environ.setdefault("EVAL_RESULTS_DIR", tempfile.mkdtemp(prefix="sg_dlook_"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.optim as optim  # noqa: E402
from torch.utils.benchmark import Timer  # noqa: E402

import run_local  # noqa: E402,F401  minimal `agents` package; puts custom_agents/ on sys.path
from action import ActionModel  # noqa: E402
from bench_summary import default_label, git_info, rel  # noqa: E402

OUT_DIR = ROOT / "results" / "bench"
TRAIN_EVERY = 5   # the agent trains on every 5th move (action.py, train_frequency)

# name: (label, the settings switched on). The first is the agent as it runs today.
VARIANTS = {
    "baseline": ("as the agent runs today", ()),
    "cudnn_benchmark": ("cuDNN autotuning", ("cudnn_benchmark",)),
    "fused_adam": ("fused Adam", ("fused_adam",)),
    "channels_last": ("channels-last layout", ("channels_last",)),
    "bf16": ("16-bit forward (bfloat16) *", ("bf16",)),
    "all_exact": ("the three exact settings together",
                  ("cudnn_benchmark", "fused_adam", "channels_last")),
    "all": ("all four together *", ("cudnn_benchmark", "fused_adam", "channels_last", "bf16")),
}
COLUMNS = ["label", "variant", "settings", "train_ms", "train_iqr_ms", "adam_ms", "guess_us",
           "guess_iqr_us", "per_move_ms", "loss_after_warmup", "error", "compiled", "batch",
           "gpu", "torch", "cudnn", "git_commit", "git_dirty"]


class Contiguous(nn.Module):
    """Puts a tensor back in the plain layout (a copy when it is channels-last)."""

    def forward(self, x):
        return x.contiguous()


def build_model(settings, dev):
    """The agent's model and optimizer (action.py, choose_action), plus the settings."""
    model = ActionModel(input_channels=16, grid_size=64).to(dev)
    if "channels_last" in settings:
        # The model flattens the pooled features with .view(), which a channels-last
        # tensor does not allow. One extra step after the pool restores the plain
        # layout there; the values and their order are unchanged.
        model.action_pool = nn.Sequential(model.action_pool, Contiguous())
        model = model.to(memory_format=torch.channels_last)
    if dev.type == "cuda":
        model = torch.compile(model, backend="cudagraphs")
    extra = {"fused": True} if "fused_adam" in settings else {}
    optimizer = optim.Adam(model.parameters(), lr=0.0001, **extra)
    return model, optimizer


def forward_context(settings, dev):
    if "bf16" in settings:
        return torch.autocast(dev.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def train_step(model, optimizer, states, action_indices, rewards, settings, dev):
    """action.py _train_action_model from zero_grad() to optimizer.step(), plus the settings."""
    optimizer.zero_grad()
    if "channels_last" in settings:
        states = states.contiguous(memory_format=torch.channels_last)
    with forward_context(settings, dev):
        combined_logits = model(states)
        selected_logits = combined_logits.gather(1, action_indices.unsqueeze(1)).squeeze(1)
        main_loss = F.binary_cross_entropy_with_logits(selected_logits, rewards)
        all_probs = torch.sigmoid(combined_logits)
        action_confidence = all_probs[:, :5].mean()
        coord_confidence = all_probs[:, 5:].mean()
        total_loss = main_loss - 0.0001 * action_confidence - 0.00001 * coord_confidence
    total_loss.backward()
    optimizer.step()
    return total_loss


def guess(model, screen, settings, dev):
    """action.py choose_action: the forward pass on the current screen."""
    with torch.no_grad():
        if "channels_last" in settings:
            screen = screen.contiguous(memory_format=torch.channels_last)
        with forward_context(settings, dev):
            return model(screen)


def one_hot_screens(n, generator):
    """n random screens as the CNN sees them: float32, n x 16 x 64 x 64, plain layout."""
    colors = torch.randint(0, 16, (n, 64, 64), generator=generator)
    return F.one_hot(colors, 16).permute(0, 3, 1, 2).float().contiguous()


def run_variant(name, quick=False, min_time=2.0, device=None):
    """Build, warm up and time one variant in this process. Returns a dict of numbers.

    It runs on the GPU when there is one, otherwise on the CPU. A test can name "cpu"."""
    settings = VARIANTS[name][1]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = dev.type == "cuda"
    batch, warmup = (4, 3) if quick else (64, 30)
    min_time = 0.02 if quick else min_time
    saved_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = "cudnn_benchmark" in settings
        torch.manual_seed(0)
        if cuda:
            torch.cuda.manual_seed_all(0)
        model, optimizer = build_model(settings, dev)
        data = torch.Generator().manual_seed(1)
        states = one_hot_screens(batch, data).to(dev)
        screen = one_hot_screens(1, data).to(dev)
        action_indices = torch.randint(0, 4101, (batch,), generator=data).to(dev)
        rewards = torch.randint(0, 2, (batch,), generator=data).float().to(dev)

        # Warm-up: torch.compile builds its CUDA graphs and cuDNN settles on its algorithms.
        for _ in range(warmup):
            loss = train_step(model, optimizer, states, action_indices, rewards, settings, dev)
            guess(model, screen, settings, dev)
        loss_after_warmup = float(loss.detach())

        g = dict(train_step=train_step, guess=guess, model=model, optimizer=optimizer,
                 states=states, screen=screen, action_indices=action_indices, rewards=rewards,
                 settings=settings, dev=dev)

        def timed(stmt):
            m = Timer(stmt=stmt, globals=g, num_threads=torch.get_num_threads()).blocked_autorange(
                min_run_time=min_time)
            return m.median, m.iqr

        train, train_iqr = timed("train_step(model, optimizer, states, action_indices, rewards, "
                                 "settings, dev)")
        # The Adam update is timed last, on the gradients of that last training step. They are
        # outputs of the compiled model, which reuses their memory on its next run: once the
        # guess has run, PyTorch may refuse to read them ("accessing tensor output of
        # CUDAGraphs that has been overwritten"). So the optimizer gets its own copies now.
        for p in model.parameters():
            if p.grad is not None:
                p.grad = p.grad.clone()
        one_guess, guess_iqr = timed("guess(model, screen, settings, dev)")
        adam, _ = timed("optimizer.step()")   # on the copies made above
        return {
            "variant": name, "settings": "+".join(settings) or "none",
            "train_ms": round(train * 1e3, 4), "train_iqr_ms": round(train_iqr * 1e3, 4),
            "adam_ms": round(adam * 1e3, 4),
            "guess_us": round(one_guess * 1e6, 2), "guess_iqr_us": round(guess_iqr * 1e6, 2),
            "per_move_ms": round((train / TRAIN_EVERY + one_guess) * 1e3, 4),
            "loss_after_warmup": round(loss_after_warmup, 6), "error": "",
            "compiled": cuda, "batch": batch,
            "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
            "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
        }
    finally:
        torch.backends.cudnn.benchmark = saved_benchmark
        if cuda:
            torch.cuda.empty_cache()


def run_in_child(name, quick, min_time):
    """Run one variant in a fresh process; return its dict, or one that holds the error."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", name, "--min-time", str(min_time)]
    if quick:
        cmd.append("--quick")
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    tail = [ln for ln in (proc.stderr or proc.stdout).strip().splitlines() if ln.strip()]
    return {"variant": name, "settings": "+".join(VARIANTS[name][1]) or "none",
            "error": (tail[-1] if tail else f"exit code {proc.returncode}")[:300]}


def show(rows):
    base = next((r for r in rows if r["variant"] == "baseline" and not r.get("error")), None)

    def ratio(r, key):
        return f"{base[key] / r[key]:5.2f}x" if base and r[key] else "      "

    print(f"\n{'setting':<36}{'training step':>24}{'of it, Adam':>13}{'guess':>20}"
          f"{'per move **':>20}{'loss':>9}")
    for r in rows:
        label = VARIANTS[r["variant"]][0]
        if r.get("error"):
            print(f"{label:<36}  FAILED: {r['error']}")
            continue
        print(f"{label:<36}{r['train_ms']:>14.2f} ms {ratio(r, 'train_ms')}{r['adam_ms']:>10.2f} ms"
              f"{r['guess_us']:>10.0f} us {ratio(r, 'guess_us')}"
              f"{r['per_move_ms']:>10.2f} ms {ratio(r, 'per_move_ms')}{r['loss_after_warmup']:>9.4f}")
    print(" *  different arithmetic (16-bit forward pass): a labeled variant, not the same algorithm")
    print(f" ** per move = training step / {TRAIN_EVERY} + guess: the CNN math of one move, because the")
    print(f"    agent trains on every {TRAIN_EVERY}th move. The 'x' columns are speed against the first row.")
    print("    loss: after the warm-up steps on the same batch from the same start, as a sanity look.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Time the training step and the guess per D setting.")
    ap.add_argument("--variants", default=",".join(VARIANTS),
                    help="comma-separated subset of: " + ", ".join(VARIANTS))
    ap.add_argument("--quick", action="store_true",
                    help="tiny batch and short timings, to check the script runs")
    ap.add_argument("--in-process", action="store_true",
                    help="run every variant in this process (for tests; settings can carry over)")
    ap.add_argument("--min-time", type=float, default=2.0,
                    help="seconds of timing per item (default 2.0)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.child:   # one variant, in the fresh process the parent started
        print("RESULT " + json.dumps(run_variant(args.child, args.quick, args.min_time)))
        return

    names = [n.strip() for n in args.variants.split(",") if n.strip()]
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        sys.exit(f"unknown variant(s): {', '.join(unknown)}")
    label = args.label or default_label()
    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
    print(f"first look at D on {gpu}, PyTorch {torch.__version__}{' (quick)' if args.quick else ''}")
    if not cuda:
        print("NOTE: no GPU here, so nothing is compiled with CUDA graphs and the numbers mean nothing")

    rows = []
    for name in names:
        print(f"  running: {VARIANTS[name][0]} ...", flush=True)
        if args.in_process:
            try:
                rows.append(run_variant(name, args.quick, args.min_time))
            except Exception as exc:   # report it and go on to the next setting
                rows.append({"variant": name, "settings": "+".join(VARIANTS[name][1]) or "none",
                             "error": f"{type(exc).__name__}: {exc}"[:300]})
        else:
            rows.append(run_in_child(name, args.quick, args.min_time))
    show(rows)

    commit, dirty = git_info()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"dlook_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict({c: "" for c in COLUMNS}, **r, label=label, git_commit=commit,
                                 git_dirty=dirty))
    print(f"\nSaved {rel(out)}")
    failed = [VARIANTS[r["variant"]][0] for r in rows if r.get("error")]
    if failed:
        print(f"{len(failed)} setting(s) failed: {', '.join(failed)}")
    if dirty:
        print("WARNING: uncommitted changes in tracked files; commit before reporting numbers")
    return rows


if __name__ == "__main__":
    main()
