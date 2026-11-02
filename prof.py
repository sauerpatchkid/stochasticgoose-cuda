"""prof.py: stage timers and NVTX ranges for plan Section 1. Off by default.

Switches (environment variables):
  PROF_STAGES=1   Time each stage of the agent's loop. Every stage boundary
                  calls torch.cuda.synchronize(), so each stage's time includes
                  its own GPU work and the stages add up to the whole move.
                  That also removes the little CPU/GPU overlap the baseline
                  has, so profiled runs are slightly slower: take end-to-end
                  speed from unprofiled runs (bench/e2e.py).
  PROF_NVTX=1     Mark the same stages, plus each whole move, as NVTX ranges
                  for Nsight Systems, and call cudaProfilerStart/Stop around a
                  steady window so `nsys --capture-range=cudaProfilerApi`
                  records only that window.
  PROF_WARMUP=N   Moves treated as start-up (default 2000). Stage stats and
                  steady-state speed count only the moves after this.
  PROF_CAPTURE=N  Moves in the Nsight capture window (default 2000).

With PROF_STAGES and PROF_NVTX both off, every method returns immediately.
"""
import os
import time

import torch


def _flag(name):
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


class StageTimer:
    def __init__(self):
        self.configure(timing=_flag("PROF_STAGES"), nvtx=_flag("PROF_NVTX"),
                       warmup=int(os.getenv("PROF_WARMUP", "2000")),
                       capture=int(os.getenv("PROF_CAPTURE", "2000")))

    def configure(self, timing=False, nvtx=False, warmup=2000, capture=2000):
        """(Re)set the switches and clear all stats. Used by __init__ and tests."""
        self.timing, self.nvtx = timing, nvtx
        self.warmup, self.capture = warmup, capture
        self.active = timing or nvtx
        self.cuda = torch.cuda.is_available()
        self.sync = timing and self.cuda
        self.moves = 0
        self.totals, self.counts, self._t0 = {}, {}, {}
        self.window_t0 = time.perf_counter() if (timing and warmup == 0) else None

    def tic(self, name):
        """Start stage `name`. Stages must not overlap: toc one before the next tic."""
        if not self.active:
            return
        if self.nvtx:
            torch.cuda.nvtx.range_push(name)
        if self.timing:
            if self.sync:
                torch.cuda.synchronize()
            self._t0[name] = time.perf_counter()

    def toc(self, name):
        """End stage `name` and add its time to the stats (after warm-up)."""
        if not self.active:
            return
        if self.timing:
            if self.sync:
                torch.cuda.synchronize()
            dt = time.perf_counter() - self._t0.pop(name)
            if self.moves >= self.warmup:
                self.totals[name] = self.totals.get(name, 0.0) + dt
                self.counts[name] = self.counts.get(name, 0) + 1
        if self.nvtx:
            torch.cuda.nvtx.range_pop()

    def nvtx_push(self, name):
        """NVTX-only range (not timed), e.g. one per whole move."""
        if self.nvtx:
            torch.cuda.nvtx.range_push(name)

    def nvtx_pop(self):
        if self.nvtx:
            torch.cuda.nvtx.range_pop()

    def move_done(self):
        """Call once per move, after the move's last stage."""
        if not self.active:
            return
        self.moves += 1
        if self.moves == self.warmup and self.timing:
            if self.sync:
                torch.cuda.synchronize()
            self.window_t0 = time.perf_counter()
        if self.nvtx and self.cuda:
            if self.moves == self.warmup:
                torch.cuda.profiler.start()
            elif self.moves == self.warmup + self.capture:
                torch.cuda.profiler.stop()

    def summary(self):
        """Per-stage stats over the steady window as a dict ({} if timing is off)."""
        if not self.timing or self.window_t0 is None:
            return {}
        if self.sync:
            torch.cuda.synchronize()
        window_s = time.perf_counter() - self.window_t0
        moves = max(self.moves - self.warmup, 1)
        stages = {}
        for name, total in sorted(self.totals.items(), key=lambda kv: -kv[1]):
            stages[name] = {
                "calls": self.counts[name],
                "ms_per_move": 1000.0 * total / moves,
                "us_per_call": 1e6 * total / self.counts[name],
                "share": total / window_s,
            }
        other_s = window_s - sum(self.totals.values())
        return {
            "window_moves": moves,
            "window_s": window_s,
            "moves_per_s": moves / window_s,
            "stages": stages,
            "other_ms_per_move": 1000.0 * other_s / moves,
            "other_share": other_s / window_s,
        }


PROF = StageTimer()
