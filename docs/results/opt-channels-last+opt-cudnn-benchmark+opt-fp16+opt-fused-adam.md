# opt-channels-last+opt-cudnn-benchmark+opt-fp16+opt-fused-adam: the switch off against on

Written by `bench/pairs_report.py` on 2026-12-02. Raw files: [`opt-channels-last+opt-cudnn-benchmark+opt-fp16+opt-fused-adam/`](opt-channels-last+opt-cudnn-benchmark+opt-fp16+opt-fused-adam/), one folder per session.

**On:** `OPT_CHANNELS_LAST=1`, `OPT_CUDNN_BENCHMARK=1`, `OPT_FP16=1`, `OPT_FUSED_ADAM=1`. **Off:** no `OPT_*` switch. Nothing else differs between the two.

**Test:** ls20, seed 0, 5,000 moves per run, logging off, games offline, each run a fresh process; the steady speed is taken from move 2,000 to the end of the run. A session is one throwaway run with the switch off (not counted), then off/on pairs that take turns at which goes first, and sometimes one profiled pair for the stage times.

**How a session is judged:** each pair gives one ratio, the steady speed on over off. The noise floor is the largest ratio between two timed runs with the same setting in that session. The session shows the switch faster when its smallest ratio is above the floor, and slower when its largest ratio is below one over the floor; otherwise it shows no difference. Speeds are never compared across sessions.

## One row per session

| Session | GPU | Code | Pairs | On/off (median) | Range | Noise floor | Shows |
|---|---|---|---|---|---|---|---|
| `20261201-0108-5d8c` | Tesla T4 | `6f160fa` | 4 | **2.197** (+119.7%) | 2.181–2.199 | 1.016 | faster |
| `20261202-0031-d87a` | Tesla T4 | `6f160fa` | 4 | **2.161** (+116.1%) | 2.087–2.170 | 1.030 | faster |

**Does it count?** 2 sessions on 2 days measured this code (`6f160fa`) on a Tesla T4. So far all show: faster. It counts once 3 sessions on different days agree.

The code id names the files that run, everything outside `docs/` and `notebooks/`: commits that only add records have the same id.

## Session `20261202-0031-d87a`, the newest

**Machine:** Tesla T4 (15360 MiB), driver 580.82.07; Intel(R) Xeon(R) CPU @ 2.00GHz, 2 threads; 12.7 GiB RAM; PyTorch 2.8.0 (CUDA 12.8), Python 3.12.3; commit `5bae7b1`, code `6f160fa`.
**Read by:** `opt/train_math.py`.

| Run | Setting | Pair | Steady speed | One-time start-up | Whole run |
|---|---|---|---|---|---|
| 1 | off, throwaway (not counted) |  | 21.30 moves/s | 11.4 s | 246 s |
| 2 | off | 1 | 21.09 moves/s | 5.1 s | 242 s |
| 3 | on | 1 | 44.00 moves/s | 12.4 s | 126 s |
| 4 | on | 2 | 44.61 moves/s | 13.4 s | 126 s |
| 5 | off | 2 | 20.60 moves/s | 4.9 s | 248 s |
| 6 | off | 3 | 20.79 moves/s | 6.3 s | 247 s |
| 7 | on | 3 | 44.81 moves/s | 12.5 s | 124 s |
| 8 | on | 4 | 45.31 moves/s | 12.7 s | 123 s |
| 9 | off | 4 | 20.88 moves/s | 4.5 s | 244 s |
| 10 | off, profiled (stage timers on, slower) |  | 20.60 moves/s | 5.7 s | 248 s |
| 11 | on, profiled (stage timers on, slower) |  | 43.49 moves/s | 12.0 s | 127 s |

| Pair | Went first | Off | On | On/off |
|---|---|---|---|---|
| 1 | off | 21.09 | 44.00 | 2.0865 |
| 2 | on | 20.60 | 44.61 | 2.1662 |
| 3 | off | 20.79 | 44.81 | 2.1556 |
| 4 | on | 20.88 | 45.31 | 2.1699 |

Off: median 20.83 moves/s, range 20.60–21.09 (largest ratio 1.0238). On: median 44.71, range 44.00–45.31 (largest ratio 1.0299). Noise floor 1.0299; on/off median 2.1609, range 2.0865–2.1699: **faster**.

### What the switch changes inside a move

One profiled pair, 3,000 steady moves each. Each stage boundary waits for the GPU, so a profiled run is a little slower than a timed one, and the cost of the boundaries is taken out of each stage. These times show where the switch acts; the speed-up of the whole loop is the on/off ratio above.

| Stage | Off (ms per move) | On (ms per move) | Change |
|---|---|---|---|
| Training step (forward, backward, Adam) | 40.035 | 14.403 | -64.0% |
| Model guess (forward, batch 1) | 3.229 | 3.451 | +6.9% |
| Build training batch + copy to GPU | 2.002 | 1.980 | -1.1% |
| Game step (engine) | 1.563 | 1.524 | -2.5% |
| Move pick (incl. 2 score copies) | 0.690 | 0.661 | -4.1% |
| Screen copy back to CPU | 0.174 | 0.174 | -0.1% |
| Screen to 16 layers (CPU) | 0.161 | 0.153 | -4.5% |
| Screen copy to GPU | 0.140 | 0.135 | -3.3% |
| Pick 64 memories | 0.035 | 0.034 | -2.9% |
| Frame comparison | 0.025 | 0.024 | -3.1% |
| Hash (one-hot state + move) | 0.024 | 0.023 | -3.5% |
| Action + reasoning text | 0.014 | 0.011 | -19.5% |
| Screen to array | 0.013 | 0.011 | -11.5% |
| Store in buffer | 0.002 | 0.001 | -35.2% |
| Other Python work | 0.108 | 0.088 | -18.6% |
| **A whole profiled move** | 48.533 | 22.994 | -52.6% |
