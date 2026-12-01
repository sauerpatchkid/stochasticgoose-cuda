# opt-channels-last+opt-cudnn-benchmark+opt-fp16+opt-fused-adam: the switch off against on

Written by `bench/pairs_report.py` on 2026-12-01. Raw files: [`opt-channels-last+opt-cudnn-benchmark+opt-fp16+opt-fused-adam/`](opt-channels-last+opt-cudnn-benchmark+opt-fp16+opt-fused-adam/), one folder per session.

**On:** `OPT_CHANNELS_LAST=1`, `OPT_CUDNN_BENCHMARK=1`, `OPT_FP16=1`, `OPT_FUSED_ADAM=1`. **Off:** no `OPT_*` switch. Nothing else differs between the two.

**Test:** ls20, seed 0, 5,000 moves per run, logging off, games offline, each run a fresh process; the steady speed is taken from move 2,000 to the end of the run. A session is one throwaway run with the switch off (not counted), then off/on pairs that take turns at which goes first, and sometimes one profiled pair for the stage times.

**How a session is judged:** each pair gives one ratio, the steady speed on over off. The noise floor is the largest ratio between two timed runs with the same setting in that session. The session shows the switch faster when its smallest ratio is above the floor, and slower when its largest ratio is below one over the floor; otherwise it shows no difference. Speeds are never compared across sessions.

## One row per session

| Session | GPU | Code | Pairs | On/off (median) | Range | Noise floor | Shows |
|---|---|---|---|---|---|---|---|
| `20261201-0108-5d8c` | Tesla T4 | `6f160fa` | 4 | **2.197** (+119.7%) | 2.181–2.199 | 1.016 | faster |

**Does it count?** 1 session on 1 day measured this code (`6f160fa`) on a Tesla T4. So far all show: faster. It counts once 3 sessions on different days agree.

The code id names the files that run, everything outside `docs/` and `notebooks/`: commits that only add records have the same id.

## Session `20261201-0108-5d8c`, the newest

**Machine:** Tesla T4 (15360 MiB), driver 580.82.07; Intel(R) Xeon(R) CPU @ 2.00GHz, 2 threads; 12.7 GiB RAM; PyTorch 2.8.0 (CUDA 12.8), Python 3.12.3; commit `e19e4be`, code `6f160fa`.
**Read by:** `opt/train_math.py`.

| Run | Setting | Pair | Steady speed | One-time start-up | Whole run |
|---|---|---|---|---|---|
| 1 | off, throwaway (not counted) |  | 20.44 moves/s | 9.6 s | 254 s |
| 2 | off | 1 | 20.44 moves/s | 5.4 s | 250 s |
| 3 | on | 1 | 44.58 moves/s | 12.8 s | 125 s |
| 4 | on | 2 | 44.98 moves/s | 11.7 s | 123 s |
| 5 | off | 2 | 20.46 moves/s | 6.3 s | 251 s |
| 6 | off | 3 | 20.63 moves/s | 7.2 s | 250 s |
| 7 | on | 3 | 45.28 moves/s | 11.7 s | 122 s |
| 8 | on | 4 | 45.15 moves/s | 12.5 s | 123 s |
| 9 | off | 4 | 20.53 moves/s | 5.3 s | 249 s |
| 10 | off, profiled (stage timers on, slower) |  | 20.27 moves/s | 7.0 s | 254 s |
| 11 | on, profiled (stage timers on, slower) |  | 43.53 moves/s | 12.5 s | 127 s |

| Pair | Went first | Off | On | On/off |
|---|---|---|---|---|
| 1 | off | 20.44 | 44.58 | 2.1813 |
| 2 | on | 20.46 | 44.98 | 2.1989 |
| 3 | off | 20.63 | 45.28 | 2.1948 |
| 4 | on | 20.53 | 45.15 | 2.1988 |

Off: median 20.50 moves/s, range 20.44–20.63 (largest ratio 1.0096). On: median 45.07, range 44.58–45.28 (largest ratio 1.0158). Noise floor 1.0158; on/off median 2.1968, range 2.1813–2.1989: **faster**.

### What the switch changes inside a move

One profiled pair, 3,000 steady moves each. Each stage boundary waits for the GPU, so a profiled run is a little slower than a timed one, and the cost of the boundaries is taken out of each stage. These times show where the switch acts; the speed-up of the whole loop is the on/off ratio above.

| Stage | Off (ms per move) | On (ms per move) | Change |
|---|---|---|---|
| Training step (forward, backward, Adam) | 41.042 | 14.605 | -64.4% |
| Model guess (forward, batch 1) | 3.269 | 3.454 | +5.7% |
| Build training batch + copy to GPU | 1.915 | 1.897 | -0.9% |
| Game step (engine) | 1.520 | 1.433 | -5.7% |
| Move pick (incl. 2 score copies) | 0.670 | 0.648 | -3.2% |
| Screen copy back to CPU | 0.180 | 0.172 | -4.3% |
| Screen to 16 layers (CPU) | 0.148 | 0.144 | -2.9% |
| Screen copy to GPU | 0.140 | 0.133 | -4.8% |
| Pick 64 memories | 0.034 | 0.032 | -5.8% |
| Frame comparison | 0.029 | 0.023 | -18.9% |
| Hash (one-hot state + move) | 0.027 | 0.023 | -14.5% |
| Screen to array | 0.017 | 0.012 | -27.2% |
| Action + reasoning text | 0.016 | 0.013 | -22.0% |
| Store in buffer | 0.007 | 0.003 | -61.0% |
| Other Python work | 0.147 | 0.096 | -34.3% |
| **A whole profiled move** | 49.345 | 22.972 | -53.4% |
