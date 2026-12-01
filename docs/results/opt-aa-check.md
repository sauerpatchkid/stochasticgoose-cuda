# opt-aa-check: the switch off against on

Written by `bench/pairs_report.py` on 2026-12-01. Raw files: [`opt-aa-check/`](opt-aa-check/), one folder per session.

**On:** `OPT_AA_CHECK=1`. **Off:** no `OPT_*` switch. Nothing else differs between the two.

**This is an A/A check.** Nothing in the agent's code reads `OPT_AA_CHECK`, so the 'on' runs run exactly the same code as the 'off' runs. It checks the method: a session that shows a difference here shows one that is not there.

**Test:** ls20, seed 0, 5,000 moves per run, logging off, games offline, each run a fresh process; the steady speed is taken from move 2,000 to the end of the run. A session is one throwaway run with the switch off (not counted), then off/on pairs that take turns at which goes first, and sometimes one profiled pair for the stage times.

**How a session is judged:** each pair gives one ratio, the steady speed on over off. The noise floor is the largest ratio between two timed runs with the same setting in that session. The session shows the switch faster when its smallest ratio is above the floor, and slower when its largest ratio is below one over the floor; otherwise it shows no difference. Speeds are never compared across sessions.

## One row per session

| Session | GPU | Code | Pairs | On/off (median) | Range | Noise floor | Shows |
|---|---|---|---|---|---|---|---|
| `20261130-2359-7181` | Tesla T4 | `2df0893` | 4 | **1.002** (+0.2%) | 0.998–1.003 | 1.003 | no difference shown |

**Does it count?** 1 session on 1 day measured this code (`2df0893`) on a Tesla T4. None shows a difference, as it should be for an A/A check: the method does not invent a speed-up here.

The code id names the files that run, everything outside `docs/` and `notebooks/`: commits that only add records have the same id.

## Session `20261130-2359-7181`, the newest

**Machine:** Tesla T4 (15360 MiB), driver 580.82.07; Intel(R) Xeon(R) CPU @ 2.00GHz, 2 threads; 12.7 GiB RAM; PyTorch 2.8.0 (CUDA 12.8), Python 3.12.3; commit `75bb818`, code `2df0893`.

| Run | Setting | Pair | Steady speed | One-time start-up | Whole run |
|---|---|---|---|---|---|
| 1 | off, throwaway (not counted) |  | 18.87 moves/s | 5.1 s | 270 s |
| 2 | off | 1 | 18.90 moves/s | 7.8 s | 272 s |
| 3 | on | 1 | 18.93 moves/s | 7.9 s | 272 s |
| 4 | on | 2 | 18.93 moves/s | 7.3 s | 271 s |
| 5 | off | 2 | 18.88 moves/s | 5.7 s | 270 s |
| 6 | off | 3 | 18.89 moves/s | 6.7 s | 271 s |
| 7 | on | 3 | 18.95 moves/s | 7.5 s | 271 s |
| 8 | on | 4 | 18.89 moves/s | 6.2 s | 271 s |
| 9 | off | 4 | 18.92 moves/s | 6.3 s | 271 s |
| 10 | off, profiled (stage timers on, slower) |  | 18.63 moves/s | 7.1 s | 275 s |
| 11 | on, profiled (stage timers on, slower) |  | 18.78 moves/s | 6.6 s | 273 s |

| Pair | Went first | Off | On | On/off |
|---|---|---|---|---|
| 1 | off | 18.90 | 18.93 | 1.0014 |
| 2 | on | 18.88 | 18.93 | 1.0028 |
| 3 | off | 18.89 | 18.95 | 1.0032 |
| 4 | on | 18.92 | 18.89 | 0.9983 |

Off: median 18.89 moves/s, range 18.88–18.92 (largest ratio 1.0020). On: median 18.93, range 18.89–18.95 (largest ratio 1.0031). Noise floor 1.0031; on/off median 1.0021, range 0.9983–1.0032: **no difference shown**.

### What the switch changes inside a move

One profiled pair, 3,000 steady moves each. Each stage boundary waits for the GPU, so a profiled run is a little slower than a timed one, and the cost of the boundaries is taken out of each stage. These times show where the switch acts; the speed-up of the whole loop is the on/off ratio above.

| Stage | Off (ms per move) | On (ms per move) | Change |
|---|---|---|---|
| Training step (forward, backward, Adam) | 45.180 | 44.874 | -0.7% |
| Model guess (forward, batch 1) | 3.453 | 3.456 | +0.1% |
| Build training batch + copy to GPU | 1.938 | 1.917 | -1.1% |
| Game step (engine) | 1.504 | 1.423 | -5.4% |
| Move pick (incl. 2 score copies) | 0.654 | 0.656 | +0.2% |
| Screen copy back to CPU | 0.171 | 0.177 | +3.4% |
| Screen to 16 layers (CPU) | 0.145 | 0.149 | +2.3% |
| Screen copy to GPU | 0.133 | 0.140 | +4.9% |
| Pick 64 memories | 0.032 | 0.033 | +1.1% |
| Frame comparison | 0.022 | 0.028 | +24.2% |
| Hash (one-hot state + move) | 0.021 | 0.026 | +25.9% |
| Action + reasoning text | 0.011 | 0.015 | +39.9% |
| Screen to array | 0.010 | 0.015 | +51.7% |
| Store in buffer | 0.001 | 0.006 | +524.4% |
| Other Python work | 0.089 | 0.146 | +64.8% |
| **A whole profiled move** | 53.670 | 53.245 | -0.8% |
