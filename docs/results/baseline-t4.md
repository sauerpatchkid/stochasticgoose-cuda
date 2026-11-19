# baseline-t4: baseline measurements

Written by `bench/report.py` on 2026-11-19. Raw files: [`baseline-t4/`](baseline-t4/), one folder per session.

**Test:** ls20, seed 0, 5,000 moves per run, logging off, games offline, each run a fresh process. The steady speed is taken from move 2,000 to the end of the run. A session starts with a throwaway run, which is not counted.

## Steady speed, one row per session

| Session | GPU | Commit | Runs | Steady speed (median) | Range | Noise floor |
|---|---|---|---|---|---|---|
| `20261119-0230-2b18` | Tesla T4 | `3a8ffe0` | 5 | **19.0 moves/s** | 18.9–19.0 | 1.007 (0.7%) |

Moves per second is compared only inside one session. The noise floor is the largest ratio between two timed runs of the same session: an improvement measured in that session counts as shown only when its smallest off/on ratio is above it.

## Session `20261119-0230-2b18`

**Machine:** Tesla T4 (15360 MiB), driver 580.82.07; Intel(R) Xeon(R) CPU @ 2.00GHz, 2 threads; 12.7 GiB RAM; PyTorch 2.8.0 (CUDA 12.8), Python 3.12.3; commit `3a8ffe0`.

| Run | Steady speed | One-time start-up | Whole run |
|---|---|---|---|
| throwaway (not counted) | 19.1 moves/s | 2.9 s | 265 s |
| 1 | 19.0 moves/s | 8.3 s | 272 s |
| 2 | 18.9 moves/s | 8.2 s | 273 s |
| 3 | 18.9 moves/s | 7.5 s | 273 s |
| 4 | 19.0 moves/s | 6.8 s | 270 s |
| 5 | 19.0 moves/s | 8.3 s | 272 s |
| profiled (stage timers on, slower) | 18.7 moves/s | 8.3 s | 276 s |

Timed runs: median **19.0 moves/s**, range 18.9–19.0, noise floor 1.007; one-time start-up 8.2 s (median); a whole run 272 s (median).

### Where one move's time goes

One profiled run, 3,000 steady moves at 18.7 moves/s. Each stage boundary waits for the GPU, so each stage's time includes its own GPU work. A boundary also costs 8.1 µs by itself (0.19 ms per move in total); that is measured when the window opens and subtracted, so the table approximates an unprofiled move: 18.8 moves/s after the correction, against 19.0 in the timed runs.

![Where one move's time goes](baseline-t4-stages.png)

| Stage | Group | ms per move | Share |
|---|---|---|---|
| Training step (forward, backward, Adam) | CNN math | 44.294 | 83.2% |
| Model guess (forward, batch 1) | CNN math | 3.460 | 6.5% |
| Build training batch + copy to GPU | Data movement and prep | 2.153 | 4.0% |
| Game step (engine) | Game and other | 1.734 | 3.3% |
| Move pick (incl. 2 score copies) | Data movement and prep | 0.748 | 1.4% |
| Screen copy back to CPU | Data movement and prep | 0.193 | 0.4% |
| Screen to 16 layers (CPU) | Data movement and prep | 0.178 | 0.3% |
| Screen copy to GPU | Data movement and prep | 0.153 | 0.3% |
| Pick 64 memories | Data movement and prep | 0.038 | 0.1% |
| Hash (one-hot state + move) | Data movement and prep | 0.032 | 0.1% |
| Frame comparison | Data movement and prep | 0.032 | 0.1% |
| Action + reasoning text | Game and other | 0.020 | 0.0% |
| Screen to array | Data movement and prep | 0.019 | 0.0% |
| Store in buffer | Data movement and prep | 0.008 | 0.0% |
| Other Python work | Game and other | 0.193 | 0.4% |

### Ceiling (Amdahl's law)

A profiled move takes 53.44 ms here: CNN math 90%, data movement and prep 7%, game and other 4%.

If every data-movement stage took zero time, the loop could be at most **1.07x** faster. That is the most all the parts aimed at data movement can give together; anything beyond it has to come from the CNN math.
