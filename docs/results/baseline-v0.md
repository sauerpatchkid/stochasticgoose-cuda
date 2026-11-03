# baseline-v0: baseline measurements

Written by `bench/report.py` on 2026-11-02. Raw files: [`baseline-v0/`](baseline-v0/).

**Setup:** NVIDIA GeForce RTX 5090, driver 621.01, PyTorch 2.8.0 (CUDA 12.8), Python 3.12.13, WSL2: True, commit `0b59535`.
**Test:** ls20, seed 0, 20,000 moves, logging off, games offline; 5 fresh runs; the steady window starts after 2,000 moves.

## Baseline column

| Metric row | Baseline | Measured as |
|---|---|---|
| One-hot encoding | 20.3 µs per move; 0.43 ms per training batch | CPU one-hot of the screen; the baseline stores screens already expanded, so its batch cost is stacking 64 stored screens + converting to float |
| CPU–GPU transfer | 1.73 ms per 5-move cycle | 23 copies, 19.6 MB: 5 x (screen in + screen out + 2 score lists) + batch + 2 label copies |
| Experience-buffer sampling | 10,000: 0.102 ms · 100,000: 0.984 ms · 200,000: 1.968 ms | pick 64 entries (np.random.choice) + read them from the deque |
| Frame comparison | 1.23 µs per move | np.array_equal on two 4 KB screens |
| Frame hashing | 3.46 µs per move | xxh64 of the 64 KB one-hot state + move (raw 4 KB screen: 0.39 µs) |
| CNN training update | 29.61 ms per step | forward + backward + Adam, batch 64 |
| End-to-end | 172 s per 20,000-move run; **118.3 moves/s** steady (range 117.5–120.0) | median of 5 runs; one-time start-up 3 s |
| Model guess (new row) | 0.48 ms per move | forward pass, batch 1 |
| Move-pick time (new row) | 296.0 µs per move | _sample_from_combined_output: mask, sigmoid, normalize, 2 copies, np.random.choice |

## Where one move's time goes

One profiled run, 18,000 steady moves at 113.7 moves/s. Each stage boundary waits for the GPU, so each stage's time includes its own GPU work; that also removes the baseline's small CPU/GPU overlap (unprofiled: 118.3 moves/s).

![Where one move's time goes](baseline-v0-stages.png)

| Stage | Group | ms per move | Share |
|---|---|---|---|
| Training step (forward, backward, Adam) | CNN math | 6.103 | 69.4% |
| Move pick (incl. 2 score copies) | Data movement and prep | 0.718 | 8.2% |
| Model guess (forward, batch 1) | CNN math | 0.627 | 7.1% |
| Game step (engine) | Game and other | 0.530 | 6.0% |
| Build training batch + copy to GPU | Data movement and prep | 0.354 | 4.0% |
| Screen copy back to CPU | Data movement and prep | 0.101 | 1.1% |
| Screen copy to GPU | Data movement and prep | 0.096 | 1.1% |
| Screen to 16 layers (CPU) | Data movement and prep | 0.094 | 1.1% |
| Pick 64 memories | Data movement and prep | 0.026 | 0.3% |
| Frame comparison | Data movement and prep | 0.017 | 0.2% |
| Hash (one-hot state + move) | Data movement and prep | 0.013 | 0.2% |
| Screen to array | Data movement and prep | 0.009 | 0.1% |
| Action + reasoning text | Game and other | 0.009 | 0.1% |
| Store in buffer | Data movement and prep | 0.005 | 0.1% |
| Other Python work | Game and other | 0.095 | 1.1% |

## Ceiling (plan 1.7, Amdahl's law)

A move takes 8.80 ms here (44.0 ms per 5-move cycle): CNN math 77%, data movement and prep 16%, game and other 7%.

If every data-movement stage took zero time, the loop could be at most **1.19x** faster. That is the ceiling for Sections 3–7; only Section 8 (training math) and Section 7's stale-weight option reach beyond it.
