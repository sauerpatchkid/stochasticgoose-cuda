# Project plan

> The plan as it stands on 2026-11-30, for Colab only. What has been built and
> measured so far is at the end, under "What the T4 has shown so far". For
> anything newer, ask Matt.
>
> Earlier plans are kept for the record: [plan-2026-11-14.md](plan-2026-11-14.md),
> the RTX 5090 version of this plan, and [plan-2026-10-28.md](plan-2026-10-28.md),
> the first plan. The comments in the Part 0 code that say "plan Section 1.x"
> refer to the first plan.

## Goal

Show the StochasticGoose agent running faster mainly through better use of the
GPU, with ideas from the class. Every GPU part names the class idea it uses.
Changes that are not GPU techniques are extras: built last and reported apart.

## Where we start

Part 0 measured the baseline on a Colab T4 on Nov 18 (ls20, seed 0, 5,000
moves, logging off; session `20261119-0230-2b18`). Full record:
[results/baseline-t4.md](results/baseline-t4.md).

- Steady speed: **19.0 moves per second** (median of 5 runs, range 18.9–19.0;
  identical runs landed within 0.7% of each other).
- One profiled move takes about 53 ms. CNN math is 90% of it (the training step
  83%, the guess 6.5%), data movement and preparation 7%, the game and the rest 4%.
- If every data-movement stage took zero time, the loop would be at most
  **1.07×** faster (Amdahl's law). Larger gains have to come from the CNN math.

Before the move to Colab the baseline was measured on an RTX 5090
([results/baseline-v0.md](results/baseline-v0.md)): 119.9 moves per second,
CNN math 77%, a ceiling of 1.19×. Those numbers are history. They are not
compared with the T4's.

## Ground rules

- **Colab only.** Everything is built, tested and measured on Colab with a
  T4. One run of the finished project on the RTX 5090 may be added at the
  very end as a bonus. Nothing depends on it.
- **GPU first.** The main results are the GPU parts, and each one names the
  class idea it uses. Extras are built last and reported in their own section.
- **One part, one switch, one file.** Every improvement sits behind its own
  `OPT_*` switch, off by default, with its code in its own file under `opt/`.
  With every switch off the agent behaves exactly like `baseline-v0`.
- **The CNN stays in PyTorch.** Our own CUDA code covers the data path only.
- **Part 1 touches only `kernels/`.** The kernels are built and tested without
  the agent or the game, so anyone can work on one in Colab.
- **The same test for every timed number:** ls20, seed 0, 5,000 moves, logging
  off, games offline, the steady speed from move 2,000, on a Colab T4, with
  speeds compared only inside one session (see "How results are measured").
- **Correct before fast.** A part's number counts only after its check passes
  (see "How each part is checked").
- **Variants are labeled.** float16 (in D), F's training side and I change the
  arithmetic or the schedule, so each gets its own row and is never reported as
  the same algorithm.
- **Low-payoff parts are reported, not hidden.** L1 to L3 keep their own group,
  each with its measured bound.
- **Simplest version first.** Each improvement is tried on its own, then combined.

## The parts

"Can touch" is the share of one move on ls20 that the part could affect,
measured on the unchanged agent on a T4 ([results/baseline-t4.md](results/baseline-t4.md)).
It is a ceiling, not a promise. Two figures have no T4 version yet and say so.

### GPU core: the main results

| Part | What it does | Class idea | Can touch | Check |
|---|---|---|---|---|
| **Part 0. Baseline** (done) | Frozen agent, stage timers, benchmarks, saved references, the T4 record | Measure first: Amdahl's law sets the ceiling | The "before" numbers | Five timed runs on a T4 within 0.7% of each other |
| **Part 1. Our CUDA kernels** | `expand` and `pick`, plain versions, in `kernels/`, tested on their own | Writing kernels; a plain GPU version checked against a CPU reference | Nothing yet: the agent is unchanged | Exact match with the saved references |
| **A. GPU move pick** `OPT_GPU_PICK` | The agent calls `pick`; 8 bytes come back instead of two 16 KB score lists | Fewer host-device transfers; the scan pattern | Move pick, 1.4% | Move for move |
| **B. Compact screens** `OPT_COMPACT_SCREENS` | Screens travel and are stored as 4 KB; `expand` builds the 16 layers on the GPU | Fewer host-device transfers: 4 KB crosses to the GPU, not 256 KB | Batch build and screen handling, 5.1% | Move for move |
| **D. Training in float16** `OPT_FP16`, `OPT_CHANNELS_LAST`, `OPT_CUDNN_BENCHMARK`, `OPT_FUSED_ADAM` | The training step in float16 with a gradient scaler (a labeled variant), plus channels-last, cuDNN autotuning and fused Adam | Tensor cores; memory layout and bandwidth; convolution algorithms; library settings, not our code | The training step, 83% | Level check |
| **E. Tuned kernels** | Class techniques applied to `expand` and `pick` | Coalesced writes, shared memory, scan with barriers, thread organization | Kernel time only | Exact match with the saved references |
| **I. Train-ahead on a second stream** (stretch) `OPT_TRAIN_AHEAD` | Run the next training step in the background while the next moves play | Asynchronous kernel launches; CUDA streams | About 1.1× at most, by estimate: the GPU is already busy for about 90% of a move | Twin run without the overlap; level check |

### GPU parts that are not very effective, kept separate

| Part | What it does | Can touch | Check |
|---|---|---|---|
| **L1. GPU-resident replay buffer** `OPT_GPU_BUFFER` | Keep every stored screen on the GPU and gather batches there | Very little once B is in (at most 0.1% on the RTX 5090; not measured on a T4) | Move for move |
| **L2. GPU compare and hash kernels** `OPT_GPU_COMPARE` | Compare and hash screens on the GPU | Hash and frame comparison, 0.1% | Exact match with the CPU results |
| **L3. Overlap with CUDA streams** `OPT_OVERLAP` | Run the CPU's bookkeeping while the GPU works | Well under 1% | Move for move |

### Extras, built last: not GPU techniques

These change what the code computes, not how the GPU is used: C is a CPU-side
change, and F, G and H skip GPU work instead of speeding it up.

| Part | What it does | Can touch | Check |
|---|---|---|---|
| **C. Direct sampling** `OPT_FAST_SAMPLE` | Pick 64 memories without shuffling the whole buffer | Sampling, 0.1% on the 5,000-move test; more as the buffer grows | Picks are distinct and in range; level check |
| **F. Skip the unused head** `OPT_SKIP_UNUSED_HEAD` | Don't compute the click head when the game has no clicks, or the button head when it has no buttons | The click head, about half of the CNN math on ls20 (48% on the RTX 5090; not timed on a T4) | Guess is exact; training by level check (labeled variant) |
| **G. Train once per distinct screen** `OPT_BATCH_DEDUP` | Run the CNN once for each distinct screen in the 64-entry batch | 58% of the batch's CNN work on early ft09; none on ls20 | Same loss and gradients within rounding; level check |
| **H. Reuse the guess** `OPT_REUSE_GUESS` | Skip the CNN when the screen and the weights are unchanged | 72% of guesses on early ft09; none on ls20 | Same score distribution; level check |

## Order

1. **Setup**, done on Nov 14: the compiler, the build path, the cost of one
   kernel call, a first look at D.
2. **The move to Colab**, Nov 18 and 19: the notebook on a T4, the baseline
   measured the agreed way, float16 timed (D became the float16 recipe), the
   handout for the partners, and notebook cells that work for any part and
   measure it.
3. **The missing pieces**, which the parts depend on: the move-for-move check
   for Colab (A, B, L1, L3), the level check sized for a T4 (C, D, F, G, H, I),
   the wiring points in `custom_agents/action.py`, and kernel timing with CUDA
   events (E). The level check is built (Nov 30) and waits for its size; the
   other three are not built yet.
4. **The parts.** The partners choose from the handout and Matt takes what is
   left. Some parts chain: the `pick` kernel, then A, then the tuned `pick`; the
   `expand` kernel, then B, then the tuned `expand` (L1 fits here); D and the
   level check, then I if there is time; the extras last. If time runs short,
   cut from the bottom of the list of parts first.

Since Nov 29 there are no dates to plan around: as fast as possible, the most
important parts first. Since Nov 30 every step has its own Colab notebook in
`notebooks/`.

## How our kernels are built

`nvcc` compiles `kernels/*.cu` into one shared library, `kernels/libgoose.so`,
and `goose_cuda.py` calls it through `ctypes`, passing each PyTorch tensor's GPU
address. The library is built with `--cudart shared`, so it uses the CUDA
runtime PyTorch has already loaded, and its kernels run in PyTorch's CUDA
context on the default stream. The README's "CUDA compiler" and "Our kernels"
sections have the commands; on Colab the notebook runs them.

`pick` chooses a move by inverse CDF: a double-precision running sum over the
4,101 move weights, compared with one random number from NumPy's seeded stream.
That is the rule the baseline's `np.random.choice` applies, so A can be checked
move for move.

## How each part is checked

- **Exact match with the saved references** (`tests/reference/baseline_v0.npz`):
  the kernels, plain and tuned (`make test-expand`, `make test-pick`, which run
  on a T4). `expand` must give the saved layers value for value. `pick` must
  choose the move the rule chooses for every random number tried on the saved
  score lists. Where a random number points within a billionth of the border
  between two moves, either of the two counts, because two correct kernels may
  add the weights in a different order.
- **Move for move**: parts that must not change a single move (A, B, L1, L3).
  On Colab this is a deterministic run with the switch off against the same run
  with it on, in one session. The saved 2,000-move trace
  (`tests/reference/det_ls20_2000.npz`) was recorded on the RTX 5090 and may not
  repeat on a T4. **Not built yet.**
- **Level check**: levels completed across seeds with the switch on, compared
  with the baseline. It is used where random draws or arithmetic change (C, D,
  F, G, H, I), because a move-for-move check cannot match once rounding changes.
  It has to fit a T4: about 19 moves per second and 12 GB of RAM. Built on
  Nov 30: `bench/levels.py` and the notebook `04_level_check`. A part passes when
  its levels in total are at least the lower of two totals of the unchanged
  agent at the same size; the size is chosen from the notebook's `size` run.

A part's check runs in its own notebook, or in `04_level_check` for the level
check.

## How results are measured

Agreed on Nov 18. `make measure-part` (run by a part's measuring notebook, for D
`03_D_float16`) does all of it for a part, and `make baseline-t4` did it for the
baseline.

1. **The fixed test on a T4:** ls20, seed 0, 5,000 moves, logging off, games
   offline. The number is the steady speed over moves 2,000 to 5,000. One run
   takes about four and a half minutes.
2. **A speed-up is worked out only inside one Colab session**, on one machine:
   one throwaway run with the switch off, then off/on pairs, each run in a
   fresh process. There are 4 pairs, and they take turns at which setting goes
   first, so a slow drift over the session cancels out. Each pair gives one
   ratio, on over off; the session reports their median and range.
3. **A noise floor for every session:** the largest ratio between two timed
   runs with the same setting. The session shows the part faster only when its
   smallest ratio is above the floor, and slower only when its largest ratio is
   below one over the floor.
4. **Three sessions on different days**, measuring the same code, must agree
   before a result counts. The record says which sessions measured which code.
5. **Two numbers per part:** the time of the stage it changes, off and on, from
   one profiled pair (`PROF_STAGES=1`), and the whole-loop ratio from the timed
   pairs. A part that touches a few percent of a move may not show in the whole
   loop, so its stage time is what shows what it does.
6. **Every row saves** the GPU, driver, CPU, RAM, commit, switches and session.
   Rows from anything that is not a T4 are kept, but apart. Moves per second is
   reported per session and never compared across sessions.
7. **Nothing is lost when a session ends:** each run's row is written as it
   finishes, and the record is pushed before the session ends, with a download
   as backup.

For later, if there is time: a second game (ft09, where G and H pay off), a
longer test for the final number only, and the GPU's temperature and clock
logged during runs.

## How results are reported

- Each part: its record, `docs/results/<switch>.md` (for `OPT_GPU_PICK`,
  `opt-gpu-pick.md`), with one row per session.
- E: one table per kernel with three rows, timed with CUDA events: the same job
  done with PyTorch's GPU functions, our plain kernel and our tuned kernel.
- One speed ladder on ls20 at the end (`20_final_measurements`): each GPU switch
  alone, then all GPU switches together, then the extras on top, each measured
  the agreed way.
- The report puts the GPU parts first, then the not-very-effective group with
  its measured bounds, then the extras.
- If there is time, one run of the finished project on the RTX 5090, reported
  apart as a bonus.

## What the T4 has shown so far

**The training step in float16** (Nov 18, in the session of the baseline). The
agent's own model was timed outside the agent with `bench/d_first_look.py`'s
method: a batch of 64, compiled CUDA graphs, one run per setting in a fresh
process. These are Colab output, not in `docs/results/`.

| Setting | Training step | Guess |
|---|---|---|
| As the agent runs today | 217.4 ms | 2,935 µs |
| float16 | 100.8 ms (2.16×) | 2,911 µs (1.01×) |
| float16 and cuDNN autotuning | 104.9 ms (2.07×) | 2,930 µs (1.00×) |
| float16, autotuning and channels-last | 82.5 ms (2.63×) | 2,811 µs (1.04×) |
| float16 and all three settings | 81.2 ms (2.68×) | 2,809 µs (1.04×) |

- Without float16 the three settings do not help on a T4: in one session they
  made the training step 0.78× as fast together. bfloat16, which a T4 has no
  hardware for, was about four times slower. So D is the float16 recipe, and
  bfloat16 is dropped.
- float16 needs a gradient scaler. In every float16 run the scale settled at
  32,768 after the warm-up, and the loss stayed close to the 32-bit loss.
- From the baseline's split, the full recipe could make a whole move about 2×
  faster. That is an estimate from timings outside the agent. The real number
  comes from `make measure-part`: see "D in the agent" below.
- Channels-last needs one extra step in the model: the frozen model's `.view()`
  fails on a channels-last tensor, so the tensor is made contiguous after the
  action head's pooling.

**The A/A check** (Nov 30, the notebook `02_aa_check`). The measuring method
was run with a switch that nothing reads, so both settings ran the same code.
It showed no difference: 1.002 over 4 pairs, against a noise floor of 1.003.
So the method does not invent a speed-up. The record is
`docs/results/opt-aa-check.md` on the branch `infra/aa-check`.

**D in the agent** (Nov 30, the notebook `03_D_float16`). All four switches are
in `main`. A probe timed the settings the way the agent uses them, with the
guess left in 32-bit: the training step took 201 ms unchanged, 95 ms in float16
and 80 ms with all four settings, where the guess ran about 0.88× as fast
(channels-last costs it a little). In the first of three measuring sessions the
whole loop ran **2.20× faster** with all four switches on (20.5 to 45.1 moves
per second), and the training step went from 41.0 to 14.6 ms per move. That
number counts once two more sessions on other days agree and the level check
passes. The record is on the branch `opt/d-train-math`.

**One kernel call from Python** has only been timed on the RTX 5090 (Nov 14,
`make build-check`): 9.9 µs to launch a kernel, 46 µs when 8 bytes are read
back, against 54 µs for one PyTorch operation whose answer is read back. A
kernel pays only where it replaces more than that per call. It has not been
measured on a T4.
