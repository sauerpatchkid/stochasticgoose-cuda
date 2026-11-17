# Project plan

> **Snapshot** of the living project overview, taken on 2026-11-14 at the end of
> Setup. The living version carries the current status and the target date of
> each part: https://claude.ai/artifact/NQjQU73Q9kc2PJDqKbWWtL (ask Matt to share it).
>
> The first plan, from Oct 28, is kept as [plan-2026-10-28.md](plan-2026-10-28.md).
> The baseline report and the comments in the Part 0 code that say
> "plan Section 1.x" refer to that plan.

## Goal

Show the StochasticGoose agent running faster mainly through better use of the
GPU, with ideas from the class. Every GPU part names the class idea it uses.
Changes that are not GPU techniques are extras: built last and reported apart.

## Where we start

Part 0 measured the baseline on Nov 2 on the RTX 5090 (ls20, seed 0, 20,000
moves, logging off). Full report: [results/baseline-v0.md](results/baseline-v0.md).

- Steady speed: **119.9 moves per second** (median of 5 runs, range 117.8–120.9).
- One move takes about 8.5 ms. CNN math is 77% of it (the training step 70.1%,
  the guess 7.1%), data movement and preparation 16%, the game and the rest 7%.
- If every data-movement stage took zero time, the loop would be at most
  **1.19×** faster (Amdahl's law). Larger gains have to come from the CNN math.

## Ground rules

- **GPU first.** The main results are the GPU parts, and each one names the
  class idea it uses. Extras are built last and reported in their own section.
- **One part, one switch, one file.** Every improvement sits behind its own
  `OPT_*` switch, off by default, with its code in its own file under `opt/`.
  With every switch off the agent behaves exactly like `baseline-v0`.
- **The CNN stays in PyTorch.** Our own CUDA code covers the data path only.
- **Part 1 touches only `kernels/`.** The kernels are built and tested without
  the agent or the game, so anyone with an NVIDIA GPU or Colab can work on one.
- **Same test for every timed number.** ls20, seed 0, 20,000 moves, logging
  off, games offline, steady speed after move 2,000, on the RTX 5090. The final
  set of switches is also timed on ft09, because ls20 never clicks and ft09
  only clicks.
- **Correct before fast.** A part's number counts only after its check passes
  (see "How each part is checked").
- **Variants are labeled.** 16-bit math, F's training side and I change the
  arithmetic or the schedule, so each gets its own row and is never reported as
  the same algorithm.
- **Low-payoff parts are reported, not hidden.** L1 to L3 keep their own group,
  each with its measured bound.
- **Simplest version first.** Each improvement is tried on its own, then combined.

## The parts

"Aims at" is the share of one baseline move on ls20 that the part can touch.

### GPU core: the main results

| Part | What it does | Class idea | Aims at | Check |
|---|---|---|---|---|
| **Part 0. Baseline** (done) | Frozen agent, stage timers, benchmarks, saved references, baseline report | Measure first: Amdahl's law sets the ceiling | The "before" numbers | Two deterministic runs chose the same 2,000 moves |
| **Part 1. Our CUDA kernels** | `expand` and `pick`, plain versions, in `kernels/`, tested on their own | Writing kernels; a plain GPU version checked against a CPU reference | Nothing yet: the agent is unchanged | Exact match with the saved references |
| **A. GPU move pick** `OPT_GPU_PICK` | The agent calls `pick`; 8 bytes come back instead of two 16 KB score lists | Fewer host-device transfers; the scan pattern | Move pick, 8.1% | Saved 2,000-move trace |
| **B. Compact screens** `OPT_COMPACT_SCREENS` | Screens travel and are stored as 4 KB; `expand` builds the 16 layers on the GPU | Fewer host-device transfers: 4 KB crosses to the GPU, not 256 KB | Batch build and screen handling, 7.1% | Saved 2,000-move trace |
| **D. Training-math settings** `OPT_CUDNN_BENCHMARK`, `OPT_FUSED_ADAM`, `OPT_CHANNELS_LAST`, `OPT_BF16` | cuDNN autotuning, fused Adam, channels-last; 16-bit (bfloat16) as a labeled variant | Memory layout, memory bandwidth and convolution algorithms; library settings, not our code | CNN math, 77% | Level check |
| **E. Tuned kernels** | Class techniques applied to `expand` and `pick` | Coalesced writes, shared memory, scan with barriers, thread organization | Kernel time only | Exact match with the saved references |
| **I. Train-ahead on a second stream** (stretch) `OPT_TRAIN_AHEAD` | Run the next training step in the background while the next moves play | Asynchronous kernel launches; CUDA streams | About 1.25× by estimate, not measured | Twin run without the overlap; level check |

### GPU parts that are not very effective, kept separate

| Part | What it does | Aims at | Check |
|---|---|---|---|
| **L1. GPU-resident replay buffer** `OPT_GPU_BUFFER` | Keep every stored screen on the GPU and gather batches there | At most 0.1% | Saved 2,000-move trace |
| **L2. GPU compare and hash kernels** `OPT_GPU_COMPARE` | Compare and hash screens on the GPU | At most 0.3% | Exact match with the CPU results |
| **L3. Overlap with CUDA streams** `OPT_OVERLAP` | Run the CPU's bookkeeping while the GPU works | At most 0.5% | Saved 2,000-move trace |

### Extras, built last: not GPU techniques

These change what the code computes, not how the GPU is used: C is a CPU-side
change, and F, G and H skip GPU work instead of speeding it up.

| Part | What it does | Aims at | Check |
|---|---|---|---|
| **C. Direct sampling** `OPT_FAST_SAMPLE` | Pick 64 memories without shuffling the whole buffer | Sampling, 0.3%; 4.6% with a full buffer | Picks are distinct and in range; level check |
| **F. Skip the unused head** `OPT_SKIP_UNUSED_HEAD` | Don't compute the click head when the game has no clicks, or the button head when it has no buttons | The click head is 48% of the CNN math on ls20 | Guess is exact; training by level check (labeled variant) |
| **G. Train once per distinct screen** `OPT_BATCH_DEDUP` | Run the CNN once for each distinct screen in the 64-entry batch | 58% of the batch's CNN work on early ft09; none on ls20 | Same loss and gradients within rounding; level check |
| **H. Reuse the guess** `OPT_REUSE_GUESS` | Skip the CNN when the screen and the weights are unchanged | 72% of guesses on early ft09; none on ls20 | Same score distribution; level check |

## Order

1. **Setup**: done on Nov 14 (the compiler, the build path, the cost of one
   kernel call, a first look at D).
2. **D**, the training-math settings. It goes first because it aims at the CNN
   math, 77% of a move, where Setup's first look measured gains (see the end of
   this page), and its level-check runs can go while the kernels are written.
3. **Part 1**, the kernels `expand` and `pick`.
4. **A** and **B**, which put those kernels to work.
5. **E**, the tuned kernels.
6. **I** (stretch), then **L1 to L3**, then the extras, as time allows. If time
   runs short, cut from the bottom of this list first.

Code freeze is Nov 25 (tag `final-v1`). Result runs finish by Nov 27, the
report and slides by Nov 29, and we present in the week of Nov 30 (the day is
not set yet).

## How our kernels are built

`nvcc` compiles `kernels/*.cu` into one shared library, `kernels/libgoose.so`,
and `goose_cuda.py` calls it through `ctypes`, passing each PyTorch tensor's GPU
address. The library is built with `--cudart shared`, so it uses the CUDA
runtime PyTorch has already loaded, and its kernels run in PyTorch's CUDA
context on the default stream. The README's "CUDA compiler" and "Our kernels"
sections have the commands.

`pick` chooses a move by inverse CDF: a double-precision running sum over the
4,101 move weights, compared with one random number from NumPy's seeded stream.
That is the rule the baseline's `np.random.choice` applies, so the saved trace
can check A.

## How each part is checked

- **Exact match with the saved references** (`tests/reference/baseline_v0.npz`):
  the kernels, plain and tuned (`make test-expand`, `make test-pick`). `expand`
  must give the saved layers value for value. `pick` must choose the move the
  rule chooses for every random number tried on the saved score lists. Where a
  random number points within a billionth of the border between two moves,
  either of the two counts, because two correct kernels may add the weights in
  a different order.
- **Saved 2,000-move trace** (`tests/reference/det_ls20_2000.npz`): parts that
  must not change a single move, such as A and B.
- **Level check**: levels completed across seeds, compared with the baseline.
  It is used only where random draws or arithmetic change (C, D, F, G, H, I),
  because the trace cannot match once rounding changes.

## How results are reported

- Each part: one before-and-after number from the fixed test, with its switch
  off and on.
- E: one table per kernel with three rows, timed with CUDA events: the same job
  done with PyTorch's GPU functions, our plain kernel and our tuned kernel.
- After the code freeze, one speed ladder on ls20: each GPU switch alone, then
  all GPU switches together, then the extras on top, 5 runs each. The final set
  of switches is also run on ft09.
- The report puts the GPU parts first, then the not-very-effective group with
  its measured bounds, then the extras.

## What Setup found (RTX 5090, Nov 14)

**One kernel call from Python** (`make build-check`, medians): 9.9 µs to launch
a kernel, 35 µs if the CPU waits for it to finish, 46 µs if 8 bytes are read
back. One PyTorch operation whose answer is read back costs 54 µs. So a kernel
pays only where it replaces more than about 46 µs of work per call: L2 would
replace 24 µs per move and cannot pay on its own, while A's `pick` replaces a
stage that takes 692 µs.

**First look at D** (`make d-first-look`): the agent's own model, batch of 64
and compiled CUDA graphs, timed outside the agent, one run per setting in a
fresh process. Compare rows within this table only.

| Setting | Training step | Guess |
|---|---|---|
| As the agent runs today | 27.77 ms | 445 µs |
| cuDNN autotuning | 26.32 ms (1.06×) | 582 µs (0.76×) |
| Fused Adam | 27.86 ms (1.00×) | 444 µs (1.00×) |
| Channels-last | 27.13 ms (1.02×) | 473 µs (0.94×) |
| 16-bit forward (bfloat16), labeled variant | 15.43 ms (1.80×) | 524 µs (0.85×) |
| The three 32-bit settings together | 24.77 ms (1.12×) | 509 µs (0.87×) |
| All four together, labeled variant | 10.69 ms (2.60×) | 505 µs (0.88×) |

- The 16-bit forward pass is the large gain. It changes the arithmetic, so it
  stays a labeled variant and needs the level check.
- The three settings that keep 32-bit math give 1.12× together. With one run
  each, their individual differences of a few percent are not established yet.
- No setting made the guess faster, and cuDNN autotuning made it slower, so D
  will try each setting on the training step only.
- Channels-last needs one extra step in the model: the frozen model's `.view()`
  fails on a channels-last tensor, so the tensor is made contiguous after the
  action head's pooling. On the CPU the outputs then agree with the unchanged
  model to within 3e-8.
- These are timings of the two operations alone. The end-to-end speed with each
  switch is measured when D is built.
