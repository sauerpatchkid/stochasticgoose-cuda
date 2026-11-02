> **Snapshot** of the living plan doc, exported 2026-11-02 for teammates. Living version: https://claude.ai/artifact/KcDH1KQqBKXqXpd8HcU5ja (ask Matt to share it).
>
> **Changed since this snapshot was written:** the work lives in this separate private repo instead of a `cmpe214` branch of the capstone repo (Section 1.1). `baseline-v0` tags the import of capstone `main` at `f7c611b`, i.e. option A. New switches are named `OPT_*` (e.g. `OPT_GPU_EXPAND`) rather than the `EVAL_GPU_EXPAND` example in Section 2.7. The `standard`/`quick` suite games are listed in `games.txt`.

# CMPE 214 Project Plan: Accelerating StochasticGoose

2026-10-28 · Matt

## Overview

We make StochasticGoose faster without changing what it learns, by rewriting only its data-handling hot spots as our own CUDA kernels. Our proposal estimate is about 1.5× faster with the same math (roughly 130 to 170–220 moves per second), and about 2.5× if 16-bit training holds up. Section 1 replaces those estimates with measurements.

**Ground rules**

- **Only the hot spots become CUDA.** At most three small kernels: screen expansion, move pick and an optional frame check. The CNN, the game and the rest of the agent stay in Python and PyTorch.
- **Every change is an on/off setting.** Each optimization gets its own config switch, off by default, so we measure one change at a time and can switch off anything that misbehaves.
- **Same test, same machine.** Every reported number comes from the RTX 5090 with the same game, seed, move count and timing method (Section 1). Code can be written and tested on any NVIDIA GPU or on Colab.
- **Correct before fast.** A speedup counts only after the change passes its correctness check against the saved baseline run (Section 1).

**How the sections map to the proposal**

| Section | Proposal item | Fills these metric rows | Our own CUDA code? |
|---|---|---|---|
| 1. Measure the baseline | Limitations 1–4 | Baseline column, every row | No, timers only |
| 2. Build pipeline and first kernel | Groundwork | None; measures the cost of one kernel call | A test kernel |
| 3. Keep screens on the GPU | Optimization 2 | One-hot encoding; CPU–GPU transfer | Yes: expansion kernel |
| 4. Pick 64 memories directly | Optimization 3 | Experience-buffer sampling | Optional: gather inside the expansion kernel |
| 5. The GPU picks the move | Optimization 1 | CPU–GPU transfer per move; move-pick time (new row) | Yes: pick kernel |
| 6. Frame comparison and hashing | Prof. Wang's suggestion | Frame comparison; frame hashing | Optional: comparison fused into the expansion kernel |
| 7. Work in parallel | Optimization 4 | End-to-end execution time | No: CUDA streams from Python |
| 8. Tune the training math | Optimization 5 | CNN training update | No: PyTorch settings |
| 9. Prove it still learns | Results | End-to-end; levels completed | No |
| 10. Report and presentation | Results | All rows | No |

Two rows worth adding to the slide's metrics table: moves per second (the headline number) and move-pick time per move.

Each section ends in something you can explain in one breath: what we changed, why, and the before/after number. Each to-do list gives the options with pros and cons, then a **Start with** pick and the reason.

**Timeline**

| Work | Start | End |
|---|---|---|
| Sections 1–2: measure, build pipeline | Oct 28 | Nov 4 |
| Track A: Sections 3–4 (screens, sampling) | Nov 4 | Nov 13 |
| Track B: Sections 5–6 (move pick, frames) | Nov 4 | Nov 13 |
| Track C: Section 8 (training math) | Nov 4 | Nov 11 |
| Track C: Section 7 (overlap) | Nov 12 | Nov 19 |
| Section 9: speed ladder, learning check | Nov 19 | Nov 25 |
| Code freeze | Nov 20 | Nov 20 |
| Section 10: report and slides | Nov 23 | Dec 1 |
| Thanksgiving | Nov 26 | Nov 26 |
| Present and submit (assumed) | Dec 1 | Dec 5 |

After Sections 1 and 2, three tracks can run side by side because they touch different code: Track A is Sections 3–4 (training data), Track B is Sections 5–6 (each move) and Track C is Section 8, then 7. The capstone's final report is due right after, on Dec 7, so plan to freeze code by about Nov 20.

## 1. Measure the baseline

We freeze the original agent, time every stage of its loop the GPU-correct way and save reference outputs, so every later section has a fair "before" number and a correctness check.

**What we can say after:** "One 5-move cycle takes X ms; Y% is training math and Z% is moving and reshaping data, which is the part our kernels target." Evidence: the filled Baseline column, a per-stage bar chart and one Nsight Systems timeline showing the GPU sitting idle between moves.

**To-do**

- **1.1 Freeze the baseline code.** Create a `cmpe214` branch and tag the starting commit `baseline-v0`.

| Option | Pros | Cons |
|---|---|---|
| A. Original StochasticGoose on `main` (`custom_agents/action.py`) | Matches the proposal's numbers: 16-layer screens in memory, a 16.8 MB training batch, 23 copies per 5 moves; smallest code | Wins must be copied into the capstone agent afterwards |
| B. Capstone `glassbox` agent with every upgrade switched off | Wins land in the capstone directly | About 220 extra lines of hooks; it already stores 4 KB screens and expands them with PyTorch on the GPU, so the slides' "bulky screens" numbers won't match |

**Start with A.** It is the code the proposal describes. Keep B's PyTorch-only fix as a comparison arm in Section 3, where it shows what our own kernel adds beyond PyTorch's built-in operations.

- **1.2 Fix the test conditions.** One game, one seed and a fixed move count, with logging and pictures off (`EVAL_LOG_METRICS=0 EVAL_LOG_TRANSITIONS=0`), the same for every run. Use a game that never levels up, such as `ls20`, because a level-up resets the buffer and model mid-run.
  - Pros: removes the biggest sources of run-to-run noise.
  - Cons: one game is narrow, so Section 9 re-checks speed on a click game (`ft09`).
  - Sampling cost grows with buffer size, so time it at 10,000, 100,000 and 200,000 stored entries (a pre-filled buffer is fine for this).

- **1.3 Add stage timers.** Time each stage of one 5-move cycle: screen to tensor, model guess, move pick, copies out, hash and store, batch build, training step.

| Option | Pros | Cons |
|---|---|---|
| A. CUDA events around GPU stages, `time.perf_counter()` around CPU stages | Measures GPU time itself, at about 0.5 µs resolution; cheap enough to leave on | Placed by hand; an event only sees work on its own stream |
| B. `torch.utils.benchmark.Timer` on single functions | Handles sync and warm-up for you; ideal for the table's per-row numbers | Runs the function alone, so it misses effects of the full loop |
| C. PyTorch Profiler | Per-operation breakdown with no hand-placed timers | Adds overhead; coarser per-stage totals |

**Start with A in the loop and B for the per-row microbenchmarks.** Use C only if a stage's time is a mystery. The Lecture 3 trap applies everywhere: GPU calls return before the work is done, so a CPU stopwatch without a sync measures only the launch.

- **1.4 Take one Nsight Systems timeline.** Mark each stage with NVTX ranges (`torch.cuda.nvtx.range_push` / `range_pop`), profile about 2,000 moves with the `nsys` command line inside WSL2, then open the report in the Nsight Systems app on Windows.
  - Pros: the "why" picture for the report, showing each stop-and-wait copy and the idle GPU.
  - Cons: profiled runs are slower, so take the table's times from 1.3, not from the profile.
  - The class's `nvprof` won't work: NVIDIA dropped it for compute capability 8.0 and newer. Nsight Compute (per-kernel detail for Sections 3 and 5) works in WSL2 once GPU performance counters are enabled on Windows: NVIDIA App → System → Advanced → Developer → Manage GPU Performance Counters.

- **1.5 Save reference outputs for correctness checks.** The same seed is not bit-for-bit repeatable once training starts: the capstone saw identical runs split after about 300 moves, because some CUDA kernels are nondeterministic.

| Option | Pros | Cons |
|---|---|---|
| A. Unit checks: save fixed inputs (1,000 screens, a buffer snapshot, a batch of model outputs) and the baseline's outputs for them | Fast; isolates each kernel; expansion and gather must match exactly | Doesn't test the whole loop |
| B. Deterministic mode (`torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False`): record the first 2,000 moves' actions and losses | Strict end-to-end check of data-path changes | Slower; some operations may raise errors; can't be used once the move pick draws GPU random numbers (Section 5) |
| C. Behavior check: levels completed over several seeds | What finally matters | Noisy: the capstone found a 9.6× spread between seeds |

**Start with A for every kernel, B for Sections 3**** and 6 (Section 4 draws new random picks, so it gets a statistical check)****, and C once, in Section 9.**

- **1.6 Fill the Baseline column.** Repeat each measurement at least 5 times and report the median and spread as absolute numbers, not only speedups, following Hoefler and Belli's benchmarking rules. Record the setup: GPU, driver, CUDA, PyTorch and WSL2 versions.

| Metric row | Measure it as |
|---|---|
| One-hot encoding | ms to expand one 64-screen training batch, and per move |
| CPU–GPU transfer | ms spent copying per 5-move cycle, both directions |
| Experience-buffer sampling | ms to pick 64 entries and build the batch, at the 3 buffer sizes |
| Frame comparison | µs per move |
| Frame hashing | µs per move |
| CNN training update | ms per training step (forward, backward, Adam) |
| End-to-end | seconds for a fixed 20,000-move run, and moves per second |

- **1.7 Work out the ceiling.** If training math is two-thirds of each cycle, removing everything else makes the loop at most 3× faster (Amdahl's law, Lecture 3). Knowing this before writing kernels tells us which sections can matter most.

Sources: [NVIDIA, timing CUDA code with events](https://developer.nvidia.com/blog/parallelforall/how-implement-performance-metrics-cuda-cc) · [CUDA on WSL user guide](https://docs.nvidia.com/cuda/archive/13.4.2/wsl-user-guide/index.html) · [nvprof support change](https://docs.nvidia.com/cuda/profiler-users-guide/changelog.html) · [Nsight Compute system requirements](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html) · [GPU counter permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM) · [PyTorch reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html) · [PyTorch benchmark recipe](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html) · [Hoefler and Belli, SC15](https://www.unixer.de/publications/index.php?pub=222)

## 2. Build pipeline and first kernel

We set up the shortest path from a `.cu` file to a function the agent can call, then measure what one kernel call costs. That cost decides which small jobs are worth moving to the GPU at all.

**What we can say after:** "Our own CUDA code runs inside the agent on the same GPU memory as PyTorch, with no extra copies. One kernel call from Python costs about X µs, so jobs smaller than that stay on the CPU."

**To-do**

- **2.1 Install the CUDA toolkit inside WSL2.** Use NVIDIA's WSL-Ubuntu toolkit package and never a Linux driver; the Windows driver already serves WSL2. The 5090 (compute capability 12.0) needs CUDA 12.8 or newer, so match the toolkit to `torch.version.cuda` of the installed PyTorch.
  - Pros: nvcc (the Lecture 3 toolchain) and PyTorch then agree on the CUDA version, which avoids most build errors.
  - Cons: the `cuda` and `cuda-drivers` packages try to install a Linux driver; install `cuda-toolkit-12-x` only.
  - Check: `nvcc --version`, and `torch.cuda.get_device_capability()` prints `(12, 0)`.

- **2.2 Choose how the agent loads our CUDA code.**

| Option | Pros | Cons |
|---|---|---|
| A. `torch.utils.cpp_extension.load_inline()`, with the kernel text read from a real `kernels.cu` file and `functions=[...]` naming the wrappers | Least boilerplate: PyTorch writes the Python bindings and builds with Ninja on first import; kernels stay in a normal `.cu` file | First import takes a while to compile; build errors show up at run time |
| B. `cpp_extension.load()` with our own `.cpp` binding file | Same build, full control of the bindings | We write the binding code by hand |
| C. `setup.py` with `CUDAExtension`, registered with `TORCH_LIBRARY` | PyTorch's recommended path; works with `torch.compile` and autograd | Most boilerplate; a build step after every edit |
| D. CuPy `RawKernel`, sharing memory with PyTorch through DLPack | No C++ wrapper or build system at all | Extra library; we must keep CuPy and PyTorch on the same stream ourselves; less of the C++/CUDA the professor asked about |

**Start with A.** It is the least code that is still real CUDA C++ compiled by nvcc. Move to C only if a kernel must run inside `torch.compile` or a CUDA Graph (Section 7); the agent compiles its CNN with `torch.compile(..., backend='cudagraphs')`, but our kernels run outside the model.

- **2.3 Set the wrapper rules once.** Every C++ wrapper makes its inputs contiguous, checks device and dtype, launches on PyTorch's current stream (`at::cuda::getCurrentCUDAStream()`) and checks for a launch error right after. Build for the 5090 with `TORCH_CUDA_ARCH_LIST="12.0"`; on other machines leave it unset and PyTorch builds for the GPU it sees.
  - Pros: our kernels stay in order with PyTorch's own work, and with Section 7's streams, for free.
  - Cons: a kernel launched on stream 0 instead would silently ignore that ordering, so this rule needs a code-review check.

- **2.4 Make the first kernel the naive screen expansion.** One thread per output value: read a pixel's color number and write 1.0 or 0.0.
  - Pros: short, easy to check against `torch.nn.functional.one_hot`, and Section 3 then makes it fast.
  - Cons: this version writes 16 values per pixel with no attention to memory patterns, which is fine for a first kernel.

- **2.5 Add tests and a memory checker.** A `pytest` file compares each kernel with a PyTorch reference on random screens and on Section 1.5's saved inputs. `compute-sanitizer`, which works in WSL2, catches out-of-bounds reads and writes.
  - Pros: catches indexing bugs before they quietly corrupt training data.
  - Cons: sanitizer runs are very slow, so use small inputs.

- **2.6 Measure one kernel call's cost.** Launch an empty kernel 10,000 times from Python and divide, timing with both CUDA events and a CPU timer. NVIDIA's CUDA Graphs guide lists CPU-side costs of several to tens of microseconds per launch, depending on the software layers.
  - Pros: a measured floor that explains Section 6: a 4 KB comparison takes microseconds on the CPU, so the GPU only wins when the data is already there and the work rides along in another kernel.
  - Cons: it varies with CPU load, so repeat it.

- **2.7 Put every kernel behind a switch with a fallback.** For example, `EVAL_GPU_EXPAND=1` turns the kernel on, and if the extension fails to build the agent falls back to the original Python path.
  - Pros: one change at a time in every measurement; teammates without a working build can still run the agent.
  - Cons: two code paths to keep in step until the end.

Sources: [CUDA on WSL user guide](https://docs.nvidia.com/cuda/archive/13.4.2/wsl-user-guide/index.html) · [PyTorch forums: Blackwell needs CUDA 12.8+](https://discuss.pytorch.org/t/is-there-a-pytorch-build-that-supports-nvidia-rtx-5090-compute-capability-12-0-sm-120/223536) · [PyTorch cpp_extension reference](https://docs.pytorch.org/docs/2.2/cpp_extension.html) · [PyTorch tutorial: custom C++ and CUDA operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html) · [PyTorch forums: custom kernels on the current stream](https://discuss.pytorch.org/t/cuda-stream-for-pytorch-c-cuda-custom-extension/99663) · [CuPy interoperability](https://docs.cupy.dev/en/stable/user_guide/interoperability.html) · [NVIDIA CUDA Graphs introduction](https://docs.nvidia.com/dl-cuda-graph/cuda-graph-basics/introduction.html)

## 3. Keep screens on the GPU

Each screen crosses to the GPU once, as its raw 4 KB, and stays there; our kernel expands screens into the CNN's 16 color layers only when they are used. This removes most of the 20 MB that crosses PCIe every 5 moves.

**What we can say after:** "Screens used to cross as 256 KB in and 256 KB back every move, plus a 16.8 MB batch every 5 moves. Now each crosses once as 4 KB, and our kernel expands a training batch in X µs, Y% of the GPU's peak memory bandwidth." Course tie-in: the memory wall and coalescing (Lecture 2). The same idea drives [CuLE](https://arxiv.org/abs/1907.08467v1), which found CPU-to-GPU frame transfer was the bottleneck for RL, and [Isaac Gym](https://arxiv.org/abs/2108.10470v2), which reports 100–1,000× faster training by keeping data on the GPU.

**To-do**

- **3.1 Store the replay buffer's screens on the GPU.**

| Option | Pros | Cons |
|---|---|---|
| A. One preallocated GPU array, `uint8[200000, 64, 64]` (about 820 MB of the 32 GB), plus small arrays for each entry's move and label | Stored screens never cross PCIe again; sampling and gathering stay on the GPU (Section 4) | We rebuild the deque's oldest-out order by hand with a ring index |
| B. Keep 4 KB screens in CPU memory and copy the 64 sampled ones (256 KB) each training step | Smallest change; the capstone `glassbox` branch already does this | Still a copy and CPU-side stacking every 5 moves |
| C. Unified memory (`cudaMallocManaged`) | The professor's suggestion; the driver moves pages for us | NVIDIA lists only partial managed-memory support on WSL2 and no concurrent CPU/GPU access |

**Start with A.** Keep B as the comparison arm, and C for the stretch study.

- **3.2 Hash the 4 KB screen instead of the 16-layer copy.** Today the agent copies each 256 KB expanded screen back to the CPU (`prev_frame = current_frame.cpu()...`) just to hash it.
  - Pros: removes a 256 KB copy every move. Duplicate checks stay the same, because the 16 layers are another spelling of the same screen; only a 64-bit hash collision (about one chance in a billion per run) could differ.
  - Cons: stored hash values change, so compare runs by duplicate counts, not by hash values.

- **3.3 Upload each new screen once.** Copy the game's 4 KB screen into one pinned staging tensor, then do one non-blocking copy into its GPU slot.
  - Pros: one 4 KB copy replaces 256 KB in and 256 KB out per move.
  - Cons: pinned memory is limited on WSL2, so pin one small staging buffer at start-up, never per move.

- **3.4 Make the expansion kernel fast.** It writes 64 bytes for every byte it reads, so it is memory-bound: the goal is to approach the 5090's 1,792 GB/s, and the roofline model says no amount of extra math speed helps.

| Option | Pros | Cons |
|---|---|---|
| A. One thread per output value (the Section 2 kernel) | Simplest; writes are already coalesced | Each pixel is read 16 times (from cache); many tiny threads |
| B. One thread per 4 pixels: read 4 bytes at once, write a `float4` into each of the 16 layers | 4× fewer store instructions, which NVIDIA recommends whenever possible | Needs 16-byte alignment, which 64-pixel rows give us |
| C. B, writing channels-last or 16-bit output to match Section 8 | Saves a later reformat pass | Only worth it if Section 8 adopts those settings |
| D. Skip the 16 layers: fold the expansion into the first convolution, which then looks up weights by color | Never writes the 16.8 MB batch at all | Needs our own backward pass for that layer; easily a week of work |

**Start with B.** The floor is about 9.4 µs per training batch (16.8 MB at 1,792 GB/s). Revisit C after Section 8; D is a stretch idea.

- **3.5 Give the kernel an index list from day one:** `expand(screens, idx) -> batch`. Per move, `idx` holds the current screen's slot; per training step, the 64 sampled slots.
  - Pros: the same kernel does Section 4's gather for free.
  - Cons: one extra index read per thread, which costs almost nothing.

- **3.6 Measure three arms.** Original (CPU expansion plus the 16.8 MB copy), PyTorch on the GPU (4 KB screens plus `scatter_`, as in the capstone branch) and our kernel. Report one-hot and transfer latency, plus our kernel's memory throughput and achieved occupancy from Nsight Compute, two of Lecture 3's metrics.
  - Pros: shows what our own kernel adds beyond PyTorch's built-in operations.
  - Cons: one more arm to run; reuse 1.6's harness.

- **3.7 Check correctness.** Expanded batches must match Section 1.5's saved tensors exactly, and the first 2,000 moves must match in deterministic mode.
  - Pros: proves the speedup changed nothing the agent sees.
  - Cons: none beyond run time.

Sources: [CUDA on WSL user guide](https://docs.nvidia.com/cuda/archive/13.4.2/wsl-user-guide/index.html) · [NVIDIA, vectorized memory access](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access) · [RTX 5090 specifications (Tom's Hardware)](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5090-review) · [Williams, Waterman and Patterson, the roofline model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) · [Dalton, Frosio and Garland, CuLE](https://arxiv.org/abs/1907.08467v1) · [Makoviychuk et al., Isaac Gym](https://arxiv.org/abs/2108.10470v2)

## 4. Pick 64 memories directly

Training picks its 64 memories without shuffling all 200,000 first, and gathers them on the GPU. The baseline's cost grows with the buffer; the new cost should stay flat.

**What we can say after:** "Picking a training batch used to shuffle every stored memory, Y ms at 200,000 entries. Now it takes X µs at any buffer size: a better algorithm, not more hardware" (Lecture 1).

Why it is slow today: the old `np.random.choice(n, 64, replace=False)` builds a full random permutation of all n entries and keeps the first 64. Then each of the 64 picks is read from a Python deque, which is fast only at its two ends and slows to O(n) in the middle.

**To-do**

- **4.1 Replace the full shuffle.**

| Option | Pros | Cons |
|---|---|---|
| A. `np.random.default_rng(seed).choice(n, 64, replace=False)` | One-line change; for a 200,000-entry buffer, NumPy's newer generator uses Floyd's algorithm, which only draws the 64 picks | New random numbers, so we compare by statistics, not by exact picks |
| B. Our own ten-line version of Floyd's algorithm | Same uniform pick; easy to explain in the report | We own its code and its test |
| C. Pick with replacement (`randint`) | Simplest and fastest | Changes the algorithm: a batch repeats an entry about 1% of the time at 200,000 entries, and about 87% at 1,000 entries, early in a level |
| D. Pick on the GPU: `torch.randperm(n, device='cuda')[:64]` | No CPU work and no copy; the indices already sit where the kernel needs them | Still shuffles all n entries, though in parallel; uses PyTorch's GPU random numbers |

**Start with A.** It is the smallest change that keeps the exact meaning: 64 different entries, each equally likely. Try D only if the CPU side still shows up in Section 1's timers.

- **4.2 Replace the deque with arrays.** With Section 3.1A the screens already sit in a GPU array, so keep each entry's move and label in GPU arrays beside them (`int64[200000]` and `float32[200000]`).
  - Pros: every lookup is O(1), and the two small per-training copies (moves and labels) disappear.
  - Cons: eviction and the duplicate-check set must follow the ring index exactly, so test them with a buffer of 10 entries.

- **4.3 Gather on the GPU.** Send the 64 indices once (512 bytes, non-blocking). Section 3's kernel expands those 64 screens straight into the training batch, and `index_select` pulls their moves and labels.
  - Pros: no CPU stacking, no type conversion on the CPU and no batch copy at all.
  - Cons: none worth noting; this step mostly deletes code.

- **4.4 Measure at three buffer sizes:** 10,000, 100,000 and 200,000 entries, for both versions.
  - Pros: a growing line next to a flat one is the clearest result in the project.
  - Cons: filling 200,000 real entries takes at least half an hour of play, and games with few distinct screens never get there, so use a synthetic pre-filled buffer for this timing only.

- **4.5 Check the picks are still fair.** Over 1,000,000 draws, every entry should come up equally often (a chi-square test), and no batch may repeat an entry.
  - Pros: proves the meaning didn't change even though the random numbers did.
  - Cons: it can't use Section 1.5's deterministic check, because the picks now come from different random numbers.

Sources: [Why ](https://kaweah.freedombox.rocks/kiwix/stackoverflow.com_en_all_2023-11/questions/40914862/why-is-random-sample-faster-than-numpy-s-random-choice)[np.random.choice](https://kaweah.freedombox.rocks/kiwix/stackoverflow.com_en_all_2023-11/questions/40914862/why-is-random-sample-faster-than-numpy-s-random-choice)[ without replacement is slow](https://kaweah.freedombox.rocks/kiwix/stackoverflow.com_en_all_2023-11/questions/40914862/why-is-random-sample-faster-than-numpy-s-random-choice) · [NumPy ](https://numpy.org/doc/2.2/reference/random/generated/numpy.random.Generator.choice.html)[Generator.choice](https://numpy.org/doc/2.2/reference/random/generated/numpy.random.Generator.choice.html) · [Python deque indexing cost](https://note.nkmk.me/en/python-collections-deque/) · [Bentley and Floyd, "A sample of brilliance" (summary)](https://blog.acolyer.org/2018/01/30/a-sample-of-brilliance/)

## 5. The GPU picks the move

Our kernel turns the model's 4,101 scores into one chosen move on the GPU, so 8 bytes come back to the CPU instead of two 16 KB score lists every move.

**What we can say after:** "Each move used to ship all 4,101 scores to the CPU, twice, and pick there with NumPy. Our kernel picks in one GPU pass and returns 8 bytes: X µs per pick instead of Y." Course tie-in: tree reduction with barriers and warp shuffles (Lecture 2). LLM servers solve the same problem, one token out of 100,000+ scores, and libraries such as [FlashInfer](https://docs.flashinfer.ai/api/sampling.html) ship fused GPU sampling kernels for it.

How the agent picks today: it takes the sigmoid of each score, divides the 4,096 click scores by 4,096, masks unavailable moves, normalizes all 4,101 together, copies them to the CPU and calls `np.random.choice`. A second 16 KB copy brings unscaled scores back just for the reasoning text and logging.

**To-do**

- **5.1 Bring back only what is used.** The full score list is needed only for logging (every 100th move) and pictures, so fetch it only then; otherwise return the chosen move and its score.
  - Pros: removes one 16 KB copy per move before writing any kernel.
  - Cons: the logging code must skip moves whose scores weren't fetched.

- **5.2 Choose the sampling method.**

| Option | Pros | Cons |
|---|---|---|
| A. Gumbel-max: add random "Gumbel noise" to each log-score and take the largest | One pass, one max-reduction; exactly the same distribution with no normalizing sum; log space can't hit the all-zero-probability crash the capstone later added a guard for | 4,101 random numbers per move (cheap on a GPU); needs a short paragraph to explain in the report |
| B. Inverse CDF: prefix sum over the scores, one random number, find where it lands | Mirrors what `np.random.choice` does; easy to explain | Two parallel steps (scan, then search) and more code |
| C. `torch.multinomial` on the GPU, then `.item()` | No CUDA code at all | Not our kernel; still several tiny PyTorch launches for masking and normalizing |
| D. FlashInfer's fused sampling kernel | Production-quality code | Built for softmax and top-p over LLM tokens, not our sigmoid scores; another dependency |

**Start with A.** It is a single tree reduction, the kernel shape Lecture 2 teaches. Keep C as the quick reference when checking results.

- **5.3 Use counter-based random numbers (Philox, via cuRAND).** Each thread makes its random numbers from the seed and the move number, with no state kept between moves; Philox passes the BigCrush statistical tests (Salmon et al., SC11).
  - Pros: reproducible for a given seed; nothing to store or copy between moves.
  - Cons: different numbers than NumPy's, so moves no longer match the baseline one-for-one (expected, and 5.6 tests the distribution instead).

- **5.4 Pass move availability as a small bit mask.** Today a Python loop writes into a GPU tensor once per available move; a 6-bit kernel argument replaces it.
  - Pros: removes several tiny GPU writes per move.
  - Cons: none.

- **5.5 Write the reduction.** One block of 1,024 threads takes about 4 scores each, then a warp-shuffle tree reduction (`__shfl_down_sync`) and one barrier combine the 32 warps, following NVIDIA's reduction pattern.
  - Pros: the classic course kernel, small and fast.
  - Cons: the max must carry its index and handle masked entries (minus infinity); test both, and cross-check with CUB's block reduction if results look off.

- **5.6 Check the picks.** On Section 1.5's saved score lists, 1,000,000 kernel picks must match the exact probabilities by a chi-square test, including the edge cases: clicks unavailable, only clicks available and extreme scores.
  - Pros: proves the kernel samples the same distribution.
  - Cons: a single click can have a chance near 1 in 100,000, so test groups (each of the 5 moves, "any click", the busiest click cells) rather than all 4,101 cells.

- **5.7 Keep one 8-byte copy back per move,** into pinned memory. It stays because the game needs the move before anything else can happen: limitation 4's true dependency.
  - Pros: the minimum possible traffic per move.
  - Cons: still one wait per move; Section 7 hides other work behind it.

- **5.8 Measure** move-pick time per move (a new metric row), copies per move (now one 4 KB copy in, one 8-byte copy out) and moves per second.
  - Pros: completes the before/after story for limitation 1 ("too many trips").
  - Cons: none beyond run time.

Sources: [Huijben et al., review of the Gumbel-max trick](https://arxiv.org/pdf/2110.01515) · [NVIDIA, faster parallel reductions with warp shuffle](https://developer.nvidia.com/blog/parallelforall/faster-parallel-reductions-kepler) · [Salmon et al., Parallel random numbers: as easy as 1, 2, 3](https://hgpu.org/?p=6092) · [FlashInfer sampling kernels](https://docs.flashinfer.ai/api/sampling.html)

## 6. Frame comparison and hashing

We test Prof. Wang's idea of moving the per-move screen comparison and hashing to the GPU. For one 4 KB screen we expect the CPU to stay faster, unless the work rides inside a kernel that already reads that screen; measuring this is a result in itself.

**What we can say after:** "Comparing and hashing a 4 KB screen takes about X µs on the CPU. A separate GPU kernel costs more than that in launch and copy-back alone (Section 2.6), so we fused the comparison into our expansion kernel and kept hashing on the CPU, hidden behind GPU work." Course tie-in: Amdahl's law and launch overhead; the GPU helps only when there is enough parallel work to pay for the trip.

Today the comparison is `np.array_equal` on two 4 KB screens, already the cheap version. Hashing runs xxHash64 over the 64 KB 16-layer copy plus the move number, 16 times more bytes than needed (Section 3.2 fixes this).

**To-do**

- **6.1 Measure the CPU versions first:** comparison and hash in µs per move, with both the 64 KB and the 4 KB input.
  - Pros: sets the bar any GPU version must beat.
  - Cons: microsecond timings are noisy, so use `torch.utils.benchmark` medians.

- **6.2 Switch the CPU hash to XXH3.** xxHash's own benchmark puts XXH3 at 31.5 GB/s against 19.4 GB/s for XXH64, and it was designed to be fast on small inputs.
  - Pros: a one-line change.
  - Cons: stored hash values change, as in 3.2, so compare runs by duplicate counts.

- **6.3 Choose where the comparison runs.**

| Option | Pros | Cons |
|---|---|---|
| A. Keep `np.array_equal` on the CPU | Already cheap; no new code | Stays on the CPU's path every move |
| B. Fuse it into the expansion kernel: each thread compares its pixels with the previous screen (already in the GPU buffer), a warp vote (`__any_sync`) combines them, and the kernel writes the label straight into the buffer's label array | Nearly free, because the kernel reads those pixels anyway; the label never has to come back to the CPU | More kernel code; the transition logger, when switched on, needs the label copied back |
| C. A separate GPU reduction kernel, result copied back | Simple; exactly the professor's suggestion | A launch, a copy and a wait almost surely cost more than the CPU's few µs |

**Start with A, then build B.** B is the version that can win; measure C once to show why a lone kernel loses.

- **6.4 Choose where hashing runs.**

| Option | Pros | Cons |
|---|---|---|
| A. CPU xxHash on the 4 KB screen (after 3.2 and 6.2) | Well under a microsecond of hashing; the duplicate set lives on the CPU anyway | Python call overhead dominates |
| B. GPU hash: threads hash chunks, then a tree combines them in order, and 8 bytes come back | Course tie-in (tree reduction) | Needs its own order-aware combine, plus a launch and a wait per move for a sub-microsecond job |
| C. GPU hash table with atomics (the professor's other idea) | Shows atomics and lock-free inserts | Nothing to parallelize: one game adds at most one entry per move |

**Start with A.** Measure B once for the comparison table; skip C unless we run several games at once (stretch section).

- **6.5 Hide what remains.** Start the model's guess on the GPU first, then compare and hash on the CPU while it runs (Section 7).
  - Pros: the remaining microseconds leave the critical path.
  - Cons: depends on Section 7's ordering work.

- **6.6 Check.** The fused label must equal `np.array_equal`'s answer on Section 1.5's saved screen pairs, and a 20,000-move run must store the same number of unique memories as the baseline.
  - Pros: proves the labels the CNN trains on are unchanged.
  - Cons: none beyond run time.

Sources: [xxHash benchmark (README)](https://chromium.googlesource.com/external/github.com/Cyan4973/xxHash/+/a8d6ff0e139491de5bab6a08a117266d446f083a/README.md) · [Warp vote functions](https://kindatechnical.com/parallel-processing/thread-synchronization-and-warp-level-primitives.html) · [NVIDIA CUDA Graphs introduction (launch overhead)](https://docs.nvidia.com/dl-cuda-graph/cuda-graph-basics/introduction.html)

## 7. Work in parallel

We reorder each move so the CPU's bookkeeping runs while the GPU computes, and remove every hidden wait. One wait per move must stay, because the game needs the chosen move before anything else can happen.

**What we can say after:** "Each move still waits once for its chosen move, a true dependency, but everything else now overlaps: the GPU timeline's gaps close, and moves per second rose from X to Y." Course tie-in: pipelining, like laundry (Lecture 1), capped by a true read-after-write dependency (Lecture 2).

**To-do**

- **7.1 Find every hidden wait.** Turn on `torch.cuda.set_sync_debug_mode("warn")`, which flags calls that make the CPU wait for the GPU, and look for gaps in Section 1.4's Nsight timeline.
  - Pros: finds the `.cpu()`, `.item()` and pageable copies that stall the loop.
  - Cons: PyTorch marks the mode experimental and says it misses some waits, so confirm on the timeline.

- **7.2 Reorder each move.** First upload the screen and launch expand, guess and pick, all without waiting. While the GPU works, the CPU hashes, checks duplicates, updates the buffer's bookkeeping and logs. Only then does it wait for the 8-byte move.
  - Pros: hides the CPU's per-move work with no change to results or to the order of GPU work.
  - Cons: any line that reads a GPU result early brings the wait back, so keep 7.1's warning on while testing.

- **7.3 Make copies truly asynchronous.** Copy through pinned staging buffers with `non_blocking=True`; NVIDIA's guidance is that overlap needs pinned host memory and work off the default stream, which waits for everything else.
  - Pros: copies stop blocking the CPU.
  - Cons: pinned memory is limited on WSL2, so allocate the small buffers once.

- **7.4 Let training finish in the background.** Today training runs inside the agent's move function before the move is returned. Launching it with no wait lets the game compute the next screen while the GPU trains; the next guess queues behind training on the same stream, so it still uses the new weights.
  - Pros: hides the game step and the CPU's work behind the 20+ ms training step, with identical results.
  - Cons: a stray wait inside training, such as the logging `.item()` every 100 moves, brings the stall back; read logged values a move later.

- **7.5 Decide whether to go further.**

| Option | Pros | Cons |
|---|---|---|
| A. One CUDA Graph for each move's GPU work (expand, guess, pick), replayed every move | One launch instead of a dozen; the CNN is already graphed by `torch.compile(..., backend='cudagraphs')`, so this extends it to our kernels | Our kernels must be registered as PyTorch operators (Section 2, option C) or captured by hand; fixed buffers and shapes only; no `.item()` inside |
| B. Stale-weight training on a second, low-priority stream: guesses use the last finished weights while training runs | Takes training, the biggest cost, off the critical path: the largest possible gain | Changes the algorithm: moves use weights up to 5 moves old, the "policy lag" IMPALA corrects for; must pass Section 9's learning check and be reported as a separate variant |

**Start with 7.1–7.4,** which change nothing the agent computes. Add A only if Section 2.6's cost per launch times the kernels per move is a large share of a move. Try B last, clearly labeled as an algorithm change.

- **7.6 Measure** moves per second and the GPU's idle time per move (from Nsight Systems), and save before/after timeline pictures for the report.
  - Pros: the timeline pictures explain this section better than any number.
  - Cons: none beyond profiling time.

Sources: [NVIDIA, overlapping transfers and kernels](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/) · [NVIDIA, optimizing data transfers](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/) · [PyTorch ](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.set_sync_debug_mode.html)[set_sync_debug_mode](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.set_sync_debug_mode.html) · [PyTorch CUDA semantics (streams, non-blocking copies)](https://docs.pytorch.org/docs/2.12/notes/cuda.html) · [NVIDIA, PyTorch CUDA Graph best practices](https://docs.nvidia.com/dl-cuda-graph/torch-cuda-graph/best-practices.html) · [Espeholt et al., IMPALA](https://ar5iv.labs.arxiv.org/html/1802.01561) · [CUDA on WSL user guide](https://docs.nvidia.com/cuda/archive/13.4.2/wsl-user-guide/index.html)

## 8. Tune the training math

Training is the biggest cost left, so we switch on PyTorch and cuDNN settings that do the same math faster, then test 16-bit math separately. None of this needs our own CUDA code.

**What we can say after:** "A training step (64 screens forward and back, about 1.2 trillion operations) took X ms. Autotuning, fused Adam and channels-last bring it to Y ms with the same math, and 16-bit BF16 to Z ms, which still passed the learning check." Course tie-in: data layout (Lecture 2), profiling for the best configuration (Lecture 3) and the roofline: this part is compute-bound, so math speed matters here.

The floor at the 5090's 104.8 TFLOPS of FP32 math is about 11.6 ms per training step; at its 209.5 TFLOPS of 16-bit tensor math, about 5.8 ms.

**To-do**

- **8.1 Record what is already on.** PyTorch lets cuDNN convolutions use TF32 by default, while matrix multiplies (the 65,536→512 linear layer) stay in full FP32. The agent also already wraps the CNN in `torch.compile(..., backend='cudagraphs')`.
  - Pros: we don't claim credit for defaults, and we know which layers are left to speed up.
  - Cons: none.

- **8.2 Turn on cuDNN autotuning:** `torch.backends.cudnn.benchmark = True`. Our shapes never change (1 screen per guess, 64 per training step), which is when PyTorch's tuning guide says it helps.
  - Pros: one line.
  - Cons: its algorithm picks can vary between runs, so switch it off for Section 1.5's deterministic checks.

- **8.3 Use fused Adam:** `optim.Adam(..., fused=True)`. The CNN has about 34 million weights, 98% of them in that one linear layer, and PyTorch's docs call the fused version theoretically fastest.
  - Pros: one line; fewer, larger kernels per update.
  - Cons: rounding may differ in the last bits from today's default ("foreach") version.

- **8.4 Try channels-last memory layout:** convert the model once and feed channels-last input, which Section 3's kernel can write directly. PyTorch's tutorial reports 8–35% gains on Volta GPUs and over 22% with 16-bit training.
  - Pros: layout only, same math.
  - Cons: gains come mostly with 16-bit math; the action head's `.view()` flatten fails on channels-last tensors, so change it to `.reshape()` (same values).

- **8.5 Test 16-bit (BF16) math:** wrap the forward pass and loss in `torch.autocast("cuda", dtype=torch.bfloat16)`. Convolutions and linear layers then run in 16-bit, while autocast keeps the loss (`binary_cross_entropy_with_logits`) in FP32 and the weights stay FP32, as in mixed-precision training.
  - Pros: the largest single gain: twice the math rate and half the bytes. BF16 has FP32's number range, so it usually needs no gradient scaler.
  - Cons: changes the arithmetic, so it must pass Section 9's learning check and is reported as its own row, not as "same algorithm".

- **8.6 Decide on a heavier compiler mode.**

| Option | Pros | Cons |
|---|---|---|
| A. Keep `backend='cudagraphs'` | Already there; fast to compile | Launch savings only, no fused math |
| B. `torch.compile(mode="max-autotune")` (Inductor) | Fuses small steps (bias + ReLU and the like) and tries kernel variants | Compiling takes minutes, and the agent rebuilds and recompiles the CNN at every level-up |
| C. Write our own fused kernel (for example the loss and its bonus terms) | More of our own CUDA | Small payoff: the loss is a tiny share of a step |

**Start with A.** Do 8.2–8.4 first, one at a time, each timed with Section 1.3's training-step timer; then 8.5. Try B only if time remains, and measure its compile time per level as part of the cost.

Sources: [PyTorch performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) · [PyTorch CUDA semantics: TF32 defaults](https://docs.pytorch.org/docs/2.12/notes/cuda.html) · [PyTorch Adam (](https://docs.pytorch.org/docs/2.6/generated/torch.optim.Adam.html)[fused](https://docs.pytorch.org/docs/2.6/generated/torch.optim.Adam.html)[)](https://docs.pytorch.org/docs/2.6/generated/torch.optim.Adam.html) · [PyTorch channels-last tutorial](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html) · [PyTorch autocast op lists](https://docs.pytorch.org/docs/2.9/amp.html) · [Raschka, BF16 without a gradient scaler](https://sebastianraschka.com/faq/docs/mixed-precision-bfloat16.html) · [Micikevicius et al., Mixed Precision Training](https://arxiv.org/abs/1710.03740) · [Puget Systems, RTX 5090 16-bit rate](https://pugetsystems.com/labs/articles/nvidia-geforce-rtx-5090-amp-5080-ai-review) · [Tom's Hardware, RTX 5090 FP32 rate](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5090-review)

## 9. Prove it still learns, then run the final benchmark

We run the baseline and the optimized agent through the same frozen test and show the faster agent completes as many levels, then fill the final table. A speedup that changes what the agent learns doesn't count.

**What we can say after:** "Across 6 games and 3 seeds, the optimized agent completed levels within the baseline's run-to-run spread, while running Z× faster: the capstone's standard test fell from A hours to B."

**To-do**

- **9.1 Build the speedup ladder.** Measure end-to-end moves per second for each step added in order: baseline, +3, +4, +5, +6, +7, +8 (same math), then +BF16 and +stale weights as labeled variants. Use Section 1.6's harness, 5 repeats each.
  - Pros: shows what each section contributed, with absolute numbers, as Hoefler and Belli ask.
  - Cons: about 2 hours of runs; schedule it overnight.

- **9.2 Repeat the speed test on a click game** (`ft09`) as well as `ls20`.
  - Pros: shows the speedup isn't specific to one game.
  - Cons: one more set of runs.

- **9.3 Choose the learning check.**

| Option | Pros | Cons |
|---|---|---|
| A. The capstone's frozen `standard` suite: 6 games × 3 seeds × 100,000 moves (1.8 million moves, about 3.8 hours at 130 moves per second) | The same games and seeds the capstone reports; enough runs to catch a real problem | Three seeds is few against a 9.6× seed spread: it can show "no sign of harm", not "identical" |
| B. The `quick` suite: 3 games × 2 seeds × 20,000 moves (about 15 minutes) | Fast enough to run after every section | The repo itself says not to report it: most games don't reach a second level within 20,000 moves |
| C. More seeds on fewer games, such as 2 games × 10 seeds | Tighter intervals on those games | Less coverage |

**Start with B after every section, then A once** for the baseline and the final same-math version, plus A for any variant we report (BF16, stale weights). That is about 8 hours of runs: one night. The suites live in `benchmark.py` on the `glassbox` branch; copy their game, seed and move lists into the `cmpe214` branch.

- **9.4 Compare honestly.** Report levels completed per seed, not just a median, plus moves to first level-up. Add stratified bootstrap confidence intervals, as Agarwal et al. recommend (the `rliable` library), and phrase the claim as "no worse than baseline".
  - Pros: runs aren't bit-for-bit repeatable, and RL results are known to vary by seed (Henderson et al.), so this is the defensible claim.
  - Cons: wide intervals; say so plainly rather than over-claim.

- **9.5 Fill the final table:** baseline, optimized and speedup for all 7 rows, plus moves per second, move-pick time and the standard suite's wall time.
  - Pros: closes the loop on the proposal's Table 1.
  - Cons: none.

- **9.6 Freeze the final code.** Tag `final-v1`, record versions and write a README with the exact commands that reproduce every number.
  - Pros: anyone, including Prof. Wang, can rerun it.
  - Cons: an hour of writing.

Sources: [Agarwal et al., RL at the edge of the statistical precipice (NeurIPS 2021)](https://research.google/blog/rliable-towards-reliable-evaluation-reporting-in-reinforcement-learning/) · [Henderson et al., Deep RL that matters](https://arxiv.org/abs/1709.06560v3) · [Hoefler and Belli, SC15](https://www.unixer.de/publications/index.php?pub=222) · [Capstone ](https://github.com/sauerpatchkid/ARC3-solution/blob/glassbox/benchmark.py)[benchmark.py](https://github.com/sauerpatchkid/ARC3-solution/blob/glassbox/benchmark.py)[ suites](https://github.com/sauerpatchkid/ARC3-solution/blob/glassbox/benchmark.py)

## 10. Report and presentation

Each section becomes one slide and one report subsection, built from the evidence it already produced, so the write-up is assembly rather than new work.

**The one-sentence story:** "We cut the data crossing PCIe from about 20 MB to about 20 KB every 5 moves and made the agent Z× faster with the same learning; what remains is training math, which is compute-bound."

**To-do**

- **10.1 Map each section to a slide, a figure and a number.**

| Section | Slide message | Figure | Headline number |
|---|---|---|---|
| 1 | Where the time goes | Per-stage bar chart plus the Nsight timeline | Training's share of a cycle |
| 3 | Screens stay on the GPU | Data per 5-move cycle, before and after (log scale) | MB to KB; kernel GB/s against peak |
| 4 | A better algorithm beats a faster chip | Sampling time against buffer size, growing vs flat | ms to µs |
| 5 | The GPU picks the move | Copies per move, before and after | 4 copies to 2 (one in, one out) |
| 6 | Not everything belongs on the GPU | CPU vs GPU time for compare and hash, with the launch-cost line | µs per move |
| 7 | Overlap the rest | Before and after timelines | GPU idle time per move |
| 8 | Faster math | Training-step time per setting | ms per step |
| 9 | Same learning, faster agent | Speedup ladder plus levels per seed | Moves per second; levels |

- **10.2 Fill Table 1** with final numbers and the two new rows (moves per second, move-pick time).
  - Pros: answers the proposal directly.
  - Cons: none.

- **10.3 Draft the report** in this order: motivation (reuse the proposal), background and related work (CuLE, Isaac Gym, IMPALA, GPU sampling kernels, the roofline model), one method subsection per section, evaluation (Section 9), what didn't help and why, limitations (one GPU, WSL2), future work (the stretch list) and individual contributions.
  - Pros: "what didn't help" (likely GPU hashing) shows judgment, not just speedups.
  - Cons: a long report; split subsections by who built them.

- **10.4 Keep a contribution log from day one.** Prof. Wang checks each member's contribution twice: an individual contribution section in the final report and a presentation evaluation in class. Note who built and who measured each section, and keep commits under each author's name.
  - Pros: the contribution section writes itself.
  - Cons: takes discipline mid-project.

- **10.5 Build and rehearse the slides.** The proposal was 12 minutes with every member speaking; assume the same unless told otherwise, with each person presenting the sections they built. Reuse the professor-Q&A prep format from the proposal.
  - Pros: each speaker knows their own results cold.
  - Cons: three voices need one consistent look; agree on a template first.

**Open questions for Prof. Wang:** the exact due dates and presentation length (this plan assumes Dec 1–5), the report format and length, and whether simulator (GPGPU-Sim) results are expected or real-GPU measurements suffice.

## Stretch options if time allows

Try these only after Sections 1–9 have numbers; the cheapest, running several seeds at once, comes first.

| Idea | Why it's interesting | Cost and risk | When to try |
|---|---|---|---|
| Several seeds at once: 2–4 agent processes side by side, measuring total moves per second | Sweeps gain the most, and the agent doesn't change | MPS, which lets processes share the GPU at the same moment, appears unavailable on WSL2 (forum reports), so processes take turns; each run slows a little; about a day | First, if time remains |
| Unified memory study: the replay buffer in managed memory, with and without prefetch hints, against Section 3.1's options | Prof. Wang suggested it | WSL2 lacks full managed-memory support and concurrent CPU/GPU access, so a fair test needs native Linux; 3–4 days | If Sections 3–5 are done by about Nov 14 |
| Several games in one process, one batched guess for all of them | The real fix for limitation 4: the GPU gets many screens per pass | Each game trains its own CNN, so batching needs stacked weights (for example `torch.func`); 1–2 weeks | Future work |
| Fold the expansion into the first convolution (Section 3.4, option D) | Never writes the 16.8 MB batch | Needs our own backward pass for that layer; about a week | Future work |
| GPGPU-Sim row-buffer-locality study of the gather (random vs sorted indices) | Prof. Wang raised RBL; ties to Lecture 1's DRAM material | Simulator setup on an old toolchain; a 256 KB batch likely shows a tiny effect | Only if he wants simulator results |
| Full C++/CUDA port of the agent | The professor's original suggestion | About 3 weeks for a few percent, since leftover Python is small next to training math | Only if he asks for it |

Sources: [CUDA on WSL user guide](https://docs.nvidia.com/cuda/archive/13.4.2/wsl-user-guide/index.html) · [NVIDIA forums: MPS on WSL2](https://forums.developer.nvidia.com/t/cuda-wsl2-mps-cuda-oom-with-14-mpi-ranks-under-wsl2-mps-not-starting/346928)
