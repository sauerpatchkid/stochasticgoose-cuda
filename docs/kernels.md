# The two kernels

This page is for the two people who each own one of our CUDA kernels. It says
what each kernel must do, how you know it is right, and how to work on it from
Google Colab. You do not need to understand the agent or the game to start.

| Lane | Your file | Is it right yet? | What comes after the plain version |
|---|---|---|---|
| expand | `kernels/expand.cu` | `make test-expand` | B, the agent uses it (`opt/compact_screens.py`), then the tuned version |
| pick | `kernels/pick.cu` | `make test-pick` | A, the agent uses it (`opt/gpu_pick.py`), then the tuned version |

Where the kernels fit: on every move the agent turns the game's screen into
the CNN's input (**expand**), the CNN scores every possible move, and one move
is chosen at random with the better-scored moves chosen more often (**pick**).
Today the CPU builds the input and sends it to the GPU, and the scores are
copied back to the CPU, where NumPy picks. Our kernels do both jobs on the GPU,
so less data has to travel between the CPU and the GPU on every move.

## Done means the tests pass

Each kernel has a contract in [`kernels/goose.h`](../kernels/goose.h) and a
test file that checks it against data saved from the baseline agent
(`tests/reference/baseline_v0.npz`). The data is the same on every machine, so
the tests do not depend on which GPU runs them: you work on a Colab T4.

```bash
make test-pick        # or: make test-expand
```

The last line counts what passed, failed and was skipped, and the lines above
it say why each test was skipped. You are done with the plain version when
nothing fails and no line says `the plain version is not written yet`.
(`the tuned version is not written yet` stays until Part E.)

Each kernel has two versions that must give the same answers:

- **plain** (`GOOSE_PLAIN`, Part 1): the simple way. Correct comes before fast.
- **tuned** (`GOOSE_TUNED`, Part E): the same job made faster with techniques
  from class. The same tests check it.

## expand: game screens to the CNN's input

- **In:** `n` screens on the GPU, each 64 × 64 bytes. A byte is the pixel's
  colour number, 0 to 15.
- **Out:** `n × 16 × 64 × 64` floats on the GPU: 16 layers per screen, one per
  colour. Layer `c` holds `1.0` where the pixel has colour `c` and `0.0`
  everywhere else.
- **Exactly:** `layers[((s*16 + c)*64 + y)*64 + x]` is `1.0f` if
  `screens[(s*64 + y)*64 + x] == c`, else `0.0f`. Every value is written, the
  zeros too: the output memory starts out full of old data.
- **Plain version:** one GPU thread per output value. The thread works out
  which screen, colour and pixel its value stands for, reads one byte and
  writes one float.
- **Why it matters:** today the CPU builds the 16 layers and sends 256 KB per
  screen to the GPU. With `expand` only the 4 KB screen is sent.
- **Class ideas you will present:** a map kernel; smaller host-device
  transfers; in the tuned version, coalesced writes and how much work one
  thread should do.

What the tests check: the 64 screens and the 64-screen training batch whose
layers the baseline saved; all 1,000 saved screens; that every value is written
and nothing outside the output is touched; one screen; no screens; and a stray
colour number above 15, which must set no layer.

## pick: choose the agent's next move

- **In:** the CNN's 4,101 scores on the GPU (moves 0 to 4 are the buttons
  ACTION1 to ACTION5, moves 5 to 4100 are clicks: move `5 + y*64 + x` clicks
  pixel `(y, x)`); six bits saying which actions the game allows right now
  (bits 0 to 4 for the buttons, bit 5 for all clicks); and one random number
  `u` between 0 and 1.
- **Out:** the chosen move and the sigmoid of its score. Those 8 bytes are all
  that travels back to the CPU.
- **The rule,** with every step in double precision:
  1. `s(i) = 1 / (1 + exp(-scores[i]))`.
  2. A move's weight is `0` if it is not allowed, `s(i)` if it is a button and
     `s(i) / 4096` if it is a click.
  3. Add the weights up in order. The chosen move is the first one whose
     running sum is above `u × total`.
  4. If the total is 0, every allowed move has weight 0. Then number the
     allowed moves 0, 1, 2, ... and choose number `(long long)(u × count)`.
     The kernel marks this by writing `-(move + 1)`; the code that reads the
     answer back is already written and counts these calls.
- **Plain version:** one GPU thread that walks the 4,101 scores twice: once
  for the total, once to find the move.
- **Why it matters:** today this step runs about a dozen small PyTorch
  operations, copies two 16 KB score lists to the CPU and picks with NumPy:
  about 0.75 ms per move on a Colab T4, 1.4% of a move. One kernel call
  returns 8 bytes.
- **Class ideas you will present:** fewer host-device transfers; in the tuned
  version, the scan pattern with shared memory and barriers.

Why double precision: the baseline picks from 32-bit numbers, and a kernel
that adds 4,101 weights in 32-bit drifts away from it about 500 times per
million moves. In double precision the rule and the baseline differ about once
per million moves, which is what lets part A be checked move by move.

What the tests check: random numbers on all 68 saved score lists; a random
number in the middle of a move's share; a random number just before and just
after the border between two moves (this is the test a 32-bit kernel fails);
the smallest and the largest random number; that a move the game does not
allow is never chosen; and the fallback.

## Working on Colab

Colab is the workstation and GitHub is the storage. Each kernel has its own
notebook in [`notebooks/`](../notebooks/): `06_part1_pick.ipynb` for pick and
`07_part1_expand.ipynb` for expand. Open yours in Colab from GitHub
(*File → Open notebook → GitHub*, this repo, branch `main`). Its first cell
lists the one-time steps (a T4 runtime and a GitHub token). Then, in each
session:

1. **Runtime → Run all.** It clones the repo, installs the pinned environment
   and the CUDA compiler, builds the kernels for the T4, switches to your
   branch (`infra/part1-pick` or `infra/part1-expand`), checks your kernel as
   it is, and packs the session into one download.
2. **Edit your file** in Colab's file browser and save it with Ctrl+S.
3. **5. Build and check** runs `make kernels`, then `make test-pick` or
   `make test-expand`. Repeat 2 and 3.
4. **6. Save your work** with a short message. It commits under your name and
   pushes your branch to GitHub.
5. **The last cell** packs the session and downloads it.

Colab wipes the machine when the runtime disconnects, so save before you stop.
In the next session, Run all brings your work back from your branch.

The same steps as plain commands, for any Linux machine with an NVIDIA GPU:

```bash
make setup && make toolchain     # once per machine
make ready                       # builds the kernels for this GPU and checks the machine
git switch -c infra/part1-pick   # your branch (or infra/part1-expand)
make test-pick                   # after every edit
```

## Writing the plain version, step by step

Your file is a working stub: it compiles, and its function returns
`GOOSE_NOT_WRITTEN`, which is why your tests are skipped at first.

1. Read your kernel's contract in `kernels/goose.h`.
2. Write the kernel where your file says `TODO: write ..._plain_kernel here`.
   `kernels/check.cu` has three small kernels to look at.
3. Launch it where the function says `TODO: launch ...`, under
   `case GOOSE_PLAIN:`, and delete that case's `return GOOSE_NOT_WRITTEN;`
   line. Leave the rest of the function as it is.
4. `make test-pick` or `make test-expand`. A failing test names the first
   value or the random number that went wrong, and what the rule gives there.

## Ground rules

- **Edit only your own files:** your `.cu` file now, and later the part that
  uses your kernel. `kernels/goose.h`, `goose_cuda.py` and the tests are shared:
  talk to Matt before changing one.
- **Correct before fast.** The plain version comes first and stays in the
  file; the tuned version is added next to it.
- **Commit under your own name and GitHub email.** Prof. Wang checks each
  member's contribution, and the commits under your name are how the repo
  shows yours.
- **Every number comes from Colab.** When your tests pass, save, open a pull
  request with your notebook's `PLAIN VERSION PASSES` line (it holds the last
  line `make test-pick` or `make test-expand` printed), and Matt merges it.
  Timing a kernel with CUDA events, for E's tables, is a piece still to be
  built.
- Add a row to [`contributions.md`](contributions.md) in the same branch.

## When something goes wrong

| What you see | What to do |
|---|---|
| `NOT READY` | The lines under it say what to fix. |
| `No nvcc found` | `make toolchain` |
| `The library was built for another GPU` | `make kernels` |
| Tests skipped with ``needs `make kernels` and a GPU`` | No GPU on this runtime: Runtime → Change runtime type → T4 GPU |
| `CUDA error 700` (an illegal memory access) | A thread read or wrote outside its array. Check that each thread's number is inside the range before it touches memory, then run the test again. |
| A test passes one time and fails the next | The tests use the same data and the same random numbers on every run, and the library is rebuilt every time. So the kernel is using something it never set: a variable with no starting value, or (in the tuned version) two threads writing the same place. |
