// goose.h: the C functions in libgoose.so, the entry points of our CUDA kernels.
//
// Python calls these through ctypes (goose_cuda.py). Rules they all follow:
//
//  - Each returns a CUDA error code: 0 (cudaSuccess) means the call worked.
//    Two codes of our own are below zero (GOOSE_NOT_WRITTEN, GOOSE_BAD_ARGUMENT).
//    goose_error_string() turns any of them into text.
//  - A pointer described as "on the GPU" is a device address, for example a
//    PyTorch tensor's data_ptr(). The caller keeps that tensor alive.
//  - Kernels are launched on the default stream of the calling thread's CUDA
//    context. That is the context and stream PyTorch uses, so our kernels run
//    in order with PyTorch's own GPU work.
//  - A function that hands data back to the CPU waits for its kernel. The
//    others return as soon as the kernel is queued; call goose_wait() to wait.
//
// When a function is added, removed or changed, raise GOOSE_API_VERSION here
// and in goose_cuda.py, so a stale libgoose.so is caught when it is loaded.
// The signatures of goose_expand and goose_pick are fixed: the tests and the
// agent's parts A and B are written against them. Talk to Matt before changing one.
#ifndef GOOSE_H
#define GOOSE_H

#define GOOSE_API_VERSION 2

// Return codes of our own, next to CUDA's (0 = success, above 0 = a CUDA error).
#define GOOSE_NOT_WRITTEN (-1)   // the kernel is still its starter stub
#define GOOSE_BAD_ARGUMENT (-2)  // an argument is outside what the function accepts

// Every kernel has two versions, which must give the same answers.
#define GOOSE_PLAIN 0            // the simple version (Part 1)
#define GOOSE_TUNED 1            // the version made faster with class techniques (Part E)

// Sizes the kernels share with the agent.
#define GOOSE_SIDE 64            // a screen is 64 x 64 pixels
#define GOOSE_COLORS 16          // a pixel holds a colour number 0..15
#define GOOSE_BUTTONS 5          // moves 0..4 are the buttons ACTION1..ACTION5
#define GOOSE_MOVES 4101         // 5 buttons + 64 * 64 click positions

#ifdef __cplusplus
extern "C" {
#endif

// --- About the library --------------------------------------------------------
int goose_api_version(void);                 // GOOSE_API_VERSION this library was built with
const char *goose_build_info(void);          // e.g. "nvcc 12.8.93, sm_120"
int goose_runtime_version(int *version);     // CUDA runtime in use, e.g. 12080 for 12.8
const char *goose_error_string(int code);    // text for a return code

// --- Build check (check.cu) -----------------------------------------------------
int goose_wait(void);                        // wait for everything queued on the default stream
int goose_noop(void);                        // launch a kernel that does nothing
int goose_add_one(float *x, long long n);    // x[i] += 1 for n floats on the GPU
// A kernel stores `value` at gpu_value (8 bytes on the GPU); the 8 bytes are then
// copied back to host_value. This is the round trip of a kernel whose answer the
// CPU needs straight away.
int goose_roundtrip(long long *gpu_value, long long value, long long *host_value);

// --- expand (expand.cu): game screens to the CNN's input ------------------------
// The CNN does not take a screen as colour numbers. It takes 16 layers per
// screen, one per colour: a layer holds 1.0 where the pixel has that colour and
// 0.0 everywhere else.
//
//   screens  n screens on the GPU, n * 64 * 64 bytes. The byte at
//            screens[(s * 64 + y) * 64 + x] is the colour number (0..15) of
//            pixel (y, x) of screen s.
//   layers   room for n * 16 * 64 * 64 floats on the GPU. The kernel writes
//            every one of them:
//              layers[((s * 16 + c) * 64 + y) * 64 + x]
//                  = 1.0f if pixel (y, x) of screen s has colour c, else 0.0f
//            A byte above 15 belongs to no layer: all 16 values of that pixel
//            are 0.0f.
//   n        the number of screens, 0 or more
//   variant  GOOSE_PLAIN or GOOSE_TUNED. Both write exactly the same values.
//
// Returns as soon as the kernel is queued.
int goose_expand(const unsigned char *screens, float *layers, long long n, int variant);

// --- pick (pick.cu): choose the agent's next move ---------------------------------
// The CNN gives every move a score. A move is chosen at random, and a move with
// a higher score is chosen more often.
//
//   scores      the 4,101 scores on the GPU. Moves 0..4 are the buttons
//               ACTION1..ACTION5. Moves 5..4100 are the clicks (ACTION6): move
//               5 + y * 64 + x is a click on pixel (y, x).
//   allowed     which moves the game accepts right now. Bit i (the value 1 << i)
//               is set if ACTION(i+1) is allowed: bits 0..4 for the five buttons,
//               bit 5 for every click. At least one bit is set.
//   u           a random number, 0 <= u < 1. The agent draws it on the CPU.
//   variant     GOOSE_PLAIN or GOOSE_TUNED. Both choose the same move.
//   gpu_result  8 bytes on the GPU, where the kernel writes its answer
//   move, prob  on the CPU: the chosen move (0..4100) and the sigmoid of its score
//
// The rule, with every step in double precision:
//
//   s(i)      = 1 / (1 + exp(-scores[i]))
//   weight(i) = 0            if move i is not allowed
//             = s(i)         if it is a button
//             = s(i) / 4096  if it is a click
//   sum(i)    = weight(0) + weight(1) + ... + weight(i)
//   total     = sum(4100)
//
//   The chosen move is the first i with sum(i) > u * total.
//
//   Fallback, for the case that total is 0 (every allowed move has weight 0):
//   count the allowed moves and choose allowed move number (long long)(u * count),
//   numbering them 0, 1, 2, ... in index order. goose_pick_fallbacks() returns
//   how many calls ended this way.
//
//   prob is s(i) of the chosen move, as a float.
//
// Waits for the kernel, then copies its 8-byte answer back to the CPU.
int goose_pick(const float *scores, int allowed, double u, int variant,
               void *gpu_result, int *move, float *prob);
long long goose_pick_fallbacks(void);        // calls that took the fallback since loading

#ifdef __cplusplus
}
#endif

#endif  // GOOSE_H
