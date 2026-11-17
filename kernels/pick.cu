// pick.cu: the kernel that chooses the agent's next move.
//
// This file belongs to the pick lane: the kernels are written here.
//   What it must do     goose.h, under "pick"
//   How to work on it   docs/kernels.md
//   Is it right yet?    make test-pick
//
// Until the plain version is launched below, goose_pick returns
// GOOSE_NOT_WRITTEN and the tests in tests/test_pick.py are skipped.
#include <cuda_runtime.h>

#include "goose.h"

// What a pick kernel writes on the GPU: its 8-byte answer. goose_pick copies it
// back to the CPU with read_result() below.
struct PickResult {
    int move;     // the chosen move, 0..4100. After the fallback: -(move + 1).
    float prob;   // s(move), the sigmoid of the chosen move's score
};

// --- Part 1: the plain version ---------------------------------------------------
// TODO: write pick_plain_kernel here, as ONE GPU thread that follows the rule in
// goose.h step by step:
//   1. walk the 4,101 scores once and add up the weights (in double): the total;
//   2. walk them again, keeping the running sum, and stop at the first move
//      whose running sum is above u * total;
//   3. write that move and its s(move) into *result.
// If the total is 0, take the fallback instead and write -(move + 1) as the move.

// --- Part E: the tuned version ---------------------------------------------------
// TODO (later): write the tuned kernel here, with many threads and the scan
// pattern from class. It must choose the same move as the plain version.

// How many calls took the fallback. goose_pick_fallbacks() reports it.
static long long fallback_calls = 0;

// Written for you. Call it after a kernel has been launched: it waits for the
// kernel, copies its 8 bytes back to the CPU and unpacks them.
static int read_result(const PickResult *gpu_result, int *move, float *prob)
{
    cudaError_t err = cudaGetLastError();   // did the launch itself work?
    if (err != cudaSuccess) return (int)err;
    PickResult r;
    // cudaMemcpy waits for the kernel before it copies.
    err = cudaMemcpy(&r, gpu_result, sizeof(r), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return (int)err;
    if (r.move < 0) {                       // the kernel took the fallback
        r.move = -(r.move + 1);
        fallback_calls += 1;
    }
    *move = r.move;
    *prob = r.prob;
    return (int)cudaSuccess;
}

extern "C" {

int goose_pick(const float *scores, int allowed, double u, int variant,
               void *gpu_result, int *move, float *prob)
{
    (void)scores;                           // delete once a kernel uses it
    allowed &= 63;                          // only the six ACTION bits count
    if (allowed == 0 || !(u >= 0.0 && u < 1.0)) return GOOSE_BAD_ARGUMENT;
    PickResult *result = (PickResult *)gpu_result;

    switch (variant) {
    case GOOSE_PLAIN:
        // TODO: launch pick_plain_kernel here with one block of one thread,
        // passing it scores, allowed, u and result. Then delete the
        // "return GOOSE_NOT_WRITTEN" line.
        return GOOSE_NOT_WRITTEN;
        break;
    case GOOSE_TUNED:
        // TODO (Part E): launch the tuned kernel here. Then delete the
        // "return GOOSE_NOT_WRITTEN" line.
        return GOOSE_NOT_WRITTEN;
        break;
    default:
        return GOOSE_BAD_ARGUMENT;
    }
    return read_result(result, move, prob);
}

long long goose_pick_fallbacks(void) { return fallback_calls; }

}  // extern "C"
