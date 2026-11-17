// expand.cu: the kernel that builds the CNN's input from game screens.
//
// This file belongs to the expand lane: the kernels are written here.
//   What it must do     goose.h, under "expand"
//   How to work on it   docs/kernels.md
//   Is it right yet?    make test-expand
//
// Until the plain version is launched below, goose_expand returns
// GOOSE_NOT_WRITTEN and the tests in tests/test_expand.py are skipped.
#include <cuda_runtime.h>

#include "goose.h"

// --- Part 1: the plain version ---------------------------------------------------
// TODO: write expand_plain_kernel here, with one GPU thread per output value.
//
// Every output value has a number t, from 0 to n * 16 * 64 * 64 - 1. The thread
// with number t works out which screen s, colour c and pixel (y, x) it stands
// for, reads that pixel's one byte and writes 1.0f or 0.0f to layers[t].
// add_one_kernel in check.cu shows how a thread finds its own number.

// --- Part E: the tuned version ---------------------------------------------------
// TODO (later): write expand_tuned_kernel here. It must write exactly the same
// values as the plain version.

extern "C" int goose_expand(const unsigned char *screens, float *layers, long long n, int variant)
{
    (void)screens;                         // delete these two lines once the
    (void)layers;                          // kernels below use the pointers
    if (n < 0) return GOOSE_BAD_ARGUMENT;
    if (n == 0) return (int)cudaSuccess;   // no screens: nothing to do

    switch (variant) {
    case GOOSE_PLAIN:
        // TODO: launch expand_plain_kernel here, with enough blocks to cover
        // every output value. Then delete the "return GOOSE_NOT_WRITTEN" line.
        return GOOSE_NOT_WRITTEN;
        break;
    case GOOSE_TUNED:
        // TODO (Part E): launch expand_tuned_kernel here. Then delete the
        // "return GOOSE_NOT_WRITTEN" line.
        return GOOSE_NOT_WRITTEN;
        break;
    default:
        return GOOSE_BAD_ARGUMENT;
    }
    // The kernel is queued; PyTorch's next operation runs after it.
    return (int)cudaGetLastError();
}
