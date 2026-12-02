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
#include <math.h>

#include "goose.h"

// What a pick kernel writes on the GPU: its 8-byte answer. goose_pick copies it
// back to the CPU with read_result() below.
struct PickResult {
    int move;     // the chosen move, 0..4100. After the fallback: -(move + 1).
    float prob;   // s(move), the sigmoid of the chosen move's score
};

__device__ inline float sigmoid_stable(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

// plain version
__global__ void pick_plain_kernel(const float *scores, int allowed, double u, PickResult *result){
    float inv_coords = 1.0f/4096;
    float total = 0.0f;
    
    for (int idx = 0; idx < 5; ++idx) {
    		if(allowed & (1<<idx)){
    			float sig = sigmoid_stable(scores[idx]);
        		total += sig;
    		}
    }
    if (allowed & (1 << 5)){
    		for (int idx = 5; idx < 4101; ++idx) {
        		float sig = sigmoid_stable(scores[idx]);
        		total += sig * inv_coords;
    		}
    }

    float target = u * total;
    float running_sum = 0.0f;
    int picked = 4100;

	for (int idx = 0; idx < 5; ++idx) {
    		if(allowed & (1<<idx)){
    			float sig = sigmoid_stable(scores[idx]);
    			running_sum += sig;
    			if (target < running_sum){
    				picked = idx;
    				break;
    			}
    		}
    }
    if (allowed & (1 << 5)){
    		for (int idx = 5; idx < 4101; ++idx) {
    			float sig = sigmoid_stable(scores[idx]);
    			running_sum += sig * inv_coords;
    			if (target < running_sum){
    				picked = idx;
    				break;
    			}
    		}
    }
	
    result->move = picked;
    result->chosen_prob = sigmoid_stable(scores[picked]);

    if (!(total > 0.0f)) {
        result->move = -(picked + 1);
        return;
    }
}

// tuned version
__global__ void pick_tuned_kernel(const float *scores, int allowed, double u, PickResult *result){
    
}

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
    allowed &= 63;                          // only the six ACTION bits count
    if (allowed == 0 || !(u >= 0.0 && u < 1.0)) return GOOSE_BAD_ARGUMENT;
    PickResult *result = (PickResult *)gpu_result;

    switch (variant) {
    case GOOSE_PLAIN:
        pick_plain_kernel<<<1,1>>>(scores, allowed, u, result);
        break;
    case GOOSE_TUNED:
    		//TODO set grid and block sizes
        pick_tuned_kernel<<<grid_size,block_size>>>(scores, allowed, u, result);
        break;
    default:
        return GOOSE_BAD_ARGUMENT;
    }
    return read_result(result, move, prob);
}

long long goose_pick_fallbacks(void) { return fallback_calls; }

}  // extern "C"
