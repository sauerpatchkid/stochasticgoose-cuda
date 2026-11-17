// check.cu: the smallest kernels there are. `make build-check` uses them to
// prove the build path works end to end (nvcc -> libgoose.so -> ctypes -> a
// PyTorch tensor) and to time what one kernel call costs from Python.
#include <cuda_runtime.h>

#include "goose.h"

#ifndef GOOSE_ARCH
#define GOOSE_ARCH "unknown arch"
#endif
#define GOOSE_STR2(x) #x
#define GOOSE_STR(x) GOOSE_STR2(x)

// Does nothing. Launching it costs exactly one kernel call.
__global__ void noop_kernel() {}

// One thread per element: x[i] += 1.
__global__ void add_one_kernel(float *x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += 1.0f;
}

// Stores one 8-byte value on the GPU.
__global__ void store_kernel(long long *out, long long value) { *out = value; }

extern "C" {

int goose_api_version(void) { return GOOSE_API_VERSION; }

const char *goose_build_info(void) {
    return "nvcc " GOOSE_STR(__CUDACC_VER_MAJOR__) "." GOOSE_STR(__CUDACC_VER_MINOR__) "."
           GOOSE_STR(__CUDACC_VER_BUILD__) ", " GOOSE_ARCH;
}

int goose_runtime_version(int *version) { return (int)cudaRuntimeGetVersion(version); }

const char *goose_error_string(int code) {
    if (code == GOOSE_NOT_WRITTEN) return "this kernel is not written yet (still the starter stub)";
    if (code == GOOSE_BAD_ARGUMENT) return "an argument is outside what the function accepts";
    return cudaGetErrorString((cudaError_t)code);
}

int goose_wait(void) { return (int)cudaStreamSynchronize(0); }

int goose_noop(void) {
    noop_kernel<<<1, 1>>>();
    return (int)cudaGetLastError();
}

int goose_add_one(float *x, long long n) {
    if (n <= 0) return (int)cudaSuccess;
    const int threads = 256;
    const long long blocks = (n + threads - 1) / threads;
    add_one_kernel<<<(unsigned int)blocks, threads>>>(x, n);
    return (int)cudaGetLastError();
}

int goose_roundtrip(long long *gpu_value, long long value, long long *host_value) {
    store_kernel<<<1, 1>>>(gpu_value, value);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    // cudaMemcpy waits for the kernel above before it copies.
    return (int)cudaMemcpy(host_value, gpu_value, sizeof(long long), cudaMemcpyDeviceToHost);
}

}  // extern "C"
