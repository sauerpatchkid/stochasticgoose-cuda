// goose.h: the C functions in libgoose.so, the entry points of our CUDA kernels.
//
// Python calls these through ctypes (goose_cuda.py). Rules they all follow:
//
//  - Each returns a CUDA error code: 0 (cudaSuccess) means the call worked.
//    goose_error_string() turns a code into text.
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
#ifndef GOOSE_H
#define GOOSE_H

#define GOOSE_API_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

// --- About the library --------------------------------------------------------
int goose_api_version(void);                 // GOOSE_API_VERSION this library was built with
const char *goose_build_info(void);          // e.g. "nvcc 12.8.93, sm_120"
int goose_runtime_version(int *version);     // CUDA runtime in use, e.g. 12080 for 12.8
const char *goose_error_string(int code);    // text for a CUDA error code

// --- Build check (check.cu) -----------------------------------------------------
int goose_wait(void);                        // wait for everything queued on the default stream
int goose_noop(void);                        // launch a kernel that does nothing
int goose_add_one(float *x, long long n);    // x[i] += 1 for n floats on the GPU
// A kernel stores `value` at gpu_value (8 bytes on the GPU); the 8 bytes are then
// copied back to host_value. This is the round trip of a kernel whose answer the
// CPU needs straight away.
int goose_roundtrip(long long *gpu_value, long long value, long long *host_value);

#ifdef __cplusplus
}
#endif

#endif  // GOOSE_H
