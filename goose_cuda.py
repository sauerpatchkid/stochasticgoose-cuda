"""goose_cuda.py: our CUDA kernels (kernels/libgoose.so), called from Python.

`make kernels` builds the library with nvcc. This module loads it with ctypes
and hands each kernel the GPU address of a PyTorch tensor (tensor.data_ptr()),
so a kernel works directly on memory PyTorch owns: nothing is copied.

    import goose_cuda
    x = torch.zeros(1000, device="cuda")
    goose_cuda.add_one(x)        # queued on the GPU, like a PyTorch operation
    goose_cuda.wait()            # only when the CPU needs the result right now

Two things make this safe next to PyTorch (see kernels/goose.h):
  - torch is imported first. libgoose.so is built with `--cudart shared`, so it
    has no CUDA runtime of its own and uses the copy PyTorch has loaded.
  - The kernels run in PyTorch's CUDA context on its default stream, so they
    execute in order with PyTorch's own GPU work.

Call these from the thread that runs the agent, with tensors on GPU 0.
"""
import ctypes
import os
from pathlib import Path

import torch  # before the library is loaded: it brings the CUDA runtime (libcudart)

ROOT = Path(__file__).resolve().parent
LIB_PATH = ROOT / "kernels" / "libgoose.so"
API_VERSION = 1          # must equal GOOSE_API_VERSION in kernels/goose.h
_NO_KERNEL_IMAGE = 209   # cudaErrorNoKernelImageForDevice: built for another GPU

_lib = None


class GooseError(RuntimeError):
    """The library is missing or out of date, or a kernel call returned a CUDA error."""


def is_built():
    return LIB_PATH.exists()


def load():
    """Load libgoose.so once and return the ctypes handle."""
    global _lib
    if _lib is not None:
        return _lib
    path = Path(os.environ.get("GOOSE_LIB") or LIB_PATH)
    if not path.exists():
        raise GooseError(f"{path} is not built yet: run `make kernels`")
    if torch.cuda.is_available():
        torch.cuda.init()  # PyTorch's CUDA context exists before our first kernel
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise GooseError(f"could not load {path}: {exc}") from exc

    lib.goose_api_version.argtypes, lib.goose_api_version.restype = [], ctypes.c_int
    lib.goose_build_info.argtypes, lib.goose_build_info.restype = [], ctypes.c_char_p
    lib.goose_runtime_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.goose_runtime_version.restype = ctypes.c_int
    lib.goose_error_string.argtypes, lib.goose_error_string.restype = [ctypes.c_int], ctypes.c_char_p
    lib.goose_wait.argtypes, lib.goose_wait.restype = [], ctypes.c_int
    lib.goose_noop.argtypes, lib.goose_noop.restype = [], ctypes.c_int
    lib.goose_add_one.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
    lib.goose_add_one.restype = ctypes.c_int
    lib.goose_roundtrip.argtypes = [ctypes.c_void_p, ctypes.c_longlong,
                                    ctypes.POINTER(ctypes.c_longlong)]
    lib.goose_roundtrip.restype = ctypes.c_int

    built_with = lib.goose_api_version()
    if built_with != API_VERSION:
        raise GooseError(f"{path} was built from older sources (API {built_with}, "
                         f"this code expects {API_VERSION}): run `make kernels`")
    _lib = lib
    return lib


def _check(code, what):
    """Raise GooseError if a library call returned a CUDA error."""
    if code == 0:
        return
    text = load().goose_error_string(code).decode(errors="replace")
    hint = ""
    if code == _NO_KERNEL_IMAGE:
        hint = (f" The library was built for another GPU ({build_info()}); rebuild it for "
                "this one, e.g. `make kernels ARCH=sm_75`.")
    raise GooseError(f"{what}: CUDA error {code} ({text}).{hint}")


def _gpu_address(tensor, dtype, name):
    """The GPU address of a tensor's first element, after checking it is what the kernel expects."""
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        raise TypeError(f"{name} must be a tensor on the GPU")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, not {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous (call .contiguous() first)")
    return ctypes.c_void_p(tensor.data_ptr())


# --- About the library ----------------------------------------------------------

def build_info():
    """How the library was built, e.g. 'nvcc 12.8.93, sm_120'."""
    return load().goose_build_info().decode()


def runtime_version():
    """The CUDA runtime the library is using, as 'major.minor' (e.g. '12.8')."""
    version = ctypes.c_int(0)
    _check(load().goose_runtime_version(ctypes.byref(version)), "goose_runtime_version")
    return f"{version.value // 1000}.{version.value % 1000 // 10}"


# --- Build check kernels (kernels/check.cu) -------------------------------------

def wait():
    """Wait until every kernel queued so far has finished."""
    _check(load().goose_wait(), "goose_wait")


def noop():
    """Launch a kernel that does nothing."""
    _check(load().goose_noop(), "goose_noop")


def add_one(x):
    """x += 1 on the GPU, in place. x: float32 GPU tensor, any shape."""
    address = _gpu_address(x, torch.float32, "x")
    _check(load().goose_add_one(address, x.numel()), "goose_add_one")


def roundtrip(gpu_value, value):
    """A kernel stores `value` in gpu_value (int64 GPU tensor, 1 element); return it read back."""
    address = _gpu_address(gpu_value, torch.int64, "gpu_value")
    if gpu_value.numel() != 1:
        raise ValueError("gpu_value must hold exactly one element")
    back = ctypes.c_longlong(0)
    _check(load().goose_roundtrip(address, int(value), ctypes.byref(back)), "goose_roundtrip")
    return back.value
