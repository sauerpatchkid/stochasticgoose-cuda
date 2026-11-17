"""goose_cuda.py: our CUDA kernels (kernels/libgoose.so), called from Python.

`make kernels` builds the library with nvcc. This module loads it with ctypes
and hands each kernel the GPU address of a PyTorch tensor (tensor.data_ptr()),
so a kernel works directly on memory PyTorch owns: nothing is copied.

    import goose_cuda
    x = torch.zeros(1000, device="cuda")
    goose_cuda.add_one(x)        # queued on the GPU, like a PyTorch operation
    goose_cuda.wait()            # only when the CPU needs the result right now

The two kernels of the project (their contracts are in kernels/goose.h):

    layers = goose_cuda.expand(screens)               # uint8 (n, 64, 64) -> float32 (n, 16, 64, 64)
    move, prob = goose_cuda.pick(scores, allowed, u)  # 4,101 scores -> the chosen move

Each has a plain and a tuned version (variant=goose_cuda.PLAIN or TUNED). While a
version is still its starter stub, calling it raises GooseNotWritten.

Two things make this safe next to PyTorch (see kernels/goose.h):
  - torch is imported first. libgoose.so is built with `--cudart shared`, so it
    has no CUDA runtime of its own and uses the copy PyTorch has loaded.
  - The kernels run in PyTorch's CUDA context on its default stream, so they
    execute in order with PyTorch's own GPU work.

Call these from the thread that runs the agent, with tensors on GPU 0.
"""
import ctypes
import numbers
import os
from pathlib import Path

import torch  # before the library is loaded: it brings the CUDA runtime (libcudart)

ROOT = Path(__file__).resolve().parent
LIB_PATH = ROOT / "kernels" / "libgoose.so"
API_VERSION = 2          # must equal GOOSE_API_VERSION in kernels/goose.h
_NO_KERNEL_IMAGE = 209   # cudaErrorNoKernelImageForDevice: built for another GPU
_NOT_WRITTEN = -1        # GOOSE_NOT_WRITTEN: the kernel is still its starter stub
_BAD_ARGUMENT = -2       # GOOSE_BAD_ARGUMENT

# The same names and numbers as in kernels/goose.h.
PLAIN, TUNED = 0, 1      # a kernel's two versions
SIDE = 64                # a screen is 64 x 64 pixels
COLORS = 16              # a pixel holds a colour number 0..15
BUTTONS = 5              # moves 0..4 are the buttons ACTION1..ACTION5
MOVES = BUTTONS + SIDE * SIDE   # 4,101: the buttons, then one click per pixel

_lib = None


class GooseError(RuntimeError):
    """The library is missing or out of date, or a kernel call returned a CUDA error."""


class GooseNotWritten(GooseError):
    """The kernel that was called is still its starter stub."""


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

    # First of all: is this library built from the sources this code goes with?
    # An older one lacks functions the lines below look up.
    try:
        lib.goose_api_version.argtypes, lib.goose_api_version.restype = [], ctypes.c_int
        built_with = lib.goose_api_version()
    except AttributeError as exc:
        raise GooseError(f"{path} is not our kernel library ({exc}): run `make kernels`") from exc
    if built_with != API_VERSION:
        raise GooseError(f"{path} was built from other sources (API {built_with}, "
                         f"this code expects {API_VERSION}): run `make kernels`")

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
    lib.goose_expand.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int]
    lib.goose_expand.restype = ctypes.c_int
    lib.goose_pick.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_int,
                               ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                               ctypes.POINTER(ctypes.c_float)]
    lib.goose_pick.restype = ctypes.c_int
    lib.goose_pick_fallbacks.argtypes, lib.goose_pick_fallbacks.restype = [], ctypes.c_longlong
    _lib = lib
    return lib


def _check(code, what):
    """Raise GooseError if a library call returned a CUDA error."""
    if code == 0:
        return
    text = load().goose_error_string(code).decode(errors="replace")
    if code == _NOT_WRITTEN:
        raise GooseNotWritten(f"{what}: {text}")
    if code == _BAD_ARGUMENT:
        raise GooseError(f"{what}: {text}")
    hint = ""
    if code == _NO_KERNEL_IMAGE:
        hint = (f" The library was built for another GPU ({build_info()}); rebuild it for "
                "this one with `make kernels`.")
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


# --- expand (kernels/expand.cu) -------------------------------------------------

def expand(screens, out=None, variant=PLAIN):
    """Build the CNN's input from game screens, on the GPU.

    screens: uint8 GPU tensor, shape (n, 64, 64), one colour number 0..15 per pixel.
    Returns a float32 GPU tensor, shape (n, 16, 64, 64): layer c holds 1.0 where
    the pixel has colour c and 0.0 elsewhere. Pass `out` to reuse a tensor of
    that shape instead of making a new one. The kernel is queued like a PyTorch
    operation; the result is ready when PyTorch next uses it.
    """
    source = _gpu_address(screens, torch.uint8, "screens")
    if screens.dim() != 3 or tuple(screens.shape[1:]) != (SIDE, SIDE):
        raise ValueError(f"screens must have shape (n, {SIDE}, {SIDE}), not {tuple(screens.shape)}")
    n = screens.shape[0]
    shape = (n, COLORS, SIDE, SIDE)
    if out is None:
        out = torch.empty(shape, dtype=torch.float32, device=screens.device)
    target = _gpu_address(out, torch.float32, "out")
    if tuple(out.shape) != shape:
        raise ValueError(f"out must have shape {shape}, not {tuple(out.shape)}")
    if out.device != screens.device:
        raise ValueError("out must be on the same GPU as screens")
    _check(load().goose_expand(source, target, n, int(variant)), "goose_expand")
    return out


# --- pick (kernels/pick.cu) -----------------------------------------------------

_pick_scratch = {}       # per GPU: 8 bytes where the kernel writes its answer


def allowed_bits(allowed):
    """The `allowed` argument of pick() as a number: bit i is set if ACTION(i+1) is allowed.

    Takes that number itself (1..63) or six true/false values, one per ACTION1..ACTION6.
    """
    if isinstance(allowed, numbers.Integral) and not isinstance(allowed, bool):
        bits = int(allowed)
    else:
        try:
            flags = [bool(a) for a in allowed]
        except TypeError:
            raise ValueError("allowed must be a number 1..63 or six true/false values") from None
        if len(flags) != 6:
            raise ValueError(f"allowed needs six true/false values (ACTION1..ACTION6), not {len(flags)}")
        bits = sum(1 << i for i, flag in enumerate(flags) if flag)
    if not 0 < bits < 64:
        raise ValueError("allowed must have at least one of its six ACTION bits set (1..63)")
    return bits


def pick(scores, allowed, u, variant=PLAIN):
    """Choose the agent's next move on the GPU. Returns (move, prob).

    scores:  float32 GPU tensor with the CNN's 4,101 scores (5 buttons, then the
             64 x 64 click positions).
    allowed: which moves the game accepts, see allowed_bits().
    u:       a random number, 0 <= u < 1.
    move is 0..4100 and prob is the sigmoid of its score. A move with a higher
    score is chosen more often; the exact rule is in kernels/goose.h. The call
    waits for the kernel: 8 bytes come back.
    """
    bits = allowed_bits(allowed)
    u = float(u)
    if not 0.0 <= u < 1.0:
        raise ValueError(f"u must be a random number with 0 <= u < 1, not {u}")
    address = _gpu_address(scores, torch.float32, "scores")
    if scores.numel() != MOVES:
        raise ValueError(f"scores must hold {MOVES} values, not {scores.numel()}")
    scratch = _pick_scratch.get(scores.device)
    if scratch is None:
        scratch = _pick_scratch[scores.device] = torch.zeros(1, dtype=torch.int64,
                                                              device=scores.device)
    move, prob = ctypes.c_int(-1), ctypes.c_float(0.0)
    _check(load().goose_pick(address, bits, u, int(variant),
                             ctypes.c_void_p(scratch.data_ptr()),
                             ctypes.byref(move), ctypes.byref(prob)), "goose_pick")
    if not 0 <= move.value < MOVES:
        raise GooseError(f"goose_pick: the kernel answered move {move.value}, "
                         f"which is outside 0..{MOVES - 1}")
    return move.value, prob.value


def pick_fallbacks():
    """How many pick() calls found every allowed move with weight 0 and chose evenly instead."""
    return int(load().goose_pick_fallbacks())
