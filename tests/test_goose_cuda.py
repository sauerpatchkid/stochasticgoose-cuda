"""goose_cuda.py: loading kernels/libgoose.so and calling its kernels.

The kernel tests need the library (`make kernels`) and a GPU, and are skipped
without them, so `make test` still runs on a machine that has neither.
"""
import shutil
import subprocess
import sys

import pytest
import torch

from conftest import ROOT

import goose_cuda

sys.path.insert(0, str(ROOT / "bench"))
import build_check  # noqa: E402

HAS_GPU = torch.cuda.is_available()
built = pytest.mark.skipif(not goose_cuda.is_built(), reason="run `make kernels` first")
gpu = pytest.mark.skipif(not (goose_cuda.is_built() and HAS_GPU),
                         reason="needs `make kernels` and a GPU")


def test_missing_library_says_how_to_build_it(monkeypatch, tmp_path):
    monkeypatch.setattr(goose_cuda, "_lib", None)
    monkeypatch.setenv("GOOSE_LIB", str(tmp_path / "libgoose.so"))
    with pytest.raises(goose_cuda.GooseError, match="make kernels"):
        goose_cuda.load()


def test_cpu_tensor_is_refused_before_any_kernel_runs():
    with pytest.raises(TypeError, match="on the GPU"):
        goose_cuda.add_one(torch.zeros(4))


@built
def test_library_matches_this_code_and_pytorch():
    goose_cuda.load()                                     # raises if the API version differs
    assert goose_cuda.build_info().startswith("nvcc ")
    assert goose_cuda.runtime_version() == torch.version.cuda
    assert len(build_check.cudart_copies()) == 1          # PyTorch's copy, and no second one


@built
def test_library_has_no_cuda_runtime_of_its_own():
    readelf = shutil.which("readelf")
    if readelf is None:
        pytest.skip("readelf is not installed")
    needed = subprocess.run([readelf, "-d", str(goose_cuda.LIB_PATH)],
                            capture_output=True, text=True).stdout
    assert "libcudart.so" in needed                       # built with --cudart shared


@pytest.mark.skipif(HAS_GPU or not goose_cuda.is_built(), reason="only without a GPU")
def test_without_a_gpu_a_kernel_call_fails_clearly():
    with pytest.raises(goose_cuda.GooseError, match="CUDA error"):
        goose_cuda.noop()


@gpu
def test_add_one_on_a_tensor_and_on_a_slice():
    start = torch.arange(1000, dtype=torch.float32, device="cuda")
    x = start.clone()
    goose_cuda.add_one(x)
    assert torch.equal(x, start + 1)
    goose_cuda.add_one(x[100:200])
    expect = start + 1
    expect[100:200] += 1
    assert torch.equal(x, expect)


@gpu
def test_add_one_stops_at_the_end():
    n = 1_000_003
    big = torch.zeros(n + 512, device="cuda")
    goose_cuda.add_one(big[:n])
    assert bool((big[:n] == 1).all()) and bool((big[n:] == 0).all())


@gpu
def test_roundtrip_and_wait():
    slot = torch.zeros(1, dtype=torch.int64, device="cuda")
    assert goose_cuda.roundtrip(slot, 123456789) == 123456789
    assert int(slot.item()) == 123456789
    goose_cuda.noop()
    goose_cuda.wait()


@gpu
def test_wrong_tensors_are_refused():
    with pytest.raises(TypeError, match="float32"):
        goose_cuda.add_one(torch.zeros(4, dtype=torch.float64, device="cuda"))
    with pytest.raises(ValueError, match="contiguous"):
        goose_cuda.add_one(torch.zeros(8, 8, device="cuda")[:, ::2])
    with pytest.raises(ValueError, match="one element"):
        goose_cuda.roundtrip(torch.zeros(2, dtype=torch.int64, device="cuda"), 1)


@pytest.mark.skipif(HAS_GPU and not goose_cuda.is_built(), reason="run `make kernels` first")
def test_build_check_script_runs(monkeypatch, tmp_path, capsys):
    """bench/build_check.py end to end in --quick mode (stand-in kernels without a GPU)."""
    monkeypatch.setattr(build_check, "OUT_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_check.py", "--quick"])
    build_check.main()
    out = capsys.readouterr().out
    assert "FAIL" not in out
    assert ("BUILD CHECK PASSED" in out) == HAS_GPU
    saved = list(tmp_path.glob("buildcheck_*.csv"))
    assert len(saved) == 1 and len(saved[0].read_text().splitlines()) >= 5
