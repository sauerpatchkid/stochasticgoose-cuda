"""tools/ready.py (`make ready`): is this machine ready to work on the kernels?"""
import sys

import pytest
import torch

from conftest import ROOT

import goose_cuda

sys.path.insert(0, str(ROOT / "tools"))
import ready  # noqa: E402


def test_gpu_and_library_names_line_up():
    assert ready.arch_of_gpu(7, 5) == "sm_75"            # Colab's T4
    assert ready.arch_of_gpu(12, 0) == "sm_120"          # the RTX 5090
    assert ready.arch_of_library("nvcc 12.8.93, sm_75") == "sm_75"


def test_where_a_kernel_stands():
    def stub():
        raise goose_cuda.GooseNotWritten("goose_pick: not written")

    def broken():
        raise goose_cuda.GooseError("goose_pick: CUDA error 700")

    assert ready.kernel_status(stub) == "not written yet"
    assert ready.kernel_status(lambda: None) == "written"
    assert ready.kernel_status(broken).startswith("ERROR (goose_pick: CUDA error 700")


def test_advice_for_a_compiler_of_the_wrong_version():
    assert ready.compiler_advice(None) == "run `make toolchain`"
    assert ready.compiler_advice("") == "run `make toolchain`"
    advice = ready.compiler_advice("/usr/local/cuda")     # CUDA_HOME chose the compiler
    assert "unset CUDA_HOME" in advice and "/usr/local/cuda" in advice


def test_the_report_on_this_machine(capsys):
    """READY on a machine with a GPU and a built library, NOT READY (exit code 1) otherwise."""
    should_be_ready = torch.cuda.is_available() and goose_cuda.is_built()
    try:
        ready.main()
        code = 0
    except SystemExit as stop:
        code = stop.code
    out = capsys.readouterr().out
    assert "git: branch" in out
    if should_be_ready:
        assert code == 0 and "\nREADY:" in out, out
    else:
        assert code == 1 and "NOT READY" in out
        if not torch.cuda.is_available():
            assert "PyTorch sees no GPU" in out
