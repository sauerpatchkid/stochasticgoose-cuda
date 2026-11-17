"""The expand kernel (kernels/expand.cu) against the saved references.

    make test-expand        build the library, then run this file

expand builds the CNN's input from game screens; its contract is in
kernels/goose.h. The first tests here need no GPU: they check the rule itself
against what the baseline agent produced. The kernel tests need a GPU and run
once for the plain version and once for the tuned one. A version that is still
its starter stub is skipped, with a line that says so.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

import goose_cuda

REF = Path(__file__).resolve().parent / "reference" / "baseline_v0.npz"
DEVICE = "cuda"
HAS_GPU = torch.cuda.is_available()
gpu = pytest.mark.skipif(not (goose_cuda.is_built() and HAS_GPU),
                         reason="needs `make kernels` and a GPU")
VERSIONS = {"plain": goose_cuda.PLAIN, "tuned": goose_cuda.TUNED}
SIDE, COLORS = goose_cuda.SIDE, goose_cuda.COLORS


@pytest.fixture(scope="module")
def ref():
    return np.load(REF)


@pytest.fixture(params=list(VERSIONS))
def version(request):
    return request.param


def layers_by_rule(screens):
    """The contract in NumPy: uint8 (n, 64, 64) -> float32 (n, 16, 64, 64) of 0.0 and 1.0."""
    colours = np.arange(COLORS, dtype=np.uint8)[None, :, None, None]
    return (screens[:, None, :, :] == colours).astype(np.float32)


def expand_on_gpu(screens, version, out=None):
    """Run the kernel on a NumPy array of screens; returns the GPU tensor it filled."""
    source = torch.from_numpy(np.ascontiguousarray(screens)).to(DEVICE)
    try:
        return goose_cuda.expand(source, out=out, variant=VERSIONS[version])
    except goose_cuda.GooseNotWritten:
        pytest.skip(f"kernels/expand.cu: the {version} version is not written yet")


def check(got, want, what="the output"):
    """Fail, naming the first wrong value, unless every value equals the rule's."""
    got = got.cpu().numpy()
    assert got.dtype == np.float32 and got.shape == want.shape, (got.dtype, got.shape)
    wrong = np.argwhere(got != want)
    if len(wrong):
        s, c, y, x = (int(i) for i in wrong[0])
        raise AssertionError(
            f"{what}: {len(wrong):,} of {want.size:,} values are wrong. The first is screen {s}, "
            f"colour layer {c}, pixel (y={y}, x={x}): the kernel wrote {float(got[s, c, y, x])}, the "
            f"rule gives {float(want[s, c, y, x])}.")


# --- No GPU needed: the rule, and what the wrapper refuses ------------------------

def test_the_rule_gives_what_the_baseline_gave(ref):
    """The contract, written in NumPy, reproduces the baseline agent's own layers."""
    shown = ref["screens"][ref["onehot_index"]]
    assert np.array_equal(layers_by_rule(shown), ref["onehot"].astype(np.float32))
    batch = ref["buffer_screens"][ref["batch_index"][0]]
    assert np.array_equal(layers_by_rule(batch), ref["batch_onehot"].astype(np.float32))


def test_a_cpu_tensor_is_refused_before_any_kernel_runs():
    with pytest.raises(TypeError, match="on the GPU"):
        goose_cuda.expand(torch.zeros(1, SIDE, SIDE, dtype=torch.uint8))


# --- The kernel, on a GPU -----------------------------------------------------------

@gpu
def test_saved_screens_give_the_baselines_layers(version, ref):
    """The 64 screens whose layers the baseline agent saved: 32 from ls20, 32 from ft09."""
    got = expand_on_gpu(ref["screens"][ref["onehot_index"]], version)
    check(got, ref["onehot"].astype(np.float32))


@gpu
def test_saved_training_batch(version, ref):
    """A 64-screen training batch, as the baseline built it from its buffer."""
    got = expand_on_gpu(ref["buffer_screens"][ref["batch_index"][0]], version)
    check(got, ref["batch_onehot"].astype(np.float32))


@gpu
def test_all_saved_screens(version, ref):
    """All 1,000 saved screens, 200 per call."""
    screens = ref["screens"]
    for start in range(0, len(screens), 200):
        part = screens[start:start + 200]
        check(expand_on_gpu(part, version), layers_by_rule(part),
              f"saved screens {start} to {start + len(part) - 1}")


@gpu
def test_every_value_is_written_and_nothing_else(version):
    """Three screens into the middle of a larger buffer that starts out full of -7."""
    rng = np.random.default_rng(3)
    screens = rng.integers(0, COLORS, size=(3, SIDE, SIDE), dtype=np.uint8)
    buffer = torch.full((5, COLORS, SIDE, SIDE), -7.0, dtype=torch.float32, device=DEVICE)
    got = expand_on_gpu(screens, version, out=buffer[1:4])
    check(got, layers_by_rule(screens))                 # the zeros are written too, not assumed
    assert bool((buffer[0] == -7.0).all()), "the kernel wrote in front of its output"
    assert bool((buffer[4] == -7.0).all()), "the kernel wrote past the end of its output"


@gpu
def test_one_screen_then_another_into_the_same_tensor(version):
    rng = np.random.default_rng(4)
    first = rng.integers(0, COLORS, size=(1, SIDE, SIDE), dtype=np.uint8)
    second = rng.integers(0, COLORS, size=(1, SIDE, SIDE), dtype=np.uint8)
    out = expand_on_gpu(first, version)
    check(out, layers_by_rule(first))
    again = expand_on_gpu(second, version, out=out)
    assert again is out
    check(out, layers_by_rule(second), "the second screen, written over the first")


@gpu
def test_a_colour_number_above_15_sets_no_layer(version):
    """Games only use colours 0..15, but a stray byte must not be written out of bounds."""
    rng = np.random.default_rng(5)
    screens = rng.integers(0, COLORS, size=(2, SIDE, SIDE), dtype=np.uint8)
    screens[0, 0, 0], screens[0, 10, 20], screens[1, 63, 63] = 16, 200, 255
    buffer = torch.full((4, COLORS, SIDE, SIDE), -7.0, dtype=torch.float32, device=DEVICE)
    got = expand_on_gpu(screens, version, out=buffer[1:3])
    check(got, layers_by_rule(screens))
    assert float(got[0, :, 10, 20].sum()) == 0.0
    assert bool((buffer[0] == -7.0).all()), "the kernel wrote in front of its output"
    assert bool((buffer[3] == -7.0).all()), "the kernel wrote past the end of its output"


@gpu
def test_no_screens_is_not_an_error(version):
    got = expand_on_gpu(np.zeros((0, SIDE, SIDE), dtype=np.uint8), version)
    assert tuple(got.shape) == (0, COLORS, SIDE, SIDE)


@gpu
def test_wrong_tensors_are_refused():
    screens = torch.zeros(2, SIDE, SIDE, dtype=torch.uint8, device=DEVICE)
    with pytest.raises(TypeError, match="uint8"):
        goose_cuda.expand(screens.float())
    with pytest.raises(ValueError, match="shape"):
        goose_cuda.expand(torch.zeros(2, 32, 32, dtype=torch.uint8, device=DEVICE))
    with pytest.raises(ValueError, match="shape"):
        goose_cuda.expand(screens[0])
    with pytest.raises(ValueError, match="contiguous"):
        goose_cuda.expand(torch.zeros(2, SIDE, 2 * SIDE, dtype=torch.uint8, device=DEVICE)[:, :, ::2])
    with pytest.raises(ValueError, match="shape"):
        goose_cuda.expand(screens, out=torch.zeros(1, COLORS, SIDE, SIDE, device=DEVICE))
    with pytest.raises(TypeError, match="float32"):
        goose_cuda.expand(screens, out=torch.zeros(2, COLORS, SIDE, SIDE, dtype=torch.float64,
                                                   device=DEVICE))
