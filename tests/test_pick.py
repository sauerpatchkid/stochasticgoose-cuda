"""The pick kernel (kernels/pick.cu) against the saved references.

    make test-pick                      build the library, then run this file
    GOOSE_THOROUGH=1 make test-pick     10,000 random numbers per score list instead of 150

pick chooses the agent's next move; its contract is in kernels/goose.h. The
first tests here need no GPU: they check the rule itself against what the
baseline agent did. The kernel tests need a GPU and run once for the plain
version and once for the tuned one. A version that is still its starter stub is
skipped, with a line that says so.
"""
import os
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
MOVES, BUTTONS = goose_cuda.MOVES, goose_cuda.BUTTONS
CLICKS = MOVES - BUTTONS

DRAWS = 10_000 if os.environ.get("GOOSE_THOROUGH") else 150   # random numbers per score list
# Two correct kernels may add the weights in a different order, so their running
# sums can differ in the last digits. A choice may differ from the rule's only
# when the random number points this close to the border between two moves
# (as a share of the total). Float (32-bit) weights are 100 times further off.
TIE = 1e-9
WIDE = 1e-6          # a move this wide (share of the total) can be aimed at safely


@pytest.fixture(scope="module")
def ref():
    return np.load(REF)


@pytest.fixture(scope="module")
def cases(ref):
    """Every saved score list with its allowed moves: 64 from play and 4 edge cases."""
    scores = np.concatenate([ref["score_logits"], ref["edge_logits"]])
    allowed = np.concatenate([ref["score_mask"], ref["edge_mask"]])
    names = [f"saved list {i}" for i in range(len(ref["score_logits"]))]
    names += [f"edge case '{name}'" for name in ref["edge_name"]]
    return list(zip(names, scores, allowed))


@pytest.fixture(params=list(VERSIONS))
def version(request):
    return request.param


# --- The rule of kernels/goose.h, in NumPy ----------------------------------------

def allowed_moves(allowed):
    """Six true/false values (ACTION1..ACTION6) -> one true/false per move."""
    moves = np.zeros(MOVES, dtype=bool)
    moves[:BUTTONS] = np.asarray(allowed[:BUTTONS], dtype=bool)
    moves[BUTTONS:] = bool(allowed[5])
    return moves


def weights(scores, allowed):
    """(weight, s) per move, in double precision."""
    with np.errstate(over="ignore"):
        s = 1.0 / (1.0 + np.exp(-scores.astype(np.float64)))
    weight = s.copy()
    weight[BUTTONS:] /= CLICKS
    weight[~allowed_moves(allowed)] = 0.0
    return weight, s


def pick_by_rule(scores, allowed, u):
    """(move, prob, took_fallback) for one random number u."""
    weight, s = weights(scores, allowed)
    sums = np.cumsum(weight)
    total = sums[-1]
    if total > 0:
        move = int(np.searchsorted(sums, u * total, side="right"))
        return move, np.float32(s[move]), False
    numbered = np.flatnonzero(allowed_moves(allowed))
    move = int(numbered[int(u * len(numbered))])
    return move, np.float32(s[move]), True


def is_tie(sums, target, a, b):
    """True if `target` lies within TIE of every border between moves a and b."""
    low, high = sorted((a, b))
    return bool(np.all(np.abs(sums[low:high] - target) <= TIE * sums[-1]))


# --- The kernel, called the way the agent will call it ------------------------------

def on_gpu(scores):
    return torch.from_numpy(np.ascontiguousarray(scores, dtype=np.float32)).to(DEVICE)


def pick_on_gpu(scores_gpu, allowed, u, version):
    try:
        return goose_cuda.pick(scores_gpu, [bool(a) for a in allowed], float(u),
                               variant=VERSIONS[version])
    except goose_cuda.GooseNotWritten:
        pytest.skip(f"kernels/pick.cu: the {version} version is not written yet")


def check_choice(name, scores, allowed, u, got, sums=None, s=None):
    """Fail unless the kernel's (move, prob) is what the rule gives for u."""
    move, prob = got
    if sums is None:
        weight, s = weights(scores, allowed)
        sums = np.cumsum(weight)
    target = u * sums[-1]
    want = int(np.searchsorted(sums, target, side="right"))
    assert allowed_moves(allowed)[move], f"{name}, u={u!r}: move {move} is not allowed"
    assert move == want or is_tie(sums, target, move, want), (
        f"{name}, u={u!r}: the kernel chose move {move}, the rule gives {want}. "
        f"Running sum at {want}: {sums[want]!r}, u * total: {target!r}. "
        "Are the weights and the running sum in double precision?")
    assert np.isclose(prob, np.float32(s[move]), rtol=1e-6, atol=1e-30), (
        f"{name}, u={u!r}: prob {prob!r} is not the sigmoid of the score of move {move} "
        f"({np.float32(s[move])!r})")


# --- No GPU needed: the rule against the baseline, and the wrapper's checks -----------

def test_the_rule_chooses_what_the_baseline_chose(ref):
    """The rule and the baseline's own sampling pick the same move, a few per million apart.

    The baseline samples with np.random.choice from 32-bit probabilities. The
    rule adds up double-precision weights instead, so a random number that
    lands on a border between two moves can fall the other way. Measured on
    these 64 lists: about 1 choice per million.
    """
    rng = np.random.default_rng(11)
    draws, different = 20_000, 0
    for scores, allowed, p in zip(ref["score_logits"], ref["score_mask"], ref["score_p"]):
        u = rng.random(draws)
        steps = np.cumsum(p.astype(np.float64))
        baseline = np.searchsorted(steps / steps[-1], u, side="right")
        sums = np.cumsum(weights(scores, allowed)[0])
        ours = np.searchsorted(sums, u * sums[-1], side="right")
        apart = np.flatnonzero(ours != baseline)
        different += len(apart)
        for a, b in zip(ours[apart], baseline[apart]):
            # never a jump: the moves between the two choices weigh next to nothing
            low, high = sorted((a, b))
            assert sums[high - 1] - sums[low] <= WIDE * sums[-1]
    assert different <= 15, f"{different} of {64 * draws:,} choices differ from the baseline"


def test_the_baseline_uses_one_random_number_per_move(ref):
    """np.random.choice(n, p=p) is: one random number, then the first move whose
    running share is above it. So a kernel fed that one number keeps the
    baseline's stream of random numbers."""
    p = ref["score_p"][0]                              # 32-bit, as the baseline passes it
    steps = np.cumsum(p.astype(np.float64))
    steps /= steps[-1]
    a, b = np.random.RandomState(7), np.random.RandomState(7)
    for _ in range(500):
        assert a.choice(len(p), p=p) == np.searchsorted(steps, b.random_sample(), side="right")


def test_the_fallback_rule():
    """Every allowed move has weight 0: the allowed moves are chosen evenly."""
    scores = np.full(MOVES, -np.inf, dtype=np.float32)
    buttons_1_3_4 = [True, False, True, True, False, False]
    assert [pick_by_rule(scores, buttons_1_3_4, u)[0] for u in (0.0, 0.34, 0.99)] == [0, 2, 3]
    everything = [True] * 6
    assert pick_by_rule(scores, everything, 0.0) == (0, 0.0, True)
    assert pick_by_rule(scores, everything, 0.5)[0] == MOVES // 2
    assert pick_by_rule(scores, everything, np.nextafter(1.0, 0.0))[0] == MOVES - 1
    assert pick_by_rule(np.zeros(MOVES, dtype=np.float32), everything, 0.5)[2] is False


def test_which_moves_are_allowed():
    assert goose_cuda.allowed_bits([True, True, True, True, False, False]) == 0b001111
    assert goose_cuda.allowed_bits([False] * 5 + [True]) == 0b100000
    assert goose_cuda.allowed_bits(np.array([1, 0, 0, 0, 0, 1])) == 0b100001
    assert goose_cuda.allowed_bits(63) == 63
    for wrong in (0, 64, [False] * 6, [True, True], True, None):
        with pytest.raises(ValueError):
            goose_cuda.allowed_bits(wrong)


def test_bad_arguments_are_refused_before_any_kernel_runs():
    scores = torch.zeros(MOVES)
    with pytest.raises(TypeError, match="on the GPU"):
        goose_cuda.pick(scores, 63, 0.5)
    for u in (1.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="random number"):
            goose_cuda.pick(scores, 63, u)
    with pytest.raises(ValueError, match="ACTION"):
        goose_cuda.pick(scores, 0, 0.5)


# --- The kernel, on a GPU -----------------------------------------------------------

@gpu
def test_same_move_as_the_rule_on_saved_scores(version, cases):
    """Random numbers on all 68 saved score lists (DRAWS each)."""
    rng = np.random.default_rng(12)
    for name, scores, allowed in cases:
        weight, s = weights(scores, allowed)
        sums = np.cumsum(weight)
        scores_gpu = on_gpu(scores)
        for u in rng.random(DRAWS):
            got = pick_on_gpu(scores_gpu, allowed, u, version)
            check_choice(name, scores, allowed, u, got, sums, s)


@gpu
def test_a_random_number_in_the_middle_of_a_move_chooses_it(version, cases):
    """Aim at the middle of a move's share: the kernel must choose exactly that move."""
    for name, scores, allowed in cases[::16] + cases[-4:]:
        weight, s = weights(scores, allowed)
        sums = np.cumsum(weight)
        total = sums[-1]
        wide = np.flatnonzero(weight >= WIDE * total)
        chosen = np.unique(np.concatenate([wide[wide < BUTTONS], wide[::max(1, len(wide) // 250)],
                                           wide[-1:]]))
        scores_gpu = on_gpu(scores)
        for move in chosen:
            u = (sums[move] - weight[move] / 2) / total
            got, prob = pick_on_gpu(scores_gpu, allowed, u, version)
            assert got == move, f"{name}: u={u!r} points at the middle of move {move}, not {got}"
            assert np.isclose(prob, np.float32(s[move]), rtol=1e-6, atol=1e-30)


@gpu
def test_a_random_number_just_beside_a_border_falls_on_the_right_side(version, cases):
    """Two billionths of the total before and after a border between two moves.

    This is what holds the kernel to double precision: with 32-bit weights or a
    32-bit running sum the borders sit up to 100 times further away than that.
    """
    step = 2 * TIE
    for name, scores, allowed in cases[::16] + cases[-4:]:
        weight, _ = weights(scores, allowed)
        sums = np.cumsum(weight)
        total = sums[-1]
        present = np.flatnonzero(weight > 0)
        pairs = [(a, b) for a, b in zip(present[:-1], present[1:])
                 if weight[a] >= WIDE * total and weight[b] >= WIDE * total]
        scores_gpu = on_gpu(scores)
        for before, after in pairs[::max(1, len(pairs) // 100)]:
            border = sums[before] / total
            low = pick_on_gpu(scores_gpu, allowed, border - step, version)[0]
            high = pick_on_gpu(scores_gpu, allowed, border + step, version)[0]
            assert (low, high) == (before, after), (
                f"{name}: just below and just above the border between moves {before} and "
                f"{after} the kernel chose {low} and {high}. Are the weights and the running "
                "sum in double precision?")


@gpu
def test_the_first_and_the_last_random_number(version, cases):
    last = np.nextafter(1.0, 0.0)                      # the largest number below 1
    for name, scores, allowed in cases[::8] + cases[-4:]:
        scores_gpu = on_gpu(scores)
        for u in (0.0, last):
            check_choice(name, scores, allowed, u, pick_on_gpu(scores_gpu, allowed, u, version))


@gpu
def test_only_allowed_moves_are_chosen(version):
    """Every single ACTION alone, and some mixes, on scores that favour other moves."""
    rng = np.random.default_rng(13)
    scores = rng.normal(0.0, 3.0, MOVES).astype(np.float32)
    scores_gpu = on_gpu(scores)
    singles = [[i == j for i in range(6)] for j in range(6)]
    mixes = [[True, False, True, False, True, False], [False, True, False, False, False, True],
             [True] * 6]
    for allowed in singles + mixes:
        for u in rng.random(40):
            got = pick_on_gpu(scores_gpu, allowed, u, version)
            check_choice(f"allowed={allowed}", scores, allowed, u, got)


@gpu
def test_the_fallback_when_every_allowed_move_has_weight_zero(version):
    scores = np.full(MOVES, -np.inf, dtype=np.float32)
    scores[1] = 2.0                                    # ACTION2 has weight, but is not allowed
    scores_gpu = on_gpu(scores)
    buttons_1_3_4 = [True, False, True, True, False, False]
    before = None
    for allowed in (buttons_1_3_4, [True, False, False, False, False, True]):
        for u in (0.0, 0.34, 0.5, 0.99, np.nextafter(1.0, 0.0)):
            got = pick_on_gpu(scores_gpu, allowed, u, version)
            if before is None:                         # count from the first call that ran
                before = goose_cuda.pick_fallbacks() - 1
            want, prob, fallback = pick_by_rule(scores, allowed, u)
            assert fallback and got == (want, 0.0), f"allowed={allowed}, u={u!r}: {got}, not {want}"
    assert goose_cuda.pick_fallbacks() - before == 10   # each of those calls was counted
    pick_on_gpu(on_gpu(np.zeros(MOVES, dtype=np.float32)), [True] * 6, 0.5, version)
    assert goose_cuda.pick_fallbacks() - before == 10   # an ordinary choice is not


@gpu
def test_wrong_tensors_are_refused():
    with pytest.raises(TypeError, match="float32"):
        goose_cuda.pick(torch.zeros(MOVES, dtype=torch.float64, device=DEVICE), 63, 0.5)
    with pytest.raises(ValueError, match="4101"):
        goose_cuda.pick(torch.zeros(MOVES - 1, device=DEVICE), 63, 0.5)
    with pytest.raises(ValueError, match="contiguous"):
        goose_cuda.pick(torch.zeros(2 * MOVES, device=DEVICE)[::2], 63, 0.5)
