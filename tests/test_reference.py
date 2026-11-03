"""The current code must reproduce the baseline's saved outputs (plan Section 1.5A).

tests/reference/baseline_v0.npz was captured on the RTX 5090 from baseline-v0
(details in baseline_v0.json). One-hot and hash checks are exact. Move-pick
probabilities allow last-digit rounding differences between GPUs.

A section that replaces one of these steps (e.g. the Section 3 expansion
kernel) adds its own check against the same arrays.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

import run_local  # noqa: F401  installs the minimal `agents` package
from action import Action
from agents.structs import GameAction

REF = Path(__file__).resolve().parent / "reference" / "baseline_v0.npz"
pytestmark = pytest.mark.skipif(not REF.exists(), reason="run `make reference` first")


class Frame:
    def __init__(self, screen):
        self.frame = [screen.astype(np.int8)]


@pytest.fixture(scope="module")
def ref():
    return np.load(REF)


@pytest.fixture(scope="module")
def agent():
    return Action(game_id="reference-test")


def onehot(agent, screen):
    return agent._frame_to_tensor(Frame(screen)).cpu().numpy()


def pick_p(agent, logits, mask):
    """The probability vector _sample_from_combined_output hands to np.random.choice."""
    seen = {}
    real_choice = np.random.choice

    def spy(a, size=None, replace=True, p=None):
        seen["p"] = np.asarray(p, dtype=np.float32)
        return real_choice(a, size=size, replace=replace, p=p)

    np.random.choice = spy
    try:
        actions = [GameAction.from_id(int(a) + 1) for a in np.flatnonzero(mask)]
        agent._sample_from_combined_output(torch.from_numpy(logits).to(agent.device), actions)
    except ValueError:
        pass  # all-zero probabilities: the baseline cannot sample (saved as NaN)
    finally:
        np.random.choice = real_choice
    return seen.get("p", np.full(logits.shape, np.nan, dtype=np.float32))


def test_onehot_matches_baseline(agent, ref):
    got = np.stack([onehot(agent, ref["screens"][i]) for i in ref["onehot_index"]])
    assert np.array_equal(got.astype(np.uint8), ref["onehot"])


def test_hashes_match_baseline(agent, ref):
    screens, moves = ref["screens"], ref["moves"]
    got = [agent._compute_experience_hash(onehot(agent, screens[i]).astype(bool), int(moves[i]))
           for i in ref["hash_index"]]
    assert np.array_equal(np.array(got, dtype=np.uint64), ref["hash_value"])


def test_pick_probabilities_match_baseline(agent, ref):
    cases = list(zip(ref["score_logits"], ref["score_mask"], ref["score_p"]))
    cases += list(zip(ref["edge_logits"], ref["edge_mask"], ref["edge_p"]))
    for logits, mask, p in cases:
        np.testing.assert_allclose(pick_p(agent, logits, mask), p, rtol=1e-5, atol=1e-9)
