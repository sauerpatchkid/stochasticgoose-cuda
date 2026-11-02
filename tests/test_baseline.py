"""Plumbing checks for the frozen baseline. Run with `make test` (CPU or GPU).

These measure nothing. They catch a broken import, a missing package or a bad
path before anyone spends a GPU run on it, and they need no game files.
"""
import os
import sys
import tempfile
from pathlib import Path

# Keep test output out of results/ and the logging switches off. These must be
# set before the baseline is imported: utils.py reads EVAL_RESULTS_DIR on import.
os.environ["EVAL_RESULTS_DIR"] = tempfile.mkdtemp(prefix="sg_test_")
os.environ["EVAL_SEED"] = "0"
os.environ["EVAL_LOG_METRICS"] = "0"
os.environ["EVAL_LOG_TRANSITIONS"] = "0"
os.environ["EVAL_SAVE_VIS"] = "0"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_local  # noqa: E402,F401  installs the minimal `agents` package
from action import Action, ActionModel  # noqa: E402
from agents.structs import GameAction, GameState  # noqa: E402


def test_model_output_shape():
    model = ActionModel()
    out = model(torch.zeros(2, 16, 64, 64))
    assert out.shape == (2, 5 + 64 * 64)


class Frame:
    """The four attributes the agent reads, like run_local.ShimFrame."""

    def __init__(self, grid, score):
        self.frame = [grid.tolist()]
        self.score = score
        self.state = GameState.NOT_FINISHED
        self.available_actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION6]


def test_agent_loop_on_synthetic_frames():
    """Drive choose_action for 40 moves on a toy game whose screen changes on
    ACTION1 and on clicks, so the buffer fills and training steps run."""
    rng = np.random.default_rng(0)
    grid = rng.integers(0, 16, size=(64, 64), dtype=np.int64)
    agent = Action(game_id="test")
    agent.batch_size = 4  # tiny batches keep this fast on a CPU; same code path

    frame = Frame(grid, score=0)
    for _ in range(40):
        action = agent.choose_action([frame], frame)
        if action.name in ("ACTION1", "ACTION6"):
            grid = grid.copy()
            grid[rng.integers(64), rng.integers(64)] = rng.integers(16)
        frame = Frame(grid, score=0)
        agent.action_counter += 1

    assert agent.action_model is not None
    assert len(agent.experience_buffer) >= agent.batch_size
