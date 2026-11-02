"""A stand-in for the arc-agi engine, so the full run_local.py loop can be tested
anywhere, with no game files and no network.

The screen is a random 64x64 grid; ACTION1 and clicks change one pixel, other
actions change nothing. It mimics only what run_local.py reads from the engine.
"""
import numpy as np


class _State:
    name = "NOT_FINISHED"


class _Obs:
    def __init__(self, grid):
        self.frame = [grid.copy()]
        self.state = _State
        self.levels_completed = 0


class _Action:
    def __init__(self, name):
        self.name = name


class FakeEnv:
    action_space = [_Action(n) for n in ("ACTION1", "ACTION2", "ACTION6")]

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.grid = self.rng.integers(0, 16, (64, 64)).astype(np.uint8)

    def reset(self):
        return _Obs(self.grid)

    def step(self, action, data=None):
        if action.name in ("ACTION1", "ACTION6"):
            self.grid[self.rng.integers(64), self.rng.integers(64)] = self.rng.integers(16)
        return _Obs(self.grid)


class FakeArcade:
    def make(self, game_id, **kwargs):
        return FakeEnv()

    def get_scorecard(self):
        return None


def install(monkeypatch, run_local):
    """Point run_local at the fake engine for the rest of the test."""
    monkeypatch.setattr(run_local, "make_arcade", lambda offline: FakeArcade())
