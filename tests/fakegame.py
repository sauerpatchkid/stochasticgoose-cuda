"""A stand-in for the arc-agi engine, so the full run_local.py loop can be tested
anywhere, with no game files and no network.

The screen is a random 64x64 grid; ACTION1 and clicks change one pixel, other
actions change nothing. It mimics only what run_local.py reads from the engine.
The game "fakelevels" also completes a level every few moves (how many depends
on the seed), and "fakewin" is won when its second level is completed, at move
10: both are for the level check's tests (bench/levels.py).
"""
import numpy as np


class _State:
    name = "NOT_FINISHED"


class _Won:
    name = "WIN"


class _Obs:
    def __init__(self, grid, levels=0):
        self.frame = [grid.copy()]
        self.state = _State
        self.levels_completed = levels


class _Action:
    def __init__(self, name):
        self.name = name


class FakeEnv:
    action_space = [_Action(n) for n in ("ACTION1", "ACTION2", "ACTION6")]

    def __init__(self, seed=0, level_every=None, win_at=None):
        self.rng = np.random.default_rng(seed)
        self.grid = self.rng.integers(0, 16, (64, 64)).astype(np.uint8)
        self.level_every, self.steps, self.levels, self.win_at = level_every, 0, 0, win_at

    def reset(self):
        return _Obs(self.grid, self.levels)

    def step(self, action, data=None):
        if action.name in ("ACTION1", "ACTION6"):
            self.grid[self.rng.integers(64), self.rng.integers(64)] = self.rng.integers(16)
        self.steps += 1
        if self.level_every and self.steps % self.level_every == 0:
            self.levels += 1
        obs = _Obs(self.grid, self.levels)
        if self.win_at and self.levels >= self.win_at:
            obs.state = _Won      # like the engine: the score goes up and the game ends in one step
        return obs


class FakeArcade:
    def make(self, game_id, **kwargs):
        if str(game_id).startswith("fakelevels"):
            seed = int(kwargs.get("seed", 0))
            return FakeEnv(seed=seed, level_every=5 + seed % 3)
        if str(game_id).startswith("fakewin"):
            return FakeEnv(level_every=5, win_at=2)
        return FakeEnv()

    def get_scorecard(self):
        return None


def install(monkeypatch, run_local):
    """Point run_local at the fake engine for the rest of the test."""
    monkeypatch.setattr(run_local, "make_arcade", lambda offline: FakeArcade())
