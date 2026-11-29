"""D, the float16 training step (opt/train_math.py), on whatever device this machine has.

Nothing here times anything. The checks:

  - with the switch off, the agent never enters opt/train_math.py;
  - with it on, every training step runs there, in float16 and with a gradient
    scaler, and leaves the weights changed and finite;
  - the float16 step computes the same loss as the original lines, to within
    16-bit rounding;
  - a new level's new optimizer gets a new scaler;
  - with metrics on, the float16 step logs what the original lines log, plus its scale;
  - `make measure-part` finds the code that reads the switch.

The agent picks its own device, as in a real run. No test names one.
"""
import math
import sys

import numpy as np
import pytest
import torch

import run_local  # noqa: F401  installs the minimal `agents` package
from action import Action
from agents.structs import GameAction, GameState
from conftest import ROOT
from opt import train_math

sys.path.insert(0, str(ROOT / "bench"))
import pairs  # noqa: E402


class Frame:
    """The four attributes the agent reads, like run_local.ShimFrame."""

    def __init__(self, grid, score):
        self.frame = [grid.tolist()]
        self.score = score
        self.state = GameState.NOT_FINISHED
        self.available_actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION6]


class Game:
    """A toy game whose screen changes on ACTION1 and on clicks, so the buffer fills."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.grid = self.rng.integers(0, 16, size=(64, 64), dtype=np.int64)
        self.score = 0

    def play(self, agent, moves):
        for _ in range(moves):
            frame = Frame(self.grid, self.score)
            action = agent.choose_action([frame], frame)
            if action.name in ("ACTION1", "ACTION6"):
                self.grid = self.grid.copy()
                self.grid[self.rng.integers(64), self.rng.integers(64)] = self.rng.integers(16)
            agent.action_counter += 1


def new_agent():
    agent = Action(game_id="test")
    agent.batch_size = 4  # tiny batches keep this fast on a CPU; same code path
    return agent


@pytest.fixture
def losses(monkeypatch):
    """One entry per training step: the type of the scores its loss was computed from, and the loss."""
    seen = []
    real = torch.nn.functional.binary_cross_entropy_with_logits

    def spy(logits, targets, *args, **kwargs):
        out = real(logits, targets, *args, **kwargs)
        seen.append((logits.dtype, float(out.detach())))  # read now, never later
        return out

    monkeypatch.setattr(torch.nn.functional, "binary_cross_entropy_with_logits", spy)
    return seen


def test_switch_off_never_enters_the_float16_step(monkeypatch, losses):
    monkeypatch.delenv("OPT_FP16", raising=False)

    def never(*args, **kwargs):
        raise AssertionError("the float16 step ran although OPT_FP16 is off")

    monkeypatch.setattr(train_math, "train_step", never)
    agent = new_agent()
    Game().play(agent, 40)
    assert len(losses) >= 3, "too few training steps ran for this to mean anything"
    assert all(dtype == torch.float32 for dtype, _ in losses)
    assert not hasattr(agent.optimizer, "goose_scaler")


def test_switch_on_trains_in_float16(monkeypatch, losses):
    monkeypatch.setenv("OPT_FP16", "1")
    used = {"scale": 0, "step": 0, "update": 0}  # the gradient scaler's three calls per step
    for name in used:
        def counted(self, *args, _real=getattr(torch.amp.GradScaler, name), _name=name, **kwargs):
            used[_name] += 1
            return _real(self, *args, **kwargs)
        monkeypatch.setattr(torch.amp.GradScaler, name, counted)
    agent, game = new_agent(), Game()
    game.play(agent, 1)  # the first move builds the model
    start = [p.detach().clone() for p in agent.action_model.parameters()]
    game.play(agent, 59)

    assert len(losses) >= 5, "too few training steps ran for this to mean anything"
    assert all(dtype == torch.float16 for dtype, _ in losses), "a training step ran in 32-bit"
    assert all(math.isfinite(value) for _, value in losses)
    assert used == dict.fromkeys(used, len(losses)), "a training step went around the gradient scaler"
    scale = agent.optimizer.goose_scaler.get_scale()
    assert 0 < scale < float("inf")
    end = [p.detach() for p in agent.action_model.parameters()]
    assert all(bool(torch.isfinite(p).all()) for p in end)
    assert any(not torch.equal(a, b) for a, b in zip(start, end)), "the weights never changed"


def test_float16_loss_is_the_original_loss_within_rounding(monkeypatch, losses):
    """One model, one batch, the same weights: the original lines first, then the float16 step."""
    monkeypatch.delenv("OPT_FP16", raising=False)
    agent = new_agent()
    agent.train_frequency = 10 ** 9  # play without training: only the memories fill
    Game().play(agent, 30)
    assert len(agent.experience_buffer) >= agent.batch_size
    agent.action_model.eval()  # no dropout, so both passes see the same network
    saved = {name: value.detach().clone() for name, value in agent.action_model.state_dict().items()}

    np.random.seed(7)  # which 4 memories make the batch
    agent._train_action_model()

    agent.action_model.load_state_dict(saved)  # back to the same weights, with a fresh optimizer
    agent.optimizer = torch.optim.Adam(agent.action_model.parameters(), lr=0.0001)
    monkeypatch.setenv("OPT_FP16", "1")
    np.random.seed(7)
    agent._train_action_model()

    (dtype32, loss32), (dtype16, loss16) = losses
    assert (dtype32, dtype16) == (torch.float32, torch.float16)
    assert loss16 == pytest.approx(loss32, abs=2e-3)


def test_a_new_level_starts_with_a_new_scaler(monkeypatch):
    monkeypatch.setenv("OPT_FP16", "1")
    agent, game = new_agent(), Game()
    game.play(agent, 30)
    first = agent.optimizer.goose_scaler
    game.score = 1  # a level-up: the agent builds a new model and a new optimizer
    game.play(agent, 30)
    assert agent.optimizer.goose_scaler is not first


def test_metrics_are_logged_from_the_float16_step(monkeypatch):
    """Timed runs switch the metrics off, so this is the only place those lines run here."""
    monkeypatch.setenv("OPT_FP16", "1")
    logged = {}

    class Writer:
        def add_scalar(self, name, value, step):
            logged[name] = float(value)

    agent, game = new_agent(), Game()
    game.play(agent, 20)  # enough memories for a batch
    agent.log_metrics, agent.writer = True, Writer()
    agent.action_counter = 96  # the agent trains on every 5th move and logs on every 100th
    game.play(agent, 6)

    for name in ("total_loss", "main_loss", "action_confidence", "coord_confidence", "accuracy",
                 "grad_scale"):
        assert math.isfinite(logged[f"Training/{name}"]), name
    assert logged["Training/grad_scale"] > 0


def test_measure_part_finds_the_code_that_reads_the_switch():
    assert "opt/train_math.py" in pairs.readers("OPT_FP16")
