"""D, the training math (opt/train_math.py), on whatever device this machine has.

Nothing here times anything. The checks for the float16 training step (OPT_FP16):

  - with the switch off, the agent never enters opt/train_math.py;
  - with it on, every training step runs there, in float16 and with a gradient
    scaler, and leaves the weights changed and finite;
  - the float16 step computes the same loss as the original lines, to within
    16-bit rounding;
  - a new level's new optimizer gets a new scaler;
  - with metrics on, the float16 step logs what the original lines log, plus its scale;
  - `make measure-part` finds the code that reads the switch.

And for the three settings that are put on when the model is built (OPT_CHANNELS_LAST,
OPT_CUDNN_BENCHMARK, OPT_FUSED_ADAM):

  - with every switch off, nothing touches the model or the optimizer the agent built;
  - channels-last: the same weights give the same scores as the plain layout, and
    training keeps the layout and leaves the weights changed and finite;
  - fused Adam: the agent's optimizer with the agent's settings, fused, on the same
    weights; from the same gradients it makes the same update as the original;
  - cuDNN autotuning: on with its switch, and with no other;
  - all four switches together train in float16, and a new level gets the settings again;
  - `make measure-part` finds the code that reads each switch.

The agent picks its own device, as in a real run. No test names one.
"""
import math
import sys

import numpy as np
import pytest
import torch

import run_local  # noqa: F401  installs the minimal `agents` package
from action import Action, ActionModel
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


# --- The three settings that are put on when the model is built ---------------

BUILD_SETTINGS = ("OPT_CHANNELS_LAST", "OPT_CUDNN_BENCHMARK", "OPT_FUSED_ADAM")


def plain(model):
    """The agent's model itself: on a GPU the agent wraps it with torch.compile."""
    return getattr(model, "_orig_mod", model)


def is_channels_last(model):
    """Are the convolutions' weights in the channels-last layout? (3x3 kernels: the layouts differ.)"""
    return plain(model).conv1.weight.is_contiguous(memory_format=torch.channels_last)


def weights_of(model):
    return [p.detach().clone() for p in model.parameters()]


@pytest.fixture
def autotuning_off(monkeypatch):
    """cuDNN's autotuning is one flag for the whole process: start with it off, and put it back."""
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)


def test_settings_off_never_touch_what_the_agent_built(monkeypatch, autotuning_off):
    for name in BUILD_SETTINGS:
        monkeypatch.delenv(name, raising=False)

    def never(agent):
        raise AssertionError("a setting was put on although every switch is off")

    monkeypatch.setattr(train_math, "apply_build_settings", never)
    agent = new_agent()
    Game().play(agent, 1)  # the first move builds the model and the optimizer
    assert not is_channels_last(agent.action_model)
    assert isinstance(plain(agent.action_model).action_pool, torch.nn.MaxPool2d)
    assert not agent.optimizer.defaults["fused"]
    assert torch.backends.cudnn.benchmark is False


def test_channels_last_gives_the_same_scores(monkeypatch):
    """The same weights and the same screens, through a plain model and through the agent's."""
    monkeypatch.setenv("OPT_CHANNELS_LAST", "1")
    agent = new_agent()
    Game().play(agent, 1)
    assert is_channels_last(agent.action_model)

    reference = ActionModel(input_channels=16, grid_size=64).to(agent.device)
    reference.load_state_dict(plain(agent.action_model).state_dict())
    assert not is_channels_last(reference)
    agent.action_model.eval()  # no dropout, so both see the same network
    reference.eval()
    colors = torch.randint(0, 16, (3, 64, 64), generator=torch.Generator().manual_seed(3))
    # .contiguous(): the plain layout, as the agent builds its screens (a permuted tensor is not)
    screens = torch.nn.functional.one_hot(colors, 16).permute(0, 3, 1, 2).float().contiguous().to(agent.device)
    with torch.no_grad():
        ours = agent.action_model(screens).float().cpu()  # copied at once, never read later
        theirs = reference(screens).float().cpu()
    assert ours.shape == theirs.shape == (3, 5 + 64 * 64)
    assert torch.allclose(ours, theirs, atol=1e-3), float((ours - theirs).abs().max())


def test_channels_last_trains_and_keeps_its_layout(monkeypatch, losses):
    monkeypatch.setenv("OPT_CHANNELS_LAST", "1")
    agent, game = new_agent(), Game()
    game.play(agent, 1)
    start = weights_of(agent.action_model)
    game.play(agent, 29)

    assert len(losses) >= 3, "too few training steps ran for this to mean anything"
    assert all(dtype == torch.float32 for dtype, _ in losses), "only OPT_FP16 changes the number format"
    assert all(math.isfinite(value) for _, value in losses)
    end = weights_of(agent.action_model)
    assert all(bool(torch.isfinite(p).all()) for p in end)
    assert any(not torch.equal(a, b) for a, b in zip(start, end)), "the weights never changed"
    assert is_channels_last(agent.action_model), "training put the weights back in the plain layout"


def test_fused_adam_is_the_agents_optimizer_fused(monkeypatch):
    monkeypatch.setenv("OPT_FUSED_ADAM", "1")
    agent = new_agent()
    Game().play(agent, 1)
    original = torch.optim.Adam(agent.action_model.parameters(), lr=0.0001)  # action.py's own line

    assert type(agent.optimizer) is torch.optim.Adam
    assert agent.optimizer.defaults["fused"] is True
    assert ({k: v for k, v in agent.optimizer.defaults.items() if k != "fused"}
            == {k: v for k, v in original.defaults.items() if k != "fused"})
    ours = [id(p) for group in agent.optimizer.param_groups for p in group["params"]]
    assert ours == [id(p) for p in agent.action_model.parameters()], "not the model's own weights"
    assert not is_channels_last(agent.action_model), "another setting came on with it"


def test_fused_adam_makes_the_same_update_as_the_original(monkeypatch):
    """One set of weights and one set of gradients: the agent's Adam first, then the fused one."""
    monkeypatch.delenv("OPT_FUSED_ADAM", raising=False)
    agent = new_agent()
    agent.train_frequency = 10 ** 9  # play without training: only the memories fill
    Game().play(agent, 30)
    assert len(agent.experience_buffer) >= agent.batch_size
    model = agent.action_model
    saved = {name: value.detach().clone() for name, value in model.state_dict().items()}

    agent._train_action_model()  # the original lines: gradients, then the agent's Adam
    grads = [p.grad.detach().clone() for p in model.parameters()]  # copied before anything else runs
    after_original = weights_of(model)

    model.load_state_dict(saved)  # back to the same weights; the fused Adam starts fresh
    for p, grad in zip(model.parameters(), grads):
        p.grad = grad
    monkeypatch.setenv("OPT_FUSED_ADAM", "1")
    train_math.apply_build_settings(agent)
    assert agent.optimizer.defaults["fused"] is True
    agent.optimizer.step()
    after_fused = weights_of(model)

    before = list(saved.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, after_original)), "the weights never changed"
    worst = max(float((a - b).abs().max()) for a, b in zip(after_original, after_fused))
    assert worst <= 1e-6, worst


def test_cudnn_autotuning_comes_on_with_its_switch_and_no_other(monkeypatch, autotuning_off):
    monkeypatch.setenv("OPT_FUSED_ADAM", "1")  # another of the three settings
    Game().play(new_agent(), 1)
    assert torch.backends.cudnn.benchmark is False

    monkeypatch.delenv("OPT_FUSED_ADAM")
    monkeypatch.setenv("OPT_CUDNN_BENCHMARK", "1")
    agent, game = new_agent(), Game()
    game.play(agent, 12)  # the guess and two training steps with autotuning on
    assert torch.backends.cudnn.benchmark is True
    assert all(bool(torch.isfinite(p).all()) for p in agent.action_model.parameters())
    assert not is_channels_last(agent.action_model) and not agent.optimizer.defaults["fused"]


def test_all_four_switches_train_together(monkeypatch, losses, autotuning_off):
    for name in ("OPT_FP16",) + BUILD_SETTINGS:
        monkeypatch.setenv(name, "1")
    agent, game = new_agent(), Game()
    agent.batch_size = 1  # float16 in the channels-last layout is very slow on a CPU; same code path
    game.play(agent, 1)
    first_model, first_optimizer = plain(agent.action_model), agent.optimizer
    start = weights_of(agent.action_model)
    # The agent trains on every 5th move. Three steps: the scaler skips an update whenever a
    # scaled gradient overflows, as it does on the very first step, and halves its factor.
    game.play(agent, 15)

    assert len(losses) >= 3, "too few training steps ran for this to mean anything"
    assert all(dtype == torch.float16 for dtype, _ in losses), "a training step ran in 32-bit"
    assert all(math.isfinite(value) for _, value in losses)
    assert is_channels_last(agent.action_model)
    assert agent.optimizer is first_optimizer and agent.optimizer.defaults["fused"] is True
    assert torch.backends.cudnn.benchmark is True
    assert 0 < agent.optimizer.goose_scaler.get_scale() < float("inf")
    end = weights_of(agent.action_model)
    assert all(bool(torch.isfinite(p).all()) for p in end)
    assert any(not torch.equal(a, b) for a, b in zip(start, end)), "the weights never changed"

    game.score = 1  # a level-up: the agent builds a new model and a new optimizer
    game.play(agent, 1)
    assert plain(agent.action_model) is not first_model and agent.optimizer is not first_optimizer
    assert is_channels_last(agent.action_model), "the new level's model lost the layout"
    assert agent.optimizer.defaults["fused"] is True, "the new level's optimizer is not fused"


def test_measure_part_finds_the_code_that_reads_each_setting():
    for name in BUILD_SETTINGS:
        assert "opt/train_math.py" in pairs.readers(name), name
