"""bench/d_first_look.py: the script runs, and its channels-last model is the same model.

These check plumbing only. Whether a setting works with CUDA graphs on a real
GPU, and what it gains, is what `make d-first-look` itself reports.
"""
import sys

import torch

from conftest import ROOT

sys.path.insert(0, str(ROOT / "bench"))
import d_first_look as dlook  # noqa: E402


def test_channels_last_model_gives_the_same_outputs():
    cpu = torch.device("cpu")          # on the CPU nothing is compiled: plain modules
    torch.manual_seed(0)
    plain, _ = dlook.build_model((), cpu)
    changed, _ = dlook.build_model(("channels_last",), cpu)
    changed.load_state_dict(plain.state_dict())
    assert list(changed.state_dict()) == list(plain.state_dict())
    screens = dlook.one_hot_screens(3, torch.Generator().manual_seed(0))
    plain.eval()
    changed.eval()
    with torch.no_grad():
        want = plain(screens)
        got = changed(screens.contiguous(memory_format=torch.channels_last))
    assert torch.allclose(got, want, atol=1e-5)


def test_script_runs_in_quick_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(dlook, "OUT_DIR", tmp_path)
    before = torch.backends.cudnn.benchmark
    rows = dlook.main(["--quick", "--in-process", "--variants", "baseline,all"])
    assert torch.backends.cudnn.benchmark == before       # a variant's setting does not leak out
    assert [r["variant"] for r in rows] == ["baseline", "all"]
    assert not rows[0]["error"] and rows[0]["train_ms"] > 0 and rows[0]["guess_us"] > 0
    assert rows[1]["error"] or rows[1]["train_ms"] > 0    # a setting may fail; it must say so
    assert len(list(tmp_path.glob("dlook_*.csv"))) == 1


def test_adam_timing_does_not_read_the_last_gradients_late(monkeypatch):
    """Once the guess has run, the last training step's gradients must not be read any more.

    The compiled model hands out its gradients in memory that it reuses on its next run. On a
    GPU, PyTorch can then refuse to read them ("accessing tensor output of CUDAGraphs that has
    been overwritten"): a Colab T4 did, on Nov 18, when the Adam update was timed after the
    guess. Here every guess spoils the gradients of the training step before it, the way a
    later run of the compiled model may. The model is put on the CPU, where nothing is
    compiled, so this checks the script's own order on any machine."""
    seen = {}
    build_model, train_step, guess = dlook.build_model, dlook.train_step, dlook.guess

    def remembering_build(settings, dev):
        seen["model"], optimizer = build_model(settings, dev)
        return seen["model"], optimizer

    def remembering_train_step(model, *args):
        loss = train_step(model, *args)
        seen["gradients"] = [p.grad for p in model.parameters() if p.grad is not None]
        return loss

    def spoiling_guess(*args):
        scores = guess(*args)
        with torch.no_grad():
            for gradient in seen["gradients"]:
                gradient.fill_(float("nan"))
        return scores

    monkeypatch.setattr(dlook, "build_model", remembering_build)
    monkeypatch.setattr(dlook, "train_step", remembering_train_step)
    monkeypatch.setattr(dlook, "guess", spoiling_guess)
    row = dlook.run_variant("baseline", quick=True, device="cpu")
    assert row["gpu"] == "cpu" and row["adam_ms"] > 0
    assert seen["gradients"] and all(torch.isnan(g).all() for g in seen["gradients"])
    assert all(torch.isfinite(p).all() for p in seen["model"].parameters())   # Adam read good numbers


def test_unknown_variant_is_refused():
    try:
        dlook.main(["--variants", "nonsense"])
    except SystemExit as stop:
        assert "unknown variant" in str(stop)
    else:
        raise AssertionError("an unknown variant was accepted")
