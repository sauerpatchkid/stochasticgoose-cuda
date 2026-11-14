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


def test_unknown_variant_is_refused():
    try:
        dlook.main(["--variants", "nonsense"])
    except SystemExit as stop:
        assert "unknown variant" in str(stop)
    else:
        raise AssertionError("an unknown variant was accepted")
