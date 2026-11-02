"""The Section 1 measurement scripts, run end to end on the fake game.

They check the scripts work (files written, fields filled), not the numbers.
"""
import csv
import json
import sys

import numpy as np

import fakegame
import run_local
from conftest import ROOT

sys.path.insert(0, str(ROOT / "bench"))
import e2e  # noqa: E402
import reference  # noqa: E402
import report  # noqa: E402

FAKE = [sys.executable, str(ROOT / "tests" / "fake_runner.py")]


def test_e2e_and_report(monkeypatch, tmp_path):
    monkeypatch.setattr(e2e, "RUNNER", FAKE + ["run_local.py"])
    monkeypatch.setattr(e2e, "OUT_DIR", tmp_path)
    monkeypatch.setenv("PROF_WARMUP", "4")
    for argv in (["--repeats", "2", "--moves", "12"],
                 ["--repeats", "1", "--moves", "12", "--stages"]):
        monkeypatch.setattr(sys, "argv", ["e2e.py", "--game", "fake"] + argv)
        e2e.main()
    rows = list(csv.DictReader(open(next(tmp_path.glob("e2e_baseline_fake_*.csv")))))
    assert len(rows) == 2 and float(rows[0]["steady_moves_per_s"]) > 0
    stages = json.loads(next(tmp_path.glob("stages_baseline_fake_*_r1.json")).read_text())
    assert "model_guess" in stages["stages"]["stages"]

    monkeypatch.setattr(report, "BENCH", tmp_path)
    monkeypatch.setattr(report, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(sys, "argv", ["report.py", "--name", "test-report"])
    report.main()
    text = (tmp_path / "docs" / "test-report.md").read_text()
    assert "moves/s" in text and "Ceiling" in text
    assert (tmp_path / "docs" / "test-report-stages.png").stat().st_size > 0


def test_reference_capture(monkeypatch, tmp_path):
    fakegame.install(monkeypatch, run_local)
    monkeypatch.setattr(reference, "REF_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["reference.py", "capture", "--moves", "12"])
    reference.main()
    ref = np.load(tmp_path / "baseline_v0.npz")
    assert ref["screens"].shape == (24, 64, 64)
    assert ref["onehot"].shape[1:] == (16, 64, 64)
    # the saved one-hot must decode back to the saved screens
    assert (ref["onehot"].argmax(axis=1) == ref["screens"][ref["onehot_index"]]).all()
    p = ref["score_p"]
    assert np.allclose(p.sum(axis=1), 1, atol=1e-4)


def test_det_check(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(reference, "DET_RUNNER", FAKE + ["bench/det_trace.py"])
    monkeypatch.setattr(reference, "REF_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["reference.py", "det", "--game", "fake",
                                      "--det-moves", "60"])
    reference.main()
    out = capsys.readouterr().out
    assert "REPEATABLE" in out
