"""The Section 1 measurement scripts, run end to end on the fake game.

They check the scripts work (files written, fields filled), not the numbers.
"""
import csv
import json
import sys

import numpy as np
import pytest

import fakegame
import run_local
from conftest import ROOT

sys.path.insert(0, str(ROOT / "bench"))
import e2e  # noqa: E402
import reference  # noqa: E402
import report  # noqa: E402

FAKE = [sys.executable, str(ROOT / "tests" / "fake_runner.py")]


SESSION = "20261118-2300-abcd"
# What run_local.py's SUMMARY line holds, for tests that need rows but no game.
SUMMARY = {"moves": 12, "warmup_moves": 4, "steady_moves_per_s": 50.0, "one_time_s": 1.0,
           "startup_s": 1.1, "total_s": 1.3, "moves_per_s": 9.2, "clock_drift_pct": 0.0,
           "gpu": "cpu", "torch": "2.8.0", "git_commit": "abc1234", "git_dirty": False,
           "switches": {}, "stages": None}


def run_e2e(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["e2e.py", "--game", "fake", "--moves", "12", *argv])
    e2e.main()


def write_record(monkeypatch, tmp_path, name="test-report"):
    monkeypatch.setattr(report, "BENCH", tmp_path)
    monkeypatch.setattr(report, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(report, "ENV_PATH", tmp_path / "env.json")
    monkeypatch.setattr(sys, "argv", ["report.py", "--name", name])
    report.main()
    return (tmp_path / "docs" / f"{name}.md").read_text()


def test_e2e_and_report(monkeypatch, tmp_path):
    monkeypatch.setattr(e2e, "RUNNER", FAKE + ["run_local.py"])
    monkeypatch.setattr(e2e, "OUT_DIR", tmp_path)
    monkeypatch.setenv("PROF_WARMUP", "4")
    monkeypatch.setenv("SG_SESSION", SESSION)
    # the T4 baseline's order: a throwaway run, the timed runs, one profiled run
    run_e2e(monkeypatch, "--repeats", "1", "--label", "throwaway")
    run_e2e(monkeypatch, "--repeats", "2")
    run_e2e(monkeypatch, "--repeats", "1", "--stages")
    rows = list(csv.DictReader(open(next(tmp_path.glob("e2e_baseline_fake_*.csv")))))
    assert len(rows) == 2 and float(rows[0]["steady_moves_per_s"]) > 0
    # every row says where it ran
    assert {r["session"] for r in rows} == {SESSION}
    assert all(r["cpu_threads"] and r["ram_gib"] and "gpu" in r and "driver" in r for r in rows)
    stages = json.loads(next(tmp_path.glob("stages_baseline_fake_*_r1.json")).read_text())
    assert "model_guess" in stages["stages"]["stages"]

    text = write_record(monkeypatch, tmp_path)
    # (the fake game runs on whatever GPU the machine has, so nothing here may depend on it)
    assert f"| `{SESSION}` | {rows[0]['gpu']} |" in text     # its row in the sessions table
    assert "Noise floor" in text and f"## Session `{SESSION}`" in text
    assert "| throwaway (not counted) |" in text and "| profiled (stage timers on, slower) |" in text
    assert "Ceiling" in text
    raw = sorted(p.name.split("_")[0] for p in (tmp_path / "docs" / "test-report" / SESSION).iterdir())
    assert raw == ["e2e", "e2e", "stages", "stages"]         # timed, throwaway, profiled + its stages
    assert (tmp_path / "docs" / "test-report-stages.png").stat().st_size > 0


def test_e2e_keeps_the_rows_of_finished_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(e2e, "OUT_DIR", tmp_path)
    calls = []

    def second_run_fails(args, log):
        calls.append(args)
        if len(calls) == 2:
            sys.exit("run failed (exit 1)")
        return dict(SUMMARY)

    monkeypatch.setattr(e2e, "run_once", second_run_fails)
    with pytest.raises(SystemExit):
        run_e2e(monkeypatch, "--repeats", "3")
    rows = list(csv.DictReader(open(next(tmp_path.glob("e2e_baseline_fake_*.csv")))))
    assert [r["repeat"] for r in rows] == ["1"]


def test_record_gives_each_session_its_own_row(monkeypatch, tmp_path):
    monkeypatch.setattr(e2e, "OUT_DIR", tmp_path)
    for session, gpu, speeds in (("20261118-2300-aaaa", "Tesla T4", [20.0, 19.0, 19.5]),
                                 ("20261119-0100-bbbb", "cpu", [30.0, 31.0])):
        monkeypatch.setenv("SG_SESSION", session)
        feed = iter(speeds)
        monkeypatch.setattr(e2e, "run_once",
                            lambda args, log: dict(SUMMARY, gpu=gpu, steady_moves_per_s=next(feed)))
        run_e2e(monkeypatch, "--repeats", str(len(speeds)))
        text = write_record(monkeypatch, tmp_path)
    rows = [line for line in text.splitlines() if line.startswith("| `2026111")]
    assert rows[0].startswith("| `20261118-2300-aaaa` |")
    assert "**19.5 moves/s** | 19.0–20.0 | 1.053 (5.3%) |" in rows[0]
    assert "**30.5 moves/s** | 30.0–31.0 | 1.033 (3.3%) |" in rows[1]
    # the details are the newest session's only, and nothing compares the two
    assert "## Session `20261119-0100-bbbb`" in text and "## Session `20261118-2300-aaaa`" not in text
    assert "Not measured in this session" in text            # no profiled run in either
    # a session that was not on a T4 is named, to be kept apart; the T4 one is not
    assert "**Not a Tesla T4:** `20261119-0100-bbbb` (cpu)." in text
    assert "`20261118-2300-aaaa` (" not in text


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
