"""bench/levels.py, the level check: levels from the agent's own lines, one CSV row
per run, and the verdict of the switch-on runs against two sets of switch-off runs.

The runs here play the fake games "fakelevels" and "fakewin" (tests/fakegame.py),
which complete a level every few moves, through tests/fake_runner.py. Nothing here
needs a GPU.
"""
import csv
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "bench"))
import levels  # noqa: E402


def test_parse_reads_levels_and_when_they_came():
    found = levels.parse([
        "[run_local] agent=goose game=ft09 seed=1 (env) cap=100 device=cuda",
        "Score changed from -1 to 0 at action 0",
        "Score changed from 0 to 1 at action 40",
        "Score changed from 1 to 3 at action 75",       # two levels at once: both get the action
        "[run_local] done: 100 actions in 12.5s (8.0 act/s)",
        'SUMMARY {"gpu": "Tesla T4", "torch": "2.8.0"}',
    ])
    assert found["levels"] == 3
    assert found["level_ups"] == [(1, 40), (2, 75), (3, 75)]
    assert (found["actions"], found["seconds"], found["won"]) == (100, 12.5, False)
    assert found["summary"]["gpu"] == "Tesla T4"


def test_parse_counts_the_last_level_of_a_won_game():
    # What run_local.py prints when a three-level game is won: the engine raises the score to 3
    # and sets WIN in one step, and the loop stops before the agent prints that last change.
    found = levels.parse(["Score changed from -1 to 0 at action 0",
                          "Score changed from 0 to 1 at action 40",
                          "Score changed from 1 to 2 at action 75",
                          "[run_local] is_done at 80 (state=WIN)",
                          "[run_local] done: 80 actions in 12.5s (6.4 act/s)"])
    assert found["levels"] == 3
    assert found["level_ups"] == [(1, 40), (2, 75), (3, 80)]
    assert (found["actions"], found["won"]) == (80, True)


def test_parse_keeps_the_highest_score_when_a_reset_lowers_it():
    found = levels.parse(["Score changed from -1 to 0 at action 0",
                          "Score changed from 0 to 2 at action 10",
                          "Score changed from 2 to 0 at action 30",
                          "Score changed from 0 to 1 at action 50",
                          "[run_local] done: 60 actions in 1.0s (60.0 act/s)"])
    assert found["levels"] == 2 and found["level_ups"] == [(1, 10), (2, 10)]
    assert found["won"] is False


def test_parse_without_a_done_line_has_no_actions():
    assert levels.parse(["Score changed from -1 to 0 at action 0"])["actions"] is None


def fake_runner(monkeypatch):
    monkeypatch.setattr(levels, "RUNNER", [sys.executable, str(ROOT / "tests" / "fake_runner.py"),
                                           "run_local.py"])


def test_run_writes_one_row_per_game_and_seed(monkeypatch, tmp_path):
    fake_runner(monkeypatch)
    monkeypatch.setenv("OPT_SOMETHING", "1")    # a switch left on in the caller's shell is not passed on
    out = tmp_path / "off.csv"
    levels.main(["run", "--name", "off", "--games", "fakelevels,fake", "--seeds", "0,1",
                 "--moves", "12", "--out", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert [(r["game"], r["seed"]) for r in rows] == [("fakelevels", "0"), ("fakelevels", "1"),
                                                      ("fake", "0"), ("fake", "1")]
    assert all(r["switches"] == "none" and r["actions"] == "12" for r in rows)
    assert all(r["code"] in ("", rows[0]["code"]) for r in rows)   # one id for all, or none if uncommitted
    fake = {r["seed"]: r for r in rows if r["game"] == "fakelevels"}
    assert int(fake["0"]["levels"]) >= 1 and fake["0"]["level_ups"].startswith("1@")
    assert all(r["levels"] == "0" for r in rows if r["game"] == "fake")
    assert "OPT_SOMETHING" not in out.with_suffix(".log").read_text()
    assert "switches: none" in out.with_suffix(".log").read_text()


def _tiny_runner(monkeypatch):
    """A stand-in for run_local.py that needs no model: the game "bad" fails, every other game
    completes one level."""
    script = ("import sys\n"
              "if '--game=bad' in sys.argv:\n"
              "    print('Traceback: this game does not start'); sys.exit(1)\n"
              "print('Score changed from -1 to 0 at action 0')\n"
              "print('Score changed from 0 to 1 at action 3')\n"
              "print('[run_local] done: 5 actions in 0.1s (50.0 act/s)')\n")
    monkeypatch.setattr(levels, "RUNNER", [sys.executable, "-c", script])


def test_a_failed_run_stops_the_set(monkeypatch, tmp_path):
    _tiny_runner(monkeypatch)
    out = tmp_path / "set.csv"
    with pytest.raises(SystemExit) as stopped:
        levels.main(["run", "--name", "set", "--games", "good,bad,later", "--seeds", "0",
                     "--moves", "5", "--out", str(out)])
    assert "run failed: bad, seed 0" in str(stopped.value)
    assert [r["game"] for r in csv.DictReader(open(out))] == ["good"]    # the finished run's row is kept


def test_keep_going_plays_the_other_runs_and_names_the_failed_one(monkeypatch, tmp_path, capsys):
    _tiny_runner(monkeypatch)
    out = tmp_path / "size.csv"
    code = levels.main(["run", "--name", "size", "--games", "good,bad,later", "--seeds", "0",
                        "--moves", "5", "--out", str(out), "--keep-going"])
    assert code == 4
    assert [(r["game"], r["levels"]) for r in csv.DictReader(open(out))] == [("good", "1"), ("later", "1")]
    printed = capsys.readouterr().out
    assert "bad seed 0: FAILED" in printed and "1 run(s) failed and have no row" in printed


def test_run_counts_the_last_level_of_a_won_game(monkeypatch, tmp_path):
    # "fakewin" is won when its second level is completed, at move 10. The agent prints only the
    # first level; the row must still say two.
    fake_runner(monkeypatch)
    out = tmp_path / "won.csv"
    assert levels.main(["run", "--name", "won", "--games", "fakewin", "--seeds", "0", "--moves", "40",
                        "--out", str(out)]) == 0
    row = list(csv.DictReader(open(out)))[0]
    assert (row["levels"], row["level_ups"], row["won"], row["actions"]) == ("2", "1@5 2@10", "1", "10")
    assert "Score changed from 1 to 2" not in out.with_suffix(".log").read_text()


def test_run_refuses_a_switch_that_isnt_one(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        levels.main(["run", "--name", "x", "--games", "fake", "--seeds", "0", "--moves", "5",
                     "--switch", "rm -rf", "--out", str(tmp_path / "x.csv")])


def write(path, rows, switches="none"):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=levels.COLUMNS)
        w.writeheader()
        for game, seed, n in rows:
            w.writerow({"name": path.stem, "game": game, "seed": seed, "moves": 100,
                        "switches": switches, "levels": n})
    return str(path)


def test_verdict_passes_at_the_lower_off_total_and_fails_below_it(tmp_path, capsys):
    a = write(tmp_path / "a.csv", [("ft09", 0, 2), ("ft09", 1, 1)])
    b = write(tmp_path / "b.csv", [("ft09", 0, 1), ("ft09", 1, 1)])
    same = write(tmp_path / "on2.csv", [("ft09", 0, 0), ("ft09", 1, 2)], "OPT_FP16")
    fewer = write(tmp_path / "on1.csv", [("ft09", 0, 1), ("ft09", 1, 0)], "OPT_FP16")
    assert levels.main(["verdict", "--off", a, "--off", b, "--on", same]) == 0
    assert "LEVEL CHECK PASSED" in capsys.readouterr().out
    assert levels.main(["verdict", "--off", a, "--off", b, "--on", fewer]) == 3
    assert "LEVEL CHECK FAILED" in capsys.readouterr().out


def test_verdict_refuses_files_that_dont_match(tmp_path, capsys):
    a = write(tmp_path / "a.csv", [("ft09", 0, 1)])
    b = write(tmp_path / "b.csv", [("ft09", 0, 1)])
    other_seed = write(tmp_path / "on.csv", [("ft09", 1, 1)], "OPT_FP16")
    switched_off = write(tmp_path / "b2.csv", [("ft09", 0, 1)], "OPT_FP16")
    assert levels.main(["verdict", "--off", a, "--off", b, "--on", other_seed]) == 2
    assert levels.main(["verdict", "--off", a, "--off", switched_off, "--on", a]) == 2
    assert "NOT JUDGED" in capsys.readouterr().out
