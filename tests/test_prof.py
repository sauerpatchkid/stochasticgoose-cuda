"""Stage timers (prof.py) and the run summary (bench_summary.py)."""
import json
import sys

import fakegame
import run_local
from prof import PROF, StageTimer


def test_timer_off_is_a_no_op():
    t = StageTimer()
    t.configure(timing=False)
    t.tic("x")
    t.toc("x")
    t.move_done()
    assert t.summary() == {} and t.moves == 0


def test_timer_skips_warmup_moves():
    t = StageTimer()
    t.configure(timing=True, warmup=2)
    for _ in range(5):
        t.tic("a")
        t.toc("a")
        t.move_done()
    s = t.summary()
    assert s["window_moves"] == 3
    assert s["stages"]["a"]["calls"] == 3


def test_run_local_reports_steady_speed_and_stages(monkeypatch, capsys):
    """The whole run_local.py loop on the fake game: SUMMARY line and stages."""
    fakegame.install(monkeypatch, run_local)
    monkeypatch.setattr(sys, "argv", ["run_local.py", "--game", "fake", "--offline"])
    monkeypatch.setenv("EVAL_MAX_ACTIONS", "30")
    PROF.configure(timing=True, warmup=10)
    try:
        run_local.main()
    finally:
        PROF.configure()  # switches back off for the other tests
    out = capsys.readouterr().out
    line = [l for l in out.splitlines() if l.startswith("SUMMARY ")][-1]
    s = json.loads(line[len("SUMMARY "):])
    assert s["moves"] == 30 and s["steady_moves"] == 20
    assert s["steady_moves_per_s"] > 0
    stages = s["stages"]["stages"]
    for name in ("game_step", "model_guess", "move_pick", "copy_out", "hash"):
        assert name in stages, name
