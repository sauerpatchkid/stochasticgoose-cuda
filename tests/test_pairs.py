"""bench/pairs.py and its record: one part's off/on pairs inside one session.

No run here plays a game: the runs are stand-ins that return a run's SUMMARY,
so the checks are about the order of the runs, what each setting gets, what is
saved and what the record says. Nothing here depends on the machine's GPU.
"""
import csv
import json
import subprocess
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "bench"))
import e2e  # noqa: E402
import pairs  # noqa: E402
import pairs_report  # noqa: E402

SUMMARY = {"moves": 12, "warmup_moves": 4, "steady_moves_per_s": 20.0, "one_time_s": 1.0,
           "startup_s": 1.1, "total_s": 1.3, "moves_per_s": 9.2, "clock_drift_pct": 0.0,
           "gpu": "Tesla T4", "torch": "2.8.0", "git_commit": "abc1234", "git_dirty": False,
           "switches": {}, "stages": None}
PROFILE = {"window_moves": 8, "moves_per_s": 18.0, "other_ms_per_move": 0.2,
           "stages": {"train_step": {"ms_per_move": 44.0, "share": 0.8},
                      "move_pick": {"ms_per_move": 0.75, "share": 0.014}}}


def fake_runs(monkeypatch, speed_of, fail_at=None):
    """Swap e2e.run_once for a stand-in. Returns the environments the runs were given."""
    envs = []

    def run_once(args, log, base_env=None):
        envs.append(dict(base_env))
        if fail_at and len(envs) == fail_at:
            sys.exit("run failed (exit 1)")
        on = any(k.startswith("OPT_") for k in base_env)
        s = dict(SUMMARY, steady_moves_per_s=speed_of(len(envs), on),
                 switches={k: v for k, v in base_env.items() if k.startswith(("OPT_", "PROF_"))})
        if args.stages:
            stages = json.loads(json.dumps(PROFILE))
            if on:
                stages["stages"]["move_pick"]["ms_per_move"] = 0.25
            s["stages"] = stages
        return s

    monkeypatch.setattr(e2e, "run_once", run_once)
    return envs


def run_pairs(monkeypatch, tmp_path, *argv, read=True):
    monkeypatch.setattr(pairs, "OUT_DIR", tmp_path / "bench")
    monkeypatch.setattr(pairs_report, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(pairs_report, "ENV_PATH", tmp_path / "env.json")
    monkeypatch.setattr(pairs, "code_id", lambda root=None: "c0de123")   # as if all were committed
    if read:   # as if the agent's code read every switch
        monkeypatch.setattr(pairs, "readers", lambda name, root=None: ["opt/some_part.py"])
    monkeypatch.setattr(sys, "argv", ["pairs.py", "--game", "fake", "--moves", "12", *argv])
    pairs.main()


def test_the_runs_and_the_record(monkeypatch, tmp_path):
    monkeypatch.setenv("SG_SESSION", "20261119-1800-aaaa")
    monkeypatch.setenv("OPT_STRAY", "1")     # set in the notebook by mistake: no setting gets it
    # off ~20 moves/s with a small drift over the session, on 5% faster
    envs = fake_runs(monkeypatch, lambda n, on: (20.0 + 0.01 * n) * (1.05 if on else 1.0))
    run_pairs(monkeypatch, tmp_path, "--switch", "OPT_GPU_PICK", "--pairs", "4", "--stages")

    rows = list(csv.DictReader(open(next((tmp_path / "bench").glob("pairs_opt-gpu-pick_fake_*.csv")))))
    order = [(r["arm"], r["pair"], r["profiled"]) for r in rows]
    assert order == [("throwaway", "", "False"),
                     ("off", "1", "False"), ("on", "1", "False"),     # the pairs take turns
                     ("on", "2", "False"), ("off", "2", "False"),
                     ("off", "3", "False"), ("on", "3", "False"),
                     ("on", "4", "False"), ("off", "4", "False"),
                     ("off", "profiled", "True"), ("on", "profiled", "True")]
    # only the 'on' runs get the switch, and nothing else from this process's OPT_* variables
    for (arm, _, _), env in zip(order, envs):
        assert {k: v for k, v in env.items() if k.startswith("OPT_")} == (
            {"OPT_GPU_PICK": "1"} if arm == "on" else {})
    assert {r["session"] for r in rows} == {"20261119-1800-aaaa"}
    assert all(r["read_by"] == "opt/some_part.py" for r in rows)

    text = (tmp_path / "docs" / "opt-gpu-pick.md").read_text()
    assert "**On:** `OPT_GPU_PICK=1`." in text
    row = next(line for line in text.splitlines() if line.startswith("| `20261119-1800-aaaa`"))
    assert "| Tesla T4 |" in row and "| 4 |" in row and row.endswith("| faster |")
    assert "**Does it count?** 1 session on 1 day" in text and "It counts once 3 sessions" in text
    assert "| 1 | off, throwaway (not counted) |" in text
    assert "| 11 | on, profiled (stage timers on, slower) |" in text
    assert "| Move pick (incl. 2 score copies) | 0.750 | 0.250 | -66.7% |" in text
    raw = sorted(p.name.rsplit("_", 2)[-2:][0] if p.suffix == ".json" else p.suffix
                 for p in (tmp_path / "docs" / "opt-gpu-pick" / "20261119-1800-aaaa").iterdir())
    assert raw == [".csv", "off", "on"]       # the runs, and the profiled pair's stage times


def test_rows_of_finished_runs_are_kept(monkeypatch, tmp_path):
    fake_runs(monkeypatch, lambda n, on: 20.0, fail_at=4)
    with pytest.raises(SystemExit):
        run_pairs(monkeypatch, tmp_path, "--switch", "OPT_GPU_PICK")
    rows = list(csv.DictReader(open(next((tmp_path / "bench").glob("pairs_*.csv")))))
    assert [r["arm"] for r in rows] == ["throwaway", "off", "on"]
    assert not (tmp_path / "docs").exists()   # no record from a session that did not finish


def test_a_switch_nothing_reads_is_refused(monkeypatch, tmp_path):
    envs = fake_runs(monkeypatch, lambda n, on: 20.0)
    with pytest.raises(SystemExit, match="Nothing in the agent's code reads OPT_GPU_PIKC"):
        run_pairs(monkeypatch, tmp_path, "--switch", "OPT_GPU_PIKC", read=False)
    with pytest.raises(SystemExit, match="An A/A check needs a switch that nothing reads"):
        run_pairs(monkeypatch, tmp_path, "--switch", "OPT_GPU_PICK", "--aa-check")
    for bad in ("opt_gpu_pick", "OPT_GPU_PICK=0", "GPU_PICK"):
        with pytest.raises(SystemExit):
            run_pairs(monkeypatch, tmp_path, "--switch", bad)
    with pytest.raises(SystemExit, match="at least 3 pairs"):
        run_pairs(monkeypatch, tmp_path, "--switch", "OPT_GPU_PICK", "--pairs", "2")
    run_pairs(monkeypatch, tmp_path, "--switch", "OPT_GPU_PICK", "--check-only")   # passes, runs nothing
    assert envs == []                         # every refusal comes before the first run
    assert not (tmp_path / "bench").exists()


def test_an_aa_check(monkeypatch, tmp_path):
    monkeypatch.setenv("SG_SESSION", "20261119-1800-bbbb")
    fake_runs(monkeypatch, lambda n, on: 20.0 + (0.02 if n % 2 else -0.02))
    run_pairs(monkeypatch, tmp_path, "--switch", "OPT_AA_CHECK", "--aa-check", "--pairs", "3",
              read=False)
    text = (tmp_path / "docs" / "opt-aa-check.md").read_text()
    assert "**This is an A/A check.**" in text
    assert "| no difference shown |" in text and "as it should be for an A/A check" in text
    assert "No profiled pair in this session." in text


def test_readers(tmp_path):
    for rel, text in (("custom_agents/agent.py", 'if env_flag("OPT_GPU_PICK", False):'),
                      ("opt/other.py", "OPT_GPU_PICK_FAST = 1"),        # another name
                      ("tests/test_x.py", "OPT_ONLY_IN_TESTS"),
                      ("bench/y.py", "OPT_ONLY_IN_BENCH"),
                      ("docs/z.py", "OPT_ONLY_IN_DOCS")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text + "\n")
    assert pairs.readers("OPT_GPU_PICK", tmp_path) == ["custom_agents/agent.py"]
    assert pairs.readers("OPT_GPU_PICK_FAST", tmp_path) == ["opt/other.py"]
    for name in ("OPT_ONLY_IN_TESTS", "OPT_ONLY_IN_BENCH", "OPT_ONLY_IN_DOCS", "OPT_GPU"):
        assert pairs.readers(name, tmp_path) == []


def test_names():
    assert pairs.parse_switches(["OPT_B OPT_A=fp16"]) == {"OPT_A": "fp16", "OPT_B": "1"}
    assert pairs.record_name({"OPT_GPU_PICK": "1"}) == "opt-gpu-pick"
    assert pairs.record_name({"OPT_A": "fp16", "OPT_B": "1"}) == "opt-a-fp16+opt-b"


def test_code_id_ignores_records_and_notes(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.com", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "agent.py").write_text("x = 1\n")
    git("add", "-A")
    git("commit", "-qm", "code")
    first = pairs.code_id(tmp_path)
    (tmp_path / "docs" / "results").mkdir(parents=True)
    (tmp_path / "docs" / "results" / "r.md").write_text("a record\n")
    git("add", "-A")
    git("commit", "-qm", "a record")
    assert pairs.code_id(tmp_path) == first   # a new commit, the same code
    (tmp_path / "agent.py").write_text("x = 2\n")
    assert pairs.code_id(tmp_path) is None    # a change that is not committed
    git("commit", "-qam", "new code")
    assert pairs.code_id(tmp_path) not in (None, first)


def write_session(docs, name, session, off, on, gpu="Tesla T4", code="c0de123", read_by="opt/p.py"):
    """A session folder with one pairs CSV, as bench/pairs.py leaves it."""
    folder = docs / name / session
    folder.mkdir(parents=True)
    rows, k = [], 0

    def add(arm, pair, speed):
        nonlocal k
        k += 1
        args = type("A", (), {"game": "ls20", "seed": 0, "stages": False})
        switches = {"OPT_X": "1"} if arm == "on" else {}
        rows.append(e2e.summary_row(dict(SUMMARY, steady_moves_per_s=speed, gpu=gpu, switches=switches),
                                    args, label=name, repeat=k, arm=arm, pair=pair, code=code,
                                    read_by=read_by, session=session, driver="580", cpu="Xeon",
                                    cpu_threads=2, ram_gib=12.7))

    add("throwaway", "", off[0])
    for i, (a, b) in enumerate(zip(off, on), 1):
        for arm, speed in ((("off", a), ("on", b)) if i % 2 else (("on", b), ("off", a))):
            add(arm, str(i), speed)
    with open(folder / f"pairs_{name}_ls20_{session.replace('-', '_')}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pairs.COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_record_counts_sessions_that_agree(tmp_path):
    docs, name = tmp_path / "docs", "opt-x"
    off = [19.00, 19.05, 18.98, 19.02]
    faster = [19.50, 19.55, 19.48, 19.52]
    write_session(docs, name, "20261119-1800-aaaa", off, faster)
    write_session(docs, name, "20261120-1800-bbbb", off, faster)
    write_session(docs, name, "20261120-2000-cccc", off, faster, gpu="cpu")
    text = pairs_report.rebuild(name, docs).read_text()
    assert "| `20261119-1800-aaaa` | Tesla T4 | `c0de123` | 4 | **1.026** (+2.6%) | 1.026–1.026 | 1.004 | faster |" in text
    assert "**Does it count?** 2 sessions on 2 days measured this code (`c0de123`)" in text
    assert "It counts once 3 sessions on different days agree." in text
    assert "**Not a Tesla T4:** `20261120-2000-cccc` (cpu)." in text

    write_session(docs, name, "20261121-1800-dddd", off, faster)
    text = pairs_report.rebuild(name, docs).read_text()
    assert "All show it faster: **the result counts.**" in text

    write_session(docs, name, "20261122-1800-eeee", off, off[1:] + off[:1])   # no difference
    text = pairs_report.rebuild(name, docs).read_text()
    assert "| no difference shown |" in text and "**They disagree** (3 faster, 1 no difference shown)" in text

    write_session(docs, name, "20261123-1800-ffff", off, [18.50, 18.55, 18.48, 18.52], code="0ther00")
    text = pairs_report.rebuild(name, docs).read_text()
    assert "| slower |" in text and "**Does it count?** 1 session on 1 day measured this code (`0ther00`)" in text
    assert "5 older sessions measured other code and do not count for this one." in text
