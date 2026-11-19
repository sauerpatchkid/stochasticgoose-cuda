"""What tools/env_report.py records about the machine: the session id, the CPU and the RAM."""
import re
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "tools"))
import env_report  # noqa: E402


def test_session_id_is_made_once_and_kept(monkeypatch, tmp_path):
    monkeypatch.delenv("SG_SESSION", raising=False)
    monkeypatch.setattr(env_report, "SESSION_FILE", tmp_path / "session")
    first = env_report.session_id()
    assert re.fullmatch(r"\d{8}-\d{4}-[0-9a-f]{4}", first)
    assert env_report.session_id() == first          # the same until the machine restarts
    assert (tmp_path / "session").read_text().strip() == first
    (tmp_path / "session").unlink()                   # a restart empties the temp folder
    second = env_report.session_id()                  # so the next session gets an id of its own
    assert (tmp_path / "session").read_text().strip() == second
    monkeypatch.setenv("SG_SESSION", "given")
    assert env_report.session_id() == "given"


def test_session_id_without_a_writable_temp_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("SG_SESSION", raising=False)
    monkeypatch.setattr(env_report, "SESSION_FILE", tmp_path / "missing-folder" / "session")
    assert re.fullmatch(r"\d{8}-\d{4}-[0-9a-f]{4}", env_report.session_id())


def test_cpu_and_ram(monkeypatch, tmp_path):
    (tmp_path / "meminfo").write_text("MemTotal:       13290452 kB\nMemFree:         100 kB\n")
    (tmp_path / "cpuinfo").write_text("processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.00GHz\n")
    monkeypatch.setattr(env_report, "MEMINFO", tmp_path / "meminfo")
    monkeypatch.setattr(env_report, "CPUINFO", tmp_path / "cpuinfo")
    assert env_report.ram_gib() == 12.7                # 13,290,452 kB
    assert env_report.cpu_model() == "Intel(R) Xeon(R) CPU @ 2.00GHz"
    monkeypatch.setattr(env_report, "MEMINFO", tmp_path / "missing")
    monkeypatch.setattr(env_report, "CPUINFO", tmp_path / "missing")
    assert env_report.ram_gib() is None and env_report.cpu_model() is None


def test_machine_names_every_field_a_row_needs():
    assert set(env_report.machine()) == {"session", "driver", "cpu", "cpu_threads", "ram_gib"}
    assert env_report.machine()["session"] == "test-session"
