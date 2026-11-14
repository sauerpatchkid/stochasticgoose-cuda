"""The CUDA compiler plumbing: where `make env` looks for nvcc, and the checks
`make toolchain` makes on what it downloads. No GPU, no network, no nvcc needed.
"""
import io
import os
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "tools"))
import env_report  # noqa: E402
import get_nvcc  # noqa: E402


def fake_nvcc(home, release="12.8", build="12.8.93"):
    """A stand-in nvcc under `home` that prints the real one's version text."""
    nvcc = home / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("#!/bin/sh\n"
                    'echo "nvcc: NVIDIA (R) Cuda compiler driver"\n'
                    f'echo "Cuda compilation tools, release {release}, V{build}"\n')
    nvcc.chmod(0o755)
    return nvcc


@pytest.fixture
def repo(monkeypatch, tmp_path):
    """An empty stand-in repo, with no CUDA_HOME and no system-wide toolkit."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(env_report, "ROOT", root)
    monkeypatch.setattr(env_report, "SYSTEM_CUDA", [])
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))
    return root


def test_repo_toolchain_beats_system_and_path(monkeypatch, tmp_path, repo):
    ours = fake_nvcc(repo / ".toolchain" / "cuda-12.8")
    system = fake_nvcc(tmp_path / "system", release="12.4", build="12.4.131")
    on_path = fake_nvcc(tmp_path / "onpath", release="11.8", build="11.8.89")
    monkeypatch.setattr(env_report, "SYSTEM_CUDA", [str(tmp_path / "system")])
    monkeypatch.setenv("PATH", str(on_path.parent))
    assert env_report.find_nvcc() == str(ours)
    assert env_report.nvcc_version(str(ours)) == ("12.8", "12.8.93")
    assert env_report.shown(ours) == os.path.join(".toolchain", "cuda-12.8", "bin", "nvcc")
    ours.unlink()
    assert env_report.find_nvcc() == str(system)
    system.unlink()
    assert env_report.find_nvcc() == str(on_path)


def test_cuda_home_wins(monkeypatch, tmp_path, repo):
    fake_nvcc(repo / ".toolchain" / "cuda-12.8")
    chosen = fake_nvcc(tmp_path / "chosen")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "chosen"))
    assert env_report.find_nvcc() == str(chosen)


def test_no_compiler(repo):
    assert env_report.find_nvcc() is None
    assert env_report.nvcc_version(None) == (None, None)


def test_pinned_packages_are_well_formed():
    names = [name for _, name, _, _ in get_nvcc.PACKAGES]
    assert len(names) == len(set(names)) == 11
    for subdir, name, size, sha in get_nvcc.PACKAGES:
        assert subdir in ("linux-64", "noarch") and name.endswith(".conda")
        assert size > 0 and len(sha) == 64 and int(sha, 16) > 0
    assert "cuda-nvcc-tools-12.8.93-0.conda" in names


def test_download_with_wrong_checksum_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(get_nvcc.urllib.request, "urlopen",
                        lambda url, timeout=None: io.BytesIO(b"not the real package"))
    subdir, name, size, sha = get_nvcc.PACKAGES[0]
    with pytest.raises(SystemExit) as stop:
        get_nvcc.fetch(subdir, name, size, sha, tmp_path)
    assert "pinned checksum" in str(stop.value)
    assert not (tmp_path / name).exists()
