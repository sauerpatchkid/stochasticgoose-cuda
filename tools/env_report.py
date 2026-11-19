#!/usr/bin/env python3
"""Record the setup every reported number depends on (plan Section 1.6).

Prints the GPU, driver, CPU, RAM, CUDA, PyTorch, WSL and package versions,
which nvcc it found and this machine's session id, flags the mismatches that
break CUDA work, and saves everything to results/env.json so a results table
can say exactly what produced it.

    uv run python tools/env_report.py

The session id names one stretch of a machine's life: it is made the first
time it is asked for and kept in the temp folder until the machine restarts.
On Colab that is one runtime. Speed-ups are only worked out inside one session.
"""
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["torch", "numpy", "xxhash", "arc-agi", "arcengine", "tensorboard", "pydantic"]
# Where a system-wide CUDA toolkit puts itself (apt's cuda-toolkit-12-8, Colab).
SYSTEM_CUDA = ["/usr/local/cuda-12.8", "/usr/local/cuda"]
SESSION_FILE = Path(tempfile.gettempdir()) / "stochasticgoose-session"
MEMINFO = Path("/proc/meminfo")
CPUINFO = Path("/proc/cpuinfo")


def run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=ROOT)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def session_id():
    """This machine's session id, e.g. 20261119-0012-a3f9: the UTC time it was made, then 4 random hex digits.

    SG_SESSION wins if it is set. Otherwise the id is read from the temp folder,
    or made and saved there the first time, so every run until the machine
    restarts carries the same one.
    """
    if os.environ.get("SG_SESSION"):
        return os.environ["SG_SESSION"]
    try:
        saved = SESSION_FILE.read_text().strip()
        if saved:
            return saved
    except OSError:
        pass
    sid = time.strftime("%Y%m%d-%H%M", time.gmtime()) + "-" + secrets.token_hex(2)
    try:
        SESSION_FILE.write_text(sid + "\n")
    except OSError:
        pass
    return sid


def cpu_model():
    try:
        for line in CPUINFO.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def ram_gib():
    """Total RAM in GiB, one decimal."""
    try:
        for line in MEMINFO.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 ** 2, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def gpu_driver():
    text = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    return text.splitlines()[0].strip() if text else None


def machine():
    """What every results row records about where it ran, besides the GPU's name."""
    return {"session": session_id(), "driver": gpu_driver(), "cpu": cpu_model(),
            "cpu_threads": os.cpu_count(), "ram_gib": ram_gib()}


def find_nvcc():
    """Path of the CUDA compiler our kernels are built with, or None.

    Looked for in this order: $CUDA_HOME if it is set, the repo's own copy from
    `make toolchain` (.toolchain/cuda-12.8), a system-wide toolkit, and last
    whatever `nvcc` is on PATH. The Makefile's CUDA_HOME uses the same order.
    """
    homes = [os.environ["CUDA_HOME"]] if os.environ.get("CUDA_HOME") else []
    homes += [ROOT / ".toolchain" / "cuda-12.8"] + SYSTEM_CUDA
    for home in homes:
        nvcc = Path(home) / "bin" / "nvcc"
        if nvcc.is_file() and os.access(nvcc, os.X_OK):
            return str(nvcc)
    return shutil.which("nvcc")


def nvcc_version(nvcc):
    """(CUDA release, exact build) of `nvcc`, e.g. ("12.8", "12.8.93"); None for unknown."""
    text = (run([nvcc, "--version"]) or "") if nvcc else ""
    release = re.search(r"release (\d+\.\d+)", text)
    build = re.search(r"\bV(\d+(?:\.\d+)+)", text)
    return (release.group(1) if release else None, build.group(1) if build else None)


def shown(path):
    """`path` relative to the repo when it is inside it, so no home folder is recorded."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def has_kernels_for(arch_list, major, minor):
    """True if the build has SASS that runs on this GPU (same major, minor <= ours)."""
    for arch in arch_list:
        if arch.startswith("sm_"):
            digits = arch[3:]
            if int(digits[:-1]) == major and int(digits[-1]) <= minor:
                return True
    return False


def main():
    import torch

    nvcc = find_nvcc()
    nvcc_release, nvcc_build = nvcc_version(nvcc)
    info = {
        "session": session_id(),
        "cpu": cpu_model(),
        "cpu_threads": os.cpu_count(),
        "ram_gib": ram_gib(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "wsl": "microsoft" in platform.release().lower(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "nvcc": nvcc_release,
        "nvcc_build": nvcc_build,
        "nvcc_path": shown(nvcc) if nvcc else None,
        "nvidia_smi": run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                           "--format=csv,noheader"]),
        "git_commit": run(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
    }
    warnings = []
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        info["gpu"] = torch.cuda.get_device_name(0)
        info["compute_capability"] = f"{major}.{minor}"
        info["torch_arch_list"] = torch.cuda.get_arch_list()
        if not has_kernels_for(info["torch_arch_list"], major, minor):
            warnings.append(f"This PyTorch build has no kernels for compute capability "
                            f"{major}.{minor}.")
    else:
        warnings.append("PyTorch sees no CUDA GPU, so the agent will run on the CPU.")
    if nvcc is None:
        warnings.append("No nvcc found. Our kernels need it: run `make toolchain` "
                        "(README, \"CUDA compiler\").")
    if info["nvcc"] and info["torch_cuda"] and \
            info["nvcc"].split(".")[0] != info["torch_cuda"].split(".")[0]:
        warnings.append(f"nvcc is CUDA {info['nvcc']} but PyTorch was built with CUDA "
                        f"{info['torch_cuda']}; extension builds will fail until they match.")
    for pkg in PACKAGES:
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = None

    for key, value in info.items():
        print(f"{key:>20}: {value}")
    for warning in warnings:
        print(f"WARNING: {warning}")

    out = ROOT / "results" / "env.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(info, indent=2) + "\n")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
