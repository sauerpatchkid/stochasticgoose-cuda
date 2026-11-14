#!/usr/bin/env python3
"""Put the CUDA 12.8 compiler (nvcc 12.8.93) in one folder, without sudo.

Downloads NVIDIA's own compiler and CUDA-runtime packages from NVIDIA's conda
channel (the files `conda install -c nvidia cuda-nvcc` would fetch), checks each
one against a pinned SHA-256 and unpacks them into DEST. Nothing outside DEST is
touched: no apt, no sudo, no PATH or shell changes. To remove it, delete DEST.

    make toolchain
    uv run --no-project --with zstandard python tools/get_nvcc.py [DEST]

DEST defaults to .toolchain/cuda-12.8 in the repo, which git ignores. About
87 MB to download and 320 MB on disk. The last step compiles a small test
kernel, which needs gcc and g++ (Ubuntu's build-essential).
"""
import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / ".toolchain" / "cuda-12.8"
CHANNEL = "https://conda.anaconda.org/nvidia"
NVCC_RELEASE = "12.8"
# (channel folder, file name, bytes, SHA-256). The hashes equal the ones the
# channel publishes in its repodata.json (checked on 2026-11-14).
PACKAGES = [
    ("linux-64", "cuda-nvcc-tools-12.8.93-0.conda", 25679347,
     "06de41a38e95df52dfa1cfa331b1db12ff72b217b09f00daef3e7562842307de"),
    ("linux-64", "cuda-nvvm-tools-12.8.93-0.conda", 24653477,
     "08965ff982a2b7d986a06c69223a21f5a3b115c059c382455e87a824084ea08f"),
    ("linux-64", "cuda-nvvm-impl-12.8.93-0.conda", 21773749,
     "f000a6f3153b5e25546b576353ac9564caa5c7c63373491103f088bab0f4f794"),
    ("linux-64", "cuda-crt-tools-12.8.93-0.conda", 19216,
     "7b2189252fdb1892cf6ebd14058bf292ec843b261a2d45aa1d8d36d3600a94b4"),
    ("noarch", "cuda-nvcc-dev_linux-64-12.8.93-0.conda", 13247399,
     "e0ad50b1841ad3969aa19a9358aba6a72b85c00f6f5e4abd43d911e23ae9f7df"),
    ("noarch", "cuda-nvvm-dev_linux-64-12.8.93-0.conda", 17304,
     "3b353611e0b895f697142097cd0aa14e1d6aa135ce81676d5e201adfb532287f"),
    ("noarch", "cuda-crt-dev_linux-64-12.8.93-0.conda", 84148,
     "f19a2c2282ff8407af89c79420a1204c54b80884fde8d54135920357abd7572a"),
    ("noarch", "cuda-cudart-dev_linux-64-12.8.90-0.conda", 381830,
     "5c0ff9456d2d0c39041ac7e1e4408508d61413517ba3162c953113b573da9d8e"),
    ("noarch", "cuda-cudart_linux-64-12.8.90-0.conda", 188018,
     "e4bbba74a1a3dc6d2eed22e99eec02c11bd954b19152329618a7486b779b0e6e"),
    ("noarch", "cuda-cudart-static_linux-64-12.8.90-0.conda", 980032,
     "ac6513f0b9790695c715865b2cbc5ddfc670e98c16a8a2e5f46899da24811143"),
    ("noarch", "cuda-driver-dev_linux-64-12.8.90-0.conda", 31649,
     "639177902c15b8e75e8c48fe0ff0a4bb29648b1752a3819711d25a7de9d0078e"),
]
TEST_KERNEL = """\
#include <cuda_runtime.h>
__global__ void check_kernel(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 2.0f * x[i];
}
extern "C" int check_run(float *x, int n) {
    check_kernel<<<(n + 255) / 256, 256>>>(x, n);
    return (int)cudaGetLastError();
}
"""


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(subdir, name, size, sha, folder):
    """Download one package into `folder` (reusing a good copy) and verify it."""
    path = folder / name
    if not (path.exists() and path.stat().st_size == size and sha256_of(path) == sha):
        url = f"{CHANNEL}/{subdir}/{name}"
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, 1 << 20)
        tmp.replace(path)
    got_size, got_sha = path.stat().st_size, sha256_of(path)
    if got_size != size or got_sha != sha:
        path.unlink()
        sys.exit(f"ERROR: {name} does not match its pinned checksum\n"
                 f"  expected {size} bytes, sha256 {sha}\n"
                 f"  got      {got_size} bytes, sha256 {got_sha}\n"
                 "Nothing was unpacked from it. Run the command again; if it repeats, "
                 "stop and report it.")
    print(f"  ok  {name}  ({size / 1e6:.1f} MB)")
    return path


def unpack(conda_file, dest):
    """Unpack the package's payload (pkg-*.tar.zst inside the .conda zip) into dest."""
    import zstandard

    with zipfile.ZipFile(conda_file) as z:
        names = [n for n in z.namelist() if n.startswith("pkg-") and n.endswith(".tar.zst")]
        if len(names) != 1:
            sys.exit(f"ERROR: {conda_file.name}: expected one pkg-*.tar.zst, found {names}")
        raw = z.read(names[0])
    data = zstandard.ZstdDecompressor().decompressobj().decompress(raw)
    root = os.path.realpath(dest)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar.getmembers():
            target = os.path.realpath(os.path.join(root, m.name))
            if not (target == root or target.startswith(root + os.sep)):
                sys.exit(f"ERROR: {conda_file.name}: member {m.name!r} would land outside {dest}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(root, filter="data")
        else:
            tar.extractall(root)


def nvcc_version(dest):
    nvcc = dest / "bin" / "nvcc"
    if not nvcc.exists():
        return None
    out = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "release" in line:
            return line.strip()
    return None


def self_test(dest):
    """Compile a small kernel into a shared library the way the project will."""
    with tempfile.TemporaryDirectory(prefix="nvcc_check_") as tmp:
        src, lib = Path(tmp) / "check.cu", Path(tmp) / "libcheck.so"
        src.write_text(TEST_KERNEL)
        cmd = [str(dest / "bin" / "nvcc"), "-O2", "-arch=sm_120", "-shared", "-Xcompiler", "-fPIC",
               "--cudart", "shared", "-o", str(lib), str(src)]
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode != 0 or not lib.exists():
            print(run.stdout + run.stderr)
            return False
        print(f"  test kernel compiled for sm_120 into a shared library ({lib.stat().st_size:,} bytes)")
        return True


def main():
    ap = argparse.ArgumentParser(description="Unpack nvcc 12.8.93 into one folder (no sudo).")
    ap.add_argument("dest", nargs="?", default=str(DEFAULT_DEST),
                    help="folder to create (default: .toolchain/cuda-12.8 in the repo)")
    ap.add_argument("--force", action="store_true", help="unpack again even if nvcc is already there")
    args = ap.parse_args()
    dest = Path(args.dest).expanduser().resolve()

    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.exit("This script needs the Python package `zstandard`. Run it as:\n"
                 "  make toolchain\n"
                 "or\n"
                 "  uv run --no-project --with zstandard python tools/get_nvcc.py")
    for tool in ("gcc", "g++"):
        if shutil.which(tool) is None:
            sys.exit(f"ERROR: {tool} is not installed; nvcc needs it (sudo apt install build-essential)")

    have = nvcc_version(dest)
    if have and f"release {NVCC_RELEASE}" in have and not args.force:
        print(f"nvcc is already in {dest}")
    else:
        dest.mkdir(parents=True, exist_ok=True)
        downloads = dest / ".downloads"
        downloads.mkdir(exist_ok=True)
        total = sum(p[2] for p in PACKAGES) / 1e6
        print(f"Downloading {len(PACKAGES)} packages ({total:.0f} MB) from {CHANNEL} ...")
        files = [fetch(*pkg, downloads) for pkg in PACKAGES]
        print(f"Unpacking into {dest} ...")
        for f in files:
            unpack(f, dest)
        shutil.rmtree(downloads)
        (dest / "ABOUT.txt").write_text(
            "CUDA 12.8 compiler only: nvcc 12.8.93 plus the CUDA runtime headers and libraries 12.8.90,\n"
            f"unpacked by tools/get_nvcc.py from {CHANNEL}:\n"
            + "".join(f"  {sub}/{name}\n" for sub, name, _, _ in PACKAGES)
            + "Nothing outside this folder was changed. Delete this folder to remove it.\n")
        have = nvcc_version(dest)

    if not have or f"release {NVCC_RELEASE}" not in have:
        sys.exit(f"ERROR: {dest}/bin/nvcc did not report release {NVCC_RELEASE} (got: {have})")
    print(f"nvcc: {have}")
    gcc = subprocess.run(["gcc", "-dumpfullversion"], capture_output=True, text=True).stdout.strip()
    print(f"host compiler: gcc {gcc}")
    if not self_test(dest):
        sys.exit("ERROR: nvcc is unpacked but the test kernel did not compile (output above)")
    print(f"\nOK: the CUDA compiler is in {dest}")


if __name__ == "__main__":
    main()
