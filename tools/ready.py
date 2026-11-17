#!/usr/bin/env python3
"""Is this machine ready to work on the kernels?        make ready

Run it on any machine with an NVIDIA GPU: the RTX 5090, or a Colab T4. It checks
that
  1. PyTorch sees the GPU, and this PyTorch build can run on it;
  2. the CUDA compiler (nvcc) belongs to the same CUDA version as PyTorch;
  3. kernels/libgoose.so is built for this GPU, and a check kernel run on a
     PyTorch tensor gives the right answer;
then says where each of our kernels stands (not written yet, or written) and
which name git will put on your commits.

The last line is READY or NOT READY, and the exit code is 0 or 1. It does not
test whether a kernel is right: `make test-expand` and `make test-pick` do.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import torch  # noqa: E402

import env_report  # noqa: E402
import goose_cuda  # noqa: E402

VERSIONS = (("plain", goose_cuda.PLAIN), ("tuned", goose_cuda.TUNED))


def arch_of_gpu(major, minor):
    """Compute capability 7.5 -> 'sm_75', 12.0 -> 'sm_120'."""
    return f"sm_{major}{minor}"


def arch_of_library(build_info):
    """'nvcc 12.8.93, sm_75' -> 'sm_75'."""
    return build_info.rsplit(",", 1)[-1].strip()


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def compiler_advice(cuda_home):
    """What to do about a compiler of the wrong CUDA version."""
    if cuda_home:   # the build takes nvcc from $CUDA_HOME before it looks anywhere else
        return f"CUDA_HOME is set to {cuda_home}; run `unset CUDA_HOME`, then `make toolchain`"
    return "run `make toolchain`"


def kernel_status(call):
    """'not written yet', 'written', or the error a call raised."""
    try:
        call()
    except goose_cuda.GooseNotWritten:
        return "not written yet"
    except Exception as exc:  # a kernel that is half written can fail in any way
        return f"ERROR ({exc})"
    return "written"


def main():
    problems = []

    def line(label, text, problem=None):
        print(f"{label:>10}: {text}")
        if problem:
            problems.append(problem)

    # 1. The GPU, as PyTorch sees it
    cuda = torch.cuda.is_available()
    gpu_arch = None
    if cuda:
        major, minor = torch.cuda.get_device_capability(0)
        gpu_arch = arch_of_gpu(major, minor)
        usable = env_report.has_kernels_for(torch.cuda.get_arch_list(), major, minor)
        line("GPU", f"{torch.cuda.get_device_name(0)} ({gpu_arch}), PyTorch {torch.__version__}",
             None if usable else f"this PyTorch build cannot run on a {gpu_arch} GPU")
    else:
        line("GPU", f"none that PyTorch {torch.__version__} can see",
             "PyTorch sees no GPU (on Colab: Runtime > Change runtime type > T4 GPU)")

    # 2. The compiler
    nvcc = env_report.find_nvcc()
    release, build = env_report.nvcc_version(nvcc)
    wanted = torch.version.cuda or "?"
    if nvcc is None:
        line("Compiler", "no nvcc found", "no CUDA compiler: run `make toolchain`")
    else:
        same = bool(release) and release.split(".")[0] == wanted.split(".")[0]
        line("Compiler", f"nvcc {build} at {env_report.shown(nvcc)}; PyTorch uses CUDA {wanted}",
             None if same else f"nvcc is CUDA {release} but PyTorch uses CUDA {wanted}: "
                               + compiler_advice(os.environ.get("CUDA_HOME")))

    # 3. Our library
    loaded = False
    if not goose_cuda.is_built():
        line("Library", "kernels/libgoose.so is not built", "run `make kernels`")
    else:
        try:
            info = goose_cuda.build_info()
            loaded = True
        except goose_cuda.GooseError as exc:
            line("Library", f"did not load: {exc}", "kernels/libgoose.so did not load: run `make kernels`")
    if loaded:
        built_for = arch_of_library(info)
        wrong = cuda and built_for != gpu_arch
        line("Library", f"kernels/libgoose.so, built with {info}",
             f"the library is built for {built_for} but this GPU is {gpu_arch}: run `make kernels`"
             if wrong else None)
    if loaded and cuda and not problems:
        try:
            x = torch.zeros(1000, device="cuda")
            goose_cuda.add_one(x)
            right = bool((x == 1).all())
        except goose_cuda.GooseError as exc:
            right = False
            print(f"{'':>10}  {exc}")
        line("Check", "a check kernel ran on a PyTorch tensor and gave the right answer" if right
             else "a check kernel did NOT give the right answer",
             None if right else "the check kernel failed: run `make build-check` for details")

    # Where each kernel stands (this says "written", not "right")
    if loaded and cuda and not problems:
        screens = torch.zeros(1, goose_cuda.SIDE, goose_cuda.SIDE, dtype=torch.uint8, device="cuda")
        scores = torch.zeros(goose_cuda.MOVES, device="cuda")
        for name, call in (("expand", lambda v: goose_cuda.expand(screens, variant=v)),
                           ("pick", lambda v: goose_cuda.pick(scores, 63, 0.5, variant=v))):
            status = ", ".join(f"{label} {kernel_status(lambda v=v: call(v))}" for label, v in VERSIONS)
            line(name, f"{status}   (is it right? make test-{name})")
    else:
        line("Kernels", "not looked at (needs the GPU and the library)")

    # Who git says you are
    name, email = git("config", "user.name"), git("config", "user.email")
    branch = git("rev-parse", "--abbrev-ref", "HEAD") or "?"
    who = f"{name} <{email}>" if name and email else "NOT SET (git config user.name / user.email)"
    line("git", f"branch {branch}, commits as {who}")

    if problems:
        print(f"\nNOT READY: {len(problems)} thing{'' if len(problems) == 1 else 's'} to fix")
        for text in problems:
            print(f"  - {text}")
        sys.exit(1)
    print(f"\nREADY: this machine can build, run and test our kernels ({gpu_arch})")


if __name__ == "__main__":
    main()
