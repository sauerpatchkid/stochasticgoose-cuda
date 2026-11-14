# Contribution log

Prof. Wang checks each member's contribution twice: an individual-contribution
section in the final report and a presentation evaluation in class (plan
Section 10.4). Add a row whenever you build, measure or write something, in the
same pull request as the work.

| Date | Who | Plan section | What (built / measured / wrote) | Branch or PR |
|---|---|---|---|---|
| 2026-11-02 | Matt | Setup | Repo, frozen baseline from capstone `f7c611b`, pinned environment, Colab notebook | `main` |
| 2026-11-02 | Matt | 1. Measure the baseline | Stage timers, end-to-end and micro benchmarks, reference capture, deterministic check, report | `infra/s1-timers` |
| 2026-11-14 | Matt | Setup | CUDA compiler without sudo (`make toolchain`); `make env` reports which nvcc it found | `infra/setup` |
| 2026-11-14 | Matt | Setup | Build path for our kernels: `kernels/` to `libgoose.so` to `goose_cuda.py`; build check and the cost of one kernel call (`make build-check`) | `infra/setup` |
| 2026-11-14 | Matt | Setup | First look at the training-math settings: training step and guess timed with each one on (`make d-first-look`) | `infra/setup` |
