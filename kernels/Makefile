# Our CUDA kernels, compiled by nvcc into one shared library, libgoose.so, that
# Python loads with ctypes (goose_cuda.py).
#
#   make kernels                 from the repo root: finds nvcc and this machine's GPU for you
#   make kernels ARCH=sm_75      to choose the GPU yourself (sm_75 is Colab's T4)
#   make -C kernels clean
#
# CUDA_HOME is the folder that holds bin/nvcc. The repo root's Makefile passes
# it in; run alone, this file looks in the same places.

CUDA_HOME ?= $(firstword $(wildcard ../.toolchain/cuda-12.8 /usr/local/cuda-12.8 /usr/local/cuda))
NVCC := $(CUDA_HOME)/bin/nvcc

# The GPU the kernels are compiled for. By default it is this machine's GPU, as
# nvidia-smi reports its compute capability: 7.5 gives sm_75 (Colab's T4) and
# 12.0 gives sm_120 (the RTX 5090, where every reported number comes from).
# With no GPU, or no nvidia-smi, it is sm_120.
GPU_CAP := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
             | grep -E '^ *[0-9]+\.[0-9] *$$' | head -n 1 | tr -d ' .')
ARCH ?= $(if $(GPU_CAP),sm_$(GPU_CAP),sm_120)

# Every .cu file in this folder is part of the library: check.cu (the build
# check), expand.cu and pick.cu. A new file needs no change here.
SOURCES := $(sort $(wildcard *.cu))
HEADERS := goose.h

# --cudart shared: use the CUDA runtime PyTorch has already loaded instead of
# building a second copy into the library (nvcc's default).
NVCCFLAGS := -O3 -arch=$(ARCH) -Xcompiler -fPIC -DGOOSE_ARCH='"$(ARCH)"'

.PHONY: all clean FORCE
all: libgoose.so

# Always rebuilt (FORCE): it takes a few seconds, and a library left over from
# other flags or another ARCH can never be picked up by mistake.
libgoose.so: $(SOURCES) $(HEADERS) FORCE
	@test -x "$(NVCC)" || { echo "No nvcc found (CUDA_HOME='$(CUDA_HOME)'). Run 'make toolchain' in the repo root first."; exit 1; }
	@"$(NVCC)" --version | tail -n 2 | head -n 1
	@gcc --version | head -n 1
	"$(NVCC)" $(NVCCFLAGS) -shared --cudart shared -o $@ $(SOURCES)
	@echo "built kernels/$@ for $(ARCH)$(if $(filter command line environment,$(origin ARCH)), (ARCH was given),$(if $(GPU_CAP), (this machine's GPU), (no GPU found here: the default)))"

clean:
	rm -f libgoose.so *.o

FORCE:
