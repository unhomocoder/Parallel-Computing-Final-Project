# Builds the serial reference, the OpenMP version, two comparison variants of the OpenMP
# version, and the image comparison tool. Run plain `make` from the repository root.

CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wno-unused-parameter
OMPFLAGS  = -fopenmp

SERIAL_SRC = $(wildcard serial/*.h) serial/main.cc
OPENMP_SRC = $(wildcard openmp/*.h) openmp/main.cc

BINARIES = bin/rt_serial bin/rt_omp bin/rt_omp_naive bin/rt_omp_sharedptr bin/ppm_compare

all: $(BINARIES)

bin:
	mkdir -p bin

# Shirley's code, unchanged except for main.cc (arguments and a timer).
bin/rt_serial: $(SERIAL_SRC) | bin
	$(CXX) $(CXXFLAGS) serial/main.cc -o $@

# The OpenMP version: per-thread random numbers, plain material pointer in hit_record.
bin/rt_omp: $(OPENMP_SRC) | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) openmp/main.cc -o $@

# Comparison only: the same parallel loop, but upstream std::rand() and shared_ptr kept,
# i.e. "only the pragma was added".
bin/rt_omp_naive: $(OPENMP_SRC) | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -DRT_RNG_CRAND -DRT_HITREC_SHARED_PTR openmp/main.cc -o $@

# Comparison only: per-thread random numbers, but upstream shared_ptr in hit_record kept.
bin/rt_omp_sharedptr: $(OPENMP_SRC) | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -DRT_HITREC_SHARED_PTR openmp/main.cc -o $@

bin/ppm_compare: tools/ppm_compare.cc | bin
	$(CXX) -O2 -std=c++17 tools/ppm_compare.cc -o $@

# ---- CUDA version (not part of `make`; build with `make cuda`) --------------------------------
# One source, three binaries: the scene in global, constant or shared memory.
# Local desktop (RTX 5070 Ti): plain `make cuda`. Class server (TITAN RTX): `make cuda CUDA_ARCH=sm_75`.
# nvcc is used from PATH when it is there, otherwise from the usual install location.
NVCC       ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CUDA_ARCH  ?= sm_120
NVCCFLAGS  ?= -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -march=native
CUDA_SRC    = cuda/rt_cuda.cu cuda/rt_core.h cuda/rt_host.h cuda/rt_timer.h
CUDA_BINARIES = bin/rt_cuda_global bin/rt_cuda_constant bin/rt_cuda_shared \
                bin/rt_cuda_global_f32 bin/rt_cuda_constant_f32 bin/rt_cuda_shared_f32

cuda: $(CUDA_BINARIES) bin/rt_core_cpu bin/rt_core_cpu_f32

bin/rt_cuda_global: $(CUDA_SRC) | bin
	$(NVCC) $(NVCCFLAGS) -DRT_SCENE=0 cuda/rt_cuda.cu -o $@

bin/rt_cuda_constant: $(CUDA_SRC) | bin
	$(NVCC) $(NVCCFLAGS) -DRT_SCENE=1 cuda/rt_cuda.cu -o $@

bin/rt_cuda_shared: $(CUDA_SRC) | bin
	$(NVCC) $(NVCCFLAGS) -DRT_SCENE=2 cuda/rt_cuda.cu -o $@

# The same three in single precision (precision experiment).
bin/rt_cuda_global_f32: $(CUDA_SRC) | bin
	$(NVCC) $(NVCCFLAGS) -DRT_REAL=float -DRT_SCENE=0 cuda/rt_cuda.cu -o $@

bin/rt_cuda_constant_f32: $(CUDA_SRC) | bin
	$(NVCC) $(NVCCFLAGS) -DRT_REAL=float -DRT_SCENE=1 cuda/rt_cuda.cu -o $@

bin/rt_cuda_shared_f32: $(CUDA_SRC) | bin
	$(NVCC) $(NVCCFLAGS) -DRT_REAL=float -DRT_SCENE=2 cuda/rt_cuda.cu -o $@

# The same calculation as the kernel (cuda/rt_core.h), run on the CPU. For checking only.
bin/rt_core_cpu: cuda/rt_core_cpu.cc cuda/rt_core.h cuda/rt_host.h | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) cuda/rt_core_cpu.cc -o $@

bin/rt_core_cpu_f32: cuda/rt_core_cpu.cc cuda/rt_core.h cuda/rt_host.h | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -DRT_REAL=float cuda/rt_core_cpu.cc -o $@

# ---- Roger Allen's CUDA port, for the comparison (build with `make allen`) ----------------------
# allen_port/ is created by scripts/fetch_allen_port.sh: Allen's code at commit ab140b1 plus third_party/allen_port.patch.
# Same nvcc flags as our CUDA builds. Allen's own Makefile targets sm_60, which CUDA 13 cannot build.
ALLEN_SRC = allen_port/main.cu $(wildcard allen_port/*.h) cuda/rt_timer.h

allen: bin/allen_port bin/allen_port_count

bin/allen_port: $(ALLEN_SRC) | bin
	$(NVCC) $(NVCCFLAGS) allen_port/main.cu -o $@

# Counting build: event counters for the operation model; its times are not used.
bin/allen_port_count: $(ALLEN_SRC) | bin
	$(NVCC) $(NVCCFLAGS) -DALLEN_COUNT allen_port/main.cu -o $@

# ---- RT core version: OptiX 9.0 (build with `make optix`; runs where the driver has OptiX) --------
# Host program: optix/rt_optix_host.cpp (a .cpp, so optix.h selects the host API). Device programs:
# optix/rt_optix_device.cu compiled to OptiX-IR, which the host loads at run time from bin/.
# Single precision only (OptiX rays are float). Class server: `make optix CUDA_ARCH=sm_75`.
OPTIX_INC  ?= optix/third_party/optix_9_0_0/include
OPTIX_HOST  = optix/rt_optix_host.cpp optix/rt_optix_params.h cuda/rt_core.h cuda/rt_host.h cuda/rt_timer.h
OPTIX_DEV   = optix/rt_optix_device.cu optix/rt_optix_params.h cuda/rt_core.h
OPTIX_DEVFLAGS = -std=c++17 -arch=$(CUDA_ARCH) -optix-ir -DRT_REAL=float -I$(OPTIX_INC)

optix: bin/rt_optix bin/rt_optix_device.optixir bin/rt_optix_device_count.optixir bin/optix_check

bin/rt_optix: $(OPTIX_HOST) | bin
	$(NVCC) $(NVCCFLAGS) -DRT_REAL=float -I$(OPTIX_INC) optix/rt_optix_host.cpp -o $@

bin/rt_optix_device.optixir: $(OPTIX_DEV) | bin
	$(NVCC) $(OPTIX_DEVFLAGS) optix/rt_optix_device.cu -o $@

# Counting build of the device programs: per-pixel event counters; its times are not used.
bin/rt_optix_device_count.optixir: $(OPTIX_DEV) | bin
	$(NVCC) $(OPTIX_DEVFLAGS) -DRT_OPTIX_COUNT=1 optix/rt_optix_device.cu -o $@

# Checks that OptiX runs here and that the GPU has RT cores.
bin/optix_check: optix/optix_check.cpp | bin
	$(NVCC) -std=c++17 -I$(OPTIX_INC) optix/optix_check.cpp -o $@

clean:
	rm -rf bin

.PHONY: all cuda allen optix clean
