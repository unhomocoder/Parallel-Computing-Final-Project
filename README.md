# Monte Carlo Ray Tracing: serial to parallelization using CUDA and RT Core

Final project for *Computing for Data Science 2: Introduction to Parallel Computing* (Fall 2026).
The serial path tracer of *Ray Tracing in One Weekend* is taken through an OpenMP version, a CUDA
version (scene placement × block size × precision experiments), a comparison with Roger Allen's
CUDA port, and an RT core version built on OptiX 9.0. The report explains each design decision;
this repository holds the code and the measurements it reports.

## Repository layout

| Path | What it is |
|---|---|
| `serial/` | The book's code, v4.0.2 (CC0, see `COPYING.txt`). Only `main.cc` changed: optional arguments and a render timer, marked `[localization]` |
| `openmp/` | OpenMP version: rows with a dynamic schedule, a random number generator per thread, an image buffer. Changes marked `[openmp]` |
| `cuda/rt_core.h` | The per-pixel calculation shared by every GPU version: the recursion written as a loop, flat sphere records |
| `cuda/rt_cuda.cu` | CUDA kernel: one thread per pixel, 1D blocks; the scene in global, constant or shared memory chosen at compile time |
| `cuda/rt_host.h`, `cuda/rt_timer.h` | Scene and camera set-up, image output, the operation-count model, the timer |
| `cuda/rt_core_cpu.cc` | `rt_core.h` run on CPU threads; a correctness check, not part of the report |
| `optix/` | RT core version: host program, device programs (ray generation, intersection, closest hit, miss), `optix_check` |
| `tools/ppm_compare.cc` | Compares two images: byte-identical or not, RMSE, mean brightness |
| `scripts/` | Experiment scripts (below), `summarize.py`, and the two fetch scripts |
| `third_party/allen_port.patch` | Our changes to Roger Allen's port for the comparison (timer, arguments, counters), marked `[comparison]` |
| `results_reported/` | The text results of every run used in the report (no images) |

## Environments used

| | Desktop | Class GPU server (node a00) |
|---|---|---|
| CPU | AMD Ryzen 9 9950X3D, 16 cores / 32 threads | Intel Xeon Silver 4216, 16 CPUs allocated (`srun -c 16`) |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16 GB, compute capability 12.0 | NVIDIA TITAN RTX, 24 GB, compute capability 7.5 (Turing, 72 RT cores) |
| Driver | 610.88 (Windows) | 580.65.06 (Linux) |
| OS | Ubuntu 26.04 under WSL2 | Ubuntu 24.04, SLURM |
| Compilers | GCC 15.2.0, CUDA 13.3 | GCC 13.3.0, CUDA 13.0 |
| Versions run | serial, OpenMP, CUDA, Allen comparison | OpenMP, CUDA, Allen comparison, OptiX |

The OptiX version ran only on the server: OptiX does not run under WSL2. The serial program ran
only on the desktop.

## Requirements

| To build and run | You need |
|---|---|
| Serial, OpenMP, `ppm_compare` | Linux (native or WSL2), `g++` with C++17 and OpenMP, GNU `make`; `python3` (standard library only) for the summaries |
| CUDA version | An NVIDIA GPU of compute capability 7.5 or newer and CUDA Toolkit 13.x (tested with 13.0 and 13.3). CUDA 13 cannot build for older GPUs. On glibc 2.43 (Ubuntu 26.04) use CUDA 13.2 or newer |
| Allen comparison | The CUDA requirements, plus `git`, `patch` and network access to GitHub |
| RT core (OptiX) version | Native Linux (not WSL2), an NVIDIA GPU with RT cores (Turing or newer), driver R570 or newer for OptiX 9.0, CUDA 13.x, `git` to fetch the headers |

Builds use `-march=native`, so build on the machine that runs the programs.

## Quick start (CPU)

```bash
make                                              # serial, OpenMP, two OpenMP comparison builds, ppm_compare
./bin/rt_serial > serial.ppm                      # 1200 x 675, 10 samples, depth 20; about 20 s on one core
OMP_NUM_THREADS=$(nproc) OMP_SCHEDULE=dynamic,1 ./bin/rt_omp > openmp.ppm
./bin/ppm_compare serial.ppm openmp.ppm           # differs only at Monte Carlo noise level (different random numbers)
```

Every program writes the image to standard output as a plain-text PPM and one report line to
standard error, for example `version=openmp objects=487 width=1200 spp=10 depth=20 ... render_seconds=...`.

## CUDA version

```bash
make cuda CUDA_ARCH=sm_120      # set your GPU: sm_75 Turing, sm_86 Ampere, sm_89 Ada, sm_120 Blackwell
./bin/rt_cuda_shared_f32 1200 10 20 0 512 > cuda.ppm   # width, samples, depth, seed, block size
./bin/rt_cuda_global 1200 10 20 0 256 count > /dev/null  # double precision; also print event counts
```

`make cuda` builds six binaries, `bin/rt_cuda_{global,constant,shared}` in double and the same with
`_f32` in single precision. They differ only in where the scene lives and in the number type. In double
precision a block of 1024 threads fails to launch ("too many resources requested"), as reported.

If `nvcc` is not on `PATH`, the Makefile falls back to `/usr/local/cuda/bin/nvcc`; set
`NVCC=/path/to/nvcc` to use another one.

## Running the experiments

Each script builds what it needs, runs every case, checks the images and writes
`results/<kind>_<date>_<time>/` (`runs.csv`, `summary.txt` and more). Numbers are medians of the
given number of repeats (default 3).

| Script | What it measures | Example |
|---|---|---|
| `scripts/run_benchmark.sh` | Serial; OpenMP from 1 to 32 threads; schedules; the comparison builds | `bash scripts/run_benchmark.sh` (about 7 min on the desktop) |
| `scripts/run_experiments.sh` | Serial, OpenMP, and every CUDA case: 3 placements × blocks 32 to 2048 × double and float | `CUDA_ARCH=sm_120 bash scripts/run_experiments.sh` |
| `scripts/run_allen_compare.sh` | Allen's port (blocks 8×8, 16×16, 32×16) against our three best float cases, both through his camera | `bash scripts/fetch_allen_port.sh && bash scripts/run_allen_compare.sh` |
| `scripts/run_optix.sh` | OptiX against CUDA float shared/512 over 50 random worlds | `bash scripts/fetch_optix_headers.sh && CUDA_ARCH=sm_75 bash scripts/run_optix.sh` (under 7 min on the TITAN RTX) |

Smoke tests: prefix any script with `WIDTH=400` and pass `1` as the number of repeats, for example
`WIDTH=400 bash scripts/run_experiments.sh 1`. Other settings are environment variables listed at
the top of each script (`SPP`, `DEPTH`, `BLOCKS`, `WORLDS`, `PRECISIONS`, `SKIP_SERIAL`, ...).

On a SLURM cluster such as the class server, run inside an allocation, for example:

```bash
srun -p class2 -N 1 --gres=gpu:1 -c 16 --pty bash
bash scripts/fetch_optix_headers.sh
make optix CUDA_ARCH=sm_75 NVCC=/usr/local/cuda-13.0/bin/nvcc
./bin/optix_check                                   # OptiX initializes and reports the RT core version
CUDA_ARCH=sm_75 bash scripts/run_optix.sh
```

## Third-party code that is fetched, not included

- **Roger Allen's CUDA port** (github.com/rogerallen/raytracinginoneweekendincuda, branch
  `ch12_where_next_cuda`, commit `ab140b1`). The repository carries no license file, so only our
  patch is included. `scripts/fetch_allen_port.sh` clones it into `allen_port/` and applies
  `third_party/allen_port.patch`.
- **OptiX 9.0 headers** (github.com/NVIDIA/optix-dev, tag `v9.0.0`). NVIDIA's license limits
  redistribution, so `scripts/fetch_optix_headers.sh` clones them into `optix/third_party/optix_9_0_0/`.
  The OptiX runtime ships with the NVIDIA driver.

## Results used in the report

| Folder | Report content |
|---|---|
| `results_reported/desktop/bench_20261117_063819/` | OpenMP thread sweep and schedules (desktop) |
| `results_reported/desktop/experiments_20261202_185603/` | Serial, OpenMP and all CUDA cases (desktop) |
| `results_reported/desktop/allen_compare_20261205_171432/` | Comparison with Allen's port (desktop) |
| `results_reported/server/experiments_20261205_232625/` | OpenMP and all CUDA cases (TITAN RTX) |
| `results_reported/server/allen_compare_20261205_233103/` | Comparison with Allen's port (TITAN RTX) |
| `results_reported/server/optix_20261205_223001/` | RT core version against CUDA, 50 worlds (TITAN RTX) |

Each folder has `environment.txt` with the exact machine, driver and compiler versions.

## Correctness checks

- The double-precision CUDA image is byte-identical to the OpenMP image (same random numbers, same arithmetic).
- Float against double: RMSE 3.46 on a 0–255 scale, mean brightness 139.12 against 139.30; changing only the random seed gives RMSE about 12.8.
- OptiX against CUDA float: RMSE about 3.0, equal mean brightness; nearly identical with camera rays only (depth 1).

`image_checks.txt` / `image_checks.csv` in each results folder hold the numbers.

## Note on the operation counts

GFLOP/s figures come from a model, not from hardware counters: a counting build records events
(sphere tests, hits, scatters by material, random draws) and `flop_model()` in `cuda/rt_host.h`
multiplies each by the operations it costs in the source. Its times are not used.

## Credits and license

This repository follows the license of the code it is built on. *Ray Tracing in One Weekend* by
Peter Shirley, Trevor David Black and Steve Hollasch is dedicated to the public domain under
CC0 1.0, and so is everything here (`LICENSE`, identical to the book's `COPYING.txt`).

Two exceptions, neither of them included in this repository: Roger Allen's CUDA port, which is
fetched from GitHub and stays under its author's terms (`third_party/allen_port.patch` only
describes our changes to it), and the OptiX headers, which stay under NVIDIA's license.
How AI assistance was used is described in the report's appendix.
