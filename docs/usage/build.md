# Build

This document covers building from source on every supported platform:

- [Build on Windows + CUDA](#build-on-windows--cuda) - `build.ps1`
- [Build on Linux + CUDA](#build-on-linux--cuda) - `make`
- [Build on macOS (Apple Silicon)](#build-on-macos-apple-silicon) - `make`, Metal
- [Build on AMD and Intel GPUs](#build-on-amd-and-intel-gpus) - see the linked docs

The CUDA-architecture guidance at the end ([Which CUDA architecture to build
for](#which-cuda-architecture-to-build-for)) applies to every CUDA build, on
every platform. Once built, see [configuration.md](configuration.md) for the
runtime flags of the binaries you just made.

## Build on Windows + CUDA

Everything here is driven by `build.ps1` at the repo root. It finds the Visual
Studio environment, the CUDA toolkit and the CUDA architectures itself, so a
plain `.\build.ps1 build` on a clean machine needs no arguments.

```powershell
git clone <this repo>
cd InsanelyBiasedStrata
git submodule update --init
.\build.ps1 build
```

### Prerequisites

- Git - the build refuses to run while the `third_party/llama.cpp` submodule
  is empty (the `git submodule update --init` above).
- Visual Studio 2022 (Community/Professional/Enterprise/Build Tools) with the
  C++ workload. `build.ps1` calls `vcvars64.bat` itself if `cl.exe` is not
  already on the PATH.
- A CUDA toolkit. Prefer 12.9 or 13.x: recent toolkits support the current
  VS 2022 toolset, while e.g. CUDA 11.x refuses it outright and the configure
  dies with `host_config.h: fatal error C1189: unsupported Microsoft Visual
  Studio version`.
- CMake (3.20+) and Ninja. Ninja from the VS install is found automatically;
  without it the script falls back to the VS generator.

### Targets

```powershell
.\build.ps1 build       # everything: strata, strata-poly, strata-dsv41, strata_kq, unbiased-strata
.\build.ps1 poly        # (default) strata-poly + unbiased-strata - the everyday CUDA engine
.\build.ps1 frontend    # frontend only, no CUDA (needs no GPU or toolkit at all)
.\build.ps1 test        # frontend + Win32 engine tests
.\build.ps1 gpu-test    # CUDA kernel tests + end-to-end parity (needs the GPU)
.\build.ps1 inkling     # strata-ik2 + unbiased-strata
.\build.ps1 clean       # remove the build directories
```

Shared switches: `-CudaArchs`, `-CudaToolkitDir`, `-BuildDir` (a second build
tree alongside the first), `-Jobs` (default 16). Binaries land in
`<BuildDir>\bin` (`build\bin` by default).

### What the script picks for you

- **CUDA toolkit**: from `-CudaToolkitDir`, else the `CUDACXX` environment
  variable, else `CUDA_PATH`, else CMake's own search. The resolved path is
  passed to CMake explicitly as `-DCMAKE_CUDA_COMPILER` on every configure, so
  a build directory never stays attached to a toolkit it found months ago -
  point `CUDA_PATH` (or `-CudaToolkitDir`) at the one you want and rerun, no
  cache surgery. Note `CUDA_PATH` is set by every toolkit installer's setup
  and does not follow later PATH edits; and on Windows, machine-level PATH
  entries (where old `...\CUDA\vNN.N\bin` lines hide) are searched before
  user PATH entries, so PATH order is a brittle way to choose. The script
  prints `Using nvcc: ...` at every configure.
- **CUDA architectures**: from `nvidia-smi`'s `compute_cap` - an RTX 5080
  reports `12.0` and compiles for `120`. Override with `-CudaArchs 89` or
  `-CudaArchs "89;120"` for a multi-arch binary.
- **Build provenance**: after configuring, the script writes
  `<BuildDir>\bin\BUILDINFO.json` with the git commit, dirty flag, branch,
  CUDA archs and nvcc used. `tools/archive-build.ps1` names build snapshots
  after it (`bench\builds\<commit>[_dirty]_cuda-<archs>`), and
  `bench\bench_two_builds.py` prints it in result tables - see
  [bench/README.md](../../bench/README.md) and
  [develop.md](develop.md) for the build-vs-build benchmark workflow.

## Build on Linux + CUDA

The root `Makefile` drives everything (it wraps the same CMake options
`build.ps1` passes on Windows). Needs CMake >= 3.24, a C++20 compiler and a
CUDA 12.x toolkit with its driver; the inference box can be fully offline.
From the [main README](../../README.md) box setup:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends git cmake build-essential \
    gcc-13 nvidia-cuda-toolkit linux-headers-amd64
git clone <this repo>
cd InsanelyBiasedStrata
git submodule update --init
make test                            # the front end against a fake engine; no GPU, no model
make build                           # build/bin/{strata,strata-poly,strata-dsv41,libstrata_kq.so,unbiased-strata}
```

Watch two version pairings:

- **GCC vs nvcc.** `nvcc` accepts GCC only up to a version (CUDA 12.4: <= 13);
  mixing a newer g++ for the C++ side with an older one inside nvcc fails at
  the link on `__cxa_call_terminate` (upstream #1645). The Makefile probes the
  versioned compilers itself; `HOSTCXX=/usr/bin/g++-13` overrides.
- **Driver vs CUDA.** Pascal-era boxes (GTX 1080 Ti, compute 6.1) must stay on
  CUDA 12.4 with a 550-series driver: CUDA 13 has no `sm_61` and needs >= 580.
  An arch below 75 turns on `-DSTRATA_EXPERIMENTAL_SM60=ON` automatically,
  which needs a CUDA 12.x toolkit.

Useful variables: `JOBS` (capped at 16 from `nproc`, containers included),
`BUILD_DIR` (parallel build trees), `NVCC=/path/to/nvcc` (default: PATH, then
`/usr/local/cuda/bin`), `PORTABLE=1` (AVX2 baseline instead of `-march=native`
to build on one box and run on another), and `CUDA_ARCHS` - the default is a
fat `61;75;86;89` for fleets of older cards; arches an installed nvcc cannot
compile are dropped with a note. Setting your single card's arch
(`make build CUDA_ARCHS=89`) is several times faster - see the architecture
note at the end.

## Build on macOS (Apple Silicon)

The same clone as everywhere else:

```bash
git clone <this repo>
cd InsanelyBiasedStrata
git submodule update --init
```

No CUDA and no NVIDIA card needed: `make frontend` and `make test` run on a
plain laptop (the Makefile skips everything nvcc-touching when there is no
nvcc). The Metal engines:

- `make inkling` - Strata's native Metal engine `strata-inkling` plus the
  front end, for Inkling 2 Mini (the SQ pack and its matching `tokenizer.json`
  go in the same directory; the pack carries the chat template, and the Metal
  engine can use its built-in DSpark drafter).
- `make hy4` - the Apple Silicon Metal Hy4 runner (on Linux `hy4` needs nvcc
  and `CUDA_ARCHS` of 70 or newer).

See [docs/MAC.md](../MAC.md) for the full macOS walkthrough; the README's
Inkling section covers the packs and the `--mmproj-gpu` vision options.

## Build on AMD and Intel GPUs

The same sources build through HIP (AMD) and oneAPI/SYCL (Intel); these are
separate configure switches, not `build.ps1` targets:

- AMD: [docs/AMD_HIP.md](../AMD_HIP.md) (MI50/gfx906 wave64 compat, RDNA notes
  in docs/RADEON_780M.md, performance in docs/AMD_HIP_PERFORMANCE.md).
- Intel: [docs/INTEL.md](../INTEL.md) and [docs/INTEL_ARC.md](../INTEL_ARC.md),
  plus docs/STRIX_HALO.md for Strix Halo.

## Which CUDA architecture to build for

Build for the architecture of the GPU that runs the engine; nvcc then emits
native SASS for it. A binary built for a *foreign* arch still starts - the
driver JIT-compiles its embedded PTX at load time - but that code was compiled
from PTX for the wrong architecture, some architecture-gated kernel paths
(`__CUDA_ARCH__` guards) never take effect, and the JIT cost lands at startup.
For a local engine one native arch is also the right choice: extra archs in
the binary change nothing at runtime, they only make the build slower.

A/B measurement (RTX 5080 = compute 12.0, CUDA 13.4, Qwen4-35B-A3B, the 89
build JITed on the Blackwell card), two rounds each side:

| workload                | sm_120 build | sm_89 build (JIT) | note |
|-------------------------|-------------:|------------------:|------|
| 4K prefill              | 909-936 tok/s | 769-825 tok/s | **+10-22% for the native arch** |
| 4K time-to-first-token  | 5.2-5.4 s    | 6.0-6.4 s     | -15% |
| 32K prefill             | ~1088 tok/s  | ~1081 tok/s   | ~1% - expert streaming (PCIe) dominates, kernels barely matter |
| decode                  | 98-125 tok/s | 95-117 tok/s  | within noise at this sample size |

The takeaway for a build doc: the wrong arch costs a fifth of short-prompt
throughput, and you only notice after shipping a default that compiled for the
maintainer's card - hence the auto-detect on Windows and the
`CUDA_ARCHS=<your arch>` habit on Linux. It is worth re-measuring on your own
card with `bench/bench_two_builds.py` (see the bench README) if engine
performance is the topic; `cuobjdump -lelf <exe> | grep sm_` shows what is
actually inside a binary.
