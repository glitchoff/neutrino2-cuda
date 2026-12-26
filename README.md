# neutrino2-cuda

Run [Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) (by Fermion Research) on **NVIDIA GPUs** — including **6 GB VRAM** laptops — with an NVIDIA CUDA (`ggml-cuda`) backend, Windows native DirectIO loading, and bounded-VRAM sparse KV caching (BasinKV-style) for **64K–131K** context.

This is an unofficial CUDA fork of [danslo/neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan), not affiliated with Fermion Research. All upstream Vulkan patches, the GGUF converter (`convert_neutrino2_to_gguf.py`), `FORMAT.md`, `flake.nix`, and `justfile` are preserved unmodified.

## What this fork adds

- **`patches/llama.cpp-neutrino2-cuda.patch`** — unified patch (44 files) against `ggml-org/llama.cpp` `v1.1.1` (commit `1579b02545274244eb159d204218d8dfab37baf0`):
  - CUDA ports of the Neutrino-2 packed-weight kernels (`ggml/src/ggml-cuda/neutrino2.{cu,cuh}`): Trellis 1.34 bpw MoE/vocab tail (`MUL_MAT_ID_TB`), Hadamard+Q rotation (`ggml_inkling2_rot`), 3/4/5-bit normal-float matmul (`ggml_inkling2_nf`), and 4-part output gather (`ggml_inkling2_unsort`).
  - **Stage 1 + Stage 2A CUDA kernel optimizations**:
    - `MUL_MAT_ID_TB`: GPU-side expert grouping (`NV=8/16`), branchless `RATE=4/8` + specialized `RATE=5/6/7` decoding with `AHEAD=2` prefetch, SWAR 1-`dp4a` / 1-MMA fast path with automatic `-128` (`0x80`) detection and exact 2-pass fallback, and Ampere+ (`sm_80+`) INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` grouped kernel (2 warps, 64×`NV`, automatic SIMT fallback on pre-Ampere GPUs).
    - `INKLING2_nf`: 4-bit fast path, `ROWS=32, SPLIT=6` decode kernel, `NV=4/8` multi-vector prefill reuse, and Ampere+ (`sm_80+`) INT8 Tensor Core `mma.sync.aligned.m16n8k32` kernel (4 warps, 64×32 tile) for `n_vecs >= 16`.
  - Speculative decoding Draft Head support (`src/models/neutrino2-draft.cpp`) and CPU reference ops / unit tests.
  - Bounded-VRAM sparse KV cache (`src/llama-basin-kv.{h,cpp}`, `tests/test-basin-kv.cpp`) for Neutrino-2's non-RoPE relative-bias global attention, keeping a fixed VRAM window `W` while archiving cold blocks to host RAM (allocated lazily only after `pos >= W`).
- **Portable helper scripts (`scripts/`)** — Windows native PowerShell and Linux/WSL2 Bash scripts using relative paths and configurable flags/environment variables (no hardcoded machine paths).

## Quick start (CUDA)

### 1. Prepare `llama.cpp` source and apply the patch

Clone `ggml-org/llama.cpp` at the exact base commit `1579b02` (`v1.1.1`) into `llama.cpp/` and apply the CUDA patch:

```sh
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp checkout 1579b02545274244eb159d204218d8dfab37baf0
git -C llama.cpp apply ../patches/llama.cpp-neutrino2-cuda.patch
```

### 2. Build

#### Windows native (CUDA Toolkit + MSVC 2022 Build Tools + CMake + Ninja)

```powershell
# Uses $env:CUDA_PATH (or tools\cuda) and auto-detects Visual Studio 2022, CMake, and Ninja
.\scripts\build_win.ps1 -CudaArch 86
```

Useful parameters: `-CudaRoot <path>`, `-CudaArch <arch|native>`, `-LlamaCppDir <path>`, `-BuildDir <path>`, `-OutDir <path>`, `-VcVars <path>`, `-CMakeExe <path>`, `-NinjaDir <path>`, `-Jobs <n>`, `-Reconfigure`.

#### Linux / WSL2

```sh
CUDA_ARCH=86 ./scripts/build_wsl.sh
```

Configurable environment variables: `LLAMA_CPP_DIR`, `BUILD_DIR`, `OUT_DIR`, `CUDA_ARCH` (default `native`), `CC`, `CXX`, `CUDAHOSTCXX`, `BUILD_JOBS`.

#### Manual CMake

```sh
cmake -S llama.cpp -B build -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test-basin-kv test-backend-ops llama-server llama-cli llama-bench -j
```

### 3. Download and convert weights

Download the official weights from Hugging Face (`FermionResearch/Neutrino-2` and optionally `FermionResearch/Neutrino-2-Draft`) under the **Fermion Community License 1.1**, and place them under `models/` (or pass explicit paths):

- `models/neutrino-2-server.weights`
- `models/neutrino-2-draft-server.weights` (optional)

Make sure `fermion-research` (or an unpacked wheel via `-FermionPath`) and Python packages required by `convert_neutrino2_to_gguf.py` are available, then convert:

```powershell
# Windows (runs --verify, converts main packed GGUF, and optionally draft head)
.\scripts\convert.ps1 -IncludeDraft
```

On Linux/WSL2, run `convert_neutrino2_to_gguf.py` directly (see the original Vulkan README or `justfile` for details, passing `PYTHONPATH=llama.cpp/gguf-py`).

### 4. Run the server or benchmark

```powershell
# Default: Windows native, 64K context, BasinKV W=8192, q8_0 KV, DirectIO on http://127.0.0.1:8090
.\scripts\start_server.ps1

# 131K context (Peak VRAM ~5.16 GiB on RTX 3060 Laptop 6 GB)
.\scripts\start_server.ps1 -ContextSize 131072 -BasinKV 8192

# Dense 32K KV without BasinKV
.\scripts\start_server.ps1 -ContextSize 32768 -BasinKV 0 -KvType q4_0

# Enable Draft Head (q4_0 or -BasinKV 4096 recommended on 6 GB VRAM)
.\scripts\start_server.ps1 -ContextSize 65536 -BasinKV 8192 -KvType q4_0 -Draft

# Run under WSL2 binaries built by scripts/build_wsl.sh
.\scripts\start_server.ps1 -UseWsl -ContextSize 32768 -KvType q4_0

# Benchmark with llama-bench
.\scripts\bench_win.ps1
```

## Benchmarks (RTX 3060 Laptop GPU, 6 GB VRAM)

All results below were measured with **Neutrino-2** by **Fermion Research** (`neutrino-2-packed.gguf`, `-ot token_embd\.weight=CPU`, `-fa 1`, `-b 512 -ub 256`).

### Windows Native CUDA 12.9.1 Progression (`q8_0` KV)

| Metric | Initial Windows CUDA 12.9.1 (`-ub 256`) | Stage 1 SIMT (`-ub 256`) | Stage 2A INT8 MMA (`-ub 256`) | Stage 2A INT8 MMA (`-ub 512`) |
| --- | :---: | :---: | :---: | :---: |
| Wall-clock load time | `mmap`: 7.04 s / `dio`: **6.08 s** | — | — | — |
| `llama-bench` `pp512` | 107.50 tok/s (earlier run: 106.39 ± 0.23) | 446.00 tok/s (4.15×) | **596.97 ± 6.25 tok/s** (5.55×) | **635.12 ± 3.69 tok/s** (5.91×) |
| `llama-bench` `tg128` | 41.13 tok/s (earlier run: 40.92 ± 0.13) | **45.43 tok/s** (+10.5%) | **45.13 ± 0.02 tok/s** (+9.7%) | 44.87 ± 0.08 tok/s |
| 8K dense KV Peak VRAM | 5,158 MiB (837 MiB free) | — | — | — |
| 32K dense KV Peak VRAM | 5,734 MiB (261 MiB free) | — | — | — |

- WSL2 CUDA 12.0 initial baseline (`-ub 256`): ~37 s load (9P), `pp512` 101.95 ± 0.12 tok/s, `tg128` 38.64 ± 0.35 tok/s.
- Zero-VRAM n-gram speculative decoding (`llama-cli`, `-ub 256`, `--spec-type ngram-mod --spec-ngram-mod-n-match 12`, repetitive code-editing prompt): **40.7 → 159.7 tok/s** (note: gain is strongly task-dependent and drops to near 0% on purely novel prose generation).

### Kernel Microbenchmarks (`test-backend-ops perf`, Stage 1 SIMT → Stage 2A INT8 MMA)

| Kernel / Shape | Stage 1 SIMT | Stage 2A INT8 MMA | Speedup |
| --- | :---: | :---: | :---: |
| `INKLING2_nf(3072, 512, 2304, b4)` | 973.39 us (7.45 TFLOPS) | **426.02 us (17.01 TFLOPS)** | **2.28×** |
| `INKLING2_nf(1024, 512, 2304, b5)` | 391.89 us (6.16 TFLOPS) | **173.05 us (13.96 TFLOPS)** | **2.26×** |
| `INKLING2_nf(2304, 512, 3072, b4)` | 975.37 us (7.43 TFLOPS) | **433.12 us (16.73 TFLOPS)** | **2.25×** |
| `MUL_MAT_ID_TB(k=2304, n=32)` | 2,763.13 us (0.98 TFLOPS) | **1,691.65 us (1.61 TFLOPS)** | **1.63×** |
| `MUL_MAT_ID_TB(k=2304, n=512)` | 7,970.70 us (5.46 TFLOPS) | **5,999.37 us (7.25 TFLOPS)** | **1.33×** |
| `MUL_MAT_ID_TB(k=1152, n=512)` | 4,352.43 us (5.00 TFLOPS) | **3,432.75 us (6.33 TFLOPS)** | **1.27×** |

### BasinKV Long-Context Results (Windows Native, `-ctk q8_0 -ctv q8_0 -fa 1 -np 1 --load-mode dio`, `-ub 256`)

| Test | `-c` / `--basin-kv` | Input tokens | `pp` (tok/s) | `tg` (tok/s) | Peak VRAM (free) | Result |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **16K Needle (Stage 2A MMA)** | **`16384` / `4096`** | **15,195** | **516.63** (29.79 s) | **38.37** | **4,978 MiB (1,017 MiB)** | `COBALT-9384-KYOTO` (pass) |
| 2K dense (initial) | `8192` / `0` | 1,939 | 101.70 | 37.65 | 5,172 MiB (823 MiB) | `AMBER-4729-SAPPORO` |
| 2K BasinKV (initial) | `16384` / `8192` | 1,939 | 101.59 | 37.28 | 5,172 MiB (823 MiB) | `AMBER-4729-SAPPORO` (match) |
| 16K Needle (initial) | `16384` / `4096` | 13,780 | 100.82 | 36.65 | 5,078 MiB (917 MiB) | `COBALT-9384-KYOTO` (pass) |
| 16K Needle (initial) | `16384` / `8192` | 13,780 | 99.98 | 35.77 | 5,174 MiB (821 MiB) | `COBALT-9384-KYOTO` (pass) |
| 32K Needle (initial) | `32768` / `8192` | 29,690 | 99.51 | 35.05 | 5,172 MiB (823 MiB) | `EMERALD-6152-SENDAI` (pass) |
| 64K Needle (initial) | `65536` / `8192` | 61,140 | 98.83 | 34.41 | 5,172 MiB (823 MiB) | `CRIMSON-2048-OSAKA` (pass) |
| 131K smoke (initial) | `131072` / `8192` | 41 | 75.16 | 39.11 | 5,158 MiB (837 MiB) | `OK` (`finish=stop`) |
| 131K + Draft (`q8_0`, initial) | `131072` / `8192` | 41 | 59.52 | 36.26 | 5,960 MiB (35 MiB) | `OK` (tight; use `q4_0` or `W=4096`) |

- Additional host RAM usage is **0 B** while `pos < W`. Once eviction starts, initial host allocation is `76.01 MiB` (`W=4096`) or `152.02 MiB` (`W=8192`), growing dynamically in 4,096-token chunks.
- Unit tests on CUDA0 (Stage 2A): `test-basin-kv` **3/3 passed**; `test-backend-ops` **61/61 passed** (`MUL_MAT_ID_TB` 21/21, `INKLING2_nf` 36/36, `INKLING2_unsort` 4/4).

## Limitations

- **Prefill compute cost**: BasinKV keeps attention bounded to `O(W)`, while Stage 2A INT8 Tensor Core MMA improves prefill from ~100–107 tok/s to ~517–635 tok/s on RTX 3060 Laptop (16K Needle measured in **29.79 s**; ~61K tokens are estimated at ~2 minutes vs. ~9.5–10 minutes previously, though 32K/64K/131K end-to-end timings have not yet been re-measured on Stage 2A).
- **Speculative decoding (`ngram-mod`) is task-dependent**: large decode speedups apply to repetitive tasks (code editing, structured rewrites); purely novel text generation sees negligible benefit.
- **Ampere+ requirement for INT8 Tensor Core path**: `mma.sync.aligned.m16n8k32` requires `sm_80+`; Turing and older GPUs automatically fall back to the SIMT kernels.
- **Sparse attention approximation**: needle-in-a-haystack retrieval passed at 16K/32K/64K, but exhaustive counting or simultaneous global aggregation across an entire long prompt can degrade if relevant blocks fall outside the Top-K budget.
- **Runtime constraints**: BasinKV requires `-np 1` (single slot) and `-fa 1` (FlashAttention).
- **Draft Head trade-offs**: combining the Draft Head with 131K context and `q8_0` KV leaves only ~35 MiB free VRAM on a 6 GB card (prefer `-KvType q4_0` or `-BasinKV 4096`). While speculative decoding accelerates English, math, and code, it slows down Japanese generation due to the draft head's restricted vocabulary.

## Upstream Vulkan backend

The original AMD Vulkan port files from [danslo/neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan) remain untouched in this repository:

- `patches/llama.cpp-neutrino2.patch`, `patches/opt-1-merged-ops.patch` through `patches/opt-10-small-batches.patch`, and `patches/draft-head.patch` (apply to `llama.cpp` `v1.1.1` in order with `-DGGML_VULKAN=ON`).
- `FORMAT.md` (weight format and GGUF layout documentation), `convert_neutrino2_to_gguf.py`, `flake.nix`, `flake.lock`, `justfile`, and `mini-swe-agent.yaml`.

Refer to the upstream repository for Vulkan-specific setup and Radeon 8060S benchmarks.

## Licence & attribution

- **Code and patches**: **MIT License** ([LICENSE](LICENSE)), preserving `Copyright (c) 2026 Daniel Oliveira` ([danslo/neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan)) and `Copyright (c) 2023-2026 The ggml authors` ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)).
- **BasinKV implementation** (`src/llama-basin-kv.{h,cpp}`): an independent C++ implementation tailored to Neutrino-2's non-RoPE relative-bias global attention, inspired by [BasinKV](https://github.com/zellige-ai/basinkv) (Zellige AI, Apache-2.0) and OasisKV.
- **Model weights notice**: This repository contains no model weights, tokenizers, or compiled binaries. Neutrino-2 weights, Neutrino-2-Draft weights, tokenizers, and converted GGUF files fall under the **Fermion Community License 1.1** (Fermion Research, Inc.). Read it before commercial use or sharing a converted file.
