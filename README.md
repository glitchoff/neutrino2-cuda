# neutrino2-cuda

Run [Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) (by Fermion Research) on **NVIDIA GPUs** — including **6 GB VRAM** laptops — with an NVIDIA CUDA (`ggml-cuda`) backend, Windows native DirectIO loading, and bounded-VRAM sparse KV caching (BasinKV-style) for **64K–131K** context.

This is an unofficial CUDA fork of [danslo/neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan), not affiliated with Fermion Research. All upstream Vulkan patches, the GGUF converter (`convert_neutrino2_to_gguf.py`), `FORMAT.md`, `flake.nix`, and `justfile` are preserved unmodified.

## What this fork adds

- **`patches/llama.cpp-neutrino2-cuda.patch`** — unified patch (44 files) against `ggml-org/llama.cpp` `v1.1.1` (commit `1579b02545274244eb159d204218d8dfab37baf0`):
  - CUDA ports of the Neutrino-2 packed-weight kernels (`ggml/src/ggml-cuda/neutrino2.{cu,cuh}`): Trellis 1.34 bpw MoE/vocab tail (`MUL_MAT_ID_TB`), Hadamard+Q rotation (`ggml_inkling2_rot`), 3/4/5-bit normal-float matmul (`ggml_inkling2_nf`), and 4-part output gather (`ggml_inkling2_unsort`).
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

### Windows Native CUDA 12.9.1 vs WSL2 CUDA 12.0 (`q8_0` KV)

| Metric | WSL2 CUDA 12.0 | Windows Native CUDA 12.9.1 | Change |
| --- | :---: | :---: | :---: |
| Wall-clock load time | ~37 s (9P) | `mmap`: **7.04 s** / **`dio`: 6.08 s** | **~6.1x faster** |
| `llama-bench` `pp512` | 101.95 ± 0.12 tok/s | **106.39 ± 0.23 tok/s** | +4.4% |
| `llama-bench` `tg128` | 38.64 ± 0.35 tok/s | **40.92 ± 0.13 tok/s** | +5.9% |
| 8K dense KV Peak VRAM | 5,070 MiB | 5,158 MiB (837 MiB free) | — |
| 32K dense KV Peak VRAM | 5,610 MiB | 5,734 MiB (261 MiB free) | — |

### BasinKV Long-Context Results (Windows Native, `-ctk q8_0 -ctv q8_0 -fa 1 -np 1 --load-mode dio`)

| Test | `-c` / `--basin-kv` | Input tokens | `pp` (tok/s) | `tg` (tok/s) | Peak VRAM (free) | Result |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| 2K dense | `8192` / `0` | 1,939 | 101.70 | 37.65 | 5,172 MiB (823 MiB) | `AMBER-4729-SAPPORO` |
| 2K BasinKV | `16384` / `8192` | 1,939 | 101.59 | 37.28 | 5,172 MiB (823 MiB) | `AMBER-4729-SAPPORO` (match) |
| 16K Needle | `16384` / `4096` | 13,780 | 100.82 | 36.65 | **5,078 MiB (917 MiB)** | `COBALT-9384-KYOTO` (pass) |
| 16K Needle | `16384` / `8192` | 13,780 | 99.98 | 35.77 | 5,174 MiB (821 MiB) | `COBALT-9384-KYOTO` (pass) |
| 32K Needle | `32768` / `8192` | 29,690 | 99.51 | 35.05 | **5,172 MiB (823 MiB)** | `EMERALD-6152-SENDAI` (pass) |
| **64K Needle** | **`65536` / `8192`** | **61,140** | **98.83** | **34.41** | **5,172 MiB (823 MiB)** | `CRIMSON-2048-OSAKA` (pass) |
| **131K smoke** | **`131072` / `8192`** | 41 | 75.16 | **39.11** | **5,158 MiB (837 MiB)** | `OK` (`finish=stop`) |
| 131K + Draft (`q8_0`) | `131072` / `8192` | 41 | 59.52 | 36.26 | 5,960 MiB (35 MiB) | `OK` (tight; use `q4_0` or `W=4096`) |

- Additional host RAM usage is **0 B** while `pos < W`. Once eviction starts, initial host allocation is `76.01 MiB` (`W=4096`) or `152.02 MiB` (`W=8192`), growing dynamically in 4,096-token chunks.
- Unit tests on CUDA0: `test-basin-kv` **all passed**; `test-backend-ops` **61/61 passed** (`MUL_MAT_ID_TB` 21/21, `INKLING2_nf` 36/36, `INKLING2_unsort` 4/4).

## Limitations

- **Prefill time is not reduced by BasinKV**: attention stays bounded to `O(W)`, but overall prefill remains compute-bound (~99–106 tok/s on RTX 3060 Laptop), so ~61K tokens take ~10 minutes and ~131K tokens take ~20 minutes.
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
