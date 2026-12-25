#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SRC="${LLAMA_CPP_DIR:-${ROOT}/llama.cpp}"
BUILD="${BUILD_DIR:-${HOME}/.cache/neutrino2-cuda-build}"
OUT="${OUT_DIR:-${ROOT}/bin}"
CUDA_ARCH="${CUDA_ARCH:-native}"
CC_BIN="${CC:-gcc}"
CXX_BIN="${CXX:-g++}"
CUDA_HOST_CXX="${CUDAHOSTCXX:-${CXX_BIN}}"
NPROC="${BUILD_JOBS:-$(nproc)}"

if [[ ! -f "${SRC}/CMakeLists.txt" ]]; then
  echo "Error: llama.cpp source not found at ${SRC}" >&2
  exit 1
fi

echo "=== Configuring llama.cpp (CUDA, arch=${CUDA_ARCH}, CC=${CC_BIN}, CXX=${CXX_BIN}) ==="
cmake -S "${SRC}" -B "${BUILD}" \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DGGML_CUDA_GRAPHS=ON \
  -DCMAKE_C_COMPILER="${CC_BIN}" \
  -DCMAKE_CXX_COMPILER="${CXX_BIN}" \
  -DCMAKE_CUDA_HOST_COMPILER="${CUDA_HOST_CXX}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_CURL=OFF

echo "=== Building targets (jobs=${NPROC}) ==="
cmake --build "${BUILD}" --target test-basin-kv test-backend-ops llama-server llama-cli llama-bench -j"${NPROC}"

echo "=== Copying artifacts to ${OUT} ==="
mkdir -p "${OUT}"
cp -f \
  "${BUILD}/bin/test-basin-kv" \
  "${BUILD}/bin/test-backend-ops" \
  "${BUILD}/bin/llama-server" \
  "${BUILD}/bin/llama-cli" \
  "${BUILD}/bin/llama-bench" \
  "${OUT}/"
cp -af "${BUILD}/bin/"lib*.so* "${OUT}/" 2>/dev/null || true
find "${BUILD}" -maxdepth 3 -name 'lib*.so*' -exec cp -af {} "${OUT}/" \;

echo "=== Build artifacts ==="
ls -lh "${OUT}/"
