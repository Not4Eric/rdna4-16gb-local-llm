#!/usr/bin/env bash
# Build stew675/llama.cpp (rdna-boosts r403+) for Inkling 2 Mini on RDNA4 (gfx1201).
# Rebased onto upstream 81a22ceb7 (includes PR #33060 fused Inkling 2 ops, PR #33053/#33063 compact FA,
# PR #33133 inkling2_loop moe-cache fix) plus all 19 RDNA4 kernel blocks (mmvq-moe, MWR fold, WMMA FA,
# streamed --kv-window, and --moe-cache-mib).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${VENDOR_DIR:-$REPO_ROOT/vendor}"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build/inkling}"
AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1201}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
JOBS="${JOBS:-6}"
# Set LLAMA_REF=rdna-boosts to track latest, or keep the tested r403 commit pinned.
LLAMA_REF="${LLAMA_REF:-22658f1}"

mkdir -p "$VENDOR_DIR" "$REPO_ROOT/bin"
SRC_DIR="$VENDOR_DIR/llama-rdna-boosts"

if [[ ! -d "$SRC_DIR/.git" ]]; then
  echo "==> [1/2] Cloning stew675/llama.cpp (rdna-boosts) into $SRC_DIR"
  git clone --branch rdna-boosts --single-branch https://github.com/stew675/llama.cpp.git "$SRC_DIR"
else
  echo "==> [1/2] Updating stew675/llama.cpp (rdna-boosts) in $SRC_DIR"
  git -C "$SRC_DIR" fetch origin rdna-boosts
fi
git -C "$SRC_DIR" checkout "$LLAMA_REF"

echo "==> [2/2] Configuring & compiling llama-server for $AMDGPU_TARGETS (JOBS=$JOBS)"
HIP_CXX="$ROCM_PATH/lib/llvm/bin/clang++"
[[ -x "$HIP_CXX" ]] || HIP_CXX="$(command -v hipcc || true)"

cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$HIP_CXX" \
  -DGGML_HIP=ON \
  -DGGML_HIP_ROCWMMA_FATTN=ON \
  -DGGML_CUDA_FA_QUANTS="f16-f16;q4_0-q4_0;q8_0-q8_0;bf16-bf16;f8_e4m3-f8_e4m3" \
  -DAMDGPU_TARGETS="$AMDGPU_TARGETS" \
  -DGPU_TARGETS="$AMDGPU_TARGETS" \
  -DGGML_NATIVE=ON \
  -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "$BUILD_DIR" -j"$JOBS" --target llama-server
ln -sfn "$BUILD_DIR/bin/llama-server" "$REPO_ROOT/bin/llama-server-inkling"
echo "Build complete: $REPO_ROOT/bin/llama-server-inkling"
