#!/usr/bin/env bash
# Build clean upstream llama.cpp (zero patches!) for Inkling 2 Mini on RDNA4 (gfx1201).
# Includes PR #33060 (fused Inkling 2 ops) and PR #33053/#33063 (compact indexed-bias FlashAttention).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${VENDOR_DIR:-$REPO_ROOT/vendor}"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build/inkling}"
AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1201}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
JOBS="${JOBS:-4}"
# Set LLAMA_REF=master to track latest upstream, or keep the tested commit pinned.
LLAMA_REF="${LLAMA_REF:-b80ec40d090c71399d9eb42eed17f4575ddef97c}"

mkdir -p "$VENDOR_DIR" "$REPO_ROOT/bin"
SRC_DIR="$VENDOR_DIR/llama-upstream"

if [[ ! -d "$SRC_DIR/.git" ]]; then
  echo "==> [1/2] Cloning upstream ggml-org/llama.cpp into $SRC_DIR"
  git clone https://github.com/ggml-org/llama.cpp.git "$SRC_DIR"
else
  echo "==> [1/2] Updating upstream ggml-org/llama.cpp in $SRC_DIR"
  git -C "$SRC_DIR" fetch origin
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
  -DAMDGPU_TARGETS="$AMDGPU_TARGETS" \
  -DGPU_TARGETS="$AMDGPU_TARGETS" \
  -DGGML_HIP_NO_VMM=ON \
  -DGGML_BACKEND_DL=OFF \
  -DGGML_CCACHE=OFF \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF

cmake --build "$BUILD_DIR" -j"$JOBS" --target llama-server
ln -sfn "$BUILD_DIR/bin/llama-server" "$REPO_ROOT/bin/llama-server-inkling"
echo "Build complete: $REPO_ROOT/bin/llama-server-inkling"
