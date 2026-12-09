#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="${SCRIPT_DIR}/csrc"

# Default output directory in user cache (never mutates system packages).
CACHE_ROOT="${ZW810E_BUILD_CACHE:-${HOME}/.cache/zw810e_infra/train_ops}"
OUT_SO="${1:-${CACHE_ROOT}/libppu_train_ops.so}"
OUT_DIR="$(dirname "${OUT_SO}")"
OBJ_DIR="${OUT_DIR}/obj_$$"

mkdir -p "${OUT_DIR}" "${OBJ_DIR}"
cleanup() {
    rm -rf "${OBJ_DIR}"
}
trap cleanup EXIT

# Locate nvcc (PPU CUDA 12.8 compat SDK or standard CUDA).
if [[ -n "${NVCC:-}" && -x "${NVCC}" ]]; then
    NVCC_BIN="${NVCC}"
elif [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
    NVCC_BIN="${CUDA_HOME}/bin/nvcc"
elif [[ -x "/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc" ]]; then
    NVCC_BIN="/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
else
    echo "ERROR: nvcc not found. Source /usr/local/PPU_SDK/envsetup.sh or set NVCC/CUDA_HOME." >&2
    exit 1
fi

ARCH="${PPU_CUDA_ARCH:-sm_80}"
MAX_JOBS="${MAX_JOBS:-2}"

# Strictly NO --use_fast_math / -ffast-math so SwiGLU extreme-value math stays IEEE-safe.
NVCC_FLAGS=(
    -O3
    -std=c++17
    "-arch=${ARCH}"
    --compiler-options "-fPIC"
    -I"${CSRC_DIR}"
)

SOURCES=(
    "${CSRC_DIR}/fused_vision_rope_3d.cu"
    "${CSRC_DIR}/fused_swiglu.cu"
    "${CSRC_DIR}/fused_rmsnorm.cu"
    "${CSRC_DIR}/fused_dit_adaln_modulate.cu"
)

OBJECTS=()
PIDS=()
for src in "${SOURCES[@]}"; do
    base="$(basename "${src}" .cu)"
    obj="${OBJ_DIR}/${base}.o"
    OBJECTS+=("${obj}")
    "${NVCC_BIN}" "${NVCC_FLAGS[@]}" -c "${src}" -o "${obj}" &
    PIDS+=($!)
    if [[ ${#PIDS[@]} -ge ${MAX_JOBS} ]]; then
        wait "${PIDS[0]}"
        PIDS=("${PIDS[@]:1}")
    fi
done

for pid in "${PIDS[@]}"; do
    wait "${pid}"
done

TMP_SO="${OUT_SO}.tmp.$$"
"${NVCC_BIN}" "-arch=${ARCH}" -shared -Xcompiler -fPIC "${OBJECTS[@]}" -o "${TMP_SO}"
mv -f "${TMP_SO}" "${OUT_SO}"
echo "${OUT_SO}"
