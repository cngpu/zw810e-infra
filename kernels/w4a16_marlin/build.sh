#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="${SCRIPT_DIR}/csrc"
CACHE_DIR="${ZW810E_W4A16_CACHE_DIR:-${HOME}/.cache/zw810e_infra/w4a16_marlin}"

mkdir -p "${CACHE_DIR}"

if [ -f "/usr/local/PPU_SDK/envsetup.sh" ] && [ -z "${PPU_SDK:-}" ]; then
    # shellcheck disable=SC1091
    source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1 || true
fi

NVCC_BIN="${NVCC:-}"
if [ -z "${NVCC_BIN}" ]; then
    if [ -x "/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc" ]; then
        NVCC_BIN="/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc"
    else
        NVCC_BIN="$(command -v nvcc)"
    fi
fi

ARCH="${ZW810E_CUDA_ARCH:-sm_80}"
NVCC_VER="$("${NVCC_BIN}" --version 2>&1 | tr '\n' ' ' || true)"

# Canonical cache key shared identically with kernels/w4a16_marlin/ops.py
DIGEST="$(
    {
        cat "${CSRC_DIR}/w4a16_gemm.h"
        cat "${CSRC_DIR}/w4a16_gemm.cu"
        cat "${SCRIPT_DIR}/build.sh"
        printf '\nARCH=%s\nNVCC_VER=%s\n' "${ARCH}" "${NVCC_VER}"
    } | sha256sum | cut -c1-12
)"

OUT_SO="${CACHE_DIR}/libppu_w4a16_${ARCH}_${DIGEST}.so"

if [ "${1:-}" = "--print-path" ]; then
    echo "${OUT_SO}"
    exit 0
fi

if [ -f "${OUT_SO}" ] && [ "${ZW810E_FORCE_REBUILD:-0}" != "1" ]; then
    echo "[ppu_w4a16] Cache hit: ${OUT_SO}"
    exit 0
fi

echo "[ppu_w4a16] Building ${OUT_SO} with ${NVCC_BIN} (-arch=${ARCH})..."
"${NVCC_BIN}" \
    -O3 \
    -std=c++17 \
    -arch="${ARCH}" \
    --shared \
    -Xcompiler -fPIC \
    -lineinfo \
    -I"${CSRC_DIR}" \
    "${CSRC_DIR}/w4a16_gemm.cu" \
    -o "${OUT_SO}.tmp.$$"

mv -f "${OUT_SO}.tmp.$$" "${OUT_SO}"
echo "[ppu_w4a16] Built ${OUT_SO}"
