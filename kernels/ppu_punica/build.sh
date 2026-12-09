#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="${SCRIPT_DIR}/csrc"
CACHE_DIR="${ZW810E_PUNICA_CACHE_DIR:-${HOME}/.cache/zw810e_infra/ppu_punica}"

mkdir -p "${CACHE_DIR}"

if [ -f "/usr/local/PPU_SDK/envsetup.sh" ] && [ -z "${PPU_SDK:-}" ]; then
    set +u
    # shellcheck disable=SC1091
    source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1 || true
    set -u
fi

COMPILER_KIND="nvcc"
COMPILER_BIN="${NVCC:-}"
if [ -z "${COMPILER_BIN}" ]; then
    if [ -x "/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc" ]; then
        COMPILER_BIN="/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc"
    elif command -v nvcc >/dev/null 2>&1; then
        COMPILER_BIN="$(command -v nvcc)"
    elif [ -n "${HGCC:-}" ] && [ -x "${HGCC}" ]; then
        COMPILER_KIND="hgcc"
        COMPILER_BIN="${HGCC}"
    elif [ -x "/usr/local/PPU_SDK/bin/hgcc" ]; then
        COMPILER_KIND="hgcc"
        COMPILER_BIN="/usr/local/PPU_SDK/bin/hgcc"
    elif command -v hgcc >/dev/null 2>&1; then
        COMPILER_KIND="hgcc"
        COMPILER_BIN="$(command -v hgcc)"
    else
        echo "ERROR: neither nvcc nor hgcc found. Source /usr/local/PPU_SDK/envsetup.sh first." >&2
        exit 1
    fi
fi

if [ "${COMPILER_KIND}" = "nvcc" ]; then
    ARCH="${ZW810E_CUDA_ARCH:-sm_80}"
else
    ARCH="${ZW810E_PPU_ARCH:-ppu001}"
fi

COMPILER_VER="$("${COMPILER_BIN}" --version 2>&1 | tr '\n' ' ' || true)"

# Canonical SHA-256 cache digest shared identically with kernels/ppu_punica/ops.py
DIGEST="$(
    {
        cat "${CSRC_DIR}/punica_ppu.h"
        cat "${CSRC_DIR}/punica_ppu.cu"
        cat "${SCRIPT_DIR}/build.sh"
        printf '\nKIND=%s\nARCH=%s\nCOMPILER_VER=%s\n' "${COMPILER_KIND}" "${ARCH}" "${COMPILER_VER}"
    } | sha256sum | cut -c1-16
)"

OUT_SO="${CACHE_DIR}/libppu_punica_${ARCH}_${DIGEST}.so"

if [ "${1:-}" = "--print-digest" ]; then
    echo "${DIGEST}"
    exit 0
fi

if [ "${1:-}" = "--print-path" ]; then
    echo "${OUT_SO}"
    exit 0
fi

if [ -f "${OUT_SO}" ] && [ "${ZW810E_FORCE_REBUILD:-0}" != "1" ]; then
    echo "[ppu_punica] Cache hit: ${OUT_SO}"
    exit 0
fi

MAX_JOBS="${MAX_JOBS:-2}"
export MAKEFLAGS="-j${MAX_JOBS}"

TMP_SO="${OUT_SO}.tmp.$$"
trap 'rm -f "${TMP_SO}"' EXIT

echo "[ppu_punica] Building ${OUT_SO} with ${COMPILER_BIN} (${COMPILER_KIND}, arch=${ARCH})..."
# Strictly NO --use_fast_math / -ffast-math so FP32 epilogues & rounding remain IEEE-safe.
if [ "${COMPILER_KIND}" = "nvcc" ]; then
    "${COMPILER_BIN}" \
        -O3 \
        -std=c++17 \
        -arch="${ARCH}" \
        --shared \
        -Xcompiler -fPIC \
        -lineinfo \
        -I"${CSRC_DIR}" \
        "${CSRC_DIR}/punica_ppu.cu" \
        -o "${TMP_SO}"
else
    "${COMPILER_BIN}" \
        -O3 \
        -std=c++17 \
        --gpu-architecture="${ARCH}" \
        -shared \
        -fPIC \
        -I"${CSRC_DIR}" \
        "${CSRC_DIR}/punica_ppu.cu" \
        -o "${TMP_SO}"
fi

mv -f "${TMP_SO}" "${OUT_SO}"
echo "[ppu_punica] Built ${OUT_SO}"
