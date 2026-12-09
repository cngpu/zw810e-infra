#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${DIR}/csrc/ppu_kvcacheio.cu"
HDR="${DIR}/csrc/ppu_kvcacheio.h"
SELF="${DIR}/build.sh"

# Resolve PPU SDK paths without mutating system installation
PPU_SDK="${PPU_SDK:-/usr/local/PPU_SDK}"
CUDA_SDK="${CUDA_PATH:-${PPU_SDK}/CUDA_SDK}"
NVCC_BIN="${NVCC:-${CUDA_SDK}/bin/nvcc}"
HGCC_BIN="${HGCC:-${PPU_SDK}/bin/hgcc}"
SDK_RELEASE="${PPU_SDK}/release.yaml"

if [[ -x "${NVCC_BIN}" ]]; then
    COMPILER_KIND="nvcc"
    COMPILER_BIN="${NVCC_BIN}"
    COMPILER_VER="$("${NVCC_BIN}" --version 2>&1 || true)"
elif [[ -x "${HGCC_BIN}" ]]; then
    COMPILER_KIND="hgcc"
    COMPILER_BIN="${HGCC_BIN}"
    COMPILER_VER="$("${HGCC_BIN}" --version 2>&1 || true)"
else
    echo "ERROR: Neither nvcc (${NVCC_BIN}) nor hgcc (${HGCC_BIN}) found." >&2
    exit 1
fi

SDK_RELEASE_TEXT=""
if [[ -f "${SDK_RELEASE}" ]]; then
    SDK_RELEASE_TEXT="$(cat "${SDK_RELEASE}")"
fi

# Full content + toolchain SHA-256 digest (Fix #10):
# Any change to build.sh, .cu, .h, compiler binary/version, or PPU_SDK release.yaml invalidates cache!
BUILD_DIGEST="$({
    printf 'compiler=%s\npath=%s\nver=%s\nsdk_release=%s\n' \
        "${COMPILER_KIND}" "${COMPILER_BIN}" "${COMPILER_VER}" "${SDK_RELEASE_TEXT}"
    sha256sum "${SELF}" "${SRC}" "${HDR}"
} | sha256sum | awk '{print $1}')"

if [[ "${1:-}" == "--print-digest" ]]; then
    printf '%s\n' "${BUILD_DIGEST}"
    exit 0
fi

CACHE_DIR="${ZW810E_BUILD_CACHE:-${HOME}/.cache/zw810e_infra/ppu_kvcacheio}"
SO_PATH="${1:-${CACHE_DIR}/libppu_kvcacheio.so}"
DIGEST_FILE="${SO_PATH}.sha256"
OUT_DIR="$(dirname "${SO_PATH}")"
mkdir -p "${OUT_DIR}"

if [[ -f "${SO_PATH}" && -f "${DIGEST_FILE}" ]]; then
    PREV_DIGEST="$(cat "${DIGEST_FILE}" 2>/dev/null || true)"
    if [[ "${PREV_DIGEST}" == "${BUILD_DIGEST}" ]]; then
        echo "${SO_PATH} is up to date (sha256=${BUILD_DIGEST:0:16})."
        exit 0
    fi
fi

TMP_DIR="$(mktemp -d "${OUT_DIR}/.ppu_kvcacheio_build.XXXXXX")"
TMP_SO="${TMP_DIR}/libppu_kvcacheio.so"
TMP_DIGEST="${TMP_DIR}/libppu_kvcacheio.so.sha256"
trap 'rm -rf -- "${TMP_DIR}"' EXIT

if [[ "${COMPILER_KIND}" == "nvcc" ]]; then
    # PPU-ZW810E (Beethoven / ppu_10) targets sm_80 via CUDA 12.8 compat toolchain
    "${NVCC_BIN}" \
        -arch=sm_80 \
        -O3 -std=c++17 \
        --threads 2 \
        -shared \
        -Xcompiler "-fPIC -pthread -O3" \
        -I"${DIR}/csrc" \
        "${SRC}" \
        -o "${TMP_SO}" \
        -L"${CUDA_SDK}/lib64" -lcudart \
        -Wl,-rpath,"${CUDA_SDK}/lib64" -Wl,-rpath,"${PPU_SDK}/lib"
else
    # Fallback to native hgcc; ALWAYS explicitly target ppu001 for ZW810E (default is ppu0015!)
    "${HGCC_BIN}" \
        --gpu-architecture=ppu001 \
        -O3 -std=c++17 \
        -shared -fPIC -pthread \
        -I"${DIR}/csrc" \
        "${SRC}" \
        -o "${TMP_SO}" \
        -L"${CUDA_SDK}/lib64" -L"${PPU_SDK}/lib" -lcudart \
        -Wl,-rpath,"${CUDA_SDK}/lib64" -Wl,-rpath,"${PPU_SDK}/lib"
fi

printf '%s\n' "${BUILD_DIGEST}" > "${TMP_DIGEST}"
mv -f -- "${TMP_SO}" "${SO_PATH}"
mv -f -- "${TMP_DIGEST}" "${DIGEST_FILE}"
echo "Built ${SO_PATH} successfully (sha256=${BUILD_DIGEST:0:16})."
