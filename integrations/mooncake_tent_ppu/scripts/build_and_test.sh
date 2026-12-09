#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PKG_DIR/../.." && pwd)"

if [[ -f /usr/local/PPU_SDK/envsetup.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1
  set -u
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ACCL_LOG_LEVEL="${ACCL_LOG_LEVEL:-WARN}"
export TMPDIR="${TMPDIR:-/tmp}"

CUDA_HOME="${CUDA_HOME:-/usr/local/PPU_SDK/CUDA_SDK}"
SRC_DIGEST="$(python3 -c "from integrations.mooncake_tent_ppu.barex_bridge import _compute_source_digest; print(_compute_source_digest())")"
DIGEST_SO="$PKG_DIR/libtent_barex_ppu_${SRC_DIGEST:0:16}.so"
OUT_SO="${TENT_BAREX_SO:-$DIGEST_SO}"

echo "=== [1/3] Building standalone TENT Barex engine: $OUT_SO ==="
TMP_SO="${OUT_SO}.tmp.$$.${RANDOM}"
LEGACY_TMP_SO=""
cleanup_tmp() {
  rm -f "$TMP_SO" ${LEGACY_TMP_SO:+"$LEGACY_TMP_SO"}
}
trap cleanup_tmp EXIT

g++ -O2 -shared -fPIC -std=c++17 -Wall -Wextra \
  -DCMAKE_INCLUDE=1 \
  -DTENT_BAREX_SOURCE_SHA256="\"${SRC_DIGEST}\"" \
  -I"$PKG_DIR/csrc" \
  -I/usr/include \
  -I"$CUDA_HOME/include" \
  "$PKG_DIR/csrc/tent_barex_engine.cpp" \
  -L/usr/lib -L/usr/lib64 -L"$CUDA_HOME/lib64" \
  -Wl,-rpath,"$CUDA_HOME/lib64:/usr/lib:/usr/lib64" \
  -laccl_barex -libverbs -lcudart -lcuda -lpthread \
  -o "$TMP_SO"

mv -f "$TMP_SO" "$OUT_SO"

if [[ "$OUT_SO" != "$PKG_DIR/libtent_barex_ppu.so" ]]; then
  LEGACY_TMP_SO="$PKG_DIR/.libtent_barex_ppu.so.tmp.$$.${RANDOM}"
  cp -f "$OUT_SO" "$LEGACY_TMP_SO"
  mv -f "$LEGACY_TMP_SO" "$PKG_DIR/libtent_barex_ppu.so"
fi

ls -lh "$OUT_SO"

if [[ "${1:-}" == "--build-only" ]]; then
  exit 0
fi

echo "=== [2/3] Running Track 4 pytest suite ==="
python3 -m pytest -v "$REPO_ROOT/tests/test_track4_mooncake_tent.py"

if [[ "${RUN_BENCHMARK:-0}" == "1" ]]; then
  echo "=== [3/3] Running Track 4 loopback benchmark ==="
  python3 "$REPO_ROOT/benchmarks/bench_track4_mooncake_tent.py" \
    --output "$REPO_ROOT/results/track4_mooncake_tent.json"
else
  echo "=== [3/3] Skipping benchmark (set RUN_BENCHMARK=1 to run) ==="
fi
