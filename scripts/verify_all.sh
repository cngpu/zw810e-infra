#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f /usr/local/PPU_SDK/envsetup.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=/tmp
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/zw810e_triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/zw810e_inductor_cache}"
export ACCL_LOG_LEVEL="${ACCL_LOG_LEVEL:-WARN}"

echo "=== [1/5] Build all 6 native PPU-ZW810E libraries ==="
bash kernels/ppu_kvcacheio/build.sh
bash kernels/train_ops/build.sh
bash kernels/w4a16_marlin/build.sh
bash kernels/ppu_punica/build.sh
bash integrations/mooncake_tent_ppu/scripts/build_and_test.sh --build-only
bash kernels/ppu_int8_dit/build.sh

echo "=== [2/5] Verify ppu-opt CLI (doctor + train-audit + profile) ==="
python3 -m ppu_opt.cli doctor --json > /tmp/zw810e_doctor_with_env.json
env -u LD_LIBRARY_PATH -u PPU_HOME -u CUDA_HOME PYTHONPATH="$REPO_ROOT" python3 -m ppu_opt.cli doctor --json > /tmp/zw810e_doctor_no_env.json || true
python3 -m ppu_opt.cli train-audit env --json > /tmp/zw810e_train_audit_env.json || true
python3 -c 'import json; d1=json.load(open("/tmp/zw810e_doctor_with_env.json")); d2=json.load(open("/tmp/zw810e_doctor_no_env.json")); d3=json.load(open("/tmp/zw810e_train_audit_env.json")); print("doctor with_env ok:", "checks" in d1 or "summary" in d1, "no_env ok:", "checks" in d2 or "summary" in d2, "train_audit_env ok:", "checks" in d3 or "summary" in d3)'

echo "=== [3/5] Run unified full pytest suite (Track 1 + 2 + 3 + 4 + 5 + 6 + 7) ==="
python3 -m pytest -q tests/

if [[ "${RUN_BENCHMARKS:-0}" == "1" ]]; then
  echo "=== [4/5] Run isolated sequential silicon benchmarks (Tracks 1-7) ==="
  mkdir -p results
  python3 benchmarks/bench_track1_kvcacheio.py --output results/track1_kvcacheio.json
  python3 benchmarks/bench_track2_train_ops.py --output results/track2_train_ops.json
  python3 benchmarks/bench_track3_w4a16_det.py --out results/track3_w4a16_det.json
  python3 benchmarks/bench_track4_mooncake_tent.py --output results/track4_mooncake_tent.json
  python3 benchmarks/bench_track5_punica.py --out results/track5_punica.json
  python3 -m ppu_opt.cli profile --top 10 --max-steps 2 --json-out /tmp/zw810e_track6_torch.json -- python3 benchmarks/bench_track6_profile_demo.py --mode antipatterns --steps 4
  python3 benchmarks/bench_track7_int8_dit.py --output results/track7_int8_dit.json
  echo "=== [5/5] Benchmarks complete ==="
fi
