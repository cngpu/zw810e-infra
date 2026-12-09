"""
Honest silicon benchmark suite for Track 3 on Alibaba T-Head PPU-ZW810E (ppu_10):
  1. W4A16 (`ppu_w4a16`) vs THREE explicit baselines across M in {1, 4, 8, 16, 32, 64, 128}:
     - Native BF16 `F.linear` (`bf16_ms`)
     - Pre-dequantized cached-BF16 `F.linear` (`cached_dequant_bf16_ms`, compute floor if 4x VRAM were spent)
     - On-the-fly `w4a16_dequantize` + `F.linear` (`dequant_matmul_ms`, VRAM-compressed baseline)
     - Reports ms, logical W4 I/O GB/s, logical effective throughput GB/s, speedups, and accuracy
     - Uses accurate model labels: Qwen3-8B_proj (4096x4096), Qwen3-8B_mlp (4096x12288),
       Llama3-8B_mlp (4096x14336), Qwen2.5-72B_proj (8192x8192), Llama3-70B_mlp (8192x28672).
  2. Batch-Invariant Determinism Guard (`ppu_opt.batch_invariant_mode`):
     - Baseline vs Guarded max abs diff across BS=1, 4, 8, 32/64 (Linear, SDPA, FA2)
     - Honest latency overhead measurement
  3. `ppu-opt doctor --json` hardware/environment diagnostic snapshot

Writes verified JSON results to `results/track3_w4a16_det.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch
import torch.nn.functional as F

import ppu_opt
from kernels.w4a16_marlin import (
    DEFAULT_DECODE_MAX_M,
    DEFAULT_MARLIN_MAX_M,
    quantize_w4a16,
    w4a16_dequantize,
    w4a16_dequantize_ref_fp32,
    w4a16_linear,
)


def _bench_cuda_ms(fn: Callable[[], Any], warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def benchmark_w4a16() -> Dict[str, Any]:
    shapes = [
        ("Qwen3-8B_proj", 4096, 4096),
        ("Qwen3-8B_mlp", 4096, 12288),
        ("Llama3-8B_mlp", 4096, 14336),
        ("Qwen2.5-72B_proj", 8192, 8192),
        ("Llama3-70B_mlp", 8192, 28672),
    ]
    m_values = [1, 4, 8, 16, 32, 64, 128]
    group_size = 128
    dtype = torch.bfloat16

    results: List[Dict[str, Any]] = []
    torch.manual_seed(42)

    for label, K, N in shapes:
        w = torch.randn(N, K, device="cuda", dtype=dtype) * (1.0 / math.sqrt(K))
        pw = quantize_w4a16(w, group_size=group_size, symmetric=True, dtype=dtype)
        w_deq_cached = w4a16_dequantize(pw.qweight, pw.scales, pw.zeros, group_size=group_size)
        w_ref = w4a16_dequantize_ref_fp32(pw.qweight, pw.scales, pw.zeros, group_size)

        w4_weight_bytes = (K * N) // 2 + (N * (K // group_size)) * 2
        bf16_weight_bytes = K * N * 2

        shape_entries: List[Dict[str, Any]] = []
        for M in m_values:
            x = torch.randn(M, K, device="cuda", dtype=dtype)

            y_auto = w4a16_linear(x, pw.qweight, pw.scales, pw.zeros, group_size=group_size, mode="auto")
            y_ref = F.linear(x.float(), w_ref)
            diff = (y_auto.float() - y_ref).abs()
            max_abs_err = diff.max().item()
            rmse = torch.sqrt(diff.pow(2).mean()).item()
            cos_sim = F.cosine_similarity(y_auto.float().flatten(), y_ref.flatten(), dim=0).item()

            t_bf16 = _bench_cuda_ms(lambda: F.linear(x, w))
            t_cached_deq = _bench_cuda_ms(lambda: F.linear(x, w_deq_cached))
            t_dqm = _bench_cuda_ms(
                lambda: w4a16_linear(
                    x, pw.qweight, pw.scales, pw.zeros, group_size=group_size, mode="dequant_matmul"
                )
            )
            t_auto = _bench_cuda_ms(
                lambda: w4a16_linear(
                    x, pw.qweight, pw.scales, pw.zeros, group_size=group_size, mode="auto"
                )
            )

            selected_mode = (
                "decode"
                if M <= DEFAULT_DECODE_MAX_M
                else (
                    "marlin"
                    if (M <= DEFAULT_MARLIN_MAX_M and (N * K) > (4096 * 4096))
                    else "dequant_matmul"
                )
            )

            # Distinguish logical W4 I/O throughput vs effective total memory traffic:
            # - Fused decode/marlin reads W4 + scales + X and writes Y once.
            # - dequant_matmul reads W4 + scales, writes full BF16 W, then reads BF16 W + X and writes Y.
            logical_io_bytes = w4_weight_bytes + (M * K + M * N) * 2
            logical_effective_bytes = (
                logical_io_bytes
                if selected_mode != "dequant_matmul"
                else (logical_io_bytes + 2 * bf16_weight_bytes)
            )
            logical_io_gbps = logical_io_bytes / (t_auto * 1e6)
            logical_effective_gbps = logical_effective_bytes / (t_auto * 1e6)

            shape_entries.append(
                {
                    "M": M,
                    "selected_mode": selected_mode,
                    "bf16_ms": round(t_bf16, 4),
                    "cached_dequant_bf16_ms": round(t_cached_deq, 4),
                    "dequant_matmul_ms": round(t_dqm, 4),
                    "w4a16_auto_ms": round(t_auto, 4),
                    "logical_io_gbps": round(logical_io_gbps, 1),
                    "logical_effective_gbps": round(logical_effective_gbps, 1),
                    "speedup_vs_bf16": round(t_bf16 / t_auto, 2),
                    "speedup_vs_cached_dequant_bf16": round(t_cached_deq / t_auto, 2),
                    "speedup_vs_dequant_matmul": round(t_dqm / t_auto, 2),
                    "accuracy": {
                        "max_abs_err": round(max_abs_err, 6),
                        "rmse": round(rmse, 6),
                        "cosine_sim": round(cos_sim, 6),
                    },
                }
            )
            del x, y_auto, y_ref

        results.append(
            {
                "label": label,
                "K": K,
                "N": N,
                "group_size": group_size,
                "dtype": "bfloat16",
                "w4_weight_mib": round(w4_weight_bytes / (1024 * 1024), 2),
                "bf16_weight_mib": round(bf16_weight_bytes / (1024 * 1024), 2),
                "measurements": shape_entries,
            }
        )
        del w, pw, w_deq_cached, w_ref
        torch.cuda.empty_cache()

    return {
        "dispatch_policy": {
            "decode_max_m": DEFAULT_DECODE_MAX_M,
            "marlin_max_m": DEFAULT_MARLIN_MAX_M,
            "large_m_path": "dequant_matmul",
        },
        "shapes": results,
    }


def benchmark_determinism() -> Dict[str, Any]:
    torch.manual_seed(42)
    linear_results = []
    for K, N in [(4096, 4096), (8192, 8192)]:
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        x = torch.randn(64, K, device="cuda", dtype=torch.bfloat16)

        base_y64 = F.linear(x, w)
        base_y1 = F.linear(x[:1], w)
        base_diff_1_vs_64 = (base_y1 - base_y64[:1]).abs().max().item()
        base_ms_1 = _bench_cuda_ms(lambda: F.linear(x[:1], w))
        base_ms_32 = _bench_cuda_ms(lambda: F.linear(x[:32], w))

        with ppu_opt.batch_invariant_mode():
            guard_y64 = F.linear(x, w)
            guard_y1 = F.linear(x[:1], w)
            guard_y8 = F.linear(x[:8], w)
            guard_y32 = F.linear(x[:32], w)
            guard_max_diff = max(
                (guard_y1 - guard_y64[:1]).abs().max().item(),
                (guard_y8 - guard_y64[:8]).abs().max().item(),
                (guard_y32 - guard_y64[:32]).abs().max().item(),
            )
            guard_ms_1 = _bench_cuda_ms(lambda: F.linear(x[:1], w))
            guard_ms_32 = _bench_cuda_ms(lambda: F.linear(x[:32], w))

        linear_results.append(
            {
                "shape": f"{K}x{N}",
                "dtype": "bfloat16",
                "baseline_bs1_vs_bs64_max_diff": base_diff_1_vs_64,
                "guarded_bs1_8_32_vs_bs64_max_diff": guard_max_diff,
                "bs1_baseline_ms": round(base_ms_1, 4),
                "bs1_guarded_ms": round(guard_ms_1, 4),
                "bs1_overhead_ratio": round(guard_ms_1 / base_ms_1, 2),
                "bs32_baseline_ms": round(base_ms_32, 4),
                "bs32_guarded_ms": round(guard_ms_32, 4),
                "bs32_overhead_ratio": round(guard_ms_32 / base_ms_32, 2),
            }
        )
        del w, x
        torch.cuda.empty_cache()

    attn_results = []
    for label, q_len, kv_len, causal in [
        ("decode_q1_kv2048", 1, 2048, False),
        ("chunked_q16_kv2048", 16, 2048, False),
        ("prefill_causal_512", 512, 512, True),
    ]:
        q = torch.randn(16, 16, q_len, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(16, 16, kv_len, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(16, 16, kv_len, 128, device="cuda", dtype=torch.bfloat16)

        base_o16 = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        base_o1 = F.scaled_dot_product_attention(q[:1], k[:1], v[:1], is_causal=causal)
        base_diff = (base_o1 - base_o16[:1]).abs().max().item()
        base_ms_16 = _bench_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal))

        with ppu_opt.batch_invariant_mode():
            guard_o16 = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            guard_o1 = F.scaled_dot_product_attention(q[:1], k[:1], v[:1], is_causal=causal)
            guard_o4 = F.scaled_dot_product_attention(q[:4], k[:4], v[:4], is_causal=causal)
            guard_diff = max(
                (guard_o1 - guard_o16[:1]).abs().max().item(),
                (guard_o4 - guard_o16[:4]).abs().max().item(),
            )
            guard_ms_16 = _bench_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal))

        attn_results.append(
            {
                "case": label,
                "q_len": q_len,
                "kv_len": kv_len,
                "causal": causal,
                "baseline_bs1_vs_bs16_max_diff": base_diff,
                "guarded_bs1_4_vs_bs16_max_diff": guard_diff,
                "bs16_baseline_ms": round(base_ms_16, 4),
                "bs16_guarded_ms": round(guard_ms_16, 4),
                "bs16_overhead_ratio": round(guard_ms_16 / base_ms_16, 2),
            }
        )
        del q, k, v
        torch.cuda.empty_cache()

    return {
        "linear": linear_results,
        "attention": attn_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 3 silicon benchmarks on PPU-ZW810E.")
    parser.add_argument(
        "--out",
        type=str,
        default="results/track3_w4a16_det.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    doctor_report = ppu_opt.run_doctor()
    w4a16_report = benchmark_w4a16()
    det_report = benchmark_determinism()

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
            "total_memory_mib": props.total_memory // (1024 * 1024),
            "l2_cache_mib": props.L2_cache_size // (1024 * 1024),
        },
        "w4a16_benchmark": w4a16_report,
        "determinism_benchmark": det_report,
        "doctor_snapshot": doctor_report,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[track3] Saved benchmark results to {out_path}")

    print("\n=== W4A16 Summary (BF16, G=128) ===")
    for s in w4a16_report["shapes"]:
        print(f"Shape {s['label']} ({s['K']}x{s['N']}, W4={s['w4_weight_mib']} MiB vs BF16={s['bf16_weight_mib']} MiB):")
        for m in s["measurements"]:
            print(
                f"  M={m['M']:3d} [{m['selected_mode']:14s}]: "
                f"W4={m['w4a16_auto_ms']:.4f}ms (log={m['logical_io_gbps']:6.1f}GB/s eff={m['logical_effective_gbps']:6.1f}GB/s) | "
                f"BF16={m['bf16_ms']:.4f}ms ({m['speedup_vs_bf16']:.2f}x) | "
                f"deq+mm={m['dequant_matmul_ms']:.4f}ms ({m['speedup_vs_dequant_matmul']:.2f}x) | "
                f"cos={m['accuracy']['cosine_sim']:.6f}"
            )

    print("\n=== Batch-Invariant Determinism Summary ===")
    for row in det_report["linear"]:
        print(
            f"  Linear {row['shape']}: base_diff={row['baseline_bs1_vs_bs64_max_diff']} -> "
            f"guarded_diff={row['guarded_bs1_8_32_vs_bs64_max_diff']} | "
            f"BS32 overhead={row['bs32_overhead_ratio']:.2f}x ({row['bs32_baseline_ms']}ms -> {row['bs32_guarded_ms']}ms)"
        )
    for row in det_report["attention"]:
        print(
            f"  Attn {row['case']}: base_diff={row['baseline_bs1_vs_bs16_max_diff']} -> "
            f"guarded_diff={row['guarded_bs1_4_vs_bs16_max_diff']} | "
            f"BS16 overhead={row['bs16_overhead_ratio']:.2f}x ({row['bs16_baseline_ms']}ms -> {row['bs16_guarded_ms']}ms)"
        )


if __name__ == "__main__":
    main()
