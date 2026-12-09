#!/usr/bin/env python3
"""
Honest Silicon Benchmarks for Track 1 (`LMCache-for-PPU` + `ppu_kvcacheio`) on PPU-ZW810E.

Measures:
  1. Bulk PCIe Gen5 x8 ceiling (Pinned H2D / D2H vs Pageable H2D / D2H)
  2. Matched-layout scattered KV transfer sweep across 8 KB / 16 KB / 64 KB / 128 KB pages
     (identical 32-layer `[2, num_blocks, block_size=16, num_kv_heads, head_dim]` geometry,
     64 MiB total BF16 payload, identical scattered block IDs across ALL 4 methods):
       - Naive Python per-page `.copy_()` loop
       - C++ scattered `cudaMemcpyAsync` loop (Mode A, COALESCE_NONE)
       - Mode B (`ppu_kvcacheio` vectorized uint4 GPU staging + bulk PCIe DMA)
       - LMCache-native `multi_layer_kv_transfer` via `PPUGPUConnector` (`KV_2LTD` <-> paged KV)
  3. Mode C (`AsyncLayerwiseKVPrefetcher`) DMA-compute overlap % & end-to-end KV restore +
     suffix attention/MLP execution vs true causal 32-layer synthetic BF16 prefill across
     16K / 32K / 64K context lengths.

Keeps peak GPU VRAM well under 4 GiB (safe on shared 96 GiB PPU).
Outputs structured JSON to `results/track1_kvcacheio.json` (or `--output`).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_func as _flash_attn_func  # type: ignore
except Exception:
    _flash_attn_func = None

from integrations.lmcache_ppu import PPUGPUConnector, PPUMemoryObj
from kernels.ppu_kvcacheio import (
    COALESCE_NONE,
    LAYOUT_2_NB_BS_NH_HS,
    AsyncLayerwiseKVPrefetcher,
    PPUKVCacheEngine,
    alloc_pinned_tensor,
)

PCIE_GEN5_X8_THEORETICAL_GBS = 32.0


def bench_cuda_ms(
    fn: Callable[[], None],
    *,
    warmup: int = 3,
    iters: int = 10,
) -> Dict[str, float]:
    """Measure GPU-event latency in ms (median, mean, min, p95)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms: List[float] = []
    for _ in range(iters):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        fn()
        end_ev.record()
        torch.cuda.synchronize()
        times_ms.append(float(start_ev.elapsed_time(end_ev)))

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def gbs(total_bytes: int, ms: float) -> float:
    if ms <= 0:
        return 0.0
    return round((total_bytes / 1e9) / (ms / 1e3), 3)


def bench_bulk_pcie_ceiling() -> Dict[str, Any]:
    """Section 1: Pinned vs Pageable bulk PCIe Gen5 x8 H2D & D2H ceiling."""
    results: Dict[str, Any] = {
        "theoretical_pcie_gen5_x8_gbs": PCIE_GEN5_X8_THEORETICAL_GBS,
        "sizes_mib": {},
    }
    for mib in (16, 64, 128, 256):
        nbytes = mib * 1024 * 1024
        d_buf = torch.empty((nbytes,), dtype=torch.uint8, device="cuda:0")
        h_pin = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
        h_pin.fill_(0x5A)

        t_h2d_pin = bench_cuda_ms(lambda: d_buf.copy_(h_pin, non_blocking=True), warmup=3, iters=12)
        t_d2h_pin = bench_cuda_ms(lambda: h_pin.copy_(d_buf, non_blocking=True), warmup=3, iters=12)

        entry: Dict[str, Any] = {
            "bytes": nbytes,
            "pinned_h2d_ms": t_h2d_pin["median_ms"],
            "pinned_h2d_gbs": gbs(nbytes, t_h2d_pin["median_ms"]),
            "pinned_h2d_pct_gen5x8": round(100.0 * gbs(nbytes, t_h2d_pin["median_ms"]) / PCIE_GEN5_X8_THEORETICAL_GBS, 2),
            "pinned_d2h_ms": t_d2h_pin["median_ms"],
            "pinned_d2h_gbs": gbs(nbytes, t_d2h_pin["median_ms"]),
            "pinned_d2h_pct_gen5x8": round(100.0 * gbs(nbytes, t_d2h_pin["median_ms"]) / PCIE_GEN5_X8_THEORETICAL_GBS, 2),
        }

        if mib == 64:
            h_page = torch.empty((nbytes,), dtype=torch.uint8)
            h_page.fill_(0x3C)
            t_h2d_page = bench_cuda_ms(lambda: d_buf.copy_(h_page, non_blocking=False), warmup=2, iters=6)
            t_d2h_page = bench_cuda_ms(lambda: h_page.copy_(d_buf, non_blocking=False), warmup=2, iters=6)
            entry["pageable_h2d_ms"] = t_h2d_page["median_ms"]
            entry["pageable_h2d_gbs"] = gbs(nbytes, t_h2d_page["median_ms"])
            entry["pageable_d2h_ms"] = t_d2h_page["median_ms"]
            entry["pageable_d2h_gbs"] = gbs(nbytes, t_d2h_page["median_ms"])
            del h_page

        results["sizes_mib"][str(mib)] = entry
        del d_buf, h_pin
        torch.cuda.empty_cache()

    return results


def bench_page_size_sweep(engine: PPUKVCacheEngine) -> Dict[str, Any]:
    """Section 2: Matched-layout 8 KB / 16 KB / 64 KB / 128 KB scattered KV transfer sweep.

    ALL 4 methods operate on the EXACT SAME 32-layer vLLM paged KV cache tensors
    (`[2, pool_blocks, block_size=16, num_kv_heads, head_dim]`, 64 MiB total BF16 payload)
    and the EXACT SAME randomly scattered `gpu_block_ids`!
    """
    total_mib = 64
    total_bytes = total_mib * 1024 * 1024
    num_layers = 32
    block_size = 16
    dtype = torch.bfloat16
    rng = np.random.default_rng(2026)

    sweep: Dict[str, Any] = {
        "total_payload_mib": total_mib,
        "num_layers": num_layers,
        "block_size": block_size,
        "dtype": "bfloat16",
        "layout_matched": "vLLM FlashAttention NHD [2, num_blocks, block_size, num_kv_heads, head_dim]",
        "pages": {},
    }

    for page_kb in (8, 16, 64, 128):
        page_bytes = page_kb * 1024
        head_dim = 128
        num_kv_heads = page_bytes // (block_size * head_dim * dtype.itemsize)
        assert num_kv_heads * head_dim * block_size * dtype.itemsize == page_bytes
        hidden_dim = num_kv_heads * head_dim

        # Total bytes across 32 layers * 2 (K+V) * num_blocks_xfer * page_bytes == 64 MiB
        num_blocks_xfer = (total_bytes // (2 * num_layers)) // page_bytes
        assert 2 * num_layers * num_blocks_xfer * page_bytes == total_bytes
        pool_blocks = num_blocks_xfer * 2
        num_tokens = num_blocks_xfer * block_size

        # Identical randomly scattered GPU block IDs used by ALL 4 methods!
        gpu_block_ids = rng.choice(pool_blocks, size=num_blocks_xfer, replace=False).astype(np.int64)
        host_block_ids = np.arange(num_blocks_xfer, dtype=np.int64)
        gpu_block_ids_d = torch.tensor(gpu_block_ids, dtype=torch.int64, device="cuda:0")
        slot_mapping = np.concatenate([
            np.arange(b * block_size, (b + 1) * block_size, dtype=np.int64) for b in gpu_block_ids
        ])
        slot_mapping_gpu = torch.tensor(slot_mapping, dtype=torch.int64, device="cuda:0")

        # Shared 32-layer GPU paged KV cache
        gpu_kvcaches = [
            torch.zeros((2, pool_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device="cuda:0")
            for _ in range(num_layers)
        ]
        # Flattened [K_0, V_0, K_1, V_1, ...] views for page-level methods (zero-copy views into gpu_kvcaches!)
        gpu_kv_flat = [kv for layer in gpu_kvcaches for kv in (layer[0], layer[1])]

        # Single contiguous pinned host slab `[2, num_layers, num_blocks_xfer, BS, NH, HS]`
        # Viewable BOTH as per-layer K/V page lists AND as LMCache KV_2LTD `[2, num_layers, num_tokens, hidden_dim]`!
        host_slab = alloc_pinned_tensor(
            (2, num_layers, num_blocks_xfer, block_size, num_kv_heads, head_dim), dtype=dtype
        )
        host_slab.zero_()
        host_kv_flat = [kv for l in range(num_layers) for kv in (host_slab[0, l], host_slab[1, l])]
        lmc_view = host_slab.view(2, num_layers, num_tokens, hidden_dim)
        mobj = PPUMemoryObj(tensor=lmc_view)

        # 1. Naive Python per-page loop across all 32 layers (matched tensors!)
        py_iters = 3 if page_kb <= 16 else 5
        gpu_ids_list = gpu_block_ids.tolist()

        def naive_h2d():
            for g_t, h_t in zip(gpu_kv_flat, host_kv_flat):
                for i, gid in enumerate(gpu_ids_list):
                    g_t[gid].copy_(h_t[i], non_blocking=True)

        def naive_d2h():
            for g_t, h_t in zip(gpu_kv_flat, host_kv_flat):
                for i, gid in enumerate(gpu_ids_list):
                    h_t[i].copy_(g_t[gid], non_blocking=True)

        t_naive_h2d = bench_cuda_ms(naive_h2d, warmup=1, iters=py_iters)
        t_naive_d2h = bench_cuda_ms(naive_d2h, warmup=1, iters=py_iters)

        # 2. C++ scattered cudaMemcpyAsync loop (Mode A, COALESCE_NONE, matched 64 tensors)
        t_cpp_h2d = bench_cuda_ms(
            lambda: engine.transfer_pages_coalesced(
                host_kv_flat, gpu_kv_flat, host_block_ids, gpu_block_ids, coalesce_mode=COALESCE_NONE
            ),
            warmup=2,
            iters=6,
        )
        t_cpp_d2h = bench_cuda_ms(
            lambda: engine.transfer_pages_coalesced(
                gpu_kv_flat, host_kv_flat, gpu_block_ids, host_block_ids, coalesce_mode=COALESCE_NONE
            ),
            warmup=2,
            iters=6,
        )

        # 3. Mode B: Vectorized uint4 GPU Staging + Bulk PCIe Gen5 x8 DMA (matched 64 tensors)
        t_modeb_h2d = bench_cuda_ms(
            lambda: engine.transfer_pages_staged(
                host_kv_flat,
                gpu_kv_flat,
                host_block_ids,
                gpu_block_ids,
                gpu_page_ids_device=gpu_block_ids_d,
                host_is_contiguous=True,
            ),
            warmup=3,
            iters=10,
        )
        t_modeb_d2h = bench_cuda_ms(
            lambda: engine.transfer_pages_staged(
                gpu_kv_flat,
                host_kv_flat,
                gpu_block_ids,
                host_block_ids,
                gpu_page_ids_device=gpu_block_ids_d,
                host_is_contiguous=True,
            ),
            warmup=3,
            iters=10,
        )

        # 4. LMCache-native multi_layer_kv_transfer via PPUGPUConnector (EXACT same tensors & slots!)
        connector = PPUGPUConnector(
            hidden_dim_size=hidden_dim,
            num_layers=num_layers,
            kv_layout=LAYOUT_2_NB_BS_NH_HS,
            dtype=dtype,
            block_size=block_size,
            head_size=head_dim,
            num_kv_heads=num_kv_heads,
            engine=engine,
        )
        cur_stream = torch.cuda.current_stream(0)
        t_lmc_h2d = bench_cuda_ms(
            lambda: connector.to_gpu(
                mobj, 0, num_tokens, kvcaches=gpu_kvcaches, slot_mapping=slot_mapping_gpu,
                stream=cur_stream, sync=False, validate_slots=False,
            ),
            warmup=3,
            iters=10,
        )
        t_lmc_d2h = bench_cuda_ms(
            lambda: connector.from_gpu(
                mobj, 0, num_tokens, kvcaches=gpu_kvcaches, slot_mapping=slot_mapping_gpu,
                stream=cur_stream, sync=False, validate_slots=False,
            ),
            warmup=3,
            iters=10,
        )

        connector.release()
        del gpu_kvcaches, gpu_kv_flat, host_slab, host_kv_flat, lmc_view, mobj, gpu_block_ids_d, slot_mapping_gpu
        torch.cuda.empty_cache()

        mb_h2d_gbs = gbs(total_bytes, t_modeb_h2d["median_ms"])
        mb_d2h_gbs = gbs(total_bytes, t_modeb_d2h["median_ms"])
        na_h2d_gbs = gbs(total_bytes, t_naive_h2d["median_ms"])
        na_d2h_gbs = gbs(total_bytes, t_naive_d2h["median_ms"])
        cp_h2d_gbs = gbs(total_bytes, t_cpp_h2d["median_ms"])
        cp_d2h_gbs = gbs(total_bytes, t_cpp_d2h["median_ms"])
        lm_h2d_gbs = gbs(total_bytes, t_lmc_h2d["median_ms"])
        lm_d2h_gbs = gbs(total_bytes, t_lmc_d2h["median_ms"])

        sweep["pages"][f"{page_kb}KB"] = {
            "page_bytes": page_bytes,
            "num_blocks_per_layer": num_blocks_xfer,
            "num_tokens": num_tokens,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "naive_python": {
                "h2d_ms": t_naive_h2d["median_ms"],
                "h2d_gbs": na_h2d_gbs,
                "d2h_ms": t_naive_d2h["median_ms"],
                "d2h_gbs": na_d2h_gbs,
            },
            "cpp_scattered_memcpy": {
                "h2d_ms": t_cpp_h2d["median_ms"],
                "h2d_gbs": cp_h2d_gbs,
                "d2h_ms": t_cpp_d2h["median_ms"],
                "d2h_gbs": cp_d2h_gbs,
            },
            "mode_b_uint4_staged": {
                "h2d_ms": t_modeb_h2d["median_ms"],
                "h2d_gbs": mb_h2d_gbs,
                "d2h_ms": t_modeb_d2h["median_ms"],
                "d2h_gbs": mb_d2h_gbs,
                "h2d_speedup_vs_naive": round(mb_h2d_gbs / max(na_h2d_gbs, 1e-6), 2),
                "d2h_speedup_vs_naive": round(mb_d2h_gbs / max(na_d2h_gbs, 1e-6), 2),
                "h2d_speedup_vs_cpp_scattered": round(mb_h2d_gbs / max(cp_h2d_gbs, 1e-6), 2),
                "d2h_speedup_vs_cpp_scattered": round(mb_d2h_gbs / max(cp_d2h_gbs, 1e-6), 2),
            },
            "lmcache_multi_layer_32L": {
                "h2d_ms": t_lmc_h2d["median_ms"],
                "h2d_gbs": lm_h2d_gbs,
                "d2h_ms": t_lmc_d2h["median_ms"],
                "d2h_gbs": lm_d2h_gbs,
                "h2d_speedup_vs_naive": round(lm_h2d_gbs / max(na_h2d_gbs, 1e-6), 2),
                "d2h_speedup_vs_naive": round(lm_d2h_gbs / max(na_d2h_gbs, 1e-6), 2),
                "h2d_speedup_vs_cpp_scattered": round(lm_h2d_gbs / max(cp_h2d_gbs, 1e-6), 2),
                "d2h_speedup_vs_cpp_scattered": round(lm_d2h_gbs / max(cp_d2h_gbs, 1e-6), 2),
            },
        }
    return sweep


def bench_mode_c_overlap_and_causal_prefill(engine: PPUKVCacheEngine) -> Dict[str, Any]:
    """Section 3: Mode C AsyncLayerwiseKVPrefetcher DMA-compute overlap % & honest end-to-end
    comparison against TRUE causal 32-layer synthetic BF16 prefill on PPU-ZW810E.

    Fixes #9:
      - Runs ALL 32 layers directly (NO 1-layer extrapolation!)
      - Uses TRUE causal masking across all chunked prefill steps (prefix tokens unmasked,
        current query chunk strictly lower-triangular causal!)
      - Compares true 32-layer synthetic causal prefill against ACTUAL end-to-end Mode C
        KV restore + 512-token causal suffix prefill execution (NOT DMA-only!)
      - Clearly labels synthetic layer model.
    """
    num_layers = 32
    num_q_heads = 32
    num_kv_heads = 4
    head_dim = 128
    hidden_size = num_q_heads * head_dim  # 4096
    kv_proj_dim = num_kv_heads * head_dim  # 512
    inter_size = 11008
    block_size = 16
    suffix_tokens = 512
    dtype = torch.bfloat16
    gqa_rep = num_q_heads // num_kv_heads

    # Synthetic 32-layer GQA BF16 transformer layer weights (shared weight bank to stay <= 4 GiB VRAM)
    w_q = torch.randn((hidden_size, hidden_size), dtype=dtype, device="cuda:0") * 0.02
    w_k = torch.randn((hidden_size, kv_proj_dim), dtype=dtype, device="cuda:0") * 0.02
    w_v = torch.randn((hidden_size, kv_proj_dim), dtype=dtype, device="cuda:0") * 0.02
    w_o = torch.randn((hidden_size, hidden_size), dtype=dtype, device="cuda:0") * 0.02
    w_gate = torch.randn((hidden_size, inter_size), dtype=dtype, device="cuda:0") * 0.02
    w_up = torch.randn((hidden_size, inter_size), dtype=dtype, device="cuda:0") * 0.02
    w_down = torch.randn((inter_size, hidden_size), dtype=dtype, device="cuda:0") * 0.02

    def run_suffix_causal_layer(
        x_suf: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
    ) -> torch.Tensor:
        """Real BF16 joint-causal suffix layer using native FlashAttention-2 (`causal=True` over
        concatenated `[prefix_KV, suffix_KV]` with bottom-right causal alignment — 100% mathematically
        exact single joint softmax, native GQA 32Q/4KV!).
        """
        seq_q = x_suf.shape[0]
        q = (x_suf @ w_q).view(1, seq_q, num_q_heads, head_dim)
        k_new = (x_suf @ w_k).view(1, seq_q, num_kv_heads, head_dim)
        v_new = (x_suf @ w_v).view(1, seq_q, num_kv_heads, head_dim)

        seq_pre = k_prefix.shape[0] * k_prefix.shape[1]
        k_pre = k_prefix.view(1, seq_pre, num_kv_heads, head_dim)
        v_pre = v_prefix.view(1, seq_pre, num_kv_heads, head_dim)

        k_all = torch.cat([k_pre, k_new], dim=1)
        v_all = torch.cat([v_pre, v_new], dim=1)

        if _flash_attn_func is not None:
            attn_out = _flash_attn_func(q, k_all, v_all, causal=True).reshape(seq_q, hidden_size)
        else:
            # Exact LSE-merged fallback if flash_attn package is unavailable
            q_b = q.transpose(1, 2)
            k_p = k_pre.transpose(1, 2).unsqueeze(2).expand(1, num_kv_heads, gqa_rep, seq_pre, head_dim).reshape(1, num_q_heads, seq_pre, head_dim)
            v_p = v_pre.transpose(1, 2).unsqueeze(2).expand(1, num_kv_heads, gqa_rep, seq_pre, head_dim).reshape(1, num_q_heads, seq_pre, head_dim)
            k_n = k_new.transpose(1, 2).unsqueeze(2).expand(1, num_kv_heads, gqa_rep, seq_q, head_dim).reshape(1, num_q_heads, seq_q, head_dim)
            v_n = v_new.transpose(1, 2).unsqueeze(2).expand(1, num_kv_heads, gqa_rep, seq_q, head_dim).reshape(1, num_q_heads, seq_q, head_dim)
            o_pre, lse_pre, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q_b, k_p, v_p, 0.0, False)
            o_suf, lse_suf, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q_b, k_n, v_n, 0.0, True)
            w_pre = torch.sigmoid(lse_pre - lse_suf).unsqueeze(-1).to(dtype)
            attn_out = (w_pre * o_pre + (1.0 - w_pre) * o_suf).transpose(1, 2).reshape(seq_q, hidden_size)

        h = x_suf + (attn_out @ w_o)
        return h + ((F.silu(h @ w_gate) * (h @ w_up)) @ w_down)

    def measure_true_causal_32l_prefill_ms(total_tokens: int) -> float:
        """Directly execute ALL 32 layers of true-causal BF16 prefill using native FlashAttention-2
        `causal=True` (zero dense-mask fallback, zero 1-layer extrapolation!).
        """
        proj_chunk = 4096
        x_chunk = torch.randn((proj_chunk, hidden_size), dtype=dtype, device="cuda:0")
        q_full = torch.randn((1, total_tokens, num_q_heads, head_dim), dtype=dtype, device="cuda:0")
        k_full = torch.randn((1, total_tokens, num_kv_heads, head_dim), dtype=dtype, device="cuda:0")
        v_full = torch.randn((1, total_tokens, num_kv_heads, head_dim), dtype=dtype, device="cuda:0")

        def full_32l_causal_prefill():
            for _layer in range(num_layers):
                rem = total_tokens
                while rem > 0:
                    cur = min(proj_chunk, rem)
                    xc = x_chunk[:cur]
                    _ = xc @ w_q
                    _ = xc @ w_k
                    _ = xc @ w_v
                    rem -= cur
                if _flash_attn_func is not None:
                    _ = _flash_attn_func(q_full, k_full, v_full, causal=True)
                else:
                    q_b = q_full.transpose(1, 2)
                    k_b = k_full.transpose(1, 2).unsqueeze(2).expand(1, num_kv_heads, gqa_rep, total_tokens, head_dim).reshape(1, num_q_heads, total_tokens, head_dim)
                    v_b = v_full.transpose(1, 2).unsqueeze(2).expand(1, num_kv_heads, gqa_rep, total_tokens, head_dim).reshape(1, num_q_heads, total_tokens, head_dim)
                    _ = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True)
                rem = total_tokens
                while rem > 0:
                    cur = min(proj_chunk, rem)
                    xc = x_chunk[:cur]
                    h = xc + (xc @ w_o)
                    _ = h + ((F.silu(h @ w_gate) * (h @ w_up)) @ w_down)
                    rem -= cur

        t_32l = bench_cuda_ms(full_32l_causal_prefill, warmup=1, iters=2)
        del x_chunk, q_full, k_full, v_full
        torch.cuda.empty_cache()
        return t_32l["median_ms"]

    out: Dict[str, Any] = {
        "methodology_note": (
            "Synthetic 32-layer GQA BF16 transformer workload (directly timed across all 32 layers "
            "using native FlashAttention-2 joint causal attention `causal=True`; no 1-layer extrapolation). "
            "Compares full synthetic causal prefill of (prefix + 512 suffix tokens) against end-to-end "
            "Mode C pinned-host KV restore + 512-token joint-causal suffix execution."
        ),
        "model_config": {
            "label": "synthetic_32L_gqa_bf16_layer_model",
            "num_layers": num_layers,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "hidden_size": hidden_size,
            "intermediate_size": inter_size,
            "block_size": block_size,
            "suffix_tokens": suffix_tokens,
            "dtype": "bfloat16",
            "kv_bytes_per_token_32L": num_layers * 2 * num_kv_heads * head_dim * 2,
        },
        "contexts": {},
    }

    x_suffix = torch.randn((suffix_tokens, hidden_size), dtype=dtype, device="cuda:0")

    for ctx_k in (16, 32, 64):
        prefix_len = ctx_k * 1024
        full_prompt_len = prefix_len + suffix_tokens
        num_blocks = prefix_len // block_size
        layer_kv_bytes = 2 * num_blocks * block_size * num_kv_heads * head_dim * dtype.itemsize
        total_kv_bytes = num_layers * layer_kv_bytes

        # 1. Measure TRUE 32-layer synthetic causal prefill for (prefix_len + suffix_tokens)
        full_causal_prefill_ms = measure_true_causal_32l_prefill_ms(full_prompt_len)

        # 2. Allocate 32 pinned host KV layers + Mode C double-buffered prefetcher (2 ping-pong GPU slots)
        host_kv_layers = [
            alloc_pinned_tensor((2, num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype)
            for _ in range(num_layers)
        ]
        for h_t in host_kv_layers:
            h_t.zero_()

        prefetcher = AsyncLayerwiseKVPrefetcher(
            num_layers=num_layers,
            num_blocks_per_req=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=0,
            engine=engine,
        )

        # (a) Pure DMA-only breakdown (32 layers bulk H2D into ping-pong slots)
        def dma_only():
            prefetcher.run_prefetch_pipeline(host_kv_layers, lambda _l, _k, _v: None, overlap=False)

        t_dma = bench_cuda_ms(dma_only, warmup=1, iters=3)

        # (b) Pure 32-layer causal suffix compute breakdown
        k_res = prefetcher.gpu_staging[0][0]
        v_res = prefetcher.gpu_staging[0][1]

        def compute_only():
            for _ in range(num_layers):
                _ = run_suffix_causal_layer(x_suffix, k_res, v_res)

        t_comp = bench_cuda_ms(compute_only, warmup=1, iters=3)

        # (c) Serial end-to-end baseline (DMA Layer L -> Causal Suffix Layer L, overlap=False)
        def serial_e2e():
            prefetcher.run_prefetch_pipeline(
                host_kv_layers,
                lambda _l, k_s, v_s: run_suffix_causal_layer(x_suffix, k_s, v_s),
                overlap=False,
            )

        t_serial = bench_cuda_ms(serial_e2e, warmup=1, iters=3)

        # (d) Mode C Overlapped end-to-end (DMA Layer L+1 while Causal Suffix Layer L runs)
        def overlap_e2e():
            prefetcher.run_prefetch_pipeline(
                host_kv_layers,
                lambda _l, k_s, v_s: run_suffix_causal_layer(x_suffix, k_s, v_s),
                overlap=True,
            )

        t_overlap = bench_cuda_ms(overlap_e2e, warmup=1, iters=3)

        dma_ms = t_dma["median_ms"]
        comp_ms = t_comp["median_ms"]
        serial_ms = t_serial["median_ms"]
        overlap_ms = t_overlap["median_ms"]
        min_pair_ms = min(dma_ms, comp_ms)
        hidden_ms = max(0.0, (comp_ms + dma_ms) - overlap_ms)
        overlap_pct = round(min(100.0, 100.0 * hidden_ms / max(min_pair_ms, 1e-6)), 2)

        e2e_ttft_speedup = round(full_causal_prefill_ms / max(overlap_ms, 1e-6), 2)

        out["contexts"][f"{ctx_k}K"] = {
            "prefix_tokens": prefix_len,
            "suffix_tokens": suffix_tokens,
            "full_prompt_tokens": full_prompt_len,
            "total_kv_bytes": total_kv_bytes,
            "total_kv_gib": round(total_kv_bytes / (1024 ** 3), 3),
            "gpu_ping_pong_vram_mib": round((2 * layer_kv_bytes) / (1024 ** 2), 2),
            "kv_restore_dma_only_ms": dma_ms,
            "kv_restore_dma_only_gbs": gbs(total_kv_bytes, dma_ms),
            "suffix_causal_compute_only_32L_ms": comp_ms,
            "serial_e2e_restore_plus_suffix_ms": serial_ms,
            "mode_c_e2e_restore_plus_suffix_ms": overlap_ms,
            "synthetic_causal_prefill_32L_ms": full_causal_prefill_ms,
            "e2e_ttft_speedup_mode_c_vs_causal_prefill": e2e_ttft_speedup,
            "dma_hidden_ms": round(hidden_ms, 3),
            "overlap_pct": overlap_pct,
            "mode_c_speedup_vs_serial": round(serial_ms / max(overlap_ms, 1e-6), 3),
        }

        prefetcher.release()
        del host_kv_layers
        torch.cuda.empty_cache()

    del w_q, w_k, w_v, w_o, w_gate, w_up, w_down, x_suffix
    torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1 PPU-ZW810E KV Cache IO Silicon Benchmark")
    parser.add_argument(
        "--output",
        type=str,
        default="results/track1_kvcacheio.json",
        help="Path to write verified benchmark JSON",
    )
    args = parser.parse_args()

    torch.cuda.init()
    _ = torch.empty((1,), device="cuda:0")
    torch.cuda.reset_peak_memory_stats(0)
    engine = PPUKVCacheEngine(device=0, num_staging_slots=4, gpu_staging_bytes=64 * 1024 * 1024)
    dev_info = engine.get_device_info()

    print(f"[Track 1 Benchmark] Device: {torch.cuda.get_device_name(0)} "
          f"(sm_{dev_info.major}{dev_info.minor}, {dev_info.mp_count} MPs, "
          f"{dev_info.async_engine_count} async copy engines, "
          f"L2={dev_info.l2_bytes // (1024*1024)} MB)")

    print("[1/3] Measuring Bulk PCIe Gen5 x8 H2D/D2H ceiling...")
    bulk = bench_bulk_pcie_ceiling()
    for sz, v in bulk["sizes_mib"].items():
        print(f"  {sz:>3s} MiB | Pinned H2D: {v['pinned_h2d_gbs']:6.2f} GB/s ({v['pinned_h2d_pct_gen5x8']:5.1f}%) "
              f"| Pinned D2H: {v['pinned_d2h_gbs']:6.2f} GB/s ({v['pinned_d2h_pct_gen5x8']:5.1f}%)")

    print("[2/3] Measuring Matched-Layout 32L Scattered Page-Size Sweep (8KB/16KB/64KB/128KB, 64 MiB)...")
    sweep = bench_page_size_sweep(engine)
    for pk, v in sweep["pages"].items():
        print(f"  {pk:>5s} | H2D GB/s: NaivePy={v['naive_python']['h2d_gbs']:5.2f} "
              f"CppScat={v['cpp_scattered_memcpy']['h2d_gbs']:5.2f} "
              f"ModeB={v['mode_b_uint4_staged']['h2d_gbs']:5.2f} ({v['mode_b_uint4_staged']['h2d_speedup_vs_naive']:5.1f}x) "
              f"LMC32L={v['lmcache_multi_layer_32L']['h2d_gbs']:5.2f}")
        print(f"        | D2H GB/s: NaivePy={v['naive_python']['d2h_gbs']:5.2f} "
              f"CppScat={v['cpp_scattered_memcpy']['d2h_gbs']:5.2f} "
              f"ModeB={v['mode_b_uint4_staged']['d2h_gbs']:5.2f} ({v['mode_b_uint4_staged']['d2h_speedup_vs_naive']:5.1f}x) "
              f"LMC32L={v['lmcache_multi_layer_32L']['d2h_gbs']:5.2f}")

    print("[3/3] Measuring Mode C E2E Restore+Suffix vs True Causal 32L Synthetic Prefill (16K/32K/64K)...")
    mode_c = bench_mode_c_overlap_and_causal_prefill(engine)
    for ck, v in mode_c["contexts"].items():
        print(f"  {ck:>3s} ({v['total_kv_gib']:.2f} GiB KV) | "
              f"True 32L Causal Prefill: {v['synthetic_causal_prefill_32L_ms']:7.1f} ms vs "
              f"Mode C E2E (Restore+512tok): {v['mode_c_e2e_restore_plus_suffix_ms']:6.1f} ms "
              f"({v['e2e_ttft_speedup_mode_c_vs_causal_prefill']:5.1f}x E2E TTFT) | "
              f"Overlap: {v['overlap_pct']:5.1f}% "
              f"(DMA-only={v['kv_restore_dma_only_ms']:.1f}ms, serial={v['serial_e2e_restore_plus_suffix_ms']:.1f}ms)")

    peak_vram_gib = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    engine.release()

    payload = {
        "benchmark": "track1_ppu_kvcacheio_lmcache",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": f"{dev_info.major}.{dev_info.minor}",
            "mp_count": dev_info.mp_count,
            "async_engine_count": dev_info.async_engine_count,
            "l2_cache_mb": dev_info.l2_bytes // (1024 * 1024),
            "hbm_total_gib": round(dev_info.total_mem_bytes / (1024 ** 3), 2),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "peak_gpu_vram_gib": peak_vram_gib,
        },
        "bulk_pcie_gen5_x8_ceiling": bulk,
        "page_size_sweep_64mib_matched_32L": sweep,
        "mode_c_layerwise_overlap_and_causal_prefill": mode_c,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved verified benchmark results to {out_path} (peak VRAM: {peak_vram_gib:.3f} GiB)")


if __name__ == "__main__":
    main()
