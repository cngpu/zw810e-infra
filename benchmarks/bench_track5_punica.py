"""
Honest silicon benchmark suite for Track 5 (`ppu-punica`) on Alibaba T-Head
PPU-ZW810E (ppu_10 / sm_80, 64 MPs, 64 MiB L2, 96 GiB HBM2e).

Compares native `ppu_punica` kernels:
  - `bgmv_shrink` (decode)
  - `bgmv_expand` (decode, add_inputs=True)
  - Fused 3-slice asymmetric GQA QKV (`shrink + expand`, q=H, k=H//4, v=H//4)
  - `sgmv_shrink` (prefill Tensor Core MMA)
  - `sgmv_expand` (prefill Tensor Core MMA, add_inputs=True)
against:
  (a) Naive per-LoRA / per-segment PyTorch Python loop
  (b) Padded batched `torch.bmm` grouped baseline (pre-allocated buffers, zero
      allocation penalty inside the timed loop, consistent in-place accumulation)
  (c) Real vLLM `PunicaWrapperGPU` (Triton) vs `ppu_punica`-patched `PunicaWrapperGPU`

Reports median CUDA event invocation latency (ms), `logical_effective_gbps`,
speedups, and max abs error vs exact FP32 reference. Writes JSON to `results/track5_punica.json`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F

from kernels.ppu_punica import (
    bgmv_expand,
    bgmv_expand_slice,
    bgmv_shrink,
    sgmv_expand,
    sgmv_shrink,
)
from kernels.ppu_punica.vllm_lora_patch import vllm_punica_patched


def _median_cuda_ms(fn: Callable[[], Any], warmup: int = 10, repeats: int = 25, inner: int = 4) -> float:
    """Measure median CUDA event operator invocation latency (ms) across `repeats` samples."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples: List[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / inner)
    return float(statistics.median(samples))


def _make_decode_indices(
    M: int, num_loras: int, device: torch.device
) -> Tuple[torch.Tensor, List[Tuple[int, torch.Tensor]], int]:
    """Create balanced multi-tenant decode lora_indices covering `min(M, num_loras)` active LoRAs."""
    vals = [i % num_loras for i in range(M)]
    idx = torch.tensor(vals, device=device, dtype=torch.int32)
    groups: List[Tuple[int, torch.Tensor]] = []
    for l in range(num_loras):
        pos = [i for i, v in enumerate(vals) if v == l]
        if pos:
            groups.append((l, torch.tensor(pos, device=device, dtype=torch.long)))
    return idx, groups, len(groups)


def _make_prefill_segments(
    M_total: int, num_segs: int, num_loras: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int, int]], int]:
    """Create realistic variable-length mixed-tenant prefill segments summing to M_total."""
    weights = [0.6 + 0.8 * ((i * 37 + 11) % num_segs) / max(1, num_segs - 1) for i in range(num_segs)]
    w_sum = sum(weights)
    lens = [max(1, int(round(M_total * w / w_sum))) for w in weights]
    diff = M_total - sum(lens)
    lens[-1] = max(1, lens[-1] + diff)
    while sum(lens) > M_total:
        for i in range(num_segs):
            if lens[i] > 1 and sum(lens) > M_total:
                lens[i] -= 1
    while sum(lens) < M_total:
        lens[0] += 1

    indptr_list = [0]
    for ln in lens:
        indptr_list.append(indptr_list[-1] + ln)
    seg_loras = [i % num_loras for i in range(num_segs)]

    seg_indptr = torch.tensor(indptr_list, device=device, dtype=torch.int32)
    lora_idx = torch.tensor(seg_loras, device=device, dtype=torch.int32)
    seg_meta = [(indptr_list[i], indptr_list[i + 1], seg_loras[i]) for i in range(num_segs)]
    unique_loras = len(set(seg_loras))
    return seg_indptr, lora_idx, seg_meta, unique_loras


def _fp32_ref_decode_shrink(x: torch.Tensor, w_a: torch.Tensor, lora_idx_long: torch.Tensor, scale: float) -> torch.Tensor:
    w_sel = w_a.index_select(0, lora_idx_long).float()
    return (torch.bmm(x.float().unsqueeze(1), w_sel.transpose(1, 2)).squeeze(1) * scale).to(x.dtype)


def _fp32_ref_decode_expand(
    x_mid: torch.Tensor, w_b: torch.Tensor, y_base: torch.Tensor, lora_idx_long: torch.Tensor
) -> torch.Tensor:
    w_sel = w_b.index_select(0, lora_idx_long).float()
    delta = torch.bmm(x_mid.float().unsqueeze(1), w_sel.transpose(1, 2)).squeeze(1)
    return (y_base.float() + delta).to(y_base.dtype)


def _bench_decode_suite(device: torch.device, dtype: torch.dtype) -> Dict[str, List[Dict[str, Any]]]:
    torch.manual_seed(42)
    configs = [
        (1, 8, 4096, 16),
        (8, 8, 4096, 16),
        (32, 16, 4096, 16),
        (64, 32, 4096, 16),
        (1, 8, 4096, 64),
        (8, 8, 4096, 64),
        (32, 16, 4096, 64),
        (64, 32, 4096, 64),
        (8, 8, 8192, 16),
        (32, 16, 8192, 16),
        (64, 32, 8192, 16),
        (8, 8, 8192, 64),
        (32, 16, 8192, 64),
        (64, 32, 8192, 64),
    ]

    shrink_rows: List[Dict[str, Any]] = []
    expand_rows: List[Dict[str, Any]] = []
    qkv_rows: List[Dict[str, Any]] = []
    scale = 0.5
    elem_bytes = 2

    for M, num_loras, H, R in configs:
        x = torch.randn(M, H, device=device, dtype=dtype) * (1.0 / math.sqrt(H))
        w_a = torch.randn(num_loras, R, H, device=device, dtype=dtype) * 0.2
        w_b = torch.randn(num_loras, H, R, device=device, dtype=dtype) * 0.2
        lora_idx, groups, uniq = _make_decode_indices(M, num_loras, device)
        lora_idx_long = lora_idx.long()

        # ---- 1. bgmv_shrink ----
        y_ppu = torch.empty(M, R, device=device, dtype=dtype)
        y_loop = torch.empty(M, R, device=device, dtype=dtype)
        # Pre-allocate all BMM buffers outside the timed loop!
        w_a_sel_buf = torch.empty(M, R, H, device=device, dtype=dtype)
        bmm_shrink_out = torch.empty(M, 1, R, device=device, dtype=dtype)
        x_unsq = x.unsqueeze(1)

        def fn_shrink_ppu():
            bgmv_shrink(x, w_a, y_ppu, lora_idx, scale=scale, add_inputs=False, validate_indices=False)

        def fn_shrink_loop():
            for l_id, pos in groups:
                y_loop.index_copy_(0, pos, F.linear(x.index_select(0, pos), w_a[l_id]) * scale)

        def fn_shrink_bmm():
            torch.index_select(w_a, 0, lora_idx_long, out=w_a_sel_buf)
            torch.bmm(x_unsq, w_a_sel_buf.transpose(1, 2), out=bmm_shrink_out)
            bmm_shrink_out.mul_(scale)

        fn_shrink_ppu()
        y_fp32_ref = _fp32_ref_decode_shrink(x, w_a, lora_idx_long, scale)
        max_err = (y_ppu.float() - y_fp32_ref.float()).abs().max().item()

        t_ppu = _median_cuda_ms(fn_shrink_ppu)
        t_loop = _median_cuda_ms(fn_shrink_loop)
        t_bmm = _median_cuda_ms(fn_shrink_bmm)

        logical_bytes = (M * H + uniq * R * H + M * R) * elem_bytes
        shrink_rows.append(
            {
                "case": f"M{M}_L{num_loras}_H{H}_R{R}",
                "M": M,
                "num_loras": num_loras,
                "active_unique_loras": uniq,
                "H": H,
                "R": R,
                "dtype": str(dtype).replace("torch.", ""),
                "ppu_ms": round(t_ppu, 4),
                "naive_loop_ms": round(t_loop, 4),
                "padded_bmm_ms": round(t_bmm, 4),
                "logical_effective_gbps": round(logical_bytes / (t_ppu * 1e6), 1),
                "speedup_vs_loop": round(t_loop / t_ppu, 2),
                "speedup_vs_bmm": round(t_bmm / t_ppu, 2),
                "max_abs_err_vs_fp32_ref": round(max_err, 6),
            }
        )

        # ---- 2. bgmv_expand (add_inputs=True, consistent in-place accumulation) ----
        x_mid = y_ppu.clone()
        y_base = torch.randn(M, H, device=device, dtype=dtype) * 0.5
        y_exp_ppu = y_base.clone()
        y_exp_loop = y_base.clone()
        y_exp_bmm = y_base.clone()
        w_b_sel_buf = torch.empty(M, H, R, device=device, dtype=dtype)
        bmm_exp_out = torch.empty(M, 1, H, device=device, dtype=dtype)
        x_mid_unsq = x_mid.unsqueeze(1)

        def fn_expand_ppu():
            bgmv_expand(x_mid, w_b, y_exp_ppu, lora_idx, scale=1.0, add_inputs=True, validate_indices=False)

        def fn_expand_loop():
            for l_id, pos in groups:
                delta = F.linear(x_mid.index_select(0, pos), w_b[l_id])
                y_exp_loop.index_add_(0, pos, delta)

        def fn_expand_bmm():
            torch.index_select(w_b, 0, lora_idx_long, out=w_b_sel_buf)
            torch.bmm(x_mid_unsq, w_b_sel_buf.transpose(1, 2), out=bmm_exp_out)
            y_exp_bmm.add_(bmm_exp_out.squeeze(1))

        y_exp_ppu.copy_(y_base)
        fn_expand_ppu()
        y_exp_fp32_ref = _fp32_ref_decode_expand(x_mid, w_b, y_base, lora_idx_long)
        max_err_exp = (y_exp_ppu.float() - y_exp_fp32_ref.float()).abs().max().item()

        # Reset accumulators consistently before timing each baseline
        y_exp_ppu.copy_(y_base)
        t_exp_ppu = _median_cuda_ms(fn_expand_ppu)
        y_exp_loop.copy_(y_base)
        t_exp_loop = _median_cuda_ms(fn_expand_loop)
        y_exp_bmm.copy_(y_base)
        t_exp_bmm = _median_cuda_ms(fn_expand_bmm)

        exp_bytes = (M * R + uniq * H * R + 2 * M * H) * elem_bytes
        expand_rows.append(
            {
                "case": f"M{M}_L{num_loras}_H{H}_R{R}",
                "M": M,
                "num_loras": num_loras,
                "active_unique_loras": uniq,
                "H": H,
                "R": R,
                "dtype": str(dtype).replace("torch.", ""),
                "ppu_ms": round(t_exp_ppu, 4),
                "naive_loop_ms": round(t_exp_loop, 4),
                "padded_bmm_ms": round(t_exp_bmm, 4),
                "logical_effective_gbps": round(exp_bytes / (t_exp_ppu * 1e6), 1),
                "speedup_vs_loop": round(t_exp_loop / t_exp_ppu, 2),
                "speedup_vs_bmm": round(t_exp_bmm / t_exp_ppu, 2),
                "max_abs_err_vs_fp32_ref": round(max_err_exp, 6),
            }
        )

        # ---- 3. Fused 3-slice Asymmetric GQA QKV (shrink + expand) ----
        if M in (1, 8, 32, 64) and ((H == 4096) or (H == 8192 and M in (8, 32, 64))):
            slices = (H, H // 4, H // 4)
            H_out = sum(slices)
            w_a3 = tuple(torch.randn(num_loras, R, H, device=device, dtype=dtype) * 0.2 for _ in range(3))
            w_b3 = tuple(torch.randn(num_loras, sz, R, device=device, dtype=dtype) * 0.2 for sz in slices)
            buf3 = torch.empty(3, M, R, device=device, dtype=dtype)
            y_qkv_base = torch.randn(M, H_out, device=device, dtype=dtype) * 0.5
            y_qkv_ppu = y_qkv_base.clone()
            y_qkv_loop = y_qkv_base.clone()
            y_qkv_bmm = y_qkv_base.clone()
            offsets = (0, slices[0], slices[0] + slices[1])

            # Pre-allocate all BMM scratch buffers outside timed loop
            wa_sel_3 = [torch.empty(M, R, H, device=device, dtype=dtype) for _ in range(3)]
            wb_sel_3 = [torch.empty(M, sz, R, device=device, dtype=dtype) for sz in slices]
            mid_bmm_3 = [torch.empty(M, 1, R, device=device, dtype=dtype) for _ in range(3)]
            out_bmm_3 = [torch.empty(M, 1, sz, device=device, dtype=dtype) for sz in slices]

            def fn_qkv_ppu():
                bgmv_shrink(x, w_a3, buf3, lora_idx, scale=scale, add_inputs=False, validate_indices=False)
                bgmv_expand_slice(
                    buf3, w_b3, y_qkv_ppu, lora_idx,
                    slice_offset=0, slice_size=slices, scale=1.0, add_inputs=True, validate_indices=False
                )

            def fn_qkv_loop():
                for s_i in range(3):
                    off, sz = offsets[s_i], slices[s_i]
                    for l_id, pos in groups:
                        h_mid = F.linear(x.index_select(0, pos), w_a3[s_i][l_id]) * scale
                        delta = F.linear(h_mid, w_b3[s_i][l_id])
                        y_qkv_loop[:, off : off + sz].index_add_(0, pos, delta)

            def fn_qkv_bmm():
                for s_i in range(3):
                    off, sz = offsets[s_i], slices[s_i]
                    torch.index_select(w_a3[s_i], 0, lora_idx_long, out=wa_sel_3[s_i])
                    torch.index_select(w_b3[s_i], 0, lora_idx_long, out=wb_sel_3[s_i])
                    torch.bmm(x_unsq, wa_sel_3[s_i].transpose(1, 2), out=mid_bmm_3[s_i])
                    mid_bmm_3[s_i].mul_(scale)
                    torch.bmm(mid_bmm_3[s_i], wb_sel_3[s_i].transpose(1, 2), out=out_bmm_3[s_i])
                    y_qkv_bmm[:, off : off + sz].add_(out_bmm_3[s_i].squeeze(1))

            y_qkv_ppu.copy_(y_qkv_base)
            fn_qkv_ppu()
            # Exact FP32 reference for 3-slice QKV
            ref_parts = []
            for s_i in range(3):
                mid_f = _fp32_ref_decode_shrink(x, w_a3[s_i], lora_idx_long, scale)
                off, sz = offsets[s_i], slices[s_i]
                ref_parts.append(_fp32_ref_decode_expand(mid_f, w_b3[s_i], y_qkv_base[:, off : off + sz], lora_idx_long))
            y_qkv_fp32_ref = torch.cat(ref_parts, dim=-1)
            max_err_qkv = (y_qkv_ppu.float() - y_qkv_fp32_ref.float()).abs().max().item()

            y_qkv_ppu.copy_(y_qkv_base)
            t_qkv_ppu = _median_cuda_ms(fn_qkv_ppu)
            y_qkv_loop.copy_(y_qkv_base)
            t_qkv_loop = _median_cuda_ms(fn_qkv_loop)
            y_qkv_bmm.copy_(y_qkv_base)
            t_qkv_bmm = _median_cuda_ms(fn_qkv_bmm)

            qkv_bytes = (M * H + uniq * (3 * H + H_out) * R + 2 * M * H_out) * elem_bytes
            qkv_rows.append(
                {
                    "case": f"GQA_QKV_M{M}_L{num_loras}_H{H}_R{R}",
                    "M": M,
                    "num_loras": num_loras,
                    "active_unique_loras": uniq,
                    "H_in": H,
                    "slices": list(slices),
                    "R": R,
                    "dtype": str(dtype).replace("torch.", ""),
                    "ppu_ms": round(t_qkv_ppu, 4),
                    "naive_loop_ms": round(t_qkv_loop, 4),
                    "padded_bmm_ms": round(t_qkv_bmm, 4),
                    "logical_effective_gbps": round(qkv_bytes / (t_qkv_ppu * 1e6), 1),
                    "speedup_vs_loop": round(t_qkv_loop / t_qkv_ppu, 2),
                    "speedup_vs_bmm": round(t_qkv_bmm / t_qkv_ppu, 2),
                    "max_abs_err_vs_fp32_ref": round(max_err_qkv, 6),
                }
            )
            del w_a3, w_b3, buf3, y_qkv_base, y_qkv_ppu, y_qkv_loop, y_qkv_bmm, y_qkv_fp32_ref
            del wa_sel_3, wb_sel_3, mid_bmm_3, out_bmm_3

        del x, w_a, w_b, y_ppu, y_loop, w_a_sel_buf, bmm_shrink_out, y_fp32_ref
        del x_mid, y_base, y_exp_ppu, y_exp_loop, y_exp_bmm, w_b_sel_buf, bmm_exp_out, y_exp_fp32_ref
        torch.cuda.empty_cache()

    return {
        "bgmv_shrink": shrink_rows,
        "bgmv_expand": expand_rows,
        "fused_qkv_3slice_decode": qkv_rows,
    }


def _bench_prefill_suite(device: torch.device, dtype: torch.dtype) -> Dict[str, List[Dict[str, Any]]]:
    torch.manual_seed(142)
    configs = [
        (512, 4, 8, 4096, 16),
        (512, 8, 8, 4096, 64),
        (2048, 8, 16, 4096, 16),
        (2048, 16, 16, 4096, 64),
        (512, 4, 8, 8192, 16),
        (512, 8, 8, 8192, 64),
        (2048, 8, 16, 8192, 16),
        (2048, 16, 16, 8192, 64),
    ]

    shrink_rows: List[Dict[str, Any]] = []
    expand_rows: List[Dict[str, Any]] = []
    scale = 0.5
    elem_bytes = 2

    for M_total, num_segs, num_loras, H, R in configs:
        x = torch.randn(M_total, H, device=device, dtype=dtype) * (1.0 / math.sqrt(H))
        w_a = torch.randn(num_loras, R, H, device=device, dtype=dtype) * 0.2
        w_b = torch.randn(num_loras, H, R, device=device, dtype=dtype) * 0.2
        seg_indptr, lora_idx, seg_meta, uniq = _make_prefill_segments(M_total, num_segs, num_loras, device)
        lora_idx_long = lora_idx.long()
        max_seg_len = max(ed - st for st, ed, _ in seg_meta)

        # ---- 1. sgmv_shrink ----
        y_ppu = torch.empty(M_total, R, device=device, dtype=dtype)
        y_loop = torch.empty(M_total, R, device=device, dtype=dtype)
        # Pre-allocate all padded BMM buffers outside timed loop
        x_pad = torch.zeros(num_segs, max_seg_len, H, device=device, dtype=dtype)
        w_a_sel = torch.empty(num_segs, R, H, device=device, dtype=dtype)
        out_pad = torch.empty(num_segs, max_seg_len, R, device=device, dtype=dtype)
        y_bmm_out = torch.empty(M_total, R, device=device, dtype=dtype)

        def fn_sgmv_shrink_ppu():
            sgmv_shrink(x, w_a, y_ppu, seg_indptr, lora_idx, scale=scale, add_inputs=False, validate_indices=False)

        def fn_sgmv_shrink_loop():
            for st, ed, l_id in seg_meta:
                y_loop[st:ed].copy_(F.linear(x[st:ed], w_a[l_id]) * scale)

        def fn_sgmv_shrink_bmm():
            x_pad.zero_()
            for g, (st, ed, _) in enumerate(seg_meta):
                x_pad[g, : ed - st].copy_(x[st:ed])
            torch.index_select(w_a, 0, lora_idx_long, out=w_a_sel)
            torch.bmm(x_pad, w_a_sel.transpose(1, 2), out=out_pad)
            out_pad.mul_(scale)
            for g, (st, ed, _) in enumerate(seg_meta):
                y_bmm_out[st:ed].copy_(out_pad[g, : ed - st])

        fn_sgmv_shrink_ppu()
        y_fp32_ref = torch.empty(M_total, R, device=device, dtype=dtype)
        for st, ed, l_id in seg_meta:
            y_fp32_ref[st:ed] = (F.linear(x[st:ed].float(), w_a[l_id].float()) * scale).to(dtype)
        max_err = (y_ppu.float() - y_fp32_ref.float()).abs().max().item()

        t_ppu = _median_cuda_ms(fn_sgmv_shrink_ppu)
        t_loop = _median_cuda_ms(fn_sgmv_shrink_loop)
        t_bmm = _median_cuda_ms(fn_sgmv_shrink_bmm)

        logical_bytes = (M_total * H + uniq * R * H + M_total * R) * elem_bytes
        shrink_rows.append(
            {
                "case": f"M{M_total}_S{num_segs}_H{H}_R{R}",
                "M_total": M_total,
                "num_segs": num_segs,
                "num_loras": num_loras,
                "active_unique_loras": uniq,
                "H": H,
                "R": R,
                "dtype": str(dtype).replace("torch.", ""),
                "ppu_ms": round(t_ppu, 4),
                "naive_loop_ms": round(t_loop, 4),
                "padded_bmm_ms": round(t_bmm, 4),
                "logical_effective_gbps": round(logical_bytes / (t_ppu * 1e6), 1),
                "speedup_vs_loop": round(t_loop / t_ppu, 2),
                "speedup_vs_bmm": round(t_bmm / t_ppu, 2),
                "max_abs_err_vs_fp32_ref": round(max_err, 6),
            }
        )

        # ---- 2. sgmv_expand (add_inputs=True, consistent in-place accumulation) ----
        x_mid = y_ppu.clone()
        y_base = torch.randn(M_total, H, device=device, dtype=dtype) * 0.5
        y_exp_ppu = y_base.clone()
        y_exp_loop = y_base.clone()
        y_exp_bmm = y_base.clone()
        x_mid_pad = torch.zeros(num_segs, max_seg_len, R, device=device, dtype=dtype)
        w_b_sel = torch.empty(num_segs, H, R, device=device, dtype=dtype)
        out_exp_pad = torch.empty(num_segs, max_seg_len, H, device=device, dtype=dtype)

        def fn_sgmv_expand_ppu():
            sgmv_expand(x_mid, w_b, y_exp_ppu, seg_indptr, lora_idx, scale=1.0, add_inputs=True, validate_indices=False)

        def fn_sgmv_expand_loop():
            for st, ed, l_id in seg_meta:
                y_exp_loop[st:ed].add_(F.linear(x_mid[st:ed], w_b[l_id]))

        def fn_sgmv_expand_bmm():
            x_mid_pad.zero_()
            for g, (st, ed, _) in enumerate(seg_meta):
                x_mid_pad[g, : ed - st].copy_(x_mid[st:ed])
            torch.index_select(w_b, 0, lora_idx_long, out=w_b_sel)
            torch.bmm(x_mid_pad, w_b_sel.transpose(1, 2), out=out_exp_pad)
            for g, (st, ed, _) in enumerate(seg_meta):
                y_exp_bmm[st:ed].add_(out_exp_pad[g, : ed - st])

        y_exp_ppu.copy_(y_base)
        fn_sgmv_expand_ppu()
        y_exp_fp32_ref = y_base.clone()
        for st, ed, l_id in seg_meta:
            y_exp_fp32_ref[st:ed] = (
                y_base[st:ed].float() + F.linear(x_mid[st:ed].float(), w_b[l_id].float())
            ).to(dtype)
        max_err_exp = (y_exp_ppu.float() - y_exp_fp32_ref.float()).abs().max().item()

        # Reset accumulators consistently before timing each baseline
        y_exp_ppu.copy_(y_base)
        t_exp_ppu = _median_cuda_ms(fn_sgmv_expand_ppu)
        y_exp_loop.copy_(y_base)
        t_exp_loop = _median_cuda_ms(fn_sgmv_expand_loop)
        y_exp_bmm.copy_(y_base)
        t_exp_bmm = _median_cuda_ms(fn_sgmv_expand_bmm)

        exp_bytes = (M_total * R + uniq * H * R + 2 * M_total * H) * elem_bytes
        expand_rows.append(
            {
                "case": f"M{M_total}_S{num_segs}_H{H}_R{R}",
                "M_total": M_total,
                "num_segs": num_segs,
                "num_loras": num_loras,
                "active_unique_loras": uniq,
                "H": H,
                "R": R,
                "dtype": str(dtype).replace("torch.", ""),
                "ppu_ms": round(t_exp_ppu, 4),
                "naive_loop_ms": round(t_exp_loop, 4),
                "padded_bmm_ms": round(t_exp_bmm, 4),
                "logical_effective_gbps": round(exp_bytes / (t_exp_ppu * 1e6), 1),
                "speedup_vs_loop": round(t_exp_loop / t_exp_ppu, 2),
                "speedup_vs_bmm": round(t_exp_bmm / t_exp_ppu, 2),
                "max_abs_err_vs_fp32_ref": round(max_err_exp, 6),
            }
        )

        del x, w_a, w_b, y_ppu, y_loop, x_pad, w_a_sel, out_pad, y_bmm_out, y_fp32_ref
        del x_mid, y_base, y_exp_ppu, y_exp_loop, y_exp_bmm, x_mid_pad, w_b_sel, out_exp_pad, y_exp_fp32_ref
        torch.cuda.empty_cache()

    return {
        "sgmv_shrink": shrink_rows,
        "sgmv_expand": expand_rows,
    }


def _bench_vllm_punica_wrapper(device: torch.device, dtype: torch.dtype) -> List[Dict[str, Any]]:
    """Benchmark real vLLM PunicaWrapperGPU (Triton) vs ppu_punica-patched PunicaWrapperGPU."""
    try:
        from vllm.lora.layers import LoRAMapping
        from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
    except Exception:
        return []

    torch.manual_seed(242)
    rows: List[Dict[str, Any]] = []
    H = 4096
    slices = (4096, 1024, 1024)
    H_out = sum(slices)
    R = 32
    max_loras = 16

    lora_a = tuple(torch.randn(max_loras, 1, R, H, device=device, dtype=dtype) * 0.2 for _ in slices)
    lora_b = tuple(torch.randn(max_loras, 1, sz, R, device=device, dtype=dtype) * 0.2 for sz in slices)
    lora_id_list = list(range(1, max_loras + 1))

    wrapper = PunicaWrapperGPU(max_num_batched_tokens=2048, max_batches=64, device=device)

    for regime, M, is_prefill in [
        ("vllm_decode_qkv_M1_R32", 1, False),
        ("vllm_decode_qkv_M32_R32", 32, False),
        ("vllm_decode_qkv_M64_R32", 64, False),
        ("vllm_prefill_qkv_M512_8seg_R32", 512, True),
        ("vllm_prefill_qkv_M2048_16seg_R32", 2048, True),
    ]:
        if is_prefill:
            num_segs = 8 if M == 512 else 16
            seg_len = M // num_segs
            index_mapping = []
            prompt_mapping = []
            for s in range(num_segs):
                lid = (s % max_loras) + 1
                index_mapping.extend([lid] * seg_len)
                prompt_mapping.append(lid)
        else:
            index_mapping = [(i % max_loras) + 1 for i in range(M)]
            prompt_mapping = index_mapping

        mapping = LoRAMapping(index_mapping=index_mapping, prompt_mapping=prompt_mapping, is_prefill=is_prefill)
        wrapper.update_metadata(
            mapping, lora_index_to_id=lora_id_list, max_loras=max_loras, vocab_size=1024, extra_vocab_size=0
        )

        x = torch.randn(M, H, device=device, dtype=dtype) * (1.0 / math.sqrt(H))
        y_base = torch.randn(M, H_out, device=device, dtype=dtype) * 0.5
        y = y_base.clone()
        buf = torch.zeros(3, M, R, device=device, dtype=torch.float32)

        def run_once():
            buf.zero_()
            wrapper.add_lora_linear(y, x, lora_a, lora_b, None, 0.5, slices, buffer=buf)

        y.copy_(y_base)
        t_triton = _median_cuda_ms(run_once, warmup=6, repeats=25, inner=3)
        y.copy_(y_base)
        with vllm_punica_patched():
            t_ppu = _median_cuda_ms(run_once, warmup=6, repeats=25, inner=3)

        rows.append(
            {
                "case": regime,
                "is_prefill": is_prefill,
                "M": M,
                "H_in": H,
                "slices": list(slices),
                "R": R,
                "vllm_triton_ms": round(t_triton, 4),
                "vllm_ppu_patched_ms": round(t_ppu, 4),
                "speedup_vs_vllm_triton": round(t_triton / t_ppu, 2),
            }
        )
        del x, y_base, y, buf
        torch.cuda.empty_cache()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 5 ppu-punica silicon benchmark on PPU-ZW810E")
    parser.add_argument("--out", type=str, default="results/track5_punica.json")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    args = parser.parse_args()

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    props = torch.cuda.get_device_properties(device)

    decode_res = _bench_decode_suite(device, dtype)
    prefill_res = _bench_prefill_suite(device, dtype)
    vllm_res = _bench_vllm_punica_wrapper(device, dtype)

    payload: Dict[str, Any] = {
        "track": "track5_punica",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": {
            "name": props.name,
            "capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
            "total_memory_mb": props.total_memory // (1024 * 1024),
            "l2_cache_mb": props.L2_cache_size // (1024 * 1024),
            "warp_size": props.warp_size,
        },
        "software": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "methodology": {
            "latency_metric": "median CUDA event operator invocation latency (ms) across 25 repeats",
            "logical_effective_gbps": (
                "min theoretical tensor traffic (unique active LoRA weights + activations + outputs) "
                "/ median_latency (GB/s)"
            ),
            "accuracy_metric": "max_abs_err_vs_fp32_ref measured against exact FP32 reference",
            "baselines": {
                "naive_loop": "Grouped per-active-LoRA (decode) / per-segment (prefill) PyTorch F.linear loop",
                "padded_bmm": (
                    "Pre-allocated index_select(out=...) + padded torch.bmm(out=...) with consistent "
                    "in-place accumulation and zero allocation inside timed loop"
                ),
                "vllm_triton": "Unpatched vLLM 0.7.2 PunicaWrapperGPU (Triton kernels)",
            },
            "validation_note": (
                "Benchmarks use validate_indices=False matching vLLM per-step metadata validation "
                "and CUDA-graph async dispatch (CUDA kernels always bounds-check 0 <= lora_idx < num_loras)."
            ),
        },
        "kernels": {
            **decode_res,
            **prefill_res,
        },
        "vllm_punica_wrapper_e2e": vllm_res,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== Track 5 (ppu-punica) Benchmark Summary on", props.name, "===")
    for section, items in payload["kernels"].items():
        print(f"\n[{section}]")
        for r in items:
            print(
                f"  {r['case']:28s} | ppu={r['ppu_ms']:7.4f} ms ({r['logical_effective_gbps']:7.1f} GB/s) "
                f"| loop={r['naive_loop_ms']:7.4f} ms ({r['speedup_vs_loop']:5.2f}x) "
                f"| bmm={r['padded_bmm_ms']:7.4f} ms ({r['speedup_vs_bmm']:5.2f}x) "
                f"| fp32_err={r['max_abs_err_vs_fp32_ref']:.5f}"
            )
    if vllm_res:
        print("\n[vllm_punica_wrapper_e2e (GQA 4096/1024/1024, R=32)]")
        for r in vllm_res:
            print(
                f"  {r['case']:34s} | triton={r['vllm_triton_ms']:7.4f} ms "
                f"| ppu_patched={r['vllm_ppu_patched_ms']:7.4f} ms "
                f"| speedup={r['speedup_vs_vllm_triton']:5.2f}x"
            )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
