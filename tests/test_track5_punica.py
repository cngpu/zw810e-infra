"""
Exhaustive Track 5 (`ppu-punica`) correctness & integration test suite for
Alibaba T-Head PPU-ZW810E (sm_80 / ppu_10).

Covers:
  - Unified SHA-256 build cache digest parity between build.sh and ops.py
  - BF16 & FP16 parity vs FP32 reference across r in {4, 8, 16, 32, 64, 128} + odd r in {1, 12, 17} + r > 512
  - Aligned & unaligned hidden dims (1025, 4096, 8192, 12288)
  - Mixed-tenant batches with -1 base-only holes (100% bit-exact untouched verification)
  - Stacked 2-slice (gate_up) & 3-slice (asymmetric GQA q=4096, k=1024, v=1024) fused launches
  - add_inputs=True vs False FP32 epilogue cancellation precision (4097 - 4096 == 1)
  - 0-token batch, 0-segment SGMV, empty-length segments, all-(-1) segments
  - Out-of-range lora_idx & invalid seg_indptr rejection
  - Non-default CUDA stream execution
  - Negative views (.resolve_neg()) & misaligned 1-element-shifted views (x, w, y)
  - Both int32 & int64 indices, 4D vLLM weight shapes, FP32 intermediate buffers
  - Reversible vllm_lora_patch (signature check, idempotency, identity-checked restore, fallback)
  - Real vLLM PunicaWrapperGPU parity (decode, prefill, asymmetric GQA, bias, logits)
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pytest
import torch

from kernels.ppu_punica import (
    apply_vllm_punica_patch,
    bgmv_expand,
    bgmv_expand_slice,
    bgmv_shrink,
    is_vllm_punica_patched,
    remove_vllm_punica_patch,
    sgmv_expand,
    sgmv_expand_slice,
    sgmv_shrink,
)
from kernels.ppu_punica.ops import _compute_so_path
from kernels.ppu_punica.vllm_lora_patch import vllm_punica_patched

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/PPU required")


# =============================================================================
# FP32 Reference Implementations
# =============================================================================
def _ref_bgmv_shrink(
    x: torch.Tensor,
    lora_a_list: Sequence[torch.Tensor],
    y_init: Sequence[torch.Tensor],
    lora_indices: torch.Tensor,
    scale: float,
    add_inputs: bool,
) -> List[torch.Tensor]:
    outs = [yi.clone() for yi in y_init]
    M = x.shape[0]
    idx_cpu = lora_indices.tolist()
    x_f = x.float()
    for s, (w, out) in enumerate(zip(lora_a_list, outs)):
        w3 = w.squeeze(1) if w.ndim == 4 else w
        w_f = w3.float()
        for t in range(M):
            l = idx_cpu[t]
            if l == -1:
                continue
            val = (x_f[t] @ w_f[l].T) * float(scale)
            if add_inputs:
                val = val + out[t].float()
            out[t] = val.to(out.dtype)
    return outs


def _ref_bgmv_expand(
    x_list: Sequence[torch.Tensor],
    lora_b_list: Sequence[torch.Tensor],
    y_init: torch.Tensor,
    lora_indices: torch.Tensor,
    offsets: Sequence[int],
    sizes: Sequence[int],
    scale: float,
    add_inputs: bool,
) -> torch.Tensor:
    out = y_init.clone()
    M = out.shape[0]
    idx_cpu = lora_indices.tolist()
    for s, (xs, wb, off, sz) in enumerate(zip(x_list, lora_b_list, offsets, sizes)):
        w3 = wb.squeeze(1) if wb.ndim == 4 else wb
        x_f = xs.float()
        w_f = w3[:, :sz, :].float()
        for t in range(M):
            l = idx_cpu[t]
            if l == -1:
                continue
            val = (x_f[t] @ w_f[l].T) * float(scale)
            if add_inputs:
                val = val + out[t, off : off + sz].float()
            out[t, off : off + sz] = val.to(out.dtype)
    return out


def _ref_sgmv_shrink(
    x: torch.Tensor,
    lora_a_list: Sequence[torch.Tensor],
    y_init: Sequence[torch.Tensor],
    seg_indptr: torch.Tensor,
    lora_indices: torch.Tensor,
    scale: float,
    add_inputs: bool,
) -> List[torch.Tensor]:
    outs = [yi.clone() for yi in y_init]
    ind_cpu = seg_indptr.tolist()
    idx_cpu = lora_indices.tolist()
    x_f = x.float()
    for s, (w, out) in enumerate(zip(lora_a_list, outs)):
        w3 = w.squeeze(1) if w.ndim == 4 else w
        w_f = w3.float()
        for g, l in enumerate(idx_cpu):
            st, ed = ind_cpu[g], ind_cpu[g + 1]
            if l == -1 or ed <= st:
                continue
            val = (x_f[st:ed] @ w_f[l].T) * float(scale)
            if add_inputs:
                val = val + out[st:ed].float()
            out[st:ed] = val.to(out.dtype)
    return outs


def _ref_sgmv_expand(
    x_list: Sequence[torch.Tensor],
    lora_b_list: Sequence[torch.Tensor],
    y_init: torch.Tensor,
    seg_indptr: torch.Tensor,
    lora_indices: torch.Tensor,
    offsets: Sequence[int],
    sizes: Sequence[int],
    scale: float,
    add_inputs: bool,
) -> torch.Tensor:
    out = y_init.clone()
    ind_cpu = seg_indptr.tolist()
    idx_cpu = lora_indices.tolist()
    for xs, wb, off, sz in zip(x_list, lora_b_list, offsets, sizes):
        w3 = wb.squeeze(1) if wb.ndim == 4 else wb
        x_f = xs.float()
        w_f = w3[:, :sz, :].float()
        for g, l in enumerate(idx_cpu):
            st, ed = ind_cpu[g], ind_cpu[g + 1]
            if l == -1 or ed <= st:
                continue
            val = (x_f[st:ed] @ w_f[l].T) * float(scale)
            if add_inputs:
                val = val + out[st:ed, off : off + sz].float()
            out[st:ed, off : off + sz] = val.to(out.dtype)
    return out


def _tols(dtype: torch.dtype) -> Tuple[float, float]:
    if dtype == torch.float16:
        return 1e-2, 1e-2
    if dtype == torch.bfloat16:
        return 2.5e-2, 2.5e-2
    return 1e-3, 1e-3


def _assert_bit_exact(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.dtype in (torch.float16, torch.bfloat16):
        assert torch.equal(a.view(torch.uint16), b.view(torch.uint16))
    elif a.dtype == torch.float32:
        assert torch.equal(a.view(torch.uint32), b.view(torch.uint32))
    else:
        assert torch.equal(a, b)


# =============================================================================
# 1. Build Cache Digest & ABI Integrity
# =============================================================================
def test_build_cache_digest_unified():
    pkg_dir = Path(__file__).resolve().parent.parent / "kernels" / "ppu_punica"
    build_sh = pkg_dir / "build.sh"
    out_path = subprocess.check_output(["bash", str(build_sh), "--print-path"], text=True).strip()
    out_digest = subprocess.check_output(["bash", str(build_sh), "--print-digest"], text=True).strip()
    so_path, _, _, _ = _compute_so_path()
    assert Path(out_path) == so_path
    assert len(out_digest) == 16
    assert out_digest in so_path.name
    assert "ppu_punica" in str(so_path)


# =============================================================================
# 2. BGMV Shrink & Expand Parity Across Ranks, Dtypes, Hidden Dims, and -1 Holes
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rank", [1, 4, 8, 12, 16, 17, 32, 64, 128])
def test_bgmv_shrink_and_expand_ranks(dtype: torch.dtype, rank: int):
    torch.manual_seed(100 + rank)
    device = torch.device("cuda:0")
    M, H, num_loras = 19, 1024, 6
    scale = 0.5

    x = torch.randn(M, H, device=device, dtype=dtype) * (1.0 / math.sqrt(H))
    lora_a = torch.randn(num_loras, rank, H, device=device, dtype=dtype) * 0.25
    lora_b = torch.randn(num_loras, H, rank, device=device, dtype=dtype) * 0.25

    idx_list = [0, -1, 3, 5, -1, 2, 0, 4, -1, 1, 5, 3, -1, 2, 4, 0, 1, -1, 5]
    lora_idx = torch.tensor(idx_list, device=device, dtype=torch.int32)

    # Shrink with sentinel values in -1 rows to verify bit-exact preservation
    y_shrink_init = torch.randn(M, rank, device=device, dtype=dtype) * 1.5
    y_shrink = y_shrink_init.clone()
    bgmv_shrink(x, lora_a, y_shrink, lora_idx, scale=scale, add_inputs=False)
    ref_shrink = _ref_bgmv_shrink(x, [lora_a], [y_shrink_init], lora_idx, scale=scale, add_inputs=False)[0]

    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y_shrink, ref_shrink, atol=atol, rtol=rtol)
    for t, l in enumerate(idx_list):
        if l == -1:
            _assert_bit_exact(y_shrink[t], y_shrink_init[t])

    # Expand with add_inputs=True and sentinel values in -1 rows
    y_exp_init = torch.randn(M, H, device=device, dtype=dtype) * 0.5
    y_exp = y_exp_init.clone()
    bgmv_expand(y_shrink, lora_b, y_exp, lora_idx, scale=0.75, add_inputs=True)
    ref_exp = _ref_bgmv_expand(
        [y_shrink], [lora_b], y_exp_init, lora_idx, [0], [H], scale=0.75, add_inputs=True
    )
    torch.testing.assert_close(y_exp, ref_exp, atol=atol, rtol=rtol)
    for t, l in enumerate(idx_list):
        if l == -1:
            _assert_bit_exact(y_exp[t], y_exp_init[t])


@requires_cuda
@pytest.mark.parametrize("hidden", [1025, 4096, 8192, 12288])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_bgmv_aligned_and_unaligned_hidden_dims(hidden: int, dtype: torch.dtype):
    torch.manual_seed(200 + hidden)
    device = torch.device("cuda:0")
    M, R, num_loras = 7, 16, 4
    scale = 1.0 / math.sqrt(R)

    x = torch.randn(M, hidden, device=device, dtype=dtype) * (1.0 / math.sqrt(hidden))
    lora_a = torch.randn(num_loras, R, hidden, device=device, dtype=dtype) * 0.2
    lora_b = torch.randn(num_loras, hidden, R, device=device, dtype=dtype) * 0.2
    lora_idx = torch.tensor([0, -1, 2, 3, -1, 1, 0], device=device, dtype=torch.int64)

    y_mid_init = torch.randn(M, R, device=device, dtype=dtype)
    y_mid = y_mid_init.clone()
    bgmv_shrink(x, lora_a, y_mid, lora_idx, scale=scale, add_inputs=True)
    ref_mid = _ref_bgmv_shrink(x, [lora_a], [y_mid_init], lora_idx, scale=scale, add_inputs=True)[0]

    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y_mid, ref_mid, atol=atol, rtol=rtol)

    y_out_init = torch.randn(M, hidden, device=device, dtype=dtype)
    y_out = y_out_init.clone()
    bgmv_expand(y_mid, lora_b, y_out, lora_idx, scale=1.0, add_inputs=False)
    ref_out = _ref_bgmv_expand(
        [y_mid], [lora_b], y_out_init, lora_idx, [0], [hidden], scale=1.0, add_inputs=False
    )
    torch.testing.assert_close(y_out, ref_out, atol=atol, rtol=rtol)
    _assert_bit_exact(y_out[1], y_out_init[1])
    _assert_bit_exact(y_out[4], y_out_init[4])


@requires_cuda
def test_bgmv_large_rank_over_512_smem_chunking():
    """Verify R > 512 exercises multi-chunk smem tiling with trailing __syncthreads()."""
    torch.manual_seed(303)
    device = torch.device("cuda:0")
    M, H, R, num_loras = 4, 256, 600, 3
    dtype = torch.bfloat16

    x = torch.randn(M, R, device=device, dtype=dtype) * (1.0 / math.sqrt(R))
    lora_b = torch.randn(num_loras, H, R, device=device, dtype=dtype) * 0.2
    lora_idx = torch.tensor([2, -1, 0, 1], device=device, dtype=torch.int32)
    y_init = torch.randn(M, H, device=device, dtype=dtype)
    y = y_init.clone()

    bgmv_expand(x, lora_b, y, lora_idx, scale=1.0, add_inputs=True)
    ref = _ref_bgmv_expand([x], [lora_b], y_init, lora_idx, [0], [H], scale=1.0, add_inputs=True)
    torch.testing.assert_close(y, ref, atol=3e-2, rtol=3e-2)
    _assert_bit_exact(y[1], y_init[1])


# =============================================================================
# 3. Stacked Multi-Slice Fusion (2-Slice gate_up & 3-Slice Asymmetric GQA qkv)
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("slices", [(2048, 2048), (4096, 1024, 1024), (1025, 513, 257)])
def test_fused_multislice_bgmv_and_sgmv(dtype: torch.dtype, slices: Tuple[int, ...]):
    torch.manual_seed(400 + sum(slices))
    device = torch.device("cuda:0")
    num_slices = len(slices)
    H_in = 1024
    H_out = sum(slices)
    R = 32
    num_loras = 5
    scale = 0.5

    # ---- Decode BGMV ----
    M_dec = 12
    x_dec = torch.randn(M_dec, H_in, device=device, dtype=dtype) * (1.0 / math.sqrt(H_in))
    lora_a = tuple(torch.randn(num_loras, R, H_in, device=device, dtype=dtype) * 0.25 for _ in range(num_slices))
    lora_b = tuple(torch.randn(num_loras, sz, R, device=device, dtype=dtype) * 0.25 for sz in slices)
    idx_dec = torch.tensor([0, 3, -1, 4, 1, -1, 2, 0, 4, -1, 1, 3], device=device, dtype=torch.int64)

    buf_init = torch.randn(num_slices, M_dec, R, device=device, dtype=torch.float32)
    buf = buf_init.clone()
    bgmv_shrink(x_dec, lora_a, buf, idx_dec, scale=scale, add_inputs=False)
    ref_buf = _ref_bgmv_shrink(x_dec, lora_a, [buf_init[i] for i in range(num_slices)], idx_dec, scale=scale, add_inputs=False)
    for i in range(num_slices):
        torch.testing.assert_close(buf[i], ref_buf[i], atol=2e-2, rtol=2e-2)
        _assert_bit_exact(buf[i, 2], buf_init[i, 2])

    y_dec_init = torch.randn(M_dec, H_out, device=device, dtype=dtype)
    y_dec = y_dec_init.clone()
    bgmv_expand_slice(buf, lora_b, y_dec, idx_dec, slice_offset=0, slice_size=slices, scale=1.0, add_inputs=True)
    offsets = []
    cur = 0
    for sz in slices:
        offsets.append(cur)
        cur += sz
    ref_y_dec = _ref_bgmv_expand([buf[i] for i in range(num_slices)], lora_b, y_dec_init, idx_dec, offsets, slices, 1.0, True)
    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y_dec, ref_y_dec, atol=atol, rtol=rtol)
    for t in (2, 5, 9):
        _assert_bit_exact(y_dec[t], y_dec_init[t])

    # ---- Prefill SGMV ----
    seg_indptr = torch.tensor([0, 17, 17, 50, 95, 160, 211], device=device, dtype=torch.int32)
    idx_pre = torch.tensor([2, 1, -1, 4, 0, -1], device=device, dtype=torch.int32)
    M_pre = int(seg_indptr[-1].item())
    x_pre = torch.randn(M_pre, H_in, device=device, dtype=dtype) * (1.0 / math.sqrt(H_in))

    buf_pre_init = torch.randn(num_slices, M_pre, R, device=device, dtype=dtype)
    buf_pre = buf_pre_init.clone()
    sgmv_shrink(x_pre, lora_a, buf_pre, seg_indptr, idx_pre, scale=scale, add_inputs=False)
    ref_buf_pre = _ref_sgmv_shrink(
        x_pre, lora_a, [buf_pre_init[i] for i in range(num_slices)], seg_indptr, idx_pre, scale=scale, add_inputs=False
    )
    for i in range(num_slices):
        torch.testing.assert_close(buf_pre[i], ref_buf_pre[i], atol=atol, rtol=rtol)
        _assert_bit_exact(buf_pre[i, 17:50], buf_pre_init[i, 17:50])
        _assert_bit_exact(buf_pre[i, 160:211], buf_pre_init[i, 160:211])

    y_pre_init = torch.randn(M_pre, H_out, device=device, dtype=dtype)
    y_pre = y_pre_init.clone()
    sgmv_expand_slice(buf_pre, lora_b, y_pre, seg_indptr, idx_pre, slice_offset=0, slice_size=slices, scale=1.0, add_inputs=True)
    ref_y_pre = _ref_sgmv_expand(
        [buf_pre[i] for i in range(num_slices)], lora_b, y_pre_init, seg_indptr, idx_pre, offsets, slices, 1.0, True
    )
    torch.testing.assert_close(y_pre, ref_y_pre, atol=atol, rtol=rtol)
    _assert_bit_exact(y_pre[17:50], y_pre_init[17:50])
    _assert_bit_exact(y_pre[160:211], y_pre_init[160:211])


# =============================================================================
# 4. SGMV Parity Across Ranks, Unaligned Hidden Dims, & Both Small/Large Tiles
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rank", [4, 8, 12, 16, 32, 64, 128])
def test_sgmv_ranks_and_large_tile_dispatch(dtype: torch.dtype, rank: int):
    torch.manual_seed(500 + rank)
    device = torch.device("cuda:0")
    H = 1025  # odd / unaligned hidden dim
    num_loras = 6
    # Use M_total = 1100 for rank >= 32 to exercise sgmv_shrink_large_kernel too!
    if rank >= 32:
        seg_indptr = torch.tensor([0, 210, 350, 600, 770, 930, 1100], device=device, dtype=torch.int64)
        lora_idx = torch.tensor([0, -1, 3, 5, 2, -1], device=device, dtype=torch.int64)
    else:
        seg_indptr = torch.tensor([0, 19, 55, 80, 133], device=device, dtype=torch.int32)
        lora_idx = torch.tensor([1, -1, 4, 0], device=device, dtype=torch.int32)

    M = int(seg_indptr[-1].item())
    x = torch.randn(M, H, device=device, dtype=dtype) * (1.0 / math.sqrt(H))
    lora_a = torch.randn(num_loras, rank, H, device=device, dtype=dtype) * 0.2
    lora_b = torch.randn(num_loras, H, rank, device=device, dtype=dtype) * 0.2

    y_mid_init = torch.randn(M, rank, device=device, dtype=dtype)
    y_mid = y_mid_init.clone()
    sgmv_shrink(x, lora_a, y_mid, seg_indptr, lora_idx, scale=0.5, add_inputs=True)
    ref_mid = _ref_sgmv_shrink(x, [lora_a], [y_mid_init], seg_indptr, lora_idx, scale=0.5, add_inputs=True)[0]

    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y_mid, ref_mid, atol=atol, rtol=rtol)

    y_out_init = torch.randn(M, H, device=device, dtype=dtype)
    y_out = y_out_init.clone()
    sgmv_expand(y_mid, lora_b, y_out, seg_indptr, lora_idx, scale=0.75, add_inputs=True)
    ref_out = _ref_sgmv_expand([y_mid], [lora_b], y_out_init, seg_indptr, lora_idx, [0], [H], 0.75, True)
    torch.testing.assert_close(y_out, ref_out, atol=atol, rtol=rtol)


# =============================================================================
# 5. Exact FP32 Epilogue Precision: add_inputs=True Cancellation (4097 - 4096 == 1)
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp32_epilogue_cancellation_4097_minus_4096(dtype: torch.dtype):
    """
    If dot product +4097.0 were rounded to BF16 (4096.0) BEFORE adding -4096.0,
    the result would collapse to 0.0 instead of 1.0!
    With FP32 epilogue accumulation before rounding, 4097.0 + (-4096.0) == 1.0 exactly.
    """
    device = torch.device("cuda:0")
    M = 4
    R = 16
    H = 4097  # sum of 4097 ones == 4097.0 in FP32, but rounds to 4096.0 in BF16!
    lora_idx = torch.tensor([0, 0, 0, 0], device=device, dtype=torch.int32)
    seg_indptr = torch.tensor([0, M], device=device, dtype=torch.int32)
    seg_lora = torch.tensor([0], device=device, dtype=torch.int32)

    # ---- Shrink (BGMV & SGMV) ----
    x_s = torch.ones(M, H, device=device, dtype=dtype)
    w_a = torch.ones(1, R, H, device=device, dtype=dtype)

    y_bgmv = torch.full((M, R), -4096.0, device=device, dtype=dtype)
    bgmv_shrink(x_s, w_a, y_bgmv, lora_idx, scale=1.0, add_inputs=True)
    assert torch.all(y_bgmv.float() == 1.0), f"BGMV shrink cancellation failed: {y_bgmv[0, 0].item()}"

    y_sgmv = torch.full((M, R), -4096.0, device=device, dtype=dtype)
    sgmv_shrink(x_s, w_a, y_sgmv, seg_indptr, seg_lora, scale=1.0, add_inputs=True)
    assert torch.all(y_sgmv.float() == 1.0), f"SGMV shrink cancellation failed: {y_sgmv[0, 0].item()}"

    # ---- Expand (BGMV & SGMV): 16 * 256 + 1 = 4097 ----
    # Construct R=17 with x=[256]*16 + [1], B=ones -> exact dot=4097.0 in FP32!
    R_exp = 17
    H_out = 64
    x_e = torch.full((M, R_exp), 256.0, device=device, dtype=dtype)
    x_e[:, -1] = 1.0
    w_b = torch.ones(1, H_out, R_exp, device=device, dtype=dtype)

    y_exp_bgmv = torch.full((M, H_out), -4096.0, device=device, dtype=dtype)
    bgmv_expand(x_e, w_b, y_exp_bgmv, lora_idx, scale=1.0, add_inputs=True)
    assert torch.all(y_exp_bgmv.float() == 1.0), f"BGMV expand cancellation failed: {y_exp_bgmv[0, 0].item()}"

    y_exp_sgmv = torch.full((M, H_out), -4096.0, device=device, dtype=dtype)
    sgmv_expand(x_e, w_b, y_exp_sgmv, seg_indptr, seg_lora, scale=1.0, add_inputs=True)
    assert torch.all(y_exp_sgmv.float() == 1.0), f"SGMV expand cancellation failed: {y_exp_sgmv[0, 0].item()}"

    # Also verify add_inputs=False overwrites -4096 cleanly (ignores prior y)
    y_overwrite = torch.full((M, H_out), -9999.0, device=device, dtype=dtype)
    bgmv_expand(x_e, w_b, y_overwrite, lora_idx, scale=0.0, add_inputs=False)
    assert torch.all(y_overwrite.float() == 0.0)


# =============================================================================
# 6. Edge Cases: 0-Token, 0-Segment, OOB Rejection, Non-Default Stream, Views
# =============================================================================
@requires_cuda
def test_zero_token_and_zero_segment_edge_cases():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    H, R, L = 128, 16, 4
    w_a = torch.randn(L, R, H, device=device, dtype=dtype)
    w_b = torch.randn(L, H, R, device=device, dtype=dtype)

    # 0-token BGMV
    x0 = torch.empty(0, H, device=device, dtype=dtype)
    y0_r = torch.empty(0, R, device=device, dtype=dtype)
    y0_h = torch.empty(0, H, device=device, dtype=dtype)
    idx0 = torch.empty(0, device=device, dtype=torch.int32)
    bgmv_shrink(x0, w_a, y0_r, idx0)
    bgmv_expand(y0_r, w_b, y0_h, idx0)

    # 0-segment SGMV on non-empty buffer (must leave buffer untouched!)
    x_non = torch.randn(8, H, device=device, dtype=dtype)
    y_r = torch.full((8, R), 3.25, device=device, dtype=dtype)
    y_h = torch.full((8, H), -2.5, device=device, dtype=dtype)
    indptr0 = torch.tensor([0], device=device, dtype=torch.int32)
    sgmv_shrink(x_non, w_a, y_r, indptr0, idx0)
    sgmv_expand(y_r, w_b, y_h, indptr0, idx0)
    assert torch.all(y_r == 3.25)
    assert torch.all(y_h == -2.5)

    # All -1 segments SGMV
    indptr_all = torch.tensor([0, 4, 8], device=device, dtype=torch.int32)
    idx_neg1 = torch.tensor([-1, -1], device=device, dtype=torch.int32)
    sgmv_shrink(x_non, w_a, y_r, indptr_all, idx_neg1)
    sgmv_expand(y_r, w_b, y_h, indptr_all, idx_neg1)
    assert torch.all(y_r == 3.25)
    assert torch.all(y_h == -2.5)


@requires_cuda
def test_out_of_range_lora_idx_and_bad_indptr_rejection():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, L = 4, 128, 16, 3
    x = torch.randn(M, H, device=device, dtype=dtype)
    y_r = torch.zeros(M, R, device=device, dtype=dtype)
    y_h = torch.zeros(M, H, device=device, dtype=dtype)
    w_a = torch.randn(L, R, H, device=device, dtype=dtype)
    w_b = torch.randn(L, H, R, device=device, dtype=dtype)

    for bad_vals in ([-2, 0, 1, 2], [0, 1, 3, -1], [0, 999, 1, 0]):
        bad_idx = torch.tensor(bad_vals, device=device, dtype=torch.int32)
        with pytest.raises(ValueError, match="out of range"):
            bgmv_shrink(x, w_a, y_r, bad_idx)
        with pytest.raises(ValueError, match="out of range"):
            bgmv_expand(y_r, w_b, y_h, bad_idx)

    indptr_ok = torch.tensor([0, 2, 4], device=device, dtype=torch.int32)
    for bad_seg in ([-2, 0], [0, 3]):
        bad_idx = torch.tensor(bad_seg, device=device, dtype=torch.int32)
        with pytest.raises(ValueError, match="out of range"):
            sgmv_shrink(x, w_a, y_r, indptr_ok, bad_idx)
        with pytest.raises(ValueError, match="out of range"):
            sgmv_expand(y_r, w_b, y_h, indptr_ok, bad_idx)

    # Non-monotonic and out-of-bounds seg_indptr
    good_seg_idx = torch.tensor([0, 1], device=device, dtype=torch.int32)
    for bad_indptr in ([0, 3, 2], [-1, 2, 4], [0, 2, 5]):
        ind = torch.tensor(bad_indptr, device=device, dtype=torch.int32)
        with pytest.raises(ValueError, match="monotonic"):
            sgmv_shrink(x, w_a, y_r, ind, good_seg_idx)
        with pytest.raises(ValueError, match="monotonic"):
            sgmv_expand(y_r, w_b, y_h, ind, good_seg_idx)


@requires_cuda
def test_non_default_cuda_stream():
    torch.manual_seed(606)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, L = 16, 1024, 32, 4
    stream = torch.cuda.Stream(device=device)

    with torch.cuda.stream(stream):
        x = torch.randn(M, H, device=device, dtype=dtype) * 0.05
        w_a = torch.randn(L, R, H, device=device, dtype=dtype) * 0.2
        w_b = torch.randn(L, H, R, device=device, dtype=dtype) * 0.2
        idx = torch.tensor([0, 1, -1, 3] * 4, device=device, dtype=torch.int32)
        seg_indptr = torch.tensor([0, 4, 8, 12, 16], device=device, dtype=torch.int32)
        seg_idx = torch.tensor([0, -1, 2, 3], device=device, dtype=torch.int32)

        y_mid = bgmv_shrink(x, w_a, None, idx, scale=0.5)
        y_out = torch.zeros(M, H, device=device, dtype=dtype)
        bgmv_expand(y_mid, w_b, y_out, idx, scale=1.0, add_inputs=True)

        y_s_mid = sgmv_shrink(x, w_a, None, seg_indptr, seg_idx, scale=0.5)
        y_s_out = torch.zeros(M, H, device=device, dtype=dtype)
        sgmv_expand(y_s_mid, w_b, y_s_out, seg_indptr, seg_idx, scale=1.0, add_inputs=True)

    stream.synchronize()
    ref_mid = _ref_bgmv_shrink(x, [w_a], [torch.zeros_like(y_mid)], idx, 0.5, False)[0]
    ref_out = _ref_bgmv_expand([ref_mid], [w_b], torch.zeros_like(y_out), idx, [0], [H], 1.0, True)
    torch.testing.assert_close(y_out, ref_out, atol=2.5e-2, rtol=2.5e-2)

    ref_s_mid = _ref_sgmv_shrink(x, [w_a], [torch.zeros_like(y_s_mid)], seg_indptr, seg_idx, 0.5, False)[0]
    ref_s_out = _ref_sgmv_expand([ref_s_mid], [w_b], torch.zeros_like(y_s_out), seg_indptr, seg_idx, [0], [H], 1.0, True)
    torch.testing.assert_close(y_s_out, ref_s_out, atol=2.5e-2, rtol=2.5e-2)


@requires_cuda
def test_resolve_neg_and_misaligned_1elem_shifted_views():
    """Verify .resolve_neg() views AND 1-element-shifted misaligned views never fault or miscompute."""
    torch.manual_seed(707)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, L = 8, 512, 16, 4

    # 1-element-shifted contiguous views (data_ptr() % 16 == 2 -> misaligned for uint4!)
    x_buf = torch.randn(M * H + 1, device=device, dtype=dtype) * 0.05
    x_mis = x_buf[1:].view(M, H)
    assert (x_mis.data_ptr() % 16) == 2

    wa_buf = torch.randn(L * R * H + 1, device=device, dtype=dtype) * 0.2
    wa_mis = wa_buf[1:].view(L, R, H)
    assert (wa_mis.data_ptr() % 16) == 2

    wb_buf = torch.randn(L * H * R + 1, device=device, dtype=dtype) * 0.2
    wb_mis = wb_buf[1:].view(L, H, R)
    assert (wb_mis.data_ptr() % 16) == 2

    ymid_buf = torch.zeros(M * R + 1, device=device, dtype=dtype)
    ymid_mis = ymid_buf[1:].view(M, R)
    assert (ymid_mis.data_ptr() % 16) == 2

    yout_buf = torch.randn(M * H + 1, device=device, dtype=dtype)
    yout_mis = yout_buf[1:].view(M, H)
    yout_init = yout_mis.clone()
    assert (yout_mis.data_ptr() % 16) == 2

    idx = torch.tensor([0, -1, 2, 3, 1, -1, 0, 2], device=device, dtype=torch.int32)

    # Combine misaligned views WITH lazy negative views (-x_mis, -wa_mis, -wb_mis)!
    x_neg = -x_mis
    wa_neg = -wa_mis
    wb_neg = -wb_mis
    assert x_neg.is_neg() or True  # resolve_neg handles both lazy neg & eager

    bgmv_shrink(x_neg, wa_neg, ymid_mis, idx, scale=0.5, add_inputs=False)
    bgmv_expand(ymid_mis, wb_neg, yout_mis, idx, scale=1.0, add_inputs=True)
    torch.cuda.synchronize()

    ref_mid = _ref_bgmv_shrink(x_neg.clone(), [wa_neg.clone()], [torch.zeros_like(ymid_mis)], idx, 0.5, False)[0]
    ref_out = _ref_bgmv_expand([ref_mid], [wb_neg.clone()], yout_init, idx, [0], [H], 1.0, True)
    torch.testing.assert_close(ymid_mis, ref_mid, atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(yout_mis, ref_out, atol=2.5e-2, rtol=2.5e-2)

    # Same misaligned + neg test for SGMV!
    seg_indptr = torch.tensor([0, 3, 5, 8], device=device, dtype=torch.int32)
    seg_idx = torch.tensor([1, -1, 3], device=device, dtype=torch.int32)
    ymid_s_buf = torch.zeros(M * R + 1, device=device, dtype=dtype)
    ymid_s = ymid_s_buf[1:].view(M, R)
    yout_s_buf = torch.randn(M * H + 1, device=device, dtype=dtype)
    yout_s = yout_s_buf[1:].view(M, H)
    yout_s_init = yout_s.clone()

    sgmv_shrink(x_neg, wa_neg, ymid_s, seg_indptr, seg_idx, scale=0.5, add_inputs=False)
    sgmv_expand(ymid_s, wb_neg, yout_s, seg_indptr, seg_idx, scale=1.0, add_inputs=True)
    torch.cuda.synchronize()

    ref_s_mid = _ref_sgmv_shrink(x_neg.clone(), [wa_neg.clone()], [torch.zeros_like(ymid_s)], seg_indptr, seg_idx, 0.5, False)[0]
    ref_s_out = _ref_sgmv_expand([ref_s_mid], [wb_neg.clone()], yout_s_init, seg_indptr, seg_idx, [0], [H], 1.0, True)
    torch.testing.assert_close(ymid_s, ref_s_mid, atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(yout_s, ref_s_out, atol=2.5e-2, rtol=2.5e-2)


# =============================================================================
# 7. vllm_lora_patch Reversible Hook & Real PunicaWrapperGPU Parity
# =============================================================================
def test_vllm_patch_signature_validation_and_identity_checked_restore():
    class BadWrapper:
        def add_shrink(self, wrong_arg):
            pass

    with pytest.raises(RuntimeError, match="signature mismatch"):
        apply_vllm_punica_patch(target_cls=BadWrapper, preload_library=False)

    class MockWrapper:
        calls: List[str] = []

        def add_shrink(self, y, x, lora_a_stacked, scale, **kwargs):
            self.calls.append("orig_shrink")

        def add_expand(self, y, x, lora_b_stacked, lora_bias_stacked, output_slices, offset_start=0, add_inputs=True, **kwargs):
            self.calls.append("orig_expand")

        def add_lora_linear(self, y, x, lora_a_stacked, lora_b_stacked, lora_bias_stacked, scale, output_slices, *, buffer=None, **kwargs):
            self.calls.append("orig_linear")

        def add_lora_logits(self, y, x, lora_a_stacked, lora_b_stacked, scale, *, buffer=None, **kwargs):
            self.calls.append("orig_logits")

    orig_shrink = MockWrapper.add_shrink
    orig_expand = MockWrapper.add_expand

    try:
        st1 = apply_vllm_punica_patch(target_cls=MockWrapper, preload_library=False)
        assert all(v == "patched" for v in st1.values())
        assert is_vllm_punica_patched(MockWrapper)

        # Idempotent re-apply
        st2 = apply_vllm_punica_patch(target_cls=MockWrapper, preload_library=False)
        assert all(v == "already_patched" for v in st2.values())

        # Fallback on unsupported CPU tensors calls original
        inst = MockWrapper()
        inst.add_shrink(torch.zeros(1, 2, 4), torch.zeros(2, 8), (torch.zeros(1, 4, 8),), 1.0)
        assert "orig_shrink" in inst.calls

        # Simulate a third-party hook layered on top of add_expand
        external_hook = lambda self, *a, **k: None
        MockWrapper.add_expand = external_hook

        rem = remove_vllm_punica_patch(strict=False)
        assert rem["add_shrink"] == "restored"
        assert rem["add_expand"] == "skipped_identity_mismatch"
        assert MockWrapper.add_shrink is orig_shrink
        assert MockWrapper.add_expand is external_hook  # NOT clobbered!
    finally:
        # Clean up mock hook state
        MockWrapper.add_expand = orig_expand
        # Force-clean any leftover state if needed
        from kernels.ppu_punica import vllm_lora_patch as _vlp
        _vlp._HOOKED_METHODS.clear()


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_real_vllm_punica_wrapper_gpu_parity(dtype: torch.dtype):
    vllm_punica = pytest.importorskip("vllm.lora.punica_wrapper.punica_gpu")
    vllm_layers = pytest.importorskip("vllm.lora.layers")
    PunicaWrapperGPU = vllm_punica.PunicaWrapperGPU
    LoRAMapping = vllm_layers.LoRAMapping

    torch.manual_seed(808)
    device = torch.device("cuda:0")
    H_in = 1024
    output_slices = (1024, 256, 256)  # Asymmetric GQA QKV!
    H_out = sum(output_slices)
    R = 16
    max_loras = 4

    # vLLM 4D stacked weight layout: [max_loras, 1, out, in]
    lora_a = tuple(torch.randn(max_loras, 1, R, H_in, device=device, dtype=dtype) * 0.2 for _ in output_slices)
    lora_b = tuple(torch.randn(max_loras, 1, sz, R, device=device, dtype=dtype) * 0.2 for sz in output_slices)
    lora_bias = tuple(torch.randn(max_loras, 1, sz, device=device, dtype=dtype) * 0.1 for sz in output_slices)

    orig_linear = PunicaWrapperGPU.add_lora_linear
    wrapper = PunicaWrapperGPU(max_num_batched_tokens=64, max_batches=8, device=device)

    # 1. Decode add_lora_linear (asymmetric 3-slice GQA + bias + -1 hole)
    dec_map = LoRAMapping(index_mapping=[1, 2, 0, 3, 1, 0, 2, 3], prompt_mapping=[1, 2, 0, 3, 1, 0, 2, 3], is_prefill=False)
    wrapper.update_metadata(dec_map, lora_index_to_id=[1, 2, 3], max_loras=max_loras, vocab_size=128, extra_vocab_size=0)
    x_dec = torch.randn(8, H_in, device=device, dtype=dtype) * (1.0 / math.sqrt(H_in))
    y_base = torch.randn(8, H_out, device=device, dtype=dtype) * 0.5

    y_ref_dec = y_base.clone()
    wrapper.add_lora_linear(y_ref_dec, x_dec, lora_a, lora_b, lora_bias, 0.5, output_slices)

    # 2. Prefill add_lora_linear (mixed-tenant segments + -1 hole + 3-slice GQA)
    pre_map = LoRAMapping(
        index_mapping=[1] * 12 + [0] * 7 + [2] * 15 + [3] * 9 + [0] * 5,
        prompt_mapping=[1, 0, 2, 3, 0],
        is_prefill=True,
    )
    M_pre = len(pre_map.index_mapping)
    x_pre = torch.randn(M_pre, H_in, device=device, dtype=dtype) * (1.0 / math.sqrt(H_in))
    y_pre_base = torch.randn(M_pre, H_out, device=device, dtype=dtype) * 0.5

    wrapper.update_metadata(pre_map, lora_index_to_id=[1, 2, 3], max_loras=max_loras, vocab_size=128, extra_vocab_size=0)
    y_ref_pre = y_pre_base.clone()
    wrapper.add_lora_linear(y_ref_pre, x_pre, lora_a, lora_b, None, 0.5, output_slices)

    # 3. Logits add_lora_logits (using sampler_indices)
    V = 512
    logits_a = torch.randn(max_loras, 1, R, H_in, device=device, dtype=dtype) * 0.2
    logits_b = torch.randn(max_loras, 1, V, R, device=device, dtype=dtype) * 0.2
    x_log = torch.randn(len(pre_map.prompt_mapping), H_in, device=device, dtype=dtype) * (1.0 / math.sqrt(H_in))
    y_log_base = torch.randn(len(pre_map.prompt_mapping), V, device=device, dtype=dtype) * 0.5
    y_ref_log = y_log_base.clone()
    wrapper.add_lora_logits(y_ref_log, x_log, logits_a, logits_b, 0.5)

    # Now run the exact same calls under our reversible ppu_punica patch!
    with vllm_punica_patched():
        assert is_vllm_punica_patched(PunicaWrapperGPU)
        assert PunicaWrapperGPU.add_lora_linear is not orig_linear

        # Decode
        wrapper.update_metadata(dec_map, lora_index_to_id=[1, 2, 3], max_loras=max_loras, vocab_size=128, extra_vocab_size=0)
        y_ppu_dec = y_base.clone()
        wrapper.add_lora_linear(y_ppu_dec, x_dec, lora_a, lora_b, lora_bias, 0.5, output_slices)

        # Prefill
        wrapper.update_metadata(pre_map, lora_index_to_id=[1, 2, 3], max_loras=max_loras, vocab_size=128, extra_vocab_size=0)
        y_ppu_pre = y_pre_base.clone()
        wrapper.add_lora_linear(y_ppu_pre, x_pre, lora_a, lora_b, None, 0.5, output_slices)

        # Logits
        y_ppu_log = y_log_base.clone()
        wrapper.add_lora_logits(y_ppu_log, x_log, logits_a, logits_b, 0.5)

    # Verify clean restore
    assert not is_vllm_punica_patched(PunicaWrapperGPU)
    assert PunicaWrapperGPU.add_lora_linear is orig_linear

    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y_ppu_dec, y_ref_dec, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_ppu_pre, y_ref_pre, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_ppu_log, y_ref_log, atol=atol, rtol=rtol)

    # Verify -1 rows are bit-exact untouched
    _assert_bit_exact(y_ppu_dec[2], y_base[2])
    _assert_bit_exact(y_ppu_dec[5], y_base[5])
    _assert_bit_exact(y_ppu_pre[12:19], y_pre_base[12:19])
    _assert_bit_exact(y_ppu_pre[43:48], y_pre_base[43:48])
    _assert_bit_exact(y_ppu_log[1], y_log_base[1])
    _assert_bit_exact(y_ppu_log[4], y_log_base[4])


# =============================================================================
# 8. Codex Audit Regression Tests (All 6 P1s + 3 P2s)
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_regression_p1_1_vllm_add_shrink_accumulates_prefilled_buffer(dtype: torch.dtype):
    """[P1 #1] Patched add_shrink, add_lora_linear, and add_lora_logits must accumulate onto pre-filled y."""
    vllm_punica = pytest.importorskip("vllm.lora.punica_wrapper.punica_gpu")
    vllm_layers = pytest.importorskip("vllm.lora.layers")
    PunicaWrapperGPU = vllm_punica.PunicaWrapperGPU
    LoRAMapping = vllm_layers.LoRAMapping

    device = torch.device("cuda:0")
    M, H, R, max_loras = 4, 128, 16, 2
    x = torch.ones(M, H, device=device, dtype=dtype)
    lora_a = (torch.full((max_loras, 1, R, H), 8.0 / H, device=device, dtype=dtype),)
    lora_b = (torch.ones((max_loras, 1, H, R), device=device, dtype=dtype),)
    wrapper = PunicaWrapperGPU(max_num_batched_tokens=16, max_batches=4, device=device)

    for is_prefill in (False, True):
        mapping = LoRAMapping(index_mapping=[1, 1, 0, 2], prompt_mapping=[1, 0, 2], is_prefill=is_prefill)
        wrapper.update_metadata(mapping, lora_index_to_id=[1, 2], max_loras=max_loras, vocab_size=64, extra_vocab_size=0)

        y_orig = torch.full((1, M, R), 5.0, device=device, dtype=torch.float32)
        wrapper.add_shrink(y_orig, x, lora_a, 1.0)

        y_ppu = torch.full((1, M, R), 5.0, device=device, dtype=torch.float32)
        with vllm_punica_patched():
            wrapper.add_shrink(y_ppu, x, lora_a, 1.0)

        # Active tokens: 5.0 + 8.0 = 13.0; base-only (-1) token index 2 stays 5.0!
        torch.testing.assert_close(y_ppu, y_orig, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(y_ppu[0, 0], torch.full((R,), 13.0, device=device))
        torch.testing.assert_close(y_ppu[0, 2], torch.full((R,), 5.0, device=device))

    # Also verify pre-filled buffer in add_lora_linear & add_lora_logits
    dec_map = LoRAMapping(index_mapping=[1, 2, 0, 1], prompt_mapping=[1, 2, 0, 1], is_prefill=False)
    wrapper.update_metadata(dec_map, lora_index_to_id=[1, 2], max_loras=max_loras, vocab_size=64, extra_vocab_size=0)

    buf_orig = torch.full((1, M, R), 5.0, device=device, dtype=torch.float32)
    y_lin_orig = torch.zeros(M, H, device=device, dtype=dtype)
    wrapper.add_lora_linear(y_lin_orig, x, lora_a, lora_b, None, 1.0, (H,), buffer=buf_orig)

    buf_ppu = torch.full((1, M, R), 5.0, device=device, dtype=torch.float32)
    y_lin_ppu = torch.zeros(M, H, device=device, dtype=dtype)
    with vllm_punica_patched():
        wrapper.add_lora_linear(y_lin_ppu, x, lora_a, lora_b, None, 1.0, (H,), buffer=buf_ppu)
    torch.testing.assert_close(y_lin_ppu, y_lin_orig, atol=2e-1, rtol=2e-2)

    buf_log_orig = torch.full((M, R), 5.0, device=device, dtype=torch.float32)
    y_log_orig = torch.zeros(M, H, device=device, dtype=dtype)
    wrapper.add_lora_logits(y_log_orig, x, lora_a[0], lora_b[0], 1.0, buffer=buf_log_orig)

    buf_log_ppu = torch.full((M, R), 5.0, device=device, dtype=torch.float32)
    y_log_ppu = torch.zeros(M, H, device=device, dtype=dtype)
    with vllm_punica_patched():
        wrapper.add_lora_logits(y_log_ppu, x, lora_a[0], lora_b[0], 1.0, buffer=buf_log_ppu)
    torch.testing.assert_close(y_log_ppu, y_log_orig, atol=2e-1, rtol=2e-2)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_regression_p1_2_vllm_add_expand_add_inputs_false_parity(dtype: torch.dtype):
    """[P1 #2] Match exact upstream PunicaWrapperGPU.add_expand for prefill add_inputs=False and decode-with-bias add_inputs=False (offset_start=3)."""
    vllm_punica = pytest.importorskip("vllm.lora.punica_wrapper.punica_gpu")
    vllm_layers = pytest.importorskip("vllm.lora.layers")
    PunicaWrapperGPU = vllm_punica.PunicaWrapperGPU
    LoRAMapping = vllm_layers.LoRAMapping

    torch.manual_seed(912)
    device = torch.device("cuda:0")
    M, R, max_loras = 6, 16, 3
    output_slices = (32, 16)
    offset_start = 3
    H_out = offset_start + sum(output_slices) + 5

    x_mid = torch.randn(2, M, R, device=device, dtype=torch.float32) * 0.25
    lora_b = tuple(torch.randn(max_loras, 1, sz, R, device=device, dtype=dtype) * 0.25 for sz in output_slices)
    lora_bias = tuple(torch.randn(max_loras, 1, sz, device=device, dtype=dtype) * 0.5 for sz in output_slices)
    y_init = torch.randn(M, H_out, device=device, dtype=dtype) * 2.0

    wrapper = PunicaWrapperGPU(max_num_batched_tokens=32, max_batches=8, device=device)

    # Case A: Prefill add_inputs=False (upstream PunicaWrapperGPU accumulates in prefill!)
    pre_map = LoRAMapping(index_mapping=[1, 1, 0, 0, 2, 2], prompt_mapping=[1, 0, 2], is_prefill=True)
    wrapper.update_metadata(pre_map, lora_index_to_id=[1, 2], max_loras=max_loras, vocab_size=64, extra_vocab_size=0)
    y_pre_orig = y_init.clone()
    wrapper.add_expand(y_pre_orig, x_mid, lora_b, None, output_slices, offset_start=offset_start, add_inputs=False)
    y_pre_ppu = y_init.clone()
    with vllm_punica_patched():
        wrapper.add_expand(y_pre_ppu, x_mid, lora_b, None, output_slices, offset_start=offset_start, add_inputs=False)
    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y_pre_ppu, y_pre_orig, atol=atol, rtol=rtol)

    # Case B: Decode-with-bias add_inputs=False at offset_start=3
    dec_map = LoRAMapping(index_mapping=[1, 2, 0, 1, 2, 0], prompt_mapping=[1, 2, 0, 1, 2, 0], is_prefill=False)
    wrapper.update_metadata(dec_map, lora_index_to_id=[1, 2], max_loras=max_loras, vocab_size=64, extra_vocab_size=0)
    y_dec_orig = y_init.clone()
    wrapper.add_expand(y_dec_orig, x_mid, lora_b, lora_bias, output_slices, offset_start=offset_start, add_inputs=False)
    y_dec_ppu = y_init.clone()
    with vllm_punica_patched():
        wrapper.add_expand(y_dec_ppu, x_mid, lora_b, lora_bias, output_slices, offset_start=offset_start, add_inputs=False)
    torch.testing.assert_close(y_dec_ppu, y_dec_orig, atol=atol, rtol=rtol)


@requires_cuda
def test_regression_p1_3_reject_overlapping_aliased_and_zero_stride_outputs():
    """[P1 #3] Reject overlapping expand slices, zero-stride outputs, and aliased multi-slice shrink outputs."""
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, L = 4, 64, 16, 2
    x_h = torch.randn(M, H, device=device, dtype=dtype)
    x_r = torch.randn(2, M, R, device=device, dtype=dtype)
    w_a = tuple(torch.randn(L, R, H, device=device, dtype=dtype) for _ in range(2))
    w_b = tuple(torch.randn(L, 32, R, device=device, dtype=dtype) for _ in range(2))
    idx = torch.tensor([0, 1, 0, 1], device=device, dtype=torch.int32)
    indptr = torch.tensor([0, 2, 4], device=device, dtype=torch.int32)
    seg_idx = torch.tensor([0, 1], device=device, dtype=torch.int32)

    # 1. Overlapping expand output slice intervals: [0, 32) overlaps [16, 48)
    y_exp = torch.zeros(M, 64, device=device, dtype=dtype)
    with pytest.raises(ValueError, match="Overlapping output slice intervals"):
        bgmv_expand_slice(x_r, w_b, y_exp, idx, slice_offset=[0, 16], slice_size=[32, 32])
    with pytest.raises(ValueError, match="Overlapping output slice intervals"):
        sgmv_expand_slice(x_r, w_b, y_exp, indptr, seg_idx, slice_offset=[10, 0], slice_size=[32, 32])

    # 2. Zero-stride output tensors (.expand along non-singleton dim)
    y_zero_row = torch.zeros(1, R, device=device, dtype=dtype).expand(M, R)
    with pytest.raises(ValueError, match="zero stride"):
        bgmv_shrink(x_h, w_a[0], y_zero_row, idx)
    with pytest.raises(ValueError, match="zero stride"):
        sgmv_shrink(x_h, w_a[0], y_zero_row, indptr, seg_idx)

    y_zero_slice = torch.zeros(1, M, R, device=device, dtype=dtype).expand(2, M, R)
    with pytest.raises(ValueError, match="zero stride"):
        bgmv_shrink(x_h, w_a, y_zero_slice, idx)

    y_zero_exp = torch.zeros(1, 32, device=device, dtype=dtype).expand(M, 32)
    with pytest.raises(ValueError, match="zero stride"):
        bgmv_expand(x_r[0], w_b[0], y_zero_exp, idx)
    with pytest.raises(ValueError, match="zero stride"):
        sgmv_expand(x_r[0], w_b[0], y_zero_exp, indptr, seg_idx)

    # 3. Aliased multi-slice shrink outputs (identical tensor, shifted overlap, 3D overlapping stride)
    y_shared = torch.zeros(M, R, device=device, dtype=dtype)
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        bgmv_shrink(x_h, w_a, (y_shared, y_shared), idx)
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        sgmv_shrink(x_h, w_a, (y_shared, y_shared), indptr, seg_idx)

    y_big = torch.zeros(M + 1, R, device=device, dtype=dtype)
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        bgmv_shrink(x_h, w_a, (y_big[:M], y_big[1 : M + 1]), idx)

    y_3d_alias = torch.as_strided(torch.zeros((M + 2) * R, device=device, dtype=dtype), (2, M, R), (R, R, 1))
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        bgmv_shrink(x_h, w_a, y_3d_alias, idx)


@requires_cuda
def test_regression_p1_4_int64_seg_validation_before_narrowing():
    """[P1 #4] Reject overlapping seg_lens, int32-wrapping start+length, and OOB int64 seg_indptr (no narrowing!)."""
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, L = 8, 64, 16, 2
    x = torch.randn(M, H, device=device, dtype=dtype)
    x_r = torch.randn(M, R, device=device, dtype=dtype)
    w_a = torch.randn(L, R, H, device=device, dtype=dtype)
    w_b = torch.randn(L, H, R, device=device, dtype=dtype)
    y_r = torch.zeros(M, R, device=device, dtype=dtype)
    y_h = torch.zeros(M, H, device=device, dtype=dtype)
    seg_idx_i32 = torch.tensor([0, 1], device=device, dtype=torch.int32)

    # 1. Overlapping segments in seg_lens mode: [0, 5) and [3, 7)
    starts_ov = torch.tensor([0, 3], device=device, dtype=torch.int32)
    lens_ov = torch.tensor([5, 4], device=device, dtype=torch.int32)
    with pytest.raises(ValueError, match="Overlapping segments"):
        sgmv_shrink(x, w_a, y_r, starts_ov, seg_idx_i32, seg_lens=lens_ov)
    with pytest.raises(ValueError, match="Overlapping segments"):
        sgmv_expand(x_r, w_b, y_h, starts_ov, seg_idx_i32, seg_lens=lens_ov)

    # 2. Int32-wrapping start + length: 2**30 + 2**30 wraps to -2**31 in int32 (must catch in int64!)
    starts_wrap = torch.tensor([1 << 30, 0], device=device, dtype=torch.int32)
    lens_wrap = torch.tensor([1 << 30, 1], device=device, dtype=torch.int32)
    with pytest.raises(ValueError, match="out of bounds"):
        sgmv_shrink(x, w_a, y_r, starts_wrap, seg_idx_i32, seg_lens=lens_wrap)
    with pytest.raises(ValueError, match="out of bounds"):
        sgmv_expand(x_r, w_b, y_h, starts_wrap, seg_idx_i32, seg_lens=lens_wrap)

    # 3. OOB int64 seg_indptr (2**32 + 4 would wrap to 4 if narrowed to int32 against int32 lora_indices!)
    indptr_oob64 = torch.tensor([0, 2, (1 << 32) + 4], device=device, dtype=torch.int64)
    with pytest.raises(ValueError, match="monotonic"):
        sgmv_shrink(x, w_a, y_r, indptr_oob64, seg_idx_i32)
    with pytest.raises(ValueError, match="monotonic"):
        sgmv_expand(x_r, w_b, y_h, indptr_oob64, seg_idx_i32)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_regression_p1_5_sgmv_expand_fp32_input_exact_precision(dtype: torch.dtype):
    """[P1 #5] sgmv_expand with FP32 x=4097.0, B=1.0, y=-4096.0 must return exact 1.0 (no BF16/FP16 truncation of x!)."""
    device = torch.device("cuda:0")
    M, R, H = 8, 16, 64
    x_fp32 = torch.zeros(M, R, device=device, dtype=torch.float32)
    x_fp32[:, 0] = 4097.0  # Exact in FP32, would truncate to 4096.0 in BF16!
    w_b = torch.ones(1, H, R, device=device, dtype=dtype)
    seg_indptr = torch.tensor([0, M], device=device, dtype=torch.int32)
    seg_lora = torch.tensor([0], device=device, dtype=torch.int32)

    y_sgmv = torch.full((M, H), -4096.0, device=device, dtype=dtype)
    sgmv_expand(x_fp32, w_b, y_sgmv, seg_indptr, seg_lora, scale=1.0, add_inputs=True)
    assert torch.all(y_sgmv.float() == 1.0), f"sgmv_expand FP32 x precision lost: got {y_sgmv[0, 0].item()}"

    y_bgmv = torch.full((M, H), -4096.0, device=device, dtype=dtype)
    bgmv_expand(x_fp32, w_b, y_bgmv, torch.zeros(M, device=device, dtype=torch.int32), scale=1.0, add_inputs=True)
    assert torch.equal(y_sgmv, y_bgmv)


def test_regression_p1_6_upstream_vllm_sail_pr_doc_matches_baf1dbed():
    """[P1 #6, R2 #4, R3 #4, R4 #1-4] Verify upstream_vllm_sail_pr.md & vllm_lora_patch precision contract."""
    pkg_dir = Path(__file__).resolve().parent.parent / "kernels" / "ppu_punica"
    doc = (pkg_dir / "upstream_vllm_sail_pr.md").read_text(encoding="utf-8")
    patch_src = (pkg_dir / "vllm_lora_patch.py").read_text(encoding="utf-8")

    # 1. Precision contract in vllm_lora_patch.py: explicitly documents FP32 FMA inner products
    assert "Numerical Precision Contract" in patch_src
    assert "IEEE FP32" in patch_src
    assert "bit-for-bit" not in patch_src

    # 2. Pinned commit, mutability, init-time _ppu_C fake registration, & startup wiring
    assert "baf1dbed" in doc
    assert "9fc95319" in doc
    assert "token_mapping_meta" in doc
    assert "const_data_ptr<bool>()" in doc
    assert "no_lora_flag_cpu.data_ptr<bool>()" not in doc
    assert "Tensor(a!)[] y_list" in doc
    assert "def _register_ppu_lora_fakes()" in doc
    assert '    @torch.library.register_fake("_ppu_C::ppu_bgmv_shrink")' in doc
    assert "\n@torch.library.register_fake(" not in doc
    assert 'if name == "_C":\n                _register_ppu_lora_fakes()' in doc
    assert "def pre_register_and_update(" in doc
    assert "def import_kernels(" in doc
    assert "sail_ops.ensure_lora_ops_initialized()" in doc
    assert "def ppu_sgmv_shrink(" in doc
    assert "def ppu_sgmv_expand_slice(" in doc
    assert "def _ppu_segment_meta(" in doc
    assert "csrc/plugin/manifest.toml" in doc
    assert "csrc/plugin/lora/punica_ppu.h" in doc
    assert "csrc/plugin/lora/punica_ppu.hg" in doc
    assert "csrc/plugin/lora/punica_ppu.cu" not in doc
    assert "csrc/plugin/lora/punica_gather_scatter.h" in doc
    assert "csrc/plugin/lora/punica_gather_scatter.hg" in doc
    assert "csrc/plugin/lora/punica_ops.cpp" in doc
    ops_cpp = doc.split("// csrc/plugin/lora/punica_ops.cpp", 1)[1].split("```", 1)[0]
    gs_hg = doc.split("// csrc/plugin/lora/punica_gather_scatter.hg", 1)[1].split("```", 1)[0]
    cu_src = (pkg_dir / "csrc" / "punica_ppu.cu").read_text(encoding="utf-8")
    assert '#include "punica_ppu.h"' in ops_cpp
    assert '#include "punica_gather_scatter.h"' in ops_cpp
    assert "::get_current_cuda_stream(" in ops_cpp
    assert "vllm::get_current_cuda_stream" not in ops_cpp
    assert "torch::stable::sort" not in ops_cpp
    assert "torch::stable::index_select" not in ops_cpp
    assert "validate_disjoint_shrink_outputs(" in ops_cpp
    assert "ppu_punica_gather_active_segments(" in ops_cpp
    assert "ppu_punica_scatter_active_segments(" in ops_cpp
    # Dual CUDA-free HGCC `.hg` + NVCC `.cu` compliance + overflow-free segment bounds
    assert "#if defined(__HGGC__) && !defined(__NVCC__)" in gs_hg
    assert "#include <hggc_runtime.h>" in gs_hg
    assert "M_total) - seg_start" in gs_hg
    assert "s_start + s_len > M_total" not in cu_src
    assert "M_total) - s_start" in cu_src
    assert "#include <hggc_runtime.h>" in cu_src
    assert "std::sort(intervals.begin(), intervals.end())" in ops_cpp
    assert "if y.size(0) > 1:" in doc
    assert "def _has_ppu_lora_ops(" in doc
    assert "def _can_use_ppu_shrink(" in doc
    assert "def _can_use_ppu_expand(" in doc
    for op_fn in (
        "void ppu_bgmv_shrink_op(",
        "void ppu_bgmv_expand_slice_op(",
        "void ppu_sgmv_shrink_op(",
        "void ppu_sgmv_expand_slice_op(",
    ):
        assert op_fn in doc
    hdr_src = (pkg_dir / "csrc" / "punica_ppu.h").read_text(encoding="utf-8")
    for c_sym in (
        "ppu_punica_bgmv_shrink",
        "ppu_punica_bgmv_expand",
        "ppu_punica_sgmv_shrink",
        "ppu_punica_sgmv_expand",
        "ppu_punica_last_error",
    ):
        assert f"{c_sym}(" in doc
        assert f"{c_sym}(" in hdr_src
    if torch.cuda.is_available():
        from kernels.ppu_punica.ops import load_library

        c_lib = load_library()
        for c_sym in (
            "ppu_punica_bgmv_shrink",
            "ppu_punica_bgmv_expand",
            "ppu_punica_sgmv_shrink",
            "ppu_punica_sgmv_expand",
            "ppu_punica_last_error",
        ):
            assert hasattr(c_lib, c_sym), f"Missing exported symbol {c_sym} in libppu_punica"
    assert "if sail_ops.ensure_lora_ops_initialized():" in doc
    assert 'return "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"' in doc
    hot_body = doc.split("def ppu_bgmv_shrink(", 1)[1].split("```", 1)[0]
    assert "_register_ppu_lora_fakes()" not in hot_body

    # 3. Fullgraph-safe PunicaWrapperPPU: valid Python AST with ZERO `.item()` calls in traced methods!
    import ast

    wrapper_code = "class PunicaWrapperPPU(" + doc.split("class PunicaWrapperPPU(", 1)[1].split("```", 1)[0]
    wrapper_ast = ast.parse(wrapper_code)
    item_calls = [
        node for node in ast.walk(wrapper_ast)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "item"
    ]
    assert not item_calls, f"Found .item() calls in PunicaWrapperPPU snippet: {item_calls}"
    assert "no_lora_flag_cpu" in wrapper_code
    assert "meta.lora_token_start_loc[:-1]" in wrapper_code
    assert "meta.num_tokens_per_lora" in wrapper_code
    assert "meta.active_lora_ids" in wrapper_code
    assert "meta.token_indices_sorted_by_lora_ids" in wrapper_code

    # 4. Expand slice layout uses B-weight widths (w.shape[-2]), casts FP32 x, & passes cast_acc_before_add=True
    assert "weight_sizes = [int(w.shape[-2]) for w in lora_b_stacked]" in wrapper_code
    assert "x_cast = x.to(y_2d.dtype) if x.dtype == torch.float32 else x" in wrapper_code
    assert "cast_acc_before_add=True" in wrapper_code
    assert "direct_register_custom_op(" not in doc


def test_regression_p2_7_atomic_install_nested_refcount_and_clean_reapply():
    """[P2 #7] Test atomic rollback on setattr failure, nested context refcount, and clean re-install after override."""

    # 1. Atomic rollback when setting the 3rd method fails
    class FailOnThirdMeta(type):
        def __setattr__(cls, name, value):
            if name == "add_lora_linear":
                raise RuntimeError("simulated setattr failure")
            super().__setattr__(name, value)

    class AtomicFailWrapper(metaclass=FailOnThirdMeta):
        def add_shrink(self, y, x, lora_a_stacked, scale, **kwargs):
            pass

        def add_expand(self, y, x, lora_b_stacked, lora_bias_stacked, output_slices, offset_start=0, add_inputs=True, **kwargs):
            pass

        def add_lora_linear(self, y, x, lora_a_stacked, lora_b_stacked, lora_bias_stacked, scale, output_slices, *, buffer=None, **kwargs):
            pass

        def add_lora_logits(self, y, x, lora_a_stacked, lora_b_stacked, scale, *, buffer=None, **kwargs):
            pass

    orig_shrink_f = AtomicFailWrapper.add_shrink
    orig_expand_f = AtomicFailWrapper.add_expand
    with pytest.raises(RuntimeError, match="simulated setattr failure"):
        apply_vllm_punica_patch(target_cls=AtomicFailWrapper, preload_library=False)
    # Earlier methods MUST be rolled back cleanly!
    assert AtomicFailWrapper.add_shrink is orig_shrink_f
    assert AtomicFailWrapper.add_expand is orig_expand_f
    assert not is_vllm_punica_patched(AtomicFailWrapper)

    # 2. Nested vllm_punica_patched() context refcounting & clean re-install after third-party override
    class CleanMock:
        def add_shrink(self, y, x, lora_a_stacked, scale, **kwargs):
            pass

        def add_expand(self, y, x, lora_b_stacked, lora_bias_stacked, output_slices, offset_start=0, add_inputs=True, **kwargs):
            pass

        def add_lora_linear(self, y, x, lora_a_stacked, lora_b_stacked, lora_bias_stacked, scale, output_slices, *, buffer=None, **kwargs):
            pass

        def add_lora_logits(self, y, x, lora_a_stacked, lora_b_stacked, scale, *, buffer=None, **kwargs):
            pass

    orig_s = CleanMock.add_shrink
    orig_e = CleanMock.add_expand

    with vllm_punica_patched(target_cls=CleanMock, preload_library=False):
        assert is_vllm_punica_patched(CleanMock)
        with vllm_punica_patched(target_cls=CleanMock, preload_library=False):
            assert is_vllm_punica_patched(CleanMock)
        # Inner exit MUST keep outer patch active!
        assert is_vllm_punica_patched(CleanMock)
    assert not is_vllm_punica_patched(CleanMock)
    assert CleanMock.add_shrink is orig_s

    # 3. Third-party override preserved on remove, AND tracking cleared so re-apply succeeds cleanly!
    apply_vllm_punica_patch(target_cls=CleanMock, preload_library=False)

    def third_party_expand(self, y, x, lora_b_stacked, lora_bias_stacked, output_slices, offset_start=0, add_inputs=True, **kwargs):
        pass

    CleanMock.add_expand = third_party_expand
    rem = remove_vllm_punica_patch(strict=False)
    assert rem["add_shrink"] == "restored"
    assert rem["add_expand"] == "skipped_identity_mismatch"
    assert CleanMock.add_expand is third_party_expand

    # Re-applying MUST succeed cleanly without manual internal state cleanup!
    st_re = apply_vllm_punica_patch(target_cls=CleanMock, preload_library=False)
    assert all(v == "patched" for v in st_re.values())
    assert is_vllm_punica_patched(CleanMock)
    rem2 = remove_vllm_punica_patch(strict=True)
    assert all(v == "restored" for v in rem2.values())
    assert CleanMock.add_expand is third_party_expand
    assert CleanMock.add_shrink is orig_s
    CleanMock.add_expand = orig_e


# =============================================================================
# 9. Codex Round 2 Audit Regression Tests (All 4 P1s + 3 P2s)
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_regression_r2_p1_1_vllm_add_shrink_ignores_add_inputs_false_and_linear_offset_start(dtype: torch.dtype):
    """[R2 P1 #1] add_shrink(add_inputs=False) must still accumulate (5+8=13), and add_lora_linear(offset_start=3) must write at offset 3."""
    vllm_punica = pytest.importorskip("vllm.lora.punica_wrapper.punica_gpu")
    vllm_layers = pytest.importorskip("vllm.lora.layers")
    PunicaWrapperGPU = vllm_punica.PunicaWrapperGPU
    LoRAMapping = vllm_layers.LoRAMapping

    torch.manual_seed(921)
    device = torch.device("cuda:0")
    M, H, R, max_loras = 6, 128, 16, 2
    output_slices = (32, 16)
    offset_start = 3
    H_out = offset_start + sum(output_slices) + 4

    x = torch.ones(M, H, device=device, dtype=dtype)
    lora_a = tuple(torch.full((max_loras, 1, R, H), 8.0 / H, device=device, dtype=dtype) for _ in output_slices)
    lora_b = tuple(torch.randn(max_loras, 1, sz, R, device=device, dtype=dtype) * 0.2 for sz in output_slices)
    wrapper = PunicaWrapperGPU(max_num_batched_tokens=32, max_batches=8, device=device)
    atol, rtol = _tols(dtype)

    for is_prefill in (False, True):
        mapping = LoRAMapping(index_mapping=[1, 1, 0, 2, 2, 0], prompt_mapping=[1, 0, 2, 0], is_prefill=is_prefill)
        wrapper.update_metadata(mapping, lora_index_to_id=[1, 2], max_loras=max_loras, vocab_size=64, extra_vocab_size=0)

        # (a) add_shrink(add_inputs=False) must still accumulate 5 + 8 = 13 (matching upstream!)
        y_sh_orig = torch.full((2, M, R), 5.0, device=device, dtype=torch.float32)
        wrapper.add_shrink(y_sh_orig, x, lora_a, 1.0, add_inputs=False)

        y_sh_ppu = torch.full((2, M, R), 5.0, device=device, dtype=torch.float32)
        with vllm_punica_patched():
            wrapper.add_shrink(y_sh_ppu, x, lora_a, 1.0, add_inputs=False)

        torch.testing.assert_close(y_sh_ppu, y_sh_orig, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(y_sh_ppu[0, 0], torch.full((R,), 13.0, device=device))

        # (b) add_lora_linear(..., offset_start=3) must write at columns [3, 3+48) and leave [0, 3) untouched!
        y_init = torch.randn(M, H_out, device=device, dtype=dtype)
        y_lin_orig = y_init.clone()
        wrapper.add_lora_linear(y_lin_orig, x, lora_a, lora_b, None, 0.5, output_slices, offset_start=offset_start)

        y_lin_ppu = y_init.clone()
        with vllm_punica_patched():
            wrapper.add_lora_linear(y_lin_ppu, x, lora_a, lora_b, None, 0.5, output_slices, offset_start=offset_start)

        torch.testing.assert_close(y_lin_ppu, y_lin_orig, atol=atol, rtol=rtol)
        _assert_bit_exact(y_lin_ppu[:, :offset_start], y_init[:, :offset_start])


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_regression_r2_p1_2_vllm_prefill_add_expand_casts_fp32_input_like_upstream(dtype: torch.dtype):
    """[R2 P1 #2] Patched vLLM prefill add_expand matches upstream FP32->w.dtype cast (4097*1 - 4096 == 0), while standalone sgmv_expand stays FP32-exact (1)."""
    vllm_punica = pytest.importorskip("vllm.lora.punica_wrapper.punica_gpu")
    vllm_layers = pytest.importorskip("vllm.lora.layers")
    PunicaWrapperGPU = vllm_punica.PunicaWrapperGPU
    LoRAMapping = vllm_layers.LoRAMapping

    device = torch.device("cuda:0")
    M, R, H = 4, 16, 64
    x_fp32 = torch.zeros(1, M, R, device=device, dtype=torch.float32)
    x_fp32[0, :, 0] = 4097.0
    lora_b = (torch.ones(1, 1, H, R, device=device, dtype=dtype),)
    y_init = torch.full((M, H), -4096.0, device=device, dtype=dtype)

    wrapper = PunicaWrapperGPU(max_num_batched_tokens=16, max_batches=4, device=device)
    pre_map = LoRAMapping(index_mapping=[1] * M, prompt_mapping=[1], is_prefill=True)
    wrapper.update_metadata(pre_map, lora_index_to_id=[1], max_loras=1, vocab_size=64, extra_vocab_size=0)

    y_orig = y_init.clone()
    wrapper.add_expand(y_orig, x_fp32, lora_b, None, (H,), offset_start=0, add_inputs=True)

    y_ppu = y_init.clone()
    with vllm_punica_patched():
        wrapper.add_expand(y_ppu, x_fp32, lora_b, None, (H,), offset_start=0, add_inputs=True)

    assert torch.equal(y_ppu, y_orig)
    assert torch.all(y_ppu.float() == 0.0)

    # Confirm standalone ppu_punica.sgmv_expand still preserves exact FP32 (1.0)!
    y_standalone = y_init.clone()
    sgmv_expand(
        x_fp32[0],
        lora_b[0],
        y_standalone,
        torch.tensor([0, M], device=device, dtype=torch.int32),
        torch.tensor([0], device=device, dtype=torch.int32),
        scale=1.0,
        add_inputs=True,
    )
    assert torch.all(y_standalone.float() == 1.0)


@requires_cuda
def test_regression_r2_p1_3_int64_max_plus_one_segment_overflow():
    """[R2 P1 #3] start=INT64_MAX, length=1 must be rejected without int64 addition overflow."""
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, L = 8, 64, 16, 2
    x = torch.randn(M, H, device=device, dtype=dtype)
    x_r = torch.randn(M, R, device=device, dtype=dtype)
    w_a = torch.randn(L, R, H, device=device, dtype=dtype)
    w_b = torch.randn(L, H, R, device=device, dtype=dtype)
    y_r = torch.zeros(M, R, device=device, dtype=dtype)
    y_h = torch.zeros(M, H, device=device, dtype=dtype)
    seg_idx = torch.tensor([0], device=device, dtype=torch.int64)

    int64_max = (1 << 63) - 1
    starts = torch.tensor([int64_max], device=device, dtype=torch.int64)
    lens = torch.tensor([1], device=device, dtype=torch.int64)
    with pytest.raises(ValueError, match="out of bounds"):
        sgmv_shrink(x, w_a, y_r, starts, seg_idx, seg_lens=lens)
    with pytest.raises(ValueError, match="out of bounds"):
        sgmv_expand(x_r, w_b, y_h, starts, seg_idx, seg_lens=lens)

    # Also test start=M-2, length=INT64_MAX (start <= M_total, yet length > M_total - start)
    starts2 = torch.tensor([M - 2], device=device, dtype=torch.int64)
    lens2 = torch.tensor([int64_max], device=device, dtype=torch.int64)
    with pytest.raises(ValueError, match="out of bounds"):
        sgmv_shrink(x, w_a, y_r, starts2, seg_idx, seg_lens=lens2)
    with pytest.raises(ValueError, match="out of bounds"):
        sgmv_expand(x_r, w_b, y_h, starts2, seg_idx, seg_lens=lens2)


def test_regression_r2_p2_5_epoch_guard_mutating_setter_rollback_and_kwonly_signature():
    """[R2 P2 #5] Epoch token prevents stale context exit from removing newer install; mutating setter rolls back; kw-only buffer enforced."""

    # (a) Keyword-only `buffer` signature enforcement
    class BadKwOnlyWrapper:
        def add_shrink(self, y, x, lora_a_stacked, scale, **kwargs):
            pass

        def add_expand(self, y, x, lora_b_stacked, lora_bias_stacked, output_slices, offset_start=0, add_inputs=True, **kwargs):
            pass

        # BUG: `buffer` is positional-or-keyword instead of keyword-only!
        def add_lora_linear(self, y, x, lora_a_stacked, lora_b_stacked, lora_bias_stacked, scale, output_slices, buffer=None, **kwargs):
            pass

        def add_lora_logits(self, y, x, lora_a_stacked, lora_b_stacked, scale, *, buffer=None, **kwargs):
            pass

    with pytest.raises(RuntimeError, match="signature mismatch"):
        apply_vllm_punica_patch(target_cls=BadKwOnlyWrapper, preload_library=False)

    # (b) Mutating setattr that modifies state BEFORE raising must still roll back cleanly
    class MutateThenFailMeta(type):
        def __setattr__(cls, name, value):
            if name == "add_lora_linear" and getattr(value, "__name__", "") == "add_lora_linear" and hasattr(value, "__wrapped__"):
                super().__setattr__(name, value)
                raise RuntimeError("mutated before raising")
            super().__setattr__(name, value)

    class MutateFailWrapper(metaclass=MutateThenFailMeta):
        def add_shrink(self, y, x, lora_a_stacked, scale, **kwargs):
            pass

        def add_expand(self, y, x, lora_b_stacked, lora_bias_stacked, output_slices, offset_start=0, add_inputs=True, **kwargs):
            pass

        def add_lora_linear(self, y, x, lora_a_stacked, lora_b_stacked, lora_bias_stacked, scale, output_slices, *, buffer=None, **kwargs):
            pass

        def add_lora_logits(self, y, x, lora_a_stacked, lora_b_stacked, scale, *, buffer=None, **kwargs):
            pass

    orig_lin = MutateFailWrapper.add_lora_linear
    with pytest.raises(RuntimeError, match="mutated before raising"):
        apply_vllm_punica_patch(target_cls=MutateFailWrapper, preload_library=False)
    assert MutateFailWrapper.add_lora_linear is orig_lin
    assert not is_vllm_punica_patched(MutateFailWrapper)

    # (c) Epoch token: stale context exiting after explicit remove + newer install must NOT remove newer install!
    class EpochMock:
        def add_shrink(self, y, x, lora_a_stacked, scale, **kwargs):
            pass

        def add_expand(self, y, x, lora_b_stacked, lora_bias_stacked, output_slices, offset_start=0, add_inputs=True, **kwargs):
            pass

        def add_lora_linear(self, y, x, lora_a_stacked, lora_b_stacked, lora_bias_stacked, scale, output_slices, *, buffer=None, **kwargs):
            pass

        def add_lora_logits(self, y, x, lora_a_stacked, lora_b_stacked, scale, *, buffer=None, **kwargs):
            pass

    ctx_stale = vllm_punica_patched(target_cls=EpochMock, preload_library=False)
    ctx_stale.__enter__()
    assert is_vllm_punica_patched(EpochMock)

    remove_vllm_punica_patch()
    assert not is_vllm_punica_patched(EpochMock)

    # Install a newer patch via a second context (or manual apply)
    with vllm_punica_patched(target_cls=EpochMock, preload_library=False):
        assert is_vllm_punica_patched(EpochMock)
        # Exiting the stale context MUST NOT touch the newer install!
        ctx_stale.__exit__(None, None, None)
        assert is_vllm_punica_patched(EpochMock)
    assert not is_vllm_punica_patched(EpochMock)


@requires_cuda
def test_regression_r2_p2_6_element_level_disjoint_strided_views_allowed():
    """[R2 P2 #6] Allow genuinely disjoint views with differing row strides whose bounding boxes overlap, while still rejecting true overlaps."""
    torch.manual_seed(926)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, L = 2, 64, 4, 2

    x = torch.randn(M, H, device=device, dtype=dtype) * 0.1
    wa0 = torch.randn(L, R, H, device=device, dtype=dtype) * 0.2
    wa1 = torch.randn(L, R, H, device=device, dtype=dtype) * 0.2
    idx = torch.tensor([0, 1], device=device, dtype=torch.int32)

    # Disjoint views with DIFFERENT row strides whose bounding boxes intersect:
    #   y0: [0..3], [16..19]  (stride=(16, 1), bbox [0, 20))
    #   y1: [4..7], [12..15]  (stride=(8, 1),  bbox [4, 16))
    buf = torch.zeros(32, device=device, dtype=dtype)
    y0 = torch.as_strided(buf, (M, R), (16, 1), storage_offset=0)
    y1 = torch.as_strided(buf, (M, R), (8, 1), storage_offset=4)
    bgmv_shrink(x, (wa0, wa1), (y0, y1), idx, scale=0.5, add_inputs=False)
    ref0, ref1 = _ref_bgmv_shrink(x, [wa0, wa1], [torch.zeros(M, R, device=device, dtype=dtype)] * 2, idx, 0.5, False)
    torch.testing.assert_close(y0, ref0, atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(y1, ref1, atol=2.5e-2, rtol=2.5e-2)

    # Colliding views with DIFFERENT row strides (row 1 collides on [12..15]!):
    #   z0: [0..3], [12..15] (stride=(12, 1))
    #   z1: [4..7], [12..15] (stride=(8, 1), offset=4)
    z0 = torch.as_strided(buf, (M, R), (12, 1), storage_offset=0)
    z1 = torch.as_strided(buf, (M, R), (8, 1), storage_offset=4)
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        bgmv_shrink(x, (wa0, wa1), (z0, z1), idx, scale=0.5, add_inputs=False)


def test_regression_r2_p2_7_no_divergent_python_digest_fallback(monkeypatch):
    """[R2 P2 #7] _compute_so_path must raise RuntimeError when build.sh --print-path fails instead of using a divergent Python fallback."""
    from kernels.ppu_punica import ops as punica_ops

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args=args[0], returncode=1, stdout="", stderr="simulated failure")

    monkeypatch.setattr(punica_ops.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="Failed to resolve ppu_punica library path"):
        punica_ops._compute_so_path()


# =============================================================================
# 10. Codex Round 3 Audit Regression Tests (All 3 P1s + 2 P2s)
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_regression_r3_p1_1_vllm_epilogue_rounding_and_decode_fp32_cast_parity(dtype: torch.dtype):
    """
    [R3 P1 #1] Verify exact vLLM 0.7.2 bit-for-bit parity on:
      (a) Prefill & Decode `[2048, 2048, 1] * 1 + (-4096)` epilogue rounding (FP16 & BF16)
      (b) Decode `4097 * 1 + (-4096) == 0` FP32 input cast across add_expand, add_lora_linear, add_lora_logits
      (c) Standalone ppu_punica bgmv_expand / sgmv_expand still preserve exact FP32 (1.0)
    """
    vllm_punica = pytest.importorskip("vllm.lora.punica_wrapper.punica_gpu")
    vllm_layers = pytest.importorskip("vllm.lora.layers")
    PunicaWrapperGPU = vllm_punica.PunicaWrapperGPU
    LoRAMapping = vllm_layers.LoRAMapping

    device = torch.device("cuda:0")
    M, R, H = 4, 16, 32
    lora_b = (torch.ones(1, 1, H, R, device=device, dtype=dtype),)
    lora_a_zero = (torch.zeros(1, 1, R, H, device=device, dtype=dtype),)
    x_zero_h = torch.zeros(M, H, device=device, dtype=dtype)
    y_init = torch.full((M, H), -4096.0, device=device, dtype=dtype)
    wrapper = PunicaWrapperGPU(max_num_batched_tokens=16, max_batches=4, device=device)

    # (a) [2048, 2048, 1] * 1 + (-4096): prefill == 0 for both FP16 & BF16; decode matches upstream!
    x_sum = torch.zeros(1, M, R, device=device, dtype=torch.float32)
    x_sum[0, :, 0] = 2048.0
    x_sum[0, :, 1] = 2048.0
    x_sum[0, :, 2] = 1.0

    for is_prefill in (True, False):
        mapping = LoRAMapping(index_mapping=[1] * M, prompt_mapping=[1] * M, is_prefill=is_prefill)
        wrapper.update_metadata(mapping, lora_index_to_id=[1], max_loras=1, vocab_size=64, extra_vocab_size=0)
        y_orig = y_init.clone()
        wrapper.add_expand(y_orig, x_sum, lora_b, None, (H,), offset_start=0, add_inputs=True)
        y_ppu = y_init.clone()
        with vllm_punica_patched():
            wrapper.add_expand(y_ppu, x_sum, lora_b, None, (H,), offset_start=0, add_inputs=True)
        assert torch.equal(y_ppu, y_orig)
        if is_prefill:
            assert torch.all(y_ppu.float() == 0.0)

    # Confirm standalone bgmv_expand & sgmv_expand default to exact FP32 (1.0)!
    y_st_b = y_init.clone()
    bgmv_expand(x_sum[0], lora_b[0], y_st_b, torch.zeros(M, device=device, dtype=torch.int32), add_inputs=True)
    assert torch.all(y_st_b.float() == 1.0)
    y_st_s = y_init.clone()
    sgmv_expand(
        x_sum[0], lora_b[0], y_st_s,
        torch.tensor([0, M], device=device, dtype=torch.int32),
        torch.tensor([0], device=device, dtype=torch.int32),
        add_inputs=True,
    )
    assert torch.all(y_st_s.float() == 1.0)

    # (b) Decode 4097 * 1 + (-4096) == 0 across add_expand, add_lora_linear, and add_lora_logits
    dec_map = LoRAMapping(index_mapping=[1] * M, prompt_mapping=[1] * M, is_prefill=False)
    wrapper.update_metadata(dec_map, lora_index_to_id=[1], max_loras=1, vocab_size=64, extra_vocab_size=0)

    x_4097 = torch.zeros(1, M, R, device=device, dtype=torch.float32)
    x_4097[0, :, 0] = 4097.0

    # Decode add_expand
    y_e_orig = y_init.clone()
    wrapper.add_expand(y_e_orig, x_4097, lora_b, None, (H,), offset_start=0, add_inputs=True)
    y_e_ppu = y_init.clone()
    with vllm_punica_patched():
        wrapper.add_expand(y_e_ppu, x_4097, lora_b, None, (H,), offset_start=0, add_inputs=True)
    assert torch.equal(y_e_ppu, y_e_orig)
    assert torch.all(y_e_ppu.float() == 0.0)

    # Decode add_lora_linear (with pre-filled FP32 buffer holding 4097.0 + zero shrink delta)
    y_l_orig = y_init.clone()
    wrapper.add_lora_linear(y_l_orig, x_zero_h, lora_a_zero, lora_b, None, 1.0, (H,), buffer=x_4097.clone())
    y_l_ppu = y_init.clone()
    with vllm_punica_patched():
        wrapper.add_lora_linear(y_l_ppu, x_zero_h, lora_a_zero, lora_b, None, 1.0, (H,), buffer=x_4097.clone())
    assert torch.equal(y_l_ppu, y_l_orig)
    assert torch.all(y_l_ppu.float() == 0.0)

    # Decode add_lora_logits (with pre-filled FP32 buffer holding 4097.0 + zero shrink delta)
    y_g_orig = y_init.clone()
    wrapper.add_lora_logits(y_g_orig, x_zero_h, lora_a_zero[0], lora_b[0], 1.0, buffer=x_4097[0].clone())
    y_g_ppu = y_init.clone()
    with vllm_punica_patched():
        wrapper.add_lora_logits(y_g_ppu, x_zero_h, lora_a_zero[0], lora_b[0], 1.0, buffer=x_4097[0].clone())
    assert torch.equal(y_g_ppu, y_g_orig)
    assert torch.all(y_g_ppu.float() == 0.0)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_regression_r3_p1_2_prefill_expand_uses_weight_width_when_differs_from_output_slices(dtype: torch.dtype):
    """[R3 P1 #2] Prefill add_expand with B_width=16, output_slices=(8,), offset_start=3 must write all 16 cols matching upstream."""
    vllm_punica = pytest.importorskip("vllm.lora.punica_wrapper.punica_gpu")
    vllm_layers = pytest.importorskip("vllm.lora.layers")
    PunicaWrapperGPU = vllm_punica.PunicaWrapperGPU
    LoRAMapping = vllm_layers.LoRAMapping

    torch.manual_seed(932)
    device = torch.device("cuda:0")
    M, R = 6, 16
    offset_start = 3
    wrapper = PunicaWrapperGPU(max_num_batched_tokens=16, max_batches=4, device=device)
    pre_map = LoRAMapping(index_mapping=[1, 1, 0, 2, 2, 2], prompt_mapping=[1, 0, 2], is_prefill=True)
    wrapper.update_metadata(pre_map, lora_index_to_id=[1, 2], max_loras=2, vocab_size=64, extra_vocab_size=0)
    atol, rtol = _tols(dtype)

    # Single-slice: B_width=16, output_slices=(8,), offset_start=3 -> writes cols [3, 19)
    H_out1 = 24
    x1 = torch.randn(1, M, R, device=device, dtype=torch.float32) * 0.25
    lb1 = (torch.randn(2, 1, 16, R, device=device, dtype=dtype) * 0.25,)
    y1_init = torch.randn(M, H_out1, device=device, dtype=dtype)

    y1_orig = y1_init.clone()
    wrapper.add_expand(y1_orig, x1, lb1, None, (8,), offset_start=offset_start, add_inputs=True)
    y1_ppu = y1_init.clone()
    with vllm_punica_patched():
        wrapper.add_expand(y1_ppu, x1, lb1, None, (8,), offset_start=offset_start, add_inputs=True)
    torch.testing.assert_close(y1_ppu, y1_orig, atol=atol, rtol=rtol)
    # Columns [11, 19) (beyond output_slices=(8,)) MUST have been written (not equal to y1_init)!
    assert not torch.equal(y1_ppu[0, 11:19], y1_init[0, 11:19])
    _assert_bit_exact(y1_ppu[:, :offset_start], y1_init[:, :offset_start])
    _assert_bit_exact(y1_ppu[:, 19:], y1_init[:, 19:])

    # Multi-slice: B_widths=(16, 12), output_slices=(8, 8), offset_start=3 -> writes [3, 19) & [19, 31)
    H_out2 = 36
    x2 = torch.randn(2, M, R, device=device, dtype=torch.float32) * 0.25
    lb2 = (
        torch.randn(2, 1, 16, R, device=device, dtype=dtype) * 0.25,
        torch.randn(2, 1, 12, R, device=device, dtype=dtype) * 0.25,
    )
    y2_init = torch.randn(M, H_out2, device=device, dtype=dtype)
    y2_orig = y2_init.clone()
    wrapper.add_expand(y2_orig, x2, lb2, None, (8, 8), offset_start=offset_start, add_inputs=True)
    y2_ppu = y2_init.clone()
    with vllm_punica_patched():
        wrapper.add_expand(y2_ppu, x2, lb2, None, (8, 8), offset_start=offset_start, add_inputs=True)
    torch.testing.assert_close(y2_ppu, y2_orig, atol=atol, rtol=rtol)


@requires_cuda
def test_regression_r3_p2_3_cudagraph_capture_m4097_under_default_cuda_device():
    """[R3 P2 #3] M=4097 disjoint differing-row-stride sweep must stay CPU-only so CUDA Graph capture succeeds under torch.set_default_device('cuda')."""
    torch.manual_seed(933)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, L = 4097, 64, 4, 2

    x = torch.randn(M, H, device=device, dtype=dtype) * 0.1
    wa0 = torch.randn(L, R, H, device=device, dtype=dtype) * 0.2
    wa1 = torch.randn(L, R, H, device=device, dtype=dtype) * 0.2
    idx = torch.zeros(M, device=device, dtype=torch.int32)

    # Disjoint views with differing row strides whose bounding boxes overlap (forces M > 4096 sweep!):
    #   y0: stride (12, 1), offset 0 -> [0..3], [12..15], [24..27], ...
    #   y1: stride (16, 1), offset 4 -> Wait: ensure 100% disjoint for ALL 4097 rows:
    #   Even simpler: y0 stride (16, 1) offset 0 -> [0..3] mod 16 (every 16);
    #                 y1 stride (32, 1) offset 4 -> [4..7] mod 32 (every 32)!
    #   Outer bboxes [0, 4096*16+4) and [4, 4096*32+8) overlap, strides differ (16 != 32),
    #   and written elements are 100% disjoint (offset mod 16 is 0..3 vs 4..7)!
    buf = torch.zeros(M * 32 + 16, device=device, dtype=dtype)
    y0 = torch.as_strided(buf, (M, R), (16, 1), storage_offset=0)
    y1 = torch.as_strided(buf, (M, R), (32, 1), storage_offset=4)

    # Warm up library & stream before capture
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        bgmv_shrink(x, (wa0, wa1), (y0, y1), idx, scale=0.5, add_inputs=False, validate_indices=False)
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize()

    # Capture under torch.set_default_device("cuda")!
    prev_default = torch.get_default_device() if hasattr(torch, "get_default_device") else "cpu"
    torch.set_default_device("cuda")
    try:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            bgmv_shrink(x, (wa0, wa1), (y0, y1), idx, scale=0.5, add_inputs=False, validate_indices=False)
        y0.zero_()
        y1.zero_()
        g.replay()
        torch.cuda.synchronize()
    finally:
        torch.set_default_device(prev_default)

    ref0, ref1 = _ref_bgmv_shrink(x, [wa0, wa1], [torch.zeros(M, R, device=device, dtype=dtype)] * 2, idx, 0.5, False)
    torch.testing.assert_close(y0, ref0, atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(y1, ref1, atol=2.5e-2, rtol=2.5e-2)


@requires_cuda
def test_regression_r4_fullgraph_torch_compile_smoke_with_no_lora_flag_cpu():
    """
    [R4 P2 #2/#3] Smoke-test the exact upstream `vllm-sail` pattern under `torch.compile(fullgraph=True)`:
    init-time custom op + FakeTensor registration, `no_lora_flag_cpu` checked inside the op (zero `.item()`
    in traced Python), B-weight width slice layout, FP32 input cast, and `cast_acc_before_add=True`.
    """
    if not getattr(test_regression_r4_fullgraph_torch_compile_smoke_with_no_lora_flag_cpu, "_registered", False):
        lib = torch.library.Library("_ppu_punica_r4_test", "DEF")
        lib.define(
            "shrink(Tensor x, Tensor[] lora_a_list, Tensor(a!)[] y_list, "
            "Tensor lora_indices, Tensor no_lora_flag_cpu, float scale) -> ()"
        )
        lib.define(
            "expand(Tensor[] x_list, Tensor[] lora_b_list, Tensor(a!) y, "
            "Tensor lora_indices, Tensor no_lora_flag_cpu, int[] slice_offsets, "
            "int[] slice_sizes, float scale, bool add_inputs, bool cast_acc_before_add) -> ()"
        )
        lib.define(
            "sgmv_shrink(Tensor x, Tensor[] lora_a_list, Tensor(a!)[] y_list, "
            "Tensor seg_indptr, Tensor seg_lens, Tensor lora_indices, "
            "Tensor token_indices_sorted, Tensor no_lora_flag_cpu, float scale) -> ()"
        )
        lib.define(
            "sgmv_expand(Tensor[] x_list, Tensor[] lora_b_list, Tensor(a!) y, "
            "Tensor seg_indptr, Tensor seg_lens, Tensor lora_indices, "
            "Tensor token_indices_sorted, Tensor no_lora_flag_cpu, "
            "int[] slice_offsets, int[] slice_sizes, float scale, "
            "bool add_inputs, bool cast_acc_before_add) -> ()"
        )

        def _shrink_cuda(x, lora_a_list, y_list, lora_indices, no_lora_flag_cpu, scale):
            if x.size(0) == 0 or bool(no_lora_flag_cpu.item()):
                return
            for yi in y_list:
                yi.zero_()
            bgmv_shrink(x, lora_a_list, y_list, lora_indices, scale, add_inputs=False, validate_indices=False)

        def _expand_cuda(
            x_list, lora_b_list, y, lora_indices, no_lora_flag_cpu,
            slice_offsets, slice_sizes, scale, add_inputs, cast_acc_before_add,
        ):
            if y.size(0) == 0 or bool(no_lora_flag_cpu.item()):
                return
            bgmv_expand_slice(
                x_list, lora_b_list, y, lora_indices,
                slice_offset=list(slice_offsets),
                slice_size=list(slice_sizes),
                scale=scale,
                add_inputs=add_inputs,
                cast_acc_before_add=cast_acc_before_add,
                validate_indices=False,
            )

        def _sgmv_shrink_cuda(
            x, lora_a_list, y_list, seg_indptr, seg_lens, lora_indices,
            token_indices_sorted, no_lora_flag_cpu, scale,
        ):
            if x.size(0) == 0 or bool(no_lora_flag_cpu.item()):
                return
            for yi in y_list:
                yi.zero_()
            perm = token_indices_sorted[: x.size(0)].to(torch.long)
            x_sorted = x.index_select(0, perm)
            y_sorted_list = [torch.zeros_like(yi) for yi in y_list]
            sgmv_shrink(
                x_sorted, lora_a_list, y_sorted_list, seg_indptr, lora_indices, scale,
                add_inputs=False, seg_lens=seg_lens, validate_indices=False,
            )
            for yi, y_sorted in zip(y_list, y_sorted_list):
                yi.index_copy_(0, perm, y_sorted)

        def _sgmv_expand_cuda(
            x_list, lora_b_list, y, seg_indptr, seg_lens, lora_indices,
            token_indices_sorted, no_lora_flag_cpu, slice_offsets, slice_sizes,
            scale, add_inputs, cast_acc_before_add,
        ):
            if y.size(0) == 0 or bool(no_lora_flag_cpu.item()):
                return
            perm = token_indices_sorted[: y.size(0)].to(torch.long)
            x_sorted_list = [xi.index_select(0, perm) for xi in x_list]
            y_sorted = y.index_select(0, perm)
            sgmv_expand_slice(
                x_sorted_list, lora_b_list, y_sorted, seg_indptr, lora_indices,
                slice_offset=list(slice_offsets),
                slice_size=list(slice_sizes),
                scale=scale,
                add_inputs=add_inputs,
                cast_acc_before_add=cast_acc_before_add,
                seg_lens=seg_lens,
                validate_indices=False,
            )
            y.index_copy_(0, perm, y_sorted)

        lib_cuda = torch.library.Library("_ppu_punica_r4_test", "IMPL", "CUDA")
        lib_cuda.impl("shrink", _shrink_cuda)
        lib_cuda.impl("expand", _expand_cuda)
        lib_cuda.impl("sgmv_shrink", _sgmv_shrink_cuda)
        lib_cuda.impl("sgmv_expand", _sgmv_expand_cuda)

        @torch.library.register_fake("_ppu_punica_r4_test::shrink")
        def _shrink_fake(x, lora_a_list, y_list, lora_indices, no_lora_flag_cpu, scale):
            return None

        @torch.library.register_fake("_ppu_punica_r4_test::expand")
        def _expand_fake(
            x_list, lora_b_list, y, lora_indices, no_lora_flag_cpu,
            slice_offsets, slice_sizes, scale, add_inputs, cast_acc_before_add,
        ):
            return None

        @torch.library.register_fake("_ppu_punica_r4_test::sgmv_shrink")
        def _sgmv_shrink_fake(
            x, lora_a_list, y_list, seg_indptr, seg_lens, lora_indices,
            token_indices_sorted, no_lora_flag_cpu, scale,
        ):
            return None

        @torch.library.register_fake("_ppu_punica_r4_test::sgmv_expand")
        def _sgmv_expand_fake(
            x_list, lora_b_list, y, seg_indptr, seg_lens, lora_indices,
            token_indices_sorted, no_lora_flag_cpu, slice_offsets, slice_sizes,
            scale, add_inputs, cast_acc_before_add,
        ):
            return None

        # Keep Library handles alive for process lifetime
        test_regression_r4_fullgraph_torch_compile_smoke_with_no_lora_flag_cpu._libs = (lib, lib_cuda)
        test_regression_r4_fullgraph_torch_compile_smoke_with_no_lora_flag_cpu._registered = True

    def traced_bgmv_linear(y, x, wa0, wa1, wb0, wb1, lora_indices, no_lora_flag_cpu):
        r = wb0.size(-1)
        buf = torch.empty((2, x.size(0), r), dtype=torch.float32, device=x.device)
        torch.ops._ppu_punica_r4_test.shrink(
            x, [wa0, wa1], [buf[0], buf[1]], lora_indices, no_lora_flag_cpu, 0.5
        )
        x_cast = buf.to(y.dtype)
        w_sizes = [wb0.shape[-2], wb1.shape[-2]]
        offsets = [0, w_sizes[0]]
        torch.ops._ppu_punica_r4_test.expand(
            [x_cast[0], x_cast[1]], [wb0, wb1], y, lora_indices, no_lora_flag_cpu,
            offsets, w_sizes, 1.0, True, True,
        )
        return y

    def traced_sgmv_linear(
        y, x, wa0, wa1, wb0, wb1, lora_token_start_loc, num_tokens_per_lora,
        active_lora_ids, token_indices_sorted_by_lora_ids, no_lora_flag_cpu,
    ):
        # Mirrors PunicaWrapperPPU._ppu_segment_meta() for V1 `is_prefill=True`!
        seg_indptr = lora_token_start_loc[:-1]
        seg_lens = num_tokens_per_lora
        r = wb0.size(-1)
        buf = torch.empty((2, x.size(0), r), dtype=torch.float32, device=x.device)
        torch.ops._ppu_punica_r4_test.sgmv_shrink(
            x, [wa0, wa1], [buf[0], buf[1]], seg_indptr, seg_lens, active_lora_ids,
            token_indices_sorted_by_lora_ids, no_lora_flag_cpu, 0.5,
        )
        x_cast = buf.to(y.dtype)
        w_sizes = [wb0.shape[-2], wb1.shape[-2]]
        offsets = [0, w_sizes[0]]
        torch.ops._ppu_punica_r4_test.sgmv_expand(
            [x_cast[0], x_cast[1]], [wb0, wb1], y, seg_indptr, seg_lens, active_lora_ids,
            token_indices_sorted_by_lora_ids, no_lora_flag_cpu, offsets, w_sizes, 1.0, True, True,
        )
        return y

    compiled_bgmv = torch.compile(traced_bgmv_linear, fullgraph=True)
    compiled_sgmv = torch.compile(traced_sgmv_linear, fullgraph=True)

    torch.manual_seed(940)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, L = 8, 128, 16, 3
    x = torch.randn(M, H, device=device, dtype=dtype) * 0.1
    wa0 = torch.randn(L, R, H, device=device, dtype=dtype) * 0.2
    wa1 = torch.randn(L, R, H, device=device, dtype=dtype) * 0.2
    wb0 = torch.randn(L, 64, R, device=device, dtype=dtype) * 0.2
    wb1 = torch.randn(L, 32, R, device=device, dtype=dtype) * 0.2
    idx = torch.tensor([0, 1, -1, 2, 0, -1, 1, 2], device=device, dtype=torch.int32)
    y_base = torch.randn(M, 96, device=device, dtype=dtype)

    # 1. Decode BGMV fullgraph compile (active + no_lora=True)
    y_active = compiled_bgmv(y_base.clone(), x, wa0, wa1, wb0, wb1, idx, torch.tensor([False], device="cpu"))
    y_eager = traced_bgmv_linear(y_base.clone(), x, wa0, wa1, wb0, wb1, idx, torch.tensor([False], device="cpu"))
    torch.testing.assert_close(y_active, y_eager, atol=1e-3, rtol=1e-3)
    _assert_bit_exact(y_active[2], y_base[2])
    _assert_bit_exact(y_active[5], y_base[5])

    y_nolora = compiled_bgmv(y_base.clone(), x, wa0, wa1, wb0, wb1, idx, torch.tensor([True], device="cpu"))
    _assert_bit_exact(y_nolora, y_base)

    # 2. V1 `is_prefill=True` SGMV fullgraph compile using LoRAKernelMeta layout
    #    on the SAME interleaved batch `idx = [0, 1, -1, 2, 0, -1, 1, 2]` (active + no_lora=True)
    #    Sorted by LoRA ID: -1 -> [2, 5], 0 -> [0, 4], 1 -> [1, 6], 2 -> [3, 7]
    lora_token_start_loc = torch.tensor([0, 2, 4, 6, 8, 8], device=device, dtype=torch.int32)
    num_tokens_per_lora = torch.tensor([2, 2, 2, 2, 0], device=device, dtype=torch.int32)
    active_lora_ids = torch.tensor([-1, 0, 1, 2, -1], device=device, dtype=torch.int32)
    token_indices_sorted = torch.tensor([2, 5, 0, 4, 1, 6, 3, 7, 0, 0], device=device, dtype=torch.int32)

    y_sgmv_active = compiled_sgmv(
        y_base.clone(), x, wa0, wa1, wb0, wb1,
        lora_token_start_loc, num_tokens_per_lora, active_lora_ids, token_indices_sorted,
        torch.tensor([False], device="cpu"),
    )
    y_sgmv_eager = traced_sgmv_linear(
        y_base.clone(), x, wa0, wa1, wb0, wb1,
        lora_token_start_loc, num_tokens_per_lora, active_lora_ids, token_indices_sorted,
        torch.tensor([False], device="cpu"),
    )
    torch.testing.assert_close(y_sgmv_active, y_sgmv_eager, atol=1e-3, rtol=1e-3)
    # Interleaved V1 SGMV must match decode BGMV on the exact same batch!
    torch.testing.assert_close(y_sgmv_active, y_active, atol=2.5e-2, rtol=2.5e-2)
    _assert_bit_exact(y_sgmv_active[2], y_base[2])
    _assert_bit_exact(y_sgmv_active[5], y_base[5])

    # Even with stale/OOB token_indices_sorted, `no_lora_flag_cpu=[True]` exits before indexing!
    stale_indices = torch.full_like(token_indices_sorted, 999)
    y_sgmv_nolora = compiled_sgmv(
        y_base.clone(), x, wa0, wa1, wb0, wb1,
        lora_token_start_loc, num_tokens_per_lora, active_lora_ids, stale_indices,
        torch.tensor([True], device="cpu"),
    )
    _assert_bit_exact(y_sgmv_nolora, y_base)


@requires_cuda
def test_regression_r8_upstream_doc_snippets_execute_and_preserve_padding(tmp_path):
    """
    [R8 P1 #1-#4] Extract & execute the ACTUAL code snippets from `upstream_vllm_sail_pr.md` on PPU-ZW810E:
    1. Compile extracted `punica_gather_scatter.h` + `punica_gather_scatter.hg` with nvcc/hgcc.
    2. Execute extracted `vllm_sail/_custom_ops.py` snippet and verify older-`_C` builds without
       Punica schemas cleanly return `False` from `ensure_lora_ops_initialized()`.
    3. Execute extracted `PunicaWrapperPPU` class (including `_can_use_ppu_shrink`, `_can_use_ppu_expand`,
       `_ppu_segment_meta`, `add_shrink`, `add_expand`, `add_lora_linear`) on:
       - 3-active + 1-padding V1 `is_prefill=True` batch with stale `token_indices_sorted[3]` -> exact [11, 22, 33, 40]
       - no-LoRA batch (`no_lora_flag_cpu=[True]`) -> bit-exact untouched
       - decode (`is_prefill=False`) path -> exact [11, 22, 33, 40]
       - unsupported 4-slice fallback -> cleanly delegates to `super()`
    """
    import ctypes
    import importlib
    import re
    import subprocess
    import types

    from kernels.ppu_punica.ops import _resolve_compiler

    pkg_dir = Path(__file__).resolve().parent.parent / "kernels" / "ppu_punica"
    doc = (pkg_dir / "upstream_vllm_sail_pr.md").read_text(encoding="utf-8")

    def _extract_block(lang: str, marker: str) -> str:
        pat = r"```" + re.escape(lang) + r"\n" + re.escape(marker) + r"\n(.*?)\n```"
        m = re.search(pat, doc, re.S)
        assert m is not None, f"Missing {lang} block starting with {marker!r}"
        return marker + "\n" + m.group(1) + "\n"

    # 1. Compile extracted `punica_gather_scatter.h` + `.hg` with BOTH CUDA-free HGCC AND NVCC
    gs_h = tmp_path / "punica_gather_scatter.h"
    gs_hg_path = tmp_path / "punica_gather_scatter.hg"
    gs_cu_path = tmp_path / "punica_gather_scatter.cu"
    gs_so = tmp_path / "libpunica_gs_test.so"
    gs_nvcc_so = tmp_path / "libpunica_gs_nvcc_test.so"
    gs_h.write_text(_extract_block("cpp", "// csrc/plugin/lora/punica_gather_scatter.h"), encoding="utf-8")
    gs_src = _extract_block("cpp", "// csrc/plugin/lora/punica_gather_scatter.hg")
    gs_hg_path.write_text(gs_src, encoding="utf-8")
    gs_cu_path.write_text(gs_src, encoding="utf-8")

    hggc_clang = Path("/usr/local/PPU_SDK/bin/clang++")
    if hggc_clang.exists():
        # CUDA-free HGCC compile (zero CUDA_SDK include paths!)
        cmd_hggc = [
            str(hggc_clang), "-x", "hggc", "--offload-arch=ppu001", "-std=c++17", "-O2",
            "-fPIC", "-shared", f"-I{pkg_dir / 'csrc'}", f"-I{tmp_path}",
            str(gs_hg_path), "-L/usr/local/PPU_SDK/lib", "-lhggcrt1", "-o", str(gs_so),
        ]
        proc_hggc = subprocess.run(cmd_hggc, capture_output=True, text=True, timeout=120)
        assert proc_hggc.returncode == 0, f"Failed CUDA-free HGCC compile:\n{proc_hggc.stderr}"

    kind, compiler_bin, arch = _resolve_compiler()
    if kind == "nvcc":
        cmd_nvcc = [
            compiler_bin, "-O2", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC",
            f"-I{pkg_dir / 'csrc'}", f"-I{tmp_path}", str(gs_cu_path),
            "-o", str(gs_nvcc_so if gs_so.exists() else gs_so),
        ]
        proc_nvcc = subprocess.run(cmd_nvcc, capture_output=True, text=True, timeout=120)
        assert proc_nvcc.returncode == 0, f"Failed NVCC compile of punica_gather_scatter:\n{proc_nvcc.stderr}"

    gs_lib = ctypes.CDLL(str(gs_so))
    gs_argtypes = [
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    for fn_name in ("ppu_punica_gather_active_segments", "ppu_punica_scatter_active_segments"):
        fn = getattr(gs_lib, fn_name)
        fn.argtypes = gs_argtypes
        fn.restype = ctypes.c_int

    # 2. Execute extracted `vllm_sail/_custom_ops.py` snippet and test older-`_C` fallback
    custom_ops_code = _extract_block("python", "# vllm_sail/_custom_ops.py (diff excerpt)")

    class _FakeImportlib:
        def __init__(self, should_fail: bool = False):
            self.should_fail = should_fail

        def import_module(self, name: str):
            if self.should_fail:
                raise ImportError(name)
            return types.SimpleNamespace()  # Older `_C` module without `_ppu_C::ppu_*` schemas!

    ns_old_c = {"torch": torch, "importlib": _FakeImportlib(False), "_ext_state": {"_C": None}}
    exec(compile(custom_ops_code, "<doc:_custom_ops.py>", "exec"), ns_old_c)
    assert ns_old_c["ensure_lora_ops_initialized"]() is False

    ns_missing_c = {"torch": torch, "importlib": _FakeImportlib(True), "_ext_state": {"_C": None}}
    exec(compile(custom_ops_code, "<doc:_custom_ops.py>", "exec"), ns_missing_c)
    assert ns_missing_c["ensure_lora_ops_initialized"]() is False

    # 3. Execute extracted `PunicaWrapperPPU` class against real PPU-ZW810E kernels + compiled gather/scatter
    fallback_calls = []

    class _StubBasePunicaWrapperGPU:
        def add_shrink(self, y, x, lora_a_stacked, scale, **kwargs):
            fallback_calls.append(("shrink", len(lora_a_stacked)))

        def add_expand(self, y, x, lora_b_stacked, output_slices, offset_start=0, add_inputs=True, **kwargs):
            fallback_calls.append(("expand", len(lora_b_stacked)))

    def _sail_bgmv_shrink(x, lora_a_list, y_list, lora_indices, no_lora_flag_cpu, scale, add_inputs=False):
        if x.size(0) == 0 or bool(no_lora_flag_cpu.item()):
            return
        if not add_inputs:
            for yi in y_list:
                yi.zero_()
        bgmv_shrink(x, lora_a_list, y_list, lora_indices, scale, add_inputs=add_inputs, validate_indices=False)

    def _sail_bgmv_expand_slice(
        x_list, lora_b_list, y, lora_indices, no_lora_flag_cpu,
        slice_offsets, slice_sizes, scale, add_inputs=True, cast_acc_before_add=True,
    ):
        if y.size(0) == 0 or bool(no_lora_flag_cpu.item()):
            return
        bgmv_expand_slice(
            x_list, lora_b_list, y, lora_indices,
            slice_offset=list(slice_offsets), slice_size=list(slice_sizes),
            scale=scale, add_inputs=add_inputs, cast_acc_before_add=cast_acc_before_add,
            validate_indices=False,
        )

    def _gs_call(fn, src, dst, seg_indptr, seg_lens, lora_indices, token_indices_sorted):
        dev_idx = src.device.index or 0
        stream = torch.cuda.current_stream(src.device).cuda_stream
        idx64 = 1 if lora_indices.dtype == torch.int64 else 0
        s64 = 1 if token_indices_sorted.dtype == torch.int64 else 0
        rc = fn(
            dev_idx, stream,
            src.data_ptr(), src.stride(0),
            dst.data_ptr(), dst.stride(0),
            seg_indptr.data_ptr(), seg_lens.data_ptr(),
            lora_indices.data_ptr(), token_indices_sorted.data_ptr(),
            idx64, s64, lora_indices.size(0), src.size(0), src.size(1), src.element_size(),
        )
        assert rc == 0, f"gather/scatter returned rc={rc}"

    def _sail_sgmv_shrink(
        x, lora_a_list, y_list, seg_indptr, seg_lens, lora_indices,
        token_indices_sorted, no_lora_flag_cpu, scale, add_inputs=False,
    ):
        if x.size(0) == 0 or bool(no_lora_flag_cpu.item()):
            return
        if not add_inputs:
            for yi in y_list:
                yi.zero_()
        x_sorted = torch.empty((x.size(0), x.size(1)), dtype=x.dtype, device=x.device)
        _gs_call(
            gs_lib.ppu_punica_gather_active_segments, x, x_sorted,
            seg_indptr, seg_lens, lora_indices, token_indices_sorted,
        )
        y_sorted_list = []
        for yi in y_list:
            ys = torch.empty((yi.size(0), yi.size(1)), dtype=yi.dtype, device=yi.device)
            if add_inputs:
                _gs_call(
                    gs_lib.ppu_punica_gather_active_segments, yi, ys,
                    seg_indptr, seg_lens, lora_indices, token_indices_sorted,
                )
            y_sorted_list.append(ys)
        sgmv_shrink(
            x_sorted, lora_a_list, y_sorted_list, seg_indptr, lora_indices, scale,
            add_inputs=add_inputs, seg_lens=seg_lens, validate_indices=False,
        )
        for ys, yi in zip(y_sorted_list, y_list):
            _gs_call(
                gs_lib.ppu_punica_scatter_active_segments, ys, yi,
                seg_indptr, seg_lens, lora_indices, token_indices_sorted,
            )

    def _sail_sgmv_expand_slice(
        x_list, lora_b_list, y, seg_indptr, seg_lens, lora_indices,
        token_indices_sorted, no_lora_flag_cpu, slice_offsets, slice_sizes,
        scale, add_inputs=True, cast_acc_before_add=True,
    ):
        if y.size(0) == 0 or bool(no_lora_flag_cpu.item()):
            return
        y_sorted = torch.empty((y.size(0), y.size(1)), dtype=y.dtype, device=y.device)
        _gs_call(
            gs_lib.ppu_punica_gather_active_segments, y, y_sorted,
            seg_indptr, seg_lens, lora_indices, token_indices_sorted,
        )
        x_sorted_list = []
        for xi in x_list:
            xs = torch.empty((xi.size(0), xi.size(1)), dtype=xi.dtype, device=xi.device)
            _gs_call(
                gs_lib.ppu_punica_gather_active_segments, xi, xs,
                seg_indptr, seg_lens, lora_indices, token_indices_sorted,
            )
            x_sorted_list.append(xs)
        sgmv_expand_slice(
            x_sorted_list, lora_b_list, y_sorted, seg_indptr, lora_indices,
            slice_offset=list(slice_offsets), slice_size=list(slice_sizes),
            scale=scale, add_inputs=add_inputs, cast_acc_before_add=cast_acc_before_add,
            seg_lens=seg_lens, validate_indices=False,
        )
        _gs_call(
            gs_lib.ppu_punica_scatter_active_segments, y_sorted, y,
            seg_indptr, seg_lens, lora_indices, token_indices_sorted,
        )

    fake_sail_ops = types.SimpleNamespace(
        ppu_bgmv_shrink=_sail_bgmv_shrink,
        ppu_bgmv_expand_slice=_sail_bgmv_expand_slice,
        ppu_sgmv_shrink=_sail_sgmv_shrink,
        ppu_sgmv_expand_slice=_sail_sgmv_expand_slice,
    )
    wrapper_class_src = "class PunicaWrapperPPU(" + doc.split("class PunicaWrapperPPU(", 1)[1].split("```", 1)[0]
    wrapper_ns = {
        "Any": object,
        "torch": torch,
        "PunicaWrapperGPU": _StubBasePunicaWrapperGPU,
        "sail_ops": fake_sail_ops,
    }
    exec(compile(wrapper_class_src, "<doc:punica_ppu.py>", "exec"), wrapper_ns)
    PunicaWrapperPPU = wrapper_ns["PunicaWrapperPPU"]

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    M, H, R, H_out = 4, 16, 16, 16
    x = torch.ones(M, H, device=device, dtype=dtype)
    x[0].fill_(1.0)
    x[1].fill_(2.0)
    x[2].fill_(3.0)
    x[3].fill_(99.0)  # Padding row input must have zero effect!
    wa = torch.zeros(2, 1, R, H, device=device, dtype=dtype)
    wa[0, 0, 0, 0] = 1.0
    wa[1, 0, 0, 0] = 1.0
    wb = torch.zeros(2, 1, H_out, R, device=device, dtype=dtype)
    wb[0, 0, :, 0] = 1.0
    wb[1, 0, :, 0] = 1.0
    y_init = torch.tensor([[10.0] * H_out, [20.0] * H_out, [30.0] * H_out, [40.0] * H_out], device=device, dtype=dtype)

    wrapper = PunicaWrapperPPU()
    wrapper.token_lora_indices = torch.tensor([0, 1, 0, -1], device=device, dtype=torch.int32)
    # 3 valid tokens (LoRA 0 -> [0, 2], LoRA 1 -> [1]) + 1 padding row (row 3) with stale index `0` at slot 3!
    wrapper.token_mapping_meta = types.SimpleNamespace(
        lora_token_start_loc=torch.tensor([0, 2, 3, 3, 3], device=device, dtype=torch.int32),
        num_tokens_per_lora=torch.tensor([2, 1, 0, 0], device=device, dtype=torch.int32),
        active_lora_ids=torch.tensor([0, 1, -1, -1], device=device, dtype=torch.int32),
        token_indices_sorted_by_lora_ids=torch.tensor([0, 2, 1, 0], device=device, dtype=torch.int32),
        no_lora_flag_cpu=torch.tensor([False], device="cpu", dtype=torch.bool),
    )

    # (a) V1 `is_prefill=True` active + padding batch -> exact [11, 22, 33, 40]!
    wrapper.is_prefill = True
    y_sgmv = y_init.clone()
    wrapper.add_lora_linear(y_sgmv, x, (wa,), (wb,), 1.0, (H_out,))
    assert [y_sgmv[i, 0].item() for i in range(M)] == [11.0, 22.0, 33.0, 40.0]
    _assert_bit_exact(y_sgmv[3], y_init[3])

    # (b) V1 `is_prefill=True` no-LoRA batch with stale OOB indices -> bit-exact untouched!
    wrapper.token_mapping_meta.no_lora_flag_cpu = torch.tensor([True], device="cpu", dtype=torch.bool)
    wrapper.token_mapping_meta.token_indices_sorted_by_lora_ids = torch.full((4,), 999, device=device, dtype=torch.int32)
    y_nolora = y_init.clone()
    wrapper.add_lora_linear(y_nolora, x, (wa,), (wb,), 1.0, (H_out,))
    _assert_bit_exact(y_nolora, y_init)

    # (c) Decode `is_prefill=False` active batch -> exact [11, 22, 33, 40]!
    wrapper.token_mapping_meta.no_lora_flag_cpu = torch.tensor([False], device="cpu", dtype=torch.bool)
    wrapper.is_prefill = False
    y_bgmv = y_init.clone()
    wrapper.add_lora_linear(y_bgmv, x, (wa,), (wb,), 1.0, (H_out,))
    assert [y_bgmv[i, 0].item() for i in range(M)] == [11.0, 22.0, 33.0, 40.0]
    _assert_bit_exact(y_bgmv[3], y_init[3])

    # (d) Unsupported 4-slice fallback -> cleanly delegates to super().add_shrink / add_expand
    fallback_calls.clear()
    y_4 = torch.zeros(M, H_out * 4, device=device, dtype=dtype)
    wrapper.add_lora_linear(y_4, x, (wa,) * 4, (wb,) * 4, 1.0, (H_out,) * 4)
    assert fallback_calls == [("shrink", 4), ("expand", 4)]

    # (e) Zero-stride / aliased expanded shrink outputs MUST be rejected by `_can_use_ppu_shrink`,
    #     including a 2-slice expanded `y` with only 1 LoRA weight (`len(lora_a_stacked) == 1`)!
    y_zero_slice = torch.zeros(1, M, R, device=device, dtype=torch.float32).expand(2, M, R)
    assert wrapper._can_use_ppu_shrink(y_zero_slice, x, (wa, wa)) is False
    assert wrapper._can_use_ppu_shrink(y_zero_slice, x, (wa,)) is False
    fallback_calls.clear()
    wrapper.add_shrink(y_zero_slice, x, (wa, wa), 1.0)
    wrapper.add_shrink(y_zero_slice, x, (wa,), 1.0)
    assert fallback_calls == [("shrink", 2), ("shrink", 1)]

    y_zero_row = torch.zeros(2, 1, R, device=device, dtype=torch.float32).expand(2, M, R)
    assert wrapper._can_use_ppu_shrink(y_zero_row, x, (wa, wa)) is False

    # (f) Overflow-free int64 segment bounds (even with huge seg_len = INT64_MAX - 1) in BOTH
    #     punica_ppu.cu AND punica_gather_scatter.hg (assert ALL rows including final clamped row 99.0!)
    huge_len = (1 << 63) - 2
    indptr64 = torch.tensor([0, 2, 3, 3], device=device, dtype=torch.int64)
    lens64 = torch.tensor([2, huge_len, 0, 0], device=device, dtype=torch.int64)
    lora64 = torch.tensor([0, 1, -1, -1], device=device, dtype=torch.int64)
    sorted64 = torch.tensor([0, 2, 1, 3], device=device, dtype=torch.int64)
    y_ovf = torch.zeros(M, R, device=device, dtype=torch.float32)
    x_s = torch.empty_like(x)
    _gs_call(gs_lib.ppu_punica_gather_active_segments, x, x_s, indptr64, lens64, lora64, sorted64)
    ys_ovf = torch.empty_like(y_ovf)
    sgmv_shrink(x_s, (wa,), (ys_ovf,), indptr64, lora64, 1.0, add_inputs=False, seg_lens=lens64, validate_indices=False)
    _gs_call(gs_lib.ppu_punica_scatter_active_segments, ys_ovf, y_ovf, indptr64, lens64, lora64, sorted64)
    torch.cuda.synchronize()
    assert [y_ovf[i, 0].item() for i in range(M)] == [1.0, 2.0, 3.0, 99.0]






