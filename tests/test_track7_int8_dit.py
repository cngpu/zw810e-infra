"""
Exhaustive Track 7 (`ppu_int8_dit`) correctness & integration test suite for
Alibaba T-Head PPU-ZW810E (sm_80 / ppu_10).

Covers:
  - Unified SHA-256 build cache path parity between build.sh and ops.py
  - Kernel 1 (fused_dynamic_quant_int8): BF16 & FP16, aligned & odd K, SmoothQuant scaling,
    all-zero rows, huge/tiny values, 0-row/0-col, 3D inputs, non-contiguous & negative &
    misaligned views, pre-allocated output & aliasing/overlap rejection, non-default stream,
    CUDA Graph capture + replay.
  - Kernel 2 (fused_adaln_dynamic_quant_int8): LayerNorm & RMSNorm, BF16 & FP16 x,
    FP16/BF16/FP32 conditioning, [B,H] / [B,1,H] / [B,S,H] / [1,H] / [H] & mixed shapes,
    optional weight & inv_smooth_scale, constant-row variance, aligned & odd H, non-contiguous
    & misaligned views, aliasing rejection, non-default stream, CUDA Graph capture + replay.
  - Kernel 3 (fused_int32_dequant_epilogue): BF16 & FP16 out, optional bias/gate/residual
    (all combinations & dtypes), [B,N] / [B,1,N] / [B,S,N] / [N] gate shapes, aligned & odd N,
    exact in-place residual allowed vs partial overlap rejected, non-default stream, CUDA Graph.
  - PPUInt8Linear: cos_sim >= 0.999 vs BF16 F.linear, 2x weight memory savings, M=0..32
    including M<=16 padded _int_mm, odd K/N fallback, forward_quantized QKV reuse, SmoothQuant
    invariance & outlier accuracy gain, CUDA Graph capture + replay.
  - Reversible enable_dit_int8_inference / restore_dit_int8_inference: skip_modules filtering,
    Wan2.2 block fusion parity, idempotency, bit-exact restore (cpu/device) and dequant restore.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.ppu_int8_dit import (
    DEFAULT_SKIP_MODULES,
    PPUInt8Linear,
    compute_smoothquant_scale,
    enable_dit_int8_inference,
    fused_adaln_dynamic_quant_int8,
    fused_dynamic_quant_int8,
    fused_int32_dequant_epilogue,
    is_dit_int8_enabled,
    restore_dit_int8_inference,
)
from kernels.ppu_int8_dit.ops import _compute_so_path

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/PPU required")


# =============================================================================
# FP32 Reference Implementations
# =============================================================================
def _ref_dynamic_quant(
    x: torch.Tensor,
    inv_smooth_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    if inv_smooth_scale is not None:
        xf = xf * inv_smooth_scale.float()
    if xf.shape[-1] == 0:
        scale = torch.full(xf.shape[:-1] if xf.ndim > 1 else (1,), 1e-8, dtype=torch.float32, device=x.device)
        return torch.empty(x.shape, dtype=torch.int8, device=x.device), scale
    absmax = xf.abs().amax(dim=-1)
    scale = torch.clamp(absmax / 127.0, min=1e-8)
    q = torch.clamp(torch.round(xf / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    if x.ndim == 1:
        scale = scale.unsqueeze(0)
    return q, scale


def _ref_adaln_dynamic_quant(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    weight: Optional[torch.Tensor] = None,
    inv_smooth_scale: Optional[torch.Tensor] = None,
    norm_type: str = "layernorm",
) -> Tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    if norm_type == "rmsnorm":
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        xh = xf * rstd
    else:
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        xh = (xf - mean) * torch.rsqrt(var + eps)
    if weight is not None:
        xh = xh * weight.float()
    sc = scale.float()
    sh = shift.float()
    if x.ndim == 3:
        if sc.ndim == 2 and sc.shape[0] == x.shape[0]:
            sc = sc.unsqueeze(1)
        if sh.ndim == 2 and sh.shape[0] == x.shape[0]:
            sh = sh.unsqueeze(1)
    y = xh * (1.0 + sc) + sh
    if inv_smooth_scale is not None:
        y = y * inv_smooth_scale.float()
    absmax = y.abs().amax(dim=-1)
    row_scale = torch.clamp(absmax / 127.0, min=1e-8)
    q = torch.clamp(torch.round(y / row_scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    return q, row_scale


def _ref_dequant_epilogue(
    c_int32: torch.Tensor,
    row_scale: torch.Tensor,
    col_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    rs = row_scale.float().reshape(*c_int32.shape[:-1], 1)
    cs = col_scale.float()
    val = c_int32.float() * rs * cs
    if bias is not None:
        val = val + bias.float()
    if gate is not None:
        g = gate.float()
        if c_int32.ndim == 3 and g.ndim == 2 and g.shape[0] == c_int32.shape[0]:
            g = g.unsqueeze(1)
        elif c_int32.ndim == 2 and g.ndim == 2 and g.shape[0] != c_int32.shape[0] and g.shape[0] > 1:
            B = g.shape[0]
            S = c_int32.shape[0] // B
            g = g.unsqueeze(1).expand(B, S, -1).reshape(c_int32.shape)
        elif c_int32.ndim == 2 and g.ndim == 3 and g.shape[1] == 1:
            B = g.shape[0]
            S = c_int32.shape[0] // B
            g = g.expand(B, S, -1).reshape(c_int32.shape)
        val = val * g
    if residual is not None:
        val = val + residual.float()
    return val.to(out_dtype)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


# =============================================================================
# 1. Build Cache Path Parity
# =============================================================================
def test_build_sh_ops_path_parity():
    pkg_dir = Path(__file__).resolve().parents[1] / "kernels" / "ppu_int8_dit"
    build_sh = pkg_dir / "build.sh"
    so_path_ops, _, _, _ = _compute_so_path()
    proc = subprocess.run(["bash", str(build_sh), "--print-path"], capture_output=True, text=True, check=True)
    so_path_sh = Path(proc.stdout.strip().splitlines()[-1])
    assert so_path_ops.name == so_path_sh.name


# =============================================================================
# 2. Kernel 1: fused_dynamic_quant_int8
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M,K", [
    (1, 16),
    (17, 256),
    (64, 3072),
    (32, 14336),
    (13, 1),
    (19, 7),
    (23, 15),
    (31, 17),
    (11, 129),
    (9, 3073),
    (4, 16400),
])
def test_dynamic_quant_parity(dtype, M, K):
    torch.manual_seed(42 + M + K)
    x = torch.randn((M, K), dtype=dtype, device="cuda") * 2.5
    q, scale = fused_dynamic_quant_int8(x)
    q_ref, scale_ref = _ref_dynamic_quant(x)

    assert q.dtype == torch.int8 and q.shape == (M, K)
    assert scale.dtype == torch.float32 and scale.shape == (M,)
    torch.testing.assert_close(scale, scale_ref, rtol=1e-6, atol=1e-8)
    # Allow at most 1 LSB tie-rounding diff between v * (1/s) and v / s on exact half-integers
    max_q_diff = int((q.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item())
    assert max_q_diff <= 1
    deq = q.float() * scale.unsqueeze(-1)
    deq_ref = q_ref.float() * scale_ref.unsqueeze(-1)
    # Any 1-LSB tie flip changes dequantized value by at most 1 quantization step (scale)
    max_step = float(scale.max().item())
    assert float((deq - deq_ref).abs().max().item()) <= max_step * 1.01 + 1e-6
    assert _cos_sim(deq, deq_ref) > 0.99999


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K", [3072, 129])
def test_dynamic_quant_smooth_scale(dtype, K):
    torch.manual_seed(101 + K)
    x = torch.randn((2, 32, K), dtype=dtype, device="cuda")
    inv_sm = torch.rand((K,), dtype=torch.float32, device="cuda") * 1.5 + 0.25
    q, scale = fused_dynamic_quant_int8(x, inv_smooth_scale=inv_sm)
    q_ref, scale_ref = _ref_dynamic_quant(x, inv_smooth_scale=inv_sm)
    assert q.shape == (2, 32, K) and scale.shape == (2, 32)
    torch.testing.assert_close(scale, scale_ref, rtol=1e-5, atol=1e-7)
    assert int((q.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item()) <= 1


@requires_cuda
def test_dynamic_quant_edge_cases():
    # All-zero rows
    x_zero = torch.zeros((8, 64), dtype=torch.bfloat16, device="cuda")
    q, s = fused_dynamic_quant_int8(x_zero)
    assert torch.equal(q, torch.zeros_like(q))
    torch.testing.assert_close(s, torch.full((8,), 1e-8, dtype=torch.float32, device="cuda"))

    # Tiny values below 1e-8
    x_tiny = torch.full((4, 32), 1e-20, dtype=torch.bfloat16, device="cuda")
    q, s = fused_dynamic_quant_int8(x_tiny)
    assert torch.equal(q, torch.zeros_like(q))
    torch.testing.assert_close(s, torch.full((4,), 1e-8, dtype=torch.float32, device="cuda"))

    # Huge BF16 values (~1e35) testing exact division path (no inv_scale subnormal underflow!)
    x_huge = torch.tensor([[1e35, -5e34, 0.0, 2.5e34] * 16], dtype=torch.bfloat16, device="cuda")
    q, s = fused_dynamic_quant_int8(x_huge)
    q_ref, s_ref = _ref_dynamic_quant(x_huge)
    torch.testing.assert_close(s, s_ref, rtol=1e-5, atol=0.0)
    assert torch.equal(q, q_ref)

    # Huge FP16 values (~60000)
    x_fp16 = torch.tensor([[60000.0, -30000.0, 15000.0, 0.0] * 16], dtype=torch.float16, device="cuda")
    q, s = fused_dynamic_quant_int8(x_fp16)
    q_ref, s_ref = _ref_dynamic_quant(x_fp16)
    torch.testing.assert_close(s, s_ref, rtol=1e-5, atol=0.0)
    assert int((q.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item()) <= 1

    # Empty M=0 succeeds; empty K=0 fails closed with ValueError
    q0, s0 = fused_dynamic_quant_int8(torch.empty((0, 64), dtype=torch.bfloat16, device="cuda"))
    assert q0.shape == (0, 64) and s0.shape == (0,)
    with pytest.raises(ValueError, match="K must be > 0"):
        fused_dynamic_quant_int8(torch.empty((4, 0), dtype=torch.bfloat16, device="cuda"))


@requires_cuda
def test_dynamic_quant_views_aliasing_stream_graph():
    torch.manual_seed(7)
    # Strided non-contiguous, misaligned (1-elem shifted), and negative views
    base = torch.randn((16, 130), dtype=torch.bfloat16, device="cuda")
    x_misaligned = base[::2, 1:129]  # shifted by 2 bytes -> unaligned!
    q, s = fused_dynamic_quant_int8(x_misaligned)
    q_ref, s_ref = _ref_dynamic_quant(x_misaligned)
    torch.testing.assert_close(s, s_ref, rtol=1e-5, atol=1e-7)
    assert int((q.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item()) <= 1

    x_neg = base[:8, :64].neg()
    qn, sn = fused_dynamic_quant_int8(x_neg)
    qn_ref, sn_ref = _ref_dynamic_quant(x_neg)
    torch.testing.assert_close(sn, sn_ref, rtol=1e-5, atol=1e-7)
    assert int((qn.to(torch.int16) - qn_ref.to(torch.int16)).abs().max().item()) <= 1

    # Aliasing / overlap rejection
    raw = torch.empty((16, 64), dtype=torch.bfloat16, device="cuda")
    raw_i8_alias = raw.view(torch.int8)[:, :64]
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        fused_dynamic_quant_int8(raw, out_q=raw_i8_alias)

    buf_f32 = torch.empty((64,), dtype=torch.float32, device="cuda")
    q_from_buf = buf_f32.view(torch.int8).reshape(4, 64)
    s_from_buf = buf_f32[:4]
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        fused_dynamic_quant_int8(
            torch.randn((4, 64), dtype=torch.bfloat16, device="cuda"),
            out_q=q_from_buf,
            out_scale=s_from_buf,
        )

    # Non-default CUDA stream
    stream = torch.cuda.Stream()
    x_s = torch.randn((32, 3072), dtype=torch.bfloat16, device="cuda")
    with torch.cuda.stream(stream):
        qs, ss = fused_dynamic_quant_int8(x_s)
    stream.synchronize()
    qs_ref, ss_ref = _ref_dynamic_quant(x_s)
    torch.testing.assert_close(ss, ss_ref, rtol=1e-5, atol=1e-7)
    assert int((qs.to(torch.int16) - qs_ref.to(torch.int16)).abs().max().item()) <= 1

    # CUDA Graph capture + replay
    x_g = torch.randn((64, 3072), dtype=torch.bfloat16, device="cuda")
    out_q_g = torch.empty((64, 3072), dtype=torch.int8, device="cuda")
    out_s_g = torch.empty((64,), dtype=torch.float32, device="cuda")
    # Warmup on capture stream
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        fused_dynamic_quant_int8(x_g, out_q=out_q_g, out_scale=out_s_g)
    torch.cuda.current_stream().wait_stream(cap_stream)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_dynamic_quant_int8(x_g, out_q=out_q_g, out_scale=out_s_g)

    x_g.copy_(torch.randn((64, 3072), dtype=torch.bfloat16, device="cuda") * 3.0)
    g.replay()
    torch.cuda.synchronize()
    q_exp, s_exp = fused_dynamic_quant_int8(x_g)
    assert torch.equal(out_q_g, q_exp)
    assert torch.equal(out_s_g, s_exp)


# =============================================================================
# 3. Kernel 2: fused_adaln_dynamic_quant_int8
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cond_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize("cond_mode", ["B_H", "B_1_H", "B_S_H"])
@pytest.mark.parametrize("H", [256, 3072, 129])
def test_adaln_dynamic_quant_parity(x_dtype, cond_dtype, norm_type, cond_mode, H):
    torch.manual_seed(123 + H)
    B, S = 2, 19
    x = torch.randn((B, S, H), dtype=x_dtype, device="cuda") * 2.0 + 0.5
    if cond_mode == "B_H":
        sc_shape = (B, H)
    elif cond_mode == "B_1_H":
        sc_shape = (B, 1, H)
    else:
        sc_shape = (B, S, H)
    scale = (torch.randn(sc_shape, dtype=torch.float32, device="cuda") * 0.2).to(cond_dtype)
    shift = (torch.randn(sc_shape, dtype=torch.float32, device="cuda") * 0.2).to(cond_dtype)
    weight = (torch.randn((H,), dtype=torch.float32, device="cuda") * 0.1 + 1.0).to(cond_dtype) if (H == 129) else None

    q, row_scale = fused_adaln_dynamic_quant_int8(
        x, scale, shift, eps=1e-6, weight=weight, norm_type=norm_type
    )
    q_ref, rs_ref = _ref_adaln_dynamic_quant(
        x, scale, shift, eps=1e-6, weight=weight, norm_type=norm_type
    )

    assert q.shape == (B, S, H) and q.dtype == torch.int8
    assert row_scale.shape == (B, S) and row_scale.dtype == torch.float32
    torch.testing.assert_close(row_scale, rs_ref, rtol=1e-4, atol=1e-6)
    max_q_diff = int((q.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item())
    assert max_q_diff <= 1


@requires_cuda
def test_adaln_dynamic_quant_edge_cases_and_graph():
    # Constant row (zero variance) + mixed cond shapes + SmoothQuant inv_smooth_scale
    B, S, H = 2, 8, 3072
    x = torch.full((B, S, H), 3.5, dtype=torch.bfloat16, device="cuda")
    scale = torch.randn((B, H), dtype=torch.float32, device="cuda") * 0.1
    shift = torch.randn((B, S, H), dtype=torch.float32, device="cuda") * 0.1
    inv_sm = torch.rand((H,), dtype=torch.float32, device="cuda") + 0.5

    q, rs = fused_adaln_dynamic_quant_int8(x, scale, shift, eps=1e-6, inv_smooth_scale=inv_sm)
    q_ref, rs_ref = _ref_adaln_dynamic_quant(x, scale, shift, eps=1e-6, inv_smooth_scale=inv_sm)
    torch.testing.assert_close(rs, rs_ref, rtol=1e-4, atol=1e-6)
    assert int((q.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item()) <= 1

    # Aliasing rejection (contiguous 3D view sharing storage with x)
    raw = torch.randn((1, 8, 64), dtype=torch.bfloat16, device="cuda")
    sc = torch.zeros((1, 64), dtype=torch.bfloat16, device="cuda")
    sh = torch.zeros((1, 64), dtype=torch.bfloat16, device="cuda")
    alias_3d = raw.view(torch.int8).reshape(-1)[: 1 * 8 * 64].view(1, 8, 64)
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        fused_adaln_dynamic_quant_int8(raw, sc, sh, out_q=alias_3d)

    # CUDA Graph capture + replay
    xg = torch.randn((1, 64, 3072), dtype=torch.bfloat16, device="cuda")
    scg = torch.randn((1, 3072), dtype=torch.float32, device="cuda") * 0.1
    shg = torch.randn((1, 3072), dtype=torch.float32, device="cuda") * 0.1
    oq = torch.empty((1, 64, 3072), dtype=torch.int8, device="cuda")
    os_ = torch.empty((1, 64), dtype=torch.float32, device="cuda")

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fused_adaln_dynamic_quant_int8(xg, scg, shg, out_q=oq, out_scale=os_)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_adaln_dynamic_quant_int8(xg, scg, shg, out_q=oq, out_scale=os_)

    xg.copy_(torch.randn_like(xg))
    g.replay()
    torch.cuda.synchronize()
    q_exp, s_exp = fused_adaln_dynamic_quant_int8(xg, scg, shg)
    assert torch.equal(oq, q_exp)
    assert torch.equal(os_, s_exp)


# =============================================================================
# 4. Kernel 3: fused_int32_dequant_epilogue
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("N", [16, 3072, 13, 129])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("gate_mode", [None, "B_N", "B_1_N", "B_S_N"])
@pytest.mark.parametrize("use_residual", [False, True])
def test_dequant_epilogue_parity(out_dtype, N, use_bias, gate_mode, use_residual):
    torch.manual_seed(777 + N)
    B, S = 2, 17
    c_int32 = torch.randint(-50000, 50000, (B, S, N), dtype=torch.int32, device="cuda")
    row_scale = torch.rand((B, S), dtype=torch.float32, device="cuda") * 0.02 + 1e-4
    col_scale = torch.rand((N,), dtype=torch.float32, device="cuda") * 0.02 + 1e-4
    bias = (torch.randn((N,), dtype=torch.float32, device="cuda") * 0.1).to(out_dtype) if use_bias else None

    gate = None
    if gate_mode == "B_N":
        gate = torch.randn((B, N), dtype=torch.float32, device="cuda") * 0.5
    elif gate_mode == "B_1_N":
        gate = torch.randn((B, 1, N), dtype=out_dtype, device="cuda") * 0.5
    elif gate_mode == "B_S_N":
        gate = torch.randn((B, S, N), dtype=torch.float32, device="cuda") * 0.5

    residual = torch.randn((B, S, N), dtype=out_dtype, device="cuda") if use_residual else None

    out = fused_int32_dequant_epilogue(
        c_int32, row_scale, col_scale,
        bias=bias, gate=gate, residual=residual, out_dtype=out_dtype,
    )
    ref = _ref_dequant_epilogue(
        c_int32, row_scale, col_scale,
        bias=bias, gate=gate, residual=residual, out_dtype=out_dtype,
    )

    assert out.dtype == out_dtype and out.shape == (B, S, N)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    assert _cos_sim(out, ref) > 0.99999


@requires_cuda
def test_dequant_epilogue_inplace_aliasing_stream_graph():
    torch.manual_seed(99)
    M, N = 32, 3072
    c = torch.randint(-10000, 10000, (M, N), dtype=torch.int32, device="cuda")
    rs = torch.rand((M,), dtype=torch.float32, device="cuda") * 0.01
    cs = torch.rand((N,), dtype=torch.float32, device="cuda") * 0.01
    bias = torch.randn((N,), dtype=torch.bfloat16, device="cuda") * 0.1
    gate = torch.randn((1, N), dtype=torch.float32, device="cuda") * 0.5
    res = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")

    # Exact in-place out=residual is allowed and matches out-of-place
    expected = fused_int32_dequant_epilogue(c, rs, cs, bias=bias, gate=gate, residual=res, out_dtype=torch.bfloat16)
    res_inplace = res.clone()
    fused_int32_dequant_epilogue(c, rs, cs, bias=bias, gate=gate, residual=res_inplace, out_dtype=torch.bfloat16, out=res_inplace)
    assert torch.equal(res_inplace, expected)

    # Partial overlap with residual must be rejected
    big = torch.randn((M + 1, N), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        fused_int32_dequant_epilogue(
            c, rs, cs, residual=big[:M], out_dtype=torch.bfloat16, out=big[1 : M + 1]
        )

    # Overlap with c_int32 must be rejected
    out_alias_c = c.view(torch.bfloat16)[:, :N]
    with pytest.raises(ValueError, match="Aliased/overlapping"):
        fused_int32_dequant_epilogue(c, rs, cs, out_dtype=torch.bfloat16, out=out_alias_c)

    # Non-default stream + CUDA Graph capture/replay
    out_g = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fused_int32_dequant_epilogue(c, rs, cs, bias=bias, gate=gate, residual=res, out_dtype=torch.bfloat16, out=out_g)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_int32_dequant_epilogue(c, rs, cs, bias=bias, gate=gate, residual=res, out_dtype=torch.bfloat16, out=out_g)
    c.copy_(torch.randint(-10000, 10000, (M, N), dtype=torch.int32, device="cuda"))
    g.replay()
    torch.cuda.synchronize()
    ref_g = fused_int32_dequant_epilogue(c, rs, cs, bias=bias, gate=gate, residual=res, out_dtype=torch.bfloat16)
    assert torch.equal(out_g, ref_g)


# =============================================================================
# 5. PPUInt8Linear, SmoothQuant, Fallbacks, QKV Reuse, CUDA Graph
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M,K,N", [
    (64, 3072, 3072),
    (64, 3072, 14336),
    (64, 14336, 3072),
    (1, 256, 256),    # M <= 16 padded _int_mm
    (8, 256, 256),    # M <= 16 padded _int_mm
    (16, 256, 256),   # M == 16 boundary
    (17, 256, 256),   # M == 17 direct _int_mm
    (32, 13, 29),     # odd K & N fallback
    (32, 64, 12),     # odd N fallback
    (32, 12, 64),     # odd K fallback
    (0, 256, 256),    # empty batch
])
def test_ppu_int8_linear_parity_and_fallbacks(dtype, M, K, N):
    torch.manual_seed(2026 + M + K + N)
    lin = nn.Linear(K, N, bias=True, device="cuda", dtype=dtype)
    with torch.no_grad():
        lin.weight.normal_(0.0, 0.02)
        lin.bias.normal_(0.0, 0.01)

    q_lin = PPUInt8Linear.from_linear(lin)
    # Verify ~2x HBM weight reduction on realistic shapes
    if K >= 256 and N >= 256:
        bf16_bytes = lin.weight.numel() * lin.weight.element_size()
        assert q_lin.weight_bytes < 0.55 * bf16_bytes

    x = torch.randn((M, K), dtype=dtype, device="cuda")
    y_ref = lin(x)
    y_int8 = q_lin(x)
    assert y_int8.shape == y_ref.shape and y_int8.dtype == dtype
    if M > 0:
        assert _cos_sim(y_int8, y_ref) >= 0.999


@requires_cuda
def test_ppu_int8_linear_smoothquant_and_qkv_reuse():
    torch.manual_seed(314)
    B, S, K, N = 2, 64, 512, 512
    lin = nn.Linear(K, N, bias=True, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.normal_(0.0, 0.02)
        lin.bias.normal_(0.0, 0.01)

    # Create outlier-heavy activation channels (classic DiT/LLM SmoothQuant scenario)
    x = torch.randn((B, S, K), dtype=torch.bfloat16, device="cuda") * 0.5
    x[..., :8] *= 40.0  # 8 outlier channels

    act_absmax = x.abs().amax(dim=(0, 1))
    s_scale = compute_smoothquant_scale(act_absmax, lin.weight, alpha=0.5)

    q_plain = PPUInt8Linear.from_linear(lin)
    q_smooth = PPUInt8Linear.from_linear(lin, smooth_scale=s_scale)

    y_ref = lin(x)
    y_plain = q_plain(x)
    y_smooth = q_smooth(x)

    cos_plain = _cos_sim(y_plain, y_ref)
    cos_smooth = _cos_sim(y_smooth, y_ref)
    assert cos_smooth >= 0.9995
    assert cos_smooth >= cos_plain  # SmoothQuant improves or matches accuracy on outlier activations

    # Verify dequantize_weight() reverses smooth_scale accurately
    w_deq = q_smooth.dequantize_weight(torch.bfloat16)
    assert _cos_sim(w_deq, lin.weight) >= 0.999

    # Verify SmoothQuant invariance even on odd K/N fallback
    lin_odd = nn.Linear(37, 29, bias=True, device="cuda", dtype=torch.bfloat16)
    s_odd = torch.rand((37,), dtype=torch.float32, device="cuda") * 3.0 + 0.5
    q_odd = PPUInt8Linear.from_linear(lin_odd, smooth_scale=s_odd)
    x_odd = torch.randn((24, 37), dtype=torch.bfloat16, device="cuda")
    assert _cos_sim(q_odd(x_odd), lin_odd(x_odd)) >= 0.999

    # Verify quantize-once QKV reuse from fused_adaln_dynamic_quant_int8 + gated residual on o_proj
    wq = PPUInt8Linear.from_linear(nn.Linear(K, K, device="cuda", dtype=torch.bfloat16))
    wk = PPUInt8Linear.from_linear(nn.Linear(K, K, device="cuda", dtype=torch.bfloat16))
    wv = PPUInt8Linear.from_linear(nn.Linear(K, K, device="cuda", dtype=torch.bfloat16))
    wo = PPUInt8Linear.from_linear(nn.Linear(K, K, device="cuda", dtype=torch.bfloat16))

    sc = torch.randn((B, K), dtype=torch.float32, device="cuda") * 0.1
    sh = torch.randn((B, K), dtype=torch.float32, device="cuda") * 0.1
    gate = torch.randn((B, K), dtype=torch.float32, device="cuda") * 0.5

    h_q, h_s = fused_adaln_dynamic_quant_int8(x, sc, sh)
    q_fused = wq.forward_quantized(h_q, h_s, out_dtype=torch.bfloat16)
    k_fused = wk.forward_quantized(h_q, h_s, out_dtype=torch.bfloat16)
    v_fused = wv.forward_quantized(h_q, h_s, out_dtype=torch.bfloat16)

    # Compare against explicit LayerNorm+AdaLN -> PPUInt8Linear.forward
    xf = x.float()
    xh = (xf - xf.mean(-1, keepdim=True)) * torch.rsqrt((xf - xf.mean(-1, keepdim=True)).pow(2).mean(-1, keepdim=True) + 1e-6)
    h_bf16 = (xh * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)).to(torch.bfloat16)
    assert _cos_sim(q_fused, wq(h_bf16)) >= 0.9999
    assert _cos_sim(k_fused, wk(h_bf16)) >= 0.9999
    assert _cos_sim(v_fused, wv(h_bf16)) >= 0.9999

    # Gated residual epilogue parity
    y_fused_res = wo(q_fused, gate=gate, residual=x)
    y_ref_res = (x.float() + gate.unsqueeze(1) * wo(q_fused).float()).to(torch.bfloat16)
    torch.testing.assert_close(y_fused_res, y_ref_res, rtol=1e-2, atol=1e-2)


@requires_cuda
def test_ppu_int8_linear_cuda_graph():
    torch.manual_seed(55)
    lin = nn.Linear(1024, 1024, bias=True, device="cuda", dtype=torch.bfloat16)
    q_lin = PPUInt8Linear.from_linear(lin)
    x = torch.randn((64, 1024), dtype=torch.bfloat16, device="cuda")
    gate = torch.randn((1, 1024), dtype=torch.float32, device="cuda") * 0.3
    res = torch.randn((64, 1024), dtype=torch.bfloat16, device="cuda")

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = q_lin(x, gate=gate, residual=res)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_g = q_lin(x, gate=gate, residual=res)

    x.copy_(torch.randn_like(x))
    res.copy_(torch.randn_like(res))
    g.replay()
    torch.cuda.synchronize()
    y_eager = q_lin(x, gate=gate, residual=res)
    assert torch.equal(y_g, y_eager)


# =============================================================================
# 6. Reversible DiT / Wan2.2 Hook Tests
# =============================================================================
class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)

    _zw810e_canonical_wan22_rmsnorm_forward = forward


class _MiniSelfAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = _MiniRMSNorm(dim)
        self.norm_k = _MiniRMSNorm(dim)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        c = cos.unsqueeze(-2).float()
        s = sin.unsqueeze(-2).float()
        a, b = xf[..., 0::2], xf[..., 1::2]
        return torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2).to(x.dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, S, H = x.shape
        D = H // self.num_heads
        q = self._apply_rope(self.norm_q(self.q(x)).view(B, S, self.num_heads, D), cos, sin)
        k = self._apply_rope(self.norm_k(self.k(x)).view(B, S, self.num_heads, D), cos, sin)
        v = self.v(x).view(B, S, self.num_heads, D)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.o(out.transpose(1, 2).contiguous().view(B, S, H))

    _zw810e_canonical_wan22_self_attn_forward = forward


class _MiniCrossAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = _MiniRMSNorm(dim)
        self.norm_k = _MiniRMSNorm(dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, S, H = x.shape
        S_ctx = context.shape[1]
        D = H // self.num_heads
        q = self.norm_q(self.q(x)).view(B, S, self.num_heads, D).transpose(1, 2)
        k = self.norm_k(self.k(context)).view(B, S_ctx, self.num_heads, D).transpose(1, 2)
        v = self.v(context).view(B, S_ctx, self.num_heads, D).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, S, H)
        return self.o(out)

    _zw810e_canonical_wan22_cross_attn_forward = forward


class _MiniWanBlock(nn.Module):
    _zw810e_canonical_wan22_block = True

    def __init__(self, dim: int, ffn_dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=True)
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) * 0.02)
        self.self_attn = _MiniSelfAttn(dim, num_heads)
        self.cross_attn = _MiniCrossAttn(dim, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )

    def forward(self, x: torch.Tensor, e: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        mod = self.modulation.float() + e.float()
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [t.squeeze(1) for t in mod.chunk(6, dim=1)]
        h1 = (self.norm1(x.float()) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)).to(x.dtype)
        x = (x.float() + self.self_attn(h1, cos, sin).float() * gate_msa.unsqueeze(1)).to(x.dtype)
        x = x + self.cross_attn(self.norm3(x), context)
        h2 = (self.norm2(x.float()) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)).to(x.dtype)
        x = (x.float() + self.ffn(h2).float() * gate_mlp.unsqueeze(1)).to(x.dtype)
        return x

    _zw810e_canonical_wan22_forward = forward


class _MiniWanModel(nn.Module):
    def __init__(self, num_layers: int = 2, dim: int = 256, ffn_dim: int = 512, num_heads: int = 4):
        super().__init__()
        self.patch_embedding = nn.Linear(16, dim)
        self.time_embedding = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.text_embedding = nn.Sequential(nn.Linear(128, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([_MiniWanBlock(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.head = nn.Linear(dim, 16)

    def forward(self, x, t_emb, txt, cos, sin):
        h = self.patch_embedding(x)
        e = self.time_projection(self.time_embedding(t_emb)).unflatten(1, (6, -1))
        ctx = self.text_embedding(txt)
        for blk in self.blocks:
            h = blk(h, e, cos, sin, ctx)
        return self.head(h)


@requires_cuda
@pytest.mark.parametrize("store_originals", ["cpu", "device", "none"])
def test_reversible_dit_int8_hook(store_originals):
    torch.manual_seed(404)
    model = _MiniWanModel(num_layers=2, dim=256, ffn_dim=512, num_heads=4).to("cuda", dtype=torch.bfloat16)
    model.eval()

    x = torch.randn((1, 32, 16), dtype=torch.bfloat16, device="cuda")
    t_emb = torch.randn((1, 64), dtype=torch.bfloat16, device="cuda")
    txt = torch.randn((1, 20, 128), dtype=torch.bfloat16, device="cuda")
    angles = torch.randn((32, 32), dtype=torch.float32, device="cuda")
    cos, sin = torch.cos(angles).to(torch.bfloat16), torch.sin(angles).to(torch.bfloat16)

    with torch.no_grad():
        y_bf16 = model(x, t_emb, txt, cos, sin)

    assert not is_dit_int8_enabled(model)
    info = enable_dit_int8_inference(model, store_originals=store_originals, fuse_blocks=True)
    assert is_dit_int8_enabled(model)
    assert info["replaced_count"] == 2 * 10  # 2 blocks * (4 self_attn + 4 cross_attn + 2 ffn)
    assert info["fused_blocks_count"] == 2
    assert isinstance(model.patch_embedding, nn.Linear)
    assert isinstance(model.time_embedding[0], nn.Linear)
    assert isinstance(model.time_projection[1], nn.Linear)
    assert isinstance(model.text_embedding[0], nn.Linear)
    assert isinstance(model.head, nn.Linear)
    assert isinstance(model.blocks[0].self_attn.q, PPUInt8Linear)
    assert isinstance(model.blocks[0].ffn[0], PPUInt8Linear)

    # Idempotent double-enable
    info2 = enable_dit_int8_inference(model, store_originals=store_originals, fuse_blocks=True)
    assert info2["already_enabled"] is True

    with torch.no_grad():
        y_int8 = model(x, t_emb, txt, cos, sin)
    assert _cos_sim(y_int8, y_bf16) >= 0.995

    # Reversible restore
    rinfo = restore_dit_int8_inference(model)
    assert rinfo["was_enabled"] is True
    assert rinfo["restored_count"] == 20
    assert rinfo["unfused_blocks_count"] == 2
    assert not is_dit_int8_enabled(model)
    assert isinstance(model.blocks[0].self_attn.q, nn.Linear)

    with torch.no_grad():
        y_restored = model(x, t_emb, txt, cos, sin)
    if store_originals in ("cpu", "device"):
        assert torch.equal(y_restored, y_bf16)
    else:
        assert _cos_sim(y_restored, y_bf16) >= 0.999


# =============================================================================
# 7. QA Regression Tests (Findings 1-6)
# =============================================================================
@requires_cuda
def test_regression_block_fusion_strictness():
    """Finding 1: Upstream Wan2.2 signature, 4-op FFN, affine LayerNorm, and hooks must NOT be fused."""
    torch.manual_seed(111)
    dim, ffn_dim, num_heads = 128, 256, 4

    # (a) Upstream Wan2.2 signature (x, e, seq_lens, grid_sizes, freqs, context, context_lens)
    class _UpstreamSigWanBlock(_MiniWanBlock):
        def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens=None):
            cos, sin = freqs
            return super().forward(x, e, cos, sin, context)

    up_model = nn.Module()
    up_model.block = _UpstreamSigWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    x = torch.randn((1, 32, dim), dtype=torch.bfloat16, device="cuda")
    e = torch.randn((1, 6, dim), dtype=torch.bfloat16, device="cuda")
    ctx = torch.randn((1, 16, dim), dtype=torch.bfloat16, device="cuda")
    ang = torch.randn((32, dim // num_heads // 2), dtype=torch.float32, device="cuda")
    cos, sin = torch.cos(ang).to(torch.bfloat16), torch.sin(ang).to(torch.bfloat16)

    with torch.no_grad():
        y_ref = up_model.block(x, e, torch.tensor([32]), None, (cos, sin), ctx, None)
    info = enable_dit_int8_inference(up_model, fuse_blocks=True)
    assert info["fused_blocks_count"] == 0
    assert info["replaced_count"] == 10
    with torch.no_grad():
        y_q = up_model.block(x, e, torch.tensor([32]), None, (cos, sin), ctx, None)
    assert _cos_sim(y_q, y_ref) >= 0.998

    # (b) 4-module FFN must NOT be fused (4th module must still execute!)
    class _Scale2(nn.Module):
        def forward(self, t):
            return t * 3.0 + 1.5

    m4 = nn.Module()
    m4.block = _MiniWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    m4.block.ffn = nn.Sequential(
        m4.block.ffn[0], m4.block.ffn[1], m4.block.ffn[2], _Scale2()
    )
    with torch.no_grad():
        y4_ref = m4.block(x, e, cos, sin, ctx)
    info4 = enable_dit_int8_inference(m4, fuse_blocks=True)
    assert info4["fused_blocks_count"] == 0
    with torch.no_grad():
        y4_q = m4.block(x, e, cos, sin, ctx)
    assert _cos_sim(y4_q, y4_ref) >= 0.998

    # (c) Affine LayerNorm on norm1/norm2 must NOT be fused
    m_aff = nn.Module()
    m_aff.block = _MiniWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    m_aff.block.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=True).to("cuda", dtype=torch.float32)
    with torch.no_grad():
        m_aff.block.norm1.weight.fill_(2.5)
        m_aff.block.norm1.bias.fill_(-1.25)
        y_aff_ref = m_aff.block(x, e, cos, sin, ctx)
    info_aff = enable_dit_int8_inference(m_aff, fuse_blocks=True)
    assert info_aff["fused_blocks_count"] == 0
    with torch.no_grad():
        y_aff_q = m_aff.block(x, e, cos, sin, ctx)
    assert _cos_sim(y_aff_q, y_aff_ref) >= 0.998

    # (d) Block with forward hook on ffn must NOT be fused
    m_hook = nn.Module()
    m_hook.block = _MiniWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    hook_calls = []
    m_hook.block.ffn.register_forward_hook(lambda mod, inp, out: hook_calls.append(1))
    info_hook = enable_dit_int8_inference(m_hook, fuse_blocks=True)
    assert info_hook["fused_blocks_count"] == 0
    with torch.no_grad():
        _ = m_hook.block(x, e, cos, sin, ctx)
    assert len(hook_calls) == 1


@requires_cuda
def test_regression_atomicity_shared_alias_and_subclass():
    """Finding 2: Two-phase atomicity rollback, shared-module alias safety, and nn.Linear subclass preservation."""
    # (a) Partial failure rolls back with zero mutation
    m = nn.Sequential(
        nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16),
        nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16),
    )
    orig0 = m[0]
    orig1 = m[1]
    bad_scale = torch.zeros((64,), dtype=torch.float32, device="cuda")  # invalid zero scale on layer 1!
    with pytest.raises(ValueError, match="strictly positive and finite"):
        enable_dit_int8_inference(m, smooth_scales={"1": bad_scale})
    assert not is_dit_int8_enabled(m)
    assert m[0] is orig0 and m[1] is orig1
    assert m[0].weight.is_cuda and m[1].weight.is_cuda
    assert restore_dit_int8_inference(m)["was_enabled"] is False

    # (b) Shared alias: both converted -> single shared PPUInt8Linear, identity preserved on restore
    class _SharedBoth(nn.Module):
        def __init__(self):
            super().__init__()
            shared = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self.a = shared
            self.b = shared

    ms = _SharedBoth()
    orig_shared = ms.a
    info_s = enable_dit_int8_inference(ms, store_originals="cpu")
    assert info_s["unique_replaced_count"] == 1
    assert info_s["replaced_count"] == 2
    assert isinstance(ms.a, PPUInt8Linear) and ms.a is ms.b
    x = torch.randn((32, 64), dtype=torch.bfloat16, device="cuda")
    assert torch.equal(ms.a(x), ms.b(x))
    rinfo_s = restore_dit_int8_inference(ms)
    assert rinfo_s["unique_restored_count"] == 1 and rinfo_s["restored_count"] == 2
    assert ms.a is orig_shared and ms.b is orig_shared and ms.a.weight.is_cuda

    # (c) Shared alias where one path is skipped -> NEITHER converted & stays on CUDA
    class _SharedOneSkipped(nn.Module):
        def __init__(self):
            super().__init__()
            shared = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self.proj = shared
            self.head = shared  # matched by default skip_modules

    msk = _SharedOneSkipped()
    orig_sk = msk.proj
    info_sk = enable_dit_int8_inference(msk, store_originals="cpu")
    assert info_sk["replaced_count"] == 0
    assert msk.proj is orig_sk and msk.head is orig_sk
    assert msk.head.weight.is_cuda
    _ = msk.head(x)  # Must succeed on GPU!

    # (d) nn.Linear subclass preservation
    class _CustomLinear(nn.Linear):
        def forward(self, inp):
            return super().forward(inp) * 2.0 + 5.0

    class _SubModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.plain = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self.custom = _CustomLinear(64, 64, device="cuda", dtype=torch.bfloat16)

    msub = _SubModel()
    y_sub_ref = msub.custom(x)
    info_sub = enable_dit_int8_inference(msub)
    assert isinstance(msub.plain, PPUInt8Linear)
    assert type(msub.custom) is _CustomLinear
    assert torch.equal(msub.custom(x), y_sub_ref)


@requires_cuda
def test_regression_int32_large_k_no_overflow():
    """Finding 3: K = 134144 > INT32_MAX // (127*127) must NOT overflow int32."""
    K, N = 134144, 8
    lin = nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    q_lin = PPUInt8Linear.from_linear(lin)
    x = torch.ones((1, K), dtype=torch.bfloat16, device="cuda")
    y = q_lin(x)
    assert y.shape == (1, N) and y.dtype == torch.bfloat16
    assert float(y.min().item()) > 130000.0
    torch.testing.assert_close(y.float(), torch.full((1, N), float(K), device="cuda"), rtol=1e-2, atol=1e-2)


@requires_cuda
@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize("H", [256, 129])
def test_regression_extreme_values_dequant_invalid_scales_and_rounding(norm_type, H):
    """Finding 4: +-1e20 AdaLN norm, (2**30)*1e36*1e-8 dequant, invalid scale rejection, ties-to-even rounding."""
    # (a) Alternating +-1e20 BF16 in AdaLN dynamic quant must NOT overflow v*v to Inf / collapse to 0
    vals = torch.tensor([1e20, -1e20] * (H // 2) + ([1e20] if H % 2 else []), dtype=torch.bfloat16, device="cuda")
    x = vals.view(1, 1, H).expand(1, 4, H).contiguous()
    sc = torch.zeros((1, H), dtype=torch.float32, device="cuda")
    sh = torch.zeros((1, H), dtype=torch.float32, device="cuda")
    q, rs = fused_adaln_dynamic_quant_int8(x, sc, sh, eps=1e-6, norm_type=norm_type)
    deq = q.float() * rs.unsqueeze(-1)
    assert torch.isfinite(deq).all()
    assert float(deq.abs().mean().item()) > 0.9  # ~1.0, NOT collapsed to 0!

    # (b) Dequantization intermediate overflow: (2**30) * 1e36 * 1e-8 = ~1.0737e37 (finite in BF16!)
    if H == 256 and norm_type == "layernorm":
        c = torch.full((2, 16), 1 << 30, dtype=torch.int32, device="cuda")
        r_s = torch.full((2,), 1e36, dtype=torch.float32, device="cuda")
        c_s = torch.full((16,), 1e-8, dtype=torch.float32, device="cuda")
        out = fused_int32_dequant_epilogue(c, r_s, c_s, out_dtype=torch.bfloat16)
        assert torch.isfinite(out).all()
        expected = torch.full((2, 16), float((1 << 30) * 1e28), dtype=torch.bfloat16, device="cuda")
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=0.0)

        # (c) Exact IEEE ties-to-even rounding (11.5 -> 12, 12.5 -> 12, 13.5 -> 14, -11.5 -> -12)
        # Construct row with absmax = 127.0 -> scale = 1.0 exact, and non-power-of-two scale = 127/127 or 3.0!
        # Use absmax = 127.0 * 3.0 = 381.0 -> scale = 3.0 exact; 34.5 / 3.0 = 11.5 -> MUST round to 12!
        # Also test non-exact-binary scale = 1.0 / 127.0 * 127.0 and scale = 7.0/127.0!
        row_t = torch.tensor(
            [381.0, 34.5, 37.5, 40.5, -34.5, -37.5, 0.0, 1.5] + [0.0] * 8,
            dtype=torch.float16,
            device="cuda",
        ).unsqueeze(0)
        qt, st = fused_dynamic_quant_int8(row_t)
        qt_ref, st_ref = _ref_dynamic_quant(row_t)
        assert torch.equal(qt, qt_ref)
        assert int(qt[0, 1].item()) == 12   # 11.5 -> 12 (even)
        assert int(qt[0, 2].item()) == 12   # 12.5 -> 12 (even)
        assert int(qt[0, 3].item()) == 14   # 13.5 -> 14 (even)
        assert int(qt[0, 4].item()) == -12  # -11.5 -> -12 (even)

        # Documented non-power-of-two scale tie case where reciprocal (1/s) differed from exact div (v/s):
        # absmax = 127.0 * (1/127) vs absmax = 11.0 (scale = 11/127); test exact match vs torch.round(x / scale)
        row_nt = torch.tensor(
            [11.0] + [11.0 * (k + 0.5) / 127.0 for k in range(15)],
            dtype=torch.bfloat16,
            device="cuda",
        ).unsqueeze(0)
        qnt, snt = fused_dynamic_quant_int8(row_nt)
        qnt_ref, snt_ref = _ref_dynamic_quant(row_nt)
        assert torch.equal(qnt, qnt_ref)

        # (d) Invalid scales: sync-free default signals NaN row_scale on-device; validate_scale=True raises ValueError;
        #     setup-time from_linear and compute_smoothquant_scale always raise ValueError.
        x_ok = torch.randn((4, 16), dtype=torch.bfloat16, device="cuda")
        sc_ok = torch.zeros((1, 16), dtype=torch.bfloat16, device="cuda")
        lin_ok = nn.Linear(16, 16, device="cuda", dtype=torch.bfloat16)
        for bad_val in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
            bad_s = torch.full((16,), bad_val, dtype=torch.float32, device="cuda")
            _, rs_bad1 = fused_dynamic_quant_int8(x_ok, inv_smooth_scale=bad_s)
            assert torch.isnan(rs_bad1).all()
            _, rs_bad2 = fused_adaln_dynamic_quant_int8(x_ok.unsqueeze(0), sc_ok, sc_ok, inv_smooth_scale=bad_s)
            assert torch.isnan(rs_bad2).all()
            with pytest.raises(ValueError, match="strictly positive and finite"):
                fused_dynamic_quant_int8(x_ok, inv_smooth_scale=bad_s, validate_scale=True)
            with pytest.raises(ValueError, match="strictly positive and finite"):
                fused_adaln_dynamic_quant_int8(x_ok.unsqueeze(0), sc_ok, sc_ok, inv_smooth_scale=bad_s, validate_scale=True)
            with pytest.raises(ValueError, match="strictly positive and finite"):
                PPUInt8Linear.from_linear(lin_ok, smooth_scale=bad_s)
        for bad_act in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                compute_smoothquant_scale(
                    torch.full((16,), bad_act, dtype=torch.float32, device="cuda"),
                    lin_ok.weight,
                )


@requires_cuda
def test_regression_shapes_dtypes_gate_broadcast_and_singleton_stride():
    """Finding 5: 1D odd SmoothQuant, Linear(0,8)/(8,0), .half() scale preservation, [3,N] gate, (1,N) stride (0,1)."""
    # (a) 1D odd-width input with SmoothQuant returns [N], NOT [1, N]
    lin_odd = nn.Linear(37, 29, bias=True, device="cuda", dtype=torch.bfloat16)
    sm_odd = torch.rand((37,), dtype=torch.float32, device="cuda") + 0.5
    q_odd = PPUInt8Linear.from_linear(lin_odd, smooth_scale=sm_odd)
    x_1d = torch.randn((37,), dtype=torch.bfloat16, device="cuda")
    y_1d = q_odd(x_1d)
    assert y_1d.shape == (29,)
    assert _cos_sim(y_1d, lin_odd(x_1d)) >= 0.999

    # (b) Zero-sized Linear(0, 8) and Linear(8, 0)
    lin_0_8 = nn.Linear(0, 8, bias=True, device="cuda", dtype=torch.bfloat16)
    q_0_8 = PPUInt8Linear.from_linear(lin_0_8)
    y_0_8 = q_0_8(torch.empty((4, 0), dtype=torch.bfloat16, device="cuda"))
    assert y_0_8.shape == (4, 8)
    torch.testing.assert_close(y_0_8, lin_0_8.bias.unsqueeze(0).expand(4, 8))

    lin_8_0 = nn.Linear(8, 0, bias=True, device="cuda", dtype=torch.bfloat16)
    q_8_0 = PPUInt8Linear.from_linear(lin_8_0)
    y_8_0 = q_8_0(torch.randn((4, 8), dtype=torch.bfloat16, device="cuda"))
    assert y_8_0.shape == (4, 0)

    # (c) .to(torch.float16) / .half() preserves FP32 col_scale & inv_smooth_scale (even 1e-8!)
    lin_tiny = nn.Linear(64, 64, bias=True, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        lin_tiny.weight.zero_()  # forces col_scale == 1e-8 (underflows to 0.0 in FP16!)
    sm_tiny = torch.full((64,), 1e8, dtype=torch.float32, device="cuda")  # inv_smooth == 1e-8!
    q_tiny = PPUInt8Linear.from_linear(lin_tiny, smooth_scale=sm_tiny)
    q_tiny.half()
    assert q_tiny.col_scale.dtype == torch.float32
    assert q_tiny.inv_smooth_scale.dtype == torch.float32
    torch.testing.assert_close(q_tiny.col_scale, torch.full((64,), 1e-8, dtype=torch.float32, device="cuda"))
    torch.testing.assert_close(q_tiny.inv_smooth_scale, torch.full((64,), 1e-8, dtype=torch.float32, device="cuda"))
    assert q_tiny.out_dtype == torch.float16
    assert q_tiny.bias.dtype == torch.float16
    # Moving device still works cleanly
    q_tiny.cpu()
    assert q_tiny.col_scale.device.type == "cpu" and q_tiny.col_scale.dtype == torch.float32
    q_tiny.cuda()
    assert q_tiny.col_scale.device.type == "cuda" and q_tiny.col_scale.dtype == torch.float32

    # (d) Exact PyTorch gate broadcast: [3, N] on [2, 3, N] broadcasts as [1, 3, N]!
    B, S, N = 2, 3, 16
    c = torch.randint(-1000, 1000, (B, S, N), dtype=torch.int32, device="cuda")
    rs = torch.rand((B, S), dtype=torch.float32, device="cuda") * 0.01
    cs = torch.rand((N,), dtype=torch.float32, device="cuda") * 0.01
    gate_sn = torch.randn((S, N), dtype=torch.float32, device="cuda")
    out_g = fused_int32_dequant_epilogue(c, rs, cs, gate=gate_sn, out_dtype=torch.bfloat16)
    ref_g = (c.float() * rs.unsqueeze(-1) * cs * gate_sn).to(torch.bfloat16)  # exact PyTorch broadcast!
    torch.testing.assert_close(out_g, ref_g, rtol=1e-2, atol=1e-2)

    # Incompatible 2D [6, N] with [3, N] gate must be rejected (no bogus row // 2 grouping)
    with pytest.raises(ValueError, match="incompatible"):
        fused_int32_dequant_epilogue(
            c.reshape(6, N), rs.reshape(6), cs, gate=gate_sn, out_dtype=torch.bfloat16
        )

    # (e) Singleton-row output views with stride (0, 1)
    x_1 = torch.randn((1, 32), dtype=torch.bfloat16, device="cuda")
    out_q_s01 = torch.empty((1, 32), dtype=torch.int8, device="cuda").as_strided((1, 32), (0, 1))
    out_s_s0 = torch.empty((1,), dtype=torch.float32, device="cuda").as_strided((1,), (0,))
    q1, s1 = fused_dynamic_quant_int8(x_1, out_q=out_q_s01, out_scale=out_s_s0)
    q1_ref, s1_ref = _ref_dynamic_quant(x_1)
    assert torch.equal(q1, q1_ref)
    torch.testing.assert_close(s1, s1_ref)

    c_1 = torch.randint(-1000, 1000, (1, 16), dtype=torch.int32, device="cuda").as_strided((1, 16), (0, 1))
    out_1_s01 = torch.empty((1, 16), dtype=torch.bfloat16, device="cuda").as_strided((1, 16), (0, 1))
    y_1 = fused_int32_dequant_epilogue(
        c_1, torch.ones((1,), dtype=torch.float32, device="cuda"),
        torch.ones((16,), dtype=torch.float32, device="cuda"),
        out_dtype=torch.bfloat16, out=out_1_s01,
    )
    torch.testing.assert_close(y_1, c_1.to(torch.bfloat16))


@requires_cuda
def test_regression_c_abi_bounds_and_overflow():
    """Finding 6: Direct C ABI rejects K=0, H=0, M=2**32, B*S overflow, and invalid eps cleanly."""
    import ctypes
    from kernels.ppu_int8_dit import load_library

    lib = load_library()
    dummy = torch.zeros((16,), dtype=torch.bfloat16, device="cuda")
    dummy_i8 = torch.zeros((16,), dtype=torch.int8, device="cuda")
    dummy_f32 = torch.zeros((16,), dtype=torch.float32, device="cuda")
    dummy_i32 = torch.zeros((16,), dtype=torch.int32, device="cuda")
    dev = dummy.device.index
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(dummy.device).cuda_stream))

    # K == 0 -> PPU_INT8_DIT_ERR_INVALID_ARG (1)
    rc = lib.ppu_int8_dit_dynamic_quant(
        dev, stream, ctypes.c_void_p(dummy.data_ptr()), 0, None,
        ctypes.c_void_p(dummy_i8.data_ptr()), 0, ctypes.c_void_p(dummy_f32.data_ptr()),
        4, 0, 1,
    )
    assert rc == 1

    # M = 2**32 (exceeds INT32_MAX gridDim.x!) -> PPU_INT8_DIT_ERR_INVALID_ARG (1)
    rc = lib.ppu_int8_dit_dynamic_quant(
        dev, stream, ctypes.c_void_p(dummy.data_ptr()), 16, None,
        ctypes.c_void_p(dummy_i8.data_ptr()), 16, ctypes.c_void_p(dummy_f32.data_ptr()),
        1 << 32, 16, 1,
    )
    assert rc == 1

    # H == 0 -> PPU_INT8_DIT_ERR_INVALID_ARG (1)
    rc = lib.ppu_int8_dit_adaln_dynamic_quant(
        dev, stream, ctypes.c_void_p(dummy.data_ptr()), 0,
        ctypes.c_void_p(dummy.data_ptr()), ctypes.c_void_p(dummy.data_ptr()), None, None,
        ctypes.c_void_p(dummy_i8.data_ptr()), 0, ctypes.c_void_p(dummy_f32.data_ptr()),
        1, 4, 0, 0, 0, 1e-6, 1, 1,
    )
    assert rc == 1

    # B * S > INT32_MAX -> PPU_INT8_DIT_ERR_INVALID_ARG (1)
    rc = lib.ppu_int8_dit_adaln_dynamic_quant(
        dev, stream, ctypes.c_void_p(dummy.data_ptr()), 16,
        ctypes.c_void_p(dummy.data_ptr()), ctypes.c_void_p(dummy.data_ptr()), None, None,
        ctypes.c_void_p(dummy_i8.data_ptr()), 16, ctypes.c_void_p(dummy_f32.data_ptr()),
        1 << 20, 1 << 20, 16, 0, 0, 1e-6, 1, 1,
    )
    assert rc == 1

    # Negative eps -> PPU_INT8_DIT_ERR_INVALID_ARG (1)
    rc = lib.ppu_int8_dit_adaln_dynamic_quant(
        dev, stream, ctypes.c_void_p(dummy.data_ptr()), 16,
        ctypes.c_void_p(dummy.data_ptr()), ctypes.c_void_p(dummy.data_ptr()), None, None,
        ctypes.c_void_p(dummy_i8.data_ptr()), 16, ctypes.c_void_p(dummy_f32.data_ptr()),
        1, 1, 16, 0, 0, -1e-6, 1, 1,
    )
    assert rc == 1

    # Dequant epilogue M * N overflow / grid > INT32_MAX -> PPU_INT8_DIT_ERR_INVALID_ARG (1)
    rc = lib.ppu_int8_dit_dequant_epilogue(
        dev, stream, ctypes.c_void_p(dummy_i32.data_ptr()), 16,
        ctypes.c_void_p(dummy_f32.data_ptr()), ctypes.c_void_p(dummy_f32.data_ptr()),
        None, 2, None, 2, 0, 1, None, 0,
        ctypes.c_void_p(dummy.data_ptr()), 16,
        1 << 36, 16, 1,
    )
    assert rc == 1


# =============================================================================
# 8. QA Round 2 Regression Tests (Findings 1-5)
# =============================================================================
@requires_cuda
def test_round2_custom_block_not_hijacked_and_hooked_linear_preserved():
    """Round 2 Finding 1: Custom (x, e, cos, sin, context) block returning x+5 is NOT fused;
    hooked nn.Linear is preserved (hook still fires, block NOT fused)."""
    dim, ffn_dim, num_heads = 128, 256, 4
    x = torch.zeros((1, 32, dim), dtype=torch.bfloat16, device="cuda")
    e = torch.zeros((1, 6, dim), dtype=torch.bfloat16, device="cuda")
    ctx = torch.zeros((1, 16, dim), dtype=torch.bfloat16, device="cuda")
    ang = torch.zeros((32, dim // num_heads // 2), dtype=torch.float32, device="cuda")
    cos, sin = torch.cos(ang).to(torch.bfloat16), torch.sin(ang).to(torch.bfloat16)

    # (a) Custom block with identical layout & signature returning x + 5 must NEVER be fused
    class _CustomPlus5Block(_MiniWanBlock):
        # Note: even as a subclass of _MiniWanBlock, _zw810e_canonical_wan22_block is NOT in its own __dict__!
        def forward(self, x, e, cos, sin, context):
            return x + 5.0

    m_custom = nn.Module()
    m_custom.block = _CustomPlus5Block(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    info = enable_dit_int8_inference(m_custom, fuse_blocks=True)
    assert info["fused_blocks_count"] == 0
    with torch.no_grad():
        y = m_custom.block(x, e, cos, sin, ctx)
    torch.testing.assert_close(y, torch.full_like(x, 5.0))

    # (b) Hooked nn.Linear (self_attn.q) must NOT be replaced, hook fires, and block is NOT fused
    m_linhook = nn.Module()
    m_linhook.block = _MiniWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    orig_q = m_linhook.block.self_attn.q
    q_hook_calls = []
    orig_q.register_forward_hook(lambda mod, inp, out: q_hook_calls.append(1))

    info_h = enable_dit_int8_inference(m_linhook, fuse_blocks=True)
    assert info_h["fused_blocks_count"] == 0
    assert m_linhook.block.self_attn.q is orig_q
    assert isinstance(m_linhook.block.self_attn.k, PPUInt8Linear)
    with torch.no_grad():
        _ = m_linhook.block(x, e, cos, sin, ctx)
    assert len(q_hook_calls) == 1


@requires_cuda
def test_round2_partial_setattr_and_store_none_exact_rollback():
    """Round 2 Finding 2: Partial setattr failure on 2nd alias rolls back 1st alias,
    and store_originals='none' failure restores exact original nn.Linear object on GPU."""
    # (a) Shared alias where 2nd setattr raises RuntimeError -> 1st alias rolled back!
    class _FailOnSecondAlias(nn.Module):
        def __init__(self):
            super().__init__()
            shared = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self.a = shared
            self.b = shared
            self._arm_fail = False

        def __setattr__(self, name, value):
            if name == "b" and self.__dict__.get("_arm_fail", False) and isinstance(value, PPUInt8Linear):
                raise RuntimeError("injected setattr failure on alias b")
            super().__setattr__(name, value)

    ms = _FailOnSecondAlias()
    orig_shared = ms.a
    ms._arm_fail = True
    with pytest.raises(RuntimeError, match="injected setattr failure"):
        enable_dit_int8_inference(ms, store_originals="cpu")
    assert not is_dit_int8_enabled(ms)
    assert ms.a is orig_shared and ms.b is orig_shared
    assert ms.a.weight.is_cuda

    # (b) store_originals="none" failure on layer 2 restores EXACT original layer 1 object!
    class _FailOnSecondLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self.l1 = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self._arm_fail = False

        def __setattr__(self, name, value):
            if name == "l1" and self.__dict__.get("_arm_fail", False) and isinstance(value, PPUInt8Linear):
                raise RuntimeError("injected setattr failure on l1")
            super().__setattr__(name, value)

    mn = _FailOnSecondLayer()
    orig0 = mn.l0
    orig1 = mn.l1
    mn._arm_fail = True
    with pytest.raises(RuntimeError, match="injected setattr failure"):
        enable_dit_int8_inference(mn, store_originals="none")
    assert not is_dit_int8_enabled(mn)
    assert mn.l0 is orig0 and mn.l1 is orig1
    assert mn.l0.weight.is_cuda and mn.l1.weight.is_cuda


@requires_cuda
def test_round2_forward_quantized_int8_minus128_no_overflow():
    """Round 2 Finding 3: forward_quantized with -128 at K=133144 must NOT overflow int32."""
    K, N = 133144, 8
    lin = nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    q_lin = PPUInt8Linear.from_linear(lin)  # w_int8 == 127, col_scale == 1/127
    x_q = torch.full((1, K), -128, dtype=torch.int8, device="cuda")
    row_scale = torch.ones((1,), dtype=torch.float32, device="cuda")
    y = q_lin.forward_quantized(x_q, row_scale, out_dtype=torch.bfloat16)
    # True value: (-128 * 1.0) * (127 * (1/127)) * K = -128 * 133144 = -17042432.0
    expected = torch.full((1, N), -128.0 * K, dtype=torch.bfloat16, device="cuda")
    assert float(y.max().item()) < -1.6e7  # negative (no int32 wraparound to positive!)
    torch.testing.assert_close(y, expected, rtol=1e-2, atol=0.0)


@requires_cuda
def test_round2_sync_free_smoothquant_graph_consistency_and_fp32_overflow():
    """Round 2 Finding 4: Zero CUDA sync under set_sync_debug_mode('error'), identical eager vs
    CUDA Graph NaN signaling for invalid inv_smooth_scale, and finite x=2, inv_scale=2e38."""
    # (a) Zero CUDA sync with valid inv_smooth_scale
    x = torch.randn((1, 16, 64), dtype=torch.bfloat16, device="cuda")
    sc = torch.zeros((1, 64), dtype=torch.float32, device="cuda")
    sh = torch.zeros((1, 64), dtype=torch.float32, device="cuda")
    valid_sm = torch.ones((64,), dtype=torch.float32, device="cuda") * 0.5
    # Warm up library load before enabling strict sync debug mode
    _ = fused_dynamic_quant_int8(x, inv_smooth_scale=valid_sm)
    _ = fused_adaln_dynamic_quant_int8(x, sc, sh, inv_smooth_scale=valid_sm)
    torch.cuda.synchronize()

    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        q1, s1 = fused_dynamic_quant_int8(x, inv_smooth_scale=valid_sm)
        q2, s2 = fused_adaln_dynamic_quant_int8(x, sc, sh, inv_smooth_scale=valid_sm)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    torch.cuda.synchronize()
    assert torch.isfinite(s1).all() and torch.isfinite(s2).all()

    # (b) Invalid inv_smooth_scale signals NaN row_scale identically in eager AND CUDA Graph
    bad_sm = torch.ones((64,), dtype=torch.float32, device="cuda")
    bad_sm[7] = -1.0
    _, s_eager = fused_dynamic_quant_int8(x, inv_smooth_scale=bad_sm)
    assert torch.isnan(s_eager).all()

    oq = torch.empty((1, 16, 64), dtype=torch.int8, device="cuda")
    os_ = torch.empty((1, 16), dtype=torch.float32, device="cuda")
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fused_dynamic_quant_int8(x, inv_smooth_scale=bad_sm, out_q=oq, out_scale=os_)
    torch.cuda.current_stream().wait_stream(st)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_dynamic_quant_int8(x, inv_smooth_scale=bad_sm, out_q=oq, out_scale=os_)
    g.replay()
    torch.cuda.synchronize()
    assert torch.isnan(os_).all()

    # (c) FP32 product overflow on finite x=2.0, inv_smooth_scale=2e38 -> +127 & finite scale ~3.1496e36
    for K in (32, 17):  # test both vectorized vec16 and generic paths!
        x_ov = torch.full((2, K), 2.0, dtype=torch.bfloat16, device="cuda")
        sm_ov = torch.full((K,), 2e38, dtype=torch.float32, device="cuda")
        q_ov, s_ov = fused_dynamic_quant_int8(x_ov, inv_smooth_scale=sm_ov)
        assert torch.isfinite(s_ov).all()
        assert torch.equal(q_ov, torch.full((2, K), 127, dtype=torch.int8, device="cuda"))
        torch.testing.assert_close(
            s_ov, torch.full((2,), (4.0e38 / 127.0), dtype=torch.float32, device="cuda"), rtol=1e-5, atol=0.0
        )

        # Also verify in fused_adaln_dynamic_quant_int8 (shift=2.0, scale=0.0 on constant x -> y=2.0)
        x_ad = torch.ones((1, 2, K), dtype=torch.bfloat16, device="cuda")
        sc_ad = torch.zeros((1, K), dtype=torch.float32, device="cuda")
        sh_ad = torch.full((1, K), 2.0, dtype=torch.float32, device="cuda")
        qa_ov, sa_ov = fused_adaln_dynamic_quant_int8(x_ad, sc_ad, sh_ad, inv_smooth_scale=sm_ov)
        assert torch.isfinite(sa_ov).all()
        assert torch.equal(qa_ov, torch.full((1, 2, K), 127, dtype=torch.int8, device="cuda"))
        torch.testing.assert_close(
            sa_ov, torch.full((1, 2), (4.0e38 / 127.0), dtype=torch.float32, device="cuda"), rtol=1e-5, atol=0.0
        )


@requires_cuda
def test_round2_scalar_gate_and_float_out_dtype():
    """Round 2 Finding 5: 0-D scalar gate succeeds; .float() updates out_dtype while preserving FP32 scales."""
    # (a) 0-D scalar gate
    c = torch.randint(-1000, 1000, (2, 16, 32), dtype=torch.int32, device="cuda")
    rs = torch.rand((2, 16), dtype=torch.float32, device="cuda") * 0.01
    cs = torch.rand((32,), dtype=torch.float32, device="cuda") * 0.01
    gate_0d = torch.tensor(2.5, dtype=torch.float32, device="cuda")
    out = fused_int32_dequant_epilogue(c, rs, cs, gate=gate_0d, out_dtype=torch.bfloat16)
    ref = (c.float() * rs.unsqueeze(-1) * cs * 2.5).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

    # (b) .float() / .half() / .bfloat16() updates out_dtype while keeping scales FP32 and w_int8 int8
    lin = nn.Linear(32, 32, bias=True, device="cuda", dtype=torch.bfloat16)
    q_lin = PPUInt8Linear.from_linear(lin, smooth_scale=torch.ones((32,), dtype=torch.float32, device="cuda") * 2.0)
    assert q_lin.out_dtype == torch.bfloat16

    q_lin.float()
    assert q_lin.out_dtype == torch.float32
    assert q_lin.w_int8.dtype == torch.int8
    assert q_lin.col_scale.dtype == torch.float32
    assert q_lin.inv_smooth_scale.dtype == torch.float32
    assert q_lin.bias.dtype == torch.float32

    q_lin.half()
    assert q_lin.out_dtype == torch.float16
    assert q_lin.col_scale.dtype == torch.float32
    assert q_lin.inv_smooth_scale.dtype == torch.float32
    assert q_lin.bias.dtype == torch.float16

    q_lin.bfloat16()
    assert q_lin.out_dtype == torch.bfloat16
    assert q_lin.col_scale.dtype == torch.float32
    assert q_lin.bias.dtype == torch.bfloat16


# =============================================================================
# 9. QA Round 3 Regression Tests (Items 1-3)
# =============================================================================
@requires_cuda
def test_round3_write_then_raise_transactional_enable_and_restore():
    """Round 3 Item 1: Setter that writes-then-raises on enable, state registration, or restore
    rolls back cleanly without leaking _ppu_int8_dit_state or splitting shared aliases."""

    # (a) Setter writes the linear attr AND THEN raises during enable
    class _WriteThenRaiseLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self.l1 = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self._arm = False

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "l1" and self.__dict__.get("_arm", False) and isinstance(value, PPUInt8Linear):
                self._arm = False
                raise RuntimeError("wrote l1 then failed")

    m1 = _WriteThenRaiseLinear()
    orig0, orig1 = m1.l0, m1.l1
    m1._arm = True
    with pytest.raises(RuntimeError, match="wrote l1 then failed"):
        enable_dit_int8_inference(m1, store_originals="cpu")
    assert not is_dit_int8_enabled(m1)
    assert m1.l0 is orig0 and m1.l1 is orig1
    assert m1.l0.weight.is_cuda and m1.l1.weight.is_cuda

    # (b) Setter writes _ppu_int8_dit_state AND THEN raises during enable
    class _WriteThenRaiseState(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self._arm_state = False

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "_ppu_int8_dit_state" and self.__dict__.get("_arm_state", False):
                self._arm_state = False
                raise RuntimeError("wrote state then failed")

    m2 = _WriteThenRaiseState()
    orig_l0 = m2.l0
    m2._arm_state = True
    with pytest.raises(RuntimeError, match="wrote state then failed"):
        enable_dit_int8_inference(m2, store_originals="cpu")
    assert not is_dit_int8_enabled(m2)
    assert m2.l0 is orig_l0 and m2.l0.weight.is_cuda

    # (c) Setter writes-then-raises on 2nd shared alias during restore -> aliases NOT split & state intact!
    class _WriteThenRaiseRestore(nn.Module):
        def __init__(self):
            super().__init__()
            shared = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self.a = shared
            self.b = shared
            self._arm_restore = False

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "b" and self.__dict__.get("_arm_restore", False) and type(value) is nn.Linear:
                self._arm_restore = False
                raise RuntimeError("wrote b on restore then failed")

    m3 = _WriteThenRaiseRestore()
    enable_dit_int8_inference(m3, store_originals="cpu")
    q_shared = m3.a
    assert isinstance(q_shared, PPUInt8Linear) and m3.b is q_shared
    m3._arm_restore = True
    with pytest.raises(RuntimeError, match="wrote b on restore then failed"):
        restore_dit_int8_inference(m3)
    assert is_dit_int8_enabled(m3)
    assert m3.a is q_shared and m3.b is q_shared  # NOT split!
    # Subsequent clean restore succeeds
    rinfo = restore_dit_int8_inference(m3)
    assert rinfo["was_enabled"] is True and not is_dit_int8_enabled(m3)
    assert type(m3.a) is nn.Linear and m3.a is m3.b and m3.a.weight.is_cuda


@requires_cuda
def test_round3_fusion_guards_monkeypatch_inner_override_and_global_hooks():
    """Round 3 Item 2: Class-level monkey-patched forward, overridden norm1.forward, and active
    global PyTorch forward hooks must all disqualify block fusion."""
    dim, ffn_dim, num_heads = 128, 256, 4
    x = torch.zeros((1, 32, dim), dtype=torch.bfloat16, device="cuda")
    e = torch.zeros((1, 6, dim), dtype=torch.bfloat16, device="cuda")
    ctx = torch.zeros((1, 16, dim), dtype=torch.bfloat16, device="cuda")
    ang = torch.zeros((32, dim // num_heads // 2), dtype=torch.float32, device="cuda")
    cos, sin = torch.cos(ang).to(torch.bfloat16), torch.sin(ang).to(torch.bfloat16)

    # (a) Monkey-patching Cls.forward on a marked canonical class disqualifies fusion
    class _MarkedBlock(_MiniWanBlock):
        _zw810e_canonical_wan22_block = True
        forward = _MiniWanBlock.forward
        _zw810e_canonical_wan22_forward = forward

    _MarkedBlock.forward = lambda self, x, e, cos, sin, context: x + 7.0
    m_mp = nn.Module()
    m_mp.block = _MarkedBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    info_mp = enable_dit_int8_inference(m_mp, fuse_blocks=True)
    assert info_mp["fused_blocks_count"] == 0
    with torch.no_grad():
        torch.testing.assert_close(m_mp.block(x, e, cos, sin, ctx), torch.full_like(x, 7.0))

    # (b) Overridden norm1.forward on a canonical block disqualifies fusion
    m_n1 = nn.Module()
    m_n1.block = _MiniWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    norm1_called = []
    orig_n1_fwd = m_n1.block.norm1.forward

    def _custom_n1(inp):
        norm1_called.append(1)
        return orig_n1_fwd(inp)

    m_n1.block.norm1.forward = _custom_n1
    info_n1 = enable_dit_int8_inference(m_n1, fuse_blocks=True)
    assert info_n1["fused_blocks_count"] == 0
    with torch.no_grad():
        _ = m_n1.block(x, e, cos, sin, ctx)
    assert len(norm1_called) == 1

    # (c) Active global PyTorch forward hook disqualifies fusion and still fires on norm1/norm2/ffn
    m_gh = nn.Module()
    m_gh.block = _MiniWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    seen_mods = []
    handle = torch.nn.modules.module.register_module_forward_hook(
        lambda mod, inp, out: seen_mods.append(mod)
    )
    try:
        info_gh = enable_dit_int8_inference(m_gh, fuse_blocks=True)
        assert info_gh["fused_blocks_count"] == 0
        with torch.no_grad():
            _ = m_gh.block(x, e, cos, sin, ctx)
        assert m_gh.block.norm1 in seen_mods
        assert m_gh.block.ffn in seen_mods
    finally:
        handle.remove()


@requires_cuda
@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize("H", [32, 17])  # vectorized vec16 and generic paths
@pytest.mark.parametrize("use_smooth", [False, True])
def test_round3_adaln_modulation_fp32_overflow(norm_type, H, use_smooth):
    """Round 3 Item 3: AdaLN modulation norm_peak=2 * (1 + 2e38) overflows FP32 before SmoothQuant;
    must fall back to FP64 and emit +127 with finite row_scale ~3.1496e36."""
    # Construct x so max normalized value is > 1.9 (e.g. [4, 0, ..., 0] for H=32/17 -> peak norm >= 2.0!)
    # Specifically for exact peak == 2.0 on RMSNorm (and ~2.0 on LayerNorm):
    # Put 1 spike so x_0 / rms == 2.0 (for H=32: x_0=2, remaining 31 zeros -> rms = sqrt(4/32)=1/sqrt(8), peak=sqrt(8)=2.828).
    # For exact peak == 2.0 in RMSNorm: 4 elements = +2.0, rest = 0 (for H=16: rms = 1.0 -> peak = 2.0 exact!).
    # General construction for any H: spike at index 0 with exact double reference verification!
    row = torch.zeros((H,), dtype=torch.bfloat16, device="cuda")
    row[0] = 4.0
    row[1] = -2.0
    row[2] = -2.0
    x = row.view(1, 1, H).expand(1, 2, H).contiguous()
    sc = torch.full((1, H), 2e38, dtype=torch.float32, device="cuda")
    sh = torch.zeros((1, H), dtype=torch.float32, device="cuda")
    inv_sm = torch.full((H,), 1.0, dtype=torch.float32, device="cuda") if use_smooth else None

    q, rs = fused_adaln_dynamic_quant_int8(
        x, sc, sh, eps=1e-6, inv_smooth_scale=inv_sm, norm_type=norm_type
    )

    # Exact FP64 reference
    xd = x.double()
    if norm_type == "rmsnorm":
        xh = xd * torch.rsqrt(xd.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    else:
        mu = xd.mean(dim=-1, keepdim=True)
        var = (xd - mu).pow(2).mean(dim=-1, keepdim=True)
        xh = (xd - mu) * torch.rsqrt(var + 1e-6)
    yd = xh * (1.0 + sc.double().unsqueeze(1)) + sh.double().unsqueeze(1)
    rs_ref = torch.clamp(yd.abs().amax(dim=-1) / 127.0, min=1e-8).float()
    q_ref = torch.clamp(torch.round((yd / rs_ref.double().unsqueeze(-1)).float()), -127.0, 127.0).to(torch.int8)

    assert torch.isfinite(rs).all()
    assert int(q[0, 0, 0].item()) == 127  # +127, NOT -127!
    torch.testing.assert_close(rs, rs_ref, rtol=1e-5, atol=0.0)
    assert torch.equal(q, q_ref)


# =============================================================================
# 10. QA Round 4 Regression Tests (Items 1-4)
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("store_originals", ["cpu", "none"])
def test_round4_unconditionally_raising_setter_rollback(store_originals):
    """Round 4 Item 1: Unconditionally raising setter on 'b' must NOT abort rollback of 'a'
    in either enable_dit_int8_inference or restore_dit_int8_inference."""

    class _AlwaysRejectB(nn.Module):
        def __init__(self):
            super().__init__()
            shared = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self.a = shared
            self.b = shared
            self._reject_b = False

        def __setattr__(self, name, value):
            if name == "b" and self.__dict__.get("_reject_b", False):
                raise RuntimeError("b unconditionally rejects all assignments")
            super().__setattr__(name, value)

    # (a) Reject during enable -> 'a' is rolled back to orig_shared, 'a is b', not enabled
    m = _AlwaysRejectB()
    orig = m.a
    m._reject_b = True
    with pytest.raises(RuntimeError, match="unconditionally rejects"):
        enable_dit_int8_inference(m, store_originals=store_originals)
    assert not is_dit_int8_enabled(m)
    assert m.a is orig and m.b is orig and m.a.weight.is_cuda

    # (b) Enable cleanly, then reject during restore -> 'a' is rolled back to q_shared, 'a is b', still enabled!
    m._reject_b = False
    enable_dit_int8_inference(m, store_originals=store_originals)
    q_shared = m.a
    assert isinstance(q_shared, PPUInt8Linear) and m.b is q_shared
    m._reject_b = True
    with pytest.raises(RuntimeError, match="unconditionally rejects"):
        restore_dit_int8_inference(m)
    assert is_dit_int8_enabled(m)
    assert m.a is q_shared and m.b is q_shared


@requires_cuda
def test_round4_cpu_offload_failure_rollback():
    """Round 4 Item 2: Failing .to('cpu') on 2nd original rolls back 1st original's device + all edges + state."""
    m = nn.Sequential(
        nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16),
        nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16),
    )
    orig0, orig1 = m[0], m[1]
    orig1_to = orig1.to

    def _failing_to(*args, **kwargs):
        if (args and args[0] == "cpu") or kwargs.get("device") == "cpu":
            raise RuntimeError("simulated CPU OOM on 2nd original offload")
        return orig1_to(*args, **kwargs)

    orig1.to = _failing_to
    with pytest.raises(RuntimeError, match="simulated CPU OOM"):
        enable_dit_int8_inference(m, store_originals="cpu")

    assert not is_dit_int8_enabled(m)
    assert m[0] is orig0 and m[1] is orig1
    assert m[0].weight.is_cuda and m[1].weight.is_cuda


@requires_cuda
def test_round4_self_attn_cross_attn_norm_override_disqualifies_fusion():
    """Round 4 Item 3: Overridden self_attn.forward, cross_attn.forward, or norm_q.forward disqualifies fusion."""
    dim, ffn_dim, num_heads = 128, 256, 4
    x = torch.randn((1, 32, dim), dtype=torch.bfloat16, device="cuda")
    e = torch.randn((1, 6, dim), dtype=torch.bfloat16, device="cuda")
    ctx = torch.randn((1, 16, dim), dtype=torch.bfloat16, device="cuda")
    ang = torch.randn((32, dim // num_heads // 2), dtype=torch.float32, device="cuda")
    cos, sin = torch.cos(ang).to(torch.bfloat16), torch.sin(ang).to(torch.bfloat16)

    # (a) Overridden self_attn.forward
    m_sa = nn.Module()
    m_sa.block = _MiniWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    sa_calls = []
    orig_sa = m_sa.block.self_attn.forward
    m_sa.block.self_attn.forward = lambda *a, **kw: (sa_calls.append(1), orig_sa(*a, **kw))[1]
    info_sa = enable_dit_int8_inference(m_sa, fuse_blocks=True)
    assert info_sa["fused_blocks_count"] == 0
    with torch.no_grad():
        _ = m_sa.block(x, e, cos, sin, ctx)
    assert len(sa_calls) == 1

    # (b) Overridden cross_attn.forward
    m_ca = nn.Module()
    m_ca.block = _MiniWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    ca_calls = []
    orig_ca = m_ca.block.cross_attn.forward
    m_ca.block.cross_attn.forward = lambda *a, **kw: (ca_calls.append(1), orig_ca(*a, **kw))[1]
    info_ca = enable_dit_int8_inference(m_ca, fuse_blocks=True)
    assert info_ca["fused_blocks_count"] == 0
    with torch.no_grad():
        _ = m_ca.block(x, e, cos, sin, ctx)
    assert len(ca_calls) == 1

    # (c) Overridden self_attn.norm_q.forward
    m_nq = nn.Module()
    m_nq.block = _MiniWanBlock(dim, ffn_dim, num_heads).to("cuda", dtype=torch.bfloat16).eval()
    nq_calls = []
    orig_nq = m_nq.block.self_attn.norm_q.forward
    m_nq.block.self_attn.norm_q.forward = lambda *a, **kw: (nq_calls.append(1), orig_nq(*a, **kw))[1]
    info_nq = enable_dit_int8_inference(m_nq, fuse_blocks=True)
    assert info_nq["fused_blocks_count"] == 0
    with torch.no_grad():
        _ = m_nq.block(x, e, cos, sin, ctx)
    assert len(nq_calls) == 1


@requires_cuda
@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize("H", [32, 17])  # vectorized vec16 and generic paths
def test_round4_weighted_adaln_inf_times_zero_nan_fallback(norm_type, H):
    """Round 4 Item 4: norm_peak=2, weight=2e38, scale=-1, shift=2 causes (+Inf)*0 -> NaN in FP32
    which fmaxf drops; block_reduce_or must trigger FP64 fallback and yield +127 with scale=2/127."""
    row = torch.zeros((H,), dtype=torch.bfloat16, device="cuda")
    row[0] = 4.0
    row[1] = -2.0
    row[2] = -2.0
    x = row.view(1, 1, H).expand(1, 2, H).contiguous()
    w = torch.full((H,), 2e38, dtype=torch.float32, device="cuda")
    sc = torch.full((1, H), -1.0, dtype=torch.float32, device="cuda")
    sh = torch.full((1, H), 2.0, dtype=torch.float32, device="cuda")

    q, rs = fused_adaln_dynamic_quant_int8(x, sc, sh, eps=1e-6, weight=w, norm_type=norm_type)
    assert torch.isfinite(rs).all()
    torch.testing.assert_close(
        rs, torch.full((1, 2), 2.0 / 127.0, dtype=torch.float32, device="cuda"), rtol=1e-5, atol=0.0
    )
    assert torch.equal(q, torch.full((1, 2, H), 127, dtype=torch.int8, device="cuda"))


# =============================================================================
# 11. QA Round 5 Regression Tests (Items 1-2)
# =============================================================================
@requires_cuda
def test_round5_failed_restore_returns_cpu_originals_to_cpu():
    """Round 5 Item 1: store_originals='cpu' failed restore moves saved originals back to CPU."""

    class _FailRestoreModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self.l1 = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            self._reject_l1 = False

        def __setattr__(self, name, value):
            if name == "l1" and self.__dict__.get("_reject_l1", False):
                raise RuntimeError("reject l1 restore")
            super().__setattr__(name, value)

    m = _FailRestoreModel()
    enable_dit_int8_inference(m, store_originals="cpu")
    state = getattr(m, "_ppu_int8_dit_state")
    assert all(g.original.weight.device.type == "cpu" for g in state.groups)

    m._reject_l1 = True
    with pytest.raises(RuntimeError, match="reject l1 restore"):
        restore_dit_int8_inference(m)

    assert is_dit_int8_enabled(m)
    assert isinstance(m.l0, PPUInt8Linear) and isinstance(m.l1, PPUInt8Linear)
    # Saved CPU originals must be returned back to CPU (NOT stranded on cuda:0!)
    assert all(g.original.weight.device.type == "cpu" for g in state.groups)


@requires_cuda
def test_round5_failed_linear_restore_keeps_block_fused_and_preserves_exception():
    """Round 5 Item 2: Failed linear restore with a block whose setter rejects 'forward'
    keeps the block fused and re-raises the original linear exception (unmasked)."""

    class _RejectForwardBlock(_MiniWanBlock):
        _zw810e_canonical_wan22_block = True
        forward = _MiniWanBlock.forward
        _zw810e_canonical_wan22_forward = forward

        def __init__(self, dim: int, ffn_dim: int, num_heads: int):
            super().__init__(dim, ffn_dim, num_heads)
            self._reject_fwd = False

        def __setattr__(self, name, value):
            if name == "forward" and self.__dict__.get("_reject_fwd", False):
                raise RuntimeError("block forward setter rejected")
            super().__setattr__(name, value)

    class _ModelWithFusedBlockAndFailingLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = _RejectForwardBlock(128, 256, 4)
            self.tail = nn.Linear(128, 128)
            self._reject_tail = False

        def __setattr__(self, name, value):
            if name == "tail" and self.__dict__.get("_reject_tail", False):
                raise RuntimeError("original tail linear restore error")
            super().__setattr__(name, value)

    m = _ModelWithFusedBlockAndFailingLinear().to("cuda", dtype=torch.bfloat16).eval()
    info = enable_dit_int8_inference(m, store_originals="cpu", fuse_blocks=True)
    assert info["fused_blocks_count"] == 1
    fused_fwd = m.block.forward
    assert "forward" in m.block.__dict__

    # Arm BOTH block.forward rejection AND tail linear rejection:
    # Since linears are restored FIRST, block.forward is never touched and original linear error propagates!
    m.block._reject_fwd = True
    m._reject_tail = True
    with pytest.raises(RuntimeError, match="original tail linear restore error"):
        restore_dit_int8_inference(m)

    assert is_dit_int8_enabled(m)
    assert "forward" in m.block.__dict__ and m.block.forward == fused_fwd
    assert isinstance(m.tail, PPUInt8Linear)
    assert isinstance(m.block.self_attn.q, PPUInt8Linear)
