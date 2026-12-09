"""Exhaustive correctness, autograd, overflow-safety, and integration tests for Track 2 PPU training ops."""

from __future__ import annotations

import copy
import math
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from integrations.veomni_ppu import (
    VeOmniMultimodalBlock,
    WamDiTBlock,
    WamDiTModel,
    disable_veomni_ppu_ops,
    disable_wam_dit_ppu_ops,
    enable_veomni_ppu_ops,
    enable_wam_dit_ppu_ops,
    is_veomni_ppu_enabled,
    is_wam_dit_ppu_enabled,
    veomni_ppu_ops,
    wam_dit_ppu_ops,
)
from kernels.train_ops import (
    fused_dit_adaln_modulate,
    fused_rmsnorm,
    fused_rmsnorm_fwd,
    fused_swiglu,
    fused_swiglu_packed,
    fused_vision_rope_3d,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="PPU/CUDA device required")


def _tols(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return dict(atol=2.5e-2, rtol=2.5e-2)
    if dtype == torch.float16:
        return dict(atol=1e-2, rtol=1e-2)
    return dict(atol=1e-5, rtol=1e-4)


def _ref_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool) -> torch.Tensor:
    xf = x.float()
    cf = cos.float()
    sf = sin.float()
    if cf.ndim == 2:
        cf = cf.unsqueeze(-2)
        sf = sf.unsqueeze(-2)
    else:
        cf = cf.unsqueeze(-2)
        sf = sf.unsqueeze(-2)
    half = x.shape[-1] // 2
    half_only = cos.shape[-1] == half
    if not interleaved:
        a, b = xf[..., :half], xf[..., half:]
        if half_only:
            c0 = c1 = cf
            s0 = s1 = sf
        else:
            c0, c1 = cf[..., :half], cf[..., half:]
            s0, s1 = sf[..., :half], sf[..., half:]
        out = torch.cat((a * c0 - b * s0, b * c1 + a * s1), dim=-1)
    else:
        a, b = xf[..., 0::2], xf[..., 1::2]
        if half_only:
            c0 = c1 = cf
            s0 = s1 = sf
        else:
            c0, c1 = cf[..., 0::2], cf[..., 1::2]
            s0, s1 = sf[..., 0::2], sf[..., 1::2]
        out = torch.stack((a * c0 - b * s0, b * c1 + a * s1), dim=-1).flatten(-2)
    return out.to(x.dtype)


def _ref_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype), rstd.squeeze(-1)


def _ref_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_type: str = "layernorm",
) -> torch.Tensor:
    xf = x.float()
    if norm_type == "rmsnorm":
        xh = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    else:
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        xh = (xf - mean) * torch.rsqrt(var + eps)
    if weight is not None:
        xh = xh * weight.float()
    sf, bf = scale.float(), shift.float()
    if x.ndim == 3 and sf.ndim == 2:
        sf = sf.unsqueeze(1)
        bf = bf.unsqueeze(1)
    elif x.ndim == 2 and sf.ndim == 1:
        sf = sf.unsqueeze(0)
        bf = bf.unsqueeze(0)
    return (xh * (1.0 + sf) + bf).to(x.dtype)


# ============================================================================
# 1. fused_vision_rope_3d tests
# ============================================================================

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("cos_half", [False, True])
def test_vision_rope_3d_qkv_unbind_noncontiguous(dtype, interleaved, cos_half):
    torch.manual_seed(42)
    B, S, H, D = 2, 129, 12, 64
    qkv_ref = torch.randn(B, S, 3, H, D, device="cuda", dtype=dtype, requires_grad=True)
    qkv_ppu = qkv_ref.detach().clone().requires_grad_(True)

    angles = torch.randn(B, S, D // 2 if cos_half else D, device="cuda", dtype=torch.float32)
    cos = torch.cos(angles).to(dtype)
    sin = torch.sin(angles).to(dtype)

    q_r, k_r, _ = qkv_ref.unbind(dim=2)
    q_p, k_p, _ = qkv_ppu.unbind(dim=2)
    assert not q_p.is_contiguous() and not k_p.is_contiguous()

    qo_r, ko_r = _ref_rope(q_r, cos, sin, interleaved), _ref_rope(k_r, cos, sin, interleaved)
    qo_p, ko_p = fused_vision_rope_3d(q_p, k_p, cos, sin, interleaved=interleaved)

    tol = _tols(dtype)
    torch.testing.assert_close(qo_p, qo_r, **tol)
    torch.testing.assert_close(ko_p, ko_r, **tol)

    dq_out = torch.randn_like(qo_p)
    dk_out = torch.randn_like(ko_p)
    (qo_r * dq_out + ko_r * dk_out).sum().backward()
    (qo_p * dq_out + ko_p * dk_out).sum().backward()
    torch.testing.assert_close(qkv_ppu.grad, qkv_ref.grad, **tol)


@pytest.mark.parametrize("shape_cfg", [
    # (unbatched, B, S, Hq, Hk, D, interleaved, phase_dtype)
    (True, 1, 256, 16, 16, 72, False, torch.float32),   # Qwen2.5-VL vision SHD, D=72, FP32 phase
    (True, 1, 137, 8, 4, 80, False, torch.bfloat16),    # SHD GQA unaligned seq
    (False, 2, 96, 16, 4, 128, True, torch.float32),    # Wan2.2/DiT BSHD GQA interleaved
    (False, 2, 33, 6, 6, 30, False, torch.float32),     # Non-vectorizable head_dim=30 (scalar path)
    (False, 2, 33, 6, 6, 30, True, torch.float32),      # Non-vectorizable interleaved head_dim=30
])
def test_vision_rope_3d_shapes_gqa_and_scalar(shape_cfg):
    torch.manual_seed(123)
    unbatched, B, S, Hq, Hk, D, interleaved, phase_dtype = shape_cfg
    dtype = torch.bfloat16
    if unbatched:
        q_r = torch.randn(S, Hq, D, device="cuda", dtype=dtype, requires_grad=True)
        k_r = torch.randn(S, Hk, D, device="cuda", dtype=dtype, requires_grad=True)
        angles = torch.randn(S, D, device="cuda", dtype=torch.float32)
    else:
        q_r = torch.randn(B, S, Hq, D, device="cuda", dtype=dtype, requires_grad=True)
        k_r = torch.randn(B, S, Hk, D, device="cuda", dtype=dtype, requires_grad=True)
        angles = torch.randn(1, S, D, device="cuda", dtype=torch.float32)
    q_p = q_r.detach().clone().requires_grad_(True)
    k_p = k_r.detach().clone().requires_grad_(True)
    cos = torch.cos(angles).to(phase_dtype)
    sin = torch.sin(angles).to(phase_dtype)

    qo_r, ko_r = _ref_rope(q_r, cos, sin, interleaved), _ref_rope(k_r, cos, sin, interleaved)
    qo_p, ko_p = fused_vision_rope_3d(q_p, k_p, cos, sin, interleaved=interleaved)

    tol = _tols(dtype)
    torch.testing.assert_close(qo_p, qo_r, **tol)
    torch.testing.assert_close(ko_p, ko_r, **tol)

    dq_out = torch.randn_like(qo_p)
    dk_out = torch.randn_like(ko_p)
    (qo_r * dq_out).sum().backward()
    (qo_p * dq_out).sum().backward()
    torch.testing.assert_close(q_p.grad, q_r.grad, **tol)
    # Only q_out contributed to loss, so k_p.grad should be None or zeros
    assert k_p.grad is None or torch.all(k_p.grad == 0)


@pytest.mark.parametrize("interleaved", [False, True])
def test_vision_rope_3d_gradcheck_fp64(interleaved):
    torch.manual_seed(7)
    qkv = torch.randn(2, 5, 3, 2, 8, device="cuda", dtype=torch.float64, requires_grad=True)
    cos = torch.randn(2, 5, 8, device="cuda", dtype=torch.float64)
    sin = torch.randn(2, 5, 8, device="cuda", dtype=torch.float64)

    def fn(qkv_in):
        q, k, _ = qkv_in.unbind(dim=2)
        qo, ko = fused_vision_rope_3d(q, k, cos, sin, interleaved=interleaved)
        return qo, ko

    assert torch.autograd.gradcheck(fn, (qkv,), eps=1e-6, atol=1e-5, rtol=1e-4)


# ============================================================================
# 2. fused_swiglu & fused_swiglu_packed tests
# ============================================================================

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(256, 4096), (1025, 1537), (64, 14336)])
def test_swiglu_split_fwd_bwd(dtype, shape):
    torch.manual_seed(11)
    g_r = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    u_r = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    g_p = g_r.detach().clone().requires_grad_(True)
    u_p = u_r.detach().clone().requires_grad_(True)

    y_r = _ref_swiglu(g_r, u_r)
    y_p = fused_swiglu(g_p, u_p)

    tol = _tols(dtype)
    torch.testing.assert_close(y_p, y_r, **tol)

    dy = torch.randn_like(y_p)
    (y_r * dy).sum().backward()
    (y_p * dy).sum().backward()
    torch.testing.assert_close(g_p.grad, g_r.grad, **tol)
    torch.testing.assert_close(u_p.grad, u_r.grad, **tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(256, 2 * 4096), (1025, 2 * 1537)])
def test_swiglu_packed_fwd_bwd(dtype, shape):
    torch.manual_seed(19)
    gu_r = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    gu_p = gu_r.detach().clone().requires_grad_(True)

    g_r, u_r = gu_r.chunk(2, dim=-1)
    y_r = _ref_swiglu(g_r, u_r)
    y_p = fused_swiglu_packed(gu_p)

    tol = _tols(dtype)
    torch.testing.assert_close(y_p, y_r, **tol)

    dy = torch.randn_like(y_p)
    (y_r * dy).sum().backward()
    (y_p * dy).sum().backward()
    torch.testing.assert_close(gu_p.grad, gu_r.grad, **tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_swiglu_extreme_overflow_safety(dtype):
    """Extreme gate values (+80, -80, +100, -100) must produce 0 NaN and 0 Inf in fwd & bwd."""
    vals = [-100.0, -88.7, -80.0, -50.0, -1.0, 0.0, 1.0, 50.0, 80.0, 88.7, 100.0]
    if dtype != torch.float16:
        vals += [-500.0, 500.0]
    g = torch.tensor(vals * 16, device="cuda", dtype=dtype, requires_grad=True)
    u = torch.full_like(g, 0.5, requires_grad=True)

    y = fused_swiglu(g, u)
    assert torch.isfinite(y).all(), f"Non-finite SwiGLU fwd output for {dtype}: {y}"

    dy = torch.ones_like(y)
    y.backward(dy)
    assert torch.isfinite(g.grad).all(), f"Non-finite SwiGLU dgate for {dtype}: {g.grad}"
    assert torch.isfinite(u.grad).all(), f"Non-finite SwiGLU dup for {dtype}: {u.grad}"

    # Verify numerical accuracy against exact FP64 reference
    g64 = g.detach().double().requires_grad_(True)
    u64 = u.detach().double().requires_grad_(True)
    y64 = F.silu(g64) * u64
    y64.backward(torch.ones_like(y64))

    tol = _tols(dtype)
    torch.testing.assert_close(y.float(), y64.to(dtype).float(), **tol)
    torch.testing.assert_close(g.grad.float(), g64.grad.to(dtype).float(), **tol)
    torch.testing.assert_close(u.grad.float(), u64.grad.to(dtype).float(), **tol)


def test_swiglu_gradcheck_fp64():
    torch.manual_seed(23)
    g = torch.randn(4, 13, device="cuda", dtype=torch.float64, requires_grad=True)
    u = torch.randn(4, 13, device="cuda", dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fused_swiglu, (g, u), eps=1e-6, atol=1e-5, rtol=1e-4)

    gu = torch.randn(4, 26, device="cuda", dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fused_swiglu_packed, (gu,), eps=1e-6, atol=1e-5, rtol=1e-4)


# ============================================================================
# 3. fused_rmsnorm tests
# ============================================================================

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("H", [1024, 1536, 1537, 2048, 3072, 3584, 4096, 5120, 7168])
def test_rmsnorm_hidden_sizes_fwd_bwd(dtype, H):
    torch.manual_seed(31 + H)
    M = 64
    x_r = torch.randn(M, H, device="cuda", dtype=dtype, requires_grad=True)
    w_r = (torch.randn(H, device="cuda", dtype=dtype) * 0.2 + 1.0).requires_grad_(True)
    x_p = x_r.detach().clone().requires_grad_(True)
    w_p = w_r.detach().clone().requires_grad_(True)

    y_r, rstd_r = _ref_rmsnorm(x_r, w_r, eps=1e-6)
    y_p, rstd_p = fused_rmsnorm_fwd(x_p, w_p, eps=1e-6)

    tol = _tols(dtype)
    torch.testing.assert_close(y_p, y_r, **tol)
    torch.testing.assert_close(rstd_p, rstd_r, atol=1e-4, rtol=1e-4)

    dy = torch.randn_like(y_p) * 0.1
    (y_r * dy).sum().backward()
    (y_p * dy).sum().backward()
    torch.testing.assert_close(x_p.grad, x_r.grad, **tol)
    torch.testing.assert_close(w_p.grad, w_r.grad, atol=5e-2 if dtype != torch.float32 else 1e-4, rtol=3e-2 if dtype != torch.float32 else 1e-4)


def test_rmsnorm_mixed_precision_unweighted_and_large_H():
    torch.manual_seed(37)
    # Mixed precision: BF16 x, FP32 weight
    x_r = torch.randn(2, 64, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_r = torch.ones(4096, device="cuda", dtype=torch.float32, requires_grad=True)
    x_p = x_r.detach().clone().requires_grad_(True)
    w_p = w_r.detach().clone().requires_grad_(True)
    y_r, _ = _ref_rmsnorm(x_r, w_r)
    y_p = fused_rmsnorm(x_p, w_p)
    dy = torch.randn_like(y_p) * 0.1
    (y_r * dy).sum().backward()
    (y_p * dy).sum().backward()
    torch.testing.assert_close(y_p, y_r, **_tols(torch.bfloat16))
    torch.testing.assert_close(x_p.grad, x_r.grad, **_tols(torch.bfloat16))
    torch.testing.assert_close(w_p.grad, w_r.grad, atol=5e-2, rtol=3e-2)

    # Large H > 8192 (generic path) & unweighted
    xl_r = torch.randn(16, 9216, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    xl_p = xl_r.detach().clone().requires_grad_(True)
    yl_r, _ = _ref_rmsnorm(xl_r, None)
    yl_p = fused_rmsnorm(xl_p, None)
    dyl = torch.randn_like(yl_p) * 0.1
    (yl_r * dyl).sum().backward()
    (yl_p * dyl).sum().backward()
    torch.testing.assert_close(yl_p, yl_r, **_tols(torch.bfloat16))
    torch.testing.assert_close(xl_p.grad, xl_r.grad, **_tols(torch.bfloat16))


def test_rmsnorm_gradcheck_fp64():
    torch.manual_seed(41)
    x = torch.randn(3, 5, 17, device="cuda", dtype=torch.float64, requires_grad=True)
    w = torch.randn(17, device="cuda", dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: fused_rmsnorm(a, b, 1e-6), (x, w), eps=1e-6, atol=1e-5, rtol=1e-4)


# ============================================================================
# 4. fused_dit_adaln_modulate tests
# ============================================================================

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize("cond_mode", ["per_batch", "per_batch_3d", "per_token"])
@pytest.mark.parametrize("H", [1536, 1537, 3072])
def test_dit_adaln_modulate_fwd_bwd(dtype, norm_type, cond_mode, H):
    torch.manual_seed(53 + H)
    B, S = 2, 64
    x_r = torch.randn(B, S, H, device="cuda", dtype=dtype, requires_grad=True)
    if cond_mode == "per_batch":
        c_shape = (B, H)
    elif cond_mode == "per_batch_3d":
        c_shape = (B, 1, H)
    else:
        c_shape = (B, S, H)
    sc_r = (torch.randn(c_shape, device="cuda", dtype=dtype) * 0.2).requires_grad_(True)
    sh_r = (torch.randn(c_shape, device="cuda", dtype=dtype) * 0.2).requires_grad_(True)

    x_p = x_r.detach().clone().requires_grad_(True)
    sc_p = sc_r.detach().clone().requires_grad_(True)
    sh_p = sh_r.detach().clone().requires_grad_(True)

    y_r = _ref_adaln(x_r, sc_r, sh_r, weight=None, eps=1e-6, norm_type=norm_type)
    y_p = fused_dit_adaln_modulate(x_p, sc_p, sh_p, weight=None, eps=1e-6, norm_type=norm_type)

    tol = _tols(dtype)
    torch.testing.assert_close(y_p, y_r, **tol)

    dy = torch.randn_like(y_p) * 0.1
    (y_r * dy).sum().backward()
    (y_p * dy).sum().backward()

    torch.testing.assert_close(x_p.grad, x_r.grad, **tol)
    grad_tol = dict(atol=5e-2, rtol=3e-2) if dtype != torch.float32 else dict(atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sc_p.grad, sc_r.grad, **grad_tol)
    torch.testing.assert_close(sh_p.grad, sh_r.grad, **grad_tol)


@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("with_weight", [False, True])
def test_dit_adaln_modulate_gradcheck_fp64(norm_type, per_token, with_weight):
    torch.manual_seed(61)
    B, S, H = 2, 5, 13
    x = torch.randn(B, S, H, device="cuda", dtype=torch.float64, requires_grad=True)
    c_shape = (B, S, H) if per_token else (B, H)
    sc = torch.randn(c_shape, device="cuda", dtype=torch.float64, requires_grad=True)
    sh = torch.randn(c_shape, device="cuda", dtype=torch.float64, requires_grad=True)
    if with_weight:
        w = torch.randn(H, device="cuda", dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b, c, d: fused_dit_adaln_modulate(a, b, c, weight=d, eps=1e-6, norm_type=norm_type),
            (x, sc, sh, w),
            eps=1e-6, atol=1e-5, rtol=1e-4,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda a, b, c: fused_dit_adaln_modulate(a, b, c, weight=None, eps=1e-6, norm_type=norm_type),
            (x, sc, sh),
            eps=1e-6, atol=1e-5, rtol=1e-4,
        )


# ============================================================================
# 5. Framework Integrations & End-to-End 5-Step Training Parity
# ============================================================================

def test_veomni_transformers_patch_reversible_and_parity():
    transformers = pytest.importorskip("transformers")
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as q25

    disable_veomni_ppu_ops()
    assert not is_veomni_ppu_enabled()

    orig_norm_fwd = q25.Qwen2RMSNorm.forward
    orig_mlp_fwd = q25.Qwen2_5_VLMLP.forward
    orig_vrope = q25.apply_rotary_pos_emb_vision
    orig_mrope = q25.apply_multimodal_rotary_pos_emb

    torch.manual_seed(71)
    norm = q25.Qwen2RMSNorm(1024, eps=1e-6).to("cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 32, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_eager = norm(x)
    y_eager.sum().backward()
    gx_eager = x.grad.clone()
    gw_eager = norm.weight.grad.clone()

    q = torch.randn(2, 8, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 8, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos_m = torch.randn(3, 2, 32, 64, device="cuda", dtype=torch.bfloat16)
    sin_m = torch.randn(3, 2, 32, 64, device="cuda", dtype=torch.bfloat16)
    qo_e, ko_e = q25.apply_multimodal_rotary_pos_emb(q, k, cos_m, sin_m, mrope_section=[8, 12, 12], unsqueeze_dim=1)
    (qo_e.sum() + ko_e.sum()).backward()
    gq_e, gk_e = q.grad.clone(), k.grad.clone()

    info = enable_veomni_ppu_ops()
    try:
        assert is_veomni_ppu_enabled()
        assert len(info["transformers_patched"]) > 0
        assert getattr(q25.Qwen2RMSNorm.forward, "_ppu_patched", False)
        assert getattr(q25.Qwen2_5_VLMLP.forward, "_ppu_patched", False)
        assert getattr(q25.apply_rotary_pos_emb_vision, "_ppu_patched", False)
        assert getattr(q25.apply_multimodal_rotary_pos_emb, "_ppu_patched", False)

        norm.zero_grad()
        x2 = x.detach().clone().requires_grad_(True)
        y_ppu = norm(x2)
        y_ppu.sum().backward()
        torch.testing.assert_close(y_ppu, y_eager, atol=2.5e-2, rtol=2.5e-2)
        torch.testing.assert_close(x2.grad, gx_eager, atol=2.5e-2, rtol=2.5e-2)
        torch.testing.assert_close(norm.weight.grad, gw_eager, atol=5e-2, rtol=3e-2)

        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        qo_p, ko_p = q25.apply_multimodal_rotary_pos_emb(q2, k2, cos_m, sin_m, mrope_section=[8, 12, 12], unsqueeze_dim=1)
        (qo_p.sum() + ko_p.sum()).backward()
        torch.testing.assert_close(qo_p, qo_e, atol=2.5e-2, rtol=2.5e-2)
        torch.testing.assert_close(ko_p, ko_e, atol=2.5e-2, rtol=2.5e-2)
        torch.testing.assert_close(q2.grad, gq_e, atol=2.5e-2, rtol=2.5e-2)
        torch.testing.assert_close(k2.grad, gk_e, atol=2.5e-2, rtol=2.5e-2)
    finally:
        restored = disable_veomni_ppu_ops()
        assert restored > 0
        assert not is_veomni_ppu_enabled()
        assert q25.Qwen2RMSNorm.forward is orig_norm_fwd
        assert q25.Qwen2_5_VLMLP.forward is orig_mlp_fwd
        assert q25.apply_rotary_pos_emb_vision is orig_vrope
        assert q25.apply_multimodal_rotary_pos_emb is orig_mrope


def test_veomni_multimodal_block_fwd_bwd_parity():
    torch.manual_seed(83)
    blk_eager = VeOmniMultimodalBlock(hidden_size=512, num_heads=8, intermediate_size=1344, use_ppu_ops=False).to(
        "cuda", dtype=torch.bfloat16
    )
    blk_ppu = copy.deepcopy(blk_eager)
    blk_ppu.use_ppu_ops = True

    B, S, H, D = 2, 64, 512, 64
    x_e = torch.randn(B, S, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_p = x_e.detach().clone().requires_grad_(True)
    angles = torch.randn(B, S, D, device="cuda", dtype=torch.float32)
    cos, sin = torch.cos(angles).bfloat16(), torch.sin(angles).bfloat16()

    y_e = blk_eager(x_e, cos, sin)
    y_p = blk_ppu(x_p, cos, sin)
    torch.testing.assert_close(y_p, y_e, atol=4e-2, rtol=3e-2)

    dy = torch.randn_like(y_e) * 0.05
    (y_e * dy).sum().backward()
    (y_p * dy).sum().backward()
    torch.testing.assert_close(x_p.grad, x_e.grad, atol=5e-2, rtol=4e-2)
    for (n_e, p_e), (n_p, p_p) in zip(blk_eager.named_parameters(), blk_ppu.named_parameters()):
        assert n_e == n_p
        torch.testing.assert_close(p_p.grad, p_e.grad, atol=5e-2, rtol=4e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_e2e_5step_multimodal_dit_vla_training_loop(dtype):
    """5-step end-to-end WAM/VLA DiT training loop comparing loss & parameter updates vs eager PyTorch."""
    torch.manual_seed(97)
    B, S, H, num_heads = 2, 64, 512, 8
    head_dim = H // num_heads

    model_eager = WamDiTModel(
        num_layers=2, hidden_size=H, num_heads=num_heads, mlp_hidden_size=1344, use_ppu_ops=False
    ).to("cuda", dtype=dtype)
    model_ppu = copy.deepcopy(model_eager)
    patched_count = enable_wam_dit_ppu_ops(model_ppu)
    assert patched_count == 2

    opt_eager = torch.optim.AdamW(model_eager.parameters(), lr=1e-3)
    opt_ppu = torch.optim.AdamW(model_ppu.parameters(), lr=1e-3)

    angles = torch.randn(B, S, head_dim // 2, device="cuda", dtype=torch.float32)
    cos, sin = torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)

    losses_eager = []
    losses_ppu = []
    for step in range(5):
        torch.manual_seed(1000 + step)
        x = torch.randn(B, S, H, device="cuda", dtype=dtype)
        cond = torch.randn(B, H, device="cuda", dtype=dtype)
        target = torch.randn(B, S, H, device="cuda", dtype=dtype)

        opt_eager.zero_grad()
        out_e = model_eager(x, cond, cos, sin)
        loss_e = F.mse_loss(out_e.float(), target.float())
        loss_e.backward()
        opt_eager.step()

        opt_ppu.zero_grad()
        out_p = model_ppu(x, cond, cos, sin)
        loss_p = F.mse_loss(out_p.float(), target.float())
        loss_p.backward()
        opt_ppu.step()

        losses_eager.append(loss_e.item())
        losses_ppu.append(loss_p.item())
        assert math.isfinite(loss_p.item())

    # Verify loss parity across all 5 training steps
    loss_tol = 1e-4 if dtype == torch.float32 else 2e-2
    for step, (le, lp) in enumerate(zip(losses_eager, losses_ppu)):
        assert abs(lp - le) <= loss_tol, f"Step {step} loss mismatch ({dtype}): eager={le}, ppu={lp}"

    # Verify final parameter parity after 5 optimizer steps
    param_tol = dict(atol=2e-4, rtol=2e-4) if dtype == torch.float32 else dict(atol=3e-2, rtol=3e-2)
    for (n_e, p_e), (n_p, p_p) in zip(model_eager.named_parameters(), model_ppu.named_parameters()):
        assert n_e == n_p
        torch.testing.assert_close(p_p, p_e, **param_tol)

    # Verify clean reversible unpatching
    unpatched = disable_wam_dit_ppu_ops(model_ppu)
    assert unpatched == 2
    assert all(not b.use_ppu_ops for b in model_ppu.blocks)


# ============================================================================
# 6. Audit Regression Tests (P0 / P1 / P2 hardening)
# ============================================================================

def test_rope_expanded_and_sliced_fp16_cos_cast_to_fp32():
    """[P0] Expanded & sliced FP16 cos with FP32 sin must compute strides AFTER dtype cast."""
    torch.manual_seed(201)
    q = torch.ones(2, 1, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    k = torch.ones(2, 1, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)

    # Case 1: Expanded FP16 cos (stride=(1, 0)) + FP32 sin
    cos_exp = torch.tensor([[1.0], [3.0]], device="cuda", dtype=torch.float16).expand(2, 4)
    sin_f32 = torch.full((2, 4), 0.25, device="cuda", dtype=torch.float32)
    qo_p, ko_p = fused_vision_rope_3d(q, k, cos_exp, sin_f32, interleaved=False)
    qo_r, ko_r = _ref_rope(q_r, cos_exp, sin_f32, False), _ref_rope(k_r, cos_exp, sin_f32, False)
    torch.testing.assert_close(qo_p, qo_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ko_p, ko_r, atol=1e-5, rtol=1e-5)
    (qo_p.sum() + ko_p.sum()).backward()
    (qo_r.sum() + ko_r.sum()).backward()
    torch.testing.assert_close(q.grad, q_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k.grad, k_r.grad, atol=1e-5, rtol=1e-5)

    # Case 2: Large-stride sliced FP16 cos[:, :4] (stride=(4096, 1)) + FP32 sin (would OOB if old strides reused!)
    cos_sliced = torch.rand(2, 4096, device="cuda", dtype=torch.float16)[:, :4]
    q2 = torch.ones(2, 1, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    k2 = torch.ones(2, 1, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    q2_r = q2.detach().clone().requires_grad_(True)
    k2_r = k2.detach().clone().requires_grad_(True)
    qo2_p, ko2_p = fused_vision_rope_3d(q2, k2, cos_sliced, sin_f32, interleaved=False)
    qo2_r, ko2_r = _ref_rope(q2_r, cos_sliced, sin_f32, False), _ref_rope(k2_r, cos_sliced, sin_f32, False)
    torch.testing.assert_close(qo2_p, qo2_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ko2_p, ko2_r, atol=1e-5, rtol=1e-5)
    (qo2_p.sum() + ko2_p.sum()).backward()
    (qo2_r.sum() + ko2_r.sum()).backward()
    torch.testing.assert_close(q2.grad, q2_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k2.grad, k2_r.grad, atol=1e-5, rtol=1e-5)


def test_rope_broadcast_seq1_cos_sin():
    """[P1] Vision RoPE supports cos/sin=[1, D] broadcast across sequence length."""
    torch.manual_seed(202)
    S, H, D = 32, 8, 64
    q_r = torch.randn(S, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_r = torch.randn(S, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q_p = q_r.detach().clone().requires_grad_(True)
    k_p = k_r.detach().clone().requires_grad_(True)

    angles = torch.randn(1, D, device="cuda", dtype=torch.float32)
    cos = torch.cos(angles).bfloat16()
    sin = torch.sin(angles).bfloat16()

    qo_r, ko_r = _ref_rope(q_r, cos, sin, False), _ref_rope(k_r, cos, sin, False)
    qo_p, ko_p = fused_vision_rope_3d(q_p, k_p, cos, sin, interleaved=False)
    torch.testing.assert_close(qo_p, qo_r, **_tols(torch.bfloat16))
    torch.testing.assert_close(ko_p, ko_r, **_tols(torch.bfloat16))

    dq, dk = torch.randn_like(qo_p), torch.randn_like(ko_p)
    (qo_r * dq + ko_r * dk).sum().backward()
    (qo_p * dq + ko_p * dk).sum().backward()
    torch.testing.assert_close(q_p.grad, q_r.grad, **_tols(torch.bfloat16))
    torch.testing.assert_close(k_p.grad, k_r.grad, **_tols(torch.bfloat16))


def test_adaln_mixed_dtype_no_fp32_downcast():
    """[P1] AdaLN with BF16 scale + FP32 shift/weight must NOT downcast FP32 shift/weight."""
    torch.manual_seed(203)
    B, S, H = 2, 32, 256
    x_r = torch.randn(B, S, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sc_r = (torch.randn(B, H, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    # Fine FP32 shift/weight increments that would be lost if downcast to BF16!
    sh_r = (torch.full((B, H), 1.0, device="cuda", dtype=torch.float32) + 1e-4).requires_grad_(True)
    w_r = (torch.full((H,), 1.0, device="cuda", dtype=torch.float32) + 1e-4).requires_grad_(True)

    x_p = x_r.detach().clone().requires_grad_(True)
    sc_p = sc_r.detach().clone().requires_grad_(True)
    sh_p = sh_r.detach().clone().requires_grad_(True)
    w_p = w_r.detach().clone().requires_grad_(True)

    y_r = _ref_adaln(x_r, sc_r, sh_r, weight=w_r, eps=1e-6, norm_type="layernorm")
    y_p = fused_dit_adaln_modulate(x_p, sc_p, sh_p, weight=w_p, eps=1e-6, norm_type="layernorm")
    assert y_p.dtype == torch.bfloat16
    torch.testing.assert_close(y_p, y_r, **_tols(torch.bfloat16))

    dy = torch.randn_like(y_p) * 0.1
    (y_r * dy).sum().backward()
    (y_p * dy).sum().backward()
    assert sc_p.grad.dtype == torch.bfloat16
    assert sh_p.grad.dtype == torch.float32
    assert w_p.grad.dtype == torch.float32
    torch.testing.assert_close(x_p.grad, x_r.grad, **_tols(torch.bfloat16))
    torch.testing.assert_close(sc_p.grad, sc_r.grad, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(sh_p.grad, sh_r.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(w_p.grad, w_r.grad, atol=5e-2, rtol=3e-2)


def test_rmsnorm_fp64_x_fp32_weight_mixed_dtype():
    """[P2] FP64 x + FP32 weight must promote cleanly and return exact grad dtypes."""
    torch.manual_seed(204)
    x_r = torch.randn(8, 64, device="cuda", dtype=torch.float64, requires_grad=True)
    w_r = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    x_p = x_r.detach().clone().requires_grad_(True)
    w_p = w_r.detach().clone().requires_grad_(True)

    # Exact FP64 reference
    xf = x_r
    rstd_r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y_r = xf * rstd_r * w_r.double()

    y_p, rstd_p = fused_rmsnorm_fwd(x_p, w_p, eps=1e-6)
    assert y_p.dtype == torch.float64
    torch.testing.assert_close(y_p, y_r, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(rstd_p, rstd_r.squeeze(-1), atol=1e-10, rtol=1e-10)

    dy = torch.randn_like(y_p)
    (y_r * dy).sum().backward()
    (y_p * dy).sum().backward()
    assert x_p.grad.dtype == torch.float64
    assert w_p.grad.dtype == torch.float32
    torch.testing.assert_close(x_p.grad, x_r.grad, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(w_p.grad, w_r.grad, atol=1e-5, rtol=1e-5)


def test_zero_hidden_dim_H0_rmsnorm_and_adaln():
    """[P2] H=0 must not divide by zero, and RMSNorm rstd must be NaN matching eager."""
    x = torch.empty(4, 0, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.empty(0, device="cuda", dtype=torch.float32, requires_grad=True)
    y, rstd = fused_rmsnorm_fwd(x, w, eps=1e-6)
    assert y.shape == (4, 0)
    assert rstd.shape == (4,)
    assert torch.isnan(rstd).all()
    y.sum().backward()
    assert x.grad.shape == (4, 0)
    assert w.grad.shape == (0,)

    xa = torch.empty(2, 4, 0, device="cuda", dtype=torch.float32, requires_grad=True)
    sc = torch.empty(2, 4, 0, device="cuda", dtype=torch.float32, requires_grad=True)
    sh = torch.empty(2, 4, 0, device="cuda", dtype=torch.float32, requires_grad=True)
    ya = fused_dit_adaln_modulate(xa, sc, sh)
    assert ya.shape == (2, 4, 0)
    ya.sum().backward()
    assert xa.grad.shape == (2, 4, 0)
    assert sc.grad.shape == (2, 4, 0)
    assert sh.grad.shape == (2, 4, 0)


def test_resolve_neg_all_four_kernels():
    """[P2] Negated tensor views (torch.neg view / is_neg) must be resolved across all 4 kernels."""
    torch.manual_seed(205)
    # PyTorch produces a neg-bit view via conj/neg on complex or internal neg; test explicit neg view via torch._neg_view
    def _neg_view(t: torch.Tensor) -> torch.Tensor:
        v = torch._neg_view(t)
        assert v.is_neg()
        return v

    # 1. RoPE
    q_base = torch.randn(2, 16, 4, 32, device="cuda", dtype=torch.float32)
    k_base = torch.randn(2, 16, 4, 32, device="cuda", dtype=torch.float32)
    cos_base = torch.randn(2, 16, 32, device="cuda", dtype=torch.float32)
    sin_base = torch.randn(2, 16, 32, device="cuda", dtype=torch.float32)
    qn, kn = _neg_view(q_base).requires_grad_(True), _neg_view(k_base).requires_grad_(True)
    qo_p, ko_p = fused_vision_rope_3d(qn, kn, _neg_view(cos_base), _neg_view(sin_base))
    qo_r, ko_r = _ref_rope(-q_base, -cos_base, -sin_base, False), _ref_rope(-k_base, -cos_base, -sin_base, False)
    torch.testing.assert_close(qo_p, qo_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ko_p, ko_r, atol=1e-5, rtol=1e-5)

    # 2. SwiGLU
    g_base = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    u_base = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    dy_base = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    gn = _neg_view(g_base).detach().requires_grad_(True)
    un = _neg_view(u_base).detach().requires_grad_(True)
    # Detach clears neg, so pass _neg_view directly into kernel via non-leaf / function input
    g_leaf = g_base.clone().requires_grad_(True)
    u_leaf = u_base.clone().requires_grad_(True)
    y_p = fused_swiglu(torch._neg_view(g_leaf), torch._neg_view(u_leaf))
    y_p.backward(torch._neg_view(dy_base))
    g_ref = g_base.clone().requires_grad_(True)
    u_ref = u_base.clone().requires_grad_(True)
    y_r = _ref_swiglu(-g_ref, -u_ref)
    y_r.backward(-dy_base)
    torch.testing.assert_close(y_p, y_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_leaf.grad, g_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(u_leaf.grad, u_ref.grad, atol=1e-5, rtol=1e-5)

    # 3. RMSNorm
    x_base = torch.randn(16, 128, device="cuda", dtype=torch.float32)
    w_base = torch.randn(128, device="cuda", dtype=torch.float32)
    dy_rms = torch.randn(16, 128, device="cuda", dtype=torch.float32)
    x_leaf = x_base.clone().requires_grad_(True)
    w_leaf = w_base.clone().requires_grad_(True)
    yn_p = fused_rmsnorm(torch._neg_view(x_leaf), torch._neg_view(w_leaf))
    yn_p.backward(torch._neg_view(dy_rms))
    x_ref = x_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    yn_r, _ = _ref_rmsnorm(-x_ref, -w_ref)
    yn_r.backward(-dy_rms)
    torch.testing.assert_close(yn_p, yn_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_leaf.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_leaf.grad, w_ref.grad, atol=1e-4, rtol=1e-4)

    # 4. AdaLN
    xa_base = torch.randn(2, 16, 128, device="cuda", dtype=torch.float32)
    sc_base = torch.randn(2, 128, device="cuda", dtype=torch.float32)
    sh_base = torch.randn(2, 128, device="cuda", dtype=torch.float32)
    dya = torch.randn(2, 16, 128, device="cuda", dtype=torch.float32)
    xa_l = xa_base.clone().requires_grad_(True)
    sc_l = sc_base.clone().requires_grad_(True)
    sh_l = sh_base.clone().requires_grad_(True)
    ya_p = fused_dit_adaln_modulate(torch._neg_view(xa_l), torch._neg_view(sc_l), torch._neg_view(sh_l))
    ya_p.backward(torch._neg_view(dya))
    xa_r = xa_base.clone().requires_grad_(True)
    sc_r = sc_base.clone().requires_grad_(True)
    sh_r = sh_base.clone().requires_grad_(True)
    ya_r = _ref_adaln(-xa_r, -sc_r, -sh_r)
    ya_r.backward(-dya)
    torch.testing.assert_close(ya_p, ya_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xa_l.grad, xa_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sc_l.grad, sc_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sh_l.grad, sh_r.grad, atol=1e-4, rtol=1e-4)


def test_swiglu_fp64_extreme_dy_no_intermediate_overflow():
    """[P2] FP64 SwiGLU backward with g=2.0, up=0.5, dy=DBL_MAX must stay finite (no dy*dsilu overflow)."""
    dbl_max = torch.finfo(torch.float64).max
    g = torch.tensor([2.0, 2.0, -2.0, 1.5], device="cuda", dtype=torch.float64, requires_grad=True)
    u = torch.tensor([0.5, 0.25, 0.5, 0.4], device="cuda", dtype=torch.float64, requires_grad=True)
    dy = torch.tensor([dbl_max, dbl_max, dbl_max, dbl_max], device="cuda", dtype=torch.float64)

    y = fused_swiglu(g, u)
    y.backward(dy)
    assert torch.isfinite(g.grad).all(), f"Expected finite FP64 dgate, got {g.grad}"

    # Verify numerical accuracy against exact analytical derivative associated as dy * (u * dsilu)
    sig = torch.sigmoid(g.detach())
    dsilu = sig * (1.0 + g.detach() * (1.0 - sig))
    expected_dg = dy * (u.detach() * dsilu)
    torch.testing.assert_close(g.grad, expected_dg, rtol=1e-12, atol=0.0)


def test_adaln_large_batch_over_65535_grid_y_limit():
    """[P2] AdaLN backward with B=70000 (>65535 CUDA grid.y limit) must succeed via 1D flattened grid."""
    torch.manual_seed(206)
    B, S, H = 70000, 1, 16
    x_r = torch.randn(B, S, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sc_r = torch.randn(B, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sh_r = torch.randn(B, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_p = x_r.detach().clone().requires_grad_(True)
    sc_p = sc_r.detach().clone().requires_grad_(True)
    sh_p = sh_r.detach().clone().requires_grad_(True)

    y_r = _ref_adaln(x_r, sc_r, sh_r, norm_type="layernorm")
    y_p = fused_dit_adaln_modulate(x_p, sc_p, sh_p, norm_type="layernorm")
    dy = torch.randn_like(y_p) * 0.1
    (y_r * dy).sum().backward()
    (y_p * dy).sum().backward()

    torch.testing.assert_close(y_p, y_r, **_tols(torch.bfloat16))
    torch.testing.assert_close(x_p.grad, x_r.grad, **_tols(torch.bfloat16))
    torch.testing.assert_close(sc_p.grad, sc_r.grad, **_tols(torch.bfloat16))
    torch.testing.assert_close(sh_p.grad, sh_r.grad, **_tols(torch.bfloat16))


def test_patched_hf_mixed_dtype_rmsnorm_mlp_and_vision_rope_parity():
    """[P1] Verify patched HF RMSNorm (FP32 weight + BF16 x), MLP, and Vision RoPE (incl. cos=[1, D]) fwd+bwd+dtype."""
    pytest.importorskip("transformers")
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as q25
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig

    disable_veomni_ppu_ops()
    torch.manual_seed(207)

    # 1. Mixed-dtype Qwen2RMSNorm (FP32 weight + BF16 input -> upstream returns FP32!)
    norm_mixed = q25.Qwen2RMSNorm(256, eps=1e-6).to("cuda", dtype=torch.float32)
    x_bf16 = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_e = norm_mixed(x_bf16)
    y_e.sum().backward()
    gx_e, gw_e = x_bf16.grad.clone(), norm_mixed.weight.grad.clone()

    # 2. Patched Qwen2_5_VLMLP (SiLU)
    cfg = Qwen2_5_VLVisionConfig(hidden_size=256, intermediate_size=512, hidden_act="silu")
    mlp = q25.Qwen2_5_VLMLP(cfg, bias=False).to("cuda", dtype=torch.bfloat16)
    xm_e = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ym_e = mlp(xm_e)
    dym = torch.randn_like(ym_e) * 0.1
    (ym_e * dym).sum().backward()
    gxm_e = xm_e.grad.clone()
    gmlp_e = {k: v.grad.clone() for k, v in mlp.named_parameters()}

    # 3. Patched apply_rotary_pos_emb_vision with broadcast cos/sin=[1, D]
    qv_e = torch.randn(32, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv_e = torch.randn(32, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos_bcast = torch.cos(torch.randn(1, 64, device="cuda", dtype=torch.float32)).bfloat16()
    sin_bcast = torch.sin(torch.randn(1, 64, device="cuda", dtype=torch.float32)).bfloat16()
    qvo_e, kvo_e = q25.apply_rotary_pos_emb_vision(qv_e, kv_e, cos_bcast, sin_bcast)
    dqv, dkv = torch.randn_like(qvo_e), torch.randn_like(kvo_e)
    (qvo_e * dqv + kvo_e * dkv).sum().backward()
    gqv_e, gkv_e = qv_e.grad.clone(), kv_e.grad.clone()

    # Test overlapping nested context managers too!
    with veomni_ppu_ops():
        with veomni_ppu_ops():
            assert is_veomni_ppu_enabled()
        # Outer context manager MUST still keep hooks enabled!
        assert is_veomni_ppu_enabled()

        # 1. Mixed-dtype RMSNorm matches upstream FP32 output dtype and grads
        norm_mixed.zero_grad()
        x2 = x_bf16.detach().clone().requires_grad_(True)
        y_p = norm_mixed(x2)
        assert y_p.dtype == y_e.dtype == torch.float32
        y_p.sum().backward()
        torch.testing.assert_close(y_p, y_e, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(x2.grad, gx_e, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(norm_mixed.weight.grad, gw_e, atol=1e-4, rtol=1e-4)

        # 2. Patched MLP fwd+bwd+dtype parity
        mlp.zero_grad()
        xm_p = xm_e.detach().clone().requires_grad_(True)
        ym_p = mlp(xm_p)
        assert ym_p.dtype == ym_e.dtype == torch.bfloat16
        (ym_p * dym).sum().backward()
        torch.testing.assert_close(ym_p, ym_e, **_tols(torch.bfloat16))
        torch.testing.assert_close(xm_p.grad, gxm_e, **_tols(torch.bfloat16))
        for k, v in mlp.named_parameters():
            torch.testing.assert_close(v.grad, gmlp_e[k], atol=4e-2, rtol=3e-2)

        # 3. Patched Vision RoPE with cos=[1, D] broadcast fwd+bwd+dtype parity
        qv_p = qv_e.detach().clone().requires_grad_(True)
        kv_p = kv_e.detach().clone().requires_grad_(True)
        qvo_p, kvo_p = q25.apply_rotary_pos_emb_vision(qv_p, kv_p, cos_bcast, sin_bcast)
        assert qvo_p.dtype == qvo_e.dtype and kvo_p.dtype == kvo_e.dtype
        (qvo_p * dqv + kvo_p * dkv).sum().backward()
        torch.testing.assert_close(qvo_p, qvo_e, **_tols(torch.bfloat16))
        torch.testing.assert_close(kvo_p, kvo_e, **_tols(torch.bfloat16))
        torch.testing.assert_close(qv_p.grad, gqv_e, **_tols(torch.bfloat16))
        torch.testing.assert_close(kv_p.grad, gkv_e, **_tols(torch.bfloat16))

    assert not is_veomni_ppu_enabled()


def test_veomni_registry_mock_enable_disable_reenable(monkeypatch):
    """[P1] Mock VeOmni registry must register 'rms_norm' and cleanly survive enable->disable->enable."""
    disable_veomni_ppu_ops()

    class _MockKernelSpec:
        def __init__(self, name, op_name, variant, factory, hardware):
            self.name = name
            self.op_name = op_name
            self.variant = variant
            self.factory = factory
            self.hardware = hardware

    class _MockHardwareReq:
        def __init__(self, device_type):
            self.device_type = device_type

    class _MockRegistry:
        def __init__(self):
            self._registry = {}

        def register(self, spec):
            key = (spec.op_name, spec.name, spec.variant)
            if key in self._registry:
                raise ValueError(f"Duplicate registration: {key}")
            self._registry[key] = spec

    class _MockBackendSpec:
        def __init__(self, entry, requires):
            self.entry = entry
            self.requires = requires

    class _MockOpCfg:
        def __init__(self):
            self.backends = {}

    reg = _MockRegistry()
    swiglu_cfg = _MockOpCfg()

    veomni_pkg = types.ModuleType("veomni")
    veomni_pkg.__path__ = []
    veomni_ops = types.ModuleType("veomni.ops")
    veomni_ops.__path__ = []
    veomni_kr = types.ModuleType("veomni.ops.kernel_registry")
    veomni_kr.KERNEL_REGISTRY = reg
    veomni_kr.HardwareRequirement = _MockHardwareReq
    veomni_kr.KernelSpec = _MockKernelSpec
    veomni_cfg_pkg = types.ModuleType("veomni.ops.config")
    veomni_cfg_pkg.__path__ = []
    veomni_cfg_reg = types.ModuleType("veomni.ops.config.registry")
    veomni_cfg_reg.BackendSpec = _MockBackendSpec
    veomni_cfg_reg.get_op = lambda op: swiglu_cfg

    for name, mod in [
        ("veomni", veomni_pkg),
        ("veomni.ops", veomni_ops),
        ("veomni.ops.kernel_registry", veomni_kr),
        ("veomni.ops.config", veomni_cfg_pkg),
        ("veomni.ops.config.registry", veomni_cfg_reg),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    import integrations.veomni_ppu.veomni_patch as vp

    orig_find_spec = vp._safe_find_spec
    monkeypatch.setattr(
        vp,
        "_safe_find_spec",
        lambda n: object() if n.startswith("veomni") else orig_find_spec(n),
    )

    try:
        info1 = enable_veomni_ppu_ops()
        assert info1["veomni_registered"] is True
        assert ("rms_norm", "ppu_zw810e", "standard") in reg._registry
        assert ("swiglu_mlp", "ppu_zw810e", "standard") in reg._registry
        assert ("rotary_pos_emb_vision", "ppu_zw810e", "full") in reg._registry
        assert "ppu_zw810e" in swiglu_cfg.backends

        disable_veomni_ppu_ops()
        assert reg._registry == {}
        assert "ppu_zw810e" not in swiglu_cfg.backends

        # Second enable must NOT hit duplicate registration error!
        info2 = enable_veomni_ppu_ops()
        assert info2["veomni_registered"] is True
        assert ("rms_norm", "ppu_zw810e", "standard") in reg._registry
    finally:
        disable_veomni_ppu_ops()


def test_wam_dit_3d_token_cond_and_global_context():
    """[P1] WamDiTBlock/Model must handle 3D [B, S, H] conditioning AND inherit global wam_dit_ppu_ops()."""
    disable_wam_dit_ppu_ops()
    assert not is_wam_dit_ppu_enabled()

    with wam_dit_ppu_ops():
        assert is_wam_dit_ppu_enabled()
        model_from_ctx = WamDiTModel(num_layers=2, hidden_size=256, num_heads=4, mlp_hidden_size=512)
        assert all(b.use_ppu_ops for b in model_from_ctx.blocks)
        assert model_from_ctx._use_ppu_final() is True
    assert not is_wam_dit_ppu_enabled()

    # 3D per-token conditioning [B, S, H] parity between eager and PPU
    torch.manual_seed(208)
    B, S, H = 2, 32, 256
    model_eager = WamDiTModel(num_layers=2, hidden_size=H, num_heads=4, mlp_hidden_size=512, use_ppu_ops=False).to(
        "cuda", dtype=torch.bfloat16
    )
    model_ppu = copy.deepcopy(model_eager)
    enable_wam_dit_ppu_ops(model_ppu)

    x_e = torch.randn(B, S, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cond_e = torch.randn(B, S, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_p = x_e.detach().clone().requires_grad_(True)
    cond_p = cond_e.detach().clone().requires_grad_(True)
    angles = torch.randn(B, S, (H // 4) // 2, device="cuda", dtype=torch.float32)
    cos, sin = torch.cos(angles).bfloat16(), torch.sin(angles).bfloat16()

    y_e = model_eager(x_e, cond_e, cos, sin)
    y_p = model_ppu(x_p, cond_p, cos, sin)
    assert y_e.shape == y_p.shape == (B, S, H)
    torch.testing.assert_close(y_p, y_e, atol=5e-2, rtol=4e-2)

    dy = torch.randn_like(y_e) * 0.05
    (y_e * dy).sum().backward()
    (y_p * dy).sum().backward()
    torch.testing.assert_close(x_p.grad, x_e.grad, atol=6e-2, rtol=5e-2)
    torch.testing.assert_close(cond_p.grad, cond_e.grad, atol=6e-2, rtol=5e-2)


def test_veomni_patch_optional_dep_and_2arg_signature_safety():
    """[P1] Missing top-level deps must never raise; 2-arg 4.48.3 Vision RoPE must be skipped."""
    import integrations.veomni_ppu.veomni_patch as vp

    assert vp._safe_find_spec("definitely_absent_pkg_abc123.sub.module") is None

    def old_vision_rope_2arg(tensor, freqs):
        return tensor

    def new_vision_rope_4arg(q, k, cos, sin):
        return q, k

    assert vp._signature_accepts_positional(old_vision_rope_2arg, 4) is False
    assert vp._signature_accepts_positional(new_vision_rope_4arg, 4) is True


def test_swiglu_3factor_underflow_and_overflow_fp64_fp32():
    """[P1 Round 2] frexp/ldexp 3-factor scaling avoids BOTH overflow and underflow in dgate."""
    # 1. FP64 underflow case: g=-700, up=1e-24, dy=1e308 -> ~ -6.89e-18 (must NOT underflow to 0!)
    g64 = torch.tensor([-700.0], device="cuda", dtype=torch.float64, requires_grad=True)
    u64 = torch.tensor([1e-24], device="cuda", dtype=torch.float64, requires_grad=True)
    dy64 = torch.tensor([1e308], device="cuda", dtype=torch.float64)
    y64 = fused_swiglu(g64, u64)
    y64.backward(dy64)
    # Exact analytical value: dsilu(-700) = exp(-700) * (1 - 700) = -699 * exp(-700)
    expected_64 = -699.0 * math.exp(-700.0) * 1e-24 * 1e308
    # Note: math.exp(-700) * 1e308 first in Python avoids intermediate underflow too:
    expected_64 = (-699.0 * (math.exp(-700.0) * 1e308)) * 1e-24
    assert torch.isfinite(g64.grad).all()
    assert abs(g64.grad.item() - expected_64) / abs(expected_64) < 1e-12

    # 2. FP64 extreme log2-domain case: g=-1000, up=1e308, dy=1e308 -> -5.07088e184 (must NOT be NaN!)
    g_ext = torch.tensor([-1000.0], device="cuda", dtype=torch.float64, requires_grad=True)
    u_ext = torch.tensor([1e308], device="cuda", dtype=torch.float64, requires_grad=True)
    dy_ext = torch.tensor([1e308], device="cuda", dtype=torch.float64)
    y_ext = fused_swiglu(g_ext, u_ext)
    y_ext.backward(dy_ext)
    # Exact analytical value in log domain: log(|dg|) = log(999) + 2*log(1e308) - 1000
    expected_ext = -math.exp(math.log(999.0) + 2.0 * math.log(1e308) - 1000.0)
    assert torch.isfinite(g_ext.grad).all(), f"Expected finite dgate for g=-1000, got {g_ext.grad}"
    assert abs(g_ext.grad.item() - expected_ext) / abs(expected_ext) < 1e-11

    # 3. FP32 underflow case: g=-80, up=1e-16, dy=1e16 -> ~ -1.4258e-33 (must NOT underflow to 0!)
    g32 = torch.tensor([-80.0], device="cuda", dtype=torch.float32, requires_grad=True)
    u32 = torch.tensor([1e-16], device="cuda", dtype=torch.float32, requires_grad=True)
    dy32 = torch.tensor([1e16], device="cuda", dtype=torch.float32)
    y32 = fused_swiglu(g32, u32)
    y32.backward(dy32)
    expected_32 = -79.0 * math.exp(-80.0)
    assert torch.isfinite(g32.grad).all()
    assert g32.grad.item() != 0.0
    assert abs(g32.grad.item() - expected_32) / abs(expected_32) < 1e-5


def test_patched_vision_rope_3d_cos_broadcast_rank_parity():
    """[P1 Round 2] 3D q/k [5, 3, 8] + 3D cos/sin [1, 5, 8] must broadcast to [1, 5, 3, 8] like upstream."""
    pytest.importorskip("transformers")
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as q25

    disable_veomni_ppu_ops()
    torch.manual_seed(301)
    q_e = torch.randn(5, 3, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_e = torch.randn(5, 3, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos = torch.cos(torch.randn(1, 5, 8, device="cuda", dtype=torch.float32)).bfloat16()
    sin = torch.sin(torch.randn(1, 5, 8, device="cuda", dtype=torch.float32)).bfloat16()

    qo_e, ko_e = q25.apply_rotary_pos_emb_vision(q_e, k_e, cos, sin)
    assert qo_e.shape == (1, 5, 3, 8) and ko_e.shape == (1, 5, 3, 8)
    dq, dk = torch.randn_like(qo_e), torch.randn_like(ko_e)
    (qo_e * dq + ko_e * dk).sum().backward()

    with veomni_ppu_ops():
        q_p = q_e.detach().clone().requires_grad_(True)
        k_p = k_e.detach().clone().requires_grad_(True)
        qo_p, ko_p = q25.apply_rotary_pos_emb_vision(q_p, k_p, cos, sin)
        assert qo_p.shape == (1, 5, 3, 8) and ko_p.shape == (1, 5, 3, 8)
        (qo_p * dq + ko_p * dk).sum().backward()
        torch.testing.assert_close(qo_p, qo_e, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ko_p, ko_e, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(q_p.grad, q_e.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(k_p.grad, k_e.grad, atol=1e-5, rtol=1e-5)


def test_surgical_disable_preserves_unrelated_entries_and_atomic_rollback(monkeypatch):
    """[P1 Round 2] Unrelated registry entries survive disable(); failed enable() leaves zero stale state."""
    import integrations.veomni_ppu.veomni_patch as vp
    import integrations.veomni_ppu.wam_vla_patch as wp

    disable_veomni_ppu_ops()
    disable_wam_dit_ppu_ops()

    class _Spec:
        def __init__(self, name, op_name, variant, factory, hardware):
            self.name = name
            self.op_name = op_name
            self.variant = variant
            self.factory = factory
            self.hardware = hardware

    class _HW:
        def __init__(self, device_type):
            self.device_type = device_type

    class _Reg:
        def __init__(self):
            # Nested bucket structure: {(op_name, variant): {backend_name: spec}}
            self._registry = {}

        def register(self, spec):
            bucket = self._registry.setdefault((spec.op_name, spec.variant), {})
            if spec.name in bucket:
                raise ValueError(f"Duplicate: {(spec.op_name, spec.variant, spec.name)}")
            bucket[spec.name] = spec

    reg = _Reg()
    veomni_pkg = types.ModuleType("veomni")
    veomni_pkg.__path__ = []
    veomni_ops = types.ModuleType("veomni.ops")
    veomni_ops.__path__ = []
    veomni_kr = types.ModuleType("veomni.ops.kernel_registry")
    veomni_kr.KERNEL_REGISTRY = reg
    veomni_kr.HardwareRequirement = _HW
    veomni_kr.KernelSpec = _Spec

    for n, m in [("veomni", veomni_pkg), ("veomni.ops", veomni_ops), ("veomni.ops.kernel_registry", veomni_kr)]:
        monkeypatch.setitem(sys.modules, n, m)

    orig_find = vp._safe_find_spec
    monkeypatch.setattr(
        vp,
        "_safe_find_spec",
        lambda n: object() if n in ("veomni", "veomni.ops.kernel_registry") else orig_find(n),
    )

    # 1. Surgical disable preserves BOTH unrelated buckets AND a third-party backend registered
    # into the EXACT SAME ("rms_norm", "standard") bucket after enable()!
    try:
        enable_veomni_ppu_ops()
        unrelated_other = _Spec("third_party", "flash_attn", "v2", lambda: None, _HW("cuda"))
        unrelated_same_bucket = _Spec("third_party", "rms_norm", "standard", lambda: None, _HW("cuda"))
        reg.register(unrelated_other)
        reg.register(unrelated_same_bucket)
        assert "ppu_zw810e" in reg._registry[("rms_norm", "standard")]
        assert "third_party" in reg._registry[("rms_norm", "standard")]

        disable_veomni_ppu_ops()
        # Same-bucket third-party entry MUST survive; our entry MUST be removed; empty buckets removed!
        assert ("rms_norm", "standard") in reg._registry
        assert "third_party" in reg._registry[("rms_norm", "standard")]
        assert "ppu_zw810e" not in reg._registry[("rms_norm", "standard")]
        assert ("swiglu_mlp", "standard") not in reg._registry
        assert "third_party" in reg._registry[("flash_attn", "v2")]

        # 1b. Identity check on disable(): a subsequent force=True overwrite of OUR SAME key survives disable()!
        enable_veomni_ppu_ops()
        forced_override = _Spec("ppu_zw810e", "rms_norm", "standard", lambda: "custom_override", _HW("cuda"))
        reg._registry[("rms_norm", "standard")]["ppu_zw810e"] = forced_override
        disable_veomni_ppu_ops()
        assert reg._registry[("rms_norm", "standard")].get("ppu_zw810e") is forced_override
        reg._registry[("rms_norm", "standard")].pop("ppu_zw810e", None)
    finally:
        disable_veomni_ppu_ops()

    # 2. Failed mid-enable rolls back atomically and leaves _ENABLED/_MANUAL_ENABLED/_CTX_REFCOUNT clean!
    def _boom_import(name):
        raise RuntimeError("simulated mid-enable failure")

    monkeypatch.setattr(vp.importlib, "import_module", _boom_import)
    with pytest.raises(RuntimeError, match="simulated mid-enable failure"):
        enable_veomni_ppu_ops()
    assert vp.is_veomni_ppu_enabled() is False
    assert vp._MANUAL_ENABLED is False
    assert vp._CTX_REFCOUNT == 0
    assert "ppu_zw810e" not in reg._registry.get(("rms_norm", "standard"), {})
    assert "third_party" in reg._registry[("rms_norm", "standard")]
    assert "third_party" in reg._registry[("flash_attn", "v2")]

    with pytest.raises(RuntimeError, match="simulated mid-enable failure"):
        with veomni_ppu_ops():
            pass
    assert vp.is_veomni_ppu_enabled() is False
    assert vp._CTX_REFCOUNT == 0

    # Same atomic rollback check for wam_vla_patch
    monkeypatch.setattr(wp, "_safe_find_spec", lambda n: object() if n == "wan.modules.model" else None)
    monkeypatch.setattr(wp.importlib, "import_module", _boom_import)
    with pytest.raises(RuntimeError, match="simulated mid-enable failure"):
        enable_wam_dit_ppu_ops()
    assert wp.is_wam_dit_ppu_enabled() is False
    assert wp._GLOBAL_MANUAL_ENABLED is False
    assert wp._GLOBAL_CTX_REFCOUNT == 0

    with pytest.raises(RuntimeError, match="simulated mid-enable failure"):
        with wam_dit_ppu_ops():
            pass
    assert wp.is_wam_dit_ppu_enabled() is False
    assert wp._GLOBAL_CTX_REFCOUNT == 0


def test_wan22_and_diffusers_real_hooks_faithful_signatures(monkeypatch):
    """[P1 Round 2] Faithful signature unit tests for Wan2.2 and Diffusers WanTransformerBlock hooks."""
    import integrations.veomni_ppu.wam_vla_patch as wp

    disable_wam_dit_ppu_ops()
    torch.manual_seed(302)

    # --- Mock wan.modules.model with faithful Wan2.2 signatures ---
    class _WanRMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-5):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight

    def _wan_rope_apply(x, grid_sizes, freqs):
        # Faithful upstream Wan2.2 rope_apply returns FP32 (torch.stack(outs).float()).
        B, S, H, D = x.shape
        c = D // 2
        c_f, c_h, c_w = c - 2 * (c // 3), c // 3, c // 3
        fs = freqs.split([c_f, c_h, c_w], dim=-1)
        outs = []
        for i in range(B):
            f, h, w = [int(v) for v in grid_sizes[i].tolist()]
            seq_len = f * h * w
            xi = torch.view_as_complex(x[i, :seq_len].float().reshape(seq_len, H, -1, 2))
            fi = torch.cat(
                [
                    fs[0][:f].view(f, 1, 1, c_f).expand(f, h, w, c_f),
                    fs[1][:h].view(1, h, 1, c_h).expand(f, h, w, c_h),
                    fs[2][:w].view(1, 1, w, c_w).expand(f, h, w, c_w),
                ],
                dim=-1,
            ).reshape(seq_len, 1, c)
            rot = torch.view_as_real(xi * fi).flatten(2).float()
            if seq_len < S:
                rot = torch.cat([rot, x[i, seq_len:].float()], dim=0)
            outs.append(rot)
        return torch.stack(outs, dim=0)

    class _WanAttentionBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
            self.norm2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
            self.modulation = nn.Parameter(torch.randn(1, 6, dim) * 0.05)
            self.self_attn_lin = nn.Linear(dim, dim, bias=False)
            self.ffn = nn.Linear(dim, dim, bias=False)

        def self_attn(self, x, seq_lens, grid_sizes, freqs):
            return self.self_attn_lin(x.to(self.self_attn_lin.weight.dtype))

        def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
            out_dtype = torch.promote_types(x.dtype, e.dtype)
            mod = (self.modulation.float() + e.float()).chunk(6, dim=1)
            e0, e1, e2, e3, e4, e5 = [t.squeeze(1) for t in mod]
            h1 = (self.norm1(x.float()) * (1.0 + e1.unsqueeze(1)) + e0.unsqueeze(1)).to(out_dtype)
            x = (x.float() + self.self_attn(h1, seq_lens, grid_sizes, freqs).float() * e2.unsqueeze(1)).to(out_dtype)
            h2 = (self.norm2(x.float()) * (1.0 + e4.unsqueeze(1)) + e3.unsqueeze(1)).to(out_dtype)
            x = (x.float() + self.ffn(h2.to(self.ffn.weight.dtype)).float() * e5.unsqueeze(1)).to(out_dtype)
            return x

    # --- Mock diffusers.models.transformers.transformer_wan with faithful WanAttnProcessor & WanTransformerBlock ---
    class _DiffusersWanAttnProcessor:
        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
            H = attn.heads
            D = query.shape[-1] // H
            query = query.unflatten(-1, (H, D))
            key = key.unflatten(-1, (H, D))
            value = value.unflatten(-1, (H, D))
            if rotary_emb is not None:
                freqs_cos, freqs_sin = rotary_emb
                def _rot(t):
                    x1, x2 = t.float().unflatten(-1, (-1, 2)).unbind(-1)
                    c, s = freqs_cos.float(), freqs_sin.float()
                    return torch.stack((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).flatten(-2).to(t.dtype)
                query, key = _rot(query), _rot(key)
            out = F.scaled_dot_product_attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=attention_mask
            )
            out = out.transpose(1, 2).flatten(2, 3).type_as(query)
            for layer in attn.to_out:
                out = layer(out)
            return out

    class _MockDiffusersAttn(nn.Module):
        def __init__(self, dim, heads):
            super().__init__()
            self.heads = heads
            self.to_q = nn.Linear(dim, dim, bias=False)
            self.to_k = nn.Linear(dim, dim, bias=False)
            self.to_v = nn.Linear(dim, dim, bias=False)
            self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
            self.processor = _DiffusersWanAttnProcessor()

        def forward(self, hidden_states, rotary_emb=None):
            return self.processor(self, hidden_states, rotary_emb=rotary_emb)

    class _DiffusersWanBlock(nn.Module):
        def __init__(self, dim, heads=4):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
            self.norm2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
            self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) * 0.05)
            self.attn1 = _MockDiffusersAttn(dim, heads)
            self.ffn = nn.Linear(dim, dim, bias=False)

        def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
            mod = (self.scale_shift_table.float() + temb.float()).chunk(6, dim=1)
            s0, sc0, g0, s1, sc1, g1 = [t.squeeze(1) for t in mod]
            h1 = (self.norm1(hidden_states.float()) * (1.0 + sc0.unsqueeze(1)) + s0.unsqueeze(1)).to(hidden_states.dtype)
            hidden_states = (hidden_states.float() + self.attn1(h1, rotary_emb=rotary_emb).float() * g0.unsqueeze(1)).to(hidden_states.dtype)
            h2 = (self.norm2(hidden_states.float()) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)).to(hidden_states.dtype)
            hidden_states = (hidden_states.float() + self.ffn(h2).float() * g1.unsqueeze(1)).to(hidden_states.dtype)
            return hidden_states

    wan_pkg = types.ModuleType("wan")
    wan_pkg.__path__ = []
    wan_mods = types.ModuleType("wan.modules")
    wan_mods.__path__ = []
    wan_model = types.ModuleType("wan.modules.model")
    wan_model.WanRMSNorm = _WanRMSNorm
    wan_model.rope_apply = _wan_rope_apply
    wan_model.WanAttentionBlock = _WanAttentionBlock

    diff_pkg = types.ModuleType("diffusers")
    diff_pkg.__path__ = []
    diff_m = types.ModuleType("diffusers.models")
    diff_m.__path__ = []
    diff_t = types.ModuleType("diffusers.models.transformers")
    diff_t.__path__ = []
    diff_wan = types.ModuleType("diffusers.models.transformers.transformer_wan")
    diff_wan.WanRMSNorm = _WanRMSNorm
    diff_wan.WanAttnProcessor = _DiffusersWanAttnProcessor
    diff_wan.WanTransformerBlock = _DiffusersWanBlock

    for n, m in [
        ("wan", wan_pkg), ("wan.modules", wan_mods), ("wan.modules.model", wan_model),
        ("diffusers", diff_pkg), ("diffusers.models", diff_m),
        ("diffusers.models.transformers", diff_t), ("diffusers.models.transformers.transformer_wan", diff_wan),
    ]:
        monkeypatch.setitem(sys.modules, n, m)

    monkeypatch.setattr(
        wp,
        "_safe_find_spec",
        lambda n: object() if n in ("wan.modules.model", "diffusers.models.transformers.transformer_wan") else None,
    )

    # Prepare eager baselines before enabling hooks
    B, S, H_heads, D_head = 2, 16, 4, 24
    dim = 128
    x_rope_e = torch.randn(B, S, H_heads, D_head, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grid_sizes = torch.tensor([[2, 2, 3], [2, 2, 4]], dtype=torch.long)  # seq_lens 12 (with 4 pad) & 16
    angles = torch.randn(16, D_head // 2, device="cuda", dtype=torch.float32)
    freqs_complex = torch.complex(torch.cos(angles), torch.sin(angles))
    y_wan_rope_e = wan_model.rope_apply(x_rope_e, grid_sizes, freqs_complex)
    assert y_wan_rope_e.dtype == torch.float32
    y_wan_rope_e.sum().backward()

    cos_d = torch.cos(torch.randn(B, S, 1, (dim // 4) // 2, device="cuda", dtype=torch.float32)).bfloat16()
    sin_d = torch.sin(torch.randn(B, S, 1, (dim // 4) // 2, device="cuda", dtype=torch.float32)).bfloat16()

    wan_blk = _WanAttentionBlock(dim).to("cuda", dtype=torch.bfloat16)
    wan_blk.ffn = wan_blk.ffn.float()  # match FP32 promoted path in WanAttentionBlock when e is FP32
    diff_blk = _DiffusersWanBlock(dim, heads=4).to("cuda", dtype=torch.bfloat16)
    xb_e = torch.randn(B, S, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # Wan2.2 passes FP32 `e` with BF16 `x` -> upstream returns FP32!
    eb_e = torch.randn(B, 6, dim, device="cuda", dtype=torch.float32, requires_grad=True)
    yw_blk_e = wan_blk(xb_e, eb_e, None, grid_sizes, freqs_complex, None, None)
    assert yw_blk_e.dtype == torch.float32
    yw_blk_e.sum().backward()
    gxb_w_e, geb_w_e = xb_e.grad.clone(), eb_e.grad.clone()

    xd_e = xb_e.detach().clone().requires_grad_(True)
    td_e = eb_e.detach().bfloat16().clone().requires_grad_(True)
    yd_blk_e = diff_blk(xd_e, None, td_e, (cos_d, sin_d))
    yd_blk_e.sum().backward()
    gxd_e, gtd_e = xd_e.grad.clone(), td_e.grad.clone()

    # Enable hooks and verify patched fwd+bwd+dtype parity + clean surgical restore!
    with wam_dit_ppu_ops():
        assert getattr(wan_model.WanRMSNorm.forward, "_ppu_patched", False)
        assert getattr(wan_model.rope_apply, "_ppu_patched", False)
        assert getattr(wan_model.WanAttentionBlock.forward, "_ppu_patched", False)
        assert getattr(diff_wan.WanAttnProcessor.__call__, "_ppu_patched", False)
        assert getattr(diff_wan.WanTransformerBlock.forward, "_ppu_patched", False)

        # Wan2.2 rope_apply parity + exact FP32 output dtype on BF16 input!
        x_rope_p = x_rope_e.detach().clone().requires_grad_(True)
        y_wan_rope_p = wan_model.rope_apply(x_rope_p, grid_sizes, freqs_complex)
        assert y_wan_rope_p.dtype == torch.float32
        y_wan_rope_p.sum().backward()
        torch.testing.assert_close(y_wan_rope_p, y_wan_rope_e, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x_rope_p.grad, x_rope_e.grad, atol=2.5e-2, rtol=2.5e-2)

        # WanAttentionBlock parity + exact FP32 output dtype when e is FP32!
        wan_blk.zero_grad()
        xb_p = xb_e.detach().clone().requires_grad_(True)
        eb_p = eb_e.detach().clone().requires_grad_(True)
        yw_blk_p = wan_blk(xb_p, eb_p, None, grid_sizes, freqs_complex, None, None)
        assert yw_blk_p.dtype == torch.float32
        yw_blk_p.sum().backward()
        torch.testing.assert_close(yw_blk_p, yw_blk_e, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(xb_p.grad, gxb_w_e, atol=4e-2, rtol=3e-2)
        torch.testing.assert_close(eb_p.grad, geb_w_e, atol=1e-2, rtol=1e-2)

        # Diffusers WanTransformerBlock + WanAttnProcessor.__call__ (RoPE + AdaLN) parity
        diff_blk.zero_grad()
        xd_p = xd_e.detach().clone().requires_grad_(True)
        td_p = td_e.detach().clone().requires_grad_(True)
        yd_blk_p = diff_blk(xd_p, None, td_p, (cos_d, sin_d))
        yd_blk_p.sum().backward()
        torch.testing.assert_close(yd_blk_p, yd_blk_e, atol=4e-2, rtol=3e-2)
        torch.testing.assert_close(xd_p.grad, gxd_e, atol=5e-2, rtol=4e-2)
        torch.testing.assert_close(td_p.grad, gtd_e, atol=5e-2, rtol=4e-2)

        # Diffusers fused_projections / to_qkv & custom _attention_backend must delegate to orig __call__!
        fallback_calls = []

        class _FusedQKVAttn(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.heads = 4
                self.fused_projections = True
                self.to_qkv = nn.Linear(d, 3 * d, bias=False)
                self.to_q = nn.Linear(d, d, bias=False)
                self.to_k = nn.Linear(d, d, bias=False)
                self.to_v = nn.Linear(d, d, bias=False)
                self.to_out = nn.ModuleList([nn.Linear(d, d, bias=False)])

        class _TrackingProc(_DiffusersWanAttnProcessor):
            def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
                fallback_calls.append("orig_called")
                q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
                return attn.to_out[0](q + k + v)

        # Patch _TrackingProc via _make_diffusers_wan_attn_processor_call directly to verify delegation
        wrapped_call = wp._make_diffusers_wan_attn_processor_call(_TrackingProc.__call__)
        fused_attn = _FusedQKVAttn(dim).to("cuda", dtype=torch.bfloat16)
        proc_inst = _TrackingProc()
        xf = torch.randn(B, S, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        yf = wrapped_call(proc_inst, fused_attn, xf, rotary_emb=(cos_d, sin_d))
        yf.sum().backward()
        assert fallback_calls == ["orig_called"]
        assert fused_attn.to_qkv.weight.grad is not None and fused_attn.to_q.weight.grad is None

        # Also verify non-default _attention_backend delegates to orig __call__
        proc_custom = _TrackingProc()
        proc_custom._attention_backend = "flash_custom"
        plain_attn = _MockDiffusersAttn(dim, heads=4).to("cuda", dtype=torch.bfloat16)
        plain_attn.to_qkv = nn.Linear(dim, 3 * dim, bias=False).to("cuda", dtype=torch.bfloat16)
        delattr(plain_attn, "to_qkv")
        # Override _TrackingProc.__call__ behavior for non-qkv custom backend check
        custom_calls = []
        wrapped_custom = wp._make_diffusers_wan_attn_processor_call(
            lambda self, attn, hs, enc=None, mask=None, rotary_emb=None: (custom_calls.append("custom"), hs)[1]
        )
        wrapped_custom(proc_custom, plain_attn, xf.detach(), rotary_emb=(cos_d, sin_d))
        assert custom_calls == ["custom"]

    # All hooks cleanly restored on exit!
    assert wan_model.rope_apply is _wan_rope_apply
    assert not getattr(diff_wan.WanAttnProcessor.__call__, "_ppu_patched", False)
    assert not getattr(wan_model.WanAttentionBlock.forward, "_ppu_patched", False)
    assert not getattr(diff_wan.WanTransformerBlock.forward, "_ppu_patched", False)



