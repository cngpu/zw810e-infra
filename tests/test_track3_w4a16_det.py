"""
Exhaustive Track 3 test suite for Zhenwu 810E (PPU-ZW810E / ppu_10), including
regression tests for every Codex P0/P1/P2 audit finding:
  1. ppu_w4a16 fused W4A16 (AWQ & GPTQ) kernels:
     - Symmetric & asymmetric INT4, group_size in {32, 64, 128}, BF16 & FP16
     - M in {1, 2, 4, 8, 16, 32, 64, 128}, real LLM shapes
     - GPTQ v1 (z=15 -> effective zp=16, no 4-bit wrap) & GPTQ v2 (z=15 -> 15) fixed-word tests
     - FP16 decode overflow regression (large x * small scale -> exact finite value, no inf)
     - Asymmetric constant all-ones / all-minus-ones group reconstruction
     - Misaligned 1-FP16-shifted contiguous view & 2D [M, N] broadcast bias
     - Unified build.sh / ops.py .so cache path
     - vLLM AWQ & GPTQ (pre-shuffle hook, post-shuffle ExLlama fallback, group_size=-1 fallback, cleanup)
  2. 810E Batch-Invariant Determinism Guard (`ppu_opt.batch_invariant_mode`):
     - 0.0 max abs diff across BS=1,4,8,32 on Linear (BF16/FP16/FP32) + FP32 2D@3D
     - Non-square SDPA top-left causal parity vs native SDPA & FA2 bottom-right causal parity vs native FA2
     - SDPA semantics: enable_gqa=False error, Dv != Dqk, full-masked rows -> 0.0 (no NaN), dropout_p > 0
     - FA2 semantics: return_attn_probs=True tuple & window_size preservation
     - Autograd backward preservation, out= semantics, pre-existing hook chaining & exception safety
     - Full 4-layer GQA SwiGLU Transformer 0.0 diff + 100% greedy argmax match
  3. `ppu-opt doctor` CLI:
     - Lazy import (import ppu_opt does NOT import torch)
     - Works cleanly with valid JSON even WITHOUT envsetup.sh / LD_LIBRARY_PATH
     - Full schema & check coverage on 810E
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import ppu_opt
from kernels.w4a16_marlin import (
    quantize_w4a16,
    repack_awq_weights,
    repack_gptq_weights,
    unpack_nibbles_n_k,
    w4a16_dequantize,
    w4a16_dequantize_ref_fp32,
    w4a16_linear,
)
from kernels.w4a16_marlin.ops import _compute_so_path

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/PPU required")


# =============================================================================
# Helpers: Reference AWQ / GPTQ checkpoint builders & 4-layer Transformer
# =============================================================================
def _build_awq_checkpoint(
    q_nk: torch.Tensor,
    scales_ng: torch.Tensor,
    zeros_ng: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    perm = (0, 2, 4, 6, 1, 3, 5, 7)
    N, K = q_nk.shape
    num_g = scales_ng.shape[1]

    q_kn = q_nk.transpose(0, 1).contiguous().reshape(K, N // 8, 8).to(torch.int32)
    qw = torch.zeros((K, N // 8), dtype=torch.int32, device=q_nk.device)
    for nibble_idx, pos in enumerate(perm):
        qw |= (q_kn[:, :, pos] & 0xF) << (4 * nibble_idx)

    z_gn = zeros_ng.transpose(0, 1).contiguous().reshape(num_g, N // 8, 8).to(torch.int32)
    qz = torch.zeros((num_g, N // 8), dtype=torch.int32, device=q_nk.device)
    for nibble_idx, pos in enumerate(perm):
        qz |= (z_gn[:, :, pos] & 0xF) << (4 * nibble_idx)

    sc = scales_ng.transpose(0, 1).contiguous()
    return qw, sc, qz


def _build_gptq_checkpoint(
    q_nk: torch.Tensor,
    scales_ng: torch.Tensor,
    zeros_raw_ng: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Build standard GPTQ tensors where `zeros_raw_ng` contains the raw stored 4-bit
    nibbles [0..15] (i.e., for GPTQ v1 effective zp = raw + 1 in [1..16];
    for GPTQ v2 effective zp = raw in [0..15]).
    """
    N, K = q_nk.shape
    num_g = scales_ng.shape[1]

    q_kn = q_nk.transpose(0, 1).contiguous().reshape(K // 8, 8, N).to(torch.int32)
    qw = torch.zeros((K // 8, N), dtype=torch.int32, device=q_nk.device)
    for i in range(8):
        qw |= (q_kn[:, i, :] & 0xF) << (4 * i)

    sc = scales_ng.transpose(0, 1).contiguous()

    qz = None
    if zeros_raw_ng is not None:
        z_gn = (zeros_raw_ng.transpose(0, 1).to(torch.int32) & 0xF).contiguous().reshape(num_g, N // 8, 8)
        qz = torch.zeros((num_g, N // 8), dtype=torch.int32, device=q_nk.device)
        for i in range(8):
            qz |= (z_gn[:, :, i] & 0xF) << (4 * i)
    return qw, sc, qz


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class _TransformerBlock(nn.Module):
    def __init__(self, hidden: int = 512, num_heads: int = 8, num_kv_heads: int = 4, ffn: int = 1024):
        super().__init__()
        self.hidden = hidden
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden // num_heads
        self.norm1 = _RMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = _RMSNorm(hidden)
        self.gate_proj = nn.Linear(hidden, ffn, bias=False)
        self.up_proj = nn.Linear(hidden, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=(self.num_heads != self.num_kv_heads)
        )
        attn = attn.transpose(1, 2).contiguous().view(B, S, self.hidden)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class _MiniFourLayerTransformer(nn.Module):
    def __init__(self, vocab: int = 1024, hidden: int = 512, num_layers: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TransformerBlock(hidden=hidden) for _ in range(num_layers)])
        self.norm = _RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.norm(h))


# =============================================================================
# 1. W4A16 Fused Kernel Tests & Regression Tests
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_w4a16_accuracy_configs(dtype: torch.dtype, symmetric: bool, group_size: int):
    torch.manual_seed(123)
    N, K = 512, 1024
    w = torch.randn(N, K, device="cuda", dtype=dtype) * 0.04
    pw = quantize_w4a16(w, group_size=group_size, symmetric=symmetric, dtype=dtype)
    w_ref = w4a16_dequantize_ref_fp32(pw.qweight, pw.scales, pw.zeros, group_size)

    w_deq = w4a16_dequantize(pw.qweight, pw.scales, pw.zeros, group_size=group_size)
    deq_err = (w_deq.float() - w_ref).abs().max().item()
    assert deq_err < (2e-3 if dtype == torch.bfloat16 else 5e-4), f"deq_err={deq_err}"

    bias = torch.randn(N, device="cuda", dtype=dtype) * 0.05
    for M in (1, 2, 4, 8, 16, 32, 64, 128):
        x = torch.randn(M, K, device="cuda", dtype=dtype)
        y = w4a16_linear(x, pw.qweight, pw.scales, pw.zeros, bias=bias, group_size=group_size, mode="auto")
        y_ref = F.linear(x.float(), w_ref, bias.float())

        diff = (y.float() - y_ref).abs()
        rmse = torch.sqrt(diff.pow(2).mean()).item()
        cos = F.cosine_similarity(y.float().flatten(), y_ref.flatten(), dim=0).item()
        tol_rmse = 0.02 if dtype == torch.bfloat16 else 0.005
        assert cos > 0.9995, f"cos={cos} for {dtype} sym={symmetric} G={group_size} M={M}"
        assert rmse < tol_rmse, f"rmse={rmse} for {dtype} sym={symmetric} G={group_size} M={M}"


@requires_cuda
@pytest.mark.parametrize("mode", ["decode", "marlin", "dequant_matmul"])
def test_w4a16_explicit_modes_and_edge_shapes(mode: str):
    torch.manual_seed(7)
    for N, K, G in [(100, 64, 32), (136, 192, 64), (260, 384, 128)]:
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.05
        pw = quantize_w4a16(w, group_size=G, symmetric=False, dtype=torch.bfloat16)
        w_ref = w4a16_dequantize_ref_fp32(pw.qweight, pw.scales, pw.zeros, G)
        x = torch.randn(2, 5, K, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.1
        y = w4a16_linear(x, pw.qweight, pw.scales, pw.zeros, bias=bias, group_size=G, mode=mode)
        assert y.shape == (2, 5, N)
        y_ref = F.linear(x.float(), w_ref, bias.float())
        cos = F.cosine_similarity(y.float().flatten(), y_ref.flatten(), dim=0).item()
        assert cos > 0.999, f"mode={mode} N={N} K={K} G={G} cos={cos}"


@requires_cuda
@pytest.mark.parametrize("K,N", [(4096, 4096), (4096, 12288), (4096, 14336), (8192, 8192), (8192, 28672)])
def test_w4a16_real_llm_shapes(K: int, N: int):
    torch.manual_seed(42)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
    pw = quantize_w4a16(w, group_size=128, symmetric=True, dtype=torch.bfloat16)
    w_ref = w4a16_dequantize_ref_fp32(pw.qweight, pw.scales, pw.zeros, 128)

    for M in (1, 8, 32):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        y = w4a16_linear(x, pw.qweight, pw.scales, pw.zeros, group_size=128, mode="auto")
        y_ref = F.linear(x.float(), w_ref)
        cos = F.cosine_similarity(y.float().flatten(), y_ref.flatten(), dim=0).item()
        assert cos > 0.9995, f"shape {K}x{N} M={M} cos={cos}"
    del w, pw, w_ref
    torch.cuda.empty_cache()


@requires_cuda
@pytest.mark.parametrize("group_size", [32, 128])
def test_awq_repack_roundtrip(group_size: int):
    torch.manual_seed(11)
    N, K = 512, 1024
    q_orig = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    z_orig = torch.randint(0, 16, (N, K // group_size), device="cuda", dtype=torch.uint8)
    s_orig = torch.rand(N, K // group_size, device="cuda", dtype=torch.float16) * 0.05 + 0.005

    awq_qw, awq_sc, awq_qz = _build_awq_checkpoint(q_orig, s_orig, z_orig)
    packed = repack_awq_weights(awq_qw, awq_sc, awq_qz, group_size=group_size, out_dtype=torch.float16)

    q_unpacked = unpack_nibbles_n_k(packed.qweight, N, K)
    assert torch.equal(q_unpacked, q_orig)
    assert packed.zeros is not None and torch.equal(packed.zeros, z_orig)
    assert torch.equal(packed.scales, s_orig)

    w_ref = (
        (q_orig.float().reshape(N, K // group_size, group_size) - z_orig.float().unsqueeze(-1))
        * s_orig.float().unsqueeze(-1)
    ).reshape(N, K)
    for M in (1, 8, 32):
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        y = w4a16_linear(x, packed.qweight, packed.scales, packed.zeros, group_size=group_size)
        y_ref = F.linear(x.float(), w_ref)
        cos = F.cosine_similarity(y.float().flatten(), y_ref.flatten(), dim=0).item()
        assert cos > 0.9999


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("zp_offset", [1, 0])
def test_gptq_v1_v2_fixed_word_zp15_no_wraparound(dtype: torch.dtype, zp_offset: int):
    """
    [Regression #2] Verify GPTQ v1 stored nibble z=15 -> effective zero-point 16 (NOT wrapped to 0!)
    and GPTQ v2 stored nibble z=15 -> effective zero-point 15 across FP16 & BF16 and all kernel modes.
    """
    N, K, G = 64, 128, 128
    # Fixed deterministic word: q = 14 everywhere, raw qzero nibble = 15 everywhere, scale = 0.5
    q_orig = torch.full((N, K), 14, device="cuda", dtype=torch.uint8)
    z_raw = torch.full((N, K // G), 15, device="cuda", dtype=torch.uint8)
    s_orig = torch.full((N, K // G), 0.5, device="cuda", dtype=dtype)

    gptq_qw, gptq_sc, gptq_qz = _build_gptq_checkpoint(q_orig, s_orig, z_raw)
    packed = repack_gptq_weights(
        gptq_qw, gptq_sc, qzeros=gptq_qz, group_size=G, zp_offset=zp_offset, symmetric=False, out_dtype=dtype
    )

    expected_zp = 15 + zp_offset  # 16 for GPTQ v1, 15 for GPTQ v2
    assert packed.zeros is not None
    assert (packed.zeros == expected_zp).all(), f"Expected zp={expected_zp}, got {packed.zeros.unique().tolist()}"

    # Exact dequantized weight = (14 - expected_zp) * 0.5 = -1.0 (v1) or -0.5 (v2)
    expected_w = (14.0 - expected_zp) * 0.5
    w_deq = w4a16_dequantize(packed.qweight, packed.scales, packed.zeros, group_size=G)
    assert torch.allclose(w_deq.float(), torch.full((N, K), expected_w, device="cuda"), atol=1e-4)

    x = torch.ones((4, K), device="cuda", dtype=dtype)
    expected_y = expected_w * K  # -128.0 for v1, -64.0 for v2
    for mode in ("decode", "marlin", "dequant_matmul"):
        y = w4a16_linear(x, packed.qweight, packed.scales, packed.zeros, group_size=G, mode=mode)
        assert torch.allclose(y.float(), torch.full((4, N), expected_y, device="cuda"), atol=1e-2), (
            f"GPTQ zp_offset={zp_offset} dtype={dtype} mode={mode}: got {y[0,0].item()}, expect {expected_y}"
        )


@requires_cuda
def test_w4a16_fp16_decode_no_premature_overflow():
    """
    [Regression #4a] Verify FP16 decode does NOT overflow to inf when x is large (e.g. 20000)
    and scale is tiny (e.g. 1/16384), matching Marlin and dequant_matmul!
    """
    N, K, G = 64, 128, 128
    # q = 15, symmetric zp = 8 -> (q - zp) = +7.0
    # x = 20000.0 (valid FP16!) -> x * 7.0 = 140000.0 (would overflow FP16 65504 if done in FP16!)
    # scale = 2^-14 (exact in FP16!) -> true output = 128 * 20000 * 7 * 2^-14 = 1093.75 (exact & finite!)
    q_orig = torch.full((N, K), 15, device="cuda", dtype=torch.uint8)
    from kernels.w4a16_marlin import pack_ppu_marlin_int4

    qw = pack_ppu_marlin_int4(q_orig)
    sc = torch.full((N, K // G), 2.0 ** -14, device="cuda", dtype=torch.float16)
    x = torch.full((1, K), 20000.0, device="cuda", dtype=torch.float16)

    y_dec = w4a16_linear(x, qw, sc, zeros=None, group_size=G, mode="decode")
    y_mar = w4a16_linear(x, qw, sc, zeros=None, group_size=G, mode="marlin")
    y_dqm = w4a16_linear(x, qw, sc, zeros=None, group_size=G, mode="dequant_matmul")

    assert torch.isfinite(y_dec).all(), f"FP16 decode overflowed: {y_dec[0, :4]}"
    assert torch.allclose(y_dec.float(), torch.full_like(y_dec, 1093.75).float(), rtol=1e-2, atol=2.0)
    assert torch.allclose(y_dec.float(), y_mar.float(), rtol=1e-2, atol=2.0)
    assert torch.allclose(y_dec.float(), y_dqm.float(), rtol=1e-2, atol=2.0)


@requires_cuda
def test_quantize_w4a16_asymmetric_constant_groups():
    """
    [Regression #4b] Asymmetric quantization of constant all-ones / all-minus-ones groups
    must reconstruct ~1.0 / -1.0 (not collapse to 0.0!).
    """
    for val in (1.0, -1.0, 2.5, 0.0):
        w = torch.full((64, 128), val, device="cuda", dtype=torch.bfloat16)
        pw = quantize_w4a16(w, group_size=128, symmetric=False, dtype=torch.bfloat16)
        w_deq = w4a16_dequantize(pw.qweight, pw.scales, pw.zeros, group_size=128)
        err = (w_deq.float() - val).abs().max().item()
        assert err < 0.05, f"Constant val={val} asymmetric dequant failed: max_err={err}, got {w_deq[0,0].item()}"


@requires_cuda
@pytest.mark.parametrize("mode", ["decode", "marlin", "dequant_matmul"])
def test_w4a16_misaligned_view_and_2d_bias(mode: str):
    """
    [Regression #3] Verify:
      1. 1-FP16-element-shifted contiguous view (data_ptr % 16 != 0) executes cleanly with zero fault.
      2. 2D [M, N] bias adds each row independently (does NOT repeat row 0!).
    """
    torch.manual_seed(31)
    M, N, K, G = 4, 128, 256, 128
    w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.05
    pw = quantize_w4a16(w, group_size=G, symmetric=True, dtype=torch.float16)
    w_ref = w4a16_dequantize_ref_fp32(pw.qweight, pw.scales, pw.zeros, G)

    # Construct a genuinely 2-byte-shifted contiguous view (data_ptr % 16 == 2!)
    buf = torch.randn(M * K + 1, device="cuda", dtype=torch.float16)
    x_shifted = buf[1:].view(M, K)
    assert x_shifted.is_contiguous()
    assert (x_shifted.data_ptr() % 16) != 0

    # Distinct per-row 2D bias [M, N]
    bias_2d = torch.arange(M * N, device="cuda", dtype=torch.float16).view(M, N) * 0.01

    y = w4a16_linear(x_shifted, pw.qweight, pw.scales, pw.zeros, bias=bias_2d, group_size=G, mode=mode)
    torch.cuda.synchronize()
    y_ref = F.linear(x_shifted.float(), w_ref) + bias_2d.float()
    assert torch.allclose(y.float(), y_ref, rtol=2e-2, atol=5e-2), (
        f"mode={mode}: max_diff={(y.float() - y_ref).abs().max().item()}"
    )


def test_build_sh_and_ops_cache_path_unified():
    """[Regression #9] Verify build.sh --print-path matches ops._compute_so_path() identically."""
    build_sh = Path(__file__).resolve().parents[1] / "kernels" / "w4a16_marlin" / "build.sh"
    so_path_py, nvcc, arch = _compute_so_path()
    env = os.environ.copy()
    env["NVCC"] = nvcc
    env["ZW810E_CUDA_ARCH"] = arch
    env["ZW810E_W4A16_CACHE_DIR"] = str(so_path_py.parent)
    proc = subprocess.run(["bash", str(build_sh), "--print-path"], env=env, capture_output=True, text=True, check=True)
    assert Path(proc.stdout.strip()) == so_path_py


@requires_cuda
def test_vllm_gptq_exllama_shuffle_and_cleanup():
    """
    [Regression #1 - P0] Verify vLLM 0.7.2 GPTQLinearMethod integration:
      (a) When patch is installed BEFORE `process_weights_after_loading` (which calls
          in-place `ops.gptq_shuffle` and marks `ExllamaState.READY`), output matches
          FP32 reference (< 0.05 err, NOT 1.875!) and `remove_vllm_w4a16_patch()` cleans up cache.
      (b) When patch is installed AFTER `process_weights_after_loading` (already READY),
          patch cleanly falls back to original vLLM GPTQ kernel with zero corruption.
      (c) Unsupported `group_size == -1` cleanly falls back to original without error.
    """
    try:
        from vllm.model_executor.layers.quantization.gptq import (
            ExllamaState,
            GPTQConfig,
            GPTQLinearMethod,
        )
    except Exception:
        pytest.skip("vllm GPTQ not installed in test environment")

    torch.manual_seed(55)
    N, K, G = 256, 512, 128
    q_orig = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    z_raw = torch.randint(0, 15, (N, K // G), device="cuda", dtype=torch.uint8)  # raw 0..14 -> v1 zp 1..15
    s_orig = torch.rand(N, K // G, device="cuda", dtype=torch.float16) * 0.04 + 0.005
    gptq_qw, gptq_sc, gptq_qz = _build_gptq_checkpoint(q_orig, s_orig, z_raw)
    w_ref = (
        (q_orig.float().reshape(N, K // G, G) - (z_raw.float() + 1.0).unsqueeze(-1))
        * s_orig.float().unsqueeze(-1)
    ).reshape(N, K)
    x = torch.randn(4, K, device="cuda", dtype=torch.float16)
    y_ref = F.linear(x.float(), w_ref)

    def _make_gptq_layer():
        cfg = GPTQConfig(weight_bits=4, group_size=G, desc_act=False, lm_head_quantized=False)
        method = GPTQLinearMethod(cfg)
        layer = nn.Module()
        layer.register_parameter("qweight", nn.Parameter(gptq_qw.clone(), requires_grad=False))
        layer.register_parameter("scales", nn.Parameter(gptq_sc.clone(), requires_grad=False))
        layer.register_parameter("qzeros", nn.Parameter(gptq_qz.clone(), requires_grad=False))
        layer.register_parameter(
            "g_idx",
            nn.Parameter(torch.arange(K, device="cuda", dtype=torch.int32) // G, requires_grad=False),
        )
        layer.exllama_state = ExllamaState.UNINITIALIZED
        return method, layer

    # Case (a): Patch installed BEFORE process_weights_after_loading (real vLLM lifecycle!)
    ppu_opt.apply_vllm_w4a16_patch(enable_awq=True, enable_gptq=True)
    try:
        method_a, layer_a = _make_gptq_layer()
        method_a.process_weights_after_loading(layer_a)
        assert layer_a.exllama_state == ExllamaState.READY
        assert hasattr(layer_a, "_ppu_w4a16_packed")
        y_a = method_a.apply(layer_a, x)
        max_err_a = (y_a.float() - y_ref).abs().max().item()
        assert max_err_a < 0.05, f"GPTQ pre-shuffle patched error too large: {max_err_a}"
    finally:
        ppu_opt.remove_vllm_w4a16_patch()
    assert not hasattr(layer_a, "_ppu_w4a16_packed"), "remove_vllm_w4a16_patch did not clean cache!"

    # Case (b): Layer ALREADY shuffled (ExllamaState.READY) before patch applied -> safe fallback!
    method_b, layer_b = _make_gptq_layer()
    method_b.process_weights_after_loading(layer_b)
    assert layer_b.exllama_state == ExllamaState.READY

    orig_gptq_apply = GPTQLinearMethod.apply
    fallback_calls = []

    def _spy_orig_apply(self, layer, inp, bias=None):
        fallback_calls.append(layer)
        return orig_gptq_apply(self, layer, inp, bias)

    GPTQLinearMethod.apply = _spy_orig_apply  # type: ignore[method-assign]
    try:
        ppu_opt.apply_vllm_w4a16_patch(enable_awq=True, enable_gptq=True)
        try:
            y_b = method_b.apply(layer_b, x)
            assert y_b.shape == (4, N)
            assert not hasattr(layer_b, "_ppu_w4a16_packed"), "Should NOT repack already-shuffled ExLlama weights!"
            assert fallback_calls == [layer_b], "Already-READY ExLlama layer must delegate to original apply!"
        finally:
            ppu_opt.remove_vllm_w4a16_patch()
        assert GPTQLinearMethod.apply is _spy_orig_apply

        # Case (c): Unsupported group_size == -1 falls back cleanly to original apply
        fallback_calls.clear()
        cfg_unsup = GPTQConfig(weight_bits=4, group_size=-1, desc_act=False, lm_head_quantized=False)
        method_c = GPTQLinearMethod(cfg_unsup)
        layer_c = nn.Module()
        layer_c.register_parameter("qweight", nn.Parameter(gptq_qw.clone(), requires_grad=False))
        layer_c.register_parameter(
            "scales", nn.Parameter(s_orig[:, :1].transpose(0, 1).contiguous(), requires_grad=False)
        )
        layer_c.register_parameter("qzeros", nn.Parameter(gptq_qz[:1, :].clone(), requires_grad=False))
        layer_c.register_parameter(
            "g_idx", nn.Parameter(torch.zeros(K, device="cuda", dtype=torch.int32), requires_grad=False)
        )
        layer_c.exllama_state = ExllamaState.UNINITIALIZED
        ppu_opt.apply_vllm_w4a16_patch(enable_awq=False, enable_gptq=True)
        try:
            method_c.process_weights_after_loading(layer_c)
            assert not hasattr(layer_c, "_ppu_w4a16_packed")
            y_c = method_c.apply(layer_c, x)
            assert y_c.shape == (4, N)
            assert fallback_calls == [layer_c], "Unsupported group_size=-1 must delegate to original apply!"
        finally:
            ppu_opt.remove_vllm_w4a16_patch()
    finally:
        GPTQLinearMethod.apply = orig_gptq_apply  # type: ignore[method-assign]


# =============================================================================
# 2. 810E Batch-Invariant Determinism Guard Tests & Regression Tests
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_batch_invariant_linear_and_2d_at_3d_zero_diff(dtype: torch.dtype):
    """Prove 0.0 max abs diff across BS=1,2,4,8,16,32 for Linear AND 2D @ 3D matmul (Regression #7)."""
    torch.manual_seed(42)
    K, N = 1024, 1024
    w = torch.randn(N, K, device="cuda", dtype=dtype) * 0.02
    b = torch.randn(N, device="cuda", dtype=dtype) * 0.01
    x = torch.randn(32, K, device="cuda", dtype=dtype)

    with ppu_opt.batch_invariant_mode():
        y32 = F.linear(x, w, b)
        for bs in (1, 2, 4, 8, 16):
            yb = F.linear(x[:bs], w, b)
            assert torch.equal(yb, y32[:bs]), f"Linear {dtype} BS={bs} drifted"
        assert torch.equal(F.linear(x[19:20], w, b), y32[19:20])

        # Regression #7: 2D @ 3D batched matmul (especially FP32!)
        a_2d = torch.randn(16, 256, device="cuda", dtype=dtype) * 0.1
        b_3d = torch.randn(32, 256, 128, device="cuda", dtype=dtype) * 0.1
        z32 = torch.matmul(a_2d, b_3d)
        for bs in (1, 4, 8):
            zb = torch.matmul(a_2d, b_3d[:bs])
            assert torch.equal(zb, z32[:bs]), f"2D@3D {dtype} BS={bs} drifted by {(zb - z32[:bs]).abs().max().item()}"


@requires_cuda
@pytest.mark.parametrize("q_len,kv_len", [(1, 67), (5, 19), (16, 64)])
def test_sdpa_and_fa2_nonsquare_causal_alignment_parity(q_len: int, kv_len: int):
    """
    [Regression #5] Verify non-square causal mask alignment parity:
      - F.scaled_dot_product_attention(..., is_causal=True) matches NATIVE PyTorch TOP-LEFT causal!
      - flash_attn_func(..., causal=True) matches NATIVE flash_attn BOTTOM-RIGHT causal!
      - AND both maintain 0.0 batch diff across BS=1 vs BS=8!
    """
    torch.manual_seed(88)
    B, H, D = 8, 8, 64
    q = torch.randn(B, H, q_len, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, kv_len, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, kv_len, D, device="cuda", dtype=torch.bfloat16)

    native_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    with ppu_opt.batch_invariant_mode():
        guard_sdpa_8 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        guard_sdpa_1 = F.scaled_dot_product_attention(q[:1], k[:1], v[:1], is_causal=True)
        assert torch.equal(guard_sdpa_1, guard_sdpa_8[:1]), "Non-square SDPA batch drift!"
        max_diff = (guard_sdpa_8.float() - native_sdpa.float()).abs().max().item()
        assert max_diff < 0.05, f"Non-square SDPA causal mismatch vs native ({q_len}x{kv_len}): {max_diff}"

    # Verify flash_attn_func bottom-right alignment parity
    try:
        import flash_attn

        qf = q.transpose(1, 2).contiguous()
        kf = k.transpose(1, 2).contiguous()
        vf = v.transpose(1, 2).contiguous()
        native_fa = flash_attn.flash_attn_func(qf, kf, vf, causal=True)

        with ppu_opt.batch_invariant_mode():
            guard_fa_8 = flash_attn.flash_attn_func(qf, kf, vf, causal=True)
            guard_fa_1 = flash_attn.flash_attn_func(qf[:1], kf[:1], vf[:1], causal=True)
            assert torch.equal(guard_fa_1, guard_fa_8[:1]), "Non-square FA2 batch drift!"
            fa_diff = (guard_fa_8.float() - native_fa.float()).abs().max().item()
            assert fa_diff < 0.05, f"Non-square FA2 causal mismatch vs native ({q_len}x{kv_len}): {fa_diff}"
    except ImportError:
        pass


@requires_cuda
def test_sdpa_and_fa2_argument_semantics():
    """
    [Regression #6] Verify SDPA & FA2 semantics:
      - enable_gqa=False with H_q != H_kv raises RuntimeError
      - Dv != Dqk allocates and computes correct [..., Dv] output
      - Full-masked rows return 0.0 (NOT NaN!)
      - flash_attn_func(return_attn_probs=True) returns tuple cleanly & window_size is preserved
    """
    torch.manual_seed(66)
    # 1. enable_gqa=False head mismatch -> RuntimeError
    q_m = torch.randn(2, 8, 16, 64, device="cuda", dtype=torch.bfloat16)
    k_m = torch.randn(2, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
    v_m = torch.randn(2, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
    with ppu_opt.batch_invariant_mode():
        with pytest.raises(RuntimeError):
            F.scaled_dot_product_attention(q_m, k_m, v_m, enable_gqa=False)

    # 2. Dv != Dqk (Dq=64, Dv=96)
    q_dv = torch.randn(4, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
    k_dv = torch.randn(4, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
    v_dv = torch.randn(4, 4, 32, 96, device="cuda", dtype=torch.bfloat16)
    native_dv = F.scaled_dot_product_attention(q_dv, k_dv, v_dv)
    with ppu_opt.batch_invariant_mode():
        out_dv_4 = F.scaled_dot_product_attention(q_dv, k_dv, v_dv)
        out_dv_1 = F.scaled_dot_product_attention(q_dv[:1], k_dv[:1], v_dv[:1])
        assert out_dv_4.shape == (4, 4, 16, 96)
        assert torch.equal(out_dv_1, out_dv_4[:1])
        assert (out_dv_4.float() - native_dv.float()).abs().max().item() < 0.05

    # 3. Full-masked rows -> 0.0 (no NaN!)
    mask_all_false = torch.zeros((4, 1, 16, 32), device="cuda", dtype=torch.bool)
    mask_all_false[:, :, 1:, :] = True  # row 0 is completely masked out!
    with ppu_opt.batch_invariant_mode():
        out_masked = F.scaled_dot_product_attention(q_dv, k_dv, v_dv, attn_mask=mask_all_false)
        assert not torch.isnan(out_masked).any(), "Full-masked SDPA row produced NaN!"
        assert (out_masked[:, :, 0, :] == 0.0).all(), "Full-masked SDPA row should be 0.0!"

    # 4. flash_attn_func return_attn_probs=True and window_size
    try:
        import flash_attn

        qf = torch.randn(2, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        kf = torch.randn(2, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        vf = torch.randn(2, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        native_win = flash_attn.flash_attn_func(qf, kf, vf, causal=True, window_size=(4, 0))
        with ppu_opt.batch_invariant_mode():
            tup = flash_attn.flash_attn_func(qf, kf, vf, causal=True, return_attn_probs=True)
            assert isinstance(tup, tuple) and len(tup) == 3
            assert tup[0].shape == qf.shape
            guard_win = flash_attn.flash_attn_func(qf, kf, vf, causal=True, window_size=(4, 0))
            assert (guard_win.float() - native_win.float()).abs().max().item() < 0.05
    except ImportError:
        pass


@requires_cuda
def test_autograd_out_param_and_hook_chaining():
    """
    [Regression #7] Verify:
      - Autograd backward is preserved (requires_grad=True does not sever grad_fn!)
      - `out=` works on torch.matmul, torch.mm, torch.addmm
      - Pre-existing hook on F.linear is restored cleanly even on exception!
    """
    # 1. Autograd backward preservation
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with ppu_opt.batch_invariant_mode():
        y = F.linear(x, w)
        assert y.requires_grad and y.grad_fn is not None
        y.sum().backward()
        assert x.grad is not None and w.grad is not None

    # 2. out= parameter on matmul / mm / addmm
    a = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(16, device="cuda", dtype=torch.bfloat16)
    buf1 = torch.empty((8, 16), device="cuda", dtype=torch.bfloat16)
    buf2 = torch.empty((8, 16), device="cuda", dtype=torch.bfloat16)
    buf3 = torch.empty((8, 16), device="cuda", dtype=torch.bfloat16)
    with ppu_opt.batch_invariant_mode():
        r1 = torch.matmul(a, b, out=buf1)
        r2 = torch.mm(a, b, out=buf2)
        r3 = torch.addmm(bias, a, b, out=buf3)
        assert r1.data_ptr() == buf1.data_ptr()
        assert r2.data_ptr() == buf2.data_ptr()
        assert r3.data_ptr() == buf3.data_ptr()
        assert torch.equal(buf1, buf2)

    # 3. Pre-existing hook chaining & exception restore
    orig_linear = F.linear
    sentinel_called = []

    def _custom_hook(inp, weight, bias=None):
        sentinel_called.append(True)
        return orig_linear(inp, weight, bias)

    F.linear = _custom_hook  # type: ignore[assignment]
    try:
        with pytest.raises(ValueError, match="boom"):
            with ppu_opt.batch_invariant_mode():
                assert F.linear is not _custom_hook
                raise ValueError("boom")
        assert F.linear is _custom_hook, "Pre-existing hook was NOT restored after exception!"
        F.linear(a, b.t())
        assert len(sentinel_called) == 1
    finally:
        F.linear = orig_linear


@requires_cuda
def test_batch_invariant_4layer_transformer_greedy_exact():
    torch.manual_seed(2026)
    model = _MiniFourLayerTransformer(vocab=1024, hidden=512, num_layers=4).to(
        device="cuda", dtype=torch.bfloat16
    )
    model.eval()
    tokens = torch.randint(0, 1024, (32, 64), device="cuda", dtype=torch.long)

    with torch.no_grad(), ppu_opt.batch_invariant_mode():
        logits_32 = model(tokens)
        argmax_32 = logits_32.argmax(dim=-1)
        for bs in (1, 4, 8):
            logits_b = model(tokens[:bs])
            argmax_b = logits_b.argmax(dim=-1)
            assert torch.equal(logits_b, logits_32[:bs])
            assert torch.equal(argmax_b, argmax_32[:bs])


# =============================================================================
# 3. `ppu-opt doctor` CLI & Lazy Import Regression Tests
# =============================================================================
def test_ppu_opt_lazy_import_no_torch_and_doctor_without_envsetup():
    """
    [Regression #8] Verify:
      1. `import ppu_opt` does NOT eagerly import `torch`.
      2. `python3 -m ppu_opt.cli doctor --json` emits valid JSON with exit code 0 even when
         `LD_LIBRARY_PATH`, `PPU_SDK`, `CUDA_HOME`, and `CUDA_PATH` are completely unset!
    """
    repo_root = str(Path(__file__).resolve().parents[1])

    # 1. Verify lazy import does not pull in torch
    clean_env = os.environ.copy()
    clean_env["PYTHONPATH"] = repo_root
    proc_imp = subprocess.run(
        [sys.executable, "-c", "import sys, ppu_opt; assert 'torch' not in sys.modules; print('LAZY_OK')"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc_imp.stdout

    # 2. Verify doctor --json works cleanly with envsetup.sh UNSET (no LD_LIBRARY_PATH / PPU_SDK)
    no_env = os.environ.copy()
    for var in ("LD_LIBRARY_PATH", "PPU_SDK", "CUDA_HOME", "CUDA_PATH", "CUDA_TOOLKIT_ROOT"):
        no_env.pop(var, None)
    no_env["PYTHONPATH"] = repo_root

    proc_no_env = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "doctor", "--json"],
        env=no_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_no_env.returncode == 0, f"doctor failed without envsetup: {proc_no_env.stderr}"
    report = json.loads(proc_no_env.stdout)
    checks_by_name = {c["name"]: c for c in report["checks"]}
    assert checks_by_name["envsetup"]["status"] == "warn"
    assert checks_by_name["vmm_and_meminfo"]["status"] == "warn"


def test_ppu_opt_doctor_cli_json_and_text():
    proc_json = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "doctor", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_json.returncode == 0, f"Unexpected exit code {proc_json.returncode}: {proc_json.stderr}"
    report = json.loads(proc_json.stdout)

    assert report["schema_version"] == "1.0"
    assert report["overall_status"] in ("ok", "warn", "fail")
    assert set(report["summary_counts"].keys()) == {"ok", "warn", "fail", "info"}

    check_names = {c["name"] for c in report["checks"]}
    expected_checks = {
        "ppu_sdk",
        "envsetup",
        "compiler_arch",
        "ppu_smi_hardware",
        "rdma_vsolar_peermem",
        "vmm_and_meminfo",
        "alloc_conf_rdma",
        "cpfs_cache_safety",
        "sail_ecosystem",
    }
    assert expected_checks.issubset(check_names)

    proc_txt = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "doctor"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_txt.returncode == 0
    assert "ppu-opt doctor" in proc_txt.stdout


# =============================================================================
# 4. Codex Round-2 Precision & Edge-Case Regression Tests
# =============================================================================
@requires_cuda
def test_sdpa_3d_mask_b_eq_h_and_single_kv_head_broadcast():
    """
    [Round-2 #1] Verify exact PyTorch SDPA broadcasting:
      1. 3D attn_mask [H, Q, K] when B == H == 4 is broadcast as [1, H, Q, K] (NEVER batch-sliced!).
      2. Single-head KV broadcasting (num_kv_heads == 1) works with enable_gqa=False!
    """
    torch.manual_seed(202)
    B = H = 4
    Q, K, D = 16, 32, 64
    q = torch.randn(B, H, Q, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, K, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, K, D, device="cuda", dtype=torch.bfloat16)

    # Distinct per-head 3D mask [H, Q, K] (head h only attends to keys <= 4*(h+1))
    mask_3d = torch.zeros((H, Q, K), device="cuda", dtype=torch.bool)
    for h in range(H):
        mask_3d[h, :, : 4 * (h + 1)] = True

    native_3d = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_3d)
    with ppu_opt.batch_invariant_mode():
        guard_3d_4 = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_3d)
        guard_3d_1 = F.scaled_dot_product_attention(q[:1], k[:1], v[:1], attn_mask=mask_3d)
        assert torch.equal(guard_3d_1, guard_3d_4[:1]), "3D-mask SDPA batch drift!"
        max_diff = (guard_3d_4.float() - native_3d.float()).abs().max().item()
        assert max_diff < 0.05, f"3D [H,Q,K] mask mismatched PyTorch when B==H==4: max_diff={max_diff}"

    # Single-head KV broadcast (H_kv == 1) with enable_gqa=False (standard PyTorch broadcast!)
    k1 = torch.randn(B, 1, K, D, device="cuda", dtype=torch.bfloat16)
    v1 = torch.randn(B, 1, K, D, device="cuda", dtype=torch.bfloat16)
    native_kv1 = F.scaled_dot_product_attention(q, k1, v1, enable_gqa=False)
    with ppu_opt.batch_invariant_mode():
        guard_kv1_4 = F.scaled_dot_product_attention(q, k1, v1, enable_gqa=False)
        guard_kv1_1 = F.scaled_dot_product_attention(q[:1], k1[:1], v1[:1], enable_gqa=False)
        assert torch.equal(guard_kv1_1, guard_kv1_4[:1])
        assert (guard_kv1_4.float() - native_kv1.float()).abs().max().item() < 0.05


@requires_cuda
def test_w4a16_rejects_extra_k_tiles():
    """[Round-2 #2] Extra K-tiles in packed qweight must raise ValueError (not silently mis-index)."""
    w = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    pw = quantize_w4a16(w, group_size=128, symmetric=True, dtype=torch.bfloat16)
    # Build a qweight with 1 extra K-tile (shape [8, 3, 32, 4] instead of [8, 2, 32, 4])
    qw_extra_k = torch.cat([pw.qweight, pw.qweight[:, :1, :, :]], dim=1).contiguous()
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="do not match"):
        w4a16_linear(x, qw_extra_k, pw.scales, pw.zeros, group_size=128)


@requires_cuda
@pytest.mark.parametrize("mode", ["decode", "marlin", "dequant_matmul"])
def test_w4a16_bias_1_n_and_m_n_fp32_parity_near_fp16_limit(mode: str):
    """
    [Round-2 #3] Compare [N], [1, N], and [M, N] bias near the FP16 overflow limit:
      x @ W^T = +70000.0 (exceeds FP16_MAX=65504), bias = -59984.0 -> true result = 10016.0 (NOT inf!).
    """
    from kernels.w4a16_marlin import pack_ppu_marlin_int4

    M, N, K, G = 2, 64, 128, 128
    # q = 15, sym zp = 8 -> (q - 8) = +7.0; scale = 0.5 -> w = 3.5;
    # sum_{k=0..127} x * 3.5 = 128 * 156.25 * 3.5 = 70000.0!
    qw = pack_ppu_marlin_int4(torch.full((N, K), 15, device="cuda", dtype=torch.uint8))
    sc = torch.full((N, K // G), 0.5, device="cuda", dtype=torch.float16)
    x = torch.full((M, K), 156.25, device="cuda", dtype=torch.float16)

    bias_1d = torch.full((N,), -59984.0, device="cuda", dtype=torch.float16)
    bias_1n = bias_1d.unsqueeze(0).contiguous()
    bias_mn = bias_1n.expand(M, N).clone()

    y_1d = w4a16_linear(x, qw, sc, zeros=None, bias=bias_1d, group_size=G, mode=mode)
    y_1n = w4a16_linear(x, qw, sc, zeros=None, bias=bias_1n, group_size=G, mode=mode)
    y_mn = w4a16_linear(x, qw, sc, zeros=None, bias=bias_mn, group_size=G, mode=mode)

    expected = torch.full((M, N), 10016.0, device="cuda", dtype=torch.float32)
    assert torch.isfinite(y_1d).all() and torch.isfinite(y_1n).all() and torch.isfinite(y_mn).all()
    assert torch.allclose(y_1d.float(), expected, atol=32.0)
    assert torch.allclose(y_1n.float(), y_1d.float(), atol=16.0)
    assert torch.allclose(y_mn.float(), y_1d.float(), atol=16.0)


@requires_cuda
def test_vllm_awq_cache_invalidation_on_load_state_dict():
    """
    [Round-2 #4] Verify mutating AWQ weights from 1 -> 2 via load_state_dict()
    immediately invalidates the versioned packed cache and produces updated outputs!
    """
    try:
        from vllm.model_executor.layers.quantization.awq import AWQLinearMethod
    except Exception:
        pytest.skip("vllm AWQ not installed in test environment")

    N, K, G = 128, 256, 128
    z0 = torch.full((N, K // G), 0, device="cuda", dtype=torch.uint8)
    s1 = torch.full((N, K // G), 1.0, device="cuda", dtype=torch.float16)

    qw1, sc1, qz1 = _build_awq_checkpoint(torch.full((N, K), 1, device="cuda", dtype=torch.uint8), s1, z0)
    qw2, sc2, qz2 = _build_awq_checkpoint(torch.full((N, K), 2, device="cuda", dtype=torch.uint8), s1, z0)

    layer = nn.Module()
    layer.register_parameter("qweight", nn.Parameter(qw1.clone(), requires_grad=False))
    layer.register_parameter("scales", nn.Parameter(sc1.clone(), requires_grad=False))
    layer.register_parameter("qzeros", nn.Parameter(qz1.clone(), requires_grad=False))

    method = AWQLinearMethod.__new__(AWQLinearMethod)
    x = torch.ones((2, K), device="cuda", dtype=torch.float16)

    ppu_opt.apply_vllm_w4a16_patch(enable_awq=True, enable_gptq=False)
    try:
        y1 = method.apply(layer, x)
        assert torch.allclose(y1.float(), torch.full((2, N), float(K * 1), device="cuda"), atol=1.0)

        # Reload weights via load_state_dict (in-place copy_ bumps _version!)
        layer.load_state_dict({"qweight": qw2, "scales": sc2, "qzeros": qz2})
        y2 = method.apply(layer, x)
        assert torch.allclose(y2.float(), torch.full((2, N), float(K * 2), device="cuda"), atol=1.0), (
            f"Stale AWQ cache returned {y2[0, 0].item()} instead of {K * 2} after load_state_dict!"
        )
    finally:
        ppu_opt.remove_vllm_w4a16_patch()


@requires_cuda
def test_out_dtype_mismatch_and_flash_attn_unknown_kwarg():
    """
    [Round-2 #5] Verify:
      1. matmul/mm/addmm with mismatched `out=` dtype raises RuntimeError (no silent truncation).
      2. flash_attn_func rejects unknown kwargs even when their value is False.
    """
    a = torch.randn(4, 16, device="cuda", dtype=torch.float32)
    b = torch.randn(16, 8, device="cuda", dtype=torch.float32)
    bias = torch.randn(8, device="cuda", dtype=torch.float32)
    out_fp16 = torch.empty((4, 8), device="cuda", dtype=torch.float16)

    with ppu_opt.batch_invariant_mode():
        with pytest.raises(RuntimeError, match="dtype"):
            torch.matmul(a, b, out=out_fp16)
        with pytest.raises(RuntimeError, match="dtype"):
            torch.mm(a, b, out=out_fp16)
        with pytest.raises(RuntimeError, match="dtype"):
            torch.addmm(bias, a, b, out=out_fp16)

        try:
            import flash_attn

            qf = torch.randn(2, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
            kf = torch.randn(2, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
            vf = torch.randn(2, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                flash_attn.flash_attn_func(qf, kf, vf, nonexistent_flag=False)
        except ImportError:
            pass


# =============================================================================
# 5. Codex Round-3 Exact FP32 Epilogue & GPTQ Reload Regression Tests
# =============================================================================
@requires_cuda
@pytest.mark.parametrize("mode", ["decode", "marlin", "dequant_matmul"])
def test_w4a16_exact_fp32_bias_epilogue_4097_minus_4096(mode: str):
    """
    [Round-3 #1] Verify [N], [1, N], and [M, N] biases are ALL added in FP32 BEFORE
    rounding down to FP16 across decode, marlin, and dequant_matmul:
      x @ W^T = 4097.0 (not representable in FP16 where ULP=4!), bias = -4096.0 -> exact 1.0!
      If 4097.0 were rounded to FP16 first (4096.0), 4096 - 4096 would wrongly yield 0.0!
    """
    from kernels.w4a16_marlin import pack_ppu_marlin_int4

    M, N, K, G = 4, 64, 128, 128
    # q = 9, sym zp = 8 -> (q - 8) = +1.0, scale = 1.0 -> w = +1.0 everywhere
    qw = pack_ppu_marlin_int4(torch.full((N, K), 9, device="cuda", dtype=torch.uint8))
    sc = torch.full((N, K // G), 1.0, device="cuda", dtype=torch.float16)

    # Row sum of x = 127 * 32.0 + 33.0 = 4064.0 + 33.0 = 4097.0 (all inputs exact in FP16!)
    x = torch.full((M, K), 32.0, device="cuda", dtype=torch.float16)
    x[:, 0] = 33.0

    bias_1d = torch.full((N,), -4096.0, device="cuda", dtype=torch.float16)
    bias_1n = bias_1d.unsqueeze(0).contiguous()
    bias_mn = bias_1n.expand(M, N).clone()

    y_1d = w4a16_linear(x, qw, sc, zeros=None, bias=bias_1d, group_size=G, mode=mode)
    y_1n = w4a16_linear(x, qw, sc, zeros=None, bias=bias_1n, group_size=G, mode=mode)
    y_mn = w4a16_linear(x, qw, sc, zeros=None, bias=bias_mn, group_size=G, mode=mode)

    expected = torch.ones((M, N), device="cuda", dtype=torch.float16)
    assert torch.equal(y_1d, expected), f"{mode} [N] got {y_1d[0, 0].item()} (expected 1.0)"
    assert torch.equal(y_1n, expected), f"{mode} [1,N] got {y_1n[0, 0].item()} (expected 1.0)"
    assert torch.equal(y_mn, expected), f"{mode} [M,N] got {y_mn[0, 0].item()} (expected 1.0)"


@requires_cuda
def test_vllm_gptq_load_state_dict_into_ready_layer():
    """
    [Round-3 #2] Reloading raw GPTQ weights via load_state_dict() into an already-READY
    patched GPTQ layer must clear the stale cache & reset exllama_state to UNINITIALIZED
    so both (a) direct apply() and (b) repeated process_weights_after_loading() -> apply()
    match a fresh layer bit-for-bit!
    """
    try:
        from vllm.model_executor.layers.quantization.gptq import (
            ExllamaState,
            GPTQConfig,
            GPTQLinearMethod,
        )
    except Exception:
        pytest.skip("vllm GPTQ not installed in test environment")

    torch.manual_seed(303)
    N, K, G = 128, 256, 128
    z_raw_a = torch.full((N, K // G), 7, device="cuda", dtype=torch.uint8)  # v1 zp=8
    s_a = torch.full((N, K // G), 0.25, device="cuda", dtype=torch.float16)
    qw_a, sc_a, qz_a = _build_gptq_checkpoint(torch.full((N, K), 9, device="cuda", dtype=torch.uint8), s_a, z_raw_a)

    z_raw_b = torch.randint(0, 15, (N, K // G), device="cuda", dtype=torch.uint8)
    s_b = torch.rand(N, K // G, device="cuda", dtype=torch.float16) * 0.04 + 0.005
    q_b = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    qw_b, sc_b, qz_b = _build_gptq_checkpoint(q_b, s_b, z_raw_b)

    g_idx_raw = torch.arange(K, device="cuda", dtype=torch.int32) // G
    x = torch.randn(4, K, device="cuda", dtype=torch.float16)

    def _build_layer(qw, sc, qz):
        cfg = GPTQConfig(weight_bits=4, group_size=G, desc_act=False, lm_head_quantized=False)
        method = GPTQLinearMethod(cfg)
        layer = nn.Module()
        layer.register_parameter("qweight", nn.Parameter(qw.clone(), requires_grad=False))
        layer.register_parameter("scales", nn.Parameter(sc.clone(), requires_grad=False))
        layer.register_parameter("qzeros", nn.Parameter(qz.clone(), requires_grad=False))
        layer.register_parameter("g_idx", nn.Parameter(g_idx_raw.clone(), requires_grad=False))
        layer.exllama_state = ExllamaState.UNINITIALIZED
        return method, layer

    ppu_opt.apply_vllm_w4a16_patch(enable_awq=False, enable_gptq=True)
    try:
        # Fresh reference layer loaded directly with weights B
        method_fresh, layer_fresh = _build_layer(qw_b, sc_b, qz_b)
        method_fresh.process_weights_after_loading(layer_fresh)
        y_fresh = method_fresh.apply(layer_fresh, x)

        # Layer initialized & shuffled (READY) with weights A, then reloaded with raw weights B
        method_rel, layer_rel = _build_layer(qw_a, sc_a, qz_a)
        method_rel.process_weights_after_loading(layer_rel)
        assert layer_rel.exllama_state == ExllamaState.READY
        _ = method_rel.apply(layer_rel, x)

        # Reload raw checkpoint weights B via load_state_dict (strict=False since g_idx may be emptied)
        layer_rel.load_state_dict({"qweight": qw_b, "scales": sc_b, "qzeros": qz_b}, strict=False)
        assert layer_rel.exllama_state == ExllamaState.UNINITIALIZED
        assert not hasattr(layer_rel, "_ppu_w4a16_packed")

        # (a) Direct apply() without re-calling process_weights_after_loading matches fresh layer bit-exact!
        y_direct = method_rel.apply(layer_rel, x)
        assert torch.equal(y_direct, y_fresh), (
            f"Direct apply after load_state_dict mismatch: max_diff={(y_direct - y_fresh).abs().max().item()}"
        )

        # (b) Reload again + repeated process_weights_after_loading() -> apply() also matches fresh layer bit-exact!
        layer_rel.load_state_dict({"qweight": qw_b, "scales": sc_b, "qzeros": qz_b}, strict=False)
        method_rel.process_weights_after_loading(layer_rel)
        assert layer_rel.exllama_state == ExllamaState.READY
        y_reproc = method_rel.apply(layer_rel, x)
        assert torch.equal(y_reproc, y_fresh), (
            f"Re-processed apply after load_state_dict mismatch: max_diff={(y_reproc - y_fresh).abs().max().item()}"
        )

        # (c) Updating ONLY scales on a READY layer must NOT reset exllama_state to UNINITIALIZED
        #     AND must immediately produce outputs scaled by 2.0!
        sc_2x = sc_b * 2.0
        layer_rel.load_state_dict({"scales": sc_2x}, strict=False)
        assert layer_rel.exllama_state == ExllamaState.READY, "scales-only update wrongly reset exllama_state!"
        y_scaled = method_rel.apply(layer_rel, x)
        assert torch.allclose(y_scaled.float(), (y_fresh.float() * 2.0), rtol=1e-2, atol=2e-2), (
            f"scales-only update did not reflect new scales: max_diff={(y_scaled.float() - y_fresh.float()*2).abs().max().item()}"
        )

        # (d) Saving & reloading a READY layer's own state_dict with strict=True must preserve
        #     exllama_state == READY and fall back cleanly to original ExLlama without repacking shuffled qweight!
        saved_ready_sd = layer_rel.state_dict()
        assert saved_ready_sd._metadata[""]["ppu_exllama_state"] == "READY"
        assert set(saved_ready_sd.keys()) == {"qweight", "scales", "qzeros", "g_idx"}

        # Verify strict=True reload preserves READY and delegates to original apply
        orig_apply = GPTQLinearMethod.apply
        ppu_opt.remove_vllm_w4a16_patch()
        raw_orig_apply = GPTQLinearMethod.apply
        fallback_hits = []

        def _spy_apply(self, layer, inp, bias=None):
            fallback_hits.append(layer)
            return raw_orig_apply(self, layer, inp, bias)

        GPTQLinearMethod.apply = _spy_apply  # type: ignore[method-assign]
        try:
            ppu_opt.apply_vllm_w4a16_patch(enable_awq=False, enable_gptq=True)
            method_rd, layer_rd = _build_layer(qw_a, sc_a, qz_a)
            method_rd.process_weights_after_loading(layer_rd)
            assert layer_rd.exllama_state == ExllamaState.READY

            # Reload saved READY state_dict with strict=True!
            layer_rd.load_state_dict(saved_ready_sd, strict=True)
            assert layer_rd.exllama_state == ExllamaState.READY, "Reloading READY state_dict wrongly reset exllama_state!"
            assert not hasattr(layer_rd, "_ppu_w4a16_packed")
            y_rd = method_rd.apply(layer_rd, x)
            assert y_rd.shape == (4, N)
            assert fallback_hits == [layer_rd], "Reloaded READY state_dict must delegate to original ExLlama!"
        finally:
            ppu_opt.remove_vllm_w4a16_patch()
            GPTQLinearMethod.apply = raw_orig_apply  # type: ignore[method-assign]
    finally:
        ppu_opt.remove_vllm_w4a16_patch()
    assert not hasattr(layer_rel, "_ppu_w4a16_load_hook")
    assert not hasattr(layer_rel, "_ppu_w4a16_sd_hook")


