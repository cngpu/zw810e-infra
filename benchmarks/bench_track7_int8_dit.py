"""Real silicon benchmarks for Track 7 (`ppu_int8_dit`) on Alibaba T-Head PPU-ZW810E.

Benchmarks:
  1. Standalone Linear micro-benchmarks (`3072x3072`, `3072x14336`, `14336x3072` at
     `S = 1536, 3072, 4096`): BF16 `F.linear` vs `PPUInt8Linear` (plus raw `_int_mm` TOPs).
  2. Fused AdaLN + Dynamic Quant + QKV (quantize-once reuse) vs BF16 eager at `S = 1536, 3072, 4096`.
  3. Fused epilogue & dynamic quant kernel micro-benchmarks vs PyTorch eager.
  4. Real 5.00B `Wan2.2-TI2V-5B` 30-layer safetensors weights benchmark (enabled via `--wan22-dir`):
       (a) BF16 Eager
       (b) BF16 + Track 2 Fused (AdaLN + QK RMSNorm + 3D Interleaved RoPE)
       (c) W8A8 INT8 + Track 2 + Track 7 Fused (PPUInt8Linear + fused_adaln_dynamic_quant_int8
           + quantize-once QKV reuse + fused_int32_dequant_epilogue with gated residual)
     at `S = 1536 (F=4, H=32, W=48)` and `S = 3072 (F=8, H=32, W=48)`, measuring latency,
     speedup, peak HBM allocated (`~10 GiB -> ~5 GiB`), and 30-layer output `cos_sim`.

Saves sanitized JSON results to `results/track7_int8_dit.json` (zero internal paths/IPs).
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.ppu_int8_dit import (
    PPUInt8Linear,
    enable_dit_int8_inference,
    fused_adaln_dynamic_quant_int8,
    fused_dynamic_quant_int8,
    fused_int32_dequant_epilogue,
)
from kernels.train_ops import (
    fused_dit_adaln_modulate,
    fused_rmsnorm,
    fused_vision_rope_3d,
)


def _time_cuda(fn: Callable[[], Any], warmup: int = 10, iters: int = 30) -> float:
    """Return median CUDA-event latency in milliseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return float(statistics.median(times))


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _gbps(num_bytes: int, ms: float) -> float:
    return float(num_bytes) / (ms * 1e-3) / 1e9 if ms > 0 else 0.0


def _tops(m: int, k: int, n: int, ms: float) -> float:
    return (2.0 * m * k * n) / (ms * 1e-3) / 1e12 if ms > 0 else 0.0


# =============================================================================
# 1. Standalone Linear & Fused Kernel Micro-Benchmarks
# =============================================================================
def bench_linear_micro() -> List[Dict[str, Any]]:
    shapes = [
        (S, K, N)
        for S in (1536, 3072, 4096)
        for (K, N) in ((3072, 3072), (3072, 14336), (14336, 3072))
    ]
    results: List[Dict[str, Any]] = []
    dtype = torch.bfloat16

    for S, K, N in shapes:
        torch.manual_seed(1000 + S + K + N)
        lin = nn.Linear(K, N, bias=True, device="cuda", dtype=dtype)
        with torch.no_grad():
            lin.weight.normal_(0.0, 0.02)
            lin.bias.normal_(0.0, 0.01)
        q_lin = PPUInt8Linear.from_linear(lin)
        x = torch.randn((S, K), dtype=dtype, device="cuda")

        with torch.no_grad():
            y_bf16 = lin(x)
            y_int8 = q_lin(x)
            cos = _cos_sim(y_int8, y_bf16)

            bf16_ms = _time_cuda(lambda: lin(x), warmup=10, iters=30)
            int8_e2e_ms = _time_cuda(lambda: q_lin(x), warmup=10, iters=30)

            x_q, row_s = fused_dynamic_quant_int8(x)
            raw_int_mm_ms = _time_cuda(lambda: torch._int_mm(x_q, q_lin.w_int8.t()), warmup=10, iters=30)
            # Pre-quantized path (e.g., QKV reuse where quant is amortized!)
            int8_prequant_ms = _time_cuda(lambda: q_lin.forward_quantized(x_q, row_s, out_dtype=dtype), warmup=10, iters=30)

        results.append({
            "case": f"S{S}_{K}x{N}",
            "M": S,
            "K": K,
            "N": N,
            "dtype": "bfloat16",
            "bf16_ms": round(bf16_ms, 4),
            "bf16_tflops": round(_tops(S, K, N, bf16_ms), 2),
            "int8_raw_mm_ms": round(raw_int_mm_ms, 4),
            "int8_raw_mm_tops": round(_tops(S, K, N, raw_int_mm_ms), 2),
            "int8_e2e_ms": round(int8_e2e_ms, 4),
            "int8_e2e_effective_tops": round(_tops(S, K, N, int8_e2e_ms), 2),
            "int8_prequant_ms": round(int8_prequant_ms, 4),
            "speedup_e2e_vs_bf16": round(bf16_ms / int8_e2e_ms, 3),
            "speedup_prequant_vs_bf16": round(bf16_ms / int8_prequant_ms, 3),
            "cos_sim_vs_bf16": round(cos, 6),
        })
        del lin, q_lin, x, x_q, row_s, y_bf16, y_int8
        gc.collect()
        torch.cuda.empty_cache()

    return results


def bench_fused_adaln_qkv_micro() -> List[Dict[str, Any]]:
    """Benchmark fused AdaLN + Dynamic Quant (quantize-once) + 3x Q/K/V vs BF16 eager."""
    results: List[Dict[str, Any]] = []
    H = 3072
    dtype = torch.bfloat16

    for S in (1536, 3072, 4096):
        torch.manual_seed(2000 + S)
        wq_bf = nn.Linear(H, H, bias=True, device="cuda", dtype=dtype)
        wk_bf = nn.Linear(H, H, bias=True, device="cuda", dtype=dtype)
        wv_bf = nn.Linear(H, H, bias=True, device="cuda", dtype=dtype)
        with torch.no_grad():
            for l in (wq_bf, wk_bf, wv_bf):
                l.weight.normal_(0.0, 0.02)
                l.bias.normal_(0.0, 0.01)

        wq_i8 = PPUInt8Linear.from_linear(wq_bf)
        wk_i8 = PPUInt8Linear.from_linear(wk_bf)
        wv_i8 = PPUInt8Linear.from_linear(wv_bf)

        x = torch.randn((1, S, H), dtype=dtype, device="cuda")
        scale = torch.randn((1, H), dtype=torch.float32, device="cuda") * 0.1
        shift = torch.randn((1, H), dtype=torch.float32, device="cuda") * 0.1

        def _bf16_eager():
            xf = x.float()
            xh = F.layer_norm(xf, (H,), eps=1e-6)
            h = (xh * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)).to(dtype)
            return wq_bf(h), wk_bf(h), wv_bf(h)

        def _bf16_track2():
            h = fused_dit_adaln_modulate(x, scale, shift, eps=1e-6, norm_type="layernorm")
            return wq_bf(h), wk_bf(h), wv_bf(h)

        def _int8_fused():
            hq, hs = fused_adaln_dynamic_quant_int8(x, scale, shift, eps=1e-6, norm_type="layernorm")
            return (
                wq_i8.forward_quantized(hq, hs, out_dtype=dtype),
                wk_i8.forward_quantized(hq, hs, out_dtype=dtype),
                wv_i8.forward_quantized(hq, hs, out_dtype=dtype),
            )

        with torch.no_grad():
            q0, k0, v0 = _bf16_eager()
            q1, k1, v1 = _int8_fused()
            cos = min(_cos_sim(q1, q0), _cos_sim(k1, k0), _cos_sim(v1, v0))

            eager_ms = _time_cuda(_bf16_eager, warmup=10, iters=30)
            track2_ms = _time_cuda(_bf16_track2, warmup=10, iters=30)
            int8_ms = _time_cuda(_int8_fused, warmup=10, iters=30)

        results.append({
            "case": f"AdaLN_QKV_S{S}_H{H}",
            "S": S,
            "H": H,
            "bf16_eager_ms": round(eager_ms, 4),
            "bf16_track2_ms": round(track2_ms, 4),
            "int8_fused_ms": round(int8_ms, 4),
            "speedup_vs_bf16_eager": round(eager_ms / int8_ms, 3),
            "speedup_vs_bf16_track2": round(track2_ms / int8_ms, 3),
            "min_qkv_cos_sim": round(cos, 6),
        })
        del wq_bf, wk_bf, wv_bf, wq_i8, wk_i8, wv_i8, x, scale, shift
        gc.collect()
        torch.cuda.empty_cache()

    return results


def bench_fused_kernels_micro() -> Dict[str, List[Dict[str, Any]]]:
    """Micro-benchmarks for each of the 3 Track 7 native CUDA kernels vs PyTorch eager."""
    dtype = torch.bfloat16
    quant_res = []
    adaln_q_res = []
    epilogue_res = []

    with torch.no_grad():
        # Kernel 1: fused_dynamic_quant_int8
        for S, K in ((1536, 3072), (3072, 3072), (3072, 14336)):
            x = torch.randn((S, K), dtype=dtype, device="cuda")

            def _eager_q():
                xf = x.float()
                sc = torch.clamp(xf.abs().amax(dim=-1) / 127.0, min=1e-8)
                q = torch.clamp(torch.round(xf / sc.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
                return q, sc

            e_ms = _time_cuda(_eager_q, warmup=10, iters=30)
            p_ms = _time_cuda(lambda: fused_dynamic_quant_int8(x), warmup=10, iters=30)
            nbytes = S * K * 2 + S * K * 1 + S * 4
            quant_res.append({
                "case": f"S{S}_K{K}",
                "eager_ms": round(e_ms, 4),
                "ppu_ms": round(p_ms, 4),
                "speedup": round(e_ms / p_ms, 2),
                "ppu_gbps": round(_gbps(nbytes, p_ms), 1),
            })

        # Kernel 2: fused_adaln_dynamic_quant_int8
        for S, H in ((1536, 3072), (3072, 3072), (4096, 3072)):
            x = torch.randn((1, S, H), dtype=dtype, device="cuda")
            sc = torch.randn((1, H), dtype=torch.float32, device="cuda") * 0.1
            sh = torch.randn((1, H), dtype=torch.float32, device="cuda") * 0.1

            def _eager_aq():
                xh = F.layer_norm(x.float(), (H,), eps=1e-6)
                y = xh * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)
                rs = torch.clamp(y.abs().amax(dim=-1) / 127.0, min=1e-8)
                q = torch.clamp(torch.round(y / rs.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
                return q, rs

            e_ms = _time_cuda(_eager_aq, warmup=10, iters=30)
            p_ms = _time_cuda(lambda: fused_adaln_dynamic_quant_int8(x, sc, sh, eps=1e-6), warmup=10, iters=30)
            nbytes = S * H * 2 + S * H * 1 + 2 * H * 4 + S * 4
            adaln_q_res.append({
                "case": f"S{S}_H{H}",
                "eager_ms": round(e_ms, 4),
                "ppu_ms": round(p_ms, 4),
                "speedup": round(e_ms / p_ms, 2),
                "ppu_gbps": round(_gbps(nbytes, p_ms), 1),
            })

        # Kernel 3: fused_int32_dequant_epilogue (with bias + gate + residual)
        for S, N in ((1536, 3072), (3072, 3072), (3072, 14336)):
            c = torch.randint(-20000, 20000, (1, S, N), dtype=torch.int32, device="cuda")
            rs = torch.rand((1, S), dtype=torch.float32, device="cuda") * 0.01
            cs = torch.rand((N,), dtype=torch.float32, device="cuda") * 0.01
            bias = torch.randn((N,), dtype=dtype, device="cuda") * 0.1
            gate = torch.randn((1, N), dtype=torch.float32, device="cuda") * 0.5
            res = torch.randn((1, S, N), dtype=dtype, device="cuda")

            def _eager_ep():
                val = c.float() * rs.unsqueeze(-1) * cs + bias.float()
                return (res.float() + gate.unsqueeze(1) * val).to(dtype)

            e_ms = _time_cuda(_eager_ep, warmup=10, iters=30)
            p_ms = _time_cuda(
                lambda: fused_int32_dequant_epilogue(
                    c, rs, cs, bias=bias, gate=gate, residual=res, out_dtype=dtype
                ),
                warmup=10,
                iters=30,
            )
            nbytes = S * N * (4 + 2 + 2) + S * 4 + N * (4 + 2 + 4)
            epilogue_res.append({
                "case": f"S{S}_N{N}_gated_res",
                "eager_ms": round(e_ms, 4),
                "ppu_ms": round(p_ms, 4),
                "speedup": round(e_ms / p_ms, 2),
                "ppu_gbps": round(_gbps(nbytes, p_ms), 1),
            })

    return {
        "fused_dynamic_quant_int8": quant_res,
        "fused_adaln_dynamic_quant_int8": adaln_q_res,
        "fused_int32_dequant_epilogue": epilogue_res,
    }


# =============================================================================
# 2. Exact Wan2.2-TI2V-5B 30-Layer Model (Matches 825 Safetensors Keys Strictly)
# =============================================================================
class WanRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)

    _zw810e_canonical_wan22_rmsnorm_forward = forward


class WanSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps)
        self.norm_k = WanRMSNorm(dim, eps=eps)

    @staticmethod
    def _apply_rope_eager(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        c = cos.unsqueeze(-2).float()
        s = sin.unsqueeze(-2).float()
        a, b = xf[..., 0::2], xf[..., 1::2]
        return torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2).to(x.dtype)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, use_track2: bool = False
    ) -> torch.Tensor:
        B, S, H = x.shape
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        if use_track2:
            q = fused_rmsnorm(q, self.norm_q.weight, eps=self.norm_q.eps)
            k = fused_rmsnorm(k, self.norm_k.weight, eps=self.norm_k.eps)
        else:
            q = self.norm_q(q)
            k = self.norm_k(k)
        q = q.view(B, S, self.num_heads, self.head_dim)
        k = k.view(B, S, self.num_heads, self.head_dim)
        v = v.view(B, S, self.num_heads, self.head_dim)
        if use_track2:
            q, k = fused_vision_rope_3d(q, k, cos, sin, interleaved=True)
        else:
            q = self._apply_rope_eager(q, cos, sin)
            k = self._apply_rope_eager(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2).contiguous().view(B, S, H)
        return self.o(out)

    _zw810e_canonical_wan22_self_attn_forward = forward


class WanCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps)
        self.norm_k = WanRMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, context: torch.Tensor, use_track2: bool = False) -> torch.Tensor:
        B, S, H = x.shape
        S_ctx = context.shape[1]
        q = self.q(x)
        k = self.k(context)
        v = self.v(context)
        if use_track2:
            q = fused_rmsnorm(q, self.norm_q.weight, eps=self.norm_q.eps)
            k = fused_rmsnorm(k, self.norm_k.weight, eps=self.norm_k.eps)
        else:
            q = self.norm_q(q)
            k = self.norm_k(k)
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S_ctx, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S_ctx, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, S, H)
        return self.o(out)

    _zw810e_canonical_wan22_cross_attn_forward = forward


class WanAttentionBlock(nn.Module):
    _zw810e_canonical_wan22_block = True

    def __init__(self, dim: int, ffn_dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.use_track2 = False
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps, elementwise_affine=True)
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))
        self.self_attn = WanSelfAttention(dim, num_heads, eps=eps)
        self.cross_attn = WanCrossAttention(dim, num_heads, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )

    def forward(
        self, x: torch.Tensor, e: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        mod = self.modulation.float() + e.float()
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [
            t.squeeze(1) for t in mod.chunk(6, dim=1)
        ]
        if self.use_track2:
            h1 = fused_dit_adaln_modulate(x, scale_msa, shift_msa, eps=self.norm1.eps, norm_type="layernorm")
        else:
            h1 = (self.norm1(x.float()) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)).to(x.dtype)
        y = self.self_attn(h1, cos, sin, use_track2=self.use_track2)
        x = (x.float() + y.float() * gate_msa.unsqueeze(1)).to(x.dtype)

        x = x + self.cross_attn(self.norm3(x), context, use_track2=self.use_track2)

        if self.use_track2:
            h2 = fused_dit_adaln_modulate(x, scale_mlp, shift_mlp, eps=self.norm2.eps, norm_type="layernorm")
        else:
            h2 = (self.norm2(x.float()) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)).to(x.dtype)
        x = (x.float() + self.ffn(h2).float() * gate_mlp.unsqueeze(1)).to(x.dtype)
        return x

    _zw810e_canonical_wan22_forward = forward


class WanHead(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_prod: int = 4, eps: float = 1e-6):
        super().__init__()
        self.use_track2 = False
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * patch_prod)
        self.modulation = nn.Parameter(torch.zeros(1, 2, dim))

    def forward(self, x: torch.Tensor, t_embed: torch.Tensor) -> torch.Tensor:
        mod = self.modulation.float() + t_embed.float().unsqueeze(1)
        shift, scale = mod[:, 0], mod[:, 1]
        if self.use_track2:
            h = fused_dit_adaln_modulate(x, scale, shift, eps=self.norm.eps, norm_type="layernorm")
        else:
            h = (self.norm(x.float()) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)).to(x.dtype)
        return self.head(h)


class Wan22TI2VModel(nn.Module):
    """Exact Wan2.2-TI2V-5B 30-layer architecture (825 safetensors tensors, strict=True)."""

    def __init__(
        self,
        dim: int = 3072,
        ffn_dim: int = 14336,
        num_heads: int = 24,
        num_layers: int = 30,
        in_dim: int = 48,
        out_dim: int = 48,
        freq_dim: int = 256,
        text_dim: int = 4096,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([WanAttentionBlock(dim, ffn_dim, num_heads, eps=eps) for _ in range(num_layers)])
        self.head = WanHead(dim, out_dim, patch_prod=4, eps=eps)

    def set_track2(self, enabled: bool) -> None:
        for blk in self.blocks:
            blk.use_track2 = enabled
        self.head.use_track2 = enabled

    def forward(
        self,
        latents: torch.Tensor,    # [B, 48, F, 2*H, 2*W]
        t_freq: torch.Tensor,     # [B, 256]
        text_emb: torch.Tensor,   # [B, text_len, 4096]
        cos: torch.Tensor,        # [S, head_dim // 2]
        sin: torch.Tensor,        # [S, head_dim // 2]
    ) -> torch.Tensor:
        x = self.patch_embedding(latents).flatten(2).transpose(1, 2).contiguous()
        t = self.time_embedding(t_freq)
        e = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(text_emb)
        for blk in self.blocks:
            x = blk(x, e, cos, sin, context)
        return self.head(x, t)


def _load_wan22_real_weights(wan22_dir: Path, dtype: torch.dtype = torch.bfloat16) -> Tuple[Wan22TI2VModel, int]:
    from safetensors.torch import load_file

    cfg = json.loads((wan22_dir / "config.json").read_text(encoding="utf-8"))
    model = Wan22TI2VModel(
        dim=int(cfg["dim"]),
        ffn_dim=int(cfg["ffn_dim"]),
        num_heads=int(cfg["num_heads"]),
        num_layers=int(cfg["num_layers"]),
        in_dim=int(cfg["in_dim"]),
        out_dim=int(cfg["out_dim"]),
        freq_dim=int(cfg["freq_dim"]),
        eps=float(cfg.get("eps", 1e-6)),
    )
    index_path = wan22_dir / "diffusion_pytorch_model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(weight_map.values()))
    state_dict: Dict[str, torch.Tensor] = {}
    for shard in shards:
        shard_sd = load_file(str(wan22_dir / shard), device="cpu")
        for k, v in shard_sd.items():
            state_dict[k] = v.to(dtype)
    model.load_state_dict(state_dict, strict=True)
    num_tensors = len(state_dict)
    del state_dict
    gc.collect()
    return model.to(dtype=dtype).eval(), num_tensors


def _model_param_and_buffer_mib(model: nn.Module) -> float:
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total / (1024.0 ** 2)


def bench_wan22_5b_real_weights(wan22_dir: Path) -> Dict[str, Any]:
    dtype = torch.bfloat16
    print(f"Loading real 30-layer Wan2.2-TI2V-5B safetensors weights...")
    model, num_tensors = _load_wan22_real_weights(wan22_dir, dtype=dtype)
    model = model.to("cuda")
    torch.cuda.synchronize()
    bf16_weights_mib = _model_param_and_buffer_mib(model)

    cases_spec = [
        ("B=1,F=4,H=32,W=48 (S=1536, text_len=128)", 1, 4, 32, 48, 128),
        ("B=1,F=8,H=32,W=48 (S=3072, text_len=128)", 1, 8, 32, 48, 128),
    ]

    # Prepare deterministic inputs per shape and measure BF16 Eager + BF16 Track 2 first
    inputs_by_case = {}
    bf16_outputs = {}
    bf16_metrics = {}

    with torch.no_grad():
        for label, B, F_t, H_lat, W_lat, text_len in cases_spec:
            # patch_embedding has kernel_size=(1, 2, 2), stride=(1, 2, 2) -> S = F * (H/2) * (W/2)
            S = F_t * (H_lat // 2) * (W_lat // 2)
            torch.manual_seed(2026 + S)
            latents = torch.randn((B, 48, F_t, H_lat, W_lat), dtype=dtype, device="cuda")
            t_freq = torch.randn((B, 256), dtype=dtype, device="cuda")
            text_emb = torch.randn((B, text_len, 4096), dtype=dtype, device="cuda")
            angles = torch.randn((S, model.head_dim // 2), dtype=torch.float32, device="cuda")
            cos = torch.cos(angles).to(dtype)
            sin = torch.sin(angles).to(dtype)
            inputs_by_case[S] = (latents, t_freq, text_emb, cos, sin)

            # (a) BF16 Eager
            model.set_track2(False)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            y_eager = model(latents, t_freq, text_emb, cos, sin)
            torch.cuda.synchronize()
            eager_peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            eager_ms = _time_cuda(lambda: model(latents, t_freq, text_emb, cos, sin), warmup=3, iters=10)
            bf16_outputs[S] = y_eager.detach().cpu()

            # (b) BF16 + Track 2 Fused
            model.set_track2(True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            y_t2 = model(latents, t_freq, text_emb, cos, sin)
            torch.cuda.synchronize()
            t2_peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            t2_ms = _time_cuda(lambda: model(latents, t_freq, text_emb, cos, sin), warmup=3, iters=10)
            t2_cos = _cos_sim(y_t2.cpu(), bf16_outputs[S])

            bf16_metrics[S] = {
                "shape": label,
                "S": S,
                "bf16_eager_ms": round(eager_ms, 2),
                "bf16_eager_peak_mib": round(eager_peak_mib, 1),
                "bf16_track2_ms": round(t2_ms, 2),
                "bf16_track2_peak_mib": round(t2_peak_mib, 1),
                "bf16_track2_cos_sim": round(t2_cos, 6),
            }
            del y_eager, y_t2
            gc.collect()
            torch.cuda.empty_cache()

        # (c) Convert in-place to W8A8 INT8 + Track 2 + Track 7 Fused (store_originals="none" to measure true 2x HBM drop!)
        model.set_track2(True)
        hook_info = enable_dit_int8_inference(model, store_originals="none", fuse_blocks=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        int8_weights_mib = _model_param_and_buffer_mib(model)

        case_results = []
        for label, B, F_t, H_lat, W_lat, text_len in cases_spec:
            S = F_t * (H_lat // 2) * (W_lat // 2)
            latents, t_freq, text_emb, cos, sin = inputs_by_case[S]
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            y_int8 = model(latents, t_freq, text_emb, cos, sin)
            torch.cuda.synchronize()
            int8_peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            int8_ms = _time_cuda(lambda: model(latents, t_freq, text_emb, cos, sin), warmup=3, iters=10)
            int8_cos = _cos_sim(y_int8.cpu(), bf16_outputs[S])

            m = bf16_metrics[S]
            saved_mib = m["bf16_eager_peak_mib"] - int8_peak_mib
            saved_pct = 100.0 * saved_mib / m["bf16_eager_peak_mib"] if m["bf16_eager_peak_mib"] > 0 else 0.0
            case_results.append({
                "shape": label,
                "S": S,
                "bf16_eager_ms": m["bf16_eager_ms"],
                "bf16_track2_ms": m["bf16_track2_ms"],
                "w8a8_int8_fused_ms": round(int8_ms, 2),
                "speedup_vs_bf16_eager": round(m["bf16_eager_ms"] / int8_ms, 3),
                "speedup_vs_bf16_track2": round(m["bf16_track2_ms"] / int8_ms, 3),
                "bf16_eager_peak_mib": m["bf16_eager_peak_mib"],
                "bf16_track2_peak_mib": m["bf16_track2_peak_mib"],
                "w8a8_int8_peak_mib": round(int8_peak_mib, 1),
                "peak_hbm_saved_mib": round(saved_mib, 1),
                "peak_hbm_saved_pct": round(saved_pct, 2),
                "bf16_track2_cos_sim_vs_eager": m["bf16_track2_cos_sim"],
                "w8a8_int8_cos_sim_vs_eager": round(int8_cos, 6),
            })
            del y_int8
            gc.collect()
            torch.cuda.empty_cache()

    del model, inputs_by_case, bf16_outputs
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": "Wan2.2-TI2V-5B (real 30-layer 5.00B safetensors weights)",
        "tensors_loaded_strict": num_tensors,
        "quantized_linears": hook_info["replaced_count"],
        "skipped_bf16_linears": hook_info["skipped_count"],
        "fused_blocks": hook_info["fused_blocks_count"],
        "bf16_weights_mib": round(bf16_weights_mib, 1),
        "w8a8_int8_weights_mib": round(int8_weights_mib, 1),
        "weight_compression_ratio": round(bf16_weights_mib / int8_weights_mib, 2),
        "cases": case_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Track 7 PPU-ZW810E W8A8 INT8 DiT inference engine.")
    parser.add_argument("--output", type=str, default="results/track7_int8_dit.json")
    parser.add_argument("--wan22-dir", type=str, default=None, help="Optional directory containing Wan2.2-TI2V-5B safetensors weights")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA/PPU device required"
    props = torch.cuda.get_device_properties(0)
    print(f"Benchmarking Track 7 ppu_int8_dit on {props.name} (MPs={props.multi_processor_count}, L2={props.L2_cache_size // (1024*1024)}MiB)...")

    payload: Dict[str, Any] = {
        "track": "track7_int8_dit",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": {
            "name": props.name,
            "capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
            "total_memory_mb": int(props.total_memory // (1024 * 1024)),
            "l2_cache_mb": int(props.L2_cache_size // (1024 * 1024)),
            "warp_size": props.warp_size,
        },
        "software": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "methodology": {
            "latency_metric": "median CUDA-event operator invocation latency (ms)",
            "memory_metric": "torch.cuda.max_memory_allocated() peak HBM (MiB)",
            "accuracy_metric": "cosine similarity vs BF16 eager reference",
        },
        "linear_micro": bench_linear_micro(),
        "fused_adaln_qkv_micro": bench_fused_adaln_qkv_micro(),
        "kernel_micro": bench_fused_kernels_micro(),
    }

    if args.wan22_dir:
        payload["wan22_5b_real_weights"] = bench_wan22_5b_real_weights(Path(args.wan22_dir))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")

    print("\n=== Standalone Linear Micro-Benchmarks ===")
    for r in payload["linear_micro"]:
        print(
            f"  {r['case']:18s}: BF16={r['bf16_ms']:.3f}ms ({r['bf16_tflops']:5.1f} TF) | "
            f"INT8 e2e={r['int8_e2e_ms']:.3f}ms ({r['speedup_e2e_vs_bf16']:.2f}x) | "
            f"prequant={r['int8_prequant_ms']:.3f}ms ({r['speedup_prequant_vs_bf16']:.2f}x) | "
            f"raw_mm={r['int8_raw_mm_tops']:.1f} TOPs | cos={r['cos_sim_vs_bf16']:.5f}"
        )

    print("\n=== Fused AdaLN + Dynamic Quant + QKV Reuse ===")
    for r in payload["fused_adaln_qkv_micro"]:
        print(
            f"  {r['case']:20s}: BF16 eager={r['bf16_eager_ms']:.3f}ms | BF16 T2={r['bf16_track2_ms']:.3f}ms | "
            f"INT8 fused={r['int8_fused_ms']:.3f}ms ({r['speedup_vs_bf16_eager']:.2f}x eager, {r['speedup_vs_bf16_track2']:.2f}x T2) | "
            f"cos={r['min_qkv_cos_sim']:.5f}"
        )

    if "wan22_5b_real_weights" in payload:
        w = payload["wan22_5b_real_weights"]
        print(
            f"\n=== {w['model']} ({w['tensors_loaded_strict']} tensors, "
            f"weights {w['bf16_weights_mib']:.0f} -> {w['w8a8_int8_weights_mib']:.0f} MiB, {w['weight_compression_ratio']}x) ==="
        )
        for c in w["cases"]:
            print(
                f"  {c['shape']}:\n"
                f"    BF16 Eager={c['bf16_eager_ms']:.2f}ms (peak {c['bf16_eager_peak_mib']:.1f} MiB) | "
                f"BF16+T2={c['bf16_track2_ms']:.2f}ms | "
                f"W8A8+T2+T7={c['w8a8_int8_fused_ms']:.2f}ms (peak {c['w8a8_int8_peak_mib']:.1f} MiB, -{c['peak_hbm_saved_pct']:.1f}%)\n"
                f"    Speedup: {c['speedup_vs_bf16_eager']:.2f}x vs BF16 Eager, {c['speedup_vs_bf16_track2']:.2f}x vs BF16+T2 | "
                f"30-layer cos_sim={c['w8a8_int8_cos_sim_vs_eager']:.6f}"
            )


if __name__ == "__main__":
    main()
