"""Honest silicon benchmarks for Track 2 PPU-ZW810E native training kernels.

Methodology & Metrics:
- Latency (``*_ms``): median CUDA-event operator invocation latency across timed repetitions
  after warmup.
- Bandwidth (``*_gbps``): logical effective HBM bandwidth = minimum theoretical tensor traffic
  (bytes) / median latency (s).
- Baselines: PyTorch eager, ``torch.compile`` (Inductor), and ``F.layer_norm`` baseline for
  AdaLN LayerNorm cases.
- End-to-end 12-layer benchmark: synthetic ``WamDiTModel`` (modeling FastWAM / Wan2.2-1.3B
  block dimensions) measuring ``fwd`` / ``fwd+bwd`` invocation latency and PyTorch
  ``torch.cuda.max_memory_allocated()`` peak HBM footprint.

Saves verified JSON results to ``results/track2_train_ops.json``.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import json
import os
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from integrations.veomni_ppu import WamDiTModel, enable_wam_dit_ppu_ops
from kernels.train_ops import (
    fused_dit_adaln_modulate,
    fused_rmsnorm,
    fused_swiglu,
    fused_swiglu_packed,
    fused_vision_rope_3d,
)


def _time_cuda(fn: Callable[[], Any], warmup: int = 15, iters: int = 50) -> float:
    """Return median GPU execution time in milliseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms: List[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))
    return float(statistics.median(times_ms))


def _gbps(num_bytes: int, ms: float) -> float:
    if ms <= 0.0:
        return 0.0
    return float(num_bytes) / (ms * 1e-3) / 1e9


def _try_compile(fn: Callable) -> Optional[Callable]:
    try:
        # Allow retain_graph=True during isolated backward-only timing in torch 2.6 inductor.
        if hasattr(torch, "_functorch") and hasattr(torch._functorch, "config"):
            torch._functorch.config.donated_buffer = False
        return torch.compile(fn)
    except Exception:
        return None


def _bench_fwd_bwd(
    make_inputs: Callable[[], Tuple[List[torch.Tensor], List[torch.Tensor]]],
    op_fn: Callable[[List[torch.Tensor]], Tuple[torch.Tensor, ...]],
    fwd_bytes: int,
    bwd_bytes: int,
    warmup: int = 12,
    iters: int = 40,
) -> Dict[str, float]:
    """Measure fwd, bwd, and combined fwd+bwd latencies and bandwidths."""
    # 1. Forward only (no_grad)
    inputs_ng, _ = make_inputs()
    with torch.no_grad():
        fwd_ms = _time_cuda(lambda: op_fn(inputs_ng), warmup=warmup, iters=iters)

    # 2. Backward only (reuse graph via retain_graph=True on a fresh output)
    inputs_b, grads_out = make_inputs()
    for t in inputs_b:
        if t.is_floating_point():
            t.requires_grad_(True)
    outs = op_fn(inputs_b)
    out_tensors = [o for o in outs if o is not None]

    def _run_bwd():
        for t in inputs_b:
            t.grad = None
        torch.autograd.backward(out_tensors, grads_out, retain_graph=True)

    bwd_ms = _time_cuda(_run_bwd, warmup=warmup, iters=iters)

    # 3. Full fwd+bwd training step
    inputs_fb, grads_fb = make_inputs()
    for t in inputs_fb:
        if t.is_floating_point():
            t.requires_grad_(True)

    def _run_fwd_bwd():
        for t in inputs_fb:
            t.grad = None
        outs_step = op_fn(inputs_fb)
        torch.autograd.backward([o for o in outs_step if o is not None], grads_fb)

    fwd_bwd_ms = _time_cuda(_run_fwd_bwd, warmup=warmup, iters=iters)

    return {
        "fwd_ms": round(fwd_ms, 4),
        "bwd_ms": round(bwd_ms, 4),
        "fwd_bwd_ms": round(fwd_bwd_ms, 4),
        "fwd_gbps": round(_gbps(fwd_bytes, fwd_ms), 2),
        "bwd_gbps": round(_gbps(bwd_bytes, bwd_ms), 2),
        "fwd_bwd_gbps": round(_gbps(fwd_bytes + bwd_bytes, fwd_bwd_ms), 2),
    }


def _eager_rope_pair(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool):
    def _rot(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        cf = cos.unsqueeze(-2).float()
        sf = sin.unsqueeze(-2).float()
        if not interleaved:
            half = x.shape[-1] // 2
            a, b = xf[..., :half], xf[..., half:]
            o0 = a * cf[..., :half] - b * sf[..., :half]
            o1 = b * cf[..., half:] + a * sf[..., half:]
            return torch.cat((o0, o1), dim=-1).to(x.dtype)
        a, b = xf[..., 0::2], xf[..., 1::2]
        if cf.shape[-1] == x.shape[-1]:
            c0, c1 = cf[..., 0::2], cf[..., 1::2]
            s0, s1 = sf[..., 0::2], sf[..., 1::2]
        else:
            c0 = c1 = cf
            s0 = s1 = sf
        o0 = a * c0 - b * s0
        o1 = b * c1 + a * s1
        return torch.stack((o0, o1), dim=-1).flatten(-2).to(x.dtype)

    return _rot(q), _rot(k)


def _eager_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * w.float()).to(x.dtype)


def _eager_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float, norm_type: str) -> torch.Tensor:
    xf = x.float()
    if norm_type == "rmsnorm":
        xh = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    else:
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        xh = (xf - mean) * torch.rsqrt(var + eps)
    return (xh * (1.0 + scale.unsqueeze(1).float()) + shift.unsqueeze(1).float()).to(x.dtype)


def _eager_adaln_fln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float) -> torch.Tensor:
    """PyTorch built-in F.layer_norm baseline in FP32 matching fused AdaLN numerical semantics."""
    xh = F.layer_norm(x.float(), (x.shape[-1],), weight=None, bias=None, eps=eps)
    return (xh * (1.0 + scale.unsqueeze(1).float()) + shift.unsqueeze(1).float()).to(x.dtype)


def bench_vision_rope_3d(include_compile: bool) -> List[Dict[str, Any]]:
    cases = [
        ("qwen25_vl_vision_shd_4096x16x80", None, 4096, 16, 80, False),
        ("veomni_multimodal_bshd_2x2048x32x128", 2, 2048, 32, 128, False),
        ("wan22_wam_dit_interleaved_2x4096x24x128", 2, 4096, 24, 128, True),
    ]
    results = []
    dtype = torch.bfloat16
    elem_bytes = 2

    for label, B, S, H, D, interleaved in cases:
        cos_dim = D // 2 if interleaved else D
        if B is None:
            qkv_shape = (S, 3, H, D)
            phase_shape = (S, cos_dim)
            unbind_dim = 1
            tokens = S
        else:
            qkv_shape = (B, S, 3, H, D)
            phase_shape = (B, S, cos_dim)
            unbind_dim = 2
            tokens = B * S

        cos = torch.cos(torch.randn(phase_shape, device="cuda", dtype=torch.float32)).to(dtype)
        sin = torch.sin(torch.randn(phase_shape, device="cuda", dtype=torch.float32)).to(dtype)

        # Min HBM bytes: read q, k + write q_out, k_out + read cos, sin
        qk_bytes = 2 * tokens * H * D * elem_bytes
        phase_bytes = 2 * cos.numel() * elem_bytes
        fwd_bytes = 2 * qk_bytes + phase_bytes
        bwd_bytes = 2 * qk_bytes + phase_bytes

        def make_inputs():
            qkv = torch.randn(qkv_shape, device="cuda", dtype=dtype)
            q_ref, k_ref, _ = qkv.unbind(dim=unbind_dim)
            dq = torch.randn_like(q_ref)
            dk = torch.randn_like(k_ref)
            return [qkv], [dq, dk]

        def eager_op(ins):
            q, k, _ = ins[0].unbind(dim=unbind_dim)
            return _eager_rope_pair(q, k, cos, sin, interleaved)

        def ppu_op(ins):
            q, k, _ = ins[0].unbind(dim=unbind_dim)
            return fused_vision_rope_3d(q, k, cos, sin, interleaved=interleaved)

        eager_res = _bench_fwd_bwd(make_inputs, eager_op, fwd_bytes, bwd_bytes)
        ppu_res = _bench_fwd_bwd(make_inputs, ppu_op, fwd_bytes, bwd_bytes)

        entry: Dict[str, Any] = {
            "case": label,
            "shape": {"B": B, "S": S, "H": H, "D": D, "interleaved": interleaved, "non_contiguous_unbind": True},
            "dtype": "bfloat16",
            "eager": eager_res,
            "ppu": ppu_res,
            "speedup_vs_eager": {
                "fwd": round(eager_res["fwd_ms"] / ppu_res["fwd_ms"], 2),
                "bwd": round(eager_res["bwd_ms"] / ppu_res["bwd_ms"], 2),
                "fwd_bwd": round(eager_res["fwd_bwd_ms"] / ppu_res["fwd_bwd_ms"], 2),
            },
        }
        if include_compile:
            compiled = _try_compile(lambda qkv_in: _eager_rope_pair(*qkv_in.unbind(dim=unbind_dim)[:2], cos, sin, interleaved))
            if compiled is not None:
                try:
                    comp_res = _bench_fwd_bwd(make_inputs, lambda ins: compiled(ins[0]), fwd_bytes, bwd_bytes)
                    entry["torch_compile"] = comp_res
                    entry["speedup_vs_compile"] = {
                        "fwd": round(comp_res["fwd_ms"] / ppu_res["fwd_ms"], 2),
                        "bwd": round(comp_res["bwd_ms"] / ppu_res["bwd_ms"], 2),
                        "fwd_bwd": round(comp_res["fwd_bwd_ms"] / ppu_res["fwd_bwd_ms"], 2),
                    }
                except Exception as exc:
                    entry["torch_compile_error"] = repr(exc)
        results.append(entry)
        gc.collect()
        torch.cuda.empty_cache()
    return results


def bench_swiglu(include_compile: bool) -> List[Dict[str, Any]]:
    cases = [
        ("qwen25_7b_split_4096x14336", 4096, 14336, False),
        ("wan22_dit_packed_4096x8192", 4096, 8192, True),
        ("veomni_unaligned_4096x5504", 4096, 5504, False),
    ]
    results = []
    dtype = torch.bfloat16
    elem_bytes = 2

    for label, M, D, packed in cases:
        n = M * D
        fwd_bytes = 3 * n * elem_bytes
        bwd_bytes = 5 * n * elem_bytes

        if not packed:
            def make_inputs():
                g = torch.randn(M, D, device="cuda", dtype=dtype)
                u = torch.randn(M, D, device="cuda", dtype=dtype)
                dy = torch.randn(M, D, device="cuda", dtype=dtype)
                return [g, u], [dy]

            def eager_op(ins):
                return ((F.silu(ins[0].float()) * ins[1].float()).to(dtype),)

            def ppu_op(ins):
                return (fused_swiglu(ins[0], ins[1]),)

            compile_target = lambda g, u: (F.silu(g.float()) * u.float()).to(dtype)
        else:
            def make_inputs():
                gu = torch.randn(M, 2 * D, device="cuda", dtype=dtype)
                dy = torch.randn(M, D, device="cuda", dtype=dtype)
                return [gu], [dy]

            def eager_op(ins):
                g, u = ins[0].chunk(2, dim=-1)
                return ((F.silu(g.float()) * u.float()).to(dtype),)

            def ppu_op(ins):
                return (fused_swiglu_packed(ins[0]),)

            def compile_target(gu):
                g, u = gu.chunk(2, dim=-1)
                return (F.silu(g.float()) * u.float()).to(dtype)

        eager_res = _bench_fwd_bwd(make_inputs, eager_op, fwd_bytes, bwd_bytes)
        ppu_res = _bench_fwd_bwd(make_inputs, ppu_op, fwd_bytes, bwd_bytes)

        entry: Dict[str, Any] = {
            "case": label,
            "shape": {"M": M, "D": D, "packed": packed},
            "dtype": "bfloat16",
            "eager": eager_res,
            "ppu": ppu_res,
            "speedup_vs_eager": {
                "fwd": round(eager_res["fwd_ms"] / ppu_res["fwd_ms"], 2),
                "bwd": round(eager_res["bwd_ms"] / ppu_res["bwd_ms"], 2),
                "fwd_bwd": round(eager_res["fwd_bwd_ms"] / ppu_res["fwd_bwd_ms"], 2),
            },
        }
        if include_compile:
            compiled = _try_compile(compile_target)
            if compiled is not None:
                try:
                    comp_op = (lambda ins: (compiled(ins[0]),)) if packed else (lambda ins: (compiled(ins[0], ins[1]),))
                    comp_res = _bench_fwd_bwd(make_inputs, comp_op, fwd_bytes, bwd_bytes)
                    entry["torch_compile"] = comp_res
                    entry["speedup_vs_compile"] = {
                        "fwd": round(comp_res["fwd_ms"] / ppu_res["fwd_ms"], 2),
                        "bwd": round(comp_res["bwd_ms"] / ppu_res["bwd_ms"], 2),
                        "fwd_bwd": round(comp_res["fwd_bwd_ms"] / ppu_res["fwd_bwd_ms"], 2),
                    }
                except Exception as exc:
                    entry["torch_compile_error"] = repr(exc)
        results.append(entry)
        gc.collect()
        torch.cuda.empty_cache()
    return results


def bench_rmsnorm(include_compile: bool) -> List[Dict[str, Any]]:
    cases = [
        ("qwen25_3b_4096x2048", 4096, 2048),
        ("qwen25_7b_4096x3584", 4096, 3584),
        ("llama_qwen3_4096x4096", 4096, 4096),
        ("qwen25_72b_4096x7168", 4096, 7168),
    ]
    results = []
    dtype = torch.bfloat16
    elem_bytes = 2

    for label, M, H in cases:
        fwd_bytes = (2 * M * H + H) * elem_bytes + M * 4
        bwd_bytes = (3 * M * H + 2 * H) * elem_bytes + M * 4

        def make_inputs():
            x = torch.randn(M, H, device="cuda", dtype=dtype)
            w = torch.ones(H, device="cuda", dtype=dtype)
            dy = torch.randn(M, H, device="cuda", dtype=dtype)
            return [x, w], [dy]

        eager_op = lambda ins: (_eager_rmsnorm(ins[0], ins[1], 1e-6),)
        ppu_op = lambda ins: (fused_rmsnorm(ins[0], ins[1], 1e-6),)

        eager_res = _bench_fwd_bwd(make_inputs, eager_op, fwd_bytes, bwd_bytes)
        ppu_res = _bench_fwd_bwd(make_inputs, ppu_op, fwd_bytes, bwd_bytes)

        entry: Dict[str, Any] = {
            "case": label,
            "shape": {"M": M, "H": H},
            "dtype": "bfloat16",
            "eager": eager_res,
            "ppu": ppu_res,
            "speedup_vs_eager": {
                "fwd": round(eager_res["fwd_ms"] / ppu_res["fwd_ms"], 2),
                "bwd": round(eager_res["bwd_ms"] / ppu_res["bwd_ms"], 2),
                "fwd_bwd": round(eager_res["fwd_bwd_ms"] / ppu_res["fwd_bwd_ms"], 2),
            },
        }
        if include_compile:
            compiled = _try_compile(lambda x, w: _eager_rmsnorm(x, w, 1e-6))
            if compiled is not None:
                try:
                    comp_res = _bench_fwd_bwd(make_inputs, lambda ins: (compiled(ins[0], ins[1]),), fwd_bytes, bwd_bytes)
                    entry["torch_compile"] = comp_res
                    entry["speedup_vs_compile"] = {
                        "fwd": round(comp_res["fwd_ms"] / ppu_res["fwd_ms"], 2),
                        "bwd": round(comp_res["bwd_ms"] / ppu_res["bwd_ms"], 2),
                        "fwd_bwd": round(comp_res["fwd_bwd_ms"] / ppu_res["fwd_bwd_ms"], 2),
                    }
                except Exception as exc:
                    entry["torch_compile_error"] = repr(exc)
        results.append(entry)
        gc.collect()
        torch.cuda.empty_cache()
    return results


def bench_dit_adaln(include_compile: bool) -> List[Dict[str, Any]]:
    cases = [
        ("fastwam_wan22_1_3b_ln_2x4096x1536", 2, 4096, 1536, "layernorm"),
        ("wan22_14b_zerowam_ln_2x2048x3072", 2, 2048, 3072, "layernorm"),
        ("dit_large_rmsnorm_2x2048x4096", 2, 2048, 4096, "rmsnorm"),
    ]
    results = []
    dtype = torch.bfloat16
    elem_bytes = 2

    for label, B, S, H, norm_type in cases:
        fwd_bytes = (2 * B * S * H + 2 * B * H) * elem_bytes + (2 if norm_type == "layernorm" else 1) * B * S * 4
        bwd_bytes = (3 * B * S * H + 3 * B * H) * elem_bytes + (2 if norm_type == "layernorm" else 1) * B * S * 4

        def make_inputs():
            x = torch.randn(B, S, H, device="cuda", dtype=dtype)
            sc = torch.randn(B, H, device="cuda", dtype=dtype) * 0.1
            sh = torch.randn(B, H, device="cuda", dtype=dtype) * 0.1
            dy = torch.randn(B, S, H, device="cuda", dtype=dtype)
            return [x, sc, sh], [dy]

        eager_op = lambda ins: (_eager_adaln(ins[0], ins[1], ins[2], 1e-6, norm_type),)
        ppu_op = lambda ins: (fused_dit_adaln_modulate(ins[0], ins[1], ins[2], eps=1e-6, norm_type=norm_type),)

        eager_res = _bench_fwd_bwd(make_inputs, eager_op, fwd_bytes, bwd_bytes)
        ppu_res = _bench_fwd_bwd(make_inputs, ppu_op, fwd_bytes, bwd_bytes)

        entry: Dict[str, Any] = {
            "case": label,
            "shape": {"B": B, "S": S, "H": H, "norm_type": norm_type, "cond": "per_batch"},
            "dtype": "bfloat16",
            "eager": eager_res,
            "ppu": ppu_res,
            "speedup_vs_eager": {
                "fwd": round(eager_res["fwd_ms"] / ppu_res["fwd_ms"], 2),
                "bwd": round(eager_res["bwd_ms"] / ppu_res["bwd_ms"], 2),
                "fwd_bwd": round(eager_res["fwd_bwd_ms"] / ppu_res["fwd_bwd_ms"], 2),
            },
        }
        if norm_type == "layernorm":
            fln_op = lambda ins: (_eager_adaln_fln(ins[0], ins[1], ins[2], 1e-6),)
            fln_res = _bench_fwd_bwd(make_inputs, fln_op, fwd_bytes, bwd_bytes)
            entry["eager_f_layer_norm"] = fln_res
            entry["speedup_vs_f_layer_norm"] = {
                "fwd": round(fln_res["fwd_ms"] / ppu_res["fwd_ms"], 2),
                "bwd": round(fln_res["bwd_ms"] / ppu_res["bwd_ms"], 2),
                "fwd_bwd": round(fln_res["fwd_bwd_ms"] / ppu_res["fwd_bwd_ms"], 2),
            }
        if include_compile:
            compiled = _try_compile(lambda x, sc, sh: _eager_adaln(x, sc, sh, 1e-6, norm_type))
            if compiled is not None:
                try:
                    comp_res = _bench_fwd_bwd(
                        make_inputs, lambda ins: (compiled(ins[0], ins[1], ins[2]),), fwd_bytes, bwd_bytes
                    )
                    entry["torch_compile"] = comp_res
                    entry["speedup_vs_compile"] = {
                        "fwd": round(comp_res["fwd_ms"] / ppu_res["fwd_ms"], 2),
                        "bwd": round(comp_res["bwd_ms"] / ppu_res["bwd_ms"], 2),
                        "fwd_bwd": round(comp_res["fwd_bwd_ms"] / ppu_res["fwd_bwd_ms"], 2),
                    }
                except Exception as exc:
                    entry["torch_compile_error"] = repr(exc)
        results.append(entry)
        gc.collect()
        torch.cuda.empty_cache()
    return results


def bench_e2e_12layer_dit_vla() -> Dict[str, Any]:
    """End-to-end 12-layer multimodal DiT/VLA training step (fwd+bwd) speedup & peak HBM reduction."""
    torch.manual_seed(2026)
    num_layers = 12
    B, S, H, num_heads, mlp_hidden = 2, 1024, 1536, 12, 4096
    head_dim = H // num_heads
    dtype = torch.bfloat16

    def _measure_model(use_ppu: bool) -> Dict[str, float]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = WamDiTModel(
            num_layers=num_layers,
            hidden_size=H,
            num_heads=num_heads,
            mlp_hidden_size=mlp_hidden,
            use_ppu_ops=False,
        ).to("cuda", dtype=dtype)
        if use_ppu:
            enable_wam_dit_ppu_ops(model)

        x = torch.randn(B, S, H, device="cuda", dtype=dtype)
        cond = torch.randn(B, H, device="cuda", dtype=dtype)
        target = torch.randn(B, S, H, device="cuda", dtype=dtype)
        angles = torch.randn(B, S, head_dim // 2, device="cuda", dtype=torch.float32)
        cos, sin = torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)

        # Warmup and record peak HBM on a clean step
        for _ in range(5):
            model.zero_grad(set_to_none=True)
            out = model(x, cond, cos, sin)
            loss = F.mse_loss(out.float(), target.float())
            loss.backward()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        model.zero_grad(set_to_none=True)
        out = model(x, cond, cos, sin)
        loss = F.mse_loss(out.float(), target.float())
        loss.backward()
        torch.cuda.synchronize()
        peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

        def _step():
            model.zero_grad(set_to_none=True)
            o = model(x, cond, cos, sin)
            l = F.mse_loss(o.float(), target.float())
            l.backward()

        step_ms = _time_cuda(_step, warmup=5, iters=20)
        with torch.no_grad():
            fwd_ms = _time_cuda(lambda: model(x, cond, cos, sin), warmup=5, iters=20)

        del model, x, cond, target, cos, sin, out, loss
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "fwd_ms": round(fwd_ms, 3),
            "fwd_bwd_ms": round(step_ms, 3),
            "peak_hbm_allocated_mb": round(peak_alloc_mb, 2),
        }

    eager = _measure_model(use_ppu=False)
    ppu = _measure_model(use_ppu=True)
    hbm_saved_mb = round(eager["peak_hbm_allocated_mb"] - ppu["peak_hbm_allocated_mb"], 2)
    hbm_saved_pct = round(100.0 * hbm_saved_mb / eager["peak_hbm_allocated_mb"], 2) if eager["peak_hbm_allocated_mb"] > 0 else 0.0

    return {
        "model": "Synthetic WamDiTModel (12-layer reference stack modeling FastWAM / Wan2.2-1.3B block dims)",
        "memory_metric": "torch.cuda.max_memory_allocated() (PyTorch allocator peak allocated bytes)",
        "config": {
            "num_layers": num_layers,
            "B": B,
            "S": S,
            "hidden_size": H,
            "num_heads": num_heads,
            "mlp_hidden_size": mlp_hidden,
            "dtype": "bfloat16",
        },
        "eager": eager,
        "ppu": ppu,
        "speedup_vs_eager": {
            "fwd": round(eager["fwd_ms"] / ppu["fwd_ms"], 2),
            "fwd_bwd": round(eager["fwd_bwd_ms"] / ppu["fwd_bwd_ms"], 2),
        },
        "peak_hbm_reduction_mb": hbm_saved_mb,
        "peak_hbm_reduction_pct": hbm_saved_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Track 2 PPU-ZW810E native training kernels.")
    parser.add_argument("--output", type=str, default="results/track2_train_ops.json")
    parser.add_argument("--no-compile", action="store_true", help="Skip torch.compile comparison")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "PPU/CUDA device required"
    props = torch.cuda.get_device_properties(0)
    include_compile = not args.no_compile

    print(f"Benchmarking Track 2 PPU training ops on {props.name} (MPs={props.multi_processor_count}, L2={props.L2_cache_size // (1024*1024)}MB)...")

    payload: Dict[str, Any] = {
        "track": "track2_train_ops",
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
            "latency_metric": "median CUDA event operator invocation latency (ms)",
            "bandwidth_metric": "logical effective HBM bandwidth = min theoretical tensor traffic / latency (GB/s)",
            "e2e_scope": "synthetic 12-layer WamDiTModel fwd+bwd latency & torch.cuda.max_memory_allocated()",
        },
        "kernels": {
            "fused_vision_rope_3d": bench_vision_rope_3d(include_compile),
            "fused_swiglu": bench_swiglu(include_compile),
            "fused_rmsnorm": bench_rmsnorm(include_compile),
            "fused_dit_adaln_modulate": bench_dit_adaln(include_compile),
        },
        "e2e_12layer_dit_vla": bench_e2e_12layer_dit_vla(),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")

    # Compact human-readable summary table
    for kname, entries in payload["kernels"].items():
        print(f"\n=== {kname} ===")
        for e in entries:
            sp = e["speedup_vs_eager"]
            comp_str = ""
            if "speedup_vs_compile" in e:
                sc = e["speedup_vs_compile"]
                comp_str = f" | vs compile fwd+bwd={sc['fwd_bwd']}x ({e['torch_compile']['fwd_bwd_ms']}ms)"
            fln_str = ""
            if "speedup_vs_f_layer_norm" in e:
                sf = e["speedup_vs_f_layer_norm"]
                fln_str = f" | vs F.layer_norm fwd+bwd={sf['fwd_bwd']}x ({e['eager_f_layer_norm']['fwd_bwd_ms']}ms)"
            print(
                f"  {e['case']}: fwd={e['ppu']['fwd_ms']}ms ({e['ppu']['fwd_gbps']}GB/s, {sp['fwd']}x) | "
                f"bwd={e['ppu']['bwd_ms']}ms ({e['ppu']['bwd_gbps']}GB/s, {sp['bwd']}x) | "
                f"fwd+bwd={e['ppu']['fwd_bwd_ms']}ms ({sp['fwd_bwd']}x eager){fln_str}{comp_str}"
            )
    e2e = payload["e2e_12layer_dit_vla"]
    print(
        f"\n=== E2E 12-Layer DiT/VLA Training Step ===\n"
        f"  Eager: fwd={e2e['eager']['fwd_ms']}ms, fwd+bwd={e2e['eager']['fwd_bwd_ms']}ms, peak HBM={e2e['eager']['peak_hbm_allocated_mb']}MB\n"
        f"  PPU:   fwd={e2e['ppu']['fwd_ms']}ms, fwd+bwd={e2e['ppu']['fwd_bwd_ms']}ms, peak HBM={e2e['ppu']['peak_hbm_allocated_mb']}MB\n"
        f"  Speedup: fwd={e2e['speedup_vs_eager']['fwd']}x, fwd+bwd={e2e['speedup_vs_eager']['fwd_bwd']}x | "
        f"Peak HBM reduction: {e2e['peak_hbm_reduction_mb']}MB ({e2e['peak_hbm_reduction_pct']}%)"
    )


if __name__ == "__main__":
    main()
