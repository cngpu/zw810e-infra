#!/usr/bin/env python3
"""
Track 6 real-silicon demo workload for `ppu-opt profile` on PPU-ZW810E.

Modes:
  - `--mode antipatterns` (default): Separates tensor allocation + one-time
    kernel warmup before the profiled loop, then deliberately exercises three
    common Zhenwu PPU training/inference bottlenecks:
      1. Eager Launch Cliff: burst of tiny eager kernels (< 15 us each, no Graphs).
      2. Slow Non-GEMM Glue Hotspots: unfused RMSNorm + SwiGLU + RoPE (> 10%).
      3. Blocking Host Sync / aten::copy_ Stalls: per-step `.item()` + pageable `.cpu()`.
  - `--mode clean`: Separates setup + warmup GEMM before the measured loop,
    then runs a GEMM-dominated steady-state loop with zero per-step host syncs
    and zero small-kernel launch bursts.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F

try:
    from ppu_opt.profiler import get_max_steps, profiler_step
except Exception:  # pragma: no cover - standalone fallback
    def get_max_steps(default: int | None = None) -> int | None:
        raw = os.environ.get("PPU_OPT_PROFILE_MAX_STEPS")
        return int(raw) if raw and raw.isdigit() else default

    def profiler_step() -> None:
        return None


def _unfused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype) * weight


def _unfused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def _setup_antipatterns(device: torch.device) -> tuple[torch.Tensor, ...]:
    """Allocate tensors and run one-time warmup outside the steady-state loop."""
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    bsz, seq, hidden = 8, 256, 2048

    x = torch.randn(bsz, seq, hidden, device=device, dtype=dtype)
    rms_w = torch.ones(hidden, device=device, dtype=dtype)
    cos = torch.ones(1, seq, hidden // 2, device=device, dtype=dtype)
    sin = torch.zeros(1, seq, hidden // 2, device=device, dtype=dtype)
    w_gate = torch.randn(hidden, hidden, device=device, dtype=dtype) * 0.02
    w_up = torch.randn(hidden, hidden, device=device, dtype=dtype) * 0.02
    tiny_a = torch.randn(32, 64, device=device, dtype=dtype)
    tiny_b = torch.randn(32, 64, device=device, dtype=dtype)

    # One-time kernel JIT/allocator warmup
    _ = F.linear(_unfused_rmsnorm(x, rms_w), w_gate)
    _ = F.silu(torch.add(tiny_a, tiny_b))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return x, rms_w, cos, sin, w_gate, w_up, tiny_a, tiny_b


def run_antipatterns(steps: int, device: torch.device) -> float:
    x, rms_w, cos, sin, w_gate, w_up, tiny_a, tiny_b = _setup_antipatterns(device)

    acc = 0.0
    for _ in range(steps):
        # 1. Unfused Non-GEMM Glue Hotspots (RMSNorm + RoPE + SwiGLU > 10% device time)
        h = _unfused_rmsnorm(x, rms_w)
        h = _unfused_rope(h, cos, sin)
        gate = F.linear(h, w_gate)
        up = F.linear(h, w_up)
        mlp = F.silu(gate) * up
        mlp = _unfused_rmsnorm(mlp, rms_w)

        # 2. Eager Launch Cliff (burst of tiny < 15 us eager elementwise launches)
        t = tiny_a
        for _ in range(25):
            t = torch.add(t, tiny_b)
            t = F.silu(t)

        # 3. Blocking Host Sync + unpinned pageable D2H aten::copy_ stall
        scalar = mlp.mean().float().item()
        host_slice = mlp[0, :32, :256].detach().cpu()
        acc += scalar + float(host_slice[0, 0])

        profiler_step()

    return acc


def _setup_clean(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Allocate GEMM operands cheaply (avoiding expensive Philox RNG init kernels
    that skew full-process Asight captures) and run one-time warmup.
    """
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    a = torch.ones((2048, 2048), device=device, dtype=dtype) * 0.01
    b = torch.ones((2048, 2048), device=device, dtype=dtype) * 0.01
    _ = torch.matmul(a, b)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return a, b


def run_clean(steps: int, device: torch.device) -> float:
    a, b = _setup_clean(device)
    out = a
    for _ in range(steps):
        # Multiple large BF16 GEMMs per step so steady-state compute dominates
        # (>98% of device time) even under whole-process Asight profiling.
        for _ in range(16):
            out = torch.matmul(a, b)
        profiler_step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return float(out.shape[0])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 6 PPU profiler demo workload.")
    parser.add_argument("--mode", choices=("antipatterns", "clean"), default="antipatterns")
    parser.add_argument("--steps", type=int, default=6)
    args = parser.parse_args(argv)

    cap = get_max_steps(None)
    steps = min(args.steps, cap) if cap is not None else args.steps
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "clean":
        val = run_clean(steps, device)
    else:
        val = run_antipatterns(steps, device)

    print(f"bench_track6_profile_demo mode={args.mode} device={device} steps={steps} checksum={val:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
