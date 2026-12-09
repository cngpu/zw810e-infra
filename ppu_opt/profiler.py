"""
ppu_opt.profiler — PPU/CUDA kernel & operator profiler with automated bottleneck
diagnosis for Alibaba T-Head Zhenwu PPU (PPU-ZW810E / ppu_10).

Features:
  - PyTorch PPU/CUDA Profiler mode (default): captures CPU + device kernels,
    operator self/total times, eager launch rate vs CUDA/PPU Graph replays,
    window-clamped host-to-device idle gap, and diagnoses:
      1. Eager Launch Cliff (high small-kernel count with mean duration < 15 us)
      2. Slow Non-GEMM Glue Hotspots (unfused SiLU/RMSNorm/RoPE/elementwise > 10%)
      3. Blocking Host Sync / aten::copy_ Stalls (.item()/.cpu()/pageable copies)
  - Optional `--asys` mode: wraps Alibaba Asight `asys profile` + `asys stats`
    when available, honors `--max-steps`, handles `asys stats` failures/timeouts
    cleanly, and reports unavailable without crashing when `asys` is absent.
  - Strictly lazy `torch` imports: importing this module never imports PyTorch.
"""

from __future__ import annotations

import csv
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Default paths where Alibaba Asight `asys` may reside on PPU hosts.
DEFAULT_ASYS_CANDIDATES = (
    "/usr/local/PPU_SDK/asight/bin/asys",
)

# Active step-counter context used when `--max-steps` is supplied.
_MAX_STEPS_LIMIT: Optional[int] = None
_CURRENT_STEPS: int = 0


class _MaxStepsReached(Exception):
    """Internal control-flow exception raised when profiler_step() hits max_steps in-process."""


def get_max_steps(default: Optional[int] = None) -> Optional[int]:
    """Return active `--max-steps` limit (from profiler or PPU_OPT_PROFILE_MAX_STEPS)."""
    if _MAX_STEPS_LIMIT is not None:
        return _MAX_STEPS_LIMIT
    raw = os.environ.get("PPU_OPT_PROFILE_MAX_STEPS")
    if raw:
        try:
            val = int(raw)
            return val if val > 0 else default
        except ValueError:
            return default
    return default


def profiler_step() -> None:
    """
    Optional hook a profiled script may call once per training/inference step.
    Honors `--max-steps K` in both in-process torch.profiler mode (raising
    `_MaxStepsReached`) and child-process `--asys` mode (reading
    `PPU_OPT_PROFILE_MAX_STEPS` and stopping cleanly with `SystemExit(0)`).
    """
    global _CURRENT_STEPS
    limit = _MAX_STEPS_LIMIT if _MAX_STEPS_LIMIT is not None else get_max_steps(None)
    if limit is None or limit <= 0:
        return
    _CURRENT_STEPS += 1
    if _CURRENT_STEPS >= limit:
        if _MAX_STEPS_LIMIT is not None:
            raise _MaxStepsReached()
        raise SystemExit(0)


# ---------------------------------------------------------------------------
# Kernel classification & interval helpers
# ---------------------------------------------------------------------------

_GEMM_OR_FUSED_PATTERNS = (
    "gemm",
    "sgemm",
    "hgemm",
    "bgemm",
    "igemm",
    "cutlass",
    "acblas",
    "cublas",
    "matmul",
    "flash_attn",
    "flash_fwd",
    "flash_bwd",
    "flash_mla",
    "ppu_fused",
    "ppu_w4a16",
    "ppu_punica",
    "fused_rmsnorm",
    "fused_swiglu",
    "fused_rope",
    "fused_silu",
    "triton_fused",
)

_NON_GEMM_GLUE_PATTERNS = (
    "silu",
    "swiglu",
    "gelu",
    "rms_norm",
    "rmsnorm",
    "layer_norm",
    "layernorm",
    "rope",
    "rotary",
    "elementwise",
    "vectorized_elementwise",
    "unrolled_elementwise",
    "rsqrt",
    "sigmoid",
    "mul_kernel",
    "add_kernel",
    "pow_kernel",
    "reduce_kernel",
    "softmax",
    "cat_array",
    "catarray",
    "index_elementwise",
    "copy_kernel",
)


def _is_non_gemm_glue_kernel(kernel_name: str) -> bool:
    lower = kernel_name.lower()
    if any(tok in lower for tok in _GEMM_OR_FUSED_PATTERNS):
        return False
    return any(tok in lower for tok in _NON_GEMM_GLUE_PATTERNS)


def _union_duration_us(intervals: Sequence[Tuple[float, float]]) -> float:
    """Compute union length of [start, end] microsecond intervals without double-counting overlap."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return 0.0
    valid.sort(key=lambda pair: pair[0])
    total = 0.0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _clamp_intervals_to_windows(
    intervals: Sequence[Tuple[float, float]],
    windows: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Clamp [start, end] intervals to exact [window_start, window_end] bounds."""
    if not windows:
        return [(s, e) for s, e in intervals if e > s]
    clamped: List[Tuple[float, float]] = []
    for s, e in intervals:
        if e <= s:
            continue
        for ws, we in windows:
            if we <= ws:
                continue
            cs = max(s, ws)
            ce = min(e, we)
            if ce > cs:
                clamped.append((cs, ce))
    return clamped


def _shorten_kernel_name(name: str, max_len: int = 110) -> str:
    clean = " ".join(name.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3] + "..."


# ---------------------------------------------------------------------------
# Trace summarization & automated diagnostics
# ---------------------------------------------------------------------------

def summarize_trace_events(
    events: Sequence[Dict[str, Any]],
    activities: Sequence[str],
    op_rows: Optional[List[Dict[str, Any]]] = None,
    device_name: Optional[str] = None,
    max_steps: Optional[int] = None,
    top: Optional[int] = None,
    target_returncode: int = 0,
) -> Dict[str, Any]:
    """
    Analyze Chrome trace events exported from `torch.profiler` and produce
    structured kernel/op summaries plus automated PPU performance findings.
    """
    durations_by_kernel: Dict[str, List[float]] = defaultdict(list)
    eager_by_kernel: Dict[str, List[float]] = defaultdict(list)

    eager_launch_corrs: set[Any] = set()
    graph_replays = 0
    launch_api_calls = 0
    launch_api_cpu_us = 0.0

    # Sync and memory-copy counters
    runtime_sync_calls = 0
    runtime_sync_cpu_us = 0.0
    blocking_memcpy_calls = 0
    blocking_memcpy_cpu_us = 0.0
    scalar_sync_calls = 0
    scalar_sync_cpu_us = 0.0
    aten_copy_calls = 0
    aten_copy_cpu_us = 0.0
    total_cpu_op_us = 0.0

    h2d_copies = 0
    d2h_copies = 0
    d2d_copies = 0
    p2p_copies = 0
    pageable_copies = 0
    total_memcpy_calls = 0
    memcpy_device_us = 0.0

    # Find optional target window marker so we ignore profiler-exit trailing syncs
    # and clamp device intervals to the exact profiled wall-time window.
    target_windows: List[Tuple[float, float]] = []
    for ev in events:
        if ev.get("name") == "__ppu_opt_profile_target__" and ev.get("ph") == "X":
            ts = float(ev.get("ts", 0.0))
            dur = float(ev.get("dur", 0.0))
            if dur > 0:
                target_windows.append((ts, ts + dur))

    def _in_target_window(ev: Dict[str, Any]) -> bool:
        if not target_windows:
            return True
        ts = float(ev.get("ts", 0.0))
        return any(s <= ts <= e for s, e in target_windows)

    # First pass: classify runtime API and CPU ops
    activity_timestamps: List[Tuple[float, float]] = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", ""))
        name = str(ev.get("name", ""))
        lower = name.lower()
        dur = float(ev.get("dur", 0.0) or 0.0)
        ts = float(ev.get("ts", 0.0) or 0.0)
        args = ev.get("args") or {}

        if cat.endswith("_runtime") or cat.endswith("_driver"):
            if dur > 0:
                activity_timestamps.append((ts, ts + dur))
            if "graphlaunch" in lower:
                graph_replays += 1
            elif "launchkernel" in lower or "launchcooperativekernel" in lower:
                launch_api_calls += 1
                launch_api_cpu_us += dur
                corr = args.get("correlation")
                if corr is not None:
                    eager_launch_corrs.add(corr)
            elif any(tok in lower for tok in ("streamsynchronize", "devicesynchronize", "eventsynchronize", "ctxsynchronize")):
                if _in_target_window(ev):
                    runtime_sync_calls += 1
                    runtime_sync_cpu_us += dur
            elif "memcpy" in lower and "async" not in lower:
                if _in_target_window(ev):
                    blocking_memcpy_calls += 1
                    blocking_memcpy_cpu_us += dur

        elif cat == "cpu_op":
            total_cpu_op_us += dur
            if lower == "aten::copy_":
                aten_copy_calls += 1
                aten_copy_cpu_us += dur
            elif lower in ("aten::item", "aten::_local_scalar_dense"):
                scalar_sync_calls += 1
                scalar_sync_cpu_us += dur

    # Second pass: classify device kernels and memcpy events
    device_intervals: List[Tuple[float, float]] = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", ""))
        name = str(ev.get("name", ""))
        lower = name.lower()
        dur = float(ev.get("dur", 0.0) or 0.0)
        ts = float(ev.get("ts", 0.0) or 0.0)
        args = ev.get("args") or {}

        if cat == "kernel":
            durations_by_kernel[name].append(dur)
            if dur > 0:
                device_intervals.append((ts, ts + dur))
                activity_timestamps.append((ts, ts + dur))
            corr = args.get("correlation")
            if not graph_replays or (corr is not None and corr in eager_launch_corrs):
                eager_by_kernel[name].append(dur)
        elif cat == "gpu_memcpy":
            total_memcpy_calls += 1
            memcpy_device_us += dur
            if dur > 0:
                device_intervals.append((ts, ts + dur))
                activity_timestamps.append((ts, ts + dur))
            if "htod" in lower or "host to device" in lower:
                h2d_copies += 1
            elif "dtoh" in lower or "device to host" in lower:
                d2h_copies += 1
            elif "ptop" in lower or "p2p" in lower or "peer" in lower:
                p2p_copies += 1
            elif "dtod" in lower or "device to device" in lower:
                d2d_copies += 1
            if "pageable" in lower or "pageable" in str(args).lower():
                pageable_copies += 1

    total_kernel_us = sum(sum(vals) for vals in durations_by_kernel.values())
    total_kernel_calls = sum(len(vals) for vals in durations_by_kernel.values())
    total_eager_calls = sum(len(vals) for vals in eager_by_kernel.values())
    total_eager_us = sum(sum(vals) for vals in eager_by_kernel.values())
    has_device_activity = (total_kernel_calls > 0) or (total_memcpy_calls > 0)

    # Exact wall-time window and window-clamped union device busy time
    if target_windows:
        effective_windows = target_windows
        wall_span_us = _union_duration_us(effective_windows)
    elif activity_timestamps:
        win_start = min(s for s, _ in activity_timestamps)
        win_end = max(e for _, e in activity_timestamps)
        effective_windows = [(win_start, win_end)] if win_end > win_start else []
        wall_span_us = max(0.0, win_end - win_start)
    else:
        effective_windows = []
        wall_span_us = 0.0

    clamped_device_intervals = _clamp_intervals_to_windows(device_intervals, effective_windows)
    device_busy_us = min(wall_span_us, _union_duration_us(clamped_device_intervals)) if wall_span_us > 0 else 0.0

    device_activity_status = "active" if has_device_activity else "no_device_activity"
    device_util_pct: Optional[float]
    host_device_gap_pct: Optional[float]
    if not has_device_activity:
        device_util_pct = None
        host_device_gap_pct = None
        launch_rate_kps = 0.0
    elif wall_span_us > 0:
        device_util_pct = round(min(100.0, max(0.0, 100.0 * device_busy_us / wall_span_us)), 2)
        host_device_gap_pct = round(max(0.0, 100.0 - device_util_pct), 2)
        launch_rate_kps = (total_eager_calls / (wall_span_us / 1e6)) if total_eager_calls > 0 else 0.0
    else:
        device_util_pct = 0.0
        host_device_gap_pct = 0.0
        launch_rate_kps = 0.0

    # Kernel rows sorted by total device time descending
    all_kernel_rows: List[Dict[str, Any]] = []
    for kname, samples in durations_by_kernel.items():
        tot_us = sum(samples)
        mean_us = tot_us / len(samples)
        all_kernel_rows.append(
            {
                "kernel": kname,
                "short_name": _shorten_kernel_name(kname),
                "calls": len(samples),
                "eager_calls": len(eager_by_kernel.get(kname, ())),
                "total_device_ms": round(tot_us / 1000.0, 4),
                "mean_device_us": round(mean_us, 3),
                "min_device_us": round(min(samples), 3),
                "max_device_us": round(max(samples), 3),
                "device_percent": round(100.0 * tot_us / total_kernel_us, 2) if total_kernel_us > 0 else 0.0,
                "is_non_gemm_glue": _is_non_gemm_glue_kernel(kname),
            }
        )
    all_kernel_rows.sort(key=lambda r: r["total_device_ms"], reverse=True)

    # Automated Diagnostics (only run device-level checks when device activity exists!)
    findings: List[Dict[str, Any]] = []

    glue_rows = [row for row in all_kernel_rows if row["is_non_gemm_glue"]]
    glue_total_us = sum(sum(durations_by_kernel[row["kernel"]]) for row in glue_rows)
    glue_pct = (100.0 * glue_total_us / total_kernel_us) if total_kernel_us > 0 else 0.0
    mean_eager_us = (total_eager_us / total_eager_calls) if total_eager_calls > 0 else 0.0

    if has_device_activity:
        gap_val = host_device_gap_pct if host_device_gap_pct is not None else 0.0

        # 1. Eager Launch Cliff
        short_eager_kernels = [
            {
                "kernel": _shorten_kernel_name(kname, 90),
                "calls": len(samples),
                "mean_device_us": round(sum(samples) / len(samples), 3),
            }
            for kname, samples in eager_by_kernel.items()
            if len(samples) >= 20 and (sum(samples) / len(samples)) < 15.0
        ]
        short_eager_kernels.sort(key=lambda x: x["calls"], reverse=True)
        short_eager_total_calls = sum(
            len(samples)
            for samples in eager_by_kernel.values()
            if samples and (sum(samples) / len(samples)) < 15.0
        )
        short_eager_ratio_pct = (
            100.0 * short_eager_total_calls / total_eager_calls if total_eager_calls > 0 else 0.0
        )

        eager_cliff_triggered = (
            total_eager_calls >= 50
            and (
                (mean_eager_us < 15.0 and (gap_val >= 20.0 or graph_replays == 0))
                or (short_eager_total_calls >= 50 and short_eager_ratio_pct >= 50.0 and gap_val >= 20.0)
                or (bool(short_eager_kernels) and sum(k["calls"] for k in short_eager_kernels) >= 80 and gap_val >= 25.0)
            )
        )
        if eager_cliff_triggered:
            findings.append(
                {
                    "id": "eager_launch_cliff",
                    "name": "Eager Launch Cliff",
                    "severity": "warn",
                    "metrics": {
                        "eager_kernel_calls": total_eager_calls,
                        "short_eager_calls_lt_15us": short_eager_total_calls,
                        "short_eager_ratio_pct": round(short_eager_ratio_pct, 2),
                        "mean_eager_device_us": round(mean_eager_us, 3),
                        "graph_replays": graph_replays,
                        "host_device_gap_pct": gap_val,
                        "launch_rate_kernels_per_sec": round(launch_rate_kps, 1),
                    },
                    "evidence": [
                        (
                            f"{short_eager_total_calls}/{total_eager_calls} eager kernel launches have mean device "
                            f"duration < 15 us (overall eager mean {mean_eager_us:.2f} us, graph_replays={graph_replays}, "
                            f"host-to-device idle gap={gap_val:.1f}%)."
                        ),
                        *(
                            f"{item['kernel']} ({item['calls']} calls, mean {item['mean_device_us']:.2f} us)"
                            for item in short_eager_kernels[:5]
                        ),
                    ],
                    "recommendation": (
                        "Capture hot steady-state loops with CUDA/PPU Graphs (`torch.cuda.CUDAGraph`) or fuse adjacent "
                        "elementwise kernels to amortize per-launch host dispatch overhead."
                    ),
                }
            )

        # 2. Slow Non-GEMM Glue Hotspots (> 10% of total device kernel time)
        glue_op_hints: List[str] = []
        if op_rows:
            for op in op_rows:
                op_l = str(op.get("op", "")).lower()
                if any(tok in op_l for tok in ("silu", "rmsnorm", "rms_norm", "layer_norm", "rope", "rotary", "rsqrt")):
                    glue_op_hints.append(f"{op['op']} ({op['count']} calls, {op['total_device_ms']:.3f} ms device)")

        if total_kernel_us > 0 and glue_pct > 10.0:
            findings.append(
                {
                    "id": "non_gemm_glue_hotspots",
                    "name": "Slow Non-GEMM Glue Hotspots",
                    "severity": "warn",
                    "metrics": {
                        "glue_device_ms": round(glue_total_us / 1000.0, 4),
                        "total_device_ms": round(total_kernel_us / 1000.0, 4),
                        "glue_device_pct": round(glue_pct, 2),
                        "glue_kernel_count": len(glue_rows),
                    },
                    "evidence": [
                        (
                            f"Unfused non-GEMM glue kernels (SiLU/RMSNorm/RoPE/elementwise) consume "
                            f"{glue_total_us / 1000.0:.3f} ms ({glue_pct:.1f}% > 10% threshold of device kernel time)."
                        ),
                        *(
                            f"{r['short_name']} ({r['calls']} calls, {r['total_device_ms']:.3f} ms, {r['device_percent']:.1f}%)"
                            for r in glue_rows[:5]
                        ),
                        *glue_op_hints[:3],
                    ],
                    "recommendation": (
                        "Replace unfused SiLU/SwiGLU, RMSNorm, RoPE, and elementwise glue ops with `zw810e-infra` fused "
                        "kernels (`kernels.train_ops`: `fused_rmsnorm`, `fused_swiglu`, `fused_rope`; or "
                        "`kernels.w4a16_marlin` / `kernels.ppu_punica` for inference)."
                    ),
                }
            )

        # 3. Blocking Host Sync / aten::copy_ Stalls (only when device kernels/memcpy exist!)
        total_sync_calls = scalar_sync_calls + runtime_sync_calls + blocking_memcpy_calls
        h2d_d2h_copies = h2d_copies + d2h_copies
        aten_copy_cpu_pct = (100.0 * aten_copy_cpu_us / total_cpu_op_us) if total_cpu_op_us > 0 else 0.0
        sync_stalls_triggered = (
            scalar_sync_calls >= 2
            or runtime_sync_calls >= 3
            or blocking_memcpy_calls >= 2
            or pageable_copies >= 2
            or (aten_copy_calls >= 5 and h2d_d2h_copies >= 2)
            or (aten_copy_calls >= 3 and aten_copy_cpu_pct >= 10.0 and h2d_d2h_copies >= 1)
        )
        if sync_stalls_triggered:
            findings.append(
                {
                    "id": "blocking_host_sync_stalls",
                    "name": "Blocking Host Sync / aten::copy_ Stalls",
                    "severity": "warn",
                    "metrics": {
                        "scalar_sync_calls": scalar_sync_calls,
                        "runtime_sync_calls": runtime_sync_calls,
                        "blocking_memcpy_calls": blocking_memcpy_calls,
                        "aten_copy_calls": aten_copy_calls,
                        "h2d_copies": h2d_copies,
                        "d2h_copies": d2h_copies,
                        "d2d_copies": d2d_copies,
                        "p2p_copies": p2p_copies,
                        "pageable_copies": pageable_copies,
                        "sync_cpu_ms": round((scalar_sync_cpu_us + runtime_sync_cpu_us + blocking_memcpy_cpu_us) / 1000.0, 4),
                        "aten_copy_cpu_ms": round(aten_copy_cpu_us / 1000.0, 4),
                        "memcpy_device_ms": round(memcpy_device_us / 1000.0, 4),
                    },
                    "evidence": [
                        (
                            f"Detected {total_sync_calls} blocking host syncs "
                            f"(scalar .item()={scalar_sync_calls}, runtime sync={runtime_sync_calls}, "
                            f"blocking memcpy={blocking_memcpy_calls}) and {aten_copy_calls} aten::copy_ calls "
                            f"(H2D={h2d_copies}, D2H={d2h_copies}, pageable={pageable_copies}, "
                            f"aten::copy_ CPU time={aten_copy_cpu_us / 1000.0:.3f} ms)."
                        ),
                    ],
                    "recommendation": (
                        "Eliminate per-step `.item()` / `.cpu()` host-device synchronizations and replace unpinned "
                        "H2D/D2H copies with pinned host buffers (`pin_memory=True`, `non_blocking=True`) or "
                        "`kernels.ppu_kvcacheio` async PCIe Gen5 transfer engines."
                    ),
                }
            )

    # Explicit truncation accounting when `--top N` limits emitted rows
    total_unique_kernels = len(all_kernel_rows)
    if top is not None and top > 0 and total_unique_kernels > top:
        emitted_kernels = all_kernel_rows[:top]
        truncated = True
    else:
        emitted_kernels = all_kernel_rows
        truncated = False

    all_ops = list(op_rows or [])
    total_unique_ops = len(all_ops)
    if top is not None and top > 0 and total_unique_ops > top:
        emitted_ops = all_ops[:top]
        ops_truncated = True
    else:
        emitted_ops = all_ops
        ops_truncated = False

    return {
        "schema_version": "1.0",
        "mode": "torch_profiler",
        "available": True,
        "status": "ok",
        "target_returncode": int(target_returncode),
        "device": device_name or "unknown",
        "device_activity": device_activity_status,
        "activities": list(activities),
        "max_steps": max_steps,
        "top_limit": top,
        "truncated": truncated,
        "shown_rows": len(emitted_kernels),
        "total_unique_kernels": total_unique_kernels,
        "total_kernel_calls": total_kernel_calls,
        "ops_truncated": ops_truncated,
        "ops_shown_rows": len(emitted_ops),
        "total_unique_ops": total_unique_ops,
        "summary": {
            "device_activity": device_activity_status,
            "total_device_kernel_ms": round(total_kernel_us / 1000.0, 4),
            "total_memcpy_ms": round(memcpy_device_us / 1000.0, 4),
            "wall_span_ms": round(wall_span_us / 1000.0, 4),
            "device_busy_ms": round(device_busy_us / 1000.0, 4),
            "device_utilization_pct": device_util_pct,
            "host_device_gap_pct": host_device_gap_pct,
            "total_unique_kernels": total_unique_kernels,
            "total_kernel_calls": total_kernel_calls,
            "eager_kernel_calls": total_eager_calls,
            "launch_api_calls": launch_api_calls,
            "launch_api_cpu_ms": round(launch_api_cpu_us / 1000.0, 4),
            "launch_rate_kernels_per_sec": round(launch_rate_kps, 1),
            "mean_eager_device_us": round(mean_eager_us, 3),
            "graph_replays": graph_replays,
            "glue_device_ms": round(glue_total_us / 1000.0, 4),
            "glue_device_pct": round(glue_pct, 2),
            "scalar_sync_calls": scalar_sync_calls,
            "runtime_sync_calls": runtime_sync_calls,
            "aten_copy_calls": aten_copy_calls,
            "h2d_copies": h2d_copies,
            "d2h_copies": d2h_copies,
            "pageable_copies": pageable_copies,
        },
        "kernels": emitted_kernels,
        "ops": emitted_ops,
        "findings": findings,
    }


def _extract_op_rows(captured: Any, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Extract per-operator CPU/device timings from torch.profiler key_averages()."""
    rows: List[Dict[str, Any]] = []
    try:
        avgs = captured.key_averages()
    except Exception:
        return rows
    for evt in avgs:
        name = str(getattr(evt, "key", ""))
        if not name or name == "__ppu_opt_profile_target__":
            continue
        self_dev = float(
            getattr(evt, "self_device_time_total", None)
            if getattr(evt, "self_device_time_total", None) is not None
            else getattr(evt, "self_cuda_time_total", 0.0) or 0.0
        )
        tot_dev = float(
            getattr(evt, "device_time_total", None)
            if getattr(evt, "device_time_total", None) is not None
            else getattr(evt, "cuda_time_total", 0.0) or 0.0
        )
        self_cpu = float(getattr(evt, "self_cpu_time_total", 0.0) or 0.0)
        tot_cpu = float(getattr(evt, "cpu_time_total", 0.0) or 0.0)
        count = int(getattr(evt, "count", 0) or 0)
        rows.append(
            {
                "op": name,
                "count": count,
                "self_cpu_ms": round(self_cpu / 1000.0, 4),
                "total_cpu_ms": round(tot_cpu / 1000.0, 4),
                "self_device_ms": round(self_dev / 1000.0, 4),
                "total_device_ms": round(tot_dev / 1000.0, 4),
            }
        )
    rows.sort(key=lambda r: (r["total_device_ms"], r["self_cpu_ms"]), reverse=True)
    if limit is not None and limit > 0:
        return rows[:limit]
    return rows


# ---------------------------------------------------------------------------
# PyTorch Profiler runner
# ---------------------------------------------------------------------------

def profile_callable(
    fn: Callable[..., Any],
    *args: Any,
    max_steps: Optional[int] = None,
    top: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run a callable inside torch.profiler and return structured PPU kernel/op diagnostics."""
    global _MAX_STEPS_LIMIT, _CURRENT_STEPS

    try:
        import torch  # noqa: PLC0415
    except (ImportError, OSError) as exc:
        return {
            "schema_version": "1.0",
            "mode": "torch_profiler",
            "available": False,
            "status": "unavailable",
            "target_returncode": 0,
            "error": f"PyTorch could not be imported: {exc}",
            "remediation": "Source /usr/local/PPU_SDK/envsetup.sh and ensure PyTorch is installed.",
            "truncated": False,
            "shown_rows": 0,
            "total_unique_kernels": 0,
            "total_kernel_calls": 0,
            "kernels": [],
            "ops": [],
            "findings": [],
        }

    prof_mod = torch.profiler
    act_enum = prof_mod.ProfilerActivity
    supported = prof_mod.supported_activities()
    activities = [act_enum.CPU]

    device_name: Optional[str] = None
    has_cuda = False
    try:
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False

    if has_cuda and act_enum.CUDA in supported:
        activities.append(act_enum.CUDA)
        try:
            device_name = torch.cuda.get_device_name(0)
        except Exception:
            device_name = "cuda:0"
    else:
        device_name = "cpu"

    prev_limit = _MAX_STEPS_LIMIT
    prev_steps = _CURRENT_STEPS
    prev_env = os.environ.get("PPU_OPT_PROFILE_MAX_STEPS")
    _MAX_STEPS_LIMIT = max_steps if (max_steps is not None and max_steps > 0) else None
    _CURRENT_STEPS = 0
    if _MAX_STEPS_LIMIT is not None:
        os.environ["PPU_OPT_PROFILE_MAX_STEPS"] = str(_MAX_STEPS_LIMIT)

    target_returncode = 0
    try:
        with prof_mod.profile(activities=activities, record_shapes=False) as captured:
            with prof_mod.record_function("__ppu_opt_profile_target__"):
                try:
                    fn(*args, **kwargs)
                except _MaxStepsReached:
                    pass
                except SystemExit as exc:
                    if exc.code is None:
                        target_returncode = 0
                    elif isinstance(exc.code, int):
                        target_returncode = exc.code
                    else:
                        print(str(exc.code), file=sys.stderr)
                        target_returncode = 1
            if has_cuda and len(activities) > 1:
                torch.cuda.synchronize()
    finally:
        _MAX_STEPS_LIMIT = prev_limit
        _CURRENT_STEPS = prev_steps
        if prev_env is None:
            os.environ.pop("PPU_OPT_PROFILE_MAX_STEPS", None)
        else:
            os.environ["PPU_OPT_PROFILE_MAX_STEPS"] = prev_env

    op_rows = _extract_op_rows(captured, limit=None)
    with tempfile.TemporaryDirectory(prefix="ppu_opt_prof_") as tmpdir:
        trace_path = Path(tmpdir) / "trace.json"
        captured.export_chrome_trace(str(trace_path))
        payload = json.loads(trace_path.read_text(encoding="utf-8"))
        events = payload.get("traceEvents", [])

    return summarize_trace_events(
        events=events,
        activities=[a.name for a in activities],
        op_rows=op_rows,
        device_name=device_name,
        max_steps=max_steps,
        top=top,
        target_returncode=target_returncode,
    )


def profile_script(
    script: str,
    script_args: Optional[Sequence[str]] = None,
    max_steps: Optional[int] = None,
    top: Optional[int] = None,
) -> Dict[str, Any]:
    """Profile a Python script in-process with its own sys.argv and sys.path, preserving exit code."""
    path = Path(script).resolve(strict=True)
    args_list = list(script_args or [])
    saved_argv = sys.argv
    saved_path = list(sys.path)
    sys.argv = [str(path), *args_list]
    sys.path = [str(path.parent), *saved_path]
    try:
        def _run() -> None:
            runpy.run_path(str(path), run_name="__main__")

        report = profile_callable(_run, max_steps=max_steps, top=top)
        report["script"] = str(path)
        report["script_args"] = args_list
        return report
    finally:
        sys.argv = saved_argv
        sys.path = saved_path


# ---------------------------------------------------------------------------
# Optional Alibaba Asight (`asys`) profiler wrapper
# ---------------------------------------------------------------------------

def find_asys_binary(asys_bin: Optional[str] = None) -> Optional[str]:
    """Locate the Alibaba Asight `asys` binary without crashing when absent."""
    if asys_bin is not None:
        if not asys_bin:
            return None
        p = Path(asys_bin)
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None

    env_override = os.environ.get("PPU_OPT_ASYS_BIN")
    if env_override is not None:
        if not env_override.strip():
            return None
        p = Path(env_override)
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None

    found = shutil.which("asys")
    if found:
        return found

    candidates: List[str] = []
    sdk_env = os.environ.get("PPU_SDK")
    if sdk_env:
        candidates.append(str(Path(sdk_env) / "asight" / "bin" / "asys"))
    candidates.extend(DEFAULT_ASYS_CANDIDATES)
    for cand in candidates:
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def _parse_asys_csv_section(output: str) -> List[Dict[str, str]]:
    """Parse CSV rows emitted by `asys stats -r <report> -f csv`."""
    lines = output.splitlines()
    header_idx = None
    for idx, line in enumerate(lines):
        if line.startswith("Row#,") and "Name" in line:
            header_idx = idx
            break
    if header_idx is None:
        return []

    csv_lines: List[str] = []
    for line in lines[header_idx:]:
        stripped = line.strip()
        if not stripped:
            break
        csv_lines.append(line)

    reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
    rows: List[Dict[str, str]] = []
    for row in reader:
        if not row or not row.get("Name"):
            continue
        rows.append({k: (v or "").strip() for k, v in row.items() if k is not None})
    return rows


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(str(value).replace(",", "").strip()))
    except (TypeError, ValueError):
        return default


def profile_with_asys(
    script: str,
    script_args: Optional[Sequence[str]] = None,
    max_steps: Optional[int] = None,
    top: Optional[int] = None,
    asys_bin: Optional[str] = None,
    timeout: float = 300.0,
    stats_timeout: float = 60.0,
) -> Dict[str, Any]:
    """
    Wrap execution with Alibaba Asight `asys profile` and parse `asys stats`.
    Gracefully reports `status="unavailable"` if `asys` is not installed, and
    returns `status="error"` on `asys profile` or `asys stats` failures/timeouts.
    """
    resolved_asys = find_asys_binary(asys_bin=asys_bin)
    script_path = str(Path(script).resolve())
    args_list = list(script_args or [])

    if not resolved_asys:
        return {
            "schema_version": "1.0",
            "mode": "asys",
            "available": False,
            "status": "unavailable",
            "target_returncode": 0,
            "asys_binary": None,
            "script": script_path,
            "script_args": args_list,
            "max_steps": max_steps,
            "truncated": False,
            "shown_rows": 0,
            "total_unique_kernels": 0,
            "total_kernel_calls": 0,
            "error": "Asight `asys` binary not found in PATH or /usr/local/PPU_SDK/asight/bin/asys",
            "remediation": (
                "Install PPU_SDK Asight and run `source /usr/local/PPU_SDK/envsetup.sh`, "
                "or omit `--asys` to use the built-in PyTorch profiler mode."
            ),
            "kernels": [],
            "api_calls": [],
            "findings": [],
        }

    if not Path(script_path).is_file():
        return {
            "schema_version": "1.0",
            "mode": "asys",
            "available": True,
            "status": "error",
            "returncode": 2,
            "target_returncode": 2,
            "asys_binary": resolved_asys,
            "script": script_path,
            "error": f"Target script not found: {script_path}",
            "truncated": False,
            "shown_rows": 0,
            "total_unique_kernels": 0,
            "total_kernel_calls": 0,
            "kernels": [],
            "api_calls": [],
            "findings": [],
        }

    env = os.environ.copy()
    if max_steps is not None and max_steps > 0:
        env["PPU_OPT_PROFILE_MAX_STEPS"] = str(max_steps)

    def _error_report(msg: str, rc: int = 2, target_rc: int = 0) -> Dict[str, Any]:
        return {
            "schema_version": "1.0",
            "mode": "asys",
            "available": True,
            "status": "error",
            "returncode": rc,
            "target_returncode": target_rc,
            "asys_binary": resolved_asys,
            "script": script_path,
            "script_args": args_list,
            "max_steps": max_steps,
            "truncated": False,
            "shown_rows": 0,
            "total_unique_kernels": 0,
            "total_kernel_calls": 0,
            "error": msg,
            "kernels": [],
            "api_calls": [],
            "findings": [],
        }

    with tempfile.TemporaryDirectory(prefix="ppu_opt_asys_") as tmpdir:
        out_prefix = str(Path(tmpdir) / "capture")
        cmd = [
            resolved_asys,
            "profile",
            "-o",
            out_prefix,
            "-f",
            "true",
            sys.executable,
            script_path,
            *args_list,
        ]
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _error_report(f"asys profile timed out after {timeout}s", rc=124)
        except Exception as exc:
            return _error_report(f"Failed to execute asys profile: {exc}", rc=2)

        rep_file = Path(f"{out_prefix}.asysrep")
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-1000:] or f"asys profile exited with code {proc.returncode}"
            return _error_report(detail, rc=proc.returncode, target_rc=proc.returncode)
        if not rep_file.exists():
            detail = (proc.stderr or proc.stdout).strip()[-1000:] or "asys profile produced no .asysrep output"
            return _error_report(detail, rc=2)

        # Parse kernel summary and runtime API summary via `asys stats` with strict error/timeout handling
        stats_results: Dict[str, subprocess.CompletedProcess[str]] = {}
        for report_name in ("hggc_ppu_kern_sum", "hggc_api_sum"):
            try:
                sp = subprocess.run(
                    [resolved_asys, "stats", "-r", report_name, "-f", "csv", str(rep_file)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=stats_timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return _error_report(
                    f"asys stats -r {report_name} timed out after {stats_timeout}s",
                    rc=124,
                )
            except Exception as exc:
                return _error_report(f"Failed to execute asys stats -r {report_name}: {exc}", rc=2)

            if sp.returncode != 0:
                detail = (sp.stderr or sp.stdout).strip()[-1000:] or f"exit code {sp.returncode}"
                return _error_report(
                    f"asys stats -r {report_name} failed (rc={sp.returncode}): {detail}",
                    rc=sp.returncode,
                )
            stats_results[report_name] = sp

    raw_kernels = _parse_asys_csv_section(stats_results["hggc_ppu_kern_sum"].stdout)
    raw_apis = _parse_asys_csv_section(stats_results["hggc_api_sum"].stdout)

    all_kernel_rows: List[Dict[str, Any]] = []
    total_kernel_ns = 0.0
    total_kernel_calls = 0
    for row in raw_kernels:
        tot_ns = _to_float(row.get("Total Time (ns)"))
        calls = _to_int(row.get("Instances"))
        avg_ns = _to_float(row.get("Avg (ns)"))
        min_ns = _to_float(row.get("Min (ns)"))
        max_ns = _to_float(row.get("Max (ns)"))
        pct = _to_float(row.get("Time (%)"))
        kname = row.get("Name", "")
        total_kernel_ns += tot_ns
        total_kernel_calls += calls
        all_kernel_rows.append(
            {
                "kernel": kname,
                "short_name": _shorten_kernel_name(kname),
                "calls": calls,
                "total_device_ms": round(tot_ns / 1e6, 4),
                "mean_device_us": round(avg_ns / 1e3, 3),
                "min_device_us": round(min_ns / 1e3, 3),
                "max_device_us": round(max_ns / 1e3, 3),
                "device_percent": round(pct, 2),
                "is_non_gemm_glue": _is_non_gemm_glue_kernel(kname),
            }
        )
    all_kernel_rows.sort(key=lambda r: r["total_device_ms"], reverse=True)

    api_rows: List[Dict[str, Any]] = []
    for row in raw_apis:
        tot_ns = _to_float(row.get("Total Time (ns)"))
        calls = _to_int(row.get("Num Calls"))
        avg_ns = _to_float(row.get("Avg (ns)"))
        api_rows.append(
            {
                "api": row.get("Name", ""),
                "calls": calls,
                "total_ms": round(tot_ns / 1e6, 4),
                "mean_us": round(avg_ns / 1e3, 3),
                "percent": round(_to_float(row.get("Time (%)")), 2),
            }
        )

    has_device_activity = total_kernel_calls > 0
    device_activity_status = "active" if has_device_activity else "no_device_activity"

    # Run findings over parsed asys rows only when device kernels were captured
    findings: List[Dict[str, Any]] = []
    mean_us = (total_kernel_ns / 1e3 / total_kernel_calls) if total_kernel_calls > 0 else 0.0
    glue_ms = sum(r["total_device_ms"] for r in all_kernel_rows if r["is_non_gemm_glue"])
    total_ms = total_kernel_ns / 1e6
    glue_pct = (100.0 * glue_ms / total_ms) if total_ms > 0 else 0.0

    if has_device_activity:
        short_calls = sum(r["calls"] for r in all_kernel_rows if r["mean_device_us"] < 15.0)
        if total_kernel_calls >= 50 and mean_us < 15.0:
            findings.append(
                {
                    "id": "eager_launch_cliff",
                    "name": "Eager Launch Cliff",
                    "severity": "warn",
                    "metrics": {
                        "total_kernel_calls": total_kernel_calls,
                        "short_calls_lt_15us": short_calls,
                        "mean_device_us": round(mean_us, 3),
                    },
                    "evidence": [
                        f"Asight captured {short_calls}/{total_kernel_calls} kernels with mean duration < 15 us (overall mean {mean_us:.2f} us)."
                    ],
                    "recommendation": "Capture hot loops with CUDA/PPU Graphs or fuse adjacent small kernels.",
                }
            )
        if total_ms > 0 and glue_pct > 10.0:
            findings.append(
                {
                    "id": "non_gemm_glue_hotspots",
                    "name": "Slow Non-GEMM Glue Hotspots",
                    "severity": "warn",
                    "metrics": {"glue_device_ms": round(glue_ms, 4), "glue_device_pct": round(glue_pct, 2)},
                    "evidence": [f"Unfused non-GEMM glue kernels consume {glue_ms:.3f} ms ({glue_pct:.1f}% > 10%)."],
                    "recommendation": "Use `zw810e-infra` fused kernels (`kernels.train_ops` / `kernels.w4a16_marlin`).",
                }
            )

        sync_apis = [
            r for r in api_rows
            if any(tok in r["api"].lower() for tok in ("synchronize", "memcpy")) and "async" not in r["api"].lower()
        ]
        sync_calls = sum(r["calls"] for r in sync_apis)
        if sync_calls >= 3:
            findings.append(
                {
                    "id": "blocking_host_sync_stalls",
                    "name": "Blocking Host Sync / Copy Stalls",
                    "severity": "warn",
                    "metrics": {
                        "sync_api_calls": sync_calls,
                        "sync_api_ms": round(sum(r["total_ms"] for r in sync_apis), 4),
                    },
                    "evidence": [
                        f"Asight runtime trace captured {sync_calls} synchronous wait/memcpy API calls: "
                        + ", ".join(f"{r['api']}({r['calls']})" for r in sync_apis[:4])
                    ],
                    "recommendation": "Avoid per-step host syncs and use pinned async transfers / `kernels.ppu_kvcacheio`.",
                }
            )

    total_unique_kernels = len(all_kernel_rows)
    if top is not None and top > 0 and total_unique_kernels > top:
        emitted_kernels = all_kernel_rows[:top]
        truncated = True
    else:
        emitted_kernels = all_kernel_rows
        truncated = False

    return {
        "schema_version": "1.0",
        "mode": "asys",
        "available": True,
        "status": "ok",
        "target_returncode": 0,
        "device_activity": device_activity_status,
        "asys_binary": resolved_asys,
        "script": script_path,
        "script_args": args_list,
        "max_steps": max_steps,
        "top_limit": top,
        "truncated": truncated,
        "shown_rows": len(emitted_kernels),
        "total_unique_kernels": total_unique_kernels,
        "total_kernel_calls": total_kernel_calls,
        "summary": {
            "device_activity": device_activity_status,
            "total_device_kernel_ms": round(total_ms, 4),
            "total_unique_kernels": total_unique_kernels,
            "total_kernel_calls": total_kernel_calls,
            "mean_device_us": round(mean_us, 3),
            "glue_device_ms": round(glue_ms, 4),
            "glue_device_pct": round(glue_pct, 2),
        },
        "kernels": emitted_kernels,
        "api_calls": api_rows[:top] if (top is not None and top > 0) else api_rows,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# Human-readable formatter
# ---------------------------------------------------------------------------

def format_profile_text(report: Dict[str, Any], top: int = 20) -> str:
    mode = report.get("mode", "torch_profiler")
    if not report.get("available", True) or report.get("status") != "ok":
        lines = [
            f"ppu-opt profile ({mode}) — {report.get('status', 'error').upper()}",
            f"  Error: {report.get('error', 'unknown error')}",
        ]
        if report.get("remediation"):
            lines.append(f"  Fix:   {report['remediation']}")
        return "\n".join(lines)

    summary = report.get("summary", {})
    lines = [
        f"ppu-opt profile ({mode}) — device: {report.get('device', 'PPU')}",
        "=" * 84,
        (
            f"Device kernel time: {summary.get('total_device_kernel_ms', 0.0):.3f} ms | "
            f"Calls: {summary.get('total_kernel_calls', 0)} | "
            f"Graph replays: {summary.get('graph_replays', 0)}"
        ),
    ]
    if report.get("device_activity") == "no_device_activity":
        lines.append("Device activity: no_device_activity (CPU-only run; device utilization/gap N/A)")
    elif "device_utilization_pct" in summary and summary.get("device_utilization_pct") is not None:
        lines.append(
            f"Wall span: {summary.get('wall_span_ms', 0.0):.3f} ms | "
            f"Device busy: {summary.get('device_busy_ms', 0.0):.3f} ms "
            f"({summary.get('device_utilization_pct', 0.0):.1f}% util, "
            f"{summary.get('host_device_gap_pct', 0.0):.1f}% host-device gap)"
        )
    lines.append("")

    kernels = report.get("kernels", [])
    total_unique = report.get("total_unique_kernels", len(kernels))
    if kernels:
        shown = min(top, len(kernels))
        trunc_note = f" (truncated from {total_unique} unique)" if total_unique > shown else ""
        lines.append(f"Top {shown} Device Kernels{trunc_note}:")
        lines.append(f"{'Calls':>7} {'Dev ms':>10} {'Mean us':>10} {'Dev %':>7}  Kernel")
        for row in kernels[:top]:
            lines.append(
                f"{row['calls']:7d} {row['total_device_ms']:10.3f} {row['mean_device_us']:10.2f} "
                f"{row['device_percent']:7.2f}  {row.get('short_name', row['kernel'])}"
            )
    else:
        lines.append("No device kernels captured (no_device_activity).")

    ops = report.get("ops", [])
    if ops:
        lines.append("")
        lines.append(f"Top {min(top, len(ops))} Operators (CPU + Device):")
        lines.append(f"{'Calls':>7} {'SelfCPU ms':>11} {'TotCPU ms':>10} {'SelfDev ms':>11} {'TotDev ms':>10}  Operator")
        for row in ops[: min(top, 10)]:
            lines.append(
                f"{row['count']:7d} {row['self_cpu_ms']:11.3f} {row['total_cpu_ms']:10.3f} "
                f"{row['self_device_ms']:11.3f} {row['total_device_ms']:10.3f}  {row['op']}"
            )

    findings = report.get("findings", [])
    lines.append("")
    if findings:
        lines.append(f"Automated Diagnostics ({len(findings)} finding(s)):")
        for f in findings:
            lines.append(f"  [{f.get('severity', 'warn').upper()}] {f['name']}")
            for ev in f.get("evidence", []):
                lines.append(f"    - {ev}")
            if f.get("recommendation"):
                lines.append(f"    -> Action: {f['recommendation']}")
    else:
        lines.append("Automated Diagnostics: No major launch-cliff, glue-op, or sync-stall bottlenecks flagged.")

    lines.append("=" * 84)
    return "\n".join(lines)
