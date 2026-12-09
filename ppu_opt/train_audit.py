"""
ppu_opt.train_audit — Clean open-source multinode training diagnostics for
Alibaba T-Head Zhenwu PPU (PPU-ZW810E / ppu_10):

  1. `audit_env` (`ppu-opt train-audit env`):
       - Shared-FS / CPFS cache & TMPDIR safety (including dangling symlinks)
       - Video / multimodal DataLoader concurrency & thread amplification
         (rejecting invalid <= 0 / negative values)
       - PPU VMM / RDMA / IPC hazards (expandable_segments, 8 MiB VMM, free>total)
       - PPU_SDK / envsetup.sh / hgcc default architecture (ppu0015 vs ppu001)
  2. `collect_memory_snapshot` (`ppu-opt train-audit memory`):
       - Portable 3-resource snapshot: Host RAM (/proc/meminfo), cgroup v1/v2
         (explicitly marking root fallback as `fallback_root`), process RSS /
         smaps_rollup, and PPU HBM via cudaMemGetInfo guarded against the
         PPU-ZW810E idle `free > total` (+19.29 MiB) underflow.
  3. `audit_timing` (`ppu-opt train-audit timing`):
       - Summarizes flat per-rank OR pre-aggregated nested `rank_max` JSONL
         training step timings, drops null/invalid steps cleanly, deduplicates
         `(step, rank)` / repeated step rows, excludes partial-rank steps from
         rank-max aggregation, excludes warmup steps, computes exact
         count/mean/p50/p90/p99/max/tail_ratio, and attributes stragglers.
  4. `audit_checkpoint` (`ppu-opt train-audit checkpoint`):
       - Validates strict atomic checkpoint generation completeness (manifest,
         non-temp state, symlink-escape rejection, >= 1 verified regular shard
         file, world_size agreement, rank shard completeness, optional per-rank
         RNG / sampler / exposure metadata) -> STRICT_RESUME_READY /
         WEIGHTS_ONLY_CONTINUATION / INCOMPLETE_REJECTED.

Zero PyTorch imports at module load time.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Shared check dataclass & mount helpers
# ---------------------------------------------------------------------------

@dataclass
class AuditCheck:
    name: str
    status: str  # "ok" | "warn" | "fail" | "info"
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)
    remediation: Optional[str] = None


_NETWORK_FS_TOKENS = (
    "alinas",
    "cpfs",
    "efc",
    "nfs",
    "nfs4",
    "fuse",
    "cifs",
    "smb",
    "lustre",
    "gpfs",
    "ceph",
    "gluster",
    "beegfs",
    "9p",
    "sshfs",
    "ossfs",
)


def _resolve_path_with_symlinks(target_path: str) -> str:
    """
    Resolve symlinks along target_path, including dangling symlinks whose final
    target does not yet exist on disk. `os.path.realpath` follows symlinks
    component-by-component without failing on non-existent targets.
    """
    expanded = os.path.expanduser(target_path)
    if not os.path.isabs(expanded):
        expanded = os.path.join(os.getcwd(), expanded)
    try:
        return os.path.realpath(expanded)
    except OSError:
        return os.path.normpath(expanded)


def _resolve_mount_fstype(
    target_path: str,
    mounts_text: Optional[str] = None,
    mounts_path: Path = Path("/proc/mounts"),
) -> Tuple[Optional[str], str]:
    """
    Resolve filesystem type of target_path via longest prefix match in /proc/mounts.
    Resolves symlinks (including dangling symlinks) before matching mounts.
    Never returns or logs mount device/source strings.
    Returns `(fstype, resolved_path)`.
    """
    resolved = _resolve_path_with_symlinks(target_path)

    if mounts_text is None:
        try:
            mounts_text = mounts_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None, resolved

    best_mount = ""
    best_fs: Optional[str] = None
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount_point = parts[1].replace("\\040", " ")
        fs_type = parts[2]
        norm_mount = mount_point.rstrip("/") or "/"
        if resolved == norm_mount or (
            norm_mount == "/" or resolved.startswith(norm_mount + "/")
        ):
            if len(norm_mount) >= len(best_mount):
                best_mount = norm_mount
                best_fs = fs_type
    return best_fs, resolved


def _is_network_fstype(fstype: Optional[str]) -> bool:
    if not fstype:
        return False
    lower = fstype.lower()
    return any(tok in lower for tok in _NETWORK_FS_TOKENS)


def _run_cmd_quiet(cmd: List[str], timeout: float = 5.0) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    except Exception as exc:
        return 1, "", str(exc)


# ---------------------------------------------------------------------------
# 1. `ppu-opt train-audit env`
# ---------------------------------------------------------------------------

def _check_shared_fs_caches(
    env: Mapping[str, str],
    mounts_text: Optional[str] = None,
) -> AuditCheck:
    home = env.get("HOME", str(Path.home()))
    user = env.get("USER", "user")
    checked_vars = {
        "TMPDIR": env.get("TMPDIR") or "/tmp",
        "TRITON_CACHE_DIR": env.get("TRITON_CACHE_DIR") or str(Path(home) / ".triton"),
        "TORCHINDUCTOR_CACHE_DIR": env.get("TORCHINDUCTOR_CACHE_DIR") or f"/tmp/torchinductor_{user}",
        "TORCH_EXTENSIONS_DIR": env.get("TORCH_EXTENSIONS_DIR") or str(Path(home) / ".cache" / "torch_extensions"),
    }

    path_info: Dict[str, Dict[str, Any]] = {}
    network_hits: List[str] = []
    tmpdir_network = False

    for var, val in checked_vars.items():
        fstype, resolved = _resolve_mount_fstype(val, mounts_text=mounts_text)
        is_net = _is_network_fstype(fstype)
        path_info[var] = {
            "path": val,
            "resolved_path": resolved,
            "explicitly_set": bool(env.get(var)),
            "fstype": fstype or "unknown",
            "is_network_fs": is_net,
        }
        if is_net:
            hit_label = f"{var}={val}" + (f" -> {resolved}" if resolved != val else "") + f" ({fstype})"
            network_hits.append(hit_label)
            if var == "TMPDIR":
                tmpdir_network = True

    details = {"paths": path_info, "network_fs_hits": network_hits}
    if network_hits:
        reason = (
            "TMPDIR on shared/FUSE/CPFS mount breaks Unix domain sockets and multiprocessing"
            if tmpdir_network
            else "Cache directories on shared/FUSE/CPFS mount risk Errno 116 (Stale file handle)"
        )
        return AuditCheck(
            name="shared_fs_cache_safety",
            status="fail",
            summary=f"{reason}: {', '.join(network_hits)}",
            details=details,
            remediation=(
                "Point ephemeral caches and TMPDIR to node-local disk: "
                "export TMPDIR=/tmp TRITON_CACHE_DIR=/tmp/triton_cache "
                "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache TORCH_EXTENSIONS_DIR=/tmp/torch_extensions"
            ),
        )

    return AuditCheck(
        name="shared_fs_cache_safety",
        status="ok",
        summary="TMPDIR, TRITON_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR, and TORCH_EXTENSIONS_DIR reside on local filesystems",
        details=details,
    )


def _parse_int_env_strict(
    env: Mapping[str, str],
    keys: Sequence[str],
) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    """
    Parse an integer environment variable strictly without silently coercing 0 or
    swallowing non-integer strings.
    Returns `(parsed_int_or_None, matched_key, raw_invalid_string_or_None)`.
    """
    for key in keys:
        if key in env and str(env[key]).strip() != "":
            raw = str(env[key]).strip()
            try:
                return int(raw), key, None
            except ValueError:
                return None, key, raw
    return None, None, None


def _check_dataloader_concurrency(
    env: Mapping[str, str],
    world_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    prefetch_factor: Optional[int] = None,
    cpu_count: Optional[int] = None,
) -> AuditCheck:
    cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    invalid_settings: List[str] = []

    if world_size is not None:
        local_ws: Optional[int] = world_size
        ws_key = "world_size"
    else:
        local_ws, ws_key, ws_bad = _parse_int_env_strict(env, ("LOCAL_WORLD_SIZE", "WORLD_SIZE"))
        if ws_bad is not None:
            invalid_settings.append(f"{ws_key}={ws_bad!r} is not a valid integer")
        elif local_ws is None:
            local_ws = 1
            ws_key = "default"
    if local_ws is not None and local_ws <= 0:
        invalid_settings.append(f"{ws_key}={local_ws} must be >= 1")

    if num_workers is not None:
        workers: Optional[int] = num_workers
        nw_key = "num_workers"
    else:
        workers, nw_key, nw_bad = _parse_int_env_strict(env, ("DATALOADER_NUM_WORKERS", "NUM_WORKERS"))
        if nw_bad is not None:
            invalid_settings.append(f"{nw_key}={nw_bad!r} is not a valid integer")
        elif workers is None:
            workers = 0
            nw_key = "default"
    if workers is not None and workers < 0:
        invalid_settings.append(f"{nw_key}={workers} must be >= 0")

    prefetch_explicit = prefetch_factor is not None
    if prefetch_factor is not None:
        prefetch: Optional[int] = prefetch_factor
        pf_key = "prefetch_factor"
    else:
        prefetch, pf_key, pf_bad = _parse_int_env_strict(env, ("PREFETCH_FACTOR", "DATALOADER_PREFETCH_FACTOR"))
        if pf_bad is not None:
            invalid_settings.append(f"{pf_key}={pf_bad!r} is not a valid integer")
        elif prefetch is not None:
            prefetch_explicit = True
        else:
            prefetch = 2 if (workers is not None and workers > 0) else 1
            pf_key = "default"

    if prefetch is not None and ((workers is not None and workers > 0 and prefetch <= 0) or (prefetch_explicit and prefetch <= 0)):
        invalid_settings.append(f"{pf_key}={prefetch} must be >= 1")

    # Strict validation for thread count env vars
    thread_vals: Dict[str, Optional[int]] = {}
    for tvar in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OPENCV_NUM_THREADS", "FFMPEG_THREADS"):
        val, matched_key, bad_raw = _parse_int_env_strict(env, (tvar,))
        if bad_raw is not None:
            invalid_settings.append(f"{matched_key}={bad_raw!r} is not a valid positive integer")
        elif val is not None and val <= 0:
            invalid_settings.append(f"{matched_key}={val} must be >= 1")
        thread_vals[tvar] = val

    omp_threads = thread_vals["OMP_NUM_THREADS"]
    openblas_threads = thread_vals["OPENBLAS_NUM_THREADS"]
    mkl_threads = thread_vals["MKL_NUM_THREADS"]
    codec_threads = thread_vals["OPENCV_NUM_THREADS"] if thread_vals["OPENCV_NUM_THREADS"] is not None else thread_vals["FFMPEG_THREADS"]
    tokenizers_par = env.get("TOKENIZERS_PARALLELISM")

    safe_ws = local_ws if (local_ws is not None and local_ws > 0) else 1
    safe_workers = workers if (workers is not None and workers >= 0) else 0
    safe_prefetch = prefetch if (prefetch is not None and prefetch > 0) else 0

    total_workers = safe_ws * safe_workers
    in_flight_batches = safe_ws * max(1, safe_workers) * safe_prefetch if safe_workers > 0 else safe_ws
    effective_omp = omp_threads if (omp_threads is not None and omp_threads > 0) else cpus
    est_thread_pressure = safe_ws * max(1, safe_workers) * effective_omp

    details = {
        "cpu_count": cpus,
        "local_world_size": local_ws,
        "num_workers": workers,
        "prefetch_factor": prefetch,
        "total_dataloader_workers": total_workers,
        "in_flight_prefetched_batches": in_flight_batches,
        "OMP_NUM_THREADS": omp_threads,
        "OPENBLAS_NUM_THREADS": openblas_threads,
        "MKL_NUM_THREADS": mkl_threads,
        "codec_threads_env": codec_threads,
        "TOKENIZERS_PARALLELISM": tokenizers_par,
        "estimated_thread_pressure": est_thread_pressure,
        "invalid_settings": invalid_settings,
    }

    if invalid_settings:
        return AuditCheck(
            name="dataloader_concurrency",
            status="fail",
            summary=f"Invalid concurrency/thread setting(s): {'; '.join(invalid_settings)}",
            details=details,
            remediation=(
                "Use valid positive integers for world_size, prefetch_factor (when num_workers > 0), "
                "OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, and num_workers >= 0."
            ),
        )

    warnings: List[str] = []
    multirank_or_workers = (safe_ws > 1) or (safe_workers > 0)

    if multirank_or_workers:
        if omp_threads is None:
            warnings.append("OMP_NUM_THREADS is unset (risk of OpenMP thread explosion across ranks/workers)")
        elif est_thread_pressure > cpus * 2:
            warnings.append(
                f"OMP_NUM_THREADS={omp_threads} amplifies to ~{est_thread_pressure} threads across "
                f"{safe_ws} ranks x {max(1, safe_workers)} workers on {cpus} CPUs"
            )
        if openblas_threads is None:
            warnings.append("OPENBLAS_NUM_THREADS is unset (risk of BLAS/video-codec thread oversubscription)")
        elif openblas_threads > 4 and total_workers >= 4:
            warnings.append(f"OPENBLAS_NUM_THREADS={openblas_threads} is high for {total_workers} DataLoader workers")

    if safe_workers > 0:
        if in_flight_batches >= 64:
            warnings.append(
                f"DataLoader concurrency amplification is high: {safe_ws} x {safe_workers} x {safe_prefetch} = "
                f"{in_flight_batches} in-flight prefetched batches/clips (cgroup RAM OOM risk for video/multimodal)"
            )
        if total_workers > cpus:
            warnings.append(
                f"Total DataLoader workers ({total_workers}) exceeds available CPU cores ({cpus})"
            )

    if warnings:
        return AuditCheck(
            name="dataloader_concurrency",
            status="warn",
            summary="; ".join(warnings),
            details=details,
            remediation=(
                "Bound per-process threads (`export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
                "MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`) and size `num_workers * prefetch_factor` "
                "against container cgroup RAM limits for video/multimodal decoding."
            ),
        )

    if omp_threads is None or openblas_threads is None:
        return AuditCheck(
            name="dataloader_concurrency",
            status="info",
            summary=(
                f"Single-rank idle concurrency ok (cpus={cpus}); before launching multi-rank video/multimodal "
                f"DataLoaders, set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
            ),
            details=details,
            remediation="Set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 for multi-rank DataLoader runs.",
        )

    return AuditCheck(
        name="dataloader_concurrency",
        status="ok",
        summary=(
            f"Concurrency bounded (ranks={safe_ws}, workers={safe_workers}, prefetch={safe_prefetch}, "
            f"in_flight={in_flight_batches}, OMP={omp_threads}, OPENBLAS={openblas_threads})"
        ),
        details=details,
    )


def _check_vmm_rdma_ipc_hazards(env: Mapping[str, str]) -> AuditCheck:
    alloc_conf = env.get("PYTORCH_CUDA_ALLOC_CONF") or env.get("PYTORCH_ALLOC_CONF") or ""
    has_expandable = bool(re.search(r"expandable_segments\s*:\s*true", alloc_conf, re.IGNORECASE))

    peermem_loaded = Path("/sys/module/alixpu_peermem").exists()
    alixpu_loaded = Path("/sys/module/alixpu").exists()
    ib_dir = Path("/sys/class/infiniband")
    hcas = sorted(p.name for p in ib_dir.iterdir()) if ib_dir.exists() else []
    has_vsolar = any(h.startswith("vsolar") for h in hcas)

    details = {
        "PYTORCH_CUDA_ALLOC_CONF": env.get("PYTORCH_CUDA_ALLOC_CONF"),
        "PYTORCH_ALLOC_CONF": env.get("PYTORCH_ALLOC_CONF"),
        "expandable_segments_enabled": has_expandable,
        "alixpu_loaded": alixpu_loaded,
        "alixpu_peermem_loaded": peermem_loaded,
        "infiniband_hcas": hcas,
        "vsolar_single_mr_cap_mib": 64 if has_vsolar else None,
        "ppu_vmm_granularity_mib": 8,
        "cuda_mem_get_info_free_gt_total_advisory": (
            "PPU-ZW810E idle cudaMemGetInfo can report free > total (+19.29 MiB); "
            "always clamp free = min(free, total) to prevent unsigned underflow."
        ),
    }

    if has_expandable:
        return AuditCheck(
            name="vmm_rdma_ipc_hazards",
            status="fail",
            summary=(
                "PYTORCH_CUDA_ALLOC_CONF enables expandable_segments:True — breaks alixpu_peermem "
                "GPUDirect RDMA and cudaIpcGetMemHandle on Zhenwu PPU"
            ),
            details=details,
            remediation=(
                "Remove expandable_segments:True (or set expandable_segments:False) in "
                "PYTORCH_CUDA_ALLOC_CONF; align custom VMM slabs to 8 MiB and clamp min(free, total)."
            ),
        )

    advisory_notes = ["8 MiB PPU VMM granularity", "clamp min(free, total) in mem_get_info"]
    if has_vsolar:
        advisory_notes.append("vsolar 64 MiB single-MR cap")

    return AuditCheck(
        name="vmm_rdma_ipc_hazards",
        status="ok",
        summary=(
            f"RDMA/IPC allocator config safe (expandable_segments disabled, "
            f"alixpu_peermem={'loaded' if peermem_loaded else 'absent'}); advisories: {', '.join(advisory_notes)}"
        ),
        details=details,
    )


def _check_ppu_sdk_and_hgcc(env: Mapping[str, str]) -> AuditCheck:
    sdk_root = Path(env.get("PPU_SDK") or "/usr/local/PPU_SDK")
    sdk_exists = sdk_root.exists()
    env_set = bool(env.get("PPU_SDK"))
    ld_path = env.get("LD_LIBRARY_PATH", "")
    has_ld = (str(sdk_root / "lib") in ld_path) or (str(sdk_root / "CUDA_SDK" / "lib64") in ld_path)

    hgcc = shutil.which("hgcc", path=env.get("PATH")) or (
        str(sdk_root / "bin" / "hgcc") if (sdk_root / "bin" / "hgcc").exists() else None
    )
    hgcc_default_arch: Optional[str] = None
    if hgcc:
        _, out, err = _run_cmd_quiet([hgcc, "--help"])
        m = re.search(r"--gpu-architecture=.*?default:\s*([a-zA-Z0-9_]+)", out + "\n" + err)
        if m:
            hgcc_default_arch = m.group(1)

    details = {
        "sdk_root": str(sdk_root),
        "sdk_exists": sdk_exists,
        "envsetup_active": env_set and has_ld,
        "hgcc": hgcc,
        "hgcc_default_arch": hgcc_default_arch,
        "zw810e_target_arch": "ppu001",
        "recommended_hgcc_flag": "--gpu-architecture=ppu001",
        "recommended_nvcc_flag": "-arch=sm_80",
    }

    if not sdk_exists:
        return AuditCheck(
            name="ppu_sdk_and_compiler",
            status="warn",
            summary=f"PPU_SDK directory not found at {sdk_root}",
            details=details,
            remediation="Install Alibaba T-Head PPU_SDK and source /usr/local/PPU_SDK/envsetup.sh.",
        )

    if not (env_set and has_ld):
        return AuditCheck(
            name="ppu_sdk_and_compiler",
            status="warn",
            summary="PPU_SDK envsetup.sh does not appear to be sourced (PPU_SDK / LD_LIBRARY_PATH missing)",
            details=details,
            remediation="Run `source /usr/local/PPU_SDK/envsetup.sh` before training or kernel builds.",
        )

    if hgcc_default_arch and hgcc_default_arch != "ppu001":
        return AuditCheck(
            name="ppu_sdk_and_compiler",
            status="info",
            summary=(
                f"PPU_SDK active; note hgcc defaults to '{hgcc_default_arch}' instead of 'ppu001' — "
                f"explicitly pass --gpu-architecture=ppu001 (or nvcc -arch=sm_80) for PPU-ZW810E"
            ),
            details=details,
            remediation="Pass `--gpu-architecture=ppu001` to hgcc or `-arch=sm_80` to nvcc for ZW810E.",
        )

    return AuditCheck(
        name="ppu_sdk_and_compiler",
        status="ok",
        summary=f"PPU_SDK active at {sdk_root} (hgcc default arch={hgcc_default_arch or 'N/A'})",
        details=details,
    )


def audit_env(
    env: Optional[Mapping[str, str]] = None,
    mounts_text: Optional[str] = None,
    world_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    prefetch_factor: Optional[int] = None,
    cpu_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Run zero-side-effect multinode PPU training environment audit."""
    active_env = os.environ if env is None else env
    checks = [
        _check_shared_fs_caches(active_env, mounts_text=mounts_text),
        _check_dataloader_concurrency(
            active_env,
            world_size=world_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            cpu_count=cpu_count,
        ),
        _check_vmm_rdma_ipc_hazards(active_env),
        _check_ppu_sdk_and_hgcc(active_env),
    ]
    counts = {"ok": 0, "warn": 0, "fail": 0, "info": 0}
    for chk in checks:
        counts[chk.status] = counts.get(chk.status, 0) + 1
    overall = "fail" if counts["fail"] > 0 else ("warn" if counts["warn"] > 0 else "ok")
    return {
        "schema_version": "1.0",
        "audit": "train_env",
        "overall_status": overall,
        "summary_counts": counts,
        "checks": [asdict(c) for c in checks],
    }


def format_env_audit_text(report: Dict[str, Any]) -> str:
    badge = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]", "info": "[INFO]"}
    lines = [
        "ppu-opt train-audit env — Multinode PPU Training Readiness Report",
        "=" * 78,
    ]
    for c in report["checks"]:
        lines.append(f"{badge.get(c['status'], '[????]')} {c['name']:24s}: {c['summary']}")
        if c.get("remediation"):
            lines.append(f"         -> Fix: {c['remediation']}")
    counts = report["summary_counts"]
    lines.append("=" * 78)
    lines.append(
        f"Overall: {report['overall_status'].upper()} "
        f"(ok={counts['ok']}, warn={counts['warn']}, fail={counts['fail']}, info={counts['info']})"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. `ppu-opt train-audit memory`
# ---------------------------------------------------------------------------

def _unavailable_field(path: str, reason: str) -> Dict[str, str]:
    return {"status": "unavailable", "path": path, "reason": reason}


def _read_text_safe(path: Path) -> Tuple[Optional[str], Optional[str]]:
    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _parse_kb_value(raw: str) -> Optional[int]:
    """Parse Linux /proc size values like '123456 kB' into bytes."""
    m = re.match(r"^\s*(\d+)\s*(kB|KB|KiB|mB|MB|MiB|B)?\s*$", raw)
    if not m:
        return None
    val = int(m.group(1))
    unit = (m.group(2) or "B").lower()
    if unit in ("kb", "kib"):
        return val * 1024
    if unit in ("mb", "mib"):
        return val * 1024 * 1024
    return val


def _parse_proc_kv(path: Path, keys: Optional[set[str]] = None) -> Dict[str, Any]:
    text, err = _read_text_safe(path)
    if text is None:
        return _unavailable_field(str(path), err or "unreadable")
    parsed: Dict[str, Any] = {}
    parsed_bytes: Dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if keys is not None and key not in keys:
            continue
        parsed[key] = val
        b = _parse_kb_value(val)
        if b is not None and (val.endswith("kB") or val.endswith("KB") or val.endswith("B")):
            parsed_bytes[key] = b
    return {"status": "ok", "values": parsed, "bytes": parsed_bytes}


def _parse_cgroup_int(raw: Optional[str]) -> Any:
    if raw is None:
        return "unavailable"
    s = raw.strip()
    if not s:
        return "unavailable"
    if s == "max":
        return "unlimited"
    try:
        v = int(s)
        # cgroup v1 encodes unlimited as ~2^63 - page_size
        if v >= (1 << 60):
            return "unlimited"
        return v
    except ValueError:
        return s


def collect_cgroup_memory(
    pid: int,
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    proc_root: Path = Path("/proc"),
) -> Dict[str, Any]:
    """
    Collect cgroup v1/v2 memory counters.
    When the exact process cgroup subpath does not exist in the mount namespace
    and we fall back to the controller root, marks `status="fallback_root"`
    (never `"ok"`!).
    """
    cgroup_file = proc_root / str(pid) / "cgroup"
    text, err = _read_text_safe(cgroup_file)
    if text is None:
        return _unavailable_field(str(cgroup_file), err or "unreadable")

    v2_rel: Optional[str] = None
    v1_rel: Optional[str] = None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, relative = parts
        rel_clean = relative.lstrip("/")
        if hierarchy == "0" and not controllers:
            v2_rel = rel_clean
        elif "memory" in controllers.split(","):
            v1_rel = rel_clean

    def _resolve_dir(base: Path, rel: Optional[str], sentinel: str) -> Tuple[Optional[Path], bool]:
        if rel is None:
            return None, False
        if not rel:
            return (base, False) if (base / sentinel).exists() else (None, False)
        candidate = base / rel
        if candidate.is_dir() and (candidate / sentinel).exists():
            return candidate, False
        if base.is_dir() and (base / sentinel).exists():
            return base, True
        return None, False

    result: Dict[str, Any] = {
        "status": "unavailable",
        "path_resolution": "unavailable",
        "version": "unavailable",
        "current_bytes": "unavailable",
        "limit_bytes": "unavailable",
        "peak_bytes": "unavailable",
        "utilization_pct": "unavailable",
    }

    v2_dir, v2_fallback = _resolve_dir(cgroup_root, v2_rel, "memory.current")
    if v2_dir is not None:
        cur_txt, _ = _read_text_safe(v2_dir / "memory.current")
        max_txt, _ = _read_text_safe(v2_dir / "memory.max")
        peak_txt, _ = _read_text_safe(v2_dir / "memory.peak")
        stat_txt, _ = _read_text_safe(v2_dir / "memory.stat")
        cur_val = _parse_cgroup_int(cur_txt)
        lim_val = _parse_cgroup_int(max_txt)
        peak_val = _parse_cgroup_int(peak_txt)
        stat_map: Any = "unavailable"
        if stat_txt is not None:
            stat_map = {}
            for sline in stat_txt.splitlines():
                sp = sline.split()
                if len(sp) == 2 and sp[0] in ("anon", "file", "shmem", "kernel", "slab", "pagetables"):
                    try:
                        stat_map[sp[0]] = int(sp[1])
                    except ValueError:
                        stat_map[sp[0]] = sp[1]
        util = (
            round(100.0 * cur_val / lim_val, 2)
            if isinstance(cur_val, int) and isinstance(lim_val, int) and lim_val > 0
            else "unavailable"
        )
        result.update(
            {
                "status": "fallback_root" if v2_fallback else "ok",
                "path_resolution": "fallback_root" if v2_fallback else "exact",
                "version": "v2",
                "root": str(v2_dir),
                "current_bytes": cur_val,
                "limit_bytes": lim_val,
                "peak_bytes": peak_val,
                "utilization_pct": util,
                "stat": stat_map,
            }
        )
        if v2_fallback:
            result["note"] = (
                "Requested process cgroup subpath not visible in mount namespace; "
                "read cgroup v2 root directory instead."
            )
        return result

    v1_dir, v1_fallback = _resolve_dir(cgroup_root / "memory", v1_rel, "memory.usage_in_bytes")
    if v1_dir is not None:
        cur_txt, _ = _read_text_safe(v1_dir / "memory.usage_in_bytes")
        lim_txt, _ = _read_text_safe(v1_dir / "memory.limit_in_bytes")
        peak_txt, _ = _read_text_safe(v1_dir / "memory.max_usage_in_bytes")
        stat_txt, _ = _read_text_safe(v1_dir / "memory.stat")
        cur_val = _parse_cgroup_int(cur_txt)
        lim_val = _parse_cgroup_int(lim_txt)
        peak_val = _parse_cgroup_int(peak_txt)
        stat_map = "unavailable"
        if stat_txt is not None:
            stat_map = {}
            for sline in stat_txt.splitlines():
                sp = sline.split()
                if len(sp) == 2 and sp[0] in ("rss", "cache", "shmem", "mapped_file", "total_rss", "total_cache"):
                    try:
                        stat_map[sp[0]] = int(sp[1])
                    except ValueError:
                        stat_map[sp[0]] = sp[1]
        util = (
            round(100.0 * cur_val / lim_val, 2)
            if isinstance(cur_val, int) and isinstance(lim_val, int) and lim_val > 0
            else "unavailable"
        )
        result.update(
            {
                "status": "fallback_root" if v1_fallback else "ok",
                "path_resolution": "fallback_root" if v1_fallback else "exact",
                "version": "v1",
                "root": str(v1_dir),
                "current_bytes": cur_val,
                "limit_bytes": lim_val,
                "peak_bytes": peak_val,
                "utilization_pct": util,
                "stat": stat_map,
            }
        )
        if v1_fallback:
            result["note"] = (
                "Requested process cgroup subpath not visible in mount namespace; "
                "read cgroup v1 memory controller root directory instead."
            )
        return result

    result["reason"] = "no readable cgroup v1 or v2 memory controller found"
    return result


def clamp_ppu_mem_info(free_bytes: int, total_bytes: int) -> Dict[str, Any]:
    """
    Guard PPU HBM accounting against the PPU-ZW810E idle `cudaMemGetInfo` quirk
    where `free > total` (+19.29 MiB), which otherwise causes negative usage or
    uint64 wraparound underflow.
    """
    free_b = int(free_bytes)
    total_b = max(0, int(total_bytes))
    quirk = free_b > total_b
    clamped_free = max(0, min(free_b, total_b))
    used_b = max(0, total_b - clamped_free)
    diff_mib = round((free_b - total_b) / (1024 * 1024), 2)
    util_pct = round(100.0 * used_b / total_b, 2) if total_b > 0 else "unavailable"
    return {
        "raw_free_bytes": free_b,
        "raw_total_bytes": total_b,
        "clamped_free_bytes": clamped_free,
        "used_bytes": used_b,
        "total_bytes": total_b,
        "used_mib": round(used_b / (1024 * 1024), 2),
        "free_mib": round(clamped_free / (1024 * 1024), 2),
        "total_mib": round(total_b / (1024 * 1024), 2),
        "utilization_pct": util_pct,
        "free_gt_total_quirk": quirk,
        "free_minus_total_mib": diff_mib,
    }


def collect_ppu_hbm_snapshot(device: int = 0) -> Dict[str, Any]:
    """Collect PPU HBM memory snapshot safely with `free > total` underflow guard."""
    sdk_path = Path("/usr/local/PPU_SDK")
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if sdk_path.exists() and not (
        os.environ.get("PPU_SDK")
        and (str(sdk_path / "lib") in ld_path or str(sdk_path / "CUDA_SDK" / "lib64") in ld_path)
    ):
        return {
            "status": "unavailable",
            "device_index": device,
            "used_bytes": "unavailable",
            "total_bytes": "unavailable",
            "reason": "PPU_SDK envsetup.sh is not sourced",
        }

    try:
        import torch  # noqa: PLC0415
    except (ImportError, OSError) as exc:
        return {
            "status": "unavailable",
            "device_index": device,
            "used_bytes": "unavailable",
            "total_bytes": "unavailable",
            "reason": f"import torch failed: {exc}",
        }

    try:
        if not torch.cuda.is_available():
            return {
                "status": "unavailable",
                "device_index": device,
                "used_bytes": "unavailable",
                "total_bytes": "unavailable",
                "reason": "torch.cuda.is_available() is False",
            }
        free_b, total_b = torch.cuda.mem_get_info(device)
        mem = clamp_ppu_mem_info(free_b, total_b)
        mem.update(
            {
                "status": "ok",
                "device_index": device,
                "device_name": torch.cuda.get_device_name(device),
                "torch_allocated_bytes": int(torch.cuda.memory_allocated(device)),
                "torch_reserved_bytes": int(torch.cuda.memory_reserved(device)),
                "torch_max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            }
        )
        return mem
    except Exception as exc:
        return {
            "status": "unavailable",
            "device_index": device,
            "used_bytes": "unavailable",
            "total_bytes": "unavailable",
            "reason": f"{type(exc).__name__}: {exc}",
        }


def collect_memory_snapshot(
    pid: Optional[int] = None,
    device: Optional[int] = None,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> Dict[str, Any]:
    """Collect portable 3-resource memory snapshot: Host RAM, cgroup, process RSS, and PPU HBM."""
    target_pid = os.getpid() if pid is None else pid
    if device is None:
        try:
            target_device = int(os.environ.get("LOCAL_RANK", "0"))
        except ValueError:
            target_device = 0
    else:
        target_device = device

    meminfo = _parse_proc_kv(
        proc_root / "meminfo",
        {
            "MemTotal",
            "MemFree",
            "MemAvailable",
            "Buffers",
            "Cached",
            "AnonPages",
            "Shmem",
            "Mapped",
            "Slab",
            "PageTables",
            "SwapTotal",
            "SwapFree",
        },
    )
    host_summary: Dict[str, Any] = {
        "status": meminfo.get("status", "unavailable"),
        "total_bytes": "unavailable",
        "available_bytes": "unavailable",
        "used_bytes": "unavailable",
        "meminfo": meminfo,
    }
    if meminfo.get("status") == "ok":
        bmap = meminfo.get("bytes", {})
        tot = bmap.get("MemTotal")
        avail = bmap.get("MemAvailable")
        if isinstance(tot, int):
            host_summary["total_bytes"] = tot
        if isinstance(avail, int):
            host_summary["available_bytes"] = avail
        if isinstance(tot, int) and isinstance(avail, int):
            host_summary["used_bytes"] = max(0, tot - avail)

    proc_dir = proc_root / str(target_pid)
    proc_status = _parse_proc_kv(
        proc_dir / "status",
        {"Name", "Pid", "VmRSS", "VmSize", "VmHWM", "RssAnon", "RssFile", "RssShmem", "Threads"},
    )
    smaps_rollup = _parse_proc_kv(
        proc_dir / "smaps_rollup",
        {"Rss", "Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Shared_Clean", "Shared_Dirty", "Private_Clean", "Private_Dirty", "Swap", "SwapPss"},
    )

    rss_bytes: Any = "unavailable"
    if proc_status.get("status") == "ok" and "VmRSS" in proc_status.get("bytes", {}):
        rss_bytes = proc_status["bytes"]["VmRSS"]
    pss_bytes: Any = "unavailable"
    if smaps_rollup.get("status") == "ok" and "Pss" in smaps_rollup.get("bytes", {}):
        pss_bytes = smaps_rollup["bytes"]["Pss"]

    return {
        "schema_version": "1.0",
        "audit": "train_memory",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "pid": target_pid,
        "rank": os.environ.get("RANK", "unavailable"),
        "local_rank": os.environ.get("LOCAL_RANK", "unavailable"),
        "host_ram": host_summary,
        "cgroup": collect_cgroup_memory(target_pid, cgroup_root=cgroup_root, proc_root=proc_root),
        "process": {
            "rss_bytes": rss_bytes,
            "pss_bytes": pss_bytes,
            "status": proc_status,
            "smaps_rollup": smaps_rollup,
        },
        "ppu_hbm": collect_ppu_hbm_snapshot(device=target_device),
    }


def _fmt_bytes_mib(val: Any) -> str:
    if isinstance(val, int):
        return f"{val / (1024 * 1024):.1f} MiB"
    return str(val)


def format_memory_snapshot_text(snapshot: Dict[str, Any]) -> str:
    host = snapshot.get("host_ram", {})
    cg = snapshot.get("cgroup", {})
    proc = snapshot.get("process", {})
    ppu = snapshot.get("ppu_hbm", {})
    cg_tag = f" [{cg.get('status')}]" if cg.get("status") not in ("ok", None) else ""
    lines = [
        f"ppu-opt train-audit memory — PID {snapshot.get('pid')} ({snapshot.get('timestamp')})",
        "=" * 78,
        (
            f"Host RAM   : used={_fmt_bytes_mib(host.get('used_bytes'))} / "
            f"total={_fmt_bytes_mib(host.get('total_bytes'))} "
            f"(available={_fmt_bytes_mib(host.get('available_bytes'))})"
        ),
        (
            f"Cgroup ({cg.get('version', 'unavailable')}){cg_tag}: "
            f"current={_fmt_bytes_mib(cg.get('current_bytes'))} / "
            f"limit={_fmt_bytes_mib(cg.get('limit_bytes'))} "
            f"(peak={_fmt_bytes_mib(cg.get('peak_bytes'))}, util={cg.get('utilization_pct', 'unavailable')}%)"
        ),
        (
            f"Process    : RSS={_fmt_bytes_mib(proc.get('rss_bytes'))}, "
            f"PSS={_fmt_bytes_mib(proc.get('pss_bytes'))}"
        ),
    ]
    if ppu.get("status") == "ok":
        quirk_tag = (
            f" [clamped free>total +{ppu.get('free_minus_total_mib')} MiB]"
            if ppu.get("free_gt_total_quirk")
            else ""
        )
        lines.append(
            f"PPU HBM    : {ppu.get('device_name')} (dev {ppu.get('device_index')}): "
            f"used={_fmt_bytes_mib(ppu.get('used_bytes'))} / total={_fmt_bytes_mib(ppu.get('total_bytes'))} "
            f"(torch alloc={_fmt_bytes_mib(ppu.get('torch_allocated_bytes'))}){quirk_tag}"
        )
    else:
        lines.append(f"PPU HBM    : unavailable ({ppu.get('reason', 'unknown')})")
    lines.append("=" * 78)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. `ppu-opt train-audit timing`
# ---------------------------------------------------------------------------

_RANK_MAX_KEYS = {"rank_max", "rank_max_timing", "rank_max_timings"}
_STEP_KEYS = ("step", "global_step", "iter", "iteration")
_RANK_KEYS = ("rank", "global_rank", "rank_id")
_HOST_KEYS = ("host", "hostname", "node", "node_name")
_NON_METRIC_KEYS = {
    "step",
    "global_step",
    "iter",
    "iteration",
    "rank",
    "global_rank",
    "local_rank",
    "node_rank",
    "group_rank",
    "rank_id",
    "world_size",
    "epoch",
    "pid",
    "seed",
    "ts",
    "timestamp",
    "wall_time",
    "straggler_rank",
    "max_rank",
    "worst_rank",
}
_PRIMARY_STEP_METRIC_PREF = ("step_ms", "step_time_ms", "total_ms", "iter_ms", "iteration_ms", "step_s")


def _dotted_get(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _discover_rank_max(value: Any, prefix: str = "") -> Iterator[Tuple[str, Mapping[str, Any]]]:
    if not isinstance(value, Mapping):
        return
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if str(key).lower() in _RANK_MAX_KEYS and isinstance(item, Mapping):
            yield path, item
            continue
        if isinstance(item, Mapping):
            yield from _discover_rank_max(item, path)


def _flatten_numeric(value: Mapping[str, Any], prefix: str = "") -> Iterator[Tuple[str, float]]:
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            yield from _flatten_numeric(item, path)
        elif isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(float(item)):
            yield path, float(item)


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    if not sorted_values:
        raise ValueError("cannot summarize an empty metric")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * quantile
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def _summarize_values(values: Sequence[float]) -> Dict[str, Any]:
    ordered = sorted(float(v) for v in values)
    p50 = _percentile(ordered, 0.50)
    p90 = _percentile(ordered, 0.90)
    p99 = _percentile(ordered, 0.99)
    tail_ratio = round(p99 / p50, 4) if p50 > 0 else None
    return {
        "count": len(ordered),
        "mean": round(statistics.fmean(ordered), 4),
        "min": round(ordered[0], 4),
        "p50": round(p50, 4),
        "p90": round(p90, 4),
        "p99": round(p99, 4),
        "max": round(ordered[-1], 4),
        "tail_ratio": tail_ratio,
    }


def _extract_first(record: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in record and record[k] is not None:
            return record[k]
    return None


def _parse_valid_step(record: Mapping[str, Any]) -> Tuple[bool, Optional[int]]:
    """
    Validate step ID when step keys exist on a record.
    Returns `(has_step_key, valid_int_or_None)`.
    """
    found_key = False
    for k in _STEP_KEYS:
        if k in record:
            found_key = True
            val = record[k]
            if isinstance(val, int) and not isinstance(val, bool):
                return True, val
            return True, None
    return found_key, None


def load_timing_jsonl(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        for lineno, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object")
            records.append(rec)
    return records


def audit_timing_records(
    records: Sequence[Dict[str, Any]],
    roots: Optional[Sequence[str]] = None,
    warmup: int = 0,
    fields: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """
    Summarize training timing JSONL records.
    Automatically detects:
      - Pre-aggregated nested `rank_max` format (or explicit `--root` dotted paths)
      - Flat per-rank format (`{step, rank, [host], data_ms, forward_ms, ...}`),
        computing true per-step cross-rank max and ranking worst straggler ranks/hosts.
    """
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if not records:
        raise ValueError("no timing records found")

    root_list = list(roots or [])
    field_filter = set(fields or ())

    use_nested = bool(root_list)
    if not use_nested:
        for rec in records:
            if any(True for _ in _discover_rank_max(rec)):
                use_nested = True
                break

    if use_nested:
        return _audit_nested_rank_max(records, root_list, warmup, field_filter)
    return _audit_flat_per_rank(records, warmup, field_filter)


def _audit_nested_rank_max(
    records: Sequence[Dict[str, Any]],
    roots: Sequence[str],
    warmup: int,
    fields: set[str],
) -> Dict[str, Any]:
    any_step_key = any(any(k in r for k in _STEP_KEYS) for r in records)
    invalid_step_records = 0
    duplicate_step_records = 0

    if any_step_key:
        dedup_by_step: Dict[int, Dict[str, Any]] = {}
        for rec in records:
            has_k, step_int = _parse_valid_step(rec)
            if not has_k or step_int is None:
                invalid_step_records += 1
                continue
            if step_int in dedup_by_step:
                duplicate_step_records += 1
            dedup_by_step[step_int] = rec
        ordered_recs = [dedup_by_step[s] for s in sorted(dedup_by_step.keys())]
    else:
        ordered_recs = list(records)

    if warmup >= len(ordered_recs):
        raise ValueError(f"all {len(ordered_recs)} valid steps excluded by warmup={warmup}")
    kept = ordered_recs[warmup:]

    # First collect all matched (root, mapping) pairs per record so we know whether
    # multiple distinct roots exist (preventing identically named leaf fields from pooling!).
    per_rec_mappings: List[Tuple[Dict[str, Any], List[Tuple[str, Mapping[str, Any]]]]] = []
    roots_seen: set[str] = set()
    for rec in kept:
        mappings: List[Tuple[str, Mapping[str, Any]]] = []
        if roots:
            for root in roots:
                sel = _dotted_get(rec, root)
                if isinstance(sel, Mapping):
                    mappings.append((root, sel))
                    roots_seen.add(root)
        else:
            for root, sel in _discover_rank_max(rec):
                mappings.append((root, sel))
                roots_seen.add(root)
        per_rec_mappings.append((rec, mappings))

    prefix_with_root = len(roots_seen) > 1 or len(roots) > 1
    values: Dict[str, List[float]] = defaultdict(list)
    matched = 0
    straggler_counts: Dict[str, int] = defaultdict(int)

    for rec, mappings in per_rec_mappings:
        if mappings:
            matched += 1
        for root, mapping in mappings:
            for name, val in _flatten_numeric(mapping):
                metric_key = f"{root}.{name}" if prefix_with_root else name
                if fields and (metric_key not in fields and name not in fields):
                    continue
                values[metric_key].append(val)

        s_rank = _extract_first(rec, ("straggler_rank", "max_rank", "worst_rank"))
        if s_rank is not None:
            straggler_counts[str(s_rank)] += 1

    if not values:
        requested = ", ".join(roots) if roots else "an auto-discovered rank_max mapping"
        raise ValueError(f"no numeric timing fields found under {requested}")

    top_stragglers: Any = "unavailable"
    primary_straggler: Any = "unavailable"
    if straggler_counts:
        ranked = sorted(straggler_counts.items(), key=lambda kv: kv[1], reverse=True)
        top_stragglers = [
            {
                "rank": int(rk) if rk.isdigit() else rk,
                "host": "unavailable",
                "slowest_steps": cnt,
                "slowest_step_pct": round(100.0 * cnt / len(kept), 2),
            }
            for rk, cnt in ranked[:5]
        ]
        primary_straggler = top_stragglers[0]

    return {
        "schema_version": "1.0",
        "audit": "train_timing",
        "format": "nested_rank_max",
        "total_records": len(records),
        "invalid_step_records": invalid_step_records,
        "duplicate_step_records": duplicate_step_records,
        "warmup_excluded": warmup,
        "evaluated_steps": len(kept),
        "matched_records": matched,
        "roots": sorted(roots_seen),
        "metrics": {name: _summarize_values(vals) for name, vals in sorted(values.items())},
        "primary_metric": _pick_primary_metric(values),
        "primary_straggler": primary_straggler,
        "top_stragglers": top_stragglers,
    }


def _pick_primary_metric(metric_series: Mapping[str, Sequence[float]]) -> Optional[str]:
    for candidate in _PRIMARY_STEP_METRIC_PREF:
        if candidate in metric_series:
            return candidate
        for k in metric_series:
            if k.endswith("." + candidate):
                return k
    if not metric_series:
        return None
    return max(metric_series.keys(), key=lambda k: statistics.fmean(metric_series[k]))


def _audit_flat_per_rank(
    records: Sequence[Dict[str, Any]],
    warmup: int,
    fields: set[str],
) -> Dict[str, Any]:
    any_step_key = any(any(k in r for k in _STEP_KEYS) for r in records)
    any_rank_key = any(any(k in r for k in _RANK_KEYS) for r in records)
    any_world_size_key = any("world_size" in r for r in records)

    invalid_step_records = 0
    invalid_rank_records = 0
    invalid_world_size_records = 0
    conflicting_world_size_records = 0
    out_of_range_rank_records = 0
    out_of_range_ranks_seen: set[int] = set()
    duplicate_step_rank_records = 0

    declared_world_sizes: set[int] = set()
    is_ranked_log = any_rank_key or any_world_size_key

    # Pass 1: Validate row-level structural integrity BEFORE inferring expected_world_size
    # so structurally invalid rows (null step, missing rank, invalid row_ws, rank >= row_ws)
    # cannot poison expected_world_size for valid rows.
    structurally_valid: List[Tuple[int, Optional[int], Optional[int], Dict[str, Any]]] = []
    for idx, rec in enumerate(records):
        if any_step_key:
            has_k, step_int = _parse_valid_step(rec)
            if not has_k or step_int is None:
                invalid_step_records += 1
                continue
            step_id = step_int
        else:
            step_id = idx

        row_ws: Optional[int] = None
        if "world_size" in rec:
            raw_ws = rec["world_size"]
            if not isinstance(raw_ws, int) or isinstance(raw_ws, bool) or raw_ws <= 0:
                invalid_world_size_records += 1
                continue
            row_ws = raw_ws

        rk_val: Optional[int] = None
        if is_ranked_log:
            has_rank_key = any(k in rec for k in _RANK_KEYS)
            rk = _extract_first(rec, _RANK_KEYS)
            if not has_rank_key or not isinstance(rk, int) or isinstance(rk, bool):
                invalid_rank_records += 1
                continue
            if rk < 0 or (row_ws is not None and rk >= row_ws):
                out_of_range_rank_records += 1
                out_of_range_ranks_seen.add(rk)
                continue
            rk_val = rk

        structurally_valid.append((step_id, rk_val, row_ws, rec))

    if not structurally_valid:
        raise ValueError("no valid timing records with valid step/rank/world_size IDs found")

    # Pass 2: Infer expected_world_size ONLY from structurally valid rows, then enforce cross-row consistency
    for _, _, row_ws, _ in structurally_valid:
        if row_ws is not None:
            declared_world_sizes.add(row_ws)

    declared_ws_limit: Optional[int] = max(declared_world_sizes) if declared_world_sizes else None
    world_size_conflict = len(declared_world_sizes) > 1

    by_step_raw: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    all_ranks_seen: set[int] = set()

    for step_id, rk_val, row_ws, rec in structurally_valid:
        if declared_ws_limit is not None and row_ws is not None and row_ws != declared_ws_limit:
            conflicting_world_size_records += 1
            continue
        if declared_ws_limit is not None and rk_val is not None and rk_val >= declared_ws_limit:
            out_of_range_rank_records += 1
            out_of_range_ranks_seen.add(rk_val)
            continue
        if rk_val is not None:
            all_ranks_seen.add(rk_val)
        by_step_raw[step_id].append(rec)

    if not by_step_raw:
        raise ValueError("no valid timing records remaining after world_size consistency checks")

    # Deduplicate (step, rank) rows cleanly (keep latest row per (step, rank))
    by_step: Dict[int, List[Dict[str, Any]]] = {}
    for step_id, step_recs in by_step_raw.items():
        if is_ranked_log:
            rank_dedup: Dict[int, Dict[str, Any]] = {}
            for rec in step_recs:
                rk = _extract_first(rec, _RANK_KEYS)
                if rk in rank_dedup:
                    duplicate_step_rank_records += 1
                rank_dedup[rk] = rec
            by_step[step_id] = list(rank_dedup.values())
        else:
            by_step[step_id] = list(step_recs)

    sorted_steps = sorted(by_step.keys())
    if warmup >= len(sorted_steps):
        raise ValueError(f"all {len(sorted_steps)} valid steps excluded by warmup={warmup}")
    post_warmup_steps = sorted_steps[warmup:]

    # Determine expected rank set explicitly (including expected_ranks_per_step == 1!)
    expected_rank_set: Optional[set[int]]
    if declared_ws_limit is not None:
        expected_ranks_per_step = declared_ws_limit
        expected_rank_set = set(range(declared_ws_limit))
    elif is_ranked_log and all_ranks_seen:
        expected_ranks_per_step = len(all_ranks_seen)
        expected_rank_set = set(all_ranks_seen)
    else:
        expected_ranks_per_step = 0
        expected_rank_set = None

    complete_steps: List[int] = []
    incomplete_steps: List[int] = []
    for step_id in post_warmup_steps:
        if expected_rank_set is not None and len(expected_rank_set) >= 1:
            step_ranks = {
                _extract_first(r, _RANK_KEYS)
                for r in by_step[step_id]
                if _extract_first(r, _RANK_KEYS) is not None
            }
            if not expected_rank_set.issubset(step_ranks):
                incomplete_steps.append(step_id)
                continue
        complete_steps.append(step_id)

    if not complete_steps:
        raise ValueError(
            f"no complete-rank steps available after warmup={warmup} "
            f"(expected {expected_ranks_per_step} ranks/step; {len(incomplete_steps)} incomplete steps excluded)"
        )

    metric_step_max: Dict[str, List[float]] = defaultdict(list)
    metric_step_spread: Dict[str, List[float]] = defaultdict(list)
    incomplete_metric_steps: Dict[str, List[int]] = defaultdict(list)
    per_metric_rank_wins: Dict[str, Dict[Any, int]] = defaultdict(lambda: defaultdict(int))
    per_metric_rank_excess: Dict[str, Dict[Any, List[float]]] = defaultdict(lambda: defaultdict(list))
    per_metric_rank_vals: Dict[str, Dict[Any, List[float]]] = defaultdict(lambda: defaultdict(list))
    rank_hosts: Dict[Any, str] = {}
    ranks_evaluated: set[Any] = set()

    for step in complete_steps:
        step_recs = by_step[step]
        step_metric_entries: Dict[str, List[Tuple[float, Any, Optional[str]]]] = defaultdict(list)
        step_metric_keys_seen: set[str] = set()
        step_metric_had_invalid: set[str] = set()
        for rec in step_recs:
            rk = _extract_first(rec, _RANK_KEYS)
            host = _extract_first(rec, _HOST_KEYS)
            if rk is not None:
                ranks_evaluated.add(rk)
                if host is not None:
                    rank_hosts[rk] = str(host)

            for k, v in rec.items():
                if not fields and k.lower() in _NON_METRIC_KEYS:
                    continue
                if fields and k not in fields:
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    step_metric_keys_seen.add(k)
                    step_metric_entries[k].append((float(v), rk, str(host) if host is not None else None))
                elif v is None or isinstance(v, float):
                    # Track null / NaN / Inf metric fields so partial-rank or unranked null steps are detected
                    step_metric_keys_seen.add(k)
                    step_metric_had_invalid.add(k)

        for metric_name in sorted(step_metric_keys_seen):
            entries = step_metric_entries.get(metric_name, [])
            if not entries:
                incomplete_metric_steps[metric_name].append(step)
                continue

            if expected_rank_set is not None and len(expected_rank_set) >= 1:
                valid_ranks = {rk for _, rk, _ in entries if rk is not None}
                if not expected_rank_set.issubset(valid_ranks):
                    incomplete_metric_steps[metric_name].append(step)
                    continue
            elif metric_name in step_metric_had_invalid:
                # Unranked single-stream log: duplicate step rows where any row has null/non-finite marks step incomplete
                incomplete_metric_steps[metric_name].append(step)
                continue

            vals = [e[0] for e in entries]
            max_v = max(vals)
            min_v = min(vals)
            med_v = statistics.median(vals)
            metric_step_max[metric_name].append(max_v)
            metric_step_spread[metric_name].append(max_v - min_v)

            for v, rk, _ in entries:
                if rk is None:
                    continue
                per_metric_rank_vals[metric_name][rk].append(v)
                per_metric_rank_excess[metric_name][rk].append(max(0.0, v - med_v))

            if max_v > min_v:
                winning_ranks = {rk for v, rk, _ in entries if rk is not None and v == max_v}
                for rk in winning_ranks:
                    per_metric_rank_wins[metric_name][rk] += 1

    if not metric_step_max:
        raise ValueError(
            "no complete-rank numeric timing fields found in flat per-rank records "
            f"(expected {expected_ranks_per_step} valid ranks/step)"
        )

    metrics_out: Dict[str, Dict[str, Any]] = {}
    for name in sorted(metric_step_max.keys()):
        stat = _summarize_values(metric_step_max[name])
        stat["mean_rank_spread"] = round(statistics.fmean(metric_step_spread[name]), 4)
        stat["incomplete_step_count"] = len(incomplete_metric_steps.get(name, []))
        wins = per_metric_rank_wins[name]
        if wins:
            worst_rk = max(
                wins.keys(),
                key=lambda r: (
                    wins[r],
                    statistics.fmean(per_metric_rank_excess[name][r]),
                    max(per_metric_rank_vals[name][r]),
                ),
            )
            stat["worst_straggler_rank"] = worst_rk
            stat["worst_straggler_host"] = rank_hosts.get(worst_rk, "unavailable")
            stat["worst_straggler_steps"] = wins[worst_rk]
        metrics_out[name] = stat

    primary_metric = _pick_primary_metric(metric_step_max)
    primary_incomplete = incomplete_metric_steps.get(primary_metric, []) if primary_metric else []
    all_incomplete_steps = sorted(set(incomplete_steps) | set(primary_incomplete))
    evaluated_steps_count = (
        len(metric_step_max[primary_metric]) if primary_metric else len(complete_steps)
    )

    top_stragglers: Any = "unavailable"
    primary_straggler: Any = "unavailable"
    if primary_metric and len(ranks_evaluated) > 1:
        wins = per_metric_rank_wins[primary_metric]
        evaluated = len(metric_step_max[primary_metric])
        rows = []
        for rk in sorted(ranks_evaluated, key=lambda x: str(x)):
            r_vals = per_metric_rank_vals[primary_metric].get(rk, [])
            r_exc = per_metric_rank_excess[primary_metric].get(rk, [])
            w = wins.get(rk, 0)
            if not r_vals:
                continue
            rows.append(
                {
                    "rank": rk,
                    "host": rank_hosts.get(rk, "unavailable"),
                    "slowest_steps": w,
                    "slowest_step_pct": round(min(100.0, 100.0 * w / evaluated), 2) if evaluated > 0 else 0.0,
                    "mean_excess_over_median": round(statistics.fmean(r_exc), 4) if r_exc else 0.0,
                    "mean_val": round(statistics.fmean(r_vals), 4),
                    "max_val": round(max(r_vals), 4),
                }
            )
        rows.sort(
            key=lambda r: (r["slowest_steps"], r["mean_excess_over_median"], r["max_val"]),
            reverse=True,
        )
        top_stragglers = rows[:5]
        if rows and rows[0]["slowest_steps"] > 0:
            primary_straggler = rows[0]
    elif len(ranks_evaluated) == 1:
        top_stragglers = "single_rank"
        primary_straggler = "single_rank"

    return {
        "schema_version": "1.0",
        "audit": "train_timing",
        "format": "flat_per_rank",
        "total_records": len(records),
        "invalid_step_records": invalid_step_records,
        "invalid_rank_records": invalid_rank_records,
        "invalid_world_size_records": invalid_world_size_records,
        "world_size_conflict": world_size_conflict,
        "declared_world_sizes": sorted(declared_world_sizes),
        "conflicting_world_size_records": conflicting_world_size_records,
        "out_of_range_rank_records": out_of_range_rank_records,
        "out_of_range_ranks": sorted(out_of_range_ranks_seen),
        "duplicate_step_rank_records": duplicate_step_rank_records,
        "total_steps": len(sorted_steps),
        "warmup_excluded": warmup,
        "expected_ranks_per_step": expected_ranks_per_step,
        "incomplete_step_count": len(all_incomplete_steps),
        "incomplete_steps": all_incomplete_steps[:20],
        "incomplete_metric_steps": {
            m: len(st) for m, st in sorted(incomplete_metric_steps.items()) if st
        },
        "evaluated_steps": evaluated_steps_count,
        "unique_ranks": len(ranks_evaluated),
        "primary_metric": primary_metric,
        "metrics": metrics_out,
        "primary_straggler": primary_straggler,
        "top_stragglers": top_stragglers,
    }


def audit_timing(
    paths: Sequence[Path | str],
    roots: Optional[Sequence[str]] = None,
    warmup: int = 0,
    fields: Optional[set[str]] = None,
) -> Dict[str, Any]:
    resolved_paths = [Path(p) for p in paths]
    records = load_timing_jsonl(resolved_paths)
    report = audit_timing_records(records, roots=roots, warmup=warmup, fields=fields)
    report["inputs"] = [str(p) for p in resolved_paths]
    return report


def format_timing_audit_text(report: Dict[str, Any]) -> str:
    lines = [
        f"ppu-opt train-audit timing — {report.get('format')} "
        f"(steps={report.get('evaluated_steps')}, warmup_excluded={report.get('warmup_excluded')})",
        "=" * 84,
        f"{'Metric':22s} {'N':>5} {'Mean':>9} {'p50':>9} {'p90':>9} {'p99':>9} {'Max':>9} {'p99/p50':>8}",
    ]
    for name, s in report.get("metrics", {}).items():
        tr = f"{s['tail_ratio']:.2f}x" if s.get("tail_ratio") is not None else "N/A"
        lines.append(
            f"{name:22s} {s['count']:5d} {s['mean']:9.2f} {s['p50']:9.2f} "
            f"{s['p90']:9.2f} {s['p99']:9.2f} {s['max']:9.2f} {tr:>8}"
        )
    notes = []
    if report.get("invalid_step_records"):
        notes.append(f"invalid_step_records={report['invalid_step_records']}")
    if report.get("invalid_rank_records"):
        notes.append(f"invalid_rank_records={report['invalid_rank_records']}")
    if report.get("out_of_range_rank_records"):
        notes.append(f"out_of_range_rank_records={report['out_of_range_rank_records']}")
    if report.get("world_size_conflict"):
        notes.append(f"world_size_conflict={report.get('declared_world_sizes')}")
    if report.get("conflicting_world_size_records"):
        notes.append(f"conflicting_world_size_records={report['conflicting_world_size_records']}")
    if report.get("duplicate_step_rank_records"):
        notes.append(f"duplicate_step_rank_records={report['duplicate_step_rank_records']}")
    if report.get("duplicate_step_records"):
        notes.append(f"duplicate_step_records={report['duplicate_step_records']}")
    if report.get("incomplete_step_count"):
        notes.append(f"incomplete_steps_excluded={report['incomplete_step_count']}")
    if notes:
        lines.append("")
        lines.append("Data Quality Notes: " + ", ".join(notes))

    primary = report.get("primary_straggler")
    lines.append("")
    if isinstance(primary, dict):
        lines.append(
            f"Primary Straggler ({report.get('primary_metric')}): "
            f"rank={primary['rank']} (host={primary.get('host', 'unavailable')}), "
            f"slowest on {primary['slowest_steps']}/{report.get('evaluated_steps')} steps "
            f"({primary['slowest_step_pct']}%)"
        )
    else:
        lines.append(f"Primary Straggler: {primary}")
    lines.append("=" * 84)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. `ppu-opt train-audit checkpoint`
# ---------------------------------------------------------------------------

VERDICT_STRICT_RESUME = "STRICT_RESUME_READY"
VERDICT_WEIGHTS_ONLY = "WEIGHTS_ONLY_CONTINUATION"
VERDICT_INCOMPLETE = "INCOMPLETE_REJECTED"

_MANIFEST_FILENAMES = (
    "manifest.json",
    "checkpoint_manifest.json",
    "metadata.json",
    "ckpt_meta.json",
    "meta.json",
)
_TEMP_NAME_TOKENS = (".tmp", ".partial", ".part", ".inprogress", ".incomplete", ".writing")
_WEIGHT_EXTENSIONS = (".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".distcp")
_RANK_RE = re.compile(r"(?:^|[_/-])(?:rank|dp_rank|mp_rank|pp_rank|tp_rank|shard)[_-]?(\d+)(?:[._/-]|$)", re.IGNORECASE)


def _is_temp_artifact(name: str) -> bool:
    lower = name.lower()
    if any(lower.endswith(tok) or tok in lower for tok in _TEMP_NAME_TOKENS):
        return True
    if lower.startswith("tmp_") or lower.endswith("_tmp"):
        return True
    return False


def _is_within_dir(real_root: str, candidate: Path) -> Tuple[bool, str]:
    """Return `(is_contained, real_target_path)` after resolving symlinks."""
    real_target = os.path.realpath(str(candidate))
    try:
        contained = os.path.commonpath([real_root, real_target]) == real_root
    except ValueError:
        contained = False
    return contained, real_target


def _parse_manifest_world_size(manifest_data: Mapping[str, Any]) -> Tuple[Optional[int], List[str]]:
    """
    Strictly parse world_size from a checkpoint manifest.
    Accepts positive int or positive integer string (e.g. "2").
    Fails closed (returns error message) on invalid/unparseable/conflicting values.
    """
    found: List[Tuple[str, int]] = []
    errors: List[str] = []
    for ws_key in ("world_size", "num_ranks", "expected_world_size", "num_shards"):
        if ws_key not in manifest_data:
            continue
        raw_ws = manifest_data[ws_key]
        if raw_ws is None:
            errors.append(f"manifest {ws_key} is explicitly null (must be a positive integer)")
            continue
        if isinstance(raw_ws, bool):
            errors.append(f"manifest {ws_key} must be a positive integer, got bool {raw_ws!r}")
            continue
        if isinstance(raw_ws, int):
            if raw_ws > 0:
                found.append((ws_key, raw_ws))
            else:
                errors.append(f"manifest {ws_key}={raw_ws} must be >= 1")
            continue
        if isinstance(raw_ws, str):
            stripped = raw_ws.strip()
            if re.fullmatch(r"[+-]?\d+", stripped):
                parsed = int(stripped)
                if parsed > 0:
                    found.append((ws_key, parsed))
                else:
                    errors.append(f"manifest {ws_key}={raw_ws!r} must be >= 1")
            else:
                errors.append(f"manifest {ws_key}={raw_ws!r} is not a valid positive integer")
            continue
        errors.append(f"manifest {ws_key}={raw_ws!r} has invalid type {type(raw_ws).__name__}")

    if len({val for _, val in found}) > 1:
        errors.append(f"conflicting world_size keys in manifest: {found}")
    ws_val = found[0][1] if found else None
    return ws_val, errors


def _file_identity(path: Path) -> Tuple[str, Optional[Tuple[int, int]]]:
    real_p = os.path.realpath(str(path))
    try:
        st = os.stat(real_p)
        return real_p, (st.st_dev, st.st_ino)
    except OSError:
        return real_p, None


def audit_checkpoint(
    ckpt_dir: Path | str,
    expected_world_size: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Validate strict atomic checkpoint generation completeness and emit verdict:
      - STRICT_RESUME_READY
      - WEIGHTS_ONLY_CONTINUATION
      - INCOMPLETE_REJECTED

    Enforces:
      - Non-temp atomic state (no staging dir/file names)
      - Valid complete manifest
      - Containment via `os.path.realpath` (rejects any symlink escaping `ckpt_dir`)
      - At least one verified non-empty regular shard/weight file inside `ckpt_dir`
      - World-size agreement between manifest and `--expected-world-size`/`--world-size`
    """
    root = Path(ckpt_dir)
    reasons: List[str] = []
    warnings: List[str] = []

    base_report: Dict[str, Any] = {
        "schema_version": "1.0",
        "audit": "train_checkpoint",
        "checkpoint_dir": str(root),
        "verdict": VERDICT_INCOMPLETE,
        "atomic_state_ok": False,
        "manifest_present": False,
        "manifest_valid": False,
        "manifest_path": None,
        "manifest_world_size": None,
        "expected_world_size": expected_world_size,
        "verified_weight_files_count": 0,
        "discovered_weight_ranks": [],
        "missing_weight_ranks": [],
        "zero_byte_files": [],
        "escaped_symlinks": [],
        "temp_artifacts": [],
        "strict_resume_components": {
            "per_rank_rng": False,
            "sampler_or_exposure": False,
            "optimizer_state": False,
        },
        "reasons": reasons,
        "warnings": warnings,
    }

    if not root.exists() or not root.is_dir():
        reasons.append(f"checkpoint directory does not exist or is not a directory: {root}")
        return base_report

    if expected_world_size is not None and expected_world_size <= 0:
        reasons.append(f"invalid expected_world_size={expected_world_size} (must be >= 1)")

    real_root = os.path.realpath(str(root))

    # 1. Check atomic state, symlink containment, and non-empty regular files
    temp_artifacts: List[str] = []
    escaped_symlinks: List[str] = []
    zero_byte_files: List[str] = []
    valid_regular_files: List[Path] = []

    if _is_temp_artifact(root.name):
        temp_artifacts.append(root.name)

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root)
        for d in dirnames:
            dpath = Path(dirpath) / d
            rel_d = str(rel_dir / d)
            if _is_temp_artifact(d):
                temp_artifacts.append(rel_d)
            if dpath.is_symlink():
                contained, _ = _is_within_dir(real_root, dpath)
                if not contained or not dpath.exists():
                    escaped_symlinks.append(rel_d)
        for fname in filenames:
            fpath = Path(dirpath) / fname
            rel_f = str(fpath.relative_to(root))
            if _is_temp_artifact(fname):
                temp_artifacts.append(rel_f)
            if fpath.is_symlink():
                contained, _ = _is_within_dir(real_root, fpath)
                if not contained or not fpath.exists():
                    escaped_symlinks.append(rel_f)
                    continue
            try:
                st = os.stat(fpath)
            except OSError:
                zero_byte_files.append(rel_f)
                continue
            if not os.path.isfile(os.path.realpath(str(fpath))):
                reasons.append(f"non-regular file detected in checkpoint: {rel_f}")
                continue
            if st.st_size == 0:
                zero_byte_files.append(rel_f)
                continue
            valid_regular_files.append(fpath)

    base_report["temp_artifacts"] = sorted(set(temp_artifacts))
    base_report["escaped_symlinks"] = sorted(set(escaped_symlinks))
    base_report["zero_byte_files"] = sorted(set(zero_byte_files))
    base_report["atomic_state_ok"] = len(temp_artifacts) == 0 and len(escaped_symlinks) == 0
    if temp_artifacts:
        reasons.append(f"non-atomic staging/temp artifacts detected: {base_report['temp_artifacts'][:5]}")
    if escaped_symlinks:
        reasons.append(f"symlink escaping checkpoint root or broken symlink detected: {base_report['escaped_symlinks'][:5]}")
    if zero_byte_files:
        reasons.append(f"zero-byte checkpoint file(s) detected: {base_report['zero_byte_files'][:5]}")

    # 2. Manifest presence & validation
    manifest_path: Optional[Path] = None
    manifest_data: Optional[Dict[str, Any]] = None
    for mname in _MANIFEST_FILENAMES:
        cand = root / mname
        if cand.exists() or cand.is_symlink():
            contained, _ = _is_within_dir(real_root, cand)
            if not contained:
                base_report["escaped_symlinks"] = sorted(set(base_report["escaped_symlinks"] + [mname]))
                reasons.append(f"manifest symlink escapes checkpoint directory: {mname}")
                break
            if cand.is_file():
                manifest_path = cand
                break

    if manifest_path is not None:
        base_report["manifest_present"] = True
        base_report["manifest_path"] = str(manifest_path.relative_to(root))
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                reasons.append("manifest JSON root is not an object")
            else:
                manifest_data = parsed
                base_report["manifest_valid"] = True
        except Exception as exc:
            reasons.append(f"manifest JSON unreadable/corrupt ({exc})")
    else:
        reasons.append("manifest file missing (expected manifest.json / checkpoint_manifest.json / metadata.json)")

    # Validate manifest fields and listed files
    manifest_world_size: Optional[int] = None
    manifest_listed_files: List[str] = []
    if manifest_data is not None:
        complete_flag = manifest_data.get("complete")
        status_str = str(manifest_data.get("status", manifest_data.get("state", ""))).lower()
        if complete_flag is False or status_str in ("in_progress", "writing", "incomplete", "failed", "tmp", "staging"):
            base_report["manifest_valid"] = False
            reasons.append(f"manifest marks checkpoint incomplete (complete={complete_flag}, status={status_str!r})")

        manifest_world_size, ws_errors = _parse_manifest_world_size(manifest_data)
        for err in ws_errors:
            base_report["manifest_valid"] = False
            reasons.append(err)
        base_report["manifest_world_size"] = manifest_world_size

        for list_key in ("files", "shards", "weight_files", "rank_files"):
            entries = manifest_data.get(list_key)
            if isinstance(entries, list):
                for item in entries:
                    if isinstance(item, str):
                        manifest_listed_files.append(item)
                    elif isinstance(item, dict) and isinstance(item.get("path"), str):
                        manifest_listed_files.append(item["path"])

        missing_manifest_files: List[str] = []
        for rel in manifest_listed_files:
            fp = root / rel
            contained, real_fp = _is_within_dir(real_root, fp)
            if not contained:
                base_report["escaped_symlinks"] = sorted(set(base_report["escaped_symlinks"] + [rel]))
                reasons.append(f"manifest-listed path escapes checkpoint directory: {rel}")
                continue
            if not os.path.isfile(real_fp) or os.stat(real_fp).st_size == 0:
                missing_manifest_files.append(rel)
        if missing_manifest_files:
            reasons.append(f"manifest-listed file(s) missing or empty: {missing_manifest_files[:5]}")

    # Reject CLI vs manifest world_size disagreement; never let smaller CLI hide missing shards
    if (
        expected_world_size is not None
        and manifest_world_size is not None
        and expected_world_size != manifest_world_size
    ):
        reasons.append(
            f"world_size mismatch: manifest declares {manifest_world_size} but "
            f"expected_world_size={expected_world_size}"
        )

    effective_ws: Optional[int] = None
    if expected_world_size is not None and manifest_world_size is not None:
        effective_ws = max(expected_world_size, manifest_world_size)
    elif expected_world_size is not None:
        effective_ws = expected_world_size
    else:
        effective_ws = manifest_world_size
    base_report["expected_world_size"] = effective_ws

    # 3. Classify verified non-empty regular files inside ckpt_dir.
    #    Exclude manifest/metadata aliases (symlinks or hardlinks pointing to the manifest)
    #    and deduplicate shard/RNG payload realpaths & inodes so aliases cannot forge shards.
    manifest_realpaths: set[str] = set()
    manifest_inodes: set[Tuple[int, int]] = set()
    if manifest_path is not None:
        m_real, m_ino = _file_identity(manifest_path)
        manifest_realpaths.add(m_real)
        if m_ino is not None:
            manifest_inodes.add(m_ino)
    for mname in _MANIFEST_FILENAMES:
        mcand = root / mname
        if mcand.exists() and not mcand.is_dir():
            m_real, m_ino = _file_identity(mcand)
            manifest_realpaths.add(m_real)
            if m_ino is not None:
                manifest_inodes.add(m_ino)

    weight_files: List[str] = []
    weight_ranks: set[int] = set()
    seen_weight_realpaths: Dict[str, str] = {}
    seen_weight_inodes: Dict[Tuple[int, int], str] = {}

    rng_files: List[str] = []
    rng_ranks: set[int] = set()
    seen_rng_realpaths: Dict[str, str] = {}
    seen_rng_inodes: Dict[Tuple[int, int], str] = {}

    sampler_exposure_files: List[str] = []
    optimizer_files: List[str] = []

    for fpath in sorted(valid_regular_files, key=lambda p: str(p)):
        rel = str(fpath.relative_to(root))
        lower = rel.lower()
        name_lower = fpath.name.lower()

        if manifest_path is not None and fpath == manifest_path:
            continue
        if fpath.name in _MANIFEST_FILENAMES and fpath.parent == root:
            continue

        real_f, ino_f = _file_identity(fpath)
        if real_f in manifest_realpaths or (ino_f is not None and ino_f in manifest_inodes):
            reasons.append(f"checkpoint file aliases manifest/metadata file: {rel}")
            continue

        m_rank = _RANK_RE.search(rel)
        rk = int(m_rank.group(1)) if m_rank else None

        if any(tok in lower for tok in ("rng", "random_state")):
            if real_f in seen_rng_realpaths or (ino_f is not None and ino_f in seen_rng_inodes):
                prev = seen_rng_realpaths.get(real_f) or seen_rng_inodes.get(ino_f)  # type: ignore[arg-type]
                reasons.append(f"duplicate RNG file alias detected: {rel} resolves to same payload as {prev}")
                continue
            seen_rng_realpaths[real_f] = rel
            if ino_f is not None:
                seen_rng_inodes[ino_f] = rel
            rng_files.append(rel)
            if rk is not None:
                rng_ranks.add(rk)
            continue

        if any(tok in lower for tok in ("sampler", "dataloader", "data_state", "exposure", "dataset_state")):
            sampler_exposure_files.append(rel)
            continue

        if any(tok in lower for tok in ("optim", "optimizer")):
            optimizer_files.append(rel)
            continue

        if fpath.suffix.lower() in _WEIGHT_EXTENSIONS or "model" in name_lower or "weight" in name_lower or "shard" in name_lower:
            if real_f in seen_weight_realpaths or (ino_f is not None and ino_f in seen_weight_inodes):
                prev = seen_weight_realpaths.get(real_f) or seen_weight_inodes.get(ino_f)  # type: ignore[arg-type]
                reasons.append(f"duplicate weight shard alias detected: {rel} resolves to same payload as {prev}")
                continue
            seen_weight_realpaths[real_f] = rel
            if ino_f is not None:
                seen_weight_inodes[ino_f] = rel
            weight_files.append(rel)
            if rk is not None:
                weight_ranks.add(rk)

    base_report["verified_weight_files_count"] = len(weight_files)
    base_report["discovered_weight_ranks"] = sorted(weight_ranks)

    # Strictly require >= 1 real verified non-empty regular weight shard file!
    if len(weight_files) == 0:
        reasons.append("no verified non-empty model weight shard files found in checkpoint directory")

    # Verify rank shard completeness when world_size is known or rank-indexed shards exist
    if effective_ws is not None and effective_ws > 0:
        expected_ranks = set(range(effective_ws))
        if weight_ranks:
            missing_ranks = sorted(expected_ranks - weight_ranks)
            base_report["missing_weight_ranks"] = missing_ranks
            if missing_ranks:
                reasons.append(f"missing model weight shard(s) for rank(s): {missing_ranks}")
        elif effective_ws > 1:
            base_report["missing_weight_ranks"] = list(range(effective_ws))
            reasons.append(f"expected {effective_ws} rank weight shards, found none with rank identifiers")
    elif weight_ranks:
        inferred_ws = max(weight_ranks) + 1
        missing_ranks = sorted(set(range(inferred_ws)) - weight_ranks)
        base_report["missing_weight_ranks"] = missing_ranks
        if missing_ranks:
            reasons.append(f"non-contiguous rank weight shards; missing rank(s): {missing_ranks}")

    # 4. Strict-resume metadata presence (requires real verified weight shards too!)
    manifest_has_rng = bool(
        manifest_data and (
            manifest_data.get("has_rng_state") is True
            or manifest_data.get("per_rank_rng") is True
            or manifest_data.get("rng_state")
        )
    )
    manifest_has_sampler = bool(
        manifest_data and (
            manifest_data.get("has_sampler_state") is True
            or manifest_data.get("has_exposure_state") is True
            or manifest_data.get("sampler_state")
            or manifest_data.get("exposure_state")
            or manifest_data.get("dataloader_state")
        )
    )
    manifest_has_optim = bool(
        manifest_data and (manifest_data.get("has_optimizer") is True or manifest_data.get("optimizer_state"))
    )

    if effective_ws is not None and effective_ws > 1:
        rng_complete = (set(range(effective_ws)).issubset(rng_ranks)) or (manifest_has_rng and len(rng_files) >= effective_ws)
    else:
        rng_complete = bool(rng_files) or (manifest_has_rng and len(weight_files) >= 1)

    sampler_complete = bool(sampler_exposure_files) or (manifest_has_sampler and len(weight_files) >= 1)
    optim_present = bool(optimizer_files) or manifest_has_optim

    base_report["strict_resume_components"] = {
        "per_rank_rng": rng_complete,
        "rng_ranks_found": sorted(rng_ranks),
        "sampler_or_exposure": sampler_complete,
        "sampler_exposure_files": sorted(sampler_exposure_files),
        "optimizer_state": optim_present,
        "optimizer_files_count": len(optimizer_files),
    }

    if reasons:
        base_report["verdict"] = VERDICT_INCOMPLETE
        return base_report

    if rng_complete and sampler_complete:
        base_report["verdict"] = VERDICT_STRICT_RESUME
    else:
        if not rng_complete:
            warnings.append("per-rank RNG state missing or incomplete (strict deterministic resume unavailable)")
        if not sampler_complete:
            warnings.append("sampler/dataloader/exposure metadata missing (strict data-order resume unavailable)")
        base_report["verdict"] = VERDICT_WEIGHTS_ONLY

    return base_report


def format_checkpoint_audit_text(report: Dict[str, Any]) -> str:
    verdict = report.get("verdict", VERDICT_INCOMPLETE)
    comp = report.get("strict_resume_components", {})
    lines = [
        f"ppu-opt train-audit checkpoint — {report.get('checkpoint_dir')}",
        "=" * 78,
        f"Verdict         : {verdict}",
        f"Atomic state    : {'OK' if report.get('atomic_state_ok') else 'FAILED'}",
        f"Manifest        : {report.get('manifest_path') or 'MISSING'} (valid={report.get('manifest_valid')})",
        f"Weight shards   : {report.get('verified_weight_files_count', 0)} verified file(s), "
        f"ranks={report.get('discovered_weight_ranks')} (expected_ws={report.get('expected_world_size')})",
        (
            f"Strict resume   : per_rank_rng={comp.get('per_rank_rng')}, "
            f"sampler_or_exposure={comp.get('sampler_or_exposure')}, "
            f"optimizer_state={comp.get('optimizer_state')}"
        ),
    ]
    for r in report.get("reasons", []):
        lines.append(f"  [REJECT] {r}")
    for w in report.get("warnings", []):
        lines.append(f"  [WARN]   {w}")
    lines.append("=" * 78)
    return "\n".join(lines)
