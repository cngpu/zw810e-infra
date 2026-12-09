"""
ppu_opt.doctor — Zero-side-effect diagnostic suite for Alibaba T-Head Zhenwu PPU
(PPU-ZW810E / Beethoven / ppu_10 and M890).

Runs all static environment/hardware checks BEFORE touching torch/CUDA, and stays
100% functional (valid JSON output, zero `libhggcrt1.so` spam) even when
`/usr/local/PPU_SDK/envsetup.sh` has NOT been sourced or PyTorch is absent.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class CheckResult:
    name: str
    status: str  # "ok" | "warn" | "fail" | "info"
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)
    remediation: Optional[str] = None


def _run_cmd(cmd: List[str], timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    except Exception as exc:
        return 1, "", str(exc)


def _get_mount_fstype(target_path: str) -> Optional[str]:
    """Resolve filesystem type of target_path by longest prefix match in /proc/mounts."""
    try:
        p = Path(target_path).resolve()
    except Exception:
        p = Path(target_path)
    p_str = str(p)
    best_mount = ""
    best_fs = None
    try:
        with open("/proc/mounts", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mount_point, fs_type = parts[1], parts[2]
                if p_str == mount_point or p_str.startswith(mount_point.rstrip("/") + "/"):
                    if len(mount_point) >= len(best_mount):
                        best_mount = mount_point
                        best_fs = fs_type
    except OSError:
        return None
    return best_fs


def check_ppu_sdk() -> CheckResult:
    sdk_root = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    release_yaml = sdk_root / "release.yaml"
    version = None
    if release_yaml.exists():
        text = release_yaml.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"version\s*:\s*([^\s]+)", text)
        version = m.group(1) if m else text.strip()

    if not sdk_root.exists():
        return CheckResult(
            name="ppu_sdk",
            status="fail",
            summary=f"PPU_SDK directory not found at {sdk_root}",
            details={"sdk_root": str(sdk_root), "version": None},
            remediation="Install Alibaba T-Head PPU_SDK or set PPU_SDK environment variable.",
        )
    return CheckResult(
        name="ppu_sdk",
        status="ok",
        summary=f"PPU_SDK {version or 'unknown'} at {sdk_root}",
        details={"sdk_root": str(sdk_root), "version": version, "release_yaml": str(release_yaml)},
    )


def check_envsetup() -> CheckResult:
    sdk_root = os.environ.get("PPU_SDK", "")
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    cuda_lib = "/usr/local/PPU_SDK/CUDA_SDK/lib64"
    ppu_lib = "/usr/local/PPU_SDK/lib"

    has_env = bool(sdk_root)
    has_ld = (ppu_lib in ld_path) or (cuda_lib in ld_path)

    libhggcrt_paths = [
        Path("/usr/local/PPU_SDK/lib/libhggcrt1.so"),
        Path("/usr/local/PPU_SDK/CUDA_SDK/lib64/libhggcrt1.so"),
    ]
    libhggcrt_present = any(p.exists() for p in libhggcrt_paths)
    libhggcrt_loadable = False
    if has_ld:
        try:
            ctypes.CDLL("libhggcrt1.so")
            libhggcrt_loadable = True
        except OSError:
            libhggcrt_loadable = False

    details = {
        "PPU_SDK": sdk_root or None,
        "CUDA_HOME": os.environ.get("CUDA_HOME"),
        "ld_path_configured": has_ld,
        "libhggcrt1_present": libhggcrt_present,
        "libhggcrt1_loadable": libhggcrt_loadable,
    }

    if not has_env or not has_ld:
        return CheckResult(
            name="envsetup",
            status="warn",
            summary="PPU_SDK envsetup.sh does not appear to be sourced (risk of libhggcrt1.so spam / missing CUDA libs)",
            details=details,
            remediation="Run `source /usr/local/PPU_SDK/envsetup.sh` before launching compilers or Python.",
        )
    return CheckResult(
        name="envsetup",
        status="ok",
        summary=f"envsetup.sh active (PPU_SDK={sdk_root}, libhggcrt1_loadable={libhggcrt_loadable})",
        details=details,
    )


def check_compilers(is_810e: bool = True) -> CheckResult:
    nvcc = shutil.which("nvcc") or (
        "/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc"
        if Path("/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc").exists()
        else None
    )
    hgcc = shutil.which("hgcc") or (
        "/usr/local/PPU_SDK/bin/hgcc"
        if Path("/usr/local/PPU_SDK/bin/hgcc").exists()
        else None
    )

    nvcc_ver = None
    if nvcc:
        rc, out, _ = _run_cmd([nvcc, "--version"])
        if rc == 0:
            m = re.search(r"release\s+([\d.]+)", out)
            nvcc_ver = m.group(1) if m else out.strip().splitlines()[-1]

    hgcc_default_arch = None
    if hgcc:
        _, out, err = _run_cmd([hgcc, "--help"])
        combined = out + "\n" + err
        m = re.search(r"--gpu-architecture=.*?default:\s*([a-zA-Z0-9_]+)", combined)
        if m:
            hgcc_default_arch = m.group(1)

    details = {
        "nvcc": nvcc,
        "nvcc_release": nvcc_ver,
        "hgcc": hgcc,
        "hgcc_default_arch": hgcc_default_arch,
        "recommended_nvcc_flag": "-arch=sm_80",
        "recommended_hgcc_flag": "--gpu-architecture=ppu001",
    }

    if not nvcc and not hgcc:
        return CheckResult(
            name="compiler_arch",
            status="fail",
            summary="Neither nvcc nor hgcc found in PATH or PPU_SDK",
            details=details,
            remediation="Source /usr/local/PPU_SDK/envsetup.sh so nvcc and hgcc are in PATH.",
        )

    if is_810e and hgcc_default_arch and hgcc_default_arch != "ppu001":
        return CheckResult(
            name="compiler_arch",
            status="warn",
            summary=(
                f"nvcc {nvcc_ver or 'present'}, hgcc defaults to '{hgcc_default_arch}' "
                f"(NOT ppu001 for ZW810E!)"
            ),
            details=details,
            remediation=(
                "Always pass `--gpu-architecture=ppu001` to hgcc or `-arch=sm_80` to nvcc "
                "when compiling for Zhenwu 810E (ppu_10)."
            ),
        )

    return CheckResult(
        name="compiler_arch",
        status="ok",
        summary=f"nvcc={nvcc_ver or 'N/A'}, hgcc_default={hgcc_default_arch or 'N/A'}",
        details=details,
    )


def check_ppu_smi() -> CheckResult:
    ppu_smi = shutil.which("ppu-smi") or (
        "/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi"
        if Path("/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi").exists()
        else None
    )
    if not ppu_smi:
        return CheckResult(
            name="ppu_smi_hardware",
            status="warn",
            summary="ppu-smi binary not found",
            details={"ppu_smi": None},
            remediation="Ensure /usr/local/PPU_SDK/ppu-smi/bin is in PATH.",
        )

    rc, out, err = _run_cmd([ppu_smi, "-q"], timeout=8.0)
    if rc != 0:
        return CheckResult(
            name="ppu_smi_hardware",
            status="warn",
            summary=f"ppu-smi -q failed (rc={rc}): {err.strip() or 'unavailable'}",
            details={"rc": rc, "stderr": err.strip()},
            remediation="Source /usr/local/PPU_SDK/envsetup.sh and verify PPU driver is loaded.",
        )

    def _extract(pattern: str) -> Optional[str]:
        m = re.search(pattern, out)
        return m.group(1).strip() if m else None

    product = _extract(r"Product Name\s*:\s*(.+)")
    arch = _extract(r"Product Architecture\s*:\s*(.+)")
    driver = _extract(r"Driver Version\s*:\s*(.+)")
    hggc = _extract(r"HGGC Version\s*:\s*(.+)")

    pcie_gen_max = pcie_gen_cur = width_max = width_cur = None
    gen_block = re.search(r"PCIe Generation\s*\n\s*Max\s*:\s*(\S+)\s*\n\s*Current\s*:\s*(\S+)", out)
    if gen_block:
        pcie_gen_max, pcie_gen_cur = gen_block.group(1), gen_block.group(2)
    width_block = re.search(r"Link Width\s*\n\s*Max\s*:\s*(\S+)\s*\n\s*Current\s*:\s*(\S+)", out)
    if width_block:
        width_max, width_cur = width_block.group(1), width_block.group(2)

    temp = _extract(r"PPU Current Temp\s*:\s*(.+)")
    power_cap = _extract(r"Max Power Limit\s*:\s*(.+)")

    details = {
        "product_name": product,
        "architecture": arch,
        "driver_version": driver,
        "hggc_version": hggc,
        "pcie_gen_current": pcie_gen_cur,
        "pcie_gen_max": pcie_gen_max,
        "pcie_width_current": width_cur,
        "pcie_width_max": width_max,
        "ppu_temp": temp,
        "max_power_limit": power_cap,
    }

    degraded = (
        (pcie_gen_cur and pcie_gen_max and pcie_gen_cur != pcie_gen_max)
        or (width_cur and width_max and width_cur != width_max)
    )
    w_cur_fmt = width_cur if (width_cur and width_cur.endswith("x")) else f"x{width_cur or '?'}"
    w_max_fmt = width_max if (width_max and width_max.endswith("x")) else f"x{width_max or '?'}"
    summary = (
        f"{product or 'Unknown PPU'} ({arch or 'unknown'}), Driver {driver or 'N/A'}, "
        f"PCIe Gen{pcie_gen_cur or '?'}/{pcie_gen_max or '?'} {w_cur_fmt}/{w_max_fmt}"
    )
    if degraded:
        return CheckResult(
            name="ppu_smi_hardware",
            status="warn",
            summary=f"PCIe link degraded: {summary}",
            details=details,
            remediation="Inspect PCIe bifurcation / slot seating / host BIOS settings.",
        )
    return CheckResult(
        name="ppu_smi_hardware",
        status="ok",
        summary=summary,
        details=details,
    )


def check_rdma_and_peermem() -> CheckResult:
    ib_dir = Path("/sys/class/infiniband")
    hcas = sorted(p.name for p in ib_dir.iterdir()) if ib_dir.exists() else []
    has_vsolar = any(h.startswith("vsolar") for h in hcas)

    alixpu_loaded = Path("/sys/module/alixpu").exists()
    peermem_loaded = Path("/sys/module/alixpu_peermem").exists()
    accl_p_dir = Path("/opt/accl-p").exists()
    accl_barex_dir = Path("/opt/accl-barex").exists()

    ibv_info = {}
    if hcas and shutil.which("ibv_devinfo"):
        rc, out, _ = _run_cmd(["ibv_devinfo", "-v"])
        if rc == 0:
            m_state = re.search(r"state:\s*(.+)", out)
            m_speed = re.search(r"active_speed:\s*(.+)", out)
            m_width = re.search(r"active_width:\s*(.+)", out)
            ibv_info = {
                "state": m_state.group(1).strip() if m_state else None,
                "active_speed": m_speed.group(1).strip() if m_speed else None,
                "active_width": m_width.group(1).strip() if m_width else None,
            }

    details = {
        "infiniband_hcas": hcas,
        "has_vsolar": has_vsolar,
        "alixpu_module_loaded": alixpu_loaded,
        "alixpu_peermem_loaded": peermem_loaded,
        "accl_p_present": accl_p_dir,
        "accl_barex_present": accl_barex_dir,
        "vsolar_mr_cap_mib": 64 if has_vsolar else None,
        "ibv_devinfo": ibv_info,
    }

    if has_vsolar:
        return CheckResult(
            name="rdma_vsolar_peermem",
            status="info" if peermem_loaded else "warn",
            summary=(
                f"HCA(s)={hcas}, alixpu_peermem={'loaded' if peermem_loaded else 'not loaded'}; "
                f"vsolar_0 single-MR cap is 64 MiB (chunk RDMA registrations <= 64 MiB)"
            ),
            details=details,
            remediation=(
                "Chunk GPUDirect RDMA / Mooncake / LMCache memory registrations to <= 64 MiB "
                "on vsolar_0 and avoid expandable_segments:True."
            ),
        )
    return CheckResult(
        name="rdma_vsolar_peermem",
        status="info",
        summary=f"RDMA HCAs={hcas or 'none'}, alixpu={alixpu_loaded}, alixpu_peermem={peermem_loaded}",
        details=details,
    )


def check_alloc_conf() -> CheckResult:
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF") or ""
    has_expandable = bool(re.search(r"expandable_segments\s*:\s*true", conf, re.IGNORECASE))
    details = {
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "PYTORCH_ALLOC_CONF": os.environ.get("PYTORCH_ALLOC_CONF"),
        "expandable_segments_enabled": has_expandable,
    }
    if has_expandable:
        return CheckResult(
            name="alloc_conf_rdma",
            status="warn",
            summary="PYTORCH_CUDA_ALLOC_CONF enables expandable_segments:True (breaks GPUDirect RDMA/IPC on PPU)",
            details=details,
            remediation="Unset expandable_segments:True (or set expandable_segments:False) when using RDMA/IPC/DeepEP.",
        )
    return CheckResult(
        name="alloc_conf_rdma",
        status="ok",
        summary="PYTORCH_CUDA_ALLOC_CONF does not enable expandable_segments:True (RDMA/IPC safe)",
        details=details,
    )


def check_cpfs_cache_paths() -> CheckResult:
    candidates = {
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton")),
        "TORCH_EXTENSIONS_DIR": os.environ.get(
            "TORCH_EXTENSIONS_DIR", str(Path.home() / ".cache" / "torch_extensions")
        ),
        "CWD": os.getcwd(),
    }
    cpfs_hits: List[str] = []
    fs_map: Dict[str, Dict[str, Optional[str]]] = {}
    for key, val in candidates.items():
        fs = _get_mount_fstype(val)
        fs_map[key] = {"path": val, "fstype": fs}
        if key != "CWD" and fs and any(tok in fs.lower() for tok in ("alinas", "cpfs", "efc", "nfs")):
            cpfs_hits.append(f"{key}={val} ({fs})")

    details = {"paths": fs_map, "cpfs_cache_hits": cpfs_hits}
    if cpfs_hits:
        return CheckResult(
            name="cpfs_cache_safety",
            status="warn",
            summary=f"Cache/temp path on networked CPFS/EFC filesystem (risk of Errno 116): {', '.join(cpfs_hits)}",
            details=details,
            remediation="Export TMPDIR=/tmp and TRITON_CACHE_DIR=/tmp/triton_cache on local disk.",
        )
    return CheckResult(
        name="cpfs_cache_safety",
        status="ok",
        summary="TMPDIR / TRITON_CACHE_DIR / TORCH_EXTENSIONS_DIR reside on local filesystem (CPFS Errno 116 safe)",
        details=details,
    )


def check_sail_ecosystem() -> CheckResult:
    tracked = [
        ("torch", ["torch"]),
        ("vllm", ["vllm", "vllm-sail"]),
        ("sglang", ["sglang", "sglang-for-sail"]),
        ("flash_attn", ["flash-attn", "flash_attn"]),
        ("flash_mla", ["flash_mla", "flash-mla"]),
        ("deep_ep", ["deep_ep", "deep-ep"]),
        ("acclep_p", ["AcclEP-P", "acclep-p", "acclep_p"]),
        ("triton", ["triton"]),
        ("flashinfer", ["flashinfer-python", "flashinfer"]),
    ]
    versions: Dict[str, Optional[str]] = {}
    for canonical, dist_names in tracked:
        ver = None
        for dist_name in dist_names:
            try:
                ver = importlib.metadata.version(dist_name)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        versions[canonical] = ver

    installed_count = sum(1 for v in versions.values() if v is not None)
    return CheckResult(
        name="sail_ecosystem",
        status="ok" if versions.get("torch") else "warn",
        summary=f"{installed_count}/{len(tracked)} tracked SAIL/CUDA packages detected (torch={versions.get('torch')}, vllm={versions.get('vllm')}, sglang={versions.get('sglang')})",
        details={"versions": versions},
    )


def check_vmm_and_meminfo(envsetup_ready: bool = True) -> CheckResult:
    details: Dict[str, Any] = {
        "vmm_granularity_bytes": None,
        "vmm_granularity_mib": None,
        "mem_free_bytes": None,
        "mem_total_bytes": None,
        "free_gt_total_quirk": False,
        "free_minus_total_mib": None,
        "vmm_query_status": "skipped",
    }

    # Avoid triggering libhggcrt1.so / CUDA driver loader errors if envsetup.sh is not sourced!
    if not envsetup_ready:
        return CheckResult(
            name="vmm_and_meminfo",
            status="warn",
            summary="Skipped live VMM and cudaMemGetInfo probe because PPU_SDK envsetup.sh is not sourced",
            details=details,
            remediation="Run `source /usr/local/PPU_SDK/envsetup.sh` and re-run `ppu-opt doctor` for live VMM/meminfo diagnostics.",
        )

    warnings: List[str] = []
    try:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            return CheckResult(
                name="vmm_and_meminfo",
                status="warn",
                summary="CUDA/PPU runtime unavailable in torch; skipped VMM and mem_get_info checks",
                details=details,
            )

        free_b, total_b = torch.cuda.mem_get_info(0)
        diff_mib = (free_b - total_b) / (1024 * 1024)
        details["mem_free_bytes"] = free_b
        details["mem_total_bytes"] = total_b
        details["free_minus_total_mib"] = round(diff_mib, 2)
        if free_b > total_b:
            details["free_gt_total_quirk"] = True
            warnings.append(
                f"cudaMemGetInfo reports free > total (+{diff_mib:.2f} MiB) — "
                f"clamp `min(free, total)` in memory planners"
            )

        # Query VMM granularity via libcuda.so; explicitly mark failed queries as WARN!
        try:
            libcuda = ctypes.CDLL("libcuda.so")

            class CUmemAllocationProp(ctypes.Structure):
                _fields_ = [
                    ("type", ctypes.c_int),
                    ("requestedHandleTypes", ctypes.c_int),
                    ("location_type", ctypes.c_int),
                    ("location_id", ctypes.c_int),
                    ("win32HandleMetaData", ctypes.c_void_p),
                    ("allocFlags_compressionType", ctypes.c_ubyte),
                    ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
                    ("allocFlags_usage", ctypes.c_ushort),
                    ("allocFlags_reserved", ctypes.c_ubyte * 4),
                ]

            prop = CUmemAllocationProp()
            prop.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
            prop.location_type = 1  # CU_MEM_LOCATION_TYPE_DEVICE
            prop.location_id = 0
            gran = ctypes.c_size_t(0)
            rc = libcuda.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0)
            if rc == 0 and gran.value > 0:
                gran_mib = gran.value / (1024 * 1024)
                details["vmm_query_status"] = "ok"
                details["vmm_granularity_bytes"] = gran.value
                details["vmm_granularity_mib"] = round(gran_mib, 2)
                if gran_mib > 2.0:
                    warnings.append(
                        f"VMM granularity is {gran_mib:.1f} MiB (4x NVIDIA 2 MiB) — "
                        f"align VMM slabs / KV cache pools to {gran_mib:.0f} MiB"
                    )
            else:
                details["vmm_query_status"] = "error"
                details["vmm_query_rc"] = rc
                warnings.append(f"cuMemGetAllocationGranularity failed (rc={rc}, gran={gran.value})")
        except Exception as exc:
            details["vmm_query_status"] = "error"
            details["vmm_query_error"] = str(exc)
            warnings.append(f"VMM granularity query failed ({exc})")

    except Exception as exc:
        return CheckResult(
            name="vmm_and_meminfo",
            status="warn",
            summary=f"Could not inspect VMM/mem_get_info: {exc}",
            details=details,
            remediation="Ensure torch and PPU_SDK CUDA runtime are properly configured.",
        )

    if warnings:
        return CheckResult(
            name="vmm_and_meminfo",
            status="warn",
            summary="; ".join(warnings),
            details=details,
            remediation=(
                "Clamp free memory with min(free, total) and align custom VMM allocations "
                "to 8 MiB on PPU-ZW810E."
            ),
        )
    return CheckResult(
        name="vmm_and_meminfo",
        status="ok",
        summary=(
            f"VMM granularity={details['vmm_granularity_mib']} MiB, "
            f"mem_total={details['mem_total_bytes'] // (1024**2)} MiB"
        ),
        details=details,
    )


def run_doctor() -> Dict[str, Any]:
    """Run all zero-side-effect Zhenwu PPU diagnostic checks (static env checks first!)."""
    sdk_res = check_ppu_sdk()
    env_res = check_envsetup()
    smi_res = check_ppu_smi()
    product_name = (smi_res.details.get("product_name") or "").upper()
    is_810e = ("810E" in product_name) or (product_name == "")

    # Run all static/non-CUDA checks before live VMM/meminfo probe
    checks = [
        sdk_res,
        env_res,
        check_compilers(is_810e=is_810e),
        smi_res,
        check_rdma_and_peermem(),
        check_alloc_conf(),
        check_cpfs_cache_paths(),
        check_sail_ecosystem(),
        check_vmm_and_meminfo(envsetup_ready=(env_res.status == "ok")),
    ]

    counts = {"ok": 0, "warn": 0, "fail": 0, "info": 0}
    for c in checks:
        counts[c.status] = counts.get(c.status, 0) + 1

    overall = "fail" if counts["fail"] > 0 else ("warn" if counts["warn"] > 0 else "ok")
    return {
        "schema_version": "1.0",
        "target_hardware": smi_res.details.get("product_name") or "unknown",
        "overall_status": overall,
        "summary_counts": counts,
        "checks": [asdict(c) for c in checks],
    }


def format_report_text(report: Dict[str, Any]) -> str:
    lines = [
        f"ppu-opt doctor — Zhenwu PPU Diagnostic Report (target: {report['target_hardware']})",
        "=" * 78,
    ]
    badge = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]", "info": "[INFO]"}
    for c in report["checks"]:
        lines.append(f"{badge.get(c['status'], '[????]')} {c['name']:20s}: {c['summary']}")
        if c.get("remediation"):
            lines.append(f"         -> Fix: {c['remediation']}")
    counts = report["summary_counts"]
    lines.append("=" * 78)
    lines.append(
        f"Overall: {report['overall_status'].upper()} "
        f"(ok={counts['ok']}, warn={counts['warn']}, fail={counts['fail']}, info={counts['info']})"
    )
    return "\n".join(lines)
