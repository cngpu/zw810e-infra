"""
PyTorch / ctypes bindings for ppu_int8_dit: native PPU-ZW810E (sm_80 / ppu_10)
W8A8 dynamic INT8 quantization, fused AdaLN + dynamic INT8 quant, and fused
INT32 GEMM dequantization + gated residual epilogue kernels for DiT / Wan2.2 / VLA.

Pure ``extern "C"`` ABI with zero system-package mutation, zero PyTorch C++ ABI
coupling, and zero CUDA synchronization inside the hot path (CUDA Graph safe).
"""

from __future__ import annotations

import ctypes
import fcntl
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch

PPU_INT8_DIT_DTYPE_FP16 = 0
PPU_INT8_DIT_DTYPE_BF16 = 1
PPU_INT8_DIT_DTYPE_FP32 = 2

_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None


def _resolve_hgcc_bin() -> Optional[str]:
    for cand in (
        os.environ.get("HGCC_CLANG", ""),
        "/usr/local/PPU_SDK/bin/clang++",
        os.environ.get("HGCC", ""),
        "/usr/local/PPU_SDK/bin/hgcc",
        shutil.which("hgcc") or "",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _resolve_nvcc_bin() -> Optional[str]:
    for cand in (
        os.environ.get("NVCC", ""),
        "/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc",
        shutil.which("nvcc") or "",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _resolve_compiler() -> Tuple[str, str, str]:
    """Resolve compiler matching ``build.sh`` identically."""
    requested = os.environ.get("ZW810E_INT8_DIT_COMPILER", "auto")
    if requested == "hgcc":
        hgcc_bin = _resolve_hgcc_bin()
        if not hgcc_bin:
            raise RuntimeError(
                "HGCC compiler requested (ZW810E_INT8_DIT_COMPILER=hgcc) but "
                "/usr/local/PPU_SDK/bin/clang++ or hgcc not found."
            )
        return "hgcc", hgcc_bin, os.environ.get("ZW810E_PPU_ARCH", "ppu001")
    if requested in ("nvcc", "auto"):
        nvcc_bin = _resolve_nvcc_bin()
        if nvcc_bin:
            return "nvcc", nvcc_bin, os.environ.get("ZW810E_CUDA_ARCH", "sm_80")
        if requested == "auto":
            hgcc_bin = _resolve_hgcc_bin()
            if hgcc_bin:
                return "hgcc", hgcc_bin, os.environ.get("ZW810E_PPU_ARCH", "ppu001")
            raise RuntimeError(
                "Neither nvcc nor hgcc found. Source /usr/local/PPU_SDK/envsetup.sh or set NVCC/HGCC."
            )
        raise RuntimeError("nvcc requested (ZW810E_INT8_DIT_COMPILER=nvcc) but not found.")
    raise ValueError(
        f"Unsupported ZW810E_INT8_DIT_COMPILER={requested!r} (expected 'auto', 'nvcc', or 'hgcc')"
    )


def _get_cache_dir() -> Path:
    default = Path.home() / ".cache" / "zw810e_infra" / "ppu_int8_dit"
    return Path(os.environ.get("ZW810E_INT8_DIT_CACHE_DIR", str(default)))


def _build_script_env(kind: str, compiler_bin: str, arch: str, cache_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    env["ZW810E_INT8_DIT_COMPILER"] = kind
    if kind == "nvcc":
        env["NVCC"] = compiler_bin
        env["ZW810E_CUDA_ARCH"] = arch
    else:
        env["HGCC_CLANG"] = compiler_bin
        env["ZW810E_PPU_ARCH"] = arch
    env["ZW810E_INT8_DIT_CACHE_DIR"] = str(cache_dir)
    env.setdefault("MAX_JOBS", "2")
    if Path("/usr/local/PPU_SDK/CUDA_SDK/lib64").exists():
        ld_extra = "/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib"
        env["LD_LIBRARY_PATH"] = f"{ld_extra}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def _compute_so_path() -> Tuple[Path, str, str, str]:
    """Compute canonical shared-library path via ``build.sh --print-path``."""
    pkg_dir = Path(__file__).resolve().parent
    build_sh = pkg_dir / "build.sh"
    kind, compiler_bin, arch = _resolve_compiler()
    cache_dir = _get_cache_dir()
    env = _build_script_env(kind, compiler_bin, arch, cache_dir)

    proc = subprocess.run(
        ["bash", str(build_sh), "--print-path"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    out_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode != 0 or not out_lines:
        raise RuntimeError(
            f"Failed to resolve ppu_int8_dit library path via {build_sh} --print-path "
            f"(rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return Path(out_lines[-1]), kind, compiler_bin, arch


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_i32 = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_f32 = ctypes.c_float
    c_vp = ctypes.c_void_p

    lib.ppu_int8_dit_last_error.argtypes = []
    lib.ppu_int8_dit_last_error.restype = ctypes.c_char_p

    lib.ppu_int8_dit_dynamic_quant.argtypes = [
        c_i32, c_vp,            # device_id, stream
        c_vp, c_i64,            # x, x_stride_m
        c_vp,                   # inv_smooth_scale
        c_vp, c_i64,            # q_out, q_stride_m
        c_vp,                   # row_scale_out
        c_i64, c_i64, c_i32,    # M, K, x_dtype
    ]
    lib.ppu_int8_dit_dynamic_quant.restype = c_i32

    lib.ppu_int8_dit_adaln_dynamic_quant.argtypes = [
        c_i32, c_vp,            # device_id, stream
        c_vp, c_i64,            # x, x_stride_m
        c_vp, c_vp, c_vp,       # scale, shift, weight
        c_vp,                   # inv_smooth_scale
        c_vp, c_i64,            # q_out, q_stride_m
        c_vp,                   # row_scale_out
        c_i64, c_i64, c_i64,    # B, S, H
        c_i32, c_i32, c_f32,    # per_token_cond, use_rms, eps
        c_i32, c_i32,           # x_dtype, cond_dtype
    ]
    lib.ppu_int8_dit_adaln_dynamic_quant.restype = c_i32

    lib.ppu_int8_dit_dequant_epilogue.argtypes = [
        c_i32, c_vp,            # device_id, stream
        c_vp, c_i64,            # c_int32, c_stride_m
        c_vp, c_vp,             # row_scale, col_scale
        c_vp, c_i32,            # bias, bias_dtype
        c_vp, c_i32, c_i32, c_i64,  # gate, gate_dtype, gate_per_token, S
        c_vp, c_i64,            # residual, res_stride_m
        c_vp, c_i64,            # out, out_stride_m
        c_i64, c_i64, c_i32,    # M, N, out_dtype
    ]
    lib.ppu_int8_dit_dequant_epilogue.restype = c_i32


def load_library() -> ctypes.CDLL:
    """Compile (if needed, with file lock) and load ``libppu_int8_dit_*.so``."""
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB

    so_path, kind, compiler_bin, arch = _compute_so_path()
    so_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = so_path.parent / ".build.lock"

    if not so_path.exists():
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if not so_path.exists():
                    pkg_dir = Path(__file__).resolve().parent
                    build_sh = pkg_dir / "build.sh"
                    env = _build_script_env(kind, compiler_bin, arch, so_path.parent)
                    proc = subprocess.run(
                        ["bash", str(build_sh)], env=env, capture_output=True, text=True
                    )
                    if proc.returncode != 0 or not so_path.exists():
                        raise RuntimeError(
                            f"Failed to compile ppu_int8_dit CUDA library via {build_sh}:\n"
                            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                        )
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    lib = ctypes.CDLL(str(so_path))
    _bind_signatures(lib)
    _LIB = lib
    _LIB_PATH = so_path
    return lib


def _dtype_to_code(dtype: torch.dtype, allow_fp32: bool = False) -> int:
    if dtype == torch.float16:
        return PPU_INT8_DIT_DTYPE_FP16
    if dtype == torch.bfloat16:
        return PPU_INT8_DIT_DTYPE_BF16
    if allow_fp32 and dtype == torch.float32:
        return PPU_INT8_DIT_DTYPE_FP32
    expected = "float16, bfloat16, or float32" if allow_fp32 else "float16 or bfloat16"
    raise TypeError(f"Unsupported dtype {dtype}; expected {expected}")


def _check_rc(lib: ctypes.CDLL, rc: int, op_name: str) -> None:
    if rc != 0:
        raw = lib.ppu_int8_dit_last_error()
        msg = raw.decode("utf-8", errors="replace") if raw else f"error code {rc}"
        raise RuntimeError(f"ppu_int8_dit.{op_name} failed (rc={rc}): {msg}")


def _byte_span(t: torch.Tensor) -> Optional[Tuple[int, int]]:
    if t.numel() == 0:
        return None
    start = t.data_ptr()
    max_off = 0
    for dim, stride in zip(t.shape, t.stride()):
        if dim > 1:
            if stride < 0:
                return (0, 1 << 62)
            max_off += (dim - 1) * stride
    end = start + (max_off + 1) * t.element_size()
    return (start, end)


def _spans_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    sa = _byte_span(a)
    sb = _byte_span(b)
    if sa is None or sb is None:
        return False
    return sa[0] < sb[1] and sb[0] < sa[1]


def _check_no_overlap(
    out_tensor: torch.Tensor,
    out_name: str,
    others: Sequence[Tuple[Optional[torch.Tensor], str]],
    allow_exact_with: Optional[torch.Tensor] = None,
) -> None:
    for other, other_name in others:
        if other is None:
            continue
        if not _spans_overlap(out_tensor, other):
            continue
        if (
            allow_exact_with is not None
            and other is allow_exact_with
            and out_tensor.data_ptr() == other.data_ptr()
            and out_tensor.shape == other.shape
            and out_tensor.element_size() == other.element_size()
            and all(
                d <= 1 or s1 == s2
                for d, s1, s2 in zip(out_tensor.shape, out_tensor.stride(), other.stride())
            )
        ):
            continue
        raise ValueError(
            f"Aliased/overlapping memory detected between output '{out_name}' and '{other_name}'"
        )


def _prepare_read_2d_view(x: torch.Tensor, name: str) -> Tuple[torch.Tensor, int, int, int]:
    """Flatten [*batch, D] -> 2D [M, D] without copying when already row-strided."""
    if not x.is_cuda:
        raise ValueError(f"{name} must be a CUDA/PPU tensor")
    if x.ndim < 1:
        raise ValueError(f"{name} must have at least 1 dimension")
    x = x.resolve_neg()
    D = x.shape[-1]
    M = math.prod(x.shape[:-1]) if x.ndim > 1 else 1
    if x.ndim == 2:
        inner_ok = (D <= 1) or (x.stride(1) == 1)
        row_ok = (M <= 1) or (x.stride(0) >= D and x.stride(0) >= 0)
        if inner_ok and row_ok:
            return x, M, D, (D if M <= 1 else x.stride(0))
    if x.ndim == 1 and (D <= 1 or x.stride(0) == 1):
        return x.unsqueeze(0), 1, D, D
    x_c = x.contiguous().reshape(M, D)
    return x_c, M, D, D


def _validate_out_2d(
    out: torch.Tensor,
    name: str,
    expected_shape: Tuple[int, ...],
    expected_dtype: torch.dtype,
    expected_device: torch.device,
) -> Tuple[torch.Tensor, int]:
    """Validate pre-allocated output buffer (ignoring strides on size-1 dims) and return (tensor, row_stride)."""
    if not out.is_cuda or out.device != expected_device:
        raise ValueError(f"{name} must be on device {expected_device}, got {out.device}")
    if out.dtype != expected_dtype:
        raise TypeError(f"{name} must have dtype {expected_dtype}, got {out.dtype}")
    if tuple(out.shape) != tuple(expected_shape):
        raise ValueError(f"{name} shape {tuple(out.shape)} != expected {tuple(expected_shape)}")
    if out.is_neg():
        raise ValueError(f"{name} cannot be a negated view for write")
    for d, s in zip(out.shape, out.stride()):
        if d > 1 and s < 0:
            raise ValueError(f"{name} cannot have negative strides {tuple(out.stride())}")
        if d > 1 and s == 0:
            raise ValueError(f"{name} cannot have zero stride along non-singleton dim")
    D = out.shape[-1]
    if out.ndim == 2:
        if D > 1 and out.stride(1) != 1:
            raise ValueError(f"{name} must have unit inner stride, got {tuple(out.stride())}")
        if out.shape[0] > 1 and out.stride(0) < D:
            raise ValueError(f"{name} has overlapping rows (stride {out.stride(0)} < {D})")
        eff_stride = D if out.shape[0] <= 1 else out.stride(0)
        return out, eff_stride
    if not out.is_contiguous():
        raise ValueError(
            f"{name} of rank {out.ndim} must be contiguous for output write, "
            f"got strides {tuple(out.stride())}"
        )
    return out, D


def _validate_out_scale(
    out_scale: torch.Tensor,
    expected_shape: Tuple[int, ...],
    expected_device: torch.device,
) -> torch.Tensor:
    if not out_scale.is_cuda or out_scale.device != expected_device:
        raise ValueError(f"out_scale must be on device {expected_device}, got {out_scale.device}")
    if out_scale.dtype != torch.float32:
        raise TypeError(f"out_scale must have dtype float32, got {out_scale.dtype}")
    if tuple(out_scale.shape) != tuple(expected_shape):
        raise ValueError(
            f"out_scale shape {tuple(out_scale.shape)} != expected {tuple(expected_shape)}"
        )
    if out_scale.is_neg():
        raise ValueError("out_scale cannot be a negated view")
    if out_scale.numel() > 1 and not out_scale.is_contiguous():
        raise ValueError("out_scale must be contiguous")
    return out_scale


def _prepare_1d_fp32(
    t: Optional[torch.Tensor],
    name: str,
    expected_len: int,
    expected_device: torch.device,
    *,
    validate_positive_finite: bool = False,
) -> Optional[torch.Tensor]:
    if t is None:
        return None
    if not t.is_cuda or t.device != expected_device:
        raise ValueError(f"{name} must be on device {expected_device}, got {t.device}")
    if t.ndim != 1 or t.shape[0] != expected_len:
        raise ValueError(f"{name} must have shape ({expected_len},), got {tuple(t.shape)}")
    t = t.resolve_neg()
    if t.dtype != torch.float32:
        t = t.to(torch.float32)
    if not t.is_contiguous():
        t = t.contiguous()
    if validate_positive_finite and t.numel() > 0:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Cannot run synchronous {name} host validation during CUDA Graph capture")
        if not bool((torch.isfinite(t) & (t > 0)).all().item()):
            raise ValueError(f"{name} entries must be strictly positive and finite")
    return t


# ============================================================================
# Kernel 1: fused_dynamic_quant_int8
# ============================================================================
def fused_dynamic_quant_int8(
    x: torch.Tensor,
    *,
    inv_smooth_scale: Optional[torch.Tensor] = None,
    validate_scale: bool = False,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass per-row (per-token) symmetric dynamic INT8 quantization.

    Computes for each row along the last dimension ``K > 0``:
      ``x_eff = x * inv_smooth_scale`` (if provided)
      ``row_scale = max(absmax(x_eff) / 127.0, 1e-8)`` (FP32)
      ``q = clamp(rintf(x_eff / row_scale), -127, 127).to(int8)``

    Zero CUDA synchronization by default (CUDA Graph & ``set_sync_debug_mode('error')`` safe).
    Invalid ``inv_smooth_scale`` entries (``<= 0`` or ``NaN``/``Inf``) are detected on-device
    and signal ``row_scale = NaN`` identically in eager and CUDA Graph capture; pass
    ``validate_scale=True`` to eagerly validate on host and raise ``ValueError``.
    """
    orig_shape = x.shape
    scale_shape = orig_shape[:-1] if x.ndim > 1 else (1,)
    x_2d, M, K, x_stride_m = _prepare_read_2d_view(x, "x")
    if K <= 0:
        raise ValueError(f"x last dimension K must be > 0, got shape {tuple(orig_shape)}")
    device = x_2d.device
    x_code = _dtype_to_code(x_2d.dtype, allow_fp32=False)
    sm = _prepare_1d_fp32(
        inv_smooth_scale, "inv_smooth_scale", K, device, validate_positive_finite=validate_scale
    )

    if out_q is None:
        q_ret = torch.empty(orig_shape, dtype=torch.int8, device=device)
        q_stride_m = K
    else:
        _, q_stride_m = _validate_out_2d(out_q, "out_q", orig_shape, torch.int8, device)
        q_ret = out_q

    if out_scale is None:
        scale_ret = torch.empty(scale_shape, dtype=torch.float32, device=device)
    else:
        scale_ret = _validate_out_scale(out_scale, scale_shape, device)

    if out_q is not None or out_scale is not None:
        _check_no_overlap(
            q_ret, "out_q",
            [(x_2d, "x"), (sm, "inv_smooth_scale"), (scale_ret, "out_scale")],
        )
        _check_no_overlap(
            scale_ret, "out_scale",
            [(x_2d, "x"), (sm, "inv_smooth_scale"), (q_ret, "out_q")],
        )

    if M == 0:
        return q_ret, scale_ret

    lib = load_library()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    rc = lib.ppu_int8_dit_dynamic_quant(
        device.index,
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x_2d.data_ptr()),
        x_stride_m,
        ctypes.c_void_p(sm.data_ptr()) if sm is not None else None,
        ctypes.c_void_p(q_ret.data_ptr()),
        q_stride_m,
        ctypes.c_void_p(scale_ret.data_ptr()),
        M,
        K,
        x_code,
    )
    _check_rc(lib, rc, "dynamic_quant")
    return q_ret, scale_ret


# ============================================================================
# Kernel 2: fused_adaln_dynamic_quant_int8
# ============================================================================
def _normalize_cond_tensor(
    t: torch.Tensor, name: str, B: int, S: int, H: int, device: torch.device
) -> Tuple[torch.Tensor, bool]:
    """Normalize AdaLN scale/shift tensor to [B, H] (per_token=False) or [B*S, H] (per_token=True)."""
    if not t.is_cuda or t.device != device:
        raise ValueError(f"{name} must be on device {device}, got {t.device}")
    t = t.resolve_neg()
    if t.shape == (B, S, H):
        return t.contiguous().reshape(B * S, H), True
    if t.shape == (B, 1, H):
        return t.contiguous().reshape(B, H), False
    if t.shape == (B, H):
        return t.contiguous(), False
    if t.shape in ((1, 1, H), (1, H), (H,)):
        t_1h = t.contiguous().reshape(1, H)
        if B == 1:
            return t_1h, False
        return t_1h.expand(B, H).contiguous(), False
    if B == 1 and t.shape == (S, H):
        return t.contiguous(), True
    raise ValueError(
        f"{name} shape {tuple(t.shape)} incompatible with x shape ({B}, {S}, {H}); "
        f"expected [B, H], [B, 1, H], [B, S, H], [1, H], or [H]"
    )


def fused_adaln_dynamic_quant_int8(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    *,
    weight: Optional[torch.Tensor] = None,
    inv_smooth_scale: Optional[torch.Tensor] = None,
    validate_scale: bool = False,
    norm_type: str = "layernorm",
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused LayerNorm/RMSNorm + AdaLN Modulation + Per-Token Dynamic INT8 Quantization.

    Computes in ONE single-pass kernel (zero BF16/FP16 ``[B, S, H]`` intermediate HBM write):
      ``y = (norm(x) * weight) * (1 + scale) + shift``
      ``if inv_smooth_scale: y *= inv_smooth_scale``
      ``row_scale = max(absmax(y) / 127.0, 1e-8)``
      ``q = clamp(rintf(y / row_scale), -127, 127).to(int8)``

    Supports ``x`` of shape ``[B, S, H]`` (or 2D ``[M, H]``) with ``H > 0``, and ``scale``/``shift``
    of shape ``[B, H]``, ``[B, 1, H]``, ``[B, S, H]``, ``[1, H]``, or ``[H]`` in FP16, BF16, or FP32.
    """
    if not x.is_cuda:
        raise ValueError("x must be a CUDA/PPU tensor")
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be 2D [M, H] or 3D [B, S, H], got shape {tuple(x.shape)}")
    if norm_type not in ("layernorm", "rmsnorm"):
        raise ValueError(f"norm_type must be 'layernorm' or 'rmsnorm', got {norm_type!r}")
    if not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise ValueError(f"eps must be finite and non-negative, got {eps}")
    use_rms = 1 if norm_type == "rmsnorm" else 0

    orig_shape = x.shape
    scale_shape = orig_shape[:-1]
    if x.ndim == 2:
        B, S, H = 1, x.shape[0], x.shape[1]
    else:
        B, S, H = x.shape
    if H <= 0:
        raise ValueError(f"x last dimension H must be > 0, got shape {tuple(orig_shape)}")

    x_2d, M, _, x_stride_m = _prepare_read_2d_view(x, "x")
    device = x_2d.device
    x_code = _dtype_to_code(x_2d.dtype, allow_fp32=False)

    sc, sc_pt = _normalize_cond_tensor(scale, "scale", B, S, H, device)
    sh, sh_pt = _normalize_cond_tensor(shift, "shift", B, S, H, device)
    per_token_cond = sc_pt or sh_pt
    if per_token_cond:
        if not sc_pt:
            sc = sc.unsqueeze(1).expand(B, S, H).contiguous().reshape(B * S, H)
        if not sh_pt:
            sh = sh.unsqueeze(1).expand(B, S, H).contiguous().reshape(B * S, H)

    wt: Optional[torch.Tensor] = None
    if weight is not None:
        if not weight.is_cuda or weight.device != device:
            raise ValueError(f"weight must be on device {device}, got {weight.device}")
        if weight.ndim != 1 or weight.shape[0] != H:
            raise ValueError(f"weight must have shape ({H},), got {tuple(weight.shape)}")
        wt = weight.resolve_neg().contiguous()

    cond_dtypes = [sc.dtype, sh.dtype] + ([wt.dtype] if wt is not None else [])
    for dt in cond_dtypes:
        _dtype_to_code(dt, allow_fp32=True)
    if len(set(cond_dtypes)) == 1:
        cond_dtype = cond_dtypes[0]
    else:
        cond_dtype = torch.float32
        sc = sc.to(torch.float32)
        sh = sh.to(torch.float32)
        if wt is not None:
            wt = wt.to(torch.float32)
    cond_code = _dtype_to_code(cond_dtype, allow_fp32=True)

    sm = _prepare_1d_fp32(
        inv_smooth_scale, "inv_smooth_scale", H, device, validate_positive_finite=validate_scale
    )

    if out_q is None:
        q_ret = torch.empty(orig_shape, dtype=torch.int8, device=device)
        q_stride_m = H
    else:
        _, q_stride_m = _validate_out_2d(out_q, "out_q", orig_shape, torch.int8, device)
        q_ret = out_q

    if out_scale is None:
        scale_ret = torch.empty(scale_shape, dtype=torch.float32, device=device)
    else:
        scale_ret = _validate_out_scale(out_scale, scale_shape, device)

    if out_q is not None or out_scale is not None:
        inputs_check = [
            (x_2d, "x"), (sc, "scale"), (sh, "shift"), (wt, "weight"), (sm, "inv_smooth_scale")
        ]
        _check_no_overlap(q_ret, "out_q", inputs_check + [(scale_ret, "out_scale")])
        _check_no_overlap(scale_ret, "out_scale", inputs_check + [(q_ret, "out_q")])

    if M == 0:
        return q_ret, scale_ret

    lib = load_library()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    rc = lib.ppu_int8_dit_adaln_dynamic_quant(
        device.index,
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x_2d.data_ptr()),
        x_stride_m,
        ctypes.c_void_p(sc.data_ptr()),
        ctypes.c_void_p(sh.data_ptr()),
        ctypes.c_void_p(wt.data_ptr()) if wt is not None else None,
        ctypes.c_void_p(sm.data_ptr()) if sm is not None else None,
        ctypes.c_void_p(q_ret.data_ptr()),
        q_stride_m,
        ctypes.c_void_p(scale_ret.data_ptr()),
        B,
        S,
        H,
        int(per_token_cond),
        use_rms,
        float(eps),
        x_code,
        cond_code,
    )
    _check_rc(lib, rc, "adaln_dynamic_quant")
    return q_ret, scale_ret


# ============================================================================
# Kernel 3: fused_int32_dequant_epilogue
# ============================================================================
def _is_pytorch_broadcastable_to(src_shape: Tuple[int, ...], dst_shape: Tuple[int, ...]) -> bool:
    if len(src_shape) > len(dst_shape):
        return False
    offset = len(dst_shape) - len(src_shape)
    for i, s in enumerate(src_shape):
        d = dst_shape[offset + i]
        if s != d and s != 1:
            return False
    return True


def _normalize_gate_tensor(
    gate: torch.Tensor,
    orig_shape: Tuple[int, ...],
    M: int,
    N: int,
    device: torch.device,
) -> Tuple[torch.Tensor, int, int, int]:
    """Normalize gate tensor with exact PyTorch broadcasting semantics (+ unambiguous DiT [B, N] on [B, S, N])."""
    if not gate.is_cuda or gate.device != device:
        raise ValueError(f"gate must be on device {device}, got {gate.device}")
    gate = gate.resolve_neg()
    gate_code = _dtype_to_code(gate.dtype, allow_fp32=True)
    g_shape = tuple(gate.shape)
    o_shape = tuple(orig_shape)

    # 0-D scalar gate broadcasts cleanly across all rows & columns
    if gate.ndim == 0:
        return gate.reshape(1, 1).expand(1, N).contiguous(), gate_code, 0, max(M, 1)

    # 1. Exact PyTorch-broadcastable shapes take strict precedence (e.g., [3, N] on [2, 3, N] -> [1, 3, N])!
    if _is_pytorch_broadcastable_to(g_shape, o_shape):
        # Exact per-element match
        if g_shape == o_shape:
            return gate.contiguous().reshape(M, N), gate_code, 1, 1
        # Single-row channel broadcast: (N,), (1, N), (1, ..., 1, N)
        if len(g_shape) >= 1 and g_shape[-1] == N and all(d == 1 for d in g_shape[:-1]):
            return gate.contiguous().reshape(1, N), gate_code, 0, max(M, 1)
        # Native leading-batch broadcast: (*leading, 1, N) matching o_shape[:-2]
        if (
            len(o_shape) >= 3
            and g_shape == (*o_shape[:-2], 1, N)
        ):
            B_eff = math.prod(o_shape[:-2])
            S_eff = o_shape[-2]
            return gate.contiguous().reshape(B_eff, N), gate_code, 0, max(S_eff, 1)
        # Any other PyTorch-broadcastable shape (e.g. [S, N] or [1, S, N] on [B, S, N], or [..., 1]):
        # expand to exact match so semantics are 100% identical to PyTorch broadcasting.
        return gate.expand(o_shape).contiguous().reshape(M, N), gate_code, 1, 1

    # 2. Unambiguous DiT per-batch shorthand [B, N] for 3D [B, S, N] when B != S
    #    (when B == S, case 1 above already applied exact PyTorch [1, S, N] broadcast).
    if len(o_shape) == 3 and g_shape == (o_shape[0], N):
        B, S, _ = o_shape
        return gate.contiguous(), gate_code, 0, max(S, 1)

    raise ValueError(
        f"gate shape {g_shape} incompatible with c_int32 shape {o_shape}"
    )


def fused_int32_dequant_epilogue(
    c_int32: torch.Tensor,
    row_scale: torch.Tensor,
    col_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused INT32 GEMM output dequantization + bias + optional DiT gated residual epilogue.

    Computes in FP64-scaled / FP32-epilogue precision and writes directly to BF16/FP16:
      ``val = float(double(c_int32[m, n]) * (double(row_scale[m]) * double(col_scale[n]))) + (bias[n] if bias else 0)``
      ``out = (residual if residual else 0) + (gate if gate else 1) * val``

    Supports ``c_int32`` of shape ``[*batch, N]`` (int32), ``row_scale`` ``[*batch]`` or ``[M]``
    (fp32), ``col_scale`` ``[N]`` (fp32), optional ``bias`` ``[N]``, optional ``gate``
    (exact PyTorch-broadcastable shapes plus DiT ``[B, N]`` shorthand when ``B != S``), and
    optional ``residual`` matching ``c_int32.shape`` and ``out_dtype``.
    """
    if c_int32.dtype != torch.int32:
        raise TypeError(f"c_int32 must have dtype int32, got {c_int32.dtype}")
    orig_shape = c_int32.shape
    c_2d, M, N, c_stride_m = _prepare_read_2d_view(c_int32, "c_int32")
    device = c_2d.device

    if out_dtype is None:
        if out is not None:
            out_dtype = out.dtype
        elif residual is not None:
            out_dtype = residual.dtype
        else:
            out_dtype = torch.bfloat16
    out_code = _dtype_to_code(out_dtype, allow_fp32=False)

    if not row_scale.is_cuda or row_scale.device != device:
        raise ValueError(f"row_scale must be on device {device}, got {row_scale.device}")
    rs = row_scale.resolve_neg()
    if rs.numel() != M:
        raise ValueError(f"row_scale numel {rs.numel()} != M={M}")
    if rs.dtype != torch.float32:
        rs = rs.to(torch.float32)
    rs = rs.contiguous().reshape(M)

    cs = _prepare_1d_fp32(col_scale, "col_scale", N, device)
    assert cs is not None

    bias_t: Optional[torch.Tensor] = None
    bias_code = PPU_INT8_DIT_DTYPE_FP32
    if bias is not None:
        if not bias.is_cuda or bias.device != device:
            raise ValueError(f"bias must be on device {device}, got {bias.device}")
        if bias.ndim != 1 or bias.shape[0] != N:
            raise ValueError(f"bias must have shape ({N},), got {tuple(bias.shape)}")
        bias_code = _dtype_to_code(bias.dtype, allow_fp32=True)
        bias_t = bias.resolve_neg().contiguous()

    gate_t: Optional[torch.Tensor] = None
    gate_code = PPU_INT8_DIT_DTYPE_FP32
    gate_per_token = 0
    gate_S = 1
    if gate is not None:
        gate_t, gate_code, gate_per_token, gate_S = _normalize_gate_tensor(
            gate, orig_shape, M, N, device
        )

    res_t: Optional[torch.Tensor] = None
    res_stride_m = 0
    if residual is not None:
        if not residual.is_cuda or residual.device != device:
            raise ValueError(f"residual must be on device {device}, got {residual.device}")
        if tuple(residual.shape) != tuple(orig_shape):
            raise ValueError(
                f"residual shape {tuple(residual.shape)} != c_int32 shape {tuple(orig_shape)}"
            )
        if residual.dtype != out_dtype:
            raise TypeError(
                f"residual dtype {residual.dtype} != out_dtype {out_dtype}"
            )
        res_t, _, _, res_stride_m = _prepare_read_2d_view(residual, "residual")

    if out is None:
        out_ret = torch.empty(orig_shape, dtype=out_dtype, device=device)
        out_stride_m = N
    else:
        _, out_stride_m = _validate_out_2d(out, "out", orig_shape, out_dtype, device)
        out_ret = out
        _check_no_overlap(
            out_ret,
            "out",
            [
                (c_2d, "c_int32"),
                (rs, "row_scale"),
                (cs, "col_scale"),
                (bias_t, "bias"),
                (gate_t, "gate"),
                (residual, "residual"),
            ],
            allow_exact_with=residual,
        )

    if M == 0 or N == 0:
        return out_ret

    lib = load_library()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    rc = lib.ppu_int8_dit_dequant_epilogue(
        device.index,
        ctypes.c_void_p(stream),
        ctypes.c_void_p(c_2d.data_ptr()),
        c_stride_m,
        ctypes.c_void_p(rs.data_ptr()),
        ctypes.c_void_p(cs.data_ptr()),
        ctypes.c_void_p(bias_t.data_ptr()) if bias_t is not None else None,
        bias_code,
        ctypes.c_void_p(gate_t.data_ptr()) if gate_t is not None else None,
        gate_code,
        gate_per_token,
        gate_S,
        ctypes.c_void_p(res_t.data_ptr()) if res_t is not None else None,
        res_stride_m,
        ctypes.c_void_p(out_ret.data_ptr()),
        out_stride_m,
        M,
        N,
        out_code,
    )
    _check_rc(lib, rc, "dequant_epilogue")
    return out_ret
