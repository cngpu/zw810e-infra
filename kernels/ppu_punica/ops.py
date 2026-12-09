"""
PyTorch / ctypes bindings for ppu_punica: native PPU-ZW810E (sm_80 / ppu_10)
multi-LoRA BGMV (decode) and SGMV (prefill) fused kernels.

Pure ``extern "C"`` ABI with zero system-package mutation and zero PyTorch C++ ABI
coupling. Supports BF16 & FP16 (plus FP32 intermediate buffers for vLLM parity),
stacked 1/2/3-slice fusion (including asymmetric GQA slices), arbitrary LoRA ranks
and hidden dims, negative-view resolution (``.resolve_neg()``), arbitrary pointer
alignment (including 1-element-shifted views), and base-only ``lora_idx == -1`` skip.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import torch

PPU_PUNICA_DTYPE_FP16 = 0
PPU_PUNICA_DTYPE_BF16 = 1
PPU_PUNICA_DTYPE_FP32 = 2
PPU_PUNICA_MAX_SLICES = 3

_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None

TensorOrSeq = Union[torch.Tensor, Sequence[torch.Tensor]]


def _resolve_compiler() -> Tuple[str, str, str]:
    """
    Resolve compiler matching ``build.sh`` identically:
      1. ``NVCC`` env -> ``/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc`` -> ``nvcc`` in PATH (arch ``sm_80``)
      2. Fallback: ``HGCC`` env -> ``/usr/local/PPU_SDK/bin/hgcc`` -> ``hgcc`` in PATH (arch ``ppu001``)
    """
    nvcc_env = os.environ.get("NVCC", "")
    if nvcc_env:
        return "nvcc", nvcc_env, os.environ.get("ZW810E_CUDA_ARCH", "sm_80")
    ppu_nvcc = Path("/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc")
    if ppu_nvcc.exists() and os.access(ppu_nvcc, os.X_OK):
        return "nvcc", str(ppu_nvcc), os.environ.get("ZW810E_CUDA_ARCH", "sm_80")
    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        return "nvcc", which_nvcc, os.environ.get("ZW810E_CUDA_ARCH", "sm_80")

    hgcc_env = os.environ.get("HGCC", "")
    if hgcc_env and os.access(hgcc_env, os.X_OK):
        return "hgcc", hgcc_env, os.environ.get("ZW810E_PPU_ARCH", "ppu001")
    ppu_hgcc = Path("/usr/local/PPU_SDK/bin/hgcc")
    if ppu_hgcc.exists() and os.access(ppu_hgcc, os.X_OK):
        return "hgcc", str(ppu_hgcc), os.environ.get("ZW810E_PPU_ARCH", "ppu001")
    which_hgcc = shutil.which("hgcc")
    if which_hgcc:
        return "hgcc", which_hgcc, os.environ.get("ZW810E_PPU_ARCH", "ppu001")

    raise RuntimeError(
        "Neither nvcc nor hgcc found. Source /usr/local/PPU_SDK/envsetup.sh or set NVCC/HGCC."
    )


def _get_cache_dir() -> Path:
    default = Path.home() / ".cache" / "zw810e_infra" / "ppu_punica"
    return Path(os.environ.get("ZW810E_PUNICA_CACHE_DIR", str(default)))


def _build_script_env(kind: str, compiler_bin: str, arch: str, cache_dir: Path) -> Dict[str, str]:
    """Build a single canonical environment dict shared identically by ``--print-path`` and compilation."""
    env = os.environ.copy()
    if kind == "nvcc":
        env["NVCC"] = compiler_bin
        env["ZW810E_CUDA_ARCH"] = arch
    else:
        env["HGCC"] = compiler_bin
        env["ZW810E_PPU_ARCH"] = arch
    env["ZW810E_PUNICA_CACHE_DIR"] = str(cache_dir)
    env.setdefault("MAX_JOBS", "2")
    if Path("/usr/local/PPU_SDK/CUDA_SDK/lib64").exists():
        ld_extra = "/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib"
        env["LD_LIBRARY_PATH"] = f"{ld_extra}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def _compute_so_path() -> Tuple[Path, str, str, str]:
    """
    Compute the canonical shared-library path using ``build.sh --print-path`` as the
    sole source of truth so ``build.sh`` and ``ops.py`` can never diverge.
    """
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
            f"Failed to resolve ppu_punica library path via {build_sh} --print-path "
            f"(rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return Path(out_lines[-1]), kind, compiler_bin, arch


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_i32 = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_f32 = ctypes.c_float
    c_vp = ctypes.c_void_p

    lib.ppu_punica_last_error.argtypes = []
    lib.ppu_punica_last_error.restype = ctypes.c_char_p

    lib.ppu_punica_bgmv_shrink.argtypes = [
        c_i32, c_vp,            # device_id, stream
        c_vp, c_i64,            # x, x_stride_m
        c_vp, c_vp, c_vp,       # w_ptrs, w_lora_strides, w_row_strides
        c_vp, c_vp,             # y_ptrs, y_row_strides
        c_vp, c_i32,            # lora_indices, idx_is_int64
        c_i32, c_i32, c_i32, c_i32, c_i32,  # num_slices, M, H, R, num_loras
        c_f32, c_i32, c_i32, c_i32,         # scale, add_inputs, x_dtype, y_dtype
    ]
    lib.ppu_punica_bgmv_shrink.restype = c_i32

    lib.ppu_punica_bgmv_expand.argtypes = [
        c_i32, c_vp,            # device_id, stream
        c_vp, c_vp,             # x_ptrs, x_row_strides
        c_vp, c_vp, c_vp,       # w_ptrs, w_lora_strides, w_row_strides
        c_vp, c_i64, c_i32,     # y, y_stride_m, H_out
        c_vp, c_i32,            # lora_indices, idx_is_int64
        c_i32, c_vp, c_vp,      # num_slices, slice_offsets, slice_sizes
        c_i32, c_i32, c_i32,    # M, R, num_loras
        c_f32, c_i32, c_i32, c_i32, c_i32,  # scale, add_inputs, cast_acc_before_add, x_dtype, w_dtype
    ]
    lib.ppu_punica_bgmv_expand.restype = c_i32

    lib.ppu_punica_sgmv_shrink.argtypes = [
        c_i32, c_vp,            # device_id, stream
        c_vp, c_i64,            # x, x_stride_m
        c_vp, c_vp, c_vp,       # w_ptrs, w_lora_strides, w_row_strides
        c_vp, c_vp,             # y_ptrs, y_row_strides
        c_vp, c_vp, c_vp, c_i32,  # seg_indptr, seg_lens, lora_indices, idx_is_int64
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,  # num_segs, num_slices, M_total, H, R, num_loras
        c_f32, c_i32, c_i32, c_i32,                # scale, add_inputs, x_dtype, y_dtype
    ]
    lib.ppu_punica_sgmv_shrink.restype = c_i32

    lib.ppu_punica_sgmv_expand.argtypes = [
        c_i32, c_vp,            # device_id, stream
        c_vp, c_vp,             # x_ptrs, x_row_strides
        c_vp, c_vp, c_vp,       # w_ptrs, w_lora_strides, w_row_strides
        c_vp, c_i64, c_i32,     # y, y_stride_m, H_out
        c_vp, c_vp, c_vp, c_i32,  # seg_indptr, seg_lens, lora_indices, idx_is_int64
        c_i32, c_i32, c_vp, c_vp,  # num_segs, num_slices, slice_offsets, slice_sizes
        c_i32, c_i32, c_i32,       # M_total, R, num_loras
        c_f32, c_i32, c_i32, c_i32, c_i32,  # scale, add_inputs, cast_acc_before_add, x_dtype, w_dtype
    ]
    lib.ppu_punica_sgmv_expand.restype = c_i32


def load_library() -> ctypes.CDLL:
    """Compile (if needed, with file lock) and load ``libppu_punica_*.so``."""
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
                            f"Failed to compile ppu_punica CUDA library via {build_sh}:\n"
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
        return PPU_PUNICA_DTYPE_FP16
    if dtype == torch.bfloat16:
        return PPU_PUNICA_DTYPE_BF16
    if allow_fp32 and dtype == torch.float32:
        return PPU_PUNICA_DTYPE_FP32
    expected = "float16, bfloat16, or float32" if allow_fp32 else "float16 or bfloat16"
    raise TypeError(f"Unsupported dtype {dtype}; expected {expected}")


def _check_rc(lib: ctypes.CDLL, rc: int, op_name: str) -> None:
    if rc != 0:
        raw = lib.ppu_punica_last_error()
        msg = raw.decode("utf-8", errors="replace") if raw else f"error code {rc}"
        raise RuntimeError(f"ppu_punica.{op_name} failed (rc={rc}): {msg}")


def _prepare_read_2d(t: torch.Tensor, name: str) -> torch.Tensor:
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA/PPU tensor")
    if t.ndim != 2:
        raise ValueError(f"{name} must be 2D [M, D], got shape {tuple(t.shape)}")
    t = t.resolve_neg()
    if t.stride(1) != 1 or t.stride(0) < 0:
        t = t.contiguous()
    return t


def _prepare_weight_3d(w: torch.Tensor, name: str) -> torch.Tensor:
    if not w.is_cuda:
        raise ValueError(f"{name} must be a CUDA/PPU tensor")
    if w.ndim == 4:
        if w.shape[1] != 1:
            raise ValueError(f"4D {name} must have shape [num_loras, 1, rows, cols], got {tuple(w.shape)}")
        w = w.squeeze(1)
    elif w.ndim != 3:
        raise ValueError(f"{name} must be 3D [num_loras, rows, cols] or 4D [num_loras, 1, rows, cols], got {tuple(w.shape)}")
    w = w.resolve_neg()
    if w.stride(2) != 1 or w.stride(1) < 0 or w.stride(0) < 0:
        w = w.contiguous()
    return w


def _validate_write_2d(y: torch.Tensor, name: str, expected_device: torch.device) -> torch.Tensor:
    if not y.is_cuda or y.device != expected_device:
        raise ValueError(f"{name} must be on device {expected_device}, got {y.device}")
    if y.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {tuple(y.shape)}")
    if y.is_neg():
        raise ValueError(f"{name} cannot be a negated view for in-place write")
    if y.stride(1) != 1 or y.stride(0) < 0:
        raise ValueError(
            f"{name} must have unit inner stride and non-negative row stride for in-place write, "
            f"got strides {tuple(y.stride())}"
        )
    if (y.shape[0] > 1 and y.stride(0) == 0) or (y.shape[1] > 1 and y.stride(1) == 0):
        raise ValueError(
            f"{name} cannot have zero stride along a non-singleton dimension "
            f"(shape={tuple(y.shape)}, strides={tuple(y.stride())})"
        )
    if y.shape[0] > 1 and y.stride(0) < y.shape[1]:
        raise ValueError(
            f"{name} has overlapping rows (row stride {y.stride(0)} < row width {y.shape[1]})"
        )
    return y


def _check_disjoint_2d_slices(
    ptrs: Sequence[int],
    row_strides: Sequence[int],
    M: int,
    R: int,
    elem_size: int,
) -> None:
    """
    Reject aliased / overlapping storage across multi-slice shrink output tensors
    while allowing genuinely disjoint strided views (even with differing row strides
    whose outer bounding boxes intersect).
    """
    if len(ptrs) <= 1 or M == 0 or R == 0:
        return
    row_bytes = R * elem_size
    spans = []
    for idx, (ptr, rs) in enumerate(zip(ptrs, row_strides)):
        rs_bytes = rs * elem_size
        end_byte = ptr + ((M - 1) * rs_bytes + row_bytes)
        spans.append((ptr, end_byte, rs_bytes, idx))
    spans.sort(key=lambda item: item[0])

    for i in range(len(spans)):
        sa, ea, rsa, idx_a = spans[i]
        for j in range(i + 1, len(spans)):
            sb, eb, rsb, idx_b = spans[j]
            if sb >= ea:
                break
            # Fast O(1) proof for cleanly interleaved disjoint columns with identical row stride
            if rsa == rsb and rsa > 0 and row_bytes <= rsa:
                delta = sb - sa
                in_row = delta % rsa
                if in_row >= row_bytes and (rsa - in_row) >= row_bytes:
                    continue
                raise ValueError(
                    f"Aliased/overlapping shrink output slices detected between slice {idx_a} and slice {idx_b}"
                )
            # Exact element-level sweep over per-row intervals [row_start, row_start + row_bytes)
            # for slices with differing row strides whose bounding boxes overlap.
            if M <= 4096:
                intervals = []
                for m in range(M):
                    intervals.append((sa + m * rsa, sa + m * rsa + row_bytes))
                    intervals.append((sb + m * rsb, sb + m * rsb + row_bytes))
                intervals.sort(key=lambda iv: iv[0])
                for k in range(len(intervals) - 1):
                    if intervals[k][1] > intervals[k + 1][0]:
                        raise ValueError(
                            f"Aliased/overlapping shrink output slices detected between slice {idx_a} and slice {idx_b}"
                        )
            else:
                # Vectorized int64 offset sweep strictly on CPU (CUDA-graph-safe even under
                # torch.set_default_device("cuda")!).
                base = min(sa, sb)
                rows = torch.arange(M, dtype=torch.int64, device="cpu")
                starts = torch.cat(((sa - base) + rows * rsa, (sb - base) + rows * rsb))
                starts_sorted, _ = torch.sort(starts)
                if bool((starts_sorted[1:] < (starts_sorted[:-1] + row_bytes)).any().item()):
                    raise ValueError(
                        f"Aliased/overlapping shrink output slices detected between slice {idx_a} and slice {idx_b}"
                    )


def _prepare_index_1d(
    idx: torch.Tensor, name: str, expected_device: torch.device, expected_len: Optional[int] = None
) -> Tuple[torch.Tensor, int]:
    if not idx.is_cuda or idx.device != expected_device:
        raise ValueError(f"{name} must be on device {expected_device}, got {idx.device}")
    if idx.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {tuple(idx.shape)}")
    if idx.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} must have dtype int32 or int64, got {idx.dtype}")
    if expected_len is not None and idx.shape[0] != expected_len:
        raise ValueError(f"{name} length {idx.shape[0]} != expected {expected_len}")
    idx = idx.resolve_neg()
    if not idx.is_contiguous():
        idx = idx.contiguous()
    return idx, (1 if idx.dtype == torch.int64 else 0)


def _check_lora_indices_bounds(
    lora_indices: torch.Tensor, num_loras: int, validate_indices: bool
) -> None:
    if not validate_indices or lora_indices.numel() == 0:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    invalid = ((lora_indices < -1) | (lora_indices >= num_loras)).any().item()
    if invalid:
        lo = int(lora_indices.min().item())
        hi = int(lora_indices.max().item())
        raise ValueError(
            f"lora_indices out of range: got min={lo}, max={hi}; "
            f"expected values in [-1, {num_loras - 1}]"
        )


def _check_seg_bounds(
    seg_indptr: torch.Tensor,
    seg_lens: Optional[torch.Tensor],
    num_segs: int,
    M_total: int,
    validate_indices: bool,
) -> None:
    if not validate_indices:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    if seg_lens is None:
        if seg_indptr.numel() == 0:
            return
        # Always validate in int64 so no int32 wraparound or narrowing can hide OOB offsets.
        ind64 = seg_indptr if seg_indptr.dtype == torch.int64 else seg_indptr.to(torch.int64)
        bad_start = (ind64[0] < 0).item()
        bad_end = (ind64[-1] > M_total).item()
        bad_mono = (ind64[1:] < ind64[:-1]).any().item() if num_segs > 0 else False
        if bad_start or bad_end or bad_mono:
            raise ValueError(
                f"seg_indptr must be monotonic in [0, {M_total}], got {ind64.tolist()}"
            )
    else:
        if num_segs == 0:
            return
        # Overflow-proof bounds check in int64: NEVER compute start + len before proving
        # 0 <= start <= M_total and 0 <= len <= M_total - start!
        starts64 = seg_indptr if seg_indptr.dtype == torch.int64 else seg_indptr.to(torch.int64)
        lens64 = seg_lens if seg_lens.dtype == torch.int64 else seg_lens.to(torch.int64)
        bad = (
            (starts64 < 0).any().item()
            or (lens64 < 0).any().item()
            or (starts64 > M_total).any().item()
            or (lens64 > (M_total - starts64)).any().item()
        )
        if bad:
            raise ValueError(f"seg_starts/seg_lens out of bounds for M_total={M_total}")
        ends64 = starts64 + lens64
        active_mask = lens64 > 0
        if int(active_mask.sum().item()) > 1:
            s_act = starts64[active_mask]
            e_act = ends64[active_mask]
            order = torch.argsort(s_act)
            if (e_act[order][:-1] > s_act[order][1:]).any().item():
                raise ValueError("Overlapping segments detected in seg_starts/seg_lens")


def _normalize_shrink_slices(
    lora_a: TensorOrSeq,
    y: Optional[TensorOrSeq],
    M: int,
    H: int,
    x_dtype: torch.dtype,
    device: torch.device,
) -> Tuple[
    list[torch.Tensor],
    list[int],
    list[int],
    torch.dtype,
    Union[torch.Tensor, Tuple[torch.Tensor, ...]],
    int,
    int,
]:
    is_single = isinstance(lora_a, torch.Tensor)
    w_list_raw = [lora_a] if is_single else list(lora_a)
    num_slices = len(w_list_raw)
    if num_slices < 1 or num_slices > PPU_PUNICA_MAX_SLICES:
        raise ValueError(f"num_slices must be in [1, {PPU_PUNICA_MAX_SLICES}], got {num_slices}")

    w_list = [_prepare_weight_3d(w, f"lora_a[{i}]") for i, w in enumerate(w_list_raw)]
    num_loras, R, H_w = w_list[0].shape
    if H_w != H:
        raise ValueError(f"lora_a[0] hidden dim {H_w} != x hidden dim {H}")
    for i, w in enumerate(w_list):
        if w.device != device:
            raise ValueError(f"lora_a[{i}] must be on {device}, got {w.device}")
        if w.dtype != x_dtype:
            raise TypeError(f"lora_a[{i}] dtype {w.dtype} != x dtype {x_dtype}")
        if w.shape != (num_loras, R, H):
            raise ValueError(
                f"All lora_a slices must share shape {(num_loras, R, H)}, got {tuple(w.shape)} at slice {i}"
            )

    if y is None:
        if is_single:
            y_ret: Union[torch.Tensor, Tuple[torch.Tensor, ...]] = torch.zeros(
                (M, R), dtype=x_dtype, device=device
            )
            y_ptrs = [y_ret.data_ptr()]
            y_rstrides = [y_ret.stride(0)]
        else:
            y_ret = torch.zeros((num_slices, M, R), dtype=x_dtype, device=device)
            base_ptr = y_ret.data_ptr()
            s0_bytes = y_ret.stride(0) * y_ret.element_size()
            r_stride = y_ret.stride(1)
            y_ptrs = [base_ptr + i * s0_bytes for i in range(num_slices)]
            y_rstrides = [r_stride] * num_slices
        y_dtype = x_dtype
    elif isinstance(y, torch.Tensor):
        if is_single and y.ndim == 2:
            y_v = _validate_write_2d(y, "y", device)
            if y_v.shape != (M, R):
                raise ValueError(f"y shape {tuple(y_v.shape)} != expected {(M, R)}")
            y_ptrs = [y_v.data_ptr()]
            y_rstrides = [y_v.stride(0)]
            y_dtype = y_v.dtype
            y_ret = y
        elif y.ndim == 3 and y.shape[0] == num_slices:
            if not y.is_cuda or y.device != device:
                raise ValueError(f"y must be on device {device}, got {y.device}")
            if y.is_neg():
                raise ValueError("y cannot be a negated view for in-place write")
            if y.shape[1] != M or y.shape[2] != R:
                raise ValueError(f"y shape {tuple(y.shape)} != expected {(num_slices, M, R)}")
            if y.stride(2) != 1 or y.stride(1) < 0 or y.stride(0) < 0:
                raise ValueError(f"y invalid strides {tuple(y.stride())} for in-place write")
            if (
                (y.shape[0] > 1 and y.stride(0) == 0)
                or (y.shape[1] > 1 and y.stride(1) == 0)
                or (y.shape[2] > 1 and y.stride(2) == 0)
            ):
                raise ValueError(
                    f"y cannot have zero stride along a non-singleton dimension "
                    f"(shape={tuple(y.shape)}, strides={tuple(y.stride())})"
                )
            if y.shape[1] > 1 and y.stride(1) < R:
                raise ValueError(
                    f"y has overlapping rows (row stride {y.stride(1)} < row width {R})"
                )
            base_ptr = y.data_ptr()
            s0_bytes = y.stride(0) * y.element_size()
            r_stride = y.stride(1)
            y_ptrs = [base_ptr + i * s0_bytes for i in range(num_slices)]
            y_rstrides = [r_stride] * num_slices
            _check_disjoint_2d_slices(y_ptrs, y_rstrides, M, R, y.element_size())
            y_dtype = y.dtype
            y_ret = y
        else:
            raise ValueError(
                f"y shape {tuple(y.shape)} incompatible with num_slices={num_slices}, M={M}, R={R}"
            )
    else:
        y_seq = list(y)
        if len(y_seq) != num_slices:
            raise ValueError(f"len(y)={len(y_seq)} != num_slices={num_slices}")
        y_list = [_validate_write_2d(yi, f"y[{i}]", device) for i, yi in enumerate(y_seq)]
        y_dtype = y_list[0].dtype
        for i, yi in enumerate(y_list):
            if yi.shape != (M, R):
                raise ValueError(f"y[{i}] shape {tuple(yi.shape)} != expected {(M, R)}")
            if yi.dtype != y_dtype:
                raise TypeError(f"All y slices must have matching dtype {y_dtype}, got {yi.dtype} at slice {i}")
        y_ptrs = [yi.data_ptr() for yi in y_list]
        y_rstrides = [yi.stride(0) for yi in y_list]
        _check_disjoint_2d_slices(y_ptrs, y_rstrides, M, R, y_list[0].element_size())
        y_ret = tuple(y_list)

    return w_list, y_ptrs, y_rstrides, y_dtype, y_ret, num_loras, R


def _normalize_expand_slices(
    x: TensorOrSeq,
    lora_b: TensorOrSeq,
    y: torch.Tensor,
    slice_offset: Union[int, Sequence[int]],
    slice_size: Optional[Union[int, Sequence[int]]],
) -> Tuple[
    list[torch.Tensor],
    list[int],
    list[int],
    torch.dtype,
    list[torch.Tensor],
    torch.Tensor,
    list[int],
    list[int],
    int,
    int,
    int,
]:
    is_single_w = isinstance(lora_b, torch.Tensor)
    w_list_raw = [lora_b] if is_single_w else list(lora_b)
    num_slices = len(w_list_raw)
    if num_slices < 1 or num_slices > PPU_PUNICA_MAX_SLICES:
        raise ValueError(f"num_slices must be in [1, {PPU_PUNICA_MAX_SLICES}], got {num_slices}")

    w_list = [_prepare_weight_3d(wi, f"lora_b[{i}]") for i, wi in enumerate(w_list_raw)]
    device = w_list[0].device
    w_dtype = w_list[0].dtype
    num_loras = w_list[0].shape[0]
    R = w_list[0].shape[2]

    x_keepalive: list[torch.Tensor] = []
    if isinstance(x, torch.Tensor):
        if not x.is_cuda or x.device != device:
            raise ValueError(f"x must be on device {device}, got {x.device}")
        x = x.resolve_neg()
        if is_single_w and x.ndim == 2:
            if x.stride(1) != 1 or x.stride(0) < 0:
                x = x.contiguous()
            M, x_R = x.shape
            x_ptrs = [x.data_ptr()]
            x_rstrides = [x.stride(0)]
            x_dtype = x.dtype
            x_keepalive = [x]
        elif x.ndim == 3 and x.shape[0] == num_slices:
            if x.stride(2) != 1 or x.stride(1) < 0 or x.stride(0) < 0:
                x = x.contiguous()
            M, x_R = x.shape[1], x.shape[2]
            base_ptr = x.data_ptr()
            s0_bytes = x.stride(0) * x.element_size()
            r_stride = x.stride(1)
            x_ptrs = [base_ptr + i * s0_bytes for i in range(num_slices)]
            x_rstrides = [r_stride] * num_slices
            x_dtype = x.dtype
            x_keepalive = [x]
        else:
            raise ValueError(f"x shape {tuple(x.shape)} incompatible with num_slices={num_slices}")
        if x_R != R:
            raise ValueError(f"x rank {x_R} != lora_b rank {R}")
    else:
        x_list_raw = list(x)
        if len(x_list_raw) != num_slices:
            raise ValueError(f"len(x)={len(x_list_raw)} != num_slices={num_slices}")
        x_keepalive = [_prepare_read_2d(xi, f"x[{i}]") for i, xi in enumerate(x_list_raw)]
        M, x_R = x_keepalive[0].shape
        x_dtype = x_keepalive[0].dtype
        if x_R != R:
            raise ValueError(f"x[0] rank {x_R} != lora_b rank {R}")
        for i, xi in enumerate(x_keepalive):
            if xi.device != device:
                raise ValueError(f"x[{i}] must reside on {device}")
            if xi.shape != (M, R):
                raise ValueError(f"x[{i}] shape {tuple(xi.shape)} != {(M, R)}")
            if xi.dtype != x_dtype:
                raise TypeError(f"x[{i}] dtype {xi.dtype} != {x_dtype}")
        x_ptrs = [xi.data_ptr() for xi in x_keepalive]
        x_rstrides = [xi.stride(0) for xi in x_keepalive]

    for i in range(num_slices):
        if w_list[i].device != device:
            raise ValueError(f"lora_b[{i}] must reside on {device}")
        if w_list[i].dtype != w_dtype:
            raise TypeError(f"lora_b[{i}] dtype {w_list[i].dtype} != {w_dtype}")
        if w_list[i].shape[0] != num_loras or w_list[i].shape[2] != R:
            raise ValueError(
                f"lora_b[{i}] shape {tuple(w_list[i].shape)} incompatible with num_loras={num_loras}, R={R}"
            )

    y = _validate_write_2d(y, "y", device)
    if y.shape[0] != M:
        raise ValueError(f"y batch dim {y.shape[0]} != M={M}")
    if y.dtype != w_dtype:
        raise TypeError(f"y dtype {y.dtype} != lora_b dtype {w_dtype}")
    H_out = y.shape[1]

    if slice_size is None:
        sizes = [w.shape[1] for w in w_list]
    elif isinstance(slice_size, int):
        if num_slices != 1:
            raise ValueError("scalar slice_size requires single slice")
        sizes = [int(slice_size)]
    else:
        sizes = [int(s) for s in slice_size]
        if len(sizes) != num_slices:
            raise ValueError(f"len(slice_size)={len(sizes)} != num_slices={num_slices}")

    for i, (sz, w) in enumerate(zip(sizes, w_list)):
        if sz <= 0 or sz > w.shape[1]:
            raise ValueError(f"slice_size[{i}]={sz} invalid for lora_b[{i}] height {w.shape[1]}")

    if isinstance(slice_offset, int):
        offsets = []
        cur = int(slice_offset)
        for sz in sizes:
            offsets.append(cur)
            cur += sz
    else:
        offsets = [int(o) for o in slice_offset]
        if len(offsets) != num_slices:
            raise ValueError(f"len(slice_offset)={len(offsets)} != num_slices={num_slices}")

    for i, (off, sz) in enumerate(zip(offsets, sizes)):
        if off < 0 or off + sz > H_out:
            raise ValueError(
                f"slice {i} [{off}, {off + sz}) out of bounds for y hidden dim {H_out}"
            )

    if num_slices > 1:
        intervals = sorted((off, off + sz, i) for i, (off, sz) in enumerate(zip(offsets, sizes)))
        for k in range(len(intervals) - 1):
            s0, e0, i0 = intervals[k]
            s1, e1, i1 = intervals[k + 1]
            if e0 > s1:
                raise ValueError(
                    f"Overlapping output slice intervals: slice {i0} [{s0}, {e0}) "
                    f"overlaps slice {i1} [{s1}, {e1})"
                )

    return x_keepalive, x_ptrs, x_rstrides, x_dtype, w_list, y, offsets, sizes, M, R, num_loras


_PTR3 = ctypes.c_void_p * PPU_PUNICA_MAX_SLICES
_I64_3 = ctypes.c_int64 * PPU_PUNICA_MAX_SLICES
_I32_3 = ctypes.c_int * PPU_PUNICA_MAX_SLICES


def _pack_ptrs_i64(ptrs: Sequence[int]) -> ctypes.Array:
    arr = _PTR3()
    for i, p in enumerate(ptrs):
        arr[i] = p
    return arr


def _pack_i64(vals: Sequence[int]) -> ctypes.Array:
    arr = _I64_3()
    for i, v in enumerate(vals):
        arr[i] = int(v)
    return arr


def _pack_i32(vals: Sequence[int]) -> ctypes.Array:
    arr = _I32_3()
    for i, v in enumerate(vals):
        arr[i] = int(v)
    return arr


# ============================================================================
# Public API: Decode BGMV
# ============================================================================
def bgmv_shrink(
    x: torch.Tensor,
    lora_a: TensorOrSeq,
    y: Optional[TensorOrSeq],
    lora_indices: torch.Tensor,
    scale: float = 1.0,
    *,
    add_inputs: bool = False,
    validate_indices: bool = True,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """
    Fused decode multi-LoRA shrink (supports 1, 2, or 3 stacked slices in one kernel launch):
      ``y[s][t, :] = (y[s][t, :] if add_inputs else 0) + scale * (x[t, :] @ lora_a[s][lora_indices[t]]^T)``

    Tokens with ``lora_indices[t] == -1`` are skipped, leaving ``y`` bit-exact untouched.
    """
    x = _prepare_read_2d(x, "x")
    M, H = x.shape
    device = x.device
    x_code = _dtype_to_code(x.dtype, allow_fp32=False)

    w_list, y_ptrs_raw, y_rstrides_raw, y_dtype, y_ret, num_loras, R = _normalize_shrink_slices(
        lora_a, y, M, H, x.dtype, device
    )
    y_code = _dtype_to_code(y_dtype, allow_fp32=True)
    idx, idx_is_int64 = _prepare_index_1d(lora_indices, "lora_indices", device, expected_len=M)
    _check_lora_indices_bounds(idx, num_loras, validate_indices)

    if M == 0:
        return y_ret

    num_slices = len(w_list)
    w_ptrs = _pack_ptrs_i64([w.data_ptr() for w in w_list])
    w_lstrides = _pack_i64([w.stride(0) for w in w_list])
    w_rstrides = _pack_i64([w.stride(1) for w in w_list])
    y_ptrs = _pack_ptrs_i64(y_ptrs_raw)
    y_rstrides = _pack_i64(y_rstrides_raw)

    lib = load_library()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    rc = lib.ppu_punica_bgmv_shrink(
        device.index,
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x.data_ptr()),
        x.stride(0),
        ctypes.byref(w_ptrs),
        ctypes.byref(w_lstrides),
        ctypes.byref(w_rstrides),
        ctypes.byref(y_ptrs),
        ctypes.byref(y_rstrides),
        ctypes.c_void_p(idx.data_ptr()),
        idx_is_int64,
        num_slices,
        M,
        H,
        R,
        num_loras,
        float(scale),
        int(bool(add_inputs)),
        x_code,
        y_code,
    )
    _check_rc(lib, rc, "bgmv_shrink")
    return y_ret


def bgmv_expand_slice(
    x: TensorOrSeq,
    lora_b: TensorOrSeq,
    y: torch.Tensor,
    lora_indices: torch.Tensor,
    slice_offset: Union[int, Sequence[int]] = 0,
    slice_size: Optional[Union[int, Sequence[int]]] = None,
    scale: float = 1.0,
    *,
    add_inputs: bool = True,
    cast_acc_before_add: bool = False,
    validate_indices: bool = True,
) -> torch.Tensor:
    """
    Fused decode multi-LoRA expand with per-slice offsets & widths (supports 1/2/3 slices,
    including asymmetric GQA widths in a single kernel launch):
      ``y[t, off_s : off_s + sz_s] = (y[...] if add_inputs else 0) + scale * (x[s][t, :] @ lora_b[s][l]^T)``

    Accumulates and applies ``add_inputs`` in FP32 before rounding to BF16/FP16.
    Tokens with ``lora_indices[t] == -1`` are skipped, leaving ``y`` bit-exact untouched.
    """
    _x_keep, x_ptrs_raw, x_rstrides_raw, x_dtype, w_list, y, offsets, sizes, M, R, num_loras = _normalize_expand_slices(
        x, lora_b, y, slice_offset, slice_size
    )
    device = y.device
    x_code = _dtype_to_code(x_dtype, allow_fp32=True)
    w_code = _dtype_to_code(w_list[0].dtype, allow_fp32=False)
    idx, idx_is_int64 = _prepare_index_1d(lora_indices, "lora_indices", device, expected_len=M)
    _check_lora_indices_bounds(idx, num_loras, validate_indices)

    if M == 0:
        return y

    num_slices = len(w_list)
    x_ptrs = _pack_ptrs_i64(x_ptrs_raw)
    x_rstrides = _pack_i64(x_rstrides_raw)
    w_ptrs = _pack_ptrs_i64([wi.data_ptr() for wi in w_list])
    w_lstrides = _pack_i64([wi.stride(0) for wi in w_list])
    w_rstrides = _pack_i64([wi.stride(1) for wi in w_list])
    c_offsets = _pack_i32(offsets)
    c_sizes = _pack_i32(sizes)

    lib = load_library()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    rc = lib.ppu_punica_bgmv_expand(
        device.index,
        ctypes.c_void_p(stream),
        ctypes.byref(x_ptrs),
        ctypes.byref(x_rstrides),
        ctypes.byref(w_ptrs),
        ctypes.byref(w_lstrides),
        ctypes.byref(w_rstrides),
        ctypes.c_void_p(y.data_ptr()),
        y.stride(0),
        y.shape[1],
        ctypes.c_void_p(idx.data_ptr()),
        idx_is_int64,
        num_slices,
        ctypes.byref(c_offsets),
        ctypes.byref(c_sizes),
        M,
        R,
        num_loras,
        float(scale),
        int(bool(add_inputs)),
        int(bool(cast_acc_before_add)),
        x_code,
        w_code,
    )
    _check_rc(lib, rc, "bgmv_expand")
    return y


def bgmv_expand(
    x: TensorOrSeq,
    lora_b: TensorOrSeq,
    y: torch.Tensor,
    lora_indices: torch.Tensor,
    scale: float = 1.0,
    *,
    add_inputs: bool = True,
    cast_acc_before_add: bool = False,
    validate_indices: bool = True,
) -> torch.Tensor:
    """
    Decode multi-LoRA expand starting at offset 0 (single or contiguous stacked slices).
    """
    return bgmv_expand_slice(
        x,
        lora_b,
        y,
        lora_indices,
        slice_offset=0,
        slice_size=None,
        scale=scale,
        add_inputs=add_inputs,
        cast_acc_before_add=cast_acc_before_add,
        validate_indices=validate_indices,
    )


# ============================================================================
# Public API: Prefill SGMV
# ============================================================================
def sgmv_shrink(
    x: torch.Tensor,
    lora_a: TensorOrSeq,
    y: Optional[TensorOrSeq],
    seg_indptr: torch.Tensor,
    lora_indices: torch.Tensor,
    scale: float = 1.0,
    *,
    add_inputs: bool = False,
    seg_lens: Optional[torch.Tensor] = None,
    validate_indices: bool = True,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """
    Prefill segmented multi-LoRA shrink (Tensor Core ``mma.sync.m16n8k16``, fused 1/2/3 slices).

    ``seg_indptr`` has shape ``[num_segs + 1]`` (when ``seg_lens is None``) or
    ``[num_segs]`` start offsets paired with ``seg_lens [num_segs]`` (vLLM prefill metadata).
    Segments with ``lora_indices[g] == -1`` or length 0 are skipped cleanly.
    """
    x = _prepare_read_2d(x, "x")
    M_total, H = x.shape
    device = x.device
    x_code = _dtype_to_code(x.dtype, allow_fp32=False)

    w_list, y_ptrs_raw, y_rstrides_raw, y_dtype, y_ret, num_loras, R = _normalize_shrink_slices(
        lora_a, y, M_total, H, x.dtype, device
    )
    y_code = _dtype_to_code(y_dtype, allow_fp32=True)

    lora_idx, idx_is_int64 = _prepare_index_1d(lora_indices, "lora_indices", device)
    num_segs = lora_idx.shape[0]
    expected_indptr_len = num_segs if seg_lens is not None else (num_segs + 1)
    indptr, indptr_is_64 = _prepare_index_1d(
        seg_indptr, "seg_indptr", device, expected_len=expected_indptr_len
    )
    lens_t: Optional[torch.Tensor] = None
    lens_is_64 = 0
    if seg_lens is not None:
        lens_t, lens_is_64 = _prepare_index_1d(seg_lens, "seg_lens", device, expected_len=num_segs)

    # Validate bounds in int64 BEFORE any dtype promotion (and NEVER narrow int64 -> int32!).
    _check_lora_indices_bounds(lora_idx, num_loras, validate_indices)
    _check_seg_bounds(indptr, lens_t, num_segs, M_total, validate_indices)

    use_int64 = 1 if (idx_is_int64 or indptr_is_64 or lens_is_64) else 0
    if use_int64:
        if not idx_is_int64:
            lora_idx = lora_idx.to(torch.int64)
        if not indptr_is_64:
            indptr = indptr.to(torch.int64)
        if lens_t is not None and not lens_is_64:
            lens_t = lens_t.to(torch.int64)
    idx_is_int64 = use_int64

    if num_segs == 0 or M_total == 0:
        return y_ret

    num_slices = len(w_list)
    w_ptrs = _pack_ptrs_i64([w.data_ptr() for w in w_list])
    w_lstrides = _pack_i64([w.stride(0) for w in w_list])
    w_rstrides = _pack_i64([w.stride(1) for w in w_list])
    y_ptrs = _pack_ptrs_i64(y_ptrs_raw)
    y_rstrides = _pack_i64(y_rstrides_raw)

    lib = load_library()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    rc = lib.ppu_punica_sgmv_shrink(
        device.index,
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x.data_ptr()),
        x.stride(0),
        ctypes.byref(w_ptrs),
        ctypes.byref(w_lstrides),
        ctypes.byref(w_rstrides),
        ctypes.byref(y_ptrs),
        ctypes.byref(y_rstrides),
        ctypes.c_void_p(indptr.data_ptr()),
        ctypes.c_void_p(lens_t.data_ptr() if lens_t is not None else 0),
        ctypes.c_void_p(lora_idx.data_ptr()),
        idx_is_int64,
        num_segs,
        num_slices,
        M_total,
        H,
        R,
        num_loras,
        float(scale),
        int(bool(add_inputs)),
        x_code,
        y_code,
    )
    _check_rc(lib, rc, "sgmv_shrink")
    return y_ret


def sgmv_expand_slice(
    x: TensorOrSeq,
    lora_b: TensorOrSeq,
    y: torch.Tensor,
    seg_indptr: torch.Tensor,
    lora_indices: torch.Tensor,
    slice_offset: Union[int, Sequence[int]] = 0,
    slice_size: Optional[Union[int, Sequence[int]]] = None,
    scale: float = 1.0,
    *,
    add_inputs: bool = True,
    cast_acc_before_add: bool = False,
    seg_lens: Optional[torch.Tensor] = None,
    validate_indices: bool = True,
) -> torch.Tensor:
    """
    Prefill segmented multi-LoRA expand with per-slice offsets & widths (Tensor Core
    ``mma.sync.m16n8k16``, fused 1/2/3 slices including asymmetric GQA widths).
    """
    _x_keep, x_ptrs_raw, x_rstrides_raw, x_dtype, w_list, y, offsets, sizes, M_total, R, num_loras = _normalize_expand_slices(
        x, lora_b, y, slice_offset, slice_size
    )
    device = y.device
    x_code = _dtype_to_code(x_dtype, allow_fp32=True)
    w_code = _dtype_to_code(w_list[0].dtype, allow_fp32=False)

    lora_idx, idx_is_int64 = _prepare_index_1d(lora_indices, "lora_indices", device)
    num_segs = lora_idx.shape[0]
    expected_indptr_len = num_segs if seg_lens is not None else (num_segs + 1)
    indptr, indptr_is_64 = _prepare_index_1d(
        seg_indptr, "seg_indptr", device, expected_len=expected_indptr_len
    )
    lens_t: Optional[torch.Tensor] = None
    lens_is_64 = 0
    if seg_lens is not None:
        lens_t, lens_is_64 = _prepare_index_1d(seg_lens, "seg_lens", device, expected_len=num_segs)

    # Validate bounds in int64 BEFORE any dtype promotion (and NEVER narrow int64 -> int32!).
    _check_lora_indices_bounds(lora_idx, num_loras, validate_indices)
    _check_seg_bounds(indptr, lens_t, num_segs, M_total, validate_indices)

    use_int64 = 1 if (idx_is_int64 or indptr_is_64 or lens_is_64) else 0
    if use_int64:
        if not idx_is_int64:
            lora_idx = lora_idx.to(torch.int64)
        if not indptr_is_64:
            indptr = indptr.to(torch.int64)
        if lens_t is not None and not lens_is_64:
            lens_t = lens_t.to(torch.int64)
    idx_is_int64 = use_int64

    if num_segs == 0 or M_total == 0:
        return y

    num_slices = len(w_list)
    x_ptrs = _pack_ptrs_i64(x_ptrs_raw)
    x_rstrides = _pack_i64(x_rstrides_raw)
    w_ptrs = _pack_ptrs_i64([wi.data_ptr() for wi in w_list])
    w_lstrides = _pack_i64([wi.stride(0) for wi in w_list])
    w_rstrides = _pack_i64([wi.stride(1) for wi in w_list])
    c_offsets = _pack_i32(offsets)
    c_sizes = _pack_i32(sizes)

    lib = load_library()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    rc = lib.ppu_punica_sgmv_expand(
        device.index,
        ctypes.c_void_p(stream),
        ctypes.byref(x_ptrs),
        ctypes.byref(x_rstrides),
        ctypes.byref(w_ptrs),
        ctypes.byref(w_lstrides),
        ctypes.byref(w_rstrides),
        ctypes.c_void_p(y.data_ptr()),
        y.stride(0),
        y.shape[1],
        ctypes.c_void_p(indptr.data_ptr()),
        ctypes.c_void_p(lens_t.data_ptr() if lens_t is not None else 0),
        ctypes.c_void_p(lora_idx.data_ptr()),
        idx_is_int64,
        num_segs,
        num_slices,
        ctypes.byref(c_offsets),
        ctypes.byref(c_sizes),
        M_total,
        R,
        num_loras,
        float(scale),
        int(bool(add_inputs)),
        int(bool(cast_acc_before_add)),
        x_code,
        w_code,
    )
    _check_rc(lib, rc, "sgmv_expand")
    return y


def sgmv_expand(
    x: TensorOrSeq,
    lora_b: TensorOrSeq,
    y: torch.Tensor,
    seg_indptr: torch.Tensor,
    lora_indices: torch.Tensor,
    scale: float = 1.0,
    *,
    add_inputs: bool = True,
    cast_acc_before_add: bool = False,
    seg_lens: Optional[torch.Tensor] = None,
    validate_indices: bool = True,
) -> torch.Tensor:
    """
    Prefill segmented multi-LoRA expand starting at offset 0 (single or contiguous stacked slices).
    """
    return sgmv_expand_slice(
        x,
        lora_b,
        y,
        seg_indptr,
        lora_indices,
        slice_offset=0,
        slice_size=None,
        scale=scale,
        add_inputs=add_inputs,
        cast_acc_before_add=cast_acc_before_add,
        seg_lens=seg_lens,
        validate_indices=validate_indices,
    )
