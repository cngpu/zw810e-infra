"""PyTorch autograd training operators backed by native PPU-ZW810E (sm_80) CUDA kernels.

Pure ``extern "C"`` ABI loaded via ``ctypes`` (zero system-package mutation, zero PyTorch
C++ ABI coupling). Supports BF16, FP16, FP32, and FP64 (for ``torch.autograd.gradcheck``).
"""

from __future__ import annotations

import ctypes
import fcntl
import functools
import hashlib
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

_DTYPE_CODES = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
    torch.float64: 3,
}

_KERNEL_DIR = Path(__file__).resolve().parent
_CSRC_DIR = _KERNEL_DIR / "csrc"
_BUILD_SCRIPT = _KERNEL_DIR / "build.sh"


def _find_nvcc() -> str:
    candidates = [
        os.environ.get("NVCC"),
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc") if os.environ.get("CUDA_HOME") else None,
        "/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc",
        shutil.which("nvcc"),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError(
        "nvcc not found. Source /usr/local/PPU_SDK/envsetup.sh or set CUDA_HOME/NVCC."
    )


def _compute_build_fingerprint(nvcc_bin: str) -> str:
    h = hashlib.sha256()
    try:
        ver = subprocess.check_output([nvcc_bin, "--version"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        ver = nvcc_bin
    h.update(ver.encode("utf-8"))
    h.update(os.environ.get("PPU_CUDA_ARCH", "sm_80").encode("utf-8"))
    files = sorted(list(_CSRC_DIR.glob("*.h")) + list(_CSRC_DIR.glob("*.cu"))) + [_BUILD_SCRIPT]
    for path in files:
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()[:20]


@functools.lru_cache(maxsize=1)
def load_library() -> ctypes.CDLL:
    """Build (if needed) and load ``libppu_train_ops.so`` into the current process."""
    nvcc_bin = _find_nvcc()
    cache_root = Path(
        os.environ.get("ZW810E_BUILD_CACHE")
        or (Path.home() / ".cache" / "zw810e_infra" / "train_ops")
    )
    build_dir = cache_root / _compute_build_fingerprint(nvcc_bin)
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "libppu_train_ops.so"
    lock_path = build_dir / "build.lock"

    if not so_path.is_file():
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if not so_path.is_file():
                    env = os.environ.copy()
                    env["NVCC"] = nvcc_bin
                    env.setdefault("MAX_JOBS", "2")
                    subprocess.run(
                        ["bash", str(_BUILD_SCRIPT), str(so_path)],
                        env=env,
                        check=True,
                    )
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    lib = ctypes.CDLL(str(so_path))
    _bind_signatures(lib)
    return lib


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_i64 = ctypes.c_int64
    c_i32 = ctypes.c_int32
    c_f64 = ctypes.c_double

    lib.ppu_train_ops_error_string.argtypes = [c_i32]
    lib.ppu_train_ops_error_string.restype = ctypes.c_char_p

    lib.ppu_vision_rope_3d.argtypes = [
        c_vp, c_vp, c_i64, c_i64, c_i64, c_i64, c_i32,
        c_vp, c_vp, c_i64, c_i64, c_i64, c_i64, c_i32,
        c_vp, c_i64, c_i64, c_i64,
        c_vp, c_i64, c_i64, c_i64,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32,
        c_i32, c_i32, c_i32, c_vp,
    ]
    lib.ppu_vision_rope_3d.restype = c_i32

    lib.ppu_swiglu_fwd.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i32, c_i32, c_vp]
    lib.ppu_swiglu_fwd.restype = c_i32

    lib.ppu_swiglu_bwd.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i64, c_i32, c_i32, c_vp]
    lib.ppu_swiglu_bwd.restype = c_i32

    lib.ppu_swiglu_packed_fwd.argtypes = [c_vp, c_vp, c_i64, c_i64, c_i32, c_i32, c_vp]
    lib.ppu_swiglu_packed_fwd.restype = c_i32

    lib.ppu_swiglu_packed_bwd.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64, c_i32, c_i32, c_vp]
    lib.ppu_swiglu_packed_bwd.restype = c_i32

    lib.ppu_rmsnorm_fwd.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_f64, c_i32, c_i32, c_i32, c_vp,
    ]
    lib.ppu_rmsnorm_fwd.restype = c_i32

    lib.ppu_rmsnorm_bwd.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i64, c_i64, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_vp,
    ]
    lib.ppu_rmsnorm_bwd.restype = c_i32

    lib.ppu_dit_adaln_modulate_fwd.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i64, c_i64, c_i64, c_i32, c_i32, c_f64, c_i32, c_i32, c_i32, c_vp,
    ]
    lib.ppu_dit_adaln_modulate_fwd.restype = c_i32

    lib.ppu_dit_adaln_modulate_bwd.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i64, c_i64, c_i64, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_vp,
    ]
    lib.ppu_dit_adaln_modulate_bwd.restype = c_i32


def _check_rc(lib: ctypes.CDLL, rc: int, op_name: str) -> None:
    if rc != 0:
        msg = lib.ppu_train_ops_error_string(rc)
        msg_str = msg.decode("utf-8", errors="replace") if msg else f"error code {rc}"
        raise RuntimeError(f"ppu_train_ops.{op_name} failed: {msg_str} (code={rc})")


def _current_stream_ptr(device: int) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _clean_strided(t: torch.Tensor) -> torch.Tensor:
    """Materialize negative-view bit before passing raw storage pointers to CUDA kernels."""
    return t.resolve_neg()


def _clean_contiguous(t: torch.Tensor) -> torch.Tensor:
    """Resolve negative views and ensure contiguous storage before CUDA kernel launch."""
    t = t.resolve_neg()
    return t if t.is_contiguous() else t.contiguous()


# ============================================================================
# Kernel 1: fused_vision_rope_3d (half-split & interleaved, arbitrary strides)
# ============================================================================

def _launch_vision_rope(
    q: Optional[torch.Tensor],
    y: Optional[torch.Tensor],
    k: Optional[torch.Tensor],
    z: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    cos_half_only: bool,
    interleaved: bool,
    backward: bool,
    device: int,
    stream: int,
) -> None:
    lib = load_library()

    # IMPORTANT [P0]: Resolve negative views AND perform dtype promotion BEFORE reading
    # strides/data_ptrs, because casting an expanded/sliced tensor allocates fresh compact
    # storage with completely different strides!
    if q is not None:
        q = _clean_strided(q)
    if k is not None:
        k = _clean_strided(k)
    cos = _clean_strided(cos)
    sin = _clean_strided(sin)
    if cos.dtype != sin.dtype:
        promo = torch.promote_types(cos.dtype, sin.dtype)
        cos = cos.to(promo)
        sin = sin.to(promo)

    ref = q if q is not None else k
    assert ref is not None
    batches, seq, _, dim = ref.shape
    c_strides = cos.stride()
    s_strides = sin.stride()
    cb = 0 if cos.shape[0] == 1 else c_strides[0]
    sb = 0 if sin.shape[0] == 1 else s_strides[0]
    ct = 0 if cos.shape[1] == 1 else c_strides[1]
    st = 0 if sin.shape[1] == 1 else s_strides[1]

    if q is not None:
        assert y is not None
        qs = q.stride()
        q_args = (q.data_ptr(), y.data_ptr(), qs[0], qs[1], qs[2], qs[3], q.shape[2])
    else:
        q_args = (0, 0, 0, 0, 0, 0, 0)

    if k is not None:
        assert z is not None
        ks = k.stride()
        k_args = (k.data_ptr(), z.data_ptr(), ks[0], ks[1], ks[2], ks[3], k.shape[2])
    else:
        k_args = (0, 0, 0, 0, 0, 0, 0)

    rc = lib.ppu_vision_rope_3d(
        *q_args,
        *k_args,
        cos.data_ptr(), cb, ct, c_strides[2],
        sin.data_ptr(), sb, st, s_strides[2],
        batches, seq, dim // 2, int(cos_half_only),
        _DTYPE_CODES[ref.dtype], _DTYPE_CODES[cos.dtype],
        int(interleaved), int(backward), device, stream,
    )
    _check_rc(lib, rc, "vision_rope_3d")


def _rotate_pair_native(
    q: Optional[torch.Tensor],
    k: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    cos_half_only: bool,
    interleaved: bool,
    backward: bool,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    y = torch.empty_like(q, memory_format=torch.contiguous_format) if q is not None else None
    z = torch.empty_like(k, memory_format=torch.contiguous_format) if k is not None else None
    has_q = q is not None and q.numel() != 0
    has_k = k is not None and k.numel() != 0
    if has_q or has_k:
        ref = q if has_q else k
        assert ref is not None
        device = ref.get_device()
        stream = _current_stream_ptr(device)
        if has_q and has_k and q.dtype == k.dtype:
            _launch_vision_rope(q, y, k, z, cos, sin, cos_half_only, interleaved, backward, device, stream)
        else:
            if has_q:
                _launch_vision_rope(q, y, None, None, cos, sin, cos_half_only, interleaved, backward, device, stream)
            if has_k:
                _launch_vision_rope(None, None, k, z, cos, sin, cos_half_only, interleaved, backward, device, stream)
    return y, z


class _FusedVisionRoPE3DFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, cos_half_only: bool, interleaved: bool):
        ctx.save_for_backward(cos, sin)
        ctx.cos_half_only = cos_half_only
        ctx.interleaved = interleaved
        ctx.set_materialize_grads(False)
        return _rotate_pair_native(q, k, cos, sin, cos_half_only, interleaved, backward=False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        dq, dk = _rotate_pair_native(
            grad_q, grad_k, cos, sin, ctx.cos_half_only, ctx.interleaved, backward=True
        )
        return dq, dk, None, None, None, None


def _eager_vision_rope_3d_single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool
) -> torch.Tensor:
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(acc_dtype)
    cf = cos.unsqueeze(-2).to(acc_dtype)
    sf = sin.unsqueeze(-2).to(acc_dtype)
    half = x.shape[-1] // 2
    cos_half_only = cos.shape[-1] == half

    if not interleaved:
        a, b = xf[..., :half], xf[..., half:]
        if cos_half_only:
            c0 = c1 = cf
            s0 = s1 = sf
        else:
            c0, c1 = cf[..., :half], cf[..., half:]
            s0, s1 = sf[..., :half], sf[..., half:]
        o0 = a * c0 - b * s0
        o1 = b * c1 + a * s1
        return torch.cat((o0, o1), dim=-1).to(x.dtype)
    else:
        a, b = xf[..., 0::2], xf[..., 1::2]
        if cos_half_only:
            c0 = c1 = cf
            s0 = s1 = sf
        else:
            c0, c1 = cf[..., 0::2], cf[..., 1::2]
            s0, s1 = sf[..., 0::2], sf[..., 1::2]
        o0 = a * c0 - b * s0
        o1 = b * c1 + a * s1
        return torch.stack((o0, o1), dim=-1).flatten(-2).to(x.dtype)


def fused_vision_rope_3d(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply 3D Vision/Video RoPE to SHD ``[S, H, D]`` or BSHD ``[B, S, H, D]`` tensors.

    Supports non-contiguous ``qkv.unbind()`` views directly without ``.contiguous()`` copies,
    both half-split (``interleaved=False``, Qwen2.5-VL / Qwen3-VL / VeOmni) and interleaved
    complex-pair (``interleaved=True``, Wan2.2 / DiT / WAM) layouts, both ``D`` and ``D//2``
    phase tensors, and single-tensor mode (``k=None``).
    """
    if q.ndim not in (3, 4):
        raise ValueError("q must be SHD [S, H, D] or BSHD [B, S, H, D]")
    dim = q.shape[-1]
    if dim <= 0 or (dim % 2) != 0:
        raise ValueError("q must have a positive, even head dimension")
    if k is not None:
        if k.ndim != q.ndim or q.shape[:-2] != k.shape[:-2] or dim != k.shape[-1]:
            raise ValueError("q and k must have matching rank, batch/sequence dims, and head dimension")
    seq = q.shape[-3]
    batch = q.shape[0] if q.ndim == 4 else 1
    half = dim // 2
    valid_shapes = {
        (seq, dim), (1, dim), (1, seq, dim), (1, 1, dim), (batch, seq, dim), (batch, 1, dim),
        (seq, half), (1, half), (1, seq, half), (1, 1, half), (batch, seq, half), (batch, 1, half),
    }
    if cos.shape != sin.shape or tuple(cos.shape) not in valid_shapes:
        raise ValueError(
            f"cos/sin shape {tuple(cos.shape)} invalid for q shape {tuple(q.shape)}; "
            f"expected [S, D], [1, D], [1, S, D], [B, S, D] (or broadcast seq=1 / half-dim equivalents)"
        )
    tensors_to_check = (cos, sin) if k is None else (k, cos, sin)
    if any(t.device != q.device for t in tensors_to_check):
        raise ValueError("q, k, cos, and sin must be on the same device")

    unbatched = q.ndim == 3
    q_in = q.unsqueeze(0) if unbatched else q
    k_in = (k.unsqueeze(0) if unbatched else k) if k is not None else None
    if cos.ndim == 2:
        cos_in, sin_in = cos.unsqueeze(0), sin.unsqueeze(0)
    else:
        cos_in, sin_in = cos, sin

    cos_half_only = cos_in.shape[-1] == half

    if q.device.type != "cuda" or (torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad)):
        q_out = _eager_vision_rope_3d_single(q_in, cos_in, sin_in, interleaved)
        k_out = _eager_vision_rope_3d_single(k_in, cos_in, sin_in, interleaved) if k_in is not None else None
    else:
        if any(t.dtype not in _DTYPE_CODES for t in (q, *tensors_to_check)):
            raise TypeError("fused_vision_rope_3d supports BF16, FP16, FP32, and FP64")
        q_out, k_out = _FusedVisionRoPE3DFunction.apply(
            q_in, k_in, cos_in, sin_in, cos_half_only, interleaved
        )

    if unbatched:
        return q_out.squeeze(0), (k_out.squeeze(0) if k_out is not None else None)
    return q_out, k_out


# ============================================================================
# Kernel 2: fused_swiglu & fused_swiglu_packed (overflow-safe, fwd + bwd)
# ============================================================================

class _FusedSwiGLUSplitFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        gate = _clean_contiguous(gate)
        up = _clean_contiguous(up)
        out = torch.empty_like(gate)
        ctx.save_for_backward(gate, up)
        n = gate.numel()
        ctx.n = n
        if n > 0:
            lib = load_library()
            device = gate.get_device()
            dtype_code = _DTYPE_CODES[gate.dtype]
            ctx.dtype_code = dtype_code
            ctx.device = device
            rc = lib.ppu_swiglu_fwd(
                gate.data_ptr(), up.data_ptr(), out.data_ptr(),
                n, dtype_code, device, _current_stream_ptr(device),
            )
            _check_rc(lib, rc, "swiglu_fwd")
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        need_g, need_u = ctx.needs_input_grad
        if not (need_g or need_u):
            return None, None
        dg = torch.empty_like(gate) if need_g else None
        du = torch.empty_like(up) if need_u else None
        if ctx.n > 0:
            grad_out = _clean_contiguous(grad_out)
            lib = load_library()
            rc = lib.ppu_swiglu_bwd(
                gate.data_ptr(),
                up.data_ptr() if need_g else 0,
                grad_out.data_ptr(),
                dg.data_ptr() if need_g else 0,
                du.data_ptr() if need_u else 0,
                ctx.n, ctx.dtype_code, ctx.device, _current_stream_ptr(ctx.device),
            )
            _check_rc(lib, rc, "swiglu_bwd")
        return dg, du


class _FusedSwiGLUPackedFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor):
        gate_up = _clean_contiguous(gate_up)
        d = gate_up.shape[-1] // 2
        rows = math.prod(gate_up.shape[:-1])
        out = torch.empty((*gate_up.shape[:-1], d), dtype=gate_up.dtype, device=gate_up.device)
        ctx.save_for_backward(gate_up)
        ctx.rows = rows
        ctx.d = d
        if rows > 0 and d > 0:
            lib = load_library()
            device = gate_up.get_device()
            dtype_code = _DTYPE_CODES[gate_up.dtype]
            ctx.dtype_code = dtype_code
            ctx.device = device
            rc = lib.ppu_swiglu_packed_fwd(
                gate_up.data_ptr(), out.data_ptr(),
                rows, d, dtype_code, device, _current_stream_ptr(device),
            )
            _check_rc(lib, rc, "swiglu_packed_fwd")
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (gate_up,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        d_gate_up = torch.empty_like(gate_up)
        if ctx.rows > 0 and ctx.d > 0:
            grad_out = _clean_contiguous(grad_out)
            lib = load_library()
            rc = lib.ppu_swiglu_packed_bwd(
                gate_up.data_ptr(), grad_out.data_ptr(), d_gate_up.data_ptr(),
                ctx.rows, ctx.d, ctx.dtype_code, ctx.device, _current_stream_ptr(ctx.device),
            )
            _check_rc(lib, rc, "swiglu_packed_bwd")
        return d_gate_up


def fused_swiglu_packed(gate_up: torch.Tensor) -> torch.Tensor:
    """Overflow-safe SwiGLU on a packed ``[..., 2 * D]`` tensor (zero chunk/copy overhead)."""
    if gate_up.ndim < 1 or (gate_up.shape[-1] % 2) != 0:
        raise ValueError(f"gate_up last dim must be even, got shape {tuple(gate_up.shape)}")
    if gate_up.device.type != "cuda":
        g, u = gate_up.chunk(2, dim=-1)
        return (F.silu(g.float()) * u.float()).to(gate_up.dtype)
    if gate_up.dtype not in _DTYPE_CODES:
        raise TypeError("fused_swiglu_packed supports BF16, FP16, FP32, and FP64")
    return _FusedSwiGLUPackedFunction.apply(gate_up)


def fused_swiglu(gate: torch.Tensor, up: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Overflow-safe SwiGLU: ``silu(gate) * up``.

    Supports both split ``fused_swiglu(gate, up)`` and packed ``fused_swiglu(gate_up)``
    (where ``gate_up`` has shape ``[..., 2 * D]``).
    """
    if up is None:
        return fused_swiglu_packed(gate)
    if gate.shape != up.shape or gate.device != up.device or gate.dtype != up.dtype:
        raise ValueError("gate and up must have the same shape, device, and dtype")
    if gate.device.type != "cuda":
        acc = torch.float64 if gate.dtype == torch.float64 else torch.float32
        return (F.silu(gate.to(acc)) * up.to(acc)).to(gate.dtype)
    if gate.dtype not in _DTYPE_CODES:
        raise TypeError("fused_swiglu supports BF16, FP16, FP32, and FP64")
    return _FusedSwiGLUSplitFunction.apply(gate, up)


def ppu_swiglu_mlp(self, x: torch.Tensor) -> torch.Tensor:
    """Drop-in MLP forward for VeOmni / Qwen2 / Llama SwiGLU blocks."""
    return self.down_proj(fused_swiglu(self.gate_proj(x), self.up_proj(x)))


# ============================================================================
# Kernel 3: fused_rmsnorm (single-pass fwd with rstd cache + atomic-free bwd)
# ============================================================================

class _FusedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: Optional[torch.Tensor], eps: float):
        x = _clean_contiguous(x)
        if weight is not None:
            weight = _clean_contiguous(weight)
        H = x.shape[-1]
        rows = math.prod(x.shape[:-1])
        y = torch.empty_like(x)
        rstd_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        if H == 0:
            # Match eager mean(dim=-1) on zero-length dimension -> NaN.
            rstd = torch.full(x.shape[:-1], float("nan"), dtype=rstd_dtype, device=x.device)
        else:
            rstd = torch.empty(x.shape[:-1], dtype=rstd_dtype, device=x.device)

        ctx.save_for_backward(x, weight, rstd)
        ctx.rows = rows
        ctx.H = H
        ctx.has_weight = weight is not None

        if rows > 0 and H > 0:
            lib = load_library()
            device = x.get_device()
            x_code = _DTYPE_CODES[x.dtype]
            w_code = _DTYPE_CODES[weight.dtype] if weight is not None else x_code
            ctx.device = device
            ctx.x_code = x_code
            ctx.w_code = w_code
            rc = lib.ppu_rmsnorm_fwd(
                x.data_ptr(),
                weight.data_ptr() if weight is not None else 0,
                y.data_ptr(),
                rstd.data_ptr(),
                rows, H, float(eps), x_code, w_code, device, _current_stream_ptr(device),
            )
            _check_rc(lib, rc, "rmsnorm_fwd")
        ctx.mark_non_differentiable(rstd)
        return y, rstd

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor, grad_rstd: Optional[torch.Tensor]):
        x, weight, rstd = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.has_weight and ctx.needs_input_grad[1]
        if not (need_dx or need_dw):
            return None, None, None
        dx = torch.empty_like(x) if need_dx else None
        dw = torch.empty_like(weight) if need_dw else None

        if ctx.rows > 0 and ctx.H > 0:
            grad_y = _clean_contiguous(grad_y)
            num_parts = min(ctx.rows, 128)
            acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            partial_dw = (
                torch.empty((num_parts, ctx.H), dtype=acc_dtype, device=x.device)
                if need_dw
                else None
            )
            lib = load_library()
            rc = lib.ppu_rmsnorm_bwd(
                grad_y.data_ptr(),
                x.data_ptr(),
                weight.data_ptr() if weight is not None else 0,
                rstd.data_ptr(),
                dx.data_ptr() if dx is not None else 0,
                dw.data_ptr() if dw is not None else 0,
                partial_dw.data_ptr() if partial_dw is not None else 0,
                ctx.rows, ctx.H, num_parts,
                ctx.x_code, ctx.w_code, int(need_dx), int(need_dw),
                ctx.device, _current_stream_ptr(ctx.device),
            )
            _check_rc(lib, rc, "rmsnorm_bwd")
        elif need_dw and dw is not None:
            dw.zero_()
        return dx, dw, None


def _eager_rmsnorm(
    x: torch.Tensor, weight: Optional[torch.Tensor], eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    acc = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(acc)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd
    if weight is not None:
        y = y * weight.to(acc)
    return y.to(x.dtype), rstd.squeeze(-1)


def fused_rmsnorm_fwd(
    x: torch.Tensor, weight: Optional[torch.Tensor], eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm forward returning ``(y, rstd)`` with full autograd on ``y``."""
    return fused_rmsnorm(x, weight, eps=eps, return_rstd=True)


def fused_rmsnorm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float = 1e-6,
    return_rstd: bool = False,
):
    """Fused RMSNorm with single-pass FP32 variance and exact ``(dx, dweight)`` backward."""
    if x.ndim < 1:
        raise ValueError("x must have at least 1 dimension")
    if weight is not None:
        if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
            raise ValueError(f"weight shape {tuple(weight.shape)} must match hidden dim {x.shape[-1]}")
        if weight.device != x.device:
            raise ValueError("x and weight must be on the same device")

    if x.device.type != "cuda":
        y, rstd = _eager_rmsnorm(x, weight, eps)
        return (y, rstd) if return_rstd else y

    if x.dtype not in _DTYPE_CODES:
        raise TypeError("fused_rmsnorm supports BF16, FP16, FP32, and FP64")
    out_dtype = x.dtype
    if weight is not None:
        if weight.dtype not in _DTYPE_CODES:
            raise TypeError("fused_rmsnorm weight supports BF16, FP16, FP32, and FP64")
        # Promote cleanly BEFORE custom autograd so mixed dtypes (e.g. FP64 x + FP32 weight,
        # or BF16 x + FP16 weight) never fail CUDA dispatch or silently downcast precision.
        if x.dtype == torch.float64 or weight.dtype == torch.float64:
            x = x.to(torch.float64)
            weight = weight.to(torch.float64)
        elif x.dtype == torch.float32 and weight.dtype != torch.float32:
            weight = weight.to(torch.float32)
        elif x.dtype in (torch.bfloat16, torch.float16) and weight.dtype not in (x.dtype, torch.float32):
            weight = weight.to(torch.float32)

    y, rstd = _FusedRMSNormFunction.apply(x, weight, float(eps))
    if y.dtype != out_dtype:
        y = y.to(out_dtype)
    return (y, rstd) if return_rstd else y


# ============================================================================
# Kernel 4: fused_dit_adaln_modulate (DiT / Wan2.2 / FastWAM / Zero-WAM)
#   y = norm(x) * (1 + scale) + shift
# ============================================================================

class _FusedDiTAdaLNModulateFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        weight: Optional[torch.Tensor],
        B: int,
        S: int,
        per_token_cond: bool,
        use_rms: bool,
        eps: float,
    ):
        x_c = _clean_contiguous(x)
        scale_c = _clean_contiguous(scale)
        shift_c = _clean_contiguous(shift)
        w_c = _clean_contiguous(weight) if weight is not None else None

        H = x_c.shape[-1]
        rows = B * S
        y = torch.empty_like(x_c)
        acc_dtype = torch.float64 if x_c.dtype == torch.float64 else torch.float32
        rstd = torch.empty((rows,), dtype=acc_dtype, device=x_c.device)
        mean = None if use_rms else torch.empty((rows,), dtype=acc_dtype, device=x_c.device)

        ctx.save_for_backward(x_c, scale_c, w_c, mean, rstd)
        ctx.B = B
        ctx.S = S
        ctx.H = H
        ctx.per_token_cond = per_token_cond
        ctx.use_rms = use_rms
        ctx.scale_shape = scale.shape
        ctx.shift_shape = shift.shape
        ctx.shift_dtype = shift.dtype
        ctx.has_weight = w_c is not None

        if rows > 0 and H > 0:
            lib = load_library()
            device = x_c.get_device()
            x_code = _DTYPE_CODES[x_c.dtype]
            c_code = _DTYPE_CODES[scale_c.dtype]
            ctx.device = device
            ctx.x_code = x_code
            ctx.c_code = c_code
            rc = lib.ppu_dit_adaln_modulate_fwd(
                x_c.data_ptr(),
                scale_c.data_ptr(),
                shift_c.data_ptr(),
                w_c.data_ptr() if w_c is not None else 0,
                y.data_ptr(),
                mean.data_ptr() if mean is not None else 0,
                rstd.data_ptr(),
                B, S, H, int(per_token_cond), int(use_rms), float(eps),
                x_code, c_code, device, _current_stream_ptr(device),
            )
            _check_rc(lib, rc, "dit_adaln_modulate_fwd")
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor):
        x_c, scale_c, w_c, mean, rstd = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_ds = ctx.needs_input_grad[1]
        need_db = ctx.needs_input_grad[2]
        need_dw = ctx.has_weight and ctx.needs_input_grad[3]

        if not (need_dx or need_ds or need_db or need_dw):
            return None, None, None, None, None, None, None, None, None

        dx = torch.empty_like(x_c) if need_dx else None
        dscale = torch.empty(ctx.scale_shape, dtype=scale_c.dtype, device=x_c.device) if need_ds else None
        dshift = torch.empty(ctx.shift_shape, dtype=ctx.shift_dtype, device=x_c.device) if need_db else None
        dw = torch.empty_like(w_c) if need_dw else None

        rows = ctx.B * ctx.S
        if rows > 0 and ctx.H > 0:
            dy_c = _clean_contiguous(grad_y)
            acc_dtype = torch.float64 if x_c.dtype == torch.float64 else torch.float32
            if ctx.per_token_cond:
                b_eff, s_eff = 1, rows
                s_parts = min(s_eff, 128)
            else:
                b_eff, s_eff = ctx.B, ctx.S
                s_parts = min(s_eff, max(1, 128 // max(1, b_eff)))

            part_ds = (
                torch.empty((b_eff * s_parts, ctx.H), dtype=acc_dtype, device=x_c.device)
                if (not ctx.per_token_cond and need_ds)
                else None
            )
            part_db = (
                torch.empty((b_eff * s_parts, ctx.H), dtype=acc_dtype, device=x_c.device)
                if (not ctx.per_token_cond and need_db)
                else None
            )
            part_dw = (
                torch.empty((b_eff * s_parts, ctx.H), dtype=acc_dtype, device=x_c.device)
                if need_dw
                else None
            )

            lib = load_library()
            rc = lib.ppu_dit_adaln_modulate_bwd(
                dy_c.data_ptr(),
                x_c.data_ptr(),
                scale_c.data_ptr(),
                w_c.data_ptr() if w_c is not None else 0,
                mean.data_ptr() if mean is not None else 0,
                rstd.data_ptr(),
                dx.data_ptr() if dx is not None else 0,
                dscale.data_ptr() if dscale is not None else 0,
                dshift.data_ptr() if dshift is not None else 0,
                dw.data_ptr() if dw is not None else 0,
                part_ds.data_ptr() if part_ds is not None else 0,
                part_db.data_ptr() if part_db is not None else 0,
                part_dw.data_ptr() if part_dw is not None else 0,
                b_eff, s_eff, ctx.H, s_parts,
                int(ctx.per_token_cond), int(ctx.use_rms),
                ctx.x_code, ctx.c_code,
                int(need_dx), int(need_ds), int(need_db), int(need_dw),
                ctx.device, _current_stream_ptr(ctx.device),
            )
            _check_rc(lib, rc, "dit_adaln_modulate_bwd")
        else:
            if dscale is not None:
                dscale.zero_()
            if dshift is not None:
                dshift.zero_()
            if dw is not None:
                dw.zero_()

        return dx, dscale, dshift, dw, None, None, None, None, None


def _resolve_adaln_layout(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
) -> Tuple[int, int, bool]:
    if scale.shape != shift.shape:
        raise ValueError(f"scale {tuple(scale.shape)} and shift {tuple(shift.shape)} must have identical shapes")
    if x.ndim < 2:
        raise ValueError(f"x must have at least 2 dimensions [..., H], got {tuple(x.shape)}")
    H = x.shape[-1]
    if scale.shape[-1] != H:
        raise ValueError(f"scale/shift last dim {scale.shape[-1]} must match x hidden dim {H}")

    # Per-token conditioning: exact same shape as x
    if scale.shape == x.shape:
        rows = math.prod(x.shape[:-1])
        return 1, rows, True

    # Per-batch conditioning for 3D [B, S, H] with scale/shift [B, H] or [B, 1, H]
    if x.ndim == 3:
        B, S, _ = x.shape
        if tuple(scale.shape) in ((B, H), (B, 1, H)):
            return B, S, False

    # Broadcast [1, H] or [H] across 2D [M, H]
    if x.ndim == 2 and tuple(scale.shape) in ((1, H), (H,)):
        return 1, x.shape[0], False

    raise ValueError(
        f"Unsupported AdaLN conditioning shape {tuple(scale.shape)} for x shape {tuple(x.shape)}; "
        "expected matching shape (per-token) or [B, H] / [B, 1, H] (per-batch)"
    )


def _eager_dit_adaln_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    use_rms: bool,
) -> torch.Tensor:
    acc = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(acc)
    if use_rms:
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        xh = xf * rstd
    else:
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        xh = (xf - mean) * torch.rsqrt(var + eps)
    if weight is not None:
        xh = xh * weight.to(acc)
    sf = scale.to(acc)
    bf = shift.to(acc)
    if x.ndim == 3 and sf.ndim == 2:
        sf = sf.unsqueeze(1)
        bf = bf.unsqueeze(1)
    elif x.ndim == 2 and sf.ndim == 1:
        sf = sf.unsqueeze(0)
        bf = bf.unsqueeze(0)
    return (xh * (1.0 + sf) + bf).to(x.dtype)


def fused_dit_adaln_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    norm_type: str = "layernorm",
) -> torch.Tensor:
    """Fused DiT / Wan2.2 / FastWAM / Zero-WAM AdaLN + scale/shift modulation.

    Computes ``y = norm(x) * (1 + scale) + shift`` in a single fused forward pass and
    exact ``(dx, dscale, dshift[, dweight])`` backward pass.

    Args:
        x: Input activations ``[B, S, H]`` or ``[M, H]``.
        scale: Modulation scale ``[B, H]``, ``[B, 1, H]``, or matching ``x.shape``.
        shift: Modulation shift with the same shape as ``scale``.
        weight: Optional affine norm weight ``[H]``.
        eps: Normalization epsilon (default ``1e-6``).
        norm_type: ``"layernorm"`` (default, standard DiT/Wan2.2 AdaLN-Zero) or ``"rmsnorm"``.
    """
    norm_lower = norm_type.lower()
    if norm_lower not in ("layernorm", "rmsnorm"):
        raise ValueError(f"norm_type must be 'layernorm' or 'rmsnorm', got {norm_type!r}")
    use_rms = norm_lower == "rmsnorm"

    B, S, per_token_cond = _resolve_adaln_layout(x, scale, shift)
    if scale.device != x.device or shift.device != x.device:
        raise ValueError("x, scale, and shift must be on the same device")
    if weight is not None:
        if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
            raise ValueError(f"weight shape {tuple(weight.shape)} must match hidden dim {x.shape[-1]}")
        if weight.device != x.device:
            raise ValueError("weight must be on the same device as x")

    if x.device.type != "cuda":
        return _eager_dit_adaln_modulate(x, scale, shift, weight, eps, use_rms)

    if x.dtype not in _DTYPE_CODES or scale.dtype not in _DTYPE_CODES or shift.dtype not in _DTYPE_CODES:
        raise TypeError("fused_dit_adaln_modulate supports BF16, FP16, FP32, and FP64")
    if weight is not None and weight.dtype not in _DTYPE_CODES:
        raise TypeError("fused_dit_adaln_modulate weight supports BF16, FP16, FP32, and FP64")

    # Promote across (scale, shift, weight) jointly so FP32 shift/weight are NEVER silently
    # downcast to BF16/FP16 when scale is low-precision; also handle FP64 mixed dtypes cleanly.
    out_dtype = x.dtype
    cond_dtypes = [scale.dtype, shift.dtype] + ([weight.dtype] if weight is not None else [])
    promoted_cond = functools.reduce(torch.promote_types, cond_dtypes)

    if x.dtype == torch.float64 or promoted_cond == torch.float64:
        x_in = x.to(torch.float64)
        c_dtype = torch.float64
    elif x.dtype == torch.float32 or promoted_cond == torch.float32 or promoted_cond != x.dtype:
        x_in = x
        c_dtype = torch.float32
    else:
        x_in = x
        c_dtype = x.dtype

    scale_in = scale.to(c_dtype) if scale.dtype != c_dtype else scale
    shift_in = shift.to(c_dtype) if shift.dtype != c_dtype else shift
    weight_in = (weight.to(c_dtype) if weight.dtype != c_dtype else weight) if weight is not None else None

    y = _FusedDiTAdaLNModulateFunction.apply(
        x_in, scale_in, shift_in, weight_in, B, S, per_token_cond, use_rms, float(eps)
    )
    return y.to(out_dtype) if y.dtype != out_dtype else y
