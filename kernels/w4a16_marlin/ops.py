"""
PyTorch / ctypes wrapper and AWQ/GPTQ repack utilities for ppu_w4a16
(Zhenwu 810E / ppu_10 512B-coalesced warp-tiled W4A16 fused kernels).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

_AWQ_NIBBLE_PERM = (0, 2, 4, 6, 1, 3, 5, 7)

PPU_W4A16_DTYPE_FP16 = 0
PPU_W4A16_DTYPE_BF16 = 1

PPU_W4A16_MODE_AUTO = 0
PPU_W4A16_MODE_DECODE = 1
PPU_W4A16_MODE_MARLIN_MMA = 2

# Empirically measured on PPU-ZW810E (64 MPs, 2,018 GB/s HBM2e, 64 MB L2):
#   - M <= 2:       512B-coalesced Decode GEMV (1,000 - 1,400 GB/s; 2x-3x vs BF16, 5x-8x vs deq+mm)
#   - 3 <= M <= 16: Zero-shuffle 512B-coalesced PTX mma.sync Marlin (1.8x-2.7x vs deq+mm)
#   - M > 16:       512B-coalesced Fused Dequantize + HGBLAS/cuBLAS GEMM (never regresses at large M!)
DEFAULT_DECODE_MAX_M = 2
DEFAULT_MARLIN_MAX_M = 16

_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None


@dataclass
class PackedW4A16Weight:
    """512B-coalesced 810E warp-tiled W4A16 packed weight container."""
    qweight: torch.Tensor          # [N_tiles, K_tiles_128, 32, 4] int32 (contiguous)
    scales: torch.Tensor           # [N, K // group_size], fp16 or bf16, contiguous
    zeros: Optional[torch.Tensor]  # [N, K // group_size], uint8 (0..16) or None (symmetric zp=8)
    group_size: int
    in_features: int
    out_features: int


def _resolve_nvcc() -> str:
    nvcc = os.environ.get("NVCC", "")
    if nvcc:
        return nvcc
    ppu_nvcc = Path("/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc")
    if ppu_nvcc.exists():
        return str(ppu_nvcc)
    return shutil.which("nvcc") or "nvcc"


def _get_cache_dir() -> Path:
    default = Path.home() / ".cache" / "zw810e_infra" / "w4a16_marlin"
    return Path(os.environ.get("ZW810E_W4A16_CACHE_DIR", str(default)))


def _compute_so_path() -> tuple[Path, str, str]:
    """
    Compute the canonical shared-library path matching `build.sh` identically:
    hashes w4a16_gemm.h, w4a16_gemm.cu, build.sh, target arch, and nvcc version.
    """
    pkg_dir = Path(__file__).resolve().parent
    csrc_dir = pkg_dir / "csrc"
    arch = os.environ.get("ZW810E_CUDA_ARCH", "sm_80")
    nvcc = _resolve_nvcc()

    nvcc_ver = ""
    try:
        proc = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=5)
        nvcc_ver = (proc.stdout + proc.stderr).replace("\n", " ")
    except Exception:
        nvcc_ver = ""

    h = hashlib.sha256()
    for path in (csrc_dir / "w4a16_gemm.h", csrc_dir / "w4a16_gemm.cu", pkg_dir / "build.sh"):
        h.update(path.read_bytes())
    h.update(f"\nARCH={arch}\nNVCC_VER={nvcc_ver}\n".encode("utf-8"))
    digest = h.hexdigest()[:12]

    cache_dir = _get_cache_dir()
    return cache_dir / f"libppu_w4a16_{arch}_{digest}.so", nvcc, arch


def _load_library() -> ctypes.CDLL:
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB

    so_path, nvcc, arch = _compute_so_path()

    so_path.parent.mkdir(parents=True, exist_ok=True)
    if not so_path.exists():
        pkg_dir = Path(__file__).resolve().parent
        build_sh = pkg_dir / "build.sh"
        env = os.environ.copy()
        env["NVCC"] = nvcc
        env["ZW810E_CUDA_ARCH"] = arch
        env["ZW810E_W4A16_CACHE_DIR"] = str(so_path.parent)
        if Path("/usr/local/PPU_SDK/CUDA_SDK/lib64").exists():
            ld_extra = "/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib"
            env["LD_LIBRARY_PATH"] = f"{ld_extra}:{env.get('LD_LIBRARY_PATH', '')}"
        proc = subprocess.run(["bash", str(build_sh)], env=env, capture_output=True, text=True)
        if proc.returncode != 0 or not so_path.exists():
            raise RuntimeError(
                f"Failed to compile ppu_w4a16 CUDA library via {build_sh}:\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

    lib = ctypes.CDLL(str(so_path))

    lib.ppu_w4a16_gemm.argtypes = [
        ctypes.c_int,     # device_id
        ctypes.c_void_p,  # stream
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # qweight
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # zeros
        ctypes.c_void_p,  # bias
        ctypes.c_void_p,  # y
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # group_size
        ctypes.c_int,     # dtype
        ctypes.c_int,     # mode
        ctypes.c_int,     # bias_row_stride
    ]
    lib.ppu_w4a16_gemm.restype = ctypes.c_int

    lib.ppu_w4a16_dequantize.argtypes = [
        ctypes.c_int,     # device_id
        ctypes.c_void_p,  # stream
        ctypes.c_void_p,  # qweight
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # zeros
        ctypes.c_void_p,  # out_w
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # group_size
        ctypes.c_int,     # dtype
    ]
    lib.ppu_w4a16_dequantize.restype = ctypes.c_int

    lib.ppu_w4a16_last_error.argtypes = []
    lib.ppu_w4a16_last_error.restype = ctypes.c_char_p

    _LIB = lib
    _LIB_PATH = so_path
    return lib


def _dtype_to_code(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return PPU_W4A16_DTYPE_FP16
    if dtype == torch.bfloat16:
        return PPU_W4A16_DTYPE_BF16
    raise ValueError(f"Unsupported activation/scale dtype {dtype}; expected float16 or bfloat16")


def _ensure_aligned_contiguous(t: torch.Tensor, align_bytes: int = 16) -> torch.Tensor:
    """
    Guarantee tensor is both contiguous AND aligned to `align_bytes` (e.g. 16B for uint4 loads).
    A 1-element-shifted contiguous view (such as `x_flat[1:].view(...)`) can be contiguous
    yet misaligned on CUDA/PPU, which causes an illegal memory access / misaligned address fault.
    """
    t = t.contiguous()
    if t.numel() > 0 and (t.data_ptr() % align_bytes) != 0:
        aligned = torch.empty(t.shape, dtype=t.dtype, device=t.device)
        aligned.copy_(t)
        return aligned
    return t


def _validate_packed_tensors(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    group_size: int,
    expected_device: torch.device,
) -> tuple[int, int]:
    if group_size not in (32, 64, 128):
        raise ValueError(f"group_size must be one of (32, 64, 128), got {group_size}")
    if qweight.device != expected_device or scales.device != expected_device:
        raise ValueError("qweight and scales must be on the same CUDA/PPU device")
    if qweight.dtype != torch.int32:
        raise ValueError(f"qweight.dtype must be int32, got {qweight.dtype}")
    if qweight.ndim != 4 or qweight.shape[2] != 32 or qweight.shape[3] != 4:
        raise ValueError(
            f"qweight must have 810E packed shape [N_tiles, K_tiles_128, 32, 4], got {tuple(qweight.shape)}"
        )
    if scales.ndim != 2:
        raise ValueError(f"scales must be 2D [N, K // group_size], got {tuple(scales.shape)}")

    N, num_groups = scales.shape
    K = num_groups * group_size
    if N <= 0 or K <= 0 or (K % 32) != 0:
        raise ValueError(f"Invalid N={N}, K={K} inferred from scales and group_size={group_size}")
    expected_n_tiles = (N + 7) // 8
    expected_k_tiles = (K + 127) // 128
    if qweight.shape[0] != expected_n_tiles or qweight.shape[1] != expected_k_tiles:
        raise ValueError(
            f"qweight tile dims {tuple(qweight.shape[:2])} do not match N={N}, K={K} "
            f"(expected exact {(expected_n_tiles, expected_k_tiles)})"
        )
    if zeros is not None:
        if zeros.device != expected_device:
            raise ValueError("zeros must be on the same CUDA/PPU device")
        if zeros.shape != (N, num_groups):
            raise ValueError(f"zeros shape {tuple(zeros.shape)} != scales shape {(N, num_groups)}")
    return N, K


def pack_ppu_marlin_int4(q_uint8: torch.Tensor) -> torch.Tensor:
    """
    Pack unsigned INT4 tensor q_uint8 of shape [N, K] (values 0..15)
    into 810E 512B-coalesced warp-tiled int32 tensor of shape
    [N_tiles, K_tiles_128, 32, 4] where N_tiles = ceil(N/8), K_tiles_128 = ceil(K/128).
    """
    if q_uint8.ndim != 2:
        raise ValueError(f"Expected 2D tensor [N, K], got {tuple(q_uint8.shape)}")
    N, K = q_uint8.shape
    if K % 32 != 0:
        raise ValueError(f"K ({K}) must be divisible by 32")

    N_pad = ((N + 7) // 8) * 8
    K_pad = ((K + 127) // 128) * 128
    q = (q_uint8.to(torch.int32) & 0xF)
    if N_pad != N or K_pad != K:
        q = F.pad(q, (0, K_pad - K, 0, N_pad - N), value=8)

    n_tiles = N_pad // 8
    k_tiles = K_pad // 128
    q7 = q.reshape(n_tiles, 8, k_tiles, 4, 4, 4, 2)
    q7 = q7.permute(0, 2, 1, 5, 3, 4, 6).contiguous()
    q6 = q7.reshape(n_tiles, k_tiles, 32, 4, 4, 2)

    packed = torch.zeros((n_tiles, k_tiles, 32, 4), dtype=torch.int32, device=q.device)
    for b in range(4):
        packed |= q6[..., b, 0] << (4 * b)
        packed |= q6[..., b, 1] << (16 + 4 * b)
    return packed.contiguous()


def unpack_nibbles_n_k(qweight: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """Inverse of pack_ppu_marlin_int4: [N_tiles, K_tiles_128, 32, 4] -> [N, K] uint8 (0..15)."""
    n_tiles, k_tiles, lanes, words = qweight.shape
    if lanes != 32 or words != 4:
        raise ValueError(f"Expected qweight shape [N_tiles, K_tiles_128, 32, 4], got {tuple(qweight.shape)}")
    q6 = torch.empty((n_tiles, k_tiles, 32, 4, 4, 2), dtype=torch.uint8, device=qweight.device)
    for b in range(4):
        q6[..., b, 0] = ((qweight >> (4 * b)) & 0xF).to(torch.uint8)
        q6[..., b, 1] = ((qweight >> (16 + 4 * b)) & 0xF).to(torch.uint8)
    q7 = q6.reshape(n_tiles, k_tiles, 8, 4, 4, 4, 2)
    q_nk = q7.permute(0, 2, 1, 4, 5, 3, 6).contiguous().reshape(n_tiles * 8, k_tiles * 128)
    return q_nk[:N, :K].contiguous()


def quantize_w4a16(
    weight: torch.Tensor,
    group_size: int = 128,
    symmetric: bool = True,
    dtype: Optional[torch.dtype] = None,
) -> PackedW4A16Weight:
    """
    Quantize a floating-point linear weight [N, K] into 810E 512B-coalesced W4A16 format.
      - symmetric=True:  w ~= (q - 8) * scale, q in [0..15], zeros=None
      - symmetric=False: w ~= (q - zp) * scale, q in [0..15], zp in [0..15]
                         (includes 0.0 in [w_min, w_max] so constant non-zero groups
                         such as all-ones reconstruct accurately instead of collapsing to 0)
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    if group_size not in (32, 64, 128):
        raise ValueError(f"group_size must be in (32, 64, 128), got {group_size}")
    N, K = weight.shape
    if K % group_size != 0 or K % 32 != 0:
        raise ValueError(f"K ({K}) must be divisible by group_size ({group_size}) and 32")

    out_dtype = dtype or (weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
    w_f = weight.float().reshape(N, K // group_size, group_size)

    if symmetric:
        max_abs = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 7.0
        q = torch.round(w_f / scale + 8.0).clamp(0, 15).to(torch.uint8)
        zeros = None
    else:
        # Always include 0.0 inside [w_min, w_max] so constant positive/negative groups
        # (e.g. all-ones) preserve their magnitude instead of collapsing to scale=1e-8.
        w_min = w_f.amin(dim=-1, keepdim=True).clamp(max=0.0)
        w_max = w_f.amax(dim=-1, keepdim=True).clamp(min=0.0)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
        zp = torch.round(-w_min / scale).clamp(0, 15).to(torch.uint8)
        q = torch.round(w_f / scale + zp.float()).clamp(0, 15).to(torch.uint8)
        zeros = zp.squeeze(-1).contiguous()

    qweight = pack_ppu_marlin_int4(q.reshape(N, K))
    scales = scale.squeeze(-1).to(out_dtype).contiguous()
    return PackedW4A16Weight(
        qweight=qweight,
        scales=scales,
        zeros=zeros,
        group_size=group_size,
        in_features=K,
        out_features=N,
    )


def repack_awq_weights(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: Optional[torch.Tensor] = None,
    group_size: Optional[int] = None,
    awq_interleaved: bool = True,
    out_dtype: Optional[torch.dtype] = None,
) -> PackedW4A16Weight:
    """
    Repack a standard AutoAWQ / vLLM AWQ checkpoint into 810E 512B-coalesced format
    with zero re-quantization.

    Inputs (standard AWQ layout):
      - qweight: [K, N // 8] int32
      - scales : [K // G, N] fp16 or bf16
      - qzeros : [K // G, N // 8] int32 (optional; if None, uses symmetric zp=8)
    """
    if qweight.ndim != 2 or scales.ndim != 2:
        raise ValueError("AWQ qweight and scales must be 2D tensors")
    K, N8 = qweight.shape
    N = N8 * 8
    num_groups, N_s = scales.shape
    if N_s != N:
        raise ValueError(f"AWQ scales N ({N_s}) != qweight N ({N})")
    if num_groups <= 0 or K % num_groups != 0:
        raise ValueError(f"Invalid AWQ num_groups={num_groups} for K={K}")
    inferred_g = K // num_groups
    if group_size is None:
        group_size = inferred_g
    if group_size != inferred_g or group_size not in (32, 64, 128):
        raise ValueError(f"Invalid AWQ group_size={group_size} (inferred {inferred_g})")

    perm = _AWQ_NIBBLE_PERM if awq_interleaved else tuple(range(8))

    qw_unpacked = torch.empty((K, N8, 8), dtype=torch.uint8, device=qweight.device)
    for nibble_idx, pos in enumerate(perm):
        qw_unpacked[:, :, pos] = ((qweight >> (4 * nibble_idx)) & 0xF).to(torch.uint8)
    q_nk = qw_unpacked.reshape(K, N).transpose(0, 1).contiguous()
    qweight_packed = pack_ppu_marlin_int4(q_nk)

    target_dtype = out_dtype or (scales.dtype if scales.dtype in (torch.float16, torch.bfloat16) else torch.float16)
    scales_packed = scales.transpose(0, 1).to(target_dtype).contiguous()

    zeros_packed: Optional[torch.Tensor] = None
    if qzeros is not None:
        if qzeros.shape != (num_groups, N8):
            raise ValueError(f"AWQ qzeros shape {tuple(qzeros.shape)} != {(num_groups, N8)}")
        qz_unpacked = torch.empty((num_groups, N8, 8), dtype=torch.uint8, device=qzeros.device)
        for nibble_idx, pos in enumerate(perm):
            qz_unpacked[:, :, pos] = ((qzeros >> (4 * nibble_idx)) & 0xF).to(torch.uint8)
        zeros_packed = qz_unpacked.reshape(num_groups, N).transpose(0, 1).contiguous()

    return PackedW4A16Weight(
        qweight=qweight_packed,
        scales=scales_packed,
        zeros=zeros_packed,
        group_size=group_size,
        in_features=K,
        out_features=N,
    )


def repack_gptq_weights(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: Optional[torch.Tensor] = None,
    group_size: Optional[int] = None,
    zp_offset: int = 1,
    symmetric: bool = False,
    out_dtype: Optional[torch.dtype] = None,
) -> PackedW4A16Weight:
    """
    Repack a standard AutoGPTQ / vLLM / compressed-tensors GPTQ checkpoint into
    810E 512B-coalesced format with zero re-quantization.

    Inputs (standard GPTQ layout):
      - qweight: [K // 8, N] int32 (8 consecutive K-elements per int32)
      - scales : [K // G, N] fp16 or bf16
      - qzeros : [K // G, N // 8] int32 (optional; GPTQ v1 stores z in [0..15] with
                 effective zero-point z + 1 in [1..16] — NO 4-bit wraparound on z=15!
                 GPTQ v2 uses zp_offset = 0 for effective zero-point z in [0..15];
                 set symmetric=True for zp=8)
    """
    if qweight.ndim != 2 or scales.ndim != 2:
        raise ValueError("GPTQ qweight and scales must be 2D tensors")
    K8, N = qweight.shape
    K = K8 * 8
    num_groups, N_s = scales.shape
    if N_s != N:
        raise ValueError(f"GPTQ scales N ({N_s}) != qweight N ({N})")
    if num_groups <= 0 or K % num_groups != 0:
        raise ValueError(f"Invalid GPTQ num_groups={num_groups} for K={K}")
    inferred_g = K // num_groups
    if group_size is None:
        group_size = inferred_g
    if group_size != inferred_g or group_size not in (32, 64, 128):
        raise ValueError(f"Invalid GPTQ group_size={group_size} (inferred {inferred_g})")
    if zp_offset not in (0, 1):
        raise ValueError(f"zp_offset must be 0 (GPTQ v2) or 1 (GPTQ v1), got {zp_offset}")

    qw_unpacked = torch.empty((K8, 8, N), dtype=torch.uint8, device=qweight.device)
    for i in range(8):
        qw_unpacked[:, i, :] = ((qweight >> (4 * i)) & 0xF).to(torch.uint8)
    q_nk = qw_unpacked.reshape(K, N).transpose(0, 1).contiguous()
    qweight_packed = pack_ppu_marlin_int4(q_nk)

    target_dtype = out_dtype or (scales.dtype if scales.dtype in (torch.float16, torch.bfloat16) else torch.float16)
    scales_packed = scales.transpose(0, 1).to(target_dtype).contiguous()

    zeros_packed: Optional[torch.Tensor] = None
    if not symmetric and qzeros is not None:
        if qzeros.shape != (num_groups, N // 8):
            raise ValueError(f"GPTQ qzeros shape {tuple(qzeros.shape)} != {(num_groups, N // 8)}")
        qz_unpacked = torch.empty((num_groups, N // 8, 8), dtype=torch.uint8, device=qzeros.device)
        for i in range(8):
            # Do NOT mask with & 0xF after adding zp_offset: GPTQ v1 nibble 15 -> effective zp 16!
            qz_unpacked[:, :, i] = (((qzeros >> (4 * i)) & 0xF) + zp_offset).to(torch.uint8)
        zeros_packed = qz_unpacked.reshape(num_groups, N).transpose(0, 1).contiguous()

    return PackedW4A16Weight(
        qweight=qweight_packed,
        scales=scales_packed,
        zeros=zeros_packed,
        group_size=group_size,
        in_features=K,
        out_features=N,
    )


def w4a16_dequantize(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """
    Dequantize 810E 512B-coalesced packed W4A16 weights into a [N, K] FP16/BF16 tensor.
    """
    if not qweight.is_cuda or not scales.is_cuda:
        raise ValueError("qweight and scales must be CUDA/PPU tensors")
    N, K = _validate_packed_tensors(qweight, scales, zeros, group_size, qweight.device)
    dtype_code = _dtype_to_code(scales.dtype)

    qweight = _ensure_aligned_contiguous(qweight, 16)
    scales = _ensure_aligned_contiguous(scales, 16)
    if zeros is not None:
        zeros = _ensure_aligned_contiguous(zeros.to(torch.uint8), 16)

    out_w = torch.empty((N, K), dtype=scales.dtype, device=qweight.device)
    lib = _load_library()
    stream = torch.cuda.current_stream(qweight.device).cuda_stream

    rc = lib.ppu_w4a16_dequantize(
        qweight.device.index,
        ctypes.c_void_p(stream),
        ctypes.c_void_p(qweight.data_ptr()),
        ctypes.c_void_p(scales.data_ptr()),
        ctypes.c_void_p(zeros.data_ptr() if zeros is not None else 0),
        ctypes.c_void_p(out_w.data_ptr()),
        N,
        K,
        group_size,
        dtype_code,
    )
    if rc != 0:
        err_msg = lib.ppu_w4a16_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"ppu_w4a16_dequantize failed (rc={rc}): {err_msg}")
    return out_w


def w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
    mode: str = "auto",
    decode_max_m: int = DEFAULT_DECODE_MAX_M,
    marlin_max_m: int = DEFAULT_MARLIN_MAX_M,
) -> torch.Tensor:
    """
    Fused W4A16 linear projection on PPU-ZW810E (ppu_10):
      Y[..., N] = X[..., K] @ dequant(qweight, scales, zeros)^T + bias

    Parameters:
      x          : [..., K] FP16 or BF16 CUDA tensor (automatically aligned if shifted view)
      qweight    : [N_tiles, K_tiles_128, 32, 4] int32 810E warp-tiled packed weight
      scales     : [N, K // group_size] FP16 or BF16 (matching x.dtype)
      zeros      : [N, K // group_size] uint8 (0..16) or None (symmetric zp=8)
      bias       : [N] (fused in kernel) or broadcastable tensor e.g. [M, N] (added accurately)
      group_size : 32, 64, or 128
      mode       : "auto" | "decode" | "marlin" | "dequant_matmul"
    """
    if not x.is_cuda or not qweight.is_cuda or not scales.is_cuda:
        raise ValueError("x, qweight, and scales must be CUDA/PPU tensors")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"x.dtype must be float16 or bfloat16, got {x.dtype}")
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")

    N, K_w = _validate_packed_tensors(qweight, scales, zeros, group_size, x.device)
    orig_shape = x.shape
    K = orig_shape[-1]
    if K != K_w:
        raise ValueError(f"Incompatible K: x has {K}, scales implies {K_w}")

    if scales.dtype != x.dtype:
        scales = scales.to(x.dtype)

    out_shape = (*orig_shape[:-1], N)

    x_2d = _ensure_aligned_contiguous(x.reshape(-1, K), 16)
    M = x_2d.shape[0]
    if M == 0:
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        if bias is not None:
            if bias.device != x.device:
                raise ValueError("bias must be on the same CUDA/PPU device as x")
            bcast = torch.broadcast_shapes(out_shape, bias.shape)
            if bcast != out_shape:
                raise ValueError(f"bias shape {tuple(bias.shape)} expands output shape {out_shape} to {bcast}")
        return out

    # Fuse ALL broadcastable bias shapes directly in FP32 before rounding to FP16/BF16:
    # - 1D [N] or singleton-leading-dim [1, ..., N] -> bias_row_stride = 0
    # - General ND [M, N] / [B, S, N]              -> expanded [M, N], bias_row_stride = N
    fused_bias: Optional[torch.Tensor] = None
    bias_row_stride = 0
    if bias is not None:
        if bias.device != x.device:
            raise ValueError("bias must be on the same CUDA/PPU device as x")
        if bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        try:
            bcast = torch.broadcast_shapes(out_shape, bias.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"bias shape {tuple(bias.shape)} is not broadcastable to output shape {out_shape}"
            ) from exc
        if bcast != out_shape:
            raise ValueError(
                f"bias shape {tuple(bias.shape)} expands output shape {out_shape} to {bcast}"
            )
        if bias.numel() == N and bias.shape[-1] == N:
            fused_bias = _ensure_aligned_contiguous(bias.reshape(N), 16)
            bias_row_stride = 0
        else:
            fused_bias = _ensure_aligned_contiguous(bias.expand(out_shape).reshape(M, N), 16)
            bias_row_stride = N

    qweight = _ensure_aligned_contiguous(qweight, 16)
    scales = _ensure_aligned_contiguous(scales, 16)
    if zeros is not None:
        zeros = _ensure_aligned_contiguous(zeros.to(torch.uint8), 16)

    if mode == "auto":
        if M <= decode_max_m:
            selected = "decode"
        elif M <= marlin_max_m and (N * K) > (4096 * 4096):
            selected = "marlin"
        else:
            selected = "dequant_matmul"
    else:
        selected = mode

    if selected == "dequant_matmul":
        w_deq = w4a16_dequantize(qweight, scales, zeros, group_size=group_size)
        if fused_bias is not None:
            # Accumulate matmul + bias in FP32 before rounding to FP16/BF16 so
            # cancellation like 4097.0 - 4096.0 == 1.0 matches CUDA epilogue identically!
            y_f32 = F.linear(x_2d.float(), w_deq.float())
            if bias_row_stride == 0:
                y_f32 = y_f32 + fused_bias.float()
            else:
                y_f32 = y_f32 + fused_bias.float()
            return y_f32.to(x.dtype).reshape(out_shape)
        return F.linear(x_2d, w_deq).reshape(out_shape)

    if selected == "decode":
        c_mode = PPU_W4A16_MODE_DECODE
    elif selected in ("marlin", "wmma"):
        c_mode = PPU_W4A16_MODE_MARLIN_MMA
    else:
        raise ValueError(f"Unknown mode '{mode}'; expected auto, decode, marlin, or dequant_matmul")

    y_2d = torch.empty((M, N), dtype=x.dtype, device=x.device)
    lib = _load_library()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    dtype_code = _dtype_to_code(x.dtype)

    rc = lib.ppu_w4a16_gemm(
        x.device.index,
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x_2d.data_ptr()),
        ctypes.c_void_p(qweight.data_ptr()),
        ctypes.c_void_p(scales.data_ptr()),
        ctypes.c_void_p(zeros.data_ptr() if zeros is not None else 0),
        ctypes.c_void_p(fused_bias.data_ptr() if fused_bias is not None else 0),
        ctypes.c_void_p(y_2d.data_ptr()),
        M,
        N,
        K,
        group_size,
        dtype_code,
        c_mode,
        bias_row_stride,
    )
    if rc != 0:
        err_msg = lib.ppu_w4a16_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"ppu_w4a16_gemm failed (rc={rc}): {err_msg}")
    return y_2d.reshape(out_shape)


def w4a16_dequantize_ref_fp32(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Pure PyTorch FP32 reference dequantization for verification."""
    N, num_groups = scales.shape
    K = num_groups * group_size
    q = unpack_nibbles_n_k(qweight, N, K).float()
    q_g = q.reshape(N, num_groups, group_size)
    s_g = scales.float().unsqueeze(-1)
    if zeros is None:
        w = (q_g - 8.0) * s_g
    else:
        z_g = zeros.float().unsqueeze(-1)
        w = (q_g - z_g) * s_g
    return w.reshape(N, K)
