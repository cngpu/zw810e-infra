"""
ppu_opt.determinism — Batch-Invariant Determinism Guard for Zhenwu 810E (PPU-ZW810E / ppu_10).

Solves BOTH empirically measured sources of Batch-1 vs Batch-N numerical drift on 810E:
  1. GEMM / Linear drift (BF16/FP16/FP32) caused by cuBLAS/HGBLAS switching GEMV/tile/split-K
     kernels across batch sizes M — solved via a fixed-reduction-order, split-K-free Triton GEMM
     kernel (BLOCK_K=32, allow_tf32=False), covering 2D@2D, ND@2D, 2D@ND, and ND@MD.
  2. Attention drift in FlashAttention-2 and PyTorch SDPA caused by split-KV heuristics changing
     with batch size — solved via a fixed-tile, split-KV-free Triton FlashAttention-2 forward
     kernel supporting:
       - Top-left causal alignment (`is_causal=True` in PyTorch SDPA)
       - Bottom-right causal alignment (`causal=True` in `flash_attn_func`)
       - Separate Q/K head dim (`D_qk`) and V head dim (`D_v`)
       - Exact PyTorch semantics for `enable_gqa`, `dropout_p`, full-masked rows (0.0, no NaN),
         `out=`, autograd backward preservation, and pre-existing hook chaining.
"""

from __future__ import annotations

import inspect
import math
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

# Module-level fallback originals (used only when calling batch_invariant_* helpers directly
# outside `batch_invariant_mode()`). Inside `batch_invariant_mode()`, we capture the currently
# active functions on enter so pre-existing monkey-patches/hooks are preserved and restored!
_IMPORT_F_LINEAR = F.linear
_IMPORT_TORCH_MATMUL = torch.matmul
_IMPORT_TORCH_MM = torch.mm
_IMPORT_TORCH_ADDMM = torch.addmm
_IMPORT_F_SDPA = F.scaled_dot_product_attention

try:
    import flash_attn as _flash_attn_mod

    _IMPORT_FLASH_ATTN_FUNC = getattr(_flash_attn_mod, "flash_attn_func", None)
except Exception:
    _flash_attn_mod = None
    _IMPORT_FLASH_ATTN_FUNC = None

_STATE_LOCK = threading.RLock()
_REF_COUNT = 0
_ACTIVE_SAVED: Optional[Dict[str, Any]] = None


def _orig(key: str) -> Any:
    if _ACTIVE_SAVED is not None and key in _ACTIVE_SAVED:
        return _ACTIVE_SAVED[key]
    defaults = {
        "linear": _IMPORT_F_LINEAR,
        "matmul": _IMPORT_TORCH_MATMUL,
        "mm": _IMPORT_TORCH_MM,
        "addmm": _IMPORT_TORCH_ADDMM,
        "sdpa": _IMPORT_F_SDPA,
        "flash_attn_func": _IMPORT_FLASH_ATTN_FUNC,
    }
    return defaults[key]


def _needs_autograd(*tensors: Any) -> bool:
    if not torch.is_grad_enabled():
        return False
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.requires_grad:
            return True
    return False


# =============================================================================
# Triton Fixed-Reduction-Order Kernels (No Split-K, No Split-KV, No M-Switching)
# =============================================================================
if _HAS_TRITON:

    @triton.jit
    def _bi_gemm_kernel(
        a_ptr,
        b_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < K
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + k_idx[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc += tl.dot(a, b, allow_tf32=False)

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bias[None, :]

        c = acc.to(c_ptr.dtype.element_ty)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            c,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _bi_flash_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_om,
        stride_od,
        H_q,
        GQA_RATIO,
        Q_LEN,
        KV_LEN,
        HEAD_DIM_QK,
        HEAD_DIM_V,
        SM_SCALE,
        IS_CAUSAL: tl.constexpr,
        CAUSAL_ALIGN_BOTTOM_RIGHT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D_QK: tl.constexpr,
        BLOCK_D_V: tl.constexpr,
    ):
        """
        Fixed-tile, split-KV-free FlashAttention-2 forward kernel.
        Supports:
          - Top-left causal alignment (CAUSAL_ALIGN_BOTTOM_RIGHT=False, PyTorch SDPA)
          - Bottom-right causal alignment (CAUSAL_ALIGN_BOTTOM_RIGHT=True, flash_attn)
          - Distinct Q/K head dim (HEAD_DIM_QK) and V head dim (HEAD_DIM_V)
          - Safe 0.0 output on fully masked rows (no NaNs).
        """
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_q
        hq = pid_bh - b * H_q
        hkv = hq // GQA_RATIO

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_dqk = tl.arange(0, BLOCK_D_QK)
        offs_dv = tl.arange(0, BLOCK_D_V)
        mask_m = offs_m < Q_LEN
        mask_dqk = offs_dqk < HEAD_DIM_QK
        mask_dv = offs_dv < HEAD_DIM_V

        q_base = q_ptr + b * stride_qb + hq * stride_qh
        k_base = k_ptr + b * stride_kb + hkv * stride_kh
        v_base = v_ptr + b * stride_vb + hkv * stride_vh
        o_base = o_ptr + b * stride_ob + hq * stride_oh

        q = tl.load(
            q_base + offs_m[:, None] * stride_qm + offs_dqk[None, :] * stride_qd,
            mask=mask_m[:, None] & mask_dqk[None, :],
            other=0.0,
        )

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D_V), dtype=tl.float32)

        if IS_CAUSAL:
            causal_offset = (KV_LEN - Q_LEN) if CAUSAL_ALIGN_BOTTOM_RIGHT else 0
            kv_end = tl.minimum(KV_LEN, tl.maximum(0, causal_offset + (pid_m + 1) * BLOCK_M))
        else:
            causal_offset = 0
            kv_end = KV_LEN

        offs_n_base = tl.arange(0, BLOCK_N)
        for start_n in range(0, kv_end, BLOCK_N):
            offs_n = start_n + offs_n_base
            mask_n = offs_n < KV_LEN

            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_dqk[None, :] * stride_kd,
                mask=mask_n[:, None] & mask_dqk[None, :],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), allow_tf32=False) * SM_SCALE

            valid = mask_n[None, :]
            if IS_CAUSAL:
                valid = valid & (offs_n[None, :] <= (offs_m[:, None] + causal_offset))
            qk = tl.where(valid, qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            row_valid = m_new > float("-inf")
            alpha = tl.where(row_valid & (m_i > float("-inf")), tl.exp(m_i - m_new), 0.0)
            p = tl.where(row_valid[:, None] & valid, tl.exp(qk - m_new[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_dv[None, :] * stride_vd,
                mask=mask_n[:, None] & mask_dv[None, :],
                other=0.0,
            )
            acc += tl.dot(p.to(v.dtype), v, allow_tf32=False)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = (acc * inv_l[:, None]).to(o_ptr.dtype.element_ty)
        tl.store(
            o_base + offs_m[:, None] * stride_om + offs_dv[None, :] * stride_od,
            out,
            mask=mask_m[:, None] & mask_dv[None, :],
        )


def _bi_gemm_2d(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batch-invariant 2D GEMM: C[M, N] = A[M, K] @ B[K, N] (+ bias[N])."""
    if (
        not _HAS_TRITON
        or not a.is_cuda
        or not b.is_cuda
        or a.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or a.dtype != b.dtype
    ):
        out = _orig("matmul")(a, b)
        if bias is not None:
            out = out + bias
        return out

    M, K = a.shape
    K_b, N = b.shape
    if K != K_b:
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({M}x{K} and {K_b}x{N})")

    if M == 0 or N == 0 or K == 0:
        out = torch.zeros((M, N), device=a.device, dtype=a.dtype)
        if bias is not None and M > 0 and N > 0:
            out = out + bias
        return out

    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    has_bias = bias is not None and bias.ndim == 1 and bias.shape[0] == N
    bias_arg = bias.contiguous() if has_bias else c

    BLOCK_M = 32
    BLOCK_N = 64
    BLOCK_K = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    _bi_gemm_kernel[grid](
        a,
        b,
        bias_arg,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        HAS_BIAS=has_bias,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    if bias is not None and not has_bias:
        c = c + bias
    return c


def batch_invariant_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in batch-invariant replacement for `torch.nn.functional.linear`."""
    if (
        _needs_autograd(input, weight, bias)
        or not input.is_cuda
        or not weight.is_cuda
        or input.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or input.dtype != weight.dtype
    ):
        return _orig("linear")(input, weight, bias)

    orig_shape = input.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x_2d = input.reshape(-1, K)
    out_2d = _bi_gemm_2d(x_2d, weight.t(), bias=bias)
    return out_2d.reshape(*orig_shape[:-1], N)


def _copy_to_out(res: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    if out.dtype != res.dtype:
        raise RuntimeError(f"Expected out tensor to have dtype {res.dtype}, but got {out.dtype} instead")
    if out.device != res.device:
        raise RuntimeError(f"Expected out tensor to be on device {res.device}, but got {out.device} instead")
    out.resize_(res.shape)
    out.copy_(res)
    return out


def batch_invariant_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in batch-invariant replacement for `torch.matmul` (preserving `out=` and autograd)."""
    if (
        _needs_autograd(a, b)
        or not a.is_cuda
        or not b.is_cuda
        or a.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or a.dtype != b.dtype
    ):
        if out is not None:
            return _orig("matmul")(a, b, out=out)
        return _orig("matmul")(a, b)

    res: Optional[torch.Tensor] = None
    if a.ndim == 2 and b.ndim == 2:
        res = _bi_gemm_2d(a, b)
    elif a.ndim >= 3 and b.ndim == 2:
        orig_shape = a.shape
        res = _bi_gemm_2d(a.reshape(-1, orig_shape[-1]), b).reshape(*orig_shape[:-1], b.shape[-1])
    elif a.ndim == 1 and b.ndim == 2:
        res = _bi_gemm_2d(a.unsqueeze(0), b).squeeze(0)
    elif a.ndim == 2 and b.ndim == 1:
        res = _bi_gemm_2d(a, b.unsqueeze(1)).squeeze(1)
    elif a.ndim >= 2 and b.ndim >= 2 and (a.ndim >= 3 or b.ndim >= 3):
        # Covers 2D@3D, 3D@3D, and arbitrary ND@MD with identical fixed-tile 2D GEMM per slice!
        a_batch = a.shape[:-2]
        b_batch = b.shape[:-2]
        out_batch = torch.broadcast_shapes(a_batch, b_batch)
        a_exp = a.expand(*out_batch, a.shape[-2], a.shape[-1]).reshape(-1, a.shape[-2], a.shape[-1])
        b_exp = b.expand(*out_batch, b.shape[-2], b.shape[-1]).reshape(-1, b.shape[-2], b.shape[-1])
        slices = [_bi_gemm_2d(a_exp[i], b_exp[i]) for i in range(a_exp.shape[0])]
        res = torch.stack(slices, dim=0).reshape(*out_batch, a.shape[-2], b.shape[-1])
    else:
        if out is not None:
            return _orig("matmul")(a, b, out=out)
        return _orig("matmul")(a, b)

    if out is not None:
        return _copy_to_out(res, out)
    return res


def _batch_invariant_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        _needs_autograd(a, b)
        or not a.is_cuda
        or not b.is_cuda
        or a.ndim != 2
        or b.ndim != 2
        or a.dtype != b.dtype
        or a.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        if out is not None:
            return _orig("mm")(a, b, out=out)
        return _orig("mm")(a, b)

    res = _bi_gemm_2d(a, b)
    if out is not None:
        return _copy_to_out(res, out)
    return res


def _batch_invariant_addmm(
    input: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        _needs_autograd(input, mat1, mat2)
        or not mat1.is_cuda
        or not mat2.is_cuda
        or mat1.ndim != 2
        or mat2.ndim != 2
        or mat1.dtype != mat2.dtype
        or mat1.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        if out is not None:
            return _orig("addmm")(input, mat1, mat2, beta=beta, alpha=alpha, out=out)
        return _orig("addmm")(input, mat1, mat2, beta=beta, alpha=alpha)

    if alpha == 1.0 and beta == 1.0 and input.ndim == 1 and input.shape[0] == mat2.shape[1] and input.dtype == mat1.dtype:
        res = _bi_gemm_2d(mat1, mat2, bias=input)
    else:
        prod = _bi_gemm_2d(mat1, mat2)
        if alpha != 1.0:
            prod = prod * alpha
        if beta != 0.0:
            res = prod + (input * beta if beta != 1.0 else input)
        else:
            res = prod

    if out is not None:
        return _copy_to_out(res, out)
    return res


def _next_power_of_2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _deterministic_sdpa_fallback(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    scale: Optional[float],
    enable_gqa: bool,
    causal_align_bottom_right: bool,
) -> torch.Tensor:
    """
    Per-batch-item deterministic FP32 fallback (for custom attn_mask, D > 256, or CPU).
    Handles full-masked rows safely (outputs 0.0, never NaN) and distinct Dv != Dqk.
    """
    B, H_q, Q_len, D_qk = query.shape
    H_kv = key.shape[1]
    KV_len = key.shape[2]
    if H_q != H_kv:
        if not enable_gqa and H_kv != 1:
            raise RuntimeError(
                f"Expected query and key/value to have the same number of heads when "
                f"enable_gqa=False (unless kv_heads == 1 for broadcasting), got H_q={H_q} and H_kv={H_kv}"
            )
        if H_q % H_kv != 0:
            raise RuntimeError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
        rep = H_q // H_kv
        key_use = key.repeat_interleave(rep, dim=1)
        val_use = value.repeat_interleave(rep, dim=1)
    else:
        key_use, val_use = key, value

    # Validate attn_mask ndim and broadcasting per exact PyTorch SDPA semantics:
    #   - 1D [K] or 2D [Q, K]: broadcast across (B, H)
    #   - 3D [H, Q, K]: ALWAYS head-dim + (Q, K), broadcast as [1, H, Q, K] (NEVER batch-sliced!)
    #   - 4D [B_m, H_m, Q_m, K_m]: slice batch dim iff B_m == B, else require B_m == 1
    if attn_mask is not None and attn_mask.ndim not in (1, 2, 3, 4):
        sdpa_kwargs: Dict[str, Any] = {
            "attn_mask": attn_mask,
            "dropout_p": 0.0,
            "is_causal": is_causal,
            "scale": scale,
        }
        if enable_gqa:
            sdpa_kwargs["enable_gqa"] = True
        return _orig("sdpa")(query, key, value, **sdpa_kwargs)

    sm_scale = (1.0 / math.sqrt(D_qk)) if scale is None else float(scale)
    outs = []
    for b in range(B):
        qb = query[b : b + 1].float()
        kb = key_use[b : b + 1].float()
        vb = val_use[b : b + 1].float()
        scores = _orig("matmul")(qb, kb.transpose(-2, -1)) * sm_scale
        if is_causal:
            offset = (KV_len - Q_len) if causal_align_bottom_right else 0
            q_pos = torch.arange(Q_len, device=query.device)[:, None]
            k_pos = torch.arange(KV_len, device=query.device)[None, :]
            causal_mask = k_pos > (q_pos + offset)
            scores = scores.masked_fill(causal_mask, float("-inf"))
        if attn_mask is not None:
            if attn_mask.ndim == 4:
                if attn_mask.shape[0] == B:
                    m_b = attn_mask[b : b + 1]
                elif attn_mask.shape[0] == 1:
                    m_b = attn_mask
                else:
                    # Incompatible 4D batch dim — delegate to PyTorch for exact error/broadcasting
                    sdpa_kwargs = {"attn_mask": attn_mask, "dropout_p": 0.0, "is_causal": is_causal, "scale": scale}
                    if enable_gqa:
                        sdpa_kwargs["enable_gqa"] = True
                    return _orig("sdpa")(query, key, value, **sdpa_kwargs)
            elif attn_mask.ndim == 3:
                # PyTorch SDPA 3D attn_mask is ALWAYS [H, Q, K] -> broadcast as [1, H, Q, K]
                m_b = attn_mask.unsqueeze(0)
            else:
                m_b = attn_mask
            try:
                if m_b.dtype == torch.bool:
                    scores = scores.masked_fill(~m_b, float("-inf"))
                else:
                    scores = scores + m_b.float()
            except RuntimeError:
                sdpa_kwargs = {"attn_mask": attn_mask, "dropout_p": 0.0, "is_causal": is_causal, "scale": scale}
                if enable_gqa:
                    sdpa_kwargs["enable_gqa"] = True
                return _orig("sdpa")(query, key, value, **sdpa_kwargs)

        # Guard fully-masked rows (all -inf) -> return 0.0 matching PyTorch SDPA (no NaN!)
        all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        safe_scores = scores.masked_fill(all_masked, 0.0)
        probs = torch.softmax(safe_scores, dim=-1).masked_fill(all_masked, 0.0)
        ob = _orig("matmul")(probs, vb).to(query.dtype)
        outs.append(ob)
    return torch.cat(outs, dim=0)


def batch_invariant_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
    *,
    _causal_align_bottom_right: bool = False,
) -> torch.Tensor:
    """
    Drop-in batch-invariant replacement for `torch.nn.functional.scaled_dot_product_attention`.
    Input layout: [B, H, S, D] (also handles unbatched [H, S, D]).
    Uses PyTorch TOP-LEFT causal alignment by default (`_causal_align_bottom_right=False`).
    """
    # Preserve autograd and dropout semantics cleanly
    if _needs_autograd(query, key, value, attn_mask) or dropout_p != 0.0:
        sdpa_kwargs: Dict[str, Any] = {
            "attn_mask": attn_mask,
            "dropout_p": dropout_p,
            "is_causal": is_causal,
            "scale": scale,
        }
        if enable_gqa:
            sdpa_kwargs["enable_gqa"] = True
        return _orig("sdpa")(query, key, value, **sdpa_kwargs)

    if is_causal and attn_mask is not None:
        raise RuntimeError("Explicit attn_mask should not be set when is_causal=True")

    unbatched = query.ndim == 3
    if unbatched:
        query = query.unsqueeze(0)
        key = key.unsqueeze(0)
        value = value.unsqueeze(0)

    B, H_q, Q_len, D_qk = query.shape
    _, H_kv, KV_len, D_k = key.shape
    _, H_v, KV_len_v, D_v = value.shape
    if D_qk != D_k or KV_len != KV_len_v or H_kv != H_v:
        raise RuntimeError(
            f"Incompatible SDPA tensor shapes: Q={tuple(query.shape)}, K={tuple(key.shape)}, V={tuple(value.shape)}"
        )

    # Match PyTorch strict enable_gqa=False semantics while allowing standard H_kv == 1 broadcast!
    if H_q != H_kv:
        if not enable_gqa and H_kv != 1:
            raise RuntimeError(
                f"Expected query and key/value to have the same number of heads when "
                f"enable_gqa=False (unless kv_heads == 1 for broadcasting), got H_q={H_q} and H_kv={H_kv}"
            )
        if H_q % H_kv != 0:
            raise RuntimeError(f"Number of query heads ({H_q}) must be divisible by KV heads ({H_kv})")

    if (
        not _HAS_TRITON
        or not query.is_cuda
        or attn_mask is not None
        or query.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or query.dtype != key.dtype
        or query.dtype != value.dtype
        or D_qk > 256
        or D_v > 256
        or Q_len == 0
        or KV_len == 0
    ):
        out = _deterministic_sdpa_fallback(
            query,
            key,
            value,
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
            causal_align_bottom_right=_causal_align_bottom_right,
        )
        return out.squeeze(0) if unbatched else out

    gqa_ratio = H_q // H_kv
    sm_scale = (1.0 / math.sqrt(D_qk)) if scale is None else float(scale)

    BLOCK_D_QK = max(16, _next_power_of_2(D_qk))
    BLOCK_D_V = max(16, _next_power_of_2(D_v))
    # BLOCK_M depends ONLY on Q_len (never on batch size B!)
    BLOCK_M = 16 if Q_len <= 16 else 64
    BLOCK_N = 64

    # Allocate output with V's head_dim (D_v), NOT Q's head_dim (D_qk)!
    out = torch.empty((B, H_q, Q_len, D_v), device=query.device, dtype=query.dtype)
    grid = (triton.cdiv(Q_len, BLOCK_M), B * H_q)

    _bi_flash_attn_fwd_kernel[grid](
        query,
        key,
        value,
        out,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        H_q,
        gqa_ratio,
        Q_len,
        KV_len,
        D_qk,
        D_v,
        sm_scale,
        IS_CAUSAL=is_causal,
        CAUSAL_ALIGN_BOTTOM_RIGHT=_causal_align_bottom_right,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D_QK=BLOCK_D_QK,
        BLOCK_D_V=BLOCK_D_V,
        num_warps=4,
        num_stages=2,
    )
    return out.squeeze(0) if unbatched else out


def batch_invariant_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Drop-in batch-invariant replacement for `flash_attn.flash_attn_func`.
    Input layout: [B, S, H, D]. Uses BOTTOM-RIGHT causal alignment matching flash_attn!
    Preserves autograd, dropout, return_attn_probs tuples, window_size, alibi_slopes,
    and extra kwargs (such as softcap) without silently dropping any argument.
    """
    orig_fa = _orig("flash_attn_func")

    # Never silently swallow unknown keyword arguments (even if their value is False/0/None!)
    if kwargs:
        if orig_fa is not None:
            sig = inspect.signature(orig_fa)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if not accepts_var_kw:
                accepted = set(sig.parameters.keys())
                for k_name in kwargs:
                    if k_name not in accepted:
                        raise TypeError(
                            f"flash_attn_func() got an unexpected keyword argument '{k_name}'"
                        )
        else:
            bad = next(iter(kwargs))
            raise TypeError(f"flash_attn_func() got an unexpected keyword argument '{bad}'")

    # Preserve autograd, dropout RNG, or multi-value return_attn_probs tuple directly
    if _needs_autograd(q, k, v) or dropout_p != 0.0 or return_attn_probs:
        if orig_fa is None:
            raise RuntimeError("flash_attn_func unavailable")
        return orig_fa(
            q,
            k,
            v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=True,
            return_attn_probs=return_attn_probs,
            **kwargs,
        )

    # Check if any non-default exotic feature is requested (e.g. window_size, alibi_slopes, softcap)
    has_extra_feature = any(
        val not in (None, False, 0, 0.0) for val in kwargs.values()
    )
    if alibi_slopes is not None or window_size != (-1, -1) or has_extra_feature:
        if orig_fa is None:
            raise RuntimeError("flash_attn_func unavailable for exotic arguments")
        outs = []
        B = q.shape[0]
        for b in range(B):
            slopes_b = (
                alibi_slopes[b : b + 1]
                if (alibi_slopes is not None and alibi_slopes.ndim == 2 and alibi_slopes.shape[0] == B)
                else alibi_slopes
            )
            ob = orig_fa(
                q[b : b + 1],
                k[b : b + 1],
                v[b : b + 1],
                dropout_p=0.0,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                alibi_slopes=slopes_b,
                deterministic=True,
                return_attn_probs=False,
                **kwargs,
            )
            outs.append(ob)
        return torch.cat(outs, dim=0)

    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    out_bhsd = batch_invariant_sdpa(
        qt,
        kt,
        vt,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=causal,
        scale=softmax_scale,
        enable_gqa=(qt.shape[1] != kt.shape[1]),
        _causal_align_bottom_right=True,
    )
    return out_bhsd.transpose(1, 2).contiguous()


def _install_patches() -> None:
    global _ACTIVE_SAVED
    # Capture currently active functions at entry so pre-existing hooks are cleanly chained & restored!
    saved: Dict[str, Any] = {
        "linear": F.linear,
        "matmul": torch.matmul,
        "mm": torch.mm,
        "addmm": torch.addmm,
        "sdpa": F.scaled_dot_product_attention,
    }
    if _flash_attn_mod is not None and hasattr(_flash_attn_mod, "flash_attn_func"):
        saved["flash_attn_func"] = _flash_attn_mod.flash_attn_func
    _ACTIVE_SAVED = saved

    F.linear = batch_invariant_linear  # type: ignore[assignment]
    torch.matmul = batch_invariant_matmul  # type: ignore[assignment]
    torch.mm = _batch_invariant_mm  # type: ignore[assignment]
    torch.addmm = _batch_invariant_addmm  # type: ignore[assignment]
    F.scaled_dot_product_attention = batch_invariant_sdpa  # type: ignore[assignment]
    if _flash_attn_mod is not None and "flash_attn_func" in saved:
        _flash_attn_mod.flash_attn_func = batch_invariant_flash_attn  # type: ignore[assignment]


def _restore_patches() -> None:
    global _ACTIVE_SAVED
    if _ACTIVE_SAVED is None:
        return
    saved = _ACTIVE_SAVED
    _ACTIVE_SAVED = None

    F.linear = saved["linear"]
    torch.matmul = saved["matmul"]
    torch.mm = saved["mm"]
    torch.addmm = saved["addmm"]
    F.scaled_dot_product_attention = saved["sdpa"]
    if _flash_attn_mod is not None and "flash_attn_func" in saved:
        _flash_attn_mod.flash_attn_func = saved["flash_attn_func"]


def enable_batch_invariant_mode() -> None:
    """Globally enable 810E batch-invariant determinism mode (reference-counted)."""
    global _REF_COUNT
    with _STATE_LOCK:
        if _REF_COUNT == 0:
            _install_patches()
        _REF_COUNT += 1


def disable_batch_invariant_mode(force: bool = False) -> None:
    """Disable 810E batch-invariant determinism mode (restores previously active ops at count 0)."""
    global _REF_COUNT
    with _STATE_LOCK:
        if force:
            _REF_COUNT = 0
            _restore_patches()
            return
        if _REF_COUNT > 0:
            _REF_COUNT -= 1
            if _REF_COUNT == 0:
                _restore_patches()


def is_batch_invariant_mode() -> bool:
    """Return True if batch-invariant determinism mode is currently active."""
    with _STATE_LOCK:
        return _REF_COUNT > 0


@contextmanager
def batch_invariant_mode() -> Iterator[None]:
    """Re-entrant context manager enabling bit-exact batch-invariant Linear & Attention on 810E."""
    enable_batch_invariant_mode()
    try:
        yield
    finally:
        disable_batch_invariant_mode()
