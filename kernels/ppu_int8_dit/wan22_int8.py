"""
Drop-in W8A8 Dynamic INT8 Linear & Reversible DiT / Wan2.2 / VLA Inference Engine
for Alibaba T-Head Zhenwu 810E (PPU-ZW810E, sm_80 / ppu_10).

Provides:
- ``PPUInt8Linear``: Per-output-channel symmetric INT8 weight quantization (2x HBM weight
  reduction vs BF16), optional SmoothQuant alpha migration, ``torch._int_mm`` INT8 Tensor Core
  GEMM (up to 260 TOPs on 810E), fused dynamic activation quant & fused INT32 dequant + gated
  residual epilogue, automatic padding/fallback for ``M <= 16``, odd ``K``/``N``, zero-dim
  linears, and K-chunked FP64 accumulation for ``K > 133144`` (zero INT32 overflow).
- ``forward_quantized(x_q, row_scale, gate=None, residual=None)``: Enables quantize-once reuse
  across Q/K/V projections directly from ``fused_adaln_dynamic_quant_int8``!
- ``compute_smoothquant_scale(act_absmax, weight, alpha=0.5)``: SmoothQuant migration helper.
- Reversible, two-phase atomic ``enable_dit_int8_inference(model, ...)`` and
  ``restore_dit_int8_inference(model)`` with shared-module alias preservation, ``nn.Linear``
  subclass preservation, and strict signature/structure-checked block fusion.
"""

from __future__ import annotations

import inspect
import math
import types
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import (
    _is_pytorch_broadcastable_to,
    fused_adaln_dynamic_quant_int8,
    fused_dynamic_quant_int8,
    fused_int32_dequant_epilogue,
)

DEFAULT_SKIP_MODULES: Tuple[str, ...] = (
    "patch_embedding",
    "time_embedding",
    "time_projection",
    "text_embedding",
    "head",
)

# Max safe inner dimension K for signed int8 in [-128, 127] x [-128, 127] accumulated in int32:
# INT32_MAX // (128 * 128) = 2147483647 // 16384 = 131071.
_MAX_SAFE_INT32_K = 131071
_INT32_CHUNK_K = 131056  # largest multiple of 16 <= _MAX_SAFE_INT32_K


def compute_smoothquant_scale(
    act_absmax: torch.Tensor,
    weight: torch.Tensor,
    alpha: float = 0.5,
    min_scale: float = 1e-5,
) -> torch.Tensor:
    """Compute per-input-channel SmoothQuant migration scale ``s``:

    ``s_j = max(|X_j|)^alpha / max(|W_{:, j}|)^(1 - alpha)``

    Passing ``smooth_scale=s`` to ``PPUInt8Linear.from_linear`` migrates activation
    outliers into weights: ``Y = (X * diag(s)^{-1}) @ (W * diag(s))^T``.
    """
    if act_absmax.ndim != 1 or weight.ndim != 2 or act_absmax.shape[0] != weight.shape[1]:
        raise ValueError(
            f"act_absmax {tuple(act_absmax.shape)} must match weight in_features {tuple(weight.shape)}"
        )
    if not math.isfinite(float(alpha)):
        raise ValueError(f"alpha must be finite, got {alpha}")
    if not math.isfinite(float(min_scale)) or float(min_scale) <= 0.0:
        raise ValueError(f"min_scale must be strictly positive and finite, got {min_scale}")

    a_raw = act_absmax.detach().float()
    w_raw = weight.detach().float()
    if a_raw.numel() > 0:
        if not bool(torch.isfinite(a_raw).all().item()) or bool((a_raw < 0).any().item()):
            raise ValueError("act_absmax entries must be finite and non-negative")
    if w_raw.numel() > 0:
        if not bool(torch.isfinite(w_raw).all().item()):
            raise ValueError("weight entries must be finite")

    a = a_raw.clamp(min=min_scale)
    if w_raw.shape[0] == 0:
        w = torch.full((w_raw.shape[1],), min_scale, dtype=torch.float32, device=w_raw.device)
    else:
        w = w_raw.abs().amax(dim=0).clamp(min=min_scale)
    s = (a.pow(float(alpha)) / w.pow(1.0 - float(alpha))).clamp(min=min_scale)
    return s


def _apply_gate_residual_fallback(
    val: torch.Tensor,
    gate: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    out_f = val.float()
    if gate is not None:
        g = gate.float()
        g_shape = tuple(g.shape)
        o_shape = tuple(out_f.shape)
        if _is_pytorch_broadcastable_to(g_shape, o_shape):
            out_f = out_f * g
        elif len(o_shape) == 3 and g_shape == (o_shape[0], o_shape[2]):
            out_f = out_f * g.unsqueeze(1)
        else:
            raise ValueError(f"gate shape {g_shape} incompatible with output shape {o_shape}")
    if residual is not None:
        if tuple(residual.shape) != tuple(out_f.shape):
            raise ValueError(
                f"residual shape {tuple(residual.shape)} != output shape {tuple(out_f.shape)}"
            )
        out_f = out_f + residual.float()
    return out_f.to(out_dtype)


class PPUInt8Linear(nn.Module):
    """W8A8 Dynamic INT8 Linear layer backed by ``torch._int_mm`` + native PPU epilogues.

    Stores weights in INT8 (``[out_features, in_features]`` contiguous, 2x smaller than BF16)
    with per-output-channel FP32 ``col_scale`` and optional SmoothQuant ``inv_smooth_scale``.
    FP32 scale buffers are protected against precision loss under ``.half()`` / ``.to(fp16)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        has_smooth_scale: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.out_dtype = out_dtype

        self.register_buffer(
            "w_int8",
            torch.empty((self.out_features, self.in_features), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "col_scale",
            torch.ones((self.out_features,), dtype=torch.float32, device=device),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros((self.out_features,), dtype=out_dtype, device=device),
            )
        else:
            self.register_buffer("bias", None)

        if has_smooth_scale:
            self.register_buffer(
                "inv_smooth_scale",
                torch.ones((self.in_features,), dtype=torch.float32, device=device),
            )
        else:
            self.register_buffer("inv_smooth_scale", None)

    def _apply(self, fn, recurse: bool = True):
        """Preserve FP32 precision for quantization scale buffers across dtype casts while updating out_dtype."""
        orig_col_scale = self.col_scale
        orig_inv_smooth = self.inv_smooth_scale
        probe = fn(torch.empty((1,), dtype=self.out_dtype, device=self.w_int8.device))
        if isinstance(probe, torch.Tensor) and probe.is_floating_point():
            self.out_dtype = probe.dtype

        ret = super()._apply(fn, recurse=recurse)

        if orig_col_scale is not None and self.col_scale is not None:
            target_dev = self.col_scale.device
            if self.col_scale.dtype != torch.float32:
                self._buffers["col_scale"] = orig_col_scale.to(device=target_dev, dtype=torch.float32)
        if orig_inv_smooth is not None and self.inv_smooth_scale is not None:
            target_dev = self.inv_smooth_scale.device
            if self.inv_smooth_scale.dtype != torch.float32:
                self._buffers["inv_smooth_scale"] = orig_inv_smooth.to(device=target_dev, dtype=torch.float32)
        return ret

    @property
    def weight_bytes(self) -> int:
        total = self.w_int8.numel() * self.w_int8.element_size()
        total += self.col_scale.numel() * self.col_scale.element_size()
        if self.inv_smooth_scale is not None:
            total += self.inv_smooth_scale.numel() * self.inv_smooth_scale.element_size()
        return total

    @staticmethod
    def quantize_weight(
        weight: torch.Tensor,
        smooth_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Per-output-channel symmetric INT8 weight quantization with optional SmoothQuant."""
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D [N, K], got {tuple(weight.shape)}")
        N, K = weight.shape
        w_f = weight.detach().float()
        inv_smooth: Optional[torch.Tensor] = None

        if smooth_scale is not None:
            if smooth_scale.ndim != 1 or smooth_scale.shape[0] != K:
                raise ValueError(
                    f"smooth_scale must have shape ({K},), got {tuple(smooth_scale.shape)}"
                )
            s = smooth_scale.detach().to(device=w_f.device, dtype=torch.float32)
            if K > 0:
                if not bool((torch.isfinite(s) & (s > 0)).all().item()):
                    raise ValueError("smooth_scale entries must be strictly positive and finite")
            if N > 0 and K > 0:
                w_f = w_f * s.unsqueeze(0)
            inv_smooth = (1.0 / s).contiguous() if K > 0 else torch.empty((0,), dtype=torch.float32, device=w_f.device)

        if N == 0:
            return (
                torch.empty((0, K), dtype=torch.int8, device=w_f.device),
                torch.empty((0,), dtype=torch.float32, device=w_f.device),
                inv_smooth,
            )
        if K == 0:
            return (
                torch.empty((N, 0), dtype=torch.int8, device=w_f.device),
                torch.ones((N,), dtype=torch.float32, device=w_f.device),
                inv_smooth,
            )

        col_scale = torch.clamp(w_f.abs().amax(dim=1) / 127.0, min=1e-8).contiguous()
        w_int8 = (
            torch.clamp(torch.round(w_f / col_scale.unsqueeze(1)), -127.0, 127.0)
            .to(torch.int8)
            .contiguous()
        )
        return w_int8, col_scale, inv_smooth

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        smooth_scale: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> "PPUInt8Linear":
        """Create a ``PPUInt8Linear`` drop-in replacement from an existing ``nn.Linear``."""
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
        w = linear.weight.detach()
        device = w.device
        target_dtype = out_dtype or (
            w.dtype if w.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        )
        w_int8, col_scale, inv_smooth = cls.quantize_weight(w, smooth_scale=smooth_scale)

        mod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            out_dtype=target_dtype,
            has_smooth_scale=inv_smooth is not None,
            device=device,
        )
        mod.w_int8.copy_(w_int8)
        mod.col_scale.copy_(col_scale)
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(device=device, dtype=target_dtype))
        if inv_smooth is not None:
            mod.inv_smooth_scale.copy_(inv_smooth)
        return mod

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Reconstruct unsmoothed floating-point weight matrix ``[N, K]``."""
        target = dtype or self.out_dtype
        if self.out_features == 0 or self.in_features == 0:
            return torch.empty((self.out_features, self.in_features), dtype=target, device=self.w_int8.device)
        w = self.w_int8.float() * self.col_scale.unsqueeze(1)
        if self.inv_smooth_scale is not None:
            w = w * self.inv_smooth_scale.unsqueeze(0)
        return w.to(target)

    def to_linear(self, dtype: Optional[torch.dtype] = None) -> nn.Linear:
        """Reconstruct a standard ``nn.Linear`` from the quantized INT8 weights."""
        target_dtype = dtype or self.out_dtype
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.w_int8.device,
            dtype=target_dtype,
        )
        with torch.no_grad():
            lin.weight.copy_(self.dequantize_weight(target_dtype))
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias.to(target_dtype))
        return lin

    def _can_use_int8_mm(self, device: torch.device, target_dtype: torch.dtype) -> bool:
        return (
            device.type == "cuda"
            and target_dtype in (torch.bfloat16, torch.float16)
            and self.in_features > 0
            and self.out_features > 0
            and (self.in_features % 8) == 0
            and (self.out_features % 8) == 0
        )

    @staticmethod
    def _run_int_mm_2d(x_q_2d: torch.Tensor, w_nk: torch.Tensor) -> torch.Tensor:
        """Run ``torch._int_mm`` safely for any ``M >= 1`` (pads ``M <= 16`` to 32)."""
        M, K = x_q_2d.shape
        if M > 16:
            return torch._int_mm(x_q_2d, w_nk.t())
        x_pad = torch.zeros((32, K), dtype=torch.int8, device=x_q_2d.device)
        x_pad[:M].copy_(x_q_2d)
        return torch._int_mm(x_pad, w_nk.t())[:M]

    def _forward_chunked_large_k(
        self,
        x_q_2d: torch.Tensor,
        row_scale: torch.Tensor,
        batch_shape: Tuple[int, ...],
        gate: Optional[torch.Tensor],
        residual: Optional[torch.Tensor],
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Overflow-proof K-chunked INT8 GEMM for K > 133144 (accumulated in FP64)."""
        M = x_q_2d.shape[0]
        acc = torch.zeros((M, self.out_features), dtype=torch.float64, device=x_q_2d.device)
        for k0 in range(0, self.in_features, _INT32_CHUNK_K):
            k1 = min(k0 + _INT32_CHUNK_K, self.in_features)
            c_chunk = self._run_int_mm_2d(
                x_q_2d[:, k0:k1].contiguous(),
                self.w_int8[:, k0:k1].contiguous(),
            )
            acc += c_chunk.to(torch.float64)
        rs = row_scale.reshape(M, 1).to(torch.float64)
        cs = self.col_scale.unsqueeze(0).to(torch.float64)
        y_f = (acc * (rs * cs)).to(torch.float32)
        if self.bias is not None:
            y_f = y_f + self.bias.float()
        y_nd = y_f.reshape(*batch_shape, self.out_features)
        return _apply_gate_residual_fallback(y_nd, gate, residual, target_dtype)

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        row_scale: torch.Tensor,
        *,
        gate: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        smooth_applied: bool = False,
    ) -> torch.Tensor:
        """Compute INT8 GEMM + fused dequant (+ bias + gated residual) from pre-quantized ``(x_q, row_scale)``."""
        if x_q.dtype != torch.int8:
            raise TypeError(f"x_q must be int8, got {x_q.dtype}")
        if x_q.shape[-1] != self.in_features:
            raise ValueError(
                f"x_q last dim {x_q.shape[-1]} != in_features {self.in_features}"
            )
        batch_shape = tuple(x_q.shape[:-1])
        M = math.prod(batch_shape) if len(batch_shape) > 0 else 1
        target_dtype = out_dtype or (residual.dtype if residual is not None else self.out_dtype)

        if M == 0 or self.out_features == 0:
            return torch.empty(
                (*batch_shape, self.out_features), dtype=target_dtype, device=x_q.device
            )

        if self.in_features == 0:
            if self.bias is not None:
                y_f = self.bias.float().expand(*batch_shape, self.out_features).clone()
            else:
                y_f = torch.zeros((*batch_shape, self.out_features), dtype=torch.float32, device=x_q.device)
            return _apply_gate_residual_fallback(y_f, gate, residual, target_dtype)

        if self.inv_smooth_scale is not None and not smooth_applied:
            x_fp = (x_q.float() * row_scale.reshape(*batch_shape, 1).float()).to(target_dtype)
            return self.forward(x_fp, gate=gate, residual=residual)

        if self._can_use_int8_mm(x_q.device, target_dtype):
            x_q_2d = x_q.contiguous().reshape(M, self.in_features)
            if self.in_features <= _MAX_SAFE_INT32_K:
                c_int32 = self._run_int_mm_2d(x_q_2d, self.w_int8)
                c_nd = c_int32.reshape(*batch_shape, self.out_features)
                return fused_int32_dequant_epilogue(
                    c_nd,
                    row_scale,
                    self.col_scale,
                    bias=self.bias,
                    gate=gate,
                    residual=residual,
                    out_dtype=target_dtype,
                )
            return self._forward_chunked_large_k(
                x_q_2d, row_scale, batch_shape, gate, residual, target_dtype
            )

        # Safe fallback for odd K/N, FP32, or CPU
        x_f = x_q.float() * row_scale.reshape(*batch_shape, 1).float()
        w_f = self.w_int8.float() * self.col_scale.unsqueeze(1)
        b_f = self.bias.float() if self.bias is not None else None
        y_f = F.linear(x_f, w_f, b_f).reshape(*batch_shape, self.out_features)
        return _apply_gate_residual_fallback(y_f, gate, residual, target_dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        gate: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"Input last dim {x.shape[-1] if x.ndim >= 1 else None} != in_features {self.in_features}"
            )
        batch_shape = tuple(x.shape[:-1])
        M = math.prod(batch_shape) if len(batch_shape) > 0 else 1
        if M == 0 or self.out_features == 0:
            return torch.empty(
                (*batch_shape, self.out_features), dtype=x.dtype, device=x.device
            )

        if self.in_features == 0:
            if self.bias is not None:
                y_f = self.bias.float().expand(*batch_shape, self.out_features).clone()
            else:
                y_f = torch.zeros((*batch_shape, self.out_features), dtype=torch.float32, device=x.device)
            return _apply_gate_residual_fallback(y_f, gate, residual, x.dtype)

        if self._can_use_int8_mm(x.device, x.dtype):
            x_q, row_scale = fused_dynamic_quant_int8(
                x, inv_smooth_scale=self.inv_smooth_scale
            )
            return self.forward_quantized(
                x_q,
                row_scale,
                gate=gate,
                residual=residual,
                out_dtype=x.dtype,
                smooth_applied=True,
            )

        # Safe fallback for odd K/N, FP32, or CPU (preserving 1D/ND shape & SmoothQuant invariance)
        x_f = x.float()
        if self.inv_smooth_scale is not None:
            x_f = x_f * self.inv_smooth_scale
        w_f = self.w_int8.float() * self.col_scale.unsqueeze(1)
        b_f = self.bias.float() if self.bias is not None else None
        y_f = F.linear(x_f, w_f, b_f).reshape(*batch_shape, self.out_features)
        return _apply_gate_residual_fallback(y_f, gate, residual, x.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, smooth={self.inv_smooth_scale is not None}, "
            f"out_dtype={self.out_dtype}"
        )


# ============================================================================
# Reversible, Two-Phase Atomic DiT / Wan2.2 INT8 Inference Hook
# ============================================================================
@dataclass
class _LinearAliasSlot:
    qual_name: str
    parent: nn.Module
    attr_name: str


@dataclass
class _ReplacedLinearGroup:
    slots: List[_LinearAliasSlot]
    original: Optional[nn.Linear]
    orig_device: torch.device
    orig_dtype: torch.dtype
    quantized: PPUInt8Linear


@dataclass
class _PatchedBlockRecord:
    qual_name: str
    block: nn.Module
    had_instance_forward: bool
    orig_forward: Any


@dataclass
class _Int8DiTState:
    groups: List[_ReplacedLinearGroup] = field(default_factory=list)
    blocks: List[_PatchedBlockRecord] = field(default_factory=list)
    skipped_names: List[str] = field(default_factory=list)
    store_originals: str = "cpu"


def _matches_skip_rule(qual_name: str, skip_modules: Sequence[str]) -> bool:
    parts = qual_name.split(".")
    for pat in skip_modules:
        if not pat:
            continue
        if qual_name == pat or qual_name.startswith(pat + "."):
            return True
        if pat in parts:
            return True
    return False


def _has_global_hooks() -> bool:
    mod_ns = torch.nn.modules.module
    for attr in (
        "_global_forward_hooks",
        "_global_forward_pre_hooks",
        "_global_backward_hooks",
        "_global_backward_pre_hooks",
    ):
        if getattr(mod_ns, attr, None):
            return True
    return False


def _has_any_hooks(mod: Optional[nn.Module]) -> bool:
    if mod is None:
        return False
    for attr in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"):
        if getattr(mod, attr, None):
            return True
    return False


def _has_unmodified_canonical_forward(mod: Any, marker_attr: str) -> bool:
    if mod is None or "forward" in mod.__dict__:
        return False
    fwd_func = getattr(mod.forward, "__func__", None)
    if fwd_func is None or fwd_func is not type(mod).forward:
        return False
    return type(mod).__dict__.get(marker_attr) is fwd_func


def _safe_restore_edge(parent: nn.Module, attr_name: str, prev_mod: Any) -> None:
    """Restore an attribute without letting a raising setter abort rollback of remaining edges."""
    if getattr(parent, attr_name, None) is prev_mod:
        return
    try:
        setattr(parent, attr_name, prev_mod)
    except Exception:
        if isinstance(parent, nn.Module) and attr_name in parent._modules:
            parent._modules[attr_name] = prev_mod
        else:
            parent.__dict__[attr_name] = prev_mod


def _safe_restore_block_forward(block: nn.Module, had_inst: bool, prev_fwd: Any) -> None:
    """Restore a block's forward attribute without letting a raising setter mask exceptions."""
    try:
        if had_inst:
            block.forward = prev_fwd
        else:
            block.__dict__.pop("forward", None)
    except Exception:
        if had_inst:
            block.__dict__["forward"] = prev_fwd
        else:
            block.__dict__.pop("forward", None)


def _walk_all_module_edges(
    root: nn.Module,
) -> List[Tuple[str, nn.Module, str, nn.Module]]:
    """Collect EVERY (qual_name, parent, attr_name, child) edge including shared/aliased modules."""
    edges: List[Tuple[str, nn.Module, str, nn.Module]] = []
    active_stack: Set[int] = set()

    def _dfs(parent: nn.Module, prefix: str) -> None:
        pid = id(parent)
        if pid in active_stack:
            return
        active_stack.add(pid)
        for name, child in parent._modules.items():
            if child is None:
                continue
            qual = f"{prefix}.{name}" if prefix else name
            edges.append((qual, parent, name, child))
            _dfs(child, qual)
        active_stack.remove(pid)

    _dfs(root, "")
    return edges


def _has_unmodified_forward(mod: Any, expected_cls: type) -> bool:
    return (
        type(mod) is expected_cls
        and "forward" not in mod.__dict__
        and getattr(mod.forward, "__func__", None) is expected_cls.forward
    )


def _is_non_affine_layernorm(mod: Any) -> bool:
    if not _has_unmodified_forward(mod, nn.LayerNorm):
        return False
    if getattr(mod, "elementwise_affine", True):
        return False
    if getattr(mod, "weight", None) is not None or getattr(mod, "bias", None) is not None:
        return False
    return not _has_any_hooks(mod)


def _has_canonical_wan22_forward_signature(block: nn.Module) -> bool:
    """Strictly verify canonical fused Wan2.2 block signature & unmodified class forward."""
    if "forward" in block.__dict__:
        return False
    fwd_func = getattr(block.forward, "__func__", None)
    if fwd_func is None or fwd_func is not type(block).forward:
        return False
    if type(block).__dict__.get("_zw810e_canonical_wan22_forward") is not fwd_func:
        return False
    try:
        sig = inspect.signature(block.forward)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if len(params) != 5:
        return False
    expected = ("x", "e", "cos", "sin", "context")
    for p, exp_name in zip(params, expected):
        if p.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return False
        if p.name != exp_name:
            return False
    return True


def _is_fusible_wan22_block(block: nn.Module) -> bool:
    """Strictly verify explicit canonical opt-in, unmodified forwards, non-affine LayerNorms, 3-op FFN, and zero hooks."""
    if _has_global_hooks():
        return False
    # Explicit opt-in on the block class itself (prevents hijacking arbitrary user blocks / subclasses).
    if type(block).__dict__.get("_zw810e_canonical_wan22_block", False) is not True:
        return False
    if not _has_canonical_wan22_forward_signature(block):
        return False
    if _has_any_hooks(block):
        return False

    norm1 = getattr(block, "norm1", None)
    norm2 = getattr(block, "norm2", None)
    if not (_is_non_affine_layernorm(norm1) and _is_non_affine_layernorm(norm2)):
        return False

    modulation = getattr(block, "modulation", None)
    if not isinstance(modulation, torch.Tensor) or modulation.ndim != 3 or modulation.shape[1] != 6:
        return False

    sa = getattr(block, "self_attn", None)
    if sa is None or _has_any_hooks(sa):
        return False
    if not _has_unmodified_canonical_forward(sa, "_zw810e_canonical_wan22_self_attn_forward"):
        return False
    if set(sa._modules.keys()) != {"q", "k", "v", "o", "norm_q", "norm_k"}:
        return False
    if not all(isinstance(getattr(sa, attr, None), PPUInt8Linear) for attr in ("q", "k", "v", "o")):
        return False
    if any(_has_any_hooks(getattr(sa, attr)) for attr in ("q", "k", "v", "o", "norm_q", "norm_k")):
        return False
    if any(getattr(sa, attr).inv_smooth_scale is not None for attr in ("q", "k", "v")):
        return False
    if not hasattr(sa, "num_heads"):
        return False
    if not (
        _has_unmodified_canonical_forward(sa.norm_q, "_zw810e_canonical_wan22_rmsnorm_forward")
        and _has_unmodified_canonical_forward(sa.norm_k, "_zw810e_canonical_wan22_rmsnorm_forward")
    ):
        return False
    if getattr(sa.norm_q, "weight", None) is None or getattr(sa.norm_k, "weight", None) is None:
        return False

    ca = getattr(block, "cross_attn", None)
    norm3 = getattr(block, "norm3", None)
    if ca is not None:
        if norm3 is None or not _has_unmodified_forward(norm3, nn.LayerNorm) or _has_any_hooks(norm3):
            return False
        if _has_any_hooks(ca):
            return False
        if not _has_unmodified_canonical_forward(ca, "_zw810e_canonical_wan22_cross_attn_forward"):
            return False
        if set(ca._modules.keys()) != {"q", "k", "v", "o", "norm_q", "norm_k"}:
            return False
        if not all(
            isinstance(getattr(ca, attr, None), (PPUInt8Linear, nn.Linear))
            for attr in ("q", "k", "v", "o")
        ):
            return False
        if any(_has_any_hooks(getattr(ca, attr)) for attr in ("q", "k", "v", "o", "norm_q", "norm_k")):
            return False
        if not (
            _has_unmodified_canonical_forward(ca.norm_q, "_zw810e_canonical_wan22_rmsnorm_forward")
            and _has_unmodified_canonical_forward(ca.norm_k, "_zw810e_canonical_wan22_rmsnorm_forward")
        ):
            return False
        if getattr(ca.norm_q, "weight", None) is None or getattr(ca.norm_k, "weight", None) is None:
            return False

    ffn = getattr(block, "ffn", None)
    if not _has_unmodified_forward(ffn, nn.Sequential) or len(ffn) != 3 or _has_any_hooks(ffn):
        return False
    if not (
        isinstance(ffn[0], PPUInt8Linear)
        and _has_unmodified_forward(ffn[1], nn.GELU)
        and isinstance(ffn[2], PPUInt8Linear)
    ):
        return False
    if any(_has_any_hooks(m) for m in (ffn[0], ffn[1], ffn[2])):
        return False
    if ffn[0].inv_smooth_scale is not None:
        return False

    return True


def _make_fused_wan22_block_forward(orig_forward: Any):
    """Fused Wan2.2 block forward combining Track 7 W8A8 INT8 + Track 2 RoPE/RMSNorm."""
    try:
        from kernels.train_ops import fused_rmsnorm, fused_vision_rope_3d
        _has_track2 = True
    except Exception:
        _has_track2 = False

    def _fused_forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not x.is_cuda
            or x.dtype not in (torch.bfloat16, torch.float16)
            or x.ndim != 3
        ):
            return orig_forward(x, e, cos, sin, context)

        B, S, H = x.shape
        eps1 = float(getattr(self.norm1, "eps", 1e-6))
        eps2 = float(getattr(self.norm2, "eps", 1e-6))

        mod = self.modulation.to(device=x.device, dtype=torch.float32) + e.float()
        # Keep [B, 1, H] shape for unambiguous PyTorch broadcasting across S tokens!
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=1)

        # 1. Self-Attention: Fused AdaLN + dynamic INT8 quant -> Q/K/V quantize-once reuse!
        h_q, h_scale = fused_adaln_dynamic_quant_int8(
            x, scale_msa, shift_msa, eps=eps1, norm_type="layernorm"
        )
        sa = self.self_attn
        q = sa.q.forward_quantized(h_q, h_scale, out_dtype=x.dtype)
        k = sa.k.forward_quantized(h_q, h_scale, out_dtype=x.dtype)
        v = sa.v.forward_quantized(h_q, h_scale, out_dtype=x.dtype)

        if _has_track2:
            q = fused_rmsnorm(q, sa.norm_q.weight, eps=float(getattr(sa.norm_q, "eps", 1e-6)))
            k = fused_rmsnorm(k, sa.norm_k.weight, eps=float(getattr(sa.norm_k, "eps", 1e-6)))
        else:
            q = sa.norm_q(q)
            k = sa.norm_k(k)

        num_heads = int(sa.num_heads)
        head_dim = H // num_heads
        q = q.view(B, S, num_heads, head_dim)
        k = k.view(B, S, num_heads, head_dim)
        v = v.view(B, S, num_heads, head_dim)

        if _has_track2:
            q, k = fused_vision_rope_3d(q, k, cos, sin, interleaved=True)
        else:
            q = sa._apply_rope(q, cos, sin)
            k = sa._apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2).contiguous().view(B, S, H)

        x = sa.o(attn_out, gate=gate_msa, residual=x)

        # 2. Cross-Attention: norm3 -> q, quantize context ONCE for k & v -> fused o_proj + residual!
        ca = getattr(self, "cross_attn", None)
        norm3 = getattr(self, "norm3", None)
        if ca is not None and norm3 is not None:
            x_n3 = norm3(x)
            cq = ca.q(x_n3)
            if (
                isinstance(ca.k, PPUInt8Linear)
                and isinstance(ca.v, PPUInt8Linear)
                and ca.k.inv_smooth_scale is None
                and ca.v.inv_smooth_scale is None
                and context.is_cuda
                and context.dtype in (torch.bfloat16, torch.float16)
            ):
                ctx_q, ctx_scale = fused_dynamic_quant_int8(context)
                ck = ca.k.forward_quantized(ctx_q, ctx_scale, out_dtype=x.dtype)
                cv = ca.v.forward_quantized(ctx_q, ctx_scale, out_dtype=x.dtype)
            else:
                ck = ca.k(context)
                cv = ca.v(context)

            if _has_track2:
                cq = fused_rmsnorm(cq, ca.norm_q.weight, eps=float(getattr(ca.norm_q, "eps", 1e-6)))
                ck = fused_rmsnorm(ck, ca.norm_k.weight, eps=float(getattr(ca.norm_k, "eps", 1e-6)))
            else:
                cq = ca.norm_q(cq)
                ck = ca.norm_k(ck)

            S_ctx = context.shape[1]
            cq = cq.view(B, S, num_heads, head_dim).transpose(1, 2)
            ck = ck.view(B, S_ctx, num_heads, head_dim).transpose(1, 2)
            cv = cv.view(B, S_ctx, num_heads, head_dim).transpose(1, 2)
            c_out = F.scaled_dot_product_attention(cq, ck, cv).transpose(1, 2).contiguous().view(B, S, H)
            if isinstance(ca.o, PPUInt8Linear):
                x = ca.o(c_out, residual=x)
            else:
                x = x + ca.o(c_out)

        # 3. FFN: Fused AdaLN + dynamic INT8 quant -> ffn.0 -> GELU -> fused ffn.2 + gate_mlp + residual!
        h_q2, h_scale2 = fused_adaln_dynamic_quant_int8(
            x, scale_mlp, shift_mlp, eps=eps2, norm_type="layernorm"
        )
        h_ffn = self.ffn[0].forward_quantized(h_q2, h_scale2, out_dtype=x.dtype)
        h_ffn = self.ffn[1](h_ffn)
        x = self.ffn[2](h_ffn, gate=gate_mlp, residual=x)
        return x

    return _fused_forward


def is_dit_int8_enabled(model: nn.Module) -> bool:
    """Return True if ``enable_dit_int8_inference`` is currently active on ``model``."""
    return hasattr(model, "_ppu_int8_dit_state")


def enable_dit_int8_inference(
    model: nn.Module,
    *,
    skip_modules: Sequence[str] = DEFAULT_SKIP_MODULES,
    smooth_scales: Optional[Dict[str, torch.Tensor]] = None,
    min_features: int = 8,
    store_originals: str = "cpu",
    fuse_blocks: bool = True,
) -> Dict[str, Any]:
    """Atomically convert exact ``nn.Linear`` layers in a DiT / Wan2.2 model to ``PPUInt8Linear``.

    Two-phase atomic guarantee:
      - Phase 1 validates and builds ALL ``PPUInt8Linear`` modules BEFORE mutating any attribute.
      - Phase 2 applies attribute replacements and block fusion inside a rollback guard.
      - Only exact ``type(mod) is nn.Linear`` modules are converted (subclasses preserved).
      - Shared/aliased ``nn.Linear`` modules (``model.a is model.b``) are grouped by ``id(mod)``:
        if any alias is skipped, all aliases stay intact on their original device; otherwise one
        shared ``PPUInt8Linear`` is bound to all alias paths and restored identically.
    """
    if store_originals not in ("cpu", "device", "none"):
        raise ValueError(f"store_originals must be 'cpu', 'device', or 'none', got {store_originals!r}")

    if is_dit_int8_enabled(model):
        state: _Int8DiTState = getattr(model, "_ppu_int8_dit_state")
        replaced_names = [slot.qual_name for grp in state.groups for slot in grp.slots]
        return {
            "already_enabled": True,
            "replaced_count": len(replaced_names),
            "unique_replaced_count": len(state.groups),
            "skipped_count": len(state.skipped_names),
            "fused_blocks_count": len(state.blocks),
            "replaced_names": replaced_names,
            "skipped_names": list(state.skipped_names),
        }

    smooth_map = smooth_scales or {}

    # ------------------------------------------------------------------
    # Phase 1: Walk ALL edges, group shared nn.Linear by id, validate & build
    #          EVERY PPUInt8Linear before mutating ANY attribute on model!
    # ------------------------------------------------------------------
    all_edges = _walk_all_module_edges(model)
    grouped_slots: Dict[int, List[_LinearAliasSlot]] = {}
    grouped_linears: Dict[int, nn.Linear] = {}
    group_order: List[int] = []
    skipped_names: List[str] = []

    for qual_name, parent, attr_name, child in all_edges:
        if isinstance(child, nn.Linear) and type(child) is not nn.Linear:
            # Preserve nn.Linear subclasses with custom forward!
            skipped_names.append(qual_name)
            continue
        if type(child) is not nn.Linear:
            continue
        mid = id(child)
        if mid not in grouped_slots:
            grouped_slots[mid] = []
            grouped_linears[mid] = child
            group_order.append(mid)
        grouped_slots[mid].append(_LinearAliasSlot(qual_name=qual_name, parent=parent, attr_name=attr_name))

    planned_groups: List[_ReplacedLinearGroup] = []
    for mid in group_order:
        lin = grouped_linears[mid]
        slots = grouped_slots[mid]
        should_skip = (
            lin.in_features < min_features
            or lin.out_features < min_features
            or _has_any_hooks(lin)
            or any(_matches_skip_rule(s.qual_name, skip_modules) for s in slots)
        )
        if should_skip:
            skipped_names.extend(s.qual_name for s in slots)
            continue

        # Resolve smooth_scale across alias names consistently
        matched_scales = [(s.qual_name, smooth_map[s.qual_name]) for s in slots if s.qual_name in smooth_map]
        s_scale: Optional[torch.Tensor] = None
        if len(matched_scales) == 1:
            s_scale = matched_scales[0][1]
        elif len(matched_scales) > 1:
            first_name, first_t = matched_scales[0]
            for other_name, other_t in matched_scales[1:]:
                if first_t is not other_t and not (
                    first_t.shape == other_t.shape
                    and torch.equal(first_t.detach().cpu(), other_t.detach().cpu())
                ):
                    raise ValueError(
                        f"Conflicting smooth_scales provided for shared nn.Linear aliases "
                        f"'{first_name}' and '{other_name}'"
                    )
            s_scale = first_t

        q_lin = PPUInt8Linear.from_linear(lin, smooth_scale=s_scale)
        planned_groups.append(
            _ReplacedLinearGroup(
                slots=slots,
                original=lin,
                orig_device=lin.weight.device,
                orig_dtype=lin.weight.dtype,
                quantized=q_lin,
            )
        )

    # ------------------------------------------------------------------
    # Phase 2: Atomic per-edge mutation + CPU offload inside transactional rollback.
    #          Every edge, block, and offload is pre-recorded BEFORE mutating so even
    #          an unconditionally raising setter or failing .to("cpu") rolls back cleanly!
    # ------------------------------------------------------------------
    applied_edges: List[Tuple[nn.Module, str, nn.Linear]] = []
    patched_blocks: List[_PatchedBlockRecord] = []
    offloaded_originals: List[Tuple[nn.Linear, torch.device, torch.dtype]] = []

    try:
        for grp in planned_groups:
            orig_lin = grp.original
            assert orig_lin is not None
            for slot in grp.slots:
                applied_edges.append((slot.parent, slot.attr_name, orig_lin))
                setattr(slot.parent, slot.attr_name, grp.quantized)

        if fuse_blocks:
            for qual_name, mod in model.named_modules():
                if not _is_fusible_wan22_block(mod):
                    continue
                had_inst = "forward" in mod.__dict__
                orig_fwd = mod.forward
                fused_fn = _make_fused_wan22_block_forward(orig_fwd)
                patched_blocks.append(
                    _PatchedBlockRecord(
                        qual_name=qual_name,
                        block=mod,
                        had_instance_forward=had_inst,
                        orig_forward=orig_fwd,
                    )
                )
                mod.forward = types.MethodType(fused_fn, mod)

        if store_originals == "cpu":
            for grp in planned_groups:
                orig_lin = grp.original
                assert orig_lin is not None
                offloaded_originals.append((orig_lin, grp.orig_device, grp.orig_dtype))
                grp.original = orig_lin.to("cpu")
        elif store_originals == "none":
            for grp in planned_groups:
                grp.original = None

        state = _Int8DiTState(
            groups=planned_groups,
            blocks=patched_blocks,
            skipped_names=skipped_names,
            store_originals=store_originals,
        )
        setattr(model, "_ppu_int8_dit_state", state)
    except Exception:
        if hasattr(model, "_ppu_int8_dit_state"):
            model.__dict__.pop("_ppu_int8_dit_state", None)
        for brec in reversed(patched_blocks):
            _safe_restore_block_forward(brec.block, brec.had_instance_forward, brec.orig_forward)
        for orig_lin, orig_dev, orig_dt in reversed(offloaded_originals):
            try:
                orig_lin.to(device=orig_dev, dtype=orig_dt)
            except Exception:
                pass
        for parent, attr_name, orig_lin in reversed(applied_edges):
            _safe_restore_edge(parent, attr_name, orig_lin)
        raise

    applied_edges.clear()
    offloaded_originals.clear()

    if store_originals in ("cpu", "none") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    replaced_names = [slot.qual_name for grp in state.groups for slot in grp.slots]
    return {
        "already_enabled": False,
        "replaced_count": len(replaced_names),
        "unique_replaced_count": len(state.groups),
        "skipped_count": len(state.skipped_names),
        "fused_blocks_count": len(state.blocks),
        "replaced_names": replaced_names,
        "skipped_names": list(state.skipped_names),
    }


def restore_dit_int8_inference(model: nn.Module) -> Dict[str, Any]:
    """Transactionally and reversibly restore a model converted by ``enable_dit_int8_inference``."""
    if not is_dit_int8_enabled(model):
        return {
            "was_enabled": False,
            "restored_count": 0,
            "unique_restored_count": 0,
            "unfused_blocks_count": 0,
        }

    state: _Int8DiTState = getattr(model, "_ppu_int8_dit_state")

    moved_originals: List[Tuple[nn.Linear, torch.device, torch.dtype]] = []
    reverted_edges: List[Tuple[nn.Module, str, Any]] = []
    reverted_blocks: List[Tuple[_PatchedBlockRecord, bool, Any]] = []

    try:
        # Phase 1: Prepare all restored nn.Linear objects before mutating any model attributes,
        #          tracking any device moves so a failed restore returns CPU-stored originals to CPU.
        prepared: List[Tuple[_ReplacedLinearGroup, nn.Linear]] = []
        for grp in state.groups:
            if grp.original is not None:
                prev_dev = grp.original.weight.device
                prev_dt = grp.original.weight.dtype
                if prev_dev != grp.orig_device or prev_dt != grp.orig_dtype:
                    moved_originals.append((grp.original, prev_dev, prev_dt))
                restored_lin = grp.original.to(device=grp.orig_device, dtype=grp.orig_dtype)
            else:
                restored_lin = grp.quantized.to_linear(dtype=grp.orig_dtype).to(device=grp.orig_device)
            prepared.append((grp, restored_lin))

        # Phase 2: Rebind all linear edges FIRST, then unpatch fused block forwards SECOND,
        #          so a raising linear setter never touches any fused block forward!
        restored_slots = 0
        for grp, restored_lin in prepared:
            for slot in grp.slots:
                cur_mod = getattr(slot.parent, slot.attr_name)
                reverted_edges.append((slot.parent, slot.attr_name, cur_mod))
                setattr(slot.parent, slot.attr_name, restored_lin)
                restored_slots += 1

        for brec in state.blocks:
            prev_had_inst = "forward" in brec.block.__dict__
            prev_fwd = brec.block.forward
            reverted_blocks.append((brec, prev_had_inst, prev_fwd))
            if brec.had_instance_forward:
                brec.block.forward = brec.orig_forward
            else:
                brec.block.__dict__.pop("forward", None)

        delattr(model, "_ppu_int8_dit_state")
    except Exception:
        for brec, prev_had_inst, prev_fwd in reversed(reverted_blocks):
            _safe_restore_block_forward(brec.block, prev_had_inst, prev_fwd)
        for parent, attr_name, cur_mod in reversed(reverted_edges):
            _safe_restore_edge(parent, attr_name, cur_mod)
        for orig_lin, prev_dev, prev_dt in reversed(moved_originals):
            try:
                orig_lin.to(device=prev_dev, dtype=prev_dt)
            except Exception:
                pass
        if not hasattr(model, "_ppu_int8_dit_state"):
            model.__dict__["_ppu_int8_dit_state"] = state
        raise

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "was_enabled": True,
        "restored_count": restored_slots,
        "unique_restored_count": len(prepared),
        "unfused_blocks_count": len(reverted_blocks),
    }
