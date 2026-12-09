"""Drop-in PPU-ZW810E DiT / WAM / VLA block adapter (FastWAM / Zero-WAM / Wan2.2).

Provides:
1. Reversible module-level hooks (``enable_wam_dit_ppu_ops`` / ``disable_wam_dit_ppu_ops``)
   for real Wan2.2 (``wan.modules.model``: ``WanRMSNorm``, ``rope_apply``,
   ``WanAttentionBlock``) and Diffusers (``diffusers.models.transformers.transformer_wan``:
   ``WanRMSNorm``, ``apply_rotary_emb``, ``WanTransformerBlock``) when installed, plus
   toggling ``WamDiTBlock`` instances cleanly.
2. Synthetic reference/benchmark blocks (``WamDiTBlock`` and ``WamDiTModel``) modeling
   FastWAM / Zero-WAM / Wan2.2 DiT architectures using ``fused_dit_adaln_modulate``,
   ``fused_vision_rope_3d(interleaved=True)``, and ``fused_swiglu_packed``.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from contextlib import contextmanager
from threading import Lock
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.train_ops import (
    fused_dit_adaln_modulate,
    fused_rmsnorm,
    fused_swiglu_packed,
    fused_vision_rope_3d,
)

_LOCK = Lock()
_GLOBAL_WAM_DIT_ENABLED = False
_GLOBAL_MANUAL_ENABLED = False
_GLOBAL_CTX_REFCOUNT = 0
_SAVED_DIT_ATTRS: List[Tuple[Any, str, Any]] = []
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _safe_find_spec(mod_name: str) -> Optional[Any]:
    top = mod_name.split(".", 1)[0]
    try:
        if importlib.util.find_spec(top) is None:
            return None
        return importlib.util.find_spec(mod_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None


def _signature_accepts_positional(fn: Any, min_args: int) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos_count = 0
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            pos_count += 1
    return pos_count >= min_args


def _make_wan_rmsnorm_forward(orig_fn):
    def _ppu_wan_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
        w = getattr(self, "weight", None)
        eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6)))
        if (
            x.device.type == "cuda"
            and x.dtype in _SUPPORTED_DTYPES
            and (w is None or (w.device == x.device and w.dtype == x.dtype))
        ):
            return fused_rmsnorm(x, w, eps=eps)
        return orig_fn(self, x)

    _ppu_wan_rmsnorm_forward._ppu_patched = True
    return _ppu_wan_rmsnorm_forward


def _make_wan_rope_apply(orig_fn):
    """Hook for ``wan.modules.model.rope_apply(x, grid_sizes, freqs)`` using interleaved 3D RoPE.

    Matches upstream Wan2.2 output dtype (FP32: ``torch.stack(output).float()``).
    """
    def _ppu_wan_rope_apply(x: torch.Tensor, grid_sizes: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        if (
            isinstance(x, torch.Tensor)
            and x.device.type == "cuda"
            and x.ndim == 4
            and x.dtype in _SUPPORTED_DTYPES
            and (x.shape[-1] % 2) == 0
            and isinstance(freqs, torch.Tensor)
            and freqs.is_complex()
        ):
            B, S, H, D = x.shape
            c = D // 2
            c_f = c - 2 * (c // 3)
            c_h = c // 3
            c_w = c // 3
            if freqs.shape[-1] == c:
                freqs_split = freqs.split([c_f, c_h, c_w], dim=-1)
                outputs = []
                for i in range(B):
                    f, h, w = [int(v) for v in grid_sizes[i].tolist()]
                    seq_len = f * h * w
                    freqs_i = torch.cat(
                        [
                            freqs_split[0][:f].view(f, 1, 1, c_f).expand(f, h, w, c_f),
                            freqs_split[1][:h].view(1, h, 1, c_h).expand(f, h, w, c_h),
                            freqs_split[2][:w].view(1, 1, w, c_w).expand(f, h, w, c_w),
                        ],
                        dim=-1,
                    ).reshape(seq_len, c)
                    cos_i = freqs_i.real.to(device=x.device, dtype=torch.float32)
                    sin_i = freqs_i.imag.to(device=x.device, dtype=torch.float32)
                    # Run native interleaved RoPE in FP32 to match upstream Wan2.2 FP32 output dtype.
                    rot_i, _ = fused_vision_rope_3d(x[i, :seq_len].float(), None, cos_i, sin_i, interleaved=True)
                    if seq_len < S:
                        rot_i = torch.cat([rot_i, x[i, seq_len:].float()], dim=0)
                    outputs.append(rot_i)
                return torch.stack(outputs, dim=0)
        return orig_fn(x, grid_sizes, freqs)

    _ppu_wan_rope_apply._ppu_patched = True
    return _ppu_wan_rope_apply


def _make_wan_attention_block_forward(orig_fn):
    """Hook for ``wan.modules.model.WanAttentionBlock.forward`` fusing norm1/norm2 AdaLN-Zero.

    Matches upstream Wan2.2 dtype promotion (returns promoted ``x.dtype`` / ``e.dtype``).
    """
    def _ppu_wan_attention_block_forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        context: torch.Tensor,
        context_lens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        norm1 = getattr(self, "norm1", None)
        norm2 = getattr(self, "norm2", None)
        modulation = getattr(self, "modulation", None)
        if (
            x.device.type == "cuda"
            and x.dtype in _SUPPORTED_DTYPES
            and x.ndim == 3
            and norm1 is not None
            and norm2 is not None
            and modulation is not None
            and getattr(norm1, "weight", None) is None
            and getattr(norm2, "weight", None) is None
            and e.ndim in (3, 4)
        ):
            eps1 = float(getattr(norm1, "eps", 1e-6))
            eps2 = float(getattr(norm2, "eps", 1e-6))
            out_dtype = torch.promote_types(x.dtype, e.dtype)
            mod = modulation.to(device=x.device, dtype=torch.float32) + e.float()
            if mod.ndim == 3:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [
                    t.squeeze(1) for t in mod.chunk(6, dim=1)
                ]
            else:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [
                    t.squeeze(2) for t in mod.chunk(6, dim=2)
                ]

            h_msa = fused_dit_adaln_modulate(
                x.to(out_dtype), scale_msa, shift_msa, eps=eps1, norm_type="layernorm"
            )
            y = self.self_attn(h_msa, seq_lens, grid_sizes, freqs)
            x = (x.float() + y.float() * _align_mod_param(gate_msa, x)).to(out_dtype)

            cross_attn = getattr(self, "cross_attn", None)
            norm3 = getattr(self, "norm3", None)
            if cross_attn is not None and norm3 is not None:
                x = x + cross_attn(norm3(x), context, context_lens)

            h_mlp = fused_dit_adaln_modulate(
                x, scale_mlp, shift_mlp, eps=eps2, norm_type="layernorm"
            )
            ffn_out = self.ffn(h_mlp)
            x = (x.float() + ffn_out.float() * _align_mod_param(gate_mlp, x)).to(out_dtype)
            return x
        return orig_fn(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens)

    _ppu_wan_attention_block_forward._ppu_patched = True
    return _ppu_wan_attention_block_forward


def _make_diffusers_wan_attn_processor_call(orig_fn):
    """Hook for Diffusers ``WanAttnProcessor.__call__`` applying fused interleaved RoPE to Q/K."""
    def _ppu_diffusers_wan_attn_call(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if (
            rotary_emb is not None
            and isinstance(rotary_emb, (tuple, list))
            and len(rotary_emb) == 2
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.device.type == "cuda"
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and encoder_hidden_states is None
            and not getattr(attn, "fused_projections", False)
            and not hasattr(attn, "to_qkv")
            and getattr(self, "_attention_backend", None) is None
            and getattr(attn, "_attention_backend", None) is None
            and getattr(attn, "backend", None) is None
            and hasattr(attn, "to_q")
            and hasattr(attn, "to_k")
            and hasattr(attn, "to_v")
            and hasattr(attn, "to_out")
            and hasattr(attn, "heads")
        ):
            freqs_cos, freqs_sin = rotary_emb
            if (
                isinstance(freqs_cos, torch.Tensor)
                and isinstance(freqs_sin, torch.Tensor)
                and freqs_cos.shape == freqs_sin.shape
                and freqs_cos.device == hidden_states.device
                and freqs_cos.dtype in _SUPPORTED_DTYPES
                and freqs_sin.dtype in _SUPPORTED_DTYPES
            ):
                query = attn.to_q(hidden_states)
                key = attn.to_k(hidden_states)
                value = attn.to_v(hidden_states)

                norm_q = getattr(attn, "norm_q", None)
                norm_k = getattr(attn, "norm_k", None)
                if norm_q is not None:
                    query = norm_q(query)
                if norm_k is not None:
                    key = norm_k(key)

                B, S, C = query.shape
                H = int(attn.heads)
                D = C // H
                query = query.unflatten(-1, (H, D))
                key = key.unflatten(-1, (H, D))
                value = value.unflatten(-1, (H, D))

                cos_in, sin_in = freqs_cos, freqs_sin
                if cos_in.ndim == 4 and cos_in.shape[2] == 1:
                    cos_in = cos_in.squeeze(2)
                    sin_in = sin_in.squeeze(2)
                half = D // 2
                valid = {
                    (S, D), (1, D), (1, S, D), (1, 1, D), (B, S, D), (B, 1, D),
                    (S, half), (1, half), (1, S, half), (1, 1, half), (B, S, half), (B, 1, half),
                }
                if (D % 2) == 0 and cos_in.ndim in (2, 3) and tuple(cos_in.shape) in valid:
                    query, key = fused_vision_rope_3d(query, key, cos_in, sin_in, interleaved=True)
                    out = F.scaled_dot_product_attention(
                        query.transpose(1, 2),
                        key.transpose(1, 2),
                        value.transpose(1, 2),
                        attn_mask=attention_mask,
                    )
                    out = out.transpose(1, 2).flatten(2, 3).type_as(query)
                    to_out = attn.to_out
                    if isinstance(to_out, (nn.ModuleList, list, tuple)):
                        for layer in to_out:
                            out = layer(out)
                    else:
                        out = to_out(out)
                    return out
        return orig_fn(self, attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb)

    _ppu_diffusers_wan_attn_call._ppu_patched = True
    return _ppu_diffusers_wan_attn_call


def _make_diffusers_wan_block_forward(orig_fn):
    """Hook for ``diffusers.models.transformers.transformer_wan.WanTransformerBlock.forward``."""
    def _ppu_diffusers_wan_block_forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        norm1 = getattr(self, "norm1", None)
        norm3 = getattr(self, "norm3", None)
        norm2 = getattr(self, "norm2", None)
        table = getattr(self, "scale_shift_table", None)
        # Diffusers WanTransformerBlock uses norm1 for self-attn, norm2 for cross-attn (attn2),
        # and norm3 for FFN (or norm2 for FFN when cross-attn is absent).
        ffn_norm = norm3 if norm3 is not None else norm2
        if (
            hidden_states.device.type == "cuda"
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and hidden_states.ndim == 3
            and norm1 is not None
            and ffn_norm is not None
            and table is not None
            and getattr(norm1, "weight", None) is None
            and getattr(ffn_norm, "weight", None) is None
            and temb.ndim in (3, 4)
        ):
            eps1 = float(getattr(norm1, "eps", 1e-6))
            eps_ffn = float(getattr(ffn_norm, "eps", 1e-6))
            mod = table.to(device=hidden_states.device, dtype=torch.float32) + temb.float()
            if mod.ndim == 3:
                shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = [
                    t.squeeze(1) for t in mod.chunk(6, dim=1)
                ]
            else:
                shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = [
                    t.squeeze(2) for t in mod.chunk(6, dim=2)
                ]

            norm_hidden = fused_dit_adaln_modulate(
                hidden_states, scale_msa, shift_msa, eps=eps1, norm_type="layernorm"
            )
            attn_output = self.attn1(hidden_states=norm_hidden, rotary_emb=rotary_emb)
            hidden_states = (
                hidden_states.float() + attn_output.float() * _align_mod_param(gate_msa, hidden_states)
            ).to(hidden_states.dtype)

            attn2 = getattr(self, "attn2", None)
            if attn2 is not None and norm2 is not None and norm3 is not None:
                hidden_states = hidden_states + attn2(
                    hidden_states=norm2(hidden_states),
                    encoder_hidden_states=encoder_hidden_states,
                )

            norm_hidden = fused_dit_adaln_modulate(
                hidden_states, c_scale_msa, c_shift_msa, eps=eps_ffn, norm_type="layernorm"
            )
            ff_output = self.ffn(norm_hidden)
            hidden_states = (
                hidden_states.float() + ff_output.float() * _align_mod_param(c_gate_msa, hidden_states)
            ).to(hidden_states.dtype)
            return hidden_states
        return orig_fn(self, hidden_states, encoder_hidden_states, temb, rotary_emb)

    _ppu_diffusers_wan_block_forward._ppu_patched = True
    return _ppu_diffusers_wan_block_forward


def _apply_external_dit_hooks_locked() -> int:
    """Patch installed Wan2.2 / Diffusers DiT modules atomically with rollback on failure."""
    staged: List[Tuple[Any, str, Any]] = []

    def _stage(target: Any, attr: str, factory, min_pos_args: Optional[int] = None) -> None:
        if target is None or not hasattr(target, attr):
            return
        orig = getattr(target, attr)
        if getattr(orig, "_ppu_patched", False):
            return
        if min_pos_args is not None and not _signature_accepts_positional(orig, min_pos_args):
            return
        staged.append((target, attr, orig))
        setattr(target, attr, factory(orig))

    module_specs = (
        (
            "wan.modules.model",
            (
                ("WanRMSNorm", "forward", _make_wan_rmsnorm_forward, 2),
                ("WanAttentionBlock", "forward", _make_wan_attention_block_forward, 8),
            ),
            (
                ("rope_apply", _make_wan_rope_apply, 3),
            ),
        ),
        (
            "diffusers.models.transformers.transformer_wan",
            (
                ("WanRMSNorm", "forward", _make_wan_rmsnorm_forward, 2),
                ("WanAttnProcessor", "__call__", _make_diffusers_wan_attn_processor_call, 3),
                ("WanAttnProcessor2_0", "__call__", _make_diffusers_wan_attn_processor_call, 3),
                ("WanTransformerBlock", "forward", _make_diffusers_wan_block_forward, 5),
            ),
            (),
        ),
    )

    try:
        for mod_name, cls_specs, fn_specs in module_specs:
            if _safe_find_spec(mod_name) is None:
                continue
            mod = importlib.import_module(mod_name)
            for cls_name, attr, factory, min_args in cls_specs:
                _stage(getattr(mod, cls_name, None), attr, factory, min_pos_args=min_args)
            for fn_name, factory, min_args in fn_specs:
                _stage(mod, fn_name, factory, min_pos_args=min_args)
    except Exception:
        while staged:
            target, attr, orig = staged.pop()
            setattr(target, attr, orig)
        raise

    _SAVED_DIT_ATTRS.extend(staged)
    return len(staged)


def _restore_external_dit_hooks_locked() -> int:
    restored = 0
    while _SAVED_DIT_ATTRS:
        target, attr, orig = _SAVED_DIT_ATTRS.pop()
        setattr(target, attr, orig)
        restored += 1
    return restored


def enable_wam_dit_ppu_ops(model: Optional[nn.Module] = None) -> int:
    """Enable native PPU-ZW810E ops globally (and on installed Wan2.2/Diffusers hooks) or on ``model``."""
    global _GLOBAL_WAM_DIT_ENABLED, _GLOBAL_MANUAL_ENABLED
    if model is None:
        with _LOCK:
            if _GLOBAL_WAM_DIT_ENABLED:
                _GLOBAL_MANUAL_ENABLED = True
                return 0
            # Commit state flags ONLY after all hooks succeed atomically.
            count = _apply_external_dit_hooks_locked()
            _GLOBAL_MANUAL_ENABLED = True
            _GLOBAL_WAM_DIT_ENABLED = True
            return count
    count = 0
    for module in model.modules():
        if isinstance(module, WamDiTBlock):
            module.use_ppu_ops = True
            count += 1
        elif isinstance(module, WamDiTModel):
            module._use_ppu_ops_override = True
    return count


def disable_wam_dit_ppu_ops(model: Optional[nn.Module] = None) -> int:
    """Disable native PPU-ZW810E ops globally (surgically restoring hooks) or on ``model``."""
    global _GLOBAL_WAM_DIT_ENABLED, _GLOBAL_MANUAL_ENABLED, _GLOBAL_CTX_REFCOUNT
    if model is None:
        with _LOCK:
            _GLOBAL_MANUAL_ENABLED = False
            _GLOBAL_CTX_REFCOUNT = 0
            if not _GLOBAL_WAM_DIT_ENABLED:
                return 0
            _GLOBAL_WAM_DIT_ENABLED = False
            return _restore_external_dit_hooks_locked()
    count = 0
    for module in model.modules():
        if isinstance(module, WamDiTBlock):
            module.use_ppu_ops = False
            count += 1
        elif isinstance(module, WamDiTModel):
            module._use_ppu_ops_override = False
    return count


def is_wam_dit_ppu_enabled() -> bool:
    with _LOCK:
        return _GLOBAL_WAM_DIT_ENABLED


@contextmanager
def wam_dit_ppu_ops(model: Optional[nn.Module] = None):
    """Refcounted, thread-safe context manager to temporarily enable PPU ops on WAM/DiT."""
    global _GLOBAL_WAM_DIT_ENABLED, _GLOBAL_CTX_REFCOUNT
    if model is None:
        with _LOCK:
            if not _GLOBAL_WAM_DIT_ENABLED:
                _apply_external_dit_hooks_locked()
                _GLOBAL_WAM_DIT_ENABLED = True
            # Increment refcount only AFTER hooks have committed cleanly.
            _GLOBAL_CTX_REFCOUNT += 1
        try:
            yield
        finally:
            with _LOCK:
                _GLOBAL_CTX_REFCOUNT = max(0, _GLOBAL_CTX_REFCOUNT - 1)
                if _GLOBAL_CTX_REFCOUNT == 0 and not _GLOBAL_MANUAL_ENABLED and _GLOBAL_WAM_DIT_ENABLED:
                    _restore_external_dit_hooks_locked()
                    _GLOBAL_WAM_DIT_ENABLED = False
    else:
        saved_blocks = [(m, m.use_ppu_ops) for m in model.modules() if isinstance(m, WamDiTBlock)]
        saved_models = [
            (m, m._use_ppu_ops_override) for m in model.modules() if isinstance(m, WamDiTModel)
        ]
        enable_wam_dit_ppu_ops(model)
        try:
            yield
        finally:
            for m, flag in saved_blocks:
                m.use_ppu_ops = flag
            for m, flag in saved_models:
                m._use_ppu_ops_override = flag


def _align_mod_param(param: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Align ``[B, H]`` per-batch conditioning to ``[B, 1, H]``, leaving ``[B, S, H]`` intact."""
    if param.ndim == 2 and x.ndim == 3:
        return param.unsqueeze(1)
    return param


def _eager_adaln_modulate(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float, norm_type: str
) -> torch.Tensor:
    xf = x.float()
    if norm_type == "rmsnorm":
        xh = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    else:
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        xh = (xf - mean) * torch.rsqrt(var + eps)
    sf = _align_mod_param(scale, x).float()
    bf = _align_mod_param(shift, x).float()
    return (xh * (1.0 + sf) + bf).to(x.dtype)


def _eager_interleaved_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    def _rot(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        a, b = xf[..., 0::2], xf[..., 1::2]
        cf = cos.unsqueeze(-2).float()
        sf = sin.unsqueeze(-2).float()
        if cf.shape[-1] == x.shape[-1]:
            c0, c1 = cf[..., 0::2], cf[..., 1::2]
            s0, s1 = sf[..., 0::2], sf[..., 1::2]
        else:
            c0 = c1 = cf
            s0 = s1 = sf
        o0 = a * c0 - b * s0
        o1 = b * c1 + a * s1
        return torch.stack((o0, o1), dim=-1).flatten(-2).to(x.dtype)

    return _rot(q), _rot(k)


class WamDiTBlock(nn.Module):
    """Synthetic reference/benchmark FastWAM / Zero-WAM / Wan2.2 DiT block.

    Supports both per-batch conditioning ``cond: [B, H]`` and per-token conditioning
    ``cond: [B, S, H]`` in both eager and PPU-fused modes.
    """

    def __init__(
        self,
        hidden_size: int = 1536,
        num_heads: int = 12,
        mlp_hidden_size: Optional[int] = None,
        eps: float = 1e-6,
        norm_type: str = "layernorm",
        use_ppu_ops: Optional[bool] = None,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.mlp_hidden_size = mlp_hidden_size or (hidden_size * 8 // 3 // 64 * 64)
        self.eps = eps
        self.norm_type = norm_type
        self.use_ppu_ops = is_wam_dit_ppu_enabled() if use_ppu_ops is None else use_ppu_ops

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.gate_up_proj = nn.Linear(hidden_size, 2 * self.mlp_hidden_size, bias=False)
        self.down_proj = nn.Linear(self.mlp_hidden_size, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, S, H = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond).chunk(6, dim=-1)
        )

        if self.use_ppu_ops:
            h_msa = fused_dit_adaln_modulate(
                x, scale_msa, shift_msa, eps=self.eps, norm_type=self.norm_type
            )
        else:
            h_msa = _eager_adaln_modulate(x, scale_msa, shift_msa, self.eps, self.norm_type)

        qkv = self.qkv(h_msa).view(B, S, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        if self.use_ppu_ops:
            q, k = fused_vision_rope_3d(q, k, cos, sin, interleaved=True)
        else:
            q, k = _eager_interleaved_rope(q, k, cos, sin)

        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        attn = self.proj(attn.transpose(1, 2).reshape(B, S, H))
        x = x + _align_mod_param(gate_msa, x) * attn

        if self.use_ppu_ops:
            h_mlp = fused_dit_adaln_modulate(
                x, scale_mlp, shift_mlp, eps=self.eps, norm_type=self.norm_type
            )
        else:
            h_mlp = _eager_adaln_modulate(x, scale_mlp, shift_mlp, self.eps, self.norm_type)

        gu = self.gate_up_proj(h_mlp)
        if self.use_ppu_ops:
            ffn = self.down_proj(fused_swiglu_packed(gu))
        else:
            g, u = gu.chunk(2, dim=-1)
            ffn = self.down_proj((F.silu(g.float()) * u.float()).to(gu.dtype))

        return x + _align_mod_param(gate_mlp, x) * ffn


class WamDiTModel(nn.Module):
    """Synthetic multi-layer WAM/VLA DiT reference & benchmark stack.

    When ``use_ppu_ops=None`` (default), inherits the global ``wam_dit_ppu_ops()`` setting.
    """

    def __init__(
        self,
        num_layers: int = 12,
        hidden_size: int = 1536,
        num_heads: int = 12,
        mlp_hidden_size: Optional[int] = None,
        eps: float = 1e-6,
        norm_type: str = "layernorm",
        use_ppu_ops: Optional[bool] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.eps = eps
        self.norm_type = norm_type
        self._use_ppu_ops_override = is_wam_dit_ppu_enabled() if use_ppu_ops is None else use_ppu_ops

        self.cond_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.blocks = nn.ModuleList(
            [
                WamDiTBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    mlp_hidden_size=mlp_hidden_size,
                    eps=eps,
                    norm_type=norm_type,
                    use_ppu_ops=use_ppu_ops,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def _use_ppu_final(self) -> bool:
        if self.blocks:
            return self.blocks[0].use_ppu_ops
        return self._use_ppu_ops_override

    def forward(
        self,
        x: torch.Tensor,
        cond_in: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.cond_proj(cond_in)
        for block in self.blocks:
            x = block(x, cond, cos, sin)
        shift, scale = self.final_mod(cond).chunk(2, dim=-1)
        if self._use_ppu_final():
            x = fused_dit_adaln_modulate(x, scale, shift, eps=self.eps, norm_type=self.norm_type)
        else:
            x = _eager_adaln_modulate(x, scale, shift, self.eps, self.norm_type)
        return self.out_proj(x)
