"""Zero-touch reversible PPU-ZW810E runtime hooks for VeOmni and HuggingFace Qwen2/Qwen2.5-VL/Llama."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from contextlib import contextmanager
from threading import Lock
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.train_ops import (
    fused_rmsnorm,
    fused_swiglu,
    fused_vision_rope_3d,
    ppu_swiglu_mlp,
)

_LOCK = Lock()
_ENABLED = False
_MANUAL_ENABLED = False
_CTX_REFCOUNT = 0
_SAVED_ATTRS: List[Tuple[Any, str, Any]] = []
_VEOMNI_RESTORE_CALLBACKS: List[Callable[[], None]] = []
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _safe_find_spec(mod_name: str) -> Optional[Any]:
    """Safely check module availability even when parent packages are absent."""
    top = mod_name.split(".", 1)[0]
    try:
        if importlib.util.find_spec(top) is None:
            return None
        return importlib.util.find_spec(mod_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None


def _is_silu_activation(act_fn: Any) -> bool:
    if isinstance(act_fn, nn.SiLU):
        return True
    name = type(act_fn).__name__
    return name in ("SiLU", "SiLUActivation")


def _make_rmsnorm_forward(orig_fn):
    def _ppu_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Match upstream dtype promotion semantics: upstream Qwen2RMSNorm casts normalized
        # states to hidden_states.dtype then multiplies by self.weight (so FP32 weight * BF16 x
        # produces FP32). Use native fused_rmsnorm when dtypes match; delegate mixed-dtype
        # cases to upstream so output dtype & numerics match 100%.
        if (
            hidden_states.device.type == "cuda"
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and self.weight.device == hidden_states.device
            and self.weight.dtype == hidden_states.dtype
        ):
            return fused_rmsnorm(hidden_states, self.weight, float(self.variance_epsilon))
        return orig_fn(self, hidden_states)

    _ppu_rmsnorm_forward._ppu_patched = True
    return _ppu_rmsnorm_forward


def _make_swiglu_mlp_forward(orig_fn):
    def _ppu_swiglu_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.device.type == "cuda"
            and x.dtype in _SUPPORTED_DTYPES
            and _is_silu_activation(getattr(self, "act_fn", None))
        ):
            gate = self.gate_proj(x)
            up = self.up_proj(x)
            if gate.dtype == up.dtype and gate.dtype in _SUPPORTED_DTYPES:
                return self.down_proj(fused_swiglu(gate, up))
        return orig_fn(self, x)

    _ppu_swiglu_mlp_forward._ppu_patched = True
    return _ppu_swiglu_mlp_forward


def _can_use_native_vision_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> bool:
    if not (
        isinstance(q, torch.Tensor)
        and isinstance(k, torch.Tensor)
        and isinstance(cos, torch.Tensor)
        and isinstance(sin, torch.Tensor)
    ):
        return False
    if q.device.type != "cuda" or any(t.device != q.device for t in (k, cos, sin)):
        return False
    if any(t.dtype not in _SUPPORTED_DTYPES for t in (q, k, cos, sin)):
        return False
    if q.ndim not in (3, 4) or k.ndim != q.ndim or q.shape[:-2] != k.shape[:-2]:
        return False
    dim = q.shape[-1]
    if dim <= 0 or (dim % 2) != 0 or dim != k.shape[-1]:
        return False
    seq = q.shape[-3]
    half = dim // 2
    if cos.shape != sin.shape:
        return False
    # Match upstream Transformers broadcasting semantics:
    # - 3D q/k [S, H, D] with 3D cos/sin [1, S, D] broadcasts output to 4D [1, S, H, D] upstream,
    #   so ONLY take native fast path when output rank matches q.ndim:
    #   * q.ndim == 3 -> cos.ndim == 2 ([S, D], [1, D], or half-dim equivalents)
    #   * q.ndim == 4 -> cos.ndim in (2, 3) ([S, D], [1, D], [1, S, D], [1, 1, D], [B, S, D], [B, 1, D], or half-dim)
    if q.ndim == 3:
        if cos.ndim != 2:
            return False
        valid_shapes = {(seq, dim), (1, dim), (seq, half), (1, half)}
    else:
        batch = q.shape[0]
        if cos.ndim not in (2, 3):
            return False
        valid_shapes = {
            (seq, dim), (1, dim), (1, seq, dim), (1, 1, dim), (batch, seq, dim), (batch, 1, dim),
            (seq, half), (1, half), (1, seq, half), (1, 1, half), (batch, seq, half), (batch, 1, half),
        }
    return tuple(cos.shape) in valid_shapes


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


def _make_vision_rope_fn(orig_fn):
    def _ppu_apply_rotary_pos_emb_vision(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if _can_use_native_vision_rope(q, k, cos, sin):
            return fused_vision_rope_3d(q, k, cos, sin, interleaved=False)
        return orig_fn(q, k, cos, sin)

    _ppu_apply_rotary_pos_emb_vision._ppu_patched = True
    return _ppu_apply_rotary_pos_emb_vision


def _make_multimodal_rope_fn(orig_fn):
    def _ppu_apply_multimodal_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mrope_section,
        unsqueeze_dim: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            q.device.type == "cuda"
            and q.ndim == 4
            and k.ndim == 4
            and unsqueeze_dim in (1, 2)
            and all(t.device == q.device and t.dtype in _SUPPORTED_DTYPES for t in (q, k, cos, sin))
        ):
            mrope_sec = list(mrope_section) * 2
            cos_3d = torch.cat(
                [m[i % 3] for i, m in enumerate(cos.split(mrope_sec, dim=-1))], dim=-1
            )
            sin_3d = torch.cat(
                [m[i % 3] for i, m in enumerate(sin.split(mrope_sec, dim=-1))], dim=-1
            )
            if unsqueeze_dim == 1:
                q_t, k_t = q.transpose(1, 2), k.transpose(1, 2)
                if _can_use_native_vision_rope(q_t, k_t, cos_3d, sin_3d):
                    q_rot, k_rot = fused_vision_rope_3d(
                        q_t, k_t, cos_3d, sin_3d, interleaved=False
                    )
                    return q_rot.transpose(1, 2), k_rot.transpose(1, 2)
            elif _can_use_native_vision_rope(q, k, cos_3d, sin_3d):
                return fused_vision_rope_3d(q, k, cos_3d, sin_3d, interleaved=False)
        return orig_fn(q, k, cos, sin, mrope_section, unsqueeze_dim=unsqueeze_dim)

    _ppu_apply_multimodal_rotary_pos_emb._ppu_patched = True
    return _ppu_apply_multimodal_rotary_pos_emb


def _find_registry_dict(registry: Any) -> Optional[dict]:
    for attr_name in ("_registry", "_kernels", "_specs", "registry", "specs"):
        container = getattr(registry, attr_name, None)
        if isinstance(container, dict):
            return container
    return None


def _surgical_register_in_registry(
    registry: Any,
    spec: Any,
    restore_callbacks: List[Callable[[], None]],
) -> None:
    """Register ``spec`` and record a surgical delta-only rollback callback.

    Unlike clearing the whole registry dict, this restores ONLY the exact keys/elements
    inserted or replaced by our ``register(spec)`` call so unrelated kernels registered
    after ``enable_veomni_ppu_ops()`` survive ``disable_veomni_ppu_ops()`` intact.
    """
    container = _find_registry_dict(registry)
    if container is None:
        registry.register(spec)
        if hasattr(registry, "unregister"):
            def _unreg(reg=registry, s=spec):
                try:
                    reg.unregister(name=s.name, op_name=s.op_name, variant=s.variant)
                except TypeError:
                    try:
                        reg.unregister(s.op_name, s.name)
                    except Exception:
                        pass
                except Exception:
                    pass
            restore_callbacks.append(_unreg)
        return

    before = {
        k: (v.copy() if isinstance(v, (dict, list, set)) else v)
        for k, v in container.items()
    }
    registry.register(spec)

    # Compute exact delta inserted/modified in `container` (recording exact installed objects
    # so disable() checks identity and preserves any subsequent force=True overwrite!).
    inserted_flat: List[Tuple[Any, Any]] = []
    inserted_dict_buckets: List[Tuple[Any, List[Tuple[Any, Any]]]] = []
    inserted_list_buckets: List[Tuple[Any, List[Any]]] = []
    inserted_set_buckets: List[Tuple[Any, List[Any]]] = []
    replaced_top_entries: List[Tuple[Any, Any, Any]] = []
    nested_dict_inserted: List[Tuple[Any, Any, Any]] = []
    nested_dict_replaced: List[Tuple[Any, Any, Any, Any]] = []
    nested_list_added: List[Tuple[Any, List[Any]]] = []
    nested_set_added: List[Tuple[Any, List[Any]]] = []

    for k, new_v in container.items():
        if k not in before:
            if isinstance(new_v, dict):
                inserted_dict_buckets.append((k, [(nk, nv) for nk, nv in new_v.items()]))
            elif isinstance(new_v, list):
                inserted_list_buckets.append((k, list(new_v)))
            elif isinstance(new_v, set):
                inserted_set_buckets.append((k, list(new_v)))
            else:
                inserted_flat.append((k, new_v))
        else:
            old_v = before[k]
            if isinstance(old_v, dict) and isinstance(new_v, dict):
                for nk, nv in new_v.items():
                    if nk not in old_v:
                        nested_dict_inserted.append((k, nk, nv))
                    elif old_v[nk] is not nv:
                        nested_dict_replaced.append((k, nk, old_v[nk], nv))
            elif isinstance(old_v, list) and isinstance(new_v, list):
                if len(new_v) > len(old_v):
                    nested_list_added.append((k, list(new_v[len(old_v):])))
            elif isinstance(old_v, set) and isinstance(new_v, set):
                diff = [item for item in new_v if item not in old_v]
                if diff:
                    nested_set_added.append((k, diff))
            elif old_v is not new_v:
                replaced_top_entries.append((k, old_v, new_v))

    def _surgical_restore(
        c=container,
        ins_flat=inserted_flat,
        ins_dict_b=inserted_dict_buckets,
        ins_list_b=inserted_list_buckets,
        ins_set_b=inserted_set_buckets,
        rep_top=replaced_top_entries,
        ins_nested=nested_dict_inserted,
        rep_nested=nested_dict_replaced,
        add_list=nested_list_added,
        add_set=nested_set_added,
    ):
        for k, installed in ins_flat:
            if c.get(k) is installed:
                c.pop(k, None)
        for k, inner_items in ins_dict_b:
            sub = c.get(k)
            if isinstance(sub, dict):
                for nk, installed in inner_items:
                    if sub.get(nk) is installed:
                        sub.pop(nk, None)
                if not sub:
                    c.pop(k, None)
        for k, items in ins_list_b:
            sub = c.get(k)
            if isinstance(sub, list):
                for item in items:
                    for idx, elem in enumerate(sub):
                        if elem is item:
                            sub.pop(idx)
                            break
                if not sub:
                    c.pop(k, None)
        for k, items in ins_set_b:
            sub = c.get(k)
            if isinstance(sub, set):
                for item in items:
                    sub.discard(item)
                if not sub:
                    c.pop(k, None)
        for k, old_v, installed in rep_top:
            if c.get(k) is installed:
                c[k] = old_v
        for k, nk, installed in ins_nested:
            sub = c.get(k)
            if isinstance(sub, dict) and sub.get(nk) is installed:
                sub.pop(nk, None)
                if not sub:
                    c.pop(k, None)
        for k, nk, old_nv, installed in rep_nested:
            sub = c.get(k)
            if isinstance(sub, dict) and sub.get(nk) is installed:
                sub[nk] = old_nv
        for k, items in add_list:
            sub = c.get(k)
            if isinstance(sub, list):
                for item in items:
                    for idx, elem in enumerate(sub):
                        if elem is item:
                            sub.pop(idx)
                            break
        for k, items in add_set:
            sub = c.get(k)
            if isinstance(sub, set):
                for item in items:
                    sub.discard(item)

    restore_callbacks.append(_surgical_restore)


def _register_veomni_backends(restore_callbacks: List[Callable[[], None]]) -> bool:
    if _safe_find_spec("veomni") is None:
        return False
    if _safe_find_spec("veomni.ops.kernel_registry") is None:
        return False

    from veomni.ops.kernel_registry import KERNEL_REGISTRY, HardwareRequirement, KernelSpec

    hardware = HardwareRequirement(device_type="cuda")
    # Match upstream VeOmni op names ("rms_norm", "swiglu_mlp", "rotary_pos_emb_vision").
    specs = (
        ("ppu_zw810e", "swiglu_mlp", "standard", lambda: ppu_swiglu_mlp),
        ("ppu_zw810e", "rotary_pos_emb_vision", "full", lambda: fused_vision_rope_3d),
        ("ppu_zw810e", "rms_norm", "standard", lambda: fused_rmsnorm),
    )
    for name, op, variant, factory in specs:
        spec = KernelSpec(name=name, op_name=op, variant=variant, factory=factory, hardware=hardware)
        _surgical_register_in_registry(KERNEL_REGISTRY, spec, restore_callbacks)

    if _safe_find_spec("veomni.ops.config.registry") is not None:
        from veomni.ops.config.registry import BackendSpec, get_op

        op_cfg = get_op("swiglu_mlp")
        if hasattr(op_cfg, "backends") and isinstance(op_cfg.backends, dict):
            had_prev = "ppu_zw810e" in op_cfg.backends
            prev_val = op_cfg.backends.get("ppu_zw810e")
            installed_spec = BackendSpec(
                entry="integrations.veomni_ppu.veomni_patch:PPUVeOmniSwiGLUMLP",
                requires=("torch",),
            )
            op_cfg.backends["ppu_zw810e"] = installed_spec

            def _restore_backend(backends=op_cfg.backends, existed=had_prev, old=prev_val, installed=installed_spec):
                if backends.get("ppu_zw810e") is installed:
                    if existed:
                        backends["ppu_zw810e"] = old
                    else:
                        backends.pop("ppu_zw810e", None)

            restore_callbacks.append(_restore_backend)
    return True


def _apply_patches_locked() -> Dict[str, Any]:
    """Atomically apply VeOmni + HuggingFace patches under ``_LOCK`` with full rollback on error."""
    global _ENABLED
    staged_attrs: List[Tuple[Any, str, Any]] = []
    staged_veomni_restores: List[Callable[[], None]] = []
    patched_labels: List[str] = []
    veomni_registered = False

    def _stage_attr(target: Any, attr: str, wrapper_factory, label: str, min_pos_args: Optional[int] = None) -> None:
        if not hasattr(target, attr):
            return
        orig = getattr(target, attr)
        if getattr(orig, "_ppu_patched", False):
            return
        if min_pos_args is not None and not _signature_accepts_positional(orig, min_pos_args):
            return
        staged_attrs.append((target, attr, orig))
        setattr(target, attr, wrapper_factory(orig))
        patched_labels.append(label)

    try:
        veomni_registered = _register_veomni_backends(staged_veomni_restores)
        hf_targets = (
            (
                "transformers.models.qwen2.modeling_qwen2",
                (("Qwen2RMSNorm", "forward", _make_rmsnorm_forward),
                 ("Qwen2MLP", "forward", _make_swiglu_mlp_forward)),
                (),
            ),
            (
                "transformers.models.qwen2_vl.modeling_qwen2_vl",
                (("Qwen2RMSNorm", "forward", _make_rmsnorm_forward),
                 ("Qwen2MLP", "forward", _make_swiglu_mlp_forward)),
                (("apply_rotary_pos_emb_vision", _make_vision_rope_fn, 4),
                 ("apply_multimodal_rotary_pos_emb", _make_multimodal_rope_fn, 5)),
            ),
            (
                "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl",
                (("Qwen2RMSNorm", "forward", _make_rmsnorm_forward),
                 ("Qwen2MLP", "forward", _make_swiglu_mlp_forward),
                 ("Qwen2_5_VLMLP", "forward", _make_swiglu_mlp_forward)),
                (("apply_rotary_pos_emb_vision", _make_vision_rope_fn, 4),
                 ("apply_multimodal_rotary_pos_emb", _make_multimodal_rope_fn, 5)),
            ),
            (
                "transformers.models.llama.modeling_llama",
                (("LlamaRMSNorm", "forward", _make_rmsnorm_forward),
                 ("LlamaMLP", "forward", _make_swiglu_mlp_forward)),
                (),
            ),
        )
        for mod_name, cls_patches, fn_patches in hf_targets:
            if _safe_find_spec(mod_name) is None:
                continue
            mod = importlib.import_module(mod_name)
            for cls_name, attr, factory in cls_patches:
                cls = getattr(mod, cls_name, None)
                if cls is not None:
                    _stage_attr(cls, attr, factory, f"{mod_name}.{cls_name}.{attr}")
            for fn_name, factory, min_args in fn_patches:
                _stage_attr(mod, fn_name, factory, f"{mod_name}.{fn_name}", min_pos_args=min_args)
    except Exception:
        # Atomic rollback of all staged patches on any partial failure.
        while staged_attrs:
            target, attr, orig = staged_attrs.pop()
            setattr(target, attr, orig)
        while staged_veomni_restores:
            cb = staged_veomni_restores.pop()
            try:
                cb()
            except Exception:
                pass
        raise

    _SAVED_ATTRS.extend(staged_attrs)
    _VEOMNI_RESTORE_CALLBACKS.extend(staged_veomni_restores)
    _ENABLED = True
    return {
        "enabled": _ENABLED,
        "veomni_registered": veomni_registered,
        "transformers_patched": patched_labels,
    }


def _restore_patches_locked() -> int:
    """Restore all patched attributes & VeOmni registry entries under ``_LOCK``."""
    global _ENABLED
    restored = 0
    while _SAVED_ATTRS:
        target, attr, orig = _SAVED_ATTRS.pop()
        setattr(target, attr, orig)
        restored += 1
    while _VEOMNI_RESTORE_CALLBACKS:
        cb = _VEOMNI_RESTORE_CALLBACKS.pop()
        cb()
        restored += 1
    _ENABLED = False
    return restored


def enable_veomni_ppu_ops() -> Dict[str, Any]:
    """Enable native PPU-ZW810E training kernels across VeOmni and HuggingFace Qwen/Llama modules."""
    global _MANUAL_ENABLED
    with _LOCK:
        if _ENABLED:
            _MANUAL_ENABLED = True
            return {
                "enabled": True,
                "veomni_registered": len(_VEOMNI_RESTORE_CALLBACKS) > 0,
                "transformers_patched": [],
            }
        # Commit _MANUAL_ENABLED only AFTER all patches succeed atomically.
        result = _apply_patches_locked()
        _MANUAL_ENABLED = True
        return result


def disable_veomni_ppu_ops() -> int:
    """Restore all patched HuggingFace/VeOmni attributes & registry entries cleanly."""
    global _MANUAL_ENABLED, _CTX_REFCOUNT
    with _LOCK:
        _MANUAL_ENABLED = False
        _CTX_REFCOUNT = 0
        if not _ENABLED:
            return 0
        return _restore_patches_locked()


def is_veomni_ppu_enabled() -> bool:
    """Return True if VeOmni/Transformers PPU ops hooks are currently active."""
    with _LOCK:
        return _ENABLED


@contextmanager
def veomni_ppu_ops():
    """Refcounted, thread-safe context manager for overlapping PPU ops scopes."""
    global _CTX_REFCOUNT
    with _LOCK:
        if not _ENABLED:
            _apply_patches_locked()
        # Increment refcount only AFTER patches have succeeded atomically.
        _CTX_REFCOUNT += 1
    try:
        yield
    finally:
        with _LOCK:
            _CTX_REFCOUNT = max(0, _CTX_REFCOUNT - 1)
            if _CTX_REFCOUNT == 0 and not _MANUAL_ENABLED and _ENABLED:
                _restore_patches_locked()


class PPUVeOmniSwiGLUMLP(nn.Module):
    """Drop-in SwiGLU MLP module compatible with VeOmni BackendSpec."""

    def __init__(self, config, intermediate_size=None, **linear_kwargs):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )
        bias = linear_kwargs.pop("bias", getattr(config, "mlp_bias", False))
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, **linear_kwargs)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, **linear_kwargs)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias, **linear_kwargs)

    forward = ppu_swiglu_mlp


class VeOmniMultimodalBlock(nn.Module):
    """Synthetic VeOmni / Qwen2.5-VL reference block with 3D Vision RoPE, RMSNorm, and SwiGLU."""

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 16,
        intermediate_size: int = 5504,
        rms_norm_eps: float = 1e-6,
        use_ppu_ops: bool = False,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.rms_norm_eps = rms_norm_eps
        self.use_ppu_ops = use_ppu_ops

        self.norm1_weight = nn.Parameter(torch.ones(hidden_size))
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.norm2_weight = nn.Parameter(torch.ones(hidden_size))
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def _rmsnorm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.use_ppu_ops:
            return fused_rmsnorm(x, weight, eps=self.rms_norm_eps)
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        return (xf * rstd * weight.float()).to(x.dtype)

    def _rope(
        self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_ppu_ops:
            return fused_vision_rope_3d(q, k, cos, sin, interleaved=False)
        half = q.shape[-1] // 2
        cf, sf = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
        qf, kf = q.float(), k.float()
        q_rot = torch.cat(
            (qf[..., :half] * cf[..., :half] - qf[..., half:] * sf[..., :half],
             qf[..., half:] * cf[..., half:] + qf[..., :half] * sf[..., half:]),
            dim=-1,
        ).to(q.dtype)
        k_rot = torch.cat(
            (kf[..., :half] * cf[..., :half] - kf[..., half:] * sf[..., :half],
             kf[..., half:] * cf[..., half:] + kf[..., :half] * sf[..., half:]),
            dim=-1,
        ).to(k.dtype)
        return q_rot, k_rot

    def _swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.use_ppu_ops:
            return fused_swiglu(gate, up)
        return (F.silu(gate.float()) * up.float()).to(gate.dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, S, H = x.shape
        h = self._rmsnorm(x, self.norm1_weight)
        # Non-contiguous qkv.unbind() views — zero copy when use_ppu_ops=True!
        qkv = self.qkv(h).view(B, S, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k = self._rope(q, k, cos, sin)
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        attn = attn.transpose(1, 2).reshape(B, S, H)
        x = x + self.o_proj(attn)

        h2 = self._rmsnorm(x, self.norm2_weight)
        mlp_out = self.down_proj(self._swiglu(self.gate_proj(h2), self.up_proj(h2)))
        return x + mlp_out
