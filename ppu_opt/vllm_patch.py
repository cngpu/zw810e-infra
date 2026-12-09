"""
ppu_opt.vllm_patch — Drop-in vLLM / vllm-sail patch enabling accelerated W4A16
(AWQ & GPTQ) execution on Zhenwu 810E (PPU-ZW810E / ppu_10), where native Marlin
is unavailable.

Key safety guarantees:
  - Hooks `GPTQLinearMethod.process_weights_after_loading` BEFORE vLLM's in-place
    `ops.gptq_shuffle` (ExLlama layout) mutates `layer.qweight`, repacking raw GPTQ
    nibbles cleanly into 810E format while letting vLLM finish its own setup.
  - If a layer was already shuffled (`exllama_state == ExllamaState.READY`) before
    the patch was installed and has no pre-shuffle cache, cleanly falls back to the
    original vLLM implementation instead of misreading ExLlama-shuffled nibbles.
  - Detects `gptq_v1` (zp_offset=1) vs `gptq_v2` (zp_offset=0) / symmetric configs.
  - Falls back cleanly on unsupported group sizes (e.g., `group_size == -1` or
    not in `{32, 64, 128}`) or `desc_act=True` or `weight_bits != 4`.
  - Cleans up cached `_ppu_w4a16_packed` tensors on `remove_vllm_w4a16_patch()`.
"""

from __future__ import annotations

import weakref
from typing import Any, Optional

import torch

from kernels.w4a16_marlin import (
    PackedW4A16Weight,
    repack_awq_weights,
    repack_gptq_weights,
    w4a16_linear,
)

_SUPPORTED_GROUP_SIZES = (32, 64, 128)

_PATCHED = False
_ORIG_AWQ_APPLY = None
_ORIG_AWQ_PROCESS_WEIGHTS = None
_ORIG_GPTQ_APPLY = None
_ORIG_GPTQ_PROCESS_WEIGHTS = None
_PACKED_LAYERS: "weakref.WeakSet[torch.nn.Module]" = weakref.WeakSet()


def _weight_cache_key(layer: torch.nn.Module, dtype: torch.dtype) -> tuple[Any, ...]:
    """
    Build a versioned cache key from tensor data_ptr + autograd _version so
    load_state_dict() or in-place weight mutations immediately invalidate stale caches.
    """
    qw = getattr(layer, "qweight", None)
    sc = getattr(layer, "scales", None)
    qz = getattr(layer, "qzeros", None)
    return (
        dtype,
        qw.data_ptr() if qw is not None else 0,
        getattr(qw, "_version", 0) if qw is not None else 0,
        sc.data_ptr() if sc is not None else 0,
        getattr(sc, "_version", 0) if sc is not None else 0,
        qz.data_ptr() if qz is not None else 0,
        getattr(qz, "_version", 0) if qz is not None else 0,
    )


def _clear_layer_cache(layer: torch.nn.Module) -> None:
    for attr in ("_ppu_w4a16_packed", "_ppu_w4a16_cache_key"):
        if hasattr(layer, attr):
            try:
                delattr(layer, attr)
            except Exception:
                pass


def _on_gptq_state_dict_hook(
    module: torch.nn.Module,
    destination: dict[str, Any],
    prefix: str,
    local_metadata: dict[str, Any],
) -> None:
    """Record ExLlama shuffle state in PyTorch state_dict._metadata (no extra tensor keys)."""
    state = getattr(module, "exllama_state", None)
    state_name = getattr(state, "name", None)
    if state_name is not None:
        local_metadata["ppu_exllama_state"] = state_name


def _on_gptq_load_state_dict_pre_hook(
    module: torch.nn.Module,
    state_dict: dict[str, Any],
    prefix: str,
    local_metadata: Optional[dict[str, Any]],
    *_args: Any,
) -> None:
    """
    Distinguish all three GPTQ state_dict reload cases cleanly:
      (a) Only scales/qzeros updated (qweight NOT in state_dict):
          NEVER touch exllama_state! Leave qweight shuffle state intact; the versioned
          cache key in `_ppu_gptq_apply` refreshes scales/zeros on the existing packed qweight
          (or delegates to ExLlama if uncached).
      (b) qweight IS in state_dict AND local_metadata['ppu_exllama_state'] == 'READY':
          The checkpoint came from an already-shuffled READY layer — clear any stale packed
          cache and preserve exllama_state = READY so native ExLlama runs on the shuffled qweight.
      (c) qweight IS in state_dict WITHOUT READY metadata (raw GPTQ checkpoint):
          Clear stale packed cache and reset exllama_state = UNINITIALIZED so subsequent
          process_weights_after_loading() or apply() repacks the new raw nibbles cleanly.
    """
    has_qw = f"{prefix}qweight" in state_dict
    has_sc = f"{prefix}scales" in state_dict
    has_qz = f"{prefix}qzeros" in state_dict

    if not has_qw:
        # Case (a): scales/qzeros-only update -> do NOT touch exllama_state!
        # If no pre-shuffle cache exists, nothing to clear; if one exists, versioned
        # cache check in apply() refreshes scales/zeros while keeping packed qweight.
        if (has_sc or has_qz) and not hasattr(module, "_ppu_w4a16_packed"):
            _clear_layer_cache(module)
        return

    # qweight IS being replaced -> invalidate packed weight cache
    _clear_layer_cache(module)
    saved_state = (local_metadata or {}).get("ppu_exllama_state")
    cur_state = getattr(module, "exllama_state", None)
    if cur_state is None:
        return
    state_cls = type(cur_state)
    if saved_state == "READY":
        if hasattr(state_cls, "READY"):
            module.exllama_state = state_cls.READY
    else:
        if hasattr(state_cls, "UNINITIALIZED"):
            module.exllama_state = state_cls.UNINITIALIZED


def _ensure_gptq_load_hook(layer: torch.nn.Module) -> None:
    if not hasattr(layer, "_ppu_w4a16_load_hook"):
        handle = layer._register_load_state_dict_pre_hook(
            _on_gptq_load_state_dict_pre_hook, with_module=True
        )
        setattr(layer, "_ppu_w4a16_load_hook", handle)
        _PACKED_LAYERS.add(layer)
    if not hasattr(layer, "_ppu_w4a16_sd_hook"):
        sd_handle = layer._register_state_dict_hook(_on_gptq_state_dict_hook)
        setattr(layer, "_ppu_w4a16_sd_hook", sd_handle)
        _PACKED_LAYERS.add(layer)


def _refresh_gptq_scales_zeros(
    layer: torch.nn.Module,
    quant_config: Any,
    existing: PackedW4A16Weight,
    dtype: torch.dtype,
) -> Optional[PackedW4A16Weight]:
    """
    Refresh scales & zeros on an existing PackedW4A16Weight when qweight did NOT change
    (e.g., scales-only or qzeros-only reload on a READY layer).
    """
    group_size = _can_repack_gptq_raw(layer, quant_config)
    if group_size is None or group_size != existing.group_size:
        return None
    N = existing.out_features
    K = existing.in_features
    num_groups = K // group_size
    zp_offset, symmetric = _infer_gptq_zp_semantics(quant_config, layer)
    scales_packed = layer.scales.data.transpose(0, 1).to(dtype).contiguous()
    zeros_packed: Optional[torch.Tensor] = None
    qzeros = getattr(layer, "qzeros", None)
    if not symmetric and qzeros is not None:
        qz_unpacked = torch.empty((num_groups, N // 8, 8), dtype=torch.uint8, device=qzeros.device)
        for i in range(8):
            qz_unpacked[:, :, i] = (((qzeros.data >> (4 * i)) & 0xF) + zp_offset).to(torch.uint8)
        zeros_packed = qz_unpacked.reshape(num_groups, N).transpose(0, 1).contiguous()
    return PackedW4A16Weight(
        qweight=existing.qweight,
        scales=scales_packed,
        zeros=zeros_packed,
        group_size=group_size,
        in_features=K,
        out_features=N,
    )


def _infer_gptq_zp_semantics(quant_config: Any, layer: torch.nn.Module) -> tuple[int, bool]:
    """
    Determine `(zp_offset, symmetric)` from vLLM's quant_config / checkpoint metadata:
      - GPTQ v2 (`checkpoint_format == 'gptq_v2'` or `is_gptq_v2=True`): zp_offset = 0
      - Standard AutoGPTQ / GPTQ v1: zp_offset = 1
      - Symmetric (`sym=True` or `qzeros is None`): symmetric = True
    """
    qzeros = getattr(layer, "qzeros", None)
    sym = bool(
        getattr(quant_config, "sym", False)
        or getattr(quant_config, "is_sym", False)
        or (qzeros is None)
    )
    fmt = str(
        getattr(quant_config, "checkpoint_format", "")
        or getattr(quant_config, "format", "")
        or ""
    ).lower()
    is_v2 = (
        ("v2" in fmt)
        or bool(getattr(quant_config, "gptq_v2", False))
        or bool(getattr(quant_config, "is_gptq_v2", False))
    )
    zp_offset = 0 if is_v2 else 1
    return zp_offset, sym


def _is_exllama_ready(layer: torch.nn.Module) -> bool:
    state = getattr(layer, "exllama_state", None)
    if state is None:
        return False
    # Compare by enum name or value to stay independent of enum identity reloads
    name = getattr(state, "name", None)
    if name is not None:
        return name == "READY"
    return str(state).endswith("READY")


def _can_repack_awq(layer: torch.nn.Module, quant_config: Any) -> Optional[int]:
    qweight = getattr(layer, "qweight", None)
    scales = getattr(layer, "scales", None)
    if qweight is None or scales is None or not qweight.is_cuda or not scales.is_cuda:
        return None
    if qweight.ndim != 2 or scales.ndim != 2:
        return None
    K, N8 = qweight.shape
    num_groups, N_s = scales.shape
    if num_groups <= 0 or K % num_groups != 0 or N_s != N8 * 8:
        return None
    group_size = K // num_groups
    cfg_g = getattr(quant_config, "group_size", None)
    if cfg_g is not None and cfg_g != group_size:
        return None
    if group_size not in _SUPPORTED_GROUP_SIZES or K % 32 != 0:
        return None
    qzeros = getattr(layer, "qzeros", None)
    if qzeros is not None and qzeros.shape != (num_groups, N8):
        return None
    return group_size


def _can_repack_gptq_raw(layer: torch.nn.Module, quant_config: Any) -> Optional[int]:
    weight_bits = getattr(quant_config, "weight_bits", 4)
    desc_act = getattr(quant_config, "desc_act", False)
    cfg_g = getattr(quant_config, "group_size", None)
    if weight_bits != 4 or desc_act:
        return None
    if cfg_g is not None and (cfg_g == -1 or cfg_g not in _SUPPORTED_GROUP_SIZES):
        return None

    qweight = getattr(layer, "qweight", None)
    scales = getattr(layer, "scales", None)
    if qweight is None or scales is None or not qweight.is_cuda or not scales.is_cuda:
        return None
    if qweight.ndim != 2 or scales.ndim != 2:
        return None
    K8, N = qweight.shape
    K = K8 * 8
    num_groups, N_s = scales.shape
    if num_groups <= 0 or K % num_groups != 0 or N_s != N:
        return None
    group_size = K // num_groups
    if group_size not in _SUPPORTED_GROUP_SIZES or K % 32 != 0:
        return None
    if cfg_g is not None and cfg_g != group_size:
        return None
    qzeros = getattr(layer, "qzeros", None)
    if qzeros is not None and qzeros.shape != (num_groups, N // 8):
        return None
    return group_size


def _get_or_repack_awq(
    layer: torch.nn.Module,
    quant_config: Any,
    dtype: torch.dtype,
) -> Optional[PackedW4A16Weight]:
    key = _weight_cache_key(layer, dtype)
    cached: Optional[PackedW4A16Weight] = getattr(layer, "_ppu_w4a16_packed", None)
    cached_key = getattr(layer, "_ppu_w4a16_cache_key", None)
    if cached is not None and cached_key == key:
        return cached

    group_size = _can_repack_awq(layer, quant_config)
    if group_size is None:
        _clear_layer_cache(layer)
        return None

    packed = repack_awq_weights(
        layer.qweight.data,
        layer.scales.data,
        layer.qzeros.data if getattr(layer, "qzeros", None) is not None else None,
        group_size=group_size,
        awq_interleaved=True,
        out_dtype=dtype,
    )
    setattr(layer, "_ppu_w4a16_packed", packed)
    setattr(layer, "_ppu_w4a16_cache_key", key)
    _PACKED_LAYERS.add(layer)
    return packed


def _repack_gptq_before_shuffle(
    layer: torch.nn.Module,
    quant_config: Any,
    dtype: Optional[torch.dtype] = None,
) -> Optional[PackedW4A16Weight]:
    """Repack raw (unshuffled) GPTQ weights into 810E format and cache on `layer`."""
    if _is_exllama_ready(layer):
        # qweight has ALREADY been shuffled in-place by ExLlama — never repack shuffled data!
        return None
    group_size = _can_repack_gptq_raw(layer, quant_config)
    if group_size is None:
        return None

    zp_offset, symmetric = _infer_gptq_zp_semantics(quant_config, layer)
    qzeros = getattr(layer, "qzeros", None)
    target_dtype = dtype or (
        layer.scales.dtype
        if layer.scales.dtype in (torch.float16, torch.bfloat16)
        else torch.float16
    )
    packed = repack_gptq_weights(
        layer.qweight.data,
        layer.scales.data,
        qzeros=qzeros.data if qzeros is not None else None,
        group_size=group_size,
        zp_offset=zp_offset,
        symmetric=symmetric,
        out_dtype=target_dtype,
    )
    setattr(layer, "_ppu_w4a16_packed", packed)
    setattr(layer, "_ppu_w4a16_cache_key", _weight_cache_key(layer, target_dtype))
    _PACKED_LAYERS.add(layer)
    return packed


def apply_vllm_w4a16_patch(enable_awq: bool = True, enable_gptq: bool = True) -> dict[str, bool]:
    """
    Monkey-patch `vllm`'s AWQLinearMethod and GPTQLinearMethod to dispatch
    through `ppu_w4a16` on Zhenwu 810E (ppu_10).

    - Hooks `process_weights_after_loading` on both AWQ and GPTQ:
      * For GPTQ, captures raw nibbles BEFORE `ops.gptq_shuffle` mutates `qweight` in-place.
      * Keys cached weights by `(dtype, qweight ptr/version, scales ptr/version, qzeros ptr/version)`
        so `load_state_dict()` or in-place weight reloads immediately invalidate stale caches.
    - Already-shuffled layers without a matching pre-shuffle cache cleanly fall back to original vLLM.
    """
    global _PATCHED, _ORIG_AWQ_APPLY, _ORIG_AWQ_PROCESS_WEIGHTS
    global _ORIG_GPTQ_APPLY, _ORIG_GPTQ_PROCESS_WEIGHTS
    result = {"awq_patched": False, "gptq_patched": False}

    if enable_awq:
        try:
            from vllm.model_executor.layers.quantization.awq import AWQLinearMethod

            if _ORIG_AWQ_APPLY is None:
                _ORIG_AWQ_APPLY = AWQLinearMethod.apply
            if _ORIG_AWQ_PROCESS_WEIGHTS is None and hasattr(AWQLinearMethod, "process_weights_after_loading"):
                _ORIG_AWQ_PROCESS_WEIGHTS = AWQLinearMethod.process_weights_after_loading

            def _ppu_awq_process_weights(self, layer: torch.nn.Module) -> None:
                _clear_layer_cache(layer)
                if _ORIG_AWQ_PROCESS_WEIGHTS is not None:
                    _ORIG_AWQ_PROCESS_WEIGHTS(self, layer)
                if getattr(layer, "scales", None) is not None and layer.scales.dtype in (torch.float16, torch.bfloat16):
                    _get_or_repack_awq(layer, getattr(self, "quant_config", None), layer.scales.dtype)

            def _ppu_awq_apply(
                self,
                layer: torch.nn.Module,
                x: torch.Tensor,
                bias: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
                    packed = _get_or_repack_awq(layer, getattr(self, "quant_config", None), x.dtype)
                    if packed is not None:
                        return w4a16_linear(
                            x,
                            packed.qweight,
                            packed.scales,
                            packed.zeros,
                            bias=bias,
                            group_size=packed.group_size,
                        )
                return _ORIG_AWQ_APPLY(self, layer, x, bias)

            if _ORIG_AWQ_PROCESS_WEIGHTS is not None:
                AWQLinearMethod.process_weights_after_loading = _ppu_awq_process_weights  # type: ignore[method-assign]
            AWQLinearMethod.apply = _ppu_awq_apply  # type: ignore[method-assign]
            result["awq_patched"] = True
        except Exception:
            result["awq_patched"] = False

    if enable_gptq:
        try:
            from vllm.model_executor.layers.quantization.gptq import GPTQLinearMethod

            if _ORIG_GPTQ_APPLY is None:
                _ORIG_GPTQ_APPLY = GPTQLinearMethod.apply
            if _ORIG_GPTQ_PROCESS_WEIGHTS is None:
                _ORIG_GPTQ_PROCESS_WEIGHTS = GPTQLinearMethod.process_weights_after_loading

            def _ppu_gptq_process_weights(self, layer: torch.nn.Module) -> None:
                _ensure_gptq_load_hook(layer)
                _clear_layer_cache(layer)
                # Capture raw GPTQ nibbles BEFORE vLLM calls ops.gptq_shuffle in-place!
                packed = _repack_gptq_before_shuffle(layer, getattr(self, "quant_config", None))
                # Always run original processing so ExLlama fallback remains valid if unpatched
                _ORIG_GPTQ_PROCESS_WEIGHTS(self, layer)
                # Record post-processing (data_ptr, _version) so subsequent load_state_dict()
                # or in-place weight mutations invalidate this cache immediately!
                if packed is not None:
                    setattr(layer, "_ppu_w4a16_cache_key", _weight_cache_key(layer, packed.scales.dtype))

            def _ppu_gptq_apply(
                self,
                layer: torch.nn.Module,
                x: torch.Tensor,
                bias: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                _ensure_gptq_load_hook(layer)
                if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
                    packed: Optional[PackedW4A16Weight] = getattr(layer, "_ppu_w4a16_packed", None)
                    cached_key = getattr(layer, "_ppu_w4a16_cache_key", None)
                    cur_key = _weight_cache_key(layer, x.dtype)

                    if packed is not None and cached_key is not None:
                        if cached_key[1:3] != cur_key[1:3]:
                            # qweight itself changed -> full invalidation
                            _clear_layer_cache(layer)
                            packed = None
                        elif cached_key[3:] != cur_key[3:]:
                            # Only scales/qzeros changed while qweight stayed intact -> refresh metadata!
                            refreshed = _refresh_gptq_scales_zeros(
                                layer, getattr(self, "quant_config", None), packed, x.dtype
                            )
                            if refreshed is not None:
                                packed = refreshed
                                setattr(layer, "_ppu_w4a16_packed", packed)
                                setattr(layer, "_ppu_w4a16_cache_key", cur_key)
                                _PACKED_LAYERS.add(layer)
                            else:
                                _clear_layer_cache(layer)
                                packed = None
                        elif packed.scales.dtype != x.dtype:
                            packed = PackedW4A16Weight(
                                qweight=packed.qweight,
                                scales=packed.scales.to(x.dtype).contiguous(),
                                zeros=packed.zeros,
                                group_size=packed.group_size,
                                in_features=packed.in_features,
                                out_features=packed.out_features,
                            )
                            setattr(layer, "_ppu_w4a16_packed", packed)
                            setattr(layer, "_ppu_w4a16_cache_key", cur_key)
                            _PACKED_LAYERS.add(layer)

                    if packed is None:
                        # Safe only if layer was NOT already shuffled by ExLlama
                        packed = _repack_gptq_before_shuffle(
                            layer, getattr(self, "quant_config", None), dtype=x.dtype
                        )

                    if packed is not None:
                        return w4a16_linear(
                            x,
                            packed.qweight,
                            packed.scales,
                            packed.zeros,
                            bias=bias,
                            group_size=packed.group_size,
                        )
                return _ORIG_GPTQ_APPLY(self, layer, x, bias)

            GPTQLinearMethod.process_weights_after_loading = _ppu_gptq_process_weights  # type: ignore[method-assign]
            GPTQLinearMethod.apply = _ppu_gptq_apply  # type: ignore[method-assign]
            result["gptq_patched"] = True
        except Exception:
            result["gptq_patched"] = False

    _PATCHED = result["awq_patched"] or result["gptq_patched"]
    return result


def remove_vllm_w4a16_patch() -> None:
    """Restore original vLLM AWQ/GPTQ methods and release cached packed weights."""
    global _PATCHED, _ORIG_AWQ_APPLY, _ORIG_AWQ_PROCESS_WEIGHTS
    global _ORIG_GPTQ_APPLY, _ORIG_GPTQ_PROCESS_WEIGHTS
    if _ORIG_AWQ_APPLY is not None or _ORIG_AWQ_PROCESS_WEIGHTS is not None:
        try:
            from vllm.model_executor.layers.quantization.awq import AWQLinearMethod

            if _ORIG_AWQ_APPLY is not None:
                AWQLinearMethod.apply = _ORIG_AWQ_APPLY  # type: ignore[method-assign]
            if _ORIG_AWQ_PROCESS_WEIGHTS is not None:
                AWQLinearMethod.process_weights_after_loading = _ORIG_AWQ_PROCESS_WEIGHTS  # type: ignore[method-assign]
        except Exception:
            pass
        _ORIG_AWQ_APPLY = None
        _ORIG_AWQ_PROCESS_WEIGHTS = None
    if _ORIG_GPTQ_APPLY is not None or _ORIG_GPTQ_PROCESS_WEIGHTS is not None:
        try:
            from vllm.model_executor.layers.quantization.gptq import GPTQLinearMethod

            if _ORIG_GPTQ_APPLY is not None:
                GPTQLinearMethod.apply = _ORIG_GPTQ_APPLY  # type: ignore[method-assign]
            if _ORIG_GPTQ_PROCESS_WEIGHTS is not None:
                GPTQLinearMethod.process_weights_after_loading = _ORIG_GPTQ_PROCESS_WEIGHTS  # type: ignore[method-assign]
        except Exception:
            pass
        _ORIG_GPTQ_APPLY = None
        _ORIG_GPTQ_PROCESS_WEIGHTS = None

    for layer in list(_PACKED_LAYERS):
        _clear_layer_cache(layer)
        for hook_attr in ("_ppu_w4a16_load_hook", "_ppu_w4a16_sd_hook"):
            hook = getattr(layer, hook_attr, None)
            if hook is not None:
                try:
                    hook.remove()
                except Exception:
                    pass
                try:
                    delattr(layer, hook_attr)
                except Exception:
                    pass
    _PACKED_LAYERS.clear()
    _PATCHED = False
