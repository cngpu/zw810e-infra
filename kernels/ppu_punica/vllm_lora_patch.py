"""
Reversible runtime patch hooking vLLM's ``PunicaWrapperGPU`` to dispatch multi-LoRA
``add_shrink``, ``add_expand``, ``add_lora_linear``, and ``add_lora_logits`` onto
native PPU-ZW810E (sm_80 / ppu_10) ``ppu_punica`` fused CUDA kernels.

Features:
  - Exact ``inspect.signature`` (name, order, and parameter kind) validation prior to patching.
  - Fused 1/2/3-slice decode BGMV and prefill Tensor Core SGMV launches (eliminates
    vLLM 0.7.2's Python per-slice decode loop and Triton JIT overhead on 810E).
  - Clean automatic fallback to the original vLLM implementation on unsupported
    dtypes, >3 slices, CPU tensors, or non-standard layouts.
  - Atomic install with full rollback, epoch-guarded nested ``vllm_punica_patched()``
    refcounting, and identity-checked ``remove_vllm_punica_patch()``.

Numerical Precision Contract:
  ``vllm_lora_patch`` preserves exact vLLM 0.7.2 API, buffer accumulation, ``offset_start``,
  bias, ``add_inputs``, prefill weight-width, FP32-input cast (``CAST_TYPE``), and epilogue
  cast-before-add semantics while executing inner products with **higher-precision IEEE FP32
  FMA accumulation** (``float(x) * float(w)`` -> FP32 sum, matching PyTorch FP32 reference,
  cuBLAS, NVIDIA Punica CUDA, and vLLM >= 0.8) rather than emulating vLLM 0.7.2 Triton's
  lossy FP16/BF16 elementwise ``a * b`` product truncation (``bgmv_expand_slice.py#L83-L95``).
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import threading
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Tuple, Union

import torch

from .ops import (
    PPU_PUNICA_MAX_SLICES,
    bgmv_expand,
    bgmv_expand_slice,
    bgmv_shrink,
    load_library,
    sgmv_expand_slice,
    sgmv_shrink,
)

_PATCH_LOCK = threading.Lock()
_HOOKED_METHODS: Dict[str, Tuple[Any, Callable[..., Any], Callable[..., Any]]] = {}
_PATCH_REFCOUNT: int = 0
_MANUAL_PATCH_ACTIVE: bool = False
_PATCH_EPOCH: int = 0

_POS_OR_KW = inspect.Parameter.POSITIONAL_OR_KEYWORD
_KW_ONLY = inspect.Parameter.KEYWORD_ONLY
_VAR_KW = inspect.Parameter.VAR_KEYWORD

_EXPECTED_SIGNATURES: Dict[str, Tuple[Tuple[str, inspect._ParameterKind], ...]] = {
    "add_shrink": (
        ("self", _POS_OR_KW),
        ("y", _POS_OR_KW),
        ("x", _POS_OR_KW),
        ("lora_a_stacked", _POS_OR_KW),
        ("scale", _POS_OR_KW),
        ("kwargs", _VAR_KW),
    ),
    "add_expand": (
        ("self", _POS_OR_KW),
        ("y", _POS_OR_KW),
        ("x", _POS_OR_KW),
        ("lora_b_stacked", _POS_OR_KW),
        ("lora_bias_stacked", _POS_OR_KW),
        ("output_slices", _POS_OR_KW),
        ("offset_start", _POS_OR_KW),
        ("add_inputs", _POS_OR_KW),
        ("kwargs", _VAR_KW),
    ),
    "add_lora_linear": (
        ("self", _POS_OR_KW),
        ("y", _POS_OR_KW),
        ("x", _POS_OR_KW),
        ("lora_a_stacked", _POS_OR_KW),
        ("lora_b_stacked", _POS_OR_KW),
        ("lora_bias_stacked", _POS_OR_KW),
        ("scale", _POS_OR_KW),
        ("output_slices", _POS_OR_KW),
        ("buffer", _KW_ONLY),
        ("kwargs", _VAR_KW),
    ),
    "add_lora_logits": (
        ("self", _POS_OR_KW),
        ("y", _POS_OR_KW),
        ("x", _POS_OR_KW),
        ("lora_a_stacked", _POS_OR_KW),
        ("lora_b_stacked", _POS_OR_KW),
        ("scale", _POS_OR_KW),
        ("buffer", _KW_ONLY),
        ("kwargs", _VAR_KW),
    ),
}

_HALF_DTYPES = (torch.float16, torch.bfloat16)
_INTER_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _normalize_3d_shape(w: torch.Tensor) -> Optional[Tuple[int, int, int]]:
    if w.ndim == 4:
        if w.shape[1] != 1:
            return None
        return (int(w.shape[0]), int(w.shape[2]), int(w.shape[3]))
    if w.ndim == 3:
        return (int(w.shape[0]), int(w.shape[1]), int(w.shape[2]))
    return None


def _can_use_ppu_shrink(
    y: Union[Tuple[torch.Tensor, ...], torch.Tensor],
    x_2d: torch.Tensor,
    lora_a_stacked: Sequence[torch.Tensor],
) -> bool:
    if not isinstance(x_2d, torch.Tensor) or not x_2d.is_cuda:
        return False
    if x_2d.dtype not in _HALF_DTYPES:
        return False
    num_slices = len(lora_a_stacked)
    if num_slices < 1 or num_slices > PPU_PUNICA_MAX_SLICES:
        return False

    first_shape = _normalize_3d_shape(lora_a_stacked[0])
    if first_shape is None:
        return False
    num_loras, rank, hidden_in = first_shape
    if hidden_in != x_2d.shape[1] or num_loras <= 0 or rank <= 0:
        return False

    device = x_2d.device
    for w in lora_a_stacked:
        if not isinstance(w, torch.Tensor) or not w.is_cuda or w.device != device:
            return False
        if w.dtype != x_2d.dtype:
            return False
        if _normalize_3d_shape(w) != first_shape:
            return False

    M = x_2d.shape[0]
    if isinstance(y, torch.Tensor):
        if not y.is_cuda or y.device != device or y.dtype not in _INTER_DTYPES:
            return False
        if y.is_neg() or y.ndim != 3 or tuple(y.shape) != (num_slices, M, rank):
            return False
        if y.stride(2) != 1 or y.stride(1) < 0 or y.stride(0) < 0:
            return False
        if (
            (y.shape[0] > 1 and y.stride(0) == 0)
            or (y.shape[1] > 1 and y.stride(1) == 0)
            or (y.shape[2] > 1 and y.stride(2) == 0)
        ):
            return False
        if y.shape[1] > 1 and y.stride(1) < rank:
            return False
    else:
        if len(y) != num_slices:
            return False
        y_dtype = y[0].dtype
        if y_dtype not in _INTER_DTYPES:
            return False
        for yi in y:
            if not isinstance(yi, torch.Tensor) or not yi.is_cuda or yi.device != device:
                return False
            if yi.dtype != y_dtype or yi.is_neg() or tuple(yi.shape) != (M, rank):
                return False
            if yi.stride(1) != 1 or yi.stride(0) < 0:
                return False
            if (yi.shape[0] > 1 and yi.stride(0) == 0) or (yi.shape[1] > 1 and yi.stride(1) == 0):
                return False
            if yi.shape[0] > 1 and yi.stride(0) < rank:
                return False
    return True


def _can_use_ppu_expand(
    y_2d: torch.Tensor,
    x: Union[Tuple[torch.Tensor, ...], torch.Tensor],
    lora_b_stacked: Sequence[torch.Tensor],
    effective_slices: Sequence[int],
    offset_start: int,
    *,
    require_exact_weight_width: bool = False,
) -> bool:
    if not isinstance(y_2d, torch.Tensor) or not y_2d.is_cuda:
        return False
    if y_2d.dtype not in _HALF_DTYPES or y_2d.is_neg():
        return False
    if y_2d.stride(1) != 1 or y_2d.stride(0) < 0:
        return False
    if (y_2d.shape[0] > 1 and y_2d.stride(0) == 0) or (y_2d.shape[1] > 1 and y_2d.stride(1) == 0):
        return False
    if y_2d.shape[0] > 1 and y_2d.stride(0) < y_2d.shape[1]:
        return False

    num_slices = len(lora_b_stacked)
    if num_slices < 1 or num_slices > PPU_PUNICA_MAX_SLICES:
        return False
    if len(effective_slices) != num_slices or offset_start < 0:
        return False

    M, H_out = y_2d.shape
    device = y_2d.device
    if offset_start + sum(int(s) for s in effective_slices) > H_out:
        return False

    if isinstance(x, torch.Tensor):
        if x.ndim != 3 or x.shape[0] != num_slices:
            return False
        x_list = [x[i] for i in range(num_slices)]
    else:
        if len(x) != num_slices:
            return False
        x_list = list(x)

    x_dtype = x_list[0].dtype
    if x_dtype not in _INTER_DTYPES:
        return False
    first_w = _normalize_3d_shape(lora_b_stacked[0])
    if first_w is None:
        return False
    num_loras, _, rank = first_w
    if num_loras <= 0 or rank <= 0:
        return False

    for xi, wi, sl_sz in zip(x_list, lora_b_stacked, effective_slices):
        if not isinstance(xi, torch.Tensor) or not xi.is_cuda or xi.device != device:
            return False
        if xi.dtype != x_dtype or tuple(xi.shape) != (M, rank):
            return False
        if not isinstance(wi, torch.Tensor) or not wi.is_cuda or wi.device != device:
            return False
        if wi.dtype != y_2d.dtype:
            return False
        w_shape = _normalize_3d_shape(wi)
        if w_shape is None or w_shape[0] != num_loras or w_shape[2] != rank:
            return False
        if require_exact_weight_width:
            if int(sl_sz) != w_shape[1] or int(sl_sz) <= 0:
                return False
        elif int(sl_sz) <= 0 or int(sl_sz) > w_shape[1]:
            return False
    return True


def _validate_target_signatures(target_cls: Any) -> Dict[str, Callable[..., Any]]:
    originals: Dict[str, Callable[..., Any]] = {}
    for name, expected_params in _EXPECTED_SIGNATURES.items():
        orig = getattr(target_cls, name, None)
        if orig is None or not callable(orig):
            raise RuntimeError(f"{target_cls.__name__} missing expected method '{name}'")
        sig = inspect.signature(orig)
        actual = tuple((p.name, p.kind) for p in sig.parameters.values())
        if actual != expected_params:
            raise RuntimeError(
                f"{target_cls.__name__}.{name} signature mismatch: expected "
                f"{[(n, k.name) for n, k in expected_params]}, got "
                f"{[(n, k.name) for n, k in actual]} (actual signature: {sig})"
            )
        originals[name] = orig
    return originals


def _cast_expand_inputs_for_vllm072(
    x: Union[Tuple[torch.Tensor, ...], torch.Tensor],
    target_dtype: torch.dtype,
) -> Union[Tuple[torch.Tensor, ...], torch.Tensor]:
    """
    Match upstream vLLM 0.7.2 ``triton_ops/{bgmv_expand,bgmv_expand_slice,sgmv_expand}.py``
    input cast (``CAST_TYPE=True``): when intermediate ``x`` is FP32 and ``lora_b`` / ``y`` is
    FP16/BF16, cast ``x`` to ``target_dtype`` before matmul. Note that inner products still
    accumulate via IEEE FP32 FMA (strictly higher precision than vLLM 0.7.2 Triton's lossy
    half-precision elementwise ``a * b`` product truncation).
    """
    if isinstance(x, torch.Tensor):
        return x.to(target_dtype) if x.dtype == torch.float32 else x
    return tuple(xi.to(target_dtype) if xi.dtype == torch.float32 else xi for xi in x)


def _prefill_weight_slices(lora_b_stacked: Sequence[torch.Tensor]) -> Optional[Tuple[int, ...]]:
    """
    Upstream vLLM 0.7.2 ``sgmv_expand`` (``_get_lora_b_ptr``) derives slice widths and offsets
    strictly from ``lora_b_weight.shape[-2]`` rather than ``output_slices``.
    """
    widths = []
    for w in lora_b_stacked:
        shp = _normalize_3d_shape(w) if isinstance(w, torch.Tensor) else None
        if shp is None:
            return None
        widths.append(shp[1])
    return tuple(widths)


def _build_wrappers(
    originals: Dict[str, Callable[..., Any]],
) -> Dict[str, Callable[..., Any]]:
    orig_add_shrink = originals["add_shrink"]
    orig_add_expand = originals["add_expand"]
    orig_add_lora_linear = originals["add_lora_linear"]
    orig_add_lora_logits = originals["add_lora_logits"]

    @functools.wraps(orig_add_shrink)
    def ppu_add_shrink(
        self,
        y: Union[Tuple[torch.Tensor, ...], torch.Tensor],
        x: torch.Tensor,
        lora_a_stacked: Tuple[torch.Tensor, ...],
        scale: float,
        **kwargs,
    ) -> None:
        x_2d = x.view(-1, x.shape[-1])
        if not _can_use_ppu_shrink(y, x_2d, lora_a_stacked):
            return orig_add_shrink(self, y, x, lora_a_stacked, scale, **kwargs)

        # Preserve exact vLLM 0.7.2 PunicaWrapperGPU.add_shrink API & accumulation semantics:
        # **kwargs is ignored and shrink always accumulates into y (`add_inputs=True`), using
        # higher-precision IEEE FP32 FMA inner products (matching PyTorch FP32 reference / cuBLAS).
        if self.is_prefill:
            if getattr(self, "no_lora", False):
                return
            seq_start_locs, seq_lengths, lora_indices_per_batch, _, _, _ = self.prefill_metadata
            sgmv_shrink(
                x_2d,
                lora_a_stacked,
                y,
                seq_start_locs,
                lora_indices_per_batch,
                scale,
                add_inputs=True,
                seg_lens=seq_lengths,
                validate_indices=False,
            )
        else:
            bgmv_shrink(
                x_2d,
                lora_a_stacked,
                y,
                self.token_lora_indices,
                scale,
                add_inputs=True,
                validate_indices=False,
            )

    @functools.wraps(orig_add_expand)
    def ppu_add_expand(
        self,
        y: torch.Tensor,
        x: Union[Tuple[torch.Tensor, ...], torch.Tensor],
        lora_b_stacked: Tuple[torch.Tensor, ...],
        lora_bias_stacked: Optional[Tuple[torch.Tensor, ...]],
        output_slices: Tuple[int, ...],
        offset_start: int = 0,
        add_inputs=True,
        **kwargs,
    ) -> None:
        y_2d = y.view(-1, y.shape[-1])
        if self.is_prefill:
            effective_slices = _prefill_weight_slices(lora_b_stacked)
            can_run = effective_slices is not None and _can_use_ppu_expand(
                y_2d, x, lora_b_stacked, effective_slices, offset_start
            )
        else:
            effective_slices = output_slices
            can_run = _can_use_ppu_expand(
                y_2d,
                x,
                lora_b_stacked,
                output_slices,
                offset_start,
                require_exact_weight_width=True,
            )

        if not can_run:
            return orig_add_expand(
                self,
                y,
                x,
                lora_b_stacked,
                lora_bias_stacked,
                output_slices,
                offset_start=offset_start,
                add_inputs=add_inputs,
                **kwargs,
            )

        # Preserve exact vLLM 0.7.2 PunicaWrapperGPU.add_expand API & layout semantics:
        # 1) _apply_bias writes at offset 0..sum(output_slices) if lora_bias_stacked is set.
        # 2) Both prefill & decode cast FP32 intermediate x to w.dtype (CAST_TYPE=True).
        # 3) Prefill uses lora_b weight widths (`_get_lora_b_ptr`), always accumulates
        #    (`add_inputs=True`), and casts acc to w.dtype before adding y (`cast_acc_before_add=True`).
        # 4) Decode forwards `add_inputs` and sets `cast_acc_before_add=(y.dtype == float16)`.
        # Numerical contract: inner products always use IEEE FP32 FMA accumulation (strictly
        # higher precision than vLLM 0.7.2 Triton's lossy half-precision `a * b` truncation).
        if lora_bias_stacked is not None:
            self._apply_bias(self.token_lora_indices, y_2d, output_slices, lora_bias_stacked)

        if self.is_prefill:
            if getattr(self, "no_lora", False):
                return
            assert effective_slices is not None
            seq_start_locs, seq_lengths, lora_indices_per_batch, _, _, _ = self.prefill_metadata
            x_cast = _cast_expand_inputs_for_vllm072(x, y_2d.dtype)
            sgmv_expand_slice(
                x_cast,
                lora_b_stacked,
                y_2d,
                seq_start_locs,
                lora_indices_per_batch,
                slice_offset=offset_start,
                slice_size=effective_slices,
                scale=1.0,
                add_inputs=True,
                cast_acc_before_add=True,
                seg_lens=seq_lengths,
                validate_indices=False,
            )
        else:
            x_cast = _cast_expand_inputs_for_vllm072(x, y_2d.dtype)
            bgmv_expand_slice(
                x_cast,
                lora_b_stacked,
                y_2d,
                self.token_lora_indices,
                slice_offset=offset_start,
                slice_size=output_slices,
                scale=1.0,
                add_inputs=bool(add_inputs),
                cast_acc_before_add=(y_2d.dtype == torch.float16),
                validate_indices=False,
            )

    @functools.wraps(orig_add_lora_linear)
    def ppu_add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: Tuple[torch.Tensor, ...],
        lora_b_stacked: Tuple[torch.Tensor, ...],
        lora_bias_stacked: Optional[Tuple[torch.Tensor, ...]],
        scale: float,
        output_slices: Tuple[int, ...],
        *,
        buffer: Optional[Tuple[torch.Tensor, ...]] = None,
        **kwargs,
    ) -> None:
        if (
            "add_inputs" in kwargs
            or len(lora_a_stacked) != len(lora_b_stacked)
            or len(lora_a_stacked) != len(output_slices)
        ):
            return orig_add_lora_linear(
                self,
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                lora_bias_stacked,
                scale,
                output_slices,
                buffer=buffer,
                **kwargs,
            )

        offset_start = int(kwargs.get("offset_start", 0))
        x_2d = x.view(-1, x.shape[-1])
        y_2d = y.view(-1, y.shape[-1])
        if buffer is None:
            r = lora_b_stacked[0].size(-1)
            buf: Union[Tuple[torch.Tensor, ...], torch.Tensor] = torch.zeros(
                (len(output_slices), x_2d.size(0), r),
                dtype=torch.float32,
                device=x.device,
            )
        else:
            buf = buffer

        if self.is_prefill:
            effective_slices = _prefill_weight_slices(lora_b_stacked)
            can_exp = effective_slices is not None and _can_use_ppu_expand(
                y_2d, buf, lora_b_stacked, effective_slices, offset_start
            )
        else:
            effective_slices = output_slices
            can_exp = _can_use_ppu_expand(
                y_2d,
                buf,
                lora_b_stacked,
                output_slices,
                offset_start,
                require_exact_weight_width=True,
            )

        if not (_can_use_ppu_shrink(buf, x_2d, lora_a_stacked) and can_exp):
            return orig_add_lora_linear(
                self,
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                lora_bias_stacked,
                scale,
                output_slices,
                buffer=buffer,
                **kwargs,
            )

        if lora_bias_stacked is not None:
            self._apply_bias(self.token_lora_indices, y_2d, output_slices, lora_bias_stacked)

        # Match upstream PunicaWrapperGPU.add_lora_linear verbatim:
        # shrink always accumulates into `buf`, and expand casts FP32 `buf` to w.dtype
        # with exact upstream slice widths & epilogue rounding rules.
        if self.is_prefill:
            if getattr(self, "no_lora", False):
                return
            assert effective_slices is not None
            seq_start_locs, seq_lengths, lora_indices_per_batch, _, _, _ = self.prefill_metadata
            sgmv_shrink(
                x_2d,
                lora_a_stacked,
                buf,
                seq_start_locs,
                lora_indices_per_batch,
                scale,
                add_inputs=True,
                seg_lens=seq_lengths,
                validate_indices=False,
            )
            buf_cast = _cast_expand_inputs_for_vllm072(buf, y_2d.dtype)
            sgmv_expand_slice(
                buf_cast,
                lora_b_stacked,
                y_2d,
                seq_start_locs,
                lora_indices_per_batch,
                slice_offset=offset_start,
                slice_size=effective_slices,
                scale=1.0,
                add_inputs=True,
                cast_acc_before_add=True,
                seg_lens=seq_lengths,
                validate_indices=False,
            )
        else:
            tok_idx = self.token_lora_indices
            bgmv_shrink(
                x_2d,
                lora_a_stacked,
                buf,
                tok_idx,
                scale,
                add_inputs=True,
                validate_indices=False,
            )
            buf_cast = _cast_expand_inputs_for_vllm072(buf, y_2d.dtype)
            bgmv_expand_slice(
                buf_cast,
                lora_b_stacked,
                y_2d,
                tok_idx,
                slice_offset=offset_start,
                slice_size=output_slices,
                scale=1.0,
                add_inputs=True,
                cast_acc_before_add=(y_2d.dtype == torch.float16),
                validate_indices=False,
            )

    @functools.wraps(orig_add_lora_logits)
    def ppu_add_lora_logits(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale: float,
        *,
        buffer: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        y_2d = y.view(-1, y.shape[-1])
        x_2d = x.view(-1, x.shape[-1])
        a_shape = _normalize_3d_shape(lora_a_stacked) if isinstance(lora_a_stacked, torch.Tensor) else None
        b_shape = _normalize_3d_shape(lora_b_stacked) if isinstance(lora_b_stacked, torch.Tensor) else None

        can_run = (
            x_2d.is_cuda
            and y_2d.is_cuda
            and x_2d.device == y_2d.device
            and x_2d.dtype in _HALF_DTYPES
            and y_2d.dtype in _HALF_DTYPES
            and not y_2d.is_neg()
            and y_2d.stride(1) == 1
            and y_2d.stride(0) >= 0
            and a_shape is not None
            and b_shape is not None
            and lora_a_stacked.device == x_2d.device
            and lora_b_stacked.device == y_2d.device
            and lora_a_stacked.dtype == x_2d.dtype
            and lora_b_stacked.dtype == y_2d.dtype
            and a_shape[0] == b_shape[0]
            and a_shape[1] == b_shape[2]
            and a_shape[2] == x_2d.shape[1]
            and b_shape[1] <= y_2d.shape[1]
        )
        if not can_run:
            return orig_add_lora_logits(
                self,
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                scale,
                buffer=buffer,
                **kwargs,
            )

        assert b_shape is not None
        r = b_shape[2]
        if buffer is None:
            buf = torch.zeros((x_2d.size(0), r), dtype=torch.float32, device=x_2d.device)
        else:
            if (
                not buffer.is_cuda
                or buffer.device != x_2d.device
                or buffer.dtype not in _INTER_DTYPES
                or buffer.is_neg()
                or tuple(buffer.shape) != (x_2d.size(0), r)
                or buffer.stride(1) != 1
            ):
                return orig_add_lora_logits(
                    self,
                    y,
                    x,
                    lora_a_stacked,
                    lora_b_stacked,
                    scale,
                    buffer=buffer,
                    **kwargs,
                )
            buf = buffer

        bgmv_shrink(
            x_2d,
            lora_a_stacked,
            buf,
            self.sampler_indices,
            scale,
            add_inputs=True,
            validate_indices=False,
        )
        buf_cast = _cast_expand_inputs_for_vllm072(buf, y_2d.dtype)
        bgmv_expand(
            buf_cast,
            lora_b_stacked,
            y_2d,
            self.sampler_indices,
            scale=1.0,
            add_inputs=True,
            cast_acc_before_add=(y_2d.dtype == torch.float16),
            validate_indices=False,
        )

    return {
        "add_shrink": ppu_add_shrink,
        "add_expand": ppu_add_expand,
        "add_lora_linear": ppu_add_lora_linear,
        "add_lora_logits": ppu_add_lora_logits,
    }


def _resolve_default_target_cls() -> Any:
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

    return PunicaWrapperGPU


def is_vllm_punica_patched(target_cls: Optional[Any] = None) -> bool:
    """Return True if all expected ``ppu_punica`` hooks are currently active on ``target_cls``."""
    with _PATCH_LOCK:
        if not _HOOKED_METHODS:
            return False
        for name, (cls, _, wrapper) in _HOOKED_METHODS.items():
            if target_cls is not None and cls is not target_cls:
                return False
            if getattr(cls, name, None) is not wrapper:
                return False
        return len(_HOOKED_METHODS) == len(_EXPECTED_SIGNATURES)


def _install_locked(cls: Any, *, preload_library: bool) -> Dict[str, str]:
    """Install hooks atomically under ``_PATCH_LOCK`` with full rollback on error."""
    global _PATCH_EPOCH
    if _HOOKED_METHODS:
        all_same = all(
            rec_cls is cls and getattr(rec_cls, name, None) is wrapper
            for name, (rec_cls, _, wrapper) in _HOOKED_METHODS.items()
        )
        if all_same and len(_HOOKED_METHODS) == len(_EXPECTED_SIGNATURES):
            return {name: "already_patched" for name in _EXPECTED_SIGNATURES}
        raise RuntimeError(
            "ppu_punica patch is already active on another class or partially modified; "
            "call remove_vllm_punica_patch() first."
        )

    originals = _validate_target_signatures(cls)
    if preload_library:
        load_library()
    wrappers = _build_wrappers(originals)

    attempted: list[str] = []
    try:
        for name, wrapper in wrappers.items():
            # Record before setattr so even a descriptor setter that mutates state before
            # raising is cleanly rolled back!
            attempted.append(name)
            setattr(cls, name, wrapper)
    except Exception:
        for name in reversed(attempted):
            try:
                setattr(cls, name, originals[name])
            except Exception:
                pass
        raise

    _PATCH_EPOCH += 1
    for name in attempted:
        _HOOKED_METHODS[name] = (cls, originals[name], wrappers[name])
    return {name: "patched" for name in attempted}


def _remove_locked(*, strict: bool = False) -> Dict[str, str]:
    """Identity-checked removal under ``_PATCH_LOCK``; always clears tracking and bumps epoch."""
    global _PATCH_REFCOUNT, _MANUAL_PATCH_ACTIVE, _PATCH_EPOCH
    if not _HOOKED_METHODS:
        _PATCH_REFCOUNT = 0
        _MANUAL_PATCH_ACTIVE = False
        return {}

    status: Dict[str, str] = {}
    mismatched = []
    for name, (cls, orig, wrapper) in list(_HOOKED_METHODS.items()):
        current = getattr(cls, name, None)
        if current is wrapper:
            setattr(cls, name, orig)
            status[name] = "restored"
        else:
            mismatched.append(name)
            status[name] = "skipped_identity_mismatch"
        # Always drop our tracking record (even when preserving a third-party override)
        # so re-applying cleanly captures the current attribute as the new inner function.
        del _HOOKED_METHODS[name]

    _PATCH_REFCOUNT = 0
    _MANUAL_PATCH_ACTIVE = False
    _PATCH_EPOCH += 1
    if mismatched and strict:
        raise RuntimeError(f"Cannot restore externally modified hooks: {mismatched}")
    return status


def apply_vllm_punica_patch(
    target_cls: Optional[Any] = None,
    *,
    preload_library: bool = True,
) -> Dict[str, str]:
    """
    Install native ``ppu_punica`` hooks atomically on
    ``vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU`` (or an explicit ``target_cls``).
    Idempotent when already installed on the same class.
    """
    global _MANUAL_PATCH_ACTIVE
    cls = target_cls if target_cls is not None else _resolve_default_target_cls()
    with _PATCH_LOCK:
        status = _install_locked(cls, preload_library=preload_library)
        _MANUAL_PATCH_ACTIVE = True
        return status


def remove_vllm_punica_patch(*, strict: bool = False) -> Dict[str, str]:
    """
    Identity-checked removal of ``ppu_punica`` hooks.

    Only restores a method if the current attribute on the patched class is identical
    (``is``) to the wrapper we installed, preventing accidental clobbering of hooks
    layered on top. Clears tracking records even when third-party overrides are
    preserved so subsequent ``apply_vllm_punica_patch()`` calls succeed cleanly.
    """
    with _PATCH_LOCK:
        return _remove_locked(strict=strict)


@contextlib.contextmanager
def vllm_punica_patched(
    target_cls: Optional[Any] = None,
    *,
    preload_library: bool = True,
) -> Iterator[Dict[str, str]]:
    """
    Epoch-guarded refcounted context manager supporting nested scopes.

    Captures the active install epoch on entry so if an explicit ``remove_vllm_punica_patch()``
    and a subsequent newer install occur before this scope exits, exiting the stale scope
    never removes the newer installation.
    """
    global _PATCH_REFCOUNT
    cls = target_cls if target_cls is not None else _resolve_default_target_cls()
    with _PATCH_LOCK:
        status = _install_locked(cls, preload_library=preload_library)
        _PATCH_REFCOUNT += 1
        my_epoch = _PATCH_EPOCH
    try:
        yield status
    finally:
        with _PATCH_LOCK:
            if _PATCH_EPOCH == my_epoch:
                if _PATCH_REFCOUNT > 0:
                    _PATCH_REFCOUNT -= 1
                if _PATCH_REFCOUNT == 0 and not _MANUAL_PATCH_ACTIVE:
                    _remove_locked(strict=False)
