"""
Drop-in LMCache GPUConnectorInterface implementation for Alibaba T-Head PPU-ZW810E.

Aligned with pinned upstream contract:
  - LMCache `v0.4.7` (commit `307439a1d7a4eb49fcaac1b565ad5c3b3b3f918f`)
    `VLLMPagedMemGPUConnectorV2` (`to_gpu`, `from_gpu`, `batched_to_gpu`, `batched_from_gpu`,
    `from_metadata`, `get_shape`, `vllm_cached_tokens`, `layout_hints`, `use_mla`, CPU sync).

Replaces upstream LMCache's CUDA extension with our native `ppu_kvcacheio` GPU-staged
vectorized uint4 + bulk PCIe Gen5 x8 DMA engine.

Hardened safety invariants:
  - Stride-aware NHD/HND physical layout normalization (including logical NHD views over
    physical HND storage) & unambiguous 2-block FlashAttention vs FlashInfer handling.
  - Non-contiguous destination tensors on D2H (`from_gpu`) copy back cleanly after stream
    synchronization (preserving `-1` hole sentinel values) rather than discarding temp copies.
  - Automatic detection of `expandable_segments:True` (disables raw pointer caching) and
    unpinned CPU buffers (safe pinned bounce staging with event-guarded buffer retention).
  - Default `sync=True` matches `VLLMPagedMemGPUConnectorV2` semantics so callers can safely
    read/release CPU buffers immediately upon return.
"""

from __future__ import annotations

import abc
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from kernels.ppu_kvcacheio import (
    DIR_D2H,
    DIR_H2D,
    LAYOUT_2_NB_BS_NH_HS,
    LAYOUT_2_NB_NH_BS_HS,
    LAYOUT_MLA_NB_BS_HS,
    LAYOUT_NB_2_BS_NH_HS,
    LAYOUT_NB_2_NH_BS_HS,
    LAYOUT_SEPARATE_KV_NB_BS_NH_HS,
    LMC_LAYOUT_2LTD,
    LMC_LAYOUT_L2TD,
    PPUKVCacheEngine,
    StagingPool,
    order_producer_to_transfer_stream,
    resolve_stream,
)

LMCACHE_CONTRACT_VERSION = "v0.4.7"
LMCACHE_CONTRACT_COMMIT = "307439a1d7a4eb49fcaac1b565ad5c3b3b3f918f"

# Optional upstream LMCache base class interoperability
try:
    from lmcache.v1.gpu_connector import GPUConnectorInterface as _UpstreamGPUConnectorInterface  # type: ignore
except Exception:
    class _UpstreamGPUConnectorInterface(abc.ABC):  # type: ignore
        @abc.abstractmethod
        def to_gpu(self, memory_obj: Any, start: int, end: int, **kwargs: Any) -> None:
            raise NotImplementedError

        @abc.abstractmethod
        def from_gpu(self, memory_obj: Any, start: int, end: int, **kwargs: Any) -> None:
            raise NotImplementedError

        @abc.abstractmethod
        def batched_to_gpu(
            self,
            memory_objs: Sequence[Any],
            starts: Sequence[int],
            ends: Sequence[int],
            **kwargs: Any,
        ) -> None:
            raise NotImplementedError

        @abc.abstractmethod
        def batched_from_gpu(
            self,
            memory_objs: Sequence[Any],
            starts: Sequence[int],
            ends: Sequence[int],
            **kwargs: Any,
        ) -> None:
            raise NotImplementedError

        @abc.abstractmethod
        def get_shape(self, num_tokens: int) -> torch.Size:
            raise NotImplementedError


@dataclass
class PPUMemoryMetadata:
    fmt: str = "KV_2LTD"


@dataclass
class PPUMemoryObj:
    """Lightweight MemoryObj-compatible wrapper for standalone LMCache v0.4.7 usage."""

    tensor: torch.Tensor
    fmt: str = "KV_2LTD"
    metadata: PPUMemoryMetadata = field(default_factory=PPUMemoryMetadata)

    def __post_init__(self) -> None:
        self.metadata.fmt = self.fmt

    @property
    def raw_tensor(self) -> torch.Tensor:
        return self.tensor

    def get_size(self) -> int:
        return self.tensor.numel() * self.tensor.element_size()

    def get_shape(self) -> torch.Size:
        return self.tensor.shape

    def get_dtype(self) -> torch.dtype:
        return self.tensor.dtype


@dataclass
class ConnectorStats:
    h2d_calls: int = 0
    d2h_calls: int = 0
    total_tokens_h2d: int = 0
    total_tokens_d2h: int = 0
    total_bytes_h2d: int = 0
    total_bytes_d2h: int = 0
    unpinned_fallback_calls: int = 0
    non_contiguous_bounce_calls: int = 0
    expandable_segments_active: bool = False


def detect_expandable_segments() -> bool:
    """Return True if PyTorch CUDA allocator has expandable_segments:True enabled."""
    for env_key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        val = os.environ.get(env_key, "")
        for token in val.replace(" ", "").split(","):
            if token.lower() == "expandable_segments:true":
                return True
    return False


def _extract_tensor(memory_obj: Any) -> torch.Tensor:
    if isinstance(memory_obj, torch.Tensor):
        return memory_obj
    t = getattr(memory_obj, "tensor", None)
    if isinstance(t, torch.Tensor):
        return t
    raw = getattr(memory_obj, "raw_tensor", None)
    if isinstance(raw, torch.Tensor):
        return raw
    raise TypeError(
        f"Expected MemoryObj with .tensor/.raw_tensor or torch.Tensor, got {type(memory_obj)!r}"
    )


def _parse_layout_hint_string(hint: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Parse string hint like 'flash_attn_hnd', 'flash_infer', 'HND', 'NHD', 'mla' into (backend, order)."""
    if not hint:
        return None, None
    h = hint.strip().lower()
    backend: Optional[str] = None
    order: Optional[str] = None
    if "mla" in h:
        backend = "mla"
    elif "separate" in h:
        backend = "separate_kv"
    elif "flash_infer" in h or "flashinfer" in h or "nb_2" in h or "nb_two" in h:
        backend = "flash_infer"
    elif "flash_attn" in h or "flashattn" in h or "2_nb" in h or "two_nb" in h:
        backend = "flash_attn"
    if "hnd" in h:
        order = "hnd"
    elif "nhd" in h:
        order = "nhd"
    return backend, order


def _normalize_5d_tensor_physical(
    t: torch.Tensor,
    declared_order: Optional[str],
) -> Tuple[torch.Tensor, str]:
    """Normalize a 5D KV tensor to its contiguous physical layout and return `(t_phys, phys_order)`.

    Matches upstream LMCache `v0.4.7` (`utils.py:59-85`): the `HND` / `NHD` hint
    describes the **physical** memory axis order!
      - Contiguous tensor `t`: already in physical layout -> `(t, declared_order or 'nhd')`.
      - Non-contiguous dims-(2,3) transpose view (e.g., logical NHD view over contiguous
        physical HND storage `phys_hnd.transpose(2, 3)`): normalize ONCE via
        `t_phys = t.transpose(2, 3)` without double-flipping `declared_order`!
        If `declared_order == 'hnd'`, physical order is `'hnd'`.
        If `declared_order == 'nhd'`, physical order is `'nhd'`.
        If `declared_order is None`, vLLM logical views are NHD over physical HND -> `'hnd'`.
    """
    if t.is_contiguous():
        return t, (declared_order or "nhd")

    t_swapped = t.transpose(2, 3)
    if t_swapped.is_contiguous():
        return t_swapped, (declared_order if declared_order is not None else "hnd")

    raise ValueError(
        f"Unsupported non-contiguous 5D KV cache tensor stride={tuple(t.stride())} "
        f"for shape={tuple(t.shape)} (neither contiguous nor a dims-(2,3) NHD/HND transpose view)."
    )


def infer_paged_kv_geometry(
    kvcaches: Sequence[Any],
    *,
    use_mla: bool = False,
    kv_layout: Optional[int] = None,
    layout_hints: Optional[Mapping[str, Any]] = None,
    kvcaches_layout: Optional[str] = None,
    block_size: Optional[int] = None,
    head_size: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
) -> Tuple[List[torch.Tensor], int, int, int, int, int]:
    """Normalize vLLM/SGLang `kvcaches` and resolve `(flat_tensors, kv_layout, num_layers, page_buffer_size, block_size, head_size)`.

    Fixes:
      - Never misclassifies 2-block FlashAttention `[2, 2, BS, NH, HS]` as FlashInfer!
      - Normalizes logical NHD views over physical HND storage (transposed strides) into
        contiguous physical views with exact HND layout enum.
      - Validates consistent shapes & strides across ALL layers.
    """
    if len(kvcaches) == 0:
        raise ValueError("kvcaches must be a non-empty sequence of layer KV tensors.")

    hints = dict(layout_hints) if layout_hints else {}
    hint_backend, hint_order = _parse_layout_hint_string(kvcaches_layout)
    if "kv_cache_layout" in hints:
        b2, o2 = _parse_layout_hint_string(str(hints["kv_cache_layout"]))
        hint_backend = hint_backend or b2
        hint_order = hint_order or o2
    if "kv_layout" in hints:
        b2, o2 = _parse_layout_hint_string(str(hints["kv_layout"]))
        hint_backend = hint_backend or b2
        hint_order = hint_order or o2

    first = kvcaches[0]
    if isinstance(first, (tuple, list)) and len(first) == 2 and isinstance(first[0], torch.Tensor):
        num_layers = len(kvcaches)
        ks = [pair[0] for pair in kvcaches]
        vs = [pair[1] for pair in kvcaches]
        flat = ks + vs
        k0 = ks[0]
        if k0.ndim < 3:
            raise ValueError(f"Expected paged K tensor with ndim >= 3, got {tuple(k0.shape)}")
        nb = int(k0.shape[0])
        bs = int(block_size if block_size is not None else k0.shape[1])
        hs = int(head_size if head_size is not None else k0.shape[-1])
        return flat, LAYOUT_SEPARATE_KV_NB_BS_NH_HS, num_layers, nb * bs, bs, hs

    raw_list = list(kvcaches)
    num_layers = len(raw_list)
    t0 = raw_list[0]
    if not isinstance(t0, torch.Tensor):
        raise TypeError(f"Unsupported kvcaches element type: {type(t0)!r}")

    if use_mla or kv_layout == LAYOUT_MLA_NB_BS_HS or hint_backend == "mla" or t0.ndim == 3:
        if t0.ndim != 3:
            raise ValueError(f"MLA layout requires 3D [NB, BS, HS] tensors, got {tuple(t0.shape)}")
        nb = int(t0.shape[0])
        bs = int(block_size if block_size is not None else t0.shape[1])
        hs = int(head_size if head_size is not None else t0.shape[2])
        return raw_list, LAYOUT_MLA_NB_BS_HS, num_layers, nb * bs, bs, hs

    if t0.ndim != 5:
        raise ValueError(
            f"Expected 5D paged KV tensor per layer ([2,NB,BS,NH,HS] or [NB,2,BS,NH,HS] or HND), "
            f"got shape {tuple(t0.shape)}"
        )

    # Determine declared order (if caller passed explicit kv_layout or hints)
    declared_order = hint_order
    if kv_layout in (LAYOUT_2_NB_NH_BS_HS, LAYOUT_NB_2_NH_BS_HS):
        declared_order = "hnd"
    elif kv_layout in (LAYOUT_2_NB_BS_NH_HS, LAYOUT_NB_2_BS_NH_HS):
        declared_order = "nhd"

    # Normalize physical memory layout across ALL layers (detecting logical NHD view over physical HND!)
    flat: List[torch.Tensor] = []
    detected_order: Optional[str] = None
    for idx, t in enumerate(raw_list):
        if t.ndim != 5:
            raise ValueError(f"kvcaches[{idx}] ndim={t.ndim} != 5")
        t_phys, ord_i = _normalize_5d_tensor_physical(t, declared_order)
        if detected_order is None:
            detected_order = ord_i
        elif ord_i != detected_order:
            raise ValueError(f"kvcaches[{idx}] physical order {ord_i} != layer 0 {detected_order}")
        flat.append(t_phys)

    t0 = flat[0]
    hs = int(head_size if head_size is not None else t0.shape[4])

    # If tensor was already contiguous and no explicit order was given, disambiguate NHD vs HND
    # using explicit block_size / num_kv_heads hints when available.
    is_hnd = (detected_order == "hnd")
    if not is_hnd and declared_order is None and raw_list[0].is_contiguous():
        if block_size is not None and int(t0.shape[3]) == block_size and int(t0.shape[2]) != block_size:
            is_hnd = True
        elif num_kv_heads is not None and int(t0.shape[2]) == num_kv_heads and int(t0.shape[3]) != num_kv_heads:
            is_hnd = True

    # Explicit kv_layout takes precedence (upgraded to physical HND/NHD if stride transpose normalized it)
    if kv_layout is not None:
        is_flash_infer = kv_layout in (LAYOUT_NB_2_BS_NH_HS, LAYOUT_NB_2_NH_BS_HS)
    elif hint_backend == "flash_infer":
        is_flash_infer = True
    elif hint_backend == "flash_attn":
        is_flash_infer = False
    else:
        # Unambiguous detection (Fix #2):
        #   - shape[0] == 2 (INCLUDING [2, 2, ...] when num_blocks == 2!) -> FlashAttention [2, NB, ...]
        #   - shape[0] != 2 and shape[1] == 2 -> FlashInfer [NB, 2, ...]
        if int(t0.shape[0]) == 2:
            is_flash_infer = False
        elif int(t0.shape[1]) == 2:
            is_flash_infer = True
        else:
            raise ValueError(
                f"Cannot infer FlashAttention ([2, NB, ...]) vs FlashInfer ([NB, 2, ...]) "
                f"from shape {tuple(t0.shape)}; pass explicit kv_layout or layout_hints."
            )

    if is_flash_infer:
        if int(t0.shape[1]) != 2:
            raise ValueError(f"FlashInfer layout expects dim-1 == 2, got shape {tuple(t0.shape)}")
        nb = int(t0.shape[0])
        resolved_layout = LAYOUT_NB_2_NH_BS_HS if is_hnd else LAYOUT_NB_2_BS_NH_HS
    else:
        if int(t0.shape[0]) != 2:
            raise ValueError(f"FlashAttention layout expects dim-0 == 2, got shape {tuple(t0.shape)}")
        nb = int(t0.shape[1])
        resolved_layout = LAYOUT_2_NB_NH_BS_HS if is_hnd else LAYOUT_2_NB_BS_NH_HS

    bs = int(t0.shape[3]) if is_hnd else int(t0.shape[2])
    if block_size is not None and bs != block_size:
        raise ValueError(
            f"Resolved physical block_size={bs} (layout={resolved_layout}, shape={tuple(t0.shape)}) "
            f"does not match expected block_size={block_size}."
        )
    return flat, resolved_layout, num_layers, nb * bs, bs, hs


class PPUGPUConnector(_UpstreamGPUConnectorInterface):
    """LMCache `v0.4.7` (`VLLMPagedMemGPUConnectorV2`) drop-in connector for PPU-ZW810E.

    Parameters:
      - `hidden_dim_size`: `num_kv_heads * head_size` (or `head_size` for MLA)
      - `num_layers`: number of transformer layers
      - `use_gpu`: optional GPU intermediate buffer flag (V2 contract compat)
      - `use_mla`: True for MLA (single latent tensor per layer, `kv_dim=1`)
      - `kv_layout`: optional explicit `PPUKVLayout` enum
      - `kvcaches_layout`: optional string hint (`'flash_attn_nhd'`, `'flash_attn_hnd'`,
        `'flash_infer_nhd'`, `'flash_infer_hnd'`, `'mla'`, `'separate_kv'`)
      - `layout_hints`: LMCache `v0.4.7` `LayoutHints` dict (e.g. `{'kv_cache_layout': 'HND'}`)
      - `lmc_layout`: `LMC_LAYOUT_2LTD` (default) or `LMC_LAYOUT_L2TD`
      - `dtype`: KV tensor dtype (`torch.bfloat16`, `torch.float16`, `torch.float8_e4m3fn`, etc.)
      - `device`: target PPU device index or `torch.device`
      - `sync`: default `True` (matches V2 contract: CPU `from_gpu` and `batched_to_gpu` sync before return)
    """

    def __init__(
        self,
        hidden_dim_size: int,
        num_layers: int,
        use_gpu: bool = False,
        *,
        use_mla: bool = False,
        kv_layout: Optional[int] = None,
        kvcaches_layout: Optional[str] = None,
        layout_hints: Optional[Mapping[str, Any]] = None,
        lmc_layout: int = LMC_LAYOUT_2LTD,
        dtype: torch.dtype = torch.bfloat16,
        device: Union[int, torch.device] = 0,
        gpu_staging_bytes: int = 64 * 1024 * 1024,
        block_size: Optional[int] = None,
        head_size: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        chunk_size: Optional[int] = None,
        engine: Optional[PPUKVCacheEngine] = None,
        warn_on_unpinned: bool = True,
        sync: bool = True,
    ):
        self.hidden_dim_size = int(hidden_dim_size)
        self.num_layers = int(num_layers)
        self.use_gpu = bool(use_gpu)
        self.use_mla = bool(use_mla)
        self.kv_dim = 1 if self.use_mla else 2
        self.kv_layout = kv_layout
        self.kvcaches_layout = kvcaches_layout
        self.layout_hints: Dict[str, Any] = dict(layout_hints) if layout_hints else {}
        self.lmc_layout = int(lmc_layout)
        self.dtype = dtype
        self.block_size_hint = block_size
        self.head_size_hint = head_size
        self.num_kv_heads_hint = num_kv_heads
        self.chunk_size = chunk_size
        self.warn_on_unpinned = bool(warn_on_unpinned)
        self.default_sync = bool(sync)
        self.kvcaches: Optional[Sequence[Any]] = None

        self.engine = (
            engine
            if engine is not None
            else PPUKVCacheEngine(device=device, gpu_staging_bytes=gpu_staging_bytes)
        )
        self._owns_engine = engine is None
        self.device = self.engine.device
        with torch.cuda.device(self.device):
            self.store_stream = torch.cuda.Stream(device=self.device)
            self.load_stream = torch.cuda.Stream(device=self.device)

        self.expandable_segments_detected = detect_expandable_segments()
        self.stats = ConnectorStats(
            expandable_segments_active=self.expandable_segments_detected
        )
        self._warned_unpinned = False

        # Pointer cache is disabled under expandable_segments:True
        self._cached_ptrs_key: Optional[Tuple[int, ...]] = None
        self._cached_ptrs_device: Optional[torch.Tensor] = None

    @classmethod
    def from_metadata(
        cls,
        metadata: Any,
        use_gpu: bool = False,
        device: Optional[Union[int, torch.device]] = None,
        layout_hints: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> "PPUGPUConnector":
        """LMCache v0.4.7 `VLLMPagedMemGPUConnectorV2.from_metadata` constructor.

        Reads `metadata.kv_shape` (`(num_layers, 2_or_1, chunk_size, num_kv_heads, head_size)`),
        `metadata.kv_dtype`, and `metadata.use_mla`.
        """
        kv_shape = tuple(metadata.kv_shape)
        if len(kv_shape) != 5:
            raise ValueError(f"Expected 5-tuple metadata.kv_shape, got {kv_shape}")
        num_layers = int(kv_shape[0])
        chunk_size = int(kv_shape[2])
        num_kv_heads = int(kv_shape[3])
        head_size = int(kv_shape[4])
        use_mla = bool(getattr(metadata, "use_mla", kv_shape[1] == 1))
        hidden_dim_size = head_size if use_mla else (num_kv_heads * head_size)
        kv_dtype = getattr(metadata, "kv_dtype", torch.bfloat16)
        return cls(
            hidden_dim_size=hidden_dim_size,
            num_layers=num_layers,
            use_gpu=use_gpu,
            use_mla=use_mla,
            layout_hints=layout_hints,
            dtype=kv_dtype,
            device=0 if device is None else device,
            chunk_size=chunk_size,
            head_size=head_size,
            num_kv_heads=num_kv_heads,
            **kwargs,
        )

    def initialize_kvcaches_ptr(self, **kwargs: Any) -> None:
        if "kvcaches" in kwargs and kwargs["kvcaches"] is not None:
            self.kvcaches = kwargs["kvcaches"]

    def release(self) -> None:
        self._cached_ptrs_key = None
        self._cached_ptrs_device = None
        if self._owns_engine:
            self.engine.release()

    def get_shape(self, num_tokens: int) -> torch.Size:
        if self.lmc_layout == LMC_LAYOUT_2LTD:
            return torch.Size([self.kv_dim, self.num_layers, int(num_tokens), self.hidden_dim_size])
        return torch.Size([self.num_layers, self.kv_dim, int(num_tokens), self.hidden_dim_size])

    def _get_or_cache_ptrs_device(
        self,
        flat_tensors: Sequence[torch.Tensor],
        device: torch.device,
        transfer_stream: torch.cuda.Stream,
    ) -> Optional[torch.Tensor]:
        if self.expandable_segments_detected:
            return None
        key = tuple(int(t.data_ptr()) for t in flat_tensors)
        if self._cached_ptrs_key == key and self._cached_ptrs_device is not None:
            return self._cached_ptrs_device
        with torch.cuda.device(device), torch.cuda.stream(transfer_stream):
            ptrs = torch.tensor(key, dtype=torch.int64, device=device)
        ptrs.record_stream(transfer_stream)
        self._cached_ptrs_key = key
        self._cached_ptrs_device = ptrs
        return ptrs

    def _resolve_slice_slots(
        self,
        slot_mapping: Union[torch.Tensor, np.ndarray, Sequence[int]],
        start: int,
        end: int,
    ) -> Union[torch.Tensor, np.ndarray]:
        if start < 0 or end < start:
            raise ValueError(f"Invalid token range [{start}, {end})")
        if isinstance(slot_mapping, torch.Tensor):
            return slot_mapping[start:end]
        arr = np.asarray(slot_mapping, dtype=np.int64)
        return arr[start:end]

    def _prepare_memory_buffer(
        self,
        raw_tensor: torch.Tensor,
        num_tokens: int,
        direction: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
        """Return `(active_contiguous_buf, copyback_dst_or_None, is_temporary_buf)`.

        Fixes #3: When `raw_tensor` is non-contiguous:
          - H2D: copies into a contiguous pinned (or GPU) bounce buffer.
          - D2H: allocates a contiguous bounce buffer pre-seeded from `raw_tensor`
            (preserving `-1` hole sentinel bytes!) and returns `raw_tensor` as `copyback_dst`
            so caller's strided tensor is ALWAYS updated after stream sync!
        """
        expected_shape = self.get_shape(num_tokens)
        expected_elems = int(np.prod(expected_shape))

        if raw_tensor.shape == expected_shape and raw_tensor.is_contiguous():
            return raw_tensor, None, False
        if raw_tensor.is_contiguous() and raw_tensor.numel() >= expected_elems:
            return raw_tensor.view(-1)[:expected_elems].view(expected_shape), None, False
        if raw_tensor.shape == expected_shape:
            # Non-contiguous tensor with matching logical shape -> bounce cleanly!
            self.stats.non_contiguous_bounce_calls += 1
            if raw_tensor.device.type == "cuda":
                bounce = torch.empty(expected_shape, dtype=raw_tensor.dtype, device=raw_tensor.device)
                bounce.copy_(raw_tensor)
            else:
                bounce = torch.empty(expected_shape, dtype=raw_tensor.dtype, pin_memory=True)
                # Pre-seed for BOTH H2D (source data) and D2H (preserves -1 hole sentinels!)
                bounce.copy_(raw_tensor)
            copyback = raw_tensor if direction == DIR_D2H else None
            return bounce, copyback, True

        raise ValueError(
            f"memory_obj tensor shape {tuple(raw_tensor.shape)} (numel={raw_tensor.numel()}) "
            f"cannot be viewed as {tuple(expected_shape)} (numel={expected_elems})"
        )

    def _validate_memory_obj_fmt(self, memory_obj: Any) -> None:
        """Strictly validate `memory_obj.metadata.fmt` against connector mode (exact V2 contract)."""
        if isinstance(memory_obj, torch.Tensor):
            return
        meta = getattr(memory_obj, "metadata", None)
        raw_fmt = getattr(meta, "fmt", None) if meta is not None else getattr(memory_obj, "fmt", None)
        if raw_fmt is None:
            return
        fmt_name = getattr(raw_fmt, "name", str(raw_fmt))
        if self.use_mla:
            if fmt_name != "KV_MLA_FMT":
                raise ValueError(
                    f"MLA connector requires exact format 'KV_MLA_FMT', got {raw_fmt!r}"
                )
        else:
            expected_fmt = "KV_2LTD" if self.lmc_layout == LMC_LAYOUT_2LTD else "KV_L2TD"
            if fmt_name != expected_fmt:
                raise ValueError(
                    f"Non-MLA connector requires exact format '{expected_fmt}', got {raw_fmt!r}"
                )

    def _set_memory_obj_fmt(self, memory_obj: Any) -> None:
        if self.use_mla:
            fmt_str = "KV_MLA_FMT"
        else:
            fmt_str = "KV_2LTD" if self.lmc_layout == LMC_LAYOUT_2LTD else "KV_L2TD"
        meta = getattr(memory_obj, "metadata", None)
        if meta is not None and hasattr(meta, "fmt"):
            # Preserve upstream MemoryFormat enum if installed, else string
            cur_fmt = getattr(meta, "fmt", None)
            if isinstance(cur_fmt, str) or cur_fmt is None:
                meta.fmt = fmt_str
            else:
                try:
                    enum_cls = type(cur_fmt)
                    if hasattr(enum_cls, fmt_str):
                        meta.fmt = getattr(enum_cls, fmt_str)
                except Exception:
                    pass
        if hasattr(memory_obj, "fmt") and isinstance(getattr(memory_obj, "fmt"), str):
            memory_obj.fmt = fmt_str

    def _transfer_single(
        self,
        memory_obj: Any,
        start: int,
        end: int,
        *,
        direction: int,
        kvcaches: Sequence[Any],
        slot_mapping: Union[torch.Tensor, np.ndarray, Sequence[int]],
        skip_prefix_n_tokens: int = 0,
        stream: Optional[torch.cuda.Stream] = None,
        staging_pool: Optional[StagingPool] = None,
        sync: Optional[bool] = None,
        validate_slots: bool = True,
    ) -> None:
        num_tokens = int(end) - int(start)
        if num_tokens <= 0 or skip_prefix_n_tokens >= num_tokens:
            return

        flat_kv, kv_layout, num_layers, page_buffer_size, block_size, head_size = (
            infer_paged_kv_geometry(
                kvcaches,
                use_mla=self.use_mla,
                kv_layout=self.kv_layout,
                layout_hints=self.layout_hints,
                kvcaches_layout=self.kvcaches_layout,
                block_size=self.block_size_hint,
                head_size=self.head_size_hint,
                num_kv_heads=self.num_kv_heads_hint,
            )
        )
        if num_layers != self.num_layers:
            raise ValueError(
                f"kvcaches has {num_layers} layers, but PPUGPUConnector was configured for {self.num_layers}"
            )

        if direction == DIR_H2D:
            self._validate_memory_obj_fmt(memory_obj)

        raw_tensor = _extract_tensor(memory_obj)
        active_buf, copyback_dst, is_temp_buf = self._prepare_memory_buffer(
            raw_tensor, num_tokens, direction
        )
        slot_slice = self._resolve_slice_slots(slot_mapping, start, end)
        device = flat_kv[0].device
        cur_stream = resolve_stream(stream, device)
        order_producer_to_transfer_stream(cur_stream, device)

        ptrs_dev = self._get_or_cache_ptrs_device(flat_kv, device, cur_stream)

        # Unpinned host buffer guard: bounce cleanly through a pinned buffer
        is_host = active_buf.device.type == "cpu"
        used_unpinned_fallback = False
        unpinned_dst: Optional[torch.Tensor] = None

        if is_host and not self.engine.is_pinned(active_buf):
            used_unpinned_fallback = True
            self.stats.unpinned_fallback_calls += 1
            if self.warn_on_unpinned and not self._warned_unpinned:
                self._warned_unpinned = True
                warnings.warn(
                    "PPUGPUConnector received an unpinned (pageable) CPU tensor; "
                    "falling back to pinned bounce staging. Pin host MemoryObjs for full PCIe Gen5 speed.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            pinned_bounce = torch.empty(active_buf.shape, dtype=active_buf.dtype, pin_memory=True)
            # Pre-seed for BOTH H2D (source) and D2H (preserves -1 holes!)
            pinned_bounce.copy_(active_buf)
            if direction == DIR_D2H:
                unpinned_dst = active_buf
            active_buf = pinned_bounce
            is_temp_buf = True

        self.engine.multi_layer_kv_transfer(
            active_buf,
            flat_kv,
            slot_slice,
            page_buffer_size=page_buffer_size,
            block_size=block_size,
            direction=direction,
            kv_layout=kv_layout,
            lmc_layout=self.lmc_layout,
            head_size=head_size,
            skip_prefix_n_tokens=skip_prefix_n_tokens,
            paged_kv_ptrs_device=ptrs_dev,
            staging_pool=staging_pool,
            stream=cur_stream,
            validate_slots=validate_slots,
        )

        # Determine synchronization & copyback policy (Fixes #3, #5, #6)
        do_sync = self.default_sync if sync is None else bool(sync)
        need_host_copyback = (direction == DIR_D2H) and (
            (unpinned_dst is not None) or (copyback_dst is not None and copyback_dst.device.type == "cpu")
        )
        need_gpu_copyback = (direction == DIR_D2H) and (
            copyback_dst is not None and copyback_dst.device.type == "cuda"
        )

        if need_gpu_copyback:
            assert copyback_dst is not None
            with torch.cuda.device(device), torch.cuda.stream(cur_stream):
                copyback_dst.copy_(active_buf, non_blocking=True)
            active_buf.record_stream(cur_stream)
            if do_sync:
                cur_stream.synchronize()
                self.engine.check_async_errors(cur_stream)
        elif need_host_copyback:
            cur_stream.synchronize()
            self.engine.check_async_errors(cur_stream)
            if unpinned_dst is not None:
                unpinned_dst.copy_(active_buf)
            if copyback_dst is not None:
                copyback_dst.copy_(unpinned_dst if unpinned_dst is not None else active_buf)
        elif do_sync and (direction == DIR_H2D or (direction == DIR_D2H and is_host)):
            # Honor explicit sync=True on to_gpu AND default CPU sync on from_gpu (V2 contract!)
            cur_stream.synchronize()
            self.engine.check_async_errors(cur_stream)
        elif is_temp_buf:
            # Async transfer with temporary buffer -> retain alive until transfer stream completes!
            if active_buf.device.type == "cuda":
                active_buf.record_stream(cur_stream)
            else:
                self.engine.retainer.retain(cur_stream, active_buf)

        if direction == DIR_D2H:
            self._set_memory_obj_fmt(memory_obj)

        nbytes = active_buf.numel() * active_buf.element_size()
        if direction == DIR_H2D:
            self.stats.h2d_calls += 1
            self.stats.total_tokens_h2d += num_tokens - skip_prefix_n_tokens
            self.stats.total_bytes_h2d += nbytes
        else:
            self.stats.d2h_calls += 1
            self.stats.total_tokens_d2h += num_tokens - skip_prefix_n_tokens
            self.stats.total_bytes_d2h += nbytes

    def to_gpu(
        self,
        memory_obj: Any,
        start: int,
        end: int,
        **kwargs: Any,
    ) -> None:
        """Load KV chunk from LMCache CPU/GPU `memory_obj` into vLLM paged GPU `kvcaches`."""
        self.initialize_kvcaches_ptr(**kwargs)
        kvcaches = kwargs.get("kvcaches", self.kvcaches)
        if kvcaches is None:
            raise ValueError("'kvcaches' must be provided in kwargs or initialized beforehand.")
        if "slot_mapping" not in kwargs:
            raise ValueError("'slot_mapping' must be provided in kwargs.")
        slot_mapping = kwargs["slot_mapping"]

        vllm_cached = int(kwargs.get("vllm_cached_tokens", 0))
        skip_from_cached = min(int(end) - int(start), max(0, vllm_cached - int(start)))
        skip_prefix_n_tokens = max(int(kwargs.get("skip_prefix_n_tokens", 0)), skip_from_cached)

        stream = kwargs.get("stream", None)
        staging_pool = kwargs.get("staging_pool", None)
        sync = kwargs.get("sync", False)  # V2 to_gpu is async on current/target stream; batched_to_gpu syncs
        validate_slots = bool(kwargs.get("validate_slots", True))
        self._transfer_single(
            memory_obj,
            start,
            end,
            direction=DIR_H2D,
            kvcaches=kvcaches,
            slot_mapping=slot_mapping,
            skip_prefix_n_tokens=skip_prefix_n_tokens,
            stream=stream,
            staging_pool=staging_pool,
            sync=sync,
            validate_slots=validate_slots,
        )

    def from_gpu(
        self,
        memory_obj: Any,
        start: int,
        end: int,
        **kwargs: Any,
    ) -> None:
        """Offload KV chunk from vLLM paged GPU `kvcaches` into LMCache CPU/GPU `memory_obj`.

        Matches LMCache v0.4.7 `VLLMPagedMemGPUConnectorV2.from_gpu`: synchronizes CPU offload
        before return by default (`sync=True`). Pass `sync=False` for pipelined async batches.
        """
        self.initialize_kvcaches_ptr(**kwargs)
        kvcaches = kwargs.get("kvcaches", self.kvcaches)
        if kvcaches is None:
            raise ValueError("'kvcaches' must be provided in kwargs or initialized beforehand.")
        if "slot_mapping" not in kwargs:
            raise ValueError("'slot_mapping' must be provided in kwargs.")
        slot_mapping = kwargs["slot_mapping"]

        skip_prefix_n_tokens = int(kwargs.get("skip_prefix_n_tokens", 0))
        stream = kwargs.get("stream", self.store_stream)
        staging_pool = kwargs.get("staging_pool", None)
        sync = kwargs.get("sync", self.default_sync)
        validate_slots = bool(kwargs.get("validate_slots", True))
        self._transfer_single(
            memory_obj,
            start,
            end,
            direction=DIR_D2H,
            kvcaches=kvcaches,
            slot_mapping=slot_mapping,
            skip_prefix_n_tokens=skip_prefix_n_tokens,
            stream=stream,
            staging_pool=staging_pool,
            sync=sync,
            validate_slots=validate_slots,
        )

    def batched_to_gpu(
        self,
        memory_objs: Sequence[Any],
        starts: Sequence[int],
        ends: Sequence[int],
        **kwargs: Any,
    ) -> None:
        """Batch-load multiple LMCache chunks into vLLM paged GPU `kvcaches`.

        Matches LMCache v0.4.7 `VLLMPagedMemGPUConnectorV2.batched_to_gpu`:
        executes on `load_stream` (or explicit `stream`) and synchronizes before return
        when `sync=True` (default).
        """
        if not (len(memory_objs) == len(starts) == len(ends)):
            raise ValueError("memory_objs, starts, and ends must have equal length.")
        if len(memory_objs) == 0:
            return
        self.initialize_kvcaches_ptr(**kwargs)
        kvcaches = kwargs.get("kvcaches", self.kvcaches)
        if kvcaches is None:
            raise ValueError("'kvcaches' must be provided in kwargs or initialized beforehand.")
        if "slot_mapping" not in kwargs:
            raise ValueError("'slot_mapping' must be provided in kwargs.")
        slot_mapping = kwargs["slot_mapping"]

        target_stream = kwargs.get("stream", self.load_stream)
        staging_pool = kwargs.get("staging_pool", None)
        skip_list = kwargs.get("skip_prefix_n_tokens_list", None)
        vllm_cached = int(kwargs.get("vllm_cached_tokens", 0))
        sync = kwargs.get("sync", self.default_sync)
        validate_slots = bool(kwargs.get("validate_slots", True))

        device = (
            kvcaches[0][0].device
            if isinstance(kvcaches[0], (tuple, list))
            else kvcaches[0].device
        )
        cur_stream = resolve_stream(target_stream, device)
        order_producer_to_transfer_stream(cur_stream, device)

        for idx, (mobj, s, e) in enumerate(zip(memory_objs, starts, ends)):
            skip_n = int(skip_list[idx]) if skip_list is not None else 0
            skip_from_cached = min(int(e) - int(s), max(0, vllm_cached - int(s)))
            self._transfer_single(
                mobj,
                s,
                e,
                direction=DIR_H2D,
                kvcaches=kvcaches,
                slot_mapping=slot_mapping,
                skip_prefix_n_tokens=max(skip_n, skip_from_cached),
                stream=cur_stream,
                staging_pool=staging_pool,
                sync=False,
                validate_slots=validate_slots,
            )

        if sync:
            cur_stream.synchronize()
            self.engine.check_async_errors(cur_stream)

    def batched_from_gpu(
        self,
        memory_objs: Sequence[Any],
        starts: Sequence[int],
        ends: Sequence[int],
        **kwargs: Any,
    ) -> None:
        """Batch-offload multiple KV chunks from vLLM paged GPU `kvcaches` into LMCache memory objects."""
        if not (len(memory_objs) == len(starts) == len(ends)):
            raise ValueError("memory_objs, starts, and ends must have equal length.")
        if len(memory_objs) == 0:
            return
        self.initialize_kvcaches_ptr(**kwargs)
        kvcaches = kwargs.get("kvcaches", self.kvcaches)
        if kvcaches is None:
            raise ValueError("'kvcaches' must be provided in kwargs or initialized beforehand.")
        if "slot_mapping" not in kwargs:
            raise ValueError("'slot_mapping' must be provided in kwargs.")
        slot_mapping = kwargs["slot_mapping"]

        target_stream = kwargs.get("stream", self.store_stream)
        staging_pool = kwargs.get("staging_pool", None)
        skip_list = kwargs.get("skip_prefix_n_tokens_list", None)
        sync = kwargs.get("sync", self.default_sync)
        validate_slots = bool(kwargs.get("validate_slots", True))

        device = (
            kvcaches[0][0].device
            if isinstance(kvcaches[0], (tuple, list))
            else kvcaches[0].device
        )
        cur_stream = resolve_stream(target_stream, device)
        order_producer_to_transfer_stream(cur_stream, device)

        any_cpu = False
        for idx, (mobj, s, e) in enumerate(zip(memory_objs, starts, ends)):
            if _extract_tensor(mobj).device.type == "cpu":
                any_cpu = True
            skip_n = int(skip_list[idx]) if skip_list is not None else 0
            self._transfer_single(
                mobj,
                s,
                e,
                direction=DIR_D2H,
                kvcaches=kvcaches,
                slot_mapping=slot_mapping,
                skip_prefix_n_tokens=skip_n,
                stream=cur_stream,
                staging_pool=staging_pool,
                sync=False,
                validate_slots=validate_slots,
            )

        if sync and any_cpu:
            cur_stream.synchronize()
            self.engine.check_async_errors(cur_stream)
