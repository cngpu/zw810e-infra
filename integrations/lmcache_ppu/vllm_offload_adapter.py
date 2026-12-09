"""
Drop-in vLLM Paged KV Cache Offload & Async Layerwise Prefetch Adapter for PPU-ZW810E.

Carries the explicitly resolved `kv_layout` & `layout_hints` through to `PPUGPUConnector`
and supports:
  - Block-level Mode A/B PCIe Gen5 x8 offload & restore (`offload_blocks` / `restore_blocks`)
  - Token-level LMCache `KV_2LTD` offload & restore (`offload_tokens_lmcache` / `restore_tokens_lmcache`)
  - Mode C `AsyncLayerwiseKVPrefetcher` for overlapping layer L+1 H2D restore with layer L compute
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from kernels.ppu_kvcacheio import (
    LAYOUT_2_NB_BS_NH_HS,
    LAYOUT_2_NB_NH_BS_HS,
    LAYOUT_MLA_NB_BS_HS,
    LAYOUT_NB_2_BS_NH_HS,
    LAYOUT_NB_2_NH_BS_HS,
    LAYOUT_SEPARATE_KV_NB_BS_NH_HS,
    AsyncLayerwiseKVPrefetcher,
    PPUKVCacheEngine,
    alloc_pinned_tensor,
)
from .ppu_gpu_connector import PPUGPUConnector, PPUMemoryObj, infer_paged_kv_geometry


@dataclass(frozen=True)
class vLLMKVSpec:
    num_layers: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    device: torch.device
    kv_layout: int

    @property
    def hidden_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def page_bytes_per_kv(self) -> int:
        return self.block_size * self.num_kv_heads * self.head_dim * self.dtype.itemsize


class vLLMOffloadAdapter:
    """Drop-in vLLM paged KV offload & layerwise async prefetch manager for PPU-ZW810E."""

    def __init__(
        self,
        num_layers: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: Union[int, torch.device] = 0,
        kv_layout: Optional[int] = None,
        layout_hints: Optional[Mapping[str, Any]] = None,
        use_mla: bool = False,
        gpu_staging_bytes: int = 64 * 1024 * 1024,
        engine: Optional[PPUKVCacheEngine] = None,
    ):
        self.num_layers = int(num_layers)
        self.block_size = int(block_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.use_mla = bool(use_mla)
        self.kv_layout = kv_layout
        self.layout_hints = dict(layout_hints) if layout_hints else {}
        self.engine = (
            engine
            if engine is not None
            else PPUKVCacheEngine(device=device, gpu_staging_bytes=gpu_staging_bytes)
        )
        self._owns_engine = engine is None
        self.device = self.engine.device
        self.connector = PPUGPUConnector(
            hidden_dim_size=self.head_dim if self.use_mla else (self.num_kv_heads * self.head_dim),
            num_layers=self.num_layers,
            use_mla=self.use_mla,
            kv_layout=self.kv_layout,
            layout_hints=self.layout_hints,
            dtype=self.dtype,
            device=self.device,
            block_size=self.block_size,
            head_size=self.head_dim,
            num_kv_heads=self.num_kv_heads,
            engine=self.engine,
        )

    @classmethod
    def from_vllm_kv_caches(
        cls,
        kvcaches: Sequence[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        *,
        kv_layout: Optional[int] = None,
        layout_hints: Optional[Mapping[str, Any]] = None,
        kvcaches_layout: Optional[str] = None,
        use_mla: bool = False,
        block_size: Optional[int] = None,
        gpu_staging_bytes: int = 64 * 1024 * 1024,
        engine: Optional[PPUKVCacheEngine] = None,
    ) -> "vLLMOffloadAdapter":
        """Auto-configure adapter directly from a vLLM worker's `gpu_cache` tensor list.

        Preserves the exact resolved `kv_layout` so ambiguous shapes (e.g., `num_blocks == 2`)
        are never misclassified later.
        """
        flat, resolved_layout, num_layers, _pbs, bs, head_dim = infer_paged_kv_geometry(
            kvcaches,
            use_mla=use_mla,
            kv_layout=kv_layout,
            layout_hints=layout_hints,
            kvcaches_layout=kvcaches_layout,
            block_size=block_size,
        )
        t0 = flat[0]
        if resolved_layout == LAYOUT_MLA_NB_BS_HS:
            num_kv_heads = 1
        elif resolved_layout == LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
            num_kv_heads = int(t0.shape[2])
        elif resolved_layout in (LAYOUT_2_NB_NH_BS_HS, LAYOUT_NB_2_NH_BS_HS):
            num_kv_heads = int(t0.shape[2])
        else:
            num_kv_heads = int(t0.shape[3])

        return cls(
            num_layers=num_layers,
            block_size=bs,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=t0.dtype,
            device=t0.device,
            kv_layout=resolved_layout,
            layout_hints=layout_hints,
            use_mla=(resolved_layout == LAYOUT_MLA_NB_BS_HS),
            gpu_staging_bytes=gpu_staging_bytes,
            engine=engine,
        )

    def release(self) -> None:
        self.connector.release()
        if self._owns_engine:
            self.engine.release()

    def _as_block_tensors(
        self,
        kv_caches: Sequence[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
    ) -> Tuple[List[torch.Tensor], int]:
        """Normalize layer KV caches into a flat list of tensors with dim-0 == block_id,
        using the adapter's resolved `self.kv_layout` & `self.layout_hints` (no shape heuristics!).
        """
        flat, resolved_layout, _nl, _pbs, _bs, _hs = infer_paged_kv_geometry(
            kv_caches,
            use_mla=self.use_mla,
            kv_layout=self.kv_layout,
            layout_hints=self.layout_hints,
            block_size=self.block_size,
            head_size=self.head_dim,
            num_kv_heads=self.num_kv_heads,
        )
        if resolved_layout in (LAYOUT_2_NB_BS_NH_HS, LAYOUT_2_NB_NH_BS_HS):
            # [2, NB, ...] -> split K and V planes so dim-0 == block_id
            block_tensors = [plane for layer_t in flat for plane in (layer_t[0], layer_t[1])]
            return block_tensors, resolved_layout
        # LAYOUT_NB_2_BS_NH_HS, LAYOUT_NB_2_NH_BS_HS, LAYOUT_MLA_NB_BS_HS, LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
        # dim-0 is ALREADY block_id!
        return flat, resolved_layout

    def alloc_host_kv_pool(self, num_host_blocks: int) -> List[torch.Tensor]:
        """Allocate per-layer pinned host KV pool matching the adapter's exact physical `kv_layout`."""
        nb = int(num_host_blocks)
        layout = self.kv_layout or LAYOUT_2_NB_BS_NH_HS
        if layout == LAYOUT_2_NB_BS_NH_HS:
            shape = (2, nb, self.block_size, self.num_kv_heads, self.head_dim)
        elif layout == LAYOUT_2_NB_NH_BS_HS:
            shape = (2, nb, self.num_kv_heads, self.block_size, self.head_dim)
        elif layout == LAYOUT_NB_2_BS_NH_HS:
            shape = (nb, 2, self.block_size, self.num_kv_heads, self.head_dim)
        elif layout == LAYOUT_NB_2_NH_BS_HS:
            shape = (nb, 2, self.num_kv_heads, self.block_size, self.head_dim)
        elif layout == LAYOUT_MLA_NB_BS_HS:
            shape = (nb, self.block_size, self.head_dim)
        elif layout == LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
            return [
                (
                    alloc_pinned_tensor((nb, self.block_size, self.num_kv_heads, self.head_dim), dtype=self.dtype),
                    alloc_pinned_tensor((nb, self.block_size, self.num_kv_heads, self.head_dim), dtype=self.dtype),
                )
                for _ in range(self.num_layers)
            ]  # type: ignore[return-value]
        else:
            raise ValueError(f"Unsupported kv_layout={layout}")
        return [alloc_pinned_tensor(shape, dtype=self.dtype) for _ in range(self.num_layers)]

    def offload_blocks(
        self,
        gpu_kv_caches: Sequence[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        host_kv_pool: Sequence[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        gpu_block_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        host_block_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        mode: str = "staged",
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        src_flat, src_layout = self._as_block_tensors(gpu_kv_caches)
        dst_flat, dst_layout = self._as_block_tensors(host_kv_pool)
        if src_layout != dst_layout:
            raise ValueError(f"gpu_kv_caches layout {src_layout} != host_kv_pool layout {dst_layout}")
        if len(src_flat) != len(dst_flat):
            raise ValueError("gpu_kv_caches and host_kv_pool must have the same number of layers.")
        self.engine.transfer_pages(
            src_flat, dst_flat, gpu_block_ids, host_block_ids, mode=mode, stream=stream
        )

    def restore_blocks(
        self,
        host_kv_pool: Sequence[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        gpu_kv_caches: Sequence[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        host_block_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        gpu_block_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        mode: str = "staged",
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        src_flat, src_layout = self._as_block_tensors(host_kv_pool)
        dst_flat, dst_layout = self._as_block_tensors(gpu_kv_caches)
        if src_layout != dst_layout:
            raise ValueError(f"host_kv_pool layout {src_layout} != gpu_kv_caches layout {dst_layout}")
        if len(src_flat) != len(dst_flat):
            raise ValueError("host_kv_pool and gpu_kv_caches must have the same number of layers.")
        self.engine.transfer_pages(
            src_flat, dst_flat, host_block_ids, gpu_block_ids, mode=mode, stream=stream
        )

    def offload_tokens_lmcache(
        self,
        gpu_kv_caches: Sequence[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        lmc_buffer: Union[torch.Tensor, PPUMemoryObj],
        slot_mapping: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        start: int = 0,
        end: Optional[int] = None,
        stream: Optional[torch.cuda.Stream] = None,
        sync: bool = True,
    ) -> None:
        n_end = len(slot_mapping) if end is None else int(end)
        self.connector.from_gpu(
            lmc_buffer,
            int(start),
            n_end,
            kvcaches=gpu_kv_caches,
            slot_mapping=slot_mapping,
            stream=stream,
            sync=sync,
        )

    def restore_tokens_lmcache(
        self,
        lmc_buffer: Union[torch.Tensor, PPUMemoryObj],
        gpu_kv_caches: Sequence[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        slot_mapping: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        start: int = 0,
        end: Optional[int] = None,
        vllm_cached_tokens: int = 0,
        stream: Optional[torch.cuda.Stream] = None,
        sync: bool = False,
    ) -> None:
        n_end = len(slot_mapping) if end is None else int(end)
        self.connector.to_gpu(
            lmc_buffer,
            int(start),
            n_end,
            kvcaches=gpu_kv_caches,
            slot_mapping=slot_mapping,
            vllm_cached_tokens=vllm_cached_tokens,
            stream=stream,
            sync=sync,
        )

    def create_layerwise_prefetcher(
        self,
        num_blocks_per_req: int,
        dma_stream: Optional[torch.cuda.Stream] = None,
    ) -> AsyncLayerwiseKVPrefetcher:
        return AsyncLayerwiseKVPrefetcher(
            num_layers=self.num_layers,
            num_blocks_per_req=num_blocks_per_req,
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
            dma_stream=dma_stream,
            engine=self.engine,
        )
