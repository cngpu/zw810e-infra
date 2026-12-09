"""
LMCache-for-PPU Drop-In Integration Package for Alibaba T-Head PPU-ZW810E.
"""

from .ppu_gpu_connector import (
    LMCACHE_CONTRACT_COMMIT,
    LMCACHE_CONTRACT_VERSION,
    ConnectorStats,
    PPUGPUConnector,
    PPUMemoryMetadata,
    PPUMemoryObj,
    detect_expandable_segments,
    infer_paged_kv_geometry,
)
from .vllm_offload_adapter import vLLMKVSpec, vLLMOffloadAdapter

__all__ = [
    "LMCACHE_CONTRACT_COMMIT",
    "LMCACHE_CONTRACT_VERSION",
    "ConnectorStats",
    "PPUGPUConnector",
    "PPUMemoryMetadata",
    "PPUMemoryObj",
    "detect_expandable_segments",
    "infer_paged_kv_geometry",
    "vLLMKVSpec",
    "vLLMOffloadAdapter",
]
