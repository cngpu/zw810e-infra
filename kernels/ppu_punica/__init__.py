"""Native PPU-ZW810E (sm_80 / ppu_10) multi-LoRA BGMV & SGMV Punica kernels and vLLM patch."""

from .ops import (
    PPU_PUNICA_DTYPE_BF16,
    PPU_PUNICA_DTYPE_FP16,
    PPU_PUNICA_DTYPE_FP32,
    PPU_PUNICA_MAX_SLICES,
    bgmv_expand,
    bgmv_expand_slice,
    bgmv_shrink,
    load_library,
    sgmv_expand,
    sgmv_expand_slice,
    sgmv_shrink,
)
from .vllm_lora_patch import (
    apply_vllm_punica_patch,
    is_vllm_punica_patched,
    remove_vllm_punica_patch,
)

__all__ = [
    "PPU_PUNICA_DTYPE_FP16",
    "PPU_PUNICA_DTYPE_BF16",
    "PPU_PUNICA_DTYPE_FP32",
    "PPU_PUNICA_MAX_SLICES",
    "load_library",
    "bgmv_shrink",
    "bgmv_expand",
    "bgmv_expand_slice",
    "sgmv_shrink",
    "sgmv_expand",
    "sgmv_expand_slice",
    "apply_vllm_punica_patch",
    "remove_vllm_punica_patch",
    "is_vllm_punica_patched",
]
