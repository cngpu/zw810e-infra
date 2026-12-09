"""Native PPU-ZW810E (sm_80 / ppu_10) W8A8 Dynamic INT8 Inference Engine for Wan2.2 / DiT / VLA."""

from .ops import (
    PPU_INT8_DIT_DTYPE_BF16,
    PPU_INT8_DIT_DTYPE_FP16,
    PPU_INT8_DIT_DTYPE_FP32,
    fused_adaln_dynamic_quant_int8,
    fused_dynamic_quant_int8,
    fused_int32_dequant_epilogue,
    load_library,
)
from .wan22_int8 import (
    DEFAULT_SKIP_MODULES,
    PPUInt8Linear,
    compute_smoothquant_scale,
    enable_dit_int8_inference,
    is_dit_int8_enabled,
    restore_dit_int8_inference,
)

__all__ = [
    "PPU_INT8_DIT_DTYPE_FP16",
    "PPU_INT8_DIT_DTYPE_BF16",
    "PPU_INT8_DIT_DTYPE_FP32",
    "load_library",
    "fused_dynamic_quant_int8",
    "fused_adaln_dynamic_quant_int8",
    "fused_int32_dequant_epilogue",
    "DEFAULT_SKIP_MODULES",
    "PPUInt8Linear",
    "compute_smoothquant_scale",
    "enable_dit_int8_inference",
    "restore_dit_int8_inference",
    "is_dit_int8_enabled",
]
