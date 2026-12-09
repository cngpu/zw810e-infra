"""
ppu_opt — Zhenwu 810E (PPU-ZW810E / ppu_10) Inference Optimization & Diagnostics Toolkit:
  - Hardware & Environment Doctor CLI (`run_doctor`, `ppu-opt doctor`) — zero torch/CUDA import dependency!
  - Batch-Invariant Determinism Guard (`batch_invariant_mode`, `enable_batch_invariant_mode`)
  - vLLM / vllm-sail W4A16 (AWQ/GPTQ) Acceleration Patch (`apply_vllm_w4a16_patch`)

Uses PEP 562 lazy attribute loading so `ppu-opt doctor --json` runs cleanly even when
`PPU_SDK/envsetup.sh` has not been sourced or PyTorch is not installed.
"""

from __future__ import annotations

from typing import Any

from .doctor import format_report_text, run_doctor

_DETERMINISM_EXPORTS = {
    "batch_invariant_flash_attn",
    "batch_invariant_linear",
    "batch_invariant_matmul",
    "batch_invariant_mode",
    "batch_invariant_sdpa",
    "disable_batch_invariant_mode",
    "enable_batch_invariant_mode",
    "is_batch_invariant_mode",
}

_VLLM_PATCH_EXPORTS = {
    "apply_vllm_w4a16_patch",
    "remove_vllm_w4a16_patch",
}

__all__ = [
    "apply_vllm_w4a16_patch",
    "batch_invariant_flash_attn",
    "batch_invariant_linear",
    "batch_invariant_matmul",
    "batch_invariant_mode",
    "batch_invariant_sdpa",
    "disable_batch_invariant_mode",
    "enable_batch_invariant_mode",
    "format_report_text",
    "is_batch_invariant_mode",
    "remove_vllm_w4a16_patch",
    "run_doctor",
]


def __getattr__(name: str) -> Any:
    if name in _DETERMINISM_EXPORTS:
        from . import determinism

        return getattr(determinism, name)
    if name in _VLLM_PATCH_EXPORTS:
        from . import vllm_patch

        return getattr(vllm_patch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
