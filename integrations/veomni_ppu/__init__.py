"""Drop-in PPU-ZW810E training kernel integrations for VeOmni, HuggingFace Qwen-VL, and WAM/VLA DiT."""

from .veomni_patch import (
    VeOmniMultimodalBlock,
    disable_veomni_ppu_ops,
    enable_veomni_ppu_ops,
    is_veomni_ppu_enabled,
    veomni_ppu_ops,
)
from .wam_vla_patch import (
    WamDiTBlock,
    WamDiTModel,
    disable_wam_dit_ppu_ops,
    enable_wam_dit_ppu_ops,
    is_wam_dit_ppu_enabled,
    wam_dit_ppu_ops,
)

__all__ = [
    "VeOmniMultimodalBlock",
    "WamDiTBlock",
    "WamDiTModel",
    "disable_veomni_ppu_ops",
    "disable_wam_dit_ppu_ops",
    "enable_veomni_ppu_ops",
    "enable_wam_dit_ppu_ops",
    "is_veomni_ppu_enabled",
    "is_wam_dit_ppu_enabled",
    "veomni_ppu_ops",
    "wam_dit_ppu_ops",
]
