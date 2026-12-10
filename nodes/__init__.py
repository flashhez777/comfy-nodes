"""Purpose-separated ComfyUI node packages for Flash Comfy Nodes."""

from .clip_token_audit import FlashCLIPTokenAudit
from .prompt_compaction import FlashPromptCompact
from .runtime_profile import FlashRuntimeProfile
from .system_gpu_report import FlashSystemReport

NODE_CLASS_MAPPINGS = {
    "FlashPromptCompact": FlashPromptCompact,
    "FlashCLIPTokenAudit": FlashCLIPTokenAudit,
    "FlashRuntimeProfile": FlashRuntimeProfile,
    "FlashSystemReport": FlashSystemReport,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashPromptCompact": "Flash Prompt Compact (Exact Duplicates)",
    "FlashCLIPTokenAudit": "Flash CLIP Token Audit",
    "FlashRuntimeProfile": "Flash Global Runtime Profile",
    "FlashSystemReport": "Flash System / GPU Report",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
