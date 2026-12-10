"""Flash Comfy Nodes — conservative performance and prompt-efficiency tools."""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .runtime import apply_environment_profile

# Optional startup tuning is disabled unless explicitly selected by environment.
# Failure to apply a tuning override must never prevent ComfyUI from starting.
apply_environment_profile()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
