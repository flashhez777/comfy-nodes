"""ComfyUI node for reporting PyTorch and accelerator capabilities."""

from __future__ import annotations

from ...runtime import build_system_report


class FlashSystemReport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("system_report",)
    FUNCTION = "report"
    CATEGORY = "Flash/Global Runtime"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def report(self):
        try:
            import torch
        except Exception as exc:
            return (f"PyTorch is unavailable: {exc}",)
        return (build_system_report(torch),)
